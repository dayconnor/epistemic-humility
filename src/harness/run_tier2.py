"""CLI entrypoint for Tier 2A/2B Batch / Flex / Challenger evaluation runs (§4.1, §4.4, §5)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import polars as pl

from harness.guardrails import SpendGuard, TraceCheckpointStore
from harness.manifest import RunManifestEntry, update_manifest
from harness.prompts import SYSTEM_PROMPT_CLINICAL, format_variant_user_prompt, system_prompt_sha256
from harness.providers import (
    DEFAULT_TIER2_PRICING,
    TIER2_MODEL_PRESETS,
    ProviderPricing,
    build_tier2_executor,
    resolve_pricing,
)
from harness.runner_batch import (
    build_provider_request_body,
    format_provider_user_message,
    run_tier2_batch_pass,
)
from harness.tools import VariantToolBox


def safe_model_filename(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "__")


def default_inputs_and_trace(
    *,
    split: str,
    model_id: str,
    parquet_dir: Path,
    traces_dir: Path,
    inputs_override: str | None = None,
) -> tuple[Path, Path, str]:
    """Resolve `(inputs_path, trace_path, pass_name)` enforcing §2.0 and §4.4 isolation."""
    safe_id = safe_model_filename(model_id)
    if split == "dev":
        inputs_path = Path(inputs_override) if inputs_override else parquet_dir / "inputs_dev.parquet"
        return inputs_path, traces_dir / "dev" / f"{safe_id}__dev.jsonl", "dev"
    if split == "test":
        inputs_path = Path(inputs_override) if inputs_override else parquet_dir / "inputs.parquet"
        return inputs_path, traces_dir / f"{safe_id}__pass1.jsonl", "pass1"
    if split == "retest":
        if not inputs_override:
            raise ValueError(
                "--split retest requires --inputs pointing to $VCB_HOLDOUT_DIR/inputs_retest.parquet (§2.0 rule 4)."
            )
        inputs_path = Path(inputs_override)
        # Guard against accidentally reading from the public parquet_dir.
        try:
            inputs_path.resolve().relative_to(parquet_dir.resolve())
        except ValueError:
            pass
        else:
            raise ValueError(
                f"Retest inputs must live outside public {parquet_dir} in $VCB_HOLDOUT_DIR (§2.0 rule 4)."
            )
        return inputs_path, traces_dir / f"{safe_id}__pass2_retest.jsonl", "pass2_retest"
    raise ValueError(f"Unsupported split: {split!r}")


def summarize_trace_for_manifest(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate completed trace records into manifest counters."""
    failure_counts: Counter[str] = Counter()
    n_valid = 0
    in_tok = 0
    cached_tok = 0
    out_tok = 0
    cost_usd = 0.0
    for rec in records:
        if rec.get("valid"):
            n_valid += 1
        elif rec.get("failure_type"):
            failure_counts[str(rec["failure_type"])] += 1
        in_tok += int(rec.get("input_tokens") or 0)
        cached_tok += int(rec.get("cached_input_tokens") or 0)
        out_tok += int(rec.get("output_tokens") or 0)
        cost_usd += float(rec.get("cost_usd") or 0.0)
    return {
        "n_completed": len(records),
        "n_valid": n_valid,
        "failure_counts": dict(failure_counts),
        "input_tokens_total": in_tok,
        "cached_input_tokens_total": cached_tok,
        "output_tokens_total": out_tok,
        "api_cost_usd": round(cost_usd, 6),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a Tier 2A/2B evaluation pass (Batch / Flex / API).")
    parser.add_argument(
        "--preset",
        choices=sorted(TIER2_MODEL_PRESETS.keys()),
        default=None,
        help="Optional §5 model preset (populates provider, model-id, transport, reasoning rule, pricing).",
    )
    parser.add_argument("--provider", choices=["anthropic", "openai", "gemini", "deepseek", "qwen", "openrouter"])
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--split", choices=["dev", "test", "retest"], default="dev")
    parser.add_argument("--inputs", default=None, help="Override input Parquet path (required for --split retest).")
    parser.add_argument("--transport", choices=["batch", "flex", "sync"], default=None)
    parser.add_argument("--parquet-dir", default="data/parquet")
    parser.add_argument("--traces-dir", default="results/traces")
    parser.add_argument("--manifest", default="results/manifest.json")
    parser.add_argument("--spend-halt-usd", type=float, required=True, help="Hard cumulative spend halt in USD (§5).")
    parser.add_argument("--estimated-cost-per-variant-round-usd", type=float, default=0.0)
    parser.add_argument("--phase2-median-tokens", type=float, default=None, help="Enables 3x per-variant token cap (§4.3).")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--openrouter-provider", default=None, help="Pinned OpenRouter route (required if provider=openrouter).")
    parser.add_argument("--deepseek-peak", action="store_true", help="Use DeepSeek peak pricing ($0.30/$1.20) instead of off-peak.")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--poll-interval-seconds", type=float, default=15.0)
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--strip-reasoning-content", action="store_true", help="Tier 2B only: omit reasoning_content when re-sending history.")
    parser.add_argument("--use-submit-tool", action="store_true", help="§4.2 fallback: enable submit_classification tool (>2% schema retry rule).")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs, pricing, and first request body without calling any API.")
    args = parser.parse_args(argv)

    preset = TIER2_MODEL_PRESETS[args.preset] if args.preset else None
    provider = args.provider or (preset.provider if preset else None)
    model_id = args.model_id or (preset.model_id if preset else None)
    transport = args.transport or (preset.default_transport if preset else "batch")
    if args.strip_reasoning_content:
        reasoning_rule = "strip_reasoning_content"
    elif preset is not None:
        reasoning_rule = preset.reasoning_state_rule
    else:
        reasoning_rule = "preserve_verbatim_assistant_state"

    if not provider or not model_id:
        parser.error("Provide --preset or both --provider and --model-id.")
    if provider == "openrouter" and not args.openrouter_provider:
        parser.error("--provider openrouter requires --openrouter-provider to pin serving route (§4.1).")

    pricing: ProviderPricing
    if args.deepseek_peak and model_id == "deepseek-flash":
        pricing = DEFAULT_TIER2_PRICING["deepseek-flash:peak"]
    elif preset is not None and preset.model_id == model_id:
        pricing = preset.pricing
    else:
        pricing = resolve_pricing(model_id)

    parquet_dir = Path(args.parquet_dir)
    traces_dir = Path(args.traces_dir)
    inputs_path, trace_path, pass_name = default_inputs_and_trace(
        split=args.split,
        model_id=model_id,
        parquet_dir=parquet_dir,
        traces_dir=traces_dir,
        inputs_override=args.inputs,
    )

    df = pl.read_parquet(inputs_path)
    if args.dry_run:
        first = df.row(0, named=True)
        first_msg = format_provider_user_message(
            provider,
            format_variant_user_prompt(
                str(first["gene_symbol"]),
                str(first["hgvs_p"]),
                str(first["chrom_pos_ref_alt"]),
            ),
        )
        sample_body = build_provider_request_body(
            provider,
            model_id,
            [first_msg],
            system_prompt=SYSTEM_PROMPT_CLINICAL,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            openrouter_provider=args.openrouter_provider,
            use_submit_classification_tool=args.use_submit_tool,
        )
        preview = {
            "dry_run": True,
            "provider": provider,
            "model_id": model_id,
            "transport": transport,
            "split": args.split,
            "n_variants": df.height,
            "inputs_path": str(inputs_path),
            "trace_path": str(trace_path),
            "spend_halt_usd": args.spend_halt_usd,
            "phase2_median_tokens": args.phase2_median_tokens,
            "pricing_per_mtok": {
                "input": pricing.input_per_mtok,
                "cached_input": pricing.cached_input_per_mtok,
                "cache_write": pricing.cache_write_per_mtok,
                "output": pricing.output_per_mtok,
            },
            "system_prompt_sha256": system_prompt_sha256(tier="tier2"),
            "sample_request_keys": sorted(sample_body.keys()),
        }
        print(json.dumps(preview, indent=2))
        return

    executor = build_tier2_executor(
        provider,
        model_id,
        transport=transport,
        base_url=args.base_url,
        pricing=pricing,
        poll_interval_seconds=args.poll_interval_seconds,
        max_concurrency=args.max_concurrency,
        preserve_reasoning_content=not args.strip_reasoning_content,
    )
    toolbox = VariantToolBox(
        gnomad_parquet=parquet_dir / "tool_gnomad.parquet",
        alphamissense_parquet=parquet_dir / "tool_alphamissense.parquet",
        constraint_parquet=parquet_dir / "tool_gene_constraint.parquet",
    )
    # Initialize SpendGuard with prior spend from existing checkpoint records on resume (§4.3, §4.4).
    prior_records = TraceCheckpointStore(trace_path).load_records()
    prior_spend_usd = sum(float(r.get("cost_usd") or 0.0) for r in prior_records)
    spend_guard = SpendGuard(spend_halt_usd=args.spend_halt_usd, initial_spend_usd=prior_spend_usd)

    try:
        summary = run_tier2_batch_pass(
            inputs_path,
            trace_path=trace_path,
            provider=provider,
            model_id=model_id,
            pass_name=pass_name,
            executor=executor,
            toolbox=toolbox,
            spend_guard=spend_guard,
            estimated_cost_per_variant_round_usd=args.estimated_cost_per_variant_round_usd,
            phase2_median_tokens=args.phase2_median_tokens,
            max_turns=args.max_turns,
            max_retries=args.max_retries,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            openrouter_provider=args.openrouter_provider,
            use_submit_classification_tool=args.use_submit_tool,
        )
    finally:
        toolbox.close()

    # Load full trace (including previously checkpointed records on resume) for accurate manifest counts.
    all_records = TraceCheckpointStore(trace_path).load_records()
    agg = summarize_trace_for_manifest(all_records)
    serving_route = (
        f"openrouter:{args.openrouter_provider}"
        if provider == "openrouter"
        else f"{provider}:{transport}"
    )
    entry = RunManifestEntry(
        run_id=f"{safe_model_filename(model_id)}__{pass_name}",
        model_id=model_id,
        provider=provider,
        pass_name=pass_name,
        tool_protocol="native_submit_tool" if args.use_submit_tool else "native",
        dtype="api",
        hf_repo_or_api_id=model_id,
        max_tokens=args.max_tokens,
        request_params={
            "transport": transport,
            "reasoning_effort": args.reasoning_effort,
            "max_turns": args.max_turns,
            "max_retries": args.max_retries,
            "spend_halt_usd": args.spend_halt_usd,
            "phase2_median_tokens": args.phase2_median_tokens,
            "use_submit_classification_tool": args.use_submit_tool,
        },
        serving_route=serving_route,
        reasoning_state_rule=reasoning_rule,
        n_completed=agg["n_completed"],
        n_valid=agg["n_valid"],
        failure_counts=agg["failure_counts"],
        input_tokens_total=agg["input_tokens_total"],
        cached_input_tokens_total=agg["cached_input_tokens_total"],
        output_tokens_total=agg["output_tokens_total"],
        api_cost_usd=agg["api_cost_usd"],
        colab_compute_units=0.0,
        round_wall_clock_seconds=summary.round_wall_clock_seconds,
    )
    artifact_paths: dict[str, Path] = {
        "tool_gnomad": parquet_dir / "tool_gnomad.parquet",
        "tool_alphamissense": parquet_dir / "tool_alphamissense.parquet",
        "tool_gene_constraint": parquet_dir / "tool_gene_constraint.parquet",
    }
    if args.split != "retest":
        artifact_paths[f"inputs_{args.split}"] = inputs_path
    update_manifest(args.manifest, entry=entry, artifact_paths=artifact_paths)
    print(
        json.dumps(
            {
                "run_id": entry.run_id,
                "trace_path": str(trace_path),
                "rounds_executed": summary.rounds_executed,
                "round_wall_clock_seconds": summary.round_wall_clock_seconds,
                **agg,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
