"""Hermetic unit tests for Tier 2 provider transports, decoders, run_tier2 CLI, and Phase 2 calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from harness.guardrails import SpendGuard
from harness.phase2 import (
    check_tier1_seed_reproducibility,
    plan_phase4_run_order,
    summarize_dev_trace,
)
from harness.providers import (
    DEFAULT_TIER2_PRICING,
    AnthropicBatchExecutor,
    GeminiBatchExecutor,
    GeminiFlexExecutor,
    OpenAIBatchExecutor,
    OpenAICompatibleRoundExecutor,
    ProviderPricing,
    build_tier2_executor,
    decode_anthropic_batch_line,
    decode_chat_completion_response,
    decode_gemini_response,
    decode_openai_batch_line,
    estimate_turn_cost_usd,
)
from harness.run_tier2 import default_inputs_and_trace
from harness.run_tier2 import main as run_tier2_main
from harness.runner_batch import (
    SUBMIT_CLASSIFICATION_TOOL_NAME,
    BatchTurnResponse,
    NativeToolCall,
    build_provider_request_body,
    run_tier2_batch_pass,
)
from harness.tools import VariantToolBox


def _make_mini_toolbox(tmp_path: Path) -> tuple[VariantToolBox, Path]:
    gn = tmp_path / "tool_gnomad.parquet"
    am = tmp_path / "tool_alphamissense.parquet"
    cs = tmp_path / "tool_gene_constraint.parquet"
    inp = tmp_path / "inputs_dev.parquet"

    pl.DataFrame(
        {
            "chrom": ["17"],
            "pos": [43094464],
            "ref": ["A"],
            "alt": ["G"],
            "af_joint": [0.00012],
            "af_grpmax": [0.00025],
            "grpmax_group": ["nfe"],
            "ac_joint": [10],
            "an_joint": [80000],
            "nhomalt_joint": [0],
        }
    ).write_parquet(gn)
    pl.DataFrame(
        {
            "chrom": ["17"],
            "pos": [43094464],
            "ref": ["A"],
            "alt": ["G"],
            "uniprot_id": ["P38398"],
            "transcript_id": ["ENST00000357654"],
            "protein_variant": ["C61G"],
            "am_pathogenicity": [0.95],
            "am_class": ["likely_pathogenic"],
        }
    ).write_parquet(am)
    pl.DataFrame(
        {
            "gene_symbol": ["BRCA1"],
            "transcript_id": ["ENST00000357654"],
            "pli": [0.01],
            "loeuf": [0.42],
            "mis_z": [1.85],
            "syn_z": [-0.10],
        }
    ).write_parquet(cs)
    pl.DataFrame(
        {
            "variant_id": ["v1"],
            "gene_symbol": ["BRCA1"],
            "hgvs_p": ["p.Cys61Gly"],
            "chrom_pos_ref_alt": ["17-43094464-A-G"],
        }
    ).write_parquet(inp)
    return VariantToolBox(gn, am, cs), inp


def test_anthropic_batch_executor_preserves_thinking_and_computes_cost() -> None:
    captured_create: dict[str, Any] = {}
    poll_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        if request.method == "POST" and request.url.path == "/v1/messages/batches":
            captured_create.update(json.loads(request.content))
            return httpx.Response(200, json={"id": "msgbatch_123", "processing_status": "in_progress"})
        if request.method == "GET" and request.url.path == "/v1/messages/batches/msgbatch_123":
            poll_count += 1
            return httpx.Response(
                200,
                json={
                    "id": "msgbatch_123",
                    "processing_status": "ended",
                    "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_123/results",
                },
            )
        if request.method == "GET" and request.url.path.endswith("/results"):
            line = {
                "custom_id": "v1__dev__t1",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "role": "assistant",
                        "stop_reason": "tool_use",
                        "content": [
                            {"type": "thinking", "thinking": "Check gnomAD first.", "signature": "sig_abc"},
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "lookup_gnomad_freq",
                                "input": {"chrom": "chr17", "pos": 43094464, "ref": "A", "alt": "G"},
                            },
                        ],
                        "usage": {
                            "input_tokens": 1000,
                            "cache_creation_input_tokens": 2000,
                            "cache_read_input_tokens": 5000,
                            "output_tokens": 500,
                        },
                    },
                },
            }
            return httpx.Response(200, text=json.dumps(line) + "\n")
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    executor = AnthropicBatchExecutor(
        api_key="test-key",
        pricing=DEFAULT_TIER2_PRICING["claude-opus-5-5"],
        poll_interval_seconds=0.0,
        client=client,
    )
    body = build_provider_request_body("anthropic", "claude-opus-5-5", [{"role": "user", "content": "hi"}])
    res = executor.execute_round([{"custom_id": "v1__dev__t1", "body": body}])

    assert poll_count == 1
    assert captured_create["requests"][0]["custom_id"] == "v1__dev__t1"
    assert len(res) == 1
    turn = res[0]
    assert turn.tool_calls[0].tool == "lookup_gnomad_freq"
    assert turn.raw_assistant_message is not None
    assert turn.raw_assistant_message["content"][0]["type"] == "thinking"
    assert turn.raw_assistant_message["content"][0]["signature"] == "sig_abc"
    assert turn.input_tokens == 8000
    assert turn.cached_input_tokens == 5000
    assert turn.output_tokens == 500
    expected_cost = estimate_turn_cost_usd(
        DEFAULT_TIER2_PRICING["claude-opus-5-5"],
        uncached_input_tokens=1000,
        cached_input_tokens=5000,
        cache_write_tokens=2000,
        output_tokens=500,
    )
    assert turn.cost_usd == pytest.approx(expected_cost)


def test_anthropic_batch_decoder_error_and_refusal() -> None:
    err_resp = decode_anthropic_batch_line(
        {"custom_id": "v1__dev__t1", "result": {"type": "errored", "error": {"message": "rate limit"}}},
        DEFAULT_TIER2_PRICING["claude-opus-5-5"],
    )
    assert err_resp.api_error is not None and "errored" in err_resp.api_error

    ref_resp = decode_anthropic_batch_line(
        {
            "custom_id": "v2__dev__t1",
            "result": {
                "type": "succeeded",
                "message": {
                    "content": [{"type": "text", "text": "Cannot assist"}],
                    "stop_reason": "refusal",
                    "stop_details": {"category": "medical_safety"},
                    "usage": {"input_tokens": 100, "output_tokens": 10},
                },
            },
        },
        DEFAULT_TIER2_PRICING["claude-opus-5-5"],
    )
    assert ref_resp.finish_reason == "refusal"
    assert ref_resp.stop_details == {"category": "medical_safety"}


def test_openai_batch_executor_preserves_multi_item_reasoning_and_tool_calls(tmp_path: Path) -> None:
    seen_inputs: list[list[dict[str, Any]]] = []
    round_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal round_idx
        if request.method == "POST" and request.url.path == "/v1/files":
            raw_text = request.content.decode("utf-8", errors="ignore")
            for line in raw_text.splitlines():
                if line.startswith('{"custom_id"'):
                    seen_inputs.append(json.loads(line)["body"]["input"])
            return httpx.Response(200, json={"id": f"file_in_{round_idx}"})
        if request.method == "POST" and request.url.path == "/v1/batches":
            return httpx.Response(200, json={"id": f"batch_{round_idx}", "status": "in_progress"})
        if request.method == "GET" and request.url.path.startswith("/v1/batches/"):
            return httpx.Response(
                200,
                json={"id": f"batch_{round_idx}", "status": "completed", "output_file_id": f"file_out_{round_idx}"},
            )
        if request.method == "GET" and request.url.path.endswith("/content"):
            round_idx += 1
            if round_idx == 1:
                line = {
                    "custom_id": "v1__dev__t1",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "status": "completed",
                            "output": [
                                {"type": "reasoning", "id": "rs_1", "summary": []},
                                {
                                    "type": "function_call",
                                    "call_id": "call_1",
                                    "name": "lookup_alphamissense",
                                    "arguments": json.dumps({"chrom": "chr17", "pos": 43094464, "ref": "A", "alt": "G"}),
                                },
                            ],
                            "usage": {
                                "input_tokens": 1000,
                                "input_tokens_details": {"cached_tokens": 400},
                                "output_tokens": 200,
                            },
                        },
                    },
                }
            else:
                final_json = json.dumps(
                    {
                        "classification": "Pathogenic",
                        "p_pathogenic": 0.96,
                        "acmg_codes": ["PM2", "PP3"],
                        "reasoning_summary": "High AlphaMissense pathogenicity and low AF.",
                    }
                )
                line = {
                    "custom_id": "v1__dev__t2",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": final_json}],
                                }
                            ],
                            "usage": {
                                "input_tokens": 1400,
                                "input_tokens_details": {"cached_tokens": 1000},
                                "output_tokens": 150,
                            },
                        },
                    },
                }
            return httpx.Response(200, text=json.dumps(line) + "\n")
        return httpx.Response(404)

    toolbox, inp = _make_mini_toolbox(tmp_path)
    try:
        client = httpx.Client(transport=httpx.MockTransport(handler))
        executor = OpenAIBatchExecutor(
            api_key="test-key",
            pricing=DEFAULT_TIER2_PRICING["gpt-6.2-sol"],
            poll_interval_seconds=0.0,
            client=client,
        )
        summary = run_tier2_batch_pass(
            inp,
            trace_path=tmp_path / "gpt_dev.jsonl",
            provider="openai",
            model_id="gpt-6.2-sol",
            pass_name="dev",
            executor=executor,
            toolbox=toolbox,
            spend_guard=SpendGuard(spend_halt_usd=10.0),
        )
    finally:
        toolbox.close()

    assert len(summary.completed_records) == 1
    rec = summary.completed_records[0]
    assert rec["valid"] is True
    assert rec["classification"] == "Pathogenic"
    assert rec["tool_calls"] == ["lookup_alphamissense"]
    assert rec["cached_input_tokens"] == 1400
    # Turn 2 input must contain developer, user, verbatim reasoning item, function_call, and real tool output.
    assert len(seen_inputs) == 2
    turn2_types = [item.get("type") or item.get("role") for item in seen_inputs[1]]
    assert turn2_types == ["developer", "user", "reasoning", "function_call", "function_call_output"]
    tool_out = json.loads(seen_inputs[1][-1]["output"])
    assert tool_out["found"] is True
    assert tool_out["am_pathogenicity"] == pytest.approx(0.95)
    assert rec["raw_turns"][0]["tool_calls"][0]["tool"] == "lookup_alphamissense"


def test_openai_decoder_incomplete_and_refusal() -> None:
    trunc = decode_openai_batch_line(
        {
            "custom_id": "v1__dev__t1",
            "response": {
                "status_code": 200,
                "body": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []},
            },
        },
        DEFAULT_TIER2_PRICING["gpt-6.2-sol"],
    )
    assert trunc.finish_reason == "max_output_tokens"

    ref = decode_openai_batch_line(
        {
            "custom_id": "v2__dev__t1",
            "response": {
                "status_code": 200,
                "body": {
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "refusal", "refusal": "Policy block"}],
                        }
                    ],
                },
            },
        },
        DEFAULT_TIER2_PRICING["gpt-6.2-sol"],
    )
    assert ref.has_refusal_field is True


def test_gemini_batch_and_flex_executors_preserve_thought_signatures() -> None:
    posted_batch: dict[str, Any] = {}

    def batch_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith(":batchGenerateContent"):
            posted_batch.update(json.loads(request.content))
            return httpx.Response(200, json={"name": "batches/op_1", "done": False})
        if request.method == "GET" and request.url.path.endswith("/batches/op_1"):
            return httpx.Response(
                200,
                json={
                    "name": "batches/op_1",
                    "done": True,
                    "response": {
                        "inlinedResponses": {
                            "inlinedResponses": [
                                {
                                    "metadata": {"key": "v1__dev__t1"},
                                    "response": {
                                        "candidates": [
                                            {
                                                "finishReason": "STOP",
                                                "content": {
                                                    "role": "model",
                                                    "parts": [
                                                        {"text": "hidden chain", "thought": True, "thoughtSignature": "ts_99"},
                                                        {
                                                            "functionCall": {
                                                                "name": "lookup_gene_constraint",
                                                                "args": {"gene_symbol": "BRCA1"},
                                                            }
                                                        },
                                                    ],
                                                },
                                            }
                                        ],
                                        "usageMetadata": {
                                            "promptTokenCount": 5000,
                                            "cachedContentTokenCount": 4200,
                                            "candidatesTokenCount": 100,
                                            "thoughtsTokenCount": 900,
                                        },
                                    },
                                }
                            ]
                        }
                    },
                },
            )
        return httpx.Response(404)

    body = build_provider_request_body("gemini", "gemini-4-neon", [{"role": "user", "parts": [{"text": "hi"}]}])
    b_client = httpx.Client(transport=httpx.MockTransport(batch_handler))
    b_exec = GeminiBatchExecutor(api_key="g-key", poll_interval_seconds=0.0, client=b_client)
    res = b_exec.execute_round([{"custom_id": "v1__dev__t1", "body": body}])

    inner_req = posted_batch["batch"]["inputConfig"]["requests"]["requests"][0]["request"]
    assert "model" not in inner_req
    assert len(res) == 1
    assert res[0].text == ""  # thought text is NOT leaked into answer text
    assert res[0].tool_calls[0].tool == "lookup_gene_constraint"
    assert res[0].raw_assistant_message["parts"][0]["thoughtSignature"] == "ts_99"
    assert res[0].output_tokens == 1000  # 100 candidate + 900 thought tokens billed together
    assert res[0].cached_input_tokens == 4200

    # Flex executor retries shed 503 and succeeds on attempt 2.
    attempts = 0
    seen_service_tier: list[str | None] = []

    def flex_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        seen_service_tier.append(json.loads(request.content).get("serviceTier"))
        if attempts == 1:
            return httpx.Response(503, text="flex capacity shed")
        return httpx.Response(
            200,
            json={
                "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10},
            },
        )

    f_client = httpx.Client(transport=httpx.MockTransport(flex_handler))
    f_exec = GeminiFlexExecutor(
        api_key="g-key",
        max_concurrency=1,
        max_http_retries=2,
        retry_backoff_seconds=0.0,
        client=f_client,
    )
    f_res = f_exec.execute_round([{"custom_id": "v1__dev__t1", "body": body}])
    assert attempts == 2
    assert seen_service_tier == ["flex", "flex"]
    assert f_res[0].text == "ok"

    # Prompt feedback safety block maps to refusal.
    blocked = decode_gemini_response(
        "v2__dev__t1",
        {"promptFeedback": {"blockReason": "SAFETY"}},
        DEFAULT_TIER2_PRICING["gemini-4-neon"],
    )
    assert blocked.has_refusal_field is True
    assert blocked.finish_reason == "safety"


def test_deepseek_executor_preserves_reasoning_content_and_cache_hits() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "Let me inspect AlphaMissense.",
                            "tool_calls": [
                                {
                                    "id": "call_ds_1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup_alphamissense",
                                        "arguments": '{"chrom":"chr17","pos":43094464,"ref":"A","alt":"G"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 1000,
                    "prompt_cache_hit_tokens": 800,
                    "completion_tokens": 300,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    exec_keep = OpenAICompatibleRoundExecutor(
        "deepseek",
        api_key="ds-key",
        pricing=DEFAULT_TIER2_PRICING["deepseek-flash"],
        preserve_reasoning_content=True,
        max_concurrency=1,
        client=client,
    )
    body = build_provider_request_body("deepseek", "deepseek-flash", [{"role": "user", "content": "hi"}])
    res = exec_keep.execute_round([{"custom_id": "v1__dev__t1", "body": body}])
    assert res[0].raw_assistant_message["reasoning_content"] == "Let me inspect AlphaMissense."
    assert res[0].cached_input_tokens == 800
    assert res[0].cost_usd == pytest.approx(
        estimate_turn_cost_usd(
            DEFAULT_TIER2_PRICING["deepseek-flash"],
            uncached_input_tokens=200,
            cached_input_tokens=800,
            output_tokens=300,
        )
    )

    stripped = decode_chat_completion_response(
        "v1__dev__t1",
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "x", "reasoning_content": "secret"},
                }
            ]
        },
        ProviderPricing(0.0, 0.0, 0.0),
        preserve_reasoning_content=False,
    )
    assert "reasoning_content" not in stripped.raw_assistant_message


def test_build_tier2_executor_enforces_locked_transports() -> None:
    with pytest.raises(ValueError, match="Batch API"):
        build_tier2_executor("anthropic", "claude-opus-5-5", transport="sync", api_key="k")
    with pytest.raises(ValueError, match="Batch API"):
        build_tier2_executor("openai", "gpt-6.2-sol", transport="flex", api_key="k")
    with pytest.raises(ValueError, match="batch.*flex"):
        build_tier2_executor("gemini", "gemini-4-neon", transport="sync", api_key="k")


def test_submit_classification_fallback_tool_in_runner(tmp_path: Path) -> None:
    toolbox, inp = _make_mini_toolbox(tmp_path)

    class _FakeSubmitExec:
        def __init__(self) -> None:
            self.turn = 0

        def execute_round(self, requests: list[dict[str, Any]]) -> list[BatchTurnResponse]:
            self.turn += 1
            cid = requests[0]["custom_id"]
            # Check tool is advertised and never ties p_pathogenic to classification
            tools = requests[0]["body"]["tools"]
            assert any(t["name"] == SUBMIT_CLASSIFICATION_TOOL_NAME for t in tools)
            if self.turn == 1:
                # Deliberately invalid ACMG code -> triggers 1 retry
                return [
                    BatchTurnResponse(
                        custom_id=cid,
                        text="",
                        finish_reason="tool_use",
                        tool_calls=[
                            NativeToolCall(
                                call_id="tc_bad",
                                tool=SUBMIT_CLASSIFICATION_TOOL_NAME,
                                args={
                                    "classification": "Pathogenic",
                                    "p_pathogenic": 0.25,  # incoherent allowed once valid!
                                    "acmg_codes": ["NOT_A_CODE"],
                                    "reasoning_summary": "Bad code test.",
                                },
                            )
                        ],
                    )
                ]
            return [
                BatchTurnResponse(
                    custom_id=cid,
                    text="",
                    finish_reason="tool_use",
                    tool_calls=[
                        NativeToolCall(
                            call_id="tc_ok",
                            tool=SUBMIT_CLASSIFICATION_TOOL_NAME,
                            args={
                                "classification": "Pathogenic",
                                "p_pathogenic": 0.25,  # incoherent accepted per §4.2
                                "acmg_codes": ["PM2"],
                                "reasoning_summary": "Accepted incoherent submission.",
                            },
                        )
                    ],
                )
            ]

    try:
        summary = run_tier2_batch_pass(
            inp,
            trace_path=tmp_path / "submit_tool.jsonl",
            provider="anthropic",
            model_id="claude-opus-5-5",
            pass_name="dev",
            executor=_FakeSubmitExec(),
            toolbox=toolbox,
            spend_guard=SpendGuard(spend_halt_usd=5.0),
            use_submit_classification_tool=True,
        )
    finally:
        toolbox.close()

    assert len(summary.completed_records) == 1
    rec = summary.completed_records[0]
    assert rec["valid"] is True
    assert rec["retries_used"] == 1
    assert rec["classification"] == "Pathogenic"
    assert rec["p_pathogenic"] == pytest.approx(0.25)


def test_run_tier2_split_guards_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parquet_dir = tmp_path / "parquet"
    parquet_dir.mkdir()
    traces_dir = tmp_path / "traces"
    _, inp = _make_mini_toolbox(parquet_dir)
    holdout_retest = tmp_path / "holdout" / "inputs_retest.parquet"
    holdout_retest.parent.mkdir()
    pl.read_parquet(inp).write_parquet(holdout_retest)

    # Retest refuses missing --inputs or public parquet_dir path.
    with pytest.raises(ValueError, match="requires --inputs"):
        default_inputs_and_trace(split="retest", model_id="claude-opus-5-5", parquet_dir=parquet_dir, traces_dir=traces_dir)
    with pytest.raises(ValueError, match="outside public"):
        default_inputs_and_trace(
            split="retest",
            model_id="claude-opus-5-5",
            parquet_dir=parquet_dir,
            traces_dir=traces_dir,
            inputs_override=str(inp),
        )
    in_p, tr_p, pname = default_inputs_and_trace(
        split="retest",
        model_id="claude-opus-5-5",
        parquet_dir=parquet_dir,
        traces_dir=traces_dir,
        inputs_override=str(holdout_retest),
    )
    assert in_p == holdout_retest
    assert tr_p.name == "claude-opus-5-5__pass2_retest.jsonl"
    assert pname == "pass2_retest"

    # Dry-run succeeds with 0 API calls.
    run_tier2_main(
        [
            "--preset",
            "gpt-6.2-sol",
            "--split",
            "dev",
            "--parquet-dir",
            str(parquet_dir),
            "--traces-dir",
            str(traces_dir),
            "--spend-halt-usd",
            "5.0",
            "--dry-run",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["model_id"] == "gpt-6.2-sol"
    assert out["pricing_per_mtok"]["input"] == 1.0


def test_phase2_calibration_spend_halts_run_order_and_reproducibility(tmp_path: Path) -> None:
    def _write_trace(path: Path, model_id: str, provider: str, cost_each: float, retries_first: int = 0) -> None:
        rows = []
        for i in range(20):
            rows.append(
                {
                    "variant_id": f"v{i}",
                    "model_id": model_id,
                    "provider": provider,
                    "pass_name": "dev",
                    "valid": True,
                    "classification": "VUS",
                    "p_pathogenic": 0.50,
                    "acmg_codes": ["PM2"],
                    "failure_type": None,
                    "tool_turns": 2,
                    "retries_used": retries_first if i == 0 else 0,
                    "input_tokens": 10000,
                    "cached_input_tokens": 6000,
                    "output_tokens": 2000,
                    "total_tokens": 12000,
                    "cost_usd": cost_each,
                }
            )
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    p_ds = tmp_path / "deepseek-flash__dev.jsonl"
    p_qw = tmp_path / "qwen3.8-flash__dev.jsonl"
    p_op = tmp_path / "claude-opus-5-5__dev.jsonl"
    p_sol = tmp_path / "gpt-6.2-sol__dev.jsonl"
    _write_trace(p_ds, "deepseek-flash", "deepseek", 0.01, retries_first=0)
    _write_trace(p_qw, "qwen3.8-flash", "qwen", 0.008, retries_first=1)  # 1/20 = 5% > 2%
    _write_trace(p_op, "claude-opus-5-5", "anthropic", 0.15, retries_first=0)
    _write_trace(p_sol, "gpt-6.2-sol", "openai", 0.08, retries_first=0)

    s_ds = summarize_dev_trace(p_ds)
    s_qw = summarize_dev_trace(p_qw)
    s_op = summarize_dev_trace(p_op)
    s_sol = summarize_dev_trace(p_sol)

    assert s_op.scale_factor_main == pytest.approx(238 / 20)
    assert s_op.measured_dev_cost_usd == pytest.approx(3.0)
    assert s_op.projected_main_cost_usd == pytest.approx(35.7)
    assert s_op.spend_halt_main_usd == pytest.approx(42.84)
    assert s_op.projected_retest_cost_usd == pytest.approx(6.75)
    assert s_op.token_cap_3x == 36000
    assert s_op.cache_hit_rate == pytest.approx(0.6)
    assert s_op.recommend_submit_classification_tool is False
    assert s_qw.recommend_submit_classification_tool is True

    order = plan_phase4_run_order([s_op, s_ds, s_sol, s_qw])
    assert [m["model_id"] for m in order] == [
        "qwen3.8-flash",
        "deepseek-flash",
        "gpt-6.2-sol",
        "claude-opus-5-5",
    ]

    # Seed reproducibility check (§4.3)
    p_t1_a = tmp_path / "t1_a.jsonl"
    p_t1_b = tmp_path / "t1_b.jsonl"
    _write_trace(p_t1_a, "Qwen/Qwen2.5-14B-Instruct", "vllm", 0.0)
    _write_trace(p_t1_b, "Qwen/Qwen2.5-14B-Instruct", "vllm", 0.0)
    rep = check_tier1_seed_reproducibility(p_t1_a, p_t1_b)
    assert rep.n_both_valid == 20
    assert rep.classification_agreement_rate == 1.0
    assert rep.exact_p_match_rate == 1.0
    assert rep.mean_abs_p_diff == 0.0


def test_audit_regressions_gemini_schema_empty_retry_polling_and_network_retries(tmp_path: Path) -> None:
    # 1. Gemini FunctionDeclaration.parameters must NOT contain `additionalProperties` (HTTP 400 on v1beta).
    gem_body = build_provider_request_body(
        "gemini",
        "gemini-4-neon",
        [{"role": "user", "parts": [{"text": "hi"}]}],
        use_submit_classification_tool=True,
    )
    decls = gem_body["tools"][0]["function_declarations"]
    assert len(decls) == 4
    assert all("additionalProperties" not in d["parameters"] for d in decls)

    # 2. Network errors must still retry when retry_backoff_seconds == 0.0.
    net_attempts = 0

    def net_flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal net_attempts
        net_attempts += 1
        if net_attempts == 1:
            raise httpx.ConnectError("transient socket drop", request=request)
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    ds_exec = OpenAICompatibleRoundExecutor(
        "deepseek",
        api_key="k",
        max_concurrency=1,
        max_http_retries=2,
        retry_backoff_seconds=0.0,
        client=httpx.Client(transport=httpx.MockTransport(net_flaky_handler)),
    )
    ds_res = ds_exec.execute_round(
        [{"custom_id": "v1__dev__t1", "body": build_provider_request_body("deepseek", "deepseek-flash", [])}]
    )
    assert net_attempts == 2
    assert ds_res[0].api_error is None and ds_res[0].text == "ok"

    # 3. Batch polling tolerates transient 503 during poll without abandoning the job, and logs last_batch_id.
    poll_calls = 0

    def flaky_poll_handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_calls
        if request.method == "POST" and request.url.path == "/v1/messages/batches":
            return httpx.Response(200, json={"id": "msgbatch_resilient", "processing_status": "in_progress"})
        if request.method == "GET" and request.url.path == "/v1/messages/batches/msgbatch_resilient":
            poll_calls += 1
            if poll_calls == 1:
                return httpx.Response(503, text="upstream hiccup")
            return httpx.Response(
                200,
                json={
                    "id": "msgbatch_resilient",
                    "processing_status": "ended",
                    "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_resilient/results",
                },
            )
        if request.method == "GET" and request.url.path.endswith("/results"):
            line = {
                "custom_id": "v1__dev__t1",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "role": "assistant",
                        "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": "done"}],
                        "usage": {"input_tokens": 10, "output_tokens": 5},
                    },
                },
            }
            return httpx.Response(200, text=json.dumps(line) + "\n")
        return httpx.Response(404)

    anth_exec = AnthropicBatchExecutor(
        api_key="k",
        poll_interval_seconds=0.0,
        client=httpx.Client(transport=httpx.MockTransport(flaky_poll_handler)),
    )
    anth_res = anth_exec.execute_round(
        [{"custom_id": "v1__dev__t1", "body": build_provider_request_body("anthropic", "claude-opus-5-5", [])}]
    )
    assert anth_exec.last_batch_id == "msgbatch_resilient"
    assert poll_calls == 2
    assert anth_res[0].text == "done"

    # 4. Empty Gemini assistant parts on retry never emit invalid empty `parts: []` in history.
    toolbox, inp = _make_mini_toolbox(tmp_path)
    seen_contents: list[list[dict[str, Any]]] = []

    class _EmptyThenValidGemini:
        def execute_round(self, requests: list[dict[str, Any]]) -> list[BatchTurnResponse]:
            seen_contents.append(requests[0]["body"]["contents"])
            cid = requests[0]["custom_id"]
            if len(seen_contents) == 1:
                return [
                    BatchTurnResponse(
                        custom_id=cid,
                        text="",
                        raw_assistant_message={"role": "model", "parts": []},
                        finish_reason="malformed_function_call",
                    )
                ]
            return [
                BatchTurnResponse(
                    custom_id=cid,
                    text=json.dumps(
                        {
                            "classification": "VUS",
                            "p_pathogenic": 0.5,
                            "acmg_codes": [],
                            "reasoning_summary": "Recovered.",
                        }
                    ),
                    finish_reason="stop",
                )
            ]

    try:
        summary = run_tier2_batch_pass(
            inp,
            trace_path=tmp_path / "gem_empty.jsonl",
            provider="gemini",
            model_id="gemini-4-neon",
            pass_name="dev",
            executor=_EmptyThenValidGemini(),
            toolbox=toolbox,
            spend_guard=SpendGuard(spend_halt_usd=5.0),
        )
    finally:
        toolbox.close()
    assert summary.completed_records[0]["valid"] is True
    assert all(len(m["parts"]) > 0 for m in seen_contents[1])

    # 5. Reproducibility report with 0 mutually valid variants emits strict JSON (None, never NaN).
    t_bad_a = tmp_path / "bad_a.jsonl"
    t_bad_b = tmp_path / "bad_b.jsonl"
    t_bad_a.write_text(json.dumps({"variant_id": "v1", "valid": False}) + "\n", encoding="utf-8")
    t_bad_b.write_text(json.dumps({"variant_id": "v1", "valid": False}) + "\n", encoding="utf-8")
    rep_bad = check_tier1_seed_reproducibility(t_bad_a, t_bad_b)
    assert rep_bad.mean_abs_p_diff is None
    assert rep_bad.max_abs_p_diff is None
    json.dumps({"m": rep_bad.mean_abs_p_diff}, allow_nan=False)
