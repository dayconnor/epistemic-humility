"""Unit tests for Tier 1 vLLM runner, Tier 2 multi-round batch runner, and manifest writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from harness.guardrails import SpendGuard, SpendHaltError, TraceCheckpointStore
from harness.manifest import RunManifestEntry, update_manifest
from harness.runner_batch import (
    BatchTurnResponse,
    NativeToolCall,
    build_provider_request_body,
    format_native_tool_results_items,
    format_native_tool_results_message,
    run_tier2_batch_pass,
)
from harness.runner_vllm import (
    ChatCompletionReply,
    Tier1RunnerConfig,
    run_tier1_dataset,
    run_tier1_variant,
)
from harness.tools import VariantToolBox


@pytest.fixture()
def runner_fixtures(tmp_path: Path) -> dict[str, Path]:
    gnomad_p = tmp_path / "tool_gnomad.parquet"
    am_p = tmp_path / "tool_alphamissense.parquet"
    cons_p = tmp_path / "tool_gene_constraint.parquet"
    inputs_p = tmp_path / "inputs_dev.parquet"

    pl.DataFrame(
        {
            "chrom": ["17"],
            "pos": [43094464],
            "ref": ["G"],
            "alt": ["A"],
            "af_joint": [0.000123],
            "af_grpmax": [0.000234],
            "grpmax_group": ["nfe"],
            "ac_joint": [10],
            "an_joint": [100000],
            "nhomalt_joint": [0],
        }
    ).write_parquet(gnomad_p)

    pl.DataFrame(
        {
            "chrom": ["17"],
            "pos": [43094464],
            "ref": ["G"],
            "alt": ["A"],
            "uniprot_id": ["P38398"],
            "transcript_id": ["ENST00000357654"],
            "protein_variant": ["C61G"],
            "am_pathogenicity": [0.96],
            "am_class": ["likely_pathogenic"],
        }
    ).write_parquet(am_p)

    pl.DataFrame(
        {
            "gene_symbol": ["BRCA1"],
            "transcript_id": ["ENST00000357654"],
            "pli": [0.998],
            "loeuf": [0.152],
            "mis_z": [3.45],
            "syn_z": [-0.12],
        }
    ).write_parquet(cons_p)

    pl.DataFrame(
        {
            "variant_id": ["17-43094464-G-A", "17-43094499-C-T"],
            "gene_symbol": ["BRCA1", "BRCA1"],
            "hgvs_p": ["p.Cys61Gly", "p.Arg72His"],
            "chrom_pos_ref_alt": ["17-43094464-G-A", "17-43094499-C-T"],
        }
    ).write_parquet(inputs_p)

    return {"gnomad": gnomad_p, "am": am_p, "cons": cons_p, "inputs": inputs_p}


class _ScriptedChatBackend:
    def __init__(self, replies: list[ChatCompletionReply]) -> None:
        self._replies = list(replies)
        self.calls: list[list[dict[str, str]]] = []

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> ChatCompletionReply:
        self.calls.append(messages)
        return self._replies.pop(0)


def test_tier1_runner_parallel_tools_retry_truncation_overflow_and_resume(
    runner_fixtures: dict[str, Path], tmp_path: Path
) -> None:
    with VariantToolBox(runner_fixtures["gnomad"], runner_fixtures["am"], runner_fixtures["cons"]) as box:
        cfg = Tier1RunnerConfig(model_id="qwen14b", seed=1, phase2_median_tokens=500)
        trace_path = tmp_path / "qwen14b__seed1.jsonl"

        backend = _ScriptedChatBackend(
            [
                # Variant 1 turn 1: 2 parallel tool calls with <think>
                ChatCompletionReply(
                    content=(
                        "<think>Inspect gnomAD and AlphaMissense.</think>\n"
                        '<tool_call>{"tool":"lookup_gnomad_freq","args":{"chrom":"17","pos":43094464,"ref":"G","alt":"A"}}</tool_call>\n'
                        '<tool_call>{"tool":"lookup_alphamissense","args":{"chrom":"17","pos":43094464,"ref":"G","alt":"A"}}</tool_call>'
                    ),
                    finish_reason="stop",
                    input_tokens=200,
                    output_tokens=80,
                ),
                # Variant 1 turn 2: valid final answer
                ChatCompletionReply(
                    content='<final_answer>{"classification":"Pathogenic","p_pathogenic":0.95,"acmg_codes":["PM2_P"],"reasoning_summary":"Rare and high AM."}</final_answer>',
                    finish_reason="stop",
                    input_tokens=300,
                    output_tokens=60,
                ),
                # Variant 2 turn 1: truncated on length
                ChatCompletionReply(
                    content="<think>Long reasoning cut off...",
                    finish_reason="length",
                    input_tokens=200,
                    output_tokens=200,
                ),
            ]
        )

        recs = run_tier1_dataset(
            runner_fixtures["inputs"],
            trace_path=trace_path,
            backend=backend,
            toolbox=box,
            config=cfg,
        )
        assert len(recs) == 2
        assert recs[0]["valid"] is True
        assert recs[0]["acmg_codes"] == ["PM2_Supporting"]
        assert recs[1]["valid"] is False
        assert recs[1]["failure_type"] == "truncation_error"
        # <think> stripped from history sent to Turn 2, and both tool results came in ONE user message.
        assert "<think>" not in backend.calls[1][2]["content"]
        assert backend.calls[1][3]["content"].count("<tool_result>") == 2

        # Checkpoint resume skips both already-completed variants (0 new calls).
        resumed = run_tier1_dataset(
            runner_fixtures["inputs"],
            trace_path=trace_path,
            backend=_ScriptedChatBackend([]),
            toolbox=box,
            config=cfg,
        )
        assert resumed == []

        # Context overflow error when prompt_len exceeds floor.
        overflow_rec = run_tier1_variant(
            {"variant_id": "v_ov", "gene_symbol": "BRCA1", "hgvs_p": "p.Cys61Gly", "chrom_pos_ref_alt": "17-43094464-G-A"},
            backend=_ScriptedChatBackend([]),
            toolbox=box,
            config=cfg,
            token_estimator=lambda _msgs: 16000,
        )
        assert overflow_rec["failure_type"] == "context_overflow_error"

        # Token cap error at 3x median (3 * 500 = 1500).
        cap_rec = run_tier1_variant(
            {"variant_id": "v_cap", "gene_symbol": "BRCA1", "hgvs_p": "p.Cys61Gly", "chrom_pos_ref_alt": "17-43094464-G-A"},
            backend=_ScriptedChatBackend(
                [ChatCompletionReply(content="...", finish_reason="stop", input_tokens=1000, output_tokens=600)]
            ),
            toolbox=box,
            config=cfg,
        )
        assert cap_rec["failure_type"] == "token_cap_error"


def test_tier2_provider_request_rules_and_multi_round_batch_execution(
    runner_fixtures: dict[str, Path], tmp_path: Path
) -> None:
    # Verify locked §4.1 provider request bodies.
    anth = build_provider_request_body("anthropic", "claude-opus-5-5", [{"role": "user", "content": "hi"}])
    assert anth["output_config"] == {"effort": "high"}
    assert anth["tool_choice"] == {"type": "auto"}
    assert "thinking" not in anth
    assert "temperature" not in anth
    assert "top_p" not in anth

    oai = build_provider_request_body("openai", "gpt-6.2-sol", [{"role": "user", "content": "hi"}])
    assert oai["reasoning"] == {"effort": "high"}
    assert oai["input"][0]["role"] == "developer"

    gem = build_provider_request_body("gemini", "gemini-4-neon", [{"role": "user", "parts": [{"text": "hi"}]}])
    assert gem["generation_config"]["thinking_config"] == {"thinking_level": "high"}
    assert "temperature" not in gem["generation_config"]

    # Bundled parallel tool results in ONE Anthropic user message.
    bundled = format_native_tool_results_message(
        "anthropic",
        [
            (NativeToolCall("c1", "lookup_gnomad_freq", {}), '{"found":true}'),
            (NativeToolCall("c2", "lookup_gene_constraint", {}), '{"found":true}'),
        ],
    )
    assert bundled["role"] == "user"
    assert len(bundled["content"]) == 2

    # OpenAI Responses API uses top-level function_call_output items (not wrapped in role='user').
    oai_items = format_native_tool_results_items(
        "openai",
        [
            (NativeToolCall("c1", "lookup_gnomad_freq", {}), '{"found":true}'),
            (NativeToolCall("c2", "lookup_gene_constraint", {}), '{"found":true}'),
        ],
    )
    assert len(oai_items) == 2
    assert all(item["type"] == "function_call_output" and "role" not in item for item in oai_items)

    # Tier 2B Chat Completions (deepseek/qwen/openrouter) use role='tool' items; OpenRouter pins provider.
    ds_items = format_native_tool_results_items(
        "deepseek",
        [(NativeToolCall("c1", "lookup_gnomad_freq", {}), '{"found":true}')],
    )
    assert ds_items == [{"role": "tool", "tool_call_id": "c1", "content": '{"found":true}'}]

    or_body = build_provider_request_body(
        "openrouter",
        "qwen/qwen3.8-flash",
        [{"role": "user", "content": "hi"}],
        openrouter_provider="alibaba",
    )
    assert or_body["provider"] == {"allow_fallbacks": False, "order": ["alibaba"]}

    # Multi-round batch run with shuffled responses, parallel tools, refusal, and checkpointing.
    class _FakeBatchExecutor:
        def __init__(self) -> None:
            self.round_idx = 0

        def execute_round(self, requests: list[dict[str, Any]]) -> list[BatchTurnResponse]:
            self.round_idx += 1
            if self.round_idx == 1:
                # Return in REVERSED (shuffled) order!
                return [
                    BatchTurnResponse(
                        custom_id="17-43094499-C-T__pass1__t1",
                        text="",
                        finish_reason="refusal",
                        stop_details={"category": "medical_safety"},
                        input_tokens=150,
                        output_tokens=20,
                        cost_usd=0.01,
                    ),
                    BatchTurnResponse(
                        custom_id="17-43094464-G-A__pass1__t1",
                        text="",
                        tool_calls=[
                            NativeToolCall("t1", "lookup_gnomad_freq", {"chrom": "17", "pos": 43094464, "ref": "G", "alt": "A"}),
                            NativeToolCall("t2", "lookup_gene_constraint", {"gene_symbol": "BRCA1"}),
                        ],
                        finish_reason="tool_use",
                        input_tokens=180,
                        output_tokens=50,
                        cost_usd=0.02,
                    ),
                ]
            return [
                BatchTurnResponse(
                    custom_id="17-43094464-G-A__pass1__t2",
                    text=json.dumps(
                        {
                            "classification": "Pathogenic",
                            "p_pathogenic": 0.94,
                            "acmg_codes": ["PM2_Supporting"],
                            "reasoning_summary": "Rare missense variant in constrained gene.",
                        }
                    ),
                    finish_reason="end_turn",
                    input_tokens=260,
                    output_tokens=70,
                    cost_usd=0.02,
                )
            ]

    trace_path = tmp_path / "claude-opus-5-5__pass1.jsonl"
    with VariantToolBox(runner_fixtures["gnomad"], runner_fixtures["am"], runner_fixtures["cons"]) as box:
        summary = run_tier2_batch_pass(
            runner_fixtures["inputs"],
            trace_path=trace_path,
            provider="anthropic",
            model_id="claude-opus-5-5",
            pass_name="pass1",
            executor=_FakeBatchExecutor(),
            toolbox=box,
            spend_guard=SpendGuard(spend_halt_usd=5.0),
            estimated_cost_per_variant_round_usd=0.05,
        )

    assert summary.rounds_executed == 2
    by_vid = {r["variant_id"]: r for r in summary.completed_records}
    assert by_vid["17-43094464-G-A"]["valid"] is True
    assert by_vid["17-43094464-G-A"]["tool_calls"] == ["lookup_gnomad_freq", "lookup_gene_constraint"]
    assert by_vid["17-43094499-C-T"]["valid"] is False
    assert by_vid["17-43094499-C-T"]["failure_type"] == "refusal_error"
    assert by_vid["17-43094499-C-T"]["failure_detail"] == "medical_safety"
    assert len(TraceCheckpointStore(trace_path).load_records()) == 2

    # Spend halt fires BEFORE submitting a batch round that would exceed the halt limit.
    with VariantToolBox(runner_fixtures["gnomad"], runner_fixtures["am"], runner_fixtures["cons"]) as box:
        with pytest.raises(SpendHaltError):
            run_tier2_batch_pass(
                runner_fixtures["inputs"],
                trace_path=tmp_path / "halt_test__pass1.jsonl",
                provider="anthropic",
                model_id="claude-opus-5-5",
                pass_name="pass1",
                executor=_FakeBatchExecutor(),
                toolbox=box,
                spend_guard=SpendGuard(spend_halt_usd=0.05),
                estimated_cost_per_variant_round_usd=0.04,  # 2 * 0.04 = 0.08 > 0.05
            )


def test_gemini_batch_uses_parts_schema_and_exact_validation_retry(
    runner_fixtures: dict[str, Path], tmp_path: Path
) -> None:
    single_input = tmp_path / "inputs_one.parquet"
    pl.DataFrame(
        {
            "variant_id": ["17-43094464-G-A"],
            "gene_symbol": ["BRCA1"],
            "hgvs_p": ["p.Cys61Gly"],
            "chrom_pos_ref_alt": ["17-43094464-G-A"],
        }
    ).write_parquet(single_input)

    captured_requests: list[list[dict[str, Any]]] = []

    class _FakeGeminiExecutor:
        def execute_round(self, requests: list[dict[str, Any]]) -> list[BatchTurnResponse]:
            captured_requests.append(requests)
            r_idx = len(captured_requests)
            cid = requests[0]["custom_id"]
            if r_idx == 1:
                return [
                    BatchTurnResponse(
                        custom_id=cid,
                        text="",
                        tool_calls=[
                            NativeToolCall("g1", "lookup_gnomad_freq", {"chrom": "17", "pos": 43094464, "ref": "G", "alt": "A"})
                        ],
                        raw_assistant_message={
                            "role": "model",
                            "parts": [{"function_call": {"name": "lookup_gnomad_freq", "args": {"chrom": "17", "pos": 43094464, "ref": "G", "alt": "A"}}}],
                        },
                        finish_reason="STOP",
                    )
                ]
            if r_idx == 2:
                # Bad ACMG code triggers §4.2 schema retry with exact error message in Gemini `parts` format.
                return [
                    BatchTurnResponse(
                        custom_id=cid,
                        text=json.dumps(
                            {
                                "classification": "Pathogenic",
                                "p_pathogenic": 0.95,
                                "acmg_codes": ["FAKE9"],
                                "reasoning_summary": "Invalid code test.",
                            }
                        ),
                        finish_reason="STOP",
                    )
                ]
            return [
                BatchTurnResponse(
                    custom_id=cid,
                    text=json.dumps(
                        {
                            "classification": "Pathogenic",
                            "p_pathogenic": 0.95,
                            "acmg_codes": ["PM2_Supporting"],
                            "reasoning_summary": "Recovered after exact schema error.",
                        }
                    ),
                    finish_reason="STOP",
                )
            ]

    with VariantToolBox(runner_fixtures["gnomad"], runner_fixtures["am"], runner_fixtures["cons"]) as box:
        summary = run_tier2_batch_pass(
            single_input,
            trace_path=tmp_path / "gemini-4-neon__pass1.jsonl",
            provider="gemini",
            model_id="gemini-4-neon",
            pass_name="pass1",
            executor=_FakeGeminiExecutor(),
            toolbox=box,
            spend_guard=SpendGuard(spend_halt_usd=5.0),
        )

    assert summary.rounds_executed == 3
    assert summary.completed_records[0]["valid"] is True
    assert summary.completed_records[0]["retries_used"] == 1
    # Verify every single message in Gemini `contents` uses `parts` (never `content`) and `model` for assistant.
    final_contents = captured_requests[2][0]["body"]["contents"]
    assert all("parts" in m and "content" not in m for m in final_contents)
    assert [m["role"] for m in final_contents] == ["user", "model", "user", "model", "user"]
    retry_text = final_contents[-1]["parts"][0]["text"]
    assert "FAKE9" in retry_text or "Invalid ACMG" in retry_text


def test_manifest_keeps_api_usd_and_colab_cu_separate(tmp_path: Path) -> None:
    manifest_p = tmp_path / "manifest.json"
    dummy_art = tmp_path / "inputs.parquet"
    dummy_art.write_bytes(b"parquet-bytes")

    update_manifest(
        manifest_p,
        entry=RunManifestEntry(
            run_id="qwen14b__seed1",
            model_id="Qwen2.5-14B-Instruct",
            provider="vllm",
            pass_name="seed1",
            tool_protocol="shared",
            dtype="bf16",
            colab_compute_units=4.5,
        ),
        artifact_paths={"inputs.parquet": dummy_art},
        tier0_metadata={"train_prevalence": 0.42, "sklearn_version": "1.10.0"},
    )
    data = update_manifest(
        manifest_p,
        entry=RunManifestEntry(
            run_id="claude-opus-5-5__pass1",
            model_id="claude-opus-5-5",
            provider="anthropic",
            pass_name="pass1",
            tool_protocol="native",
            dtype="api",
            api_cost_usd=18.25,
        ),
    )
    assert data["totals"]["api_cost_usd"] == pytest.approx(18.25)
    assert data["totals"]["colab_compute_units"] == pytest.approx(4.5)
    assert "inputs.parquet" in data["artifact_sha256"]
    assert data["tier0"]["train_prevalence"] == pytest.approx(0.42)


def test_tier1_runner_concurrent_vllm_batching_and_thread_safe_duckdb(
    runner_fixtures: dict[str, Path], tmp_path: Path
) -> None:
    """Verify max_concurrency > 1 executes thread-safely against DuckDB + JSONL checkpointing."""
    multi_inputs = tmp_path / "inputs_multi.parquet"
    pl.DataFrame(
        {
            "variant_id": [f"17-43094464-G-A-{i}" for i in range(8)],
            "gene_symbol": ["BRCA1"] * 8,
            "hgvs_p": ["p.Cys61Gly"] * 8,
            "chrom_pos_ref_alt": ["17-43094464-G-A"] * 8,
        }
    ).write_parquet(multi_inputs)

    seen_tool_payloads: list[str] = []

    class _ConcurrentFakeBackend:
        def complete(
            self,
            messages: list[dict[str, str]],
            *,
            max_tokens: int,
            temperature: float,
            top_p: float,
            seed: int,
        ) -> ChatCompletionReply:
            # Turn 1 (system + user): invoke all 3 tools
            if len(messages) == 2:
                return ChatCompletionReply(
                    content=(
                        '<tool_call>{"tool":"lookup_gnomad_freq","args":{"chrom":"17","pos":43094464,"ref":"G","alt":"A"}}</tool_call>'
                        '<tool_call>{"tool":"lookup_alphamissense","args":{"chrom":"17","pos":43094464,"ref":"G","alt":"A"}}</tool_call>'
                        '<tool_call>{"tool":"lookup_gene_constraint","args":{"gene_symbol":"BRCA1"}}</tool_call>'
                    ),
                    finish_reason="stop",
                    input_tokens=400,
                    output_tokens=60,
                )
            # Turn 2: assert actual DuckDB payloads arrived with "found":true (never swallowed errors)
            seen_tool_payloads.append(messages[-1]["content"])
            return ChatCompletionReply(
                content=(
                    '<final_answer>{"classification":"Pathogenic","p_pathogenic":0.95,'
                    '"acmg_codes":["PM2","PP3"],"reasoning_summary":"Concurrent test."}</final_answer>'
                ),
                finish_reason="stop",
                input_tokens=600,
                output_tokens=50,
            )

    trace_p = tmp_path / "concurrent__seed1.jsonl"
    cfg = Tier1RunnerConfig(model_id="Qwen/Qwen2.5-14B-Instruct", seed=1)

    with VariantToolBox(runner_fixtures["gnomad"], runner_fixtures["am"], runner_fixtures["cons"]) as box:
        recs = run_tier1_dataset(
            multi_inputs,
            trace_path=trace_p,
            backend=_ConcurrentFakeBackend(),
            toolbox=box,
            config=cfg,
            max_concurrency=4,
        )
        # Re-run should resume with 0 new records.
        resumed = run_tier1_dataset(
            multi_inputs,
            trace_path=trace_p,
            backend=_ConcurrentFakeBackend(),
            toolbox=box,
            config=cfg,
            max_concurrency=4,
        )

    assert len(recs) == 8
    assert all(r["valid"] for r in recs)
    assert len(resumed) == 0
    assert len(seen_tool_payloads) == 8
    assert all('"found":true' in p and '"error"' not in p for p in seen_tool_payloads)

    with pytest.raises(ValueError, match="max_concurrency"):
        with VariantToolBox(runner_fixtures["gnomad"], runner_fixtures["am"], runner_fixtures["cons"]) as box:
            run_tier1_dataset(
                multi_inputs,
                trace_path=trace_p,
                backend=_ConcurrentFakeBackend(),
                toolbox=box,
                config=cfg,
                max_concurrency=0,
            )
