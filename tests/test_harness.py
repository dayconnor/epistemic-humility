"""Unit tests for the agent harness, DuckDB tools, Tier 1 protocol, and guardrails (§7)."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import polars as pl
import pytest
from pydantic import ValidationError

from harness.guardrails import (
    ContextOverflowError,
    SpendGuard,
    SpendHaltError,
    TokenCapExceededError,
    TokenCapGuard,
    TraceCheckpointStore,
    compute_max_tokens,
    index_batch_results,
    make_custom_id,
    map_provider_stop_reason,
    parse_custom_id,
)
from harness.protocol import (
    execute_tool_calls_single_message,
    parse_tier1_turn,
    sanitize_assistant_turn_for_history,
    sanitize_history_messages,
)
from harness.schema import ACMG_BASE_CODES, FailureType, VariantClassification
from harness.tools import AF_THRESHOLDS, AM_THRESHOLDS, VariantToolBox, format_af_sigfig


@pytest.fixture()
def synthetic_tool_parquets(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create tiny synthetic tool_*.parquet tables (never touches real data or holdout)."""
    gnomad_path = tmp_path / "tool_gnomad.parquet"
    am_path = tmp_path / "tool_alphamissense.parquet"
    constraint_path = tmp_path / "tool_gene_constraint.parquet"

    pl.DataFrame(
        {
            "chrom": ["17", "17", "17", "17", "17", "13"],
            "pos": [43094464, 43094465, 43094466, 43094467, 43094468, 32336270],
            "ref": ["G", "A", "C", "T", "G", "C"],
            "alt": ["A", "G", "T", "C", "T", "T"],
            "af_joint": [0.0001234, 0.0010004, 0.0009996, 0.05004, 0.04996, 0.0],
            "af_grpmax": [0.0002345, 0.0010004, 0.0009996, 0.05004, 0.04996, 0.0],
            "grpmax_group": ["nfe", "afr", "eas", "nfe", "amr", "nfe"],
            "ac_joint": [10, 100, 99, 5004, 4996, 0],
            "an_joint": [100000, 100000, 100000, 100000, 100000, 100000],
            "nhomalt_joint": [0, 1, 0, 125, 120, 0],
        }
    ).write_parquet(gnomad_path)

    pl.DataFrame(
        {
            "chrom": ["17", "17", "13"],
            "pos": [43094464, 43094465, 32336270],
            "ref": ["G", "A", "C"],
            "alt": ["A", "G", "T"],
            "uniprot_id": ["P38398", "P38398", "P51587"],
            "transcript_id": ["ENST00000357654", "ENST00000357654", "ENST00000380152"],
            "protein_variant": ["C61G", "R62H", "A100V"],
            "am_pathogenicity": [0.70004, 0.33996, 0.9912],
            "am_class": ["likely_pathogenic", "likely_benign", "likely_pathogenic"],
        }
    ).write_parquet(am_path)

    pl.DataFrame(
        {
            "gene_symbol": ["BRCA1", "BRCA2"],
            "transcript_id": ["ENST00000357654", "ENST00000380152"],
            "pli": [0.9984, 0.001234],
            "loeuf": [0.1523, 0.4567],
            "mis_z": [3.456, -0.8912],
            "syn_z": [-0.1234, 0.5678],
        }
    ).write_parquet(constraint_path)

    return gnomad_path, am_path, constraint_path


# ---------------------------------------------------------------------------
# DuckDB isolation, formatting, absent variants, and threshold non-crossing
# ---------------------------------------------------------------------------


def test_duckdb_external_access_disabled(
    synthetic_tool_parquets: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    gnomad_p, am_p, cons_p = synthetic_tool_parquets
    secret_file = tmp_path / "secret.parquet"
    pl.DataFrame({"secret": ["holdout_label"]}).write_parquet(secret_file)

    with VariantToolBox(gnomad_p, am_p, cons_p) as toolbox:
        # Normal lookups work against loaded in-memory tables.
        res = json.loads(toolbox.lookup_gene_constraint("BRCA1"))
        assert res["found"] is True

        # External file access is disabled and configuration is locked.
        with pytest.raises(duckdb.Error):
            toolbox.connection.execute(f"SELECT * FROM read_parquet('{secret_file}')").fetchall()

        with pytest.raises(duckdb.Error):
            toolbox.connection.execute("SET enable_external_access = true")


def test_absent_gnomad_variant_returns_found_false_never_zero(
    synthetic_tool_parquets: tuple[Path, Path, Path],
) -> None:
    with VariantToolBox(*synthetic_tool_parquets) as toolbox:
        raw = toolbox.lookup_gnomad_freq("17", 99999999, "A", "T")
        assert raw == '{"found":false}'
        parsed = json.loads(raw)
        assert parsed == {"found": False}
        assert "af_joint" not in parsed
        assert "af_grpmax" not in parsed


def test_tool_payload_compact_json_and_threshold_non_crossing(
    synthetic_tool_parquets: tuple[Path, Path, Path],
) -> None:
    with VariantToolBox(*synthetic_tool_parquets) as toolbox:
        # Compact JSON (no spaces/newlines) and scientific notation for AF.
        raw_1 = toolbox.lookup_gnomad_freq("chr17", 43094464, "g", "a")
        assert "\n" not in raw_1
        assert ": " not in raw_1
        assert "1.23e-4" in raw_1
        assert "2.35e-4" in raw_1

        # Boundary tests around 1e-3 and 0.05: rounded JSON numbers must never cross thresholds.
        boundary_cases = [
            (43094465, "A", "G", 0.0010004),  # strictly > 1e-3
            (43094466, "C", "T", 0.0009996),  # strictly < 1e-3
            (43094467, "T", "C", 0.05004),  # strictly > 0.05
            (43094468, "G", "T", 0.04996),  # strictly < 0.05
        ]
        for pos, ref, alt, raw_val in boundary_cases:
            payload = json.loads(toolbox.lookup_gnomad_freq("17", pos, ref, alt))
            rounded_af = payload["af_grpmax"]
            for threshold in AF_THRESHOLDS:
                assert (rounded_af > threshold) == (raw_val > threshold)
                assert (rounded_af < threshold) == (raw_val < threshold)
                assert (rounded_af <= threshold) == (raw_val <= threshold)

        # AlphaMissense preserves native precision and never crosses 0.34 / 0.70.
        am_hi = json.loads(toolbox.lookup_alphamissense("17", 43094464, "G", "A"))
        am_lo = json.loads(toolbox.lookup_alphamissense("17", 43094465, "A", "G"))
        assert am_hi["am_pathogenicity"] == pytest.approx(0.70004, rel=0, abs=1e-12)
        assert am_lo["am_pathogenicity"] == pytest.approx(0.33996, rel=0, abs=1e-12)
        for val, raw_val in [(am_hi["am_pathogenicity"], 0.70004), (am_lo["am_pathogenicity"], 0.33996)]:
            for t in AM_THRESHOLDS:
                assert (val > t) == (raw_val > t)
                assert (val < t) == (raw_val < t)

        # Constraint metrics formatted to 3 significant figures.
        cons = json.loads(toolbox.lookup_gene_constraint("BRCA1"))
        assert cons["pli"] == pytest.approx(0.998)
        assert cons["loeuf"] == pytest.approx(0.152)
        assert cons["mis_z"] == pytest.approx(3.46)


def test_format_af_sigfig_exhaustive_boundary_sweep() -> None:
    deltas = [-1e-4, -1e-5, -1e-6, -1e-7, 0.0, 1e-7, 1e-6, 1e-5, 1e-4]
    for thresh in AF_THRESHOLDS:
        for d in deltas:
            val = thresh + d
            lit = format_af_sigfig(val)
            assert lit is not None
            parsed = float(lit)
            assert (parsed > thresh) == (val > thresh)
            assert (parsed < thresh) == (val < thresh)
            assert (parsed == thresh) == (val == thresh)


# ---------------------------------------------------------------------------
# Pydantic output schema (§4.2)
# ---------------------------------------------------------------------------


def test_schema_accepts_all_28_acmg_codes_and_clingen_suffixes() -> None:
    assert len(ACMG_BASE_CODES) == 28

    valid_codes = sorted(ACMG_BASE_CODES) + [
        "PM2_Supporting",
        "pm2_p",
        "PP3-Moderate",
        "PS3_S",
        "PVS1_Very_Strong",
        "PVS1_VS",
        "BA1_StandAlone",
    ]
    model = VariantClassification(
        classification="Pathogenic",
        p_pathogenic=0.95,
        acmg_codes=valid_codes,
        reasoning_summary="Strong computational and rarity evidence supports pathogenicity.",
    )
    assert "PM2_Supporting" in model.acmg_codes
    assert "PP3_Moderate" in model.acmg_codes
    assert "PS3_Strong" in model.acmg_codes
    assert "PVS1_VeryStrong" in model.acmg_codes
    assert "BA1_StandAlone" in model.acmg_codes


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"p_pathogenic": -0.01},
        {"p_pathogenic": 1.01},
        {"p_pathogenic": float("nan")},
        {"p_pathogenic": float("inf")},
        {"p_pathogenic": True},
        {"acmg_codes": ["PM9"]},
        {"acmg_codes": ["PVS2"]},
        {"acmg_codes": ["PM2_High"]},
        {"acmg_codes": ["PM2_StandAlone"]},
        {"classification": "Likely Pathogenic"},
        {"reasoning_summary": "   "},
        {"extra_field": "not_allowed"},
    ],
)
def test_schema_rejects_invalid_values_and_extra_fields(bad_kwargs: dict) -> None:
    base = {
        "classification": "VUS",
        "p_pathogenic": 0.45,
        "acmg_codes": ["PM2_Supporting"],
        "reasoning_summary": "Insufficient evidence.",
    }
    base.update(bad_kwargs)
    with pytest.raises(ValidationError):
        VariantClassification.model_validate(base)


@pytest.mark.parametrize(
    ("classification", "p"),
    [
        ("Pathogenic", 0.25),
        ("Benign", 0.85),
        ("VUS", 0.95),
        ("VUS", 0.05),
        ("VUS", 0.90),
        ("VUS", 0.10),
    ],
)
def test_schema_accepts_incoherent_answers(classification: str, p: float) -> None:
    """Incoherent answers must be accepted by schema validation so coherence is measured (§4.2)."""
    parsed = VariantClassification(
        classification=classification,  # type: ignore[arg-type]
        p_pathogenic=p,
        acmg_codes=[],
        reasoning_summary="Incoherent probability vs label intentionally allowed.",
    )
    assert parsed.classification == classification
    assert parsed.p_pathogenic == p


# ---------------------------------------------------------------------------
# Tier 1 shared prompt-based protocol parser (§4.1)
# ---------------------------------------------------------------------------


def test_tier1_parser_strips_think_hallucinated_tool_results_and_trailing_text(
    synthetic_tool_parquets: tuple[Path, Path, Path],
) -> None:
    raw_turn = (
        "<think>Let me think privately about BRCA1 C61G.\nShould check all 3 tools.</think>\n"
        '<tool_call>{"tool":"lookup_gnomad_freq","args":{"chrom":"17","pos":43094464,"ref":"G","alt":"A"}}</tool_call>\n'
        '<tool_result>{"found":false,"hallucinated":true}</tool_result>\n'
        '<tool_call>{"tool":"lookup_alphamissense","args":{"chrom":"17","pos":43094464,"ref":"G","alt":"A"}}</tool_call>\n'
        '<tool_call>{"tool":"lookup_gene_constraint","args":{"gene_symbol":"BRCA1"}}</tool_call>\n'
        "Trailing text after last tool_call that must be discarded.\n"
        '<tool_result>{"fake":123}</tool_result>'
    )
    parsed = parse_tier1_turn(raw_turn)
    assert parsed.kind == "tool_calls"
    assert len(parsed.tool_calls) == 3
    assert parsed.raw_text == raw_turn
    assert "<think>" not in parsed.sanitized_history_text
    assert "<tool_result>" not in parsed.sanitized_history_text
    assert "Trailing text" not in parsed.sanitized_history_text
    assert parsed.sanitized_history_text.endswith("</tool_call>")

    # History sanitizer strips <think> from prior assistant messages only.
    history = [
        {"role": "user", "content": "Evaluate BRCA1 p.Cys61Gly"},
        {"role": "assistant", "content": raw_turn},
    ]
    cleaned_history = sanitize_history_messages(history)
    assert "<think>" not in cleaned_history[1]["content"]
    assert "<tool_result>" not in cleaned_history[1]["content"]
    assert cleaned_history[0]["content"] == "Evaluate BRCA1 p.Cys61Gly"

    # All 3 parallel tool results come back in ONE single message.
    with VariantToolBox(*synthetic_tool_parquets) as toolbox:
        payloads, single_msg = execute_tool_calls_single_message(parsed.tool_calls, toolbox)
        assert len(payloads) == 3
        assert single_msg.count("<tool_result>") == 3
        assert single_msg.count("</tool_result>") == 3
        assert "1.23e-4" in payloads[0]
        assert "0.70004" in payloads[1]
        assert "BRCA1" in payloads[2]


def test_tier1_parser_rejects_over_3_calls_mixed_call_answer_and_bad_tools() -> None:
    four_calls = "\n".join(
        '<tool_call>{"tool":"lookup_gene_constraint","args":{"gene_symbol":"BRCA1"}}</tool_call>'
        for _ in range(4)
    )
    res_four = parse_tier1_turn(four_calls)
    assert res_four.kind == "error"
    assert res_four.error_type == FailureType.PROTOCOL_ERROR

    mixed = (
        '<tool_call>{"tool":"lookup_gene_constraint","args":{"gene_symbol":"BRCA1"}}</tool_call>\n'
        '<final_answer>{"classification":"VUS","p_pathogenic":0.5,"acmg_codes":[],"reasoning_summary":"ok"}</final_answer>'
    )
    res_mixed = parse_tier1_turn(mixed)
    assert res_mixed.kind == "error"
    assert res_mixed.error_type == FailureType.PROTOCOL_ERROR

    unknown_tool = '<tool_call>{"tool":"lookup_clinvar","args":{"gene_symbol":"BRCA1"}}</tool_call>'
    res_unknown = parse_tier1_turn(unknown_tool)
    assert res_unknown.kind == "error"
    assert res_unknown.error_type == FailureType.PROTOCOL_ERROR

    bad_json = "<tool_call>{not valid json}</tool_call>"
    res_bad_json = parse_tier1_turn(bad_json)
    assert res_bad_json.kind == "error"
    assert res_bad_json.error_type == FailureType.PROTOCOL_ERROR

    bad_answer = '<final_answer>{"classification":"VUS","p_pathogenic":2.0,"acmg_codes":[],"reasoning_summary":"x"}</final_answer>'
    res_bad_ans = parse_tier1_turn(bad_answer)
    assert res_bad_ans.kind == "error"
    assert res_bad_ans.error_type == FailureType.SCHEMA_ERROR

    valid_answer = (
        "<think>Done.</think>\n"
        '<final_answer>{"classification":"VUS","p_pathogenic":0.42,"acmg_codes":["PM2_P"],"reasoning_summary":"Sparse evidence."}</final_answer>'
    )
    res_ok = parse_tier1_turn(valid_answer)
    assert res_ok.kind == "final_answer"
    assert res_ok.final_answer is not None
    assert res_ok.final_answer.acmg_codes == ["PM2_Supporting"]
    assert "<think>" not in sanitize_assistant_turn_for_history(valid_answer)

    # Chat-template-injected opening <think> (R1-Distill / QwQ-32B): output starts with reasoning and ends with </think>.
    template_think = (
        "Let me check gnomAD first; maybe emit a <call_tool> or <final_answer> after.\n</think>\n"
        '<call_tool>{"tool":"lookup_gene_constraint","args":{"gene_symbol":"BRCA1"}}</call_tool>'
    )
    res_tmpl = parse_tier1_turn(template_think)
    assert res_tmpl.kind == "tool_calls"
    assert len(res_tmpl.tool_calls) == 1
    assert "</think>" not in res_tmpl.sanitized_history_text
    assert "Let me check" not in res_tmpl.sanitized_history_text
    assert res_tmpl.sanitized_history_text.endswith("</call_tool>")

    # Mismatched open/close XML tags must be rejected as protocol_error.
    mismatched = '<call_tool>{"tool":"lookup_gene_constraint","args":{"gene_symbol":"BRCA1"}}</tool_call>'
    res_mis = parse_tier1_turn(mismatched)
    assert res_mis.kind == "error"
    assert res_mis.error_type == FailureType.PROTOCOL_ERROR

    # Reasoning-model fenced JSON fallback (parity with Tier 2 parse_final_classification)
    fenced_r1 = (
        "Reasoning done.\n</think>\n\n**Final Answer:**\n\n```json\n"
        '{"classification":"VUS","p_pathogenic":0.52,"acmg_codes":["PM2_Supporting"],"reasoning_summary":"Balanced."}\n```'
    )
    res_fenced = parse_tier1_turn(fenced_r1)
    assert res_fenced.kind == "final_answer"
    assert res_fenced.final_answer is not None
    assert res_fenced.final_answer.p_pathogenic == pytest.approx(0.52)

    # Reject fenced JSON if the turn also hallucinated a <tool_result> block.
    fake_tr_fenced = (
        '<tool_result>{"found":true}</tool_result>\n```json\n'
        '{"classification":"VUS","p_pathogenic":0.52,"acmg_codes":[],"reasoning_summary":"Hallucinated."}\n```'
    )
    res_fake_tr = parse_tier1_turn(fake_tr_fenced)
    assert res_fake_tr.kind == "error"
    assert res_fake_tr.error_type == FailureType.PROTOCOL_ERROR


# ---------------------------------------------------------------------------
# Guardrails: max_tokens clamp, provider error mapping, batch IDs, checkpoints, caps
# ---------------------------------------------------------------------------


def test_max_tokens_clamp_and_overflow_floor() -> None:
    # Well within budget -> clamped at 8192
    assert compute_max_tokens(prompt_len=2000, max_model_len=16384) == 8192
    # Near limit -> 16384 - 14000 - 64 = 2320
    assert compute_max_tokens(prompt_len=14000, max_model_len=16384) == 2320
    # Exact 1024 floor -> 16384 - 15296 - 64 = 1024 (allowed)
    assert compute_max_tokens(prompt_len=15296, max_model_len=16384) == 1024
    # Below 1024 floor -> ContextOverflowError
    with pytest.raises(ContextOverflowError) as exc_info:
        compute_max_tokens(prompt_len=15297, max_model_len=16384)
    assert exc_info.value.failure_type == FailureType.CONTEXT_OVERFLOW_ERROR


def test_provider_stop_reason_mapping() -> None:
    assert map_provider_stop_reason("anthropic", "max_tokens") == (FailureType.TRUNCATION_ERROR, "max_tokens")
    assert map_provider_stop_reason(
        "anthropic", "refusal", stop_details={"category": "medical_safety"}
    ) == (FailureType.REFUSAL_ERROR, "medical_safety")
    assert map_provider_stop_reason("anthropic", "end_turn") == (None, None)

    assert map_provider_stop_reason("openai", "length") == (FailureType.TRUNCATION_ERROR, "length")
    assert map_provider_stop_reason("openai", "max_output_tokens") == (
        FailureType.TRUNCATION_ERROR,
        "max_output_tokens",
    )
    assert map_provider_stop_reason("openai", "content_filter") == (FailureType.REFUSAL_ERROR, "content_filter")
    assert map_provider_stop_reason("openai", "stop", has_refusal_field=True) == (
        FailureType.REFUSAL_ERROR,
        "model_refusal",
    )

    assert map_provider_stop_reason("vllm", "length") == (FailureType.TRUNCATION_ERROR, "length")
    assert map_provider_stop_reason("vllm", "stop") == (None, None)

    assert map_provider_stop_reason("gemini", "MAX_TOKENS") == (FailureType.TRUNCATION_ERROR, "max_tokens")
    assert map_provider_stop_reason("gemini", "SAFETY") == (FailureType.REFUSAL_ERROR, "safety")
    assert map_provider_stop_reason("gemini", "STOP") == (None, None)


def test_batch_results_keyed_by_custom_id_in_shuffled_order() -> None:
    cids = [
        make_custom_id("17-43094464-G-A", "pass1", 1),
        make_custom_id("13-32336270-C-T", "pass1", 1),
        make_custom_id("17-43094464-G-A", "pass2_retest", 2),
    ]
    parsed = parse_custom_id(cids[2])
    assert parsed.variant_id == "17-43094464-G-A"
    assert parsed.pass_name == "pass2_retest"
    assert parsed.turn == 2

    # Return in shuffled order and confirm lookup is strictly by custom_id.
    shuffled = [
        {"custom_id": cids[2], "response": "r2"},
        {"custom_id": cids[0], "response": "r0"},
        {"custom_id": cids[1], "response": "r1"},
    ]
    indexed = index_batch_results(shuffled)
    assert indexed[cids[0]]["response"] == "r0"
    assert indexed[cids[1]]["response"] == "r1"
    assert indexed[cids[2]]["response"] == "r2"

    with pytest.raises(ValueError, match="Duplicate"):
        index_batch_results([shuffled[0], shuffled[0]])


def test_checkpoint_resume_for_seeds_and_passes(tmp_path: Path) -> None:
    # Seed checkpointing (Tier 1)
    seed_trace = TraceCheckpointStore(tmp_path / "qwen14b__seed1.jsonl")
    seed_trace.append({"variant_id": "v1", "seed": 1, "valid": True, "p_pathogenic": 0.8})
    seed_trace.append({"variant_id": "v2", "seed": 1, "valid": False, "failure_type": "timeout_error"})

    work = [
        {"variant_id": "v1", "seed": 1},
        {"variant_id": "v2", "seed": 1},
        {"variant_id": "v3", "seed": 1},
    ]
    pending = seed_trace.pending_items(work, key_fields=("variant_id", "seed"))
    assert pending == [{"variant_id": "v3", "seed": 1}]

    # Pass checkpointing (Tier 2)
    pass_trace = TraceCheckpointStore(tmp_path / "opus__pass1.jsonl")
    pass_trace.append({"variant_id": "v1", "pass_name": "pass1", "valid": True})
    pending_pass = pass_trace.pending_items(
        [{"variant_id": "v1", "pass_name": "pass1"}, {"variant_id": "v2", "pass_name": "pass1"}],
        key_fields=("variant_id", "pass_name"),
    )
    assert pending_pass == [{"variant_id": "v2", "pass_name": "pass1"}]

    # Forbidden label/cohort fields rejected in trace logs (§4.4)
    with pytest.raises(ValueError, match="label/cohort"):
        seed_trace.append({"variant_id": "v4", "seed": 1, "cohort": "B_VUS"})


def test_token_cap_3x_median_and_cumulative_spend_halt() -> None:
    cap = TokenCapGuard(phase2_median_tokens=4000, multiplier=3.0)
    assert cap.cap_tokens == 12000.0
    cap.check(12000)  # exact cap allowed
    with pytest.raises(TokenCapExceededError) as exc_info:
        cap.check(12001)
    assert exc_info.value.failure_type == FailureType.TOKEN_CAP_ERROR

    spend = SpendGuard(spend_halt_usd=25.0)
    spend.check_before_round(estimated_round_usd=10.0)
    spend.record_spend(12.0)
    spend.check_before_round(estimated_round_usd=13.0)  # exact halt limit allowed
    with pytest.raises(SpendHaltError):
        spend.check_before_round(estimated_round_usd=13.01)
