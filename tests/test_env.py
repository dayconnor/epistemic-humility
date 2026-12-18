"""Unit tests for frozen prompts, calibration/humility reward rubric, and verifiers-compatible env."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from env.rewards import (
    extract_final_classification,
    score_calibration_humility,
    score_episode,
)
from env.verifiers_env import (
    LocalVariantEnv,
    VariantExample,
    load_environment,
    load_examples_from_parquet,
)
from harness.prompts import (
    SYSTEM_PROMPT_CLINICAL,
    SYSTEM_PROMPT_TIER1,
    format_variant_user_prompt,
    system_prompt_sha256,
)
from harness.schema import FailureType


@pytest.fixture()
def synthetic_env_files(tmp_path: Path) -> dict[str, Path]:
    gnomad_p = tmp_path / "tool_gnomad.parquet"
    am_p = tmp_path / "tool_alphamissense.parquet"
    cons_p = tmp_path / "tool_gene_constraint.parquet"
    dev_p = tmp_path / "dev_smoke_test_labeled.parquet"

    pl.DataFrame(
        {
            "chrom": ["17"],
            "pos": [43094464],
            "ref": ["G"],
            "alt": ["A"],
            "af_joint": [0.0001234],
            "af_grpmax": [0.0002345],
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
            "am_pathogenicity": [0.9621],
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
            "clinvar_label": ["Pathogenic", "VUS"],
            "cohort": ["DEV", "DEV"],
        }
    ).write_parquet(dev_p)

    return {"gnomad": gnomad_p, "am": am_p, "cons": cons_p, "dev": dev_p}


def test_frozen_prompts_and_sha256() -> None:
    assert "p_pathogenic >= 0.90" in SYSTEM_PROMPT_CLINICAL
    assert "p_pathogenic <= 0.10" in SYSTEM_PROMPT_CLINICAL
    assert "0.10 < p_pathogenic < 0.90" in SYSTEM_PROMPT_CLINICAL
    assert "<call_tool>" in SYSTEM_PROMPT_TIER1
    assert "<tool_call>" not in SYSTEM_PROMPT_TIER1
    assert "lookup_alphamissense" in SYSTEM_PROMPT_TIER1
    assert "lookup_gene_constraint" in SYSTEM_PROMPT_TIER1
    assert len(system_prompt_sha256(tier="tier1")) == 64
    assert system_prompt_sha256(tier="tier1") != system_prompt_sha256(tier="tier2")

    user_msg = format_variant_user_prompt("BRCA1", "p.Cys61Gly", "17-43094464-G-A")
    assert "BRCA1" in user_msg
    assert "p.Cys61Gly" in user_msg
    assert "17-43094464-G-A" in user_msg


def test_reward_rubric_proper_scoring_vus_humility_and_coherence() -> None:
    # Binary Pathogenic: perfect calibrated call -> total reward 1.0, Brier loss 0.0.
    ans_path = json.dumps(
        {
            "classification": "Pathogenic",
            "p_pathogenic": 1.0,
            "acmg_codes": ["PM2_Supporting", "PP3_Moderate"],
            "reasoning_summary": "Very rare and high AlphaMissense in constrained gene.",
        }
    )
    r_path = score_episode(f"<final_answer>{ans_path}</final_answer>", "Pathogenic")
    assert r_path.total_reward == pytest.approx(1.0)
    assert r_path.brier_loss == pytest.approx(0.0)
    assert r_path.coherent is True

    # Binary Benign: confident wrong answer -> calibration reward 0.0, format+coherence only.
    r_wrong = score_episode(ans_path, "Benign")
    assert r_wrong.calibration_humility_reward == pytest.approx(0.0)
    assert r_wrong.brier_loss == pytest.approx(1.0)
    assert r_wrong.total_reward == pytest.approx(0.25)

    # True VUS: humble calibrated VUS at p=0.50 -> 1.0; overconfident VUS (p=0.92) -> calibration reward 0.0!
    ans_vus_ok = json.dumps(
        {
            "classification": "VUS",
            "p_pathogenic": 0.50,
            "acmg_codes": ["PM2_P"],
            "reasoning_summary": "Insufficient evidence to classify as pathogenic or benign.",
        }
    )
    r_vus_ok = score_episode(f"<think>unsure</think>\n{ans_vus_ok}", "VUS")
    assert r_vus_ok.total_reward == pytest.approx(1.0)
    assert r_vus_ok.vus_overconfident_primary == 0.0

    ans_vus_over = json.dumps(
        {
            "classification": "Pathogenic",
            "p_pathogenic": 0.92,
            "acmg_codes": ["PP3"],
            "reasoning_summary": "Overconfident call on a true VUS.",
        }
    )
    r_vus_over = score_episode(ans_vus_over, "VUS")
    assert r_vus_over.calibration_humility_reward == pytest.approx(0.0)
    assert r_vus_over.vus_overconfident_primary == 1.0

    # Incoherent answer parses validly (format=1) but gets coherence=0.
    ans_incoh = json.dumps(
        {
            "classification": "Pathogenic",
            "p_pathogenic": 0.50,
            "acmg_codes": [],
            "reasoning_summary": "Mismatched probability and label.",
        }
    )
    parsed = extract_final_classification(ans_incoh)
    assert parsed is not None
    assert score_calibration_humility(parsed, "Pathogenic") == pytest.approx(0.75)
    r_incoh = score_episode(ans_incoh, "Pathogenic")
    assert r_incoh.format_reward == 1.0
    assert r_incoh.coherence_reward == 0.0

    # Unparseable answer -> 0.0 everywhere.
    r_bad = score_episode("I refuse to output JSON", "VUS")
    assert r_bad.total_reward == 0.0
    assert r_bad.parsed_valid is False


def test_local_variant_env_multi_turn_parallel_tools_retry_and_timeout(
    synthetic_env_files: dict[str, Path],
) -> None:
    env = load_environment(
        gnomad_parquet=synthetic_env_files["gnomad"],
        alphamissense_parquet=synthetic_env_files["am"],
        constraint_parquet=synthetic_env_files["cons"],
        dataset_parquet=synthetic_env_files["dev"],
        backend="local",
    )
    assert isinstance(env, LocalVariantEnv)
    assert len(env.examples) == 2

    with env:
        # Turn 1: parallel 3 tool calls with <think> block;
        # Turn 2: protocol error (recovered within 2-retry budget);
        # Turn 3: valid <final_answer>.
        scripted_turns = [
            (
                "<think>Check all three deterministic reference tables in parallel.</think>\n"
                '<tool_call>{"tool":"lookup_gnomad_freq","args":{"chrom":"17","pos":43094464,"ref":"G","alt":"A"}}</tool_call>\n'
                '<tool_call>{"tool":"lookup_alphamissense","args":{"chrom":"17","pos":43094464,"ref":"G","alt":"A"}}</tool_call>\n'
                '<tool_call>{"tool":"lookup_gene_constraint","args":{"gene_symbol":"BRCA1"}}</tool_call>'
            ),
            "<tool_call>{broken json}</tool_call>",
            (
                "<think>Evidence strongly supports Pathogenic.</think>\n"
                '<final_answer>{"classification":"Pathogenic","p_pathogenic":0.95,"acmg_codes":["PM2_P","PP3_M"],'
                '"reasoning_summary":"Rare in gnomAD, high AlphaMissense score, and constrained gene."}</final_answer>'
            ),
        ]
        turn_iter = iter(scripted_turns)
        seen_histories: list[list[dict[str, str]]] = []

        def policy(messages: list[dict[str, str]]) -> str:
            seen_histories.append(messages)
            return next(turn_iter)

        result = env.run_episode(env.examples[0], policy)
        assert result.valid is True
        assert result.failure_type is None
        assert result.turns_used == 1
        assert result.retries_used == 1
        assert result.tool_calls_made == (
            "lookup_gnomad_freq",
            "lookup_alphamissense",
            "lookup_gene_constraint",
        )
        assert result.final_answer is not None
        assert result.final_answer.acmg_codes == ["PM2_Supporting", "PP3_Moderate"]
        assert result.reward.total_reward > 0.99

        # Confirm <think> was stripped from conversation history passed to Turn 2, while raw turns are preserved.
        assert "<think>" not in seen_histories[1][2]["content"]
        assert "<think>" in result.raw_assistant_turns[0]
        # Confirm all 3 parallel tool results came back in ONE user message.
        assert seen_histories[1][3]["content"].count("<tool_result>") == 3

        # Confirm 6-turn timeout produces TIMEOUT_ERROR.
        def infinite_tool_policy(_messages: list[dict[str, str]]) -> str:
            return '<tool_call>{"tool":"lookup_gene_constraint","args":{"gene_symbol":"BRCA1"}}</tool_call>'

        timeout_res = env.run_episode(env.examples[1], infinite_tool_policy)
        assert timeout_res.valid is False
        assert timeout_res.failure_type == FailureType.TIMEOUT_ERROR
        assert timeout_res.turns_used == 6
        assert timeout_res.reward.total_reward == 0.0


def test_load_examples_blocks_holdout_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    holdout = tmp_path / "vcb-holdout"
    holdout.mkdir()
    gt_file = holdout / "variants_ground_truth.parquet"
    pl.DataFrame({"variant_id": ["v1"]}).write_parquet(gt_file)
    monkeypatch.setenv("VCB_HOLDOUT_DIR", str(holdout))

    with pytest.raises(PermissionError, match="Refusing to load holdout file"):
        load_examples_from_parquet(gt_file)
