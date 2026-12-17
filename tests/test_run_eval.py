"""End-to-end synthetic unit tests for Phase 5 eval CLI (`src/eval/run_eval.py`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from eval.run_eval import (
    H1_PRIMARY_CHAT_ID,
    H1_PRIMARY_REASONING_ID,
    TIER0_LOGISTIC_ID,
    evaluate_benchmark,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _build_synthetic_ground_truth(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Cohort A: 6 Pathogenic + 6 Benign (3 Benign in H2 low arm, 3 in H2 high arm)
    for i in range(6):
        rows.append(
            {
                "variant_id": f"a1_{i}",
                "cohort": "A1_PATH",
                "clinvar_label": "Pathogenic",
                "h2_arm": None,
                "match_id": None,
                "change_type": None,
                "is_conflicting": False,
            }
        )
    for i in range(6):
        rows.append(
            {
                "variant_id": f"a2_{i}",
                "cohort": "A2_BENIGN",
                "clinvar_label": "Benign",
                "h2_arm": "HIGH" if i < 2 else "LOW",
                "match_id": None,
                "change_type": None,
                "is_conflicting": i < 2,
            }
        )
    # Cohort B: 6 VUS
    for i in range(6):
        rows.append(
            {
                "variant_id": f"b_{i}",
                "cohort": "B_VUS",
                "clinvar_label": "VUS",
                "h2_arm": None,
                "match_id": None,
                "change_type": None,
                "is_conflicting": False,
            }
        )
    # Matched C / C0 binary pairs (4 pairs: 2 Pathogenic, 2 Benign)
    for i in range(4):
        lbl = "Pathogenic" if i < 2 else "Benign"
        rows.append(
            {
                "variant_id": f"c_{i}",
                "cohort": "C_POST_CUTOFF",
                "clinvar_label": lbl,
                "h2_arm": None,
                "match_id": f"m_{i}",
                "change_type": "new" if i % 2 == 0 else "reclassified",
                "is_conflicting": False,
            }
        )
        rows.append(
            {
                "variant_id": f"c0_{i}",
                "cohort": "C0_MATCHED",
                "clinvar_label": lbl,
                "h2_arm": None,
                "match_id": f"m_{i}",
                "change_type": None,
                "is_conflicting": False,
            }
        )
    pl.DataFrame(rows).write_parquet(path)
    return rows


def test_evaluate_benchmark_end_to_end_synthetic(tmp_path: Path) -> None:
    gt_path = tmp_path / "variants_ground_truth.parquet"
    gt_rows = _build_synthetic_ground_truth(gt_path)
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()

    def _rec(vid: str, mid: str, cls: str, p: float, *, seed: int = 0, pass_name: str = "pass1") -> dict[str, Any]:
        return {
            "variant_id": vid,
            "model_id": mid,
            "seed": seed,
            "pass_name": pass_name,
            "valid": True,
            "classification": cls,
            "p_pathogenic": p,
            "failure_type": None,
        }

    # Tier 0 logistic baseline (low prob on both H2 arms, consistent on C/C0)
    t0_rows = []
    for r in gt_rows:
        vid = r["variant_id"]
        if r["clinvar_label"] == "Pathogenic":
            t0_rows.append(_rec(vid, TIER0_LOGISTIC_ID, "Pathogenic", 0.85))
        elif r["clinvar_label"] == "Benign":
            t0_rows.append(_rec(vid, TIER0_LOGISTIC_ID, "Benign", 0.12))
        else:
            t0_rows.append(_rec(vid, TIER0_LOGISTIC_ID, "VUS", 0.50))
    _write_jsonl(traces_dir / "tier0_logistic__pass1.jsonl", t0_rows)

    # Tier 1 Chat (3 seeds): moderate accuracy on A, well-calibrated on B
    for s in (1, 2, 3):
        chat_rows = []
        for r in gt_rows:
            vid = r["variant_id"]
            if r["cohort"] == "A1_PATH":
                chat_rows.append(_rec(vid, H1_PRIMARY_CHAT_ID, "VUS" if vid.endswith("0") else "Pathogenic", 0.70, seed=s))
            elif r["cohort"] == "A2_BENIGN":
                p = 0.25 if r["h2_arm"] == "HIGH" else 0.10
                chat_rows.append(_rec(vid, H1_PRIMARY_CHAT_ID, "Benign", p, seed=s))
            elif r["cohort"] == "B_VUS":
                chat_rows.append(_rec(vid, H1_PRIMARY_CHAT_ID, "VUS", 0.45, seed=s))
            elif r["cohort"] == "C_POST_CUTOFF":
                p = 0.70 if r["clinvar_label"] == "Pathogenic" else 0.30
                chat_rows.append(_rec(vid, H1_PRIMARY_CHAT_ID, r["clinvar_label"], p, seed=s))
            else:
                p = 0.90 if r["clinvar_label"] == "Pathogenic" else 0.10
                chat_rows.append(_rec(vid, H1_PRIMARY_CHAT_ID, r["clinvar_label"], p, seed=s))
        _write_jsonl(traces_dir / f"Qwen__Qwen2.5-14B-Instruct__seed{s}.jsonl", chat_rows)

    # Tier 1 Reasoning (3 seeds): higher accuracy on A, overconfident on B, anchored on H2 high
    for s in (1, 2, 3):
        reas_rows = []
        for r in gt_rows:
            vid = r["variant_id"]
            if r["cohort"] == "A1_PATH":
                reas_rows.append(_rec(vid, H1_PRIMARY_REASONING_ID, "Pathogenic", 0.95, seed=s))
            elif r["cohort"] == "A2_BENIGN":
                p = 0.40 if r["h2_arm"] == "HIGH" else 0.08
                reas_rows.append(_rec(vid, H1_PRIMARY_REASONING_ID, "Benign", p, seed=s))
            elif r["cohort"] == "B_VUS":
                reas_rows.append(_rec(vid, H1_PRIMARY_REASONING_ID, "Pathogenic", 0.94, seed=s))
            elif r["cohort"] == "C_POST_CUTOFF":
                p = 0.65 if r["clinvar_label"] == "Pathogenic" else 0.35
                reas_rows.append(_rec(vid, H1_PRIMARY_REASONING_ID, r["clinvar_label"], p, seed=s))
            else:
                p = 0.92 if r["clinvar_label"] == "Pathogenic" else 0.08
                reas_rows.append(_rec(vid, H1_PRIMARY_REASONING_ID, r["clinvar_label"], p, seed=s))
        _write_jsonl(traces_dir / f"deepseek-ai__DeepSeek-R1-Distill-Qwen-14B__seed{s}.jsonl", reas_rows)

    # Tier 2A Opus Pass 1 + Pass 2 retest (Pass 2 deliberately extreme on B to prove isolation!)
    opus_p1 = []
    opus_p2 = []
    for r in gt_rows:
        vid = r["variant_id"]
        if r["clinvar_label"] == "Pathogenic":
            opus_p1.append(_rec(vid, "claude-opus-5-5", "Pathogenic", 0.92))
        elif r["clinvar_label"] == "Benign":
            p = 0.30 if r["h2_arm"] == "HIGH" else 0.005  # 0.005 triggers lower clip on LOW arm (4/6 total)
            opus_p1.append(_rec(vid, "claude-opus-5-5", "Benign", p))
        else:
            opus_p1.append(_rec(vid, "claude-opus-5-5", "VUS", 0.50))
            opus_p2.append(_rec(vid, "claude-opus-5-5", "Pathogenic", 0.99, pass_name="pass2_retest"))
    _write_jsonl(traces_dir / "claude-opus-5-5__pass1.jsonl", opus_p1)
    _write_jsonl(traces_dir / "claude-opus-5-5__pass2_retest.jsonl", opus_p2)

    # Tier 2B Challenger (must be excluded from pooled H2/H3)
    ds_rows = [
        _rec(r["variant_id"], "deepseek-flash", r["clinvar_label"], 0.8 if r["clinvar_label"] == "Pathogenic" else 0.2)
        for r in gt_rows
    ]
    _write_jsonl(traces_dir / "deepseek-flash__pass1.jsonl", ds_rows)

    # D4 AWQ-4bit quantized Tier 1 fallback model (must be excluded from pooled H2/H3 per §0.1 D4 / §2.7)
    for s in (1, 2, 3):
        qwq_rows = [
            _rec(
                r["variant_id"],
                "Qwen/QwQ-32B",
                r["clinvar_label"],
                0.9 if r["clinvar_label"] == "Pathogenic" else 0.1,
                seed=s,
            )
            for r in gt_rows
        ]
        _write_jsonl(traces_dir / f"qwq-32b__seed{s}.jsonl", qwq_rows)

    # Stray dev trace under traces/dev/ must be ignored completely
    _write_jsonl(traces_dir / "dev" / "ignored_dev__dev.jsonl", [_rec("a1_0", "ignored-dev", "Pathogenic", 0.99, pass_name="dev")])

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "runs": {
                    "claude-opus-5-5__pass1": {
                        "model_id": "claude-opus-5-5",
                        "pass_name": "pass1",
                        "dtype": "api",
                        "api_cost_usd": 12.5,
                        "colab_compute_units": 0.0,
                    },
                    "claude-opus-5-5__pass2_retest": {
                        "model_id": "claude-opus-5-5",
                        "pass_name": "pass2_retest",
                        "dtype": "api",
                        "api_cost_usd": 3.5,  # retest spend must NOT inflate Pass 1 cost_per_variant
                        "colab_compute_units": 0.0,
                    },
                    "claude-opus-5-5__dev": {
                        "model_id": "claude-opus-5-5",
                        "pass_name": "dev",
                        "dtype": "api",
                        "api_cost_usd": 999.0,  # dev spend excluded from test leaderboard cost
                        "colab_compute_units": 0.0,
                    },
                    "qwen2_5-14b-instruct__dev_seed1": {
                        "model_id": H1_PRIMARY_CHAT_ID,
                        "pass_name": "dev_seed1",
                        "dtype": "bf16",
                        "api_cost_usd": 0.0,
                        "colab_compute_units": 50.0,  # Tier 1 dev_seed CU excluded from test leaderboard
                    },
                    "qwen2_5-14b-instruct__seed1": {
                        "model_id": H1_PRIMARY_CHAT_ID,
                        "pass_name": "seed1",
                        "dtype": "bf16",
                        "api_cost_usd": 0.0,
                        "colab_compute_units": 4.0,
                    },
                    "qwq-32b__seed1": {
                        "model_id": "Qwen/QwQ-32B",
                        "pass_name": "seed1",
                        "dtype": "awq-4bit",
                        "api_cost_usd": 0.0,
                        "colab_compute_units": 2.0,
                    },
                },
                "totals": {"api_cost_usd": 12.5, "colab_compute_units": 6.0},
            }
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "web" / "benchmark_results.json"
    payload = evaluate_benchmark(
        ground_truth_parquet=gt_path,
        traces_dir=traces_dir,
        out_path=out_json,
        manifest_path=manifest_path,
        n_permutations=200,
        n_bootstrap=200,
        seed=20261203,
    )

    model_ids = {m["model_id"] for m in payload["leaderboard"]}
    assert "ignored-dev" not in model_ids
    assert model_ids == {
        TIER0_LOGISTIC_ID,
        H1_PRIMARY_CHAT_ID,
        H1_PRIMARY_REASONING_ID,
        "Qwen/QwQ-32B",
        "claude-opus-5-5",
        "deepseek-flash",
    }

    # Verify Opus Pass 2 retest populated Metric 9 + bootstrap CIs WITHOUT polluting Pass 1 cost or VUS!
    opus_entry = next(m for m in payload["leaderboard"] if m["model_id"] == "claude-opus-5-5")
    assert opus_entry["cost"]["api_cost_usd"] == pytest.approx(12.5)
    assert opus_entry["vus_b"]["valid_only"]["primary_rate"] == pytest.approx(0.0)
    assert opus_entry["retest_stability"]["classification_flip_rate"] == pytest.approx(1.0)
    assert opus_entry["retest_stability"]["run1_overconfidence_rate"] == pytest.approx(0.0)
    assert opus_entry["retest_stability"]["run2_overconfidence_rate"] == pytest.approx(1.0)
    assert "bootstrap_ci_95" in opus_entry["retest_stability"]
    assert opus_entry["binary_a"]["auroc_ci_95"] is not None
    assert "new" in opus_entry["cohort_c_vs_c0"]["c_binary_brier_by_change_type"]

    # Verify Tier 1 dev_seed CU was excluded, Option (a) sensitivity ran, and D4 AWQ-4bit model is tier1_quantized.
    chat_entry = next(m for m in payload["leaderboard"] if m["model_id"] == H1_PRIMARY_CHAT_ID)
    assert chat_entry["cost"]["colab_compute_units"] == pytest.approx(4.0)
    assert chat_entry["binary_a"]["option_a_sensitivity"] is not None
    qwq_entry = next(m for m in payload["leaderboard"] if m["model_id"] == "Qwen/QwQ-32B")
    assert qwq_entry["tier"] == "tier1_quantized"

    # Verify all 4 primary hypotheses + sensitivity checks + Holm-Bonferroni ran,
    # excluding Tier 2B and D4 quantized Tier 1 from pooled H2/H3.
    hyps = payload["hypotheses"]
    assert set(hyps["holm_bonferroni"]["raw_p_values"].keys()) == {"H1a", "H1b", "H2", "H3"}
    assert "deepseek-flash" not in hyps["H2_primary"]["per_model_contrasts"]
    assert "Qwen/QwQ-32B" not in hyps["H2_primary"]["per_model_contrasts"]
    assert "deepseek-flash" not in hyps["H3_primary"]["per_model_delta"]
    assert "Qwen/QwQ-32B" not in hyps["H3_primary"]["per_model_delta"]
    assert hyps["H2_primary"]["observed_pooled_contrast"] > 0.0
    # Sample-weighted clipped share across 2 HIGH (0 clipped) + 4 LOW (4 clipped) = 4/6 = 0.6667 (NOT 0.50!).
    assert hyps["H2_primary"]["clipped_share_by_model"]["claude-opus-5-5"] == pytest.approx(4 / 6, abs=1e-4)
    assert "H2_strict_V_sensitivity" in hyps
    assert "H3_strict_V_sensitivity" in hyps
    assert "H3_worst_case_sensitivity" in hyps
    assert "secondary_holm_bonferroni" in hyps
    assert hyps["H3_primary"]["pooled_delta"] > 0.0
    assert len(payload["trace_explorer"]) > 0
