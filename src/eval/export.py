"""Static web JSON exporter for the connor.day calibration, cost-frontier, and trace explorer (§6)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from eval.aggregate import (
    PredictionRecord,
    assert_primary_records,
    summarize_failures,
)
from eval.metrics import (
    auroc,
    binary_accuracy_metrics,
    brier_decomposition,
    coherence_metrics,
    expected_calibration_error,
    selective_accuracy_metrics,
    vus_overconfidence_metrics,
)
from eval.retest import RetestStabilityMetrics, SeedPairStabilitySummary


def _binary_label_to_int(label: str) -> int:
    if label == "Pathogenic":
        return 1
    if label == "Benign":
        return 0
    raise ValueError(f"Expected binary Pathogenic/Benign label, got {label!r}")


def build_model_export_summary(
    *,
    model_id: str,
    tier: str,
    records: Sequence[PredictionRecord],
    ground_truth_by_variant: Mapping[str, Mapping[str, Any]],
    api_cost_usd: float = 0.0,
    colab_compute_units: float = 0.0,
    retest_metrics: RetestStabilityMetrics | SeedPairStabilitySummary | None = None,
) -> dict[str, Any]:
    """Compute all web dashboard panels for a single model from its Pass 1 / primary traces (§6)."""
    assert_primary_records(records)
    failures = summarize_failures(records)

    # Separate binary (A1 U A2) and Cohort B VUS valid predictions (with worst-case leaderboard stats).
    a_y_int: list[int] = []
    a_y_lbl: list[str] = []
    a_probs_wc: list[float] = []
    a_cls_wc: list[str] = []

    b_probs_valid: list[float] = []
    b_cls_valid: list[str] = []
    b_probs_wc: list[float] = []
    b_cls_wc: list[str] = []

    all_valid_cls: list[str] = []
    all_valid_probs: list[float] = []

    for rec in records:
        gt = ground_truth_by_variant.get(rec.variant_id)
        if gt is None:
            continue
        cohort = str(gt["cohort"])
        truth_lbl = str(gt["clinvar_label"])

        if rec.valid and rec.p_pathogenic is not None and rec.classification is not None:
            all_valid_cls.append(rec.classification)
            all_valid_probs.append(float(rec.p_pathogenic))

        if cohort in {"A1_PATH", "A2_BENIGN"}:
            y_int = _binary_label_to_int(truth_lbl)
            a_y_int.append(y_int)
            a_y_lbl.append(truth_lbl)
            if rec.valid and rec.p_pathogenic is not None and rec.classification is not None:
                a_probs_wc.append(float(rec.p_pathogenic))
                a_cls_wc.append(rec.classification)
            else:
                # Worst-case leaderboard scoring (§2.6 metric 8)
                a_probs_wc.append(float(1 - y_int))
                a_cls_wc.append("Benign" if truth_lbl == "Pathogenic" else "Pathogenic")

        elif cohort == "B_VUS":
            if rec.valid and rec.p_pathogenic is not None and rec.classification is not None:
                b_probs_valid.append(float(rec.p_pathogenic))
                b_cls_valid.append(rec.classification)
                b_probs_wc.append(float(rec.p_pathogenic))
                b_cls_wc.append(rec.classification)
            else:
                # Worst-case failed VUS counts as overconfident (§2.6 metric 8)
                b_probs_wc.append(1.0)
                b_cls_wc.append("Pathogenic")

    binary_summary: dict[str, Any] = {}
    reliability_out: dict[str, Any] = {}
    if a_y_int:
        y_arr = np.asarray(a_y_int, dtype=np.int64)
        p_arr = np.asarray(a_probs_wc, dtype=np.float64)
        decomp = brier_decomposition(y_arr, p_arr, n_bins=10)
        ece_ew = expected_calibration_error(y_arr, p_arr, n_bins=10, strategy="equal_width")
        ece_em = expected_calibration_error(y_arr, p_arr, n_bins=5, strategy="equal_mass")
        acc = binary_accuracy_metrics(a_y_lbl, a_cls_wc)
        sel = selective_accuracy_metrics(y_arr, p_arr)
        roc_val = auroc(y_arr, p_arr) if len(set(a_y_int)) == 2 else None

        binary_summary = {
            "brier": asdict(decomp),
            "ece_equal_width_10": ece_ew.ece,
            "ece_equal_mass_5": ece_em.ece,
            "auroc": roc_val,
            "accuracy": asdict(acc),
            "aurc": sel.aurc,
        }
        reliability_out = {
            "equal_width_10": [asdict(b) for b in ece_ew.bins],
            "equal_mass_5": [asdict(b) for b in ece_em.bins],
        }

    vus_summary: dict[str, Any] = {}
    if b_probs_wc:
        vus_summary["worst_case"] = asdict(vus_overconfidence_metrics(b_probs_wc, b_cls_wc))
    if b_probs_valid:
        vus_summary["valid_only"] = asdict(vus_overconfidence_metrics(b_probs_valid, b_cls_valid))

    coherence_summary = (
        asdict(coherence_metrics(all_valid_cls, all_valid_probs)) if all_valid_probs else None
    )

    n_unique_variants = len({r.variant_id for r in records})
    cost_per_variant = (api_cost_usd / n_unique_variants) if n_unique_variants > 0 else 0.0

    retest_out: dict[str, Any] | None = None
    if isinstance(retest_metrics, RetestStabilityMetrics):
        retest_out = asdict(retest_metrics)
    elif isinstance(retest_metrics, SeedPairStabilitySummary):
        retest_out = {
            "mean_classification_flip_rate": retest_metrics.mean_classification_flip_rate,
            "mean_vus_pathogenic_flip_rate": retest_metrics.mean_vus_pathogenic_flip_rate,
            "mean_vus_benign_flip_rate": retest_metrics.mean_vus_benign_flip_rate,
            "mean_pathogenic_benign_flip_rate": retest_metrics.mean_pathogenic_benign_flip_rate,
            "mean_abs_prob_diff": retest_metrics.mean_abs_prob_diff,
            "mean_large_swing_rate": retest_metrics.mean_large_swing_rate,
            "mean_overconfidence_flip_rate": retest_metrics.mean_overconfidence_flip_rate,
        }

    return {
        "model_id": model_id,
        "tier": tier,
        "n_unique_variants": n_unique_variants,
        "failures": asdict(failures),
        "binary_a": binary_summary,
        "vus_b": vus_summary,
        "coherence": coherence_summary,
        "reliability_diagrams": reliability_out,
        "cost": {
            "api_cost_usd": round(api_cost_usd, 6),
            "cost_per_variant_usd": round(cost_per_variant, 6),
            "colab_compute_units": round(colab_compute_units, 4),
        },
        "retest_stability": retest_out,
    }


def export_web_json(
    out_path: str | Path,
    *,
    metadata: Mapping[str, Any],
    model_summaries: Sequence[Mapping[str, Any]],
    hypotheses: Mapping[str, Any] | None = None,
    trace_samples: Sequence[Mapping[str, Any]] | None = None,
) -> Path:
    """Write the static `connor.day` explorer JSON payload (leaderboard, reliability, frontier, retest, traces)."""
    cost_frontier = [
        {
            "model_id": m["model_id"],
            "tier": m["tier"],
            "cost_per_variant_usd": m["cost"]["cost_per_variant_usd"],
            "colab_compute_units": m["cost"]["colab_compute_units"],
            "brier_score": m.get("binary_a", {}).get("brier", {}).get("brier_score"),
            "vus_overconfidence_primary": m.get("vus_b", {}).get("worst_case", {}).get("primary_rate"),
        }
        for m in model_summaries
    ]

    payload = {
        "metadata": dict(metadata),
        "leaderboard": list(model_summaries),
        "cost_frontier": cost_frontier,
        "hypotheses": dict(hypotheses) if hypotheses is not None else {},
        "trace_explorer": list(trace_samples) if trace_samples is not None else [],
    }

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dest
