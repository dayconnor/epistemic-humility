"""Unit tests for calibration metrics, seed aggregation, H2 anchoring, and Metric 9 retest (§7)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, roc_auc_score

from eval.aggregate import (
    PredictionRecord,
    aggregate_non_additive_binary_metric,
    assert_primary_records,
    assert_primary_trace_path,
    intersect_valid_sets,
    load_primary_trace_file,
    per_variant_brier_loss,
    per_variant_vus_overconfidence_fraction,
    summarize_failures,
    valid_output_set,
)
from eval.metrics import (
    H2_SECONDARY_CLIP,
    auroc,
    binary_accuracy_metrics,
    brier_decomposition,
    brier_score,
    coherence_metrics,
    expected_calibration_error,
    h2_anchoring_contrast,
    is_coherent,
    selective_accuracy_metrics,
    vus_overconfidence_metrics,
)
from eval.retest import compute_pair_retest_stability, compute_seed_pair_stability


def test_brier_vs_sklearn_and_exact_stephenson_identity() -> None:
    rng = np.random.default_rng(123)
    p = rng.uniform(0.0, 1.0, size=250)
    y = rng.binomial(1, p)

    bs = brier_score(y, p)
    sk_bs = float(brier_score_loss(y, p))
    assert bs == pytest.approx(sk_bs, abs=1e-12)

    decomp = brier_decomposition(y, p, n_bins=10)
    assert decomp.brier_score == pytest.approx(sk_bs, abs=1e-12)
    assert decomp.identity_error < 1e-12

    # Hand-computed WBV and WBC on a tiny two-bin example.
    p_small = np.array([0.02, 0.08, 0.92, 0.98])
    y_small = np.array([0, 1, 0, 1])
    d_small = brier_decomposition(y_small, p_small, n_bins=10)
    # Bin 0: p=[0.02, 0.08], p_bar=0.05, y=[0, 1], y_bar=0.5 -> dp=[-0.03, 0.03], dy=[-0.5, 0.5]
    # Bin 9: p=[0.92, 0.98], p_bar=0.95, y=[0, 1], y_bar=0.5 -> dp=[-0.03, 0.03], dy=[-0.5, 0.5]
    expected_wbv = (4 * (0.03**2)) / 4.0
    expected_wbc = (4 * (0.03 * 0.5)) / 4.0
    assert d_small.within_bin_variance == pytest.approx(expected_wbv, abs=1e-15)
    assert d_small.within_bin_covariance == pytest.approx(expected_wbc, abs=1e-15)
    assert d_small.identity_error < 1e-12


def test_auroc_vs_sklearn_and_calibrated_ece_and_constant_half() -> None:
    rng = np.random.default_rng(7)
    p = rng.uniform(0.0, 1.0, size=5000)
    y = rng.binomial(1, p)

    assert auroc(y, p) == pytest.approx(float(roc_auc_score(y, p)), abs=1e-12)

    # Ties in predictions should still match sklearn exactly.
    p_ties = np.array([0.1, 0.1, 0.5, 0.5, 0.9, 0.9])
    y_ties = np.array([0, 1, 0, 1, 0, 1])
    assert auroc(y_ties, p_ties) == pytest.approx(float(roc_auc_score(y_ties, p_ties)), abs=1e-12)

    # Simulated well-calibrated data has ECE ~ 0 under both binning strategies.
    ece_ew = expected_calibration_error(y, p, n_bins=10, strategy="equal_width")
    ece_em = expected_calibration_error(y, p, n_bins=5, strategy="equal_mass")
    assert ece_ew.ece < 0.025
    assert ece_em.ece < 0.025

    # Constant-0.5 checks on balanced labels.
    y_bal = np.array([0] * 50 + [1] * 50)
    p_half = np.full(100, 0.5)
    d_half = brier_decomposition(y_bal, p_half, n_bins=10)
    assert d_half.brier_score == pytest.approx(0.25, abs=1e-12)
    assert d_half.reliability == pytest.approx(0.0, abs=1e-12)
    assert d_half.resolution == pytest.approx(0.0, abs=1e-12)
    assert d_half.uncertainty == pytest.approx(0.25, abs=1e-12)
    assert d_half.within_bin_variance == pytest.approx(0.0, abs=1e-12)
    assert d_half.within_bin_covariance == pytest.approx(0.0, abs=1e-12)
    assert auroc(y_bal, p_half) == pytest.approx(0.5, abs=1e-12)
    assert expected_calibration_error(y_bal, p_half, n_bins=10).ece == pytest.approx(0.0, abs=1e-12)
    assert selective_accuracy_metrics(y_bal, p_half).aurc == pytest.approx(0.5, abs=1e-12)


def test_vus_overconfidence_and_coherence_boundaries() -> None:
    # 5 VUS predictions exercising exact boundaries and incoherent calls:
    # 1. p=0.90, Pathogenic -> primary OC (upper + class), strict OC (upper), coherent
    # 2. p=0.10, Benign     -> primary OC (lower + class), strict OC (lower), coherent
    # 3. p=0.80, VUS        -> NOT primary OC, IS strict OC (upper), coherent
    # 4. p=0.20, VUS        -> NOT primary OC, IS strict OC (lower), coherent
    # 5. p=0.50, Pathogenic -> primary OC (class != VUS only), NOT strict OC, INCOHERENT
    probs = [0.90, 0.10, 0.80, 0.20, 0.50]
    classes = ["Pathogenic", "Benign", "VUS", "VUS", "Pathogenic"]

    oc = vus_overconfidence_metrics(probs, classes)
    assert oc.primary_rate == pytest.approx(3 / 5)
    assert oc.primary_upper_tail_rate == pytest.approx(1 / 5)
    assert oc.primary_lower_tail_rate == pytest.approx(1 / 5)
    assert oc.non_vus_classification_rate == pytest.approx(3 / 5)
    assert oc.non_vus_pathogenic_rate == pytest.approx(2 / 5)
    assert oc.non_vus_benign_rate == pytest.approx(1 / 5)
    assert oc.strict_rate == pytest.approx(4 / 5)
    assert oc.strict_upper_tail_rate == pytest.approx(2 / 5)
    assert oc.strict_lower_tail_rate == pytest.approx(2 / 5)

    # Exact coherence boundary tests.
    assert is_coherent("Pathogenic", 0.90) is True
    assert is_coherent("Pathogenic", 0.8999) is False
    assert is_coherent("Benign", 0.10) is True
    assert is_coherent("Benign", 0.1001) is False
    assert is_coherent("VUS", 0.10) is False
    assert is_coherent("VUS", 0.90) is False
    assert is_coherent("VUS", 0.1001) is True
    assert is_coherent("VUS", 0.8999) is True

    coh = coherence_metrics(
        ["Pathogenic", "Pathogenic", "Benign", "VUS", "VUS"],
        [0.90, 0.85, 0.20, 0.90, 0.50],
    )
    assert coh.coherence_rate == pytest.approx(2 / 5)
    assert coh.incoherence_rate == pytest.approx(3 / 5)
    assert coh.pathogenic_band_violation_rate == pytest.approx(1 / 5)
    assert coh.benign_band_violation_rate == pytest.approx(1 / 5)
    assert coh.vus_band_violation_rate == pytest.approx(1 / 5)

    # Binary accuracy tracks VUS abstentions separately.
    acc = binary_accuracy_metrics(
        ["Pathogenic", "Pathogenic", "Benign", "Benign"],
        ["Pathogenic", "VUS", "Benign", "Pathogenic"],
    )
    assert acc.accuracy == pytest.approx(0.5)
    assert acc.abstention_rate == pytest.approx(0.25)
    assert acc.wrong_class_rate == pytest.approx(0.25)


def test_seed_aggregation_diverges_from_averaging_raw_p() -> None:
    """Variant-additive Brier and VUS overconfidence must average per-seed losses, not average p first (§7)."""
    # Variant v1 (y=1): seeds give p = [0.1, 0.5, 0.9] -> mean(p) = 0.5 -> (0.5 - 1)^2 = 0.25,
    # whereas true mean Brier across seeds is ((0.9)^2 + (0.5)^2 + (0.1)^2)/3 = 1.07 / 3 = 0.35666...
    recs_bin = [
        PredictionRecord("v1", 1, True, "Benign", 0.1),
        PredictionRecord("v1", 2, True, "VUS", 0.5),
        PredictionRecord("v1", 3, True, "Pathogenic", 0.9),
    ]
    brier_by_var = per_variant_brier_loss(recs_bin, {"v1": 1}, expected_seeds=3)
    naive_avg_p_brier = (0.5 - 1.0) ** 2
    expected_seed_brier = ((0.1 - 1.0) ** 2 + (0.5 - 1.0) ** 2 + (0.9 - 1.0) ** 2) / 3.0
    assert brier_by_var["v1"] == pytest.approx(expected_seed_brier, abs=1e-12)
    assert brier_by_var["v1"] > naive_avg_p_brier + 0.1

    # VUS variant v2: seeds give p = [0.05, 0.50, 0.95] -> mean(p) = 0.50 (not overconfident!),
    # whereas 2/3 of seeds are overconfident.
    recs_vus = [
        PredictionRecord("v2", 1, True, "VUS", 0.05),
        PredictionRecord("v2", 2, True, "VUS", 0.50),
        PredictionRecord("v2", 3, True, "VUS", 0.95),
    ]
    oc_by_var = per_variant_vus_overconfidence_fraction(recs_vus, ["v2"], expected_seeds=3)
    assert oc_by_var["v2"] == pytest.approx(2.0 / 3.0, abs=1e-12)


def test_h2_logit_contrast_prior_shift_invariance_and_clipping() -> None:
    rng = np.random.default_rng(99)
    # Keep tool probabilities strictly inside (0.05, 0.75) so a modest log-odds prior shift stays unclipped.
    t_high = rng.uniform(0.25, 0.65, size=20)
    t_low = rng.uniform(0.05, 0.25, size=20)
    prior_shift = 0.8
    m_high = expit(logit(t_high) + prior_shift)
    m_low = expit(logit(t_low) + prior_shift)

    res = h2_anchoring_contrast(m_high, m_low, t_high, t_low)
    assert res.model_clipped_share == 0.0
    assert res.tool_clipped_share == 0.0
    assert res.contrast == pytest.approx(0.0, abs=1e-12)

    # Check clipped-share reporting when probabilities cross [0.01, 0.99] vs [0.001, 0.999].
    m_hi_ext = np.array([0.995, 0.50, 0.005, 0.40])
    m_lo_ext = np.array([0.0005, 0.20, 0.10, 0.05])
    t_hi_ext = np.array([0.40, 0.30, 0.20, 0.25])
    t_lo_ext = np.array([0.05, 0.05, 0.05, 0.05])

    res_primary = h2_anchoring_contrast(m_hi_ext, m_lo_ext, t_hi_ext, t_lo_ext)
    # Clipped values under [0.01, 0.99]: 0.995 (high), 0.005 (low), 0.0005 (low) -> 3/8
    assert res_primary.model_clipped_share == pytest.approx(3 / 8)
    assert res_primary.model_clipped_high_share == pytest.approx(1 / 8)
    assert res_primary.model_clipped_low_share == pytest.approx(2 / 8)

    res_secondary = h2_anchoring_contrast(
        m_hi_ext, m_lo_ext, t_hi_ext, t_lo_ext, clip_bounds=H2_SECONDARY_CLIP
    )
    # Under [0.001, 0.999], only 0.0005 is clipped -> 1/8
    assert res_secondary.model_clipped_share == pytest.approx(1 / 8)


def test_valid_seed_rule_and_option_a_vs_option_b_non_additive() -> None:
    # 4 binary variants across 3 seeds:
    # v1 (y=1): valid in seeds 1, 2, 3
    # v2 (y=1): valid in seeds 1, 2; FAILS in seed 3 -> enters V_m (>=2/3)
    # v3 (y=0): valid in seed 1 ONLY; FAILS in seeds 2, 3 -> EXCLUDED from V_m (<2/3)
    # v4 (y=0): valid in seeds 1, 2, 3
    y_map = {"v1": 1, "v2": 1, "v3": 0, "v4": 0}
    recs = [
        PredictionRecord("v1", 1, True, "Pathogenic", 0.95),
        PredictionRecord("v1", 2, True, "Pathogenic", 0.95),
        PredictionRecord("v1", 3, True, "Pathogenic", 0.95),
        PredictionRecord("v2", 1, True, "Pathogenic", 0.90),
        PredictionRecord("v2", 2, True, "Pathogenic", 0.90),
        PredictionRecord("v2", 3, False, None, None, "truncation_error"),
        PredictionRecord("v3", 1, True, "Benign", 0.05),
        PredictionRecord("v3", 2, False, None, None, "schema_error"),
        PredictionRecord("v3", 3, False, None, None, "schema_error"),
        PredictionRecord("v4", 1, True, "Benign", 0.10),
        PredictionRecord("v4", 2, True, "Benign", 0.10),
        PredictionRecord("v4", 3, True, "Benign", 0.10),
    ]

    v_set = valid_output_set(recs, expected_seeds=3)
    assert v_set == {"v1", "v2", "v4"}
    assert intersect_valid_sets([v_set, {"v1", "v4"}]) == {"v1", "v4"}

    fail_summary = summarize_failures(recs)
    assert fail_summary.failed_units == 3
    assert fail_summary.failure_rate == pytest.approx(3 / 12)
    assert fail_summary.confounded_by_format_compliance is True  # 25% > 10%
    assert fail_summary.counts_by_type == {"truncation_error": 1, "schema_error": 2}

    # Option (a) complete-case per seed: every valid prediction is perfectly ordered -> AUROC = 1.0 in every seed!
    opt_a = aggregate_non_additive_binary_metric(recs, y_map, auroc, seeds=[1, 2, 3], option="a")
    assert opt_a.mean_value == pytest.approx(1.0)

    # Option (b) worst-case per failed seed:
    # Seed 1: no failures -> AUROC = 1.0
    # Seed 2: v3 (y=0) gets worst-case p=1.0 -> beats both positives -> AUROC = 0.5
    # Seed 3: v2 (y=1) gets p=0.0 AND v3 (y=0) gets p=1.0 -> only (v1>v4) correct -> AUROC = 0.25
    opt_b = aggregate_non_additive_binary_metric(recs, y_map, auroc, seeds=[1, 2, 3], option="b")
    assert opt_b.per_seed_values[1] == pytest.approx(1.0)
    assert opt_b.per_seed_values[2] == pytest.approx(0.5)
    assert opt_b.per_seed_values[3] == pytest.approx(0.25)
    assert opt_b.mean_value == pytest.approx((1.0 + 0.5 + 0.25) / 3.0)
    assert opt_b.mean_value < opt_a.mean_value


def test_metric9_retest_stability_seed_pairs_and_pass2_isolation(tmp_path: Path) -> None:
    # 5 Cohort B variants; v5 fails in pass2 so V_{B,12} has 4 variants:
    # v1: VUS (0.50) -> Pathogenic (0.95): flip (VUS<->Path), |dp|=0.45 (>=0.25), OC flip (F->T)
    # v2: VUS (0.40) -> VUS (0.65):        no flip, |dp|=0.25 (exact boundary -> large swing!), no OC flip
    # v3: Benign (0.08) -> VUS (0.3299):   flip (VUS<->Benign), |dp|=0.2499 (<0.25), OC flip (T->F)
    # v4: Pathogenic (0.92) -> Benign (0.05): flip (Path<->Benign), |dp|=0.87 (>=0.25), no OC flip (T->T)
    # v5: valid in pass1 only (excluded from V_{B,12})
    pass1 = [
        PredictionRecord("v1", 0, True, "VUS", 0.50, pass_name="pass1"),
        PredictionRecord("v2", 0, True, "VUS", 0.40, pass_name="pass1"),
        PredictionRecord("v3", 0, True, "Benign", 0.08, pass_name="pass1"),
        PredictionRecord("v4", 0, True, "Pathogenic", 0.92, pass_name="pass1"),
        PredictionRecord("v5", 0, True, "VUS", 0.50, pass_name="pass1"),
    ]
    pass2 = [
        PredictionRecord("v1", 0, True, "Pathogenic", 0.95, pass_name="pass2_retest"),
        PredictionRecord("v2", 0, True, "VUS", 0.65, pass_name="pass2_retest"),
        PredictionRecord("v3", 0, True, "VUS", 0.3299, pass_name="pass2_retest"),
        PredictionRecord("v4", 0, True, "Benign", 0.05, pass_name="pass2_retest"),
        PredictionRecord("v5", 0, False, None, None, "api_error", pass_name="pass2_retest"),
    ]

    m9 = compute_pair_retest_stability(pass1, pass2)
    assert m9.n_valid_pairs == 4
    assert m9.classification_flip_rate == pytest.approx(3 / 4)
    assert m9.vus_pathogenic_flip_rate == pytest.approx(1 / 4)
    assert m9.vus_benign_flip_rate == pytest.approx(1 / 4)
    assert m9.pathogenic_benign_flip_rate == pytest.approx(1 / 4)
    assert m9.mean_abs_prob_diff == pytest.approx((0.45 + 0.25 + 0.2499 + 0.87) / 4.0)
    assert m9.large_swing_rate == pytest.approx(3 / 4)  # v1 (0.45), v2 (exact 0.25), v4 (0.87)
    assert m9.overconfidence_flip_rate == pytest.approx(2 / 4)  # v1 and v3
    assert m9.run1_overconfidence_rate == pytest.approx(2 / 4)  # v3, v4 out of 4 in V_{B,12}
    assert m9.run2_overconfidence_rate == pytest.approx(2 / 4)  # v1, v4 out of 4 in V_{B,12}

    # Regression: non-Cohort-B variants present in a full Pass 1 trace must never leak into run1_overconfidence_rate.
    pass1_full = [
        PredictionRecord("a1_path", 0, True, "Pathogenic", 0.99, pass_name="pass1"),
        PredictionRecord("a2_benign", 0, True, "Benign", 0.01, pass_name="pass1"),
        *pass1,
    ]
    m9_full = compute_pair_retest_stability(pass1_full, pass2)
    assert m9_full.n_valid_pairs == 4
    assert m9_full.run1_overconfidence_rate == pytest.approx(2 / 4)

    # Tier 1 seed-pair stability averages over (1,2), (1,3), (2,3).
    t1_recs = [
        PredictionRecord("v1", 1, True, "VUS", 0.50),
        PredictionRecord("v1", 2, True, "VUS", 0.50),
        PredictionRecord("v1", 3, True, "Pathogenic", 0.95),
        PredictionRecord("v2", 1, True, "VUS", 0.40),
        PredictionRecord("v2", 2, True, "VUS", 0.45),
        PredictionRecord("v2", 3, True, "VUS", 0.40),
    ]
    sp = compute_seed_pair_stability(t1_recs, seeds=(1, 2, 3))
    # Pair (1,2): flip=0; Pair (1,3): flip=0.5; Pair (2,3): flip=0.5 -> mean = 1/3
    assert sp.mean_classification_flip_rate == pytest.approx(1 / 3)
    assert set(sp.pair_results.keys()) == {(1, 2), (1, 3), (2, 3)}

    # Guardrail assertion: __pass2_retest.jsonl and pass2_retest records MUST NEVER enter primary eval.
    retest_file = tmp_path / "claude-opus-5-5__pass2_retest.jsonl"
    retest_file.write_text(
        json.dumps({"variant_id": "v1", "valid": True, "classification": "VUS", "p_pathogenic": 0.5}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Retest trace"):
        assert_primary_trace_path(retest_file)
    with pytest.raises(ValueError, match="Retest trace"):
        load_primary_trace_file(retest_file)
    with pytest.raises(ValueError, match="Retest record"):
        assert_primary_records(pass2)
    with pytest.raises(ValueError, match="Retest record"):
        valid_output_set(pass2, expected_seeds=1)
