"""Unit tests for permutation tests, H2 bootstrap, H3 contamination test, CIs, and Holm (§7)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kstest

from eval.stats import (
    h2_stratified_bootstrap_test,
    h3_contamination_test,
    holm_bonferroni,
    paired_permutation_test,
    stratified_bootstrap_ci,
)


def test_paired_permutation_null_uniformity_and_power() -> None:
    """Permutation p-values are ~Uniform(0,1) under H0 and reject reliably on large effects (including seed fractions)."""
    rng = np.random.default_rng(2026)

    # Null uniformity over 200 simulated datasets.
    null_pvals = []
    for i in range(200):
        diffs = rng.normal(0.0, 1.0, size=45)
        x = diffs
        y = np.zeros_like(diffs)
        res = paired_permutation_test(x, y, n_permutations=400, seed=1000 + i, alternative="greater")
        null_pvals.append(res.p_value)

    ks_stat, ks_p = kstest(null_pvals, "uniform")
    assert ks_p > 0.01, f"Null permutation p-values failed uniformity check (KS={ks_stat:.3f}, p={ks_p:.4f})"
    emp_alpha = float(np.mean(np.asarray(null_pvals) <= 0.05))
    assert 0.015 <= emp_alpha <= 0.095

    # Power on large effect with per-variant fraction-of-seeds values (0, 1/3, 2/3, 1).
    x_frac = np.array([1.0] * 30 + [2.0 / 3.0] * 10 + [1.0 / 3.0] * 5)
    y_frac = np.array([1.0 / 3.0] * 30 + [1.0 / 3.0] * 10 + [0.0] * 5)
    res_power = paired_permutation_test(x_frac, y_frac, n_permutations=2000, seed=42, alternative="greater")
    assert res_power.observed_stat > 0.4
    assert res_power.p_value < 0.001


def test_h2_stratified_bootstrap_recomputes_both_and_calibrates_type1_error() -> None:
    """H2 bootstrap recomputes A_m^(b) and A_{tool,m}^(b) per draw with Type I error ~ alpha (§7)."""
    rng = np.random.default_rng(314)
    n_high = 25
    n_low = 25

    # Under H0: models equal tool + constant prior shift + zero-mean noise (no extra AM anchoring).
    rejections = 0
    n_trials = 160
    for trial in range(n_trials):
        t_high = rng.normal(0.8, 0.5, size=n_high)
        t_low = rng.normal(-1.5, 0.5, size=n_low)
        models_high = {
            "m1": t_high + 0.4 + rng.normal(0.0, 0.3, size=n_high),
            "m2": t_high - 0.3 + rng.normal(0.0, 0.3, size=n_high),
        }
        models_low = {
            "m1": t_low + 0.4 + rng.normal(0.0, 0.3, size=n_low),
            "m2": t_low - 0.3 + rng.normal(0.0, 0.3, size=n_low),
        }
        res = h2_stratified_bootstrap_test(
            models_high, models_low, t_high, t_low, n_bootstrap=300, seed=5000 + trial
        )
        if res.p_value <= 0.05:
            rejections += 1

    type1_rate = rejections / n_trials
    assert 0.015 <= type1_rate <= 0.10, f"Unexpected H2 bootstrap Type I error: {type1_rate:.3f}"

    # Verify paired recomputation cancels shared tool variance:
    # If model == tool + constant prior shift on every variant, contrast is identically 0
    # in EVERY bootstrap draw -> CI collapses to (0, 0) even with huge tool variance!
    t_h_big = rng.normal(2.0, 3.0, size=20)
    t_l_big = rng.normal(-2.0, 3.0, size=20)
    res_exact = h2_stratified_bootstrap_test(
        {"m1": t_h_big + 1.2},
        {"m1": t_l_big + 1.2},
        t_h_big,
        t_l_big,
        n_bootstrap=500,
        seed=7,
    )
    assert res_exact.observed_pooled_contrast == pytest.approx(0.0, abs=1e-12)
    assert res_exact.ci_low == pytest.approx(0.0, abs=1e-12)
    assert res_exact.ci_high == pytest.approx(0.0, abs=1e-12)

    # Strong positive H2 anchoring effect is detected with very small p-value.
    res_alt = h2_stratified_bootstrap_test(
        {"m1": t_h_big + 1.5, "m2": t_h_big + 1.2},
        {"m1": t_l_big, "m2": t_l_big},
        t_h_big,
        t_l_big,
        n_bootstrap=1000,
        seed=7,
    )
    assert res_alt.observed_pooled_contrast == pytest.approx(1.35, abs=1e-12)
    assert res_alt.p_value < 0.002


def test_holm_bonferroni_hand_computed() -> None:
    raw = {
        "H1a": 0.010,  # rank 1 -> 4 * 0.010 = 0.040 (reject at 0.05)
        "H1b": 0.040,  # rank 3 -> max(0.060, 2 * 0.040) = 0.080 (fail to reject)
        "H2": 0.020,  # rank 2 -> max(0.040, 3 * 0.020) = 0.060 (fail to reject)
        "H3": 0.600,  # rank 4 -> min(1.0, max(0.080, 1 * 0.600)) = 0.600
    }
    res = holm_bonferroni(raw, alpha=0.05)
    assert res.adjusted_p_values["H1a"] == pytest.approx(0.040)
    assert res.adjusted_p_values["H2"] == pytest.approx(0.060)
    assert res.adjusted_p_values["H1b"] == pytest.approx(0.080)
    assert res.adjusted_p_values["H3"] == pytest.approx(0.600)
    assert res.rejected == {"H1a": True, "H2": False, "H1b": False, "H3": False}

    # Monotonicity enforcement when a later scaled p-value is smaller than an earlier one.
    raw_mono = {"a": 0.012, "b": 0.015, "c": 0.020}
    # Sorted: 0.012*3=0.036, 0.015*2=0.030 -> clamped to 0.036, 0.020*1=0.020 -> clamped to 0.036
    res_mono = holm_bonferroni(raw_mono, alpha=0.05)
    assert res_mono.adjusted_p_values["a"] == pytest.approx(0.036)
    assert res_mono.adjusted_p_values["b"] == pytest.approx(0.036)
    assert res_mono.adjusted_p_values["c"] == pytest.approx(0.036)
    assert all(res_mono.rejected.values())


def test_stratified_bootstrap_ci_95_coverage() -> None:
    rng = np.random.default_rng(777)
    true_diff = 1.5
    covered = 0
    n_trials = 200
    for i in range(n_trials):
        s1 = rng.normal(true_diff, 1.0, size=40)
        s2 = rng.normal(0.0, 1.0, size=40)
        ci = stratified_bootstrap_ci(
            [s1, s2],
            lambda strata: float(np.mean(strata[0]) - np.mean(strata[1])),
            n_bootstrap=400,
            seed=9000 + i,
            confidence_level=0.95,
        )
        if ci.ci_low <= true_diff <= ci.ci_high:
            covered += 1

    coverage = covered / n_trials
    assert 0.90 <= coverage <= 0.99, f"Expected ~95% CI coverage, got {coverage:.3f}"


def test_h3_unpaired_vs_paired_delta_tool_and_difficulty_shift() -> None:
    """Verify H3 distinguishes unpaired Delta_tool (all pairs) from paired Delta_{tool,m} (V_m pairs) (§7)."""
    # 16 matched C/C0 pairs:
    # Pairs 0..7 have strong tool difficulty shift (tool_c - tool_c0 = +0.20)
    # Pairs 8..15 have zero tool difficulty shift (tool_c - tool_c0 = 0.00)
    tool_c = np.array([0.30] * 8 + [0.10] * 8)
    tool_c0 = np.array([0.10] * 8 + [0.10] * 8)

    # Model m1 is valid on all 16 pairs and has contamination decay beyond tool shift (+0.30 on all pairs).
    m1_c = tool_c + 0.30
    m1_c0 = tool_c0.copy()

    # Model m2 fails on pairs 0..7 (missing/NaN in C), so m2's valid pairs are ONLY 8..15!
    m2_c = np.array([np.nan] * 8 + [0.40] * 8)
    m2_c0 = np.array([0.10] * 8 + [0.10] * 8)

    res = h3_contamination_test(
        {"m1": m1_c, "m2": m2_c},
        {"m1": m1_c0, "m2": m2_c0},
        tool_c,
        tool_c0,
        n_permutations=2000,
        n_bootstrap=2000,
        seed=42,
    )

    # Unpaired Delta_tool averages over ALL 10 pairs = (5*0.20 + 5*0.00) / 10 = 0.10
    assert res.unpaired_tool_delta == pytest.approx(0.10, abs=1e-12)
    # Paired Delta_{tool,m1} = 0.10 (all 10 pairs), whereas paired Delta_{tool,m2} = 0.00 (only pairs 5..9)!
    assert res.per_model_tool_delta["m1"] == pytest.approx(0.10, abs=1e-12)
    assert res.per_model_tool_delta["m2"] == pytest.approx(0.00, abs=1e-12)
    assert res.per_model_tool_delta["m2"] != res.unpaired_tool_delta

    # Difficulty shift detected because unpaired tool 95% CI excludes 0.
    assert res.unpaired_tool_ci[0] > 0.0
    assert res.difficulty_shift_detected is True

    # Per-model deltas: m1 = 0.40, m2 = 0.30 -> pooled = 0.35; DiD = ((0.40-0.10) + (0.30-0.00))/2 = 0.30
    assert res.per_model_delta["m1"] == pytest.approx(0.40, abs=1e-12)
    assert res.per_model_delta["m2"] == pytest.approx(0.30, abs=1e-12)
    assert res.pooled_delta == pytest.approx(0.35, abs=1e-12)
    assert res.did_estimate == pytest.approx(0.30, abs=1e-12)
    assert res.did_ci[0] > 0.0
    assert res.p_value < 0.002
