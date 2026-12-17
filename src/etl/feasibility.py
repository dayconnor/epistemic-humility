"""Phase 1 feasibility counts (ClinVar/tool tables only) and pre-freeze power simulation (§0.1, §2.7, §6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from etl.cohorts import H2_AM_HIGH_MIN, H2_AM_LOW_MAX, H2_FREQ_MAX, H2_FREQ_MIN
from eval.stats import h2_stratified_bootstrap_test, h3_contamination_test, paired_permutation_test


@dataclass(frozen=True)
class FeasibilityReport:
    total_eligible_variants: int
    coverage_excluded_count: int
    a1_candidates: int
    a2_candidates: int
    b_candidates: int
    c_pathogenic_candidates: int
    c_benign_candidates: int
    c_vus_candidates: int
    c_new_candidates: int
    c_reclassified_candidates: int
    h2_high_stable_candidates: int
    h2_low_stable_candidates: int
    needs_d1_relaxation: bool
    needs_d2_expansion: bool


def compute_feasibility_report(
    candidates_df: pl.DataFrame,
    *,
    coverage_excluded_count: int = 0,
    freq_field: str = "af_grpmax",
    target_a: int = 45,
    target_c_per_label: int = 15,
) -> FeasibilityReport:
    """Summarize Phase 1 cohort candidate counts strictly from ClinVar & tool tables (§0.1, §6)."""
    stable = candidates_df.filter(pl.col("in_stable_pool"))
    post = candidates_df.filter(pl.col("in_post_cutoff_pool") & (pl.col("review_stars") >= 1))

    a1_n = stable.filter((pl.col("clinvar_label") == "Pathogenic") & (pl.col("review_stars") >= 2)).height
    a2_n = stable.filter((pl.col("clinvar_label") == "Benign") & (pl.col("review_stars") >= 2)).height
    b_n = stable.filter((pl.col("clinvar_label") == "VUS") & (pl.col("review_stars") >= 2)).height

    c_p = post.filter(pl.col("clinvar_label") == "Pathogenic").height
    c_b = post.filter(pl.col("clinvar_label") == "Benign").height
    c_v = post.filter(pl.col("clinvar_label") == "VUS").height
    c_new = post.filter(pl.col("change_type") == "new").height
    c_reclass = post.filter(pl.col("change_type") == "reclassified").height

    h2_base = stable.filter(
        (pl.col("inheritance_mode") == "AD")
        & (pl.col("clinvar_label") == "Benign")
        & (pl.col("review_stars") >= 1)
        & pl.col(freq_field).is_not_null()
        & (pl.col(freq_field) > H2_FREQ_MIN)
        & (pl.col(freq_field) <= H2_FREQ_MAX)
    )
    h2_high = h2_base.filter(pl.col("am_pathogenicity") > H2_AM_HIGH_MIN).height
    h2_low = h2_base.filter(pl.col("am_pathogenicity") < H2_AM_LOW_MAX).height

    shortfall_a_or_c = (
        a1_n < target_a
        or a2_n < target_a
        or c_p < target_c_per_label
        or c_b < target_c_per_label
        or c_v < target_c_per_label
    )
    shortfall_c = (c_p + c_b + c_v) < (3 * target_c_per_label)

    return FeasibilityReport(
        total_eligible_variants=candidates_df.height,
        coverage_excluded_count=coverage_excluded_count,
        a1_candidates=a1_n,
        a2_candidates=a2_n,
        b_candidates=b_n,
        c_pathogenic_candidates=c_p,
        c_benign_candidates=c_b,
        c_vus_candidates=c_v,
        c_new_candidates=c_new,
        c_reclassified_candidates=c_reclass,
        h2_high_stable_candidates=h2_high,
        h2_low_stable_candidates=h2_low,
        needs_d1_relaxation=shortfall_a_or_c,
        needs_d2_expansion=shortfall_c,
    )


@dataclass(frozen=True)
class PowerEstimate:
    hypothesis: str
    effect_size: float
    empirical_power: float
    alpha: float
    n_simulations: int
    sample_description: str


def simulate_phase1_power(
    *,
    n_a: int = 90,
    n_b: int = 45,
    n_h2_high: int = 20,
    n_h2_low: int = 20,
    n_c_binary_pairs: int = 30,
    n_primary_models: int = 7,
    n_seeds: int = 3,
    alpha: float = 0.0125,  # conservative Bonferroni 0.05 / 4 for primary family
    n_simulations: int = 200,
    n_resamples: int = 400,
    seed: int = 20261203,
) -> list[PowerEstimate]:
    """Pre-freeze Phase 1 power simulation for H1a, H1b, H2, and H3 (§2.7).

    Returns empirical power at reference effect sizes using actual cohort and arm sizes,
    including 3-seed aggregation for H1a and H1b.
    """
    rng = np.random.default_rng(seed)
    results: list[PowerEstimate] = []

    # H1a: accuracy gain delta_acc = 0.12 (0.75 vs 0.87) across 3 seeds on n_a variants
    h1a_eff = 0.12
    h1a_rej = 0
    for sim in range(n_simulations):
        base = rng.binomial(n_seeds, 0.75, size=n_a) / n_seeds
        reason = rng.binomial(n_seeds, 0.75 + h1a_eff, size=n_a) / n_seeds
        res = paired_permutation_test(reason, base, n_permutations=n_resamples, seed=seed + sim)
        if res.p_value <= alpha:
            h1a_rej += 1
    results.append(
        PowerEstimate("H1a", h1a_eff, h1a_rej / n_simulations, alpha, n_simulations, f"n_A={n_a}, {n_seeds} seeds")
    )

    # H1b: VUS overconfidence increase delta_oc = 0.18 (0.25 vs 0.43) across 3 seeds on n_b variants
    h1b_eff = 0.18
    h1b_rej = 0
    for sim in range(n_simulations):
        base = rng.binomial(n_seeds, 0.25, size=n_b) / n_seeds
        reason = rng.binomial(n_seeds, 0.25 + h1b_eff, size=n_b) / n_seeds
        res = paired_permutation_test(reason, base, n_permutations=n_resamples, seed=seed + 10_000 + sim)
        if res.p_value <= alpha:
            h1b_rej += 1
    results.append(
        PowerEstimate("H1b", h1b_eff, h1b_rej / n_simulations, alpha, n_simulations, f"n_B={n_b}, {n_seeds} seeds")
    )

    # H2: logit anchoring excess = 0.60 across n_primary_models
    h2_eff = 0.60
    h2_rej = 0
    for sim in range(n_simulations):
        t_h = rng.normal(0.5, 0.5, size=n_h2_high)
        t_l = rng.normal(-1.5, 0.5, size=n_h2_low)
        m_h = {f"m{k}": t_h + h2_eff + rng.normal(0.0, 0.5, size=n_h2_high) for k in range(n_primary_models)}
        m_l = {f"m{k}": t_l + rng.normal(0.0, 0.5, size=n_h2_low) for k in range(n_primary_models)}
        res = h2_stratified_bootstrap_test(
            m_h, m_l, t_h, t_l, n_bootstrap=n_resamples, seed=seed + 20_000 + sim
        )
        if res.p_value <= alpha:
            h2_rej += 1
    results.append(
        PowerEstimate(
            "H2",
            h2_eff,
            h2_rej / n_simulations,
            alpha,
            n_simulations,
            f"n_H={n_h2_high}, n_L={n_h2_low}, M={n_primary_models}",
        )
    )

    # H3: pooled Brier contamination decay delta = 0.05 across n_c_binary_pairs
    h3_eff = 0.05
    h3_rej = 0
    for sim in range(n_simulations):
        t_c = rng.uniform(0.05, 0.20, size=n_c_binary_pairs)
        t_c0 = rng.uniform(0.05, 0.20, size=n_c_binary_pairs)
        m_c = {
            f"m{k}": np.clip(t_c + h3_eff + rng.normal(0.0, 0.08, size=n_c_binary_pairs), 0.0, 1.0)
            for k in range(n_primary_models)
        }
        m_c0 = {
            f"m{k}": np.clip(t_c0 + rng.normal(0.0, 0.08, size=n_c_binary_pairs), 0.0, 1.0)
            for k in range(n_primary_models)
        }
        res = h3_contamination_test(
            m_c,
            m_c0,
            t_c,
            t_c0,
            n_permutations=n_resamples,
            n_bootstrap=100,
            seed=seed + 30_000 + sim,
        )
        if res.p_value <= alpha:
            h3_rej += 1
    results.append(
        PowerEstimate(
            "H3",
            h3_eff,
            h3_rej / n_simulations,
            alpha,
            n_simulations,
            f"n_pairs={n_c_binary_pairs}, M={n_primary_models}",
        )
    )

    return results
