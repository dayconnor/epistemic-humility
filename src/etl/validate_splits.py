"""Pre-freeze split, cohort, matching, H2 arm, and holdout isolation validator (§2.2, §2.3, §6, §7)."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from etl.cohorts import GROUND_TRUTH_COLUMNS, H2_AM_HIGH_MIN, H2_AM_LOW_MAX, H2_FREQ_MAX, H2_FREQ_MIN
from etl.inputs import INPUT_COLUMNS, assert_path_within_holdout


def validate_splits(
    ground_truth_df: pl.DataFrame,
    *,
    inputs_test_df: pl.DataFrame,
    inputs_dev_df: pl.DataFrame,
    inputs_retest_df: pl.DataFrame,
    ground_truth_path: str | Path | None = None,
    inputs_retest_path: str | Path | None = None,
    holdout_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    gnomad_df: pl.DataFrame | None = None,
    alphamissense_df: pl.DataFrame | None = None,
    max_per_gene_per_cohort: int = 5,
    d1_match_fine_label: bool = False,
    freq_field: str = "af_grpmax",
) -> list[str]:
    """Validate every Phase 1 split invariant. Raises ValueError on any violation; returns passed check names."""
    checks: list[str] = []

    # 1. Exact columns on ground truth and unlabeled inputs.
    if ground_truth_df.columns != GROUND_TRUTH_COLUMNS:
        raise ValueError(f"Ground truth columns mismatch: {ground_truth_df.columns} != {GROUND_TRUTH_COLUMNS}")
    for name, df in [
        ("inputs.parquet", inputs_test_df),
        ("inputs_dev.parquet", inputs_dev_df),
        ("inputs_retest.parquet", inputs_retest_df),
    ]:
        if df.columns != INPUT_COLUMNS:
            raise ValueError(f"{name} must contain ONLY {INPUT_COLUMNS}, got {df.columns}")
    checks.append("schema_columns")

    # 2. Pairwise disjointness across all cohorts (unique variant_id).
    if ground_truth_df["variant_id"].is_duplicated().any():
        raise ValueError("Duplicate variant_id found across cohorts (cohorts must be pairwise disjoint)")
    checks.append("disjointness")

    # 3. Gene cap: <= max_per_gene_per_cohort per gene per cohort.
    gene_cap_violations = (
        ground_truth_df.group_by(["cohort", "gene_symbol"])
        .len()
        .filter(pl.col("len") > max_per_gene_per_cohort)
    )
    if gene_cap_violations.height > 0:
        raise ValueError(f"Gene cap violated (>{max_per_gene_per_cohort}): {gene_cap_violations.to_dicts()}")
    checks.append("gene_caps")

    # 4. C / C0 1-to-1 matching on label (fine-grained under D1) and star bucket (1 vs >=2).
    c_df = ground_truth_df.filter(pl.col("cohort") == "C_POST_CUTOFF")
    c0_df = ground_truth_df.filter(pl.col("cohort") == "C0_MATCHED")
    if c_df.height != c0_df.height:
        raise ValueError(f"C ({c_df.height}) and C0 ({c0_df.height}) counts differ")
    if c_df.height > 0:
        joined = c_df.join(c0_df, on="match_id", how="inner", suffix="_c0")
        if joined.height != c_df.height:
            raise ValueError("C and C0 match_id pairing is not 1-to-1")
        lbl_col = "clinvar_label_fine" if d1_match_fine_label else "clinvar_label"
        mismatched_lbl = joined.filter(pl.col(lbl_col) != pl.col(f"{lbl_col}_c0"))
        if mismatched_lbl.height > 0:
            raise ValueError(f"C/C0 label mismatch on {lbl_col}: {mismatched_lbl.height} pairs")
        mismatched_stars = joined.filter(
            (pl.col("review_stars") == 1) != (pl.col("review_stars_c0") == 1)
        )
        if mismatched_stars.height > 0:
            raise ValueError(f"C/C0 star bucket mismatch: {mismatched_stars.height} pairs")
    checks.append("c_c0_matching")

    # 5. Primary H2 arms: AD-only, Benign, no Cohort C / DEV, and (if tool tables given) frequency & AM bands.
    h2_df = ground_truth_df.filter(pl.col("h2_arm").is_not_null())
    if h2_df.height > 0:
        if h2_df.filter(pl.col("inheritance_mode") != "AD").height > 0:
            raise ValueError("Non-AD variant found in primary h2_arm")
        if h2_df.filter(pl.col("clinvar_label") != "Benign").height > 0:
            raise ValueError("Non-Benign variant found in primary h2_arm")
        if h2_df.filter(pl.col("cohort").is_in(["C_POST_CUTOFF", "DEV", "A1_PATH", "B_VUS"])).height > 0:
            raise ValueError("Disallowed cohort found in primary h2_arm")

        if gnomad_df is not None and alphamissense_df is not None:
            h2_full = h2_df.join(gnomad_df, on=["chrom", "pos", "ref", "alt"], how="left").join(
                alphamissense_df.select(["chrom", "pos", "ref", "alt", "am_pathogenicity"]),
                on=["chrom", "pos", "ref", "alt"],
                how="left",
            )
            bad_freq = h2_full.filter(
                pl.col(freq_field).is_null()
                | (pl.col(freq_field) <= H2_FREQ_MIN)
                | (pl.col(freq_field) > H2_FREQ_MAX)
            )
            if bad_freq.height > 0:
                raise ValueError(f"H2 arm variants outside (1e-3, 0.05] frequency band: {bad_freq.height}")
            bad_high = h2_full.filter((pl.col("h2_arm") == "HIGH") & (pl.col("am_pathogenicity") <= H2_AM_HIGH_MIN))
            bad_low = h2_full.filter((pl.col("h2_arm") == "LOW") & (pl.col("am_pathogenicity") >= H2_AM_LOW_MAX))
            if bad_high.height > 0 or bad_low.height > 0:
                raise ValueError(f"H2 arm AlphaMissense threshold violation: high={bad_high.height}, low={bad_low.height}")
    checks.append("h2_arms")

    # 6. inputs.parquet matches non-DEV test variants exactly and is shuffled (not grouped by cohort).
    expected_test_ids = set(ground_truth_df.filter(pl.col("cohort") != "DEV")["variant_id"].to_list())
    actual_test_ids = set(inputs_test_df["variant_id"].to_list())
    if actual_test_ids != expected_test_ids or inputs_test_df.height != len(expected_test_ids):
        raise ValueError("inputs.parquet variant IDs do not match non-DEV ground truth exactly")

    expected_dev_ids = set(ground_truth_df.filter(pl.col("cohort") == "DEV")["variant_id"].to_list())
    actual_dev_ids = set(inputs_dev_df["variant_id"].to_list())
    if actual_dev_ids != expected_dev_ids or inputs_dev_df.height != len(expected_dev_ids):
        raise ValueError("inputs_dev.parquet variant IDs do not match DEV ground truth exactly")
    checks.append("inputs_membership")

    # 7. inputs_retest.parquet matches Cohort B IDs exactly.
    cohort_b_df = ground_truth_df.filter(pl.col("cohort") == "B_VUS")
    if ground_truth_df.filter(pl.col("in_retest") != (pl.col("cohort") == "B_VUS")).height > 0:
        raise ValueError("in_retest column must be True iff cohort == 'B_VUS'")
    expected_b_ids = set(cohort_b_df["variant_id"].to_list())
    actual_retest_ids = set(inputs_retest_df["variant_id"].to_list())
    if actual_retest_ids != expected_b_ids or inputs_retest_df.height != len(expected_b_ids):
        raise ValueError("inputs_retest.parquet does not match Cohort B IDs exactly")
    checks.append("retest_membership")

    # 8. Shuffling check: inputs.parquet should not remain sorted by cohort block if multiple cohorts exist.
    cohort_by_id = dict(
        zip(
            ground_truth_df["variant_id"].to_list(),
            ground_truth_df["cohort"].to_list(),
            strict=True,
        )
    )
    ordered_cohorts = [cohort_by_id[vid] for vid in inputs_test_df["variant_id"].to_list()]
    distinct_cohorts = set(ordered_cohorts)
    if len(distinct_cohorts) >= 2 and len(ordered_cohorts) >= 10:
        runs = 1 + sum(1 for a, b in zip(ordered_cohorts, ordered_cohorts[1:]) if a != b)
        if runs == len(distinct_cohorts):
            raise ValueError("inputs.parquet appears grouped by cohort instead of shuffled")
    checks.append("inputs_shuffled")

    # 9. Holdout directory isolation check (§2.0 rules 3-4, §7).
    if holdout_dir is not None:
        if ground_truth_path is not None:
            assert_path_within_holdout(ground_truth_path, holdout_dir, repo_root=repo_root)
        if inputs_retest_path is not None:
            assert_path_within_holdout(inputs_retest_path, holdout_dir, repo_root=repo_root)
        checks.append("holdout_isolation")

    return checks
