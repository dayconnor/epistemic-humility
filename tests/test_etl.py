"""Unit tests for Phase 1 ETL, cohort construction, split validation, and holdout isolation (§7)."""

from __future__ import annotations

import gzip
from pathlib import Path

import polars as pl
import pytest

from etl.alphamissense import match_clinvar_with_alphamissense, parse_alphamissense_tsv
from etl.clinvar import (
    build_snapshot_pools,
    is_conflicting_clinvar,
    is_germline_origin,
    is_single_gene_symbol,
    map_review_status_to_stars,
    parse_clinvar_snapshot,
    parse_missense_protein_change,
)
from etl.cohorts import CohortConfig, build_cohorts
from etl.constraint import load_target_genes, parse_gnomad_constraint_tsv, write_target_genes_bed
from etl.feasibility import compute_feasibility_report, simulate_phase1_power
from etl.gnomad import join_gnomad_and_filter_coverage, parse_exome_coverage_tsv, parse_gnomad_joint_vcf
from etl.inputs import INPUT_COLUMNS, resolve_holdout_dir, write_freeze_artifacts
from etl.validate_splits import validate_splits

HEADER_2023_01 = [
    "#AlleleID",
    "Type",
    "Name",
    "GeneID",
    "GeneSymbol",
    "HGNC_ID",
    "ClinicalSignificance",
    "ClinSigSimple",
    "LastEvaluated",
    "RS# (dbSNP)",
    "nsv/esv (dbVar)",
    "RCVaccession",
    "PhenotypeIDS",
    "PhenotypeList",
    "Origin",
    "OriginSimple",
    "Assembly",
    "ChromosomeAccession",
    "Chromosome",
    "Start",
    "Stop",
    "ReferenceAllele",
    "AlternateAllele",
    "Cytogenetic",
    "ReviewStatus",
    "NumberSubmitters",
    "Guidelines",
    "TestedInGTR",
    "OtherIDs",
    "SubmitterCategories",
    "VariationID",
    "PositionVCF",
    "ReferenceAlleleVCF",
    "AlternateAlleleVCF",
]

HEADER_2026_11 = HEADER_2023_01 + [
    "SomaticClinicalImpact",
    "SomaticClinicalImpactLastEvaluated",
    "ReviewStatusClinicalImpact",
    "Oncogenicity",
    "OncogenicityLastEvaluated",
    "ReviewStatusOncogenicity",
    "SCVsForAggregateGermlineClassification",
    "SCVsForAggregateSomaticClinicalImpact",
    "SCVsForAggregateOncogenicityClassification",
]


def _make_clinvar_row(header: list[str], overrides: dict[str, str]) -> str:
    base = {c: "-" for c in header}
    base.update(
        {
            "#AlleleID": "100",
            "Type": "single nucleotide variant",
            "Name": "NM_007294.4(BRCA1):c.181T>G (p.Cys61Gly)",
            "GeneSymbol": "BRCA1",
            "ClinicalSignificance": "Pathogenic",
            "LastEvaluated": "Jan 01, 2026",
            "OriginSimple": "germline",
            "Assembly": "GRCh38",
            "Chromosome": "17",
            "ReviewStatus": "criteria provided, multiple submitters, no conflicts",
            "VariationID": "17661",
            "PositionVCF": "43094464",
            "ReferenceAlleleVCF": "A",
            "AlternateAlleleVCF": "C",
        }
    )
    base.update(overrides)
    return "\t".join(base[c] for c in header)


# ---------------------------------------------------------------------------
# Reference target_genes.txt (ACMG SF v3.3 Table 1)
# ---------------------------------------------------------------------------


def test_target_genes_reference_has_exact_84_acmg_sf_v33_genes() -> None:
    ref_path = Path(__file__).resolve().parents[1] / "data" / "reference" / "target_genes.txt"
    df = load_target_genes(ref_path)
    assert df.height == 84

    counts = dict(df.group_by("inheritance_mode").len().iter_rows())
    assert counts == {"AD": 71, "SD": 1, "AR": 9, "XL": 3}

    # Check the 3 genes added in v3.3 and Table 1 specific modes.
    modes = dict(zip(df["gene_symbol"].to_list(), df["inheritance_mode"].to_list(), strict=True))
    assert modes["ABCD1"] == "XL"
    assert modes["CYP27A1"] == "AR"
    assert modes["PLN"] == "AD"
    assert modes["LDLR"] == "SD"
    assert modes["CASQ2"] == "AR"
    assert modes["TRDN"] == "AR"

    df_sd_as_ad = load_target_genes(ref_path, treat_sd_as_ad=True)
    counts_ad = dict(df_sd_as_ad.group_by("inheritance_mode").len().iter_rows())
    assert counts_ad == {"AD": 72, "AR": 9, "XL": 3}


# ---------------------------------------------------------------------------
# Missense parser, germline filter, star mapping, conflicting exclusion, headers
# ---------------------------------------------------------------------------


def test_missense_parser_accepts_and_rejects() -> None:
    parsed = parse_missense_protein_change("NM_007294.4(BRCA1):c.181T>G (p.Cys61Gly)")
    assert parsed is not None
    assert parsed.hgvs_p == "p.Cys61Gly"
    assert parsed.protein_variant == "C61G"

    # Rejects nonsense (Ter on either side), synonymous (= or identical AA), frameshift, multi-gene.
    assert parse_missense_protein_change("NM_007294.4(BRCA1):c.100C>T (p.Arg34Ter)") is None
    assert parse_missense_protein_change("NM_007294.4(BRCA1):c.5590T>C (p.Ter1864Arg)") is None
    assert parse_missense_protein_change("NM_007294.4(BRCA1):c.180C>T (p.Cys60=)") is None
    assert parse_missense_protein_change("NM_007294.4(BRCA1):c.180C>T (p.Cys60Cys)") is None
    assert parse_missense_protein_change("NM_007294.4(BRCA1):c.181del (p.Cys61fs)") is None

    assert is_single_gene_symbol("BRCA1") is True
    assert is_single_gene_symbol("BRCA1;NBR2") is False
    assert is_single_gene_symbol("BRCA1,NBR2") is False
    assert is_single_gene_symbol("-") is False


def test_germline_star_mapping_and_conflicting_exclusion() -> None:
    assert is_germline_origin("germline") is True
    assert is_germline_origin("germline/somatic") is True
    assert is_germline_origin("somatic") is False
    assert is_germline_origin("unknown") is False
    assert is_germline_origin("not provided") is False
    assert is_germline_origin("unknown", include_unknown=True) is True

    assert map_review_status_to_stars("practice guideline") == 4
    assert map_review_status_to_stars("reviewed by expert panel") == 3
    assert map_review_status_to_stars("criteria provided, multiple submitters, no conflicts") == 2
    assert map_review_status_to_stars("criteria provided, single submitter") == 1
    assert map_review_status_to_stars("criteria provided, conflicting interpretations") == 1
    assert map_review_status_to_stars("criteria provided, conflicting classifications") == 1
    assert map_review_status_to_stars("no assertion criteria provided") == 0

    assert is_conflicting_clinvar("Conflicting interpretations of pathogenicity", "criteria provided, single submitter")
    assert is_conflicting_clinvar("Conflicting classifications of pathogenicity", "criteria provided, single submitter")
    assert is_conflicting_clinvar("Uncertain significance", "criteria provided, conflicting interpretations")
    assert is_conflicting_clinvar("Uncertain significance", "criteria provided, conflicting classifications")
    assert not is_conflicting_clinvar("Pathogenic", "criteria provided, multiple submitters, no conflicts")


def test_clinvar_2023_01_and_2026_11_headers_and_pool_diff(tmp_path: Path) -> None:
    p_2023 = tmp_path / "variant_summary_2023-01.txt.gz"
    p_2026 = tmp_path / "variant_summary_2026-11.txt.gz"

    rows_2023 = [
        "\t".join(HEADER_2023_01),
        # Stable pathogenic
        _make_clinvar_row(HEADER_2023_01, {"PositionVCF": "1001", "VariationID": "1", "ClinicalSignificance": "Pathogenic"}),
        # Reclassified later (VUS -> Pathogenic)
        _make_clinvar_row(HEADER_2023_01, {"PositionVCF": "1002", "VariationID": "2", "ClinicalSignificance": "Uncertain significance"}),
        # Pure somatic (must be excluded)
        _make_clinvar_row(HEADER_2023_01, {"PositionVCF": "1003", "VariationID": "3", "OriginSimple": "somatic"}),
        # Pre-2024 conflicting wording (must be excluded)
        _make_clinvar_row(
            HEADER_2023_01,
            {
                "PositionVCF": "1004",
                "VariationID": "4",
                "ClinicalSignificance": "Conflicting interpretations of pathogenicity",
                "ReviewStatus": "criteria provided, conflicting interpretations",
            },
        ),
        # Multi-gene (must be excluded)
        _make_clinvar_row(HEADER_2023_01, {"PositionVCF": "1005", "VariationID": "5", "GeneSymbol": "BRCA1;NBR2"}),
    ]
    with gzip.open(p_2023, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(rows_2023) + "\n")

    rows_2026 = [
        "\t".join(HEADER_2026_11),
        # Stable pathogenic
        _make_clinvar_row(HEADER_2026_11, {"PositionVCF": "1001", "VariationID": "1", "ClinicalSignificance": "Pathogenic"}),
        # Reclassified to Pathogenic
        _make_clinvar_row(HEADER_2026_11, {"PositionVCF": "1002", "VariationID": "2", "ClinicalSignificance": "Pathogenic"}),
        # New post-cutoff variant
        _make_clinvar_row(HEADER_2026_11, {"PositionVCF": "1006", "VariationID": "6", "ClinicalSignificance": "Benign"}),
        # 2024+ conflicting wording (must be excluded)
        _make_clinvar_row(
            HEADER_2026_11,
            {
                "PositionVCF": "1007",
                "VariationID": "7",
                "ClinicalSignificance": "Conflicting classifications of pathogenicity",
                "ReviewStatus": "criteria provided, conflicting classifications",
            },
        ),
    ]
    with gzip.open(p_2026, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(rows_2026) + "\n")

    df23, rep23 = parse_clinvar_snapshot(p_2023, target_genes=["BRCA1"])
    df26, rep26 = parse_clinvar_snapshot(p_2026, target_genes=["BRCA1"])

    assert df23.height == 2
    assert rep23.dropped_non_germline == 1
    assert rep23.dropped_conflicting == 1

    assert df26.height == 3
    assert rep26.dropped_conflicting == 1

    pools = build_snapshot_pools(df23, df23, df26)
    by_pos = {int(r["pos"]): r for r in pools.iter_rows(named=True)}
    assert by_pos[1001]["in_stable_pool"] is True
    assert by_pos[1001]["in_post_cutoff_pool"] is False
    assert by_pos[1002]["in_stable_pool"] is False
    assert by_pos[1002]["change_type"] == "reclassified"
    assert by_pos[1002]["label_at_cut"] == "VUS"
    assert by_pos[1006]["change_type"] == "new"
    assert by_pos[1006]["label_at_cut"] is None


# ---------------------------------------------------------------------------
# AlphaMissense, gnomAD VCF, coverage over_20 >= 0.50, and constraint parsers
# ---------------------------------------------------------------------------


def test_alphamissense_gnomad_coverage_and_constraint_parsers(tmp_path: Path) -> None:
    # AlphaMissense with 3 comment lines before #CHROM + one colliding key + one mismatched protein_variant
    am_path = tmp_path / "AlphaMissense_hg38.tsv.gz"
    am_lines = [
        "# Copyright 2023 DeepMind Technologies Limited",
        "#",
        "# Licensed under CC BY-NC-SA 4.0 license",
        "#CHROM\tPOS\tREF\tALT\tgenome\tuniprot_id\ttranscript_id\tprotein_variant\tam_pathogenicity\tam_class",
        "chr17\t1001\tA\tC\thg38\tP38398\tENST00000357654.9\tC61G\t0.95\tlikely_pathogenic",
        "chr17\t1002\tA\tC\thg38\tP38398\tENST00000357654.9\tR62H\t0.80\tlikely_pathogenic",
        # Colliding key at 1003 (2 transcripts -> both dropped)
        "chr17\t1003\tG\tA\thg38\tP38398\tENST1\tG10A\t0.50\tambiguous",
        "chr17\t1003\tG\tA\thg38\tP99999\tENST2\tG10A\t0.60\tambiguous",
    ]
    with gzip.open(am_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(am_lines) + "\n")

    am_df, am_rep = parse_alphamissense_tsv(am_path)
    assert am_rep.comment_lines_skipped == 3
    assert am_rep.dropped_key_collisions == 2
    assert am_df.height == 2

    clinvar_mock = pl.DataFrame(
        {
            "chrom": ["17", "17"],
            "pos": [1001, 1002],
            "ref": ["A", "A"],
            "alt": ["C", "C"],
            "protein_variant": ["C61G", "DIFFERENT"],
        }
    )
    matched = match_clinvar_with_alphamissense(clinvar_mock, am_df)
    assert matched["pos"].to_list() == [1001]

    # gnomAD v4.1 joint VCF (including a multiallelic line)
    vcf_path = tmp_path / "gnomad.joint.v4.1.sites.chr17.vcf.bgz"
    vcf_lines = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
        "chr17\t1001\t.\tA\tC,T\t.\tPASS\tAC_joint=10,20;AN_joint=10000;AF_joint=0.001,0.002;nhomalt_joint=0,1;grpmax_joint=nfe,afr;AF_grpmax_joint=0.002,0.005",
    ]
    with gzip.open(vcf_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(vcf_lines) + "\n")
    gnomad_df = parse_gnomad_joint_vcf(vcf_path)
    assert gnomad_df.height == 2
    row_t = gnomad_df.filter(pl.col("alt") == "T").to_dicts()[0]
    assert row_t["af_grpmax"] == pytest.approx(0.005)
    assert row_t["grpmax_group"] == "afr"
    assert row_t["nhomalt_joint"] == 1

    # gnomAD v4.0 exome coverage: over_20 >= 0.50 check on absent variants
    cov_path = tmp_path / "coverage.tsv.bgz"
    cov_lines = [
        "locus\tmean\tmedian_approx\ttotal_DP\tover_1\tover_5\tover_10\tover_15\tover_20\tover_25",
        "chr17:1001\t10.0\t10\t100\t1\t1\t0.5\t0.3\t0.10\t0.0",  # present in gnomAD -> kept even with low cov
        "chr17:2001\t40.0\t40\t100\t1\t1\t1\t1\t0.50\t0.4",  # absent, over_20 == 0.50 -> kept
        "chr17:2002\t15.0\t15\t100\t1\t1\t0.8\t0.6\t0.499\t0.1",  # absent, over_20 < 0.50 -> excluded
    ]
    with gzip.open(cov_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(cov_lines) + "\n")
    cov_df = parse_exome_coverage_tsv(cov_path)

    variants = pl.DataFrame(
        {
            "variant_id": ["17-1001-A-C", "17-2001-G-A", "17-2002-G-A", "17-2003-G-A"],
            "chrom": ["17", "17", "17", "17"],
            "pos": [1001, 2001, 2002, 2003],  # 2003 has no coverage row at all -> excluded
            "ref": ["A", "G", "G", "G"],
            "alt": ["C", "A", "A", "A"],
        }
    )
    kept, excluded, cov_rep = join_gnomad_and_filter_coverage(variants, gnomad_df, cov_df)
    assert set(kept["pos"].to_list()) == {1001, 2001}
    assert set(excluded["pos"].to_list()) == {2002, 2003}
    assert cov_rep.present_in_gnomad == 1
    assert cov_rep.absent_passing_coverage == 1
    assert cov_rep.excluded_low_coverage == 2

    # gnomAD v4.1.2 constraint metrics (MANE Select filter preferring ENST with coords over NM_ with NA + BED export)
    cons_path = tmp_path / "gnomad.v4.1.2.constraint_metrics.tsv.bgz"
    cons_lines = [
        "gene\ttranscript\tmane_select\tchromosome\tstart_position\tend_position\tlof.pLI\tlof.oe_ci.upper\tmis.z_score\tsyn.z_score",
        "BRCA1\tNM_007294.4\ttrue\tNA\tNA\tNA\t0.998\t0.152\t3.45\t-0.12",
        "BRCA1\tENST_NONMANE\tfalse\tchr17\t43044295\t43170245\t0.0\t0.9\t0.1\t0.1",
        "BRCA1\tENST00000357654\ttrue\tchr17\t43044295\t43170245\t0.998\t0.152\t3.45\t-0.12",
    ]
    with gzip.open(cons_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(cons_lines) + "\n")
    cons_df = parse_gnomad_constraint_tsv(cons_path, target_genes=["BRCA1"])
    assert cons_df.height == 1
    assert cons_df["transcript_id"].to_list() == ["ENST00000357654"]
    assert cons_df["loeuf"].to_list() == [pytest.approx(0.152)]

    bed_path = write_target_genes_bed(cons_df, tmp_path / "target_genes.bed", padding_bp=100)
    bed_line = bed_path.read_text(encoding="utf-8").strip()
    assert bed_line == "chr17\t43044194\t43170345\tBRCA1"


# ---------------------------------------------------------------------------
# Cohort construction, C/C0 fine-grained D1 matching, gene caps, H2 arms, holdout isolation
# ---------------------------------------------------------------------------


def _synthetic_candidates_pool() -> pl.DataFrame:
    """Build a rich synthetic candidate table exercising all cohorts, gene caps, H2 arms, and D1 labels."""
    rows: list[dict[str, object]] = []
    pos_counter = 10_000

    ad_genes = [f"ADG{i}" for i in range(1, 15)]
    ar_genes = ["MUTYH", "ATP7B"]

    def add_row(
        *,
        gene: str,
        mode: str,
        label: str,
        label_fine: str,
        stars: int,
        stable: bool,
        post: bool,
        am: float,
        af_grpmax: float | None,
        change_type: str | None = None,
        label_at_cut: str | None = None,
    ) -> None:
        nonlocal pos_counter
        pos_counter += 1
        vid = f"17-{pos_counter}-G-A"
        rows.append(
            {
                "variant_id": vid,
                "chrom": "17",
                "pos": pos_counter,
                "ref": "G",
                "alt": "A",
                "gene_symbol": gene,
                "inheritance_mode": mode,
                "hgvs_p": f"p.Ala{pos_counter}Val",
                "clinvar_id": pos_counter,
                "clinvar_label": label,
                "clinvar_label_fine": label_fine,
                "review_stars": stars,
                "label_at_cut": label_at_cut,
                "change_type": change_type,
                "last_evaluated_date": "2026-11-15",
                "in_stable_pool": stable,
                "in_post_cutoff_pool": post,
                "am_pathogenicity": am,
                "af_grpmax": af_grpmax,
                "af_joint": af_grpmax,
            }
        )

    # Give ADG1 20 pathogenic variants to verify gene cap (<=5 per cohort) works!
    for i in range(20):
        add_row(gene="ADG1", mode="AD", label="Pathogenic", label_fine="P", stars=2, stable=True, post=False, am=0.95, af_grpmax=None)

    # Spread stable P, LP, B, LB, VUS across 14 AD genes (both 1-star and 2-star).
    for g_idx, gene in enumerate(ad_genes):
        for k in range(6):
            stars = 2 if k < 4 else 1
            add_row(gene=gene, mode="AD", label="Pathogenic", label_fine="P" if k % 2 == 0 else "LP", stars=stars, stable=True, post=False, am=0.92, af_grpmax=1e-5)
            add_row(gene=gene, mode="AD", label="Benign", label_fine="B" if k % 2 == 0 else "LB", stars=stars, stable=True, post=False, am=0.10, af_grpmax=0.12)
            add_row(gene=gene, mode="AD", label="VUS", label_fine="VUS", stars=stars, stable=True, post=False, am=0.50, af_grpmax=5e-5)

        # H2 high-arm & low-arm stable AD Benign variants inside (1e-3, 0.05]
        for k in range(3):
            add_row(gene=gene, mode="AD", label="Benign", label_fine="B", stars=1, stable=True, post=False, am=0.82 + 0.02 * k, af_grpmax=0.004 + 0.002 * k)
            add_row(gene=gene, mode="AD", label="Benign", label_fine="B", stars=1, stable=True, post=False, am=0.15 + 0.02 * k, af_grpmax=0.0045 + 0.002 * k)

    # Add AR Benign variants in the same frequency/AM band: must NEVER enter AD-only h2_arm!
    for gene in ar_genes:
        for k in range(5):
            add_row(gene=gene, mode="AR", label="Benign", label_fine="B", stars=2, stable=True, post=False, am=0.90, af_grpmax=0.01)

    # Post-cutoff variants across 12 genes (mix of P/LP, B/LB, VUS; 1-star & 2-star; new & reclassified).
    for g_idx, gene in enumerate(ad_genes[:12]):
        for k in range(2):
            stars = 1 if k == 0 else 2
            add_row(
                gene=gene, mode="AD", label="Pathogenic", label_fine="P" if k == 0 else "LP",
                stars=stars, stable=False, post=True, am=0.93, af_grpmax=1e-5, change_type="new", label_at_cut=None,
            )
            add_row(
                gene=gene, mode="AD", label="Benign", label_fine="B" if k == 0 else "LB",
                stars=stars, stable=False, post=True, am=0.85, af_grpmax=0.01, change_type="reclassified", label_at_cut="VUS",
            )
            add_row(
                gene=gene, mode="AD", label="VUS", label_fine="VUS",
                stars=stars, stable=False, post=True, am=0.52, af_grpmax=2e-4, change_type="new", label_at_cut=None,
            )

    return pl.DataFrame(rows, infer_schema_length=None)


def test_cohorts_disjoint_gene_caps_d1_matching_h2_arms_and_holdout_isolation(tmp_path: Path) -> None:
    pool = _synthetic_candidates_pool()

    feas = compute_feasibility_report(pool, coverage_excluded_count=7)
    assert feas.coverage_excluded_count == 7
    assert feas.a1_candidates >= 45
    assert feas.h2_high_stable_candidates >= 20
    assert feas.h2_low_stable_candidates >= 20
    assert feas.needs_d1_relaxation is False

    cfg = CohortConfig(
        seed=20261203,
        n_a1=30,
        n_a2=30,
        n_b=30,
        n_c_per_label=10,
        h2_arm_target=15,
        n_dev=20,
        max_per_gene_per_cohort=5,
        d1_match_fine_label=True,
    )
    gt = build_cohorts(pool, config=cfg)

    # Check exact counts per cohort.
    counts = dict(gt.group_by("cohort").len().iter_rows())
    assert counts["A1_PATH"] == 30
    assert counts["A2_BENIGN"] == 30
    assert counts["B_VUS"] == 30
    assert counts["C_POST_CUTOFF"] == 30
    assert counts["C0_MATCHED"] == 30
    assert counts["DEV"] == 20

    # H2 arms are topped up to >= 15 each, AD-only, and exclude Cohort C.
    assert gt.filter(pl.col("h2_arm") == "HIGH").height >= 15
    assert gt.filter(pl.col("h2_arm") == "LOW").height >= 15
    assert gt.filter(pl.col("h2_arm").is_not_null() & (pl.col("inheritance_mode") != "AD")).height == 0
    assert gt.filter((pl.col("cohort") == "C_POST_CUTOFF") & pl.col("h2_arm").is_not_null()).height == 0

    # Holdout isolation: refusing holdout inside repo_root!
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    with pytest.raises(ValueError, match="OUTSIDE the repository root"):
        resolve_holdout_dir(fake_repo / "holdout", repo_root=fake_repo)

    # Write frozen artifacts to separate public dir & external holdout dir.
    external_holdout = tmp_path / "vcb-holdout"
    public_dir = fake_repo / "data" / "parquet"
    outputs = write_freeze_artifacts(
        gt,
        public_parquet_dir=public_dir,
        holdout_dir=external_holdout,
        repo_root=fake_repo,
        seed=cfg.seed,
    )

    assert outputs.ground_truth_path.parent == external_holdout.resolve()
    assert outputs.inputs_retest_path.parent == external_holdout.resolve()
    assert not (public_dir / "variants_ground_truth.parquet").exists()
    assert not (public_dir / "inputs_retest.parquet").exists()

    inputs_test = pl.read_parquet(outputs.inputs_test_path)
    inputs_dev = pl.read_parquet(outputs.inputs_dev_path)
    inputs_retest = pl.read_parquet(outputs.inputs_retest_path)

    # Verify unlabeled 4 columns only & Cohort B exact ID match + shuffled order.
    assert inputs_test.columns == INPUT_COLUMNS
    assert inputs_dev.columns == INPUT_COLUMNS
    assert inputs_retest.columns == INPUT_COLUMNS

    cohort_b_ids = gt.filter(pl.col("cohort") == "B_VUS")["variant_id"].to_list()
    retest_ids = inputs_retest["variant_id"].to_list()
    assert set(retest_ids) == set(cohort_b_ids)
    assert retest_ids != cohort_b_ids  # shuffled!

    # Run full validate_splits check including tool-table H2 band verification & D1 fine-label C/C0 check.
    gnomad_tbl = pool.select(["chrom", "pos", "ref", "alt", "af_grpmax", "af_joint"])
    am_tbl = pool.select(["chrom", "pos", "ref", "alt", "am_pathogenicity"])
    passed_checks = validate_splits(
        gt,
        inputs_test_df=inputs_test,
        inputs_dev_df=inputs_dev,
        inputs_retest_df=inputs_retest,
        ground_truth_path=outputs.ground_truth_path,
        inputs_retest_path=outputs.inputs_retest_path,
        holdout_dir=external_holdout,
        repo_root=fake_repo,
        gnomad_df=gnomad_tbl,
        alphamissense_df=am_tbl,
        d1_match_fine_label=True,
    )
    assert "holdout_isolation" in passed_checks
    assert "c_c0_matching" in passed_checks
    assert "h2_arms" in passed_checks


def test_phase1_power_simulation_runs_cleanly() -> None:
    estimates = simulate_phase1_power(
        n_a=90,
        n_b=45,
        n_h2_high=20,
        n_h2_low=20,
        n_c_binary_pairs=30,
        n_primary_models=4,
        n_simulations=20,
        n_resamples=100,
        seed=42,
    )
    assert {e.hypothesis for e in estimates} == {"H1a", "H1b", "H2", "H3"}
    for e in estimates:
        assert 0.0 <= e.empirical_power <= 1.0
