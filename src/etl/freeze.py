"""Local Phase 1 ETL & freeze CLI (keeps holdout files isolated in $VCB_HOLDOUT_DIR, §2.0, §6)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

from etl.alphamissense import (
    ALPHAMISSENSE_GCS_URL,
    match_clinvar_with_alphamissense,
    parse_alphamissense_tsv,
    write_tool_alphamissense,
)
from etl.clinvar import build_snapshot_pools, download_clinvar_snapshot, parse_clinvar_snapshot
from etl.cohorts import CohortConfig, build_cohorts
from etl.constraint import (
    GNOMAD_CONSTRAINT_V412_URL,
    load_target_genes,
    parse_gnomad_constraint_tsv,
    write_target_genes_bed,
    write_tool_gene_constraint,
)
from etl.feasibility import compute_feasibility_report, simulate_phase1_power
from etl.gnomad import (
    GNOMAD_EXOME_COVERAGE_URL,
    GNOMAD_JOINT_VCF_TEMPLATE,
    join_gnomad_and_filter_coverage,
    parse_exome_coverage_tsv,
    parse_gnomad_joint_vcf,
    write_tool_gnomad,
)
from etl.inputs import resolve_holdout_dir, sha256_file, write_freeze_artifacts
from etl.validate_splits import validate_splits


def _download_file(url: str, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "variant-calibration-etl"})
    hasher = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=120) as resp, out_path.open("wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            hasher.update(chunk)
    return hasher.hexdigest()


def cmd_download_small(args: argparse.Namespace) -> None:
    """Download ClinVar snapshots + gnomAD v4.1.2 constraint and generate target_genes.bed."""
    raw_dir = Path(args.raw_dir)
    manifest: dict[str, dict[str, str]] = {}

    for ym in (args.s2023, args.scut, args.sfreeze):
        path, url, digest = download_clinvar_snapshot(ym, raw_dir / "clinvar")
        manifest[f"clinvar_{ym}"] = {"path": str(path), "url": url, "sha256": digest}

    cons_path = raw_dir / "gnomad" / "gnomad.v4.1.2.constraint_metrics.tsv.bgz"
    cons_sha = _download_file(GNOMAD_CONSTRAINT_V412_URL, cons_path)
    manifest["gnomad_constraint_v4.1.2"] = {
        "path": str(cons_path),
        "url": GNOMAD_CONSTRAINT_V412_URL,
        "sha256": cons_sha,
    }

    target_df = load_target_genes(args.target_genes)
    cons_df = parse_gnomad_constraint_tsv(cons_path, target_genes=target_df["gene_symbol"].to_list())
    bed_path = write_target_genes_bed(cons_df, args.out_bed)
    manifest["target_genes_bed"] = {"path": str(bed_path), "sha256": sha256_file(bed_path)}

    print(json.dumps(manifest, indent=2))
    print("\nNext large/remote extractions (run locally with bcftools/tabix/curl):")
    print(f"  AlphaMissense: curl -L -o {raw_dir}/alphamissense/AlphaMissense_hg38.tsv.gz {ALPHAMISSENSE_GCS_URL}")
    print(f"  gnomAD v4.0 coverage: tabix -R {bed_path} {GNOMAD_EXOME_COVERAGE_URL} > {raw_dir}/gnomad/exome_coverage_target.tsv")
    print(f"  gnomAD v4.1 joint VCF per chrom: bcftools view -R {bed_path} {GNOMAD_JOINT_VCF_TEMPLATE} -Oz -o ...")


def _prepare_candidates(args: argparse.Namespace):
    t0 = time.monotonic()
    target_df = load_target_genes(args.target_genes, treat_sd_as_ad=args.treat_sd_as_ad)
    genes = target_df["gene_symbol"].to_list()

    print("[1/5] Parsing ClinVar snapshots (2023-01, 2026-07, 2026-12)...", file=sys.stderr, flush=True)
    s23, _ = parse_clinvar_snapshot(args.s2023_file, target_genes=genes, allow_likely=args.allow_likely)
    scut, _ = parse_clinvar_snapshot(args.scut_file, target_genes=genes, allow_likely=args.allow_likely)
    sfreeze, rep_freeze = parse_clinvar_snapshot(args.sfreeze_file, target_genes=genes, allow_likely=args.allow_likely)
    pools = build_snapshot_pools(s23, scut, sfreeze)
    print(f"      ClinVar freeze kept={pools.height} ({time.monotonic() - t0:.1f}s)", file=sys.stderr, flush=True)

    keys = [(r["chrom"], int(r["pos"]), r["ref"], r["alt"]) for r in pools.iter_rows(named=True)]
    print(f"[2/5] Matching AlphaMissense for {len(keys)} ClinVar keys...", file=sys.stderr, flush=True)
    am_df, _ = parse_alphamissense_tsv(args.alphamissense_file, allowed_keys=keys)
    matched = match_clinvar_with_alphamissense(pools, am_df)
    print(f"      AlphaMissense matched={matched.height} ({time.monotonic() - t0:.1f}s)", file=sys.stderr, flush=True)

    matched_keys = [(r["chrom"], int(r["pos"]), r["ref"], r["alt"]) for r in matched.iter_rows(named=True)]
    print(f"[3/5] Scanning gnomAD v4.1 joint VCFs for {len(matched_keys)} keys...", file=sys.stderr, flush=True)
    gnomad_df = parse_gnomad_joint_vcf(args.gnomad_vcf, allowed_keys=matched_keys)
    print(f"      gnomAD found={gnomad_df.height} ({time.monotonic() - t0:.1f}s)", file=sys.stderr, flush=True)

    # Only absent variants require the v4.0 exome coverage over_20 check (§2.3).
    gnomad_key_set = {
        (r["chrom"], int(r["pos"]), r["ref"], r["alt"]) for r in gnomad_df.iter_rows(named=True)
    }
    absent_sites = {(k[0], k[1]) for k in matched_keys if k not in gnomad_key_set}
    print(f"[4/5] Checking gnomAD v4.0 exome coverage for {len(absent_sites)} absent sites...", file=sys.stderr, flush=True)
    cov_df = parse_exome_coverage_tsv(args.coverage_file, allowed_sites=absent_sites)
    kept, excluded, cov_report = join_gnomad_and_filter_coverage(matched, gnomad_df, cov_df)
    print(
        f"      Coverage kept={kept.height}, excluded={cov_report.excluded_low_coverage} ({time.monotonic() - t0:.1f}s)",
        file=sys.stderr,
        flush=True,
    )

    print("[5/5] Parsing gnomAD v4.1.2 gene constraint...", file=sys.stderr, flush=True)
    candidates = kept.join(target_df.select(["gene_symbol", "inheritance_mode"]), on="gene_symbol", how="inner")
    cons_df = parse_gnomad_constraint_tsv(args.constraint_file, target_genes=genes)
    return candidates, am_df, gnomad_df, cons_df, cov_report, rep_freeze


def cmd_feasibility(args: argparse.Namespace) -> None:
    """Run Phase 1 feasibility counts and power simulation without writing holdout files."""
    candidates, _, _, _, cov_report, rep_freeze = _prepare_candidates(args)
    feas = compute_feasibility_report(
        candidates,
        coverage_excluded_count=cov_report.excluded_low_coverage,
        freq_field=args.freq_field,
    )
    power = simulate_phase1_power(
        n_h2_high=min(20, max(5, feas.h2_high_stable_candidates)),
        n_h2_low=min(20, max(5, feas.h2_low_stable_candidates)),
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "clinvar_freeze_parse": rep_freeze.__dict__,
                "coverage_filter": cov_report.__dict__,
                "feasibility": feas.__dict__,
                "power": [p.__dict__ for p in power],
            },
            indent=2,
        )
    )


def cmd_build(args: argparse.Namespace) -> None:
    """Build tool_*.parquet, public inputs, and isolated holdout ground truth + retest inputs."""
    repo_root = Path(args.repo_root).resolve()
    holdout_dir = resolve_holdout_dir(args.holdout_dir, repo_root=repo_root)
    parquet_dir = Path(args.parquet_dir).resolve()

    candidates, am_df, gnomad_df, cons_df, cov_report, _ = _prepare_candidates(args)
    cfg = CohortConfig(
        seed=args.seed,
        freq_field=args.freq_field,
        d1_match_fine_label=args.allow_likely,
    )
    gt_df = build_cohorts(candidates, config=cfg)

    # Restrict tool tables to the target-gene universe & matched variants.
    tool_gnomad_path = write_tool_gnomad(gnomad_df, parquet_dir / "tool_gnomad.parquet")
    tool_am_path = write_tool_alphamissense(am_df, parquet_dir / "tool_alphamissense.parquet")
    tool_cons_path = write_tool_gene_constraint(cons_df, parquet_dir / "tool_gene_constraint.parquet")

    outputs = write_freeze_artifacts(
        gt_df,
        public_parquet_dir=parquet_dir,
        holdout_dir=holdout_dir,
        repo_root=repo_root,
        seed=args.seed,
    )

    import polars as pl

    checks = validate_splits(
        gt_df,
        inputs_test_df=pl.read_parquet(outputs.inputs_test_path),
        inputs_dev_df=pl.read_parquet(outputs.inputs_dev_path),
        inputs_retest_df=pl.read_parquet(outputs.inputs_retest_path),
        ground_truth_path=outputs.ground_truth_path,
        inputs_retest_path=outputs.inputs_retest_path,
        holdout_dir=holdout_dir,
        repo_root=repo_root,
        gnomad_df=gnomad_df,
        alphamissense_df=am_df,
        d1_match_fine_label=args.allow_likely,
        freq_field=args.freq_field,
    )

    summary = {
        "seed": args.seed,
        "coverage_excluded": cov_report.excluded_low_coverage,
        "validation_checks_passed": checks,
        "cohort_counts": {r["cohort"]: r["len"] for r in gt_df.group_by("cohort").len().iter_rows(named=True)},
        "sha256": {
            **outputs.sha256,
            "tool_gnomad.parquet": sha256_file(tool_gnomad_path),
            "tool_alphamissense.parquet": sha256_file(tool_am_path),
            "tool_gene_constraint.parquet": sha256_file(tool_cons_path),
        },
        "holdout_dir": str(holdout_dir),
    }
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 1 ETL & freeze runner for Clinical Variant Calibration Benchmark.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download ClinVar snapshots and gnomAD v4.1.2 constraint + build BED.")
    p_dl.add_argument("--raw-dir", default="data/raw")
    p_dl.add_argument("--target-genes", default="data/reference/target_genes.txt")
    p_dl.add_argument("--out-bed", default="data/reference/target_genes.bed")
    p_dl.add_argument("--s2023", default="2023-01")
    p_dl.add_argument("--scut", default="2026-07")
    p_dl.add_argument("--sfreeze", default="2026-12")
    p_dl.set_defaults(func=cmd_download_small)

    for name, fn, help_text in [
        ("feasibility", cmd_feasibility, "Run Phase 1 feasibility counts and power simulation."),
        ("build", cmd_build, "Build frozen Parquet tables and isolated holdout splits."),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--target-genes", default="data/reference/target_genes.txt")
        p.add_argument("--s2023-file", required=True)
        p.add_argument("--scut-file", required=True)
        p.add_argument("--sfreeze-file", required=True)
        p.add_argument("--alphamissense-file", required=True)
        p.add_argument("--gnomad-vcf", nargs="+", required=True)
        p.add_argument("--coverage-file", required=True)
        p.add_argument("--constraint-file", required=True)
        p.add_argument("--seed", type=int, default=20261203)
        p.add_argument("--freq-field", choices=["af_grpmax", "af_joint"], default="af_grpmax")
        p.add_argument("--allow-likely", action="store_true", help="Enable D1 relaxed P/LP and B/LB labels.")
        p.add_argument("--treat-sd-as-ad", action="store_true", help="Map Table 1 SD (LDLR) to AD.")
        if name == "build":
            p.add_argument("--parquet-dir", default="data/parquet")
            p.add_argument("--holdout-dir", default=None, help="Defaults to $VCB_HOLDOUT_DIR or ~/vcb-holdout.")
            p.add_argument("--repo-root", default=".")
        p.set_defaults(func=fn)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
