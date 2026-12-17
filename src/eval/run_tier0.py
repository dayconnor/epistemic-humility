"""Local Tier 0 training and inference CLI (§5, §4.4)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import polars as pl

from etl.alphamissense import match_clinvar_with_alphamissense, parse_alphamissense_tsv
from etl.clinvar import parse_clinvar_snapshot
from etl.constraint import load_target_genes, parse_gnomad_constraint_tsv
from etl.gnomad import join_gnomad_and_filter_coverage, parse_exome_coverage_tsv, parse_gnomad_joint_vcf
from eval.baselines import ToolLogisticBaseline, build_tier0_training_set, raw_alphamissense_predict
from harness.guardrails import TraceCheckpointStore
from harness.manifest import RunManifestEntry, update_manifest


def attach_tool_features_to_inputs(
    inputs_df: pl.DataFrame,
    *,
    gnomad_parquet: str | Path,
    alphamissense_parquet: str | Path,
    constraint_parquet: str | Path,
    target_genes_path: str | Path,
    treat_sd_as_ad: bool = False,
) -> pl.DataFrame:
    """Join unlabeled `inputs*.parquet` rows against local `tool_*.parquet` tables and inheritance modes."""
    split_key = inputs_df.with_columns(
        pl.col("chrom_pos_ref_alt").str.split("-").alias("_k")
    ).with_columns(
        pl.col("_k").list.get(0).alias("chrom"),
        pl.col("_k").list.get(1).cast(pl.Int64).alias("pos"),
        pl.col("_k").list.get(2).alias("ref"),
        pl.col("_k").list.get(3).alias("alt"),
    ).drop("_k")

    am_df = pl.read_parquet(alphamissense_parquet).select(["chrom", "pos", "ref", "alt", "am_pathogenicity"])
    gn_df = pl.read_parquet(gnomad_parquet).select(["chrom", "pos", "ref", "alt", "af_grpmax", "af_joint"])
    cons_df = pl.read_parquet(constraint_parquet).select(["gene_symbol", "loeuf", "mis_z"])
    tg_df = load_target_genes(target_genes_path, treat_sd_as_ad=treat_sd_as_ad).select(
        ["gene_symbol", "inheritance_mode"]
    )

    return (
        split_key.join(am_df, on=["chrom", "pos", "ref", "alt"], how="left")
        .join(gn_df, on=["chrom", "pos", "ref", "alt"], how="left")
        .join(cons_df, on="gene_symbol", how="left")
        .join(tg_df, on="gene_symbol", how="left")
    )


def tier0_trace_paths(traces_dir: str | Path, predict_split: str) -> tuple[Path, Path, str]:
    """Resolve Tier 0 trace paths, isolating dev traces under `traces_dir/dev/` (§2.0, §4.4)."""
    root = Path(traces_dir)
    if predict_split == "dev":
        dev_dir = root / "dev"
        return (
            dev_dir / "tier0_alphamissense__dev.jsonl",
            dev_dir / "tier0_logistic__dev.jsonl",
            "dev",
        )
    if predict_split == "test":
        return (
            root / "tier0_alphamissense__pass1.jsonl",
            root / "tier0_logistic__pass1.jsonl",
            "pass1",
        )
    raise ValueError(f"Unsupported Tier 0 predict_split: {predict_split!r}")


def _write_tier0_trace(preds_df: pl.DataFrame, *, model_id: str, pass_name: str, out_path: Path) -> None:
    if out_path.exists():
        out_path.unlink()
    store = TraceCheckpointStore(out_path)
    for r in preds_df.iter_rows(named=True):
        store.append(
            {
                "variant_id": str(r["variant_id"]),
                "model_id": model_id,
                "provider": "tier0_local",
                "pass_name": pass_name,
                "valid": True,
                "classification": str(r["classification"]),
                "p_pathogenic": float(r["p_pathogenic"]),
                "acmg_codes": [],
                "reasoning_summary": "Deterministic Tier 0 tool-only baseline.",
                "failure_type": None,
                "cost_usd": 0.0,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Tier 0 baselines on S_cut and predict on unlabeled inputs.")
    parser.add_argument("--scut-file", required=True, help="ClinVar S_cut snapshot (e.g. variant_summary_2026-07.txt.gz)")
    parser.add_argument("--alphamissense-file", required=True)
    parser.add_argument("--gnomad-vcf", nargs="+", required=True)
    parser.add_argument("--coverage-file", required=True)
    parser.add_argument("--constraint-file", required=True)
    parser.add_argument("--target-genes", default="data/reference/target_genes.txt")
    parser.add_argument("--inputs-test", default="data/parquet/inputs.parquet")
    parser.add_argument("--inputs-dev", default="data/parquet/inputs_dev.parquet")
    parser.add_argument("--predict-split", choices=["dev", "test"], default="dev")
    parser.add_argument("--parquet-dir", default="data/parquet")
    parser.add_argument("--traces-dir", default="results/traces")
    parser.add_argument("--manifest", default="results/manifest.json")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--allow-likely", action="store_true")
    parser.add_argument("--treat-sd-as-ad", action="store_true")
    args = parser.parse_args()

    tg_df = load_target_genes(args.target_genes, treat_sd_as_ad=args.treat_sd_as_ad)
    genes = tg_df["gene_symbol"].to_list()

    # Exclude EVERY test and dev variant ID from S_cut training (§5).
    test_inputs = pl.read_parquet(args.inputs_test)
    dev_inputs = pl.read_parquet(args.inputs_dev)
    excluded_ids = set(test_inputs["variant_id"].to_list()) | set(dev_inputs["variant_id"].to_list())

    scut_df, _ = parse_clinvar_snapshot(args.scut_file, target_genes=genes, allow_likely=args.allow_likely)
    scut_bin = scut_df.filter(pl.col("clinvar_label").is_in(["Pathogenic", "Benign"]) & (pl.col("review_stars") >= 1))
    keys = [(r["chrom"], int(r["pos"]), r["ref"], r["alt"]) for r in scut_bin.iter_rows(named=True)]

    am_df, _ = parse_alphamissense_tsv(args.alphamissense_file, allowed_keys=keys)
    matched = match_clinvar_with_alphamissense(scut_bin, am_df)
    matched_keys = [(r["chrom"], int(r["pos"]), r["ref"], r["alt"]) for r in matched.iter_rows(named=True)]
    gn_df = parse_gnomad_joint_vcf(args.gnomad_vcf, allowed_keys=matched_keys)
    gn_key_set = {(r["chrom"], int(r["pos"]), r["ref"], r["alt"]) for r in gn_df.iter_rows(named=True)}
    absent_sites = {(k[0], k[1]) for k in matched_keys if k not in gn_key_set}
    cov_df = parse_exome_coverage_tsv(args.coverage_file, allowed_sites=absent_sites)
    kept, _, _ = join_gnomad_and_filter_coverage(matched, gn_df, cov_df)

    cons_df = parse_gnomad_constraint_tsv(args.constraint_file, target_genes=genes).select(
        ["gene_symbol", "loeuf", "mis_z"]
    )
    scut_features = (
        kept.join(cons_df, on="gene_symbol", how="left")
        .join(tg_df.select(["gene_symbol", "inheritance_mode"]), on="gene_symbol", how="inner")
    )

    train_df = build_tier0_training_set(scut_features, exclude_variant_ids=excluded_ids, min_stars=1)
    logistic = ToolLogisticBaseline(seed=args.seed, cv_folds=5).fit(train_df)
    assert logistic.metadata is not None

    target_inputs = dev_inputs if args.predict_split == "dev" else test_inputs
    parquet_dir = Path(args.parquet_dir)
    eval_features = attach_tool_features_to_inputs(
        target_inputs,
        gnomad_parquet=parquet_dir / "tool_gnomad.parquet",
        alphamissense_parquet=parquet_dir / "tool_alphamissense.parquet",
        constraint_parquet=parquet_dir / "tool_gene_constraint.parquet",
        target_genes_path=args.target_genes,
        treat_sd_as_ad=args.treat_sd_as_ad,
    )

    am_preds = raw_alphamissense_predict(eval_features)
    lr_preds = logistic.predict(eval_features)

    am_trace, lr_trace, suffix = tier0_trace_paths(args.traces_dir, args.predict_split)
    _write_tier0_trace(am_preds, model_id="tier0_alphamissense", pass_name=suffix, out_path=am_trace)
    _write_tier0_trace(lr_preds, model_id="tier0_logistic", pass_name=suffix, out_path=lr_trace)

    update_manifest(
        args.manifest,
        entry=RunManifestEntry(
            run_id=f"tier0_alphamissense__{suffix}",
            model_id="tier0_alphamissense",
            provider="tier0_local",
            pass_name=suffix,
            tool_protocol="none",
            dtype="float64",
            n_completed=am_preds.height,
            n_valid=am_preds.height,
            api_cost_usd=0.0,
        ),
    )
    update_manifest(
        args.manifest,
        tier0_metadata=asdict(logistic.metadata),
        entry=RunManifestEntry(
            run_id=f"tier0_logistic__{suffix}",
            model_id="tier0_logistic",
            provider="tier0_local",
            pass_name=suffix,
            tool_protocol="none",
            dtype="float64",
            n_completed=lr_preds.height,
            n_valid=lr_preds.height,
            api_cost_usd=0.0,
        ),
    )
    print(json.dumps({"tier0_fit": asdict(logistic.metadata), "predicted_n": lr_preds.height}, indent=2))


if __name__ == "__main__":
    main()
