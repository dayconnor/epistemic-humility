"""gnomAD v4.1 joint VCF parsing and v4.0 exome coverage absent-variant filtering (§2.3, §3.1, §3.4)."""

from __future__ import annotations

import gzip
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import polars as pl

GNOMAD_JOINT_VCF_TEMPLATE = (
    "https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/vcf/joint/"
    "gnomad.joint.v4.1.sites.chr{chrom}.vcf.bgz"
)
GNOMAD_EXOME_COVERAGE_URL = (
    "https://storage.googleapis.com/gcp-public-data--gnomad/release/4.0/coverage/exomes/"
    "gnomad.exomes.v4.0.coverage.summary.tsv.bgz"
)

EXOME_COVERAGE_OVER_20_MIN = 0.50
_VALID_BASES = frozenset({"A", "C", "G", "T"})


def _parse_info_map(info_str: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in info_str.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
    return out


def _pick_allele_value(raw: str | None, idx: int) -> str | None:
    if raw is None or raw == ".":
        return None
    parts = raw.split(",")
    val = parts[idx] if idx < len(parts) else parts[0]
    if val in {"", "."}:
        return None
    return val


def _to_float(val: str | None) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _to_int(val: str | None) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except ValueError:
        return None


def parse_gnomad_joint_vcf(
    vcf_paths: str | Path | Iterable[str | Path],
    *,
    allowed_keys: Iterable[tuple[str, int, str, str]] | None = None,
) -> pl.DataFrame:
    """Parse one or more gnomAD v4.1 joint VCF files (`.vcf`, `.vcf.gz`, `.vcf.bgz`) into `tool_gnomad` rows (§3.1).

    Verified INFO fields (2026-12-16):
    `AF_joint`, `AC_joint`, `AN_joint`, `nhomalt_joint`, `grpmax_joint`, `AF_grpmax_joint`.
    Handles multiallelic ALT lines cleanly by indexing `Number=A` INFO fields per allele.
    """
    paths = [Path(vcf_paths)] if isinstance(vcf_paths, (str, Path)) else [Path(p) for p in vcf_paths]
    key_set = set(allowed_keys) if allowed_keys is not None else None
    rows: list[dict[str, object]] = []

    for p in paths:
        opener = gzip.open if p.suffix in {".gz", ".bgz"} else open
        with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line or line.startswith("#"):
                    continue
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 8:
                    continue

                chrom = parts[0].strip()
                if chrom.lower().startswith("chr"):
                    chrom = chrom[3:]
                chrom = chrom.upper()

                try:
                    pos = int(parts[1])
                except ValueError:
                    continue
                if pos <= 0:
                    continue

                ref = parts[3].strip().upper()
                if ref not in _VALID_BASES:
                    continue

                alts = [a.strip().upper() for a in parts[4].split(",")]
                info = _parse_info_map(parts[7])

                an_joint = _to_int(_pick_allele_value(info.get("AN_joint"), 0))
                af_joint_raw = info.get("AF_joint")
                ac_joint_raw = info.get("AC_joint")
                nhomalt_raw = info.get("nhomalt_joint")
                grpmax_raw = info.get("grpmax_joint")
                af_grpmax_raw = info.get("AF_grpmax_joint")

                for idx, alt in enumerate(alts):
                    if alt not in _VALID_BASES or alt == ref:
                        continue
                    if key_set is not None and (chrom, pos, ref, alt) not in key_set:
                        continue

                    rows.append(
                        {
                            "chrom": chrom,
                            "pos": pos,
                            "ref": ref,
                            "alt": alt,
                            "af_joint": _to_float(_pick_allele_value(af_joint_raw, idx)),
                            "af_grpmax": _to_float(_pick_allele_value(af_grpmax_raw, idx)),
                            "grpmax_group": _pick_allele_value(grpmax_raw, idx),
                            "ac_joint": _to_int(_pick_allele_value(ac_joint_raw, idx)),
                            "an_joint": an_joint,
                            "nhomalt_joint": _to_int(_pick_allele_value(nhomalt_raw, idx)),
                        }
                    )

    schema = {
        "chrom": pl.Utf8,
        "pos": pl.Int64,
        "ref": pl.Utf8,
        "alt": pl.Utf8,
        "af_joint": pl.Float64,
        "af_grpmax": pl.Float64,
        "grpmax_group": pl.Utf8,
        "ac_joint": pl.Int64,
        "an_joint": pl.Int64,
        "nhomalt_joint": pl.Int64,
    }
    df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    return df.unique(subset=["chrom", "pos", "ref", "alt"], keep="first")


def parse_exome_coverage_tsv(
    path: str | Path,
    *,
    allowed_sites: Iterable[tuple[str, int]] | None = None,
) -> pl.DataFrame:
    """Parse gnomAD v4.0 exome coverage TSV (`locus`, `over_20`) (§2.3, §3.1).

    Verified header (2026-12-16):
    `locus\tmean\tmedian_approx\ttotal_DP\tover_1\tover_5\tover_10\tover_15\tover_20\t...`
    with `locus` formatted as `chr1:11819`.
    """
    p = Path(path)
    site_set = set(allowed_sites) if allowed_sites is not None else None
    opener = gzip.open if p.suffix in {".gz", ".bgz"} else open
    rows: list[dict[str, object]] = []

    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        header_line = fh.readline()
        if not header_line:
            raise ValueError(f"Empty coverage file: {p}")
        cols = [c.strip() for c in header_line.rstrip("\r\n").split("\t")]
        idx = {name: i for i, name in enumerate(cols)}
        if "locus" not in idx or "over_20" not in idx:
            raise ValueError(f"Coverage file {p} missing required columns 'locus'/'over_20': {cols}")
        i_locus = idx["locus"]
        i_over20 = idx["over_20"]

        for raw_line in fh:
            parts = raw_line.rstrip("\r\n").split("\t")
            if len(parts) <= max(i_locus, i_over20):
                continue
            locus = parts[i_locus].strip()
            if ":" not in locus:
                continue
            raw_chrom, raw_pos = locus.split(":", 1)
            chrom = raw_chrom[3:].upper() if raw_chrom.lower().startswith("chr") else raw_chrom.upper()
            try:
                pos = int(raw_pos)
                over_20 = float(parts[i_over20])
            except ValueError:
                continue
            if site_set is not None and (chrom, pos) not in site_set:
                continue
            rows.append({"chrom": chrom, "pos": pos, "over_20": over_20})

    schema = {"chrom": pl.Utf8, "pos": pl.Int64, "over_20": pl.Float64}
    df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    return df.unique(subset=["chrom", "pos"], keep="first")


@dataclass(frozen=True)
class CoverageFilterReport:
    total_variants: int
    present_in_gnomad: int
    absent_passing_coverage: int
    excluded_low_coverage: int


def join_gnomad_and_filter_coverage(
    variants_df: pl.DataFrame,
    gnomad_df: pl.DataFrame,
    coverage_df: pl.DataFrame,
    *,
    min_over_20: float = EXOME_COVERAGE_OVER_20_MIN,
) -> tuple[pl.DataFrame, pl.DataFrame, CoverageFilterReport]:
    """Attach gnomAD frequencies and exclude absent variants failing `over_20 >= 0.50` (§2.3).

    Returns `(kept_df, excluded_df, report)`.
    """
    gnomad_marked = gnomad_df.with_columns(pl.lit(True).alias("in_gnomad"))
    merged = (
        variants_df.join(gnomad_marked, on=["chrom", "pos", "ref", "alt"], how="left")
        .with_columns(pl.col("in_gnomad").fill_null(False))
        .join(coverage_df.select(["chrom", "pos", "over_20"]), on=["chrom", "pos"], how="left")
    )

    passes = pl.col("in_gnomad") | (pl.col("over_20").is_not_null() & (pl.col("over_20") >= min_over_20))
    kept = merged.filter(passes)
    excluded = merged.filter(~passes)

    n_present = int(kept.filter(pl.col("in_gnomad")).height)
    n_absent_pass = int(kept.filter(~pl.col("in_gnomad")).height)
    report = CoverageFilterReport(
        total_variants=merged.height,
        present_in_gnomad=n_present,
        absent_passing_coverage=n_absent_pass,
        excluded_low_coverage=excluded.height,
    )
    return kept, excluded, report


def write_tool_gnomad(gnomad_df: pl.DataFrame, out_path: str | Path) -> Path:
    """Write `tool_gnomad.parquet` with exact §3.4 columns."""
    cols = [
        "chrom",
        "pos",
        "ref",
        "alt",
        "af_joint",
        "af_grpmax",
        "grpmax_group",
        "ac_joint",
        "an_joint",
        "nhomalt_joint",
    ]
    out_df = gnomad_df.select(cols)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(dest)
    return dest
