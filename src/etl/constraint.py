"""Target gene reference loader, gnomAD v4.1.2 constraint table builder, and BED export (§2.3, §3.1, §3.4)."""

from __future__ import annotations

import gzip
from collections.abc import Iterable
from pathlib import Path

import polars as pl

GNOMAD_CONSTRAINT_V412_URL = (
    "https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1.2/constraint/"
    "gnomad.v4.1.2.constraint_metrics.tsv.bgz"
)

VALID_INHERITANCE_MODES: frozenset[str] = frozenset({"AD", "AR", "XL", "SD"})


def load_target_genes(
    path: str | Path,
    *,
    treat_sd_as_ad: bool = False,
) -> pl.DataFrame:
    """Load `data/reference/target_genes.txt` (ACMG SF v3.3 Table 1).

    `LDLR` is listed as `SD` (semidominant) in ACMG SF v3.3 Table 1. By default it is
    kept verbatim as `SD`; set `treat_sd_as_ad=True` only if explicitly decided before freeze.
    """
    p = Path(path)
    rows: list[dict[str, str]] = []
    header: list[str] | None = None
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split("\t")
            if header is None:
                header = parts
                continue
            rec = dict(zip(header, parts, strict=True))
            mode = rec["inheritance_mode"].strip().upper()
            if mode not in VALID_INHERITANCE_MODES:
                raise ValueError(f"Unsupported inheritance_mode {mode!r} for gene {rec['gene_symbol']!r}")
            if treat_sd_as_ad and mode == "SD":
                mode = "AD"
            rows.append(
                {
                    "gene_symbol": rec["gene_symbol"].strip(),
                    "inheritance_mode": mode,
                    "sf_version": rec.get("sf_version", "").strip(),
                    "category": rec.get("category", "").strip(),
                }
            )

    if not rows:
        raise ValueError(f"No genes loaded from {p}")
    df = pl.DataFrame(rows)
    if df["gene_symbol"].is_duplicated().any():
        raise ValueError(f"Duplicate gene symbols in {p}")
    return df


def _is_truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in {"true", "1", "t", "yes"}


def _to_float(val: str | None) -> float | None:
    s = (val or "").strip()
    if not s or s.lower() in {"na", "nan", "null", "none", "."}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _to_int(val: str | None) -> int | None:
    s = (val or "").strip()
    if not s or s.lower() in {"na", "nan", "null", "none", "."}:
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def parse_gnomad_constraint_tsv(
    path: str | Path,
    *,
    target_genes: Iterable[str] | None = None,
) -> pl.DataFrame:
    """Parse `gnomad.v4.1.2.constraint_metrics.tsv[.bgz]`, keeping the MANE Select row per gene (§3.1).

    Verified columns (2026-12-16):
    `gene`, `transcript`, `mane_select`, `lof.pLI`, `lof.oe_ci.upper`, `mis.z_score`, `syn.z_score`,
    plus `chromosome`, `start_position`, `end_position` for BED generation.
    """
    p = Path(path)
    gene_filter = {g.strip().upper() for g in target_genes} if target_genes is not None else None
    opener = gzip.open if p.suffix in {".gz", ".bgz"} else open

    rows: list[dict[str, object]] = []
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        header_line = fh.readline()
        if not header_line:
            raise ValueError(f"Empty constraint file: {p}")
        cols = [c.strip() for c in header_line.rstrip("\r\n").split("\t")]
        idx = {name: i for i, name in enumerate(cols)}

        required = [
            "gene",
            "transcript",
            "mane_select",
            "lof.pLI",
            "lof.oe_ci.upper",
            "mis.z_score",
            "syn.z_score",
        ]
        missing = [c for c in required if c not in idx]
        if missing:
            raise ValueError(f"Constraint file {p} missing columns: {missing}")

        i_gene = idx["gene"]
        i_tx = idx["transcript"]
        i_mane = idx["mane_select"]
        i_pli = idx["lof.pLI"]
        i_loeuf = idx["lof.oe_ci.upper"]
        i_mis = idx["mis.z_score"]
        i_syn = idx["syn.z_score"]
        i_chr = idx.get("chromosome")
        i_start = idx.get("start_position")
        i_end = idx.get("end_position")

        for raw_line in fh:
            parts = raw_line.rstrip("\r\n").split("\t")
            if len(parts) <= max(i_gene, i_tx, i_mane, i_pli, i_loeuf, i_mis, i_syn):
                continue
            if not _is_truthy(parts[i_mane]):
                continue
            gene_sym = parts[i_gene].strip()
            if gene_filter is not None and gene_sym.upper() not in gene_filter:
                continue

            chrom = None
            if i_chr is not None and len(parts) > i_chr:
                c = parts[i_chr].strip()
                if c and c.upper() not in {"NA", "NULL", "NONE", "."}:
                    chrom = c[3:].upper() if c.lower().startswith("chr") else c.upper()

            tx_id = parts[i_tx].strip()
            start_pos = _to_int(parts[i_start]) if i_start is not None and len(parts) > i_start else None
            end_pos = _to_int(parts[i_end]) if i_end is not None and len(parts) > i_end else None

            rows.append(
                {
                    "gene_symbol": gene_sym,
                    "transcript_id": tx_id,
                    "pli": _to_float(parts[i_pli]),
                    "loeuf": _to_float(parts[i_loeuf]),
                    "mis_z": _to_float(parts[i_mis]),
                    "syn_z": _to_float(parts[i_syn]),
                    "chrom": chrom,
                    "start_pos": start_pos,
                    "end_pos": end_pos,
                    "_prefer_rank": (
                        0 if (tx_id.startswith("ENST") and chrom is not None and start_pos is not None) else
                        1 if tx_id.startswith("ENST") else
                        2
                    ),
                }
            )

    schema = {
        "gene_symbol": pl.Utf8,
        "transcript_id": pl.Utf8,
        "pli": pl.Float64,
        "loeuf": pl.Float64,
        "mis_z": pl.Float64,
        "syn_z": pl.Float64,
        "chrom": pl.Utf8,
        "start_pos": pl.Int64,
        "end_pos": pl.Int64,
        "_prefer_rank": pl.Int32,
    }
    df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    return (
        df.sort(["gene_symbol", "_prefer_rank", "transcript_id"])
        .unique(subset=["gene_symbol"], keep="first")
        .drop("_prefer_rank")
        .sort("gene_symbol")
    )


def write_tool_gene_constraint(constraint_df: pl.DataFrame, out_path: str | Path) -> Path:
    """Write `tool_gene_constraint.parquet` with exact §3.4 columns."""
    cols = ["gene_symbol", "transcript_id", "pli", "loeuf", "mis_z", "syn_z"]
    out_df = constraint_df.select(cols)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(dest)
    return dest


def write_target_genes_bed(
    constraint_df: pl.DataFrame,
    out_bed: str | Path,
    *,
    padding_bp: int = 1000,
    chr_prefix: bool = True,
) -> Path:
    """Write `data/reference/target_genes.bed` (0-based half-open intervals) for `bcftools view -R` (§3.1, §6)."""
    required = {"chrom", "start_pos", "end_pos", "gene_symbol"}
    if not required.issubset(set(constraint_df.columns)):
        raise ValueError(f"constraint_df must contain {sorted(required)} to export BED intervals")

    valid = constraint_df.filter(
        pl.col("chrom").is_not_null() & pl.col("start_pos").is_not_null() & pl.col("end_pos").is_not_null()
    ).sort(["chrom", "start_pos", "end_pos"])

    dest = Path(out_bed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for row in valid.iter_rows(named=True):
            c = str(row["chrom"])
            chrom_out = f"chr{c}" if chr_prefix and not c.startswith("chr") else c
            start0 = max(0, int(row["start_pos"]) - 1 - padding_bp)
            end0 = int(row["end_pos"]) + padding_bp
            fh.write(f"{chrom_out}\t{start0}\t{end0}\t{row['gene_symbol']}\n")
    return dest
