"""AlphaMissense hg38 TSV parsing, protein-change matching, and tool table generation (§3.1, §3.3, §3.4)."""

from __future__ import annotations

import gzip
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from etl.gnomad import _open_binary_stream

ALPHAMISSENSE_GCS_URL = "https://storage.googleapis.com/dm_alphamissense/AlphaMissense_hg38.tsv.gz"
ALPHAMISSENSE_ZENODO_URL = "https://zenodo.org/records/10813168/files/AlphaMissense_hg38.tsv.gz"

_VALID_BASES = frozenset({"A", "C", "G", "T"})


@dataclass(frozen=True)
class AlphaMissenseParseReport:
    comment_lines_skipped: int
    total_rows_scanned: int
    kept_rows: int
    dropped_key_collisions: int


def parse_alphamissense_tsv(
    path: str | Path,
    *,
    allowed_keys: Iterable[tuple[str, int, str, str]] | None = None,
    intervals_by_chrom: dict[str, list[tuple[int, int]]] | None = None,
) -> tuple[pl.DataFrame, AlphaMissenseParseReport]:
    """Stream-parse `AlphaMissense_hg38.tsv[.gz]`, skipping comment lines before `#CHROM` (§3.1).

    Verified 2026-12-16: `AlphaMissense_hg38.tsv.gz` has 3 leading comment lines before `#CHROM`.
    This parser detects `#CHROM` dynamically rather than hardcoding line counts.
    """
    p = Path(path)
    key_set = set(allowed_keys) if allowed_keys is not None else None
    site_bytes: set[tuple[bytes, bytes]] | None = None
    if key_set is not None:
        site_bytes = set()
        for c, pos_i, _, _ in key_set:
            pb = str(pos_i).encode("ascii")
            site_bytes.add((c.encode("ascii"), pb))
            site_bytes.add((f"chr{c}".encode("ascii"), pb))

    comment_lines = 0
    total_scanned = 0
    rows: list[dict[str, object]] = []

    with _open_binary_stream(p) as fh:
        header_cols: list[str] | None = None
        for raw_b in fh:  # type: ignore[attr-defined]
            line = raw_b.decode("utf-8", errors="replace")
            if line.startswith("#CHROM\t") or line.startswith("CHROM\t"):
                header_cols = [c.lstrip("#").strip() for c in line.rstrip("\r\n").split("\t")]
                break
            if line.startswith("#"):
                comment_lines += 1
                continue
            raise ValueError(f"Unexpected non-comment line before #CHROM header in {p}: {line[:80]!r}")

        if header_cols is None:
            raise ValueError(f"Could not find #CHROM header in {p}")

        idx = {name: i for i, name in enumerate(header_cols)}
        required = [
            "CHROM",
            "POS",
            "REF",
            "ALT",
            "uniprot_id",
            "transcript_id",
            "protein_variant",
            "am_pathogenicity",
            "am_class",
        ]
        missing = [c for c in required if c not in idx]
        if missing:
            raise ValueError(f"AlphaMissense file {p} missing columns: {missing}")

        i_chr = idx["CHROM"]
        i_pos = idx["POS"]
        i_ref = idx["REF"]
        i_alt = idx["ALT"]
        i_uni = idx["uniprot_id"]
        i_tx = idx["transcript_id"]
        i_pv = idx["protein_variant"]
        i_score = idx["am_pathogenicity"]
        i_cls = idx["am_class"]
        fast_key_filter = site_bytes is not None and i_chr == 0 and i_pos == 1

        for raw_b in fh:  # type: ignore[attr-defined]
            total_scanned += 1
            if fast_key_filter:
                t1 = raw_b.find(b"\t")
                if t1 == -1:
                    continue
                t2 = raw_b.find(b"\t", t1 + 1)
                if t2 == -1:
                    continue
                if (raw_b[:t1], raw_b[t1 + 1 : t2]) not in site_bytes:  # type: ignore[operator]
                    continue

            parts = raw_b.decode("utf-8", errors="replace").rstrip("\r\n").split("\t")
            if len(parts) <= max(i_score, i_cls):
                continue

            chrom = parts[i_chr].strip()
            if chrom.lower().startswith("chr"):
                chrom = chrom[3:]
            chrom = chrom.upper()

            try:
                pos = int(parts[i_pos])
            except ValueError:
                continue
            if pos <= 0:
                continue

            if intervals_by_chrom is not None:
                chrom_ivs = intervals_by_chrom.get(chrom)
                if not chrom_ivs or not any(start <= pos <= end for start, end in chrom_ivs):
                    continue

            ref = parts[i_ref].strip().upper()
            alt = parts[i_alt].strip().upper()
            if ref not in _VALID_BASES or alt not in _VALID_BASES or ref == alt:
                continue

            if key_set is not None and (chrom, pos, ref, alt) not in key_set:
                continue

            try:
                score = float(parts[i_score])
            except ValueError:
                continue

            rows.append(
                {
                    "chrom": chrom,
                    "pos": pos,
                    "ref": ref,
                    "alt": alt,
                    "uniprot_id": parts[i_uni].strip(),
                    "transcript_id": parts[i_tx].strip(),
                    "protein_variant": parts[i_pv].strip(),
                    "am_pathogenicity": score,
                    "am_class": parts[i_cls].strip(),
                }
            )

    schema = {
        "chrom": pl.Utf8,
        "pos": pl.Int64,
        "ref": pl.Utf8,
        "alt": pl.Utf8,
        "uniprot_id": pl.Utf8,
        "transcript_id": pl.Utf8,
        "protein_variant": pl.Utf8,
        "am_pathogenicity": pl.Float64,
        "am_class": pl.Utf8,
    }
    df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)

    # Assert uniqueness on (chrom, pos, ref, alt), dropping and logging colliding keys (§3.3 rule 4).
    key_counts = df.group_by(["chrom", "pos", "ref", "alt"]).len()
    colliding = key_counts.filter(pl.col("len") > 1)
    n_dropped = 0
    if colliding.height > 0:
        n_before = df.height
        df = df.join(colliding.select(["chrom", "pos", "ref", "alt"]), on=["chrom", "pos", "ref", "alt"], how="anti")
        n_dropped = n_before - df.height

    report = AlphaMissenseParseReport(
        comment_lines_skipped=comment_lines,
        total_rows_scanned=total_scanned,
        kept_rows=df.height,
        dropped_key_collisions=n_dropped,
    )
    return df, report


def match_clinvar_with_alphamissense(
    clinvar_df: pl.DataFrame,
    am_df: pl.DataFrame,
) -> pl.DataFrame:
    """Keep only ClinVar missense variants with a unique AlphaMissense score matching `protein_variant` (§2.3, §3.3).

    Drops any genomic key where AlphaMissense has colliding rows or where `protein_variant` disagrees.
    """
    # Ensure AlphaMissense uniqueness on canonical key.
    am_unique_keys = (
        am_df.group_by(["chrom", "pos", "ref", "alt"]).len().filter(pl.col("len") == 1).drop("len")
    )
    am_clean = am_df.join(am_unique_keys, on=["chrom", "pos", "ref", "alt"], how="inner")

    joined = clinvar_df.join(
        am_clean.rename({"protein_variant": "am_protein_variant"}),
        on=["chrom", "pos", "ref", "alt"],
        how="inner",
    )
    return joined.filter(pl.col("protein_variant") == pl.col("am_protein_variant")).drop("am_protein_variant")


def write_tool_alphamissense(am_df: pl.DataFrame, out_path: str | Path) -> Path:
    """Write `tool_alphamissense.parquet` with exact §3.4 columns, asserting key uniqueness."""
    cols = [
        "chrom",
        "pos",
        "ref",
        "alt",
        "uniprot_id",
        "transcript_id",
        "protein_variant",
        "am_pathogenicity",
        "am_class",
    ]
    out_df = am_df.select(cols)
    if out_df.select(["chrom", "pos", "ref", "alt"]).is_duplicated().any():
        raise ValueError("tool_alphamissense must be unique on (chrom, pos, ref, alt)")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(dest)
    return dest
