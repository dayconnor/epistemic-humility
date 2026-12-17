"""ClinVar monthly snapshot download, missense parsing, star mapping, and pool diffing (§2.1, §3.3, §3.5)."""

from __future__ import annotations

import gzip
import hashlib
import re
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from etl.gnomad import _open_binary_stream

CLINVAR_ARCHIVE_BASE = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/archive"

# Standard 20 amino acids (3-letter -> 1-letter); deliberately excludes Ter/Stop/Sec/Pyl.
AA3_TO_AA1: dict[str, str] = {
    "Ala": "A",
    "Arg": "R",
    "Asn": "N",
    "Asp": "D",
    "Cys": "C",
    "Gln": "Q",
    "Glu": "E",
    "Gly": "G",
    "His": "H",
    "Ile": "I",
    "Leu": "L",
    "Lys": "K",
    "Met": "M",
    "Phe": "F",
    "Pro": "P",
    "Ser": "S",
    "Thr": "T",
    "Trp": "W",
    "Tyr": "Y",
    "Val": "V",
}

_MISSENSE_RE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")
_VALID_BASES = frozenset({"A", "C", "G", "T"})


@dataclass(frozen=True)
class ParsedMissense:
    hgvs_p: str  # e.g. "p.Cys61Gly"
    protein_variant: str  # 1-letter e.g. "C61G"


def candidate_clinvar_urls(release_ym: str) -> tuple[str, str]:
    """Return both archive URLs to try for a ClinVar monthly release (`YYYY-MM`, §2.1).

    Current-year releases sit directly under `archive/` and move to `archive/YYYY/` in January.
    """
    if not re.fullmatch(r"\d{4}-\d{2}", release_ym):
        raise ValueError(f"release_ym must be YYYY-MM, got {release_ym!r}")
    year = release_ym.split("-")[0]
    fname = f"variant_summary_{release_ym}.txt.gz"
    return (
        f"{CLINVAR_ARCHIVE_BASE}/{fname}",
        f"{CLINVAR_ARCHIVE_BASE}/{year}/{fname}",
    )


def download_clinvar_snapshot(release_ym: str, dest_dir: str | Path) -> tuple[Path, str, str]:
    """Download a pinned ClinVar monthly release, trying both archive paths (§2.1).

    Returns `(local_path, resolved_url, sha256_hex)`.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out_path = dest / f"variant_summary_{release_ym}.txt.gz"

    last_err: Exception | None = None
    resolved_url = ""
    for url in candidate_clinvar_urls(release_ym):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "variant-calibration-etl"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                hasher = hashlib.sha256()
                with out_path.open("wb") as fh:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        hasher.update(chunk)
                resolved_url = url
                return out_path, resolved_url, hasher.hexdigest()
        except urllib.error.URLError as exc:
            last_err = exc
            continue

    raise RuntimeError(f"Failed to download ClinVar {release_ym} from archive URLs: {last_err}")


def parse_missense_protein_change(name: str | None) -> ParsedMissense | None:
    """Parse missense protein change from ClinVar `Name` (§3.3 rule 2).

    Accepts `...(p.Cys61Gly)` -> `hgvs_p='p.Cys61Gly'`, `protein_variant='C61G'`.
    Rejects `Ter` on either side, synonymous (`=` or identical AA), and unparseable strings.
    """
    if not isinstance(name, str) or not name:
        return None
    if "=" in name and "(p." in name:
        # Explicitly reject synonymous notation like (p.Leu10=)
        pass
    match = _MISSENSE_RE.search(name)
    if not match:
        return None
    aa1_3, pos_str, aa2_3 = match.group(1), match.group(2), match.group(3)
    if aa1_3 == "Ter" or aa2_3 == "Ter":
        return None
    aa1 = AA3_TO_AA1.get(aa1_3)
    aa2 = AA3_TO_AA1.get(aa2_3)
    if aa1 is None or aa2 is None:
        return None
    if aa1 == aa2:
        # Reject synonymous substitutions written in 3-letter form (e.g. p.Gly12Gly)
        return None
    pos = int(pos_str)
    if pos <= 0:
        return None
    return ParsedMissense(
        hgvs_p=f"p.{aa1_3}{pos}{aa2_3}",
        protein_variant=f"{aa1}{pos}{aa2}",
    )


def is_single_gene_symbol(gene_symbol: str | None) -> bool:
    """Reject empty, '-', or multi-gene ClinVar `GeneSymbol` values (§3.3 rule 2)."""
    if not isinstance(gene_symbol, str):
        return False
    sym = gene_symbol.strip()
    if not sym or sym == "-":
        return False
    return not any(sep in sym for sep in (";", ",", "|", " ", "/"))


def is_germline_origin(origin_simple: str | None, *, include_unknown: bool = False) -> bool:
    """Keep germline-containing `OriginSimple` records, excluding pure `somatic` (§3.3 rule 1)."""
    if not isinstance(origin_simple, str):
        return False
    norm = origin_simple.strip().lower()
    if "germline" in norm:
        return True
    if include_unknown and norm in {"unknown", "not provided"}:
        return True
    return False


def is_conflicting_clinvar(clinical_significance: str | None, review_status: str | None) -> bool:
    """Detect ClinVar conflicting-interpretation/classification records across pre/post-2024 wording (§3.3 rule 5)."""
    cs = (clinical_significance or "").strip().lower()
    rs = (review_status or "").strip().lower()
    if (
        "conflicting interpretations of pathogenicity" in cs
        or "conflicting classifications of pathogenicity" in cs
    ):
        return True
    if "conflicting interpretations" in rs or "conflicting classifications" in rs:
        return True
    return False


def map_review_status_to_stars(review_status: str | None) -> int:
    """Map ClinVar `ReviewStatus` to 0-4 stars (§3.5)."""
    rs = (review_status or "").strip().lower()
    if rs == "practice guideline":
        return 4
    if rs == "reviewed by expert panel":
        return 3
    if rs == "criteria provided, multiple submitters, no conflicts":
        return 2
    if rs == "criteria provided, single submitter":
        return 1
    if rs in {
        "criteria provided, conflicting classifications",
        "criteria provided, conflicting interpretations",
    }:
        return 1
    return 0


def map_clinvar_significance(
    clinical_significance: str | None,
    *,
    allow_likely: bool = False,
) -> tuple[str | None, str | None]:
    """Map ClinVar `ClinicalSignificance` to `(clinvar_label_3class, clinvar_label_fine)` (§0.1 D1, §3.4).

    Under D1 default (`allow_likely=False`), only exact `Pathogenic`, `Benign`, and
    `Uncertain significance` receive a non-null 3-class label. Under D1 relaxed
    (`allow_likely=True`), `Likely pathogenic` / `Pathogenic/Likely pathogenic` and
    `Likely benign` / `Benign/Likely benign` also map to `Pathogenic` / `Benign`.
    """
    cs = (clinical_significance or "").strip()
    cs_lower = cs.lower()

    if cs_lower == "pathogenic":
        return "Pathogenic", "P"
    if cs_lower in {"likely pathogenic", "pathogenic/likely pathogenic"}:
        return ("Pathogenic" if allow_likely else None), "LP"
    if cs_lower == "benign":
        return "Benign", "B"
    if cs_lower in {"likely benign", "benign/likely benign"}:
        return ("Benign" if allow_likely else None), "LB"
    if cs_lower == "uncertain significance":
        return "VUS", "VUS"
    return None, None


def _normalize_chrom(chrom: str | None) -> str:
    c = (chrom or "").strip()
    if c.lower().startswith("chr"):
        c = c[3:]
    return c.upper()


@dataclass(frozen=True)
class ClinVarParseReport:
    total_rows_scanned: int
    kept_rows: int
    dropped_conflicting: int
    dropped_non_germline: int
    dropped_key_collisions: int
    origin_simple_counts: dict[str, int]


def parse_clinvar_snapshot(
    path: str | Path,
    *,
    target_genes: Iterable[str] | None = None,
    allow_likely: bool = False,
    include_unknown_origin: bool = False,
) -> tuple[pl.DataFrame, ClinVarParseReport]:
    """Stream-parse a ClinVar `variant_summary_*.txt[.gz]` snapshot into canonical GRCh38 missense SNVs (§3.2, §3.3).

    Reads column names dynamically from each snapshot's header so both `2023-01` (34 cols)
    and `2026-07` / `2026-11` / `2026-12` (43 cols) are handled identically.
    """
    p = Path(path)
    gene_filter = {g.strip().upper() for g in target_genes} if target_genes is not None else None

    rows: list[dict[str, object]] = []
    origin_counts: dict[str, int] = {}
    total_scanned = 0
    dropped_conflicting = 0
    dropped_non_germline = 0

    with _open_binary_stream(p) as fh:
        header_raw = fh.readline()  # type: ignore[attr-defined]
        if not header_raw:
            raise ValueError(f"Empty ClinVar file: {p}")
        header_line = header_raw.decode("utf-8", errors="replace")
        cols = [c.strip() for c in header_line.rstrip("\r\n").split("\t")]
        col_idx = {name: i for i, name in enumerate(cols)}

        required = [
            "Type",
            "Name",
            "GeneSymbol",
            "ClinicalSignificance",
            "LastEvaluated",
            "OriginSimple",
            "Assembly",
            "Chromosome",
            "ReviewStatus",
            "VariationID",
            "PositionVCF",
            "ReferenceAlleleVCF",
            "AlternateAlleleVCF",
        ]
        missing = [c for c in required if c not in col_idx]
        if missing:
            raise ValueError(f"ClinVar file {p} missing required columns: {missing}")

        i_type = col_idx["Type"]
        i_name = col_idx["Name"]
        i_gene = col_idx["GeneSymbol"]
        i_cs = col_idx["ClinicalSignificance"]
        i_date = col_idx["LastEvaluated"]
        i_orig = col_idx["OriginSimple"]
        i_asm = col_idx["Assembly"]
        i_chr = col_idx["Chromosome"]
        i_rev = col_idx["ReviewStatus"]
        i_vid = col_idx["VariationID"]
        i_pos = col_idx["PositionVCF"]
        i_ref = col_idx["ReferenceAlleleVCF"]
        i_alt = col_idx["AlternateAlleleVCF"]

        for raw_b in fh:  # type: ignore[attr-defined]
            total_scanned += 1
            if b"\tGRCh38\t" not in raw_b or b"single nucleotide variant" not in raw_b:
                continue
            parts = raw_b.decode("utf-8", errors="replace").rstrip("\r\n").split("\t")
            if len(parts) <= max(i_pos, i_ref, i_alt, i_rev, i_cs):
                continue

            if parts[i_asm] != "GRCh38":
                continue
            if parts[i_type].strip().lower() != "single nucleotide variant":
                continue

            gene_sym = parts[i_gene].strip()
            if not is_single_gene_symbol(gene_sym):
                continue
            gene_upper = gene_sym.upper()
            if gene_filter is not None and gene_upper not in gene_filter:
                continue

            orig_raw = parts[i_orig].strip()
            origin_counts[orig_raw] = origin_counts.get(orig_raw, 0) + 1
            if not is_germline_origin(orig_raw, include_unknown=include_unknown_origin):
                dropped_non_germline += 1
                continue

            cs_raw = parts[i_cs].strip()
            rev_raw = parts[i_rev].strip()
            if is_conflicting_clinvar(cs_raw, rev_raw):
                dropped_conflicting += 1
                continue

            label_3, label_fine = map_clinvar_significance(cs_raw, allow_likely=allow_likely)
            if label_3 is None or label_fine is None:
                continue

            try:
                pos_vcf = int(parts[i_pos])
                clinvar_id = int(parts[i_vid])
            except ValueError:
                continue
            if pos_vcf <= 0:
                continue

            ref_vcf = parts[i_ref].strip().upper()
            alt_vcf = parts[i_alt].strip().upper()
            if ref_vcf not in _VALID_BASES or alt_vcf not in _VALID_BASES or ref_vcf == alt_vcf:
                continue

            chrom = _normalize_chrom(parts[i_chr])
            if not chrom or chrom in {"NA", "MT", "UN"}:
                continue

            parsed_p = parse_missense_protein_change(parts[i_name])
            if parsed_p is None:
                continue

            stars = map_review_status_to_stars(rev_raw)
            last_eval = parts[i_date].strip()
            if last_eval in {"", "-"}:
                last_eval = None

            rows.append(
                {
                    "variant_id": f"{chrom}-{pos_vcf}-{ref_vcf}-{alt_vcf}",
                    "chrom": chrom,
                    "pos": pos_vcf,
                    "ref": ref_vcf,
                    "alt": alt_vcf,
                    "gene_symbol": gene_sym,
                    "hgvs_p": parsed_p.hgvs_p,
                    "protein_variant": parsed_p.protein_variant,
                    "clinvar_id": clinvar_id,
                    "clinvar_label": label_3,
                    "clinvar_label_fine": label_fine,
                    "review_stars": stars,
                    "last_evaluated_date": last_eval,
                }
            )

    schema = {
        "variant_id": pl.Utf8,
        "chrom": pl.Utf8,
        "pos": pl.Int64,
        "ref": pl.Utf8,
        "alt": pl.Utf8,
        "gene_symbol": pl.Utf8,
        "hgvs_p": pl.Utf8,
        "protein_variant": pl.Utf8,
        "clinvar_id": pl.Int64,
        "clinvar_label": pl.Utf8,
        "clinvar_label_fine": pl.Utf8,
        "review_stars": pl.Int32,
        "last_evaluated_date": pl.Utf8,
    }
    df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)

    # Assert uniqueness on (chrom, pos, ref, alt), dropping and logging colliding keys (§3.3 rule 4).
    key_counts = df.group_by(["chrom", "pos", "ref", "alt"]).len()
    colliding = key_counts.filter(pl.col("len") > 1)
    n_colliding_rows = 0
    if colliding.height > 0:
        n_before = df.height
        df = df.join(colliding.select(["chrom", "pos", "ref", "alt"]), on=["chrom", "pos", "ref", "alt"], how="anti")
        n_colliding_rows = n_before - df.height

    report = ClinVarParseReport(
        total_rows_scanned=total_scanned,
        kept_rows=df.height,
        dropped_conflicting=dropped_conflicting,
        dropped_non_germline=dropped_non_germline,
        dropped_key_collisions=n_colliding_rows,
        origin_simple_counts=origin_counts,
    )
    return df, report


def build_snapshot_pools(
    s_2023: pl.DataFrame,
    s_cut: pl.DataFrame,
    s_freeze: pl.DataFrame,
) -> pl.DataFrame:
    """Annotate `S_freeze` variants with Stable vs Post-Cutoff pool membership (§2.1).

    - Stable pool: present in both `S_2023` and `S_freeze` with the same 3-class `clinvar_label`.
    - Post-cutoff pool: present in `S_freeze` and absent from `S_cut` (`change_type='new'`)
      or present in `S_cut` with a different 3-class `clinvar_label` (`change_type='reclassified'`).
    """
    s23 = s_2023.select(["variant_id", pl.col("clinvar_label").alias("label_at_2023")])
    scut = s_cut.select(["variant_id", pl.col("clinvar_label").alias("label_at_cut")])

    merged = s_freeze.join(s23, on="variant_id", how="left").join(scut, on="variant_id", how="left")

    return merged.with_columns(
        (
            pl.col("label_at_2023").is_not_null()
            & (pl.col("label_at_2023") == pl.col("clinvar_label"))
        ).alias("in_stable_pool"),
        pl.when(pl.col("label_at_cut").is_null())
        .then(pl.lit("new"))
        .when(pl.col("label_at_cut") != pl.col("clinvar_label"))
        .then(pl.lit("reclassified"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias("change_type"),
    ).with_columns(pl.col("change_type").is_not_null().alias("in_post_cutoff_pool"))
