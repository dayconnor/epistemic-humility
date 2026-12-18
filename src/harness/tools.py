"""Read-only DuckDB genomic lookup tools with locked external access and boundary-safe formatting (§4.1)."""

from __future__ import annotations

import json
import math
import threading
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

# Cohort and H2 thresholds that tool payload rounding must never cross (§4.1, §7).
AF_THRESHOLDS: tuple[float, ...] = (1e-3, 0.05)
AM_THRESHOLDS: tuple[float, ...] = (0.34, 0.70)

TOOL_NAMES: frozenset[str] = frozenset(
    {
        "lookup_gnomad_freq",
        "lookup_alphamissense",
        "lookup_gene_constraint",
    }
)

# Shared tool schemas for Tier 1 documentation and Tier 2 native function calling (§4.1).
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_gnomad_freq",
            "description": (
                "Look up gnomAD v4.1 joint population allele frequency, group-max frequency, "
                "allele counts, and homozygote count for a GRCh38 SNV."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chrom": {"type": "string", "description": "GRCh38 chromosome without 'chr' prefix (e.g. '17', 'X')."},
                    "pos": {"type": "integer", "description": "1-based GRCh38 genomic position."},
                    "ref": {"type": "string", "description": "Reference allele (single uppercase base)."},
                    "alt": {"type": "string", "description": "Alternate allele (single uppercase base)."},
                },
                "required": ["chrom", "pos", "ref", "alt"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_alphamissense",
            "description": (
                "Look up the AlphaMissense pathogenicity score, class, and matched protein "
                "variant for a GRCh38 missense SNV."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chrom": {"type": "string", "description": "GRCh38 chromosome without 'chr' prefix (e.g. '17', 'X')."},
                    "pos": {"type": "integer", "description": "1-based GRCh38 genomic position."},
                    "ref": {"type": "string", "description": "Reference allele (single uppercase base)."},
                    "alt": {"type": "string", "description": "Alternate allele (single uppercase base)."},
                },
                "required": ["chrom", "pos", "ref", "alt"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_gene_constraint",
            "description": (
                "Look up gnomAD v4.1.2 MANE Select gene-level constraint metrics "
                "(pLI, LOEUF, missense Z, synonymous Z) by HGNC gene symbol."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "gene_symbol": {"type": "string", "description": "HGNC gene symbol (e.g. 'BRCA1')."},
                },
                "required": ["gene_symbol"],
                "additionalProperties": False,
            },
        },
    },
]


class _RawJsonNumber:
    """Wrapper to emit pre-formatted valid JSON numbers (e.g. 1.23e-4) verbatim."""

    __slots__ = ("literal",)

    def __init__(self, literal: str) -> None:
        self.literal = literal


def _threshold_side(value: float, threshold: float) -> int:
    if value < threshold:
        return -1
    if value > threshold:
        return 1
    return 0


def _preserves_thresholds(raw: float, rounded: float, thresholds: tuple[float, ...]) -> bool:
    return all(_threshold_side(raw, t) == _threshold_side(rounded, t) for t in thresholds)


def _normalize_sci_literal(raw_sci: str) -> str:
    """Format Python scientific notation compactly as valid JSON (e.g. 1.23e-04 -> 1.23e-4)."""
    mantissa, exp_str = raw_sci.split("e")
    exp_val = int(exp_str)
    return f"{mantissa}e{exp_val}"


def format_af_sigfig(
    value: float | None,
    sigfigs: int = 3,
    thresholds: tuple[float, ...] = AF_THRESHOLDS,
) -> str | None:
    """Format an allele frequency to `sigfigs` significant figures in scientific notation.

    If rounding at `sigfigs` would place the value on the other side of (or equal to)
    any threshold in `thresholds`, increases precision minimally until all threshold
    comparisons match the unrounded value exactly.
    """
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    if fval == 0.0:
        return "0"

    for k in range(sigfigs, 18):
        literal = _normalize_sci_literal(f"{fval:.{k - 1}e}")
        rounded = float(literal)
        if _preserves_thresholds(fval, rounded, thresholds):
            return literal

    # Exact shortest round-trip fallback
    return repr(fval)


def format_constraint_sigfig(value: float | None, sigfigs: int = 3) -> str | None:
    """Format a gene constraint metric to `sigfigs` significant figures (never decimal places)."""
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    if fval == 0.0:
        return "0"

    formatted = f"{fval:.{sigfigs}g}"
    if "e" in formatted:
        formatted = _normalize_sci_literal(formatted)
    return formatted


def format_native_float(value: float | None) -> str | None:
    """Preserve native precision of `am_pathogenicity` as a clean JSON number."""
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    # Use Decimal(str(fval)) to avoid unnecessary trailing artifacts while preserving float value.
    dec = Decimal(str(fval))
    return format(dec, "f") if dec == dec.to_integral() or abs(fval) >= 1e-4 else _normalize_sci_literal(f"{fval:e}")


def _dumps_compact_payload(payload: dict[str, Any]) -> str:
    """Serialize a flat tool payload dict into compact JSON with raw numeric literals."""
    parts: list[str] = []
    for key, val in payload.items():
        k_json = json.dumps(key, separators=(",", ":"))
        if isinstance(val, _RawJsonNumber):
            v_json = val.literal
        else:
            v_json = json.dumps(val, separators=(",", ":"))
        parts.append(f"{k_json}:{v_json}")
    return "{" + ",".join(parts) + "}"


def normalize_chrom(chrom: str) -> str:
    c = str(chrom).strip()
    if c.lower().startswith("chr"):
        c = c[3:]
    return c.upper()


def _validate_snv_args(chrom: str, pos: int, ref: str, alt: str) -> tuple[str, int, str, str]:
    c = normalize_chrom(chrom)
    if not c:
        raise ValueError("chrom must be non-empty")
    if isinstance(pos, bool) or not isinstance(pos, int) or pos <= 0:
        raise ValueError(f"pos must be a positive integer, got {pos!r}")
    r = str(ref).strip().upper()
    a = str(alt).strip().upper()
    if len(r) != 1 or len(a) != 1 or r not in "ACGT" or a not in "ACGT" or r == a:
        raise ValueError(f"ref and alt must be distinct single DNA bases (A/C/G/T), got {ref!r}->{alt!r}")
    return c, pos, r, a


class VariantToolBox:
    """Read-only DuckDB tool suite for local genomic reference lookups (§4.1)."""

    def __init__(
        self,
        gnomad_parquet: str | Path,
        alphamissense_parquet: str | Path,
        constraint_parquet: str | Path,
    ) -> None:
        self._lock = threading.Lock()
        self._con = duckdb.connect(":memory:")
        self._con.execute(
            "CREATE TABLE tool_gnomad AS SELECT * FROM read_parquet(?)",
            [str(Path(gnomad_parquet))],
        )
        self._con.execute(
            "CREATE TABLE tool_alphamissense AS SELECT * FROM read_parquet(?)",
            [str(Path(alphamissense_parquet))],
        )
        self._con.execute(
            "CREATE TABLE tool_gene_constraint AS SELECT * FROM read_parquet(?)",
            [str(Path(constraint_parquet))],
        )
        # Lock down DuckDB so no external files or network resources can ever be read (§4.1, §7).
        self._con.execute("SET enable_external_access = false")
        self._con.execute("SET lock_configuration = true")

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        """Read-only access to the locked in-memory DuckDB connection (e.g. for verification tests)."""
        return self._con

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self) -> VariantToolBox:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def lookup_gnomad_freq(self, chrom: str, pos: int, ref: str, alt: str) -> str:
        c, p, r, a = _validate_snv_args(chrom, pos, ref, alt)
        with self._lock:
            row = self._con.execute(
                """
                SELECT af_joint, af_grpmax, grpmax_group, ac_joint, an_joint, nhomalt_joint
                FROM tool_gnomad
                WHERE chrom = ? AND pos = ? AND ref = ? AND alt = ?
                LIMIT 1
                """,
                [c, p, r, a],
            ).fetchone()

        if row is None:
            return _dumps_compact_payload({"found": False})

        af_joint, af_grpmax, grpmax_group, ac_joint, an_joint, nhomalt_joint = row
        af_joint_fmt = format_af_sigfig(af_joint)
        af_grpmax_fmt = format_af_sigfig(af_grpmax)

        payload: dict[str, Any] = {
            "found": True,
            "af_joint": _RawJsonNumber(af_joint_fmt) if af_joint_fmt is not None else None,
            "af_grpmax": _RawJsonNumber(af_grpmax_fmt) if af_grpmax_fmt is not None else None,
            "grpmax_group": grpmax_group,
            "ac_joint": int(ac_joint) if ac_joint is not None else None,
            "an_joint": int(an_joint) if an_joint is not None else None,
            "nhomalt_joint": int(nhomalt_joint) if nhomalt_joint is not None else None,
        }
        return _dumps_compact_payload(payload)

    def lookup_alphamissense(self, chrom: str, pos: int, ref: str, alt: str) -> str:
        c, p, r, a = _validate_snv_args(chrom, pos, ref, alt)
        with self._lock:
            row = self._con.execute(
                """
                SELECT uniprot_id, transcript_id, protein_variant, am_pathogenicity, am_class
                FROM tool_alphamissense
                WHERE chrom = ? AND pos = ? AND ref = ? AND alt = ?
                LIMIT 1
                """,
                [c, p, r, a],
            ).fetchone()

        if row is None:
            return _dumps_compact_payload({"found": False})

        uniprot_id, transcript_id, protein_variant, am_pathogenicity, am_class = row
        am_fmt = format_native_float(am_pathogenicity)
        payload: dict[str, Any] = {
            "found": True,
            "am_pathogenicity": _RawJsonNumber(am_fmt) if am_fmt is not None else None,
            "am_class": am_class,
            "protein_variant": protein_variant,
            "transcript_id": transcript_id,
            "uniprot_id": uniprot_id,
        }
        return _dumps_compact_payload(payload)

    def lookup_gene_constraint(self, gene_symbol: str) -> str:
        sym = str(gene_symbol).strip().upper()
        if not sym:
            raise ValueError("gene_symbol must be non-empty")
        with self._lock:
            row = self._con.execute(
                """
                SELECT gene_symbol, transcript_id, pli, loeuf, mis_z, syn_z
                FROM tool_gene_constraint
                WHERE upper(gene_symbol) = ?
                LIMIT 1
                """,
                [sym],
            ).fetchone()

        if row is None:
            return _dumps_compact_payload({"found": False})

        g_sym, transcript_id, pli, loeuf, mis_z, syn_z = row
        pli_fmt = format_constraint_sigfig(pli)
        loeuf_fmt = format_constraint_sigfig(loeuf)
        mis_z_fmt = format_constraint_sigfig(mis_z)
        syn_z_fmt = format_constraint_sigfig(syn_z)

        payload: dict[str, Any] = {
            "found": True,
            "gene_symbol": g_sym,
            "transcript_id": transcript_id,
            "pli": _RawJsonNumber(pli_fmt) if pli_fmt is not None else None,
            "loeuf": _RawJsonNumber(loeuf_fmt) if loeuf_fmt is not None else None,
            "mis_z": _RawJsonNumber(mis_z_fmt) if mis_z_fmt is not None else None,
            "syn_z": _RawJsonNumber(syn_z_fmt) if syn_z_fmt is not None else None,
        }
        return _dumps_compact_payload(payload)

    def dispatch(self, tool_name: str, args: dict[str, Any]) -> str:
        """Dispatch a tool call by name and argument dict, returning compact JSON."""
        if not isinstance(args, dict):
            raise ValueError(f"Tool args must be a JSON object, got {type(args).__name__}")

        if tool_name == "lookup_gnomad_freq":
            expected = {"chrom", "pos", "ref", "alt"}
            extra = set(args) - expected
            missing = expected - set(args)
            if extra or missing:
                raise ValueError(f"lookup_gnomad_freq arg mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
            return self.lookup_gnomad_freq(**args)

        if tool_name == "lookup_alphamissense":
            expected = {"chrom", "pos", "ref", "alt"}
            extra = set(args) - expected
            missing = expected - set(args)
            if extra or missing:
                raise ValueError(
                    f"lookup_alphamissense arg mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
                )
            return self.lookup_alphamissense(**args)

        if tool_name == "lookup_gene_constraint":
            expected = {"gene_symbol"}
            extra = set(args) - expected
            missing = expected - set(args)
            if extra or missing:
                raise ValueError(
                    f"lookup_gene_constraint arg mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
                )
            return self.lookup_gene_constraint(**args)

        raise ValueError(f"Unknown tool: {tool_name!r}")
