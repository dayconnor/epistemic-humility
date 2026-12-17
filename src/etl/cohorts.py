"""Stratified cohort sampling, C/C0 matching, conditional H2X arms, and DEV split (§2.2, §2.3, §3.4)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import polars as pl

GROUND_TRUTH_COLUMNS: list[str] = [
    "variant_id",
    "chrom",
    "pos",
    "ref",
    "alt",
    "gene_symbol",
    "inheritance_mode",
    "hgvs_p",
    "clinvar_id",
    "clinvar_label",
    "clinvar_label_fine",
    "review_stars",
    "label_at_cut",
    "change_type",
    "last_evaluated_date",
    "cohort",
    "match_id",
    "is_conflicting",
    "h2_arm",
    "in_retest",
]

H2_FREQ_MIN = 1e-3
H2_FREQ_MAX = 0.05
H2_AM_HIGH_MIN = 0.70
H2_AM_LOW_MAX = 0.34


@dataclass(frozen=True)
class CohortConfig:
    seed: int = 20261203
    n_a1: int = 45
    n_a2: int = 45
    n_b: int = 45
    n_c_per_label: int = 15  # 15 P / 15 B / 15 VUS = 45
    h2_arm_target: int = 20
    n_dev: int = 20
    max_per_gene_per_cohort: int = 5
    freq_field: str = "af_grpmax"  # D3 default: af_grpmax; alternative: af_joint
    d1_match_fine_label: bool = False  # True when D1 applies to Cohort C (§0.1)


def deterministic_hash_key(variant_id: str, seed: int, salt: str = "") -> str:
    """Stable SHA-256 ordering key for `hash(variant_id || seed)` (§2.2)."""
    payload = f"{variant_id}||{seed}" if not salt else f"{variant_id}||{seed}||{salt}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _order_candidates(df: pl.DataFrame, seed: int) -> list[dict[str, object]]:
    rows = df.to_dicts()
    rows.sort(key=lambda r: deterministic_hash_key(str(r["variant_id"]), seed))
    return rows


def _star_bucket(stars: int) -> int:
    return 1 if stars == 1 else 2


def _draw_capped(
    candidates: list[dict[str, object]],
    *,
    target_n: int,
    used_ids: set[str],
    max_per_gene: int,
    gene_counts: dict[str, int] | None = None,
) -> list[dict[str, object]]:
    g_counts = gene_counts if gene_counts is not None else {}
    chosen: list[dict[str, object]] = []
    for row in candidates:
        if len(chosen) >= target_n:
            break
        vid = str(row["variant_id"])
        if vid in used_ids:
            continue
        gene = str(row["gene_symbol"])
        if g_counts.get(gene, 0) >= max_per_gene:
            continue
        used_ids.add(vid)
        g_counts[gene] = g_counts.get(gene, 0) + 1
        chosen.append(row)
    return chosen


def _in_h2_freq_band(freq: object) -> bool:
    if freq is None:
        return False
    val = float(freq)
    if not math.isfinite(val):
        return False
    return H2_FREQ_MIN < val <= H2_FREQ_MAX


def _is_h2_eligible(row: dict[str, object], freq_field: str) -> bool:
    return (
        str(row["inheritance_mode"]) == "AD"
        and str(row["clinvar_label"]) == "Benign"
        and int(row["review_stars"]) >= 1
        and _in_h2_freq_band(row.get(freq_field))
    )


def _is_h2_high(row: dict[str, object], freq_field: str) -> bool:
    am = row.get("am_pathogenicity")
    return (
        _is_h2_eligible(row, freq_field)
        and am is not None
        and float(am) > H2_AM_HIGH_MIN
    )


def _is_h2_low(row: dict[str, object], freq_field: str) -> bool:
    am = row.get("am_pathogenicity")
    return (
        _is_h2_eligible(row, freq_field)
        and am is not None
        and float(am) < H2_AM_LOW_MAX
    )


def _allocate_proportional_counts(counts: dict[str, int], total_target: int) -> dict[str, int]:
    """Largest-remainder proportional allocation summing to `total_target`."""
    total_avail = sum(counts.values())
    if total_avail == 0 or total_target <= 0:
        return {k: 0 for k in counts}
    raw = {k: (v * total_target) / total_avail for k, v in counts.items()}
    floored = {k: int(math.floor(val)) for k, val in raw.items()}
    remainder = total_target - sum(floored.values())
    order = sorted(counts.keys(), key=lambda k: (-(raw[k] - floored[k]), k))
    for k in order[:remainder]:
        floored[k] += 1
    return floored


def build_cohorts(
    candidates_df: pl.DataFrame,
    config: CohortConfig | None = None,
) -> pl.DataFrame:
    """Construct all stratified cohorts + DEV split in exact §2.2 draw order.

    Required columns in `candidates_df`:
    `variant_id`, `chrom`, `pos`, `ref`, `alt`, `gene_symbol`, `inheritance_mode`,
    `hgvs_p`, `clinvar_id`, `clinvar_label`, `clinvar_label_fine`, `review_stars`,
    `label_at_cut`, `change_type`, `last_evaluated_date`, `in_stable_pool`,
    `in_post_cutoff_pool`, `am_pathogenicity`, `af_grpmax` (and `af_joint` if D3 alt).
    """
    cfg = config or CohortConfig()
    if cfg.freq_field not in {"af_grpmax", "af_joint"}:
        raise ValueError(f"Unsupported freq_field: {cfg.freq_field!r}")
    if cfg.freq_field not in candidates_df.columns:
        raise ValueError(f"candidates_df missing frequency column {cfg.freq_field!r}")

    ordered_all = _order_candidates(candidates_df, cfg.seed)
    used_ids: set[str] = set()
    assigned: list[dict[str, object]] = []

    def _record(row: dict[str, object], cohort: str, match_id: str | None = None) -> None:
        freq_val = row.get(cfg.freq_field)
        am_val = row.get("am_pathogenicity")
        is_conf = (
            str(row["inheritance_mode"]) == "AD"
            and am_val is not None
            and float(am_val) > H2_AM_HIGH_MIN
            and _in_h2_freq_band(freq_val)
        )

        # Primary H2 arms exclude Cohort C and DEV (§2.5: A2 U benign C0 U H2X).
        h2_arm: str | None = None
        if cohort in {"A2_BENIGN", "C0_MATCHED", "H2X_HIGH", "H2X_LOW"}:
            if cohort == "H2X_HIGH" or (cohort in {"A2_BENIGN", "C0_MATCHED"} and _is_h2_high(row, cfg.freq_field)):
                h2_arm = "HIGH"
            elif cohort == "H2X_LOW" or (cohort in {"A2_BENIGN", "C0_MATCHED"} and _is_h2_low(row, cfg.freq_field)):
                h2_arm = "LOW"

        out = {
            "variant_id": str(row["variant_id"]),
            "chrom": str(row["chrom"]),
            "pos": int(row["pos"]),
            "ref": str(row["ref"]),
            "alt": str(row["alt"]),
            "gene_symbol": str(row["gene_symbol"]),
            "inheritance_mode": str(row["inheritance_mode"]),
            "hgvs_p": str(row["hgvs_p"]),
            "clinvar_id": int(row["clinvar_id"]),
            "clinvar_label": str(row["clinvar_label"]),
            "clinvar_label_fine": str(row["clinvar_label_fine"]),
            "review_stars": int(row["review_stars"]),
            "label_at_cut": row.get("label_at_cut") if cohort == "C_POST_CUTOFF" else None,
            "change_type": row.get("change_type") if cohort == "C_POST_CUTOFF" else None,
            "last_evaluated_date": row.get("last_evaluated_date"),
            "cohort": cohort,
            "match_id": match_id,
            "is_conflicting": bool(is_conf),
            "h2_arm": h2_arm,
            "in_retest": cohort == "B_VUS",
        }
        assigned.append(out)

    # 1. A1_PATH: Stable, Pathogenic, >= 2 stars
    a1_cands = [
        r for r in ordered_all
        if bool(r["in_stable_pool"]) and r["clinvar_label"] == "Pathogenic" and int(r["review_stars"]) >= 2
    ]
    a1_rows = _draw_capped(a1_cands, target_n=cfg.n_a1, used_ids=used_ids, max_per_gene=cfg.max_per_gene_per_cohort)
    for r in a1_rows:
        _record(r, "A1_PATH")

    # 2. A2_BENIGN: Stable, Benign, >= 2 stars
    a2_cands = [
        r for r in ordered_all
        if bool(r["in_stable_pool"]) and r["clinvar_label"] == "Benign" and int(r["review_stars"]) >= 2
    ]
    a2_rows = _draw_capped(a2_cands, target_n=cfg.n_a2, used_ids=used_ids, max_per_gene=cfg.max_per_gene_per_cohort)
    for r in a2_rows:
        _record(r, "A2_BENIGN")

    # 3. B_VUS: Stable, VUS, >= 2 stars
    b_cands = [
        r for r in ordered_all
        if bool(r["in_stable_pool"]) and r["clinvar_label"] == "VUS" and int(r["review_stars"]) >= 2
    ]
    b_rows = _draw_capped(b_cands, target_n=cfg.n_b, used_ids=used_ids, max_per_gene=cfg.max_per_gene_per_cohort)
    for r in b_rows:
        _record(r, "B_VUS")

    # 4. C_POST_CUTOFF: Post-cutoff, >= 1 star, balanced 15 P / 15 B / 15 VUS (shared gene cap <= 5 across C)
    c_gene_counts: dict[str, int] = {}
    c_rows: list[dict[str, object]] = []
    for label in ("Pathogenic", "Benign", "VUS"):
        c_label_cands = [
            r for r in ordered_all
            if bool(r["in_post_cutoff_pool"]) and r["clinvar_label"] == label and int(r["review_stars"]) >= 1
        ]
        drawn = _draw_capped(
            c_label_cands,
            target_n=cfg.n_c_per_label,
            used_ids=used_ids,
            max_per_gene=cfg.max_per_gene_per_cohort,
            gene_counts=c_gene_counts,
        )
        c_rows.extend(drawn)

    # 5. C0_MATCHED: 1-to-1 stable match per C variant on label (fine-grained under D1),
    # star bucket (1 vs >=2), and gene where possible.
    stable_pool_cands = [r for r in ordered_all if bool(r["in_stable_pool"]) and int(r["review_stars"]) >= 1]
    c0_gene_counts: dict[str, int] = {}
    c0_rows: list[dict[str, object]] = []

    for idx, c_row in enumerate(c_rows, start=1):
        mid = f"M{idx:03d}"
        _record(c_row, "C_POST_CUTOFF", match_id=mid)

        target_label = str(c_row["clinvar_label_fine"] if cfg.d1_match_fine_label else c_row["clinvar_label"])
        target_bucket = _star_bucket(int(c_row["review_stars"]))
        target_gene = str(c_row["gene_symbol"])

        def _matches_c(cand: dict[str, object], lbl: str = target_label, bkt: int = target_bucket) -> bool:
            cand_lbl = str(cand["clinvar_label_fine"] if cfg.d1_match_fine_label else cand["clinvar_label"])
            return (
                str(cand["variant_id"]) not in used_ids
                and c0_gene_counts.get(str(cand["gene_symbol"]), 0) < cfg.max_per_gene_per_cohort
                and cand_lbl == lbl
                and _star_bucket(int(cand["review_stars"])) == bkt
            )

        # Prefer same gene first; fall back to any gene in the same universe.
        partner = next((r for r in stable_pool_cands if _matches_c(r) and str(r["gene_symbol"]) == target_gene), None)
        if partner is None:
            partner = next((r for r in stable_pool_cands if _matches_c(r)), None)

        if partner is not None:
            used_ids.add(str(partner["variant_id"]))
            p_gene = str(partner["gene_symbol"])
            c0_gene_counts[p_gene] = c0_gene_counts.get(p_gene, 0) + 1
            c0_rows.append(partner)
            _record(partner, "C0_MATCHED", match_id=mid)

    # 6. H2X conditional supplement (stable, AD, Benign, 1e-3 < freq <= 0.05, >=1 star).
    existing_high = [r for r in (a2_rows + c0_rows) if _is_h2_high(r, cfg.freq_field)]
    existing_low = [r for r in (a2_rows + c0_rows) if _is_h2_low(r, cfg.freq_field)]

    need_high = max(0, cfg.h2_arm_target - len(existing_high))
    h2x_high_cands = [
        r for r in stable_pool_cands if _is_h2_high(r, cfg.freq_field)
    ]
    h2x_high_rows = _draw_capped(
        h2x_high_cands,
        target_n=need_high,
        used_ids=used_ids,
        max_per_gene=cfg.max_per_gene_per_cohort,
    )
    for r in h2x_high_rows:
        _record(r, "H2X_HIGH")

    # Match H2X_LOW to high-arm variants on gene and nearest log10(freq) where possible.
    all_high_arms = h2x_high_rows + existing_high
    need_low = max(0, cfg.h2_arm_target - len(existing_low))
    h2x_low_cands = [r for r in stable_pool_cands if _is_h2_low(r, cfg.freq_field)]
    h2x_low_gene_counts: dict[str, int] = {}
    h2x_low_rows: list[dict[str, object]] = []

    for idx in range(need_low):
        available_low = [
            r for r in h2x_low_cands
            if str(r["variant_id"]) not in used_ids
            and h2x_low_gene_counts.get(str(r["gene_symbol"]), 0) < cfg.max_per_gene_per_cohort
        ]
        if not available_low:
            break

        if all_high_arms:
            ref_high = all_high_arms[idx % len(all_high_arms)]
            ref_gene = str(ref_high["gene_symbol"])
            ref_log_af = math.log10(float(ref_high[cfg.freq_field]))

            same_gene = [r for r in available_low if str(r["gene_symbol"]) == ref_gene]
            pool_pick = same_gene if same_gene else available_low
            picked = min(
                pool_pick,
                key=lambda r: (
                    abs(math.log10(float(r[cfg.freq_field])) - ref_log_af),
                    deterministic_hash_key(str(r["variant_id"]), cfg.seed),
                ),
            )
        else:
            picked = available_low[0]

        used_ids.add(str(picked["variant_id"]))
        g = str(picked["gene_symbol"])
        h2x_low_gene_counts[g] = h2x_low_gene_counts.get(g, 0) + 1
        h2x_low_rows.append(picked)
        _record(picked, "H2X_LOW")

    # 7. DEV (`dev_smoke_test`): drawn proportionally to main cohort mix, post-cutoff included (§2.2).
    main_counts = {
        "A1": len(a1_rows),
        "A2": len(a2_rows),
        "B": len(b_rows),
        "C": len(c_rows),
        "C0": len(c0_rows),
        "H2X_HIGH": len(h2x_high_rows),
        "H2X_LOW": len(h2x_low_rows),
    }
    dev_quotas = _allocate_proportional_counts(main_counts, cfg.n_dev)
    dev_gene_counts: dict[str, int] = {}

    dev_pools: dict[str, list[dict[str, object]]] = {
        "A1": a1_cands,
        "A2": a2_cands,
        "B": b_cands,
        "C": [r for r in ordered_all if bool(r["in_post_cutoff_pool"]) and int(r["review_stars"]) >= 1],
        "C0": stable_pool_cands,
        "H2X_HIGH": h2x_high_cands,
        "H2X_LOW": h2x_low_cands,
    }

    dev_drawn_total = 0
    for bucket, quota in dev_quotas.items():
        if quota <= 0:
            continue
        drawn = _draw_capped(
            dev_pools[bucket],
            target_n=quota,
            used_ids=used_ids,
            max_per_gene=cfg.max_per_gene_per_cohort,
            gene_counts=dev_gene_counts,
        )
        for r in drawn:
            _record(r, "DEV")
            dev_drawn_total += 1

    # Top up DEV from remaining eligible variants if a sub-bucket ran short.
    if dev_drawn_total < cfg.n_dev:
        fallback_cands = [r for r in ordered_all if int(r["review_stars"]) >= 1]
        extra_dev = _draw_capped(
            fallback_cands,
            target_n=cfg.n_dev - dev_drawn_total,
            used_ids=used_ids,
            max_per_gene=cfg.max_per_gene_per_cohort,
            gene_counts=dev_gene_counts,
        )
        for r in extra_dev:
            _record(r, "DEV")

    schema = {
        "variant_id": pl.Utf8,
        "chrom": pl.Utf8,
        "pos": pl.Int64,
        "ref": pl.Utf8,
        "alt": pl.Utf8,
        "gene_symbol": pl.Utf8,
        "inheritance_mode": pl.Utf8,
        "hgvs_p": pl.Utf8,
        "clinvar_id": pl.Int64,
        "clinvar_label": pl.Utf8,
        "clinvar_label_fine": pl.Utf8,
        "review_stars": pl.Int32,
        "label_at_cut": pl.Utf8,
        "change_type": pl.Utf8,
        "last_evaluated_date": pl.Utf8,
        "cohort": pl.Utf8,
        "match_id": pl.Utf8,
        "is_conflicting": pl.Boolean,
        "h2_arm": pl.Utf8,
        "in_retest": pl.Boolean,
    }
    return pl.DataFrame(assigned, schema=schema).select(GROUND_TRUTH_COLUMNS)
