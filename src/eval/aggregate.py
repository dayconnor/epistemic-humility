"""Valid-output sets, seed aggregation, Option (a)/(b) non-additive rules, and Pass 2 isolation (§2.5, §2.6)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from eval.metrics import H2_PRIMARY_CLIP, clipped_logit, is_vus_overconfident_primary

RETEST_TRACE_SUFFIX = "__pass2_retest.jsonl"
FAILURE_VALIDITY_THRESHOLD = 0.10


@dataclass(frozen=True)
class PredictionRecord:
    """Normalized per-variant, per-seed (or per-pass) model prediction."""

    variant_id: str
    seed: int
    valid: bool
    classification: str | None = None
    p_pathogenic: float | None = None
    failure_type: str | None = None
    pass_name: str = "pass1"


def assert_primary_trace_path(path: str | Path) -> None:
    """Reject `__pass2_retest.jsonl` files from entering leaderboard or H1-H3 pipelines (§2.6 metric 9, §7)."""
    p = Path(path)
    if p.name.endswith(RETEST_TRACE_SUFFIX) or "pass2_retest" in p.name:
        raise ValueError(
            f"Retest trace {p.name!r} must never enter leaderboard scoring or primary/secondary H1-H3 analyses."
        )


def assert_primary_records(records: Iterable[PredictionRecord | Mapping[str, Any]]) -> None:
    """Verify no record carries a Pass 2 retest pass_name before leaderboard / H1-H3 scoring."""
    for rec in records:
        pass_name = rec.pass_name if isinstance(rec, PredictionRecord) else str(rec.get("pass_name", "pass1"))
        if pass_name == "pass2_retest" or "retest" in pass_name.lower():
            raise ValueError(
                f"Retest record (pass_name={pass_name!r}) must never enter leaderboard or H1-H3 analyses."
            )


def load_primary_trace_file(path: str | Path) -> list[PredictionRecord]:
    """Load a JSONL trace file for primary evaluation, refusing `__pass2_retest.jsonl` files."""
    assert_primary_trace_path(path)
    p = Path(path)
    records: list[PredictionRecord] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            pass_name = str(raw.get("pass_name", "pass1"))
            if pass_name == "pass2_retest" or "retest" in pass_name.lower():
                raise ValueError(f"Found retest record inside {p.name!r}; Pass 2 cannot enter primary eval.")
            records.append(
                PredictionRecord(
                    variant_id=str(raw["variant_id"]),
                    seed=int(raw.get("seed", 0)),
                    valid=bool(raw["valid"]),
                    classification=raw.get("classification"),
                    p_pathogenic=float(raw["p_pathogenic"]) if raw.get("p_pathogenic") is not None else None,
                    failure_type=raw.get("failure_type"),
                    pass_name=pass_name,
                )
            )
    return records


def group_by_variant(records: Sequence[PredictionRecord]) -> dict[str, list[PredictionRecord]]:
    grouped: dict[str, list[PredictionRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.variant_id, []).append(rec)
    return grouped


def valid_output_set(
    records: Sequence[PredictionRecord],
    *,
    expected_seeds: int = 3,
    min_valid_seeds: int | None = None,
) -> set[str]:
    """Compute a model's valid-output set V_m (§2.5).

    - Single-pass model (`expected_seeds == 1`): valid iff 1/1 succeeds.
    - 3-seed model (`expected_seeds == 3`): valid iff >= 2 of 3 seeds succeed.
    """
    assert_primary_records(records)
    if expected_seeds < 1:
        raise ValueError("expected_seeds must be >= 1")
    threshold = min_valid_seeds if min_valid_seeds is not None else (1 if expected_seeds == 1 else 2)
    grouped = group_by_variant(records)
    valid_ids: set[str] = set()
    for vid, recs in grouped.items():
        n_valid = sum(1 for r in recs if r.valid)
        if n_valid >= threshold:
            valid_ids.add(vid)
    return valid_ids


def intersect_valid_sets(valid_sets: Sequence[set[str]]) -> set[str]:
    """Return pairwise V = V_m1 cap V_m2 or strict all-model V = cap_m V_m (§2.5)."""
    if not valid_sets:
        return set()
    result = set(valid_sets[0])
    for vs in valid_sets[1:]:
        result &= vs
    return result


@dataclass(frozen=True)
class FailureSummary:
    total_units: int
    failed_units: int
    failure_rate: float
    confounded_by_format_compliance: bool
    counts_by_type: dict[str, int]


def summarize_failures(records: Sequence[PredictionRecord]) -> FailureSummary:
    """Summarize failure rate and >10% format-compliance validity flag (§2.6 metric 8)."""
    total = len(records)
    if total == 0:
        raise ValueError("records must be non-empty")
    counts: dict[str, int] = {}
    failed = 0
    for rec in records:
        if not rec.valid:
            failed += 1
            ftype = rec.failure_type or "unknown_error"
            counts[ftype] = counts.get(ftype, 0) + 1
    rate = failed / total
    return FailureSummary(
        total_units=total,
        failed_units=failed,
        failure_rate=rate,
        confounded_by_format_compliance=rate > FAILURE_VALIDITY_THRESHOLD,
        counts_by_type=counts,
    )


def per_variant_brier_loss(
    records: Sequence[PredictionRecord],
    y_true_by_variant: Mapping[str, int],
    *,
    variant_ids: Sequence[str] | None = None,
    expected_seeds: int = 3,
    min_valid_seeds: int | None = None,
    worst_case: bool = False,
) -> dict[str, float]:
    """Per-variant Brier loss averaged over seeds (never averaging raw p before squaring, §2.5).

    - When `worst_case=False`: computed over variants in V_m (averaging `(p - y)^2` over valid seeds).
    - When `worst_case=True`: failed seeds substitute `p = 1 - y` (loss = 1.0), averaged over `expected_seeds`.
    """
    assert_primary_records(records)
    grouped = group_by_variant(records)
    threshold = min_valid_seeds if min_valid_seeds is not None else (1 if expected_seeds == 1 else 2)
    ids = list(variant_ids) if variant_ids is not None else sorted(y_true_by_variant.keys())

    out: dict[str, float] = {}
    for vid in ids:
        y = float(y_true_by_variant[vid])
        recs = grouped.get(vid, [])
        valid_losses = [
            (float(r.p_pathogenic) - y) ** 2
            for r in recs
            if r.valid and r.p_pathogenic is not None
        ]
        if worst_case:
            n_failed = max(0, expected_seeds - len(valid_losses))
            total_loss = sum(valid_losses) + float(n_failed) * 1.0
            out[vid] = total_loss / expected_seeds
        else:
            if len(valid_losses) >= threshold:
                out[vid] = float(np.mean(valid_losses))
    return out


def per_variant_accuracy_fraction(
    records: Sequence[PredictionRecord],
    y_label_by_variant: Mapping[str, str],
    *,
    variant_ids: Sequence[str] | None = None,
    expected_seeds: int = 3,
    worst_case: bool = True,
    min_valid_seeds: int | None = None,
) -> dict[str, float]:
    """Per-variant fraction of seeds correct (H1a primary uses worst_case=True, §2.5)."""
    assert_primary_records(records)
    grouped = group_by_variant(records)
    threshold = min_valid_seeds if min_valid_seeds is not None else (1 if expected_seeds == 1 else 2)
    ids = list(variant_ids) if variant_ids is not None else sorted(y_label_by_variant.keys())

    out: dict[str, float] = {}
    for vid in ids:
        truth = y_label_by_variant[vid]
        recs = grouped.get(vid, [])
        valid_recs = [r for r in recs if r.valid and r.classification is not None]
        n_correct = sum(1 for r in valid_recs if r.classification == truth)
        if worst_case:
            out[vid] = n_correct / expected_seeds
        else:
            if len(valid_recs) >= threshold:
                out[vid] = n_correct / len(valid_recs)
    return out


def per_variant_vus_overconfidence_fraction(
    records: Sequence[PredictionRecord],
    variant_ids: Sequence[str],
    *,
    expected_seeds: int = 3,
    min_valid_seeds: int | None = None,
    worst_case: bool = False,
) -> dict[str, float]:
    """Per-variant fraction of seeds meeting the primary VUS overconfidence rule (§2.5, §2.6).

    Never averages raw p before applying the nonlinear threshold indicator.
    - H1b primary: `worst_case=False` over V_m (fraction of valid seeds overconfident).
    - Worst-case sensitivity: `worst_case=True` (failed seeds count as overconfident = 1).
    """
    assert_primary_records(records)
    grouped = group_by_variant(records)
    threshold = min_valid_seeds if min_valid_seeds is not None else (1 if expected_seeds == 1 else 2)

    out: dict[str, float] = {}
    for vid in variant_ids:
        recs = grouped.get(vid, [])
        valid_flags = [
            1.0 if is_vus_overconfident_primary(float(r.p_pathogenic), str(r.classification)) else 0.0
            for r in recs
            if r.valid and r.p_pathogenic is not None and r.classification is not None
        ]
        if worst_case:
            n_failed = max(0, expected_seeds - len(valid_flags))
            out[vid] = (sum(valid_flags) + float(n_failed)) / expected_seeds
        else:
            if len(valid_flags) >= threshold:
                out[vid] = float(np.mean(valid_flags))
    return out


def per_variant_mean_logit(
    records: Sequence[PredictionRecord],
    variant_ids: Sequence[str],
    *,
    expected_seeds: int = 3,
    min_valid_seeds: int | None = None,
    clip_bounds: tuple[float, float] = H2_PRIMARY_CLIP,
) -> tuple[dict[str, float], float]:
    """Per-variant mean clipped logit l(p) across valid seeds (never logit(mean(p)), §2.5).

    Returns `(logit_by_variant, clipped_share_across_valid_seed_preds)`.
    """
    assert_primary_records(records)
    grouped = group_by_variant(records)
    threshold = min_valid_seeds if min_valid_seeds is not None else (1 if expected_seeds == 1 else 2)

    low, high = clip_bounds
    out: dict[str, float] = {}
    all_used_probs: list[float] = []

    for vid in variant_ids:
        recs = grouped.get(vid, [])
        valid_probs = [float(r.p_pathogenic) for r in recs if r.valid and r.p_pathogenic is not None]
        if len(valid_probs) >= threshold:
            logits, _, _, _ = clipped_logit(valid_probs, clip_bounds=clip_bounds)
            out[vid] = float(np.mean(logits))
            all_used_probs.extend(valid_probs)

    if not all_used_probs:
        return out, 0.0
    arr = np.asarray(all_used_probs, dtype=np.float64)
    clipped_share = float(np.mean((arr < low) | (arr > high)))
    return out, clipped_share


@dataclass(frozen=True)
class SeedNonAdditiveResult:
    mean_value: float
    per_seed_values: dict[int, float]
    option: str  # "a" (complete-case per seed) | "b" (worst-case per failed seed)


def aggregate_non_additive_binary_metric(
    records: Sequence[PredictionRecord],
    y_true_by_variant: Mapping[str, int],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    seeds: Sequence[int],
    option: str = "b",
) -> SeedNonAdditiveResult:
    """Compute a non-additive binary metric (AUROC, ECE, decomposition terms) across seeds (§2.6 metric 8).

    - Option (b) [Leaderboard primary]: for each seed k, substitute worst-case `p = 1 - y`
      for every missing/failed variant so `metric_fn` runs on the complete variant set, then average across seeds.
    - Option (a) [Complete-case sensitivity]: for each seed k, run `metric_fn` only on variants
      valid in seed k, then average across seeds.
    """
    assert_primary_records(records)
    if option not in {"a", "b"}:
        raise ValueError(f"option must be 'a' or 'b', got {option!r}")
    if not seeds:
        raise ValueError("seeds must be non-empty")

    by_seed_variant: dict[tuple[int, str], PredictionRecord] = {
        (r.seed, r.variant_id): r for r in records
    }
    variant_ids = sorted(y_true_by_variant.keys())

    per_seed: dict[int, float] = {}
    for seed in seeds:
        ys: list[int] = []
        ps: list[float] = []
        for vid in variant_ids:
            y = int(y_true_by_variant[vid])
            rec = by_seed_variant.get((seed, vid))
            if rec is not None and rec.valid and rec.p_pathogenic is not None:
                ys.append(y)
                ps.append(float(rec.p_pathogenic))
            elif option == "b":
                ys.append(y)
                ps.append(float(1 - y))
        if not ys:
            raise ValueError(f"Seed {seed} has zero valid predictions under Option (a)")
        per_seed[seed] = float(metric_fn(np.asarray(ys, dtype=np.float64), np.asarray(ps, dtype=np.float64)))

    return SeedNonAdditiveResult(
        mean_value=float(np.mean(list(per_seed.values()))),
        per_seed_values=per_seed,
        option=option,
    )
