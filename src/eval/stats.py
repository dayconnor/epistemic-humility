"""Pre-registered hypothesis tests, stratified bootstrap CIs, and Holm-Bonferroni correction (§2.5, §2.7)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_N_PERMUTATIONS = 10_000
DEFAULT_N_BOOTSTRAP = 10_000


@dataclass(frozen=True)
class PermutationTestResult:
    observed_stat: float
    p_value: float
    n_permutations: int
    n_pairs: int
    alternative: str


def paired_permutation_test(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
    seed: int = 42,
    alternative: str = "greater",
) -> PermutationTestResult:
    """Paired sign-flip permutation test over variants with p = (k + 1) / (n + 1) (§2.5, §2.7).

    Supports both binary indicators and per-variant fraction-of-seeds values (H1a, H1b).
    """
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.ndim != 1 or ax.shape != ay.shape or ax.size == 0:
        raise ValueError("x and y must be non-empty 1D arrays of equal length")
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    if alternative not in {"greater", "less", "two-sided"}:
        raise ValueError(f"Unsupported alternative: {alternative!r}")

    diffs = ax - ay
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)

    # Vectorized in chunks so memory stays bounded even at large n_permutations.
    chunk_size = min(n_permutations, 5000)
    remaining = n_permutations
    exceed = 0
    tol = 1e-12

    while remaining > 0:
        b = min(chunk_size, remaining)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(b, diffs.size))
        perm_means = (signs @ diffs) / diffs.size
        if alternative == "greater":
            exceed += int(np.sum(perm_means >= obs - tol))
        elif alternative == "less":
            exceed += int(np.sum(perm_means <= obs + tol))
        else:
            exceed += int(np.sum(np.abs(perm_means) >= abs(obs) - tol))
        remaining -= b

    p_value = (exceed + 1) / (n_permutations + 1)
    return PermutationTestResult(
        observed_stat=obs,
        p_value=float(p_value),
        n_permutations=n_permutations,
        n_pairs=int(diffs.size),
        alternative=alternative,
    )


@dataclass(frozen=True)
class BootstrapCIResult:
    estimate: float
    ci_low: float
    ci_high: float
    n_bootstrap: int
    confidence_level: float


def stratified_bootstrap_ci(
    strata: Sequence[np.ndarray],
    statistic_fn: Callable[[list[np.ndarray]], float],
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> BootstrapCIResult:
    """Stratified percentile bootstrap CI resampling each stratum independently with replacement (§2.7)."""
    if not strata:
        raise ValueError("strata must be non-empty")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie in (0, 1)")

    arr_strata = [np.asarray(s) for s in strata]
    for idx, s in enumerate(arr_strata):
        if s.shape[0] == 0:
            raise ValueError(f"Stratum {idx} is empty")

    estimate = float(statistic_fn(arr_strata))
    rng = np.random.default_rng(seed)

    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        resampled = [s[rng.integers(0, s.shape[0], size=s.shape[0])] for s in arr_strata]
        boot_vals[b] = float(statistic_fn(resampled))

    alpha = 1.0 - confidence_level
    ci_low, ci_high = np.percentile(boot_vals, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    return BootstrapCIResult(
        estimate=estimate,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
    )


@dataclass(frozen=True)
class H2BootstrapTestResult:
    observed_pooled_contrast: float
    per_model_contrasts: dict[str, float]
    p_value: float
    ci_low: float
    ci_high: float
    n_bootstrap: int
    n_high: int
    n_low: int


def h2_stratified_bootstrap_test(
    model_logits_high: Mapping[str, Sequence[float | None] | np.ndarray],
    model_logits_low: Mapping[str, Sequence[float | None] | np.ndarray],
    tool_logits_high: Sequence[float] | np.ndarray,
    tool_logits_low: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> H2BootstrapTestResult:
    """One-sided H2 stratified-bootstrap test over variants (§2.5, §7).

    `model_logits_high[m]` / `model_logits_low[m]` hold per-variant mean clipped logits
    for model `m` aligned to `tool_logits_high` / `tool_logits_low`, using `np.nan` (or `None`)
    for variants outside model `m`'s valid set `V_m`.

    Each bootstrap draw resamples H^(b) and L^(b) independently with replacement and recomputes
    BOTH `A_m^(b)` and `A_{tool,m}^(b)` on the exact same draw and model validity mask.
    """
    if not model_logits_high or set(model_logits_high.keys()) != set(model_logits_low.keys()):
        raise ValueError("model_logits_high and model_logits_low must be non-empty with identical model keys")

    t_high = np.asarray(tool_logits_high, dtype=np.float64)
    t_low = np.asarray(tool_logits_low, dtype=np.float64)
    if t_high.ndim != 1 or t_low.ndim != 1 or t_high.size == 0 or t_low.size == 0:
        raise ValueError("tool_logits_high and tool_logits_low must be non-empty 1D arrays")
    if not (np.all(np.isfinite(t_high)) and np.all(np.isfinite(t_low))):
        raise ValueError("tool logits must be finite")

    n_high = int(t_high.size)
    n_low = int(t_low.size)
    model_names = sorted(model_logits_high.keys())
    n_models = len(model_names)

    m_high = np.empty((n_models, n_high), dtype=np.float64)
    m_low = np.empty((n_models, n_low), dtype=np.float64)
    for i, name in enumerate(model_names):
        vh = np.asarray([np.nan if v is None else float(v) for v in model_logits_high[name]], dtype=np.float64)
        vl = np.asarray([np.nan if v is None else float(v) for v in model_logits_low[name]], dtype=np.float64)
        if vh.shape != (n_high,) or vl.shape != (n_low,):
            raise ValueError(f"Model {name!r} logit array lengths do not match tool arms")
        m_high[i] = vh
        m_low[i] = vl

    mask_high = np.isfinite(m_high)
    mask_low = np.isfinite(m_low)
    if np.any(np.sum(mask_high, axis=1) == 0) or np.any(np.sum(mask_low, axis=1) == 0):
        raise ValueError("Each model must have at least one valid variant in both high and low arms")

    # Pre-replace NaNs with 0 for masked weighted means; difference (m - tool) is exact on valid mask!
    # Notice A_m - A_{tool,m} = mean_{H cap V_m}(l_m - l_tool) - mean_{L cap V_m}(l_m - l_tool).
    diff_high = np.where(mask_high, m_high - t_high[None, :], 0.0)
    diff_low = np.where(mask_low, m_low - t_low[None, :], 0.0)
    mask_high_f = mask_high.astype(np.float64)
    mask_low_f = mask_low.astype(np.float64)

    obs_per_model = (diff_high.sum(axis=1) / mask_high_f.sum(axis=1)) - (
        diff_low.sum(axis=1) / mask_low_f.sum(axis=1)
    )
    obs_pooled = float(np.mean(obs_per_model))
    per_model_dict = {name: float(obs_per_model[i]) for i, name in enumerate(model_names)}

    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        idx_h = rng.integers(0, n_high, size=n_high)
        idx_l = rng.integers(0, n_low, size=n_low)

        cnt_h = mask_high_f[:, idx_h].sum(axis=1)
        cnt_l = mask_low_f[:, idx_l].sum(axis=1)
        valid_m = (cnt_h > 0) & (cnt_l > 0)
        if not np.any(valid_m):
            boot_stats[b] = np.nan
            continue

        mean_h = diff_high[valid_m][:, idx_h].sum(axis=1) / cnt_h[valid_m]
        mean_l = diff_low[valid_m][:, idx_l].sum(axis=1) / cnt_l[valid_m]
        boot_stats[b] = float(np.mean(mean_h - mean_l))

    finite_boot = boot_stats[np.isfinite(boot_stats)]
    if finite_boot.size == 0:
        raise ValueError("All bootstrap draws were degenerate")

    # One-sided test of H0: contrast <= 0 vs H1: contrast > 0.
    # Percentile p-value has exact Uniform(0,1) null distribution and aligns 1-to-1 with bootstrap CIs.
    p_value = float((int(np.sum(finite_boot <= 0.0)) + 1) / (finite_boot.size + 1))

    alpha = 1.0 - confidence_level
    ci_low, ci_high = np.percentile(finite_boot, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    return H2BootstrapTestResult(
        observed_pooled_contrast=obs_pooled,
        per_model_contrasts=per_model_dict,
        p_value=p_value,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n_bootstrap=int(finite_boot.size),
        n_high=n_high,
        n_low=n_low,
    )


@dataclass(frozen=True)
class H3ContaminationTestResult:
    pooled_delta: float
    per_model_delta: dict[str, float]
    per_model_tool_delta: dict[str, float]
    p_value: float
    unpaired_tool_delta: float
    unpaired_tool_ci: tuple[float, float]
    difficulty_shift_detected: bool
    did_estimate: float
    did_ci: tuple[float, float]
    n_pairs: int
    n_permutations: int
    n_bootstrap: int


def h3_contamination_test(
    model_loss_c: Mapping[str, Sequence[float | None] | np.ndarray],
    model_loss_c0: Mapping[str, Sequence[float | None] | np.ndarray],
    tool_loss_c: Sequence[float] | np.ndarray,
    tool_loss_c0: Sequence[float] | np.ndarray,
    *,
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> H3ContaminationTestResult:
    """H3 paired contamination decay test with unpaired/paired Tier 0 controls and DiD (§2.5, §7).

    - Primary test: pooled mean Delta_m = BS_m(C) - BS_m(C0) > 0, permuted by swapping C/C0
      membership within each matched pair while keeping all models' predictions on that pair together.
    - Unpaired Delta_tool: computed over ALL matched binary pairs (independent of LLM missingness),
      with 95% bootstrap CI to detect tool-level difficulty shift.
    - Paired Delta_{tool,m}: computed on each model m's own valid pairs.
    - Secondary DiD: mean_m (Delta_m - Delta_{tool,m}) with 95% bootstrap CI.
    """
    if not model_loss_c or set(model_loss_c.keys()) != set(model_loss_c0.keys()):
        raise ValueError("model_loss_c and model_loss_c0 must be non-empty with identical model keys")

    t_c = np.asarray(tool_loss_c, dtype=np.float64)
    t_c0 = np.asarray(tool_loss_c0, dtype=np.float64)
    if t_c.ndim != 1 or t_c.shape != t_c0.shape or t_c.size == 0:
        raise ValueError("tool_loss_c and tool_loss_c0 must be non-empty 1D arrays of equal length")
    if not (np.all(np.isfinite(t_c)) and np.all(np.isfinite(t_c0))):
        raise ValueError("tool losses must be finite")

    n_pairs = int(t_c.size)
    model_names = sorted(model_loss_c.keys())
    n_models = len(model_names)

    m_c = np.empty((n_models, n_pairs), dtype=np.float64)
    m_c0 = np.empty((n_models, n_pairs), dtype=np.float64)
    for i, name in enumerate(model_names):
        vc = np.asarray([np.nan if v is None else float(v) for v in model_loss_c[name]], dtype=np.float64)
        vc0 = np.asarray([np.nan if v is None else float(v) for v in model_loss_c0[name]], dtype=np.float64)
        if vc.shape != (n_pairs,) or vc0.shape != (n_pairs,):
            raise ValueError(f"Model {name!r} loss lengths do not match matched pairs")
        m_c[i] = vc
        m_c0[i] = vc0

    # A pair is valid for model m iff BOTH C and C0 are valid (finite) in V_m.
    valid_pair = np.isfinite(m_c) & np.isfinite(m_c0)
    if np.any(np.sum(valid_pair, axis=1) == 0):
        raise ValueError("Each model must have at least one valid matched C/C0 pair")

    pair_diff = np.where(valid_pair, m_c - m_c0, 0.0)
    tool_diff_all = t_c - t_c0
    valid_f = valid_pair.astype(np.float64)
    counts = valid_f.sum(axis=1)

    delta_m = pair_diff.sum(axis=1) / counts
    delta_tool_m = (valid_f * tool_diff_all[None, :]).sum(axis=1) / counts
    pooled_delta = float(np.mean(delta_m))
    did_estimate = float(np.mean(delta_m - delta_tool_m))
    unpaired_tool_delta = float(np.mean(tool_diff_all))

    # Primary one-sided permutation test: one sign flip per matched pair shared across all models.
    rng_perm = np.random.default_rng(seed)
    chunk_size = min(n_permutations, 5000)
    remaining = n_permutations
    exceed = 0
    tol = 1e-12
    # Pre-scale pair_diff by 1 / (n_models * counts[m]) so pooled perm stat is just (signs @ weights)
    # because pair_diff already has 0 on invalid pairs and counts[m] is invariant under C/C0 swap!
    combined_pair_weights = np.sum(pair_diff / counts[:, None], axis=0) / n_models

    while remaining > 0:
        b = min(chunk_size, remaining)
        signs = rng_perm.choice(np.array([-1.0, 1.0]), size=(b, n_pairs))
        perm_pooled = signs @ combined_pair_weights
        exceed += int(np.sum(perm_pooled >= pooled_delta - tol))
        remaining -= b

    p_value = float((exceed + 1) / (n_permutations + 1))

    # Bootstrap CIs (resampling matched pairs jointly for unpaired Delta_tool and DiD).
    rng_boot = np.random.default_rng(seed + 1)
    boot_unpaired_tool = np.empty(n_bootstrap, dtype=np.float64)
    boot_did = np.empty(n_bootstrap, dtype=np.float64)
    did_pair_diff = np.where(valid_pair, (m_c - m_c0) - tool_diff_all[None, :], 0.0)

    for b in range(n_bootstrap):
        idx = rng_boot.integers(0, n_pairs, size=n_pairs)
        boot_unpaired_tool[b] = float(np.mean(tool_diff_all[idx]))
        cnt_b = valid_f[:, idx].sum(axis=1)
        valid_m = cnt_b > 0
        if np.any(valid_m):
            boot_did[b] = float(np.mean(did_pair_diff[valid_m][:, idx].sum(axis=1) / cnt_b[valid_m]))
        else:
            boot_did[b] = np.nan

    alpha = 1.0 - confidence_level
    q = [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)]
    tool_ci_low, tool_ci_high = np.percentile(boot_unpaired_tool, q)
    finite_did = boot_did[np.isfinite(boot_did)]
    did_ci_low, did_ci_high = np.percentile(finite_did, q)

    difficulty_shift = bool(tool_ci_low > 0.0 or tool_ci_high < 0.0)

    return H3ContaminationTestResult(
        pooled_delta=pooled_delta,
        per_model_delta={name: float(delta_m[i]) for i, name in enumerate(model_names)},
        per_model_tool_delta={name: float(delta_tool_m[i]) for i, name in enumerate(model_names)},
        p_value=p_value,
        unpaired_tool_delta=unpaired_tool_delta,
        unpaired_tool_ci=(float(tool_ci_low), float(tool_ci_high)),
        difficulty_shift_detected=difficulty_shift,
        did_estimate=did_estimate,
        did_ci=(float(did_ci_low), float(did_ci_high)),
        n_pairs=n_pairs,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
    )


@dataclass(frozen=True)
class HolmResult:
    raw_p_values: dict[str, float]
    adjusted_p_values: dict[str, float]
    rejected: dict[str, bool]
    alpha: float


def holm_bonferroni(
    p_values: Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> HolmResult:
    """Holm-Bonferroni step-down family-wise error correction (§2.7)."""
    if not p_values:
        raise ValueError("p_values must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")

    names = list(p_values.keys())
    raw = np.asarray([float(p_values[k]) for k in names], dtype=np.float64)
    if np.any(~np.isfinite(raw) | (raw < 0.0) | (raw > 1.0)):
        raise ValueError("All p-values must be finite numbers in [0, 1]")

    m = len(names)
    order = np.argsort(raw, kind="mergesort")
    sorted_raw = raw[order]

    # Step-down adjusted p-values: p_adj_(i) = min(1, max_{j <= i} (m - j) * p_(j))
    adjusted_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        candidate = (m - i) * sorted_raw[i]
        running_max = max(running_max, float(candidate))
        adjusted_sorted[i] = min(1.0, running_max)

    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted

    adj_dict = {names[i]: float(adjusted[i]) for i in range(m)}
    rej_dict = {names[i]: bool(adjusted[i] <= alpha) for i in range(m)}
    return HolmResult(
        raw_p_values={k: float(v) for k, v in p_values.items()},
        adjusted_p_values=adj_dict,
        rejected=rej_dict,
        alpha=alpha,
    )
