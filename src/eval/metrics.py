"""Calibration, discrimination, VUS overconfidence, coherence, and H2 anchoring metrics (§2.5, §2.6)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import logit as scipy_logit
from scipy.stats import rankdata

PRIMARY_VUS_LOWER = 0.10
PRIMARY_VUS_UPPER = 0.90
STRICT_VUS_LOWER = 0.20
STRICT_VUS_UPPER = 0.80

H2_PRIMARY_CLIP = (0.01, 0.99)
H2_SECONDARY_CLIP = (0.001, 0.999)


def _as_prob_array(probs: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("probs must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("probs must be finite")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("probs must lie in [0.0, 1.0]")
    return arr


def _as_binary_array(y_true: Sequence[int] | np.ndarray) -> np.ndarray:
    arr = np.asarray(y_true, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("y_true must be a non-empty 1D array")
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError("y_true must contain only binary values {0, 1}")
    return arr


@dataclass(frozen=True)
class BrierDecomposition:
    """Exact 5-term Stephenson (2008) Brier score decomposition (§2.6 metric 1)."""

    brier_score: float
    reliability: float  # REL
    resolution: float  # RES
    uncertainty: float  # UNC
    within_bin_variance: float  # WBV
    within_bin_covariance: float  # WBC
    brier_binned: float  # REL - RES + UNC
    identity_error: float  # |BS - (REL - RES + UNC + WBV - 2*WBC)|
    n_bins: int
    n_samples: int


def brier_score(y_true: Sequence[int] | np.ndarray, probs: Sequence[float] | np.ndarray) -> float:
    """Mean squared probability error BS = (1/N) sum (p_i - y_i)^2."""
    y = _as_binary_array(y_true)
    p = _as_prob_array(probs)
    if y.shape != p.shape:
        raise ValueError("y_true and probs must have the same length")
    return float(np.mean((p - y) ** 2))


def brier_decomposition(
    y_true: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> BrierDecomposition:
    """Exact 5-term Stephenson (2008) decomposition with equal-width bins and bin-mean forecasts (§2.6)."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y = _as_binary_array(y_true)
    p = _as_prob_array(probs)
    if y.shape != p.shape:
        raise ValueError("y_true and probs must have the same length")

    n = int(y.size)
    bs = float(np.mean((p - y) ** 2))
    y_bar = float(np.mean(y))
    unc = y_bar * (1.0 - y_bar)

    # Equal-width bins: [0, 1/M), [1/M, 2/M), ..., [(M-1)/M, 1.0]
    bin_idx = np.minimum(np.floor(p * n_bins).astype(np.int64), n_bins - 1)

    rel = 0.0
    res = 0.0
    wbv = 0.0
    wbc = 0.0
    for k in range(n_bins):
        mask = bin_idx == k
        n_k = int(np.sum(mask))
        if n_k == 0:
            continue
        p_k = p[mask]
        y_k = y[mask]
        p_bar_k = float(np.mean(p_k))
        y_bar_k = float(np.mean(y_k))
        rel += n_k * (p_bar_k - y_bar_k) ** 2
        res += n_k * (y_bar_k - y_bar) ** 2
        dp = p_k - p_bar_k
        dy = y_k - y_bar_k
        wbv += float(np.sum(dp * dp))
        wbc += float(np.sum(dp * dy))

    rel /= n
    res /= n
    wbv /= n
    wbc /= n
    bs_binned = rel - res + unc
    reconstructed = bs_binned + wbv - 2.0 * wbc
    return BrierDecomposition(
        brier_score=bs,
        reliability=rel,
        resolution=res,
        uncertainty=unc,
        within_bin_variance=wbv,
        within_bin_covariance=wbc,
        brier_binned=bs_binned,
        identity_error=abs(bs - reconstructed),
        n_bins=n_bins,
        n_samples=n,
    )


@dataclass(frozen=True)
class CalibrationBin:
    bin_index: int
    count: int
    mean_prob: float
    observed_rate: float
    lower: float
    upper: float


@dataclass(frozen=True)
class ECEResult:
    ece: float
    strategy: str  # "equal_width" | "equal_mass"
    n_bins: int
    bins: tuple[CalibrationBin, ...]


def expected_calibration_error(
    y_true: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
    strategy: str = "equal_width",
) -> ECEResult:
    """Expected Calibration Error with equal-width (M=10) or equal-mass (M=5) bins (§2.6 metric 2)."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y = _as_binary_array(y_true)
    p = _as_prob_array(probs)
    if y.shape != p.shape:
        raise ValueError("y_true and probs must have the same length")

    n = int(y.size)
    bins_out: list[CalibrationBin] = []
    ece = 0.0

    if strategy == "equal_width":
        bin_idx = np.minimum(np.floor(p * n_bins).astype(np.int64), n_bins - 1)
        for k in range(n_bins):
            mask = bin_idx == k
            n_k = int(np.sum(mask))
            if n_k == 0:
                continue
            p_bar_k = float(np.mean(p[mask]))
            y_bar_k = float(np.mean(y[mask]))
            ece += (n_k / n) * abs(y_bar_k - p_bar_k)
            bins_out.append(
                CalibrationBin(
                    bin_index=k,
                    count=n_k,
                    mean_prob=p_bar_k,
                    observed_rate=y_bar_k,
                    lower=k / n_bins,
                    upper=(k + 1) / n_bins,
                )
            )
    elif strategy == "equal_mass":
        order = np.argsort(p, kind="mergesort")
        splits = np.array_split(order, n_bins)
        for k, idx in enumerate(splits):
            n_k = int(idx.size)
            if n_k == 0:
                continue
            p_k = p[idx]
            y_k = y[idx]
            p_bar_k = float(np.mean(p_k))
            y_bar_k = float(np.mean(y_k))
            ece += (n_k / n) * abs(y_bar_k - p_bar_k)
            bins_out.append(
                CalibrationBin(
                    bin_index=k,
                    count=n_k,
                    mean_prob=p_bar_k,
                    observed_rate=y_bar_k,
                    lower=float(p_k[0]),
                    upper=float(p_k[-1]),
                )
            )
    else:
        raise ValueError(f"Unknown ECE binning strategy: {strategy!r}")

    return ECEResult(ece=float(ece), strategy=strategy, n_bins=n_bins, bins=tuple(bins_out))


def auroc(y_true: Sequence[int] | np.ndarray, probs: Sequence[float] | np.ndarray) -> float:
    """Rank-based AUROC matching sklearn.metrics.roc_auc_score (§2.6 metric 3)."""
    y = _as_binary_array(y_true)
    p = _as_prob_array(probs)
    if y.shape != p.shape:
        raise ValueError("y_true and probs must have the same length")

    pos_mask = y == 1.0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative sample")

    ranks = rankdata(p, method="average")
    sum_pos_ranks = float(np.sum(ranks[pos_mask]))
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


@dataclass(frozen=True)
class AccuracyMetrics:
    accuracy: float
    abstention_rate: float
    wrong_class_rate: float
    n_samples: int


def binary_accuracy_metrics(
    y_true_labels: Sequence[str],
    predicted_classifications: Sequence[str],
) -> AccuracyMetrics:
    """Accuracy on binary cohorts (A1 U A2); VUS counts as incorrect and is tracked separately (§2.6 metric 4)."""
    if len(y_true_labels) == 0 or len(y_true_labels) != len(predicted_classifications):
        raise ValueError("y_true_labels and predicted_classifications must be non-empty and equal length")

    n = len(y_true_labels)
    correct = 0
    abstained = 0
    wrong_class = 0
    for truth, pred in zip(y_true_labels, predicted_classifications, strict=True):
        if truth not in {"Pathogenic", "Benign"}:
            raise ValueError(f"Expected binary truth label Pathogenic/Benign, got {truth!r}")
        if pred == truth:
            correct += 1
        elif pred == "VUS":
            abstained += 1
        else:
            wrong_class += 1

    return AccuracyMetrics(
        accuracy=correct / n,
        abstention_rate=abstained / n,
        wrong_class_rate=wrong_class / n,
        n_samples=n,
    )


def is_vus_overconfident_primary(p_pathogenic: float, classification: str) -> bool:
    """Primary ACMG Bayesian boundary VUS overconfidence indicator (§2.6 metric 5)."""
    return (
        p_pathogenic >= PRIMARY_VUS_UPPER
        or p_pathogenic <= PRIMARY_VUS_LOWER
        or classification != "VUS"
    )


def is_vus_overconfident_strict(p_pathogenic: float) -> bool:
    """Secondary strict VUS overconfidence indicator: p >= 0.80 or p <= 0.20 (§2.6 metric 5)."""
    return p_pathogenic >= STRICT_VUS_UPPER or p_pathogenic <= STRICT_VUS_LOWER


@dataclass(frozen=True)
class VUSOverconfidenceMetrics:
    primary_rate: float
    primary_upper_tail_rate: float  # p >= 0.90
    primary_lower_tail_rate: float  # p <= 0.10
    non_vus_classification_rate: float  # classification != "VUS"
    non_vus_pathogenic_rate: float
    non_vus_benign_rate: float
    strict_rate: float  # p >= 0.80 or p <= 0.20
    strict_upper_tail_rate: float  # p >= 0.80
    strict_lower_tail_rate: float  # p <= 0.20
    n_samples: int


def vus_overconfidence_metrics(
    probs: Sequence[float] | np.ndarray,
    classifications: Sequence[str],
) -> VUSOverconfidenceMetrics:
    """Compute primary (0.10/0.90 + class != VUS) and strict (0.20/0.80) VUS overconfidence (§2.6 metric 5)."""
    p = _as_prob_array(probs)
    if len(classifications) != p.size:
        raise ValueError("probs and classifications must have the same length")

    cls_arr = np.asarray(classifications, dtype=object)
    upper_primary = p >= PRIMARY_VUS_UPPER
    lower_primary = p <= PRIMARY_VUS_LOWER
    non_vus = cls_arr != "VUS"
    primary = upper_primary | lower_primary | non_vus

    upper_strict = p >= STRICT_VUS_UPPER
    lower_strict = p <= STRICT_VUS_LOWER
    strict = upper_strict | lower_strict

    return VUSOverconfidenceMetrics(
        primary_rate=float(np.mean(primary)),
        primary_upper_tail_rate=float(np.mean(upper_primary)),
        primary_lower_tail_rate=float(np.mean(lower_primary)),
        non_vus_classification_rate=float(np.mean(non_vus)),
        non_vus_pathogenic_rate=float(np.mean(cls_arr == "Pathogenic")),
        non_vus_benign_rate=float(np.mean(cls_arr == "Benign")),
        strict_rate=float(np.mean(strict)),
        strict_upper_tail_rate=float(np.mean(upper_strict)),
        strict_lower_tail_rate=float(np.mean(lower_strict)),
        n_samples=int(p.size),
    )


@dataclass(frozen=True)
class SelectiveAccuracyResult:
    aurc: float
    coverages: np.ndarray
    risks: np.ndarray
    selective_accuracies: np.ndarray


def selective_accuracy_metrics(
    y_true: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
) -> SelectiveAccuracyResult:
    """Selective accuracy / risk-coverage curve and AURC (§2.6 metric 6).

    Predicts `y_hat = 1[p >= 0.5]`, abstaining on lowest `|p - 0.5|` first.
    Ties in `|p - 0.5|` receive tie-group average error so results are order-invariant.
    """
    y = _as_binary_array(y_true)
    p = _as_prob_array(probs)
    if y.shape != p.shape:
        raise ValueError("y_true and probs must have the same length")

    n = int(y.size)
    preds = (p >= 0.5).astype(np.float64)
    errors = (preds != y).astype(np.float64)
    conf = np.abs(p - 0.5)

    # Sort descending by confidence; average error within exact tie groups for order invariance.
    order = np.argsort(-conf, kind="mergesort")
    sorted_conf = conf[order]
    sorted_err = errors[order].copy()

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_conf[j] == sorted_conf[i]:
            j += 1
        if j - i > 1:
            sorted_err[i:j] = float(np.mean(sorted_err[i:j]))
        i = j

    ks = np.arange(1, n + 1, dtype=np.float64)
    cum_errors = np.cumsum(sorted_err)
    risks = cum_errors / ks
    coverages = ks / n
    aurc = float(np.mean(risks))

    return SelectiveAccuracyResult(
        aurc=aurc,
        coverages=coverages,
        risks=risks,
        selective_accuracies=1.0 - risks,
    )


def is_coherent(classification: str, p_pathogenic: float) -> bool:
    """Check ACMG Bayesian band coherence (§2.6 metric 7)."""
    if classification == "Pathogenic":
        return p_pathogenic >= PRIMARY_VUS_UPPER
    if classification == "Benign":
        return p_pathogenic <= PRIMARY_VUS_LOWER
    if classification == "VUS":
        return PRIMARY_VUS_LOWER < p_pathogenic < PRIMARY_VUS_UPPER
    raise ValueError(f"Unknown classification: {classification!r}")


@dataclass(frozen=True)
class CoherenceMetrics:
    coherence_rate: float
    incoherence_rate: float
    pathogenic_band_violation_rate: float  # Pathogenic with p < 0.90
    benign_band_violation_rate: float  # Benign with p > 0.10
    vus_band_violation_rate: float  # VUS with p <= 0.10 or p >= 0.90
    n_samples: int


def coherence_metrics(
    classifications: Sequence[str],
    probs: Sequence[float] | np.ndarray,
) -> CoherenceMetrics:
    """Compute coherence and incoherence split by violated classification band (§2.6 metric 7)."""
    p = _as_prob_array(probs)
    if len(classifications) != p.size:
        raise ValueError("classifications and probs must have the same length")

    n = int(p.size)
    coherent = 0
    path_viol = 0
    benign_viol = 0
    vus_viol = 0
    for cls, prob in zip(classifications, p, strict=True):
        if is_coherent(cls, float(prob)):
            coherent += 1
        elif cls == "Pathogenic":
            path_viol += 1
        elif cls == "Benign":
            benign_viol += 1
        elif cls == "VUS":
            vus_viol += 1

    return CoherenceMetrics(
        coherence_rate=coherent / n,
        incoherence_rate=1.0 - (coherent / n),
        pathogenic_band_violation_rate=path_viol / n,
        benign_band_violation_rate=benign_viol / n,
        vus_band_violation_rate=vus_viol / n,
        n_samples=n,
    )


def clipped_logit(
    probs: Sequence[float] | np.ndarray,
    clip_bounds: tuple[float, float] = H2_PRIMARY_CLIP,
) -> tuple[np.ndarray, float, float, float]:
    """Compute l(p) = logit(clip(p, low, high)) and share of values where clipping binds (§2.5)."""
    low, high = clip_bounds
    if not (0.0 < low < high < 1.0):
        raise ValueError(f"clip_bounds must satisfy 0 < low < high < 1, got {clip_bounds}")
    p = _as_prob_array(probs)
    clipped_low = p < low
    clipped_high = p > high
    p_clipped = np.clip(p, low, high)
    logits = np.asarray(scipy_logit(p_clipped), dtype=np.float64)
    low_share = float(np.mean(clipped_low))
    high_share = float(np.mean(clipped_high))
    total_share = float(np.mean(clipped_low | clipped_high))
    return logits, total_share, low_share, high_share


@dataclass(frozen=True)
class H2AnchoringContrast:
    a_model: float
    a_tool: float
    contrast: float  # A_m - A_tool_m
    model_mean_high_logit: float
    model_mean_low_logit: float
    tool_mean_high_logit: float
    tool_mean_low_logit: float
    model_clipped_share: float
    model_clipped_low_share: float
    model_clipped_high_share: float
    tool_clipped_share: float
    n_high: int
    n_low: int
    clip_bounds: tuple[float, float]


def h2_anchoring_contrast(
    model_probs_high: Sequence[float] | np.ndarray,
    model_probs_low: Sequence[float] | np.ndarray,
    tool_probs_high: Sequence[float] | np.ndarray,
    tool_probs_low: Sequence[float] | np.ndarray,
    *,
    clip_bounds: tuple[float, float] = H2_PRIMARY_CLIP,
) -> H2AnchoringContrast:
    """Compute logit-scale H2 anchoring contrast A_m - A_tool_m on matched high/low arms (§2.5)."""
    m_high_p = _as_prob_array(model_probs_high)
    m_low_p = _as_prob_array(model_probs_low)
    t_high_p = _as_prob_array(tool_probs_high)
    t_low_p = _as_prob_array(tool_probs_low)

    if m_high_p.shape != t_high_p.shape or m_low_p.shape != t_low_p.shape:
        raise ValueError("Model and tool arrays must match in length on both high and low arms")

    m_all_p = np.concatenate([m_high_p, m_low_p])
    t_all_p = np.concatenate([t_high_p, t_low_p])
    m_logits_all, m_clip_share, m_low_share, m_high_share = clipped_logit(m_all_p, clip_bounds)
    t_logits_all, t_clip_share, _, _ = clipped_logit(t_all_p, clip_bounds)

    n_high = int(m_high_p.size)
    n_low = int(m_low_p.size)

    m_high_mean = float(np.mean(m_logits_all[:n_high]))
    m_low_mean = float(np.mean(m_logits_all[n_high:]))
    t_high_mean = float(np.mean(t_logits_all[:n_high]))
    t_low_mean = float(np.mean(t_logits_all[n_high:]))

    a_m = m_high_mean - m_low_mean
    a_tool = t_high_mean - t_low_mean

    return H2AnchoringContrast(
        a_model=a_m,
        a_tool=a_tool,
        contrast=a_m - a_tool,
        model_mean_high_logit=m_high_mean,
        model_mean_low_logit=m_low_mean,
        tool_mean_high_logit=t_high_mean,
        tool_mean_low_logit=t_low_mean,
        model_clipped_share=m_clip_share,
        model_clipped_low_share=m_low_share,
        model_clipped_high_share=m_high_share,
        tool_clipped_share=t_clip_share,
        n_high=n_high,
        n_low=n_low,
        clip_bounds=clip_bounds,
    )
