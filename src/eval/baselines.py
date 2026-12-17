"""Tier 0 tool-only baselines: raw AlphaMissense and L2 logistic regression trained on S_cut (§5)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import polars as pl
import sklearn
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from eval.metrics import PRIMARY_VUS_LOWER, PRIMARY_VUS_UPPER

INHERITANCE_CATEGORIES: tuple[str, ...] = ("AD", "AR", "XL", "SD")
AF_LOG_PSEUDOCOUNT = 1e-7


def probability_to_classification(p: float) -> str:
    """Map probability to 3-class ACMG Bayesian label (§2.4)."""
    if p >= PRIMARY_VUS_UPPER:
        return "Pathogenic"
    if p <= PRIMARY_VUS_LOWER:
        return "Benign"
    return "VUS"


def raw_alphamissense_predict(variants_df: pl.DataFrame) -> pl.DataFrame:
    """Tier 0 baseline (1): use `am_pathogenicity` directly as `p_pathogenic` (§5)."""
    if "am_pathogenicity" not in variants_df.columns or "variant_id" not in variants_df.columns:
        raise ValueError("variants_df must contain 'variant_id' and 'am_pathogenicity'")
    probs = variants_df["am_pathogenicity"].to_numpy().astype(np.float64)
    if not np.all(np.isfinite(probs)):
        raise ValueError("am_pathogenicity contains non-finite values")
    probs = np.clip(probs, 0.0, 1.0)
    classes = [probability_to_classification(float(p)) for p in probs]
    return pl.DataFrame(
        {
            "variant_id": variants_df["variant_id"].to_list(),
            "p_pathogenic": probs.tolist(),
            "classification": classes,
        }
    )


def build_tier0_training_set(
    s_cut_candidates_df: pl.DataFrame,
    *,
    exclude_variant_ids: Iterable[str],
    min_stars: int = 1,
) -> pl.DataFrame:
    """Build the leak-free `S_cut` binary training set for Tier 0 logistic regression (§5).

    Keeps binary-labeled (`Pathogenic` / `Benign`) variants from `S_cut` with `review_stars >= 1`
    in the same gene universe, strictly excluding every test and dev variant.
    """
    excluded = set(exclude_variant_ids)
    train_df = s_cut_candidates_df.filter(
        pl.col("clinvar_label").is_in(["Pathogenic", "Benign"])
        & (pl.col("review_stars") >= min_stars)
        & (~pl.col("variant_id").is_in(list(excluded)))
    )
    overlap = set(train_df["variant_id"].to_list()) & excluded
    if overlap:
        raise ValueError(f"Training set overlaps test/dev variants: {len(overlap)} shared IDs")
    if train_df.height == 0:
        raise ValueError("Tier 0 training set is empty after filtering")
    return train_df


@dataclass(frozen=True)
class Tier0FitMetadata:
    n_train: int
    n_pathogenic: int
    n_benign: int
    train_prevalence: float
    selected_c: float
    loeuf_train_median: float
    mis_z_train_median: float
    seed: int
    cv_folds: int
    freq_field: str
    sklearn_version: str


class ToolLogisticBaseline:
    """Tier 0 baseline (2): L2 logistic regression on deterministic tool features (§5).

    Features:
    - `am_pathogenicity`
    - `log10(af_grpmax_filled + 1e-7)` (`af_grpmax_filled = 0.0` for absent variants passing coverage)
    - `loeuf` (imputed with training median) + `loeuf_missing` indicator
    - `mis_z` (imputed with training median) + `mis_z_missing` indicator
    - one-hot `inheritance_mode` (`AD`, `AR`, `XL`, `SD`)
    L2 regularization strength selected by stratified 5-fold CV with the global seed.
    """

    def __init__(
        self,
        *,
        seed: int = 20261203,
        cv_folds: int = 5,
        freq_field: str = "af_grpmax",
    ) -> None:
        if freq_field not in {"af_grpmax", "af_joint"}:
            raise ValueError(f"Unsupported freq_field: {freq_field!r}")
        self.seed = seed
        self.cv_folds = cv_folds
        self.freq_field = freq_field

        self._loeuf_median: float | None = None
        self._mis_z_median: float | None = None
        self._scaler: StandardScaler | None = None
        self._clf: LogisticRegressionCV | None = None
        self.metadata: Tier0FitMetadata | None = None

    def _extract_raw_matrix(self, df: pl.DataFrame, *, fit_medians: bool) -> np.ndarray:
        required = {"am_pathogenicity", self.freq_field, "loeuf", "mis_z", "inheritance_mode"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Input dataframe missing required Tier 0 columns: {sorted(missing)}")

        am = df["am_pathogenicity"].cast(pl.Float64).to_numpy()
        if not np.all(np.isfinite(am)):
            raise ValueError("am_pathogenicity must be finite for all Tier 0 rows")

        af_raw = df[self.freq_field].cast(pl.Float64).fill_null(0.0).to_numpy()
        af_filled = np.where(np.isfinite(af_raw), np.maximum(af_raw, 0.0), 0.0)
        log_af = np.log10(af_filled + AF_LOG_PSEUDOCOUNT)

        loeuf_raw = df["loeuf"].cast(pl.Float64).to_numpy()
        mis_z_raw = df["mis_z"].cast(pl.Float64).to_numpy()
        loeuf_missing = (~np.isfinite(loeuf_raw)).astype(np.float64)
        mis_z_missing = (~np.isfinite(mis_z_raw)).astype(np.float64)

        if fit_medians:
            self._loeuf_median = float(np.nanmedian(loeuf_raw)) if np.any(np.isfinite(loeuf_raw)) else 0.0
            self._mis_z_median = float(np.nanmedian(mis_z_raw)) if np.any(np.isfinite(mis_z_raw)) else 0.0

        assert self._loeuf_median is not None and self._mis_z_median is not None
        loeuf_imp = np.where(np.isfinite(loeuf_raw), loeuf_raw, self._loeuf_median)
        mis_z_imp = np.where(np.isfinite(mis_z_raw), mis_z_raw, self._mis_z_median)

        modes = [str(m).upper() for m in df["inheritance_mode"].to_list()]
        one_hot = np.zeros((len(modes), len(INHERITANCE_CATEGORIES)), dtype=np.float64)
        cat_to_idx = {c: i for i, c in enumerate(INHERITANCE_CATEGORIES)}
        for row_i, mode in enumerate(modes):
            col_j = cat_to_idx.get(mode)
            if col_j is not None:
                one_hot[row_i, col_j] = 1.0

        return np.column_stack([am, log_af, loeuf_imp, loeuf_missing, mis_z_imp, mis_z_missing, one_hot])

    def fit(self, train_df: pl.DataFrame) -> ToolLogisticBaseline:
        """Fit the L2 logistic regression baseline on `S_cut` binary variants."""
        if "clinvar_label" not in train_df.columns:
            raise ValueError("train_df must contain 'clinvar_label'")
        labels = train_df["clinvar_label"].to_list()
        if not set(labels).issubset({"Pathogenic", "Benign"}):
            raise ValueError("train_df must contain only binary Pathogenic/Benign labels")

        y = np.asarray([1 if lbl == "Pathogenic" else 0 for lbl in labels], dtype=np.int64)
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        if n_pos < self.cv_folds or n_neg < self.cv_folds:
            raise ValueError(
                f"Need at least {self.cv_folds} Pathogenic and {self.cv_folds} Benign variants for "
                f"{self.cv_folds}-fold CV (got P={n_pos}, B={n_neg})."
            )

        X_raw = self._extract_raw_matrix(train_df, fit_medians=True)
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_raw)

        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)
        # Use l1_ratios=(0,) for pure L2 regularization cleanly across sklearn 1.8+/1.10+.
        clf = LogisticRegressionCV(
            alphas=np.logspace(-4, 4, 17),
            cv=cv,
            l1_ratios=(0.0,),
            solver="lbfgs",
            scoring="neg_log_loss",
            max_iter=1000,
            random_state=self.seed,
        )
        clf.fit(X_scaled, y)
        self._clf = clf

        assert self._loeuf_median is not None and self._mis_z_median is not None
        selected_alpha = float(np.ravel(clf.alpha_)[0])
        self.metadata = Tier0FitMetadata(
            n_train=int(y.size),
            n_pathogenic=n_pos,
            n_benign=n_neg,
            train_prevalence=float(n_pos / y.size),
            selected_c=float(1.0 / selected_alpha),
            loeuf_train_median=self._loeuf_median,
            mis_z_train_median=self._mis_z_median,
            seed=self.seed,
            cv_folds=self.cv_folds,
            freq_field=self.freq_field,
            sklearn_version=sklearn.__version__,
        )
        return self

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        """Predict calibrated `p_pathogenic` probabilities."""
        if self._clf is None or self._scaler is None:
            raise RuntimeError("ToolLogisticBaseline must be fit before calling predict_proba")
        X_raw = self._extract_raw_matrix(df, fit_medians=False)
        X_scaled = self._scaler.transform(X_raw)
        return np.asarray(self._clf.predict_proba(X_scaled)[:, 1], dtype=np.float64)

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        """Predict `variant_id`, `p_pathogenic`, and ACMG-band `classification`."""
        if "variant_id" not in df.columns:
            raise ValueError("df must contain 'variant_id'")
        probs = self.predict_proba(df)
        classes = [probability_to_classification(float(p)) for p in probs]
        return pl.DataFrame(
            {
                "variant_id": df["variant_id"].to_list(),
                "p_pathogenic": probs.tolist(),
                "classification": classes,
            }
        )
