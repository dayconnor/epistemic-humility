"""Unit tests for Tier 0 baselines (raw AlphaMissense + S_cut L2 logistic regression, §5)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from eval.baselines import (
    ToolLogisticBaseline,
    build_tier0_training_set,
    raw_alphamissense_predict,
)
from eval.metrics import auroc, brier_score


def _synthetic_scut_dataset(seed: int = 101) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 160
    rows: list[dict[str, object]] = []
    modes = ["AD", "AD", "AD", "AR", "XL", "SD"]
    for i in range(n):
        is_path = i < n // 2
        if is_path:
            am = float(np.clip(rng.normal(0.88, 0.10), 0.01, 0.999))
            af: float | None = None if i % 3 == 0 else float(10 ** rng.uniform(-6.0, -4.2))
            loeuf: float | None = None if i % 11 == 0 else float(np.clip(rng.normal(0.25, 0.10), 0.05, 1.5))
            mis_z: float | None = None if i % 13 == 0 else float(rng.normal(3.2, 0.8))
            label = "Pathogenic"
        else:
            am = float(np.clip(rng.normal(0.18, 0.12), 0.001, 0.99))
            af = float(10 ** rng.uniform(-3.0, -0.8))
            loeuf = None if i % 11 == 0 else float(np.clip(rng.normal(0.75, 0.20), 0.1, 2.0))
            mis_z = None if i % 13 == 0 else float(rng.normal(0.1, 0.8))
            label = "Benign"

        rows.append(
            {
                "variant_id": f"17-{10000 + i}-G-A",
                "clinvar_label": label,
                "review_stars": 2 if i % 4 != 0 else 1,
                "am_pathogenicity": am,
                "af_grpmax": af,
                "af_joint": af,
                "loeuf": loeuf,
                "mis_z": mis_z,
                "inheritance_mode": modes[i % len(modes)],
            }
        )
    # Add a few VUS rows that build_tier0_training_set must exclude.
    for j in range(10):
        rows.append(
            {
                "variant_id": f"17-{20000 + j}-G-A",
                "clinvar_label": "VUS",
                "review_stars": 2,
                "am_pathogenicity": 0.50,
                "af_grpmax": 1e-4,
                "af_joint": 1e-4,
                "loeuf": 0.4,
                "mis_z": 1.0,
                "inheritance_mode": "AD",
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def test_raw_alphamissense_baseline_maps_bands_directly() -> None:
    df = pl.DataFrame(
        {
            "variant_id": ["v1", "v2", "v3"],
            "am_pathogenicity": [0.95, 0.50, 0.08],
        }
    )
    preds = raw_alphamissense_predict(df)
    assert preds["p_pathogenic"].to_list() == pytest.approx([0.95, 0.50, 0.08])
    assert preds["classification"].to_list() == ["Pathogenic", "VUS", "Benign"]


def test_tier0_logistic_regression_leak_free_training_imputation_and_reproducibility() -> None:
    full_df = _synthetic_scut_dataset()

    # Reserve 30 variants as held-out test/dev split.
    eval_ids = set(full_df["variant_id"].to_list()[:15] + full_df["variant_id"].to_list()[80:95])
    eval_df = full_df.filter(pl.col("variant_id").is_in(list(eval_ids)))

    train_df = build_tier0_training_set(full_df, exclude_variant_ids=eval_ids, min_stars=1)
    assert set(train_df["variant_id"].to_list()).isdisjoint(eval_ids)
    assert set(train_df["clinvar_label"].to_list()) == {"Pathogenic", "Benign"}

    model_a = ToolLogisticBaseline(seed=20261203, cv_folds=5).fit(train_df)
    model_b = ToolLogisticBaseline(seed=20261203, cv_folds=5).fit(train_df)

    assert model_a.metadata is not None
    assert model_a.metadata.n_train == train_df.height
    assert 0.0 < model_a.metadata.train_prevalence < 1.0
    assert model_a.metadata.sklearn_version != ""
    assert model_a.metadata.selected_c == model_b.metadata.selected_c

    preds_a = model_a.predict(eval_df)
    preds_b = model_b.predict(eval_df)
    np.testing.assert_allclose(preds_a["p_pathogenic"].to_numpy(), preds_b["p_pathogenic"].to_numpy(), atol=1e-12)

    y_eval = np.asarray([1 if l == "Pathogenic" else 0 for l in eval_df["clinvar_label"].to_list()])
    p_eval = preds_a["p_pathogenic"].to_numpy()
    assert auroc(y_eval, p_eval) > 0.90
    assert brier_score(y_eval, p_eval) < 0.12

    # Missing constraint values + absent gnomAD (None) at inference time must still produce finite probabilities.
    edge_df = pl.DataFrame(
        {
            "variant_id": ["edge1"],
            "am_pathogenicity": [0.91],
            "af_grpmax": [None],
            "loeuf": [None],
            "mis_z": [None],
            "inheritance_mode": ["AD"],
        },
        schema={
            "variant_id": pl.Utf8,
            "am_pathogenicity": pl.Float64,
            "af_grpmax": pl.Float64,
            "loeuf": pl.Float64,
            "mis_z": pl.Float64,
            "inheritance_mode": pl.Utf8,
        },
    )
    p_edge = model_a.predict_proba(edge_df)
    assert np.isfinite(p_edge[0]) and 0.0 <= p_edge[0] <= 1.0
