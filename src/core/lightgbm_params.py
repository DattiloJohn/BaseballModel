"""Validated LightGBM hyper-parameters for the pitch-level graders.

``pitch_plus`` (Stuff+/Location+) and ``swing_decision`` (Swing Decision+) each train
LightGBM models on millions of pitches. Their hyper-parameters are declared as
:class:`LightGBMParams` so a typo or wrong type fails at import time rather than being
silently ignored by LightGBM's ``**kwargs``.

The graders are **frozen**: they learn only from seasons up to
:data:`GRADER_LAST_TRAINING_SEASON`, and every reference statistic they grade against
(run-value prices, approach-angle residual means, plus scales, category lists) comes
from those seasons too. Ingesting a new season therefore grades it with the same
models and never rewrites the grades of games already in the warehouse, and training
is deterministic, so a rebuild reproduces them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

if TYPE_CHECKING:
    import lightgbm as lgb

SILENT: Literal[-1] = -1
"""LightGBM ``verbose`` level that suppresses training output."""

GRADER_LAST_TRAINING_SEASON: Final[int] = 2021
"""Last season the graders train on and take their reference statistics from.

``pitch_tunnel`` fixes its 0–100 scale and percentiles on the same seasons.

Matches the project's tuning cutoff, so grades for 2022 onward are out-of-sample.
Changing it retrains the graders and rewrites every grade.
"""


def frozen_categories(
    values: pd.Series[str], training_rows: pd.Series[bool]
) -> pd.Series[pd.CategoricalDtype]:
    """``values`` as a categorical whose categories are those seen in the training rows.

    A value first seen after the training seasons becomes ``NaN`` (so the row is left
    ungraded) instead of adding a category that would renumber the others.
    """
    categories = sorted(values[training_rows].dropna().unique())
    return pd.Series(pd.Categorical(values, categories=categories), index=values.index)


class LightGBMParams(BaseModel):
    """Hyper-parameters shared by the grader regressors and classifiers."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    objective: Literal["regression", "multiclass", "binary"]
    n_estimators: int
    learning_rate: float
    num_leaves: int
    min_child_samples: int
    subsample: float
    subsample_freq: int
    colsample_bytree: float
    reg_lambda: float
    random_state: int
    num_class: int | None = None
    """Number of outcome classes; required for, and only used by, ``multiclass``
    (``binary`` needs none)."""

    @model_validator(mode="after")
    def _num_class_matches_objective(self) -> Self:
        if (self.objective == "multiclass") != (self.num_class is not None):
            raise ValueError("num_class must be set exactly when objective is 'multiclass'")
        return self

    def regressor(self, n_jobs: int) -> lgb.LGBMRegressor:
        """A new, unfitted ``LGBMRegressor`` with these parameters."""
        import lightgbm as lgb  # deferred: only model training needs LightGBM loaded

        if self.objective != "regression":
            raise ValueError(f"a {self.objective} parameter set cannot build a regressor")
        return lgb.LGBMRegressor(
            objective=self.objective,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=self.subsample_freq,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            n_jobs=n_jobs,
            random_state=self.random_state,
            verbose=SILENT,
            # reproducible fits: the same rows and parameters give the same model
            # (``force_row_wise`` pins the histogram layout LightGBM would pick by timing)
            deterministic=True,
            force_row_wise=True,
        )

    def classifier(self, n_jobs: int) -> lgb.LGBMClassifier:
        """A new, unfitted ``LGBMClassifier`` (multiclass or binary) with these parameters."""
        import lightgbm as lgb  # deferred: only model training needs LightGBM loaded

        if self.objective == "regression":
            raise ValueError("a regression parameter set cannot build a classifier")
        classifier = lgb.LGBMClassifier(
            objective=self.objective,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=self.subsample_freq,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            n_jobs=n_jobs,
            random_state=self.random_state,
            verbose=SILENT,
            # reproducible fits: the same rows and parameters give the same model
            # (``force_row_wise`` pins the histogram layout LightGBM would pick by timing)
            deterministic=True,
            force_row_wise=True,
        )
        if self.num_class is not None:
            classifier.set_params(num_class=self.num_class)
        return classifier
