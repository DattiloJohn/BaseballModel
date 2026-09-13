"""Validated LightGBM hyper-parameters for the pitch-level graders.

``pitch_plus`` (Stuff+/Location+) and ``swing_decision`` (Swing Decision+) each train
LightGBM models on millions of pitches. Their hyper-parameters are declared as
:class:`LightGBMParams` so a typo or wrong type fails at import time rather than being
silently ignored by LightGBM's ``**kwargs``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

if TYPE_CHECKING:
    import lightgbm as lgb

SILENT: Literal[-1] = -1
"""LightGBM ``verbose`` level that suppresses training output."""


class LightGBMParams(BaseModel):
    """Hyper-parameters shared by the grader regressors and classifiers."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    objective: Literal["regression", "multiclass"]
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
    """Number of outcome classes; required for, and only used by, ``multiclass``."""

    @model_validator(mode="after")
    def _num_class_matches_objective(self) -> Self:
        if (self.objective == "multiclass") != (self.num_class is not None):
            raise ValueError("num_class must be set exactly when objective is 'multiclass'")
        return self

    def regressor(self, n_jobs: int) -> lgb.LGBMRegressor:
        """A new, unfitted ``LGBMRegressor`` with these parameters."""
        import lightgbm as lgb  # deferred: only model training needs LightGBM loaded

        if self.num_class is not None:
            raise ValueError("a multiclass parameter set cannot build a regressor")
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
        )

    def classifier(self, n_jobs: int) -> lgb.LGBMClassifier:
        """A new, unfitted multiclass ``LGBMClassifier`` with these parameters."""
        import lightgbm as lgb  # deferred: only model training needs LightGBM loaded

        if self.num_class is None:
            raise ValueError("a classifier needs a multiclass parameter set with num_class")
        return lgb.LGBMClassifier(
            objective=self.objective,
            num_class=self.num_class,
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
        )
