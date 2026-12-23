"""Models that start from a fixed log-odds offset (ideas N41 and N36, and model 2).

In plain words: tested models that start from another prediction and only learn what to correct.

The offset is a number already in the features, known before first pitch, that the model
adds to its own log-odds with coefficient 1 and no penalty; the model learns only the
correction. Here the offset is Elo's pre-game log-odds (``elo_logit``) or Elo's pre-game
home-win probability (``elo_prob_home``), turned into log-odds.

* :class:`OffsetLogistic` — L2 logistic regression on the other (standardised) inputs.
* :class:`OffsetBooster` — XGBoost, LightGBM or CatBoost boosting from the offset.
* :class:`ResidualBooster` — LightGBM with linear trees boosting from a fitted model's own
  log-odds (model 2 of the testing plan).

All are experiment candidates, run by the ``offset``, ``offset_v2`` and ``residual_booster``
suites of :mod:`src.modeling.model_experiments` (README §9 items 46 and 48); none was adopted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from xgboost import XGBClassifier


def offset_log_odds(
    features: pd.DataFrame, column: str, is_probability: bool = False
) -> NDArray[np.float64]:
    """The offset of every row, in log-odds.

    Raises:
        ValueError: If any row has no offset (a missing value, or a probability of 0 or 1).
    """
    values = features[column].to_numpy(dtype=float)
    offset: NDArray[np.float64] = logit(values) if is_probability else values
    if not np.isfinite(offset).all():
        raise ValueError(f"offset column {column!r} has missing or infinite values")
    return offset


def two_class(log_odds: NDArray[np.float64]) -> NDArray[np.float64]:
    """``(n, 2)`` probabilities of (0, 1) from the log-odds of 1."""
    home = expit(log_odds)
    probabilities: NDArray[np.float64] = np.column_stack([1 - home, home])
    return probabilities


class OffsetLogistic(ClassifierMixin, BaseEstimator):  # type: ignore[misc]  # sklearn is untyped
    """``logit p = offset + b + z·w``, with ``|w|² / (2C)`` on the standardised inputs only.

    The offset column is not among the penalised inputs. With ``free_slope`` its coefficient
    is fitted without penalty (``s·offset``) instead of fixed at 1; the intercept ``b`` is
    never penalised. ``C`` follows scikit-learn's convention.
    """

    def __init__(
        self,
        offset_column: str = "elo_logit",
        inverse_regularization: float = 0.01,
        free_slope: bool = False,
    ) -> None:
        """Store the offset column, ``C`` and whether the offset's slope is fitted."""
        self.offset_column = offset_column
        self.inverse_regularization = inverse_regularization
        self.free_slope = free_slope

    def _design(self, features: pd.DataFrame) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The offset and the design matrix: unpenalised columns first, then ``z``."""
        offset = offset_log_odds(features, self.offset_column)
        inputs = (features[self.columns_].to_numpy(dtype=float) - self.mean_) / self.scale_
        unpenalised: list[NDArray[np.float64]] = [np.ones(len(features))]
        if self.free_slope:
            # fitted as (s - 1), so the offset's own coefficient of 1 stays in `offset`
            unpenalised.append(offset)
        return offset, np.column_stack([*unpenalised, inputs])

    def fit(self, features: pd.DataFrame, labels: pd.Series[int]) -> OffsetLogistic:
        """Minimise the penalised log loss.

        Raises:
            ValueError: If the offset has missing values or the optimiser fails.
        """
        self.columns_ = [c for c in features.columns if c != self.offset_column]
        inputs = features[self.columns_]
        self.mean_ = inputs.mean().to_numpy(dtype=float)
        self.scale_ = inputs.std(ddof=0).replace(0, 1).to_numpy(dtype=float)
        offset, design = self._design(features)
        outcome = np.asarray(labels, dtype=float)
        penalty = np.full(design.shape[1], 1 / self.inverse_regularization)
        penalty[: design.shape[1] - len(self.columns_)] = 0.0

        def loss_and_gradient(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            log_odds = offset + design @ theta
            loss = float(np.sum(np.logaddexp(0, log_odds) - outcome * log_odds))
            loss += float(theta @ (penalty * theta)) / 2
            gradient = design.T @ (expit(log_odds) - outcome) + penalty * theta
            return loss, gradient

        solution = minimize(
            loss_and_gradient,
            np.zeros(design.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 2000},
        )
        if not solution.success:
            raise ValueError(f"offset logistic fit did not converge: {solution.message}")
        theta = np.asarray(solution.x, dtype=float)
        self.intercept_ = float(theta[0])
        self.offset_slope_ = 1.0 + float(theta[1]) if self.free_slope else 1.0
        self.coef_ = theta[design.shape[1] - len(self.columns_) :]
        self.theta_ = theta
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """``(n, 2)`` probabilities."""
        offset, design = self._design(features)
        return two_class(offset + design @ self.theta_)


class OffsetBooster(ClassifierMixin, BaseEstimator):  # type: ignore[misc]  # sklearn is untyped
    """A booster whose trees are added to the offset: ``logit p = offset + trees(x)``.

    Each library drops a training offset at prediction unless it is passed again, so the
    trees' raw scores are taken alone and the offset is added here. The booster sees every
    column of ``features``, the offset column included.
    """

    def __init__(
        self,
        booster: Any = None,
        offset_column: str = "elo_logit",
        offset_is_probability: bool = False,
    ) -> None:
        """Store the unfitted booster and where the offset is read."""
        self.booster = booster
        self.offset_column = offset_column
        self.offset_is_probability = offset_is_probability

    def _offset(self, features: pd.DataFrame) -> NDArray[np.float64]:
        return offset_log_odds(features, self.offset_column, self.offset_is_probability)

    def fit(self, features: pd.DataFrame, labels: pd.Series[int]) -> OffsetBooster:
        """Boost from the offset.

        Raises:
            TypeError: If the booster is not an XGBoost, LightGBM or CatBoost classifier.
            ValueError: If the offset has missing values.
        """
        offset = self._offset(features)
        fitted = clone(self.booster)
        if isinstance(fitted, XGBClassifier):
            fitted.fit(features, labels, base_margin=offset)
        elif isinstance(fitted, LGBMClassifier):
            fitted.fit(features, labels, init_score=offset)
        elif isinstance(fitted, CatBoostClassifier):
            fitted.fit(features, labels, baseline=offset)
        else:
            raise TypeError(f"no offset support for {type(fitted).__name__}")
        self.booster_ = fitted
        self.classes_ = np.array([0, 1])
        return self

    def raw_trees(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """The trees' raw scores alone, without the offset."""
        raw: NDArray[np.float64]
        if isinstance(self.booster_, XGBClassifier):
            zeros = np.zeros(len(features))
            raw = self.booster_.predict(features, output_margin=True, base_margin=zeros)
        elif isinstance(self.booster_, LGBMClassifier):
            raw = self.booster_.predict(features, raw_score=True)
        else:
            raw = self.booster_.predict(features, prediction_type="RawFormulaVal")
        return np.asarray(raw, dtype=float)

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """``(n, 2)`` probabilities of the offset plus the trees."""
        return two_class(self._offset(features) + self.raw_trees(features))


def offset_boosters(
    boosters: dict[str, object], offset_column: str, offset_is_probability: bool = False
) -> dict[str, object]:
    """Every booster of an ensemble, wrapped to boost from the offset."""
    return {
        name: OffsetBooster(booster, offset_column, offset_is_probability)
        for name, booster in boosters.items()
    }


class ResidualBooster(ClassifierMixin, BaseEstimator):  # type: ignore[misc]  # sklearn is untyped
    """``logit p = base(x) + trees(x)``: trees boosted from a fitted base model's log-odds.

    The base model is fitted on the training rows first, and its log-odds on those same rows
    are the boosting offset. The trees see the inputs only.
    """

    def __init__(self, base: Any = None, booster: Any = None) -> None:
        """Store the unfitted base model (with ``decision_function``) and LightGBM booster."""
        self.base = base
        self.booster = booster

    def fit(self, features: pd.DataFrame, labels: pd.Series[int]) -> ResidualBooster:
        """Fit the base model, then boost from its log-odds."""
        self.base_ = clone(self.base).fit(features, labels)
        self.booster_ = clone(self.booster).fit(
            features, labels, init_score=self.base_.decision_function(features)
        )
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """``(n, 2)`` probabilities of the base model plus the trees."""
        trees = self.booster_.predict(features, raw_score=True)
        return two_class(self.base_.decision_function(features) + trees)
