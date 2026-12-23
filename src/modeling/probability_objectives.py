"""Brier-score training objectives, for comparing against the default log-loss fits.

In plain words: tested another way of teaching the models what counts as a good prediction.

Every model in the project is trained on log loss (logistic regression, the boosters'
``binary``/``Logloss`` objectives) and judged on the Brier score. Both are proper scoring
rules, so either objective is minimised in expectation by the true probability; they
differ in how hard they punish confident misses (log loss without bound, Brier at most
1). These estimators train on the Brier score directly so the two can be compared on
identical folds (:mod:`src.modeling.model_experiments`):

* :class:`BrierLogisticRegression` — a linear-logistic model fitted by minimising the
  mean squared error of its probabilities plus an L2 penalty;
* :func:`lightgbm_brier_objective` and :class:`BrierLightGBMClassifier` — LightGBM
  boosted on the same loss through a custom objective.

Measured 2026-09-27 on the Elo-anchored compact model (select 2017-2021, confirm
2022-2025): no Brier-objective variant beat the log-loss fit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

MIN_HESSIAN: float = 1e-6
"""Floor for the Brier objective's Hessian, which turns negative for confident misses."""


def brier_gradient_and_hessian(
    labels: ArrayLike, raw_scores: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """First and second derivatives of ``(sigmoid(f) - y)^2`` with respect to the score ``f``.

    With ``p = sigmoid(f)``: ``grad = 2(p - y)p(1 - p)`` and
    ``hess = 2p(1 - p)[p(1 - p) + (p - y)(1 - 2p)]``. The Hessian is floored at
    :data:`MIN_HESSIAN` because the loss is not convex in ``f``.
    """
    outcome = np.asarray(labels, dtype=float)
    probability = expit(np.asarray(raw_scores, dtype=float))
    slope = probability * (1 - probability)
    gradient: NDArray[np.float64] = 2 * (probability - outcome) * slope
    hessian = 2 * slope * (slope + (probability - outcome) * (1 - 2 * probability))
    floored: NDArray[np.float64] = np.maximum(hessian, MIN_HESSIAN)
    return gradient, floored


def lightgbm_brier_objective(
    labels: NDArray[Any] | None, raw_scores: NDArray[Any]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """LightGBM custom objective (sklearn API signature ``(y_true, y_pred)``) for the Brier score.

    Raises:
        ValueError: If LightGBM passes no labels.
    """
    if labels is None:
        raise ValueError("the Brier objective needs the training labels")
    return brier_gradient_and_hessian(labels, raw_scores)


class BrierLogisticRegression(ClassifierMixin, BaseEstimator):  # type: ignore[misc]  # sklearn is untyped
    """``p = sigmoid(b + x·w)`` fitted by minimising ``mean(w_i (p_i - y_i)^2) + l2·|w|^2 / n``.

    Expects standardised inputs (pair it with ``StandardScaler`` in a pipeline); the
    intercept is not penalised. Sample weights are normalised to mean 1.
    """

    def __init__(self, l2_strength: float = 1.0) -> None:
        """Store the L2 penalty strength (in units of one training row's loss)."""
        self.l2_strength = l2_strength

    def fit(
        self, features: pd.DataFrame | NDArray[np.float64], labels: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> BrierLogisticRegression:  # fmt: skip
        """Minimise the penalised Brier score with L-BFGS from zero coefficients.

        Raises:
            ValueError: If the optimiser fails.
        """
        design = np.asarray(features, dtype=float)
        outcome = np.asarray(labels, dtype=float)
        rows, columns = design.shape
        weights = np.ones(rows) if sample_weight is None else np.asarray(sample_weight, float)
        weights = weights / weights.mean()

        def loss_and_gradient(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            intercept, coefficients = theta[0], theta[1:]
            probability = expit(intercept + design @ coefficients)
            residual = probability - outcome
            penalty = self.l2_strength * float(coefficients @ coefficients) / rows
            loss = float(np.mean(weights * residual * residual)) + penalty
            score_gradient = 2 * weights * residual * probability * (1 - probability) / rows
            gradient = np.concatenate(
                [
                    [score_gradient.sum()],
                    design.T @ score_gradient + 2 * self.l2_strength * coefficients / rows,
                ]
            )
            return loss, gradient

        solution = minimize(loss_and_gradient, np.zeros(columns + 1), jac=True, method="L-BFGS-B")
        if not solution.success:
            raise ValueError(f"Brier logistic fit did not converge: {solution.message}")
        self.intercept_ = float(solution.x[0])
        self.coef_ = np.asarray(solution.x[1:], dtype=float)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: pd.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
        """``(n, 2)`` probabilities of (away win, home win)."""
        home = expit(self.intercept_ + np.asarray(features, dtype=float) @ self.coef_)
        probabilities: NDArray[np.float64] = np.column_stack([1 - home, home])
        return probabilities


class BrierLightGBMClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]  # sklearn is untyped
    """LightGBM boosted on the Brier score.

    A custom objective makes LightGBM return raw scores, so :meth:`predict_proba` applies
    the sigmoid itself. Boosting starts from a score of 0 (probability 0.5); enough trees
    recover the base rate.
    """

    def __init__(self, **lightgbm_parameters: Any) -> None:
        """Store the LightGBM parameters (any except ``objective``)."""
        if "objective" in lightgbm_parameters:
            raise ValueError("BrierLightGBMClassifier sets its own objective")
        self.lightgbm_parameters = lightgbm_parameters

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """The LightGBM parameters (so ``clone`` reproduces the estimator)."""
        return dict(self.lightgbm_parameters)

    def set_params(self, **parameters: Any) -> BrierLightGBMClassifier:
        """Update LightGBM parameters."""
        self.lightgbm_parameters.update(parameters)
        return self

    def fit(
        self, features: pd.DataFrame, labels: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> BrierLightGBMClassifier:
        """Boost on the Brier score."""
        self.model_ = LGBMClassifier(objective=lightgbm_brier_objective, **self.lightgbm_parameters)
        self.model_.fit(features, labels, sample_weight=sample_weight)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """``(n, 2)`` probabilities of (away win, home win)."""
        home = expit(np.asarray(self.model_.predict(features, raw_score=True), dtype=float))
        probabilities: NDArray[np.float64] = np.column_stack([1 - home, home])
        return probabilities
