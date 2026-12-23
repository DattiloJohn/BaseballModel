"""Beta and Venn-Abers calibration of a fitted booster (N53, N54; 2026-12-12).

In plain words: tested ways to correct a model that is regularly too sure or not sure enough.

Both are fitted on the walk-forward's calibration slice, in place of the sigmoid of
:func:`src.modeling.run_models.calibrate_prefit`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.isotonic import isotonic_regression
from sklearn.linear_model import LogisticRegression

from src.modeling.offset_models import two_class

SCORE_FLOOR = 1e-6


def raw_scores(estimator: Any, features: pd.DataFrame) -> NDArray[np.float64]:
    """The booster's own home-win probability, kept inside (0, 1)."""
    scores = np.asarray(estimator.predict_proba(features)[:, 1], dtype=np.float64)
    return np.clip(scores, SCORE_FLOOR, 1 - SCORE_FLOOR)


def _beta_terms(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.column_stack([np.log(scores), -np.log1p(-scores)])


class BetaCalibrated:
    """``logit p = c + a ln s - b ln(1 - s)``, fitted without penalty.

    Unlike Kull et al. (2017), ``a`` and ``b`` are not held non-negative, so the map need not be
    monotone. Kept as run (README §9 item 48); constrain them before reusing it.
    """

    def __init__(self, estimator: Any, x_cal: pd.DataFrame, y_cal: pd.Series[int]) -> None:
        """Fit the three coefficients on the fitted ``estimator``'s calibration scores."""
        self.estimator = estimator
        self.line = LogisticRegression(C=np.inf, max_iter=5000, tol=1e-10).fit(
            _beta_terms(raw_scores(estimator, x_cal)), y_cal
        )

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """``(n, 2)`` calibrated probabilities."""
        terms = _beta_terms(raw_scores(self.estimator, features))
        probabilities: NDArray[np.float64] = self.line.predict_proba(terms)
        return probabilities


def venn_abers(
    calibration_scores: NDArray[np.float64],
    calibration_labels: NDArray[np.float64],
    scores: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Inductive Venn-Abers probability of each score (Vovk and Petej, 2012).

    Isotonic regression is fitted on the calibration points plus the score labelled 0, then
    labelled 1; the two values at the score, ``p0`` and ``p1``, merge to
    ``p1 / (1 - p0 + p1)``.
    """
    points, inverse = np.unique(calibration_scores, return_inverse=True)
    weights = np.bincount(inverse).astype(np.float64)
    sums = np.bincount(inverse, weights=calibration_labels)
    wanted, back = np.unique(scores, return_inverse=True)
    merged = np.empty(len(wanted))
    for index, score in enumerate(wanted):
        at = int(np.searchsorted(points, score))
        tied = at < len(points) and points[at] == score
        fits = []
        for label in (0.0, 1.0):
            if tied:
                total, count = sums.copy(), weights.copy()
                total[at] += label
                count[at] += 1
            else:
                total, count = np.insert(sums, at, label), np.insert(weights, at, 1.0)
            fits.append(isotonic_regression(total / count, sample_weight=count)[at])
        merged[index] = fits[1] / (1 - fits[0] + fits[1])
    result: NDArray[np.float64] = merged[back]
    return result


class VennAbersCalibrated:
    """A fitted estimator whose scores are turned into Venn-Abers probabilities."""

    def __init__(self, estimator: Any, x_cal: pd.DataFrame, y_cal: pd.Series[int]) -> None:
        """Keep the calibration scores and labels."""
        self.estimator = estimator
        self.scores = raw_scores(estimator, x_cal)
        self.labels = np.asarray(y_cal, dtype=np.float64)

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """``(n, 2)`` calibrated probabilities."""
        probability = venn_abers(self.scores, self.labels, raw_scores(self.estimator, features))
        clipped = np.clip(probability, SCORE_FLOOR, 1 - SCORE_FLOOR)
        return two_class(np.log(clipped / (1 - clipped)))
