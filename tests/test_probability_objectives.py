"""Tests for src/modeling/probability_objectives.py: Brier gradients, the Brier logistic and LightGBM fits."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit
from sklearn.base import clone

from src.modeling import probability_objectives as po


def _brier(labels: NDArray[np.float64], scores: NDArray[np.float64]) -> NDArray[np.float64]:
    residual = np.asarray(expit(scores) - labels, dtype=float)
    squared: NDArray[np.float64] = residual * residual
    return squared


def _games(rows: int = 2000, seed: int = 0) -> tuple[pd.DataFrame, pd.Series[int]]:
    rng = np.random.default_rng(seed)
    features = pd.DataFrame({"signal": rng.normal(size=rows), "noise": rng.normal(size=rows)})
    labels = pd.Series((rng.uniform(size=rows) < expit(0.1 + 0.6 * features["signal"])).astype(int))
    return features, labels


class TestBrierDerivatives(unittest.TestCase):
    def test_match_finite_differences(self) -> None:
        labels = np.array([1.0, 0.0, 1.0, 0.0])
        scores = np.array([0.3, -0.2, 0.05, 0.4])  # near 0.5, where the Hessian is not floored
        gradient, hessian = po.brier_gradient_and_hessian(labels, scores)
        step = 1e-5
        numeric_gradient = (_brier(labels, scores + step) - _brier(labels, scores - step)) / (
            2 * step
        )
        numeric_hessian = (
            _brier(labels, scores + step)
            - 2 * _brier(labels, scores)
            + _brier(labels, scores - step)
        ) / step**2
        np.testing.assert_allclose(gradient, numeric_gradient, rtol=1e-6)
        np.testing.assert_allclose(hessian, numeric_hessian, rtol=1e-3)

    def test_hessian_is_floored_for_confident_misses(self) -> None:
        _, hessian = po.brier_gradient_and_hessian(np.array([0.0]), np.array([4.0]))
        self.assertEqual(float(hessian[0]), po.MIN_HESSIAN)

    def test_lightgbm_objective_needs_labels(self) -> None:
        with self.assertRaises(ValueError):
            po.lightgbm_brier_objective(None, np.zeros(3))


class TestBrierLogisticRegression(unittest.TestCase):
    def setUp(self) -> None:
        self.features, self.labels = _games()

    def test_learns_the_signal_and_beats_the_base_rate(self) -> None:
        model = po.BrierLogisticRegression(l2_strength=1.0).fit(self.features, self.labels)
        probabilities = model.predict_proba(self.features)
        self.assertEqual(probabilities.shape, (len(self.labels), 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertGreater(model.coef_[0], 0.3)
        self.assertLess(abs(model.coef_[1]), 0.1)
        base_rate = self.labels.mean()
        brier = np.mean((probabilities[:, 1] - self.labels) ** 2)
        self.assertLess(brier, np.mean((base_rate - self.labels) ** 2))

    def test_zero_weight_rows_are_ignored(self) -> None:
        half = len(self.labels) // 2
        weights = np.r_[np.ones(half), np.zeros(len(self.labels) - half)]
        weighted = po.BrierLogisticRegression().fit(
            self.features, self.labels, sample_weight=weights
        )
        subset = po.BrierLogisticRegression().fit(self.features[:half], self.labels[:half])
        # the penalty is per row of the full frame, so compare direction, not exact size
        self.assertAlmostEqual(weighted.coef_[0] / subset.coef_[0], 1.0, delta=0.05)

    def test_a_larger_penalty_shrinks_the_coefficients(self) -> None:
        light = po.BrierLogisticRegression(l2_strength=1.0).fit(self.features, self.labels)
        heavy = po.BrierLogisticRegression(l2_strength=5000.0).fit(self.features, self.labels)
        self.assertLess(abs(heavy.coef_[0]), abs(light.coef_[0]))


class TestBrierLightGBMClassifier(unittest.TestCase):
    def test_probabilities_are_valid_and_clone_reproduces_it(self) -> None:
        features, labels = _games(rows=800)
        parameters = {
            "n_estimators": 50,
            "num_leaves": 3,
            "learning_rate": 0.05,
            "verbose": -1,
            "random_state": 1,
        }
        model = po.BrierLightGBMClassifier(**parameters).fit(features, labels)
        probabilities = model.predict_proba(features)[:, 1]
        self.assertTrue(((probabilities > 0) & (probabilities < 1)).all())
        twin = clone(model).fit(features, labels)
        np.testing.assert_array_equal(twin.predict_proba(features), model.predict_proba(features))

    def test_refuses_another_objective(self) -> None:
        with self.assertRaises(ValueError):
            po.BrierLightGBMClassifier(objective="binary")


if __name__ == "__main__":
    unittest.main()
