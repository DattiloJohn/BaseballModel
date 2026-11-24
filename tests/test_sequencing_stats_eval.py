"""Tests for src/sequencing/stats.py and evaluation.py against hand-computed values."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.sequencing import evaluation as ev
from src.sequencing import stats as st


class TestStats(unittest.TestCase):
    def test_wilson_interval_known_value(self) -> None:
        low, high = st.wilson_interval(np.array([50.0]), np.array([100.0]))
        self.assertAlmostEqual(float(low[0]), 0.4038, places=3)
        self.assertAlmostEqual(float(high[0]), 0.5962, places=3)

    def test_wilson_is_nan_without_trials(self) -> None:
        low, _ = st.wilson_interval(np.array([0.0]), np.array([0.0]))
        self.assertTrue(np.isnan(low[0]))

    def test_benjamini_hochberg_known_values(self) -> None:
        q = st.benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.005]))
        np.testing.assert_allclose(q, [0.02, 0.04, 0.04, 0.02])

    def test_benjamini_hochberg_never_exceeds_one_and_keeps_order(self) -> None:
        p = np.array([0.9, 0.5, 0.2])
        q = st.benjamini_hochberg(p)
        self.assertTrue((q <= 1.0).all())
        self.assertEqual(list(np.argsort(q, kind="stable")), list(np.argsort(p)))

    def test_beta_prior_recovers_a_known_spread(self) -> None:
        rng = np.random.default_rng(0)
        true = rng.beta(30, 70, size=4000)  # mean 0.3, strength 100
        trials = np.full(4000, 200.0)
        successes = rng.binomial(200, true).astype(float)
        mean, strength = st.fit_beta_prior(successes, trials)
        self.assertAlmostEqual(mean, 0.3, delta=0.01)
        self.assertAlmostEqual(strength, 100.0, delta=25.0)

    def test_shrinkage_pulls_small_groups_harder(self) -> None:
        out = st.shrunk_rate(np.array([5.0, 500.0]), np.array([10.0, 1000.0]), 0.3, 50.0)
        self.assertAlmostEqual(float(out[0]), (5 + 15) / 60)
        self.assertLess(abs(out[1] - 0.5), abs(out[0] - 0.5))

    def test_shrink_toward_zero_keeps_precise_effects(self) -> None:
        effects = np.array([0.30, 0.30, -0.30, 0.20, 0.0])
        se = np.array([0.001, 0.2, 0.01, 0.01, 0.05])
        self.assertEqual(
            float(st.shrink_toward_zero(np.array([0.1, 0.1]), np.array([1.0, 1.0])).sum()), 0.0
        )
        out = st.shrink_toward_zero(effects, se)
        self.assertGreater(out[0] / effects[0], out[1] / effects[1])
        self.assertTrue((np.abs(out) <= np.abs(effects) + 1e-12).all())

    def test_proportion_pvalue(self) -> None:
        p = st.proportion_pvalue(np.array([60.0]), np.array([100.0]), np.array([0.5]))
        self.assertAlmostEqual(float(p[0]), 0.0455, places=3)


class TestEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        self.y = np.array([0, 1, 2])
        self.p = np.zeros((3, 9))
        self.p[0, :3] = [0.7, 0.2, 0.1]
        self.p[1, :3] = [0.2, 0.5, 0.3]
        self.p[2, :3] = [0.1, 0.5, 0.4]

    def test_log_loss(self) -> None:
        expected = -(np.log(0.7) + np.log(0.5) + np.log(0.4)) / 3
        self.assertAlmostEqual(ev.score_probabilities(self.y, self.p).log_loss, expected)

    def test_brier_is_the_sum_over_classes(self) -> None:
        row0 = (0.7 - 1) ** 2 + 0.2**2 + 0.1**2
        row1 = 0.2**2 + (0.5 - 1) ** 2 + 0.3**2
        row2 = 0.1**2 + 0.5**2 + (0.4 - 1) ** 2
        self.assertAlmostEqual(
            ev.score_probabilities(self.y, self.p).brier, (row0 + row1 + row2) / 3
        )

    def test_perfect_probabilities_score_zero(self) -> None:
        perfect = np.eye(9)[self.y]
        scores = ev.score_probabilities(self.y, perfect)
        self.assertAlmostEqual(scores.brier, 0.0)
        self.assertEqual(scores.accuracy, 1.0)

    def test_top_k(self) -> None:
        self.assertAlmostEqual(ev.top_k_accuracy(self.y, self.p, 1), 2 / 3)
        self.assertAlmostEqual(ev.top_k_accuracy(self.y, self.p, 2), 1.0)

    def test_confusion_counts(self) -> None:
        table = ev.confusion_matrix(self.y, self.p)
        self.assertEqual(int(table.to_numpy().sum()), 3)
        self.assertEqual(int(table.to_numpy()[2, 1]), 1)  # true FC, predicted SI

    def test_calibration_of_a_calibrated_forecast(self) -> None:
        rng = np.random.default_rng(1)
        proba = rng.dirichlet(np.ones(9), size=20000)
        y = np.array([rng.choice(9, p=row) for row in proba[:5000]])
        self.assertLess(ev.expected_calibration_error(y, proba[:5000]), 0.02)

    def test_scores_by_group(self) -> None:
        table = ev.scores_by_group(self.y, self.p, pd.Series(["a", "a", "b"]))
        self.assertEqual(list(table["group"]), ["a", "b"])
        self.assertEqual(list(table["rows"]), [2, 1])

    def test_compare_losses_sign_and_interval(self) -> None:
        rng = np.random.default_rng(2)
        proba = rng.dirichlet(np.ones(9), size=3000)
        y = proba.argmax(axis=1)  # labels agree with the better forecast
        worse = np.full_like(proba, 1 / 9)
        start = pd.Series(pd.date_range("2024-04-01", periods=3000, freq="h"))
        result = ev.compare_losses(y, worse, proba, start)
        self.assertLess(result[0].mean_difference, 0)
        self.assertTrue(result[0].significant)


if __name__ == "__main__":
    unittest.main()
