"""Tests for src/spreads/spread_models.py: the margin distribution, scores, wrappers, search, walk-forward.

Synthetic margins drawn from a known ordered logit and small registries only — no warehouse file.
"""

from __future__ import annotations

import tempfile
import unittest
import unittest.mock
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import check_grad
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.modeling.model_store import ModelLoadError
from src.modeling.run_models import ENSEMBLE_NAME, ModelSpec
from src.spreads import spread_models as sm

TRUE_DISTRIBUTION = sm.MarginDistribution(
    slope=0.45,
    cutpoints=(
        -4.6, -4.1, -3.6, -3.1, -2.6, -2.1, -1.6, -1.1, -0.55, -0.1,
        0.75, 1.2, 1.65, 2.1, 2.55, 3.0, 3.5, 4.0, 4.6,
    ),
)  # fmt: skip
"""A plausible margin distribution: a wide gap at +1 (walk-off wins end there), none at 0."""


def draw_margins(
    rng: np.random.Generator,
    means: NDArray[np.float64],
    distribution: sm.MarginDistribution = TRUE_DISTRIBUTION,
) -> NDArray[np.int64]:
    """Margins drawn from ``distribution`` at each mean."""
    chances = distribution.probabilities(means)
    draws = rng.random(len(means))[:, None]
    category = (chances.cumsum(axis=1) < draws).sum(axis=1)
    margins: NDArray[np.int64] = np.asarray(sm.SUPPORT, dtype=np.int64)[
        np.minimum(category, len(sm.SUPPORT) - 1)
    ]
    return margins


def synthetic_season_frame(
    seasons: tuple[int, ...] = (2016, 2017, 2018, 2019), games: int = 700, seed: int = 1
) -> tuple[pd.DataFrame, pd.Series[int], pd.Series[int]]:
    """Features with a real (linear) signal, margins and seasons, in time order."""
    rng = np.random.default_rng(seed)
    season = np.repeat(seasons, games)
    features = pd.DataFrame(
        {
            "strength": rng.normal(size=len(season)),
            "pitching": rng.normal(size=len(season)),
            "noise": rng.normal(size=len(season)),
        }
    )
    signal = 0.1 + 2.0 * features["strength"] + 1.0 * features["pitching"]
    margins: pd.Series[int] = pd.Series(draw_margins(rng, signal.to_numpy()))
    return features, margins, pd.Series(season)


class TestDistribution(unittest.TestCase):
    def test_categories_skip_zero_and_lump_the_ends(self) -> None:
        index = sm._category([-15, -10, -1, 1, 2, 10, 22])
        self.assertEqual(index.tolist(), [0, 0, 9, 10, 11, 19, 19])
        self.assertEqual(sm.SUPPORT[9], -1)
        self.assertEqual(sm.SUPPORT[10], 1)
        with self.assertRaisesRegex(ValueError, "level"):
            sm._category([1, 0])
        with self.assertRaisesRegex(ValueError, "whole"):
            sm._category([1.5])

    def test_chances_add_up_and_follow_the_cut_points(self) -> None:
        means = np.array([-2.0, 0.0, 0.3, 3.0])
        chances = TRUE_DISTRIBUTION.probabilities(means)
        np.testing.assert_allclose(chances.sum(axis=1), 1.0)
        self.assertTrue((chances >= 0).all())
        # P(margin <= -1) at mean 0 is sigmoid(cut 9) = sigmoid(-0.1)
        self.assertAlmostEqual(chances[1, :10].sum(), 1 / (1 + np.exp(0.1)))
        # +1 (between cuts 9 and 10) is wider than -1 (between cuts 8 and 9), as in real games
        self.assertGreater(chances[1, 10], chances[1, 9])
        # a larger mean moves the chances toward home wins
        wins = TRUE_DISTRIBUTION.home_win(means)
        self.assertTrue(np.all(np.diff(wins) > 0))

    def test_at_least_matches_summed_chances(self) -> None:
        means = np.full(9, 0.4)
        thresholds = np.array([-12, -10, -3, -1, 0, 1, 2, 10, 11])
        chances = TRUE_DISTRIBUTION.probabilities(means)[0]
        expected = [
            sum(c for margin, c in zip(sm.SUPPORT, chances, strict=True) if margin >= k)
            for k in thresholds
        ]
        np.testing.assert_allclose(TRUE_DISTRIBUTION.at_least(means, thresholds), expected)
        # 0 and 1 give the same chance: a margin is never 0
        at_zero, at_one = TRUE_DISTRIBUTION.at_least(means[:2], np.array([0, 1]))
        self.assertAlmostEqual(at_zero, at_one)

    def test_line_chances_half_whole_and_pickem(self) -> None:
        means = np.full(5, 0.3)
        lines = np.array([-1.5, 1.5, -1.0, 0.0, -2.5])
        chances = sm.line_probabilities(TRUE_DISTRIBUTION, means, lines)
        np.testing.assert_allclose(chances.home + chances.away + chances.push, 1.0)
        at_least = TRUE_DISTRIBUTION.at_least
        self.assertAlmostEqual(chances.home[0], at_least(means[:1], 2)[0])  # -1.5: win by 2+
        self.assertAlmostEqual(chances.home[1], at_least(means[:1], -1)[0])  # +1.5: lose by <= 1
        self.assertAlmostEqual(chances.home[4], at_least(means[:1], 3)[0])  # -2.5: win by 3+
        # a whole line -1 pushes on a one-run home win; a pick'em never pushes
        win_by_one = at_least(means[:1], 1)[0] - at_least(means[:1], 2)[0]
        self.assertAlmostEqual(chances.push[2], win_by_one)
        self.assertEqual(chances.push[0], 0.0)
        self.assertAlmostEqual(chances.push[3], 0.0)
        np.testing.assert_allclose(
            chances.home_without_push()[2], chances.home[2] / (1 - win_by_one)
        )

    def test_the_gradient_is_exact(self) -> None:
        rng = np.random.default_rng(3)
        means = rng.normal(size=800)
        category = sm._category(draw_margins(rng, means))
        start = np.concatenate([[0.3, -4.0], np.log(np.full(len(sm.SUPPORT) - 2, 0.45))])
        error = check_grad(
            lambda p: sm._negative_log_likelihood(p, category, means)[0],
            lambda p: sm._negative_log_likelihood(p, category, means)[1],
            start,
        )
        self.assertLess(error, 1e-5)

    def test_the_fit_recovers_the_distribution(self) -> None:
        rng = np.random.default_rng(4)
        means = rng.normal(0.1, 1.2, size=30000)
        fitted = sm.fit_margin_distribution(draw_margins(rng, means), means)
        self.assertAlmostEqual(fitted.slope, TRUE_DISTRIBUTION.slope, delta=0.03)
        np.testing.assert_allclose(fitted.cutpoints, TRUE_DISTRIBUTION.cutpoints, atol=0.12)
        self.assertTrue(np.all(np.diff(fitted.cutpoints) > 0))

    def test_the_fit_refuses_bad_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "no games"):
            sm.fit_margin_distribution([], [])
        with self.assertRaisesRegex(ValueError, "finite"):
            sm.fit_margin_distribution([1, -1], [0.0, np.nan])

    def test_log_pmf_is_the_chance_of_the_actual_margin(self) -> None:
        means = np.array([0.0, 1.0])
        chances = TRUE_DISTRIBUTION.probabilities(means)
        logs = TRUE_DISTRIBUTION.log_pmf([2, -14], means)
        self.assertAlmostEqual(logs[0], np.log(chances[0, 11]))
        self.assertAlmostEqual(logs[1], np.log(chances[1, 0]))  # beyond -10: the end category


class TestMetricsAndWrappers(unittest.TestCase):
    def test_metrics_follow_their_formulas(self) -> None:
        margins, means = np.array([3, -2, 1]), np.array([1.0, -1.0, 0.5])
        logs, wins = np.log([0.1, 0.2, 0.15]), np.array([0.6, 0.3, 0.55])
        metrics = sm.spread_metrics(margins, means, logs, wins)
        self.assertAlmostEqual(metrics.mse, (4 + 1 + 0.25) / 3)
        self.assertAlmostEqual(metrics.bias, (-2 + 1 - 0.5) / 3)
        self.assertAlmostEqual(metrics.log_score, -np.mean(logs))
        self.assertAlmostEqual(metrics.win_brier, (0.16 + 0.09 + 0.2025) / 3)
        with self.assertRaisesRegex(ValueError, "no games"):
            sm.spread_metrics([], [], [], [])

    def test_wrappers_allow_negative_margins(self) -> None:
        class Constant:
            def predict(self, features: pd.DataFrame) -> NDArray[np.float64]:
                return np.full(len(features), -3.0)

        rows = pd.DataFrame({"x": [0.0, 1.0]})
        self.assertEqual(
            sm.RecalibratedMargin(Constant(), 0.5, 2.0).predict(rows).tolist(), [-5.5, -5.5]
        )
        blend = sm.MarginBlend(
            [Constant(), sm.RecalibratedMargin(Constant(), 1.0)], np.array([0.5, 0.5])
        )
        self.assertEqual(blend.predict(rows).tolist(), [-2.5, -2.5])
        self.assertEqual(sm.ShrunkMargin(Constant(), 0.5, 1.0).predict(rows).tolist(), [-1.0, -1.0])
        model = sm.SpreadModel(Constant(), TRUE_DISTRIBUTION)
        np.testing.assert_allclose(
            model.home_win_probability(rows), TRUE_DISTRIBUTION.home_win(np.full(2, -3.0))
        )  # fmt: skip

    def test_recalibration_fits_a_straight_line(self) -> None:
        class Raw:
            def predict(self, features: pd.DataFrame) -> NDArray[np.float64]:
                return features["x"].to_numpy(dtype=np.float64)

        rows = pd.DataFrame({"x": [-2.0, 0.0, 2.0, 4.0]})
        corrected = sm.recalibrate(Raw(), rows, pd.Series([0, 1, 2, 3]))
        self.assertAlmostEqual(corrected.slope, 0.5)
        self.assertAlmostEqual(corrected.intercept, 1.0)


def small_registry() -> dict[str, ModelSpec]:
    """Two quick families, so the search, the blend and the shrinkage all run."""
    full = sm.build_spread_registry()
    return {
        "Ridge": ModelSpec(
            estimator=full["Ridge"].estimator,
            parameter_space={"ridge__alpha": [1.0, 100.0]},
            search_iterations=None,
        ),
        "XGBoost": ModelSpec(
            estimator=full["XGBoost"].estimator,
            parameter_space={"n_estimators": [50], "max_depth": [1], "min_child_weight": [50]},
            search_iterations=None,
        ),
        "LightGBM": ModelSpec(
            estimator=full["LightGBM"].estimator,
            parameter_space={"n_estimators": [50], "num_leaves": [2]},
            search_iterations=None,
        ),
    }


class TestSearch(unittest.TestCase):
    result: ClassVar[sm.SpreadSearchResult]
    x_test: ClassVar[pd.DataFrame]
    y_test: ClassVar[pd.Series[int]]

    @classmethod
    def setUpClass(cls) -> None:
        features, margins, _ = synthetic_season_frame()
        cut = int(len(features) * 0.6)
        cls.x_test, cls.y_test = features.iloc[cut:], margins.iloc[cut:]
        cls.result = sm.run_spread_models(
            features.iloc[:cut], cls.x_test, margins.iloc[:cut], cls.y_test,
            registry=small_registry(), show_progress=False,
        )  # fmt: skip

    def test_every_model_is_deployed_and_scored(self) -> None:
        names = {"Ridge", "XGBoost", "LightGBM", ENSEMBLE_NAME}
        self.assertEqual(set(self.result.deployed_models), names)
        self.assertEqual(set(self.result.test_metrics), names)
        self.assertEqual(
            self.result.best_model_name,
            min(self.result.shrinkage, key=lambda name: self.result.shrinkage[name].selection_mse),
        )

    def test_the_linear_signal_is_found(self) -> None:
        best = self.result.test_metrics["Ridge"]
        baseline = sm.squared_error(
            self.y_test, np.full(len(self.y_test), self.result.training_mean)
        )
        self.assertLess(best.mse, baseline - 2.0)
        slope = self.result.shrinkage["Ridge"].distribution.slope
        self.assertAlmostEqual(slope, TRUE_DISTRIBUTION.slope, delta=0.1)

    def test_saved_searches_need_the_same_data_and_registry(self) -> None:
        features, margins, _ = synthetic_season_frame(games=50)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            path = sm.save_spread_search(self.result, features, margins, directory)
            self.assertTrue(path.name.startswith(sm.SPREAD_SEARCH_PREFIX))
            loaded = sm.load_spread_search(features, margins, directory)
            self.assertEqual(loaded.best_model_name, self.result.best_model_name)
            with self.assertRaisesRegex(ModelLoadError, "no saved spread search"):
                sm.load_spread_search(features, margins + 1, directory)
            with (
                unittest.mock.patch.object(sm, "registry_fingerprint", return_value="other"),
                self.assertRaisesRegex(ModelLoadError, "other model families"),
            ):
                sm.load_spread_search(features, margins, directory)


def quick_builder(
    x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
) -> sm.SpreadModel:
    """The preset's structure with one quick ridge member."""
    ridge = {"Ridge": Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])}
    return sm.build_spread_ensemble(x_fit, y_fit, x_cal, y_cal, ridge)


class TestWalkForward(unittest.TestCase):
    def test_each_season_is_predicted_from_earlier_seasons_only(self) -> None:
        features, margins, seasons = synthetic_season_frame(games=300)
        seen: list[int] = []

        def recording_builder(
            x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
        ) -> sm.SpreadModel:
            seen.append(len(x_fit) + len(x_cal))
            return quick_builder(x_fit, y_fit, x_cal, y_cal)

        walk = sm.walk_forward_spreads(features, margins, seasons, builder=recording_builder)
        self.assertEqual(seen, [300, 600, 900])  # each fold trains on the earlier seasons
        self.assertEqual(sorted(walk.distributions), [2017, 2018, 2019])
        self.assertTrue(walk.games.index.equals(features.index[300:]))
        table = sm.spread_season_table(walk.games, margins, seasons)
        self.assertEqual(table.index.tolist(), [2017, 2018, 2019])
        self.assertTrue((table["mse"] < table["baseline_mse"]).all())
        self.assertTrue((table["win_brier"] < table["baseline_win_brier"]).all())
        first = walk.games[walk.games["season"] == 2017]
        expected = walk.distributions[2017].home_win(first["mean"].to_numpy())
        np.testing.assert_allclose(first["p_home_win"], expected)

    def test_a_later_season_never_changes_an_earlier_prediction(self) -> None:
        features, margins, seasons = synthetic_season_frame(games=300)
        full = sm.walk_forward_spreads(features, margins, seasons, builder=quick_builder)
        changed = margins.copy()
        changed[seasons == 2019] = 9  # rewrite the last season's results
        again = sm.walk_forward_spreads(features, changed, seasons, builder=quick_builder)
        earlier = full.games["season"] < 2019
        np.testing.assert_array_equal(
            full.games.loc[earlier, "mean"], again.games.loc[earlier, "mean"]
        )

    def test_no_season_to_score_is_an_error(self) -> None:
        features, margins, seasons = synthetic_season_frame(seasons=(2016,), games=100)
        with self.assertRaisesRegex(ValueError, "earlier season"):
            sm.walk_forward_spreads(features, margins, seasons, builder=quick_builder)

    def test_the_presets_are_fixed_and_named(self) -> None:
        self.assertEqual(
            list(sm.default_spread_estimators()), ["Ridge", "XGBoost", "LightGBM", "CatBoost"]
        )
        self.assertEqual(list(sm.compact_spread_estimators()), ["Ridge"])
        self.assertEqual(
            [family for family in sm.build_spread_registry()],
            ["Ridge", "Elastic Net", "XGBoost", "LightGBM", "CatBoost", "Random Forest", "HistGradientBoosting", "MLP"],
        )  # fmt: skip


if __name__ == "__main__":
    unittest.main()


class TestMarginCalibration(unittest.TestCase):
    def test_a_perfect_model_scores_near_zero_and_a_shift_is_found(self) -> None:
        from src.spreads import spread_reporting as sr

        rng = np.random.default_rng(6)
        predicted = rng.normal(0.0, 1.0, size=40000)
        actual = predicted + rng.normal(0.0, 4.4, size=len(predicted))
        perfect = sr.margin_calibration(predicted, actual)
        self.assertAlmostEqual(perfect.bias, 0.0, delta=0.06)
        self.assertAlmostEqual(perfect.slope, 1.0, delta=0.06)
        self.assertLess(perfect.decile_chi2, 30.0)
        shifted = sr.margin_calibration(predicted + 0.5, actual)
        self.assertAlmostEqual(shifted.bias - perfect.bias, 0.5)
        self.assertGreater(shifted.decile_chi2, 50.0)

    def test_bins_hold_their_means_and_standard_errors(self) -> None:
        from src.spreads import spread_reporting as sr

        predicted = np.repeat([1.0, 2.0], 4)
        actual = np.array([0.0, 2.0, 0.0, 2.0, 1.0, 3.0, 1.0, 3.0])
        table = sr.margin_bins(predicted, actual, bins=2)
        self.assertEqual(table["n"].tolist(), [4, 4])
        np.testing.assert_allclose(table["actual"], [1.0, 2.0])
        np.testing.assert_allclose(table["se"], np.std([0, 2, 0, 2], ddof=1) / 2)
        np.testing.assert_allclose(table["z"], [0.0, 0.0])
