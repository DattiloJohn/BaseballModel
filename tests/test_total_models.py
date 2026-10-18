"""Tests for src/totals/total_models.py: the run distribution, scores, wrappers, search and walk-forward.

Synthetic negative-binomial totals and small registries only — no warehouse file.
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
from scipy import stats

from src.modeling.model_store import ModelLoadError
from src.modeling.run_models import (
    ENSEMBLE_NAME,
    ModelSpec,
    optimize_ensemble_weights,
    split_for_selection,
)
from src.totals import total_models as tm


def negative_binomial(
    rng: np.random.Generator, means: NDArray[np.float64], size: float
) -> NDArray[np.int64]:
    """Draws with the given means and size (variance ``mean + mean**2 / size``)."""
    return np.asarray(rng.negative_binomial(size, size / (size + means)), dtype=np.int64)


def synthetic_season_frame(
    seasons: tuple[int, ...] = (2016, 2017, 2018, 2019), games: int = 600, seed: int = 1
) -> tuple[pd.DataFrame, pd.Series[int], pd.Series[int]]:
    """Features with a real (log-linear) signal, totals and seasons, in time order."""
    rng = np.random.default_rng(seed)
    season = np.repeat(seasons, games)
    features = pd.DataFrame(
        {
            "park": rng.normal(size=len(season)),
            "offense": rng.normal(size=len(season)),
            "noise": rng.normal(size=len(season)),
        }
    )
    means = np.exp(np.log(9.0) + 0.12 * features["park"] + 0.08 * features["offense"])
    totals: pd.Series[int] = pd.Series(negative_binomial(rng, means.to_numpy(), 7.5))
    return features, totals, pd.Series(season)


class TestDistribution(unittest.TestCase):
    def test_line_chances_add_up_and_follow_the_line_type(self) -> None:
        means = np.array([7.0, 9.0, 11.0, 9.0])
        lines = np.array([8.5, 8.5, 8.0, 9.0])
        chances = tm.line_probabilities(means, 7.5, lines)
        np.testing.assert_allclose(chances.over + chances.under + chances.push, 1.0)
        self.assertEqual(chances.push[0], 0.0)  # a half-run line cannot push
        self.assertGreater(chances.push[2], 0.0)
        success = 7.5 / (7.5 + 9.0)
        self.assertAlmostEqual(chances.over[1], stats.nbinom.sf(8, 7.5, success))  # P(T >= 9)
        self.assertAlmostEqual(chances.under[3], stats.nbinom.cdf(8, 7.5, success))  # P(T <= 8)
        self.assertAlmostEqual(chances.push[3], stats.nbinom.pmf(9, 7.5, success))
        self.assertGreater(chances.over[2], chances.over[0])  # a higher mean goes over more

    def test_the_over_chance_without_pushes_is_conditional(self) -> None:
        chances = tm.LineProbabilities(
            over=np.array([0.4, 0.0]), under=np.array([0.5, 0.0]), push=np.array([0.1, 1.0])
        )
        result = chances.over_without_push()
        self.assertAlmostEqual(result[0], 0.4 / 0.9)
        self.assertTrue(np.isnan(result[1]))

    def test_per_game_sizes_are_accepted(self) -> None:
        sizes = np.array([5.0, 20.0])
        chances = tm.line_probabilities(np.array([9.0, 9.0]), sizes, np.array([8.5, 8.5]))
        # a wider distribution (smaller size) puts more weight in the right tail
        self.assertNotAlmostEqual(chances.over[0], chances.over[1])

    def test_the_size_is_recovered_from_simulated_totals(self) -> None:
        rng = np.random.default_rng(0)
        means = rng.uniform(6.0, 12.0, size=40_000)
        totals = negative_binomial(rng, means, 7.0)
        self.assertAlmostEqual(tm.fit_dispersion(totals, means), 7.0, delta=0.35)
        poisson = rng.poisson(means)
        self.assertGreater(tm.fit_dispersion(poisson, means), 100.0)  # practically a Poisson

    def test_the_log_pmf_is_scipys(self) -> None:
        value = tm.negative_binomial_log_pmf(np.array([3, 12]), np.array([9.0, 9.0]), 7.5)
        expected = stats.nbinom.logpmf([3, 12], 7.5, 7.5 / 16.5)
        np.testing.assert_allclose(value, expected)

    def test_means_are_floored(self) -> None:
        chances = tm.line_probabilities(np.array([-3.0]), 7.5, np.array([8.5]))
        self.assertTrue(np.isfinite(chances.over).all())


class TestMetrics(unittest.TestCase):
    def test_scores_match_their_formulas(self) -> None:
        totals = np.array([4.0, 10.0, 0.0])
        means = np.array([5.0, 8.0, 2.0])
        metrics = tm.total_metrics(totals, means, 7.5)
        self.assertEqual(metrics.games, 3)
        self.assertAlmostEqual(metrics.mse, (1 + 4 + 4) / 3)
        self.assertAlmostEqual(metrics.rmse, np.sqrt(3.0))
        self.assertAlmostEqual(metrics.mae, (1 + 2 + 2) / 3)
        self.assertAlmostEqual(metrics.bias, (1 - 2 + 2) / 3)
        deviance = 2 * np.array(
            [4 * np.log(4 / 5) - (4 - 5), 10 * np.log(10 / 8) - (10 - 8), 0 - (0 - 2)]
        )
        self.assertAlmostEqual(metrics.poisson_deviance, deviance.mean())
        log_pmf = stats.nbinom.logpmf(totals, 7.5, 7.5 / (7.5 + means))
        self.assertAlmostEqual(metrics.log_score, -log_pmf.mean())

    def test_squared_error(self) -> None:
        self.assertAlmostEqual(tm.squared_error([1, 2, 3], [1, 4, 0]), (0 + 4 + 9) / 3)


class Constant:
    """A fitted 'regressor' predicting fixed values."""

    def __init__(self, values: NDArray[np.float64]) -> None:
        self.values = values

    def predict(self, features: pd.DataFrame) -> NDArray[np.float64]:
        return self.values[: len(features)]


class TestWrappers(unittest.TestCase):
    def setUp(self) -> None:
        self.features = pd.DataFrame({"a": [0.0, 0.0, 0.0]})
        self.raw = Constant(np.array([8.0, 9.0, 10.0]))

    def test_recalibration_is_a_least_squares_line(self) -> None:
        totals = pd.Series([7, 9, 11])  # 2 * raw - 9
        model = tm.recalibrate(self.raw, self.features, totals)
        self.assertAlmostEqual(model.slope, 2.0)
        self.assertAlmostEqual(model.intercept, -9.0)
        np.testing.assert_allclose(model.predict(self.features), [7.0, 9.0, 11.0])
        self.assertIs(model.estimator, self.raw)
        self.assertIs(model.fit(self.features), model)

    def test_a_constant_model_keeps_the_identity(self) -> None:
        flat = Constant(np.array([9.0, 9.0, 9.0]))
        model = tm.recalibrate(flat, self.features, pd.Series([1, 2, 3]))
        self.assertEqual((model.intercept, model.slope), (0.0, 1.0))

    def test_ensemble_shrinkage_and_floor(self) -> None:
        other = Constant(np.array([10.0, 11.0, 12.0]))
        blend = tm.MeanEnsemble([self.raw, other], np.array([0.25, 0.75]))
        np.testing.assert_allclose(blend.predict(self.features), [9.5, 10.5, 11.5])
        shrunk = tm.ShrunkMean(self.raw, 0.5, 9.0)
        np.testing.assert_allclose(shrunk.predict(self.features), [8.5, 9.0, 9.5])
        low = tm.RecalibratedMean(self.raw, intercept=-20.0)
        np.testing.assert_allclose(low.predict(self.features), tm.MINIMUM_MEAN)

    def test_total_runs_model_gives_means_and_line_chances(self) -> None:
        model = tm.TotalRunsModel(self.raw, 7.5)
        np.testing.assert_allclose(model.predict(self.features), [8.0, 9.0, 10.0])
        chances = model.line_probabilities(self.features, np.full(3, 8.5))
        expected = tm.line_probabilities(np.array([8.0, 9.0, 10.0]), 7.5, np.full(3, 8.5))
        np.testing.assert_allclose(chances.over, expected.over)


def small_registry() -> dict[str, ModelSpec]:
    """Ridge, the GLM and two boosters with three draws each: enough to exercise every step."""
    registry = tm.build_total_registry()
    small = {name: registry[name] for name in ("Ridge", "Poisson GLM")}
    for name in ("XGBoost", "LightGBM"):
        spec = registry[name]
        small[name] = ModelSpec(
            estimator=spec.estimator, parameter_space=spec.parameter_space, search_iterations=3
        )
    return small


class TestSearch(unittest.TestCase):
    result: ClassVar[tm.TotalSearchResult]
    x_train: ClassVar[pd.DataFrame]
    x_test: ClassVar[pd.DataFrame]
    y_train: ClassVar[pd.Series[int]]
    y_test: ClassVar[pd.Series[int]]

    @classmethod
    def setUpClass(cls) -> None:
        features, totals, _seasons = synthetic_season_frame()
        cut = int(len(features) * 0.6)
        cls.x_train, cls.x_test = features.iloc[:cut], features.iloc[cut:]
        cls.y_train, cls.y_test = totals.iloc[:cut], totals.iloc[cut:]
        cls.result = tm.run_total_models(
            cls.x_train, cls.x_test, cls.y_train, cls.y_test, small_registry(), show_progress=False
        )

    def test_the_winner_has_the_lowest_selection_error(self) -> None:
        best = self.result.best_model_name
        lowest = min(fit.selection_mse for fit in self.result.shrinkage.values())
        self.assertEqual(self.result.shrinkage[best].selection_mse, lowest)
        self.assertIs(self.result.best_estimator, self.result.deployed_models[best])

    def test_every_model_and_the_ensemble_are_scored_on_the_holdout(self) -> None:
        self.assertEqual(
            set(self.result.test_metrics),
            {"Ridge", "Poisson GLM", "XGBoost", "LightGBM", ENSEMBLE_NAME},
        )
        for name, model in self.result.deployed_models.items():
            recomputed = tm.total_metrics(self.y_test, model.predict(self.x_test), model.size)
            self.assertAlmostEqual(self.result.test_metrics[name].mse, recomputed.mse)
            self.assertGreater(model.size, 3.0)
            self.assertLess(model.size, 20.0)

    def test_the_signal_beats_the_training_mean(self) -> None:
        constant = tm.squared_error(
            self.y_test, np.full(len(self.y_test), self.result.training_mean)
        )
        self.assertLess(self.result.test_metrics[self.result.best_model_name].mse, constant)
        self.assertAlmostEqual(self.result.training_mean, float(self.y_train.mean()))

    def test_selection_never_reads_the_test_set(self) -> None:
        shuffled_test = self.y_test.sample(frac=1.0, random_state=3).to_numpy()
        again = tm.run_total_models(
            self.x_train,
            self.x_test,
            self.y_train,
            pd.Series(shuffled_test, index=self.y_test.index),
            small_registry(),
            show_progress=False,
        )
        self.assertEqual(again.best_model_name, self.result.best_model_name)
        for name, fit in again.shrinkage.items():
            self.assertAlmostEqual(fit.selection_mse, self.result.shrinkage[name].selection_mse)

    def test_a_saved_search_is_found_only_for_its_data(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            everything = pd.concat([self.x_train, self.x_test])
            totals = pd.concat([self.y_train, self.y_test])
            path = tm.save_total_search(self.result, everything, totals, directory)
            self.assertTrue(path.name.startswith(tm.TOTAL_SEARCH_PREFIX))
            loaded = tm.load_total_search(everything, totals, directory)
            self.assertEqual(loaded.best_model_name, self.result.best_model_name)
            with self.assertRaises(ModelLoadError):
                tm.load_total_search(everything, totals + 1, directory)


class TestWalkForward(unittest.TestCase):
    def setUp(self) -> None:
        self.features, self.totals, self.seasons = synthetic_season_frame(games=400)

    def test_every_later_season_is_predicted_from_earlier_ones(self) -> None:
        games = tm.walk_forward_totals(self.features, self.totals, self.seasons)
        self.assertEqual(sorted(games["season"].unique()), [2017, 2018, 2019])
        self.assertTrue(games.index.equals(self.features.index[self.seasons > 2016]))
        np.testing.assert_array_equal(games["label"], self.totals[self.seasons > 2016])
        self.assertTrue((games["mean"] >= tm.MINIMUM_MEAN).all())

    def test_a_later_season_never_changes_an_earlier_prediction(self) -> None:
        games = tm.walk_forward_totals(self.features, self.totals, self.seasons)
        changed = self.totals.copy()
        changed[self.seasons == 2019] += 5
        again = tm.walk_forward_totals(self.features, changed, self.seasons)
        earlier = games["season"] < 2019
        np.testing.assert_allclose(again.loc[earlier, "mean"], games.loc[earlier, "mean"])
        self.assertFalse(np.allclose(again.loc[~earlier, "label"], games.loc[~earlier, "label"]))

    def test_the_season_table_and_its_baseline(self) -> None:
        games = tm.walk_forward_totals(self.features, self.totals, self.seasons)
        table = tm.total_season_table(games, self.totals, self.seasons)
        self.assertEqual(list(table.index), [2017, 2018, 2019])
        fold = games[games["season"] == 2018]
        self.assertAlmostEqual(
            float(table["mse"].to_numpy()[list(table.index).index(2018)]),
            tm.squared_error(fold["label"], fold["mean"]),
        )
        self.assertEqual(table.loc[2018, "n_train"], int((self.seasons < 2018).sum()))
        earlier_mean = self.totals[self.seasons < 2018].mean()
        self.assertAlmostEqual(
            float(table["baseline_mse"].to_numpy()[list(table.index).index(2018)]),
            tm.squared_error(fold["label"], np.full(len(fold), earlier_mean)),
        )

    def test_the_compact_model_and_the_paired_comparison(self) -> None:
        main = tm.walk_forward_totals(self.features, self.totals, self.seasons)
        compact = tm.walk_forward_totals(
            self.features[["park"]], self.totals, self.seasons, builder=tm.build_compact_total_model
        )
        dates = pd.Series(pd.date_range("2017-06-01", periods=len(main), freq="h")).dt.date
        comparison = tm.paired_squared_error_difference(
            main["label"], compact["mean"], main["mean"], dates, main["season"]
        )
        expected = np.mean((main["mean"] - main["label"]) ** 2) - np.mean(
            (compact["mean"] - main["label"]) ** 2
        )
        self.assertAlmostEqual(comparison.mean_difference, float(expected))
        self.assertLessEqual(comparison.ci_low, comparison.ci_high)

    def test_the_fixed_preset_keeps_its_estimators_unfitted(self) -> None:
        estimators = tm.default_total_estimators()
        train = len(self.features) // 2
        tm.build_total_ensemble(
            self.features.iloc[: train // 2],
            self.totals.iloc[: train // 2],
            self.features.iloc[train // 2 : train],
            self.totals.iloc[train // 2 : train],
            estimators,
        )
        self.assertFalse(hasattr(estimators["LightGBM"], "booster_"))


if __name__ == "__main__":
    unittest.main()


class TestReviewFixes(unittest.TestCase):
    def test_empty_or_missing_inputs_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "no games"):
            tm.fit_dispersion([], [])
        with self.assertRaisesRegex(ValueError, "finite"):
            tm.fit_dispersion([8, np.nan, 10], [9, 9, 9])
        with self.assertRaisesRegex(ValueError, "finite"):
            tm.total_metrics([8, 9], [9, np.inf], 7.5)

    def test_a_search_saved_under_another_registry_is_not_reused(self) -> None:
        features, totals, _seasons = synthetic_season_frame(games=200)
        cut = int(len(features) * 0.6)
        result = tm.run_total_models(
            features.iloc[:cut], features.iloc[cut:], totals.iloc[:cut], totals.iloc[cut:],
            {"Ridge": tm.build_total_registry()["Ridge"]}, show_progress=False,
        )  # fmt: skip
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            tm.save_total_search(result, features, totals, directory)
            tm.load_total_search(features, totals, directory)  # same registry: reused
            with (
                unittest.mock.patch.object(tm, "registry_fingerprint", return_value="other"),
                self.assertRaisesRegex(ModelLoadError, "search spaces"),
            ):
                tm.load_total_search(features, totals, directory)

    def test_the_ensemble_weights_are_fitted_on_the_calibration_slice(self) -> None:
        features, totals, _seasons = synthetic_season_frame()
        cut = int(len(features) * 0.6)
        x_train, y_train = features.iloc[:cut], totals.iloc[:cut]
        splits = split_for_selection(x_train, y_train)
        seen: list[pd.Index[int]] = []
        original = tm.weighted_booster_mean

        def spy(models, x_slice, y_slice):  # type: ignore[no-untyped-def]
            seen.append(x_slice.index)
            return original(models, x_slice, y_slice)

        with unittest.mock.patch.object(tm, "weighted_booster_mean", side_effect=spy):
            result = tm.run_total_models(
                x_train, features.iloc[cut:], y_train, totals.iloc[cut:], small_registry(),
                show_progress=False,
            )  # fmt: skip
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0].equals(splits.x_cal.index))
        ensemble = result.models[ENSEMBLE_NAME]
        assert isinstance(ensemble, tm.MeanEnsemble)
        expected = optimize_ensemble_weights(
            [
                np.asarray(member.predict(splits.x_cal), dtype=np.float64)
                for member in ensemble.members
            ],
            splits.y_cal,
        )
        np.testing.assert_allclose(ensemble.weights, expected)
