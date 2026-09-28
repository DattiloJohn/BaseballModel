"""Tests for src/model_experiments.py: protocol, builders, scoring and experiment tracking.

Synthetic frames and an in-memory DuckDB only — no warehouse file.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit

from src import elo_model
from src import model_experiments as me
from src.calibration_metrics import calibration_slope_intercept
from src.run_models import default_ensemble_estimators, walk_forward_predictions


def _compact_frame(
    rows_per_season: int = 250,
    seed: int = 0,
    season_list: tuple[int, ...] = (2016, 2017, 2021, 2022, 2023),
) -> me.ExperimentData:
    rng = np.random.default_rng(seed)
    seasons = pd.Series(np.repeat(list(season_list), rows_per_season))
    features = pd.DataFrame(
        {column: rng.normal(size=len(seasons)) for column in elo_model.COMPACT_FEATURES}
    )
    features[me.SEASON_HELPER] = seasons.to_numpy()
    labels = pd.Series(
        (rng.uniform(size=len(seasons)) < expit(features[elo_model.ELO_LOGIT])).astype(int)
    )
    day_of_season = pd.Series(pd.to_timedelta(np.arange(len(seasons)) % 60, unit="D"))
    dates: pd.Series[pd.Timestamp] = pd.to_datetime(seasons.astype(str) + "-07-01") + day_of_season
    return me.ExperimentData(features, labels, seasons, dates, pd.Series(np.arange(len(seasons))))


class TestProtocol(unittest.TestCase):
    def test_periods(self) -> None:
        periods = me.PROTOCOL.period_of(pd.Series([2016, 2017, 2021, 2022, 2025]))
        self.assertEqual(
            periods.tolist(), ["", "selection", "selection", "confirmation", "confirmation"]
        )

    def test_season_weights_halve_per_half_life(self) -> None:
        self.assertIsNone(me.season_weights(np.array([2020, 2021]), None))
        weights = me.season_weights(np.array([2019, 2021, 2023]), 2.0)
        assert weights is not None
        np.testing.assert_allclose(weights, [0.25, 0.5, 1.0])


class TestCatalog(unittest.TestCase):
    def test_every_suite_has_unique_names_and_a_baseline_first(self) -> None:
        for suite in ("compact", "v2"):
            catalog = me.experiment_catalog(suite)
            names = [entry.spec.name for entry in catalog]
            self.assertEqual(len(names), len(set(names)))
            self.assertIn("baseline", catalog[0].spec.description)

    def test_compact_builders_give_valid_probabilities_and_ignore_the_helper(self) -> None:
        data = _compact_frame(rows_per_season=700)  # LightGBM leaves need 200+ rows
        for entry in me.experiment_catalog("compact"):
            predictions = walk_forward_predictions(
                data.features, data.labels, data.seasons, entry.builder
            )
            probabilities = predictions["probability"]
            self.assertTrue(((probabilities > 0) & (probabilities < 1)).all(), entry.spec.name)
        # the helper column feeds the weights only, never the prediction
        builder = me.experiment_catalog("compact")[0].builder
        model = builder(data.features, data.labels, data.features.iloc[:0], data.labels.iloc[:0])
        shifted = data.features.assign(**{me.SEASON_HELPER: 1900})
        np.testing.assert_array_equal(
            model.predict_proba(shifted), model.predict_proba(data.features)
        )

    def test_v2_presets_differ_in_capacity(self) -> None:
        shallow, deep = default_ensemble_estimators("shallow"), default_ensemble_estimators("deep")
        self.assertEqual(shallow["XGBoost"].get_params()["max_depth"], 2)  # type: ignore[attr-defined]  # untyped estimator
        self.assertEqual(deep["XGBoost"].get_params()["max_depth"], 4)  # type: ignore[attr-defined]  # untyped estimator
        default = default_ensemble_estimators()
        self.assertEqual(default["XGBoost"].get_params()["max_depth"], 1)  # type: ignore[attr-defined]  # untyped estimator
        self.assertEqual(default["LightGBM"].get_params()["num_leaves"], 2)  # type: ignore[attr-defined]  # untyped estimator
        self.assertEqual(default.keys(), shallow.keys())


def _predictions(probability: NDArray[np.float64], data: me.ExperimentData) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": data.seasons,
            "label": data.labels,
            "probability": probability,
            "date": data.dates,
        },
        index=data.game_ids,
    )


class TestScoring(unittest.TestCase):
    def setUp(self) -> None:
        self.data = _compact_frame()
        self.truth = expit(self.data.features[elo_model.ELO_LOGIT]).to_numpy()

    def test_the_baseline_scores_zero_difference(self) -> None:
        baseline = _predictions(np.full(len(self.truth), 0.5), self.data)
        results = me.score_experiment(baseline, baseline)
        self.assertEqual(results["selection"].brier_difference, 0.0)
        self.assertFalse(results["confirmation"].meets_rule)

    def test_a_better_model_is_negative_and_adopted(self) -> None:
        baseline = _predictions(np.full(len(self.truth), 0.5), self.data)
        candidate = _predictions(self.truth, self.data)
        results = me.score_experiment(candidate, baseline)
        for period in ("selection", "confirmation"):
            self.assertLess(results[period].brier_difference, 0)
            self.assertTrue(results[period].meets_rule)
        # unscored seasons (2016) never enter a period
        self.assertEqual(results["selection"].games, 500)

    def test_calibration_line_of_calibrated_and_overconfident_probabilities(self) -> None:
        rng = np.random.default_rng(1)
        log_odds = rng.normal(size=20000)
        labels = (rng.uniform(size=log_odds.size) < expit(log_odds)).astype(int)
        calibrated = calibration_slope_intercept(labels, expit(log_odds))
        overconfident = calibration_slope_intercept(labels, expit(2 * log_odds))
        self.assertAlmostEqual(calibrated.slope, 1.0, delta=0.05)
        self.assertAlmostEqual(calibrated.intercept, 0.0, delta=0.05)
        self.assertAlmostEqual(overconfident.slope, 0.5, delta=0.05)


def _market_frame(rows_per_season: int = 600, seed: int = 3) -> me.ExperimentData:
    """Compact inputs plus an opening line from 2021 on; labels follow the line exactly."""
    data = _compact_frame(rows_per_season, seed, (2016, 2017, 2021, 2022, 2023, 2024, 2025))
    rng = np.random.default_rng(seed)
    line = rng.normal(0.1, 0.4, size=len(data.labels))
    with_line = data.seasons.to_numpy() >= 2021
    features = data.features.copy()
    features[elo_model.OPEN_LOGIT] = np.where(with_line, line, np.nan)
    features[elo_model.HAS_OPEN] = with_line.astype(int)
    labels = pd.Series((rng.uniform(size=len(line)) < expit(line)).astype(int))
    return me.ExperimentData(features, labels, data.seasons, data.dates, data.game_ids)


class TestMarketPrior(unittest.TestCase):
    def setUp(self) -> None:
        self.data = _market_frame()
        self.inputs = self.data.features.drop(columns=me.SEASON_HELPER)
        self.with_line = self.inputs[elo_model.HAS_OPEN] == 1

    def test_a_signal_free_model_returns_the_market(self) -> None:
        model = elo_model.MarketPriorLogistic(inverse_regularization=1e-6).fit(
            self.inputs, self.data.labels
        )
        home = model.predict_proba(self.inputs)[:, 1]
        line = expit(self.inputs[elo_model.OPEN_LOGIT].to_numpy(dtype=float))
        np.testing.assert_allclose(
            home[self.with_line.to_numpy()], line[self.with_line.to_numpy()], atol=0.01
        )
        self.assertTrue(np.isnan(home[~self.with_line.to_numpy()]).all())

    def test_needs_an_opening_line_to_fit(self) -> None:
        no_lines = self.inputs[~self.with_line]
        with self.assertRaises(ValueError):
            elo_model.MarketPriorLogistic().fit(no_lines, self.data.labels[~self.with_line])

    def test_market_builders_predict_only_games_with_a_line(self) -> None:
        for entry in me.experiment_catalog("market")[1:]:
            predictions = walk_forward_predictions(
                self.data.features, self.data.labels, self.data.seasons, entry.builder
            )
            predicted = predictions["probability"].notna()
            seasons = predictions["season"]
            self.assertFalse(predicted[seasons < 2021].any(), entry.spec.name)
            if entry.spec.parameters.get("market") == "alone":
                self.assertTrue(predicted[seasons >= 2021].all())
            else:  # the first season with lines has no earlier lines to train on
                self.assertFalse(predicted[seasons == 2021].any(), entry.spec.name)
                self.assertTrue(predicted[seasons >= 2022].all(), entry.spec.name)

    def test_scoring_skips_games_without_a_market_prediction(self) -> None:
        baseline = _predictions(np.full(len(self.data.labels), 0.5), self.data)
        candidate = baseline.copy()
        candidate["probability"] = np.where(self.data.seasons >= 2023, 0.55, np.nan)
        results = me.score_experiment(candidate, baseline, me.MARKET_PROTOCOL)
        # selection is 2022-2023, but only 2023 has candidate predictions
        self.assertEqual(results["selection"].games, 600)
        self.assertEqual(results["confirmation"].games, 1200)


class TestTracking(unittest.TestCase):
    def test_record_and_load_round_trip(self) -> None:
        data = _compact_frame()
        baseline = _predictions(np.full(len(data.labels), 0.5), data)
        spec = me.ExperimentSpec(
            name="flat", suite="compact", description="baseline", parameters={"C": 0.01}
        )
        result = me.ExperimentResult(
            experiment_id="abc", run_at=pd.Timestamp("2026-09-27").to_pydatetime(), code_version="test",
            spec=spec, baseline="flat", seed=7, protocol=me.PROTOCOL,
            periods=me.score_experiment(baseline, baseline),
        )  # fmt: skip
        connection = duckdb.connect()
        self.assertTrue(me.load_history(connection).empty)
        self.assertEqual(me.record_results(connection, [result]), 2)
        history = me.load_history(connection)
        connection.close()
        self.assertEqual(sorted(history["period"]), ["confirmation", "selection"])
        self.assertEqual(history["parameters"].iloc[0], '{"C": 0.01}')
        self.assertFalse(history["adopted"].any())


if __name__ == "__main__":
    unittest.main()
