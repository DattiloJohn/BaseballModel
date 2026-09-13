"""Tests for the modeling layer: feature sets, model helpers, calibration metrics and backtest.

Small synthetic frames and fast estimators only — the full model search and the deployed
walk-forward are verified against recorded results outside the unit suite.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.linear_model import LogisticRegression

from src import backtest, calibration_metrics, feature_sets, run_models, tune_windows
from src.data_pipeline import ROLLING_TEAM_METRICS


class TestFeatureSets(unittest.TestCase):
    def test_v1_includes_starter_rest_and_the_short_swing_decision_block(self) -> None:
        columns = feature_sets.build_feature_set("v1").columns
        self.assertIn(feature_sets.STARTER_REST_COLUMN, columns)
        self.assertIn("home_lineup_decision_quality_plus_season", columns)

    def test_v2_drops_them_and_appends_the_lineup_block(self) -> None:
        v2 = feature_sets.build_feature_set("v2", ["net_matchup_woba"])
        self.assertNotIn(feature_sets.STARTER_REST_COLUMN, v2.columns)
        self.assertNotIn("home_lineup_decision_quality_plus_season", v2.columns)
        self.assertEqual(v2.columns[-1], "net_matchup_woba")
        v1_count = len(feature_sets.build_feature_set("v1").columns)
        self.assertEqual(len(v2.columns), v1_count - 1 - 10 + 1)

    def test_dropped_team_columns_are_excluded(self) -> None:
        kept = feature_sets.team_rolling_columns()
        self.assertFalse(set(kept) & feature_sets.DROPPED_TEAM_ROLLING_COLUMNS)
        self.assertLessEqual(len(kept), len(ROLLING_TEAM_METRICS))

    def test_windows_rename_the_bullpen_and_rest_columns(self) -> None:
        columns = feature_sets.build_feature_set("v1", bullpen_window=3, rest_windows=(21,)).columns
        self.assertIn("bullpen_ip_3g_diff", columns)
        self.assertIn("games_last_21d_diff", columns)
        self.assertNotIn("games_last_7d_diff", columns)

    def test_lineup_columns_are_rejected_for_v1(self) -> None:
        with self.assertRaises(ValueError):
            feature_sets.build_feature_set("v1", ["net_matchup_woba"])

    def test_duplicate_columns_are_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            feature_sets.FeatureSet(version="v1", columns=("a", "b", "a"))

    def test_leakage_guard(self) -> None:
        feature_set = feature_sets.FeatureSet(
            version="v2", columns=("safe_diff", "lineup_woba_diff")
        )
        feature_sets.require_pre_game_features(
            feature_set, frozenset({"safe_diff"}), lineup_columns=["lineup_woba_diff"]
        )
        with self.assertRaisesRegex(feature_sets.FeatureLeakageError, "lineup_woba_diff"):
            feature_sets.require_pre_game_features(feature_set, frozenset({"safe_diff"}))

    def test_model_frame_drops_early_season_and_labels_home_wins(self) -> None:
        game_features = pd.DataFrame(
            {
                "game_pk": [1, 2, 3],
                "game_date": ["2021-04-10", "2021-06-10", "2021-07-10"],
                "home_score": [5, 2, 3],
                "away_score": [1, 4, 3],
            }
        )
        lineup = pd.DataFrame({"game_pk": [2, 3], "net_matchup_woba": [0.01, -0.02]})
        frame = feature_sets.prepare_model_frame(game_features, lineup)
        self.assertEqual(frame["game_pk"].tolist(), [2, 3])
        self.assertEqual(frame[feature_sets.LABEL_COLUMN].tolist(), [0, 0])  # a tie is not a win
        self.assertIn("net_matchup_woba", frame.columns)
        self.assertEqual(len(game_features.columns), 4)  # the input frame is not mutated


def _synthetic_games(
    rows: int = 600, seed: int = 3
) -> tuple[pd.DataFrame, pd.Series[int], pd.Series[int]]:
    rng = np.random.default_rng(seed)
    features = pd.DataFrame({"signal": rng.normal(size=rows), "noise": rng.normal(size=rows)})
    probability = 1 / (1 + np.exp(-0.8 * features["signal"]))
    labels = pd.Series((rng.uniform(size=rows) < probability).astype(int))
    seasons = pd.Series(np.repeat([2021, 2022, 2023], rows // 3))
    return features, labels, seasons


def _logistic_builder(
    x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
) -> LogisticRegression:
    return LogisticRegression().fit(x_fit, y_fit)


class TestModelHelpers(unittest.TestCase):
    def test_ensemble_weights_are_convex_and_prefer_the_better_member(self) -> None:
        labels = pd.Series([1, 0, 1, 1, 0, 0, 1, 0])
        good = np.where(labels == 1, 0.7, 0.3).astype(float)
        noise = np.full(len(labels), 0.5)
        weights = run_models.optimize_ensemble_weights([good, noise], labels)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)
        self.assertGreater(weights[0], weights[1])

    def test_shrinkage_pulls_an_uninformative_overconfident_model_to_the_base_rate(self) -> None:
        labels = pd.Series([1, 0] * 50)
        always_confident = np.full(len(labels), 0.9)
        self.assertLess(run_models.optimize_shrinkage(always_confident, labels, 0.5), 0.1)

    def test_shrinkage_wrapper_blends_toward_the_base_rate(self) -> None:
        features, labels, _ = _synthetic_games()
        model = LogisticRegression().fit(features, labels)
        wrapped = run_models.ShrinkageWrapper(model, weight=0.0, base_rate=0.53).fit(
            features, labels
        )
        self.assertTrue(np.allclose(run_models.home_win_probability(wrapped, features), 0.53))

    def test_ensemble_with_equal_weights_averages_its_members(self) -> None:
        features, labels, _ = _synthetic_games()
        first = LogisticRegression(C=0.01).fit(features, labels)
        second = LogisticRegression(C=10.0).fit(features, labels)
        ensemble = run_models.ProbabilityEnsemble([first, second]).fit(features, labels)
        expected = (first.predict_proba(features) + second.predict_proba(features)) / 2
        np.testing.assert_allclose(ensemble.predict_proba(features), expected)

    def test_selection_splits_are_time_ordered_and_exhaustive(self) -> None:
        features, labels, _ = _synthetic_games(rows=100)
        splits = run_models.split_for_selection(features, labels)
        self.assertEqual((len(splits.x_fit), len(splits.x_cal), len(splits.x_sel)), (70, 15, 15))
        self.assertEqual(splits.x_sel.index[0], 85)

    def test_registry_catboost_does_not_write_training_files(self) -> None:
        registry = run_models.build_model_registry()
        catboost = registry["CatBoost"].estimator
        self.assertFalse(catboost.get_params()["allow_writing_files"])  # type: ignore[attr-defined]  # untyped estimator
        self.assertEqual(registry["LDA"].search_iterations, None)

    def test_walk_forward_trains_only_on_earlier_seasons(self) -> None:
        features, labels, seasons = _synthetic_games()
        folds = run_models.walk_forward_validation(
            features, labels, seasons, estimator_builder=_logistic_builder
        )
        self.assertEqual(folds.index.tolist(), [2022, 2023])
        self.assertEqual(folds["n_train"].tolist(), [200, 400])
        self.assertTrue(((folds["brier"] > 0) & (folds["brier"] < 0.25)).all())


class TestCalibrationMetrics(unittest.TestCase):
    def test_perfectly_calibrated_bins_have_no_gap(self) -> None:
        probabilities = np.array([0.2] * 10 + [0.8] * 10)
        outcomes = np.array([1, 1] + [0] * 8 + [1] * 8 + [0, 0])
        table = calibration_metrics.calibration_table(
            outcomes, probabilities, n_bins=2, strategy="uniform"
        )
        self.assertEqual(table["n"].tolist(), [10, 10])
        np.testing.assert_allclose(table["gap"], [0.0, 0.0], atol=1e-12)

    def test_summary_decomposes_brier(self) -> None:
        rng = np.random.default_rng(1)
        probabilities = rng.uniform(0.3, 0.7, 2000)
        outcomes = (rng.uniform(size=2000) < probabilities).astype(int)
        summary = calibration_metrics.calibration_summary(
            outcomes, {"model": probabilities}, n_bins=20
        )
        row = summary.iloc[0]
        self.assertAlmostEqual(
            row["reliability"] - row["resolution"] + row["uncertainty"], row["brier"], delta=0.002
        )

    def test_models_require_features(self) -> None:
        features, labels, _ = _synthetic_games()
        model = LogisticRegression().fit(features, labels)
        with self.assertRaises(ValueError):
            calibration_metrics.calibration_table(labels, {"logistic": model})
        table = calibration_metrics.calibration_table(
            labels, {"logistic": model}, features=features
        )
        self.assertEqual(set(table["model"]), {"logistic"})


class TestBacktest(unittest.TestCase):
    def setUp(self) -> None:
        self.games = pd.DataFrame(
            {
                "p_home": [0.55, 0.45, 0.70, 0.50],
                "close_home_dec": [2.0, 1.8, 1.5, 1.9],
                "close_away_dec": [1.9, 2.1, 2.8, 1.95],
                "close_home_prob_novig": [0.5, 0.55, 0.65, 0.5],
                "home_win": [1, 0, 1, 1],
            }
        )

    def test_value_bets_settle_at_decimal_odds(self) -> None:
        # game 1: home edge 0.050 -> win pays 100; game 2: away edge 0.074 -> win pays 110;
        # game 3: home edge 0.033 -> win pays 50; game 4: both edges negative -> no bet
        result = backtest.value_bets(self.games, min_edge=0.0, stake=100.0)
        self.assertEqual((result.n_bets, result.record, result.profit), (3, "3-0", 260.0))
        self.assertEqual(result.roi_pct, 86.67)

    def test_edge_threshold_and_band_filter(self) -> None:
        high_edge = backtest.value_bets(self.games, min_edge=0.04, stake=100.0)
        self.assertEqual(high_edge.n_bets, 2)
        banded = backtest.value_bets(self.games, min_edge=0.0, stake=100.0, band=(0.4, 0.6))
        self.assertEqual(banded.n_bets, 2)

    def test_no_bets_means_zero_roi(self) -> None:
        result = backtest.value_bets(self.games, min_edge=0.5, stake=100.0)
        self.assertEqual((result.n_bets, result.win_pct, result.roi_pct), (0, 0.0, 0.0))

    def test_bettable_games_drop_unmatched_odds(self) -> None:
        predictions = pd.DataFrame({"gamePk": [1, 2, 3], "p_home": [0.5, 0.6, 0.4]})
        odds = pd.DataFrame(
            {
                "gamePk": [1, 2, 3],
                "home_score": [3, 1, 2],
                "away_score": [2, 4, 2],
                "close_home_dec": [1.9, None, 2.1],
                "close_away_dec": [1.9, 2.0, 1.8],
                "close_home_prob_novig": [0.5, 0.5, 0.45],
                "n_books": [5, 5, 5],
                "odds_match_conf": ["high", "high", "unmatched"],
            }
        )
        games = backtest.bettable_games(predictions, odds)
        self.assertEqual(games["gamePk"].tolist(), [1])
        self.assertEqual(games["home_win"].tolist(), [1])


class TestWindowCandidates(unittest.TestCase):
    def test_only_the_swept_dimension_changes(self) -> None:
        baseline = tune_windows.BASELINE_WINDOWS
        rolling = tune_windows.candidate_windows("rolling", 70)
        self.assertEqual(rolling.team_window, 70)
        self.assertEqual(rolling.starter_window, baseline.starter_window)
        self.assertEqual(tune_windows.candidate_windows("bullpen", 7).bullpen_windows, (7,))
        self.assertEqual(tune_windows.candidate_windows("rest", 3).rest_windows, (3,))
        self.assertEqual(baseline.bullpen_windows, (feature_sets.MODELED_BULLPEN_WINDOW,))


if __name__ == "__main__":
    unittest.main()
