"""Tests for the modeling layer: feature sets, model helpers, calibration metrics and backtest.

Small synthetic frames and fast estimators only — the full model search and the deployed
walk-forward are verified against recorded results outside the unit suite.
"""

from __future__ import annotations

import contextlib
import io
import unittest
import warnings
from typing import Any
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import ValidationError
from scipy.optimize import OptimizeResult
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from src.features import feature_sets
from src.features.data_pipeline import ROLLING_TEAM_METRICS
from src.modeling import backtest, calibration_metrics, reporting, run_models, tune_windows

matplotlib.use("Agg")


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
        tunnel_count = len(feature_sets.STARTER_TUNNEL_COLUMNS)
        self.assertEqual(len(v2.columns), v1_count - 1 - 10 - tunnel_count + 1)

    def test_only_v1_keeps_the_tunnel_scores(self) -> None:
        v1 = feature_sets.build_feature_set("v1").columns
        v2 = feature_sets.build_feature_set("v2", ["net_matchup_woba"]).columns
        self.assertTrue(set(feature_sets.STARTER_TUNNEL_COLUMNS) <= set(v1))
        self.assertFalse(set(feature_sets.STARTER_TUNNEL_COLUMNS) & set(v2))

    def test_team_strength_is_opt_in(self) -> None:
        plain = feature_sets.build_feature_set("v2", ["net_matchup_woba"]).columns
        with_strength = feature_sets.build_feature_set(
            "v2", ["net_matchup_woba"], include_team_strength=True
        ).columns
        self.assertFalse(set(plain) & set(feature_sets.TEAM_STRENGTH_COLUMNS))
        self.assertEqual(
            with_strength[-len(feature_sets.TEAM_STRENGTH_COLUMNS) :],
            feature_sets.TEAM_STRENGTH_COLUMNS,
        )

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

    def test_model_frame_starts_at_the_first_modeled_season(self) -> None:
        game_features = pd.DataFrame(
            {
                "game_pk": [1, 2, 3],
                "game_date": ["2015-07-10", "2016-07-10", "2017-07-10"],
                "home_score": [5, 2, 3],
                "away_score": [1, 4, 1],
            }
        )
        default = feature_sets.prepare_model_frame(game_features)
        self.assertEqual(default["game_pk"].tolist(), [2, 3])
        history = feature_sets.prepare_model_frame(game_features, first_season=2000)
        self.assertEqual(history["game_pk"].tolist(), [1, 2, 3])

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
        # 60 / 20 / 20 with 0.2 calibration and 0.2 selection slices
        self.assertEqual((len(splits.x_fit), len(splits.x_cal), len(splits.x_sel)), (60, 20, 20))
        self.assertEqual(splits.x_sel.index[0], 80)

    def test_registry_catboost_does_not_write_training_files(self) -> None:
        registry = run_models.build_model_registry()
        catboost = registry["CatBoost"].estimator
        self.assertFalse(catboost.get_params()["allow_writing_files"])  # type: ignore[attr-defined]  # untyped estimator
        self.assertEqual(registry["LDA"].search_iterations, None)

    def test_every_registry_search_space_names_real_parameters(self) -> None:
        for name, spec in run_models.build_model_registry().items():
            spaces = spec.parameter_space
            for space in spaces if isinstance(spaces, list) else [spaces]:
                for parameter, values in space.items():
                    with self.subTest(model=name, parameter=parameter):
                        # set_params raises ValueError on a name the estimator lacks
                        clone(spec.estimator).set_params(**{parameter: values[0]})

    def test_registry_adaboost_boosts_seeded_trees_and_reports_importances(self) -> None:
        features, labels, _ = _synthetic_games()
        adaboost = clone(run_models.build_model_registry()["AdaBoost"].estimator)
        self.assertEqual(adaboost.get_params()["random_state"], run_models.SEED)
        self.assertEqual(adaboost.get_params()["estimator"].max_depth, 1)
        adaboost.set_params(n_estimators=20).fit(features, labels)
        calibrated = run_models.calibrate_prefit(adaboost, "sigmoid", features, labels)
        importances = reporting.tree_feature_importances(
            {"AdaBoost": calibrated}, list(features.columns)
        )
        self.assertAlmostEqual(float(importances["AdaBoost"].sum()), 1.0)
        self.assertGreater(importances["AdaBoost"]["signal"], importances["AdaBoost"]["noise"])

    def test_consensus_importance_title_names_every_family(self) -> None:
        importances = {
            name: pd.Series([0.7, 0.3], index=["signal", "noise"])
            for name in ("XGBoost", "AdaBoost")
        }
        with patch("builtins.print"):
            reporting.report_consensus_importance(reporting.consensus_importance(importances))
        title = plt.gcf().axes[0].get_title()
        plt.close("all")
        self.assertIn("averaged across XGBoost, AdaBoost", title)

    def test_walk_forward_trains_only_on_earlier_seasons(self) -> None:
        features, labels, seasons = _synthetic_games()
        folds = run_models.walk_forward_validation(
            features, labels, seasons, estimator_builder=_logistic_builder
        )
        self.assertEqual(folds.index.tolist(), [2022, 2023])
        self.assertEqual(folds["n_train"].tolist(), [200, 400])
        self.assertTrue(((folds["brier"] > 0) & (folds["brier"] < 0.25)).all())


class TestWalkForwardPredictions(unittest.TestCase):
    def test_per_game_predictions_reproduce_the_fold_briers(self) -> None:
        features, labels, seasons = _synthetic_games()
        folds = run_models.walk_forward_validation(
            features, labels, seasons, estimator_builder=_logistic_builder
        )
        games = run_models.walk_forward_predictions(
            features, labels, seasons, estimator_builder=_logistic_builder
        )
        self.assertEqual(sorted(games["season"].unique()), [2022, 2023])
        self.assertTrue(games.index.isin(features.index[seasons > 2021]).all())
        briers = ((games["probability"] - games["label"]) ** 2).groupby(games["season"]).mean()
        np.testing.assert_allclose(briers.to_numpy(), folds["brier"].to_numpy())


# ---------------------------------------------------------------------------
# Search, calibration, selection and shrinkage (run_models)
# ---------------------------------------------------------------------------
class CountingLogistic(LogisticRegression):  # type: ignore[misc]  # sklearn is untyped
    """A logistic regression that counts its fits, to prove a model is not refit."""

    fits = 0

    def fit(self, *args: Any, **kwargs: Any) -> CountingLogistic:
        CountingLogistic.fits += 1
        fitted: CountingLogistic = super().fit(*args, **kwargs)
        return fitted


class FixedProbabilities:
    """A 'model' that returns the same home-win probability for every row."""

    def __init__(self, home: float) -> None:
        self.home = home

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        home = np.full(len(features), self.home)
        return np.column_stack([1 - home, home])


def _tiny_registry() -> dict[str, run_models.ModelSpec]:
    return {
        "Strong": run_models.ModelSpec(
            estimator=LogisticRegression(), parameter_space={"C": [1.0]}, search_iterations=None
        ),
        # constant base-rate predictions: calibration can't rescale them into the signal, as it
        # did for a heavily regularised logistic (C=1e-6), which tied "Strong" within 1e-4 Brier
        "Crushed": run_models.ModelSpec(
            estimator=DummyClassifier(strategy="prior"),
            parameter_space={"strategy": ["prior"]},
            search_iterations=None,
        ),
    }


class TestCalibration(unittest.TestCase):
    def setUp(self) -> None:
        features, labels, _ = _synthetic_games(rows=900)
        self.splits = run_models.split_for_selection(features, labels)
        self.search = GridSearchCV(
            CountingLogistic(), {"C": [0.1, 1.0]}, scoring=run_models.SCORING,
            cv=TimeSeriesSplit(n_splits=3),
        ).fit(self.splits.x_fit, self.splits.y_fit)  # fmt: skip

    def test_the_searched_estimator_is_calibrated_without_a_refit(self) -> None:
        fits_before = CountingLogistic.fits
        models = run_models.calibrate_best_estimators({"lr": self.search}, self.splits)
        self.assertEqual(CountingLogistic.fits, fits_before)
        self.assertIs(run_models.underlying_estimator(models["lr"]), self.search.best_estimator_)

    def test_keeps_the_method_with_the_lower_selection_brier(self) -> None:
        chosen = run_models.calibrate_best_estimators({"lr": self.search}, self.splits)["lr"]
        briers = {
            method: float(
                np.mean(
                    (
                        run_models.home_win_probability(
                            run_models.calibrate_prefit(
                                self.search.best_estimator_,
                                method,
                                self.splits.x_cal,
                                self.splits.y_cal,
                            ),
                            self.splits.x_sel,
                        )
                        - self.splits.y_sel
                    )
                    ** 2
                )
            )
            for method in run_models.CALIBRATION_METHODS
        }
        self.assertEqual(chosen.method, min(briers, key=lambda method: briers[method]))

    def test_calibration_raises_no_deprecation_warning(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run_models.calibrate_prefit(
                self.search.best_estimator_, "sigmoid", self.splits.x_cal, self.splits.y_cal
            )
        self.assertEqual([str(warning.message) for warning in caught], [])

    def test_frozen_estimator_is_a_near_identical_replacement(self) -> None:
        # the scikit-learn 1.8 migration path stays within float tolerance
        estimator = self.search.best_estimator_
        for method in run_models.CALIBRATION_METHODS:
            frozen = CalibratedClassifierCV(FrozenEstimator(estimator), method=method).fit(
                self.splits.x_cal, self.splits.y_cal
            )
            current = run_models.calibrate_prefit(
                estimator, method, self.splits.x_cal, self.splits.y_cal
            )
            np.testing.assert_allclose(
                frozen.predict_proba(self.splits.x_sel),
                current.predict_proba(self.splits.x_sel),
                atol=1e-6,
            )


class TestRunAllModels(unittest.TestCase):
    def setUp(self) -> None:
        features, labels, _ = _synthetic_games(rows=900)
        self.x_train, self.x_test = features.iloc[:600], features.iloc[600:]
        self.y_train, self.y_test = labels.iloc[:600], labels.iloc[600:]

    def _run(self, y_test: pd.Series[int]) -> run_models.ModelSearchResult:
        return run_models.run_all_models(
            self.x_train, self.x_test, self.y_train, y_test, registry=_tiny_registry()
        )

    def test_the_progress_bar_counts_each_model_family_and_names_it(self) -> None:
        registry = _tiny_registry()
        written = io.StringIO()
        with contextlib.redirect_stderr(written):
            run_models.run_all_models(
                self.x_train, self.x_test, self.y_train, self.y_test, registry=registry
            )
        text = written.getvalue()
        self.assertIn(f"{len(registry)}/{len(registry)}", text)
        for name in registry:
            self.assertIn(f"searching {name} (", text)

    def test_the_progress_bar_can_be_turned_off(self) -> None:
        written = io.StringIO()
        with contextlib.redirect_stderr(written):
            run_models.run_all_models(
                self.x_train, self.x_test, self.y_train, self.y_test,
                registry=_tiny_registry(), show_progress=False,
            )  # fmt: skip
        self.assertNotIn("searching", written.getvalue())
        self.assertNotIn("model/s", written.getvalue())

    def test_a_search_runs_its_candidates_on_every_fold(self) -> None:
        cv = TimeSeriesSplit(n_splits=5)
        grid = run_models.ModelSpec(
            estimator=LogisticRegression(),
            parameter_space=[{"C": [0.1, 1.0]}, {"C": [10.0], "fit_intercept": [True, False]}],
            search_iterations=None,
        )
        sampled = run_models.ModelSpec(
            estimator=LogisticRegression(),
            parameter_space={"C": [0.1, 1.0, 10.0]},
            search_iterations=7,
        )
        self.assertEqual(run_models.search_fit_count(grid, cv), 4 * 5)
        self.assertEqual(run_models.search_fit_count(sampled, cv), 7 * 5)

    def test_the_winner_is_chosen_on_the_selection_slice(self) -> None:
        result = self._run(self.y_test)
        selection = {name: fit.selection_brier for name, fit in result.shrinkage.items()}
        self.assertEqual(result.best_model_name, min(selection, key=lambda name: selection[name]))
        self.assertEqual(result.best_model_name, "Strong")
        self.assertEqual(set(result.test_brier), {"Strong", "Crushed"})

    def test_the_test_labels_never_change_the_choice(self) -> None:
        # inverted test labels make the near-constant model the test-set winner; the
        # selection must not follow it
        inverted = self._run(1 - self.y_test)
        self.assertLess(inverted.test_brier["Crushed"], inverted.test_brier["Strong"])
        self.assertEqual(inverted.best_model_name, "Strong")
        self.assertEqual(inverted.shrinkage, self._run(self.y_test).shrinkage)


class TestShrinkageAndEnsembles(unittest.TestCase):
    def setUp(self) -> None:
        features, labels, _ = _synthetic_games(rows=100)
        self.splits = run_models.split_for_selection(features, labels)

    def test_overconfident_models_are_wrapped_and_the_rest_pass_through(self) -> None:
        models = {"overconfident": FixedProbabilities(0.95), "exact": FixedProbabilities(0.5)}
        shrinkage = run_models.fit_shrinkage(models, self.splits, base_rate=0.5)
        shrinkage["exact"] = run_models.ShrinkageFit(weight=1.0, selection_brier=0.25)
        deployed = run_models.deploy_with_shrinkage(models, shrinkage, 0.5, self.splits)
        self.assertLess(shrinkage["overconfident"].weight, run_models.SHRINKAGE_IDENTITY_THRESHOLD)
        self.assertIsInstance(deployed["overconfident"], run_models.ShrinkageWrapper)
        self.assertIs(deployed["exact"], models["exact"])

    def test_no_booster_ensemble_without_two_members(self) -> None:
        models = {"XGBoost": FixedProbabilities(0.6), "LDA": FixedProbabilities(0.5)}
        self.assertIsNone(run_models.weighted_booster_ensemble(models, self.splits))

    def test_an_empty_ensemble_refuses_to_predict(self) -> None:
        with self.assertRaises(ValueError):
            run_models.ProbabilityEnsemble([]).predict_proba(self.splits.x_sel)

    def test_building_the_ensemble_leaves_the_callers_estimators_unfitted(self) -> None:
        features, labels, _ = _synthetic_games()
        estimators = {"a": LogisticRegression(), "b": LogisticRegression(C=0.1)}
        ensemble = run_models.build_calibrated_ensemble(
            features[:400], labels[:400], features[400:], labels[400:], estimators
        )
        self.assertFalse(any(hasattr(estimator, "coef_") for estimator in estimators.values()))
        self.assertEqual(ensemble.predict_proba(features).shape, (len(features), 2))

    def test_weight_optimiser_falls_back_to_equal_weights_with_a_warning(self) -> None:
        failure = OptimizeResult(x=np.array([1.0, 0.0]), success=False, message="forced failure")
        with (
            patch.object(run_models, "minimize", return_value=failure),
            self.assertLogs(run_models.logger, level="WARNING"),
        ):
            weights = run_models.optimize_ensemble_weights(
                [np.full(4, 0.6), np.full(4, 0.4)], pd.Series([1, 0, 1, 0])
            )
        np.testing.assert_allclose(weights, [0.5, 0.5])


class TestEdgeCases(unittest.TestCase):
    def test_too_few_rows_for_the_selection_slices(self) -> None:
        # 2 rows: fit ends at int(1.2) = 1 and calibration at int(1.6) = 1, so it is empty
        features, labels, _ = _synthetic_games(rows=2)
        with self.assertRaises(ValueError):
            run_models.split_for_selection(features, labels)

    def test_walk_forward_without_a_scorable_season(self) -> None:
        features, labels, seasons = _synthetic_games()
        with self.assertRaises(ValueError):
            run_models.walk_forward_validation(
                features, labels, seasons, estimator_builder=_logistic_builder, min_train_seasons=3
            )

    def test_hist_gradient_boosting_never_stops_early(self) -> None:
        estimator = run_models.build_model_registry()["HistGradientBoosting"].estimator
        self.assertFalse(estimator.get_params()["early_stopping"])  # type: ignore[attr-defined]  # untyped estimator

    def test_search_iterations_must_be_positive(self) -> None:
        with self.assertRaises(ValidationError):
            run_models.ModelSpec(
                estimator=LogisticRegression(), parameter_space={"C": [1.0]}, search_iterations=0
            )


class TestBacktestFold(unittest.TestCase):
    def test_season_predictions_match_the_walk_forward_fold(self) -> None:
        features, labels, seasons = _synthetic_games()
        frame = features.copy()
        frame[feature_sets.LABEL_COLUMN] = labels
        frame[feature_sets.SEASON_COLUMN] = seasons
        frame[feature_sets.GAME_ID_COLUMN] = np.arange(len(features))
        season_games = backtest.out_of_sample_predictions(
            frame, list(features.columns), 2023, estimator_builder=_logistic_builder
        )
        walk_forward = run_models.walk_forward_predictions(
            features, labels, seasons, estimator_builder=_logistic_builder
        )
        np.testing.assert_array_equal(
            season_games["p_home"].to_numpy(),
            walk_forward.loc[walk_forward["season"] == 2023, "probability"].to_numpy(),
        )


class TestPairedBrierDifference(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(3)
        self.labels = rng.integers(0, 2, 400)
        self.baseline = np.full(400, 0.5)
        self.dates = np.repeat(np.arange(100), 4)
        self.seasons = np.repeat([2022, 2023], 200)

    def test_identical_predictions_have_no_difference(self) -> None:
        result = calibration_metrics.paired_brier_difference(
            self.labels, self.baseline, self.baseline, self.dates, self.seasons
        )
        self.assertEqual((result.mean_difference, result.ci_low, result.ci_high), (0.0, 0.0, 0.0))
        self.assertFalse(result.meets_adoption_rule())

    def test_a_better_candidate_is_negative_and_adopted(self) -> None:
        candidate = np.where(self.labels == 1, 0.6, 0.4)
        result = calibration_metrics.paired_brier_difference(
            self.labels, self.baseline, candidate, self.dates, self.seasons
        )
        self.assertAlmostEqual(result.mean_difference, 0.16 - 0.25)
        self.assertLess(result.ci_high, 0)
        self.assertEqual(result.seasons_improved, 2)
        self.assertTrue(result.meets_adoption_rule())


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

    def test_the_fast_model_calibrates_without_warnings(self) -> None:
        features, labels, _ = _synthetic_games()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = tune_windows.fast_calibrated_model(
                features[:400], labels[:400], features[400:], labels[400:]
            )
        self.assertEqual([str(warning.message) for warning in caught], [])
        # the same calibration as the direct (deprecated) prefit call it replaced
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            direct = CalibratedClassifierCV(
                run_models.underlying_estimator(model), method="sigmoid", cv="prefit"
            ).fit(features[400:], labels[400:])
        np.testing.assert_array_equal(model.predict_proba(features), direct.predict_proba(features))


if __name__ == "__main__":
    unittest.main()
