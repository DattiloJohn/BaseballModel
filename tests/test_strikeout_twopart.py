"""Tests for src/strikeouts/strikeout_twopart.py.

Hand-made starts where the pooled rate is known (total strikeouts over total batters), stand-in
parts for the product, and simulated starts for the builder and the walk-forward. The leakage
test scrambles a test start's own batters faced and requires its prediction not to move.
"""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.strikeouts import strikeout_features as sf
from src.strikeouts import strikeout_twopart as tp
from src.totals.total_models import fit_dispersion


def exact_glm() -> Pipeline:
    """A Poisson GLM with no penalty: its fit on a binary input is the pooled rate per group."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("glm", PoissonRegressor(alpha=0.0, max_iter=5000, tol=1e-12)),
        ]
    )


def unequal_exposures() -> tuple[pd.DataFrame, pd.Series[int], pd.Series[int]]:
    """Group x=0: one start of 100 batters with 20 strikeouts and 100 starts of one batter with 1.

    The pooled rate is (20 + 100) / (100 + 100) = 0.6; the unweighted mean of the rates is 0.99.
    Group x=1: ten starts of ten batters with one strikeout each (0.1). One start faced nobody.
    """
    x = [0] + [0] * 100 + [1] * 10 + [0]
    batters = [100] + [1] * 100 + [10] * 10 + [0]
    strikeouts = [20] + [1] * 100 + [1] * 10 + [0]
    return (
        pd.DataFrame({"x": x}, dtype=float),
        pd.Series(strikeouts, dtype="int64"),
        pd.Series(batters, dtype="int64"),
    )


class RateMemberTests(unittest.TestCase):
    """Strikeouts per batter, weighted by batters faced."""

    def test_the_fit_is_total_strikeouts_over_total_batters(self) -> None:
        inputs, strikeouts, batters = unequal_exposures()
        member = tp.fit_rate_member(exact_glm(), inputs, strikeouts, batters)
        predicted = np.asarray(member.predict(pd.DataFrame({"x": [0.0, 1.0]})))
        np.testing.assert_allclose(predicted, [0.6, 0.1], atol=1e-6)

    def test_a_member_without_a_pipeline_takes_the_weights_too(self) -> None:
        inputs, strikeouts, batters = unequal_exposures()
        member = tp.fit_rate_member(Ridge(alpha=1e-12), inputs, strikeouts, batters)
        predicted = np.asarray(member.predict(pd.DataFrame({"x": [0.0, 1.0]})))
        np.testing.assert_allclose(predicted, [0.6, 0.1], atol=1e-6)

    def test_weights_change_the_answer(self) -> None:
        inputs, strikeouts, batters = unequal_exposures()
        flat = exact_glm().fit(inputs, (strikeouts / batters.clip(lower=1)).to_numpy())
        self.assertGreater(float(flat.predict(pd.DataFrame({"x": [0.0]}))[0]), 0.9)

    def test_starts_with_no_batters_are_weightless_not_errors(self) -> None:
        inputs, strikeouts, batters = unequal_exposures()
        with_zero = tp.fit_rate_member(exact_glm(), inputs, strikeouts, batters)
        kept = batters > 0
        without = tp.fit_rate_member(exact_glm(), inputs[kept], strikeouts[kept], batters[kept])
        probe = pd.DataFrame({"x": [0.0, 1.0]})
        np.testing.assert_allclose(
            np.asarray(with_zero.predict(probe), dtype=np.float64),
            np.asarray(without.predict(probe), dtype=np.float64),
            atol=1e-9,
        )

    def test_the_original_estimator_is_left_unfitted(self) -> None:
        inputs, strikeouts, batters = unequal_exposures()
        original = exact_glm()
        tp.fit_rate_member(original, inputs, strikeouts, batters)
        self.assertFalse(hasattr(original.named_steps["glm"], "coef_"))


class Constant:
    """A stand-in part that predicts one number and refuses to see the batters column."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, features: pd.DataFrame) -> NDArray[np.float64]:
        if tp.BATTERS_COLUMN in features.columns:
            raise AssertionError("a part was handed the start's own batters faced")
        return np.full(len(features), self.value)


class ProductTests(unittest.TestCase):
    """The product of the two parts."""

    def test_the_prediction_is_batters_times_rate_and_parts_never_see_the_batters_column(
        self,
    ) -> None:
        model = tp.ProductMean(["x"], Constant(20.0), Constant(0.25))
        frame = pd.DataFrame({"x": [1.0, 2.0], tp.BATTERS_COLUMN: [3, 99]})
        np.testing.assert_allclose(model.predict(frame), [5.0, 5.0])

    def test_inputs_are_the_columns_then_the_batters_column(self) -> None:
        frame = pd.DataFrame({"a": [1], "b": [2], tp.BATTERS_COLUMN: [3], "other": [4]})
        self.assertEqual(list(tp.twopart_inputs(frame, ["a", "b"]).columns), ["a", "b", "batters"])
        with self.assertRaises(ValueError):
            tp.twopart_inputs(frame, ["a", tp.BATTERS_COLUMN])


def simulated_starts(seed: int = 5, seasons: int = 3, per_season: int = 1500) -> pd.DataFrame:
    """Starts where batters faced depend on ``workload`` and the rate on ``skill``."""
    rng = np.random.default_rng(seed)
    parts = []
    for season in range(2016, 2016 + seasons):
        workload, skill = rng.normal(size=per_season), rng.normal(size=per_season)
        mean_batters = np.exp(3.0 + 0.25 * workload)
        batters = rng.poisson(mean_batters)
        rate = 1.0 / (1.0 + np.exp(-(-1.3 + 0.4 * skill)))
        strikeouts = rng.binomial(batters, rate)
        parts.append(
            pd.DataFrame(
                {
                    "workload": workload,
                    "skill": skill,
                    tp.BATTERS_COLUMN: batters,
                    sf.STRIKEOUT_COLUMN: strikeouts,
                    sf.SEASON_COLUMN: season,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def glm_builder() -> tp.TwoPartBuilder:
    batters, rate = tp.compact_estimators(0.001, 0.001)
    return tp.TwoPartBuilder(batters, rate)


class BuilderTests(unittest.TestCase):
    """The two-part fit on simulated starts."""

    frame: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = simulated_starts()

    def fold(self, builder: tp.TwoPartBuilder) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series[int]]:
        inputs = tp.twopart_inputs(self.frame, ["workload", "skill"])
        train = self.frame[sf.SEASON_COLUMN] < 2018
        test = ~train
        x_train, x_test = inputs[train].reset_index(drop=True), inputs[test].reset_index(drop=True)
        y_train = self.frame.loc[train, sf.STRIKEOUT_COLUMN].reset_index(drop=True)
        cut = int(len(x_train) * 0.8)
        model = builder(x_train[:cut], y_train[:cut], x_train[cut:], y_train[cut:])
        self.model = model
        return x_test, pd.DataFrame({"mean": model.predict(x_test)}), y_train

    def test_both_parts_are_learned(self) -> None:
        builder = glm_builder()
        x_test, predicted, _ = self.fold(builder)
        truth = self.frame.loc[self.frame[sf.SEASON_COLUMN] >= 2018]
        expected = np.exp(3.0 + 0.25 * truth["workload"]) / (
            1 + np.exp(-(-1.3 + 0.4 * truth["skill"]))
        )
        self.assertGreater(float(np.corrcoef(predicted["mean"], expected)[0, 1]), 0.95)
        assert builder.last is not None
        batters = np.asarray(builder.last.batters_model.predict(x_test[["workload", "skill"]]))
        self.assertGreater(float(np.corrcoef(batters, truth[tp.BATTERS_COLUMN])[0, 1]), 0.2)
        self.assertEqual(sum(builder.last.weights().values()), 1.0)
        # the distribution's size is fitted around the blend on the calibration slice (the last 20%)
        inputs = tp.twopart_inputs(self.frame, ["workload", "skill"])
        train = inputs[self.frame[sf.SEASON_COLUMN] < 2018].reset_index(drop=True)
        calibration = train[int(len(train) * 0.8) :]
        labels = self.frame.loc[self.frame[sf.SEASON_COLUMN] < 2018, sf.STRIKEOUT_COLUMN]
        wanted = fit_dispersion(
            labels.reset_index(drop=True)[int(len(train) * 0.8) :],
            builder.last.blend.predict(calibration),
        )
        self.assertAlmostEqual(self.model.size, wanted, places=9)
        # the straight-line recalibration makes the mean prediction there equal the mean outcome
        held_out = labels.reset_index(drop=True)[int(len(train) * 0.8) :]
        self.assertAlmostEqual(
            float(self.model.predict(calibration).mean()), float(held_out.mean()), places=9
        )

    def test_a_test_starts_own_batters_faced_cannot_reach_its_prediction(self) -> None:
        x_test, predicted, _ = self.fold(glm_builder())
        scrambled = x_test.assign(batters=np.random.default_rng(1).permutation(x_test["batters"]))
        shifted = x_test.assign(batters=x_test["batters"] * 0 + 999)
        np.testing.assert_array_equal(self.model.predict(scrambled), predicted["mean"])
        np.testing.assert_array_equal(self.model.predict(shifted), predicted["mean"])

    def test_the_walk_forward_scores_every_season_after_the_first(self) -> None:
        result = tp.walk_forward_twopart(self.frame, ["workload", "skill"], glm_builder())
        self.assertEqual(sorted(result["season"].unique()), [2017, 2018])
        self.assertEqual(len(result), int((self.frame[sf.SEASON_COLUMN] > 2016).sum()))
        self.assertTrue((result["mean"] > 0).all())
        self.assertTrue((result["size"] > 0).all())
        np.testing.assert_array_equal(
            result["label"], self.frame.loc[result.index, sf.STRIKEOUT_COLUMN]
        )

    def test_the_batters_walk_forward_targets_batters_faced(self) -> None:
        result = tp.batters_walk_forward(
            self.frame, ["workload", "skill"], {"Poisson GLM": exact_glm()}
        )
        np.testing.assert_array_equal(
            result["label"], self.frame.loc[result.index, tp.BATTERS_COLUMN]
        )
        self.assertAlmostEqual(
            float(result["mean"].mean()), float(self.frame[tp.BATTERS_COLUMN].mean()), delta=1.0
        )


class PromotedModelTests(unittest.TestCase):
    """The two-part model as the notebook and the dashboard use it."""

    def test_one_seasons_predictions_are_the_walk_forward_fold(self) -> None:
        starts = simulated_starts().assign(game_pk=lambda f: f.index, pitcher_id=1)
        walk = tp.walk_forward_twopart(starts, ["workload", "skill"], glm_builder())
        season = tp.out_of_sample_twopart(starts, ["workload", "skill"], 2018, glm_builder())
        fold = walk[walk["season"] == 2018]
        np.testing.assert_allclose(season.predictions["mean"], fold["mean"])
        np.testing.assert_allclose(season.predictions["size"], fold["size"])
        self.assertEqual(
            list(season.predictions["game_pk"]), list(starts.loc[fold.index, "game_pk"])
        )

    def test_the_saved_model_scores_rows_without_the_batters_column(self) -> None:
        starts = simulated_starts()
        columns = ["workload", "skill"]
        model = tp.fit_twopart(starts, columns, starts[columns].median(), glm_builder())
        alone = model.predict(starts[columns])
        np.testing.assert_allclose(model.predict(starts[[*columns, tp.BATTERS_COLUMN]]), alone)
        self.assertGreater(np.corrcoef(alone, starts[sf.STRIKEOUT_COLUMN])[0, 1], 0.5)


class AdoptedDefaultTests(unittest.TestCase):
    """What the notebook and the dashboard get when they pass no builder."""

    def test_a_season_is_predicted_by_the_two_part_model_by_default(self) -> None:
        starts = simulated_starts(seasons=2, per_season=50)
        target = "src.strikeouts.strikeout_backtest.out_of_sample_strikeouts"
        with mock.patch(target) as one_season:
            tp.out_of_sample_twopart(starts, ["workload", "skill"], 2017)
        _, columns, season = one_season.call_args.args
        self.assertEqual(columns, ["workload", "skill", tp.BATTERS_COLUMN])
        self.assertEqual(season, 2017)
        self.assertIsInstance(one_season.call_args.kwargs["builder"], tp.TwoPartBuilder)

    def test_the_batters_column_is_refused_as_an_input(self) -> None:
        starts = simulated_starts(seasons=2, per_season=50)
        with self.assertRaises(ValueError):
            tp.out_of_sample_twopart(starts, ["workload", tp.BATTERS_COLUMN], 2017)

    def test_the_fit_calibrates_on_the_latest_starts_filled_with_the_given_medians(self) -> None:
        starts = simulated_starts(seasons=1, per_season=100)
        starts.loc[0, "workload"] = np.nan
        builder = mock.Mock(spec=tp.TwoPartBuilder)
        tp.fit_twopart(starts, ["workload"], pd.Series({"workload": 7.0}), builder)
        x_fit, y_fit, x_cal, y_cal = builder.call_args.args
        self.assertEqual(x_fit.loc[0, "workload"], 7.0)
        for slice_, expected in ((x_fit, starts.iloc[:80]), (x_cal, starts.iloc[80:])):
            np.testing.assert_array_equal(slice_[tp.BATTERS_COLUMN], expected[tp.BATTERS_COLUMN])
        np.testing.assert_array_equal(y_fit, starts[sf.STRIKEOUT_COLUMN].iloc[:80])
        np.testing.assert_array_equal(y_cal, starts[sf.STRIKEOUT_COLUMN].iloc[80:])


if __name__ == "__main__":
    unittest.main()
