"""The Phase 1 model structures: in-season refits, calibrators, the residual booster."""

from __future__ import annotations

import unittest
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.modeling import model_experiments as me
from src.modeling.offset_models import ResidualBooster
from src.modeling.post_calibrators import BetaCalibrated, VennAbersCalibrated, venn_abers
from src.modeling.refit_models import choose_by_earlier_seasons, refit_predictions, refit_weights
from src.modeling.run_models import (
    ProbabilityEnsemble,
    build_calibrated_ensemble,
    calibrate_prefit,
    default_ensemble_estimators,
)

SEASONS = (2016, 2017, 2018)
DAYS_PER_SEASON = 30
GAMES_PER_DAY = 6


def games(seed: int = 3) -> me.ExperimentData:
    """Three short seasons, several games a day, one informative input that drifts."""
    rng = np.random.default_rng(seed)
    seasons = np.repeat(SEASONS, DAYS_PER_SEASON * GAMES_PER_DAY)
    day = np.tile(np.repeat(np.arange(DAYS_PER_SEASON), GAMES_PER_DAY), len(SEASONS))
    dates = pd.to_datetime([f"{s}-06-01" for s in seasons]) + pd.to_timedelta(day, unit="D")
    signal = rng.standard_normal(len(seasons))
    other = rng.standard_normal(len(seasons))
    labels = (rng.uniform(size=len(seasons)) < expit(signal * (1 + (seasons - 2016)))).astype(int)
    features = pd.DataFrame({"signal": signal, "other": other, me.SEASON_HELPER: seasons})
    features.loc[::17, "other"] = np.nan
    return me.ExperimentData(
        features,
        pd.Series(labels),
        pd.Series(seasons),
        pd.Series(dates),
        pd.Series(np.arange(len(seasons)) + 1000),
    )


def refit(data: me.ExperimentData, **options: Any) -> pd.DataFrame:
    return refit_predictions(
        data.features, data.labels, data.seasons, data.dates, data.game_ids,
        me.logistic_model(0.01), dropped=me.BOOKKEEPING_COLUMNS, **options,
    )  # fmt: skip


def flipped(data: me.ExperimentData, rows: NDArray[np.bool_]) -> me.ExperimentData:
    labels = data.labels.copy()
    labels[rows] = 1 - labels[rows]
    return data._replace(labels=labels)


class InSeasonRefit(unittest.TestCase):
    def test_the_first_block_of_a_season_is_the_season_by_season_prediction(self) -> None:
        data = games()
        plain = me.out_of_sample(data, me.compact_builder(me.logistic_model(0.01)))
        weekly = refit(data, block_days=7)
        first_week = weekly["date"].dt.day <= 7
        pd.testing.assert_series_equal(
            weekly.loc[first_week, "probability"],
            plain.loc[weekly.index[first_week], "probability"],
        )
        self.assertFalse(
            np.allclose(weekly.loc[~first_week, "probability"],
                        plain.loc[weekly.index[~first_week], "probability"])
        )  # fmt: skip
        self.assertEqual(list(weekly.index), list(plain.index))

    def test_no_prediction_sees_a_result_from_its_own_day_or_later(self) -> None:
        data = games()
        cutoff = pd.Timestamp("2018-06-15")  # a block boundary for 1-day and 7-day blocks
        later = (data.dates >= cutoff).to_numpy()
        for options in ({"block_days": 7}, {"block_days": 1, "half_life": 20.0}):
            before = refit(data, **options)
            after = refit(flipped(data, later), **options)
            upto = before["date"] <= cutoff  # the cutoff day itself is predicted from earlier days
            pd.testing.assert_series_equal(
                before.loc[upto, "probability"], after.loc[upto, "probability"]
            )
            self.assertFalse(
                np.allclose(before.loc[~upto, "probability"], after.loc[~upto, "probability"])
            )

    def test_an_unfinished_game_stays_out_of_current_season_training(self) -> None:
        data = games()
        late = (data.seasons == 2018) & (data.dates == pd.Timestamp("2018-06-02"))
        ids = data.game_ids[late].tolist()
        kept = refit(data, block_days=1, unfinished=ids)
        changed = refit(flipped(data, late.to_numpy()), block_days=1, unfinished=ids)
        pd.testing.assert_series_equal(kept["probability"], changed["probability"])
        counted = refit(flipped(data, late.to_numpy()), block_days=1)
        self.assertFalse(np.allclose(kept["probability"], counted["probability"]))

    def test_a_weighted_block_matches_a_direct_fit(self) -> None:
        data = games()
        out = refit(data, block_days=1, half_life=25.0)
        cutoff = pd.Timestamp("2017-06-11")
        train = ((data.seasons == 2016) | (data.dates < cutoff)).to_numpy()
        train &= (data.seasons <= 2017).to_numpy()
        test = (data.dates == cutoff).to_numpy()
        columns = ["signal", "other"]
        fit_rows = int(train.sum() * 0.8)
        medians = data.features.loc[train, columns].iloc[:fit_rows].median()
        matrix = data.features.loc[train, columns].fillna(medians)
        # game dates are numbered across seasons, so the winter adds no age
        calendar = sorted(data.dates.unique())
        position = {date: index for index, date in enumerate(calendar)}
        age = position[cutoff] - data.dates[train].map(position)
        weights = 0.5 ** (age.to_numpy() / 25.0)
        scaler = StandardScaler().fit(matrix, sample_weight=weights)
        model = LogisticRegression(C=0.01, max_iter=2000).fit(
            scaler.transform(matrix), data.labels[train], sample_weight=weights
        )
        expected = model.predict_proba(
            scaler.transform(data.features.loc[test, columns].fillna(medians))
        )[:, 1]
        np.testing.assert_allclose(
            out.loc[data.game_ids[test], "probability"], expected, rtol=1e-12
        )

    def test_age_counts_game_dates_not_calendar_days(self) -> None:
        days = np.array(["2016-09-30", "2017-04-01", "2017-04-01", "2017-04-02"], "datetime64[D]")
        weights = refit_weights(days, np.datetime64("2017-04-02"), half_life=1.0)
        np.testing.assert_allclose(weights, [0.25, 0.5, 0.5, 1.0])

    def test_rows_out_of_date_order_are_refused(self) -> None:
        data = games()
        backwards = me.ExperimentData._make(part.iloc[::-1] for part in data)
        with self.assertRaisesRegex(ValueError, "date order"):
            refit(backwards, block_days=7)


class ChosenByEarlierSeasons(unittest.TestCase):
    def candidates(self) -> dict[str, pd.DataFrame]:
        dates = pd.to_datetime(["2017-06-01", "2017-04-01", "2018-06-01", "2019-06-01"])
        base = pd.DataFrame(
            {"season": [2017, 2017, 2018, 2019], "label": 1, "date": dates},
            index=pd.Index([1, 2, 3, 4], name="game_id"),
        )
        # "a" wins June 2017, "b" wins April 2017 by more (not scored) and all of 2018 by more
        return {
            "a": base.assign(probability=np.array([0.9, 0.1, 0.5, 0.61])),
            "b": base.assign(probability=np.array([0.6, 0.9, 0.99, 0.62])),
        }

    def test_each_season_takes_the_best_of_the_earlier_scored_games(self) -> None:
        chosen = choose_by_earlier_seasons(self.candidates(), "b", (6,))
        self.assertEqual(chosen["probability"].tolist(), [0.6, 0.9, 0.5, 0.62])

    def test_the_current_season_does_not_choose_itself(self) -> None:
        candidates = self.candidates()
        for frame in candidates.values():
            frame.loc[4, "label"] = 0
        chosen = choose_by_earlier_seasons(candidates, "b", (6,))
        self.assertEqual(chosen.loc[4, "probability"], 0.62)


class Calibrators(unittest.TestCase):
    def test_venn_abers_matches_a_refit_with_each_label(self) -> None:
        rng = np.random.default_rng(11)
        points = np.round(rng.uniform(size=200), 2)  # ties, on purpose
        labels = (rng.uniform(size=200) < points).astype(float)
        scores = np.array([0.0, 0.205, points[0], points[1], 0.999, 1.0, points[0]])
        expected = []
        for score in scores:
            fits = [
                IsotonicRegression()
                .fit(np.append(points, score), np.append(labels, label))
                .predict([score])[0]
                for label in (0.0, 1.0)
            ]
            expected.append(fits[1] / (1 - fits[0] + fits[1]))
        np.testing.assert_allclose(venn_abers(points, labels, scores), expected, atol=1e-12)

    def test_beta_calibration_recovers_a_known_distortion(self) -> None:
        rng = np.random.default_rng(5)
        scores = rng.uniform(0.05, 0.95, 40_000)
        truth = expit(0.3 + 2.0 * np.log(scores) - 0.5 * np.log1p(-scores))
        labels = pd.Series((rng.uniform(size=len(scores)) < truth).astype(int))

        class Passthrough:
            def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
                return np.column_stack([1 - features["s"], features["s"]])

        frame = pd.DataFrame({"s": scores})
        calibrated = BetaCalibrated(Passthrough(), frame, labels)
        np.testing.assert_allclose(calibrated.predict_proba(frame)[:, 1], truth, atol=0.02)
        both = VennAbersCalibrated(Passthrough(), frame.head(3000), labels.head(3000))
        got = both.predict_proba(frame.tail(500))
        np.testing.assert_allclose(got.sum(axis=1), 1.0)
        np.testing.assert_allclose(got[:, 1], truth[-500:], atol=0.2)

    def test_the_sigmoid_is_still_the_default_calibrator(self) -> None:
        data = games()
        columns = ["signal", "other"]
        frame = data.features[columns].fillna(0.0)
        fit, calibration = slice(0, 300), slice(300, 400)
        arguments = (
            frame.iloc[fit], data.labels.iloc[fit], frame.iloc[calibration],
            data.labels.iloc[calibration], default_ensemble_estimators("stumps"),
        )  # fmt: skip
        plain = build_calibrated_ensemble(*arguments)
        explicit = build_calibrated_ensemble(
            *arguments, lambda model, x, y: calibrate_prefit(model, "sigmoid", x, y)
        )
        beta = build_calibrated_ensemble(*arguments, BetaCalibrated)
        np.testing.assert_array_equal(plain.predict_proba(frame), explicit.predict_proba(frame))
        self.assertFalse(np.allclose(plain.predict_proba(frame), beta.predict_proba(frame)))


class Residual(unittest.TestCase):
    def test_the_trees_are_added_to_the_base_log_odds(self) -> None:
        data = games()
        frame = data.features[["signal", "other"]].fillna(0.0)
        base = make_pipeline(StandardScaler(), LogisticRegression(C=0.01))
        booster = LGBMClassifier(**{**me.RESIDUAL_PARAMETERS, "min_child_samples": 20})
        model = ResidualBooster(base, booster).fit(frame, data.labels)
        alone = make_pipeline(StandardScaler(), LogisticRegression(C=0.01)).fit(frame, data.labels)
        trees = model.booster_.predict(frame, raw_score=True)
        np.testing.assert_allclose(
            model.predict_proba(frame)[:, 1], expit(alone.decision_function(frame) + trees)
        )
        self.assertEqual(model.booster_.n_features_in_, 2)
        self.assertGreater(np.abs(trees).max(), 0)


class Wiring(unittest.TestCase):
    """The suites hand the methods the arguments the pre-registration names."""

    def split(self) -> tuple[me.ExperimentData, tuple[Any, ...], pd.DataFrame]:
        data = games()
        frame = data.features.assign(other=data.features["other"].fillna(0.0))
        arguments = (
            frame.iloc[:300], data.labels.iloc[:300], frame.iloc[300:360], data.labels.iloc[300:360]
        )  # fmt: skip
        return data, arguments, frame

    def variant(self, suite: me.Suite, name: str) -> me.CatalogEntry:
        (entry,) = [e for e in me.experiment_catalog(suite) if e.spec.name == name]
        return entry

    def test_the_residual_trees_start_from_the_base_log_odds(self) -> None:
        data = games()
        frame = data.features[["signal", "other"]].fillna(0.0)
        base = make_pipeline(StandardScaler(), LogisticRegression(C=0.01))
        parameters = {**me.RESIDUAL_PARAMETERS, "min_child_samples": 20}
        model = ResidualBooster(base, LGBMClassifier(**parameters)).fit(frame, data.labels)
        offset = model.base_.decision_function(frame)
        expected = LGBMClassifier(**parameters).fit(frame, data.labels, init_score=offset)
        np.testing.assert_allclose(
            model.booster_.predict(frame, raw_score=True), expected.predict(frame, raw_score=True)
        )

    def test_the_online_variants_pass_their_half_life_and_the_unfinished_games(self) -> None:
        data = games()
        late = (data.seasons == 2018) & (data.dates == pd.Timestamp("2018-06-02"))
        ids = data.game_ids[late].tolist()
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        connection.register("frame", pd.DataFrame({"game_pk": ids}))
        connection.execute("CREATE TABLE silver.finished_later AS SELECT * FROM frame")
        for name, half_life in (
            ("daily refit, half-life 180", 180),
            ("daily refit, half-life 720", 720),
        ):
            predict = self.variant("online", name).predictions
            assert predict is not None
            got = predict(connection, data)
            expected = refit(data, block_days=1, half_life=half_life, unfinished=ids)
            pd.testing.assert_frame_equal(got, expected)
        predict = self.variant("in_season", "weekly refit").predictions
        assert predict is not None
        weekly = predict(connection, data)
        pd.testing.assert_frame_equal(weekly, refit(data, block_days=7, unfinished=ids))

    def test_c_bagging_averages_the_three_penalties(self) -> None:
        _, arguments, frame = self.split()
        builder = self.variant("penalty", "C bagging").builder
        assert builder is not None
        bagged = builder(*arguments)
        each = [
            me.compact_builder(me.logistic_model(c))(*arguments).predict_proba(frame)
            for c in (0.003, 0.01, 0.03)
        ]
        np.testing.assert_allclose(bagged.predict_proba(frame), np.mean(each, axis=0))

    def test_each_calibrator_variant_uses_its_calibrator(self) -> None:
        _, arguments, frame = self.split()
        columns = ["signal", "other"]
        arguments = tuple(a[columns] if isinstance(a, pd.DataFrame) else a for a in arguments)
        for name, calibrator in (
            ("beta calibration", BetaCalibrated),
            ("venn-abers calibration", VennAbersCalibrated),
        ):
            builder = self.variant("calibrators", name).builder
            assert builder is not None
            got = builder(*arguments)
            x_fit, y_fit, x_cal, y_cal = arguments
            expected = build_calibrated_ensemble(
                x_fit, y_fit, x_cal, y_cal, default_ensemble_estimators("stumps"), calibrator
            )
            np.testing.assert_allclose(
                got.predict_proba(frame[columns]), expected.predict_proba(frame[columns])
            )
            assert isinstance(got, ProbabilityEnsemble)
            assert got.members is not None
            self.assertTrue(all(isinstance(m, calibrator) for m in got.members), name)


class Catalog(unittest.TestCase):
    def test_every_phase_one_suite_has_a_baseline_first_and_unique_names(self) -> None:
        for suite in me.STRUCTURE_SUITES:
            entries = me.experiment_catalog(suite)
            names = [entry.spec.name for entry in entries]
            self.assertEqual(len(names), len(set(names)), suite)
            self.assertIn("baseline", entries[0].spec.description)
            self.assertIsNone(entries[0].predictions)
            self.assertLessEqual(len(entries) - 1, 3, suite)
            self.assertTrue(all(e.v2_frame == (suite == "calibrators") for e in entries), suite)


if __name__ == "__main__":
    unittest.main()
