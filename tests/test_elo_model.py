"""Tests for src/modeling/elo_model.py: the logistic layer, walk-forward leakage, evaluation, guard.

Synthetic frames and an in-memory DuckDB — no warehouse file.
"""

from __future__ import annotations

import re
import unittest
from unittest import mock

import duckdb
import numpy as np
import pandas as pd

from src.features.feature_sets import FeatureLeakageError
from src.modeling import elo_model as em
from src.modeling import model_runs, model_store


def _frame(rows_per_season: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seasons = np.repeat([2021, 2022, 2023], rows_per_season)
    frame = pd.DataFrame({column: rng.normal(size=len(seasons)) for column in em.COMPACT_FEATURES})
    frame["season"] = seasons
    frame["home_win"] = (
        rng.uniform(size=len(seasons)) < 1 / (1 + np.exp(-frame[em.ELO_LOGIT]))
    ).astype(int)
    frame["game_pk"] = np.arange(len(seasons))
    frame["local_date"] = pd.to_datetime("2021-07-01") + pd.to_timedelta(frame.index % 60, unit="D")
    frame["local_date"] += pd.to_timedelta((frame["season"] - 2021) * 365, unit="D")
    frame["elo_prob_home"] = 1 / (1 + np.exp(-frame[em.ELO_LOGIT]))
    return frame


class TestCompactLogistic(unittest.TestCase):
    def test_fits_on_both_slices_and_predicts_probabilities(self) -> None:
        frame = _frame()
        features, labels = frame[list(em.COMPACT_FEATURES)], frame["home_win"]
        model = em.compact_logistic(features[:600], labels[:600], features[600:], labels[600:])
        self.assertEqual(model[-1].n_features_in_, len(em.COMPACT_FEATURES))
        probabilities = model.predict_proba(features)[:, 1]
        self.assertTrue(((probabilities > 0) & (probabilities < 1)).all())
        self.assertGreater(model[-1].coef_[0][0], 0)  # the Elo log-odds carries the signal


class TestWalkForward(unittest.TestCase):
    def test_first_season_is_never_predicted(self) -> None:
        predictions = em.walk_forward(_frame())
        self.assertEqual(sorted(predictions["season"].unique()), [2022, 2023])

    def test_a_season_never_sees_its_own_or_later_results(self) -> None:
        frame = _frame()
        changed = frame.copy()
        later = changed["season"] >= 2022
        changed.loc[later, "home_win"] = 1 - changed.loc[later, "home_win"]
        original = em.walk_forward(frame)
        flipped = em.walk_forward(changed)
        in_2022 = original["season"] == 2022
        np.testing.assert_allclose(
            original.loc[in_2022, "probability"], flipped.loc[in_2022, "probability"]
        )


def _cell(report: pd.DataFrame, row: int | str, column: str) -> float:
    return float(report[column].to_numpy(dtype=float)[list(report.index).index(row)])


class TestEvaluationReport(unittest.TestCase):
    def test_scores_june_to_september_only(self) -> None:
        predictions = pd.DataFrame(
            {
                "season": [2022, 2022, 2022],
                "label": [1, 0, 1],
                "probability": [0.6, 0.4, 0.9],
                "elo_prob_home": [0.5, 0.5, 0.5],
                "local_date": pd.to_datetime(["2022-07-01", "2022-08-01", "2022-04-15"]),
            }
        )
        report = em.evaluation_report(predictions)
        self.assertAlmostEqual(_cell(report, 2022, "model"), 0.16)
        self.assertAlmostEqual(_cell(report, 2022, "elo"), 0.25)
        self.assertEqual(int(_cell(report, "all", "games")), 2)


class TestPreGameGuard(unittest.TestCase):
    def test_an_input_off_the_allowlist_is_refused(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA meta")
        connection.execute(
            "CREATE TABLE meta.feature_columns AS SELECT 'rest_days_diff' AS column_name"
        )
        with self.assertRaises(FeatureLeakageError):
            em.load_compact_frame(connection)
        connection.close()


class TestRecord(unittest.TestCase):
    def test_records_june_to_september_and_saves_a_model_of_every_season(self) -> None:
        frame = _frame()
        april = frame.index % 3 == 0
        frame.loc[april, "local_date"] = frame.loc[april, "local_date"] - pd.Timedelta(days=90)
        frame.index = frame.index * 7 + 5  # not a RangeIndex: rows must be matched by label
        with (
            mock.patch.object(em, "load_compact_frame", return_value=frame),
            mock.patch.object(model_runs, "record_run") as record_run,
            mock.patch.object(model_store, "save_model") as save_model,
        ):
            em.record(duckdb.connect())
        scored = record_run.call_args.kwargs["games"]
        months = frame.loc[scored.index, "local_date"].dt.month
        self.assertTrue(months.isin(em.SCORED_MONTHS).all())
        later = frame[
            (frame["season"] > 2021) & frame["local_date"].dt.month.isin(em.SCORED_MONTHS)
        ]
        self.assertEqual(sorted(scored.index), sorted(later.index))
        self.assertLess(len(later), int((frame["season"] > 2021).sum()))
        np.testing.assert_array_equal(scored["label"], frame.loc[scored.index, "home_win"])
        recorded_pks = record_run.call_args.kwargs["game_pks"].loc[scored.index]
        np.testing.assert_array_equal(recorded_pks, frame.loc[scored.index, "game_pk"])
        self.assertEqual(sorted(scored["season"].unique()), [2022, 2023])
        saved = save_model.call_args
        fitted = saved.args[1]
        features, labels = frame[list(em.COMPACT_FEATURES)], frame["home_win"]
        pd.testing.assert_frame_equal(record_run.call_args.kwargs["features"], features)
        pd.testing.assert_series_equal(fitted.medians, features.median())
        everything = em.compact_logistic(features, labels, features.iloc[:0], labels.iloc[:0])
        np.testing.assert_allclose(
            fitted.estimator.predict_proba(features), everything.predict_proba(features)
        )
        self.assertEqual(saved.kwargs["base_rate"], labels.mean())
        self.assertEqual(saved.args[1].feature_columns, em.COMPACT_FEATURES)
        self.assertEqual(saved.kwargs["training_rows"], len(frame))
        self.assertEqual(saved.kwargs["training_seasons"], "2021-2023")
        self.assertNotIn("holdout", saved.kwargs)
        for call in (record_run.call_args, saved):
            self.assertEqual(call.kwargs["data_tables"], em.SOURCE_TABLES)

    def test_the_source_tables_are_every_table_the_frame_reads(self) -> None:
        read = set(
            re.findall(r"(?:FROM|JOIN)\s+((?:silver|gold|platinum)\.\w+)", em.compact_frame_sql())
        )
        self.assertGreater(len(read), 5)
        self.assertLessEqual(read, set(em.SOURCE_TABLES))


if __name__ == "__main__":
    unittest.main()
