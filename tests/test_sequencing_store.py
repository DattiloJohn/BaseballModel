"""Tests for src/sequencing/next_pitch_store.py and predict_with (no warehouse file)."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.sequencing import next_pitch_store as store
from src.sequencing.evaluation import score_probabilities
from src.sequencing.next_pitch import FoldScores, NextPitchSettings, predict_with
from src.sequencing.next_pitch_data import LOWER
from src.sequencing.pitch_types import PITCH_CLASSES
from src.sequencing.sequence_effectiveness import load_stored_propensity


def _fold(model: str, season: int) -> FoldScores:
    y = np.array([0, 1, 2, 0])
    proba = np.full((4, 9), 1 / 9)
    return FoldScores(model=model, season=season, metrics=score_probabilities(y, proba),
                      calibration_error=0.01)  # fmt: skip


class TestRecording(unittest.TestCase):
    def test_a_run_writes_scores_and_predictions(self) -> None:
        connection = duckdb.connect()
        test = pd.DataFrame({"game_pk": [1, 1], "at_bat_number": [1, 1], "pitch_number": [1, 2],
                             "pitcher": [10, 10], "y": [0, 3]})  # fmt: skip
        proba = np.full((2, 9), 1 / 9)
        run_id = store.record_run(
            connection, "unit", [_fold("lightgbm", 2024), _fold("league", 2024)],
            {2024: (test, {"lightgbm": proba})}, NextPitchSettings(), ["situation"],
        )  # fmt: skip
        seasons = connection.execute(
            f"SELECT model, log_loss FROM {store.SEASONS_TABLE} ORDER BY model"
        ).df()
        self.assertEqual(list(seasons["model"]), ["league", "lightgbm"])
        self.assertAlmostEqual(float(seasons["log_loss"].iloc[0]), float(np.log(9)))
        predictions = connection.execute(f"SELECT * FROM {store.PREDICTIONS_TABLE}").df()
        self.assertEqual(len(predictions), 2)
        np.testing.assert_allclose(predictions[[f"p_{n}" for n in LOWER]].sum(axis=1), 1.0)
        self.assertEqual(
            connection.execute(f"SELECT run_id FROM {store.RUNS_TABLE}").fetchone(), (run_id,)
        )
        listing = store.list_runs(connection)
        self.assertEqual(set(listing["model"]), {"league", "lightgbm"})

    def test_the_list_command_works_on_a_read_only_warehouse(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "warehouse.duckdb")
            with duckdb.connect(path) as connection:
                store.ensure_tables(connection)
            read_only = duckdb.connect(path, read_only=True)
            with (
                mock.patch.object(store, "connect", return_value=read_only),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(store.main(["--list"]), 0)


class TestStoredPropensity(unittest.TestCase):
    def test_propensities_come_from_the_recorded_run_and_align_with_the_rows(self) -> None:
        connection = duckdb.connect()
        keys = pd.DataFrame({"game_pk": [1, 1, 1], "at_bat_number": [1, 1, 1], "pitch_number": [1, 2, 3],
                             "pitcher": [10, 10, 10], "batter": [20, 20, 20], "y": [0, 3, 6]})  # fmt: skip
        proba = np.full((3, 9), 0.01)
        proba[0, 0], proba[1, 3] = 0.6, 0.3  # FF at pitch 1, SL at pitch 2
        store.record_run(
            connection, "unit", [_fold("lightgbm", 2024)], {2024: (keys, {"lightgbm": proba})},
            NextPitchSettings(), ["situation"],
        )  # fmt: skip
        rows = keys.assign(prev1_code=np.array([-1, 0, 3]))
        out = load_stored_propensity(connection, rows, 2024)
        self.assertTrue(np.isnan(out[0]))
        self.assertAlmostEqual(out[1], 0.6)
        self.assertAlmostEqual(out[2], 0.3)
        with self.assertRaises(ValueError):
            load_stored_propensity(connection, rows, 2030)


class TestPredict(unittest.TestCase):
    def test_rows_sum_to_one_and_follow_class_order(self) -> None:
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
        y = (frame["a"] > 0).astype(int) * 3  # classes 0 and 3 only
        model = LogisticRegression().fit(frame, y)
        out = pd.DataFrame(predict_with(model, frame, ["a", "b"]), columns=list(PITCH_CLASSES))
        np.testing.assert_allclose(out.sum(axis=1), 1.0)
        self.assertTrue((out.loc[frame["a"] > 1, "SL"] > 0.5).all())  # class 3 is SL
        self.assertTrue((out.loc[frame["a"] < -1, "FF"] > 0.5).all())  # class 0 is FF
        self.assertTrue((out.drop(columns=["FF", "SL"]) == 0).all().all())  # not in training


if __name__ == "__main__":
    unittest.main()
