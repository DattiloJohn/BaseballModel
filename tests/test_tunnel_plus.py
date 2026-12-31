"""Tests for the Tunnel+ stage-1 screen: history inputs, previous pitch, nested folds, placebo.

Synthetic pitches and an in-memory DuckDB; no warehouse file.
"""

from __future__ import annotations

import unittest
from typing import Any
from unittest import mock

import duckdb
import numpy as np
import pandas as pd

from src.core.sql_helpers import ALL_COUNTED
from src.pitch_metrics import tunnel_plus as tp
from src.pitch_metrics import tunnel_plus_inputs as ti
from tests.support import create_table

FASTBALL = {"pitch_type": "FF", "release_pos_x": -2.0, "ax": -10.0, "az": -14.0}
SLIDER = {"pitch_type": "SL", "release_pos_x": -2.5, "ax": 6.0, "az": -28.0}


def _pitches(*blocks: tuple[int, int, dict[str, Any]]) -> pd.DataFrame:
    """``(game_pk, count, overrides)`` blocks of one right-hander against right-handed batters.

    Games start one day apart, a game_pk of 1000 or more in the next season.
    """
    rows: list[dict[str, Any]] = []
    for game_pk, count, overrides in blocks:
        season = 2018 if game_pk >= 1000 else 2017
        start = pd.Timestamp(f"{season}-05-01 19:00") + pd.Timedelta(days=game_pk % 1000)
        for _ in range(count):
            number = 1 + sum(row["game_pk"] == game_pk for row in rows)
            rows.append(
                {
                    "game_pk": game_pk,
                    "at_bat_number": 1,
                    "pitch_number": number,
                    "season": season,
                    "game_start": start,
                    "counted": True,
                    "pitcher": 10,
                    "stand": "R",
                    "p_throws": "R",
                    "release_speed": 92.0,
                    "release_pos_y": 54.0,
                    "release_pos_z": 6.0,
                    "vx0": 6.0,
                    "vy0": -133.0,
                    "vz0": -5.0,
                    "ay": 28.0,
                    **overrides,
                }
            )
    frame = pd.DataFrame(rows)
    return frame.sort_values(["game_start", "game_pk", "pitch_number"], ignore_index=True)


def _inputs(pitches: pd.DataFrame, game_pk: int, pitch_number: int = 1) -> pd.Series[Any]:
    frame = ti.build_tunnel_inputs(pitches)
    row = frame[(frame["game_pk"] == game_pk) & (frame["pitch_number"] == pitch_number)]
    return row.iloc[0]


def _history(game_pk: int = 1, count: int = 20) -> list[tuple[int, int, dict[str, Any]]]:
    return [(game_pk, count, FASTBALL), (game_pk, count, SLIDER)]


class TunnelInputsTest(unittest.TestCase):
    def test_release_gap_uses_the_shrunk_centroid(self) -> None:
        # centre -2.25; the slider's offset -0.25 halves at 20 pitches against a zero league offset
        row = _inputs(_pitches(*_history(), (2, 1, FASTBALL)), game_pk=2)
        self.assertAlmostEqual(float(row["release_gap"]), 0.375, places=5)
        self.assertEqual(float(row["type_usage"]), 0.5)
        self.assertEqual(float(row["qualifying_types"]), 2.0)
        self.assertAlmostEqual(float(row["log_history"]), float(np.log1p(40)), places=5)

    def test_surprise_is_the_acceleration_gap_times_the_time_left(self) -> None:
        close = {**FASTBALL, "pitch_type": "SL", "ax": -9.8, "az": -14.3}
        pitches = _pitches((1, 20, FASTBALL), (1, 20, close), (2, 1, FASTBALL))
        row = _inputs(pitches, game_pk=2)
        values, time_left = ti.pitch_values(pitches.tail(1).reset_index(drop=True))
        self.assertGreater(float(row["confusability"]), 0.3)  # or the product tests nothing
        # the other centroid: centre + half its offset, so the gap is 3/4 of the raw difference
        gap = 0.75 * np.hypot(0.2, 0.3)
        expected = float(row["confusability"]) * 0.5 * time_left[0] ** 2 * gap
        self.assertAlmostEqual(float(row["surprise"]) / expected, 1.0, places=4)
        self.assertEqual(values.shape, (1, ti.VALUES))

    def test_identical_types_are_fully_confusable(self) -> None:
        twin = {**FASTBALL, "pitch_type": "SI"}
        row = _inputs(_pitches((1, 20, FASTBALL), (1, 20, twin), (2, 1, FASTBALL)), game_pk=2)
        self.assertAlmostEqual(float(row["confusability"]), 0.5, places=5)
        self.assertAlmostEqual(float(row["surprise"]), 0.0, places=5)
        self.assertAlmostEqual(float(row["release_gap"]), 0.0, places=5)

    def test_later_and_current_game_pitches_do_not_change_a_pitch(self) -> None:
        earlier = [*_history(), (2, 1, FASTBALL)]
        changed = {**SLIDER, "release_pos_x": -4.0, "ax": 15.0}
        alone = _inputs(_pitches(*earlier), game_pk=2)
        later = _inputs(_pitches(*earlier, (2, 30, changed), (3, 40, changed)), game_pk=2)
        pd.testing.assert_series_equal(alone, later)

    def test_no_history_and_thin_types_leave_the_inputs_missing(self) -> None:
        first = _inputs(_pitches(*_history()), game_pk=1)
        self.assertTrue(np.isnan(first["release_gap"]))
        self.assertEqual(float(first["type_usage"]), 0.0)
        thin = _pitches((1, 40, FASTBALL), (1, 19, SLIDER), (2, 1, FASTBALL))
        self.assertTrue(np.isnan(_inputs(thin, game_pk=2)["release_gap"]))

    def test_the_other_batter_side_is_a_separate_history(self) -> None:
        other = [(1, 20, {**kind, "stand": "L"}) for kind in (FASTBALL, SLIDER)]
        row = _inputs(_pitches(*other, (2, 1, FASTBALL)), game_pk=2)
        self.assertEqual(float(row["log_history"]), 0.0)

    def test_previous_season_is_added_only_while_history_is_short(self) -> None:
        short = _pitches(*_history(), (1001, 1, FASTBALL))
        self.assertAlmostEqual(
            float(_inputs(short, game_pk=1001)["log_history"]), float(np.log1p(40)), places=5
        )
        full = _pitches(*_history(), *_history(1001, 30), (1002, 1, FASTBALL))
        self.assertAlmostEqual(
            float(_inputs(full, game_pk=1002)["log_history"]), float(np.log1p(60)), places=5
        )

    def test_a_game_finished_later_adds_nothing(self) -> None:
        pitches = _pitches(*_history(), (2, 1, FASTBALL))
        pitches.loc[pitches["game_pk"] == 1, "counted"] = False
        self.assertEqual(float(_inputs(pitches, game_pk=2)["log_history"]), 0.0)


class PreviousPitchSqlTest(unittest.TestCase):
    def test_previous_pitch_stays_inside_the_plate_appearance_and_pitcher(self) -> None:
        base = {
            "game_pk": 1, "game_year": 2017, "pitcher": 10, "stand": "L", "p_throws": "L",
            "release_speed": 94.0, "release_pos_x": 2.0, "release_pos_y": 54.0,
            "release_pos_z": 6.0, "vx0": -6.0, "vy0": -136.0, "vz0": -5.0, "ax": 9.0,
            "ay": 28.0, "az": -15.0, "pfx_x": 0.5, "pfx_z": 1.4, "plate_x": 0.2,
            "plate_z": 2.6, "sz_top": 3.5, "sz_bot": 1.5, "pitch_type": "FF",
        }  # fmt: skip
        rows = [
            {**base, "at_bat_number": 1, "pitch_number": 1},
            {**base, "at_bat_number": 1, "pitch_number": 2, "pitch_type": "SL",
             "release_speed": 85.0, "pfx_x": -0.5, "plate_x": -0.3},
            {**base, "at_bat_number": 2, "pitch_number": 1},
            {**base, "at_bat_number": 2, "pitch_number": 2, "pitcher": 11},
        ]  # fmt: skip
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        create_table(connection, "silver.pitches", pd.DataFrame(rows))
        create_table(
            connection,
            "silver.games",
            pd.DataFrame({"game_pk": [1], "game_date": [pd.Timestamp("2017-05-01 19:05")]}),
        )
        out = connection.execute(ti.tunnel_pitch_sql(ALL_COUNTED)).df()
        connection.close()
        self.assertEqual(out["prev_pitch_type"].notna().tolist(), [False, True, False, False])
        second = out.iloc[1]
        self.assertAlmostEqual(second["velo_change"], -9.0)
        self.assertAlmostEqual(second["pfx_x_change"], 1.0)  # mirrored for a left-hander
        self.assertAlmostEqual(second["plate_x_change"], 0.5)  # mirrored for a left-handed batter
        self.assertEqual(second["same_type"], 0)


class _StubParams:
    """Stands in for the outcome parameters: a model's score is the folds it trained on."""

    random_state = 17

    def __init__(self, folds: pd.Series[int]) -> None:
        self.folds = folds

    def model_copy(self, update: dict[str, Any]) -> _StubParams:
        return self

    def classifier(self, n_jobs: int) -> _StubModel:
        return _StubModel(self.folds)


class _StubModel:
    def __init__(self, folds: pd.Series[int]) -> None:
        self.folds = folds
        self.seen = 0
        """Bit mask of the folds in the training rows."""

    def fit(self, rows: pd.DataFrame, labels: pd.Series[Any], **_: Any) -> None:
        self.seen = sum(1 << int(fold) for fold in self.folds.loc[rows.index].unique())

    def predict(self, rows: pd.DataFrame, raw_score: bool) -> np.ndarray[Any, Any]:
        return np.column_stack([np.full(len(rows), self.seen), self.folds.loc[rows.index]])


class NestedFoldsTest(unittest.TestCase):
    def test_no_baseline_score_comes_from_a_model_that_saw_the_row_or_the_scored_fold(
        self,
    ) -> None:
        frame = pd.DataFrame({name: np.zeros(25) for name in tp.BASELINE_INPUTS})
        frame["fold"] = np.arange(25) % ti.FOLDS
        frame["outcome_class"] = "ball"
        with mock.patch.object(tp, "OUTCOME_MODEL_PARAMS", _StubParams(frame["fold"])):
            outer, inner = tp.nested_baseline_scores(frame, rounds=1)
        for fold in range(ti.FOLDS):
            self.assertEqual(int(outer[fold][0, 0]) & (1 << fold), 0)
            self.assertEqual(set(outer[fold][:, 1]), {fold})
        self.assertEqual(len(inner), ti.FOLDS * (ti.FOLDS - 1))
        for (row_fold, held), scores in inner.items():
            self.assertEqual(int(scores[0, 0]) & (1 << row_fold), 0)
            self.assertEqual(int(scores[0, 0]) & (1 << held), 0)
            self.assertEqual(set(scores[:, 1]), {row_fold})


class ScreenTest(unittest.TestCase):
    def test_shuffle_keeps_each_group_and_moves_rows_jointly(self) -> None:
        frame = pd.DataFrame({name: np.arange(40.0) for name in ti.TUNNEL_INPUTS})
        frame["group"] = np.arange(40) % 4
        frame.loc[0, list(ti.TUNNEL_INPUTS)] = np.nan
        out = tp.shuffled_inputs(frame, ["group"], seed=1)
        self.assertFalse(out["release_gap"].equals(frame["release_gap"]))
        for _group, rows in frame.groupby("group"):
            moved = out.loc[rows.index, "surprise"]
            np.testing.assert_array_equal(np.sort(moved), np.sort(rows["surprise"]))
        np.testing.assert_array_equal(out["release_gap"], out["surprise"])
        pd.testing.assert_frame_equal(out, tp.shuffled_inputs(frame, ["group"], seed=1))

    def test_row_log_loss_matches_the_softmax(self) -> None:
        scores = np.log(np.array([[0.2, 0.8], [0.5, 0.5]]))
        losses = tp.row_log_loss(scores, np.array([1, 0]))
        np.testing.assert_allclose(losses, [-np.log(0.8), -np.log(0.5)])

    def test_layer_adds_nothing_without_splits_and_learns_a_real_signal(self) -> None:
        generator = np.random.default_rng(0)
        signal = generator.normal(size=4000)
        frame = pd.DataFrame(
            {"surprise": signal, "outcome_class": np.where(signal > 0, "b", "a")}
        )  # fmt: skip
        frame.loc[::7, "outcome_class"] = "c"
        offsets = np.tile(np.log([0.5, 0.3, 0.2]), (len(frame), 1))
        labels = pd.Categorical(frame["outcome_class"]).codes.astype("int64")
        baseline = tp.row_log_loss(offsets, labels).mean()
        params = tp.LAYER_PARAMS.model_copy(update={"min_child_samples": 5000})
        flat = tp.layer_scores(frame, offsets, frame, offsets, ["surprise"], params)
        self.assertAlmostEqual(tp.row_log_loss(flat, labels).mean(), baseline, places=6)
        params = tp.LAYER_PARAMS.model_copy(update={"min_child_samples": 50})
        learned = tp.layer_scores(frame, offsets, frame, offsets, ["surprise"], params)
        self.assertLess(tp.row_log_loss(learned, labels).mean(), baseline - 0.2)

    def test_verdict_needs_both_intervals_below_zero(self) -> None:
        def comparison(high: float) -> tp.Comparison:
            return tp.Comparison(
                candidate="tunnel", base="baseline", mean_difference=-0.001,
                pitcher_ci=(-0.002, high), date_ci=(-0.002, -0.001), seed_differences=[-0.001],
            )  # fmt: skip

        def report(*highs: float) -> tp.ScreenReport:
            return tp.ScreenReport(
                seasons=(2017, 2021), sample=1.0, seeds=[17], baseline_rounds=10, pitches=1,
                scored_pitches=1, pitchers=1, log_loss={}, diagnostics=[],
                deciding=[comparison(high) for high in highs],
            )  # fmt: skip

        self.assertTrue(report(-0.0001, -0.0002).passes)
        self.assertFalse(report(-0.0001, 0.0001).passes)

    def test_assemble_frame_joins_by_key_not_position(self) -> None:
        keys = {"game_pk": [1, 1], "at_bat_number": [1, 1], "pitch_number": [1, 2]}
        features = pd.DataFrame(
            {
                **keys,
                "pitcher": [7, 7],
                "pitch_type": ["FF", "SL"],
                "outcome_class": ["ball", "foul"],
            }
        )
        context = pd.DataFrame({**keys, "prev_pitch_type": [None, "FF"], "surprise": [1.0, 2.0]})
        frame = tp.assemble_frame(features, context.iloc[::-1])
        self.assertEqual(frame["surprise"].tolist(), [1.0, 2.0])
        self.assertEqual(frame["fold"].tolist(), [2, 2])
        with self.assertRaises(pd.errors.MergeError):
            tp.assemble_frame(features, pd.concat([context, context]))


if __name__ == "__main__":
    unittest.main()
