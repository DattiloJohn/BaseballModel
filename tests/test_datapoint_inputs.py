"""Tests for src/modeling/datapoint_inputs.py on hand-made family tables."""

from __future__ import annotations

import unittest
from unittest import mock

import duckdb
import pandas as pd

from src.features import datapoint_common as dc
from src.modeling import datapoint_inputs as di

SPEC = dc.FamilySpec(
    name="demo", table="gold.demo", builder_command="x", items={1: ("rest",), 2: ("night",)},
    side_columns=("rest",), game_columns=("night",),
)  # fmt: skip


def connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("CREATE SCHEMA gold")
    con.execute(
        """CREATE TABLE gold.demo AS SELECT * FROM (VALUES
           (1, 2.0, 5.0, -3.0, 1.0), (2, 4.0, 1.0, 3.0, 0.0)) AS t(game_pk, home_rest, away_rest, rest_diff, night)"""
    )
    return con


def run(model: di.Model, frame: pd.DataFrame) -> tuple[pd.DataFrame, tuple[str, ...]]:
    with mock.patch.object(di, "load_specs", return_value={"demo": SPEC}):
        return di.add_datapoints(frame, connection(), model)


class TestAdd(unittest.TestCase):
    def games(self) -> pd.DataFrame:
        return pd.DataFrame({"gamePk": [2, 1], "x": [10.0, 20.0]}, index=[5, 7])

    def test_home_and_spread_get_differences_and_game_columns(self) -> None:
        for model in ("home", "spread"):
            merged, added = run(model, self.games())
            self.assertEqual(added, ("rest_diff", "night"))
            self.assertEqual(merged.index.tolist(), [5, 7])
            self.assertEqual(merged["rest_diff"].tolist(), [3.0, -3.0])  # game 2 then game 1

    def test_totals_gets_both_sides(self) -> None:
        merged, added = run("totals", self.games())
        self.assertEqual(added, ("home_rest", "away_rest", "night"))
        self.assertEqual(merged["home_rest"].tolist(), [4.0, 2.0])

    def test_a_column_the_frame_already_holds_is_not_added_twice(self) -> None:
        frame = self.games().assign(night=pd.Series([9.0, 9.0], index=[5, 7]))
        merged, added = run("totals", frame)
        self.assertNotIn("night", added)
        self.assertEqual(merged["night"].tolist(), [9.0, 9.0])  # the frame's own is kept
        self.assertFalse(merged.columns.duplicated().any())

    def test_strikeouts_are_oriented_to_the_starters_side(self) -> None:
        starts = pd.DataFrame(
            {"game_pk": [1, 1, 2], "is_home": [True, False, True], "x": [1.0, 2.0, 3.0]},
            index=[3, 4, 5],
        )
        merged, added = run("strikeouts", starts)
        self.assertEqual(added, ("own_rest", "opp_rest", "own_rest_diff", "night"))
        self.assertEqual(merged["own_rest"].tolist(), [2.0, 5.0, 4.0])  # home, away, home
        self.assertEqual(merged["opp_rest"].tolist(), [5.0, 2.0, 1.0])
        self.assertEqual(merged["own_rest_diff"].tolist(), [-3.0, 3.0, 3.0])
        self.assertEqual(merged.index.tolist(), [3, 4, 5])

    def test_the_frames_own_columns_and_rows_are_unchanged(self) -> None:
        frame = self.games()
        merged, _ = run("home", frame)
        self.assertEqual(merged[["gamePk", "x"]].to_dict("list"), frame.to_dict("list"))
        self.assertEqual(len(merged), len(frame))


class TestColumns(unittest.TestCase):
    def test_all_columns_in_each_style(self) -> None:
        self.assertEqual(di.all_columns([SPEC], "diff"), ("rest_diff", "night"))
        self.assertEqual(di.all_columns([SPEC], "levels"), ("home_rest", "away_rest", "night"))

    def test_every_model_has_a_style(self) -> None:
        self.assertEqual(set(di.STYLES), {"home", "totals", "spread", "strikeouts"})


if __name__ == "__main__":
    unittest.main()
