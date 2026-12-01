"""Tests for src/players/pitch_usage.py on hand-made pitches."""

from __future__ import annotations

import unittest
from typing import Any

import duckdb
import pandas as pd

from src.players import pitch_usage as pu


def pitches(rows: list[tuple[int, str | None, str, float | None, int]]) -> pd.DataFrame:
    """``(pitcher, pitch type, batter side, run value, how many)`` as pitches of 2026."""
    expanded = [
        {
            "game_date": "2026-05-01",
            "pitcher": pitcher,
            "pitch_type": pitch_type,
            "stand": side,
            "delta_pitcher_run_exp": runs,
        }
        for pitcher, pitch_type, side, runs, count in rows
        for _ in range(count)
    ]
    return pd.DataFrame(expanded)


def build(rows: list[tuple[int, str | None, str, float | None, int]]) -> pd.DataFrame:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    connection.register("frame", pitches(rows))
    connection.execute(
        "CREATE TABLE silver.pitches AS SELECT CAST(game_date AS DATE) AS game_date, pitcher, "
        "CAST(pitch_type AS VARCHAR) AS pitch_type, stand, "
        "CAST(delta_pitcher_run_exp AS DOUBLE) AS delta_pitcher_run_exp FROM frame"
    )
    return connection.execute(pu.pitch_usage_sql()).df()


def cell(table: pd.DataFrame, pitch_type: str, side: str, player: int = 1) -> pd.Series[Any]:
    found = table[
        (table["player_id"] == player)
        & (table["pitch_type"] == pitch_type)
        & (table["batter_side"] == side)
    ]
    assert len(found) == 1
    return found.iloc[0]


class TestPitchUsage(unittest.TestCase):
    def setUp(self) -> None:
        self.table = build(
            [
                # 400 counted pitches: 160 to left-handed batters, 240 to right-handed
                (1, "FF", "L", 0.05, 60),
                (1, "FF", "R", -0.02, 137),
                (1, "KC", "L", 0.0, 60),
                (1, "CS", "L", 0.0, 20),
                (1, "CU", "R", 0.015, 100),
                (1, "SL", "L", -1.26 / 19, 19),
                (1, "SL", "R", -0.4, 1),
                (1, "CH", "L", 0.3, 1),  # 0.25% of all pitches: not listed
                (1, "FS", "R", 0.2, 2),  # exactly 0.5%: listed
                (1, "PO", "R", 0.0, 3),  # pitchouts and unknown types count nowhere
                (1, "UN", "L", 2.0, 2),
                (1, None, "L", 5.0, 4),  # no pitch type: not counted either
            ]
        )

    def test_curves_merge_and_types_are_ordered_by_overall_use(self) -> None:
        ordered = self.table.drop_duplicates("pitch_type").sort_values("pitch_order")
        self.assertEqual(ordered["pitch_type"].tolist()[:2], ["FF", "CU"])
        self.assertNotIn("KC", ordered["pitch_type"].tolist())
        curve = cell(self.table, "CU", "L")
        self.assertEqual((curve["pitches"], curve["type_pitches"]), (80, 180))
        self.assertEqual(curve["pitch_name"], "Curve")

    def test_usage_is_over_every_typed_pitch_to_that_side(self) -> None:
        left, right = cell(self.table, "FF", "L"), cell(self.table, "FF", "R")
        self.assertEqual((left["side_pitches"], right["side_pitches"]), (160, 240))
        self.assertAlmostEqual(left["usage"], 37.5)  # the unlisted change stays underneath
        self.assertEqual(left["usage_display"], "38%")
        self.assertEqual(right["usage_display"], "57%")
        sums = self.table.groupby("batter_side")["usage"].sum()
        self.assertAlmostEqual(float(sums["L"]), 100.0)
        self.assertAlmostEqual(float(sums["R"]), 100.0)

    def test_tiny_and_absent_usage_print_as_savant_does(self) -> None:
        self.assertEqual(cell(self.table, "SL", "R")["usage_display"], "<1%")  # 1 of 240
        self.assertEqual(cell(self.table, "CH", "L")["usage_display"], "1%")  # 1 of 160
        absent = cell(self.table, "CH", "R")
        self.assertEqual((absent["usage_display"], absent["run_value_display"]), ("0%", "0"))

    def test_run_values_add_unrounded_and_print_signed(self) -> None:
        self.assertEqual(cell(self.table, "FF", "L")["run_value_display"], "+3")
        self.assertEqual(cell(self.table, "FF", "R")["run_value_display"], "-3")
        slider = cell(self.table, "SL", "L")
        self.assertAlmostEqual(slider["run_value"], -1.26)
        self.assertEqual(slider["run_value_display"], "-1")
        self.assertEqual(cell(self.table, "SL", "R")["run_value_display"], "0")  # -0.4

    def test_only_types_thrown_often_enough_are_listed(self) -> None:
        listed = set(self.table.loc[self.table["listed"], "pitch_type"])
        self.assertEqual(listed, {"FF", "CU", "SL", "FS"})  # not the 0.25% change

    def test_pitchouts_and_unknown_types_count_nowhere(self) -> None:
        self.assertFalse({"PO", "UN"} & set(self.table["pitch_type"]))
        self.assertEqual(set(self.table["season_pitches"]), {400})

    def test_a_side_never_faced_has_rows_without_usage(self) -> None:
        table = build([(2, "SI", "R", 0.1, 10)])
        left = cell(table, "SI", "L", player=2)
        self.assertEqual((left["side_pitches"], left["usage_display"]), (0, "0%"))
        self.assertTrue(pd.isna(left["usage"]))


if __name__ == "__main__":
    unittest.main()
