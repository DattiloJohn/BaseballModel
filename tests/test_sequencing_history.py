"""Tests for src/sequencing/pitcher_history.py: trailing counts that end before the game."""

from __future__ import annotations

import unittest

import pandas as pd

from src.sequencing.pitcher_history import (
    batter_count_columns,
    history_sql,
    pitcher_count_columns,
)
from src.sequencing.sequence_table import pitch_sequence_sql
from tests.sequencing_support import connection_with, pitch


def _games() -> list[dict[str, object]]:
    """Four games; the pitcher throws game_pk ff-count pitches of FF and one slider per game."""
    rows: list[dict[str, object]] = []
    for game in (1, 2, 3, 4):
        for number in range(game):
            rows.append(pitch(game, 1, number + 1, pitch_type="FF"))
        rows.append(pitch(game, 2, 1, pitch_type="SL", batter=21))
    return rows


def _history(window: int, counted: str = "TRUE") -> pd.DataFrame:
    connection = connection_with(_games())
    try:
        connection.execute(f"CREATE TABLE gold.pitch_sequence AS {pitch_sequence_sql()}")
        sql = history_sql("pitcher", pitcher_count_columns(), window, counted)
        return connection.execute(sql).df().set_index("game_pk")
    finally:
        connection.close()


class TestPitcherHistory(unittest.TestCase):
    def test_a_game_never_counts_itself_and_the_first_has_nothing(self) -> None:
        table = _history(10)
        self.assertEqual(table.loc[1, "prior_games"], 0)
        self.assertEqual(table.loc[1, "n_all_ff"], 0)

    def test_counts_are_the_sum_of_earlier_games(self) -> None:
        table = _history(10)
        self.assertEqual(table.loc[4, "n_all_ff"], 1 + 2 + 3)
        self.assertEqual(table.loc[4, "n_all_sl"], 3)
        self.assertEqual(table.loc[4, "prior_games"], 3)

    def test_the_window_is_a_number_of_games(self) -> None:
        table = _history(2)
        self.assertEqual(table.loc[4, "n_all_ff"], 2 + 3)
        self.assertEqual(table.loc[4, "prior_games"], 2)

    def test_a_game_finished_later_adds_nothing_but_keeps_its_slot(self) -> None:
        table = _history(2, counted="(game_pk <> 3)")
        self.assertEqual(table.loc[4, "n_all_ff"], 2)
        self.assertEqual(table.loc[4, "prior_games"], 1)
        self.assertEqual(table.loc[3, "n_all_ff"], 1 + 2)

    def test_transitions_count_the_previous_pitch(self) -> None:
        table = _history(10)
        # In every game after the first pitch, FF follows FF (game-1 pitches) and SL starts a PA.
        self.assertEqual(table.loc[4, "n_from_ff_to_ff"], 0 + 1 + 2)

    def test_side_and_count_group_columns_add_up(self) -> None:
        table = _history(10).iloc[-1]
        total = sum(table[f"n_all_{c}"] for c in ("ff", "sl"))
        self.assertEqual(total, sum(table[f"n_l_{c}"] + table[f"n_r_{c}"] for c in ("ff", "sl")))
        self.assertEqual(
            total,
            sum(
                table[f"n_first_{c}"]
                + table[f"n_ahead_{c}"]
                + table[f"n_even_{c}"]
                + table[f"n_behind_{c}"]
                + table[f"n_two_strikes_{c}"]
                for c in ("ff", "sl")
            ),
        )


class TestBatterHistory(unittest.TestCase):
    def test_seen_swings_and_whiffs(self) -> None:
        rows = [pitch(1, 1, 1, description="swinging_strike"), pitch(1, 1, 2, description="ball"),
                pitch(2, 1, 1, description="foul")]  # fmt: skip
        connection = connection_with(rows)
        try:
            connection.execute(f"CREATE TABLE gold.pitch_sequence AS {pitch_sequence_sql()}")
            table = (
                connection.execute(history_sql("batter", batter_count_columns(), 5, "TRUE"))
                .df()
                .set_index("game_pk")
            )
        finally:
            connection.close()
        self.assertEqual(table.loc[2, "n_seen_ff"], 2)
        self.assertEqual(table.loc[2, "n_swing_ff"], 1)
        self.assertEqual(table.loc[2, "n_whiff_ff"], 1)
        self.assertEqual(table.loc[2, "n_vs_r_ff"], 2)


if __name__ == "__main__":
    unittest.main()
