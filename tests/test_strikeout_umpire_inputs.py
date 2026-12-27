"""Tests for src/strikeouts/strikeout_umpire_inputs.py on hand-made games.

No warehouse: the SQL runs in an in-memory DuckDB on a few plate appearances; the pandas steps run
on small frames whose every value is worked out by hand.
"""

from __future__ import annotations

import math
import unittest

import duckdb
import pandas as pd

from src.strikeouts import strikeout_umpire_inputs as ui
from tests.support import cell


class TestSql(unittest.TestCase):
    def test_game_lines_count_like_the_batter_table_and_sum_batter_rates(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        connection.execute(
            """CREATE TABLE silver.games AS SELECT * FROM (VALUES
               (1, 2024, TIMESTAMP '2024-05-01 19:05:00'),
               (2, 2024, TIMESTAMP '2024-05-02 13:10:00')) AS t(game_pk, season, game_date)"""
        )
        connection.execute(
            """CREATE TABLE silver.pitches AS SELECT * FROM (VALUES
               (1, 10, 'strikeout', 1.0), (1, 11, 'strikeout_double_play', 1.0),
               (1, 12, 'walk', 1.0), (1, 13, 'intent_walk', 0.0), (1, 14, 'single', 1.0),
               (1, 10, NULL, NULL), (1, 15, 'sac_bunt', 0.0), (2, 10, 'walk', 1.0))
               AS t(game_pk, batter, events, woba_denom)"""
        )
        connection.execute(
            """CREATE TABLE gold.batter_game_stats AS SELECT * FROM (VALUES
               (1, 10, 0.30, 0.05), (1, 11, 0.20, 0.10), (1, 12, 0.25, 0.15))
               AS t(game_pk, mlbam_id, k_pct_eb, bb_pct_eb)"""
        )
        connection.execute(
            "CREATE TABLE gold.umpire_game AS SELECT 1 AS game_pk, 'abc' AS umpire_id"
        )
        rows = connection.execute(ui.game_lines_sql("g.game_pk <> 2")).df().set_index("game_pk")
        row = rows.loc[1]
        # the intentional walk and the sacrifice bunt are not plate appearances here
        self.assertEqual(
            [int(row[c]) for c in ("game_pa", "game_k", "game_bb", "rated_pa")], [4, 2, 1, 3]
        )
        self.assertAlmostEqual(float(row["rated_k"]), 0.30 + 0.20 + 0.25)
        self.assertAlmostEqual(float(row["rated_bb"]), 0.05 + 0.10 + 0.15)
        self.assertEqual(row["umpire_id"], "abc")
        self.assertTrue(bool(row["counted"]))
        second = rows.loc[2]  # finished later, no umpire row, a batter without a rate
        self.assertFalse(bool(second["counted"]))
        self.assertTrue(pd.isna(second["umpire_id"]))
        self.assertEqual((int(second["game_pa"]), int(second["rated_pa"])), (1, 0))
        connection.close()


def lines(rows: list[tuple[object, ...]]) -> pd.DataFrame:
    """(game_pk, season, day, umpire, pa, k, bb, rated_pa, rated_k, rated_bb, counted)."""
    columns = ["game_pk", "season", "day", "umpire_id", "game_pa", "game_k", "game_bb",
               "rated_pa", "rated_k", "rated_bb", "counted"]  # fmt: skip
    frame = pd.DataFrame(rows, columns=columns)
    frame["game_start"] = pd.to_datetime(frame.pop("day"), utc=True)
    return frame


class TestRates(unittest.TestCase):
    settings = ui.UmpireSettings(umpire_games=2, prior_pa=10.0, first_season_k_rate=0.2,
                                 first_season_bb_rate=0.1)  # fmt: skip

    def history(self) -> pd.DataFrame:
        return lines(
            [
                (1, 2019, "2019-06-01", "A", 80, 20, 8, 70, 14.0, 7.0, True),
                (2, 2021, "2021-06-01", "A", 70, 21, 5, 70, 14.0, 7.0, True),
                (3, 2021, "2021-06-02", "A", 75, 30, 9, 75, 15.0, 6.0, False),  # finished later
                (4, 2021, "2021-06-03", None, 76, 10, 5, 76, 15.0, 7.0, True),  # no umpire
                (5, 2021, "2021-06-04", "A", 72, 18, 6, 72, 16.0, 6.0, True),
                (6, 2021, "2021-06-05", "A", 74, 15, 7, 74, 15.0, 7.0, True),
                (7, 2021, "2021-06-06", "B", 74, 15, 7, 74, 15.0, 7.0, True),
            ]
        )

    def test_league_rates_come_from_the_season_before(self) -> None:
        unrated = self.history().assign(rated_pa=0, rated_k=0.0, rated_bb=0.0)
        expected = ui.expected_counts(unrated, self.settings)
        self.assertAlmostEqual(cell(expected, 0, "game_expected_k"), 80 * 0.2)  # first: assumed
        self.assertAlmostEqual(cell(expected, 1, "game_expected_k"), 70 * 20 / 80)  # 2019 (no 2020)
        self.assertAlmostEqual(cell(expected, 1, "game_expected_bb"), 70 * 8 / 80)
        later = pd.concat([unrated, unrated.tail(1).assign(season=2022)], ignore_index=True)
        rate = cell(ui.expected_counts(later, self.settings), 7, "game_expected_k") / 74
        self.assertAlmostEqual(
            rate, (21 + 10 + 18 + 15 + 15) / (70 + 76 + 72 + 74 + 74)
        )  # not game 3

    def test_expected_counts_fill_unrated_plate_appearances_with_the_league(self) -> None:
        expected = ui.expected_counts(self.history(), self.settings)
        self.assertAlmostEqual(cell(expected, 0, "game_expected_k"), 14.0 + 10 * 0.2)
        self.assertAlmostEqual(cell(expected, 0, "game_expected_bb"), 7.0 + 10 * 0.1)
        self.assertAlmostEqual(cell(expected, 1, "game_expected_k"), 14.0)

    def test_the_window_shrinkage_and_what_counts(self) -> None:
        out = ui.umpire_rates(self.history(), self.settings).set_index("game_pk")
        self.assertEqual(cell(out, 1, "umpire_k_above_exp"), 0.0)  # his first game: no history
        # game 5: his previous 2 plate games are 2 and 3; game 3 was finished later (nothing)
        self.assertAlmostEqual(cell(out, 5, "umpire_k_above_exp"), (21 - 14.0) / (70 + 10))
        self.assertAlmostEqual(cell(out, 5, "umpire_bb_above_exp"), (5 - 7.0) / (70 + 10))
        self.assertEqual(cell(out, 5, "umpire_prior_games"), 1.0)
        # game 6: games 3 and 5 (game 1 and 2 have left the 2-game window)
        self.assertAlmostEqual(cell(out, 6, "umpire_k_above_exp"), (18 - 16.0) / (72 + 10))
        self.assertTrue(math.isnan(cell(out, 4, "umpire_k_above_exp")))  # no umpire
        self.assertEqual(cell(out, 7, "umpire_k_above_exp"), 0.0)  # another umpire

    def test_a_game_s_own_counts_never_move_its_value(self) -> None:
        base = ui.umpire_rates(self.history(), self.settings).set_index("game_pk")
        changed = self.history()
        changed.loc[changed["game_pk"] == 5, ["game_k", "game_bb", "game_pa"]] = [60, 30, 72]
        changed.loc[changed["game_pk"] > 5, ["game_k", "game_bb"]] = [0, 0]
        again = ui.umpire_rates(changed, self.settings).set_index("game_pk")
        for column in ui.METRIC_COLUMNS:
            self.assertEqual(cell(again, 5, column), cell(base, 5, column))

    def test_a_doubleheader_is_ordered_by_first_pitch_not_game_pk(self) -> None:
        history = lines(
            [
                (9, 2021, "2021-07-01 23:05", "C", 70, 25, 5, 70, 14.0, 7.0, True),  # night game
                (10, 2021, "2021-07-01 17:05", "C", 70, 10, 5, 70, 14.0, 7.0, True),  # day game
            ]
        )
        out = ui.umpire_rates(history, self.settings).set_index("game_pk")
        self.assertEqual(cell(out, 10, "umpire_k_above_exp"), 0.0)  # played first
        self.assertAlmostEqual(cell(out, 9, "umpire_k_above_exp"), (10 - 14.0) / (70 + 10))

    def test_the_stored_time_is_the_games_table_clock_time(self) -> None:
        history = self.history()
        history["game_start"] = history["game_start"].dt.tz_localize(None)  # as silver.games
        frame = ui.build_frame(history, self.settings).set_index("game_pk")
        self.assertIsNone(frame["game_start"].dt.tz)
        self.assertEqual(frame.loc[5, "game_start"], pd.Timestamp("2021-06-04"))

    def test_the_frame_has_the_table_columns(self) -> None:
        frame = ui.build_frame(self.history(), self.settings)
        self.assertEqual(
            list(frame.columns), [*ui.KEY_COLUMNS, *ui.GAME_COLUMNS, *ui.METRIC_COLUMNS]
        )
        self.assertEqual(len(frame), 7)
