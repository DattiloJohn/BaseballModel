"""Tests for gold.batter_game_stats and gold.pitcher_game_stats (src/player_features.py).

Synthetic in-memory tables keep the as-of arithmetic checkable by hand. These are the
player-grain analog of test_leakage.py: a game's features may use ONLY the player's
strictly-prior games.
"""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src import player_features as pf
from tests.support import create_table, query_float, query_int, query_value

SEASON_2023 = pf.LEAGUE_SEASON_CONSTANTS[2023]


def _plate_appearance(
    batter: int, game_pk: int, date: str, event: str, woba_value: float, pitcher_hand: str
) -> dict[str, object]:
    """One PA-ending pitch (woba_denom = 1)."""
    pitch_type = "X" if event not in ("walk", "strikeout") else ("B" if event == "walk" else "S")
    return {
        "batter": batter,
        "game_pk": game_pk,
        "game_date": date,
        "game_year": 2023,
        "events": event,
        "woba_value": woba_value,
        "woba_denom": 1,
        "type": pitch_type,
        "estimated_woba_using_speedangle": None,
        "launch_speed": None,
        "launch_speed_angle": None,
        "p_throws": pitcher_hand,
    }


def _pitches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Game 1: single (0.888, vs R) + out (vs R) -> game wOBA 0.444
            _plate_appearance(1, 1, "2023-04-01", "single", 0.888, "R"),
            _plate_appearance(1, 1, "2023-04-01", "field_out", 0.0, "R"),
            # Game 2: HR (2.101, vs L) + out (vs L)
            _plate_appearance(1, 2, "2023-04-02", "home_run", 2.101, "L"),
            _plate_appearance(1, 2, "2023-04-02", "field_out", 0.0, "L"),
            # Game 3: walk (0.69, vs R)
            _plate_appearance(1, 3, "2023-04-03", "walk", 0.690, "R"),
        ]
    )


class TestBatterGameStats(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        create_table(self.connection, "silver.pitches", _pitches())
        pf.build_batter_game_stats(self.connection)
        rows = self.connection.execute(
            "SELECT game_pk, pa_std, woba_std, woba_eb, woba_career, pa_vs_L, pa_vs_R, woba_vs_R "
            "FROM gold.batter_game_stats ORDER BY game_pk"
        ).fetchall()
        self.row_by_game = {row[0]: row for row in rows}

    def tearDown(self) -> None:
        self.connection.close()

    def test_first_game_season_to_date_is_null(self) -> None:
        self.assertIsNone(self.row_by_game[1][1])
        self.assertIsNone(self.row_by_game[1][2])

    def test_first_game_eb_falls_back_to_the_season_league_prior(self) -> None:
        # No season and no career data -> that season's league wOBA, not the flat fallback.
        self.assertAlmostEqual(self.row_by_game[1][3], SEASON_2023.league_woba, places=4)

    def test_second_game_uses_only_the_first(self) -> None:
        self.assertEqual(self.row_by_game[2][1], 2)
        self.assertAlmostEqual(self.row_by_game[2][2], 0.444, places=3)

    def test_third_game_accumulates_the_prior_two(self) -> None:
        self.assertEqual(self.row_by_game[3][1], 4)
        self.assertAlmostEqual(self.row_by_game[3][2], (0.888 + 2.101) / 4, places=3)

    def test_platoon_splits_are_as_of(self) -> None:
        # By game 3: vs R = game 1 (2 PA), vs L = game 2 (2 PA).
        self.assertEqual(self.row_by_game[3][5], 2)
        self.assertEqual(self.row_by_game[3][6], 2)
        self.assertAlmostEqual(self.row_by_game[3][7], 0.444, places=3)

    def test_career_prior_lags(self) -> None:
        career = query_float(
            self.connection, "SELECT woba_career FROM gold.batter_game_stats WHERE game_pk=2"
        )
        self.assertAlmostEqual(career, 0.444, places=3)


def _starter_box_scores() -> pd.DataFrame:
    """Three games for home starter 100, with numbers chosen for a hand-checkable FIP."""
    return pd.DataFrame(
        [
            {
                "game_pk": 1,
                "homeSP_ID": 100,
                "homeSP_IP": 6.0,
                "homeSP_K": 6,
                "homeSP_BB": 1,
                "homeSP_HR": 0,
                "homeSP_H": 4,
                "homeSP_ER": 1,
                "homeSP_PC": 95,
                "homeSP_STR": 62,
                "awaySP_ID": 200,
                "awaySP_IP": 5.0,
                "awaySP_K": 3,
                "awaySP_BB": 2,
                "awaySP_HR": 1,
                "awaySP_H": 6,
                "awaySP_ER": 3,
                "awaySP_PC": 88,
                "awaySP_STR": 55,
            },
            {
                "game_pk": 2,
                "homeSP_ID": 100,
                "homeSP_IP": 7.0,
                "homeSP_K": 8,
                "homeSP_BB": 0,
                "homeSP_HR": 2,
                "homeSP_H": 5,
                "homeSP_ER": 2,
                "homeSP_PC": 100,
                "homeSP_STR": 68,
                "awaySP_ID": 200,
                "awaySP_IP": 6.0,
                "awaySP_K": 5,
                "awaySP_BB": 1,
                "awaySP_HR": 0,
                "awaySP_H": 4,
                "awaySP_ER": 1,
                "awaySP_PC": 90,
                "awaySP_STR": 60,
            },
            {
                "game_pk": 3,
                "homeSP_ID": 100,
                "homeSP_IP": 5.0,
                "homeSP_K": 4,
                "homeSP_BB": 3,
                "homeSP_HR": 1,
                "homeSP_H": 7,
                "homeSP_ER": 4,
                "homeSP_PC": 92,
                "homeSP_STR": 54,
                "awaySP_ID": 200,
                "awaySP_IP": 6.0,
                "awaySP_K": 6,
                "awaySP_BB": 1,
                "awaySP_HR": 1,
                "awaySP_H": 5,
                "awaySP_ER": 2,
                "awaySP_PC": 94,
                "awaySP_STR": 61,
            },
        ]
    )


class TestPitcherGameStats(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        games = pd.DataFrame(
            [
                {"game_pk": 1, "local_date": "2023-04-01", "season": 2023},
                {"game_pk": 2, "local_date": "2023-04-07", "season": 2023},
                {"game_pk": 3, "local_date": "2023-04-13", "season": 2023},
            ]
        )
        # A minimal silver.pitches so the Statcast CTE runs. bb_type must be a real string
        # so DuckDB types the column VARCHAR (all-NULL would infer INT).
        pitches = pd.DataFrame(
            [
                {
                    "pitcher": 100,
                    "game_pk": 1,
                    "description": "called_strike",
                    "bb_type": "ground_ball",
                    "type": "X",
                    "launch_speed": 90.0,
                    "launch_speed_angle": 3,
                    "woba_denom": 1,
                    "woba_value": 0.0,
                    "estimated_woba_using_speedangle": 0.25,
                    "stand": "R",
                    "pitcher_days_since_prev_game": 5,
                }
            ]
        )
        create_table(self.connection, "silver.game_boxscore", _starter_box_scores())
        create_table(self.connection, "silver.games", games)
        create_table(self.connection, "silver.pitches", pitches)
        pf.build_pitcher_game_stats(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_first_start_fip_is_null(self) -> None:
        fip = query_value(
            self.connection,
            "SELECT fip_std FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=1",
        )
        self.assertIsNone(fip)

    def test_second_start_fip_uses_only_the_first(self) -> None:
        # Game 1: FIP = (13*0 + 3*1 - 2*6)/6 + FIP constant(2023) = -1.5 + constant
        fip = query_float(
            self.connection,
            "SELECT fip_std FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=2",
        )
        self.assertAlmostEqual(fip, -1.5 + SEASON_2023.fip_constant, places=2)

    def test_two_starters_per_game(self) -> None:
        starters = query_int(
            self.connection,
            "SELECT count(DISTINCT mlbam_id) FROM gold.pitcher_game_stats WHERE game_pk=2",
        )
        self.assertEqual(starters, 2)

    def test_xwoba_eb_falls_back_to_the_prior_on_debut(self) -> None:
        eb = query_float(
            self.connection,
            "SELECT xwoba_allowed_eb FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=1",
        )
        self.assertAlmostEqual(eb, SEASON_2023.league_woba, places=4)

    def test_days_rest_carried_from_pitches(self) -> None:
        days_rest = query_int(
            self.connection,
            "SELECT days_rest FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=1",
        )
        self.assertEqual(days_rest, 5)


if __name__ == "__main__":
    unittest.main()
