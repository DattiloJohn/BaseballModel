"""Tests for gold.bullpen_game_stats (src/players/player_features.build_bullpen_game_stats).

Covers the team-minus-starter bullpen line, the as-of rolling with the minimum-innings
guard, and the FIP formula with the season FIP constant.
"""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.players import player_features as pf
from tests.support import create_game_spine, create_table, query_int


def _box_scores() -> pd.DataFrame:
    """Team 1 (home) bullpen line per game = team pitching minus starter.

    G1: IP 6, K 6, BB 1, HR 0, H 3 · G2: IP 6, K 4, BB 2, HR 1, H 4 · G3: IP 5, K 4, BB 0, HR 0, H 2
    """
    rows: list[dict[str, object]] = [
        {
            "game_pk": 1,
            "homePitchingIP": 9.0,
            "homePitchingK": 16,
            "homePitchingBB": 6,
            "homePitchingHR": 0,
            "homePitchingH": 5,
            "homeSP_IP": 3.0,
            "homeSP_K": 10,
            "homeSP_BB": 5,
            "homeSP_HR": 0,
            "homeSP_H": 2,
        },
        {
            "game_pk": 2,
            "homePitchingIP": 9.0,
            "homePitchingK": 12,
            "homePitchingBB": 5,
            "homePitchingHR": 2,
            "homePitchingH": 8,
            "homeSP_IP": 3.0,
            "homeSP_K": 8,
            "homeSP_BB": 3,
            "homeSP_HR": 1,
            "homeSP_H": 4,
        },
        {
            "game_pk": 3,
            "homePitchingIP": 9.0,
            "homePitchingK": 10,
            "homePitchingBB": 4,
            "homePitchingHR": 1,
            "homePitchingH": 7,
            "homeSP_IP": 4.0,
            "homeSP_K": 6,
            "homeSP_BB": 4,
            "homeSP_HR": 1,
            "homeSP_H": 5,
        },
    ]
    for row in rows:  # away side (team 2): valid numbers so its rows build; not asserted on
        row.update(
            {
                "awayPitchingIP": 9.0,
                "awayPitchingK": 8,
                "awayPitchingBB": 3,
                "awayPitchingHR": 1,
                "awayPitchingH": 7,
                "awaySP_IP": 5.0,
                "awaySP_K": 4,
                "awaySP_BB": 1,
                "awaySP_HR": 1,
                "awaySP_H": 4,
            }
        )
    return pd.DataFrame(rows)


class TestBullpenGameStats(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        team_games = [
            {
                "game_pk": game_pk,
                "local_date": date,
                "season": 2023,
                "team_id": team_id,
                "is_home": team_id == 1,
            }
            for game_pk, date in [(1, "2023-04-01"), (2, "2023-04-02"), (3, "2023-04-03")]
            for team_id in (1, 2)
        ]
        create_table(self.connection, "silver.team_game", pd.DataFrame(team_games))
        create_table(self.connection, "silver.game_boxscore", _box_scores())
        create_game_spine(
            self.connection,
            pd.DataFrame(team_games).assign(game_date=lambda frame: frame["local_date"]),
        )
        pf.build_bullpen_game_stats(self.connection)
        rows = self.connection.execute(
            "SELECT game_pk, bp_ip_std, bp_fip FROM gold.bullpen_game_stats WHERE team_id=1 ORDER BY game_pk"
        ).fetchall()
        self.row_by_game = {row[0]: row for row in rows}

    def tearDown(self) -> None:
        self.connection.close()

    def test_first_game_is_null(self) -> None:
        self.assertIsNone(self.row_by_game[1][1])
        self.assertIsNone(self.row_by_game[1][2])

    def test_thin_sample_fip_is_guarded_null(self) -> None:
        # Game 2 sees only game 1: 6 IP < the 10 IP minimum -> FIP NULL, innings still shown.
        self.assertAlmostEqual(self.row_by_game[2][1], 6.0, places=1)
        self.assertIsNone(self.row_by_game[2][2])

    def test_fip_populates_and_matches_the_formula(self) -> None:
        # Game 3 sees G1+G2: IP 12, K 10, BB 3, HR 1
        expected = (13 * 1 + 3 * 3 - 2 * 10) / 12 + pf.LEAGUE_SEASON_CONSTANTS[2023].fip_constant
        self.assertAlmostEqual(self.row_by_game[3][1], 12.0, places=1)
        self.assertAlmostEqual(self.row_by_game[3][2], round(expected, 3), places=2)

    def test_grain_is_team_game(self) -> None:
        duplicates = query_int(
            self.connection,
            "SELECT count(*) FROM (SELECT team_id, game_pk FROM gold.bullpen_game_stats GROUP BY 1,2 "
            "HAVING count(*)>1)",
        )
        self.assertEqual(duplicates, 0)

    def test_no_negative_bullpen_innings(self) -> None:
        negative = query_int(
            self.connection, "SELECT count(*) FROM gold.bullpen_game_stats WHERE bp_ip_std < 0"
        )
        self.assertEqual(negative, 0)


class TestBullpenWindowsFollowFirstPitch(unittest.TestCase):
    """A doubleheader whose early game (13:05) is game 2 and whose late game (19:05) is game 1.

    Ordered by ``game_pk`` the late game would come first and see nothing, and the early game
    would see relief innings that had not been pitched yet.
    """

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        team_games = [
            {
                "game_pk": game_pk,
                "local_date": "2023-04-01",
                "season": 2023,
                "team_id": team_id,
                "is_home": team_id == 1,
            }
            for game_pk in (1, 2)
            for team_id in (1, 2)
        ]
        create_table(self.connection, "silver.team_game", pd.DataFrame(team_games))
        create_table(self.connection, "silver.game_boxscore", _box_scores())
        create_game_spine(
            self.connection,
            pd.DataFrame(
                {"game_pk": [2, 1], "game_date": ["2023-04-01 13:05:00", "2023-04-01 19:05:00"]}
            ),
        )
        pf.build_bullpen_game_stats(self.connection)
        rows = self.connection.execute(
            "SELECT game_pk, bp_ip_std FROM gold.bullpen_game_stats WHERE team_id=1"
        ).fetchall()
        self.innings_before = {row[0]: row[1] for row in rows}

    def tearDown(self) -> None:
        self.connection.close()

    def test_the_early_game_has_no_earlier_relief_innings(self) -> None:
        self.assertIsNone(self.innings_before[2])

    def test_the_late_game_sees_the_early_games_relief_innings(self) -> None:
        # game 2's relief line: 9 team innings minus the starter's 3
        self.assertAlmostEqual(self.innings_before[1], 6.0, places=1)


if __name__ == "__main__":
    unittest.main()
