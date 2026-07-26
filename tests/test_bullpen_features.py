"""Tests for gold.bullpen_game_stats (src/player_features.build_bullpen_game_stats).

Synthetic in-memory DuckDB, hand-checkable arithmetic. Covers the team−starter
bullpen line, the as-of (lag=1) rolling with the minimum-innings guard, and the
FIP formula with the season cFIP.
"""
import os
import sys
import unittest

import duckdb
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import player_features as pf  # noqa: E402


def _boxscore():
    """Team-1 (home) bullpen line per game = team pitching − starter.
      G1: bp ip6 k6 bb1 hr0 h3   G2: bp ip6 k4 bb2 hr1 h4   G3: bp ip5 k4 bb0 hr0 h2
    """
    rows = [
        {"game_pk": 1, "homePitchingIP": 9.0, "homePitchingK": 16, "homePitchingBB": 6,
         "homePitchingHR": 0, "homePitchingH": 5, "homeSP_IP": 3.0, "homeSP_K": 10,
         "homeSP_BB": 5, "homeSP_HR": 0, "homeSP_H": 2},
        {"game_pk": 2, "homePitchingIP": 9.0, "homePitchingK": 12, "homePitchingBB": 5,
         "homePitchingHR": 2, "homePitchingH": 8, "homeSP_IP": 3.0, "homeSP_K": 8,
         "homeSP_BB": 3, "homeSP_HR": 1, "homeSP_H": 4},
        {"game_pk": 3, "homePitchingIP": 9.0, "homePitchingK": 10, "homePitchingBB": 4,
         "homePitchingHR": 1, "homePitchingH": 7, "homeSP_IP": 4.0, "homeSP_K": 6,
         "homeSP_BB": 4, "homeSP_HR": 1, "homeSP_H": 5},
    ]
    # away side (team 2) — valid numbers so its rows build too; not asserted on
    for r in rows:
        r.update({"awayPitchingIP": 9.0, "awayPitchingK": 8, "awayPitchingBB": 3,
                  "awayPitchingHR": 1, "awayPitchingH": 7, "awaySP_IP": 5.0,
                  "awaySP_K": 4, "awaySP_BB": 1, "awaySP_HR": 1, "awaySP_H": 4})
    return pd.DataFrame(rows)


class TestBullpenGameStats(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        tg = []
        for pk, d in [(1, "2023-04-01"), (2, "2023-04-02"), (3, "2023-04-03")]:
            tg.append({"game_pk": pk, "local_date": d, "season": 2023, "team_id": 1, "is_home": True})
            tg.append({"game_pk": pk, "local_date": d, "season": 2023, "team_id": 2, "is_home": False})
        for name, df in [("silver.team_game", pd.DataFrame(tg)),
                         ("silver.game_boxscore", _boxscore())]:
            self.con.register("_t", df)
            self.con.execute(f"CREATE TABLE {name} AS SELECT * FROM _t")
            self.con.unregister("_t")
        pf.build_bullpen_game_stats(self.con)
        self.rows = {r[0]: r for r in self.con.execute(
            "SELECT game_pk, bp_ip_std, bp_fip FROM gold.bullpen_game_stats "
            "WHERE team_id=1 ORDER BY game_pk").fetchall()}

    def tearDown(self):
        self.con.close()

    def test_first_game_is_null(self):
        # No prior game -> season-to-date IP and FIP both NULL (leakage-safe).
        self.assertIsNone(self.rows[1][1])
        self.assertIsNone(self.rows[1][2])

    def test_thin_sample_fip_is_guarded_null(self):
        # Game 2 sees only Game 1 (6 IP < MIN_BP_IP=10) -> bp_fip NULL, but bp_ip_std=6.
        self.assertAlmostEqual(self.rows[2][1], 6.0, places=1)
        self.assertIsNone(self.rows[2][2])

    def test_fip_populates_and_matches_formula(self):
        # Game 3 sees G1+G2: ip12 k10 bb3 hr1 -> FIP = (13*1+3*3-2*10)/12 + cFIP(2023)
        expected = (13 * 1 + 3 * 3 - 2 * 10) / 12 + pf.LEAGUE_CONSTANTS[2023][1]
        self.assertAlmostEqual(self.rows[3][1], 12.0, places=1)
        self.assertAlmostEqual(self.rows[3][2], round(expected, 3), places=2)

    def test_grain_is_team_game(self):
        dup = self.con.execute(
            "SELECT count(*) FROM (SELECT team_id, game_pk FROM gold.bullpen_game_stats "
            "GROUP BY 1,2 HAVING count(*)>1)").fetchone()[0]
        self.assertEqual(dup, 0)

    def test_no_negative_bullpen_ip(self):
        neg = self.con.execute(
            "SELECT count(*) FROM gold.bullpen_game_stats WHERE bp_ip_std < 0").fetchone()[0]
        self.assertEqual(neg, 0)


if __name__ == "__main__":
    unittest.main()
