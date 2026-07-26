"""Tests for gold.batter_game_stats (src/player_features.py).

Synthetic in-memory silver.pitches, so the exact as-of arithmetic is checkable by
hand. These are the player-grain analog of test_leakage.py: the core assertion is
that a game's features use ONLY the player's strictly-prior games (lag=1).
"""
import os
import sys
import unittest

import duckdb
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import player_features as pf  # noqa: E402


def _pa(batter, pk, date, events, woba_value, p_throws):
    """One PA-ending pitch row (woba_denom=1)."""
    return {
        "batter": batter, "game_pk": pk, "game_date": date, "game_year": 2023,
        "events": events, "woba_value": woba_value, "woba_denom": 1,
        "type": "X" if events not in ("walk", "strikeout") else ("B" if events == "walk" else "S"),
        "estimated_woba_using_speedangle": None,
        "launch_speed": None, "launch_speed_angle": None, "p_throws": p_throws,
    }


def _pitches():
    rows = [
        # Game A (pk=1): single(0.888, vsR) + out(0, vsR) -> game wOBA 0.444
        _pa(1, 1, "2023-04-01", "single", 0.888, "R"),
        _pa(1, 1, "2023-04-01", "field_out", 0.0, "R"),
        # Game B (pk=2): HR(2.101, vsL) + out(0, vsL) -> game wOBA 1.0505
        _pa(1, 2, "2023-04-02", "home_run", 2.101, "L"),
        _pa(1, 2, "2023-04-02", "field_out", 0.0, "L"),
        # Game C (pk=3): walk(0.69, vsR)
        _pa(1, 3, "2023-04-03", "walk", 0.690, "R"),
    ]
    return pd.DataFrame(rows)


class TestBatterGameStats(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        self.con.register("_p", _pitches())
        self.con.execute("CREATE TABLE silver.pitches AS SELECT * FROM _p")
        pf.build_batter_game_stats(self.con)
        self.rows = {r[0]: r for r in self.con.execute(
            "SELECT game_pk, pa_std, woba_std, woba_eb, woba_career, pa_vs_L, pa_vs_R, "
            "woba_vs_R FROM gold.batter_game_stats ORDER BY game_pk").fetchall()}

    def tearDown(self):
        self.con.close()

    def test_first_game_season_to_date_is_null(self):
        # Game A is the player's first: no prior data -> NULL season-to-date.
        pa_std, woba_std = self.rows[1][1], self.rows[1][2]
        self.assertIsNone(pa_std)
        self.assertIsNone(woba_std)

    def test_first_game_eb_falls_back_to_season_league_prior(self):
        # With no season AND no career data, EB returns the season's league wOBA
        # (2023 -> 0.318 from LEAGUE_CONSTANTS), not the flat default.
        self.assertAlmostEqual(self.rows[1][3], pf.LEAGUE_CONSTANTS[2023][0], places=4)

    def test_second_game_uses_only_first_game(self):
        # Game B sees only Game A: pa_std=2, woba_std = 0.888/2 = 0.444 (lag=1).
        self.assertEqual(self.rows[2][1], 2)
        self.assertAlmostEqual(self.rows[2][2], 0.444, places=3)

    def test_third_game_accumulates_prior_two(self):
        # Game C sees A+B: pa_std=4, woba_std = (0.888+2.101)/4 = 0.7473.
        self.assertEqual(self.rows[3][1], 4)
        self.assertAlmostEqual(self.rows[3][2], 0.7473, places=3)

    def test_platoon_splits_are_as_of_and_correct(self):
        # By Game C: vsR = Game A (2 PA), vsL = Game B (2 PA); woba_vs_R = 0.888/2.
        pa_vs_L, pa_vs_R, woba_vs_R = self.rows[3][5], self.rows[3][6], self.rows[3][7]
        self.assertEqual(pa_vs_L, 2)
        self.assertEqual(pa_vs_R, 2)
        self.assertAlmostEqual(woba_vs_R, 0.444, places=3)

    def test_career_prior_spans_but_lags(self):
        # Single synthetic season, so career == season-to-date here: Game B career
        # wOBA uses only Game A.
        woba_career_B = self.con.execute(
            "SELECT woba_career FROM gold.batter_game_stats WHERE game_pk=2").fetchone()[0]
        self.assertAlmostEqual(woba_career_B, 0.444, places=3)


def _sp_boxscore():
    """3 games for starter 100 (home). IP/K/BB/HR chosen for a hand-checkable FIP."""
    return pd.DataFrame([
        {"game_pk": 1, "homeSP_ID": 100, "homeSP_IP": 6.0, "homeSP_K": 6, "homeSP_BB": 1,
         "homeSP_HR": 0, "homeSP_H": 4, "homeSP_ER": 1, "homeSP_PC": 95, "homeSP_STR": 62,
         "awaySP_ID": 200, "awaySP_IP": 5.0, "awaySP_K": 3, "awaySP_BB": 2, "awaySP_HR": 1,
         "awaySP_H": 6, "awaySP_ER": 3, "awaySP_PC": 88, "awaySP_STR": 55},
        {"game_pk": 2, "homeSP_ID": 100, "homeSP_IP": 7.0, "homeSP_K": 8, "homeSP_BB": 0,
         "homeSP_HR": 2, "homeSP_H": 5, "homeSP_ER": 2, "homeSP_PC": 100, "homeSP_STR": 68,
         "awaySP_ID": 200, "awaySP_IP": 6.0, "awaySP_K": 5, "awaySP_BB": 1, "awaySP_HR": 0,
         "awaySP_H": 4, "awaySP_ER": 1, "awaySP_PC": 90, "awaySP_STR": 60},
        {"game_pk": 3, "homeSP_ID": 100, "homeSP_IP": 5.0, "homeSP_K": 4, "homeSP_BB": 3,
         "homeSP_HR": 1, "homeSP_H": 7, "homeSP_ER": 4, "homeSP_PC": 92, "homeSP_STR": 54,
         "awaySP_ID": 200, "awaySP_IP": 6.0, "awaySP_K": 6, "awaySP_BB": 1, "awaySP_HR": 1,
         "awaySP_H": 5, "awaySP_ER": 2, "awaySP_PC": 94, "awaySP_STR": 61},
    ])


class TestPitcherGameStats(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        games = pd.DataFrame([
            {"game_pk": 1, "local_date": "2023-04-01", "season": 2023},
            {"game_pk": 2, "local_date": "2023-04-07", "season": 2023},
            {"game_pk": 3, "local_date": "2023-04-13", "season": 2023},
        ])
        # minimal silver.pitches so the Statcast CTE runs (IP-based rates don't need it)
        # bb_type must be a real string so DuckDB types the column VARCHAR (an
        # all-NULL column would be inferred INT and break the bb_type='...' compare).
        pitches = pd.DataFrame([{
            "pitcher": 100, "game_pk": 1, "description": "called_strike", "bb_type": "ground_ball",
            "type": "X", "launch_speed": 90.0, "launch_speed_angle": 3,
            "woba_denom": 1, "woba_value": 0.0, "estimated_woba_using_speedangle": 0.25,
            "stand": "R", "pitcher_days_since_prev_game": 5}])
        for name, df in [("silver.game_boxscore", _sp_boxscore()),
                         ("silver.games", games), ("silver.pitches", pitches)]:
            self.con.register("_t", df)
            self.con.execute(f"CREATE TABLE {name} AS SELECT * FROM _t")
            self.con.unregister("_t")
        pf.build_pitcher_game_stats(self.con)

    def tearDown(self):
        self.con.close()

    def test_first_start_fip_is_null(self):
        fip = self.con.execute(
            "SELECT fip_std FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=1").fetchone()[0]
        self.assertIsNone(fip)

    def test_second_start_fip_uses_only_first(self):
        # Game 1: FIP = (13*0 + 3*1 - 2*6)/6 + cFIP(2023) = -1.5 + 3.255 = 1.755
        fip = self.con.execute(
            "SELECT fip_std FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=2").fetchone()[0]
        self.assertAlmostEqual(fip, -1.5 + pf.LEAGUE_CONSTANTS[2023][1], places=2)

    def test_two_starters_per_game(self):
        n = self.con.execute(
            "SELECT count(DISTINCT mlbam_id) FROM gold.pitcher_game_stats WHERE game_pk=2").fetchone()[0]
        self.assertEqual(n, 2)

    def test_xwoba_eb_falls_back_to_prior_on_debut(self):
        # debut (no season, no career) -> season league wOBA (2023 -> 0.318)
        eb = self.con.execute(
            "SELECT xwoba_allowed_eb FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=1").fetchone()[0]
        self.assertAlmostEqual(eb, pf.LEAGUE_CONSTANTS[2023][0], places=4)

    def test_days_rest_carried_from_pitches(self):
        # days_rest is the pre-game scheduling fact from silver.pitches, used as-is.
        dr = self.con.execute(
            "SELECT days_rest FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=1").fetchone()[0]
        self.assertEqual(dr, 5)


class TestEmpiricalBayes(unittest.TestCase):
    """The pure shrinkage function (functions.empirical_bayes)."""
    def setUp(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
        import functions as fn
        self.fn = fn

    def test_zero_data_returns_prior(self):
        self.assertAlmostEqual(self.fn.empirical_bayes(0, 0, 0.317, 200), 0.317)

    def test_large_sample_approaches_observed(self):
        # 2000 PA of .400 wOBA, k=200 -> mostly observed, pulled slightly to prior.
        val = self.fn.empirical_bayes(0.400 * 2000, 2000, 0.317, 200)
        self.assertTrue(0.385 < val < 0.400)

    def test_small_sample_stays_near_prior(self):
        # 10 PA of 1.0 wOBA, k=200 -> stays close to the .317 prior, not 1.0.
        val = self.fn.empirical_bayes(1.0 * 10, 10, 0.317, 200)
        self.assertTrue(0.30 < val < 0.36)

    def test_k_must_be_positive(self):
        with self.assertRaises(ValueError):
            self.fn.empirical_bayes(1, 1, 0.3, 0)


if __name__ == "__main__":
    unittest.main()
