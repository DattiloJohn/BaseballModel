"""Tests for silver.lineup_actual (src/lineup_pipeline.py).

Synthetic in-memory DuckDB — no warehouse file, no network. Covers the join
(retro→game_pk→mlbam), the completeness gate (only clean 9-vs-9 games survive),
and the structural DQ invariants the feature layer depends on.
"""
import os
import sys
import unittest

import duckdb
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import lineup_pipeline as lp  # noqa: E402


def _side(gid, side, team, first_retro, positions):
    """9 lineup rows for one side. positions: list of 9 fielding positions."""
    rows = []
    for i in range(9):
        rows.append({
            "retrosheet_game_id": gid, "team_side": side, "team_code": team,
            "batting_order": i + 1, "player_id": f"{first_retro}{i:02d}",
            "player_name": f"{team} Batter {i+1}", "fielding_position": positions[i],
        })
    return rows


# AL-style positions: catcher..DH, no pitcher batting (2..10)
_AL_POS = [2, 3, 4, 5, 6, 7, 8, 9, 10]


def _fixture():
    """Two games. G1: clean 9v9 (survives). G2: one away batter unmatched in the
    xwalk (that game must drop entirely, since its away side falls to 8)."""
    lineups = []
    lineups += _side("HOU2021", "home", "HOU", "hou", _AL_POS)
    lineups += _side("HOU2021", "away", "OAK", "oak", _AL_POS)
    lineups += _side("BOS2021", "home", "BOS", "bos", _AL_POS)
    lineups += _side("BOS2021", "away", "NYA", "nya", _AL_POS)
    lineups_df = pd.DataFrame(lineups)

    # crosswalk maps both retro games to gamepks
    cw = pd.DataFrame([
        {"retrosheet_game_id": "HOU2021", "mlb_gamepk": 1001, "season": 2021,
         "home_team": "HOU", "away_team": "OAK"},
        {"retrosheet_game_id": "BOS2021", "mlb_gamepk": 1002, "season": 2021,
         "home_team": "BOS", "away_team": "NYA"},
    ])
    games = pd.DataFrame([
        {"game_pk": 1001, "local_date": "2021-04-01", "season": 2021},
        {"game_pk": 1002, "local_date": "2021-04-02", "season": 2021},
    ])
    # xwalk: every player resolves EXCEPT one NYA batter (nya04) -> drops G2 (BOS)
    all_retro = sorted(lineups_df["player_id"].unique())
    xwalk = pd.DataFrame([
        {"retro_id": r, "mlbam_id": 500000 + i}
        for i, r in enumerate(all_retro) if r != "nya04"
    ])
    return lineups_df, cw, games, xwalk


class TestLineupActual(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        lu, cw, games, xwalk = _fixture()
        self.con.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver")
        for name, df in [("bronze.retro_lineups", lu), ("silver.game_crosswalk", cw),
                         ("silver.games", games), ("silver.player_xwalk", xwalk)]:
            self.con.register("_t", df)
            self.con.execute(f"CREATE TABLE {name} AS SELECT * FROM _t")
            self.con.unregister("_t")
        lp.build_lineup_actual(self.con)

    def tearDown(self):
        self.con.close()

    def test_clean_game_survives_incomplete_drops(self):
        games = {r[0] for r in self.con.execute(
            "SELECT DISTINCT game_pk FROM silver.lineup_actual").fetchall()}
        self.assertEqual(games, {1001})  # HOU clean; BOS dropped (unmatched batter)

    def test_row_count_is_18_for_one_game(self):
        n = self.con.execute("SELECT count(*) FROM silver.lineup_actual").fetchone()[0]
        self.assertEqual(n, 18)  # 9 home + 9 away

    def test_all_dq_invariants_hold(self):
        dq = lp.dq_checks(self.con)
        for k in ("sides_not_9", "dup_slots", "dup_players", "bad_order", "null_mlbam"):
            self.assertEqual(dq[k], 0, f"{k} should be 0")

    def test_pk_grain_is_game_side_order(self):
        dup = self.con.execute(
            "SELECT count(*) FROM (SELECT game_pk, team_side, batting_order "
            "FROM silver.lineup_actual GROUP BY 1,2,3 HAVING count(*) > 1)").fetchone()[0]
        self.assertEqual(dup, 0)

    def test_is_home_flag_matches_side(self):
        bad = self.con.execute(
            "SELECT count(*) FROM silver.lineup_actual "
            "WHERE is_home <> (team_side = 'home')").fetchone()[0]
        self.assertEqual(bad, 0)


class TestLineupFeatures(unittest.TestCase):
    """platinum.lineup_features assembly: aggregation, platoon pick, matchup diff."""
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA silver; CREATE SCHEMA gold; CREATE SCHEMA platinum")
        # game 1: home batters 101-109 (wOBA .400), away batters 201-209 (.300)
        la = []
        for i in range(9):
            la.append({"game_pk": 1, "team_side": "home", "is_home": True,
                       "batting_order": i + 1, "mlbam_id": 101 + i})
            la.append({"game_pk": 1, "team_side": "away", "is_home": False,
                       "batting_order": i + 1, "mlbam_id": 201 + i})
        bgs = []
        for i in range(9):
            # home hitters: overall .400, strong vs L (.450), weaker vs R (.380)
            bgs.append({"mlbam_id": 101 + i, "game_pk": 1, "woba_eb": 0.400, "xwoba_eb": 0.400,
                        "woba_vs_L_eb": 0.450, "woba_vs_R_eb": 0.380, "pa_std": 300})
            # away hitters: overall .300, vs L .280, vs R .320
            bgs.append({"mlbam_id": 201 + i, "game_pk": 1, "woba_eb": 0.300, "xwoba_eb": 0.300,
                        "woba_vs_L_eb": 0.280, "woba_vs_R_eb": 0.320, "pa_std": 300})
        sp_cols = {c: 3.5 for c in lp._SP_COLS}
        pgs = [  # differ on fip_std so the home−away diff is non-trivial
            {"mlbam_id": 301, "game_pk": 1, "is_home": True, **{**sp_cols, "fip_std": 3.0}},
            {"mlbam_id": 302, "game_pk": 1, "is_home": False, **{**sp_cols, "fip_std": 4.5}},
        ]
        pitches = pd.DataFrame([
            {"pitcher": 301, "p_throws": "R"},   # home SP throws R
            {"pitcher": 302, "p_throws": "L"},   # away SP throws L
        ])
        bullpen = pd.DataFrame([  # home pen better (lower FIP) than away pen
            {"game_pk": 1, "is_home": True,  "bp_fip": 3.5, "bp_kbb_pct": 0.15,
             "bp_hr9": 1.0, "bp_whip": 1.20, "bp_fip_r30": 3.6},
            {"game_pk": 1, "is_home": False, "bp_fip": 4.5, "bp_kbb_pct": 0.10,
             "bp_hr9": 1.3, "bp_whip": 1.35, "bp_fip_r30": 4.6},
        ])
        for name, df in [("silver.lineup_actual", pd.DataFrame(la)),
                         ("gold.batter_game_stats", pd.DataFrame(bgs)),
                         ("gold.pitcher_game_stats", pd.DataFrame(pgs)),
                         ("gold.bullpen_game_stats", bullpen),
                         ("silver.pitches", pitches)]:
            self.con.register("_t", df)
            self.con.execute(f"CREATE TABLE {name} AS SELECT * FROM _t")
            self.con.unregister("_t")
        lp.build_lineup_features(self.con)
        self.row = self.con.execute(
            "SELECT home_lineup_woba, away_lineup_woba, lineup_woba_diff, "
            "home_lineup_woba_vs_sp, away_lineup_woba_vs_sp, net_matchup_woba, "
            "SP_fip_std_diff, bp_fip_diff "
            "FROM platinum.lineup_features").df().iloc[0]

    def tearDown(self):
        self.con.close()

    def test_pa_weighted_lineup_woba_is_constant_when_hitters_equal(self):
        # constant wOBA -> weighted average equals it, independent of slot weights
        self.assertAlmostEqual(self.row["home_lineup_woba"], 0.400, places=3)
        self.assertAlmostEqual(self.row["away_lineup_woba"], 0.300, places=3)

    def test_lineup_woba_diff(self):
        self.assertAlmostEqual(self.row["lineup_woba_diff"], 0.100, places=3)

    def test_platoon_picks_split_vs_opposing_sp_hand(self):
        # home faces away SP (throws L) -> uses woba_vs_L_eb (.450);
        # away faces home SP (throws R) -> uses woba_vs_R_eb (.320)
        self.assertAlmostEqual(self.row["home_lineup_woba_vs_sp"], 0.450, places=3)
        self.assertAlmostEqual(self.row["away_lineup_woba_vs_sp"], 0.320, places=3)

    def test_net_matchup_woba(self):
        self.assertAlmostEqual(self.row["net_matchup_woba"], 0.130, places=3)

    def test_paired_features_emit_home_minus_away_diff(self):
        # V1 convention: SP_fip_std_diff = home(3.0) − away(4.5) = −1.5
        self.assertAlmostEqual(self.row["SP_fip_std_diff"], -1.5, places=3)

    def test_bullpen_diff_emitted(self):
        # bp_fip_diff = home pen (3.5) − away pen (4.5) = −1.0
        self.assertAlmostEqual(self.row["bp_fip_diff"], -1.0, places=3)


if __name__ == "__main__":
    unittest.main()
