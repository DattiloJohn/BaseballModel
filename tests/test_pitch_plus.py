"""Tests for src/pitch_plus (Stuff+ / Location+).

Synthetic in-memory DuckDB, hand-checkable arithmetic — no warehouse, no
LightGBM. Three concerns are covered independently:

  * the leakage-safe rolling SQL (``build_pitcher_rolling_plus_metrics``): values
    equal a manual rolling mean, the first start is NULL, windows reset by season
    while career spans them, and the grain has no duplicates;
  * the per-pitch feature SQL (``_pitch_feature_sql``): handedness mirroring and
    the fastball-difference reference;
  * the pipeline join (``data_pipeline.add_sp_plus``): correct home/away mapping,
    diffs, and no row fan-out.
"""
import os
import sys
import unittest

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import pitch_plus as pp          # noqa: E402
from src import data_pipeline as dp        # noqa: E402


def _game_plus():
    """gold.pitcher_game_plus for one starter across two seasons + a second SP.

    Pitcher 1: 2021 stuff_plus [100,110,120,130]; 2022 [200,210].
    Pitcher 2: 2021 a single start (only-ever start → all rolling NULL).
    """
    rows = []
    p1_2021 = [100.0, 110.0, 120.0, 130.0]
    for i, v in enumerate(p1_2021):
        rows.append(dict(pitcher_id=1, game_pk=100 + i,
                         game_date=pd.Timestamp("2021-04-01") + pd.Timedelta(days=i),
                         season=2021, is_home=True, stuff_plus=v, location_plus=v - 5,
                         pitches=90))
    for i, v in enumerate([200.0, 210.0]):
        rows.append(dict(pitcher_id=1, game_pk=200 + i,
                         game_date=pd.Timestamp("2022-04-01") + pd.Timedelta(days=i),
                         season=2022, is_home=True, stuff_plus=v, location_plus=v - 5,
                         pitches=90))
    rows.append(dict(pitcher_id=2, game_pk=300, game_date=pd.Timestamp("2021-04-01"),
                     season=2021, is_home=False, stuff_plus=50.0, location_plus=45.0,
                     pitches=90))
    return pd.DataFrame(rows)


class TestRollingPlus(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA gold")
        self.con.register("_gp", _game_plus())
        self.con.execute("CREATE TABLE gold.pitcher_game_plus AS SELECT * FROM _gp")
        pp.build_pitcher_rolling_plus_metrics(self.con)
        self.r = self.con.execute(
            "SELECT * FROM gold.pitcher_rolling_plus_metrics "
            "ORDER BY pitcher_id, season, game_date, game_pk").df()

    def tearDown(self):
        self.con.close()

    def _p1(self):
        return self.r[self.r.pitcher_id == 1].reset_index(drop=True)

    def test_first_career_start_all_null(self):
        # A starter's very first start has no prior data → every rolling col NULL.
        first = self._p1().iloc[0]
        for c in ("rolling_stuff_plus_3", "rolling_stuff_plus_5", "rolling_stuff_plus_10",
                  "rolling_stuff_plus_season", "rolling_stuff_plus_career"):
            self.assertTrue(pd.isna(first[c]), c)

    def test_rolling_matches_manual(self):
        p1 = self._p1()
        # start idx 1: only prior is 100
        self.assertAlmostEqual(p1.loc[1, "rolling_stuff_plus_3"], 100.0)
        self.assertAlmostEqual(p1.loc[1, "rolling_stuff_plus_season"], 100.0)
        # idx 2: prior 100,110
        self.assertAlmostEqual(p1.loc[2, "rolling_stuff_plus_3"], 105.0)
        # idx 3: last-3 prior = 100,110,120 (current 130 excluded)
        self.assertAlmostEqual(p1.loc[3, "rolling_stuff_plus_3"], 110.0)
        self.assertAlmostEqual(p1.loc[3, "rolling_stuff_plus_season"], 110.0)
        # location_plus tracks the same window shifted by -5
        self.assertAlmostEqual(p1.loc[3, "rolling_location_plus_3"], 105.0)

    def test_current_start_never_in_its_own_window(self):
        # The max prior stuff_plus for the last 2021 start (value 130) is 120;
        # if 130 leaked in, the season mean would exceed 120.
        p1 = self._p1()
        self.assertLess(p1.loc[3, "rolling_stuff_plus_season"], 130.0)

    def test_season_reset_and_career_span(self):
        p1 = self._p1()
        # first 2022 start (idx 4): season-to-date resets to NULL …
        self.assertTrue(pd.isna(p1.loc[4, "rolling_stuff_plus_season"]))
        self.assertTrue(pd.isna(p1.loc[4, "rolling_stuff_plus_3"]))
        # … but career spans seasons: mean(100,110,120,130) = 115
        self.assertAlmostEqual(p1.loc[4, "rolling_stuff_plus_career"], 115.0)
        # second 2022 start (idx 5): career = mean(100,110,120,130,200) = 132
        self.assertAlmostEqual(p1.loc[5, "rolling_stuff_plus_career"], 132.0)
        self.assertAlmostEqual(p1.loc[5, "rolling_stuff_plus_season"], 200.0)

    def test_no_duplicate_grain(self):
        dup = self.con.execute(
            "SELECT count(*) FROM (SELECT pitcher_id, game_pk "
            "FROM gold.pitcher_rolling_plus_metrics GROUP BY 1,2 HAVING count(*)>1)"
        ).fetchone()[0]
        self.assertEqual(dup, 0)

    def test_single_start_pitcher_all_null(self):
        p2 = self.r[self.r.pitcher_id == 2]
        self.assertEqual(len(p2), 1)
        self.assertTrue(pd.isna(p2.iloc[0]["rolling_stuff_plus_career"]))


def _pitches():
    """Two pitches: one RHP four-seam, one LHP changeup, both with a fastball ref."""
    base = dict(game_pk=1, balls=1, strikes=2, delta_run_exp=-0.1,
                release_spin_rate=2200.0, release_extension=6.0,
                release_pos_z=6.0, sz_top=3.4, sz_bot=1.6)
    rows = [
        # RHP: two four-seamers (the fastball reference) + the graded four-seamer
        dict(pitcher=10, p_throws="R", stand="R", pitch_type="FF", release_speed=95.0,
             pfx_x=8.0, pfx_z=15.0, release_pos_x=-2.0, plate_x=0.5, plate_z=2.5, **base),
        dict(pitcher=10, p_throws="R", stand="R", pitch_type="FF", release_speed=97.0,
             pfx_x=10.0, pfx_z=17.0, release_pos_x=-2.0, plate_x=0.5, plate_z=2.5, **base),
        # LHP: a fastball ref + a changeup we inspect (mirrored)
        dict(pitcher=20, p_throws="L", stand="L", pitch_type="SI", release_speed=93.0,
             pfx_x=-10.0, pfx_z=8.0, release_pos_x=2.0, plate_x=-0.4, plate_z=2.0, **base),
        dict(pitcher=20, p_throws="L", stand="L", pitch_type="CH", release_speed=85.0,
             pfx_x=-14.0, pfx_z=4.0, release_pos_x=2.0, plate_x=-0.4, plate_z=2.0, **base),
    ]
    df = pd.DataFrame(rows)
    df["game_year"] = 2021
    return df


class TestPitchFeatureSQL(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA silver")
        self.con.register("_p", _pitches())
        self.con.execute("CREATE TABLE silver.pitches AS SELECT * FROM _p")
        self.f = self.con.execute(pp._pitch_feature_sql()).df()

    def tearDown(self):
        self.con.close()

    def test_handedness_mirror_movement(self):
        # RHP FF pfx_x=+10 stays +10 (arm-side); LHP CH pfx_x=-14 mirrors to +14.
        rhp = self.f[(self.f.pitch_type == "FF") & (self.f.velo == 97.0)].iloc[0]
        lhp = self.f[self.f.pitch_type == "CH"].iloc[0]
        self.assertAlmostEqual(rhp["pfx_x_adj"], 10.0)
        self.assertAlmostEqual(lhp["pfx_x_adj"], 14.0)

    def test_batter_stand_mirror_plate_x(self):
        # LHB plate_x=-0.4 mirrors to +0.4 so inside/outside is symmetric.
        lhp = self.f[self.f.pitch_type == "CH"].iloc[0]
        self.assertAlmostEqual(lhp["plate_x_adj"], 0.4)

    def test_velo_diff_off_fastball(self):
        # LHP CH velo 85 vs fastball (SI) ref 93 → -8.
        lhp = self.f[self.f.pitch_type == "CH"].iloc[0]
        self.assertAlmostEqual(lhp["velo_diff_fb"], -8.0, places=4)
        # RHP FF vs its own fastball avg (96) → +1 for the 97 pitch.
        rhp = self.f[(self.f.pitch_type == "FF") & (self.f.velo == 97.0)].iloc[0]
        self.assertAlmostEqual(rhp["velo_diff_fb"], 1.0, places=4)

    def test_plate_z_normalised_to_zone(self):
        rhp = self.f[(self.f.pitch_type == "FF") & (self.f.velo == 97.0)].iloc[0]
        # (2.5 - 1.6) / (3.4 - 1.6) = 0.5
        self.assertAlmostEqual(rhp["plate_z_norm"], 0.5, places=4)


class TestAddSpPlus(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA gold")
        roll = pd.DataFrame([
            dict(pitcher_id=1, game_pk=100, game_date=pd.Timestamp("2021-04-05"),
                 season=2021, is_home=True, rolling_stuff_plus_3=110.0,
                 rolling_stuff_plus_5=110.0, rolling_stuff_plus_10=110.0,
                 rolling_stuff_plus_season=110.0, rolling_stuff_plus_career=110.0,
                 rolling_location_plus_3=105.0, rolling_location_plus_5=105.0,
                 rolling_location_plus_10=105.0, rolling_location_plus_season=105.0,
                 rolling_location_plus_career=105.0),
            dict(pitcher_id=2, game_pk=100, game_date=pd.Timestamp("2021-04-05"),
                 season=2021, is_home=False, rolling_stuff_plus_3=90.0,
                 rolling_stuff_plus_5=90.0, rolling_stuff_plus_10=90.0,
                 rolling_stuff_plus_season=90.0, rolling_stuff_plus_career=90.0,
                 rolling_location_plus_3=95.0, rolling_location_plus_5=95.0,
                 rolling_location_plus_10=95.0, rolling_location_plus_season=95.0,
                 rolling_location_plus_career=95.0),
        ])
        self.con.register("_r", roll)
        self.con.execute("CREATE TABLE gold.pitcher_rolling_plus_metrics AS SELECT * FROM _r")
        self.mlb_raw = pd.DataFrame([
            dict(game_id="g1", game_pk=100, homeSP_ID=1, awaySP_ID=2)])
        self.mlb = self.mlb_raw[["game_id"]].copy()

    def tearDown(self):
        self.con.close()

    def test_home_away_mapping_and_diff(self):
        out = dp.add_sp_plus(self.mlb.copy(), self.mlb_raw, con=self.con)
        self.assertEqual(len(out), 1)                       # no fan-out
        row = out.iloc[0]
        self.assertAlmostEqual(row["home_SP_stuff_plus_season"], 110.0)   # pitcher 1 = home
        self.assertAlmostEqual(row["away_SP_stuff_plus_season"], 90.0)    # pitcher 2 = away
        self.assertAlmostEqual(row["SP_stuff_plus_season_diff"], 20.0)    # 110 - 90
        self.assertAlmostEqual(row["SP_location_plus_career_diff"], 10.0) # 105 - 95

    def test_missing_table_is_noop(self):
        con2 = duckdb.connect(":memory:")           # no gold table at all
        try:
            out = dp.add_sp_plus(self.mlb.copy(), self.mlb_raw, con=con2)
            self.assertNotIn("home_SP_stuff_plus_season", out.columns)
            self.assertEqual(len(out), 1)
        finally:
            con2.close()


if __name__ == "__main__":
    unittest.main()
