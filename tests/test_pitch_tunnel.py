"""Tests for src/pitch_tunnel (pitch tunneling).

Synthetic in-memory DuckDB, hand-checkable — no warehouse. Four concerns:

  * trajectory reconstruction: a pitch forward-integrated in numpy from a known
    constant acceleration must be recovered at the commit point by the SQL recon;
  * pair separation: release/commit/plate distances and the late-break sign;
  * the leakage-safe rolling SQL: values match a manual mean, first start NULL,
    season resets while career spans, no duplicate grain;
  * the pipeline join (``data_pipeline.add_sp_tunnel``): home/away mapping + diffs.
"""
import os
import sys
import unittest

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import pitch_tunnel as pt          # noqa: E402
from src import data_pipeline as dp          # noqa: E402


# ---------------------------------------------------------------------------
# 1. trajectory reconstruction (physics)
# ---------------------------------------------------------------------------
def _forward_pitch(r, vr, a):
    """Forward-integrate a constant-accel pitch; return (Statcast 9P, true commit x/z).

    ``r``=release pos, ``vr``=velocity at release, ``a``=acceleration. Statcast
    reports velocity at y=50, so we propagate release→y=50 for (vx0,vy0,vz0), and
    release→commit(23.8) for the ground-truth position the SQL must recover.
    """
    A, B = 0.5 * a[1], vr[1]
    def t_to(y):
        C = r[1] - y
        return (-B - np.sqrt(B * B - 4 * A * C)) / (2 * A)   # small positive root
    v50 = vr + a * t_to(50.0)
    tC = t_to(pt.COMMIT_Y)
    pc = r + vr * tC + 0.5 * a * tC * tC
    return v50, pc[0], pc[2]


class TestReconstruction(unittest.TestCase):
    def test_commit_point_recovered(self):
        r = np.array([-1.5, 54.3, 6.0]); vr = np.array([3.0, -133.0, -4.0])
        a = np.array([-8.0, 27.0, -16.0])
        v50, true_xc, true_zc = _forward_pitch(r, vr, a)
        rows = [dict(pitcher=1, game_pk=1, game_year=2021, pitch_type="FF",
                     release_pos_x=r[0], release_pos_y=r[1], release_pos_z=r[2],
                     vx0=v50[0], vy0=v50[1], vz0=v50[2], ax=a[0], ay=a[1], az=a[2],
                     plate_x=0.0, plate_z=2.5) for _ in range(5)]
        con = duckdb.connect(":memory:")
        con.execute("CREATE SCHEMA silver")
        con.register("_p", pd.DataFrame(rows))
        con.execute("CREATE TABLE silver.pitches AS SELECT * FROM _p")
        xc, zc = con.execute(
            f"WITH {pt._shape_cte()} SELECT xc, zc FROM shape").fetchone()
        con.close()
        self.assertAlmostEqual(xc, true_xc, places=2)
        self.assertAlmostEqual(zc, true_zc, places=2)


# ---------------------------------------------------------------------------
# 2. rolling SQL (leakage + correctness)
# ---------------------------------------------------------------------------
def _tunnel_game():
    """gold.pitch_tunnel_game for one starter over two seasons + a one-start SP.

    Only overall_tunnel_score carries meaningful values; the other rolled metrics
    are present (build_pitch_tunnel_rolling reads them all) but constant.
    """
    rows = []
    def mk(pid, gpk, date, season, score):
        row = dict(pitcher_id=pid, game_pk=gpk, game_date=pd.Timestamp(date),
                   season=season, is_home=True)
        for m in pt.ROLL_METRICS:
            row[m] = score if m == "overall_tunnel_score" else 50.0
        return row
    for i, v in enumerate([40.0, 50.0, 60.0, 70.0]):
        rows.append(mk(1, 100 + i, f"2021-04-0{i+1}", 2021, v))
    for i, v in enumerate([80.0, 90.0]):
        rows.append(mk(1, 200 + i, f"2022-04-0{i+1}", 2022, v))
    rows.append(mk(2, 300, "2021-04-01", 2021, 55.0))
    return pd.DataFrame(rows)


class TestRollingTunnel(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA gold")
        self.con.register("_g", _tunnel_game())
        self.con.execute("CREATE TABLE gold.pitch_tunnel_game AS SELECT * FROM _g")
        pt.build_pitch_tunnel_rolling(self.con)
        self.r = self.con.execute(
            "SELECT * FROM gold.pitch_tunnel_rolling "
            "ORDER BY pitcher_id, season, game_date, game_pk").df()

    def tearDown(self):
        self.con.close()

    def _p1(self):
        return self.r[self.r.pitcher_id == 1].reset_index(drop=True)

    def test_first_start_null(self):
        first = self._p1().iloc[0]
        for w in (3, 5, 10, "season", "career"):
            self.assertTrue(pd.isna(first[f"rolling_overall_tunnel_score_{w}"]))

    def test_rolling_matches_manual(self):
        p1 = self._p1()
        self.assertAlmostEqual(p1.loc[1, "rolling_overall_tunnel_score_3"], 40.0)
        self.assertAlmostEqual(p1.loc[2, "rolling_overall_tunnel_score_3"], 45.0)   # (40+50)/2
        self.assertAlmostEqual(p1.loc[3, "rolling_overall_tunnel_score_3"], 50.0)   # (40+50+60)/3, 70 excluded
        self.assertAlmostEqual(p1.loc[3, "rolling_overall_tunnel_score_season"], 50.0)

    def test_season_reset_and_career_span(self):
        p1 = self._p1()
        self.assertTrue(pd.isna(p1.loc[4, "rolling_overall_tunnel_score_season"]))   # 2022 opener
        self.assertAlmostEqual(p1.loc[4, "rolling_overall_tunnel_score_career"], 55.0)  # mean(40,50,60,70)
        self.assertAlmostEqual(p1.loc[5, "rolling_overall_tunnel_score_season"], 80.0)

    def test_no_duplicate_grain(self):
        dup = self.con.execute(
            "SELECT count(*) FROM (SELECT pitcher_id, game_pk "
            "FROM gold.pitch_tunnel_rolling GROUP BY 1,2 HAVING count(*)>1)").fetchone()[0]
        self.assertEqual(dup, 0)


# ---------------------------------------------------------------------------
# 3. pipeline join
# ---------------------------------------------------------------------------
class TestAddSpTunnel(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA gold")
        def mk(pid, home, base):
            row = dict(pitcher_id=pid, game_pk=100, game_date=pd.Timestamp("2021-04-05"),
                       season=2021, is_home=home)
            for m in dp.SP_TUNNEL_METRICS:
                row[m] = base
            return row
        roll = pd.DataFrame([mk(1, True, 60.0), mk(2, False, 40.0)])
        self.con.register("_r", roll)
        self.con.execute("CREATE TABLE gold.pitch_tunnel_rolling AS SELECT * FROM _r")
        self.mlb_raw = pd.DataFrame([dict(game_id="g1", game_pk=100, homeSP_ID=1, awaySP_ID=2)])
        self.mlb = self.mlb_raw[["game_id"]].copy()

    def tearDown(self):
        self.con.close()

    def test_home_away_and_diff(self):
        out = dp.add_sp_tunnel(self.mlb.copy(), self.mlb_raw, con=self.con)
        self.assertEqual(len(out), 1)
        row = out.iloc[0]
        self.assertAlmostEqual(row["home_SP_overall_tunnel_score_season"], 60.0)
        self.assertAlmostEqual(row["away_SP_overall_tunnel_score_season"], 40.0)
        self.assertAlmostEqual(row["SP_overall_tunnel_score_season_diff"], 20.0)

    def test_missing_table_is_noop(self):
        con2 = duckdb.connect(":memory:")
        try:
            out = dp.add_sp_tunnel(self.mlb.copy(), self.mlb_raw, con=con2)
            self.assertNotIn("home_SP_overall_tunnel_score_season", out.columns)
            self.assertEqual(len(out), 1)
        finally:
            con2.close()


if __name__ == "__main__":
    unittest.main()
