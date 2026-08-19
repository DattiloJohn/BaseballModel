"""Tests for src/swing_decision (Swing Decision+ / decision quality).

Synthetic in-memory DuckDB, hand-checkable — no warehouse, no LightGBM. Covers:
  * the per-pitch feature SQL: swing/take label + in-zone flag + stance mirror;
  * the leakage-safe rolling SQL: manual means, first-game NULL, season reset, no dup;
  * the PA-weighted lineup aggregate;
  * the pipeline join (``data_pipeline.add_lineup_swing_decision``).
"""
import os
import sys
import unittest

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import swing_decision as sd          # noqa: E402
from src import data_pipeline as dp            # noqa: E402


# ---------------------------------------------------------------------------
# 1. per-pitch feature SQL
# ---------------------------------------------------------------------------
class TestPitchSQL(unittest.TestCase):
    def setUp(self):
        rows = [
            # swing, in-zone, RHB
            dict(batter=1, game_pk=1, game_date="2021-04-01", game_year=2021,
                 delta_run_exp=0.1, description="swinging_strike", pitch_type="FF",
                 p_throws="R", stand="R", plate_x=0.0, plate_z=2.5, sz_bot=1.6, sz_top=3.4,
                 balls=0, strikes=1, pfx_x=5.0, pfx_z=10.0),
            # take, out-of-zone, LHB (mirror plate_x)
            dict(batter=1, game_pk=1, game_date="2021-04-01", game_year=2021,
                 delta_run_exp=0.05, description="ball", pitch_type="SL",
                 p_throws="R", stand="L", plate_x=-1.5, plate_z=2.0, sz_bot=1.6, sz_top=3.4,
                 balls=1, strikes=1, pfx_x=-3.0, pfx_z=1.0),
            # bunt: excluded (neither swing nor take set it should be filtered out)
            dict(batter=1, game_pk=1, game_date="2021-04-01", game_year=2021,
                 delta_run_exp=0.0, description="missed_bunt", pitch_type="FF",
                 p_throws="R", stand="R", plate_x=0.0, plate_z=2.5, sz_bot=1.6, sz_top=3.4,
                 balls=0, strikes=0, pfx_x=5.0, pfx_z=10.0),
        ]
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA silver")
        self.con.register("_p", pd.DataFrame(rows))
        self.con.execute("CREATE TABLE silver.pitches AS SELECT * FROM _p")
        self.f = self.con.execute(sd._pitch_sql()).df()

    def tearDown(self):
        self.con.close()

    def test_bunt_excluded(self):
        # missed_bunt is neither a swing nor a take decision → dropped; 1 swing + 1 take
        self.assertEqual(len(self.f), 2)
        self.assertEqual(int(self.f.is_swing.sum()), 1)

    def test_zone_and_mirror(self):
        swing = self.f[self.f.is_swing].iloc[0]      # the swinging_strike, in-zone RHB
        take = self.f[~self.f.is_swing].iloc[0]       # the ball, out-of-zone LHB
        self.assertTrue(swing.in_zone)                # plate_x=0, z in [1.6,3.4]
        self.assertFalse(take.in_zone)                # |plate_x|=1.5 > 0.83
        self.assertAlmostEqual(take.plate_x_adj, 1.5, places=5)   # LHB -1.5 mirrors to +1.5


# ---------------------------------------------------------------------------
# 2. rolling SQL (leakage + correctness)
# ---------------------------------------------------------------------------
def _game_table():
    rows = []
    def mk(bid, gpk, date, season, val):
        row = dict(batter_id=bid, game_pk=gpk, game_date=pd.Timestamp(date), season=season)
        for m in sd.ROLL_METRICS:
            row[m] = val if m == "decision_quality_plus" else 100.0
        return row
    for i, v in enumerate([90.0, 100.0, 110.0, 120.0]):
        rows.append(mk(1, 100 + i, f"2021-04-0{i+1}", 2021, v))
    for i, v in enumerate([130.0, 140.0]):
        rows.append(mk(1, 200 + i, f"2022-04-0{i+1}", 2022, v))
    return pd.DataFrame(rows)


class TestRolling(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA gold")
        self.con.register("_g", _game_table())
        self.con.execute("CREATE TABLE gold.swing_decision_game AS SELECT * FROM _g")
        sd.build_swing_decision_rolling(self.con)
        self.r = self.con.execute(
            "SELECT * FROM gold.swing_decision_rolling "
            "ORDER BY batter_id, season, game_date, game_pk").df().reset_index(drop=True)

    def tearDown(self):
        self.con.close()

    def test_first_game_null(self):
        first = self.r.iloc[0]
        for w in (3, 5, 10, 25, "season", "career"):
            self.assertTrue(pd.isna(first[f"rolling_decision_quality_plus_{w}"]))

    def test_rolling_and_season_reset(self):
        r = self.r
        self.assertAlmostEqual(r.loc[2, "rolling_decision_quality_plus_3"], 95.0)   # (90+100)/2
        self.assertAlmostEqual(r.loc[3, "rolling_decision_quality_plus_3"], 100.0)  # (90+100+110)/3
        self.assertAlmostEqual(r.loc[3, "rolling_decision_quality_plus_season"], 100.0)
        # 2022 opener: season resets to NULL, career spans (mean 90,100,110,120=105)
        self.assertTrue(pd.isna(r.loc[4, "rolling_decision_quality_plus_season"]))
        self.assertAlmostEqual(r.loc[4, "rolling_decision_quality_plus_career"], 105.0)

    def test_no_dup(self):
        dup = self.con.execute(
            "SELECT count(*) FROM (SELECT batter_id, game_pk FROM gold.swing_decision_rolling "
            "GROUP BY 1,2 HAVING count(*)>1)").fetchone()[0]
        self.assertEqual(dup, 0)


# ---------------------------------------------------------------------------
# 3. PA-weighted lineup aggregate
# ---------------------------------------------------------------------------
class TestLineupAggregate(unittest.TestCase):
    """PA weighting, the thin-lineup guard, and the LEFT-JOIN side guarantee."""

    def _build(self, n_hitters, with_stats=True):
        """One home side filling slots 1..n_hitters; returns (row, con-closed)."""
        con = duckdb.connect(":memory:")
        con.execute("CREATE SCHEMA gold; CREATE SCHEMA silver")
        vals = {slot: 100.0 + slot for slot in range(1, n_hitters + 1)}   # 101..
        roll = []
        if with_stats:
            for slot in range(1, n_hitters + 1):
                row = dict(batter_id=slot, game_pk=1,
                           game_date=pd.Timestamp("2021-04-05"), season=2021)
                for m in sd.LINEUP_METRICS:
                    row[m] = vals[slot]
                roll.append(row)
        if roll:
            con.register("_r", pd.DataFrame(roll))
            con.execute("CREATE TABLE gold.swing_decision_rolling AS SELECT * FROM _r")
        else:   # empty table with the right schema
            cols = ", ".join(f"{m} DOUBLE" for m in sd.LINEUP_METRICS)
            con.execute("CREATE TABLE gold.swing_decision_rolling "
                        f"(batter_id BIGINT, game_pk BIGINT, game_date DATE, season SMALLINT, {cols})")
        # the posted lineup always has all 9 slots
        la = pd.DataFrame([dict(game_pk=1, is_home=True, season=2021,
                                batting_order=s, mlbam_id=s) for s in range(1, 10)])
        con.register("_la", la)
        con.execute("CREATE TABLE silver.lineup_actual AS SELECT * FROM _la")
        sd.build_swing_decision_lineup(con)
        row = con.execute("SELECT n_hitters, lineup_decision_quality_plus_season "
                          "FROM gold.swing_decision_lineup WHERE is_home").fetchone()
        con.close()
        return row, vals

    def test_pa_weighted_mean_above_floor(self):
        # 7 hitters == MIN_LINEUP_HITTERS -> guard passes, value is the PA-weighted mean
        n = sd.MIN_LINEUP_HITTERS
        (n_hitters, val), vals = self._build(n)
        self.assertEqual(n_hitters, n)
        w = sd.SLOT_PA_WEIGHTS
        expected = sum(vals[s] * w[s] for s in vals) / sum(w[s] for s in vals)
        self.assertAlmostEqual(val, round(expected, 1), places=1)

    def test_thin_lineup_is_nulled(self):
        # one below the floor -> NULL, not a confident average of a partial lineup
        (n_hitters, val), _ = self._build(sd.MIN_LINEUP_HITTERS - 1)
        self.assertEqual(n_hitters, sd.MIN_LINEUP_HITTERS - 1)
        self.assertIsNone(val)

    def test_side_survives_with_no_hitter_stats(self):
        # LEFT JOIN: a posted side with zero matching rolling rows still yields a row
        (n_hitters, val), _ = self._build(0, with_stats=False)
        self.assertEqual(n_hitters, 0)
        self.assertIsNone(val)


# ---------------------------------------------------------------------------
# 4. pipeline join
# ---------------------------------------------------------------------------
class TestAddLineupSD(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA gold")
        def mk(home, base):
            row = dict(game_pk=100, is_home=home, season=2021, n_hitters=9)
            for m in dp.LINEUP_SD_METRICS:   # the lineup_* output column names
                row[m] = base
            return row
        lin = pd.DataFrame([mk(True, 115.0), mk(False, 95.0)])
        self.con.register("_l", lin)
        self.con.execute("CREATE TABLE gold.swing_decision_lineup AS SELECT * FROM _l")
        self.mlb_raw = pd.DataFrame([dict(game_id="g1", game_pk=100)])
        self.mlb = self.mlb_raw[["game_id"]].copy()

    def tearDown(self):
        self.con.close()

    def test_home_away_diff(self):
        out = dp.add_lineup_swing_decision(self.mlb.copy(), self.mlb_raw, con=self.con)
        self.assertEqual(len(out), 1)
        row = out.iloc[0]
        self.assertAlmostEqual(row["home_lineup_decision_quality_plus_season"], 115.0)
        self.assertAlmostEqual(row["away_lineup_decision_quality_plus_season"], 95.0)
        self.assertAlmostEqual(row["lineup_decision_quality_plus_season_diff"], 20.0)

    def test_missing_table_is_noop(self):
        con2 = duckdb.connect(":memory:")
        try:
            out = dp.add_lineup_swing_decision(self.mlb.copy(), self.mlb_raw, con=con2)
            self.assertNotIn("home_lineup_decision_quality_plus_season", out.columns)
            self.assertEqual(len(out), 1)
        finally:
            con2.close()


if __name__ == "__main__":
    unittest.main()
