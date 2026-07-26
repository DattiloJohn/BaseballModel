"""Tests for src.data_pipeline.add_sp_rest_days.

Synthetic games with hand-checkable dates. Covers: rest measured across a
pitcher's home *and* away starts (continuous timeline), the within-season reset
(season openers are NaN, not an offseason-length gap), the home−away diff, and
no row fan-out on the merge.
"""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_pipeline import add_sp_rest_days  # noqa: E402


def _games():
    # Pitcher 100: home G1 (2023-04-01), away G3 (2023-04-06, +5), home G5
    #              (2023-04-10, +4), home G4 (2024-04-01, new season -> NaN).
    # Pitcher 200: away G1 (2023-04-01), home G2 (2023-04-05, +4), away G5
    #              (2023-04-10, +5).
    rows = [
        {"game_id": 1, "game_date": "2023-04-01", "homeSP_ID": 100, "awaySP_ID": 200},
        {"game_id": 2, "game_date": "2023-04-05", "homeSP_ID": 200, "awaySP_ID": 300},
        {"game_id": 3, "game_date": "2023-04-06", "homeSP_ID": 400, "awaySP_ID": 100},
        {"game_id": 5, "game_date": "2023-04-10", "homeSP_ID": 100, "awaySP_ID": 200},
        {"game_id": 4, "game_date": "2024-04-01", "homeSP_ID": 100, "awaySP_ID": 500},
    ]
    return pd.DataFrame(rows)


class TestSpRestDays(unittest.TestCase):
    def setUp(self):
        raw = _games()
        out = add_sp_rest_days(raw[["game_id"]].copy(), raw)
        self.byid = {r["game_id"]: r for _, r in out.iterrows()}

    def test_no_fanout(self):
        self.assertEqual(len(self.byid), 5)

    def test_season_openers_are_nan(self):
        # First start of a season for each pitcher -> no prior game -> NaN.
        self.assertTrue(pd.isna(self.byid[1]["home_sp_rest_days"]))  # P100 opener
        self.assertTrue(pd.isna(self.byid[1]["away_sp_rest_days"]))  # P200 opener
        self.assertTrue(pd.isna(self.byid[4]["home_sp_rest_days"]))  # P100 new season

    def test_rest_spans_home_and_away_starts(self):
        # P100: Apr01 (home) -> Apr06 (away) = 5 days.
        self.assertEqual(self.byid[3]["away_sp_rest_days"], 5)
        # P200: Apr01 (away) -> Apr05 (home) = 4 days.
        self.assertEqual(self.byid[2]["home_sp_rest_days"], 4)

    def test_diff_when_both_sides_have_prior_start(self):
        # G5: P100 Apr06->Apr10 = 4; P200 Apr05->Apr10 = 5; diff = 4 - 5 = -1.
        self.assertEqual(self.byid[5]["home_sp_rest_days"], 4)
        self.assertEqual(self.byid[5]["away_sp_rest_days"], 5)
        self.assertEqual(self.byid[5]["sp_rest_days_diff"], -1)


if __name__ == "__main__":
    unittest.main()
