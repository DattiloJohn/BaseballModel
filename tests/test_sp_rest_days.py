"""Tests for src.features.data_pipeline.add_starter_rest_days.

Synthetic games with hand-checkable dates. Covers: rest measured across a pitcher's home
*and* away starts (continuous timeline), the within-season reset (season openers are NaN,
not an off-season-length gap), the home−away diff, and no row fan-out on the merge.
"""

from __future__ import annotations

import unittest

import pandas as pd

from src.features.data_pipeline import add_starter_rest_days


def _games() -> pd.DataFrame:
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


class TestStarterRestDays(unittest.TestCase):
    def setUp(self) -> None:
        raw_games = _games()
        features = add_starter_rest_days(raw_games[["game_id"]].copy(), raw_games)
        self.game_by_id = {row["game_id"]: row for _, row in features.iterrows()}

    def test_no_fan_out(self) -> None:
        self.assertEqual(len(self.game_by_id), 5)

    def test_season_openers_are_nan(self) -> None:
        self.assertTrue(pd.isna(self.game_by_id[1]["home_sp_rest_days"]))  # P100 opener
        self.assertTrue(pd.isna(self.game_by_id[1]["away_sp_rest_days"]))  # P200 opener
        self.assertTrue(pd.isna(self.game_by_id[4]["home_sp_rest_days"]))  # P100 new season

    def test_rest_spans_home_and_away_starts(self) -> None:
        self.assertEqual(self.game_by_id[3]["away_sp_rest_days"], 5)  # P100 Apr01 -> Apr06
        self.assertEqual(self.game_by_id[2]["home_sp_rest_days"], 4)  # P200 Apr01 -> Apr05

    def test_diff_when_both_sides_have_a_prior_start(self) -> None:
        # G5: P100 Apr06->Apr10 = 4; P200 Apr05->Apr10 = 5; diff = 4 - 5 = -1.
        self.assertEqual(self.game_by_id[5]["home_sp_rest_days"], 4)
        self.assertEqual(self.game_by_id[5]["away_sp_rest_days"], 5)
        self.assertEqual(self.game_by_id[5]["sp_rest_days_diff"], -1)


if __name__ == "__main__":
    unittest.main()
