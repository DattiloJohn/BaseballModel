"""Leakage regression tests for the rolling-feature builder.

These run on small synthetic frames (no CSVs, no heavy deps) so they are fast
and deterministic. They guard the core no-lookahead invariant: a team's rolling
feature for game N may only use games strictly before N.
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import functions as fn  # noqa: E402


def _toy_games():
    """Two teams, 4 games each, strictly increasing dates."""
    rows = []
    for team in ("A", "B"):
        for i in range(4):
            rows.append({
                "team_name": team,
                "game_date": pd.Timestamp("2021-04-01") + pd.Timedelta(days=i),
                "stat": float(i + 1) * (1 if team == "A" else 10),
            })
    return pd.DataFrame(rows)


class TestRollingLagNoLeakage(unittest.TestCase):
    def setUp(self):
        self.df = _toy_games()
        self.out = fn.add_team_rolling_average_with_lag(
            self.df, team_col="team_name", window_size=3,
            columns=["stat"], lag=1, suffix="_roll",
        )

    def test_first_game_per_team_is_nan(self):
        # With lag=1 the first game for each team cannot have a prior value.
        # (groupby.first() skips NaN, so take the first row per team positionally.)
        ordered = self.out.sort_values(["team_name", "game_date"])
        first_rows = ordered.groupby("team_name").head(1)
        self.assertTrue(first_rows["stat_roll"].isna().all())

    def test_value_uses_only_prior_games(self):
        # Team A stats are 1,2,3,4 on consecutive days. The rolling(window=3)
        # mean lagged by 1 for game 4 must be mean(1,2,3) = 2.0, never including 4.
        a = self.out[self.out["team_name"] == "A"].sort_values("game_date").reset_index(drop=True)
        self.assertTrue(np.isnan(a.loc[0, "stat_roll"]))
        self.assertAlmostEqual(a.loc[1, "stat_roll"], 1.0)          # mean(1)
        self.assertAlmostEqual(a.loc[2, "stat_roll"], 1.5)          # mean(1,2)
        self.assertAlmostEqual(a.loc[3, "stat_roll"], 2.0)          # mean(1,2,3)

    def test_no_cross_team_bleed(self):
        # Team B values (10,20,30,40) must never leak into team A's rolling stat.
        a = self.out[self.out["team_name"] == "A"]["stat_roll"].dropna()
        self.assertTrue((a < 5).all())


class TestMergeFanoutGuard(unittest.TestCase):
    def test_duplicate_key_would_fan_out(self):
        # Sanity check that a duplicated merge key inflates row count — this is
        # exactly what the pipeline's row-count assertions defend against.
        left = pd.DataFrame({"game_id": [1, 2], "v": [10, 20]})
        right = pd.DataFrame({"game_id": [1, 1], "w": [100, 101]})  # dup key
        merged = left.merge(right, on="game_id", how="left")
        self.assertGreater(len(merged), len(left))  # fan-out happened


if __name__ == "__main__":
    unittest.main()
