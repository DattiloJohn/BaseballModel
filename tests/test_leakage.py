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


class TestRollingRatioConsistency(unittest.TestCase):
    """Sum/count pairs must stay aligned when a game has nothing to measure.

    Some real games carry pitch tracking but zero batted-ball tracking (Tokyo
    Dome, Field of Dreams, Monterrey, Williamsport, plus in-park outages). SQL's
    SUM over an empty set is NULL while COUNT is 0; if that reaches the rolling
    step, pandas skips the NaN numerator but still averages the 0 denominator,
    so the window's numerator spans fewer games than its denominator and the
    ratio inflates (it produced a 268 mph "average exit velocity").
    """

    def test_nan_sum_with_zero_count_inflates_ratio(self):
        # The failure mode this guards against.
        s = pd.Series([np.nan, np.nan, 2650.0])
        c = pd.Series([0, 0, 30])
        ratio = (s.rolling(45, min_periods=1).mean()
                 / c.rolling(45, min_periods=1).mean()).iloc[-1]
        self.assertGreater(ratio, 200)  # 265 mph — physically impossible

    def test_zero_filled_sum_gives_correct_ratio(self):
        # With the sum coalesced to 0 the pair stays aligned and the mean is right.
        s = pd.Series([0.0, 0.0, 2650.0])
        c = pd.Series([0, 0, 30])
        ratio = (s.rolling(45, min_periods=1).mean()
                 / c.rolling(45, min_periods=1).mean()).iloc[-1]
        self.assertAlmostEqual(ratio, 2650.0 / 30.0)

    def test_ratio_equals_weighted_mean_across_window(self):
        # Sum/count rolling is a weighted mean, not a mean of per-game means.
        s = pd.Series([880.0, 0.0, 1770.0])
        c = pd.Series([10, 0, 20])
        ratio = (s.rolling(3, min_periods=1).mean()
                 / c.rolling(3, min_periods=1).mean()).iloc[-1]
        self.assertAlmostEqual(ratio, (880.0 + 1770.0) / 30.0)

    def test_all_zero_count_window_yields_nan_not_zero(self):
        # No tracking at all must stay unknown, never a fabricated 0.
        s = pd.Series([0.0, 0.0])
        c = pd.Series([0, 0])
        num = s.rolling(3, min_periods=1).mean()
        den = c.rolling(3, min_periods=1).mean().replace(0, np.nan)
        self.assertTrue(pd.isna((num / den).iloc[-1]))


class TestFeatureColumnContract(unittest.TestCase):
    """The serving views must expose no column describing the completed game."""

    def setUp(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from src.warehouse import SAFE_ID_COLUMNS, feature_columns
        self.feature_columns = feature_columns
        self.safe = set(SAFE_ID_COLUMNS)

    def test_raw_columns_excluded(self):
        raw = ["game_pk", "home_score", "away_score", "homeSP_ER", "home_barrel_count"]
        mlb = raw + ["teamOBP_rolling_avg", "pyth_winpct_diff"]
        out = self.feature_columns(mlb, raw)
        self.assertNotIn("home_score", out)
        self.assertNotIn("homeSP_ER", out)
        self.assertNotIn("home_barrel_count", out)

    def test_engineered_columns_kept(self):
        raw = ["game_pk", "home_score"]
        mlb = raw + ["teamOBP_rolling_avg", "pyth_winpct_diff"]
        out = self.feature_columns(mlb, raw)
        self.assertIn("teamOBP_rolling_avg", out)
        self.assertIn("pyth_winpct_diff", out)

    def test_join_key_retained(self):
        out = self.feature_columns(["game_pk", "home_score", "x_rolling_avg"],
                                   ["game_pk", "home_score"])
        self.assertIn("game_pk", out)

    def test_new_raw_column_excluded_by_default(self):
        # Provenance rule, not a blocklist: an unknown upstream column that
        # describes the finished game must not become a feature automatically.
        raw = ["game_pk", "some_brand_new_postgame_stat"]
        out = self.feature_columns(raw + ["x_rolling_avg"], raw)
        self.assertNotIn("some_brand_new_postgame_stat", out)

    def test_no_duplicate_columns(self):
        raw = ["game_pk", "home_score"]
        out = self.feature_columns(raw + ["x_rolling_avg"], raw)
        self.assertEqual(len(out), len(set(out)))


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
