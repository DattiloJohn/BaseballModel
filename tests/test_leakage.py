"""Leakage regression tests for the rolling-feature builders and the feature allowlist.

These run on small synthetic frames, so they are fast and deterministic. They guard the
core no-lookahead invariant: a team's rolling feature for game N may only use games
strictly before N.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.core.functions import add_lagged_rolling_means
from src.features.data_pipeline import MergeFanOutError, assert_no_fan_out
from src.warehouse.warehouse import SAFE_ID_COLUMNS, feature_columns


def _toy_games() -> pd.DataFrame:
    """Two teams, 4 games each, strictly increasing dates."""
    rows = [
        {
            "team_name": team,
            "game_date": pd.Timestamp("2021-04-01") + pd.Timedelta(days=day),
            "stat": float(day + 1) * (1 if team == "A" else 10),
        }
        for team in ("A", "B")
        for day in range(4)
    ]
    return pd.DataFrame(rows)


class TestRollingLagNoLeakage(unittest.TestCase):
    def setUp(self) -> None:
        self.rolled = add_lagged_rolling_means(
            _toy_games(),
            team_column="team_name",
            window_size=3,
            columns=["stat"],
            lag=1,
            suffix="_roll",
        )

    def team_rows(self, team: str) -> pd.DataFrame:
        return (
            self.rolled[self.rolled["team_name"] == team]
            .sort_values("game_date")
            .reset_index(drop=True)
        )

    def test_first_game_per_team_is_nan(self) -> None:
        first_rows = (
            self.rolled.sort_values(["team_name", "game_date"]).groupby("team_name").head(1)
        )
        self.assertTrue(first_rows["stat_roll"].isna().all())

    def test_value_uses_only_prior_games(self) -> None:
        # Team A stats are 1,2,3,4 on consecutive days; game 4 must see mean(1,2,3) = 2.0.
        team_a_rolled = self.team_rows("A")["stat_roll"].to_numpy(dtype=float)
        self.assertTrue(np.isnan(team_a_rolled[0]))
        self.assertAlmostEqual(team_a_rolled[1], 1.0)
        self.assertAlmostEqual(team_a_rolled[2], 1.5)
        self.assertAlmostEqual(team_a_rolled[3], 2.0)

    def test_no_cross_team_bleed(self) -> None:
        self.assertTrue((self.team_rows("A")["stat_roll"].dropna() < 5).all())


class TestSeasonReset(unittest.TestCase):
    def test_window_restarts_each_season(self) -> None:
        games = pd.DataFrame(
            {
                "team_name": ["A", "A", "A"],
                "game_date": pd.to_datetime(["2021-09-30", "2021-10-01", "2022-04-07"]),
                "season": [2021, 2021, 2022],
                "stat": [1.0, 2.0, 3.0],
            }
        )
        rolled = add_lagged_rolling_means(
            games, "team_name", 45, ["stat"], lag=1, suffix="_roll", season_column="season"
        )
        opener = rolled[rolled["season"] == 2022].iloc[0]
        self.assertTrue(np.isnan(opener["stat_roll"]))


class TestRollingRatioConsistency(unittest.TestCase):
    """Sum/count pairs must stay aligned when a game has nothing to measure.

    Some games carry pitch tracking but no batted-ball tracking (Tokyo Dome, Field of
    Dreams, Monterrey, Williamsport). SQL's SUM over an empty set is NULL while COUNT is
    0; if that reaches the rolling step, pandas skips the NaN numerator but still
    averages the 0 denominator and the ratio inflates (a 268 mph "average exit velocity").
    """

    def test_nan_sum_with_zero_count_inflates_ratio(self) -> None:
        sums, counts = pd.Series([np.nan, np.nan, 2650.0]), pd.Series([0, 0, 30])
        ratio = (
            sums.rolling(45, min_periods=1).mean() / counts.rolling(45, min_periods=1).mean()
        ).iloc[-1]
        self.assertGreater(ratio, 200)

    def test_zero_filled_sum_gives_correct_ratio(self) -> None:
        sums, counts = pd.Series([0.0, 0.0, 2650.0]), pd.Series([0, 0, 30])
        ratio = (
            sums.rolling(45, min_periods=1).mean() / counts.rolling(45, min_periods=1).mean()
        ).iloc[-1]
        self.assertAlmostEqual(ratio, 2650.0 / 30.0)

    def test_ratio_equals_weighted_mean_across_window(self) -> None:
        sums, counts = pd.Series([880.0, 0.0, 1770.0]), pd.Series([10, 0, 20])
        ratio = (
            sums.rolling(3, min_periods=1).mean() / counts.rolling(3, min_periods=1).mean()
        ).iloc[-1]
        self.assertAlmostEqual(ratio, (880.0 + 1770.0) / 30.0)

    def test_all_zero_count_window_yields_nan_not_zero(self) -> None:
        sums, counts = pd.Series([0.0, 0.0]), pd.Series([0, 0])
        numerator = sums.rolling(3, min_periods=1).mean()
        denominator = counts.rolling(3, min_periods=1).mean().replace(0, np.nan)
        self.assertTrue(pd.isna((numerator / denominator).iloc[-1]))


class TestFeatureColumnContract(unittest.TestCase):
    """The serving views must expose no column describing the completed game."""

    def test_raw_columns_excluded(self) -> None:
        raw = ["game_pk", "home_score", "away_score", "homeSP_ER", "home_barrel_count"]
        allowed = feature_columns([*raw, "teamOBP_rolling_avg", "pyth_winpct_diff"], raw)
        for post_game_column in ("home_score", "homeSP_ER", "home_barrel_count"):
            self.assertNotIn(post_game_column, allowed)

    def test_engineered_columns_kept(self) -> None:
        raw = ["game_pk", "home_score"]
        allowed = feature_columns([*raw, "teamOBP_rolling_avg", "pyth_winpct_diff"], raw)
        self.assertIn("teamOBP_rolling_avg", allowed)
        self.assertIn("pyth_winpct_diff", allowed)

    def test_join_key_retained(self) -> None:
        allowed = feature_columns(
            ["game_pk", "home_score", "x_rolling_avg"], ["game_pk", "home_score"]
        )
        self.assertIn("game_pk", allowed)
        self.assertIn("game_pk", SAFE_ID_COLUMNS)

    def test_new_raw_column_excluded_by_default(self) -> None:
        # Provenance rule, not a blocklist: an unknown post-game column never becomes a feature.
        raw = ["game_pk", "some_brand_new_postgame_stat"]
        self.assertNotIn(
            "some_brand_new_postgame_stat", feature_columns([*raw, "x_rolling_avg"], raw)
        )

    def test_no_duplicate_columns(self) -> None:
        raw = ["game_pk", "home_score"]
        allowed = feature_columns([*raw, "x_rolling_avg"], raw)
        self.assertEqual(len(allowed), len(set(allowed)))


class TestMergeFanOutGuard(unittest.TestCase):
    def test_duplicate_key_fan_out_is_detected(self) -> None:
        left = pd.DataFrame({"game_id": [1, 2], "value": [10, 20]})
        right = pd.DataFrame({"game_id": [1, 1], "other": [100, 101]})  # duplicated key
        merged = left.merge(right, on="game_id", how="left")
        with self.assertRaises(MergeFanOutError):
            assert_no_fan_out(merged, len(left), "duplicate key")


if __name__ == "__main__":
    unittest.main()
