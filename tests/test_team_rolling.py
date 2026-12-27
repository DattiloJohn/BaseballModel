"""Tests for the team rolling averages of src/features/data_pipeline.py (no warehouse).

The rule they guard: a game's features come only from the team's earlier games of that season.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features import data_pipeline as dp

TEAMS = ("Astros", "Cubs")
GAMES_PER_SEASON = 6
WINDOW = 3


def team_games() -> pd.DataFrame:
    """Six games a season for each team in 2023 and 2024, every raw statistic a random count."""
    keys = [
        {
            "game_id": 1_000 * season + 10 * day + team,
            "team_name": TEAMS[team],
            "game_date": pd.Timestamp(season, 4, day, 19, 5),
        }
        for team in range(2)
        for season in (2023, 2024)
        for day in range(1, GAMES_PER_SEASON + 1)
    ]
    frame = pd.DataFrame(keys)
    counts = np.random.default_rng(7).integers(1, 50, (len(frame), len(dp.RAW_TEAM_GAME_COLUMNS)))
    return pd.concat(
        [frame, pd.DataFrame(counts.astype(float), columns=dp.RAW_TEAM_GAME_COLUMNS)], axis=1
    )


def features(games: pd.DataFrame, finished_later: frozenset[int] = frozenset()) -> pd.DataFrame:
    """The rolling features only (no raw statistic), indexed by game."""
    rolled = dp.add_team_rolling_features(games, WINDOW, finished_later).set_index("game_id")
    return rolled.filter(like="_rolling_avg")


class TestTeamRollingFeatures(unittest.TestCase):
    def setUp(self) -> None:
        self.games = team_games()
        self.features = features(self.games)

    def test_a_game_and_the_games_after_it_never_reach_its_own_features(self) -> None:
        raw = dp.RAW_TEAM_GAME_COLUMNS
        astros = self.games[self.games["team_name"] == "Astros"]
        for position, game_id in enumerate(astros["game_id"]):
            changed = self.games.copy()
            from_here = astros.index[position:]
            changed.loc[from_here, raw] = changed.loc[from_here, raw] ** 2 + 1_000
            pd.testing.assert_series_equal(
                features(changed).loc[game_id], self.features.loc[game_id], check_exact=True
            )

    def test_every_statistic_reaches_the_next_game(self) -> None:
        # the test above would also pass on features that never move
        second, first = self.features.loc[2_023_020], self.games.set_index("game_id").loc[2_023_010]
        for column in dp.RAW_TEAM_GAME_COLUMNS:
            self.assertEqual(second[f"{column}_rolling_avg"], first[column], column)

    def test_the_window_holds_the_last_games_of_the_same_season_and_team(self) -> None:
        runs = self.games.set_index("game_id")["teamBattingR"]
        rolled = self.features["teamBattingR_rolling_avg"]
        self.assertAlmostEqual(
            rolled[2_023_050], runs.reindex([2_023_020, 2_023_030, 2_023_040]).mean(), places=4
        )
        openers = [2_023_010, 2_023_011, 2_024_010, 2_024_011]
        self.assertTrue(self.features.loc[openers].isna().all(axis=None))

    def test_a_game_finished_later_adds_nothing(self) -> None:
        runs = self.games.set_index("game_id")["teamBattingR"]
        rolled = features(self.games, frozenset({2_023_030}))["teamBattingR_rolling_avg"]
        self.assertAlmostEqual(
            rolled[2_023_050], runs.reindex([2_023_020, 2_023_040]).mean(), places=4
        )

    def test_overall_and_per_hand_rates_use_their_own_counts(self) -> None:
        game = self.features.loc[2_023_050]
        for suffix in ("", "_vsL", "_vsR"):
            hard_hit = float(game[f"is_hard_hit_sum{suffix}_rolling_avg"])
            batted = float(game[f"batted_events_count{suffix}_rolling_avg"])
            self.assertAlmostEqual(
                float(game[f"teamHardHit{suffix}_rolling_avg"]), hard_hit / batted, places=3
            )

    def test_every_platoon_metric_has_both_hands(self) -> None:
        expected = {
            f"{metric}_{hand}_rolling_avg"
            for metric in dp.PLATOON_SPLIT_METRICS
            for hand in ("vsL", "vsR")
        }
        self.assertEqual(expected - set(self.features.columns), set())
