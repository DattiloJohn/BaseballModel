"""Calendar dates for rest, density and streak features (src/features/data_pipeline.py).

An evening game in the East is on the next UTC date. Rest and density count calendar days where
the game was played, so the UTC date must never be used.
"""

from __future__ import annotations

import math
import unittest

import pandas as pd

from src.features import data_pipeline as dp


class TestCalendarDates(unittest.TestCase):
    def test_an_evening_first_pitch_keeps_its_eastern_date(self) -> None:
        # 8:05 pm EDT on 2023-04-01 is 00:05 UTC on 2023-04-02
        evening = pd.to_datetime(pd.Series(["2023-04-02T00:05:00Z"]), utc=True)
        self.assertEqual(dp.calendar_dates(evening).iloc[0], pd.Timestamp("2023-04-01"))

    def test_an_afternoon_first_pitch_keeps_its_date(self) -> None:
        afternoon = pd.to_datetime(pd.Series(["2023-04-02T17:05:00Z"]), utc=True)
        self.assertEqual(dp.calendar_dates(afternoon).iloc[0], pd.Timestamp("2023-04-02"))

    def test_consecutive_evening_games_are_one_day_apart(self) -> None:
        # Two games on consecutive Eastern evenings: 8:05 pm EDT on the 1st and the 2nd
        # a second team keeps the per-team grouping of the density count in its usual shape
        games = pd.DataFrame(
            {
                "game_id": [1, 2, 3, 4],
                "team_name": ["NYY", "NYY", "BOS", "BOS"],
                "game_date": [
                    "2023-04-02T00:05:00Z",
                    "2023-04-03T00:05:00Z",
                    "2023-04-02T00:05:00Z",
                    "2023-04-04T00:05:00Z",
                ],
            }
        )
        schedule = dp._team_schedule(games, windows=(1,))
        nyy = schedule[schedule["team_name"] == "NYY"].sort_values("game_date")
        self.assertTrue(pd.isna(nyy["rest_days"].iloc[0]))
        self.assertEqual(nyy["rest_days"].iloc[1], 1)

    def test_a_doubleheader_follows_first_pitch_when_game_pk_disagrees(self) -> None:
        # NYY play twice on 2023-04-02: 1:05 pm EDT (game 20) and 7:05 pm EDT (game 10). Game pks
        # are not chronological in doubleheaders (about half of them), so the order is by start time.
        games = pd.DataFrame(
            {
                "game_id": [5, 10, 20],
                "team_name": ["NYY", "NYY", "NYY"],
                "game_date": [
                    "2023-04-01T23:05:00Z",
                    "2023-04-02T23:05:00Z",
                    "2023-04-02T17:05:00Z",
                ],
            }
        )
        schedule = dp._team_schedule(games, windows=(1,))
        rest = dict(zip(schedule["game_id"], schedule["rest_days"], strict=True))
        self.assertEqual(rest[20], 1)  # the afternoon game follows 2023-04-01
        self.assertEqual(rest[10], 0)  # the evening game is the second of the day
        # the afternoon game is a day game after a night game: day_after_night applies to it
        after_night = dict(zip(schedule["game_id"], schedule["day_after_night"], strict=True))
        self.assertEqual(after_night[20], 1)
        self.assertEqual(after_night[10], 0)


class TestStarterRestDays(unittest.TestCase):
    def test_an_evening_start_counts_from_its_eastern_date(self) -> None:
        # Pitcher 9 starts at 8:05 pm EDT on 2023-04-01 (00:05 UTC on the 2nd) and at 1:05 pm EDT
        # on 2023-04-06: five days apart where the games were played, four by the UTC dates.
        raw_games = pd.DataFrame(
            {
                "game_id": [1, 2],
                "game_date": ["2023-04-02T00:05:00Z", "2023-04-06T17:05:00Z"],
                "homeSP_ID": [9, 9],
                "awaySP_ID": [20, 21],
            }
        )
        rested = dp.add_starter_rest_days(pd.DataFrame({"game_id": [1, 2]}), raw_games)
        rest_by_game = dict(zip(rested["game_id"], rested["home_sp_rest_days"], strict=True))
        self.assertTrue(pd.isna(rest_by_game[1]))
        self.assertEqual(rest_by_game[2], 5)


class TestDaysInARow(unittest.TestCase):
    def test_a_doubleheader_is_one_day_of_the_run(self) -> None:
        rest = pd.Series([math.nan, 1, 0, 1, 2, 1, 0, 0, 1, math.nan, 0])
        streak = dp._consecutive_game_streak(rest)
        self.assertEqual(streak.tolist(), [1, 2, 2, 3, 1, 2, 2, 2, 3, 1, 1])

    def test_each_team_and_season_starts_again(self) -> None:
        days = ["2023-04-01", "2023-04-02", "2024-04-01", "2024-04-02"]
        games = pd.DataFrame(
            {
                "game_id": range(8),
                "team_name": ["NYY"] * 4 + ["BOS"] * 4,
                "game_date": [f"{day}T17:05:00Z" for day in days] * 2,
            }
        )
        schedule = dp._team_schedule(games, windows=(1,))
        self.assertEqual(schedule["consecutive_games_streak"].tolist(), [1, 2, 1, 2] * 2)


if __name__ == "__main__":
    unittest.main()
