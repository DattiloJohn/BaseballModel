"""Tests for src/features/schedule_travel.py on hand-made games (no warehouse)."""

from __future__ import annotations

import math
import unittest

import duckdb
import numpy as np
import pandas as pd

from src.features import schedule_travel as st


def num(frame: pd.DataFrame, index: object, column: str) -> float:
    """``frame.loc[index, column]`` as a float."""
    return float(frame[column].to_numpy(dtype=float)[frame.index.get_loc(index)])


def at(frame: pd.DataFrame, key: object, column: str) -> float:
    """The float at ``frame.loc[key, column]`` (``key`` may be a tuple on a MultiIndex)."""
    return float(frame[column].to_numpy(dtype=float)[frame.index.get_loc(key)])


def rows(*games: dict[str, object]) -> pd.DataFrame:
    """Team-game rows; every field not given takes a neutral default."""
    out = []
    for number, game in enumerate(games, start=1):
        row: dict[str, object] = {
            "game_pk": number,
            "season": 2016,
            "local_date": f"2016-04-{number:02d}",
            "game_start": pd.Timestamp("2016-04-01 19:00") + pd.Timedelta(days=number),
            "team_id": 110,
            "opponent_id": 111,
            "is_home": True,
            "runs_scored": 3,
            "runs_allowed": 2,
            "is_tie": False,
            "venue_id": 1,
            "latitude": 40.0,
            "longitude": -75.0,
            "time_zone": "America/New_York",
            "series_game_number": 1,
            "games_in_series": 3,
            "counted": True,
        }
        row.update(game)
        out.append(row)
    return pd.DataFrame(out)


class TestTrip(unittest.TestCase):
    def test_places_in_the_run_of_home_or_road_games(self) -> None:
        frame = st.ordered(
            rows(
                {"is_home": True},
                {"is_home": True},
                {"is_home": False},
                {"is_home": False},
                {"is_home": False},
                {"is_home": True},
                {"is_home": True, "season": 2017, "game_start": pd.Timestamp("2017-04-03 19:00")},
            )
        )
        self.assertEqual(st.trip_game_numbers(frame).tolist(), [1, 2, 1, 2, 3, 1, 1])

    def test_a_run_never_crosses_teams(self) -> None:
        frame = st.ordered(rows({"team_id": 110}, {"team_id": 111}, {"team_id": 110}))
        self.assertEqual(st.trip_game_numbers(frame).tolist(), [1, 2, 1])


class TestWrapAndOffsets(unittest.TestCase):
    def test_wrap_takes_the_short_way_round(self) -> None:
        out = st.wrap_hours(
            pd.Series([0.0, 3.0, -3.0, 12.0, -12.0, 13.0, -13.0, 16.0, -16.0, np.nan])
        )
        expected = [0, 3, -3, 12, 12, -11, 11, -8, 8]
        self.assertEqual(out.iloc[:-1].tolist(), expected)
        self.assertTrue(math.isnan(float(out.iloc[-1])))

    def test_utc_offsets_follow_each_zones_own_clock_changes(self) -> None:
        starts = pd.Series(
            pd.to_datetime(
                [
                    "2023-07-01 20:00",
                    "2023-07-01 20:00",
                    "2023-11-06 20:00",
                    "2023-11-06 20:00",
                    "2024-07-01 08:00",
                    "2024-07-01 14:00",
                    "2024-07-01 20:00",
                ]
            )
        )
        zones = pd.Series(
            [
                "America/Los_Angeles",
                "America/Phoenix",
                "America/Los_Angeles",
                "America/Phoenix",
                "Asia/Tokyo",
                "Europe/London",
                None,
            ]
        )
        out = st.utc_offset_hours(starts, zones)
        self.assertEqual(out.iloc[:6].tolist(), [-7.0, -7.0, -8.0, -7.0, 9.0, 1.0])
        self.assertTrue(math.isnan(float(out.iloc[6])))


class TestDistance(unittest.TestCase):
    def test_known_distances(self) -> None:
        one_degree = st.great_circle_km(
            pd.Series([0.0]), pd.Series([0.0]), pd.Series([0.0]), pd.Series([1.0])
        )
        self.assertAlmostEqual(float(one_degree.iloc[0]), 111.195, places=2)
        la_to_ny = st.great_circle_km(
            pd.Series([34.0522]),
            pd.Series([-118.2437]),
            pd.Series([40.7128]),
            pd.Series([-74.0060]),
        )
        self.assertAlmostEqual(float(la_to_ny.iloc[0]), 3936, delta=15)
        same = st.great_circle_km(
            pd.Series([40.0]), pd.Series([-75.0]), pd.Series([40.0]), pd.Series([-75.0])
        )
        self.assertEqual(float(same.iloc[0]), 0.0)


class TestTravel(unittest.TestCase):
    def frame(self) -> pd.DataFrame:
        pacific = {
            "venue_id": 2,
            "latitude": 34.05,
            "longitude": -118.24,
            "time_zone": "America/Los_Angeles",
        }
        return st.ordered(
            rows(
                {},  # game 1: east coast
                dict(pacific),  # game 2: west coast (3 hours west)
                dict(pacific),  # game 3: same venue
                {"season": 2017, "game_start": pd.Timestamp("2017-04-05 19:00")},  # a new season
                {"team_id": 111, **pacific},  # another team's first game
            )
        )

    def test_shift_distance_and_getaway(self) -> None:
        frame = self.frame()
        out = st.travel_features(frame).set_index(frame["game_pk"])
        self.assertTrue(math.isnan(num(out, 1, "tz_shift_hours")))  # first game of the season
        self.assertTrue(math.isnan(num(out, 1, "travel_km")))
        self.assertEqual(num(out, 2, "tz_shift_hours"), -3.0)  # westward is negative
        self.assertEqual(num(out, 2, "tz_shift_abs"), 3.0)
        self.assertGreater(num(out, 2, "travel_km"), 3500)
        self.assertEqual(num(out, 3, "tz_shift_hours"), 0.0)
        self.assertEqual(num(out, 3, "travel_km"), 0.0)  # same venue
        self.assertTrue(math.isnan(num(out, 4, "tz_shift_hours")))  # first game of 2017
        self.assertTrue(math.isnan(num(out, 5, "tz_shift_hours")))  # another team, first game

    def test_getaway_day_is_the_last_game_before_leaving(self) -> None:
        frame = self.frame()
        out = st.travel_features(frame).set_index(frame["game_pk"])
        self.assertEqual(num(out, 1, "getaway_day"), 1.0)  # next game is elsewhere
        self.assertEqual(num(out, 2, "getaway_day"), 0.0)  # next game is the same venue
        self.assertEqual(num(out, 3, "getaway_day"), 0.0)  # last game of its season: no next game
        self.assertEqual(num(out, 5, "getaway_day"), 0.0)


class TestPreviousResult(unittest.TestCase):
    def test_previous_counted_decided_game_of_the_season(self) -> None:
        frame = st.ordered(
            rows(
                {"runs_scored": 5, "runs_allowed": 1},  # game 1: won by 4
                {"runs_scored": 2, "runs_allowed": 2, "is_tie": True},  # game 2: tied
                {"runs_scored": 0, "runs_allowed": 9, "counted": False},  # game 3: finished later
                {"runs_scored": 1, "runs_allowed": 3},  # game 4: lost by 2
                {},  # game 5
            )
        )
        out = st.previous_result(frame).set_index(frame["game_pk"])
        self.assertTrue(math.isnan(num(out, 1, "prev_win")))
        self.assertEqual((num(out, 2, "prev_win"), num(out, 2, "prev_margin")), (1.0, 4.0))
        self.assertEqual(num(out, 3, "prev_margin"), 4.0)  # the tie adds no result
        self.assertEqual(num(out, 4, "prev_margin"), 4.0)  # the finished-later game adds none
        self.assertEqual((num(out, 5, "prev_win"), num(out, 5, "prev_margin")), (0.0, -2.0))


class TestRecord(unittest.TestCase):
    settings = st.TravelSettings(record_games=3, min_record_games=2, one_run_prior=2.0)

    def test_one_run_rate_and_pythagorean_residual_by_hand(self) -> None:
        frame = st.ordered(
            rows(
                {"runs_scored": 3, "runs_allowed": 2},  # won, one run
                {"runs_scored": 1, "runs_allowed": 4},  # lost
                {"runs_scored": 5, "runs_allowed": 4},  # won, one run
                {},
            )
        )
        out = st.record_features(frame, self.settings).set_index(frame["game_pk"])
        self.assertTrue(math.isnan(num(out, 1, "one_run_pct_r81")))
        self.assertTrue(math.isnan(num(out, 2, "one_run_pct_r81")))  # one game: under the minimum
        # game 3 sees games 1-2: one one-run game, won: (1 + 1) / (1 + 2)
        self.assertAlmostEqual(num(out, 3, "one_run_pct_r81"), 2 / 3)
        # game 4 sees games 1-3: two one-run games, both won: (2 + 1) / (2 + 2)
        self.assertAlmostEqual(num(out, 4, "one_run_pct_r81"), 0.75)
        exponent = 1.83
        expected = 9**exponent / (9**exponent + 10**exponent)
        self.assertAlmostEqual(num(out, 4, "pyth_resid_r81"), 2 / 3 - expected)

    def test_a_finished_later_game_and_a_tie_add_nothing(self) -> None:
        frame = st.ordered(
            rows(
                {"runs_scored": 3, "runs_allowed": 2},
                {"runs_scored": 9, "runs_allowed": 0, "counted": False},
                {"runs_scored": 2, "runs_allowed": 2, "is_tie": True},
                {"runs_scored": 5, "runs_allowed": 4},
                {},
            )
        )
        out = st.record_features(
            frame, st.TravelSettings(record_games=4, min_record_games=1, one_run_prior=2.0)
        )
        out = out.set_index(frame["game_pk"])
        # game 5 sees games 1-4, but only 1 (3-2) and 4 (5-4) count: both one-run wins, scored 8,
        # allowed 6
        self.assertAlmostEqual(num(out, 5, "one_run_pct_r81"), (2 + 1) / (2 + 2))
        self.assertAlmostEqual(num(out, 5, "pyth_resid_r81"), 1.0 - 8**1.83 / (8**1.83 + 6**1.83))


def league(results: list[tuple[str, int, int, int, int]], season: int = 2016) -> pd.DataFrame:
    """Team-games from ``(date, winner, loser, runs_for_winner, runs_for_loser)``, winner at home."""
    out = []
    for number, (date, winner, loser, high, low) in enumerate(results, start=1):
        stamp = pd.Timestamp(f"{date} 19:00")
        common = {
            "game_pk": number,
            "season": season,
            "local_date": date,
            "game_start": stamp,
            "is_tie": False,
            "counted": True,
        }
        out.append(
            {
                **common,
                "team_id": winner,
                "opponent_id": loser,
                "is_home": True,
                "runs_scored": high,
                "runs_allowed": low,
            }
        )
        out.append(
            {
                **common,
                "team_id": loser,
                "opponent_id": winner,
                "is_home": False,
                "runs_scored": low,
                "runs_allowed": high,
            }
        )
    return pd.DataFrame(out)


class TestStandings(unittest.TestCase):
    def table(self) -> pd.DataFrame:
        games = league(
            [
                ("2016-04-04", 110, 111, 3, 0),
                ("2016-04-04", 114, 116, 2, 1),
                ("2016-04-04", 117, 108, 4, 3),
                ("2016-04-05", 110, 111, 3, 0),
                ("2016-04-05", 116, 114, 2, 1),
                ("2016-04-05", 108, 117, 4, 3),
                ("2016-04-06", 110, 111, 1, 0),
                ("2016-04-06", 114, 116, 1, 0),
                ("2016-04-06", 117, 108, 1, 0),
            ]
        )
        return st.standings(games).set_index(["date", "team_id"])

    def value(self, table: pd.DataFrame, date: str, team: int, column: str) -> float:
        return at(table, (pd.Timestamp(date), team), column)

    def test_a_game_sees_the_standings_at_the_end_of_the_previous_day(self) -> None:
        table = self.table()
        for team in (110, 111, 114, 116, 117, 108):
            self.assertEqual(self.value(table, "2016-04-04", team, "games_left"), 162.0)
            self.assertTrue(math.isnan(self.value(table, "2016-04-04", team, "win_pct_before")))
        self.assertEqual(self.value(table, "2016-04-06", 110, "win_pct_before"), 1.0)
        self.assertEqual(self.value(table, "2016-04-06", 111, "win_pct_before"), 0.0)
        self.assertEqual(self.value(table, "2016-04-06", 114, "win_pct_before"), 0.5)
        self.assertEqual(self.value(table, "2016-04-06", 110, "games_left"), 160.0)

    def test_games_back_and_the_playoff_line_by_hand(self) -> None:
        table = self.table()
        # through 5 April: 110 is 2-0, 111 is 0-2, the other four are 1-1. Ties for a division
        # lead go to the lower team id (114, 108); the wild cards (two in 2016) are the best
        # non-leaders: 116 and 117 (diff 0); 111 (diff -2) is the first team out.
        back = {110: 0.0, 111: 2.0, 114: 0.0, 116: 0.0, 117: 0.0, 108: 0.0}
        margin = {110: 2.0, 111: -1.0, 114: 1.0, 116: 1.0, 117: 1.0, 108: 1.0}
        for team in back:
            self.assertEqual(
                self.value(table, "2016-04-06", team, "games_back_division"), back[team], team
            )
            self.assertEqual(
                self.value(table, "2016-04-06", team, "playoff_margin"), margin[team], team
            )

    def test_three_wild_cards_from_2022(self) -> None:
        # twelve AL teams, four per division; on 4 April the first-named of each pair wins
        pairs = [(110, 111), (147, 139), (114, 116), (118, 142), (117, 108), (133, 136)]
        games = league(
            [("2022-04-04", win, lose, 3, 0) for win, lose in pairs]
            + [("2022-04-05", 110, 111, 1, 0)],
            season=2022,
        )
        table = st.standings(games).set_index(["date", "team_id"])
        # through 4 April the winners are +1 and the losers -1. Leaders (ties to the lower id):
        # 110, 114, 117. Non-leaders by diff then id: 118, 133, 147 (+1), then 108, 111, 116, 136,
        # 139, 142 (-1). With three wild cards, 147 is the last team in and 108 the first out.
        day = pd.Timestamp("2022-04-05")
        self.assertEqual(at(table, (day, 110), "playoff_margin"), 1.0)  # (1 - (-1)) / 2
        self.assertEqual(at(table, (day, 147), "playoff_margin"), 1.0)  # last wild card in
        self.assertEqual(at(table, (day, 108), "playoff_margin"), -1.0)  # first out: (-1-1)/2
        self.assertEqual(at(table, (day, 111), "playoff_margin"), -1.0)
        # with two wild cards (2021 rules) 147 is the first team out instead
        old = league(
            [("2021-04-04", win, lose, 3, 0) for win, lose in pairs]
            + [("2021-04-05", 110, 111, 1, 0)],
            season=2021,
        )
        old_table = st.standings(old).set_index(["date", "team_id"])
        self.assertEqual(at(old_table, (pd.Timestamp("2021-04-05"), 147), "playoff_margin"), 0.0)

    def test_2020_had_sixty_games_and_two_places_a_division(self) -> None:
        # through 24 July: 110 (+2), 111 (+1), 139 (-1) and 147 (-2) in the AL East
        games = league(
            [
                ("2020-07-23", 110, 147, 3, 0),
                ("2020-07-24", 110, 139, 3, 0),
                ("2020-07-24", 111, 147, 3, 0),
                ("2020-07-25", 110, 111, 1, 0),
            ],
            season=2020,
        )
        table = st.standings(games).set_index(["date", "team_id"])
        day = pd.Timestamp("2020-07-25")
        self.assertEqual(at(table, (day, 110), "games_left"), 58.0)
        # 110 and 111 hold the division's two places; 139 and 147 hold the two wild cards, so
        # nobody is the first team out
        self.assertTrue(math.isnan(at(table, (day, 111), "playoff_margin")))
        self.assertTrue(math.isnan(at(table, (day, 147), "playoff_margin")))
        self.assertEqual(at(table, (day, 111), "games_back_division"), 0.5)

    def test_2020_playoff_line_by_hand(self) -> None:
        # one division of five: two qualify outright, two by wild card, the fifth is out
        games = league(
            [
                ("2020-07-23", 110, 147, 3, 0),
                ("2020-07-24", 110, 147, 3, 0),
                ("2020-07-24", 111, 141, 3, 0),
                ("2020-07-24", 139, 147, 3, 0),
                ("2020-07-25", 110, 111, 1, 0),
            ],
            season=2020,
        )
        table = st.standings(games).set_index(["date", "team_id"])
        day = pd.Timestamp("2020-07-25")
        # 110 +2, 111 +1, 139 +1, 141 -1, 147 -3
        margin = {110: 2.5, 111: 2.0, 139: 2.0, 141: 1.0, 147: -1.0}
        for team, expected in margin.items():
            self.assertEqual(at(table, (day, team), "playoff_margin"), expected, team)

    def test_one_wild_card_until_2011(self) -> None:
        pairs = [(110, 111), (147, 139), (114, 116)]
        for season, expected in ((2011, 1.0), (2012, 0.0)):
            games = league(
                [(f"{season}-04-04", win, lose, 3, 0) for win, lose in pairs]
                + [(f"{season}-04-05", 110, 111, 1, 0)],
                season=season,
            )
            table = st.standings(games).set_index(["date", "team_id"])
            # leaders 110 and 114 (+1); then 147 (+1), 111, 116, 139 (-1): with one wild card the
            # line for a team out is 147's +1, with two it is -1
            day = pd.Timestamp(f"{season}-04-05")
            self.assertEqual(at(table, (day, 116), "playoff_margin"), -expected)

    def test_houston_was_in_the_nl_central_through_2012(self) -> None:
        teams, seasons = pd.Series([117, 117, 138]), pd.Series([2012, 2013, 2012])
        self.assertEqual(
            st.divisions(teams, seasons).tolist(), ["NL Central", "AL West", "NL Central"]
        )
        games = pd.DataFrame(
            {
                "game_pk": [1, 2],
                "local_date": ["2005-04-05", "2013-04-05"],
                "game_start": pd.to_datetime(["2005-04-05 19:00", "2013-04-05 19:00"]),
                "home_team_id": [117, 117],
                "away_team_id": [138, 138],
                "series_game_number": [1, 1],
                "games_in_series": [3, 3],
            }
        )
        out = st.game_columns(games)
        self.assertEqual(out["interleague"].tolist(), [0.0, 1.0])
        self.assertEqual(out["division_game"].tolist(), [1.0, 0.0])

    def test_the_deadline_anchor_is_the_standing_when_august_began(self) -> None:
        games = league(
            [
                ("2016-07-31", 110, 111, 3, 0),
                ("2016-07-31", 114, 116, 2, 1),
                ("2016-07-31", 117, 108, 4, 3),
                ("2016-08-02", 111, 110, 5, 0),
                ("2016-08-03", 111, 110, 5, 0),
            ]
        )
        table = st.standings(games).set_index(["date", "team_id"])
        self.assertEqual(at(table, (pd.Timestamp("2016-07-31"), 111), "after_deadline"), 0.0)
        self.assertEqual(at(table, (pd.Timestamp("2016-08-03"), 111), "after_deadline"), 1.0)
        # the anchor is the 2 August standing (through 31 July), not the 3 August one
        self.assertEqual(
            at(table, (pd.Timestamp("2016-08-03"), 111), "margin_at_deadline"),
            at(table, (pd.Timestamp("2016-08-02"), 111), "playoff_margin"),
        )
        self.assertEqual(
            at(table, (pd.Timestamp("2016-07-31"), 111), "margin_at_deadline"),
            at(table, (pd.Timestamp("2016-08-03"), 111), "margin_at_deadline"),
        )

    def test_buyer_and_seller_flags(self) -> None:
        table = pd.DataFrame(
            {
                "margin_at_deadline": [-10.0, -7.0, -5.0, -3.0, 4.0, np.nan, -10.0],
                "after_deadline": [True, True, True, True, True, True, False],
            }
        )
        flags = st.deadline_flags(table)
        self.assertEqual(flags["deadline_seller"].tolist(), [1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(flags["deadline_buyer"].tolist(), [0, 0, 0, 1, 1, 0, 0])


class TestGameColumns(unittest.TestCase):
    def test_doubleheaders_series_and_flags(self) -> None:
        games = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4, 5],
                "local_date": [
                    "2016-04-04",
                    "2016-04-04",
                    "2016-04-05",
                    "2016-04-05",
                    "2016-04-06",
                ],
                "game_start": pd.to_datetime(
                    [
                        "2016-04-04 19:00",
                        "2016-04-04 13:00",
                        "2016-04-05 19:00",
                        "2016-04-05 19:00",
                        "2016-04-06 19:00",
                    ]
                ),
                "home_team_id": [110, 110, 114, 144, 147],
                "away_team_id": [111, 111, 116, 110, 111],
                "series_game_number": [1, 2, 1, 3, 3],
                "games_in_series": [3, 3, 3, 3, 3],
            }
        )
        out = st.game_columns(games).set_index("game_pk")
        # games 1 and 2: same two teams on one day: the earlier start is game 1
        self.assertEqual((out.loc[2, "dh_game_number"], out.loc[1, "dh_game_number"]), (1.0, 2.0))
        self.assertEqual(out.loc[3, "dh_game_number"], 0.0)
        self.assertEqual(out.loc[1, "division_game"], 1.0)  # Baltimore - Boston
        self.assertEqual(out.loc[3, "division_game"], 1.0)  # Cleveland - Detroit
        self.assertEqual(out.loc[4, "division_game"], 0.0)  # Atlanta - Baltimore
        self.assertEqual(out.loc[4, "interleague"], 1.0)
        self.assertEqual(out.loc[3, "interleague"], 0.0)
        self.assertEqual(out.loc[1, "series_opener"], 1.0)
        self.assertEqual(out.loc[2, "series_opener"], 0.0)
        self.assertEqual(out.loc[4, "series_finale"], 1.0)


class TestBuildAndSql(unittest.TestCase):
    def connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze")
        connection.execute(
            """CREATE TABLE silver.games AS SELECT * FROM (VALUES
               (1, 2016, DATE '2016-04-04', TIMESTAMP '2016-04-04 19:05:00', FALSE),
               (2, 2016, DATE '2016-04-05', TIMESTAMP '2016-04-05 22:10:00', FALSE))
               AS t(game_pk, season, local_date, game_date, is_tie)"""
        )
        connection.execute(
            """CREATE TABLE silver.team_game AS SELECT * FROM (VALUES
               (1, DATE '2016-04-04', 2016, 110, 111, TRUE, 3, 2),
               (1, DATE '2016-04-04', 2016, 111, 110, FALSE, 2, 3),
               (2, DATE '2016-04-05', 2016, 147, 111, TRUE, 1, 5),
               (2, DATE '2016-04-05', 2016, 111, 147, FALSE, 5, 1))
               AS t(game_pk, local_date, season, team_id, opponent_id, is_home, runs_scored, runs_allowed)"""
        )
        connection.execute(
            """CREATE TABLE bronze.mlb_schedule_info AS SELECT * FROM (VALUES
               (1, 11, 39.28, -76.62, 'America/New_York', 1, 3),
               (2, 22, 40.83, -73.93, 'America/New_York', 1, 2))
               AS t(game_pk, venue_id, venue_latitude, venue_longitude, venue_time_zone,
                    series_game_number, games_in_series)"""
        )
        return connection

    def test_sql_gives_two_rows_per_game_with_the_venue(self) -> None:
        rows_ = self.connection().execute(st.team_games_sql()).df()
        self.assertEqual(len(rows_), 4)
        self.assertEqual(sorted(rows_["venue_id"].unique().tolist()), [11, 22])
        self.assertTrue(bool(rows_["counted"].all()))

    def test_frame_has_one_row_per_game_and_every_model_column(self) -> None:
        connection = self.connection()
        frame = st.build_frame(connection.execute(st.team_games_sql()).df()).set_index("game_pk")
        self.assertEqual(sorted(frame.index.tolist()), [1, 2])
        self.assertEqual(list(frame.columns), list(st.SPEC.model_columns))
        # Boston-Baltimore ... team 111 played at Baltimore then at New York: 1 game of travel
        self.assertEqual(num(frame, 2, "away_trip_game_number"), 2.0)  # 111 was away both times
        self.assertEqual(num(frame, 1, "home_trip_game_number"), 1.0)
        self.assertAlmostEqual(
            num(frame, 2, "away_travel_km"), 276.0, delta=15
        )  # Baltimore - Bronx
        self.assertEqual(num(frame, 2, "away_prev_margin"), -1.0)  # 111 lost game 1 by one
        self.assertEqual(num(frame, 2, "division_game"), 1.0)
        self.assertEqual(num(frame, 1, "away_getaway_day"), 1.0)


if __name__ == "__main__":
    unittest.main()
