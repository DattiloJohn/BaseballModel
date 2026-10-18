"""Tests for src/odds/odds_api/match.py: event-to-game matching against the MLB schedule.

Small synthetic events and schedule rows, a parsed schedule payload, a fake HTTP getter and one
in-memory DuckDB run. No network, no warehouse.
"""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.odds.odds_api import match as oam
from tests.support import query_int

YANKEES = "New York Yankees"
RED_SOX = "Boston Red Sox"


def _event(event_id: str, start_utc: str, home: str, away: str, n: int) -> dict[str, object]:
    return {
        "event_id": event_id,
        "commence_ts": pd.Timestamp(start_utc),
        "home_team": home,
        "away_team": away,
        "n_instants": n,
    }


def _game(
    game_pk: int,
    local: str,
    home: str,
    away: str,
    *,
    game_type: str = "R",
    status: str = "Final",
) -> dict[str, object]:
    game_date = pd.Timestamp(local)
    return {
        "game_pk": game_pk,
        "game_date": game_date,
        "local_date": game_date.date(),
        "home_team": home,
        "away_team": away,
        "game_type": game_type,
        "status": status,
    }


def _frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestMatchCases(unittest.TestCase):
    def test_a_doubleheader_pairs_each_event_with_its_own_start(self) -> None:
        events = _frame(
            [
                _event("e1", "2025-06-01T17:05:00Z", YANKEES, RED_SOX, 40),  # 13:05 ET
                _event("e2", "2025-06-01T23:05:00Z", YANKEES, RED_SOX, 40),  # 19:05 ET
            ]
        )
        games = _frame(
            [
                _game(1, "2025-06-01 13:05", YANKEES, RED_SOX),
                _game(2, "2025-06-01 19:05", YANKEES, RED_SOX),
            ]
        )
        out = oam.match_events(events, games).set_index("event_id")
        self.assertEqual(out.loc["e1", "game_pk"], 1)
        self.assertEqual(out.loc["e2", "game_pk"], 2)
        self.assertEqual({out.loc["e1", "role"], out.loc["e2", "role"]}, {"primary"})
        self.assertEqual(out.loc[["e1", "e2"], "start_gap_min"].tolist(), [0.0, 0.0])

    def test_a_postponed_game_is_not_given_to_the_other_half_of_a_doubleheader(self) -> None:
        # The audit case: the 22:06Z event is the postponed 22:05Z game, not the 16:20Z game.
        events = _frame(
            [
                _event("postponed_event", "2024-09-08T22:06:00Z", YANKEES, RED_SOX, 30),
                _event("final_event", "2024-09-08T16:20:00Z", YANKEES, RED_SOX, 120),
            ]
        )
        games = _frame(
            [
                _game(747090, "2024-09-08 18:05", YANKEES, RED_SOX, status="Postponed"),
                _game(747091, "2024-09-08 12:20", YANKEES, RED_SOX),
            ]
        )
        out = oam.match_events(events, games).set_index("event_id")
        self.assertEqual(out.loc["postponed_event", "game_pk"], 747090)
        self.assertEqual(out.loc["postponed_event", "role"], "unplayed")
        self.assertEqual(out.loc["final_event", "game_pk"], 747091)
        self.assertEqual(out.loc["final_event", "role"], "primary")

    def test_a_shortened_game_counts_as_played(self) -> None:
        events = _frame([_event("short", "2025-06-01T23:05:00Z", YANKEES, RED_SOX, 9)])
        games = _frame([_game(5, "2025-06-01 19:05", YANKEES, RED_SOX, status="Completed Early")])
        self.assertEqual(oam.match_events(events, games).iloc[0]["role"], "primary")

    def test_a_postponed_game_and_its_makeup_share_a_game_pk(self) -> None:
        # schedules list the postponed game and its makeup under one game_pk, on two dates
        events = _frame(
            [
                _event("first", "2025-06-01T23:05:00Z", YANKEES, RED_SOX, 30),  # 19:05 on 06-01
                _event("makeup", "2025-06-02T17:05:00Z", YANKEES, RED_SOX, 90),  # 13:05 on 06-02
            ]
        )
        games = _frame(
            [
                _game(100, "2025-06-01 19:05", YANKEES, RED_SOX, status="Postponed"),
                _game(100, "2025-06-02 13:05", YANKEES, RED_SOX),
            ]
        )
        out = oam.match_events(events, games).set_index("event_id")
        self.assertEqual(out.loc["first", "role"], "unplayed")
        self.assertEqual(out.loc["makeup", "role"], "primary")
        self.assertEqual(out.loc["makeup", "game_pk"], 100)
        self.assertEqual(str(out.loc["makeup", "game_local_date"]), "2025-06-02")

    def test_a_home_and_away_listed_the_other_way_round_is_still_matched(self) -> None:
        events = _frame([_event("rev", "2025-10-10T19:09:00Z", RED_SOX, YANKEES, 47)])
        games = _frame([_game(813054, "2025-10-10 15:09", YANKEES, RED_SOX, game_type="D")])
        row = oam.match_events(events, games).iloc[0]
        self.assertEqual(row["role"], "primary")
        self.assertEqual(row["game_pk"], 813054)
        self.assertTrue(row["home_away_swapped"])

    def test_an_all_star_game_matches_by_league_name(self) -> None:
        events = _frame(
            [_event("asg", "2025-07-15T00:00:00Z", "National League", "American League", 9)]
        )
        games = _frame(
            [
                _game(
                    778566,
                    "2025-07-15 20:00",
                    "National League All-Stars",
                    "American League All-Stars",
                    game_type="A",
                )
            ]
        )
        row = oam.match_events(events, games).iloc[0]
        self.assertEqual(row["role"], "primary")
        self.assertEqual(row["game_pk"], 778566)

    def test_an_unknown_team_name_does_not_match_a_different_team(self) -> None:
        events = _frame([_event("u", "2025-06-01T23:05:00Z", "Unknown Club", RED_SOX, 9)])
        games = _frame([_game(4, "2025-06-01 19:05", YANKEES, RED_SOX)])
        self.assertEqual(oam.match_events(events, games).iloc[0]["role"], "unmatched")

    def test_a_time_change_keeps_the_match_and_records_the_gap(self) -> None:
        events = _frame([_event("e1", "2025-07-04T17:00:00Z", YANKEES, RED_SOX, 12)])  # 13:00
        games = _frame([_game(9, "2025-07-04 15:10", YANKEES, RED_SOX)])
        row = oam.match_events(events, games).iloc[0]
        self.assertEqual(row["game_pk"], 9)
        self.assertEqual(row["role"], "primary")
        self.assertEqual(row["match_tier"], oam.TIER_SAME_DAY)
        self.assertEqual(row["start_gap_min"], 130.0)

    def test_a_second_event_for_the_same_game_is_secondary(self) -> None:
        events = _frame(
            [
                _event("main", "2025-06-01T23:05:00Z", YANKEES, RED_SOX, 100),
                _event("dup", "2025-06-01T20:00:00Z", YANKEES, RED_SOX, 5),
            ]
        )
        games = _frame([_game(7, "2025-06-01 19:05", YANKEES, RED_SOX)])
        out = oam.match_events(events, games).set_index("event_id")
        self.assertEqual(out.loc["main", "role"], "primary")
        self.assertEqual(out.loc["dup", "role"], "secondary")
        self.assertEqual(out["game_pk"].tolist(), [7, 7])

    def test_a_game_one_day_off_is_matched_and_labelled_adjacent(self) -> None:
        # the feed's start time is 18 hours late; the game is the previous evening
        events = _frame([_event("late", "2025-08-03T17:25:00Z", YANKEES, RED_SOX, 9)])
        games = _frame([_game(776907, "2025-08-02 19:15", YANKEES, RED_SOX)])
        row = oam.match_events(events, games).iloc[0]
        self.assertEqual(row["role"], "primary")
        self.assertEqual(row["game_pk"], 776907)
        self.assertEqual(row["match_tier"], oam.TIER_ADJACENT_DAY)

    def test_a_postseason_game_is_matched_with_its_game_type(self) -> None:
        events = _frame([_event("ds", "2025-10-07T23:08:00Z", YANKEES, RED_SOX, 9)])
        games = _frame([_game(813054, "2025-10-07 19:08", YANKEES, RED_SOX, game_type="D")])
        row = oam.match_events(events, games).iloc[0]
        self.assertEqual(row["role"], "primary")
        self.assertEqual(row["game_type"], "D")

    def test_an_event_with_no_game_nearby_is_unmatched(self) -> None:
        events = _frame([_event("x", "2025-05-13T22:35:00Z", YANKEES, RED_SOX, 30)])
        games = _frame([_game(3, "2025-05-20 16:10", YANKEES, RED_SOX)])
        row = oam.match_events(events, games).iloc[0]
        self.assertEqual(row["role"], "unmatched")
        self.assertTrue(pd.isna(row["game_pk"]))
        self.assertEqual(row["reason"], oam.REASON_NO_GAME)

    def test_an_all_star_league_name_is_labelled(self) -> None:
        events = _frame([_event("asg", "2025-07-15T00:00:00Z", "National League", RED_SOX, 9)])
        games = _frame([_game(4, "2025-07-14 19:08", YANKEES, RED_SOX)])
        self.assertEqual(oam.match_events(events, games).iloc[0]["reason"], oam.REASON_LEAGUE_NAME)

    def test_an_unmapped_team_name_is_labelled(self) -> None:
        events = _frame([_event("u", "2025-06-01T23:05:00Z", "Unknown Club", RED_SOX, 9)])
        games = _frame([_game(4, "2025-06-01 19:05", YANKEES, RED_SOX)])
        self.assertEqual(oam.match_events(events, games).iloc[0]["reason"], oam.REASON_UNMAPPED)

    def test_summary_counts_each_role(self) -> None:
        events = _frame(
            [
                _event("a", "2025-06-01T23:05:00Z", YANKEES, RED_SOX, 10),
                _event("b", "2025-06-01T20:00:00Z", YANKEES, RED_SOX, 1),
                _event("c", "2025-06-09T23:05:00Z", YANKEES, RED_SOX, 10),
            ]
        )
        games = _frame([_game(7, "2025-06-01 19:05", YANKEES, RED_SOX)])
        summary = oam.summary(oam.match_events(events, games))
        self.assertEqual(summary["events"], 3)
        self.assertEqual(summary["primary"], 1)
        self.assertEqual(summary["secondary"], 1)
        self.assertEqual(summary["unmatched"], 1)
        self.assertEqual(summary["primary_games_distinct"], 1)


class TestSchedule(unittest.TestCase):
    def test_parse_keeps_wanted_types_and_converts_to_new_york_time(self) -> None:
        payload = {
            "dates": [
                {
                    "date": "2025-06-01",
                    "games": [
                        {
                            "gamePk": 1,
                            "gameDate": "2025-06-01T23:05:00Z",
                            "gameType": "R",
                            "status": {"detailedState": "Final"},
                            "teams": {
                                "home": {"team": {"name": YANKEES}},
                                "away": {"team": {"name": RED_SOX}},
                            },
                        },
                        {
                            "gamePk": 2,
                            "gameDate": "2025-02-20T18:00:00Z",
                            "gameType": "S",
                            "status": {"detailedState": "Final"},
                            "teams": {
                                "home": {"team": {"name": YANKEES}},
                                "away": {"team": {"name": RED_SOX}},
                            },
                        },
                    ],
                }
            ]
        }
        rows = oam.parse_schedule(payload)
        self.assertEqual([r["game_pk"] for r in rows], [1])
        self.assertEqual(rows[0]["game_date"], pd.Timestamp("2025-06-01 19:05"))
        self.assertEqual(str(rows[0]["local_date"]), "2025-06-01")
        self.assertEqual(rows[0]["status"], "Final")

    def test_fetch_asks_for_each_year_in_range(self) -> None:
        calls: list[dict[str, object]] = []

        class Response:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, object]:
                return {"dates": []}

        def get(url: str, params: dict[str, object], timeout: int) -> Response:
            calls.append(params)
            return Response()

        frame = oam.fetch_schedule(get)
        self.assertTrue(frame.empty)
        self.assertEqual(
            [c["startDate"] for c in calls], ["2024-01-01", "2025-01-01", "2026-01-01"]
        )


class TestRunWritesTheTable(unittest.TestCase):
    def test_run_writes_one_row_per_event(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver")
        connection.execute("CREATE SCHEMA bronze")
        connection.execute(
            """CREATE TABLE bronze.mlb_schedule_games (game_pk INTEGER, game_date TIMESTAMP,
               local_date DATE, home_team VARCHAR, away_team VARCHAR, game_type VARCHAR,
               status VARCHAR)"""
        )
        connection.execute(
            """INSERT INTO bronze.mlb_schedule_games VALUES
               (7, '2025-06-01 19:05', '2025-06-01', 'New York Yankees', 'Boston Red Sox',
                'R', 'Final')"""
        )
        connection.execute(
            """CREATE TABLE silver.odds_api_events (requested_ts TIMESTAMPTZ, event_id VARCHAR,
               commence_ts TIMESTAMPTZ, home_team VARCHAR, away_team VARCHAR)"""
        )
        connection.execute(
            """INSERT INTO silver.odds_api_events VALUES
               ('2025-06-01T22:00:00Z', 'a', '2025-06-01T23:05:00Z',
                'New York Yankees', 'Boston Red Sox'),
               ('2025-06-01T22:15:00Z', 'a', '2025-06-01T23:05:00Z',
                'New York Yankees', 'Boston Red Sox')"""
        )
        matched = oam.run(connection)
        self.assertEqual(len(matched), 1)
        self.assertEqual(
            query_int(connection, "SELECT count(*) FROM silver.odds_api_event_games"), 1
        )
        self.assertEqual(
            query_int(connection, "SELECT game_pk FROM silver.odds_api_event_games"), 7
        )
        connection.close()


if __name__ == "__main__":
    unittest.main()
