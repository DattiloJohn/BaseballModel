"""Tests for src/mlb/fetch_mlb_games.py: payload validation, starter identification, loading.

Hand-built Stats API payloads — no network. The parser was also checked against real
cached payloads from 2016, 2020 and 2024 during the refactor.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest import mock

import duckdb
import pandas as pd
from pydantic import ValidationError

from src.mlb import fetch_mlb_games as fmg
from tests.support import query_int, query_value

JsonObject = dict[str, object]


def _pitching(innings: str, hits: int = 5, games_started: int = 0) -> JsonObject:
    return {
        "gamesStarted": games_started,
        "inningsPitched": innings,
        "hits": hits,
        "runs": 2,
        "earnedRuns": 2,
        "baseOnBalls": 1,
        "strikeOuts": 6,
        "homeRuns": 1,
        "numberOfPitches": 95,
        "strikes": 60,
        "era": "3.00",  # an unmodelled field the parser must ignore
    }


def _player(name: str, position_code: str, pitching: JsonObject | None = None) -> JsonObject:
    return {
        "person": {"fullName": name},
        "position": {"code": position_code},
        "stats": {"pitching": pitching or {}, "batting": {}},
        "gameStatus": {"isCurrentBatter": False},
    }


TEAM_STATS: JsonObject = {
    "batting": {"atBats": 34, "runs": 4, "hits": 9, "strikeOuts": 8, "baseOnBalls": 3,
                "doubles": 2, "triples": 0, "homeRuns": 1},
    "pitching": {"hits": 7, "baseOnBalls": 2, "strikeOuts": 10, "homeRuns": 1,
                 "inningsPitched": "9.0"},
}  # fmt: skip


def _team(
    team_id: object,
    starter_id: int,
    reliever_id: int,
    *,
    starter_innings: str = "6.2",
    credit_start: bool = True,
    has_pitchers: bool = True,
    has_team_stats: bool = True,
    runs: int = 4,
) -> JsonObject:
    """One boxscore side: a position player, the starter and then a reliever (2.1 IP)."""
    players: JsonObject = {"ID100": _player("Center Fielder", "8")}
    if has_pitchers:
        # the reliever precedes the starter in ``players``, which is not appearance order
        players[f"ID{reliever_id}"] = _player("Reliever", "1", _pitching("2.1", hits=1))
        players[f"ID{starter_id}"] = _player(
            "Starter", "1", _pitching(starter_innings, games_started=int(credit_start))
        )
    team: JsonObject = {
        "team": {"id": team_id, "name": f"Team {team_id}"},
        "players": players,
        "pitchers": [starter_id, reliever_id] if has_pitchers else [],
    }
    if has_team_stats:
        batting = {**cast(JsonObject, TEAM_STATS["batting"]), "runs": runs}
        team["teamStats"] = {**TEAM_STATS, "batting": batting}
    return team


def _boxscore(away: JsonObject | None = None, home: JsonObject | None = None) -> JsonObject:
    return {
        "teams": {
            "away": away if away is not None else _team(110, 501, 502, runs=3),
            "home": home if home is not None else _team(147, 601, 602, runs=5),
        }
    }


def _record(boxscore: JsonObject) -> fmg.BoxscoreRecord:
    return fmg.boxscore_record(1, fmg.BoxscoreResponse.model_validate(boxscore))


class TestBoxscoreRecord(unittest.TestCase):
    def test_flat_row_carries_raw_values(self) -> None:
        record = _record(_boxscore())
        self.assertEqual(record["gamePk"], 1)
        self.assertEqual((record["awayID"], record["homeID"]), (110, 147))
        self.assertEqual((record["away_score"], record["home_score"]), (3, 5))
        self.assertEqual(record["awayBatting2B"], 2)
        self.assertEqual(record["homePitchingIP"], "9.0")

    def test_starter_is_the_pitcher_credited_with_the_start(self) -> None:
        record = _record(_boxscore())
        self.assertEqual((record["awaySP_ID"], record["awaySP_name"]), ("501", "Starter"))
        self.assertEqual(record["awaySP_IP"], "6.2")
        self.assertEqual(record["awaySP_PC"], 95)

    def test_opener_is_the_starter_even_when_a_reliever_pitches_longer(self) -> None:
        opener = _team(147, 601, 602, starter_innings="1.0")
        self.assertEqual(_record(_boxscore(home=opener))["homeSP_ID"], "601")

    def test_start_credit_beats_appearance_order(self) -> None:
        team = _team(147, 601, 602)
        team["pitchers"] = [602, 601]
        self.assertEqual(_record(_boxscore(home=team))["homeSP_ID"], "601")

    def test_first_listed_pitcher_without_a_start_credit(self) -> None:
        uncredited = _team(110, 501, 502, starter_innings="1.0", credit_start=False)
        self.assertEqual(_record(_boxscore(away=uncredited))["awaySP_ID"], "501")

    def test_side_without_any_pitcher_has_no_starter(self) -> None:
        record = _record(_boxscore(away=_team(110, 501, 502, has_pitchers=False)))
        self.assertIsNone(record["awaySP_ID"])
        self.assertIsNone(record["awaySP_IP"])

    def test_record_columns_follow_the_bronze_naming(self) -> None:
        record = _record(_boxscore())
        self.assertEqual(len(record), 5 + 2 * (2 + 9 + 8 + 5))
        self.assertIn("homeSP_STR", record)


class TestPayloadValidation(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name)
        patcher = mock.patch.object(
            fmg, "boxscore_cache_path", lambda game_pk: self.cache / f"{game_pk}.json.gz"
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_game_is_requested_once(self) -> None:
        with mock.patch.object(fmg, "fetch_json", return_value=_boxscore()) as request:
            first = fmg.fetch_boxscore(1)
            second = fmg.fetch_boxscore(1)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(first, second)
        self.assertEqual([path.name for path in self.cache.iterdir()], ["1.json.gz"])

    def test_missing_required_field_is_rejected(self) -> None:
        boxscore = _boxscore(home=_team(147, 601, 602, has_team_stats=False))
        with self.assertRaises(ValidationError):
            fmg.BoxscoreResponse.model_validate(boxscore)

    def test_wrong_type_is_rejected_not_coerced(self) -> None:
        with self.assertRaises(ValidationError):
            fmg.BoxscoreResponse.model_validate(_boxscore(away=_team("110", 501, 502)))

    def test_unparseable_game_is_skipped(self) -> None:
        with mock.patch.object(fmg, "fetch_json", return_value={"teams": {}}):
            self.assertIsNone(fmg.fetch_boxscore(1))
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_a_game_nobody_batted_in_is_skipped(self) -> None:
        listed = _boxscore()
        for side in cast(dict[str, JsonObject], listed["teams"]).values():
            stats = cast(JsonObject, side["teamStats"])
            side["teamStats"] = {**stats, "batting": {"atBats": 0, "runs": 0}}
        with mock.patch.object(fmg, "fetch_json", return_value=listed):
            self.assertIsNone(fmg.fetch_boxscore(1))

    def test_unreachable_game_is_skipped(self) -> None:
        with mock.patch.object(fmg, "fetch_json", return_value=None):
            self.assertIsNone(fmg.fetch_boxscore(1))

    def test_schedule_keeps_only_official_regular_season_games(self) -> None:
        def game(game_pk: int, state: str, game_type: str) -> JsonObject:
            side = {"team": {"id": 1, "name": "A"}}
            return {
                "gamePk": game_pk,
                "gameDate": "2024-04-01T17:05:00Z",
                "gameType": game_type,
                "status": {"detailedState": state},
                "teams": {"away": side, "home": side},
            }

        schedule = fmg.ScheduleResponse.model_validate(
            {
                "dates": [
                    {
                        "games": [
                            game(1, "Final", "R"),
                            game(2, "Postponed", "R"),
                            game(3, "Final", "S"),
                            game(4, "Completed Early", "R"),  # official rain-shortened game
                            game(5, "Suspended", "R"),
                        ]
                    }
                ]
            }
        )
        frame = fmg.schedule_frame(schedule, 2024)
        self.assertEqual(frame["game_id"].tolist(), [1, 4])
        self.assertEqual(frame["season"].tolist(), [2024, 2024])

    def test_a_suspended_game_is_kept_once_under_its_start_date(self) -> None:
        def final_game(game_date: str) -> JsonObject:
            return {
                "gamePk": 7,
                "gameDate": game_date,
                "gameType": "R",
                "status": {"detailedState": "Final"},
                "teams": {
                    "away": {"team": {"id": 1, "name": "Away"}},
                    "home": {"team": {"id": 2, "name": "Home"}},
                },
            }

        schedule = fmg.ScheduleResponse.model_validate(
            {
                "dates": [
                    {"games": [final_game("2025-05-19T23:40:00Z")]},
                    {"games": [final_game("2025-05-21T17:10:00Z")]},
                ]
            }
        )
        frame = fmg.schedule_frame(schedule, 2025)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame["game_date"].iloc[0], "2025-05-19T23:40:00Z")


class TestLoadInto(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.games = pd.DataFrame({"game_pk": [1, 2], "game_id": [1, 2], "home_score": [3, 4]})

    def tearDown(self) -> None:
        self.connection.close()

    def test_first_load_creates_the_table_and_records_the_build(self) -> None:
        self.assertEqual(fmg.load_into(self.connection, self.games), 2)
        self.assertEqual(query_int(self.connection, "SELECT count(*) FROM bronze.mlb_boxscore"), 2)
        builder = query_value(
            self.connection,
            "SELECT builder FROM meta.build_state WHERE table_name = 'bronze.mlb_boxscore'",
        )
        self.assertEqual(builder, fmg.BOXSCORE_BUILD.builder)

    def test_reloading_is_idempotent_and_aligns_to_the_schema(self) -> None:
        fmg.load_into(self.connection, self.games)
        built_at = query_value(self.connection, "SELECT built_at FROM meta.build_state")
        partial_columns = pd.DataFrame({"game_pk": [2, 3], "game_id": [2, 3]})
        self.assertEqual(fmg.load_into(self.connection, partial_columns), 1)
        self.assertEqual(fmg.load_into(self.connection, partial_columns), 0)
        new_game_score = query_value(
            self.connection, "SELECT home_score FROM bronze.mlb_boxscore WHERE game_pk = 3"
        )
        self.assertIsNone(new_game_score)
        self.assertNotEqual(
            query_value(self.connection, "SELECT built_at FROM meta.build_state"), built_at
        )
        self.assertEqual(query_int(self.connection, "SELECT count(*) FROM meta.ingest_log"), 3)


class TestSeasonWithoutGames(unittest.TestCase):
    def test_a_season_before_its_first_final_is_empty(self) -> None:
        empty = fmg.schedule_frame(fmg.ScheduleResponse.model_validate({"dates": []}), 2027)
        self.assertEqual(list(empty.columns), fmg.SCHEDULE_COLUMNS)
        with mock.patch.object(fmg, "fetch_schedule", return_value=empty):
            self.assertTrue(fmg.fetch_seasons([2027]).empty)


if __name__ == "__main__":
    unittest.main()


class TestKnownGamesAreSkipped(unittest.TestCase):
    def test_stored_games_are_not_downloaded(self) -> None:
        schedule = pd.DataFrame({"game_id": [1, 2, 3], "season": 2024})
        requested: list[list[int]] = []

        def fake_boxscores(game_pks: list[int], season: int, max_workers: int) -> pd.DataFrame:
            requested.append(game_pks)
            return pd.DataFrame({"gamePk": game_pks})

        with (
            mock.patch.object(fmg, "fetch_schedule", return_value=schedule),
            mock.patch.object(fmg, "_fetch_boxscores", side_effect=fake_boxscores),
        ):
            games = fmg.fetch_seasons([2024], known_game_pks=frozenset({1, 3}))
            self.assertEqual(requested, [[2]])
            self.assertEqual(games["game_pk"].tolist(), [2])
            self.assertTrue(fmg.fetch_seasons([2024], known_game_pks=frozenset({1, 2, 3})).empty)
