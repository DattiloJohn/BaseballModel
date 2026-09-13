"""Tests for src/fetch_mlb_games.py: payload validation, starter identification, loading.

Hand-built Stats API payloads — no network. The parser was also checked against real
cached payloads from 2016, 2020 and 2024 during the refactor.
"""

from __future__ import annotations

import unittest
from unittest import mock

import duckdb
import pandas as pd
from pydantic import ValidationError

from src import fetch_mlb_games as fmg
from tests.support import query_int, query_value

JsonObject = dict[str, object]


def _pitching(innings: str, hits: int = 5) -> JsonObject:
    return {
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


def _player(
    name: str, position_code: str, pitching: JsonObject | None = None, is_starter: bool = False
) -> JsonObject:
    game_status: JsonObject = {"isCurrentBatter": False}
    if is_starter:
        game_status["isStarter"] = True
    return {
        "person": {"fullName": name},
        "position": {"code": position_code},
        "stats": {"pitching": pitching or {}, "batting": {}},
        "gameStatus": game_status,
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
    flag_reliever_as_starter: bool = False,
    innings_recorded: bool = True,
    has_pitchers: bool = True,
    has_team_stats: bool = True,
) -> JsonObject:
    """One boxscore side: a position player, a reliever (2.1 IP) and a starter (6.2 IP)."""
    players: JsonObject = {"ID100": _player("Center Fielder", "8")}
    if has_pitchers:
        reliever_innings, starter_innings = ("2.1", "6.2") if innings_recorded else ("", "")
        players[f"ID{reliever_id}"] = _player(
            "Reliever",
            "1",
            _pitching(reliever_innings, hits=1),
            is_starter=flag_reliever_as_starter,
        )
        players[f"ID{starter_id}"] = _player("Starter", "1", _pitching(starter_innings))
    team: JsonObject = {
        "team": {"id": team_id, "name": f"Team {team_id}"},
        "players": players,
        "pitchers": [starter_id, reliever_id] if has_pitchers else [],
    }
    if has_team_stats:
        team["teamStats"] = TEAM_STATS
    return team


def _boxscore(away: JsonObject | None = None, home: JsonObject | None = None) -> JsonObject:
    return {
        "teams": {
            "away": away if away is not None else _team(110, 501, 502),
            "home": home if home is not None else _team(147, 601, 602),
        }
    }


LINESCORE: JsonObject = {"teams": {"away": {"runs": 3}, "home": {"runs": 5}}}


def _record(boxscore: JsonObject) -> fmg.BoxscoreRecord:
    return fmg.boxscore_record(
        1,
        fmg.BoxscoreResponse.model_validate(boxscore),
        fmg.LinescoreResponse.model_validate(LINESCORE),
    )


class TestBoxscoreRecord(unittest.TestCase):
    def test_flat_row_carries_raw_values(self) -> None:
        record = _record(_boxscore())
        self.assertEqual(record["gamePk"], 1)
        self.assertEqual((record["awayID"], record["homeID"]), (110, 147))
        self.assertEqual((record["away_score"], record["home_score"]), (3, 5))
        self.assertEqual(record["awayBatting2B"], 2)
        self.assertEqual(record["homePitchingIP"], "9.0")

    def test_starter_is_the_longest_outing_without_a_flag(self) -> None:
        record = _record(_boxscore())
        self.assertEqual((record["awaySP_ID"], record["awaySP_name"]), ("501", "Starter"))
        self.assertEqual(record["awaySP_IP"], "6.2")
        self.assertEqual(record["awaySP_PC"], 95)

    def test_is_starter_flag_wins(self) -> None:
        flagged = _team(147, 601, 602, flag_reliever_as_starter=True)
        self.assertEqual(_record(_boxscore(home=flagged))["homeSP_ID"], "602")

    def test_first_listed_pitcher_when_no_innings_are_recorded(self) -> None:
        unrecorded = _team(110, 501, 502, innings_recorded=False)
        self.assertEqual(_record(_boxscore(away=unrecorded))["awaySP_ID"], "501")

    def test_side_without_any_pitcher_has_no_starter(self) -> None:
        record = _record(_boxscore(away=_team(110, 501, 502, has_pitchers=False)))
        self.assertIsNone(record["awaySP_ID"])
        self.assertIsNone(record["awaySP_IP"])

    def test_record_columns_follow_the_bronze_naming(self) -> None:
        record = _record(_boxscore())
        self.assertEqual(len(record), 5 + 2 * (2 + 9 + 8 + 5))
        self.assertIn("homeSP_STR", record)


class TestPayloadValidation(unittest.TestCase):
    def test_missing_required_field_is_rejected(self) -> None:
        boxscore = _boxscore(home=_team(147, 601, 602, has_team_stats=False))
        with self.assertRaises(ValidationError):
            fmg.BoxscoreResponse.model_validate(boxscore)

    def test_wrong_type_is_rejected_not_coerced(self) -> None:
        with self.assertRaises(ValidationError):
            fmg.BoxscoreResponse.model_validate(_boxscore(away=_team("110", 501, 502)))

    def test_unparseable_game_is_skipped(self) -> None:
        with mock.patch.object(fmg, "fetch_json", side_effect=[{"teams": {}}, LINESCORE]):
            self.assertIsNone(fmg.fetch_boxscore(1))

    def test_unreachable_game_is_skipped(self) -> None:
        with mock.patch.object(fmg, "fetch_json", return_value=None):
            self.assertIsNone(fmg.fetch_boxscore(1))

    def test_schedule_keeps_only_final_regular_season_games(self) -> None:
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
                        ]
                    }
                ]
            }
        )
        frame = fmg.schedule_frame(schedule, 2024)
        self.assertEqual(frame["game_id"].tolist(), [1])
        self.assertEqual(frame["season"].tolist(), [2024])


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


if __name__ == "__main__":
    unittest.main()
