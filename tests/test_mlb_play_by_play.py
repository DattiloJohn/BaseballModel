"""Tests for src/mlb/mlb_play_by_play.py: parsing, the cache, the build and the quality gates.

A hand-built ``playByPlay`` response and an in-memory DuckDB; no network, no warehouse.
"""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd
import requests

from src.mlb import mlb_play_by_play as pbp
from src.warehouse.warehouse_meta import DataQualityError, SeasonsLostError
from tests.support import create_table, query_int, query_value

JsonObject = dict[str, object]

GAME_PK = 1
SEASON = 2024
HOME_STARTER = 201
AWAY_STARTER = 401


def _pitch(number: int, code: str, *, kind: str = "pitch") -> JsonObject:
    return {
        "type": kind,
        "isPitch": kind == "pitch",
        "pitchNumber": number,
        "details": {"code": code, "description": code, "isOut": False, "type": {"code": "FF"}},
        "count": {"balls": 0, "strikes": 0, "outs": 0},
        "startTime": "2024-04-01T23:10:00.000Z",
        "pitchData": {"startSpeed": 95.0},
    }


def _runner(runner_id: int, start: str | None, end: str | None, **details: object) -> JsonObject:
    return {
        "movement": {"start": start, "end": end, "isOut": end is None},
        "details": {"runner": {"id": runner_id, "fullName": f"P{runner_id}"}, **details},
        "credits": [{"player": {"id": 8}, "position": {"code": "8"}, "credit": "f_fielded_ball"}],
    }


def _play(
    index: int, top: bool, batter: int, pitcher: int, score: tuple[int, int], **parts: object
) -> JsonObject:
    return {
        "atBatIndex": index,
        "about": {
            "inning": 1,
            "halfInning": "top" if top else "bottom",
            "isTopInning": top,
            "startTime": "2024-04-01T23:10:00.000Z",
        },
        "matchup": {"batter": {"id": batter}, "pitcher": {"id": pitcher}},
        "result": {"event": parts.get("event"), "awayScore": score[0], "homeScore": score[1]},
        "count": {"outs": parts.get("outs", 0)},
        "playEvents": parts.get("events", []),
        "runners": parts.get("runners", []),
    }


def game_payload() -> JsonObject:
    """Three plate appearances: a single, a two-run homer, a strikeout. Final 2-0."""
    status_change = {"type": "action", "isPitch": False, "player": {"id": 999}, "details": {}}
    return {
        "copyright": "test",
        "allPlays": [
            _play(
                0, True, 101, HOME_STARTER, (0, 0), event="Single",
                events=[
                    status_change, _pitch(1, "B"), _pitch(2, "VP", kind="no_pitch"),
                    _pitch(3, "X"),
                ],
                runners=[_runner(101, None, "1B", movementReason=None)],
            ),
            _play(
                1, True, 102, HOME_STARTER, (2, 0), event="Home Run",
                events=[_pitch(1, "X")],
                runners=[
                    _runner(101, "1B", "score", earned=True,
                            responsiblePitcher={"id": HOME_STARTER}),
                    _runner(102, None, "score", earned=True,
                            responsiblePitcher={"id": HOME_STARTER}),
                ],
            ),
            _play(
                2, False, 301, AWAY_STARTER, (2, 0), event="Strikeout", outs=1,
                events=[_pitch(1, "S"), _pitch(2, "S"), _pitch(3, "S")],
                runners=[_runner(301, None, None)],
            ),
        ],
    }  # fmt: skip


def body(payload: JsonObject) -> bytes:
    return json.dumps(payload).encode()


class TestParse(unittest.TestCase):
    def test_rows_per_table_and_keys(self) -> None:
        parsed = pbp.parse_game(GAME_PK, SEASON, game_payload()).rows
        counts = {table: len(rows) for table, rows in parsed.items()}
        self.assertEqual(
            counts,
            {
                "bronze.mlb_pbp_plays": 3,
                "bronze.mlb_pbp_events": 8,
                "bronze.mlb_pbp_runners": 4,
                "bronze.mlb_pbp_credits": 4,
            },
        )
        events = parsed["bronze.mlb_pbp_events"]
        self.assertEqual([row["event_index"] for row in events[:4]], [0, 1, 2, 3])
        self.assertEqual(events[0]["player_id"], 999)
        self.assertEqual(events[2]["event_kind"], "no_pitch")
        self.assertEqual(events[1]["pitch_type"], "FF")
        credit = parsed["bronze.mlb_pbp_credits"][2]
        self.assertEqual(
            (credit["at_bat_index"], credit["runner_index"], credit["credit_index"]), (1, 1, 0)
        )

    def test_nested_values_and_missing_ones(self) -> None:
        parsed = pbp.parse_game(GAME_PK, SEASON, game_payload()).rows
        play = parsed["bronze.mlb_pbp_plays"][1]
        self.assertEqual(
            (play["game_pk"], play["season"], play["batter_id"], play["away_score"]),
            (GAME_PK, SEASON, 102, 2),
        )
        self.assertIsNone(play["bat_side"])  # absent in the payload
        runner = parsed["bronze.mlb_pbp_runners"][1]
        self.assertEqual((runner["start_base"], runner["end_base"]), ("1B", "score"))
        self.assertEqual(runner["responsible_pitcher_id"], HOME_STARTER)

    def test_pitch_tracking_is_not_kept(self) -> None:
        columns = {column.name for column in pbp.EVENTS.columns}
        self.assertFalse(any("speed" in column for column in columns))

    def test_a_response_without_plays_is_refused(self) -> None:
        payloads: list[object] = [{}, {"allPlays": []}, {"allPlays": "x"}, []]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                pbp.parse_game(GAME_PK, SEASON, payload)

    def test_a_play_without_an_index_is_refused(self) -> None:
        payload = game_payload()
        plays = payload["allPlays"]
        assert isinstance(plays, list)
        del plays[1]["atBatIndex"]
        with self.assertRaises(ValueError):
            pbp.parse_game(GAME_PK, SEASON, payload)

    def test_typed_select_casts_every_column(self) -> None:
        sql = pbp.typed_select_sql(pbp.CREDITS, "frame")
        self.assertIn("CAST(game_pk AS BIGINT) AS game_pk", sql)
        self.assertIn("CAST(credit AS VARCHAR) AS credit", sql)
        self.assertEqual(sql.count("CAST("), len(pbp.CREDITS.keys) + len(pbp.CREDITS.columns))


class TestCache(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.game = pbp.CachedGame(game_pk=GAME_PK, season=SEASON)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_a_game_is_cached_as_sent(self) -> None:
        sent = body(game_payload())
        self.assertTrue(pbp.download_game(self.directory, self.game, lambda _pk: sent))
        path = pbp.cache_path(self.directory, self.game)
        self.assertEqual(path, self.directory / "2024" / "1.json.gz")
        self.assertEqual(gzip.decompress(path.read_bytes()), sent)
        self.assertEqual(pbp.read_cached(self.directory, self.game), game_payload())
        self.assertEqual(list(path.parent.glob("*.partial")), [])
        self.assertEqual(pbp.cached_games(self.directory, (SEASON,)), [self.game])

    def test_failed_or_empty_responses_are_not_cached(self) -> None:
        def refuse(_pk: int) -> bytes:
            raise requests.ConnectionError("down")

        for fetch in (refuse, lambda _pk: b"not json", lambda _pk: body({"allPlays": []})):
            with self.subTest(fetch=fetch):
                self.assertFalse(pbp.download_game(self.directory, self.game, fetch))
        self.assertFalse(pbp.cache_path(self.directory, self.game).exists())

    def test_download_reports_the_failures(self) -> None:
        games = [pbp.CachedGame(game_pk=pk, season=SEASON) for pk in (1, 2, 3)]

        def fetch(game_pk: int) -> bytes:
            return body(game_payload() if game_pk != 2 else {})

        summary = pbp.download(self.directory, games, workers=2, fetch=fetch)
        self.assertEqual(
            summary.model_dump(), {"requested": 3, "cached": 2, "failed_game_pks": [2]}
        )

    def test_only_uncached_games_are_downloaded(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver")
        create_table(
            connection,
            "silver.games",
            pd.DataFrame({"game_pk": [1, 2, 3], "season": [2024, 2024, 2025]}),
        )
        pbp.write_cached(self.directory, self.game, body(game_payload()))
        games = pbp.games_to_download(connection, self.directory, [2024])
        self.assertEqual(games, [pbp.CachedGame(game_pk=2, season=2024)])


class TestBuild(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        pbp.write_cached(
            self.directory, pbp.CachedGame(game_pk=GAME_PK, season=SEASON), body(game_payload())
        )
        self.connection = duckdb.connect(":memory:")
        for schema in ("silver", "bronze"):
            self.connection.execute(f"CREATE SCHEMA {schema}")
        create_table(
            self.connection,
            "silver.games",
            pd.DataFrame(
                {"game_pk": [GAME_PK], "season": [SEASON], "away_score": [2], "home_score": [0]}
            ),
        )
        create_table(
            self.connection,
            "bronze.mlb_boxscore",
            pd.DataFrame(
                {"game_pk": [GAME_PK], "awaySP_ID": [AWAY_STARTER], "homeSP_ID": [HOME_STARTER]}
            ),
        )
        create_table(
            self.connection,
            "silver.pitches",
            pd.DataFrame(
                {
                    "game_pk": [GAME_PK] * 7,
                    "at_bat_number": [1, 1, 1, 2, 3, 3, 3],
                    "pitch_number": [1, 2, 3, 1, 1, 2, 3],
                    "batter": [101, 101, 101, 102, 301, 301, 301],
                }
            ),
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_tables_are_typed_and_complete(self) -> None:
        written = pbp.build_tables(self.connection, self.directory, (SEASON,))
        self.assertEqual(written["bronze.mlb_pbp_events"], 8)
        self.assertEqual(
            query_value(
                self.connection,
                "SELECT typeof(start_time) FROM bronze.mlb_pbp_plays LIMIT 1",
            ),
            "TIMESTAMP WITH TIME ZONE",
        )
        self.assertEqual(
            query_int(
                self.connection,
                "SELECT epoch(start_time)::BIGINT FROM bronze.mlb_pbp_plays LIMIT 1",
            ),
            int(pd.Timestamp("2024-04-01T23:10:00Z").timestamp()),
        )
        self.assertEqual(
            query_int(self.connection, "SELECT count(*) FROM bronze.mlb_pbp_runners"), 4
        )

    def test_the_gates_pass_on_an_agreeing_game(self) -> None:
        pbp.build_tables(self.connection, self.directory, (SEASON,))
        report = pbp.quality_report(self.connection)
        self.assertEqual(report.games, 1)
        self.assertEqual(report.statcast_plate_appearances, 3)
        mismatches = report.model_dump(exclude={"games", "statcast_plate_appearances"})
        self.assertEqual(set(mismatches.values()), {0})
        pbp.enforce(self.connection, report, persist=False)

    def test_the_gates_catch_disagreements(self) -> None:
        pbp.build_tables(self.connection, self.directory, (SEASON,))
        self.connection.execute("UPDATE silver.games SET away_score = 3")
        self.connection.execute("UPDATE bronze.mlb_boxscore SET homeSP_ID = 7")
        self.connection.execute("DELETE FROM silver.pitches WHERE at_bat_number = 3 AND rowid = 4")
        self.connection.execute("INSERT INTO silver.games VALUES (2, 2024, 0, 0), (3, 2023, 0, 0)")
        report = pbp.quality_report(self.connection)
        self.assertEqual(report.final_score_mismatches, 1)
        self.assertEqual(report.scored_run_mismatches, 1)
        self.assertEqual(report.starter_mismatches, 1)
        self.assertEqual(report.statcast_pitch_count_mismatches, 1)
        self.assertEqual(report.games_without_plays, 1)  # 2023 was not built
        with self.assertRaises(DataQualityError):
            pbp.enforce(self.connection, report, persist=False)

    def test_a_build_may_not_drop_stored_seasons(self) -> None:
        pbp.build_tables(self.connection, self.directory, (SEASON,))
        self.connection.execute("UPDATE bronze.mlb_pbp_plays SET season = 2023")
        with self.assertRaisesRegex(SeasonsLostError, "2023"):
            pbp.build_tables(self.connection, self.directory, (SEASON,))
        self.assertGreater(
            query_int(self.connection, "SELECT count(*) FROM bronze.mlb_pbp_events"), 0
        )

    def test_no_cached_game_is_an_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            pbp.build_tables(self.connection, self.directory, (2016,))


if __name__ == "__main__":
    unittest.main()
