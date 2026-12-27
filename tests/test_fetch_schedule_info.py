"""Tests for src/mlb/fetch_schedule_info.py on a hand-made schedule response."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import duckdb
import pandas as pd
import requests

from src.mlb import fetch_schedule_info as fs
from src.warehouse.warehouse_meta import DataQualityError


def game(pk: int = 566905, **changes: Any) -> dict[str, Any]:
    """A game as the API returns it with the project's hydrations (Rogers Centre, 2019)."""
    base: dict[str, Any] = {
        "gamePk": pk,
        "gameType": "R",
        "season": "2019",
        "gameDate": "2019-07-01T17:07:00Z",
        "officialDate": "2019-07-01",
        "status": {"detailedState": "Final"},
        "teams": {"home": {"team": {"id": 141}}, "away": {"team": {"id": 111}}},
        "venue": {
            "id": 14,
            "name": "Rogers Centre",
            "location": {
                "defaultCoordinates": {"latitude": 43.64155, "longitude": -79.38915},
                "azimuthAngle": 345.0,
                "elevation": 270,
            },
            "timeZone": {"id": "America/Toronto"},
            "fieldInfo": {
                "capacity": 49286,
                "turfType": "Artificial Turf",
                "roofType": "Retractable",
                "leftLine": 328,
                "leftCenter": 375,
                "center": 404,
                "rightCenter": 375,
                "rightLine": 328,
            },
        },
        "gameInfo": {
            "attendance": 29339,
            "firstPitch": "2019-07-01T17:21:00.000Z",
            "gameDurationMinutes": 152,
        },
        "gameNumber": 1,
        "doubleHeader": "N",
        "dayNight": "day",
        "scheduledInnings": 9,
        "gamesInSeries": 4,
        "seriesGameNumber": 4,
    }
    base.update(changes)
    return base


def payload(*games: dict[str, Any]) -> dict[str, Any]:
    return {"dates": [{"games": list(games)}]}


class FakeResponse:
    def __init__(self, body: dict[str, Any], status: int = 200) -> None:
        self.body, self.status = body, status

    def json(self) -> Any:
        return self.body

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise requests.HTTPError(str(self.status))


class TestParse(unittest.TestCase):
    def test_every_field_is_read_from_its_place(self) -> None:
        (row,) = fs.parse_games(payload(game()))
        self.assertEqual(list(row), list(fs.COLUMNS))
        self.assertEqual(row["game_pk"], 566905)
        self.assertEqual(row["season"], 2019)
        self.assertEqual(row["official_date"], "2019-07-01")
        self.assertEqual(row["home_team_id"], 141)
        self.assertEqual(row["away_team_id"], 111)
        self.assertEqual(row["venue_id"], 14)
        self.assertEqual(row["venue_time_zone"], "America/Toronto")
        self.assertEqual(row["venue_azimuth"], 345.0)
        self.assertEqual(row["venue_elevation_ft"], 270)
        self.assertEqual(row["venue_latitude"], 43.64155)
        self.assertEqual(row["capacity"], 49286)
        self.assertEqual(
            [
                row[c]
                for c in (
                    "left_line_ft",
                    "left_center_ft",
                    "center_ft",
                    "right_center_ft",
                    "right_line_ft",
                )
            ],
            [328, 375, 404, 375, 328],
        )
        self.assertEqual(row["attendance"], 29339)
        self.assertEqual(row["game_duration_minutes"], 152)
        self.assertEqual(row["series_game_number"], 4)
        self.assertEqual(row["games_in_series"], 4)
        self.assertEqual(row["day_night"], "day")
        self.assertEqual(row["double_header"], "N")

    def test_only_regular_season_games_are_kept(self) -> None:
        rows = fs.parse_games(payload(game(1), game(2, gameType="S"), game(3, gameType="W")))
        self.assertEqual([r["game_pk"] for r in rows], [1])

    def test_missing_pieces_become_none_not_errors(self) -> None:
        bare = game(5)
        del bare["gameInfo"], bare["venue"]["fieldInfo"], bare["venue"]["timeZone"]
        (row,) = fs.parse_games(payload(bare))
        self.assertIsNone(row["attendance"])
        self.assertIsNone(row["capacity"])
        self.assertIsNone(row["venue_time_zone"])
        self.assertEqual(row["venue_id"], 14)

    def test_a_response_without_dates_has_no_rows(self) -> None:
        self.assertEqual(fs.parse_games({}), [])


class TestFetchAndCache(unittest.TestCase):
    def test_a_season_is_one_request_with_the_hydrations(self) -> None:
        calls: list[dict[str, Any]] = []

        def get(url: str, params: dict[str, Any], timeout: int) -> FakeResponse:
            calls.append({"url": url, **params})
            return FakeResponse(payload(game()))

        fs.fetch_season(2019, get)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["gameType"], "R")
        self.assertEqual(calls[0]["startDate"], "2019-01-01")
        self.assertEqual(calls[0]["endDate"], "2019-12-31")
        self.assertIn("fieldInfo", calls[0]["hydrate"])
        self.assertIn("gameInfo", calls[0]["hydrate"])

    def test_an_empty_season_is_refused_and_not_cached(self) -> None:
        with self.assertRaises(ValueError):
            fs.fetch_season(2019, lambda *a, **k: FakeResponse({"dates": []}))

    def test_a_failed_request_is_retried(self) -> None:
        attempts: list[int] = []

        def get(url: str, params: dict[str, Any], timeout: int) -> FakeResponse:
            attempts.append(1)
            return FakeResponse(payload(game()), status=500 if len(attempts) < 2 else 200)

        with mock.patch("time.sleep"):
            fs.fetch_season(2019, get)
        self.assertEqual(len(attempts), 2)

    def test_the_cache_is_read_and_a_cached_season_is_not_asked_for_again(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            asked: list[int] = []

            def get(url: str, params: dict[str, Any], timeout: int) -> FakeResponse:
                year = int(params["startDate"][:4])
                asked.append(year)
                return FakeResponse(
                    payload(game(year * 10, season=str(year), officialDate=f"{year}-07-01"))
                )

            fs.download(directory, get)
            self.assertEqual(asked, list(fs.SEASONS))
            fs.download(directory, get)
            self.assertEqual(len(asked), len(fs.SEASONS))  # nothing asked twice
            fs.download(directory, get, refresh=True)
            self.assertEqual(len(asked), 2 * len(fs.SEASONS))
            frame = fs.read_cache(directory)
            self.assertEqual(len(frame), len(fs.SEASONS))
            self.assertEqual(list(frame.columns), list(fs.COLUMNS))

    def test_a_missing_season_file_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "2016.json").write_text(json.dumps(payload(game())))
            with self.assertRaises(FileNotFoundError):
                fs.read_cache(Path(folder))

    def test_a_postponed_game_keeps_the_listing_it_was_played_in(self) -> None:
        postponed = game(7, status={"detailedState": "Postponed"}, seriesGameNumber=2)
        postponed["venue"] = {**postponed["venue"], "id": 2756, "name": "Sahlen Field"}
        played = game(7, seriesGameNumber=3)
        other = game(8)
        frame = pd.DataFrame(
            fs.parse_games(payload(postponed, other, played)), columns=list(fs.COLUMNS)
        )
        kept = fs.one_listing_per_game(frame)
        self.assertEqual(kept["game_pk"].tolist(), [8, 7])
        row = kept.set_index("game_pk").loc[7]
        self.assertEqual(
            (row["status"], row["venue_id"], row["series_game_number"]), ("Final", 14, 3)
        )

    def test_a_suspended_game_keeps_where_it_started_and_an_unplayed_game_its_first(self) -> None:
        started = game(7, gameDate="2019-05-19T17:10:00Z")
        finished = game(7, gameDate="2019-09-07T00:15:00Z")
        finished["venue"] = {**finished["venue"], "id": 10}
        first = game(9, status={"detailedState": "Postponed"}, gameDate="2019-04-01T17:00:00Z")
        second = game(9, status={"detailedState": "Cancelled"}, gameDate="2019-04-02T17:00:00Z")
        rows = fs.parse_games(payload(started, finished, first, second))
        kept = fs.one_listing_per_game(pd.DataFrame(rows, columns=list(fs.COLUMNS)))
        by_pk = kept.set_index("game_pk")
        self.assertEqual(by_pk.loc[7, "venue_id"], 14)
        self.assertEqual(by_pk.loc[9, "status"], "Postponed")

    def test_a_game_listed_twice_keeps_the_first_instance(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for season in fs.SEASONS:
                body = payload(
                    game(7, season=str(season)), game(7, season=str(season), gameDate="x")
                )
                (Path(folder) / f"{season}.json").write_text(json.dumps(body))
            frame = fs.read_cache(Path(folder))
            self.assertEqual(frame["game_pk"].is_unique, True)


class TestGates(unittest.TestCase):
    def check(self, seasons: range, games_per_season: int, missing: int = 0) -> None:
        """Run the gates on a table of ``games_per_season`` games in each of ``seasons``."""
        with duckdb.connect() as connection:
            connection.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver")
            connection.execute(
                f"""CREATE TABLE {fs.TABLE} AS
                    SELECT season * 10000 + number AS game_pk, season, 1 AS venue_id,
                           'UTC' AS venue_time_zone, 180 AS game_duration_minutes,
                           'Final' AS status, DATE '2020-01-01' AS official_date
                    FROM range({seasons.start}, {seasons.stop}) s(season),
                         range({games_per_season}) n(number)"""
            )
            connection.execute(
                f"""CREATE TABLE silver.games AS
                    SELECT game_pk, official_date AS local_date FROM {fs.TABLE}"""
            )
            connection.execute(f"DELETE FROM {fs.TABLE} WHERE game_pk % 10000 < {missing}")
            fs.enforce(connection, fs.quality_report(connection), persist=False)

    def test_new_seasons_never_fail_the_gates(self) -> None:
        self.check(range(2000, 2028), 2_430)
        self.check(range(2000, 2041), 2_430)

    def test_extra_games_in_a_season_and_lost_games_do(self) -> None:
        with self.assertRaisesRegex(DataQualityError, "largest_season_games"):
            self.check(range(2025, 2027), 2_900)  # e.g. spring training mixed in
        with self.assertRaisesRegex(DataQualityError, "games_without_row"):
            self.check(range(2025, 2027), 2_430, missing=1)


class TestTypedTable(unittest.TestCase):
    def test_the_bronze_select_types_the_columns(self) -> None:
        frame = pd.DataFrame(fs.parse_games(payload(game())), columns=list(fs.COLUMNS))
        connection = duckdb.connect(":memory:")
        connection.register("schedule_info_frame", frame)
        described = connection.execute(f"DESCRIBE {fs.select_sql()}").fetchall()
        types = {str(row[0]): str(row[1]) for row in described}
        self.assertEqual(types["game_pk"], "BIGINT")
        self.assertEqual(types["official_date"], "DATE")
        self.assertTrue(types["game_datetime_utc"].startswith("TIMESTAMP WITH TIME ZONE"))
        self.assertEqual(types["venue_latitude"], "DOUBLE")
        self.assertEqual(types["left_line_ft"], "INTEGER")
        row = connection.execute(fs.select_sql()).fetchone()
        assert row is not None
        self.assertEqual(len(row), len(fs.COLUMNS))

    def test_the_input_is_not_changed(self) -> None:
        original = payload(game())
        snapshot = copy.deepcopy(original)
        fs.parse_games(original)
        self.assertEqual(original, snapshot)


if __name__ == "__main__":
    unittest.main()
