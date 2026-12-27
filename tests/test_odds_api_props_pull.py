"""Tests for src/odds/odds_api/props_pull.py: the plan, request times, cost, resume and errors.

Fake HTTP getters and an in-memory DuckDB only; no network call and no API key.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import duckdb
import requests

from src.odds.odds_api import props_pull as pp
from src.odds.odds_api.pull import DEFAULT_BOOKS, OddsApiError, credits_per_request, iso_utc
from tests.test_odds_api_pull import FakeResponse, RecordingGetter

KEY = "secret-key-123"
CUTOFF = dt.datetime(2025, 6, 1, 23, 10, tzinfo=dt.UTC)
GAMES = [(1, "event_a", CUTOFF), (2, "event_b", CUTOFF + dt.timedelta(hours=1))]


def snapshot_body(event_id: str = "event_a") -> dict[str, object]:
    return {
        "timestamp": "2025-06-01T23:05:00Z",
        "previous_timestamp": "2025-06-01T23:00:00Z",
        "next_timestamp": "2025-06-01T23:10:00Z",
        "data": {"id": event_id, "bookmakers": []},
    }


def ok(remaining: int = 5000, last: int = 60) -> FakeResponse:
    headers = {"x-requests-remaining": str(remaining), "x-requests-last": str(last)}
    return FakeResponse(200, snapshot_body(), headers)


def settings(getter: object, reserve: int = 0) -> pp._PullSettings:
    return pp._PullSettings(
        get=getter,  # type: ignore[arg-type]
        api_key=KEY,
        books=DEFAULT_BOOKS,
        markets=pp.PITCHER_MARKETS,
        workers=1,
        reserve=reserve,
    )


def read_records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


class TestPlan(unittest.TestCase):
    def test_closes_come_first_then_each_earlier_offset(self) -> None:
        plan = pp.request_plan(GAMES, (0, 30, 60))
        self.assertEqual(
            [request.key for request in plan],
            [
                "event_a|0",
                "event_b|0",
                "event_a|30",
                "event_b|30",
                "event_a|60",
                "event_b|60",
            ],
        )

    def test_the_close_is_asked_for_one_second_before_the_cutoff(self) -> None:
        close, half_hour = pp.request_plan(GAMES[:1], (0, 30))
        self.assertEqual(iso_utc(close.instant), "2025-06-01T23:09:59Z")
        self.assertEqual(iso_utc(half_hour.instant), "2025-06-01T22:40:00Z")

    def test_default_offsets_are_every_half_hour_for_three_hours(self) -> None:
        self.assertEqual(pp.OFFSETS_MINUTES, (0, 30, 60, 90, 120, 150, 180))

    def test_cost_is_ten_per_market_for_up_to_ten_books(self) -> None:
        self.assertEqual(credits_per_request(DEFAULT_BOOKS, pp.PITCHER_MARKETS), 60)
        self.assertEqual(credits_per_request(DEFAULT_BOOKS, ("pitcher_outs",)), 10)

    def test_six_standard_pitcher_markets_and_no_alternates(self) -> None:
        self.assertEqual(len(pp.PITCHER_MARKETS), 6)
        self.assertTrue(all(market.startswith("pitcher_") for market in pp.PITCHER_MARKETS))
        self.assertFalse(any(market.endswith("_alternate") for market in pp.PITCHER_MARKETS))

    def test_parse_offsets(self) -> None:
        self.assertEqual(pp.parse_offsets("0, 30,30,60"), (0, 30, 60))
        for bad in ("", "a", "-5"):
            with self.assertRaises(argparse.ArgumentTypeError):
                pp.parse_offsets(bad)


class TestCloseGames(unittest.TestCase):
    def test_takes_the_moneyline_event_else_the_run_line_or_total_event(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA gold")
        connection.execute("""
            CREATE TABLE gold.odds_api_close_by_game AS SELECT * FROM (VALUES
                (3, NULL, NULL, 'tot', TIMESTAMPTZ '2025-06-02 01:00:00+00'),
                (1, 'ml', 'sp', 'tot', TIMESTAMPTZ '2025-06-01 23:10:00+00'),
                (2, NULL, 'sp', 'tot', TIMESTAMPTZ '2025-06-01 23:10:00+00'),
                (4, NULL, NULL, NULL, TIMESTAMPTZ '2025-06-01 20:00:00+00')
            ) AS t(game_pk, h2h_event_id, spread_event_id, total_event_id, cutoff_ts)
        """)
        games = pp.close_games(connection)
        self.assertEqual(
            [(game_pk, event) for game_pk, event, _ in games], [(1, "ml"), (2, "sp"), (3, "tot")]
        )
        self.assertEqual(games[0][2], CUTOFF)
        self.assertEqual(games[0][2].tzinfo, dt.UTC)


class TestFetch(unittest.TestCase):
    def test_requests_the_event_endpoint_with_books_markets_and_time(self) -> None:
        getter = RecordingGetter([ok()])
        request = pp.request_plan(GAMES[:1], (0,))[0]
        result = pp.fetch_event_odds(getter, KEY, request, DEFAULT_BOOKS)
        self.assertEqual(result.status, 200)
        self.assertEqual(result.last_cost, "60")
        call = getter.calls[0]
        self.assertTrue(call.url.endswith("/historical/sports/baseball_mlb/events/event_a/odds"))
        self.assertEqual(call.params["bookmakers"], ",".join(DEFAULT_BOOKS))
        self.assertEqual(call.params["markets"], ",".join(pp.PITCHER_MARKETS))
        self.assertEqual(call.params["date"], "2025-06-01T23:09:59Z")
        self.assertEqual(call.params["oddsFormat"], "american")

    def test_a_404_is_a_result_not_an_error(self) -> None:
        getter = RecordingGetter([FakeResponse(404, {"message": "Event not found"})])
        request = pp.request_plan(GAMES[:1], (0,))[0]
        result = pp.fetch_event_odds(getter, KEY, request, DEFAULT_BOOKS)
        self.assertEqual((result.status, result.body), (404, None))

    def test_other_client_errors_raise_without_the_key(self) -> None:
        getter = RecordingGetter([FakeResponse(401, text=f"bad key {KEY}")])
        request = pp.request_plan(GAMES[:1], (0,))[0]
        with self.assertRaises(OddsApiError) as caught:
            pp.fetch_event_odds(getter, KEY, request, DEFAULT_BOOKS)
        self.assertNotIn(KEY, str(caught.exception))

    def test_a_200_without_an_event_snapshot_raises(self) -> None:
        getter = RecordingGetter([FakeResponse(200, {"data": []})])
        request = pp.request_plan(GAMES[:1], (0,))[0]
        with self.assertRaises(OddsApiError):
            pp.fetch_event_odds(getter, KEY, request, DEFAULT_BOOKS)

    def test_server_errors_and_network_errors_are_retried(self) -> None:
        calls: list[int] = []

        def get(url: str, params: dict[str, str] | None = None, timeout: int = 0) -> FakeResponse:
            calls.append(1)
            if len(calls) == 1:
                raise requests.ConnectionError(f"failed for {url}?apiKey={KEY}")
            if len(calls) == 2:
                return FakeResponse(503, text="busy")
            return ok()

        request = pp.request_plan(GAMES[:1], (0,))[0]
        with mock.patch("time.sleep"):
            result = pp.fetch_event_odds(get, KEY, request, DEFAULT_BOOKS)
        self.assertEqual((result.status, len(calls)), (200, 3))


class TestRunPull(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.out = Path(self.directory.name) / "props.jsonl"

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_writes_one_record_per_request_including_404s(self) -> None:
        getter = RecordingGetter([ok(5000), FakeResponse(404, {"message": "no"})])
        plan = pp.request_plan(GAMES, (0,))
        code = pp.run_pull(plan=plan, out=self.out, settings=settings(getter), max_requests=0)
        self.assertEqual(code, 0)
        records = read_records(self.out)
        self.assertEqual([record["key"] for record in records], ["event_a|0", "event_b|0"])
        self.assertEqual([record["status"] for record in records], [200, 404])
        self.assertIsNone(records[1]["snapshot"])
        self.assertEqual(records[0]["game_pk"], 1)
        self.assertEqual(records[0]["cutoff"], "2025-06-01T23:10:00Z")
        self.assertEqual(records[0]["requested"], "2025-06-01T23:09:59Z")
        self.assertEqual(records[0]["last_cost"], "60")
        self.assertNotIn(KEY, self.out.read_text())

    def test_a_rerun_skips_finished_requests(self) -> None:
        plan = pp.request_plan(GAMES, (0, 30))
        first = RecordingGetter([ok(), ok()])
        pp.run_pull(plan=plan, out=self.out, settings=settings(first), max_requests=2)
        second = RecordingGetter([ok(), ok()])
        pp.run_pull(plan=plan, out=self.out, settings=settings(second), max_requests=0)
        self.assertEqual(
            [call.params["date"] for call in second.calls],
            [iso_utc(request.instant) for request in plan[2:]],
        )
        self.assertEqual(len(read_records(self.out)), 4)

    def test_a_partial_last_line_is_dropped_and_refetched(self) -> None:
        plan = pp.request_plan(GAMES[:1], (0,))
        self.out.write_text('{"key": "event_a|0", "game_pk": 1, "snaps')
        getter = RecordingGetter([ok()])
        pp.run_pull(plan=plan, out=self.out, settings=settings(getter), max_requests=0)
        self.assertEqual(len(getter.calls), 1)
        self.assertEqual(len(read_records(self.out)), 1)

    def test_a_cut_record_that_ends_in_a_brace_is_refetched(self) -> None:
        plan = pp.request_plan(GAMES[:1], (0,))
        self.out.write_text('{"key": "event_a|0", "game_pk": 1, "snapshot": {}')
        getter = RecordingGetter([ok()])
        pp.run_pull(plan=plan, out=self.out, settings=settings(getter), max_requests=0)
        self.assertEqual(len(getter.calls), 1)
        self.assertEqual(len(read_records(self.out)), 1)

    def test_stops_below_the_reserve(self) -> None:
        plan = pp.request_plan(GAMES, (0, 30))
        getter = RecordingGetter([ok(remaining=900), ok(remaining=840)])
        code = pp.run_pull(
            plan=plan, out=self.out, settings=settings(getter, reserve=1000), max_requests=0
        )
        self.assertEqual(code, 2)
        self.assertLess(len(getter.calls), len(plan))

    def test_a_fatal_error_stops_the_pull(self) -> None:
        plan = pp.request_plan(GAMES, (0,))
        getter = RecordingGetter([FakeResponse(401, text="bad key"), ok()])
        with self.assertRaises(OddsApiError):
            pp.run_pull(plan=plan, out=self.out, settings=settings(getter), max_requests=0)

    def test_nothing_to_do_makes_no_request(self) -> None:
        getter = RecordingGetter([])
        code = pp.run_pull(plan=[], out=self.out, settings=settings(getter), max_requests=0)
        self.assertEqual((code, len(getter.calls)), (0, 0))


class TestMain(unittest.TestCase):
    def test_without_a_key_it_stops_before_any_request(self) -> None:
        with (
            mock.patch.object(pp, "connect"),
            mock.patch.object(pp, "close_games", return_value=GAMES),
            mock.patch.dict("os.environ", {"ODDS_API_KEY": ""}),
            mock.patch("requests.get") as get,
            tempfile.TemporaryDirectory() as directory,
        ):
            code = pp.main(["--out", str(Path(directory) / "p.jsonl")])
        self.assertEqual(code, 1)
        get.assert_not_called()

    def test_dry_run_makes_no_request(self) -> None:
        with (
            mock.patch.object(pp, "connect"),
            mock.patch.object(pp, "close_games", return_value=GAMES),
            mock.patch("requests.get") as get,
            tempfile.TemporaryDirectory() as directory,
        ):
            code = pp.main(["--dry-run", "--out", str(Path(directory) / "p.jsonl")])
        self.assertEqual(code, 0)
        get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
