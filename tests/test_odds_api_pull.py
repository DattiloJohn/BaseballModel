"""Tests for src/odds/odds_api/pull.py: the request grid, cost, resume and error handling.

Fake HTTP getters only; no network call and no API key.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import tempfile
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple
from unittest import mock

import requests

from src.odds.odds_api import pull as oap


class FakeResponse:
    def __init__(
        self,
        status: int,
        body: object = None,
        headers: dict[str, str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = text or json.dumps(body)

    def json(self) -> object:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class RecordedCall(NamedTuple):
    """One request a fake getter received."""

    url: str
    params: dict[str, str]


class RecordingGetter:
    """A stand-in for ``requests.get``: returns the queued responses in order, records each call."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = responses
        self.calls: list[RecordedCall] = []

    def __call__(
        self, url: str, params: dict[str, str] | None = None, timeout: int = 0
    ) -> FakeResponse:
        self.calls.append(RecordedCall(url, params or {}))
        return self.responses.pop(0)


def fake_getter(responses: list[FakeResponse]) -> RecordingGetter:
    return RecordingGetter(responses)


def failing_then_ok(errors: list[Exception], response: FakeResponse) -> Callable[..., FakeResponse]:
    """A getter that raises each error in turn, then returns ``response``."""
    pending = list(errors)

    def get(url: str, params: dict[str, str] | None = None, timeout: int = 0) -> FakeResponse:
        if pending:
            raise pending.pop(0)
        return response

    return get


class TestInstantGrid(unittest.TestCase):
    def test_ordinary_day_has_96_instants_starting_at_new_york_midnight(self) -> None:
        instants = oap.day_instants(dt.date(2024, 6, 1))
        self.assertEqual(len(instants), 96)
        self.assertEqual(oap.iso_utc(instants[0]), "2024-06-01T04:00:00Z")
        self.assertEqual(oap.iso_utc(instants[-1]), "2024-06-02T03:45:00Z")

    def test_spring_forward_day_has_92_instants(self) -> None:
        self.assertEqual(len(oap.day_instants(dt.date(2025, 3, 9))), 92)

    def test_fall_back_day_has_100_instants(self) -> None:
        self.assertEqual(len(oap.day_instants(dt.date(2025, 11, 2))), 100)

    def test_plan_has_no_duplicates_across_dates(self) -> None:
        plan = oap.request_plan([dt.date(2024, 6, 1), dt.date(2024, 6, 1), dt.date(2024, 6, 2)])
        self.assertEqual(len(plan), 192)
        self.assertEqual(len(set(plan)), 192)


class TestCost(unittest.TestCase):
    def test_seven_books_are_one_region_so_ten_credits(self) -> None:
        self.assertEqual(oap.books_regions(oap.DEFAULT_BOOKS), 1)
        self.assertEqual(oap.credits_per_request(oap.DEFAULT_BOOKS), 10)

    def test_eleven_books_are_two_regions(self) -> None:
        books = [f"book{i}" for i in range(11)]
        self.assertEqual(oap.credits_per_request(books), 20)

    def test_ten_books_are_still_one_region(self) -> None:
        books = [f"book{i}" for i in range(10)]
        self.assertEqual(oap.credits_per_request(books), 10)

    def test_spreads_and_totals_together_cost_twice_moneyline(self) -> None:
        self.assertEqual(oap.credits_per_request(oap.DEFAULT_BOOKS, ("spreads", "totals")), 20)

    def test_all_three_markets_cost_thirty_with_seven_books(self) -> None:
        self.assertEqual(oap.credits_per_request(oap.DEFAULT_BOOKS, oap.ALL_MARKETS), 30)


class TestMarkets(unittest.TestCase):
    def test_default_is_moneyline_only(self) -> None:
        self.assertEqual(oap.DEFAULT_MARKETS, ("h2h",))

    def test_markets_come_back_in_fixed_order_without_repeats(self) -> None:
        self.assertEqual(oap.parse_markets("totals, spreads,totals"), ("spreads", "totals"))
        self.assertEqual(oap.parse_markets("totals,h2h,spreads"), ("h2h", "spreads", "totals"))

    def test_unknown_market_is_rejected(self) -> None:
        with self.assertRaises(argparse.ArgumentTypeError):
            oap.parse_markets("h2h,player_props")

    def test_blank_market_list_is_rejected(self) -> None:
        with self.assertRaises(argparse.ArgumentTypeError):
            oap.parse_markets(" , ")

    def test_file_name_follows_the_markets(self) -> None:
        self.assertEqual(oap.default_output_name(("h2h",)), "h2h_moneyline_since_2024.jsonl")
        self.assertEqual(
            oap.default_output_name(("spreads", "totals")), "spreads_totals_since_2024.jsonl"
        )

    def test_defaults_write_the_moneyline_file_in_the_raw_folder(self) -> None:
        args = oap.parse_args([])
        self.assertEqual(args.markets, ("h2h",))
        self.assertIsNone(args.out)
        self.assertEqual(oap.output_path(args).name, "h2h_moneyline_since_2024.jsonl")
        self.assertEqual(oap.output_path(args).parent.name, "odds_api")

    def test_spreads_and_totals_write_their_own_file(self) -> None:
        args = oap.parse_args(["--markets", "spreads,totals"])
        self.assertEqual(oap.output_path(args).name, "spreads_totals_since_2024.jsonl")


class TestGameDates(unittest.TestCase):
    def test_spring_training_only_dates_are_left_out(self) -> None:
        schedule = {
            "dates": [
                {"date": "2024-03-01", "games": [{"gameType": "S"}]},
                {"date": "2024-03-28", "games": [{"gameType": "R"}]},
                {"date": "2024-10-05", "games": [{"gameType": "D"}, {"gameType": "S"}]},
            ]
        }
        get = fake_getter([FakeResponse(200, schedule)])
        dates = oap.game_dates(dt.date(2024, 1, 1), dt.date(2024, 12, 31), get)
        self.assertEqual(dates, [dt.date(2024, 3, 28), dt.date(2024, 10, 5)])

    def test_schedule_is_requested_one_year_at_a_time(self) -> None:
        empty = FakeResponse(200, {"dates": []})
        get = fake_getter([empty, empty, empty])
        oap.game_dates(dt.date(2024, 1, 1), dt.date(2026, 9, 30), get)
        windows = [(call.params["startDate"], call.params["endDate"]) for call in get.calls]
        self.assertEqual(
            windows,
            [
                ("2024-01-01", "2024-12-31"),
                ("2025-01-01", "2025-12-31"),
                ("2026-01-01", "2026-09-30"),
            ],
        )


class TestResume(unittest.TestCase):
    def test_only_complete_records_count_as_done(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            good = json.dumps(
                {"requested": "2024-06-01T04:00:00Z", "remaining": "9", "snapshot": {}}
            )
            cut = '{"requested": "2024-06-01T04:15:00Z", "remaining": "9", "snapsh'
            path.write_text(good + "\n" + cut + "\n")
            self.assertEqual(oap.completed_instants(path), {"2024-06-01T04:00:00Z"})

    def test_a_cut_record_that_ends_in_a_brace_is_not_done(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            path.write_text('{"requested": "2024-06-01T04:15:00Z", "snapshot": {"data": {}}')
            self.assertEqual(oap.completed_instants(path), set())

    def test_missing_file_means_nothing_done(self) -> None:
        self.assertEqual(oap.completed_instants(Path("/nonexistent/odds.jsonl")), set())


class TestFetch(unittest.TestCase):
    def test_rate_limit_is_retried_then_succeeds(self) -> None:
        get = fake_getter(
            [
                FakeResponse(429, text="slow down"),
                FakeResponse(200, {"timestamp": "x", "data": []}, {"x-requests-remaining": "4990"}),
            ]
        )
        with mock.patch.object(time, "sleep"):
            body, remaining = oap.fetch_snapshot(
                get, "SECRET-KEY", dt.datetime(2024, 6, 1, 4, tzinfo=dt.UTC), oap.DEFAULT_BOOKS
            )
        self.assertEqual(body, {"timestamp": "x", "data": []})
        self.assertEqual(remaining, "4990")
        self.assertEqual(len(get.calls), 2)

    def test_request_parameters_name_books_and_one_market(self) -> None:
        get = fake_getter([FakeResponse(200, {"data": []})])
        oap.fetch_snapshot(get, "K", dt.datetime(2024, 6, 1, 4, tzinfo=dt.UTC), ("draftkings",))
        params = get.calls[0].params
        self.assertEqual(params["markets"], "h2h")
        self.assertEqual(params["bookmakers"], "draftkings")
        self.assertEqual(params["date"], "2024-06-01T04:00:00Z")
        self.assertIn("/historical/sports/baseball_mlb/odds", get.calls[0].url)

    def test_spreads_and_totals_are_requested_in_one_call(self) -> None:
        get = fake_getter([FakeResponse(200, {"data": []})])
        oap.fetch_snapshot(
            get,
            "K",
            dt.datetime(2024, 6, 1, 4, tzinfo=dt.UTC),
            ("draftkings",),
            ("spreads", "totals"),
        )
        self.assertEqual(get.calls[0].params["markets"], "spreads,totals")

    def test_unauthorised_error_raises_without_leaking_the_key(self) -> None:
        get = fake_getter([FakeResponse(401, text="invalid key SECRET-KEY")])
        with self.assertRaises(oap.OddsApiError) as caught:
            oap.fetch_snapshot(get, "SECRET-KEY", dt.datetime(2024, 6, 1, tzinfo=dt.UTC), ("x",))
        self.assertNotIn("SECRET-KEY", str(caught.exception))
        self.assertIn("401", str(caught.exception))

    def test_redact_removes_the_key(self) -> None:
        self.assertEqual(oap.redact("key=ABC123 failed", "ABC123"), "key=*** failed")


class TestRunPull(unittest.TestCase):
    def test_dry_run_makes_no_odds_request_and_needs_no_key(self) -> None:
        def schedule_only(
            url: str, params: dict[str, object] | None = None, timeout: int = 0
        ) -> FakeResponse:
            if "odds" in url:
                raise AssertionError("dry run must not call the odds API")
            return FakeResponse(
                200, {"dates": [{"date": "2024-06-01", "games": [{"gameType": "R"}]}]}
            )

        with (
            mock.patch.object(requests, "get", side_effect=schedule_only),
            mock.patch.dict(os.environ, {}, clear=True),
        ):
            self.assertEqual(
                oap.main(["--dry-run", "--start", "2024-06-01", "--end", "2024-06-01"]), 0
            )

    def test_dry_run_with_spreads_and_totals_makes_no_odds_request(self) -> None:
        def schedule_only(
            url: str, params: dict[str, object] | None = None, timeout: int = 0
        ) -> FakeResponse:
            if "odds" in url:
                raise AssertionError("dry run must not call the odds API")
            return FakeResponse(
                200, {"dates": [{"date": "2024-06-01", "games": [{"gameType": "R"}]}]}
            )

        with (
            mock.patch.object(requests, "get", side_effect=schedule_only),
            mock.patch.dict(os.environ, {}, clear=True),
        ):
            self.assertEqual(
                oap.main(
                    [
                        "--dry-run",
                        "--markets",
                        "spreads,totals",
                        "--start",
                        "2024-06-01",
                        "--end",
                        "2024-06-01",
                    ]
                ),
                0,
            )

    def test_run_pull_sends_the_markets_with_every_request(self) -> None:
        get = fake_getter([FakeResponse(200, {"data": []}, {"x-requests-remaining": "100"})] * 2)
        with tempfile.TemporaryDirectory() as tmp:
            oap.run_pull(
                dates=[dt.date(2024, 6, 1)],
                books=oap.DEFAULT_BOOKS,
                markets=("spreads", "totals"),
                out=Path(tmp) / "odds.jsonl",
                api_key="K",
                get=get,
                workers=1,
                reserve=0,
                max_requests=2,
            )
        self.assertEqual({call.params["markets"] for call in get.calls}, {"spreads,totals"})

    def test_resume_skips_instants_already_written(self) -> None:
        responses = [FakeResponse(200, {"data": []}, {"x-requests-remaining": "100"})] * 3
        get = fake_getter(responses)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "odds.jsonl"
            out.write_text(
                json.dumps({"requested": "2024-06-01T04:00:00Z", "remaining": None, "snapshot": {}})
                + "\n"
            )
            oap.run_pull(
                dates=[dt.date(2024, 6, 1)],
                books=oap.DEFAULT_BOOKS,
                out=out,
                api_key="K",
                get=get,
                workers=1,
                reserve=0,
                max_requests=3,
            )
            requested = [call.params["date"] for call in get.calls]
            self.assertNotIn("2024-06-01T04:00:00Z", requested)
            self.assertEqual(len(requested), 3)

    def test_stops_when_credits_fall_below_the_reserve(self) -> None:
        responses = [FakeResponse(200, {"data": []}, {"x-requests-remaining": "50"})] * 300
        get = fake_getter(responses)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "odds.jsonl"
            code = oap.run_pull(
                dates=[dt.date(2024, 6, 1)],
                books=oap.DEFAULT_BOOKS,
                out=out,
                api_key="K",
                get=get,
                workers=1,
                reserve=100,
                max_requests=250,
            )
            self.assertEqual(code, 2)
            # the stop comes after the first response, so only the requests already queued run
            self.assertLessEqual(len(get.calls), oap.IN_FLIGHT_PER_WORKER)


class TestFailures(unittest.TestCase):
    """A failed request stops the pull without storing an error, and without leaking the key."""

    def test_network_error_is_retried_then_succeeds(self) -> None:
        get = failing_then_ok(
            [requests.ConnectionError("connection reset")],
            FakeResponse(200, {"data": []}),
        )
        with mock.patch.object(time, "sleep"):
            body, _ = oap.fetch_snapshot(
                get, "K", dt.datetime(2024, 6, 1, 4, tzinfo=dt.UTC), oap.DEFAULT_BOOKS
            )
        self.assertEqual(body, {"data": []})

    def test_network_error_text_never_shows_the_key(self) -> None:
        def unreachable(
            url: str, params: dict[str, str] | None = None, timeout: int = 0
        ) -> FakeResponse:
            raise requests.ConnectionError(f"failed for {url}?apiKey=SECRET-KEY")

        with mock.patch.object(time, "sleep"), self.assertRaises(oap.OddsApiError) as caught:
            oap.fetch_snapshot(
                unreachable,
                "SECRET-KEY",
                dt.datetime(2024, 6, 1, 4, tzinfo=dt.UTC),
                oap.DEFAULT_BOOKS,
            )
        self.assertNotIn("SECRET-KEY", str(caught.exception))
        self.assertIn("ConnectionError", str(caught.exception))

    def test_a_200_that_is_not_a_snapshot_raises(self) -> None:
        get = fake_getter([FakeResponse(200, {"message": "quota exceeded"})])
        with self.assertRaises(oap.OddsApiError):
            oap.fetch_snapshot(
                get, "K", dt.datetime(2024, 6, 1, 4, tzinfo=dt.UTC), oap.DEFAULT_BOOKS
            )

    def test_a_fatal_error_stops_new_requests(self) -> None:
        get = fake_getter([FakeResponse(401, text="bad key")] * 10)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(oap.OddsApiError):
            oap.run_pull(
                dates=[dt.date(2024, 6, 1)],
                books=oap.DEFAULT_BOOKS,
                out=Path(tmp) / "odds.jsonl",
                api_key="K",
                get=get,
                workers=1,
                reserve=0,
                max_requests=0,
            )
        # 96 instants were planned; only the requests already queued may have been sent
        self.assertLessEqual(len(get.calls), oap.IN_FLIGHT_PER_WORKER)


class TestPartialLine(unittest.TestCase):
    """A run killed mid-write leaves a fragment; it must not corrupt the next record."""

    RECORD = '{"requested": "2024-06-01T04:00:00Z", "remaining": "9", "snapshot": {}}\n'
    FRAGMENT = '{"requested": "2024-06-01T04:15:00Z", "remaining": "9", "snap'

    def test_a_fragment_after_the_last_newline_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "odds.jsonl"
            path.write_text(self.RECORD + self.FRAGMENT)
            removed = oap.drop_partial_last_line(path)
            text = path.read_text()
        self.assertEqual(text, self.RECORD)
        self.assertEqual(removed, len(self.FRAGMENT.encode()))

    def test_a_file_ending_in_a_newline_is_left_alone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "odds.jsonl"
            path.write_text(self.RECORD)
            self.assertEqual(oap.drop_partial_last_line(path), 0)
            self.assertEqual(path.read_text(), self.RECORD)

    def test_a_fragment_with_no_newline_empties_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "odds.jsonl"
            path.write_text(self.FRAGMENT)
            oap.drop_partial_last_line(path)
            self.assertEqual(path.read_text(), "")

    def test_a_missing_or_empty_file_is_a_no_op(self) -> None:
        self.assertEqual(oap.drop_partial_last_line(Path("/nonexistent/odds.jsonl")), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "odds.jsonl"
            path.write_text("")
            self.assertEqual(oap.drop_partial_last_line(path), 0)

    def test_resume_refetches_the_instant_whose_record_was_cut(self) -> None:
        get = fake_getter([FakeResponse(200, {"data": []}, {"x-requests-remaining": "100"})] * 2)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "odds.jsonl"
            out.write_text(self.RECORD + self.FRAGMENT)
            oap.run_pull(
                dates=[dt.date(2024, 6, 1)],
                books=oap.DEFAULT_BOOKS,
                out=out,
                api_key="K",
                get=get,
                workers=1,
                reserve=0,
                max_requests=2,
            )
            requested = [call.params["date"] for call in get.calls]
            # every line must parse on its own: the fragment is gone, not merged into a record
            parsed = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertIn("2024-06-01T04:15:00Z", requested)
        self.assertEqual(
            [record["requested"] for record in parsed],
            ["2024-06-01T04:00:00Z", "2024-06-01T04:15:00Z", "2024-06-01T04:30:00Z"],
        )


if __name__ == "__main__":
    unittest.main()
