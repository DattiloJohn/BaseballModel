"""Tests for src/odds/odds_api/props_load.py: flattening, repeats, pairing, checks and reruns.

Synthetic pull records and an in-memory DuckDB only.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import duckdb

from src.odds.odds_api import props_load as pl


def outcome(name: str, pitcher: str, price: int, point: float | None = 4.5) -> dict[str, Any]:
    entry: dict[str, Any] = {"name": name, "description": pitcher, "price": price}
    if point is not None:
        entry["point"] = point
    return entry


def record(
    event_id: str = "ev1",
    offset: int = 0,
    game_pk: int = 7,
    bookmakers: list[dict[str, Any]] | None = None,
    status: int = 200,
) -> dict[str, Any]:
    cutoff = "2025-06-01T23:10:00Z"
    requested = "2025-06-01T23:09:59Z" if offset == 0 else f"2025-06-01T22:{40 - offset + 30}:00Z"
    snapshot = None
    if status == 200:
        snapshot = {
            "timestamp": "2025-06-01T22:35:00Z" if offset else "2025-06-01T23:05:00Z",
            "previous_timestamp": "2025-06-01T22:30:00Z",
            "next_timestamp": "2025-06-01T23:10:00Z",
            "data": {
                "id": event_id,
                "sport_key": "baseball_mlb",
                "sport_title": "MLB",
                "commence_time": "2025-06-01T23:05:00Z",
                "home_team": "Home",
                "away_team": "Away",
                "bookmakers": bookmakers if bookmakers is not None else [],
            },
        }
    return {
        "key": f"{event_id}|{offset}",
        "game_pk": game_pk,
        "event_id": event_id,
        "offset_minutes": offset,
        "cutoff": cutoff,
        "requested": requested,
        "status": status,
        "remaining": "1000",
        "last_cost": "60" if status == 200 else None,
        "snapshot": snapshot,
    }


def book(key: str, markets: list[tuple[str, list[dict[str, Any]]]]) -> dict[str, Any]:
    return {
        "key": key,
        "title": key,
        "last_update": "2025-06-01T23:04:00Z",
        "markets": [
            {"key": market, "last_update": "2025-06-01T23:03:00Z", "outcomes": outcomes}
            for market, outcomes in markets
        ],
    }


STRIKEOUTS = [outcome("Over", "Ace", -120), outcome("Under", "Ace", 100)]
WIN = [outcome("Yes", "Ace", 150, None), outcome("No", "Ace", -180, None)]
REPEATED_WALKS = [
    outcome("Over", "Ace", -125, 1.5),
    outcome("Under", "Ace", -105, 1.5),
    outcome("Over", "Ace", -140, 1.5),
    outcome("Under", "Ace", 102, 1.5),
]
OVER_ONLY_OUTS = [outcome("Over", "Ace", 120, 17.5)]


class LoadCase(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "props.jsonl"
        self.connection = duckdb.connect()

    def tearDown(self) -> None:
        self.connection.close()
        self.directory.cleanup()

    def write(self, records: list[dict[str, Any]]) -> None:
        self.path.write_text("".join(json.dumps(item) + "\n" for item in records))

    def load(self, records: list[dict[str, Any]]) -> pl.LoadSummary:
        self.write(records)
        return pl.load_file(self.path, self.connection)

    def prices(self, where: str = "TRUE") -> list[tuple[Any, ...]]:
        return self.connection.execute(f"""
            SELECT market_key, player_name, outcome_name, point, price, line_copy, paired
            FROM {pl.PRICES_TABLE} WHERE {where}
            ORDER BY market_key, outcome_index""").fetchall()


class TestStoredRequests(LoadCase):
    def test_a_file_without_a_stored_request_is_refused(self) -> None:
        self.load([record("ev1"), record("ev1", offset=30)])
        with self.assertRaisesRegex(RuntimeError, "lacks 1 requests stored"):
            self.load([record("ev1"), record("ev2", game_pk=8)])
        stored = f"SELECT event_id, offset_minutes FROM {pl.BRONZE_TABLE} ORDER BY ALL"
        self.assertEqual(self.connection.execute(stored).fetchall(), [("ev1", 0), ("ev1", 30)])
        self.load([record("ev1"), record("ev1", offset=30), record("ev2", game_pk=8)])
        self.assertEqual(len(self.connection.execute(stored).fetchall()), 3)


class TestLoad(LoadCase):
    def test_flattens_each_outcome_with_its_game_and_request(self) -> None:
        bookmakers = [book("draftkings", [("pitcher_strikeouts", STRIKEOUTS)])]
        summary = self.load([record(bookmakers=bookmakers)])
        self.assertEqual((summary.requests, summary.price_rows, summary.games), (1, 2, 1))
        row = self.connection.execute(f"""
            SELECT game_pk, event_id, offset_minutes, bookmaker_key, home_team, cutoff_ts,
                   snapshot_ts < cutoff_ts
            FROM {pl.PRICES_TABLE} LIMIT 1""").fetchone()
        assert row is not None
        self.assertEqual(row[:5], (7, "ev1", 0, "draftkings", "Home"))
        self.assertTrue(row[6])
        self.assertEqual(
            self.prices(),
            [
                ("pitcher_strikeouts", "Ace", "Over", 4.5, -120, 0, True),
                ("pitcher_strikeouts", "Ace", "Under", 4.5, 100, 0, True),
            ],
        )

    def test_yes_no_markets_have_no_line_and_still_pair(self) -> None:
        self.load([record(bookmakers=[book("fanduel", [("pitcher_record_a_win", WIN)])])])
        self.assertEqual(
            self.prices(),
            [
                ("pitcher_record_a_win", "Ace", "Yes", None, 150, 0, True),
                ("pitcher_record_a_win", "Ace", "No", None, -180, 0, True),
            ],
        )

    def test_a_repeated_line_is_kept_and_numbered(self) -> None:
        summary = self.load(
            [record(bookmakers=[book("williamhill_us", [("pitcher_walks", REPEATED_WALKS)])])]
        )
        self.assertEqual(
            [(side, price, copy, paired) for _, _, side, _, price, copy, paired in self.prices()],
            [
                ("Over", -125, 0, True),
                ("Under", -105, 0, True),
                ("Over", -140, 1, True),
                ("Under", 102, 1, True),
            ],
        )
        self.assertEqual(summary.repeated_lines, 2)

    def test_an_over_only_line_is_kept_unpaired(self) -> None:
        summary = self.load(
            [record(bookmakers=[book("betmgm", [("pitcher_outs", OVER_ONLY_OUTS)])])]
        )
        self.assertEqual(self.prices(), [("pitcher_outs", "Ace", "Over", 17.5, 120, 0, False)])
        self.assertEqual(summary.unpaired_rows, 1)

    def test_a_404_is_a_bronze_row_with_no_prices(self) -> None:
        summary = self.load([record(status=404), record(offset=30, bookmakers=[])])
        self.assertEqual((summary.requests, summary.not_found, summary.price_rows), (2, 1, 0))
        row = self.connection.execute(f"""
            SELECT snapshot, snapshot_ts, n_bookmakers, credits_billed
            FROM {pl.BRONZE_TABLE} WHERE status = 404""").fetchone()
        self.assertEqual(row, (None, None, None, None))

    def test_bronze_keeps_the_snapshot_and_credits(self) -> None:
        bookmakers = [book("draftkings", [("pitcher_strikeouts", STRIKEOUTS)])]
        self.load([record(bookmakers=bookmakers)])
        snapshot, billed, remaining, books = self.connection.execute(f"""
            SELECT snapshot, credits_billed, credits_remaining, n_bookmakers
            FROM {pl.BRONZE_TABLE}""").fetchone() or (None, None, None, None)
        self.assertEqual(json.loads(snapshot)["data"]["id"], "ev1")
        self.assertEqual((billed, remaining, books), (60, 1000, 1))

    def test_a_rerun_rebuilds_the_same_tables(self) -> None:
        records = [record(bookmakers=[book("draftkings", [("pitcher_strikeouts", STRIKEOUTS)])])]
        self.load(records)
        first = self.prices()
        self.load(records)
        self.assertEqual(self.prices(), first)
        self.assertEqual(
            self.connection.execute(f"SELECT count(*) FROM {pl.BRONZE_TABLE}").fetchone(), (1,)
        )

    def test_builds_are_recorded(self) -> None:
        self.load([record()])
        tables = {
            row[0]
            for row in self.connection.execute("SELECT table_name FROM meta.build_state").fetchall()
        }
        self.assertTrue({pl.BRONZE_TABLE, pl.PRICES_TABLE} <= tables)


class TestRefusals(LoadCase):
    def assert_refused(self, records: list[dict[str, Any]], error: type[Exception]) -> None:
        with self.assertRaises(error):
            self.load(records)
        exists = self.connection.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = "
            "'odds_api_pitcher_prop_prices'"
        ).fetchone()
        self.assertEqual(exists, (0,))

    def test_an_unknown_market(self) -> None:
        bad = [book("draftkings", [("batter_hits", STRIKEOUTS)])]
        self.assert_refused([record(bookmakers=bad)], ValueError)

    def test_a_wrong_side_for_the_market(self) -> None:
        bad = [book("draftkings", [("pitcher_record_a_win", STRIKEOUTS)])]
        self.assert_refused([record(bookmakers=bad)], ValueError)

    def test_a_missing_line(self) -> None:
        bad = [book("draftkings", [("pitcher_outs", [outcome("Over", "Ace", 110, None)])])]
        self.assert_refused([record(bookmakers=bad)], ValueError)

    def test_a_snapshot_for_another_event(self) -> None:
        wrong = record()
        wrong["snapshot"]["data"]["id"] = "other"
        self.assert_refused([wrong], ValueError)

    def test_a_snapshot_at_the_cutoff(self) -> None:
        late = record()
        late["snapshot"]["timestamp"] = "2025-06-01T23:10:00Z"
        self.assert_refused([late], RuntimeError)

    def test_a_duplicate_request(self) -> None:
        self.assert_refused([record(), record()], RuntimeError)

    def test_a_price_that_is_not_american_odds(self) -> None:
        bad = [book("draftkings", [("pitcher_strikeouts", [outcome("Over", "Ace", 50)])])]
        self.assert_refused([record(bookmakers=bad)], RuntimeError)

    def test_an_empty_file(self) -> None:
        self.assert_refused([], RuntimeError)


if __name__ == "__main__":
    unittest.main()
