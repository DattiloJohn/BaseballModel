"""Tests for src/odds/odds_api/load.py: flattening, staging checks and the two loaded tables.

A two-instant pull file in a temporary folder and an in-memory DuckDB; no network, no warehouse.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import duckdb

from src.core.duckdb_queries import query_row
from src.odds.odds_api import load as oal
from src.warehouse.warehouse_meta import TableBuild, materialize_table
from tests.support import query_int

JsonObject = dict[str, Any]
"""A decoded JSON object, as the Odds API returns it."""


def _event(event_id: str, home: str, away: str, books: list[tuple[str, int, int]]) -> JsonObject:
    return {
        "id": event_id,
        "sport_key": "baseball_mlb",
        "sport_title": "MLB",
        "commence_time": "2025-04-02T23:05:00Z",
        "home_team": home,
        "away_team": away,
        "bookmakers": [
            {
                "key": key,
                "title": key,
                "last_update": "2025-04-02T03:58:00Z",
                "markets": [
                    {
                        "key": "h2h",
                        "last_update": "2025-04-02T03:58:00Z",
                        "outcomes": [
                            {"name": away, "price": away_price},
                            {"name": home, "price": home_price},
                        ],
                    }
                ],
            }
            for key, home_price, away_price in books
        ],
    }


def _record(requested: str, remaining: str | None, events: list[dict[str, object]]) -> JsonObject:
    return {
        "requested": requested,
        "remaining": remaining,
        "snapshot": {
            "timestamp": requested,
            "previous_timestamp": requested,
            "next_timestamp": requested,
            "data": events,
        },
    }


def _pull_file(directory: Path) -> Path:
    game = _event(
        "e1",
        "San Diego Padres",
        "Cleveland Guardians",
        [("draftkings", -150, 130), ("fanduel", -145, 125)],
    )
    records = [
        _record("2025-04-02T04:00:00Z", "100", [game]),
        _record("2025-04-02T04:15:00Z", "90", []),
    ]
    path = directory / "pull.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


class TestFlatten(unittest.TestCase):
    def test_an_event_listed_twice_keeps_both_copies(self) -> None:
        game = _event("e1", "San Diego Padres", "Cleveland Guardians", [("draftkings", -150, 130)])
        later = json.loads(json.dumps(game))
        later["bookmakers"][0]["markets"][0]["last_update"] = "2025-04-02T03:59:00Z"
        rows = oal.silver_rows(_record("2025-04-02T04:00:00Z", "100", [game, later]))
        self.assertEqual(len(rows), 4)
        self.assertEqual({r["copy_no"] for r in rows}, {0, 1})
        self.assertEqual({r["copies_in_snapshot"] for r in rows}, {2})

    def test_each_book_and_outcome_becomes_one_price_row(self) -> None:
        record = _record(
            "2025-04-02T04:00:00Z",
            "100",
            [
                _event(
                    "e1",
                    "San Diego Padres",
                    "Cleveland Guardians",
                    [("draftkings", -150, 130), ("fanduel", -145, 125)],
                )
            ],
        )
        rows = oal.silver_rows(record)
        self.assertEqual(len(rows), 4)
        padres = [
            r
            for r in rows
            if r["home_team"] == "San Diego Padres" and r["bookmaker_key"] == "draftkings"
        ]
        self.assertEqual(
            {(r["outcome_name"], r["outcome_side"], r["price"]) for r in padres},
            {("San Diego Padres", "home", -150), ("Cleveland Guardians", "away", 130)},
        )

    def test_empty_snapshot_has_no_price_rows(self) -> None:
        self.assertEqual(oal.silver_rows(_record("2025-04-02T04:15:00Z", "90", [])), [])

    def test_outcome_naming_neither_team_is_rejected(self) -> None:
        event = _event("e1", "San Diego Padres", "Cleveland Guardians", [("draftkings", -150, 130)])
        event["bookmakers"][0]["markets"][0]["outcomes"][0]["name"] = "Oakland Athletics"
        with self.assertRaises(ValueError):
            oal.silver_rows(_record("2025-04-02T04:00:00Z", "100", [event]))

    def test_market_with_three_outcomes_is_rejected(self) -> None:
        event = _event("e1", "San Diego Padres", "Cleveland Guardians", [("draftkings", -150, 130)])
        event["bookmakers"][0]["markets"][0]["outcomes"].append({"name": "Draw", "price": 400})
        with self.assertRaises(ValueError):
            oal.silver_rows(_record("2025-04-02T04:00:00Z", "100", [event]))


class TestLoadFile(unittest.TestCase):
    def test_both_tables_are_loaded_with_expected_counts(self) -> None:
        connection = duckdb.connect(":memory:")
        with tempfile.TemporaryDirectory() as tmp:
            summary = oal.load_file(_pull_file(Path(tmp)), connection)
        self.assertEqual(summary.instants, 2)
        self.assertEqual(summary.events, 1)
        self.assertEqual(summary.bookmakers, 2)
        self.assertEqual(summary.price_rows, 4)
        self.assertEqual(query_int(connection, "SELECT count(*) FROM bronze.odds_api_snapshots"), 2)
        self.assertEqual(
            query_int(connection, "SELECT count(*) FROM silver.odds_api_h2h_prices"), 4
        )
        connection.close()

    def test_remaining_credits_and_event_counts_are_integers(self) -> None:
        connection = duckdb.connect(":memory:")
        with tempfile.TemporaryDirectory() as tmp:
            oal.load_file(_pull_file(Path(tmp)), connection)
        rows = connection.execute(
            "SELECT credits_remaining, n_events FROM bronze.odds_api_snapshots ORDER BY requested_ts"
        ).fetchall()
        self.assertEqual(rows, [(100, 1), (90, 0)])
        connection.close()

    def test_price_columns_keep_their_order_and_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            connection = duckdb.connect(":memory:")
            oal.load_file(_pull_file(Path(tmp)), connection)
        rows = connection.execute("DESCRIBE silver.odds_api_h2h_prices").fetchall()
        types = {row[0]: row[1] for row in rows}
        self.assertEqual(list(types), list(oal.SILVER_COLUMNS))
        self.assertEqual(types["commence_ts"], "TIMESTAMP WITH TIME ZONE")
        self.assertEqual((types["copy_no"], types["price"]), ("INTEGER", "INTEGER"))
        self.assertEqual((types["event_id"], types["outcome_side"]), ("VARCHAR", "VARCHAR"))
        connection.close()

    def test_timestamps_are_stored_as_time_zone_aware_values(self) -> None:
        connection = duckdb.connect(":memory:")
        with tempfile.TemporaryDirectory() as tmp:
            oal.load_file(_pull_file(Path(tmp)), connection)
        # render in UTC: DuckDB shows TIMESTAMPTZ in the machine's local zone by default
        commence = query_row(
            connection,
            """SELECT strftime(commence_ts AT TIME ZONE 'UTC', '%Y-%m-%d %H:%M:%S'),
                      market_last_update
               FROM silver.odds_api_h2h_prices LIMIT 1""",
        )
        self.assertEqual(commence[0], "2025-04-02 23:05:00")
        self.assertIsNotNone(commence[1])
        connection.close()

    def test_rerun_rebuilds_the_same_tables(self) -> None:
        connection = duckdb.connect(":memory:")
        with tempfile.TemporaryDirectory() as tmp:
            path = _pull_file(Path(tmp))
            first = oal.load_file(path, connection)
            second = oal.load_file(path, connection)
        self.assertEqual(first, second)
        self.assertEqual(
            query_int(connection, "SELECT count(*) FROM silver.odds_api_h2h_prices"), 4
        )
        connection.close()

    def test_duplicate_price_keys_stop_the_load(self) -> None:
        connection = duckdb.connect(":memory:")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pull.jsonl"
            game = _event(
                "e1", "San Diego Padres", "Cleveland Guardians", [("draftkings", -150, 130)]
            )
            line = json.dumps(_record("2025-04-02T04:00:00Z", "100", [game]))
            path.write_text(line + "\n" + line + "\n")
            with self.assertRaises(RuntimeError):
                oal.load_file(path, connection)
            path.write_text(line + "\n")
            oal.load_file(path, connection)  # the next load is not disturbed
        connection.close()

    def test_a_file_without_the_stored_dates_is_refused(self) -> None:
        first, later = (
            json.dumps(_record(f"2025-04-0{day}T04:00:00Z", "100", [])) + "\n" for day in (2, 3)
        )
        with duckdb.connect(":memory:") as connection, tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pull.jsonl"
            stored = "SELECT count(*) FROM bronze.odds_api_snapshots"
            path.write_text(first)
            oal.load_file(path, connection)
            path.write_text(later)
            with self.assertRaisesRegex(RuntimeError, "lacks 1 requests stored"):
                oal.load_file(path, connection)
            self.assertEqual(query_int(connection, stored), 1)
            path.write_text(first + later)
            oal.load_file(path, connection)
            self.assertEqual(query_int(connection, stored), 2)

    def test_a_load_that_stops_halfway_changes_no_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            warehouse = str(Path(tmp) / "warehouse.duckdb")
            game = _event(
                "e1", "San Diego Padres", "Cleveland Guardians", [("draftkings", -150, 130)]
            )
            path = Path(tmp) / "pull.jsonl"
            line = json.dumps(_record("2025-04-02T04:00:00Z", "100", [game]))
            path.write_text(line + "\n")
            tables = ("bronze.odds_api_snapshots", "silver.odds_api_h2h_prices",
                      "silver.odds_api_events")  # fmt: skip
            with duckdb.connect(warehouse) as connection:
                oal.load_file(path, connection)
                before = [connection.table(name).fetchall() for name in tables]
            later = json.dumps(_record("2025-04-03T04:00:00Z", "99", [game]))
            path.write_text(line + "\n" + later + "\n")

            def fail_on_events(
                connection: duckdb.DuckDBPyConnection, build: TableBuild, sql: str
            ) -> int:
                if build.table == tables[2]:
                    raise OSError("disk full")
                return materialize_table(connection, build, sql)

            with (
                duckdb.connect(warehouse) as connection,
                mock.patch.object(oal, "materialize_table", fail_on_events),
                self.assertRaises(OSError),
            ):
                oal.load_file(path, connection)
            with duckdb.connect(warehouse) as connection:
                self.assertEqual([connection.table(name).fetchall() for name in tables], before)
                left = "SELECT count(*) FROM duckdb_tables() WHERE table_name LIKE '%stage%'"
                self.assertEqual(query_int(connection, left), 0)

    def test_a_file_with_no_records_is_an_error(self) -> None:
        connection = duckdb.connect(":memory:")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.jsonl"
            path.write_text("")
            with self.assertRaises(RuntimeError):
                oal.load_file(path, connection)
        connection.close()


class TestEventListings(unittest.TestCase):
    """Every event listing is kept in the events table, even one with no bookmaker prices."""

    def test_an_event_with_no_bookmakers_is_listed_but_has_no_prices(self) -> None:
        empty = _event("e9", "Oakland Athletics", "Chicago Cubs", [])
        record = _record("2025-04-02T04:00:00Z", "100", [empty])
        self.assertEqual(oal.silver_rows(record), [])
        rows = oal.event_rows(record)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["n_bookmakers"], 0)

    def test_events_table_counts_every_listing(self) -> None:
        connection = duckdb.connect(":memory:")
        empty = _event("e9", "Oakland Athletics", "Chicago Cubs", [])
        game = _event("e1", "San Diego Padres", "Cleveland Guardians", [("draftkings", -150, 130)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pull.jsonl"
            path.write_text(
                json.dumps(_record("2025-04-02T04:00:00Z", "100", [game, empty])) + "\n"
            )
            summary = oal.load_file(path, connection)
        self.assertEqual(summary.event_listings, 2)
        self.assertEqual(summary.price_rows, 2)
        self.assertEqual(
            query_int(
                connection, "SELECT count(*) FROM silver.odds_api_events WHERE n_bookmakers = 0"
            ),
            1,
        )
        connection.close()


def _market(key: str, outcomes: list[JsonObject]) -> JsonObject:
    return {"key": key, "last_update": "2025-04-02T03:58:00Z", "outcomes": outcomes}


def _spreads_and_totals_event(
    event_id: str = "e2",
    home_point: float = -1.5,
    away_point: float = 1.5,
    under_point: float = 8.5,
) -> JsonObject:
    return {
        "id": event_id,
        "sport_key": "baseball_mlb",
        "sport_title": "MLB",
        "commence_time": "2025-04-02T23:05:00Z",
        "home_team": "San Diego Padres",
        "away_team": "Cleveland Guardians",
        "bookmakers": [
            {
                "key": "draftkings",
                "title": "draftkings",
                "last_update": "2025-04-02T03:58:00Z",
                "markets": [
                    _market(
                        "spreads",
                        [
                            {"name": "San Diego Padres", "price": -110, "point": home_point},
                            {"name": "Cleveland Guardians", "price": -110, "point": away_point},
                        ],
                    ),
                    _market(
                        "totals",
                        [
                            {"name": "Over", "price": -115, "point": 8.5},
                            {"name": "Under", "price": -105, "point": under_point},
                        ],
                    ),
                ],
            }
        ],
    }


class TestSpreadsAndTotals(unittest.TestCase):
    """The spreads and totals pull: outcome sides, lines, and its own three tables."""

    def test_each_outcome_becomes_one_row_with_its_line(self) -> None:
        record = _record("2025-04-02T04:00:00Z", "100", [_spreads_and_totals_event()])
        rows = oal.silver_rows(record, ("spreads", "totals"))
        self.assertEqual(
            {
                (r["market_key"], r["outcome_side"], r["outcome_name"], r["point"], r["price"])
                for r in rows
            },
            {
                ("spreads", "home", "San Diego Padres", -1.5, -110),
                ("spreads", "away", "Cleveland Guardians", 1.5, -110),
                ("totals", "over", "Over", 8.5, -115),
                ("totals", "under", "Under", 8.5, -105),
            },
        )

    def test_moneyline_rows_carry_no_line(self) -> None:
        event = _event("e1", "San Diego Padres", "Cleveland Guardians", [("draftkings", -150, 130)])
        rows = oal.silver_rows(_record("2025-04-02T04:00:00Z", "100", [event]))
        self.assertEqual({r["market_key"] for r in rows}, {"h2h"})
        self.assertEqual({r["point"] for r in rows}, {None})

    def test_a_moneyline_market_in_a_spreads_file_is_rejected(self) -> None:
        event = _event("e1", "San Diego Padres", "Cleveland Guardians", [("draftkings", -150, 130)])
        with self.assertRaises(ValueError):
            oal.silver_rows(_record("2025-04-02T04:00:00Z", "100", [event]), ("spreads", "totals"))

    def test_totals_outcomes_must_be_over_or_under(self) -> None:
        event = _spreads_and_totals_event()
        event["bookmakers"][0]["markets"][1]["outcomes"][0]["name"] = "San Diego Padres"
        with self.assertRaises(ValueError):
            oal.silver_rows(_record("2025-04-02T04:00:00Z", "100", [event]), ("spreads", "totals"))

    def test_a_spread_without_a_line_is_rejected(self) -> None:
        event = _spreads_and_totals_event()
        del event["bookmakers"][0]["markets"][0]["outcomes"][0]["point"]
        with self.assertRaises(ValueError):
            oal.silver_rows(_record("2025-04-02T04:00:00Z", "100", [event]), ("spreads", "totals"))

    def test_a_market_set_without_tables_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            oal.targets_for(("spreads",))

    def test_spreads_and_totals_load_their_own_tables_and_leave_moneyline_alone(self) -> None:
        connection = duckdb.connect(":memory:")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spreads_totals.jsonl"
            lines = [
                _record("2025-04-02T04:00:00Z", "100", [_spreads_and_totals_event()]),
                _record("2025-04-02T04:15:00Z", "90", [_spreads_and_totals_event()]),
            ]
            path.write_text("".join(json.dumps(line) + "\n" for line in lines))
            summary = oal.load_file(path, connection, ("spreads", "totals"))
        self.assertEqual(summary.instants, 2)
        self.assertEqual(summary.price_rows, 8)
        self.assertEqual(
            query_int(connection, "SELECT count(*) FROM bronze.odds_api_spread_total_snapshots"), 2
        )
        self.assertEqual(
            query_int(
                connection,
                "SELECT count(*) FROM silver.odds_api_spread_total_prices WHERE market_key = 'totals'",
            ),
            4,
        )
        self.assertEqual(
            query_int(
                connection,
                """SELECT count(*) FROM information_schema.tables
                   WHERE table_schema = 'silver' AND table_name = 'odds_api_h2h_prices'""",
            ),
            0,
        )
        connection.close()

    def test_a_spread_pair_that_does_not_cancel_stops_the_load(self) -> None:
        connection = duckdb.connect(":memory:")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            record = _record(
                "2025-04-02T04:00:00Z", "100", [_spreads_and_totals_event(away_point=2.5)]
            )
            path.write_text(json.dumps(record) + "\n")
            with self.assertRaises(RuntimeError):
                oal.load_file(path, connection, ("spreads", "totals"))
        connection.close()

    def test_totals_with_different_lines_are_kept_and_flagged(self) -> None:
        connection = duckdb.connect(":memory:")
        event = _spreads_and_totals_event(under_point=8.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mismatch.jsonl"
            path.write_text(json.dumps(_record("2025-04-02T04:00:00Z", "100", [event])) + "\n")
            summary = oal.load_file(path, connection, ("spreads", "totals"))
        self.assertEqual(summary.price_rows, 4)
        flags = connection.execute(
            """SELECT market_key, outcome_name, totals_line_disagrees
               FROM silver.odds_api_spread_total_prices ORDER BY market_key, outcome_name"""
        ).fetchall()
        self.assertEqual(
            flags,
            [
                ("spreads", "Cleveland Guardians", False),
                ("spreads", "San Diego Padres", False),
                ("totals", "Over", True),
                ("totals", "Under", True),
            ],
        )
        connection.close()

    def test_the_moneyline_price_table_keeps_its_original_columns(self) -> None:
        connection = duckdb.connect(":memory:")
        with tempfile.TemporaryDirectory() as tmp:
            oal.load_file(_pull_file(Path(tmp)), connection)
        columns = [
            row[0]
            for row in connection.execute(
                """SELECT column_name FROM information_schema.columns
                   WHERE table_schema = 'silver' AND table_name = 'odds_api_h2h_prices'
                   ORDER BY ordinal_position"""
            ).fetchall()
        ]
        self.assertEqual(columns, list(oal.SILVER_COLUMNS))
        connection.close()


if __name__ == "__main__":
    unittest.main()
