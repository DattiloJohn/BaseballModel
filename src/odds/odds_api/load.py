"""Load the raw Odds API pull into the warehouse.

Reads a JSON Lines file written by src.odds.odds_api.pull (one line per 15-minute instant) and
rebuilds three tables for that file's markets. Each table is rebuilt from the file on every run.

Moneyline (``--markets h2h``, the default):

    bronze.odds_api_snapshots     one row per instant; the snapshot JSON is kept as text
    silver.odds_api_events        one row per event listing, including listings with no prices
    silver.odds_api_h2h_prices    one row per (instant, event, bookmaker, outcome)

Spreads and totals (``--markets spreads,totals``) go to their own tables, so that load never
rewrites the moneyline tables:

    bronze.odds_api_spread_total_snapshots
    silver.odds_api_spread_total_events
    silver.odds_api_spread_total_prices   one row per (instant, event, bookmaker, market, outcome).
                                          point is the run line for spreads and the line for totals.
                                          totals_line_disagrees is true on both rows of a total
                                          whose Over and Under differ in line. Those rows are kept.

The feed sometimes lists one event twice in the same snapshot, with different bookmaker
last_update times and occasionally different prices. Both copies are kept, numbered by
copy_no (0 for the first listed, 1 for the second), with copies_in_snapshot giving the count.
Choosing between copies is left to the close logic, not made here.

Snapshots after an event's commence_time are in-play. They are kept, not dropped. Each price
row carries commence_ts, the bookmaker's last_update and the market's last_update, so the close
can be chosen later: the last snapshot before commence_ts, priced by a market whose last_update
is no later than that snapshot.

    python -m src.odds.odds_api.load [--markets h2h|spreads,totals] [--in PATH]
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, NamedTuple

import duckdb
import pandas as pd

from src.core.config import get_logger, get_settings
from src.core.duckdb_queries import query_row
from src.core.sql_helpers import fetch_count, table_exists
from src.odds.odds_api.pull import default_output_name, parse_markets
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__, timestamped=True)

SOURCES: Final[tuple[str, ...]] = (
    "src/odds/odds_api/load.py",
    "src/odds/odds_api/pull.py",
    "src/core/sql_helpers.py",
    "src/mlb/mlb_api.py",
)
BATCH_INSTANTS: Final[int] = 500
"""Instants read per batch; each batch is written to the staging tables in one insert."""
MONEYLINE: Final[tuple[str, ...]] = ("h2h",)
SPREADS_AND_TOTALS: Final[tuple[str, ...]] = ("spreads", "totals")

SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "requested_ts",
    "snapshot_ts",
    "event_id",
    "copy_no",
    "copies_in_snapshot",
    "sport_key",
    "commence_ts",
    "home_team",
    "away_team",
    "bookmaker_key",
    "bookmaker_last_update",
    "market_last_update",
    "outcome_side",
    "outcome_name",
    "price",
)
"""The moneyline price table's columns, in order."""
STAGED_COLUMNS: Final[tuple[str, ...]] = (*SILVER_COLUMNS, "market_key", "point")
"""Every price column as staged. The spreads and totals table keeps all of them."""


@dataclass(frozen=True)
class Targets:
    """The three tables one set of markets is loaded into, and the price columns they keep."""

    bronze: str
    events: str
    prices: str
    price_select: str
    builder: str


PAIR_PARTITION: Final[str] = (
    "PARTITION BY requested_ts, event_id, copy_no, bookmaker_key, market_key"
)
LINE_FLAG_SQL: Final[str] = (
    f"(market_key = 'totals' AND min(point) OVER ({PAIR_PARTITION})"
    f" <> max(point) OVER ({PAIR_PARTITION}))"
)
"""True on both rows of a total whose two sides carry different lines."""
SPREAD_TOTAL_SELECT: Final[str] = (
    f"{', '.join(STAGED_COLUMNS)}, {LINE_FLAG_SQL} AS totals_line_disagrees"
)

TARGETS: Final[dict[tuple[str, ...], Targets]] = {
    MONEYLINE: Targets(
        bronze="bronze.odds_api_snapshots",
        events="silver.odds_api_events",
        prices="silver.odds_api_h2h_prices",
        price_select=", ".join(SILVER_COLUMNS),
        builder="python -m src.odds.odds_api.load",
    ),
    SPREADS_AND_TOTALS: Targets(
        bronze="bronze.odds_api_spread_total_snapshots",
        events="silver.odds_api_spread_total_events",
        prices="silver.odds_api_spread_total_prices",
        price_select=SPREAD_TOTAL_SELECT,
        builder="python -m src.odds.odds_api.load --markets spreads,totals",
    ),
}


class Builds(NamedTuple):
    """Build records for the three tables of one load."""

    bronze: TableBuild
    prices: TableBuild
    events: TableBuild


def targets_for(markets: Sequence[str]) -> Targets:
    """The tables for a market set. Only the two sets the pull writes have tables."""
    key = tuple(markets)
    if key not in TARGETS:
        supported = " or ".join(",".join(group) for group in TARGETS)
        raise ValueError(f"no tables for markets {','.join(key)}; use {supported}")
    return TARGETS[key]


def builds_for(targets: Targets) -> Builds:
    """Build records for the three tables. Each is rebuilt from the file on every run."""
    return Builds(
        bronze=TableBuild(
            table=targets.bronze, layer="bronze", sources=SOURCES, builder=targets.builder
        ),
        prices=TableBuild(
            table=targets.prices,
            layer="silver",
            sources=SOURCES,
            depends_on=(targets.bronze,),
            builder=targets.builder,
        ),
        events=TableBuild(
            table=targets.events,
            layer="silver",
            sources=SOURCES,
            depends_on=(targets.bronze,),
            builder=targets.builder,
        ),
    )


BRONZE_COLUMNS: Final[tuple[str, ...]] = (
    "requested_ts",
    "snapshot_ts",
    "previous_ts",
    "next_ts",
    "credits_remaining",
    "n_events",
    "snapshot",
)
INTEGER_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "bronze": ("credits_remaining", "n_events"),
    "silver": ("price", "copy_no", "copies_in_snapshot"),
    "events": ("copy_no", "copies_in_snapshot", "n_bookmakers"),
}
FLOAT_COLUMNS: Final[dict[str, tuple[str, ...]]] = {"silver": ("point",)}
TIMESTAMP_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "bronze": ("requested_ts", "snapshot_ts", "previous_ts", "next_ts"),
    "silver": (
        "requested_ts",
        "snapshot_ts",
        "commence_ts",
        "bookmaker_last_update",
        "market_last_update",
    ),
    "events": ("requested_ts", "commence_ts"),
}

BRONZE_DDL: Final[str] = """
CREATE OR REPLACE TEMP TABLE _stage_bronze (
    requested_ts TIMESTAMPTZ, snapshot_ts TIMESTAMPTZ, previous_ts TIMESTAMPTZ,
    next_ts TIMESTAMPTZ, credits_remaining INTEGER, n_events INTEGER, snapshot VARCHAR
)
"""
SILVER_DDL: Final[str] = """
CREATE OR REPLACE TEMP TABLE _stage_silver (
    requested_ts TIMESTAMPTZ, snapshot_ts TIMESTAMPTZ, event_id VARCHAR, copy_no INTEGER,
    copies_in_snapshot INTEGER, sport_key VARCHAR,
    commence_ts TIMESTAMPTZ, home_team VARCHAR, away_team VARCHAR, bookmaker_key VARCHAR,
    bookmaker_last_update TIMESTAMPTZ, market_last_update TIMESTAMPTZ, outcome_side VARCHAR,
    outcome_name VARCHAR, price INTEGER, market_key VARCHAR, point DOUBLE
)
"""


EVENT_COLUMNS: Final[tuple[str, ...]] = (
    "requested_ts",
    "event_id",
    "copy_no",
    "copies_in_snapshot",
    "sport_key",
    "commence_ts",
    "home_team",
    "away_team",
    "n_bookmakers",
)
EVENT_DDL: Final[str] = """
CREATE OR REPLACE TEMP TABLE _stage_events (
    requested_ts TIMESTAMPTZ, event_id VARCHAR, copy_no INTEGER, copies_in_snapshot INTEGER,
    sport_key VARCHAR, commence_ts TIMESTAMPTZ, home_team VARCHAR, away_team VARCHAR,
    n_bookmakers INTEGER
)
"""


@dataclass(frozen=True)
class LoadSummary:
    """Row counts and checks from one load."""

    instants: int
    event_listings: int
    events: int
    price_rows: int
    bookmakers: int
    first_instant: str
    last_instant: str


def read_records(path: Path) -> Iterator[dict[str, Any]]:
    """Each complete JSON line of the pull file, in file order."""
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def bronze_row(record: dict[str, Any]) -> dict[str, object]:
    """One instant as a bronze row: its timestamps, credits and the snapshot as text."""
    snapshot = record["snapshot"]
    remaining = record.get("remaining")
    return {
        "requested_ts": record["requested"],
        "snapshot_ts": snapshot.get("timestamp"),
        "previous_ts": snapshot.get("previous_timestamp"),
        "next_ts": snapshot.get("next_timestamp"),
        "credits_remaining": int(remaining) if remaining is not None else None,
        "n_events": len(snapshot.get("data", [])),
        "snapshot": json.dumps(snapshot, separators=(",", ":")),
    }


def _outcome_side(
    market_key: str, outcome: dict[str, Any], home: str, away: str, event_id: str
) -> tuple[str, str]:
    """The side an outcome stands for: home or away for a team, over or under for a total."""
    name = outcome["name"]
    if market_key == "totals":
        if name not in ("Over", "Under"):
            raise ValueError(f"totals outcome {name!r} is not Over or Under for event {event_id}")
        return name.lower(), name
    if name == home:
        return "home", name
    if name == away:
        return "away", name
    raise ValueError(f"outcome {name!r} names neither team of event {event_id}")


def _line(market_key: str, outcome: dict[str, Any], event_id: str) -> float | None:
    """The point of an outcome: None for moneyline, the run line or the total otherwise."""
    if market_key == "h2h":
        return None
    point = outcome.get("point")
    if point is None:
        raise ValueError(f"{market_key} outcome {outcome.get('name')!r} has no point in {event_id}")
    return float(point)


def silver_rows(
    record: dict[str, Any], markets: Sequence[str] = MONEYLINE
) -> list[dict[str, object]]:
    """Every outcome price in one instant, with its event, bookmaker and market timestamps.

    Raises:
        ValueError: If a market is not one of ``markets`` or does not have two outcomes, or an
            outcome does not name a team (or Over/Under for totals).
    """
    snapshot = record["snapshot"]
    events = snapshot.get("data", [])
    copies = collections.Counter(event["id"] for event in events)
    seen: collections.Counter[str] = collections.Counter()
    rows: list[dict[str, object]] = []
    for event in events:
        copy_no = seen[event["id"]]
        seen[event["id"]] += 1
        home, away = event["home_team"], event["away_team"]
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                key = market.get("key")
                outcomes = market.get("outcomes", [])
                if key not in markets or len(outcomes) != 2:
                    raise ValueError(
                        f"unexpected market {key!r} with {len(outcomes)} outcomes "
                        f"for event {event['id']}"
                    )
                for outcome in outcomes:
                    side, name = _outcome_side(key, outcome, home, away, event["id"])
                    rows.append(
                        {
                            "requested_ts": record["requested"],
                            "snapshot_ts": snapshot.get("timestamp"),
                            "event_id": event["id"],
                            "copy_no": copy_no,
                            "copies_in_snapshot": copies[event["id"]],
                            "sport_key": event.get("sport_key"),
                            "commence_ts": event.get("commence_time"),
                            "home_team": home,
                            "away_team": away,
                            "bookmaker_key": book["key"],
                            "bookmaker_last_update": book.get("last_update"),
                            "market_last_update": market.get("last_update"),
                            "outcome_side": side,
                            "outcome_name": name,
                            "price": int(outcome["price"]),
                            "market_key": key,
                            "point": _line(key, outcome, event["id"]),
                        }
                    )
    return rows


def event_rows(record: dict[str, Any]) -> list[dict[str, object]]:
    """One row per event listing in an instant, including listings with no bookmaker prices."""
    events = record["snapshot"].get("data", [])
    copies = collections.Counter(event["id"] for event in events)
    seen: collections.Counter[str] = collections.Counter()
    rows: list[dict[str, object]] = []
    for event in events:
        copy_no = seen[event["id"]]
        seen[event["id"]] += 1
        rows.append(
            {
                "requested_ts": record["requested"],
                "event_id": event["id"],
                "copy_no": copy_no,
                "copies_in_snapshot": copies[event["id"]],
                "sport_key": event.get("sport_key"),
                "commence_ts": event.get("commence_time"),
                "home_team": event.get("home_team"),
                "away_team": event.get("away_team"),
                "n_bookmakers": len(event.get("bookmakers", [])),
            }
        )
    return rows


def _frame(rows: Sequence[dict[str, object]], columns: Sequence[str], group: str) -> pd.DataFrame:
    """Rows as a frame in column order, with timestamp, float and integer columns typed."""
    frame = pd.DataFrame(list(rows), columns=list(columns))
    for column in TIMESTAMP_COLUMNS[group]:
        frame[column] = pd.to_datetime(frame[column], utc=True)
    for column in FLOAT_COLUMNS.get(group, ()):
        frame[column] = frame[column].astype("float64")
    for column in INTEGER_COLUMNS[group]:
        frame[column] = frame[column].astype("Int64")
    return frame


def _stage(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(BRONZE_DDL)
    connection.execute(SILVER_DDL)
    connection.execute(EVENT_DDL)


def _append(connection: duckdb.DuckDBPyConnection, table: str, frame: pd.DataFrame) -> None:
    connection.register("_batch", frame)
    try:
        connection.execute(f"INSERT INTO {table} SELECT * FROM _batch")
    finally:
        connection.unregister("_batch")


WARNING_CHECKS: Final[dict[str, str]] = {
    "totals with different lines on the two sides": """
        SELECT count(*) FROM (
            SELECT 1 FROM _stage_silver WHERE market_key = 'totals'
            GROUP BY requested_ts, event_id, copy_no, bookmaker_key
            HAVING count(DISTINCT point) <> 1
        )""",
}
"""Groups kept as loaded and reported, not refused. Each is flagged in the price table."""


def _check_staging(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Refuse to publish tables that break the keys or the price rules.

    Returns the group counts of WARNING_CHECKS, which do not stop the load.
    """
    checks = {
        "duplicate price keys": """
            SELECT count(*) - count(DISTINCT (requested_ts, event_id, copy_no, bookmaker_key,
                                              market_key, outcome_name))
            FROM _stage_silver""",
        "missing prices": "SELECT count(*) FROM _stage_silver WHERE price IS NULL",
        "missing outcome side": "SELECT count(*) FROM _stage_silver WHERE outcome_side IS NULL",
        "spread or total rows without a line": """
            SELECT count(*) FROM _stage_silver WHERE market_key <> 'h2h' AND point IS NULL""",
        "spread pairs that do not sum to zero": """
            SELECT count(*) FROM (
                SELECT 1 FROM _stage_silver WHERE market_key = 'spreads'
                GROUP BY requested_ts, event_id, copy_no, bookmaker_key
                HAVING count(*) <> 2 OR abs(sum(point)) > 1e-9
            )""",
        "total pairs without two outcomes": """
            SELECT count(*) FROM (
                SELECT 1 FROM _stage_silver WHERE market_key = 'totals'
                GROUP BY requested_ts, event_id, copy_no, bookmaker_key
                HAVING count(*) <> 2
            )""",
        "event listings differ from bronze n_events": """
            SELECT (SELECT count(*) FROM _stage_events)
                 - (SELECT coalesce(sum(n_events), 0) FROM _stage_bronze)""",
        "duplicate event keys": """
            SELECT count(*) - count(DISTINCT (requested_ts, event_id, copy_no)) FROM _stage_events""",
        "price rows for an instant with no bronze row": """
            SELECT count(*) FROM (
                SELECT requested_ts FROM _stage_silver
                EXCEPT SELECT requested_ts FROM _stage_bronze
            )""",
    }
    failures = {name: fetch_count(connection, sql) for name, sql in checks.items()}
    failures = {name: count for name, count in failures.items() if count}
    if failures:
        raise RuntimeError(f"staging checks failed: {failures}")
    return {name: fetch_count(connection, sql) for name, sql in WARNING_CHECKS.items()}


def require_stored_requests(
    connection: duckdb.DuckDBPyConnection, table: str, staging: str, keys: str
) -> None:
    """Refuse to replace ``table`` when ``staging`` lacks a request it holds.

    A load replaces its tables whole, so a file with only new dates would erase the older ones.
    ``keys`` are the columns that identify a request.

    Raises:
        RuntimeError: If a stored request is not staged.
    """
    if not table_exists(connection, *table.split(".")):
        return
    lost, first, last = query_row(
        connection,
        f"""SELECT count(*), min(requested_ts)::VARCHAR, max(requested_ts)::VARCHAR
            FROM {table} ANTI JOIN {staging} USING ({keys})""",
    )
    if lost:
        raise RuntimeError(
            f"the pull file lacks {lost:,} requests stored in {table} ({first} to {last}), which "
            "this load would erase: load a file that also holds them (the table's snapshot column "
            "keeps every response)"
        )


def _publish(connection: duckdb.DuckDBPyConnection, targets: Targets, builds: Builds) -> None:
    """Replace the three tables from staging in one transaction: all of them or none."""
    connection.execute("BEGIN TRANSACTION")
    try:
        materialize_table(connection, builds.bronze, "SELECT * FROM _stage_bronze")
        materialize_table(
            connection, builds.prices, f"SELECT {targets.price_select} FROM _stage_silver"
        )
        materialize_table(connection, builds.events, "SELECT * FROM _stage_events")
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    for stage in ("_stage_bronze", "_stage_silver", "_stage_events"):
        connection.execute(f"DROP TABLE {stage}")


def load_file(
    path: Path,
    connection: duckdb.DuckDBPyConnection,
    markets: Sequence[str] = MONEYLINE,
) -> LoadSummary:
    """Read the pull file and rebuild the three tables for ``markets`` from it."""
    targets = targets_for(markets)
    builds = builds_for(targets)
    _stage(connection)
    instants: list[str] = []
    for batch in itertools.batched(read_records(path), BATCH_INSTANTS):
        instants.extend(record["requested"] for record in batch)
        bronze = _frame([bronze_row(record) for record in batch], BRONZE_COLUMNS, "bronze")
        silver = _frame(
            [row for record in batch for row in silver_rows(record, markets)],
            STAGED_COLUMNS,
            "silver",
        )
        events = _frame(
            [row for record in batch for row in event_rows(record)], EVENT_COLUMNS, "events"
        )
        _append(connection, "_stage_bronze", bronze)
        _append(connection, "_stage_silver", silver)
        _append(connection, "_stage_events", events)
        logger.info("staged %d instants", len(instants))
    if not instants:
        raise RuntimeError(f"no records in {path}")
    for name, groups in _check_staging(connection).items():
        if groups:
            logger.warning("%s: %d groups, kept as loaded", name, groups)
    require_stored_requests(connection, targets.bronze, "_stage_bronze", "requested_ts")
    _publish(connection, targets, builds)
    listings = fetch_count(connection, f"SELECT count(*) FROM {targets.events}")
    distinct_events, books, prices = query_row(
        connection,
        f"""SELECT count(DISTINCT event_id), count(DISTINCT bookmaker_key), count(*)
            FROM {targets.prices}""",
    )
    return LoadSummary(
        instants=len(instants),
        event_listings=listings,
        events=distinct_events,
        price_rows=prices,
        bookmakers=books,
        first_instant=min(instants),
        last_instant=max(instants),
    )


def default_input(markets: Sequence[str]) -> Path:
    """The pull's default output file for a market set."""
    return get_settings().paths.data_dir / "raw" / "odds_api" / default_output_name(markets)


def main(argv: Sequence[str] | None = None) -> int:
    """Load a pull file into its bronze and silver Odds API tables.

    ``--markets`` picks the moneyline (default) or the spreads-and-totals file.
    """
    parser = argparse.ArgumentParser(description="Load the Odds API pull into the warehouse")
    parser.add_argument(
        "--markets",
        type=parse_markets,
        default=MONEYLINE,
        help="h2h (moneyline, the default) or spreads,totals, which loads its own tables",
    )
    parser.add_argument(
        "--in",
        dest="source",
        type=Path,
        default=None,
        help="pull file (default: the file for these markets under data/raw/odds_api/)",
    )
    args = parser.parse_args(argv)
    try:
        targets_for(args.markets)
    except ValueError as error:
        parser.error(str(error))
    source = args.source if args.source is not None else default_input(args.markets)
    if not source.exists():
        print(f"no pull file at {source}", file=sys.stderr)
        return 1
    with connect() as connection:
        summary = load_file(source, connection, args.markets)
    logger.info(
        "loaded %d instants (%s to %s) | %d events | %d bookmakers | %d price rows",
        summary.instants,
        summary.first_instant,
        summary.last_instant,
        summary.events,
        summary.bookmakers,
        summary.price_rows,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
