"""Load the raw pitcher prop pull into the warehouse.

Reads the JSON Lines file written by src.odds.odds_api.props_pull (one line per game event and
offset before the cutoff) and rebuilds two tables from it on every run:

    bronze.odds_api_pitcher_prop_snapshots   one row per request: the game, event, offset,
                                             cutoff, status (200 or 404), snapshot times,
                                             credits, and the snapshot JSON as text
    silver.odds_api_pitcher_prop_prices      one row per (request, bookmaker, market, outcome)

A price row names the pitcher (``player_name``, the feed's outcome description), the side
(``Over``/``Under``, or ``Yes``/``No`` for ``pitcher_record_a_win``, which has no line) and the
line (``point``). Every outcome is kept as listed:

- ``outcome_index`` is the outcome's position in the book's market list.
- ``line_copy`` numbers repeats of one (pitcher, side, line) in a book's market: 0 for the
  first listed, 1 for the second. Some books list a line twice, sometimes at different prices.
- ``paired`` is true when the opposite side of the same pitcher, line and ``line_copy`` is
  also listed. Over-only ladders (some pitcher outs markets) have ``paired`` false.

Choosing between repeats, or matching pitchers to MLB player ids, is left to later steps.

    python -m src.odds.odds_api.props_load [--in PATH]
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
from typing import Any, Final

import duckdb
import pandas as pd

from src.core.config import get_logger, get_settings
from src.core.duckdb_queries import query_row
from src.core.sql_helpers import fetch_count
from src.odds.odds_api.load import require_stored_requests
from src.odds.odds_api.props_pull import OUTPUT_NAME, PITCHER_MARKETS
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__, timestamped=True)

SOURCES: Final[tuple[str, ...]] = (
    "src/odds/odds_api/props_load.py",
    "src/odds/odds_api/load.py",
    "src/odds/odds_api/props_pull.py",
    "src/odds/odds_api/pull.py",
    "src/mlb/mlb_api.py",
    "src/core/sql_helpers.py",
)
BRONZE_TABLE: Final[str] = "bronze.odds_api_pitcher_prop_snapshots"
PRICES_TABLE: Final[str] = "silver.odds_api_pitcher_prop_prices"
BUILDER: Final[str] = "python -m src.odds.odds_api.props_load"
BATCH_RECORDS: Final[int] = 2000
"""Records read per batch; each batch is written to the staging tables in one insert."""

YES_NO_MARKETS: Final[frozenset[str]] = frozenset({"pitcher_record_a_win"})
"""Markets whose outcomes are Yes/No with no line. The others are Over/Under with a line."""
SIDES: Final[dict[bool, tuple[str, str]]] = {True: ("Yes", "No"), False: ("Over", "Under")}

BRONZE_BUILD: Final[TableBuild] = TableBuild(
    table=BRONZE_TABLE, layer="bronze", sources=SOURCES, builder=BUILDER
)
PRICES_BUILD: Final[TableBuild] = TableBuild(
    table=PRICES_TABLE,
    layer="silver",
    sources=SOURCES,
    depends_on=(BRONZE_TABLE,),
    builder=BUILDER,
)

BRONZE_COLUMNS: Final[tuple[str, ...]] = (
    "game_pk",
    "event_id",
    "offset_minutes",
    "cutoff_ts",
    "requested_ts",
    "status",
    "snapshot_ts",
    "previous_ts",
    "next_ts",
    "credits_remaining",
    "credits_billed",
    "n_bookmakers",
    "snapshot",
)
PRICE_COLUMNS: Final[tuple[str, ...]] = (
    "game_pk",
    "event_id",
    "offset_minutes",
    "cutoff_ts",
    "requested_ts",
    "snapshot_ts",
    "commence_ts",
    "home_team",
    "away_team",
    "bookmaker_key",
    "bookmaker_last_update",
    "market_key",
    "market_last_update",
    "player_name",
    "outcome_name",
    "point",
    "price",
    "outcome_index",
    "line_copy",
)
INTEGER_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "bronze": (
        "game_pk",
        "offset_minutes",
        "status",
        "credits_remaining",
        "credits_billed",
        "n_bookmakers",
    ),
    "prices": ("game_pk", "offset_minutes", "price", "outcome_index", "line_copy"),
}
TIMESTAMP_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "bronze": ("cutoff_ts", "requested_ts", "snapshot_ts", "previous_ts", "next_ts"),
    "prices": (
        "cutoff_ts",
        "requested_ts",
        "snapshot_ts",
        "commence_ts",
        "bookmaker_last_update",
        "market_last_update",
    ),
}

BRONZE_DDL: Final[str] = """
CREATE OR REPLACE TEMP TABLE _stage_prop_bronze (
    game_pk BIGINT, event_id VARCHAR, offset_minutes INTEGER, cutoff_ts TIMESTAMPTZ,
    requested_ts TIMESTAMPTZ, status INTEGER, snapshot_ts TIMESTAMPTZ, previous_ts TIMESTAMPTZ,
    next_ts TIMESTAMPTZ, credits_remaining INTEGER, credits_billed INTEGER,
    n_bookmakers INTEGER, snapshot VARCHAR
)
"""
PRICES_DDL: Final[str] = """
CREATE OR REPLACE TEMP TABLE _stage_prop_prices (
    game_pk BIGINT, event_id VARCHAR, offset_minutes INTEGER, cutoff_ts TIMESTAMPTZ,
    requested_ts TIMESTAMPTZ, snapshot_ts TIMESTAMPTZ, commence_ts TIMESTAMPTZ,
    home_team VARCHAR, away_team VARCHAR, bookmaker_key VARCHAR,
    bookmaker_last_update TIMESTAMPTZ, market_key VARCHAR, market_last_update TIMESTAMPTZ,
    player_name VARCHAR, outcome_name VARCHAR, point DOUBLE, price INTEGER,
    outcome_index INTEGER, line_copy INTEGER
)
"""

LINE_PARTITION: Final[str] = (
    "PARTITION BY event_id, offset_minutes, bookmaker_key, market_key, player_name, point,"
    " line_copy"
)
PRICES_SELECT: Final[str] = f"""
    SELECT *,
           count(*) OVER ({LINE_PARTITION}) = 2
           AND count(DISTINCT outcome_name) OVER ({LINE_PARTITION}) = 2 AS paired
    FROM _stage_prop_prices
    ORDER BY game_pk, offset_minutes, bookmaker_key, market_key, outcome_index
"""
"""The price table: staged rows plus ``paired``. ``point`` is NULL for Yes/No markets, and a
window partition groups NULLs together, so Yes and No pair as one line."""


@dataclass(frozen=True)
class LoadSummary:
    """Row counts from one load."""

    requests: int
    not_found: int
    games: int
    price_rows: int
    bookmakers: int
    pitchers: int
    unpaired_rows: int
    repeated_lines: int


def read_records(path: Path) -> Iterator[dict[str, Any]]:
    """Each JSON line of the pull file, in file order."""
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _optional_int(value: object) -> int | None:
    return int(str(value)) if value is not None else None


def bronze_row(record: dict[str, Any]) -> dict[str, object]:
    """One request as a bronze row. A 404 has no snapshot, so its snapshot columns are NULL."""
    snapshot = record["snapshot"] or {}
    data = snapshot.get("data") or {}
    return {
        "game_pk": record["game_pk"],
        "event_id": record["event_id"],
        "offset_minutes": record["offset_minutes"],
        "cutoff_ts": record["cutoff"],
        "requested_ts": record["requested"],
        "status": record["status"],
        "snapshot_ts": snapshot.get("timestamp"),
        "previous_ts": snapshot.get("previous_timestamp"),
        "next_ts": snapshot.get("next_timestamp"),
        "credits_remaining": _optional_int(record.get("remaining")),
        "credits_billed": _optional_int(record.get("last_cost")),
        "n_bookmakers": len(data.get("bookmakers", [])) if record["snapshot"] else None,
        "snapshot": json.dumps(record["snapshot"], separators=(",", ":"))
        if record["snapshot"]
        else None,
    }


def _check_outcome(market_key: str, outcome: dict[str, Any], where: str) -> float | None:
    """The outcome's line, after checking its side and line fit the market.

    Raises:
        ValueError: If the market is not a pitcher market, the side is not the market's, the
            pitcher is missing, or the line is missing (Over/Under) or present (Yes/No).
    """
    if market_key not in PITCHER_MARKETS:
        raise ValueError(f"unexpected market {market_key!r} in {where}")
    yes_no = market_key in YES_NO_MARKETS
    if outcome.get("name") not in SIDES[yes_no]:
        raise ValueError(f"{market_key} outcome {outcome.get('name')!r} in {where}")
    if not outcome.get("description"):
        raise ValueError(f"{market_key} outcome without a pitcher in {where}")
    point = outcome.get("point")
    if yes_no != (point is None):
        raise ValueError(f"{market_key} outcome with line {point!r} in {where}")
    return None if point is None else float(point)


def price_rows(record: dict[str, Any]) -> list[dict[str, object]]:
    """Every outcome price in one request, with its game, bookmaker and market timestamps.

    Raises:
        ValueError: If the snapshot is for another event, or an outcome does not fit its market.
    """
    snapshot = record["snapshot"]
    if not snapshot:
        return []
    data = snapshot["data"]
    if data.get("id") != record["event_id"]:
        raise ValueError(f"request {record['key']} returned event {data.get('id')!r}")
    shared = {
        "game_pk": record["game_pk"],
        "event_id": record["event_id"],
        "offset_minutes": record["offset_minutes"],
        "cutoff_ts": record["cutoff"],
        "requested_ts": record["requested"],
        "snapshot_ts": snapshot.get("timestamp"),
        "commence_ts": data.get("commence_time"),
        "home_team": data.get("home_team"),
        "away_team": data.get("away_team"),
    }
    rows: list[dict[str, object]] = []
    for book in data.get("bookmakers", []):
        for market in book.get("markets", []):
            where = f"{record['key']} {book['key']}"
            seen: collections.Counter[tuple[object, ...]] = collections.Counter()
            for index, outcome in enumerate(market.get("outcomes", [])):
                point = _check_outcome(market["key"], outcome, where)
                line = (outcome["description"], outcome["name"], point)
                rows.append(
                    {
                        **shared,
                        "bookmaker_key": book["key"],
                        "bookmaker_last_update": book.get("last_update"),
                        "market_key": market["key"],
                        "market_last_update": market.get("last_update"),
                        "player_name": outcome["description"],
                        "outcome_name": outcome["name"],
                        "point": point,
                        "price": int(outcome["price"]),
                        "outcome_index": index,
                        "line_copy": seen[line],
                    }
                )
                seen[line] += 1
    return rows


def _frame(rows: Sequence[dict[str, object]], columns: Sequence[str], group: str) -> pd.DataFrame:
    """Rows as a frame in column order, with timestamp, float and integer columns typed."""
    frame = pd.DataFrame(list(rows), columns=list(columns))
    for column in TIMESTAMP_COLUMNS[group]:
        frame[column] = pd.to_datetime(frame[column], utc=True)
    if "point" in frame:
        frame["point"] = frame["point"].astype("float64")
    for column in INTEGER_COLUMNS[group]:
        frame[column] = frame[column].astype("Int64")
    return frame


def _append(connection: duckdb.DuckDBPyConnection, table: str, frame: pd.DataFrame) -> None:
    connection.register("_batch", frame)
    try:
        connection.execute(f"INSERT INTO {table} SELECT * FROM _batch")
    finally:
        connection.unregister("_batch")


STAGING_CHECKS: Final[dict[str, str]] = {
    "duplicate request keys": """
        SELECT count(*) - count(DISTINCT (event_id, offset_minutes)) FROM _stage_prop_bronze""",
    "statuses other than 200 and 404": """
        SELECT count(*) FROM _stage_prop_bronze WHERE status NOT IN (200, 404)""",
    "200s without a snapshot": """
        SELECT count(*) FROM _stage_prop_bronze WHERE status = 200 AND snapshot_ts IS NULL""",
    "snapshots at or after the cutoff": """
        SELECT count(*) FROM _stage_prop_bronze WHERE snapshot_ts >= cutoff_ts""",
    "snapshots after the requested time": """
        SELECT count(*) FROM _stage_prop_bronze WHERE snapshot_ts > requested_ts""",
    "duplicate price keys": """
        SELECT count(*) - count(DISTINCT (event_id, offset_minutes, bookmaker_key, market_key,
                                          player_name, outcome_name, point, line_copy))
        FROM _stage_prop_prices""",
    "prices that are not American odds": """
        SELECT count(*) FROM _stage_prop_prices WHERE price IS NULL OR abs(price) < 100""",
    "price rows without a 200 request": """
        SELECT count(*) FROM (
            SELECT event_id, offset_minutes FROM _stage_prop_prices
            EXCEPT SELECT event_id, offset_minutes FROM _stage_prop_bronze WHERE status = 200
        )""",
    "price rows from another snapshot than the request's": """
        SELECT count(*) FROM _stage_prop_prices p
        JOIN _stage_prop_bronze b USING (event_id, offset_minutes)
        WHERE p.snapshot_ts IS DISTINCT FROM b.snapshot_ts OR p.game_pk <> b.game_pk""",
}
"""Each must count zero, or the load stops before any table is replaced."""


def check_staging(connection: duckdb.DuckDBPyConnection) -> None:
    """Refuse to publish tables that break the keys, the timing or the price rules."""
    failures = {name: fetch_count(connection, sql) for name, sql in STAGING_CHECKS.items()}
    failures = {name: count for name, count in failures.items() if count}
    if failures:
        raise RuntimeError(f"staging checks failed: {failures}")


def load_file(path: Path, connection: duckdb.DuckDBPyConnection) -> LoadSummary:
    """Read the pull file and rebuild the two pitcher prop tables from it."""
    connection.execute(BRONZE_DDL)
    connection.execute(PRICES_DDL)
    staged = 0
    for batch in itertools.batched(read_records(path), BATCH_RECORDS):
        staged += len(batch)
        bronze = _frame([bronze_row(record) for record in batch], BRONZE_COLUMNS, "bronze")
        prices = _frame(
            [row for record in batch for row in price_rows(record)], PRICE_COLUMNS, "prices"
        )
        _append(connection, "_stage_prop_bronze", bronze)
        _append(connection, "_stage_prop_prices", prices)
        if staged % 10_000 < BATCH_RECORDS:
            logger.info("staged %d requests", staged)
    if not staged:
        raise RuntimeError(f"no records in {path}")
    check_staging(connection)
    require_stored_requests(
        connection, BRONZE_TABLE, "_stage_prop_bronze", "event_id, offset_minutes"
    )
    connection.execute("BEGIN TRANSACTION")
    try:
        materialize_table(connection, BRONZE_BUILD, "SELECT * FROM _stage_prop_bronze")
        materialize_table(connection, PRICES_BUILD, PRICES_SELECT)
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.execute("DROP TABLE IF EXISTS _stage_prop_bronze")
        connection.execute("DROP TABLE IF EXISTS _stage_prop_prices")
    return summarize(connection)


def summarize(connection: duckdb.DuckDBPyConnection) -> LoadSummary:
    """Counts from the two published tables."""
    requests, not_found, games = query_row(
        connection,
        f"SELECT count(*), count(*) FILTER (WHERE status = 404), count(DISTINCT game_pk)"
        f" FROM {BRONZE_TABLE}",
    )
    rows, books, pitchers, unpaired, repeated = query_row(
        connection,
        f"""SELECT count(*), count(DISTINCT bookmaker_key), count(DISTINCT player_name),
                   count(*) FILTER (WHERE NOT paired), count(*) FILTER (WHERE line_copy > 0)
            FROM {PRICES_TABLE}""",
    )
    return LoadSummary(
        requests=requests,
        not_found=not_found,
        games=games,
        price_rows=rows,
        bookmakers=books,
        pitchers=pitchers,
        unpaired_rows=unpaired,
        repeated_lines=repeated,
    )


def default_input() -> Path:
    """The pitcher prop pull's default output file."""
    return get_settings().paths.data_dir / "raw" / "odds_api" / OUTPUT_NAME


def main(argv: Sequence[str] | None = None) -> int:
    """Load the pitcher prop pull file into its bronze and silver tables."""
    parser = argparse.ArgumentParser(description="Load the pitcher prop pull into the warehouse")
    parser.add_argument(
        "--in",
        dest="source",
        type=Path,
        default=None,
        help=f"pull file (default: data/raw/odds_api/{OUTPUT_NAME})",
    )
    args = parser.parse_args(argv)
    source = args.source if args.source is not None else default_input()
    if not source.exists():
        print(f"no pull file at {source}", file=sys.stderr)
        return 1
    with connect() as connection:
        summary = load_file(source, connection)
    logger.info(
        "loaded %d requests (%d not found) for %d games | %d price rows | %d bookmakers | "
        "%d pitchers | %d unpaired rows | %d repeated-line rows",
        summary.requests,
        summary.not_found,
        summary.games,
        summary.price_rows,
        summary.bookmakers,
        summary.pitchers,
        summary.unpaired_rows,
        summary.repeated_lines,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
