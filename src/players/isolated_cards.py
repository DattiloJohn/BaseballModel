"""The percentile cards and pitch usage of the isolated seasons (2020), in schema ``isolated``.

The Baseball Analysis page draws its percentile card from ``gold.batter_card``,
``gold.pitcher_card``, their hand splits and ``gold.pitcher_pitch_usage``, which are built from
``silver.pitches`` and so never hold 2020 (README §4: 2020 reaches no modeled table). This module
builds the same five tables for the isolated seasons with the same code, unchanged: it opens an
in-memory DuckDB in which ``silver.pitches`` and ``silver.team_game`` are views of
``isolated.pitches`` and ``isolated.team_game``, the bronze tables the cards read (names and
Savant boards) are views of the warehouse's, and the card builders' own loaders and frame
functions run on it. Every percentile is ranked within one season, so a 2020 card ranks only
against 2020, and the gold tables are untouched.

==================================  ====================================================
``isolated`` table                  Same columns and types as
==================================  ====================================================
``batter_card``                     ``gold.batter_card``
``batter_card_splits``              ``gold.batter_card_splits``
``pitcher_card``                    ``gold.pitcher_card``
``pitcher_card_splits``             ``gold.pitcher_card_splits``
``pitcher_pitch_usage``             ``gold.pitcher_pitch_usage``
==================================  ====================================================

The views ``isolated.<table>_all`` are the gold table and the isolated one together. Savant's
boards hold no 2020 row (only sprint speed and pop time go back before 2026, and both skip
2020), so a 2020 card has batting and pitching statistics and no run values, fielding or speed.

**Not a model input**, like the gold tables it mirrors.

CLI
---
    python -m src.players.isolated_cards --build   # build the five tables and enforce the gates
    python -m src.players.isolated_cards --check   # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final, NamedTuple

import duckdb
import pandas as pd

from src.core.config import get_logger, get_settings
from src.core.sql_helpers import SqlText
from src.players import batter_card, pitch_usage, pitcher_card
from src.warehouse.isolated_seasons import ISOLATED_SEASONS, SCHEMA, season_list
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import enforce_quality_rules, range_rule

logger = get_logger(__name__)

SOURCE_ALIAS: Final[str] = "wh"


class CardTable(NamedTuple):
    """An isolated table, the gold table it mirrors, and the columns that identify a row."""

    name: str
    gold: str
    grain: tuple[str, ...]


CARD_TABLES: Final[tuple[CardTable, ...]] = (
    CardTable("batter_card", batter_card.TABLE, ("season", "player_id", "stat_order")),
    CardTable(
        "batter_card_splits",
        batter_card.SPLIT_TABLE,
        ("season", "player_id", "pitcher_hand", "stat_order"),
    ),
    CardTable("pitcher_card", pitcher_card.TABLE, ("season", "player_id", "stat_order")),
    CardTable(
        "pitcher_card_splits",
        pitcher_card.SPLIT_TABLE,
        ("season", "player_id", "batter_side", "stat_order"),
    ),
    CardTable(
        "pitcher_pitch_usage",
        pitch_usage.TABLE,
        ("season", "player_id", "pitch_order", "batter_side"),
    ),
)

ISOLATED_SOURCES: Final[Mapping[str, SqlText]] = {
    "silver.pitches": f"SELECT * FROM {SOURCE_ALIAS}.{SCHEMA}.pitches",
    "silver.team_game": f"SELECT * FROM {SOURCE_ALIAS}.{SCHEMA}.team_game",
}
"""What the card builders read as ``silver.pitches`` and ``silver.team_game``."""


def source_connection(
    warehouse_path: Path, sources: Mapping[str, SqlText] = ISOLATED_SOURCES
) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB where the card builders' inputs are views over ``warehouse_path``.

    ``sources`` names what ``silver.pitches`` and ``silver.team_game`` read; every bronze table
    is a view of the warehouse's own. The warehouse is attached read-only.
    """
    connection = duckdb.connect()
    connection.execute(f"ATTACH '{warehouse_path}' AS {SOURCE_ALIAS} (READ_ONLY)")
    bronze = connection.execute(
        "SELECT table_name FROM information_schema.tables "
        f"WHERE table_catalog = '{SOURCE_ALIAS}' AND table_schema = 'bronze' "
        "AND (table_name LIKE 'savant%' OR table_name = 'chadwick_register')"
    ).fetchall()
    views = {f"bronze.{name}": f"SELECT * FROM {SOURCE_ALIAS}.bronze.{name}" for (name,) in bronze}
    for schema in ("silver", "bronze"):
        connection.execute(f"CREATE SCHEMA {schema}")
    for view, select in {**views, **sources}.items():
        connection.execute(f"CREATE VIEW {view} AS {select}")
    return connection


def card_frames(connection: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """The five tables, keyed by :attr:`CardTable.name`, from the builders' own functions."""
    hitters = batter_card.load_inputs(connection)
    pitchers = pitcher_card.load_inputs(connection)
    connection.execute("SET threads = 1")  # the usage sums are bit-identical on one thread
    return {
        "batter_card": batter_card.build_frame(
            hitters.totals, hitters.team_games, hitters.names, hitters.ranks, hitters.boards
        ),
        "batter_card_splits": batter_card.build_split_frame(
            hitters.totals, hitters.split_totals, hitters.team_games, hitters.names
        ),
        "pitcher_card": pitcher_card.build_frame(
            pitchers.totals, pitchers.team_games, pitchers.names, pitchers.ranks, pitchers.boards
        ),
        "pitcher_card_splits": pitcher_card.build_split_frame(
            pitchers.totals, pitchers.split_totals, pitchers.team_games, pitchers.names
        ),
        "pitcher_pitch_usage": connection.execute(pitch_usage.pitch_usage_sql()).df(),
    }


def gold_columns(connection: duckdb.DuckDBPyConnection) -> dict[str, list[tuple[str, str]]]:
    """Each card table's gold columns and types, in order, read through the attached warehouse."""
    out: dict[str, list[tuple[str, str]]] = {}
    for table in CARD_TABLES:
        rows = connection.execute(f"DESCRIBE {SOURCE_ALIAS}.{table.gold}").fetchall()
        out[table.name] = [(str(row[0]), str(row[1])) for row in rows]
    return out


def typed_select(frame_name: str, columns: list[tuple[str, str]], grain: tuple[str, ...]) -> str:
    """SELECT of ``columns`` from ``frame_name``, each cast to its gold type, in grain order."""
    casts = ", ".join(f'CAST("{name}" AS {kind}) AS "{name}"' for name, kind in columns)
    return f"SELECT {casts} FROM {frame_name} ORDER BY {', '.join(grain)}"


def write_tables(
    connection: duckdb.DuckDBPyConnection,
    frames: Mapping[str, pd.DataFrame],
    columns: Mapping[str, list[tuple[str, str]]],
    *,
    with_views: bool = True,
) -> dict[str, int]:
    """Write each frame as ``isolated.<name>`` with the gold types; add the ``_all`` views.

    Returns:
        Rows written per table.
    """
    connection.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    counts: dict[str, int] = {}
    for table in CARD_TABLES:
        connection.register("_isolated_card_frame", frames[table.name])
        try:
            connection.execute(
                f"CREATE OR REPLACE TABLE {SCHEMA}.{table.name} AS "
                + typed_select("_isolated_card_frame", columns[table.name], table.grain)
            )
        finally:
            connection.unregister("_isolated_card_frame")
        row = connection.execute(f"SELECT count(*) FROM {SCHEMA}.{table.name}").fetchone()
        counts[table.name] = int(row[0]) if row else 0
        if with_views:
            connection.execute(
                f"CREATE OR REPLACE VIEW {SCHEMA}.{table.name}_all AS SELECT * FROM {table.gold} "
                f"UNION ALL BY NAME SELECT * FROM {SCHEMA}.{table.name}"
            )
        logger.info("  %-34s %8s rows", f"{SCHEMA}.{table.name}", f"{counts[table.name]:,}")
    return counts


class CardGates(NamedTuple):
    """One table's gate inputs."""

    rows: int
    other_seasons: int
    duplicate_grain: int
    percentile_outside: int


def table_gates(connection: duckdb.DuckDBPyConnection, table: CardTable) -> CardGates:
    """Row count, rows outside the isolated seasons, repeated grain, percentiles out of range."""
    percentile = (
        "count(*) FILTER (WHERE percentile NOT BETWEEN 1 AND 100)"
        if table.name != "pitcher_pitch_usage"
        else "0"
    )
    row = connection.execute(
        f"""
        SELECT count(*),
               count(*) FILTER (WHERE season NOT IN ({season_list(ISOLATED_SEASONS)})),
               count(*) - count(DISTINCT ({", ".join(table.grain)})),
               {percentile}
        FROM {SCHEMA}.{table.name}
        """
    ).fetchone()
    assert row is not None
    return CardGates(*(int(value) for value in row))


CARD_SIZES: Final[Mapping[str, int]] = {
    "batter_card": len(batter_card.STATISTICS),
    "batter_card_splits": len(batter_card.SPLIT_STATISTICS),
    "pitcher_card": len(pitcher_card.STATISTICS),
    "pitcher_card_splits": len(pitcher_card.SPLIT_STATISTICS),
}
"""Rows per card (per side for the splits): every player's card has every statistic."""


def uneven_cards(connection: duckdb.DuckDBPyConnection, name: str) -> int:
    """Cards (player-seasons, or player-season-sides) without exactly one row per statistic."""
    table = next(t for t in CARD_TABLES if t.name == name)
    keys = ", ".join(table.grain[:-1])
    row = connection.execute(
        f"SELECT count(*) FROM (SELECT 1 FROM {SCHEMA}.{name} GROUP BY {keys} "
        f"HAVING count(*) <> {CARD_SIZES[name]})"
    ).fetchone()
    return int(row[0]) if row else 0


def enforce(connection: duckdb.DuckDBPyConnection, persist: bool = True) -> None:
    """Fail unless every table holds only isolated seasons, one row per grain, full cards.

    Raises:
        DataQualityError: If a gate fails.
    """
    for table in CARD_TABLES:
        gates = table_gates(connection, table)
        rules = [
            range_rule("rows", gates.rows, 1, 10_000_000),
            range_rule("other_seasons", gates.other_seasons, 0, 0),
            range_rule("duplicate_grain", gates.duplicate_grain, 0, 0),
            range_rule("percentile_outside", gates.percentile_outside, 0, 0),
        ]
        if table.name in CARD_SIZES:
            rules.append(range_rule("uneven_cards", uneven_cards(connection, table.name), 0, 0))
        enforce_quality_rules(connection, f"{SCHEMA}.{table.name}", rules, persist=persist)


def build(warehouse_path: Path | None = None) -> dict[str, int]:
    """Compute the five tables from the warehouse, write them to ``isolated``, enforce the gates.

    Returns:
        Rows written per table.
    """
    path = warehouse_path or get_settings().paths.warehouse_path
    logger.info("Isolated percentile cards (%s)", season_list(ISOLATED_SEASONS))
    with source_connection(path) as source:
        frames = card_frames(source)
        columns = gold_columns(source)
    with connect(path=path) as connection:
        counts = write_tables(connection, frames, columns)
        enforce(connection)
    return counts


def main(argv: list[str] | None = None) -> int:
    """Build the tables and enforce their gates (``--check``: the gates only, read-only)."""
    parser = argparse.ArgumentParser(description="Percentile cards of the isolated seasons")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="build the five isolated tables")
    mode.add_argument("--check", action="store_true", help="enforce the gates (read-only)")
    arguments = parser.parse_args(argv)
    if arguments.build:
        build()
        return 0
    with connect(read_only=True) as connection:
        enforce(connection, persist=False)
    print("isolated percentile cards: every gate passes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
