"""Seasons kept in the warehouse for analysis but out of every model: schema ``isolated``.

2020 was a 60-game season. Its games, box scores, lineups and pitches are stored in their own
schema, so no table the feature pipeline reads gains a row: the graders, the player priors,
Elo and the model frame are exactly what they were without it.

==========================  ====================================================
``isolated`` table          Same columns and types as
==========================  ====================================================
``statcast_pitches``        ``bronze.statcast_pitches`` (as received, postseason included)
``mlb_boxscore``            ``bronze.mlb_boxscore``
``mlb_lineups``             ``bronze.mlb_lineups``
``games``                   ``silver.games``
``team_game``               ``silver.team_game``
``game_boxscore``           ``silver.game_boxscore``
``pitches``                 ``silver.pitches`` (regular-season games only)
==========================  ====================================================

The views ``isolated.games_all``, ``team_game_all``, ``game_boxscore_all`` and
``pitches_all`` are the modeled seasons and the isolated ones together, for analysis that
wants every season.

How it is built: the ordinary ingest steps (``fetch_mlb_games``, the Statcast load, the
silver build, ``mlb_lineups``) run unchanged against a scratch warehouse file that holds
only the isolated seasons, and the result is copied here with each column cast to the main
table's type. The isolated seasons' Statcast landing files live in
``data/raw/statcast_isolated/``, never in ``data/raw/statcast/``: a file there would be
appended to ``bronze.statcast_pitches`` by the next bronze build.

CLI
---
    python -m src.statcast.statcast_download --start-year 2020 --end-year 2020   # then move the CSVs
    python -m src.warehouse.isolated_seasons --build     # fetch, build and copy the isolated seasons
    python -m src.warehouse.isolated_seasons --check     # the modeled tables hold no isolated season
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Final, NamedTuple

import duckdb

from src.core.config import PROJECT_ROOT, WAREHOUSE_VARIABLE, get_logger, get_settings
from src.core.sql_helpers import SqlText
from src.warehouse import warehouse

logger = get_logger(__name__)

ISOLATED_SEASONS: Final[tuple[int, ...]] = (2020,)
"""Seasons stored for analysis only. No model, grader or prior reads them."""
SCHEMA: Final[str] = "isolated"
LANDING_DIR: Final[Path] = PROJECT_ROOT / "data" / "raw" / "statcast_isolated"
SCRATCH_ALIAS: Final[str] = "scratch"


class IsolationError(RuntimeError):
    """An isolated season reached a modeled table, or the isolated tables are inconsistent."""


class CopiedTable(NamedTuple):
    """One isolated table: where it is built in the scratch warehouse and what it mirrors."""

    name: str
    reference: str
    """The main-warehouse table whose columns and types it takes; also its scratch source."""
    season_filter: SqlText
    """Keeps only the isolated seasons' rows (``{seasons}`` is the season list)."""
    order_by: str


_IN_ISOLATED_GAMES: Final[SqlText] = (
    f"game_pk IN (SELECT game_pk FROM {SCRATCH_ALIAS}.silver.games WHERE season IN ({{seasons}}))"
)
COPIED_TABLES: Final[tuple[CopiedTable, ...]] = (
    CopiedTable(
        "statcast_pitches",
        "bronze.statcast_pitches",
        "game_year IN ({seasons})",
        "_game_date, game_pk, at_bat_number, pitch_number",
    ),
    CopiedTable("mlb_boxscore", "bronze.mlb_boxscore", _IN_ISOLATED_GAMES, "game_date, game_pk"),
    CopiedTable(
        "mlb_lineups", "bronze.mlb_lineups", _IN_ISOLATED_GAMES, "game_pk, team_side, batting_order"
    ),
    CopiedTable("games", "silver.games", "season IN ({seasons})", "game_date, game_pk"),
    CopiedTable(
        "team_game", "silver.team_game", "season IN ({seasons})", "team_id, local_date, game_pk"
    ),
    CopiedTable("game_boxscore", "silver.game_boxscore", _IN_ISOLATED_GAMES, "game_pk"),
    CopiedTable(
        "pitches",
        "silver.pitches",
        _IN_ISOLATED_GAMES,
        "_game_date, game_pk, at_bat_number, pitch_number",
    ),
)
SEEDED_TABLES: Final[tuple[str, ...]] = ("bronze.mlb_boxscore", "bronze.statcast_pitches")
"""Raw tables the scratch warehouse starts with, empty, in the main warehouse's types."""
ALL_SEASON_VIEWS: Final[tuple[str, ...]] = ("games", "team_game", "game_boxscore", "pitches")
"""Isolated tables that get an ``<name>_all`` view over the modeled and isolated seasons."""
MODELED_SEASON_COLUMNS: Final[dict[str, str]] = {
    "bronze.statcast_pitches": "game_year",
    "silver.games": "season",
    "silver.team_game": "season",
    "silver.pitches": "game_year",
}
"""Modeled tables and their season column: none may hold an isolated season."""


def season_list(seasons: tuple[int, ...] = ISOLATED_SEASONS) -> str:
    """The seasons as a SQL list body, e.g. ``"2020"``."""
    return ", ".join(str(int(season)) for season in seasons)


def conformed_select(
    connection: duckdb.DuckDBPyConnection, reference: str, source: str, where: SqlText
) -> SqlText:
    """Select ``source`` with exactly ``reference``'s columns, in its order and types.

    A column ``source`` lacks becomes a typed NULL; a column only ``source`` has is dropped
    (and logged), so the isolated table can be unioned with the main one.
    """
    source_columns = {row[0] for row in connection.execute(f"DESCRIBE {source}").fetchall()}
    reference_columns = [
        (row[0], row[1]) for row in connection.execute(f"DESCRIBE {reference}").fetchall()
    ]
    extra = sorted(source_columns - {name for name, _ in reference_columns})
    if extra:
        logger.info(
            "  %s: dropping %d column(s) %s lacks: %s", source, len(extra), reference, extra
        )
    projection = ", ".join(
        f'CAST("{name}" AS {column_type}) AS "{name}"'
        if name in source_columns
        else f'CAST(NULL AS {column_type}) AS "{name}"'
        for name, column_type in reference_columns
    )
    return f"SELECT {projection} FROM {source} WHERE {where}"


def copy_from_scratch(
    connection: duckdb.DuckDBPyConnection, seasons: tuple[int, ...] = ISOLATED_SEASONS
) -> dict[str, int]:
    """Create every ``isolated`` table from the attached scratch warehouse; return row counts."""
    connection.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    counts: dict[str, int] = {}
    for table in COPIED_TABLES:
        select = conformed_select(
            connection,
            table.reference,
            f"{SCRATCH_ALIAS}.{table.reference}",
            table.season_filter.format(seasons=season_list(seasons)),
        )
        connection.execute(
            f"CREATE OR REPLACE TABLE {SCHEMA}.{table.name} AS {select} ORDER BY {table.order_by}"
        )
        row = connection.execute(f"SELECT count(*) FROM {SCHEMA}.{table.name}").fetchone()
        counts[table.name] = int(row[0]) if row else 0
        logger.info("  %-28s %10s rows", f"{SCHEMA}.{table.name}", f"{counts[table.name]:,}")
    return counts


def create_all_season_views(connection: duckdb.DuckDBPyConnection) -> None:
    """``isolated.<name>_all``: the modeled seasons and the isolated ones together."""
    for name in ALL_SEASON_VIEWS:
        connection.execute(
            f"CREATE OR REPLACE VIEW {SCHEMA}.{name}_all AS "
            f"SELECT * FROM silver.{name} UNION ALL BY NAME SELECT * FROM {SCHEMA}.{name}"
        )


def modeled_rows_in_isolated_seasons(
    connection: duckdb.DuckDBPyConnection, seasons: tuple[int, ...] = ISOLATED_SEASONS
) -> dict[str, int]:
    """Rows of each modeled table that belong to an isolated season (every count must be 0)."""
    counts: dict[str, int] = {}
    for table, column in MODELED_SEASON_COLUMNS.items():
        row = connection.execute(
            f"SELECT count(*) FROM {table} WHERE {column} IN ({season_list(seasons)})"
        ).fetchone()
        counts[table] = int(row[0]) if row else 0
    return counts


def check_isolation(
    connection: duckdb.DuckDBPyConnection, seasons: tuple[int, ...] = ISOLATED_SEASONS
) -> None:
    """Raise unless the isolated seasons are present in ``isolated`` and absent everywhere else.

    Raises:
        IsolationError: If a modeled table holds an isolated season, an isolated table holds
            another season or a game the modeled spine also has, or a pitch has no game.
    """
    leaked = {t: n for t, n in modeled_rows_in_isolated_seasons(connection, seasons).items() if n}
    if leaked:
        raise IsolationError(f"isolated seasons {seasons} found in modeled tables: {leaked}")
    checks: dict[str, SqlText] = {
        "isolated games outside the isolated seasons": (
            f"SELECT count(*) FROM {SCHEMA}.games WHERE season NOT IN ({season_list(seasons)})"
        ),
        "games in both isolated.games and silver.games": (
            f"SELECT count(*) FROM {SCHEMA}.games JOIN silver.games USING (game_pk)"
        ),
        "isolated pitches without an isolated game": (
            f"SELECT count(*) FROM {SCHEMA}.pitches "
            f"WHERE game_pk NOT IN (SELECT game_pk FROM {SCHEMA}.games)"
        ),
        "isolated box scores without an isolated game": (
            f"SELECT count(*) FROM {SCHEMA}.game_boxscore "
            f"WHERE game_pk NOT IN (SELECT game_pk FROM {SCHEMA}.games)"
        ),
    }
    failed = {}
    for label, sql in checks.items():
        row = connection.execute(sql).fetchone()
        if row and row[0]:
            failed[label] = int(row[0])
    if failed:
        raise IsolationError(f"isolated tables are inconsistent: {failed}")


def load_isolated_statcast(connection: duckdb.DuckDBPyConnection) -> None:
    """``bronze.statcast_pitches`` of the scratch warehouse, from :data:`LANDING_DIR`."""
    if not sorted(LANDING_DIR.glob("*.csv")):
        raise FileNotFoundError(f"no Statcast landing files in {LANDING_DIR}")
    landing_glob = str(LANDING_DIR / "*.csv")
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE statcast_landing AS "
        "SELECT *, CAST(game_date AS DATE) AS _game_date, now() AS _ingested_at "
        f"FROM read_csv_auto('{landing_glob}', union_by_name=true, sample_size=-1)"
    )
    # as the main bronze build appends: into the seeded table, adding columns it lacks
    existing = {row[0] for row in connection.execute("DESCRIBE bronze.statcast_pitches").fetchall()}
    for name, column_type, *_ in connection.execute("DESCRIBE statcast_landing").fetchall():
        if name not in existing:
            connection.execute(
                f'ALTER TABLE bronze.statcast_pitches ADD COLUMN "{name}" {column_type}'
            )
    connection.execute(
        "INSERT INTO bronze.statcast_pitches BY NAME SELECT * FROM statcast_landing "
        "ORDER BY _game_date, game_pk, at_bat_number, pitch_number"
    )
    connection.execute("DROP TABLE statcast_landing")


def build_scratch_silver() -> None:
    """Inside the scratch warehouse: load its Statcast files and build the silver tables.

    Raises:
        IsolationError: If the configured warehouse is the main one.
    """
    scratch_path = get_settings().paths.warehouse_path
    if scratch_path.resolve() == (PROJECT_ROOT / "data" / "warehouse.duckdb").resolve():
        raise IsolationError("refusing to build isolated seasons inside the main warehouse")
    with warehouse.connect() as connection:
        warehouse.bootstrap(connection)
        run_id = int(time.time())
        load_isolated_statcast(connection)
        warehouse.build_silver_games(connection, run_id)
        warehouse.build_silver_teams(connection, run_id)
        warehouse.build_silver_team_game(connection, run_id)
        warehouse.build_silver_game_boxscore(connection, run_id)
        warehouse.build_silver_pitches(connection, run_id)


def seed_scratch(scratch_path: Path) -> None:
    """Create the scratch warehouse with the main warehouse's empty raw tables.

    The fetchers read the warehouse before they write, so the file must exist. Seeding the
    raw tables with the main column types makes the loads cast as they do in the main
    warehouse (a fresh table would take its types from the first rows fetched).
    """
    main_path = get_settings().paths.warehouse_path
    with warehouse.connect(path=scratch_path) as scratch:
        warehouse.bootstrap(scratch)
        scratch.execute(f"ATTACH '{main_path}' AS main_warehouse (READ_ONLY)")
        for table in SEEDED_TABLES:
            scratch.execute(f"CREATE TABLE {table} AS SELECT * FROM main_warehouse.{table} LIMIT 0")
        scratch.execute("DETACH main_warehouse")


def _run_in_scratch(scratch_path: Path, module: str, *arguments: str) -> None:
    environment = {**os.environ, WAREHOUSE_VARIABLE: str(scratch_path)}
    command = [sys.executable, "-m", module, *arguments]
    logger.info("scratch: %s", " ".join(command[1:]))
    subprocess.run(command, cwd=PROJECT_ROOT, env=environment, check=True)


def build(seasons: tuple[int, ...] = ISOLATED_SEASONS) -> dict[str, int]:
    """Fetch and build the isolated seasons in a scratch warehouse, then copy them in.

    Returns:
        Rows written to each ``isolated`` table.
    """
    season_arguments = [str(season) for season in seasons]
    with tempfile.TemporaryDirectory(prefix="isolated_seasons_") as scratch_dir:
        scratch_path = Path(scratch_dir) / "scratch.duckdb"
        seed_scratch(scratch_path)
        _run_in_scratch(scratch_path, "src.mlb.fetch_mlb_games", "--seasons", *season_arguments)
        _run_in_scratch(scratch_path, "src.warehouse.isolated_seasons", "--scratch-silver")
        _run_in_scratch(scratch_path, "src.mlb.mlb_lineups", "--seasons", *season_arguments)
        with warehouse.connect() as connection:
            connection.execute(f"ATTACH '{scratch_path}' AS {SCRATCH_ALIAS} (READ_ONLY)")
            try:
                counts = copy_from_scratch(connection, seasons)
            finally:
                connection.execute(f"DETACH {SCRATCH_ALIAS}")
            create_all_season_views(connection)
            check_isolation(connection, seasons)
    return counts


def main(argv: list[str] | None = None) -> int:
    """Build or check the ``isolated`` schema that holds 2020 apart from every model.

    ``--build`` writes it, ``--check`` verifies it (read-only).
    """
    parser = argparse.ArgumentParser(description="Seasons stored for analysis, out of every model")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true", help="fetch, build and copy them")
    group.add_argument("--check", action="store_true", help="verify the isolation")
    group.add_argument("--scratch-silver", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.scratch_silver:
        build_scratch_silver()
    elif arguments.build:
        build()
        logger.info("isolated seasons %s built and checked", ISOLATED_SEASONS)
    else:
        with warehouse.connect(read_only=True) as connection:
            check_isolation(connection)
        print(f"isolated seasons {ISOLATED_SEASONS}: present in {SCHEMA}.*, absent from the models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
