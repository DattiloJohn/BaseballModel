"""Layered DuckDB warehouse — the single source of truth for the pipeline.

External files are ingested once into ``bronze``; every downstream layer is derived
inside the database.

========  ====================================================================
bronze    Raw, as received. Only the type coercion needed to load.
silver    Cleaned, conformed and deduplicated; conformed keys; no feature logic.
gold      Aggregated baseball analytics.
platinum  Model-ready features — information available before first pitch only.
meta      Build provenance, run history, ingest log and data-quality results.
========  ====================================================================

This module builds the tables it owns (``silver.games`` … ``platinum.game_features``
and the serving views). Other tables are built by their own modules; the full build
order is documented in docs/markdown/README.md and reported by ``--check``.

CLI
---
    python -m src.warehouse.warehouse --layers bronze silver gold
    python -m src.warehouse.warehouse --layers all
    python -m src.warehouse.warehouse --check        # per-table freshness, exit 1 if anything is stale
    python -m src.warehouse.warehouse --validate     # schema, grain and key checks (read-only)
    python -m src.warehouse.warehouse --auto         # rebuild stale layers this module owns
    python -m src.warehouse.warehouse --list
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.functions import INNINGS_PITCHED_COLUMNS
from src.core.sql_helpers import SqlText, count_rows, fetch_count, table_exists
from src.warehouse.warehouse_meta import (
    LAYER_ORDER,
    WAREHOUSE_SCHEMAS,
    Layer,
    TableBuild,
    TableFreshness,
    adopt_existing_table,
    ensure_meta_tables,
    freshness_report,
    list_warehouse_tables,
    record_build,
    record_ingest,
    record_layer_run,
)

logger = get_logger(__name__)

WAREHOUSE_SOURCES: Final[tuple[str, ...]] = (
    "src/warehouse/warehouse.py",
    "src/core/sql_helpers.py",
    "src/core/functions.py",
)
"""Source files that determine the silver tables built here."""

GAME_FEATURE_SOURCES: Final[tuple[str, ...]] = (
    "src/features/data_pipeline.py",
    "src/statcast/statcast_aggregates.py",
    "src/core/functions.py",
    "src/core/sql_helpers.py",
    "src/core/teams.py",
    "src/features/weather.py",
    "src/features/umpire.py",
    "src/warehouse/finished_later.py",
)
"""Source files that determine ``platinum.game_features``."""

GAME_FEATURE_UPSTREAMS: Final[tuple[str, ...]] = (
    "bronze.mlb_boxscore",
    "silver.pitches",
    "gold.team_game_statcast",
    "gold.team_batting_statcast",
    "gold.sp_game_statcast",
    "gold.sp_platoon",
    "gold.pitcher_rolling_plus_metrics",
    "gold.pitch_tunnel_rolling",
    "gold.swing_decision_lineup",
    "gold.team_strength",
    "gold.game_weather",
    "gold.umpire_game",
    "gold.starter_edge_share",
)

RETROSHEET_PARQUET_EXCLUDED: Final[frozenset[str]] = frozenset(
    {
        # The crosswalk is a silver input (silver.game_crosswalk), not raw data.
        "game_crosswalk",
    }
)

SAFE_ID_COLUMNS: Final[tuple[str, ...]] = (
    "game_pk",
    "game_id",
    "gamePk",
    "game_date",
    "season_x",
    "home_id",
    "away_id",
    "home_name",
    "away_name",
    "homeSP_ID",
    "awaySP_ID",
    "homeSP_name",
    "awaySP_name",
)
"""Identifiers and scheduling facts that are known before first pitch."""

EARLY_SEASON_MONTHS: Final[tuple[int, ...]] = (3, 4, 5)
"""Months excluded from training: rolling features are still mostly empty early in a season."""


class WarehouseNotBuiltError(FileNotFoundError):
    """Raised when a read-only connection is requested but the warehouse file does not exist."""


# ---------------------------------------------------------------------------
# Connection and bootstrap
# ---------------------------------------------------------------------------
def connect(read_only: bool = False, path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Open the warehouse.

    Args:
        read_only: Open without write access (consumers; never blocks a writer's reads).
        path: Warehouse file; defaults to the configured warehouse path.

    Raises:
        WarehouseNotBuiltError: If ``read_only`` and the file does not exist.
    """
    settings = get_settings()
    warehouse_path = path or settings.paths.warehouse_path
    if read_only and not warehouse_path.exists():
        raise WarehouseNotBuiltError(
            f"warehouse not built yet: {warehouse_path}\n"
            "Build it with: python -m src.warehouse.warehouse --layers bronze silver gold"
        )
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(warehouse_path), read_only=read_only)
    if settings.runtime.duckdb_threads is not None:
        connection.execute(f"SET threads={settings.runtime.duckdb_threads}")
    return connection


def bootstrap(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the schemas, the reusable SQL macros and the ``meta`` tables."""
    for schema in WAREHOUSE_SCHEMAS:
        connection.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    # Convenience macros for ad-hoc SQL against the warehouse; ip_to_decimal is also
    # used by the silver build (it mirrors functions.ip_to_decimal).
    connection.execute(
        "CREATE OR REPLACE MACRO safe_div(n, d) AS CASE WHEN d IS NULL OR d = 0 THEN NULL ELSE n / d END"
    )
    connection.execute(
        "CREATE OR REPLACE MACRO american_to_prob(o) AS "
        "CASE WHEN o IS NULL THEN NULL WHEN o > 0 THEN 100.0/(o+100.0) ELSE (-o)/((-o)+100.0) END"
    )
    connection.execute(
        "CREATE OR REPLACE MACRO american_to_decimal(o) AS "
        "CASE WHEN o IS NULL THEN NULL WHEN o > 0 THEN 1 + o/100.0 ELSE 1 + 100.0/(-o) END"
    )
    # Statcast spray angle: negative = left field, positive = right field.
    connection.execute(
        "CREATE OR REPLACE MACRO spray_angle(hc_x, hc_y) AS degrees(atan2(hc_x - 125.42, 198.27 - hc_y))"
    )
    # Innings are recorded in thirds (5.1 = 5 1/3), so the raw float is not a decimal.
    connection.execute(
        "CREATE OR REPLACE MACRO ip_to_decimal(ip) AS "
        "CASE WHEN ip IS NULL THEN NULL ELSE floor(ip) + round(ip - floor(ip), 1) * 10.0 / 3.0 END"
    )
    ensure_meta_tables(connection)


def _materialise(
    connection: duckdb.DuckDBPyConnection,
    run_id: int,
    build: TableBuild,
    create: Callable[[], None],
    date_column: str | None = "game_date",
) -> None:
    """Run ``create``, then record the table's run history and provenance."""
    started_at = time.time()
    create()
    row_count = record_layer_run(
        connection, run_id, build.layer, build.table, started_at, date_column
    )
    record_build(connection, build)
    logger.info(
        "  %-38s %10s rows  (%.1fs)", build.table, f"{row_count:,}", time.time() - started_at
    )


# ---------------------------------------------------------------------------
# BRONZE — raw, as received
# ---------------------------------------------------------------------------
def build_bronze(
    connection: duckdb.DuckDBPyConnection, run_id: int, replace_statcast: bool = False
) -> None:
    """Load Statcast landing files and Retrosheet parquet, and track bronze tables loaded elsewhere."""
    logger.info("\nBRONZE (raw, as-received)")
    load_statcast_landing_files(connection, run_id, replace_statcast)
    load_retrosheet_parquet(connection, run_id)
    adopt_bronze_tables_loaded_elsewhere(connection)


def _statcast_landing_select(landing_glob: str) -> SqlText:
    return (
        "SELECT *, CAST(game_date AS DATE) AS _game_date, now() AS _ingested_at "
        f"FROM read_csv_auto('{landing_glob}', union_by_name=true, sample_size=-1)"
    )


def load_statcast_landing_files(
    connection: duckdb.DuckDBPyConnection, run_id: int, replace_statcast: bool = False
) -> None:
    """Load Statcast landing CSVs into ``bronze.statcast_pitches``.

    By default only games not already in bronze are appended, and columns that newer
    Statcast files add are added to the table. The landing files are disposable and the
    warehouse holds the only copy of historical pitches, so replacing the table with
    whatever CSVs happen to be present (one season, say) would destroy data; that
    requires ``replace_statcast=True``.
    """
    landing_dir = get_settings().paths.statcast_landing_dir
    landing_files = sorted(landing_dir.glob("*.csv"))
    if not landing_files:
        logger.info(
            "  (no Statcast landing files in %s — keeping bronze.statcast_pitches as is)",
            landing_dir,
        )
        return
    landing_glob = str(landing_dir / "*.csv")
    build = TableBuild(
        table="bronze.statcast_pitches",
        layer="bronze",
        sources=("src/statcast/statcast_download.py", "src/warehouse/warehouse.py"),
        builder="python -m src.statcast.statcast_download ... && python -m src.warehouse.warehouse --layers bronze",
    )
    if replace_statcast or not table_exists(connection, "bronze", "statcast_pitches"):

        def replace_table() -> None:
            connection.execute(
                "CREATE OR REPLACE TABLE bronze.statcast_pitches AS "
                f"{_statcast_landing_select(landing_glob)} "
                "ORDER BY CAST(game_date AS DATE), game_pk, at_bat_number, pitch_number"
            )

        _materialise(connection, run_id, build, replace_table, date_column="_game_date")
    else:
        _materialise(
            connection,
            run_id,
            build,
            lambda: _append_new_statcast_games(connection, landing_glob),
            "_game_date",
        )
    record_ingest(
        connection,
        "statcast",
        f"{len(landing_files)} landing files",
        count_rows(connection, build.table),
    )


def _append_new_statcast_games(connection: duckdb.DuckDBPyConnection, landing_glob: str) -> None:
    connection.execute(
        f"CREATE OR REPLACE TEMP TABLE statcast_landing AS {_statcast_landing_select(landing_glob)}"
    )
    existing_columns = {
        row[0] for row in connection.execute("DESCRIBE bronze.statcast_pitches").fetchall()
    }
    for column_name, column_type, *_ in connection.execute("DESCRIBE statcast_landing").fetchall():
        if column_name not in existing_columns:
            connection.execute(
                f'ALTER TABLE bronze.statcast_pitches ADD COLUMN "{column_name}" {column_type}'
            )
    before = count_rows(connection, "bronze.statcast_pitches")
    connection.execute(
        "INSERT INTO bronze.statcast_pitches BY NAME "
        "SELECT * FROM statcast_landing "
        "WHERE game_pk NOT IN (SELECT DISTINCT game_pk FROM bronze.statcast_pitches) "
        "ORDER BY _game_date, game_pk, at_bat_number, pitch_number"
    )
    connection.execute("DROP TABLE statcast_landing")
    logger.info(
        "  appended %s new pitches",
        f"{count_rows(connection, 'bronze.statcast_pitches') - before:,}",
    )


def load_retrosheet_parquet(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """Load the parsed Retrosheet game-log tables written by ``src.retrosheet.pipeline``."""
    retrosheet_dir = get_settings().paths.retrosheet_processed_dir
    for parquet_path in sorted(retrosheet_dir.glob("*.parquet")):
        table_stem = parquet_path.stem
        if table_stem in RETROSHEET_PARQUET_EXCLUDED:
            continue
        if fetch_count(connection, f"SELECT count(*) FROM read_parquet('{parquet_path}')") == 0:
            logger.info("  (skipping empty retrosheet table: %s)", table_stem)
            continue
        build = TableBuild(
            table=f"bronze.retro_{table_stem}",
            layer="bronze",
            sources=("src/retrosheet/parse.py", "src/warehouse/warehouse.py"),
            builder="python -m src.retrosheet.pipeline && python -m src.warehouse.warehouse --layers bronze",
        )

        def load_table(path: Path = parquet_path, target: str = build.table) -> None:
            connection.execute(
                f"CREATE OR REPLACE TABLE {target} AS SELECT * FROM read_parquet('{path}')"
            )

        _materialise(connection, run_id, build, load_table, date_column=None)


_BRONZE_EVENT_TABLES: Final[frozenset[str]] = frozenset(
    {"retro_events", "retro_weather", "retro_substitutions", "retro_event_starts"}
)


def _bronze_build_for(table_name: str) -> TableBuild:
    """Provenance of a bronze table loaded by another command."""
    qualified_name = f"bronze.{table_name}"
    if table_name == "mlb_boxscore":
        return TableBuild(
            table=qualified_name,
            layer="bronze",
            sources=("src/mlb/fetch_mlb_games.py",),
            builder="python -m src.mlb.fetch_mlb_games --seasons <seasons>",
        )
    if table_name == "chadwick_register":
        return TableBuild(
            table=qualified_name,
            layer="bronze",
            sources=("src/warehouse/player_xwalk.py",),
            builder="python -m src.warehouse.player_xwalk --refresh",
        )
    if table_name == "statcast_pitches":
        return TableBuild(
            table=qualified_name,
            layer="bronze",
            sources=("src/statcast/statcast_download.py", "src/warehouse/warehouse.py"),
            builder="python -m src.statcast.statcast_download ... && python -m src.warehouse.warehouse --layers bronze",
        )
    if table_name in _BRONZE_EVENT_TABLES:
        return TableBuild(
            table=qualified_name,
            layer="bronze",
            sources=("src/retrosheet/events.py",),
            builder="python -m src.retrosheet.events --seasons all",
        )
    return TableBuild(
        table=qualified_name,
        layer="bronze",
        sources=("src/retrosheet/parse.py", "src/warehouse/warehouse.py"),
        builder="python -m src.retrosheet.pipeline && python -m src.warehouse.warehouse --layers bronze",
    )


def adopt_bronze_tables_loaded_elsewhere(connection: duckdb.DuckDBPyConnection) -> None:
    """Record provenance for bronze tables without moving their build time forward."""
    for qualified_name in list_warehouse_tables(connection):
        schema, table_name = qualified_name.split(".")
        if schema == "bronze":
            adopt_existing_table(connection, _bronze_build_for(table_name))


# ---------------------------------------------------------------------------
# SILVER — cleaned and conformed
# ---------------------------------------------------------------------------
def _silver_build(table: str, depends_on: Sequence[str]) -> TableBuild:
    return TableBuild(
        table=table,
        layer="silver",
        sources=WAREHOUSE_SOURCES,
        depends_on=tuple(depends_on),
        builder="python -m src.warehouse.warehouse --layers silver",
    )


def silver_games_select() -> SqlText:
    """Canonical game spine: one row per ``game_pk`` from the box score."""
    return """
        SELECT game_pk,
               CAST(game_date AS TIMESTAMP)                         AS game_date,
               -- Park-local calendar date: every MLB park is behind UTC, so the
               -- US-Eastern date reproduces it (a 00:37Z start is the prior day).
               CAST(CAST(game_date AS TIMESTAMPTZ)
                    AT TIME ZONE 'America/New_York' AS DATE)        AS local_date,
               CAST(season_x AS SMALLINT)                           AS season,
               home_name, away_name,
               CAST(home_id AS INTEGER), CAST(away_id AS INTEGER),
               CAST(home_score AS SMALLINT), CAST(away_score AS SMALLINT),
               home_score = away_score                              AS is_tie
        FROM (
            SELECT *, row_number() OVER (PARTITION BY game_pk ORDER BY game_date) rn
            FROM bronze.mlb_boxscore
        ) WHERE rn = 1
        ORDER BY game_date, game_pk
    """


def build_silver_games(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """``silver.games`` — the spine every source maps to (``game_pk`` is the primary key)."""

    def create() -> None:
        connection.execute("""
            CREATE OR REPLACE TABLE silver.games (
                game_pk INTEGER PRIMARY KEY,
                game_date TIMESTAMP,
                local_date DATE,
                season SMALLINT,
                home_team VARCHAR, away_team VARCHAR,
                home_team_id INTEGER, away_team_id INTEGER,
                home_score SMALLINT, away_score SMALLINT,
                is_tie BOOLEAN
            )""")
        connection.execute(f"INSERT INTO silver.games {silver_games_select()}")

    _materialise(connection, run_id, _silver_build("silver.games", ["bronze.mlb_boxscore"]), create)


def build_silver_teams(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """``silver.teams`` — team dimension derived from the spine (franchise renames appear as rows)."""

    def create() -> None:
        connection.execute("""
            CREATE OR REPLACE TABLE silver.teams AS
            SELECT team_id, team_name, min(season) AS first_season, max(season) AS last_season
            FROM (
                SELECT home_team_id AS team_id, home_team AS team_name, season FROM silver.games
                UNION ALL
                SELECT away_team_id, away_team, season FROM silver.games
            ) GROUP BY 1, 2 ORDER BY 1, 3
        """)

    _materialise(
        connection,
        run_id,
        _silver_build("silver.teams", ["silver.games"]),
        create,
        date_column=None,
    )


def build_silver_team_game(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """``silver.team_game`` — one row per team-game, the grain team aggregates join on."""

    def create() -> None:
        connection.execute("""
            CREATE OR REPLACE TABLE silver.team_game AS
            SELECT game_pk, local_date, season, home_team_id AS team_id, away_team_id AS opponent_id,
                   home_team AS team_name, away_team AS opponent_name, TRUE AS is_home,
                   home_score AS runs_scored, away_score AS runs_allowed
            FROM silver.games
            UNION ALL
            SELECT game_pk, local_date, season, away_team_id, home_team_id,
                   away_team, home_team, FALSE,
                   away_score, home_score
            FROM silver.games
            ORDER BY team_id, local_date, game_pk
        """)

    _materialise(
        connection,
        run_id,
        _silver_build("silver.team_game", ["silver.games"]),
        create,
        "local_date",
    )


def build_silver_game_boxscore(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """``silver.game_boxscore`` — box-score lines with innings converted to true decimals."""
    source_columns = [
        row[0] for row in connection.execute("DESCRIBE bronze.mlb_boxscore").fetchall()
    ]
    box_score_prefixes = (
        "homeSP_",
        "awaySP_",
        "homeBatting",
        "awayBatting",
        "homePitching",
        "awayPitching",
    )
    kept_columns = [column for column in source_columns if column.startswith(box_score_prefixes)]
    projection = ", ".join(
        f'ip_to_decimal("{column}") AS "{column}"'
        if column in INNINGS_PITCHED_COLUMNS
        else f'"{column}"'
        for column in kept_columns
    )

    def create() -> None:
        connection.execute(f"""
            CREATE OR REPLACE TABLE silver.game_boxscore AS
            SELECT game_pk, {projection}
            FROM (SELECT *, row_number() OVER (PARTITION BY game_pk ORDER BY game_date) rn
                  FROM bronze.mlb_boxscore) WHERE rn = 1
        """)

    build = _silver_build("silver.game_boxscore", ["bronze.mlb_boxscore"])
    _materialise(connection, run_id, build, create, date_column=None)


def build_silver_pitches(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """``silver.pitches`` — Statcast pitches of regular-season games in the spine only."""

    def create() -> None:
        connection.execute("""
            CREATE OR REPLACE TABLE silver.pitches AS
            SELECT p.*
            FROM bronze.statcast_pitches p
            JOIN silver.games g USING (game_pk)
            ORDER BY p._game_date, p.game_pk, p.at_bat_number, p.pitch_number
        """)

    build = _silver_build("silver.pitches", ["bronze.statcast_pitches", "silver.games"])
    _materialise(connection, run_id, build, create, date_column="_game_date")


def build_silver_game_crosswalk(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """``silver.game_crosswalk`` — Retrosheet game id ↔ MLB ``game_pk`` (from the match step)."""
    crosswalk_path = get_settings().paths.retrosheet_processed_dir / "game_crosswalk.parquet"
    if not crosswalk_path.exists():
        logger.info("  (no %s — keeping silver.game_crosswalk as is)", crosswalk_path)
        return

    def create() -> None:
        connection.execute(
            f"CREATE OR REPLACE TABLE silver.game_crosswalk AS SELECT * FROM read_parquet('{crosswalk_path}')"
        )

    build = TableBuild(
        table="silver.game_crosswalk",
        layer="silver",
        sources=("src/warehouse/warehouse.py", "src/retrosheet/match.py"),
        depends_on=("bronze.retro_games", "silver.games"),
        builder="python -m src.retrosheet.pipeline && python -m src.warehouse.warehouse --layers silver",
    )
    _materialise(connection, run_id, build, create, date_column=None)


def build_silver(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """Build every silver table owned by this module."""
    logger.info("\nSILVER (cleaned / conformed)")
    build_silver_games(connection, run_id)
    build_silver_teams(connection, run_id)
    build_silver_team_game(connection, run_id)
    build_silver_game_boxscore(connection, run_id)
    build_silver_pitches(connection, run_id)
    build_silver_game_crosswalk(connection, run_id)


# ---------------------------------------------------------------------------
# GOLD — aggregated analytics
# ---------------------------------------------------------------------------
def build_gold(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """Build ``gold.team_game_statcast``; the other gold tables have their own builders."""
    from src.statcast.statcast_aggregates import AGGREGATE_SOURCES, build_team_game_statcast

    logger.info("\nGOLD (aggregated analytics)")
    build = TableBuild(
        table="gold.team_game_statcast",
        layer="gold",
        sources=AGGREGATE_SOURCES,
        depends_on=("silver.pitches",),
        builder="python -m src.warehouse.warehouse --layers gold",
    )

    def create() -> None:
        aggregate = build_team_game_statcast(connection)
        connection.register("_team_game_statcast", aggregate)
        try:
            connection.execute(
                "CREATE OR REPLACE TABLE gold.team_game_statcast AS SELECT * FROM _team_game_statcast"
            )
        finally:
            connection.unregister("_team_game_statcast")

    _materialise(connection, run_id, build, create)


# ---------------------------------------------------------------------------
# PLATINUM — model features and serving views
# ---------------------------------------------------------------------------
def feature_columns(
    game_feature_columns: Sequence[str], raw_game_columns: Sequence[str]
) -> list[str]:
    """Pre-first-pitch columns of the feature frame, decided by provenance.

    Every column the feature pipeline *creates* is lagged by construction. Every column
    it *inherits* from ``bronze.mlb_boxscore`` describes the completed game (final
    scores, box-score lines, per-game Statcast aggregates). Deriving the allowlist from
    that rule — instead of blocklisting known-bad names — means a new raw column added
    upstream is excluded by default rather than silently becoming a perfect predictor.
    """
    raw_columns = set(raw_game_columns)
    engineered = [column for column in game_feature_columns if column not in raw_columns]
    identifiers = [column for column in SAFE_ID_COLUMNS if column in game_feature_columns]
    return identifiers + engineered


def _training_filter() -> SqlText:
    months = ", ".join(str(month) for month in EARLY_SEASON_MONTHS)
    return f"NOT g.is_tie AND month(g.local_date) NOT IN ({months})"


def create_serving_views(
    connection: duckdb.DuckDBPyConnection, allowed_columns: Sequence[str]
) -> None:
    """Publish the feature allowlist and the leakage-safe training/inference views."""
    connection.execute(
        "CREATE OR REPLACE TABLE meta.feature_columns AS SELECT * FROM (VALUES "
        + ", ".join(f"('{column}')" for column in allowed_columns)
        + ") AS t(column_name)"
    )
    selected = ", ".join(f'f."{column}"' for column in allowed_columns)
    connection.execute(f"""
        CREATE OR REPLACE VIEW platinum.training_features AS
        SELECT {selected}
        FROM platinum.game_features f
        JOIN silver.games g USING (game_pk)
        WHERE {_training_filter()}
    """)
    connection.execute(f"""
        CREATE OR REPLACE VIEW platinum.training_labels AS
        SELECT g.game_pk,
               CAST(g.home_score > g.away_score AS TINYINT) AS is_win_home,
               g.home_score, g.away_score, g.local_date, g.season
        FROM platinum.game_features f
        JOIN silver.games g USING (game_pk)
        WHERE {_training_filter()}
    """)
    connection.execute("""
        CREATE OR REPLACE VIEW platinum.training_set AS
        SELECT f.*, l.is_win_home
        FROM platinum.training_features f
        JOIN platinum.training_labels l USING (game_pk)
    """)
    connection.execute(f"""
        CREATE OR REPLACE VIEW platinum.inference_set AS
        SELECT {selected}
        FROM platinum.game_features f
        JOIN silver.games g USING (game_pk)
        WHERE g.local_date >= current_date
    """)


def build_platinum(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """Materialise ``platinum.game_features`` and publish the serving views."""
    from src.features.data_pipeline import build_game_features

    logger.info("\nPLATINUM (model features)")
    artifacts = build_game_features(connection=connection)
    game_features = artifacts.game_features
    build = TableBuild(
        table="platinum.game_features",
        layer="platinum",
        sources=GAME_FEATURE_SOURCES,
        depends_on=GAME_FEATURE_UPSTREAMS,
        builder="python -m src.warehouse.warehouse --layers platinum",
    )

    def create() -> None:
        connection.register("_game_features", game_features)
        try:
            connection.execute(
                "CREATE OR REPLACE TABLE platinum.game_features AS SELECT *, now() AS _built_at FROM _game_features"
            )
        finally:
            connection.unregister("_game_features")

    _materialise(connection, run_id, build, create)
    allowed_columns = feature_columns(
        list(game_features.columns), list(artifacts.raw_games.columns)
    )
    create_serving_views(connection, allowed_columns)
    training_rows = count_rows(connection, "platinum.training_set")
    withheld_count = len(game_features.columns) - len(allowed_columns)
    logger.info(
        "  platinum.training_set (view)            %10s rows  (%d feature columns; %d post-game "
        "columns withheld)",
        f"{training_rows:,}",
        len(allowed_columns),
        withheld_count,
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
class TableContract(BaseModel):
    """A documented warehouse table or view and its uniqueness grain."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    kind: Literal["table", "view"] = "table"
    grain: tuple[str, ...] = ()
    game_key: str | None = None
    """Column that must resolve to ``silver.games.game_pk``."""


class ValidationIssue(BaseModel):
    """One problem found by :func:`validate_warehouse`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    check: str
    detail: str


def _contract(table: str, grain: str = "", game_key: str | None = None) -> TableContract:
    columns = tuple(column.strip() for column in grain.split(",") if column.strip())
    return TableContract(table=table, grain=columns, game_key=game_key)


WAREHOUSE_CONTRACTS: Final[tuple[TableContract, ...]] = (
    _contract("bronze.mlb_boxscore", "game_pk"),
    _contract("bronze.mlb_lineups", "game_pk, team_side, batting_order", game_key="game_pk"),
    _contract("bronze.statcast_pitches", "game_pk, at_bat_number, pitch_number"),
    _contract("bronze.chadwick_register", "key_uuid"),
    _contract("bronze.retro_games", "retrosheet_game_id"),
    _contract("bronze.retro_batting"),
    _contract("bronze.retro_fielding"),
    _contract("bronze.retro_pitching"),
    _contract("bronze.retro_game_info"),
    _contract("bronze.retro_lineups"),
    _contract("bronze.retro_parks"),
    _contract("bronze.retro_umpires"),
    _contract("bronze.retro_events"),
    _contract("bronze.retro_event_starts"),
    _contract("bronze.retro_substitutions"),
    _contract("bronze.retro_weather"),
    _contract("silver.games", "game_pk"),
    _contract("silver.teams", "team_id, team_name"),
    _contract("silver.team_game", "game_pk, team_id", game_key="game_pk"),
    _contract("silver.game_boxscore", "game_pk", game_key="game_pk"),
    _contract("silver.pitches", "game_pk, at_bat_number, pitch_number", game_key="game_pk"),
    _contract("silver.game_crosswalk", "retrosheet_game_id"),
    _contract("silver.player_xwalk", "mlbam_id"),
    _contract("silver.lineup_actual", "game_pk, team_side, batting_order", game_key="game_pk"),
    _contract("silver.odds_book_lines", "game_date, start_utc, home_team, away_team, sportsbook"),
    _contract("gold.team_game_statcast", "game_pk, is_home", game_key="game_pk"),
    _contract("gold.team_batting_statcast", "game_pk, bat_is_home", game_key="game_pk"),
    _contract("gold.sp_game_statcast", "game_pk, pitcher", game_key="game_pk"),
    _contract("gold.sp_platoon", "game_pk, pitcher, stand", game_key="game_pk"),
    _contract("gold.batter_game_stats", "mlbam_id, game_pk", game_key="game_pk"),
    _contract("gold.pitcher_game_stats", "mlbam_id, game_pk", game_key="game_pk"),
    _contract("gold.bullpen_game_stats", "team_id, game_pk", game_key="game_pk"),
    _contract("gold.pitcher_game_plus", "pitcher_id, game_pk", game_key="game_pk"),
    _contract("gold.pitcher_rolling_plus_metrics", "pitcher_id, game_pk", game_key="game_pk"),
    _contract("gold.pitch_tunnel_game", "pitcher_id, game_pk", game_key="game_pk"),
    _contract("gold.pitch_tunnel_rolling", "pitcher_id, game_pk", game_key="game_pk"),
    _contract("gold.swing_decision_game", "batter_id, game_pk", game_key="game_pk"),
    _contract("gold.swing_decision_rolling", "batter_id, game_pk", game_key="game_pk"),
    _contract("gold.swing_decision_lineup", "game_pk, is_home", game_key="game_pk"),
    _contract("gold.odds_by_game", "game_date, start_utc, away_code, home_code"),
    _contract("gold.team_strength", "game_pk", game_key="game_pk"),
    _contract("gold.game_weather", "game_pk", game_key="game_pk"),
    _contract("gold.umpire_game", "game_pk", game_key="game_pk"),
    _contract("gold.starter_edge_share", "game_pk, is_home", game_key="game_pk"),
    _contract("platinum.game_features", "game_pk", game_key="game_pk"),
    _contract("platinum.lineup_features", "game_pk", game_key="game_pk"),
    _contract("platinum.game_odds", "gamePk", game_key="gamePk"),
    TableContract(table="platinum.training_features", kind="view"),
    TableContract(table="platinum.training_labels", kind="view"),
    TableContract(table="platinum.training_set", kind="view"),
    TableContract(table="platinum.inference_set", kind="view"),
    TableContract(table="platinum.training_set_lineup", kind="view"),
    TableContract(table="platinum.inference_set_lineup", kind="view"),
)


def _contract_issues(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> list[ValidationIssue]:
    schema, table_name = contract.table.split(".")
    if not table_exists(connection, schema, table_name):
        return [ValidationIssue(table=contract.table, check="exists", detail="missing")]
    try:
        connection.execute(f"SELECT * FROM {contract.table} LIMIT 0").fetchall()
    except duckdb.Error as error:
        return [
            ValidationIssue(table=contract.table, check="binds", detail=str(error).splitlines()[0])
        ]
    issues: list[ValidationIssue] = []
    if contract.grain:
        grain = ", ".join(contract.grain)
        duplicates = fetch_count(
            connection,
            f"SELECT count(*) FROM (SELECT {grain} FROM {contract.table} GROUP BY ALL HAVING count(*) > 1)",
        )
        if duplicates:
            issues.append(
                ValidationIssue(
                    table=contract.table, check="grain", detail=f"{duplicates} duplicate ({grain})"
                )
            )
    if contract.game_key:
        orphans = fetch_count(
            connection,
            f"SELECT count(*) FROM {contract.table} "
            f"WHERE {contract.game_key} NOT IN (SELECT game_pk FROM silver.games)",
        )
        if orphans:
            issues.append(
                ValidationIssue(
                    table=contract.table,
                    check="game_key",
                    detail=f"{orphans} rows not in silver.games",
                )
            )
    return issues


def validate_warehouse(connection: duckdb.DuckDBPyConnection) -> list[ValidationIssue]:
    """Check every documented table and view: existence, binding, grain and game keys.

    Tables present in the warehouse but not documented in :data:`WAREHOUSE_CONTRACTS`
    are reported too, so the documentation cannot silently fall behind.
    """
    issues = [
        issue
        for contract in WAREHOUSE_CONTRACTS
        for issue in _contract_issues(connection, contract)
    ]
    documented = {contract.table for contract in WAREHOUSE_CONTRACTS}
    for table in list_warehouse_tables(connection):
        if table not in documented:
            issues.append(
                ValidationIssue(
                    table=table, check="documented", detail="not in WAREHOUSE_CONTRACTS"
                )
            )
    return issues


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------
LAYER_BUILDERS: Final[dict[Layer, Callable[[duckdb.DuckDBPyConnection, int], None]]] = {
    "bronze": build_bronze,
    "silver": build_silver,
    "gold": build_gold,
    "platinum": build_platinum,
}


def build_layers(layers: Sequence[Layer], replace_statcast: bool = False) -> None:
    """Build the given layers in order on a read-write connection."""
    with connect() as connection:
        bootstrap(connection)
        run_id = int(time.time())
        logger.info(
            "Building warehouse -> %s  (run_id=%d)", get_settings().paths.warehouse_path, run_id
        )
        for layer in layers:
            if layer == "bronze":
                build_bronze(connection, run_id, replace_statcast)
            else:
                LAYER_BUILDERS[layer](connection, run_id)
        log_layer_summary(connection)


def log_layer_summary(connection: duckdb.DuckDBPyConnection) -> None:
    """Log the number of tables in each schema."""
    rows = connection.execute("""
        SELECT table_schema, count(*) FROM information_schema.tables
        WHERE table_schema IN ('bronze','silver','gold','platinum','meta')
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    logger.info("\nlayers: %s", ", ".join(f"{schema}={count}" for schema, count in rows))


def owned_layers_to_rebuild(report: Sequence[TableFreshness]) -> list[Layer]:
    """Layers containing a stale table that ``warehouse.py`` itself rebuilds."""
    stale_layers = {
        verdict.layer
        for verdict in report
        if verdict.status == "stale"
        and (verdict.builder or "").startswith("python -m src.warehouse.warehouse")
    }
    return [layer for layer in LAYER_ORDER if layer in stale_layers and layer != "bronze"]


def print_freshness(report: Sequence[TableFreshness]) -> int:
    """Print the freshness report and return the number of stale tables."""
    stale_count = 0
    for verdict in report:
        marker = {"ok": " ok  ", "stale": "STALE", "legacy": "legacy", "untracked": "untracked"}[
            verdict.status
        ]
        print(f"  [{marker:9}] {verdict.table:40} {verdict.reason}")
        if verdict.status == "stale":
            stale_count += 1
            print(f"               rebuild: {verdict.builder}")
    return stale_count


def list_tables() -> None:
    """Print every warehouse table and view with its row count."""
    with connect(read_only=True) as connection:
        rows = connection.execute("""
            SELECT table_schema, table_name, table_type FROM information_schema.tables
            WHERE table_schema IN ('bronze','silver','gold','platinum','meta')
            ORDER BY 1, 2""").fetchall()
        for schema, table_name, table_type in rows:
            row_count = count_rows(connection, f'"{schema}"."{table_name}"')
            kind = "view" if table_type == "VIEW" else ""
            print(f"  {schema + '.' + table_name:44} {row_count:>10,} {kind}")


def run_freshness_check() -> int:
    """``--check``: print per-table freshness and return 1 if any table is stale."""
    with connect(read_only=True) as connection:
        report = freshness_report(connection)
    stale_count = print_freshness(report)
    print("\nup to date" if stale_count == 0 else f"\n{stale_count} stale table(s)")
    return 1 if stale_count else 0


def run_validation() -> int:
    """``--validate``: print schema/grain/key issues and return 1 if any were found."""
    with connect(read_only=True) as connection:
        issues = validate_warehouse(connection)
    for issue in issues:
        print(f"  [{issue.check}] {issue.table}: {issue.detail}")
    print("\nwarehouse valid" if not issues else f"\n{len(issues)} issue(s)")
    return 1 if issues else 0


def run_auto_rebuild() -> int:
    """``--auto``: rebuild stale layers owned here and list stale tables owned elsewhere."""
    with connect(read_only=True) as connection:
        report = freshness_report(connection)
    layers_to_rebuild = owned_layers_to_rebuild(report)
    if layers_to_rebuild:
        build_layers(layers_to_rebuild)
    for verdict in report:
        if verdict.status == "stale" and verdict.layer not in layers_to_rebuild:
            print(f"  still stale: {verdict.table} — run: {verdict.builder}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build and inspect the layered DuckDB warehouse")
    parser.add_argument(
        "--layers",
        nargs="+",
        default=["bronze", "silver", "gold"],
        choices=["bronze", "silver", "gold", "platinum", "all"],
    )
    parser.add_argument(
        "--replace-statcast",
        action="store_true",
        help="replace bronze.statcast_pitches with the landing files instead of appending",
    )
    parser.add_argument("--list", action="store_true", help="list tables and row counts")
    parser.add_argument(
        "--check", action="store_true", help="per-table freshness; exit 1 if any is stale"
    )
    parser.add_argument(
        "--validate", action="store_true", help="schema, grain and key checks (read-only)"
    )
    parser.add_argument(
        "--auto", action="store_true", help="rebuild stale layers owned by this module"
    )
    arguments = parser.parse_args(argv)

    if arguments.list:
        list_tables()
        return 0
    if arguments.check:
        return run_freshness_check()
    if arguments.validate:
        return run_validation()
    if arguments.auto:
        return run_auto_rebuild()
    requested_layers: list[Layer] = (
        list(LAYER_ORDER) if "all" in arguments.layers else list(arguments.layers)
    )
    build_layers(requested_layers, arguments.replace_statcast)
    return 0


if __name__ == "__main__":
    sys.exit(main())
