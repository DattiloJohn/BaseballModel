"""Canonical player-identity crosswalk — the single source of truth for player ids.

The player analog of ``teams.py``. Three id namespaces meet in this project:

===============  ============================  ==================================
namespace        example                       used by
===============  ============================  ==================================
MLBAM id         ``545361`` (int)              Statcast (``batter``/``pitcher``),
                                               MLB Stats API (``personId``)
Retrosheet id    ``troum001``                  Retrosheet lineups and events
FanGraphs id     ``10155``                     FanGraphs (optional)
===============  ============================  ==================================

MLBAM is the key every downstream table joins on; a Retrosheet ``player_id`` joins to
nothing until it passes through here. The Chadwick Bureau register (the public
crosswalk ``pybaseball.chadwick_register`` wraps) is ingested once into
``bronze.chadwick_register`` and conformed to ``silver.player_xwalk``, keyed and
uniqueness-enforced on ``mlbam_id``.

Chadwick carries no handedness; ``bats``/``throws`` come from Statcast downstream.

CLI
---
    python -m src.warehouse.player_xwalk            # ingest bronze (if absent) + build silver.player_xwalk
    python -m src.warehouse.player_xwalk --refresh  # re-download the register (weekly cadence)
    python -m src.warehouse.player_xwalk --check    # uniqueness and coverage report, no writes
"""

from __future__ import annotations

import argparse
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, count_rows, fetch_count, table_exists
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    record_build,
    record_ingest,
    zero_rules,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/warehouse/player_xwalk.py",
    "src/core/sql_helpers.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.warehouse.player_xwalk"


class ChadwickRegisterSource(BaseModel):
    """Where the Chadwick register lives: 16 CSV shards keyed by a hex character."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    base_url: str = "https://raw.githubusercontent.com/chadwickbureau/register/master/data"
    shard_keys: str = "0123456789abcdef"
    """``people-0.csv`` … ``people-f.csv``, split by the first hex character of ``key_uuid``."""
    timeout_seconds: int = 90

    def shard_urls(self) -> list[str]:
        """URL of every shard, in shard order."""
        return [f"{self.base_url}/people-{shard}.csv" for shard in self.shard_keys]


CHADWICK_REGISTER: Final[ChadwickRegisterSource] = ChadwickRegisterSource()

XWALK_COLUMNS: Final[dict[str, str]] = {
    "key_mlbam": "mlbam_id",
    "key_retro": "retro_id",
    "key_fangraphs": "fangraphs_id",
    "key_bbref": "bbref_id",
    "name_first": "name_first",
    "name_last": "name_last",
    "birth_year": "birth_year",
    "mlb_played_first": "mlb_first_year",
    "mlb_played_last": "mlb_last_year",
}
"""Register column -> conformed silver column; the order defines ``silver.player_xwalk``."""
INTEGER_COLUMNS: Final[frozenset[str]] = frozenset(
    {"birth_year", "mlb_first_year", "mlb_last_year"}
)


class RegisterDownloadError(RuntimeError):
    """Raised when a Chadwick register shard cannot be downloaded."""


# ---------------------------------------------------------------------------
# Bronze ingest
# ---------------------------------------------------------------------------
def _ssl_context() -> ssl.SSLContext:
    """CA context that also works on macOS framework Python, which lacks system CAs.

    Prefers certifi's bundle (the reason pybaseball reaches the same host while a bare
    urllib call fails with CERTIFICATE_VERIFY_FAILED) and falls back to the platform
    default when certifi is not installed.
    """
    try:
        import certifi
    except ModuleNotFoundError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def download_register(source: ChadwickRegisterSource = CHADWICK_REGISTER) -> pd.DataFrame:
    """Download and concatenate every register shard, as received (all source columns).

    Raises:
        RegisterDownloadError: If a shard cannot be fetched.
    """
    context = _ssl_context()
    shards: list[pd.DataFrame] = []
    for url in source.shard_urls():
        try:
            with urllib.request.urlopen(
                url, timeout=source.timeout_seconds, context=context
            ) as response:
                # every column as text: id columns mix integers and blanks
                shards.append(pd.read_csv(response, dtype=str, low_memory=False))
        except (urllib.error.URLError, TimeoutError) as error:
            raise RegisterDownloadError(f"could not download {url}: {error}") from error
    return pd.concat(shards, ignore_index=True)


def ingest_chadwick(connection: duckdb.DuckDBPyConnection, refresh: bool = False) -> int:
    """Load the register into ``bronze.chadwick_register`` and return its row count.

    Idempotent: when the table exists the download is skipped unless ``refresh`` — the
    register changes only when players debut, so a weekly refresh is plenty.
    """
    if table_exists(connection, "bronze", "chadwick_register") and not refresh:
        row_count = count_rows(connection, "bronze.chadwick_register")
        logger.info(
            "  bronze.chadwick_register already present (%s rows) — use --refresh to re-download",
            f"{row_count:,}",
        )
        return row_count

    started_at = time.time()
    register = download_register()
    connection.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    connection.register("_chadwick_register", register)
    try:
        connection.execute(
            "CREATE OR REPLACE TABLE bronze.chadwick_register AS "
            "SELECT *, now() AS _ingested_at FROM _chadwick_register"
        )
    finally:
        connection.unregister("_chadwick_register")
    build = TableBuild(
        table="bronze.chadwick_register",
        layer="bronze",
        sources=SOURCES,
        builder=f"{BUILDER_COMMAND} --refresh",
    )
    row_count = record_build(connection, build)
    record_ingest(
        connection, "chadwick_register", f"{len(CHADWICK_REGISTER.shard_keys)} shards", row_count
    )
    logger.info(
        "  bronze.chadwick_register %10s rows  (%.1fs)", f"{row_count:,}", time.time() - started_at
    )
    return row_count


# ---------------------------------------------------------------------------
# Silver crosswalk
# ---------------------------------------------------------------------------
PLAYER_XWALK_DDL: Final[SqlText] = """
    CREATE OR REPLACE TABLE silver.player_xwalk (
        mlbam_id BIGINT PRIMARY KEY,
        retro_id VARCHAR, fangraphs_id VARCHAR, bbref_id VARCHAR,
        name_first VARCHAR, name_last VARCHAR,
        birth_year INTEGER, mlb_first_year INTEGER, mlb_last_year INTEGER
    )"""


def _conformed_column_sql(register_column: str, xwalk_column: str) -> SqlText:
    """Typed silver expression: the integer MLBAM key, integer years, blank-free text ids."""
    if xwalk_column == "mlbam_id":
        return f"TRY_CAST({register_column} AS BIGINT) AS mlbam_id"
    if xwalk_column in INTEGER_COLUMNS:
        return f"CAST({register_column} AS INTEGER) AS {xwalk_column}"
    return f"NULLIF(CAST({register_column} AS VARCHAR), '') AS {xwalk_column}"


def player_xwalk_sql() -> SqlText:
    """SELECT producing one conformed row per MLBAM id.

    Keeps rows with an MLBAM id (everything downstream joins on it) that appear in an
    MLB context (``mlb_played_last`` present) — dropping minor-league-only and non-MLB
    people leaves the ~23K players who can appear in a game. On the rare duplicate id
    the most complete row wins (has a Retrosheet id, then latest final season).
    """
    conformed_columns = ",\n                   ".join(
        _conformed_column_sql(register_column, xwalk_column)
        for register_column, xwalk_column in XWALK_COLUMNS.items()
    )
    return f"""
        WITH conformed AS (
            SELECT {conformed_columns}
            FROM bronze.chadwick_register
            WHERE key_mlbam IS NOT NULL AND key_mlbam <> ''
              AND mlb_played_last IS NOT NULL AND mlb_played_last <> ''
        )
        SELECT {", ".join(XWALK_COLUMNS.values())} FROM (
            SELECT *, row_number() OVER (
                PARTITION BY mlbam_id
                ORDER BY (retro_id IS NOT NULL) DESC, mlb_last_year DESC NULLS LAST
            ) AS rn
            FROM conformed
            WHERE mlbam_id IS NOT NULL
        ) WHERE rn = 1
    """


def build_player_xwalk(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``silver.player_xwalk`` (with its primary key) and return its row count."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS silver")
    connection.execute(PLAYER_XWALK_DDL)
    connection.execute(f"INSERT INTO silver.player_xwalk {player_xwalk_sql()}")
    build = TableBuild(
        table="silver.player_xwalk",
        layer="silver",
        sources=SOURCES,
        depends_on=("bronze.chadwick_register",),
        builder=BUILDER_COMMAND,
    )
    row_count = record_build(connection, build)
    logger.info("  silver.player_xwalk      %10s rows", f"{row_count:,}")
    return row_count


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class XwalkUniquenessReport(BaseModel):
    """Identity invariants on ``silver.player_xwalk``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    duplicate_mlbam_ids: int
    """Must be 0. The primary key guarantees it; checked so a regression is visible."""
    duplicate_retro_ids: int
    """Reported, not gated: two MLBAM ids sharing a Retrosheet id would corrupt Retrosheet
    joins, but a handful of such collisions exist upstream."""
    rows_with_retro_id: int


class XwalkCoverageReport(BaseModel):
    """How many ids the pipeline references resolve through the crosswalk.

    Join coverage, not row count, is the real test. A field is ``None`` when its source
    table is not built.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    statcast_batters_total: int | None = None
    statcast_batters_unmatched: int | None = None
    retro_players_total: int | None = None
    retro_players_unmatched: int | None = None


def uniqueness_report(connection: duckdb.DuckDBPyConnection) -> XwalkUniquenessReport:
    """Compute :class:`XwalkUniquenessReport` (read-only)."""
    return XwalkUniquenessReport(
        rows=count_rows(connection, "silver.player_xwalk"),
        duplicate_mlbam_ids=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT mlbam_id FROM silver.player_xwalk "
            "GROUP BY mlbam_id HAVING count(*) > 1)",
        ),
        duplicate_retro_ids=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT retro_id FROM silver.player_xwalk "
            "WHERE retro_id IS NOT NULL GROUP BY retro_id HAVING count(*) > 1)",
        ),
        rows_with_retro_id=fetch_count(
            connection, "SELECT count(*) FROM silver.player_xwalk WHERE retro_id IS NOT NULL"
        ),
    )


def coverage_report(connection: duckdb.DuckDBPyConnection) -> XwalkCoverageReport:
    """Compute :class:`XwalkCoverageReport` (read-only)."""
    statcast_total = statcast_unmatched = retro_total = retro_unmatched = None
    if table_exists(connection, "silver", "pitches"):
        statcast_total = fetch_count(
            connection, "SELECT count(DISTINCT batter) FROM silver.pitches"
        )
        statcast_unmatched = fetch_count(
            connection,
            "SELECT count(DISTINCT p.batter) FROM silver.pitches p "
            "LEFT JOIN silver.player_xwalk x ON p.batter = x.mlbam_id "
            "WHERE x.mlbam_id IS NULL",
        )
    if table_exists(connection, "bronze", "retro_lineups"):
        retro_total = fetch_count(
            connection, "SELECT count(DISTINCT player_id) FROM bronze.retro_lineups"
        )
        retro_unmatched = fetch_count(
            connection,
            "SELECT count(DISTINCT l.player_id) FROM bronze.retro_lineups l "
            "LEFT JOIN silver.player_xwalk x ON l.player_id = x.retro_id "
            "WHERE x.retro_id IS NULL",
        )
    return XwalkCoverageReport(
        statcast_batters_total=statcast_total,
        statcast_batters_unmatched=statcast_unmatched,
        retro_players_total=retro_total,
        retro_players_unmatched=retro_unmatched,
    )


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------
def build(refresh: bool = False) -> None:
    """Ingest the register, conform the crosswalk and enforce its identity gate."""
    with connect() as connection:
        logger.info("Player-ID crosswalk build")
        ingest_chadwick(connection, refresh=refresh)
        build_player_xwalk(connection)
        uniqueness = uniqueness_report(connection)
        logger.info("\n  uniqueness: %s", uniqueness.model_dump())
        logger.info("  coverage:   %s", coverage_report(connection).model_dump())
        enforce_quality_rules(
            connection, "silver.player_xwalk", zero_rules(uniqueness, ("duplicate_mlbam_ids",))
        )


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build the player-ID crosswalk")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="re-download the Chadwick register (else reuse bronze)",
    )
    parser.add_argument(
        "--check", action="store_true", help="uniqueness and coverage report, no writes"
    )
    arguments = parser.parse_args(argv)
    if arguments.check:
        with connect(read_only=True) as connection:
            print("uniqueness:", uniqueness_report(connection).model_dump())
            print("coverage:  ", coverage_report(connection).model_dump())
        return 0
    build(refresh=arguments.refresh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
