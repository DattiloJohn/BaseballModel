"""Shared helpers for the test suite: small in-memory tables and typed scalar queries."""

from __future__ import annotations

import duckdb
import pandas as pd


def create_table(
    connection: duckdb.DuckDBPyConnection, qualified_name: str, frame: pd.DataFrame
) -> None:
    """Create ``qualified_name`` (schema must exist) from a DataFrame."""
    connection.register("_test_frame", frame)
    try:
        connection.execute(f"CREATE TABLE {qualified_name} AS SELECT * FROM _test_frame")
    finally:
        connection.unregister("_test_frame")


TYPICAL_FIRST_PITCH: str = " 19:05:00"
"""Start time given to a date-only game (a typical evening first pitch)."""


def create_game_spine(connection: duckdb.DuckDBPyConnection, games: pd.DataFrame) -> None:
    """Create ``silver.games`` with the start times the rolling windows order by.

    Args:
        connection: Connection whose ``silver`` schema is created if missing.
        games: One row per game with ``game_pk`` and ``game_date``. A date-only
            ``game_date`` starts at :data:`TYPICAL_FIRST_PITCH`; a timestamp is used as given,
            which is how a doubleheader's start order is set.
    """
    spine = games[["game_pk", "game_date"]].drop_duplicates(subset=["game_pk"]).copy()
    spine["game_date"] = pd.to_datetime(
        spine["game_date"]
        .astype(str)
        .where(
            spine["game_date"].astype(str).str.contains(":"),
            spine["game_date"].astype(str) + TYPICAL_FIRST_PITCH,
        )
    )
    connection.execute("CREATE SCHEMA IF NOT EXISTS silver")
    connection.register("_test_spine", spine)
    try:
        connection.execute(
            "CREATE OR REPLACE TABLE silver.games AS "
            "SELECT CAST(game_pk AS BIGINT) AS game_pk, CAST(game_date AS TIMESTAMP) AS game_date "
            "FROM _test_spine"
        )
    finally:
        connection.unregister("_test_spine")


def query_value(connection: duckdb.DuckDBPyConnection, sql: str) -> object:
    """First column of the first row (``None`` for SQL NULL)."""
    row = connection.execute(sql).fetchone()
    assert row is not None, f"query returned no rows: {sql}"
    value: object = row[0]
    return value


def query_float(connection: duckdb.DuckDBPyConnection, sql: str) -> float:
    """First column of the first row as a float; fails the test if it is NULL."""
    value = query_value(connection, sql)
    assert isinstance(value, int | float), f"expected a number, got {value!r}"
    return float(value)


def query_int(connection: duckdb.DuckDBPyConnection, sql: str) -> int:
    """First column of the first row as an integer; fails the test if it is NULL."""
    value = query_value(connection, sql)
    assert isinstance(value, int), f"expected an integer, got {value!r}"
    return value
