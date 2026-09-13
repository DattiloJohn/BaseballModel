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
