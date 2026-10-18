"""Typed answers from DuckDB queries that ``src.core.sql_helpers`` does not cover.

``connection.execute(sql).fetchone()`` is typed as ``tuple | None``, so indexing it directly
hides the empty case from the type checker. Counts and single numbers have helpers in
:mod:`src.core.sql_helpers` (``fetch_count``, ``fetch_optional_float``, ``table_exists``); this module
adds a whole row and a table check by qualified name.

They live here rather than in ``sql_helpers`` because every edit to ``sql_helpers`` marks the
tables built from it stale, the silver layer included, and rebuilding silver needs the
Retrosheet crosswalk files (README §9 item 23).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import duckdb

from src.core.sql_helpers import table_exists

QueryParameters = Sequence[object] | None
"""Values for the query's ``?`` placeholders, in order."""


def query_row(
    connection: duckdb.DuckDBPyConnection, sql: str, parameters: QueryParameters = None
) -> tuple[Any, ...]:
    """The first row ``sql`` returns.

    Raises:
        LookupError: If the query returns no row (an aggregate query always returns one).
    """
    row = connection.execute(sql, parameters).fetchone()
    if row is None:
        raise LookupError(f"query returned no row: {sql}")
    return row


def qualified_table_exists(connection: duckdb.DuckDBPyConnection, qualified_name: str) -> bool:
    """Whether the table or view named ``schema.table`` (e.g. ``meta.model_runs``) exists."""
    schema, table = qualified_name.split(".")
    return table_exists(connection, schema, table)
