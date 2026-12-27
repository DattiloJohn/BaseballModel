"""Database questions with clear answers (from ``sports_core.database``), and one-thread reads."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import duckdb
from sports_core.database import (
    qualified_table_exists,
    query_row,
)

__all__ = [
    "qualified_table_exists",
    "query_row",
    "single_threaded",
]


@contextmanager
def single_threaded(connection: duckdb.DuckDBPyConnection) -> Iterator[None]:
    """Run ``connection`` on one DuckDB thread inside the block, then restore its setting.

    Parallel ``sum`` / ``avg`` add their inputs in thread-dependent order, so a float
    aggregate can differ in its last bits from run to run. Code whose output must be
    bit-for-bit reproducible (a model trained on such aggregates) reads them here.
    """
    (threads,) = query_row(connection, "SELECT current_setting('threads')")
    connection.execute("SET threads = 1")
    try:
        yield
    finally:
        connection.execute(f"SET threads = {threads}")
