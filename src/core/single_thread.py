"""Reproducible reads: run a DuckDB connection on one thread.

A module of its own because it decides the last bits of the float averages the builders store:
every builder that uses it lists it in ``SOURCES``, so an edit here marks those tables stale.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import duckdb

from src.core.duckdb_queries import query_row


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
