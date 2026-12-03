"""Baseball Analysis: a free-form explorer over a Parquet snapshot of the warehouse.

The page lets the viewer pick any exported table, a chart type (histogram, scatter, trend,
bars, box plot, correlation matrix or rows) and its columns, with filters and a summary of the
columns in use. It reads the Parquet files in the browser (hyparquet, only the columns a chart
needs) and aggregates in JavaScript; it also shows the DuckDB query that gives the same numbers
from the warehouse.

The builder exports each table of the bronze, silver, gold and platinum schemas to one
compressed Parquet file in ``baseball_analysis_parquet/`` (next to this file, gitignored) and
embeds a manifest of them (tables, row counts, columns and their types, file names) in the page.
Every column carries a plain-English definition from
``dashboards.baseball_analysis_definitions``, shown on hover; the build stops if a column has none.
The new files are written to ``baseball_analysis_parquet.staging/`` and replace the old folder only
when every table has succeeded, so a build that stops leaves the previous snapshot in place.
The page is local only: it fetches the files from beside itself, so open it through
:mod:`dashboards.serve` (the ``dashboards`` launch configuration, ``python -m dashboards.serve``)
at http://localhost:8765/baseball_analysis_dashboard.html. It is not published as an artifact,
because artifacts do not serve Parquet files.

A file over :data:`RANGE_READ_BYTES` (the pitch-level tables) is marked ``range_read`` in the
manifest: the page then reads only the parts of it a chart or query needs, through byte-range
requests, instead of loading the whole file. ``http.server`` does not answer those, which is why
the page needs :mod:`dashboards.serve`.

Left out of the snapshot:

* the columns in ``DROPPED_COLUMNS`` (raw JSON responses);
* views (the platinum views repeat rows of the platinum tables);
* the schemas ``meta``, ``archive`` and ``isolated`` (the 2020 season).

    python -m dashboards.build_baseball_analysis_dashboard            # export and build
    python -m dashboards.build_baseball_analysis_dashboard --reuse    # rebuild the page only
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, Literal

import duckdb

from dashboards.baseball_analysis_definitions import table_definitions
from dashboards.page_builder import (
    DASHBOARD_DIRECTORY,
    DashboardData,
    dashboard_files,
    refresh_time,
    run_builder,
)
from src.warehouse.warehouse import connect

FILES = dashboard_files("baseball_analysis")
PARQUET_FOLDER: Final[str] = "baseball_analysis_parquet"
"""The folder, next to the page, that holds the snapshot; the page reads files under this path."""
PARQUET_DIRECTORY: Final[Path] = DASHBOARD_DIRECTORY / PARQUET_FOLDER

SCHEMAS: Final[tuple[str, ...]] = ("platinum", "gold", "silver", "bronze")
"""The exported schemas, in the order the page lists them."""
RANGE_READ_BYTES: Final[int] = 100_000_000
"""Files larger than this are read by the page in byte ranges, never loaded whole."""
DROPPED_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = {
    "bronze.odds_api_snapshots": ("snapshot",),
    "bronze.odds_api_spread_total_snapshots": ("snapshot",),
    "bronze.odds_api_pitcher_prop_snapshots": ("snapshot",),
}
"""Columns not exported: the raw Odds API JSON responses, unchartable and most of the bytes."""
ZSTD_LEVEL: Final[int] = 9

Role = Literal["numeric", "date", "category"]
NUMERIC_TYPES: Final[frozenset[str]] = frozenset(
    {
        "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
        "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
        "FLOAT", "DOUBLE", "REAL",
    }
)  # fmt: skip


def column_role(column_type: str) -> Role:
    """How the page offers a column: as a number, a date or time, or a category."""
    if column_type in NUMERIC_TYPES or column_type.startswith("DECIMAL"):
        return "numeric"
    if column_type.startswith(("DATE", "TIMESTAMP")):
        return "date"
    return "category"


def quoted(name: str) -> str:
    """``name`` as a DuckDB identifier."""
    return '"' + name.replace('"', '""') + '"'


def export_type(column_type: str) -> str | None:
    """The type a column is exported as, or ``None`` to keep it.

    HUGEINT and unsigned 64-bit columns are exported as DOUBLE (Parquet has no 128-bit integer
    the browser reader turns into a number); TIME and INTERVAL become text.
    """
    if column_type in ("HUGEINT", "UHUGEINT", "UBIGINT"):
        return "DOUBLE"
    if column_type.startswith(("TIME ", "INTERVAL")) or column_type == "TIME":
        return "VARCHAR"
    return None


def export_columns(
    columns: Sequence[tuple[str, str]], dropped: Sequence[str]
) -> list[tuple[str, str]]:
    """The exported columns and their exported types, without the ``dropped`` ones."""
    kept = []
    for name, column_type in columns:
        if name in dropped:
            continue
        kept.append((name, export_type(column_type) or column_type))
    return kept


def select_sql(table: str, columns: Sequence[tuple[str, str]], original: Mapping[str, str]) -> str:
    """The query that exports ``table``'s ``columns`` (cast where the exported type differs)."""
    parts = []
    for name, column_type in columns:
        if original[name] == column_type:
            parts.append(quoted(name))
        else:
            parts.append(f"CAST({quoted(name)} AS {column_type}) AS {quoted(name)}")
    schema, name = table.split(".")
    return f"SELECT {', '.join(parts)} FROM {quoted(schema)}.{quoted(name)}"


def parquet_rows(connection: duckdb.DuckDBPyConnection, path: Path) -> int:
    """The number of rows in the Parquet file at ``path``, from its footer."""
    row = connection.execute(
        "SELECT coalesce(sum(num_rows), 0) FROM parquet_file_metadata(?)", [str(path)]
    ).fetchone()
    assert row is not None
    return int(row[0])


def write_table(
    connection: duckdb.DuckDBPyConnection, table: str, query: str, directory: Path
) -> Path:
    """Write ``query``'s rows to ``<directory>/<table>.parquet`` and return the file."""
    path = directory / f"{table}.parquet"
    connection.execute(
        f"COPY ({query}) TO '{path}' (FORMAT parquet, COMPRESSION zstd, "
        f"COMPRESSION_LEVEL {ZSTD_LEVEL})"
    )
    return path


def snapshot_tables(connection: duckdb.DuckDBPyConnection) -> list[tuple[str, int]]:
    """Every base table in the exported schemas, with its exact row count, in page order."""
    listed = connection.execute(
        "SELECT schema_name, table_name FROM duckdb_tables() WHERE schema_name IN "
        f"({', '.join('?' for _ in SCHEMAS)})",
        list(SCHEMAS),
    ).fetchall()
    order = {schema: index for index, schema in enumerate(SCHEMAS)}
    tables = []
    for schema, name in sorted(listed, key=lambda row: (order[row[0]], row[1])):
        row = connection.execute(f"SELECT count(*) FROM {quoted(schema)}.{quoted(name)}").fetchone()
        assert row is not None
        tables.append((f"{schema}.{name}", int(row[0])))
    return tables


@contextmanager
def staged_directory(target: Path) -> Iterator[Path]:
    """An empty folder beside ``target`` that replaces it only when the block succeeds.

    When the block raises, ``target`` is left as it was and the new folder is removed. A folder
    left behind by a build that was killed is cleared first.
    """
    staging = target.with_name(f"{target.name}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        yield staging
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def compute() -> DashboardData:
    """Export the snapshot and return its manifest.

    The previous snapshot is replaced only after every table has been exported and checked.
    """
    tables: list[dict[str, Any]] = []
    with staged_directory(PARQUET_DIRECTORY) as directory, connect(read_only=True) as connection:
        connection.execute("SET enable_progress_bar = false")
        for table, rows in snapshot_tables(connection):
            schema, name = table.split(".")
            described = connection.execute(f"DESCRIBE {quoted(schema)}.{quoted(name)}").fetchall()
            original = {str(row[0]): str(row[1]) for row in described}
            dropped = DROPPED_COLUMNS.get(table, ())
            columns = export_columns(list(original.items()), dropped)
            definitions = table_definitions(table, [column for column, _ in columns])
            path = write_table(connection, table, select_sql(table, columns, original), directory)
            written_rows = parquet_rows(connection, path)
            if written_rows != rows:
                raise RuntimeError(f"{table}: wrote {written_rows:,} rows of {rows:,}")
            size = path.stat().st_size
            tables.append(
                {
                    "table": table,
                    "schema": schema,
                    "rows": rows,
                    "bytes": size,
                    "range_read": size > RANGE_READ_BYTES,
                    "files": [path.name],
                    "columns": [
                        {
                            "name": column,
                            "type": column_type,
                            "role": column_role(column_type),
                            "definition": definitions[column],
                        }
                        for column, column_type in columns
                    ],
                    "dropped": list(dropped),
                }
            )
            print(f"{table}: {rows:,} rows, {size / 1e6:.1f} MB")
    total = sum(table["bytes"] for table in tables)
    print(f"snapshot: {len(tables)} tables, {total / 1e6:.1f} MB")
    return {
        "built": refresh_time(),
        "folder": PARQUET_FOLDER,
        "tables": tables,
        "left_out": [],
        "total_bytes": total,
    }


if __name__ == "__main__":
    run_builder(__doc__, FILES, compute)
