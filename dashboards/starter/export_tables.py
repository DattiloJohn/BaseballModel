"""Copies the database's tables into files the page can read.

In plain words: each table becomes one compressed file. The database is only read, never changed, and the
old files are replaced only when every new one is finished.
"""

from __future__ import annotations

import datetime
import logging
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Literal

import duckdb

from .settings import DASHBOARD_FOLDER, PROJECT_FOLDER, SHORT_NAME, DashboardSettings, LatestDate
from .snapshot import ColumnEntry, Latest, LeftOut, Role, Snapshot, TableEntry

logger = logging.getLogger(__name__)

PARQUET_FOLDER: Final[str] = f"{SHORT_NAME}_parquet"
SNAPSHOT_FILE: Final[Path] = DASHBOARD_FOLDER / f"{SHORT_NAME}_data.json"
RANGE_READ_BYTES: Final[int] = 95_000_000
"""The page reads files larger than this piece by piece instead of loading them whole."""
READABLE_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_]\w*", re.ASCII)
"""Table names the page's SQL box can use without quotation marks."""
NUMERIC_PREFIXES: Final[tuple[str, ...]] = (
    "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT",
    "UINTEGER", "UBIGINT", "UHUGEINT", "FLOAT", "DOUBLE", "REAL", "DECIMAL",
)  # fmt: skip
LONG_NUMBERS: Final[frozenset[str]] = frozenset(
    {"BIGINT", "HUGEINT", "UBIGINT", "UHUGEINT", "DECIMAL"}
)
LARGEST_EXACT: Final[int] = 2**53 - 1
"""A browser rounds whole numbers beyond this one."""
VIEW_REASON: Final[str] = (
    "It is a view (a saved query). Save its result as a table to show it here."
)


def counted(number: int, word: str) -> str:
    """``number`` with ``word``, such as "1 row" or "2,000 rows"."""
    return f"{number:,} {word}{'' if number == 1 else 's'}"


def quoted(name: str) -> str:
    """``name`` as SQL writes it, safe with spaces and capitals."""
    return '"' + name.replace('"', '""') + '"'


def quoted_table(table: str) -> str:
    """``schema.table`` as SQL writes it."""
    return ".".join(quoted(part) for part in table.split(".", 1))


def column_role(column_type: str) -> Role:
    """How the page offers a column: as a number, a date, or a category (words)."""
    if column_type.startswith(("DATE", "TIMESTAMP")):
        return "date"
    return "numeric" if column_type.startswith(NUMERIC_PREFIXES) else "category"


def is_nested(column_type: str) -> bool:
    """Whether a column holds a list or a record, which the page shows as text."""
    return column_type.startswith(("STRUCT", "MAP", "UNION")) or column_type.endswith(("]", "JSON"))


def export_type(column_type: str) -> str:
    """The type a column has in its file: a few database types do not exist in a browser."""
    if column_type in ("HUGEINT", "UHUGEINT", "UBIGINT"):
        return "DOUBLE"
    if re.match(r"(TIME|TIME_NS|INTERVAL|ENUM|BIT|BIGNUM)\b", column_type):
        return "VARCHAR"
    return "VARCHAR" if is_nested(column_type) else column_type


def selected(column: str, column_type: str, file_type: str) -> str:
    """The SQL that reads one column in the type its file holds."""
    name = quoted(column)
    if is_nested(column_type):
        return f"CAST(to_json({name}) AS VARCHAR) AS {name}"
    return name if file_type == column_type else f"CAST({name} AS {file_type}) AS {name}"


def file_types(
    connection: duckdb.DuckDBPyConnection, source: str, columns: dict[str, str]
) -> dict[str, str]:
    """The type each column has in its file. Numbers a browser would round, such as long ids, are text."""
    types = {name: export_type(kind) for name, kind in columns.items()}
    if long := [
        name
        for name, kind in columns.items()
        if kind.split("(")[0] in LONG_NUMBERS and not is_nested(kind)
    ]:
        checks = (f"bool_or(abs({quoted(name)}::DOUBLE) > {LARGEST_EXACT})" for name in long)
        found = connection.execute(f"SELECT {', '.join(checks)} FROM {source}").fetchone() or ()
        types |= {name: "VARCHAR" for name, rounded in zip(long, found, strict=True) if rounded}
    return types


@contextmanager
def staged_folder(target: Path) -> Iterator[Path]:
    """An empty folder that takes ``target``'s place only when everything in it is finished."""
    staging = target.with_name(f"{target.name}.staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    try:
        yield staging
        shutil.rmtree(target, ignore_errors=True)
        staging.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def count_rows(connection: duckdb.DuckDBPyConnection, source: str, *values: str) -> int:
    """The number of rows in ``source``, a quoted table name or a function that reads a file."""
    counted = connection.execute(f"SELECT count(*) FROM {source}", list(values)).fetchone()
    return int(counted[0]) if counted else 0


def export_table(connection: duckdb.DuckDBPyConnection, table: str, folder: Path) -> TableEntry:
    """Write one table to its file and describe it.

    Raises:
        RuntimeError: If the file does not hold as many rows as the table.
    """
    source = quoted_table(table)
    columns = {
        str(name): str(column_type)
        for name, column_type, *_ in connection.execute(f"DESCRIBE {source}").fetchall()
    }
    types = file_types(connection, source, columns)
    wanted = ", ".join(selected(name, kind, types[name]) for name, kind in columns.items())
    path = folder / f"{table}.parquet"
    escaped_path = str(path).replace("'", "''")
    connection.execute(
        f"COPY (SELECT {wanted} FROM {source}) "
        f"TO '{escaped_path}' (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 9)"
    )
    rows = count_rows(connection, source)
    if count_rows(connection, "read_parquet(?)", str(path)) != rows:
        raise RuntimeError(f"{table}: its file does not hold the table's {rows:,} rows")
    size = path.stat().st_size
    logger.info("  %s: %s, %.1f MB", table, counted(rows, "row"), size / 1e6)
    return TableEntry(
        table=table,
        schema_name=table.split(".", 1)[0],
        rows=rows,
        bytes=size,
        range_read=size > RANGE_READ_BYTES,
        files=[path.name],
        columns=[
            ColumnEntry(name=name, type=file_type, role=column_role(file_type))
            for name, file_type in types.items()
        ],
    )


def listed(
    connection: duckdb.DuckDBPyConnection, kind: Literal["table", "view"], schemas: list[str]
) -> list[str]:
    """Every table or view of the chosen schemas, in the order settings.toml lists the schemas."""
    found = connection.execute(
        f"SELECT schema_name, {kind}_name FROM duckdb_{kind}s() WHERE list_contains(?, schema_name)",
        [schemas],
    ).fetchall()
    ordered = sorted(found, key=lambda row: (schemas.index(row[0]), row[1]))
    return [f"{schema}.{name}" for schema, name in ordered]


def reason_left_out(table: str, leave_out: dict[str, str]) -> str | None:
    """Why ``table`` is not on the page, or ``None`` when it is."""
    if table in leave_out:
        return leave_out[table]
    if not READABLE_NAME.fullmatch(table.split(".", 1)[1]):
        return "Its name has a space or a symbol that the page cannot read."
    return None


def latest_date(connection: duckdb.DuckDBPyConnection, wanted: LatestDate) -> Latest | None:
    """The date to show under the title, or ``None`` when settings.toml names none."""
    if not (wanted.table or wanted.column):
        return None
    condition = f" WHERE {wanted.only_where}" if wanted.only_where else ""
    try:
        found = connection.execute(
            f"SELECT max({quoted(wanted.column)}) FROM {quoted_table(wanted.table)}{condition}"
        ).fetchone()
    except duckdb.Error as error:
        raise SystemExit(f"Please correct [latest_date] in settings.toml: {error}") from error
    value = found[0] if found else None
    if value is None:
        return None
    is_date = isinstance(value, datetime.date)
    return Latest(label=wanted.label, date=value.strftime("%m/%d/%Y") if is_date else str(value))


def open_warehouse(path: Path) -> duckdb.DuckDBPyConnection:
    """Open the database for reading only.

    Raises:
        SystemExit: If it does not exist, or another program is writing to it.
    """
    if not path.is_file():
        raise SystemExit(f"There is no database at {path}. Check warehouse in settings.toml.")
    try:
        return duckdb.connect(str(path), read_only=True)
    except duckdb.IOException as error:
        raise SystemExit(
            f"The database {path} cannot be opened. If another program is using it, wait until "
            f"that has finished and try again. The exact reason:\n{error}"
        ) from error


def export_snapshot(settings: DashboardSettings) -> Snapshot:
    """Copy every chosen table into files and describe them.

    Raises:
        SystemExit: If there is no table to show.
    """
    tables: list[TableEntry] = []
    left_out: list[LeftOut] = []
    target = DASHBOARD_FOLDER / PARQUET_FOLDER
    with (
        open_warehouse(PROJECT_FOLDER / Path(settings.warehouse).expanduser()) as connection,
        staged_folder(target) as folder,
    ):
        connection.execute("SET enable_progress_bar = false")
        latest = latest_date(connection, settings.latest_date)
        for table in listed(connection, "table", settings.schemas):
            reason = reason_left_out(table, settings.leave_out)
            if reason is None:
                tables.append(export_table(connection, table, folder))
            else:
                rows = count_rows(connection, quoted_table(table))
                left_out.append(LeftOut(table=table, rows=rows, reason=reason))
        left_out += [
            LeftOut(table=view, rows=None, reason=settings.leave_out.get(view, VIEW_REASON))
            for view in listed(connection, "view", settings.schemas)
        ]
        if not tables:
            raise SystemExit(
                f"The database has no table to show in {', '.join(settings.schemas)}. "
                "Check schemas in settings.toml."
            )
    return Snapshot(
        built=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        folder=PARQUET_FOLDER,
        data_file=SNAPSHOT_FILE.name,
        latest=latest,
        tables=tables,
        left_out=left_out,
        made_with=settings.for_export(),
    )
