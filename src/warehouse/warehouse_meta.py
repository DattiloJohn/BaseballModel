"""Warehouse ``meta`` schema: build provenance, freshness and data-quality results.

In plain words: remembers when each table was built and from which code, so out-of-date tables can
be spotted.

Every table a builder writes is recorded in ``meta.build_state`` together with

* the source files that produced it and a fingerprint of their contents,
* the upstream tables it was built from, and
* the command that rebuilds it.

It also records ``build_seconds``: how long this process worked since it started or since
it last recorded a build, whichever is later, which for a builder run as a command is the
time that table took (loading, model fitting and the SQL). ``--timings`` lists the slowest.

That makes freshness a per-table question with a precise answer. A table is
**stale** when its own code has changed since it was built, or when one of its
upstream tables was rebuilt later (or is itself stale). Rows written before
provenance was tracked are reported as **legacy** rather than guessed at. Bronze
tables are raw, as-received data: editing a loader does not invalidate data that has
already been ingested, so bronze freshness depends only on being present.

Data-quality checks run by the builders are persisted to ``meta.dq_results`` and a
failing gate raises :class:`DataQualityError` (explicit exceptions, not ``assert``,
which ``python -O`` would strip).

CLI
---
    python -m src.warehouse.warehouse_meta --timings      # how long each table took to build
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import datetime
from typing import Final, Literal, NamedTuple, TypeAlias

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator

from src.core.config import PROJECT_ROOT, get_logger
from src.core.sql_helpers import QualifiedTableName, SqlText, count_rows, fetch_count, table_exists

Layer: TypeAlias = Literal["bronze", "silver", "gold", "platinum"]
FreshnessStatus: TypeAlias = Literal["ok", "stale", "legacy", "untracked"]

LAYER_ORDER: Final[tuple[Layer, ...]] = ("bronze", "silver", "gold", "platinum")
WAREHOUSE_SCHEMAS: Final[tuple[str, ...]] = ("bronze", "silver", "gold", "platinum", "meta")
FINGERPRINT_LENGTH: Final[int] = 16

logger = get_logger(__name__)

_last_build_recorded: float = time.monotonic()
"""When this process started (imported this module) or last recorded a build."""


class DataQualityError(RuntimeError):
    """Raised when a data-quality gate fails after a table is built."""


class SeasonsLostError(RuntimeError):
    """A load would drop seasons the warehouse already holds."""


class TableBuild(BaseModel):
    """What a builder declares when it records a table it has just written."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: QualifiedTableName
    layer: Layer
    sources: tuple[str, ...]
    """Repository-relative source files, e.g. ``src/pitch_metrics/pitch_tunnel.py``."""
    depends_on: tuple[QualifiedTableName, ...] = ()
    builder: str
    """Command that rebuilds the table, e.g. ``python -m src.pitch_metrics.pitch_tunnel``."""

    @field_validator("table", "depends_on")
    @classmethod
    def _names_are_schema_qualified(cls, value: str | tuple[str, ...]) -> str | tuple[str, ...]:
        names = (value,) if isinstance(value, str) else value
        for name in names:
            if name.count(".") != 1:
                raise ValueError(f"table names must be schema-qualified, got {name!r}")
        return value


class BuildStateRow(BaseModel):
    """One row of ``meta.build_state`` as read back from the warehouse."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    table: QualifiedTableName
    layer: str
    rows: int
    code_fingerprint: str | None
    built_at: datetime
    code_sources: tuple[str, ...] | None
    depends_on: tuple[QualifiedTableName, ...] | None
    builder: str | None
    build_seconds: float | None = None
    """How long the build took (None for a table built before this was recorded, or adopted)."""


class TableFreshness(BaseModel):
    """Freshness verdict for one warehouse table."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: QualifiedTableName
    layer: str
    status: FreshnessStatus
    reason: str
    built_at: datetime | None
    builder: str | None


class QualityRule(BaseModel):
    """Outcome of one data-quality check."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    check_name: str
    passed: bool
    detail: str


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
def ensure_meta_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the ``meta`` tables if absent and add provenance columns to old warehouses."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS meta")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS meta.pipeline_run (
            run_id BIGINT, layer VARCHAR, table_name VARCHAR,
            rows_out BIGINT, max_game_date DATE,
            started_at TIMESTAMP, ended_at TIMESTAMP,
            status VARCHAR, error VARCHAR
        )""")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS meta.ingest_log (
            source VARCHAR, detail VARCHAR, rows BIGINT, loaded_at TIMESTAMP
        )""")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS meta.dq_results (
            run_id BIGINT, table_name VARCHAR, check_name VARCHAR,
            passed BOOLEAN, detail VARCHAR, checked_at TIMESTAMP
        )""")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS meta.build_state (
            table_name VARCHAR PRIMARY KEY, layer VARCHAR, rows BIGINT,
            code_fingerprint VARCHAR, built_at TIMESTAMP
        )""")
    # Provenance columns, added in place so existing warehouses keep their history.
    for column, column_type in (
        ("code_sources", "VARCHAR[]"),
        ("depends_on", "VARCHAR[]"),
        ("builder", "VARCHAR"),
        ("build_seconds", "DOUBLE"),
    ):
        connection.execute(
            f"ALTER TABLE meta.build_state ADD COLUMN IF NOT EXISTS {column} {column_type}"
        )


def meta_table_exists(connection: duckdb.DuckDBPyConnection, table: str) -> bool:
    """Return whether ``meta.<table>`` exists (read-only safe)."""
    return (
        fetch_count(
            connection,
            "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'meta' AND table_name = ?",
            [table],
        )
        > 0
    )


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def source_fingerprint(sources: Sequence[str]) -> str:
    """Short content hash over the given repository-relative source files.

    Raises:
        FileNotFoundError: If a source file does not exist.
    """
    return _fingerprint((path, (PROJECT_ROOT / path).read_bytes()) for path in sources)


def _fingerprint(files: Iterable[tuple[str, bytes]]) -> str:
    """Short hash over each file's path and bytes, in path order."""
    digest = hashlib.sha256()
    for relative_path, content in sorted(files):
        digest.update(relative_path.encode())
        digest.update(content)
    return digest.hexdigest()[:FINGERPRINT_LENGTH]


def _seconds_since_last_build() -> float:
    """Seconds this process has worked since it started or last recorded a build; resets it."""
    global _last_build_recorded  # one clock per process
    now = time.monotonic()
    elapsed, _last_build_recorded = now - _last_build_recorded, now
    return elapsed


def record_build(
    connection: duckdb.DuckDBPyConnection, build: TableBuild, *, timed: bool = True
) -> int:
    """Record that ``build.table`` was just (re)built and return its row count.

    Args:
        connection: A read-write warehouse connection.
        build: What was built, from which sources and upstream tables.
        timed: Record ``build_seconds`` (the time since this process started or last recorded
            a build). False for a table that was not built just now.
    """
    ensure_meta_tables(connection)
    row_count = count_rows(connection, build.table)
    build_seconds = _seconds_since_last_build()
    connection.execute("DELETE FROM meta.build_state WHERE table_name = ?", [build.table])
    connection.execute(
        "INSERT INTO meta.build_state "
        "(table_name, layer, rows, code_fingerprint, built_at, code_sources, depends_on, builder, "
        "build_seconds) VALUES (?, ?, ?, ?, now(), ?, ?, ?, ?)",
        [
            build.table,
            build.layer,
            row_count,
            source_fingerprint(build.sources),
            list(build.sources),
            list(build.depends_on),
            build.builder,
            build_seconds if timed else None,
        ],
    )
    return row_count


def require_stored_seasons(
    connection: duckdb.DuckDBPyConnection, table: str, seasons: Collection[int]
) -> None:
    """Refuse to replace ``bronze.<table>`` with ``seasons`` when it holds others too.

    Raises:
        SeasonsLostError: If a stored season is not among ``seasons``.
    """
    if not table_exists(connection, "bronze", table):
        return
    stored = connection.execute(f"SELECT DISTINCT season FROM bronze.{table}").fetchall()
    lost = sorted({int(season) for (season,) in stored} - set(seasons))
    if lost:
        raise SeasonsLostError(
            f"bronze.{table} also holds seasons {lost}, which this run would drop: run it for "
            "every season (files already on disk are not downloaded again)"
        )


def materialize_table(
    connection: duckdb.DuckDBPyConnection, build: TableBuild, select_sql: SqlText
) -> int:
    """Create or replace ``build.table`` from ``select_sql``, record the build, log the size.

    Returns:
        The number of rows written.
    """
    started_at = time.time()
    schema = build.table.split(".", 1)[0]
    connection.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    connection.execute(f"CREATE OR REPLACE TABLE {build.table} AS {select_sql}")
    row_count = record_build(connection, build)
    logger.info(
        "  %-32s %10s rows  (%.1fs)", build.table, f"{row_count:,}", time.time() - started_at
    )
    return row_count


def adopt_existing_table(connection: duckdb.DuckDBPyConnection, build: TableBuild) -> bool:
    """Record provenance for a table that was loaded earlier, without re-stamping it.

    Used for raw bronze tables whose landing files are gone: the data is current, and
    moving its build time forward would wrongly make every downstream table stale.

    Returns:
        ``True`` if a new record was written, ``False`` if one already existed.
    """
    ensure_meta_tables(connection)
    existing = fetch_count(
        connection, "SELECT count(*) FROM meta.build_state WHERE table_name = ?", [build.table]
    )
    if existing:
        connection.execute(
            "UPDATE meta.build_state SET code_sources = ?, depends_on = ?, builder = ?, "
            "code_fingerprint = ? WHERE table_name = ? AND code_sources IS NULL",
            [
                list(build.sources),
                list(build.depends_on),
                build.builder,
                source_fingerprint(build.sources),
                build.table,
            ],
        )
        return False
    record_build(connection, build, timed=False)
    return True


def record_layer_run(
    connection: duckdb.DuckDBPyConnection,
    run_id: int,
    layer: Layer,
    table: QualifiedTableName,
    started_at: float,
    date_column: str | None = "game_date",
) -> int:
    """Append a ``meta.pipeline_run`` history row for a table built by ``warehouse.py``.

    Returns:
        The table's row count.
    """
    ensure_meta_tables(connection)
    row_count = count_rows(connection, table)
    max_game_date = None
    if date_column is not None:
        row = connection.execute(f"SELECT max(CAST({date_column} AS DATE)) FROM {table}").fetchone()
        max_game_date = row[0] if row else None
    connection.execute(
        "INSERT INTO meta.pipeline_run VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            run_id,
            layer,
            table,
            row_count,
            max_game_date,
            datetime.fromtimestamp(started_at),
            datetime.now(),
            "success",
            None,
        ],
    )
    return row_count


def record_ingest(
    connection: duckdb.DuckDBPyConnection, source: str, detail: str, rows: int
) -> None:
    """Append a ``meta.ingest_log`` row describing an external load."""
    ensure_meta_tables(connection)
    connection.execute(
        "INSERT INTO meta.ingest_log VALUES (?, ?, ?, now())", [source, detail, rows]
    )


# ---------------------------------------------------------------------------
# Freshness
# ---------------------------------------------------------------------------
def read_build_state(
    connection: duckdb.DuckDBPyConnection,
) -> dict[QualifiedTableName, BuildStateRow]:
    """Return every ``meta.build_state`` row keyed by table name (empty if untracked)."""
    if not meta_table_exists(connection, "build_state"):
        return {}
    columns = {row[0] for row in connection.execute("DESCRIBE meta.build_state").fetchall()}
    has_provenance = {"code_sources", "depends_on", "builder"} <= columns
    provenance = "code_sources, depends_on, builder" if has_provenance else "NULL, NULL, NULL"
    seconds = "build_seconds" if "build_seconds" in columns else "NULL"
    rows = connection.execute(
        f"SELECT table_name, layer, rows, code_fingerprint, built_at, {provenance}, {seconds} "
        "FROM meta.build_state"
    ).fetchall()
    state: dict[QualifiedTableName, BuildStateRow] = {}
    for (
        table, layer, row_count, fingerprint, built_at, sources, depends_on, builder, build_seconds
    ) in rows:  # fmt: skip
        state[table] = BuildStateRow(
            table=table,
            layer=layer,
            rows=row_count,
            code_fingerprint=fingerprint,
            built_at=built_at,
            code_sources=tuple(sources) if sources is not None else None,
            depends_on=tuple(depends_on) if depends_on is not None else None,
            builder=builder,
            build_seconds=build_seconds,
        )
    return state


def build_timings(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Each table's last build, slowest first.

    Returns:
        ``table``, ``layer``, ``rows``, ``built_at``, ``build_seconds`` and ``builder``; tables
        built before the time was recorded (``build_seconds`` missing) come last.
    """
    rows = [
        {
            "table": row.table,
            "layer": row.layer,
            "rows": row.rows,
            "built_at": row.built_at,
            "build_seconds": row.build_seconds,
            "builder": row.builder,
        }
        for row in read_build_state(connection).values()
    ]
    columns = ["table", "layer", "rows", "built_at", "build_seconds", "builder"]
    timings = pd.DataFrame(rows, columns=columns)
    return timings.sort_values(
        ["build_seconds", "table"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)


class RestampedBuild(NamedTuple):
    """A build record :func:`restamp_moved_sources` rewrote."""

    table: QualifiedTableName
    was_current: bool
    """Its fingerprint matched its sources before the move, so it was re-stamped as current."""


def restamp_moved_sources(
    connection: duckdb.DuckDBPyConnection,
    previous_files: Mapping[str, bytes],
    moved: Callable[[str], str],
) -> list[RestampedBuild]:
    """Point every build record at its sources' new paths after a move that changed no behaviour.

    A record whose fingerprint matches its sources as they were (``previous_files``) was current
    before the move: its source paths, builder command and fingerprint are rewritten, so it is
    still current. Any other record gets the new paths and command but keeps its fingerprint, so
    it is still stale. A record naming a file absent from ``previous_files`` is left as it is.
    ``built_at`` never changes, so upstream order is kept. Run this only once the moved code is
    proven to behave exactly as before; a second run changes nothing.

    Args:
        connection: Writable warehouse connection.
        previous_files: Each source file's bytes before the move, by its path then.
        moved: Rewrites an old path or command to the new one, leaving anything else as it is.

    Returns:
        The records that changed.
    """
    restamped: list[RestampedBuild] = []
    for row in read_build_state(connection).values():
        sources = row.code_sources
        if sources is None or any(path not in previous_files for path in sources):
            continue
        was_current = row.code_fingerprint == _fingerprint(
            (path, previous_files[path]) for path in sources
        )
        new_sources = tuple(moved(path) for path in sources)
        fingerprint = source_fingerprint(new_sources) if was_current else row.code_fingerprint
        builder = moved(row.builder) if row.builder is not None else None
        if (new_sources, fingerprint, builder) == (sources, row.code_fingerprint, row.builder):
            continue
        connection.execute(
            "UPDATE meta.build_state SET code_sources = ?, code_fingerprint = ?, builder = ? "
            "WHERE table_name = ?",
            [list(new_sources), fingerprint, builder, row.table],
        )
        restamped.append(RestampedBuild(row.table, was_current))
    return restamped


def list_warehouse_tables(connection: duckdb.DuckDBPyConnection) -> list[QualifiedTableName]:
    """Return every base table in the data layers (views and ``meta`` excluded)."""
    rows = connection.execute(
        "SELECT table_schema || '.' || table_name FROM information_schema.tables "
        "WHERE table_schema IN ('bronze', 'silver', 'gold', 'platinum') "
        "AND table_type = 'BASE TABLE' ORDER BY 1"
    ).fetchall()
    return [row[0] for row in rows]


class _FreshnessEvaluator:
    """Resolves per-table freshness, following declared upstream dependencies."""

    def __init__(self, state: Mapping[QualifiedTableName, BuildStateRow]) -> None:
        self._state = state
        self._verdicts: dict[QualifiedTableName, TableFreshness] = {}

    def verdict(self, table: QualifiedTableName) -> TableFreshness:
        if table not in self._verdicts:
            self._verdicts[table] = self._evaluate(self._state[table])
        return self._verdicts[table]

    def _evaluate(self, row: BuildStateRow) -> TableFreshness:
        status, reason = self._own_status(row)
        if status == "ok":
            status, reason = self._upstream_status(row)
        return TableFreshness(
            table=row.table,
            layer=row.layer,
            status=status,
            reason=reason,
            built_at=row.built_at,
            builder=row.builder,
        )

    @staticmethod
    def _own_status(row: BuildStateRow) -> tuple[FreshnessStatus, str]:
        if row.layer == "bronze":
            return "ok", ""
        if row.code_sources is None:
            return "legacy", "built before provenance tracking; rebuild to track it"
        try:
            current = source_fingerprint(row.code_sources)
        except FileNotFoundError as error:
            return "stale", f"source file missing: {error.filename}"
        if current != row.code_fingerprint:
            return "stale", "source code changed since it was built"
        return "ok", ""

    def _upstream_status(self, row: BuildStateRow) -> tuple[FreshnessStatus, str]:
        for upstream in row.depends_on or ():
            upstream_row = self._state.get(upstream)
            if upstream_row is None:
                continue  # an untracked upstream has no build time to compare against
            if upstream_row.built_at > row.built_at:
                return "stale", f"upstream {upstream} was rebuilt after it"
            if self.verdict(upstream).status == "stale":
                return "stale", f"upstream {upstream} is stale"
        return "ok", ""


def freshness_report(connection: duckdb.DuckDBPyConnection) -> list[TableFreshness]:
    """Freshness of every recorded or present table, in layer order.

    Tables present in the warehouse but absent from ``meta.build_state`` are reported
    as ``untracked``.
    """
    state = read_build_state(connection)
    evaluator = _FreshnessEvaluator(state)
    verdicts = [evaluator.verdict(table) for table in state]
    for table in list_warehouse_tables(connection):
        if table not in state:
            verdicts.append(
                TableFreshness(
                    table=table,
                    layer=table.split(".")[0],
                    status="untracked",
                    reason="no build record",
                    built_at=None,
                    builder=None,
                )
            )
    return sorted(verdicts, key=_layer_sort_key)


def _layer_sort_key(verdict: TableFreshness) -> tuple[int, str]:
    layer_rank: dict[str, int] = {layer: rank for rank, layer in enumerate(LAYER_ORDER)}
    return layer_rank.get(verdict.layer, len(LAYER_ORDER)), verdict.table


def table_freshness(
    connection: duckdb.DuckDBPyConnection, table: QualifiedTableName
) -> FreshnessStatus | None:
    """``table``'s freshness verdict (as ``--check`` reports it), or ``None`` if unrecorded."""
    state = read_build_state(connection)
    if table not in state:
        return None
    return _FreshnessEvaluator(state).verdict(table).status


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
def zero_rules(report: BaseModel, check_names: Sequence[str]) -> list[QualityRule]:
    """Rules requiring each named numeric field of ``report`` to equal zero."""
    values = report.model_dump()
    return [
        QualityRule(check_name=name, passed=values[name] == 0, detail=f"{name} = {values[name]}")
        for name in check_names
    ]


def range_rule(check_name: str, value: float | None, minimum: float, maximum: float) -> QualityRule:
    """Rule requiring ``minimum <= value <= maximum``."""
    passed = value is not None and minimum <= value <= maximum
    return QualityRule(
        check_name=check_name,
        passed=passed,
        detail=f"{check_name} = {value} (expected {minimum}..{maximum})",
    )


def enforce_quality_rules(
    connection: duckdb.DuckDBPyConnection,
    table: QualifiedTableName,
    rules: Sequence[QualityRule],
    *,
    persist: bool = True,
) -> None:
    """Persist rule outcomes to ``meta.dq_results`` and fail loudly if any did not pass.

    Args:
        connection: Warehouse connection (read-write when ``persist`` is true).
        table: Table the rules describe.
        rules: Evaluated rules.
        persist: Write the outcomes to ``meta.dq_results``.

    Raises:
        DataQualityError: If any rule failed.
    """
    if persist:
        ensure_meta_tables(connection)
        run_id = int(time.time())
        for rule in rules:
            connection.execute(
                "INSERT INTO meta.dq_results VALUES (?, ?, ?, ?, ?, now())",
                [run_id, table, rule.check_name, rule.passed, rule.detail],
            )
    failures = [rule.detail for rule in rules if not rule.passed]
    if failures:
        raise DataQualityError(f"{table} failed data-quality checks: " + "; ".join(failures))


def main(argv: list[str] | None = None) -> int:
    """Print how long each table's last build took, slowest first (``--timings``)."""
    from src.warehouse.warehouse import connect  # warehouse.py imports this module

    parser = argparse.ArgumentParser(description="Warehouse build records")
    parser.add_argument("--timings", action="store_true", help="print each table's build time")
    args = parser.parse_args(argv)
    if not args.timings:
        parser.error("nothing to do: pass --timings")
    with connect(read_only=True) as connection:
        timings = build_timings(connection)
    timed = timings["build_seconds"].notna()
    print(timings.assign(build_seconds=timings["build_seconds"].round(1)).to_string(index=False))
    print(
        f"\n{int(timed.sum())} of {len(timings)} tables have a recorded build time, "
        f"{timings.loc[timed, 'build_seconds'].sum() / 60:.1f} minutes in all; "
        "the others were built before it was recorded"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
