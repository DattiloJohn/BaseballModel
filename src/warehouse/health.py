"""One repeatable health check of the warehouse: keys, references, freshness, gates, space, speed.

In plain words: a full check-up of the database that gives the same verdict whoever runs it.

It only reads. Every section is one line when healthy; a problem is listed and makes the command
exit 1. Notes (stale tables, free space inside the file) are listed but do not fail it, because
neither means a stored value is wrong.

CLI
---
    python -m src.warehouse.health            # everything
    python -m src.warehouse.health --no-speed # skip the timed queries
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText, table_exists
from src.warehouse.contracts import validate_warehouse
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import freshness_report

FREE_SPACE_NOTE: Final[float] = 0.25
"""Share of unused blocks above which the file is worth compacting."""
TIMED_RUNS: Final[int] = 3
"""Each timed query runs this often and the fastest counts, so a cold cache is not a failure."""


class TimedQuery(BaseModel):
    """A representative read and the longest it may take."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    sql: SqlText
    limit_ms: int


# Measured on 2027-01-01 at 1 to 310 ms; each limit is at least four times that, so only a real
# change (a lost sort order, a bloated table) fails, not a busy computer.
TIMED_QUERIES: Final[tuple[TimedQuery, ...]] = (
    TimedQuery(
        name="one game's pitches",
        sql="FROM silver.pitches WHERE game_pk = (SELECT max(game_pk) FROM silver.pitches)",
        limit_ms=500,
    ),
    TimedQuery(
        name="one batter's career",
        sql="FROM gold.batter_game_stats WHERE mlbam_id = "
        "(SELECT min(mlbam_id) FROM gold.batter_game_stats)",
        limit_ms=500,
    ),
    TimedQuery(
        name="every pitcher-season",
        sql="SELECT pitcher, year(game_date) AS season, avg(release_speed) AS speed "
        "FROM silver.pitches GROUP BY ALL",
        limit_ms=1000,
    ),
    TimedQuery(
        name="pitches joined to games",
        sql="SELECT g.season, count(*) AS pitches FROM silver.pitches p "
        "JOIN silver.games g USING (game_pk) GROUP BY ALL",
        limit_ms=500,
    ),
    TimedQuery(name="training set", sql="FROM platinum.training_set", limit_ms=3000),
)


class Section(BaseModel):
    """One part of the report."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    summary: str
    problems: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def lines(self) -> list[str]:
        """The section as printed: its verdict, then each problem and note."""
        verdict = "FAIL" if self.problems else "ok"
        return [
            f"[{verdict:4}] {self.name}: {self.summary}",
            *(f"         {problem}" for problem in self.problems),
            *(f"         note: {note}" for note in self.notes),
        ]


def contracts_section(connection: duckdb.DuckDBPyConnection) -> Section:
    """Keys, references and documentation, as ``--validate`` checks them."""
    issues = validate_warehouse(connection)
    return Section(
        name="contracts",
        summary=f"{len(issues)} broken",
        problems=tuple(f"[{i.check}] {i.table}: {i.detail}" for i in issues),
    )


def freshness_section(connection: duckdb.DuckDBPyConnection) -> Section:
    """Tables older than their code or their inputs."""
    report = freshness_report(connection)
    stale = [verdict for verdict in report if verdict.status != "ok"]
    return Section(
        name="freshness",
        summary=f"{len(report) - len(stale)} of {len(report)} tables current",
        notes=tuple(f"{v.status} {v.table}: {v.reason}; rebuild: {v.builder}" for v in stale),
    )


def gates_section(connection: duckdb.DuckDBPyConnection) -> Section:
    """Quality checks whose latest result failed.

    A check that last ran over a day before its table's other checks no longer exists in the code,
    so its old failure is only a note. A rebuild that ran no checks does not clear a failure.
    """
    if not table_exists(connection, "meta", "dq_results"):
        return Section(name="quality gates", summary="none recorded")
    rows = connection.execute("""
        SELECT r.table_name || ' ' || r.check_name || ': ' || coalesce(r.detail, ''),
               coalesce(r.checked_at < max(r.checked_at) OVER (PARTITION BY r.table_name)
                        - INTERVAL 1 DAY, FALSE) AS retired
        FROM meta.dq_results r
        QUALIFY r.passed IS NOT TRUE AND row_number() OVER (
            PARTITION BY r.table_name, r.check_name
            ORDER BY r.checked_at DESC NULLS LAST, coalesce(r.passed, FALSE)
        ) = 1
        ORDER BY 1
    """).fetchall()
    failed = tuple(text for text, retired in rows if not retired)
    return Section(
        name="quality gates",
        summary=f"{len(failed)} failing",
        problems=failed,
        notes=tuple(f"no longer run: {text}" for text, retired in rows if retired),
    )


def storage_section(connection: duckdb.DuckDBPyConnection) -> Section:
    """The file's size and how much of it is unused."""
    total, free, block = connection.execute(
        "SELECT total_blocks, free_blocks, block_size FROM pragma_database_size() "
        "WHERE database_name = current_database()"
    ).fetchall()[0]
    share = free / total if total else 0.0
    return Section(
        name="storage",
        summary=f"{total * block / 1e9:.1f} GB, {share:.0%} unused",
        notes=("much of the file is unused; later builds fill it",)
        if share > FREE_SPACE_NOTE
        else (),
    )


def fastest_ms(connection: duckdb.DuckDBPyConnection, sql: SqlText) -> float:
    """The fastest of :data:`TIMED_RUNS` runs, in milliseconds, with the rows read into pandas."""
    times = []
    for _ in range(TIMED_RUNS):
        started = time.perf_counter()
        connection.execute(sql).df()
        times.append((time.perf_counter() - started) * 1000)
    return min(times)


def speed_section(connection: duckdb.DuckDBPyConnection) -> Section:
    """Each representative query against its limit."""
    timed = [(query, fastest_ms(connection, query.sql)) for query in TIMED_QUERIES]
    return Section(
        name="speed",
        summary=", ".join(f"{query.name} {took:.0f} ms" for query, took in timed),
        problems=tuple(
            f"{query.name}: {took:.0f} ms, over its {query.limit_ms} ms limit"
            for query, took in timed
            if took > query.limit_ms
        ),
    )


SECTIONS: Final[tuple[Callable[[duckdb.DuckDBPyConnection], Section], ...]] = (
    contracts_section,
    freshness_section,
    gates_section,
    storage_section,
)


def main(argv: list[str] | None = None) -> int:
    """Print the report; return 1 if any section has a problem."""
    parser = argparse.ArgumentParser(description="Read-only health check of the warehouse")
    parser.add_argument("--no-speed", action="store_true", help="skip the timed queries")
    arguments = parser.parse_args(argv)
    checks = SECTIONS if arguments.no_speed else (*SECTIONS, speed_section)
    with connect(read_only=True) as connection:
        sections = [check(connection) for check in checks]
    for section in sections:
        print("\n".join(section.lines()))
    return 1 if any(section.problems for section in sections) else 0


if __name__ == "__main__":
    sys.exit(main())
