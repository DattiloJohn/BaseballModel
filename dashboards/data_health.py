"""The data health facts the Baseball Analysis page shows on its "Data health" tab.

In plain words: shows whether each table is up to date.

For every table in the snapshot's manifest: the warehouse's row count, the latest date (or
season) it holds, and the freshness verdict of ``python -m src.warehouse.warehouse --check``;
plus the quality checks still in use whose latest outcome is a failure (``meta.dq_results``). A
table whose build failed a gate is still recorded as fresh, so the two are reported separately.

The facts are read from the warehouse at every page build, ``--reuse`` included, and never
touch the manifest's tables or Parquet files.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import duckdb
from pydantic import BaseModel, ConfigDict

from dashboards.page_builder import refresh_time, refreshed_label
from src.core.config import get_settings
from src.odds.odds_join import BUILDER_COMMAND as SBR_ODDS_BUILDER
from src.warehouse.warehouse import WarehouseNotBuiltError, connect
from src.warehouse.warehouse_meta import TableFreshness, freshness_report

# columns that never say how recent a table is: load times and facts about a person
NOT_RECENCY_COLUMN: Final = re.compile(
    r"built|ingest|loaded|fetched|retrieved|updated|created|pulled|_at$|birth|debut"
)
# dates that are a last resort: where a span starts, or a time still to come
WEAK_DATE_COLUMN: Final = re.compile(r"^(first|start)_|schedul|commence|cutoff")
PREFERRED_DATE_COLUMNS: Final[tuple[str, ...]] = ("game_date", "official_date", "date", "last_date")


class FailedCheck(BaseModel):
    """A quality check whose latest outcome is a failure."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    check: str
    detail: str
    checked_at: str


class TableHealth(BaseModel):
    """One snapshot table as the warehouse has it now."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    warehouse_rows: int | None
    latest: str | None
    latest_from: str | None
    status: str
    reason: str
    rebuild: str | None


class Health(BaseModel):
    """What the "Data health" tab shows; ``error`` is set when the warehouse could not be read."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    checked_at: str
    error: str | None = None
    checks_run: int = 0
    failed_checks: tuple[FailedCheck, ...] = ()
    tables: tuple[TableHealth, ...] = ()


def quoted_table(table: str) -> str:
    """``schema.name`` with each part quoted for SQL."""
    return ".".join('"' + part.replace('"', '""') + '"' for part in table.split("."))


def date_columns(entry: Mapping[str, Any]) -> list[str]:
    """The manifest entry's columns that date its rows, the most telling first."""
    dated = [
        str(column["name"])
        for column in entry["columns"]
        if column["role"] == "date" and not NOT_RECENCY_COLUMN.search(str(column["name"]))
    ]
    preferred = [name for name in PREFERRED_DATE_COLUMNS if name in dated]
    others = [name for name in dated if name not in preferred]
    return preferred + sorted(others, key=lambda name: bool(WEAK_DATE_COLUMN.search(name)))


def latest_queries(
    entry: Mapping[str, Any], postseason: bool = False
) -> list[list[tuple[str, str]]]:
    """Tiers of (label, SQL): the first tier with a value decides, by its newest one.

    The table's game date; else its other date columns together with the game dates its
    ``game_pk`` (or ``gamePk``) or Retrosheet game id points to; else a schedule or commence
    time, which runs on after loading stops; else its latest season. ``silver.games`` is regular
    season only, so with ``postseason`` a key is also dated by ``bronze.mlb_first_pitch``.
    """
    name = str(entry["table"])
    table = quoted_table(name)
    names = [str(column["name"]) for column in entry["columns"]]
    queries = [
        (column, f'SELECT CAST(max("{column}") AS DATE) FROM {table}')
        for column in date_columns(entry)
    ]
    own = [query for query in queries if query[0] in PREFERRED_DATE_COLUMNS]
    other = [query for query in queries if query[0] not in PREFERRED_DATE_COLUMNS]
    events = [query for query in other if not WEAK_DATE_COLUMN.search(query[0])]
    later = [query for query in other if WEAK_DATE_COLUMN.search(query[0])]
    key = next((column for column in names if column.replace("_", "").lower() == "gamepk"), None)
    if key is not None:
        games = "silver.games"
        if name.startswith("isolated."):  # a union view spans every season, 2020 included
            games = "isolated.games_all" if "union_of" in entry else "isolated.games"
        sql = (
            f"SELECT CAST(max(g.game_date) AS DATE) FROM {table} AS t "
            f'JOIN {games} AS g ON g.game_pk = t."{key}"'
        )
        events.append((f"game_date of {key}", sql))
        if postseason and not name.startswith("isolated."):
            sql = (
                f"SELECT CAST(max(f.local_date) AS DATE) FROM {table} AS t "
                f'JOIN bronze.mlb_first_pitch AS f ON f.game_pk = t."{key}"'
            )
            events.append((f"postseason date of {key}", sql))
    if "retrosheet_game_id" in names and not events:  # the id is the home club, date and number
        sql = "SELECT CAST(strptime(max(substr(retrosheet_game_id, 4, 8)), '%Y%m%d') AS DATE) "
        events.append(("date in retrosheet_game_id", f"{sql}FROM {table}"))
    season = [("season", f"SELECT max(season) FROM {table}")] if "season" in names else []
    return [own[:1], events, later, season]


def latest_value(
    connection: duckdb.DuckDBPyConnection, entry: Mapping[str, Any], postseason: bool = False
) -> tuple[str | None, str | None]:
    """The newest date (or season) ``entry``'s table holds, and what it was read from."""
    for tier in latest_queries(entry, postseason):
        found = []
        for label, sql in tier:
            row = connection.execute(sql).fetchone()
            if row is not None and row[0] is not None:
                found.append((str(row[0]), label))
        if found:
            return max(found, key=lambda value_and_label: value_and_label[0])
    return None, None


CURRENT_CHECKS_SQL = """
    SELECT * FROM (
        SELECT * FROM meta.dq_results QUALIFY row_number() OVER
            (PARTITION BY table_name, check_name ORDER BY checked_at DESC, run_id DESC) = 1
    ) AS latest
    WHERE NOT EXISTS (
        SELECT 1 FROM meta.dq_results AS run_mate
        JOIN meta.dq_results AS later USING (table_name, check_name)
        WHERE run_mate.table_name = latest.table_name AND run_mate.run_id = latest.run_id
          AND later.run_id <> latest.run_id AND later.checked_at > latest.checked_at
    )
"""
"""The latest outcome of each check still in use. A check is retired when a later run of its
table repeats a check it was recorded with, but not that one (it was renamed or dropped)."""


def failed_checks(connection: duckdb.DuckDBPyConnection) -> tuple[int, tuple[FailedCheck, ...]]:
    """The number of checks still in use, and those whose latest outcome failed."""
    count = connection.execute(f"SELECT count(*) FROM ({CURRENT_CHECKS_SQL})").fetchone()
    assert count is not None
    rows = connection.execute(
        "SELECT table_name, check_name, coalesce(detail, ''), strftime(checked_at, '%Y-%m-%d') "
        f"FROM ({CURRENT_CHECKS_SQL}) WHERE NOT passed ORDER BY checked_at DESC, table_name, check_name"
    ).fetchall()
    return int(count[0]), tuple(
        FailedCheck(table=row[0], check=row[1], detail=row[2], checked_at=row[3]) for row in rows
    )


def sbr_odds_feeds() -> tuple[Path, Path]:
    """The two raw files the SBR odds tables are built from."""
    paths = get_settings().paths
    return paths.odds_feed_path, paths.odds_market_feed_path


def is_frozen(
    connection: duckdb.DuckDBPyConnection, verdict: TableFreshness, present: set[str]
) -> bool:
    """Whether a stale table can never be rebuilt and still holds exactly what was archived.

    The six SBR odds tables are built from feed files that are no longer on disk. One that has
    drifted from its ``archive`` copy stays stale.
    """
    archived = "archive." + verdict.table.replace(".", "_")
    if (
        verdict.builder != SBR_ODDS_BUILDER
        or archived not in present
        or all(feed.is_file() for feed in sbr_odds_feeds())
    ):
        return False
    table, archive = quoted_table(verdict.table), quoted_table(archived)
    try:
        differing = connection.execute(
            f"SELECT count(*) FROM ((FROM {table} EXCEPT ALL FROM {archive}) "
            f"UNION ALL (FROM {archive} EXCEPT ALL FROM {table}))"
        ).fetchone()
    except duckdb.Error:  # the columns no longer line up
        return False
    return differing == (0,)


def warehouse_health(
    connection: duckdb.DuckDBPyConnection, entries: Sequence[Mapping[str, Any]]
) -> Health:
    """The health of every table in ``entries`` (the manifest's ``tables``)."""
    verdicts = {verdict.table: verdict for verdict in freshness_report(connection)}
    present = {
        f"{schema}.{name}"
        for schema, name in connection.execute(
            "SELECT table_schema, table_name FROM information_schema.tables"
        ).fetchall()
    }
    tables = []
    for entry in entries:
        table = str(entry["table"])
        verdict = verdicts.get(table)
        rows, latest, latest_from, unreadable = None, None, None, ""
        if table in present:
            counted = connection.execute(f"SELECT count(*) FROM {quoted_table(table)}").fetchone()
            assert counted is not None
            rows = int(counted[0])
            try:
                postseason = "bronze.mlb_first_pitch" in present
                latest, latest_from = latest_value(connection, entry, postseason)
                unreadable = "" if latest else "no date column"
            except duckdb.Error as error:  # a snapshot column the warehouse no longer has
                unreadable = f"latest date unreadable: {str(error).splitlines()[0]}"
        missing = ("missing", "not in the warehouse now")
        untracked = ("untracked", "a view" if "union_of" in entry else "no build record")
        status, reason = (
            missing
            if table not in present
            else (verdict.status, verdict.reason)
            if verdict
            else untracked
        )
        if status == "stale" and verdict and is_frozen(connection, verdict, present):
            status = "frozen"
            reason = "cannot be rebuilt: its raw odds feed is not on disk. Matches its archive copy"
        tables.append(
            TableHealth(
                table=table,
                warehouse_rows=rows,
                latest=latest,
                latest_from=latest_from,
                status=status,
                reason="; ".join(part for part in (reason, unreadable) if part),
                rebuild=verdict.builder if verdict and status == "stale" else None,
            )
        )
    checks_run, failed = failed_checks(connection)
    return Health(
        checked_at=refreshed_label(refresh_time()),
        checks_run=checks_run,
        failed_checks=failed,
        tables=tuple(tables),
    )


def read_health(entries: Sequence[Mapping[str, Any]], warehouse: Path | None = None) -> Health:
    """:func:`warehouse_health` on a read-only connection.

    A warehouse that cannot be read (another process holds it, or it is absent) does not stop a
    page build: the page then says why it has no health facts.
    """
    try:
        with (
            duckdb.connect(str(warehouse), read_only=True) if warehouse else connect(read_only=True)
        ) as connection:
            return warehouse_health(connection, entries)
    except (duckdb.Error, WarehouseNotBuiltError) as error:
        return Health(checked_at=refreshed_label(refresh_time()), error=str(error).splitlines()[0])
