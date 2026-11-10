"""``bronze.savant_sprint_speed`` and ``bronze.savant_pop_time``: Baseball Savant's season leaderboards.

Two CSV downloads per season from Baseball Savant (the sprint-speed and the catcher pop-time
leaderboards), cached as raw files under ``data/raw/savant_leaderboards/`` so a rebuild never asks
the site again (``--refresh`` downloads again). Ten seasons, twenty small files: 2015-2019 and
2021-2025. Each game season uses the *previous* completed season's leaderboard (2016 uses 2015;
2021 uses 2019, because the 2020 season lives only in the ``isolated`` schema; 2026 uses 2025),
which is what keeps the values knowable before the game.

``sprint_speed`` is feet per second in a player's fastest one-second window (players with at
least 10 sprint opportunities). The pop-time leaderboard lists catchers with at least 5 steal
attempts of second base: ``pop_2b_sba`` is the seconds from the ball reaching the glove to the ball
reaching second base, ``exchange_2b_3b_sba`` the glove-to-release time and ``maxeff_arm_2b_3b_sba``
the arm strength in mph.

CLI
---
    python -m src.statcast.savant_leaderboards             # build the tables from the cached files
    python -m src.statcast.savant_leaderboards --refresh   # download the seasons again first
    python -m src.statcast.savant_leaderboards --report    # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final, Protocol

import duckdb
import pandas as pd
import requests
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.http_client import RetryPolicy, with_retries
from src.core.sql_helpers import SqlText
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)

logger = get_logger(__name__)

SPRINT_TABLE: Final[str] = "bronze.savant_sprint_speed"
POP_TABLE: Final[str] = "bronze.savant_pop_time"
BUILDER_COMMAND: Final[str] = "python -m src.statcast.savant_leaderboards"
SOURCES: Final[tuple[str, ...]] = (
    "src/statcast/savant_leaderboards.py",
    "src/core/sql_helpers.py",
)
SEASONS: Final[tuple[int, ...]] = (2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025)
"""Leaderboard seasons. 2020 is deliberately absent (README §1, isolated seasons)."""
SPRINT_URL: Final[str] = (
    "https://baseballsavant.mlb.com/leaderboard/sprint_speed"
    "?year={year}&position=&team=&min=10&csv=true"
)
POP_URL: Final[str] = (
    "https://baseballsavant.mlb.com/leaderboard/poptime?year={year}&team=&min2b=5&min3b=0&csv=true"
)
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=3, first_wait_seconds=2.0, growth="exponential"
)
REQUEST_TIMEOUT_SECONDS: Final[int] = 120


class ContentResponse(Protocol):
    """What the code reads from a download: its bytes and its status check."""

    @property
    def content(self) -> bytes:
        """The body."""
        ...

    def raise_for_status(self) -> None:
        """Raise when the status is an HTTP error."""
        ...


Getter = Callable[..., ContentResponse]

SPRINT_COLUMNS: Final[tuple[str, ...]] = (
    "season", "player_id", "team_id", "position", "age", "competitive_runs", "bolts", "hp_to_1b",
    "sprint_speed",
)  # fmt: skip
POP_COLUMNS: Final[tuple[str, ...]] = (
    "season", "catcher_id", "team_id", "age", "maxeff_arm_2b_3b_sba", "exchange_2b_3b_sba",
    "pop_2b_sba_count", "pop_2b_sba", "pop_2b_cs", "pop_2b_sb", "pop_3b_sba_count", "pop_3b_sba",
    "pop_3b_cs", "pop_3b_sb",
)  # fmt: skip


def cache_dir() -> Path:
    """Where the raw CSV files live."""
    return get_settings().paths.data_dir / "raw" / "savant_leaderboards"


def parse_sprint(text: str, season: int) -> pd.DataFrame:
    """The sprint-speed leaderboard as :data:`SPRINT_COLUMNS` rows (one per player)."""
    raw = pd.read_csv(io.StringIO(text.lstrip("﻿")))
    raw.insert(0, "season", season)
    return raw[list(SPRINT_COLUMNS)]


def parse_pop(text: str, season: int) -> pd.DataFrame:
    """The pop-time leaderboard as :data:`POP_COLUMNS` rows (one per catcher)."""
    raw = pd.read_csv(io.StringIO(text.lstrip("﻿"))).rename(columns={"entity_id": "catcher_id"})
    raw.insert(0, "season", season)
    return raw[list(POP_COLUMNS)]


def fetch_text(url: str, get: Getter = requests.get) -> str:
    """One leaderboard's CSV text.

    Raises:
        ValueError: If the response is empty, which means it came back incomplete.
    """

    def request(_attempt: int) -> str:
        response = get(url, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.content.decode("utf-8-sig")

    text = with_retries(request, RETRY_POLICY, (requests.RequestException,))
    if text.count("\n") < 2:
        raise ValueError(f"{url} returned no rows; nothing was cached")
    return text


def download(directory: Path, get: Getter = requests.get, refresh: bool = False) -> None:
    """Cache every leaderboard of :data:`SEASONS` (one already cached is not asked for again)."""
    directory.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        for name, template in (("sprint_speed", SPRINT_URL), ("pop_time", POP_URL)):
            path = directory / f"{name}_{season}.csv"
            if path.exists() and not refresh:
                continue
            logger.info("fetching the %d %s leaderboard", season, name)
            path.write_text(fetch_text(template.format(year=season), get))


def read_cache(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(sprint, pop)`` frames of every cached season.

    Raises:
        FileNotFoundError: If a file of :data:`SEASONS` is not cached.
    """
    sprint: list[pd.DataFrame] = []
    pop: list[pd.DataFrame] = []
    for season in SEASONS:
        for name, parts, parse in (
            ("sprint_speed", sprint, parse_sprint),
            ("pop_time", pop, parse_pop),
        ):
            path = directory / f"{name}_{season}.csv"
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing: run {BUILDER_COMMAND} --refresh")
            parts.append(parse(path.read_text(), season))
    return pd.concat(sprint, ignore_index=True), pd.concat(pop, ignore_index=True)


def select_sql(frame: str, columns: tuple[str, ...], integers: tuple[str, ...]) -> SqlText:
    """A typed ``SELECT`` over a registered frame: ``integers`` as INTEGER, ``position`` text."""
    parts = []
    for column in columns:
        if column in integers:
            parts.append(f"CAST({column} AS INTEGER) AS {column}")
        elif column == "position":
            parts.append(column)
        else:
            parts.append(f"CAST({column} AS DOUBLE) AS {column}")
    return f"SELECT {', '.join(parts)} FROM {frame} ORDER BY season, 2"


def materialize(
    connection: duckdb.DuckDBPyConnection, sprint: pd.DataFrame, pop: pd.DataFrame
) -> None:
    """Write both tables and record their builds."""
    for table, frame, columns, integers in (
        (SPRINT_TABLE, sprint, SPRINT_COLUMNS,
         ("season", "player_id", "team_id", "age", "competitive_runs", "bolts")),
        (POP_TABLE, pop, POP_COLUMNS,
         ("season", "catcher_id", "team_id", "age", "pop_2b_sba_count", "pop_3b_sba_count")),
    ):  # fmt: skip
        name = "_savant_frame"
        connection.register(name, frame)
        try:
            build = TableBuild(
                table=table, layer="bronze", sources=SOURCES, builder=BUILDER_COMMAND
            )
            materialize_table(connection, build, select_sql(name, columns, integers))
        finally:
            connection.unregister(name)


class LeaderboardReport(BaseModel):
    """Coverage and sanity checks on the two tables."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    seasons: int
    min_sprint_rows: int
    min_pop_rows: int
    duplicate_players: int
    mean_sprint_speed: float
    mean_pop_2b: float
    pop_with_time_share: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> LeaderboardReport:
    """The gates' inputs, read from the built tables."""
    sprint = connection.execute(
        f"""SELECT count(DISTINCT season), min(n), avg(speed)
            FROM (SELECT season, count(*) AS n, avg(sprint_speed) AS speed
                  FROM {SPRINT_TABLE} GROUP BY season)"""
    ).fetchone()
    pop = connection.execute(
        f"""SELECT min(n), avg(t), avg(c)
            FROM (SELECT season, count(*) AS n, avg(pop_2b_sba) AS t,
                         avg((pop_2b_sba IS NOT NULL)::INT) AS c
                  FROM {POP_TABLE} GROUP BY season)"""
    ).fetchone()
    duplicates = connection.execute(
        f"""SELECT (SELECT count(*) - count(DISTINCT (season, player_id)) FROM {SPRINT_TABLE})
                 + (SELECT count(*) - count(DISTINCT (season, catcher_id)) FROM {POP_TABLE})"""
    ).fetchone()
    assert sprint is not None and pop is not None and duplicates is not None
    return LeaderboardReport(
        seasons=int(sprint[0]), min_sprint_rows=int(sprint[1]), min_pop_rows=int(pop[0]),
        duplicate_players=int(duplicates[0]), mean_sprint_speed=float(sprint[2]),
        mean_pop_2b=float(pop[1]), pop_with_time_share=float(pop[2]),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: LeaderboardReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("seasons", report.seasons, len(SEASONS), len(SEASONS)),
        range_rule("min_sprint_rows", report.min_sprint_rows, 300, 1000),
        range_rule("min_pop_rows", report.min_pop_rows, 30, 200),
        range_rule("duplicate_players", report.duplicate_players, 0, 0),
        range_rule("mean_sprint_speed", report.mean_sprint_speed, 26.0, 28.5),
        range_rule("mean_pop_2b", report.mean_pop_2b, 1.85, 2.05),
        range_rule("pop_with_time_share", report.pop_with_time_share, 0.9, 1.0),
    ]
    enforce_quality_rules(connection, SPRINT_TABLE, rules, persist=persist)


def build(refresh: bool = False) -> None:
    """Cache the seasons (if asked or missing), write both tables and enforce the gates."""
    directory = cache_dir()
    download(directory, refresh=refresh)
    with connect() as connection:
        logger.info("Savant leaderboards")
        materialize(connection, *read_cache(directory))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the tables (``--refresh``: download again; ``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Savant sprint-speed and pop-time leaderboards")
    parser.add_argument("--refresh", action="store_true", help="download the seasons again")
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    arguments = parser.parse_args(argv)
    if not arguments.report:
        build(refresh=arguments.refresh)
        return 0
    with connect(read_only=True) as connection:
        report = quality_report(connection)
        print(report.model_dump())
        enforce(connection, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
