"""``bronze.savant_*``: Baseball Savant's season leaderboards.

One CSV download per board and season from Baseball Savant, cached as raw files under
``data/raw/savant_leaderboards/`` so a rebuild never asks the site again (``--refresh`` downloads
again), with a pause between requests.

**Model inputs** (:data:`SPRINT` and :data:`POP`): ten seasons, 2015-2019 and 2021-2025, plus the
2026 sprint speeds. Each game season uses the *previous* completed season's leaderboard (2016 uses
2015; 2021 uses 2019, because the 2020 season lives only in the ``isolated`` schema; 2026 uses
2025), which is what keeps the values knowable before the game. No game reads the 2026 board.

**Dashboard only** (the other boards, :data:`CARD_SEASONS`): Savant's percentile rankings for
hitters and pitchers and the run values (pitchers' also by pitch type), outs above average and arm
strength behind its player cards. They
describe the whole season they are filed under, so they are **never model inputs** for a game of
that season.

``sprint_speed`` is feet per second in a player's fastest one-second window (players with at
least 10 sprint opportunities). The pop-time leaderboard lists catchers with at least 5 steal
attempts of second base: ``pop_2b_sba`` is the seconds from the ball reaching the glove to the ball
reaching second base, ``exchange_2b_3b_sba`` the glove-to-release time and ``maxeff_arm_2b_3b_sba``
the arm strength in mph. The percentile board gives ranks from 0 to 100 and leaves a value empty
where Savant does not rank the player (the batting ranks need 2.1 plate appearances per team
game). The run-value boards are asked for with their lowest minimums, the outs-above-average board
from 10 attempts and the arm-strength board from 50 throws.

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
import time
from collections.abc import Callable, Mapping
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

BUILDER_COMMAND: Final[str] = "python -m src.statcast.savant_leaderboards"
SOURCES: Final[tuple[str, ...]] = (
    "src/statcast/savant_leaderboards.py",
    "src/core/sql_helpers.py",
)
SEASONS: Final[tuple[int, ...]] = (2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025)
"""Pop-time leaderboard seasons. 2020 is deliberately absent (README §1, isolated seasons)."""
CARD_SEASONS: Final[tuple[int, ...]] = (2026,)
"""Seasons of the dashboard-only boards."""
SPRINT_SEASONS: Final[tuple[int, ...]] = (*SEASONS, *CARD_SEASONS)
SITE: Final[str] = "https://baseballsavant.mlb.com/leaderboard/"
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=3, first_wait_seconds=2.0, growth="exponential"
)
REQUEST_TIMEOUT_SECONDS: Final[int] = 120
PAUSE_SECONDS: Final[float] = 2.0
"""Wait between two downloads."""
TEXT_COLUMNS: Final[frozenset[str]] = frozenset(
    {"position", "player_name", "pitch_type", "pitch_name"}
)


class Board(BaseModel):
    """One leaderboard: where it comes from, what is kept and what its gates expect."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    """The cached file is ``<name>_<season>.csv`` and the table ``bronze.savant_<name>``."""
    path: str
    """The leaderboard's address under :data:`SITE`, with ``{year}`` for the season."""
    seasons: tuple[int, ...]
    columns: tuple[str, ...]
    """The table's columns, after :attr:`renames`."""
    integers: tuple[str, ...]
    renames: dict[str, str] = {}
    """The file's column names that differ from the table's."""
    id_column: str = "player_id"
    extra_keys: tuple[str, ...] = ()
    """Further columns of the grain, beside the season and the player."""
    min_filled: float = 0.9
    """The least share of rows that must carry :attr:`value_column`."""
    min_rows: int
    max_rows: int
    value_column: str
    """The column whose mean over the whole table must lie in :attr:`value_range`."""
    value_range: tuple[float, float]

    @property
    def table(self) -> str:
        """The bronze table."""
        return f"bronze.savant_{self.name}"

    def url(self, season: int) -> str:
        """The CSV download for ``season``."""
        return SITE + self.path.format(year=season)


SPRINT: Final[Board] = Board(
    name="sprint_speed",
    path="sprint_speed?year={year}&position=&team=&min=10&csv=true",
    seasons=SPRINT_SEASONS,
    columns=(
        "season", "player_id", "team_id", "position", "age", "competitive_runs", "bolts",
        "hp_to_1b", "sprint_speed",
    ),
    integers=("season", "player_id", "team_id", "age", "competitive_runs", "bolts"),
    min_rows=300, max_rows=1000, value_column="sprint_speed", value_range=(26.0, 28.5),
)  # fmt: skip
POP: Final[Board] = Board(
    name="pop_time",
    path="poptime?year={year}&team=&min2b=5&min3b=0&csv=true",
    seasons=SEASONS,
    columns=(
        "season", "catcher_id", "team_id", "age", "maxeff_arm_2b_3b_sba", "exchange_2b_3b_sba",
        "pop_2b_sba_count", "pop_2b_sba", "pop_2b_cs", "pop_2b_sb", "pop_3b_sba_count",
        "pop_3b_sba", "pop_3b_cs", "pop_3b_sb",
    ),
    integers=("season", "catcher_id", "team_id", "age", "pop_2b_sba_count", "pop_3b_sba_count"),
    renames={"entity_id": "catcher_id"},
    id_column="catcher_id",
    min_rows=30, max_rows=200, value_column="pop_2b_sba", value_range=(1.85, 2.05),
)  # fmt: skip
PERCENTILE_RANKS: Final[tuple[str, ...]] = (
    "xwoba", "xba", "xslg", "xiso", "xobp", "brl", "brl_percent", "exit_velocity", "max_ev",
    "hard_hit_percent", "k_percent", "bb_percent", "whiff_percent", "chase_percent",
    "arm_strength", "sprint_speed", "oaa", "bat_speed", "squared_up_rate", "swing_length",
)  # fmt: skip
PERCENTILES: Final[Board] = Board(
    name="batter_percentiles",
    path="percentile-rankings?type=batter&year={year}&team=&csv=true",
    seasons=CARD_SEASONS,
    columns=("season", "player_id", "player_name", *PERCENTILE_RANKS),
    integers=("season", "player_id", *PERCENTILE_RANKS),
    renames={"year": "season"},
    min_rows=300, max_rows=1000, value_column="xwoba", value_range=(40.0, 60.0),
    min_filled=0.2,
)  # fmt: skip
BATTING_RUNS: Final[Board] = Board(
    name="batting_run_value",
    path=(
        "swing-take?year={year}&team=&leverage=Neutral&group=Batter&type=All&sub_type=null"
        "&min=10&csv=true"
    ),
    seasons=CARD_SEASONS,
    columns=(
        "season", "player_id", "team_id", "pa", "pitches", "runs_all", "runs_heart",
        "runs_shadow", "runs_chase", "runs_waste",
    ),
    integers=("season", "player_id", "team_id", "pa", "pitches"),
    renames={"year": "season"},
    min_rows=300, max_rows=1000, value_column="runs_all", value_range=(-3.0, 3.0),
)  # fmt: skip
BASERUNNING: Final[Board] = Board(
    name="baserunning_run_value",
    path=(
        "baserunning-run-value?game_type=Regular&season_start={year}&season_end={year}&split=no"
        "&n=1&team=&type=Run&with_team_only=1&csv=true"
    ),
    seasons=CARD_SEASONS,
    columns=(
        "season", "player_id", "runner_runs_tot", "runner_runs_xb", "runner_runs_sbx",
        "runner_moves",
    ),
    integers=("season", "player_id", "runner_moves"),
    renames={
        "start_year": "season", "runner_runs_XB": "runner_runs_xb",
        "runner_runs_SBX": "runner_runs_sbx", "N_runner_moved": "runner_moves",
    },
    min_rows=300, max_rows=1000, value_column="runner_runs_tot", value_range=(-1.0, 1.0),
)  # fmt: skip
POSITION_OUTS: Final[tuple[str, ...]] = tuple(f"outs_{position}" for position in range(2, 10))
"""Outs in the field by position number: 2 catcher ... 9 right field."""
FIELDING_RUNS: Final[Board] = Board(
    name="fielding_run_value",
    path=(
        "fielding-run-value?gameType=Regular&seasonStart={year}&seasonEnd={year}&type=fielder"
        "&position=0&minInnings=0.1&minResults=1&csv=true"
    ),
    seasons=CARD_SEASONS,
    columns=(
        "season", "player_id", "total_runs", "inf_of_runs", "range_runs", "arm_runs", "dp_runs",
        "rec1b_runs", "catching_runs", "framing_runs", "throwing_runs", "blocking_runs",
        "abs_runs", "outs_total", *POSITION_OUTS,
    ),
    integers=("season", "player_id", "outs_total", *POSITION_OUTS),
    renames={"id": "player_id", "fielding_runs_prevented_on_rec1b": "rec1b_runs"},
    min_rows=300, max_rows=1000, value_column="total_runs", value_range=(-2.0, 2.0),
)  # fmt: skip
OUTS_ABOVE_AVERAGE: Final[Board] = Board(
    name="outs_above_average",
    path=(
        "outs_above_average?type=Fielder&startYear={year}&endYear={year}&split=no&team="
        "&range=year&min=10&pos=&roles=&viz=hide&csv=true"
    ),
    seasons=CARD_SEASONS,
    columns=("season", "player_id", "position", "fielding_runs_prevented", "outs_above_average"),
    integers=("season", "player_id", "fielding_runs_prevented", "outs_above_average"),
    renames={"year": "season", "primary_pos_formatted": "position"},
    min_rows=200, max_rows=1000, value_column="outs_above_average", value_range=(-2.0, 2.0),
)  # fmt: skip
ARM_STRENGTH: Final[Board] = Board(
    name="arm_strength",
    path="arm-strength?type=player&year={year}&minThrows=50&pos=&team=&csv=true",
    seasons=CARD_SEASONS,
    columns=(
        "season", "player_id", "total_throws", "max_arm_strength", "arm_inf", "arm_of",
        "arm_overall",
    ),
    integers=("season", "player_id", "total_throws"),
    min_rows=150, max_rows=1000, value_column="arm_overall", value_range=(75.0, 95.0),
)  # fmt: skip
PITCHER_RANKS: Final[tuple[str, ...]] = (
    "xwoba", "xba", "xslg", "xiso", "xobp", "brl", "brl_percent", "exit_velocity", "max_ev",
    "hard_hit_percent", "k_percent", "bb_percent", "whiff_percent", "chase_percent",
    "arm_strength", "xera", "fb_velocity", "fb_spin", "curve_spin",
)  # fmt: skip
PITCHER_PERCENTILES: Final[Board] = Board(
    name="pitcher_percentiles",
    path="percentile-rankings?type=pitcher&year={year}&team=&csv=true",
    seasons=CARD_SEASONS,
    columns=("season", "player_id", "player_name", *PITCHER_RANKS),
    integers=("season", "player_id", *PITCHER_RANKS),
    renames={"year": "season"},
    min_rows=400, max_rows=1200, value_column="xwoba", value_range=(40.0, 60.0),
    min_filled=0.2,
)  # fmt: skip
PITCHING_RUNS: Final[Board] = Board(
    name="pitching_run_value",
    path=(
        "swing-take?year={year}&team=&leverage=Neutral&group=Pitcher&type=All&sub_type=null"
        "&min=10&csv=true"
    ),
    seasons=CARD_SEASONS,
    columns=BATTING_RUNS.columns,
    integers=BATTING_RUNS.integers,
    renames={"year": "season"},
    min_rows=400, max_rows=1200, value_column="runs_all", value_range=(-3.0, 3.0),
)  # fmt: skip
PITCH_ARSENAL: Final[Board] = Board(
    name="pitch_arsenal_run_value",
    path="pitch-arsenal-stats?type=pitcher&pitchType=&year={year}&team=&min=1&minPitches=1&csv=true",
    seasons=CARD_SEASONS,
    columns=(
        "season", "player_id", "pitch_type", "pitch_name", "run_value_per_100", "run_value",
        "pitches", "pitch_usage", "pa",
    ),
    integers=("season", "player_id", "pitches", "pa"),
    extra_keys=("pitch_type",),
    min_rows=2000, max_rows=8000, value_column="run_value", value_range=(-2.0, 2.0),
)  # fmt: skip
BOARDS: Final[tuple[Board, ...]] = (
    SPRINT, POP, PERCENTILES, BATTING_RUNS, BASERUNNING, FIELDING_RUNS, OUTS_ABOVE_AVERAGE,
    ARM_STRENGTH, PITCHER_PERCENTILES, PITCHING_RUNS, PITCH_ARSENAL,
)  # fmt: skip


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


def cache_dir() -> Path:
    """Where the raw CSV files live."""
    return get_settings().paths.data_dir / "raw" / "savant_leaderboards"


def parse(board: Board, text: str, season: int) -> pd.DataFrame:
    """One cached file as ``board.columns`` rows (one per player).

    A board whose file names no season gets ``season``: the arm-strength and fielding files have
    no such column, and the outs-above-average file leaves its ``year`` empty.

    Raises:
        ValueError: If the file holds another season than ``season``.
        KeyError: If a column of the board is missing from the file.
    """
    raw = pd.read_csv(io.StringIO(text.lstrip("﻿"))).rename(columns=board.renames)
    if "season" not in raw.columns or raw["season"].isna().all():
        raw["season"] = season
    elif not (raw["season"] == season).all():
        found = sorted(raw["season"].unique().tolist())
        raise ValueError(f"{board.name}: the {season} file holds season(s) {found}")
    return raw[list(board.columns)]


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
    """Cache every board and season (a file already cached is not asked for again).

    A downloaded file is parsed before it is cached, so a wrong season or a changed header caches
    nothing.
    """
    directory.mkdir(parents=True, exist_ok=True)
    asked = False
    for board in BOARDS:
        for season in board.seasons:
            path = directory / f"{board.name}_{season}.csv"
            if path.exists() and not refresh:
                continue
            if asked:
                time.sleep(PAUSE_SECONDS)
            logger.info("fetching the %d %s leaderboard", season, board.name)
            text = fetch_text(board.url(season), get)
            asked = True
            parse(board, text, season)
            path.write_text(text)


def read_cache(directory: Path) -> dict[str, pd.DataFrame]:
    """Every board's cached seasons as one frame, keyed by board name.

    Raises:
        FileNotFoundError: If a file of a board's seasons is not cached.
    """
    frames: dict[str, pd.DataFrame] = {}
    for board in BOARDS:
        parts: list[pd.DataFrame] = []
        for season in board.seasons:
            path = directory / f"{board.name}_{season}.csv"
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing: run {BUILDER_COMMAND} --refresh")
            parts.append(parse(board, path.read_text(), season))
        frames[board.name] = pd.concat(parts, ignore_index=True)
    return frames


def select_sql(frame: str, columns: tuple[str, ...], integers: tuple[str, ...]) -> SqlText:
    """A typed ``SELECT`` over a registered frame: ``integers`` as INTEGER, names as text."""
    parts = []
    for column in columns:
        if column in integers:
            parts.append(f"CAST({column} AS INTEGER) AS {column}")
        elif column in TEXT_COLUMNS:
            parts.append(column)
        else:
            parts.append(f"CAST({column} AS DOUBLE) AS {column}")
    return f"SELECT {', '.join(parts)} FROM {frame} ORDER BY season, 2, 3"


def materialize(connection: duckdb.DuckDBPyConnection, frames: Mapping[str, pd.DataFrame]) -> None:
    """Write every board's table and record its build."""
    for board in BOARDS:
        name = "_savant_frame"
        connection.register(name, frames[board.name])
        try:
            build = TableBuild(
                table=board.table, layer="bronze", sources=SOURCES, builder=BUILDER_COMMAND
            )
            materialize_table(connection, build, select_sql(name, board.columns, board.integers))
        finally:
            connection.unregister(name)


class BoardReport(BaseModel):
    """Coverage and sanity checks on one board's table."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    seasons: int
    min_rows: int
    max_rows: int
    duplicate_players: int
    mean_value: float
    filled_share: float


def quality_report(connection: duckdb.DuckDBPyConnection, board: Board) -> BoardReport:
    """The gates' inputs, read from ``board``'s table."""
    value = board.value_column
    grain = ", ".join(("season", board.id_column, *board.extra_keys))
    seasons = connection.execute(
        f"""SELECT count(*), min(n), max(n)
            FROM (SELECT season, count(*) AS n FROM {board.table} GROUP BY season)"""
    ).fetchone()
    rows = connection.execute(
        f"""SELECT count(*) - count(DISTINCT ({grain})),
                   avg({value}), avg(({value} IS NOT NULL)::INT)
            FROM {board.table}"""
    ).fetchone()
    assert seasons is not None and rows is not None
    return BoardReport(
        seasons=int(seasons[0]), min_rows=int(seasons[1]), max_rows=int(seasons[2]),
        duplicate_players=int(rows[0]), mean_value=float(rows[1]), filled_share=float(rows[2]),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection,
    board: Board,
    report: BoardReport,
    persist: bool = True,
) -> None:
    """Fail unless every gate of ``board`` passes.

    The percentile boards leave unranked players empty, so their :attr:`Board.min_filled` is low.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("seasons", report.seasons, len(board.seasons), len(board.seasons)),
        range_rule("min_season_rows", report.min_rows, board.min_rows, board.max_rows),
        range_rule("max_season_rows", report.max_rows, board.min_rows, board.max_rows),
        range_rule("duplicate_players", report.duplicate_players, 0, 0),
        range_rule("mean_value", report.mean_value, *board.value_range),
        range_rule("filled_share", report.filled_share, board.min_filled, 1.0),
    ]
    enforce_quality_rules(connection, board.table, rules, persist=persist)


def build(refresh: bool = False) -> None:
    """Cache the files (if asked or missing), write every table and enforce its gates."""
    directory = cache_dir()
    download(directory, refresh=refresh)
    with connect() as connection:
        logger.info("Savant leaderboards")
        materialize(connection, read_cache(directory))
        for board in BOARDS:
            report = quality_report(connection, board)
            logger.info("  dq %s: %s", board.table, report.model_dump())
            enforce(connection, board, report)


def main(argv: list[str] | None = None) -> int:
    """Build the tables (``--refresh``: download again; ``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Baseball Savant season leaderboards")
    parser.add_argument("--refresh", action="store_true", help="download the seasons again")
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    arguments = parser.parse_args(argv)
    if not arguments.report:
        build(refresh=arguments.refresh)
        return 0
    with connect(read_only=True) as connection:
        for board in BOARDS:
            report = quality_report(connection, board)
            print(board.table, report.model_dump())
            enforce(connection, board, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
