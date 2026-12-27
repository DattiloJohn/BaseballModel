"""Retrosheet event files — play-by-play, substitutions, starting lineups and weather.

The game-log pipeline (:mod:`src.retrosheet.parse`) is game-level, so it emits
``events``/``substitutions``/``weather`` empty. Those need Retrosheet's event files
(``{season}eve.zip`` → per-team ``.EVA``/``.EVN``), which this module downloads, parses
and loads straight into ``bronze.retro_*``.

Event-file record types used here::

    id,ANA201904040                                  new game
    info,temp,61                                     game metadata (weather)
    start,pid,"Name",team,batting_order,position     starting lineup
    sub,pid,"Name",team,batting_order,position       substitution
    play,inning,team,batter,count,pitches,event      one plate appearance

``team`` is 0 for the visitors and 1 for the home side; ``position`` 1 is the pitcher,
which is how the pitcher of record is tracked for each play.

CLI::

    python -m src.retrosheet.events --seasons all    # files already on disk are kept

The tables are replaced whole, so a run that lacks a stored season, or a requested season
without event files (a failed download), stops before it loads anything.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path
from typing import Final, TypeAlias

import duckdb
import pandas as pd
import requests

from src.core.config import get_logger
from src.core.http_client import RetryPolicy, with_retries
from src.retrosheet.config import EVENTS_DIR, EVENTS_URL_TEMPLATE, SEASONS
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    SeasonsLostError,
    TableBuild,
    materialize_table,
    require_stored_seasons,
)

logger = get_logger("retrosheet.events", timestamped=True)

SOURCES: Final[tuple[str, ...]] = (
    "src/retrosheet/events.py",
    "src/retrosheet/config.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.retrosheet.events --seasons all"
EVENT_FILE_GLOB: Final[str] = "*.EV*"
DOWNLOAD_RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=4, first_wait_seconds=1.0, growth="exponential"
)
"""Four tries, waiting 1, 2 and 4 seconds."""
DOWNLOAD_TIMEOUT_SECONDS: Final[int] = 60
PITCHER_POSITION: Final[int] = 1
OFFENSIVE_SUBSTITUTION_POSITIONS: Final[frozenset[int]] = frozenset({11, 12})
"""Pinch hitter (11) and pinch runner (12)."""

WEATHER_INFO_KEYS: Final[dict[str, str]] = {
    "temp": "temperature_f",
    "windspeed": "wind_speed_mph",
    "winddir": "wind_direction",
    "sky": "sky",
    "precip": "precipitation",
    "fieldcond": "field_condition",
}
"""``info`` record key -> weather column (schema mirrors ``parse.EMPTY_TABLE_SCHEMAS``)."""

EventRecord: TypeAlias = dict[str, object]
"""One parsed record destined for a ``bronze.retro_*`` row."""
EVENT_TABLES: Final[tuple[str, ...]] = ("events", "substitutions", "weather", "event_starts")


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _season_has_event_files(season_dir: Path) -> bool:
    return season_dir.exists() and any(season_dir.glob(EVENT_FILE_GLOB))


def download_season_events(season: int) -> Path | None:
    """Download and extract one season's event files; ``None`` if every attempt fails."""
    season_dir = EVENTS_DIR / str(season)
    url = EVENTS_URL_TEMPLATE.format(season=season)
    download_errors = (requests.RequestException, zipfile.BadZipFile, OSError)

    def download_and_extract(_attempt: int) -> None:
        response = requests.get(url, timeout=DOWNLOAD_TIMEOUT_SECONDS)
        response.raise_for_status()
        season_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extractall(season_dir)

    try:
        with_retries(download_and_extract, DOWNLOAD_RETRY_POLICY, download_errors)
    except download_errors as error:
        logger.warning("%s: event download failed (%s)", season, error)
        return None
    event_files = len(list(season_dir.glob(EVENT_FILE_GLOB)))
    logger.info("%s: downloaded %d event files", season, event_files)
    return season_dir


def download_events(seasons: tuple[int, ...] = SEASONS, force: bool = False) -> list[Path]:
    """Download event files for each season that lacks them (idempotent)."""
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    season_dirs: list[Path] = []
    for season in seasons:
        season_dir = EVENTS_DIR / str(season)
        if _season_has_event_files(season_dir) and not force:
            season_dirs.append(season_dir)
            continue
        downloaded = download_season_events(season)
        if downloaded is not None:
            season_dirs.append(downloaded)
    return season_dirs


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------
class _EventFileParser:
    """Walks one event file, tracking the current game, inning and pitchers of record."""

    def __init__(self, season: int) -> None:
        self.season = season
        self.records: dict[str, list[EventRecord]] = {name: [] for name in EVENT_TABLES}
        self.game_id: str | None = None
        self.info: dict[str, str] = {}
        self.inning = 0
        self.event_number = 0
        self.pitcher_by_team: dict[int, str | None] = {0: None, 1: None}

    def _flush_weather(self) -> None:
        if self.game_id is None:
            return
        weather = {column: self.info.get(key) for key, column in WEATHER_INFO_KEYS.items()}
        self.records["weather"].append({"retrosheet_game_id": self.game_id, **weather})

    def _start_game(self, row: list[str]) -> None:
        self._flush_weather()
        self.game_id, self.info, self.inning, self.event_number = row[1], {}, 0, 0
        self.pitcher_by_team = {0: None, 1: None}

    def _lineup_record(self, kind: str, row: list[str]) -> None:
        player_id, player_name, team, batting_order, position = row[1:6]
        try:
            team_number = int(team)
            order_number = int(batting_order)
            position_number = int(position)
        except ValueError:
            return
        if position_number == PITCHER_POSITION:
            self.pitcher_by_team[team_number] = player_id
        record: EventRecord = {
            "retrosheet_game_id": self.game_id, "inning": self.inning, "team": team_number,
            "player_id": player_id, "player_name": player_name, "position": position_number,
            "batting_order": order_number,
        }  # fmt: skip
        if kind == "start":
            self.records["event_starts"].append(record)
            return
        substitution_type = (
            "offensive" if position_number in OFFENSIVE_SUBSTITUTION_POSITIONS else "defensive"
        )
        self.records["substitutions"].append({**record, "sub_type": substitution_type})

    def _play_record(self, row: list[str]) -> None:
        try:
            self.inning = int(row[1])
            batting_team = int(row[2])
        except ValueError:
            return
        self.event_number += 1
        description = row[6]
        self.records["events"].append(
            {
                "retrosheet_game_id": self.game_id,
                "event_number": self.event_number,
                "inning": self.inning,
                "batting_team": batting_team,
                "batter_id": row[3],
                "pitcher_id": self.pitcher_by_team[1 - batting_team],
                "count": row[4],
                "pitch_sequence": row[5],
                # the leading token, before any modifier ("/") or runner advance (".")
                "event_type": description.split("/")[0].split(".")[0],
                "description": description,
                "season": self.season,
            }
        )

    def parse(self, path: Path) -> dict[str, list[EventRecord]]:
        """Parse ``path`` and return the records collected for each table."""
        with path.open(newline="", encoding="latin-1") as handle:
            for row in csv.reader(handle):
                if not row:
                    continue
                kind = row[0]
                if kind == "id":
                    self._start_game(row)
                elif kind == "info" and len(row) >= 3:
                    self.info[row[1]] = row[2]
                elif kind in ("start", "sub") and len(row) >= 6:
                    self._lineup_record(kind, row)
                elif kind == "play" and len(row) >= 7:
                    self._play_record(row)
        self._flush_weather()
        return self.records


def parse_event_file(path: Path, season: int) -> dict[str, list[EventRecord]]:
    """Parse one ``.EVA``/``.EVN`` file into per-table record lists."""
    return _EventFileParser(season).parse(path)


def _clean_weather(weather: pd.DataFrame) -> None:
    """Make the numeric weather columns numeric and blank Retrosheet's unknown codes."""
    if weather.empty:
        return
    for column in ("temperature_f", "wind_speed_mph"):
        weather[column] = pd.to_numeric(weather[column], errors="coerce")
    # Retrosheet encodes "unknown" as 0 for temperature and -1 for wind speed
    weather.loc[weather["temperature_f"] == 0, "temperature_f"] = pd.NA
    weather.loc[weather["wind_speed_mph"] < 0, "wind_speed_mph"] = pd.NA


def parse_events(seasons: tuple[int, ...] = SEASONS) -> dict[str, pd.DataFrame]:
    """Parse every downloaded event file for ``seasons`` into one frame per table."""
    collected: dict[str, list[EventRecord]] = {name: [] for name in EVENT_TABLES}
    for season in seasons:
        season_dir = EVENTS_DIR / str(season)
        files = sorted(season_dir.glob(EVENT_FILE_GLOB)) if season_dir.exists() else []
        if not files:
            logger.warning("%s: no event files (download first)", season)
            continue
        for path in files:
            for name, records in parse_event_file(path, season).items():
                collected[name].extend(records)
        logger.info("%s: parsed %d files", season, len(files))
    tables = {name: pd.DataFrame(records) for name, records in collected.items()}
    _clean_weather(tables["weather"])
    return tables


# ---------------------------------------------------------------------------
# Warehouse
# ---------------------------------------------------------------------------
def load_into(connection: duckdb.DuckDBPyConnection, tables: dict[str, pd.DataFrame]) -> None:
    """Materialise each non-empty parsed table as ``bronze.retro_<name>`` and record it.

    Raises:
        SeasonsLostError: If the warehouse holds a season the parsed plays lack.
    """
    plays = tables["events"]
    parsed = set() if plays.empty else set(plays["season"])
    require_stored_seasons(connection, "retro_events", parsed)
    for name, frame in tables.items():
        if frame.empty:
            logger.warning("%s: no rows parsed, skipping", name)
            continue
        build = TableBuild(
            table=f"bronze.retro_{name}", layer="bronze", sources=SOURCES, builder=BUILDER_COMMAND
        )
        connection.register("_event_frame", frame)
        try:
            materialize_table(connection, build, "SELECT * FROM _event_frame")
        finally:
            connection.unregister("_event_frame")


def main(argv: list[str] | None = None) -> int:
    """Download and load the Retrosheet event files of ``--seasons``.

    ``--skip-download`` loads the files already on disk. Exit code 1, with nothing loaded, if a
    requested season has no event files or a stored season was not requested.
    """
    parser = argparse.ArgumentParser(description="Ingest Retrosheet event files into DuckDB")
    parser.add_argument("--seasons", nargs="+", default=["all"], help="seasons, or 'all'")
    parser.add_argument("--skip-download", action="store_true")
    arguments = parser.parse_args(argv)
    seasons = (
        SEASONS
        if arguments.seasons == ["all"]
        else tuple(int(season) for season in arguments.seasons)
    )
    if not arguments.skip_download:
        download_events(seasons)
    missing = [
        season for season in seasons if not _season_has_event_files(EVENTS_DIR / str(season))
    ]
    if missing:
        logger.error("no event files for seasons %s: nothing was loaded", missing)
        return 1
    tables = parse_events(seasons)
    for name, frame in tables.items():
        print(f"  {name:16} {len(frame):>9,} rows")
    try:
        with connect() as connection:
            load_into(connection, tables)
    except SeasonsLostError as error:
        logger.error("nothing was loaded: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
