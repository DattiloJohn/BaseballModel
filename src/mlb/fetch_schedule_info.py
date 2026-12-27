"""``bronze.mlb_schedule_info``: venue, series, clock and crowd of every regular-season game.

One MLB Stats API schedule request per season (``hydrate=gameInfo,venue(location,fieldInfo,
timezone)``, regular season only), cached as raw JSON under ``data/raw/mlb_schedule_info/`` so a
rebuild never asks the API again (``--refresh`` downloads again). Ten requests in all: the
2020 season is left out (it lives only in the ``isolated`` schema, README §1).

Per game: the venue (id, name, coordinates, **its own time zone**, elevation, field azimuth, wall
distances, capacity, roof), the series (game number, length), MLB's own day/night label, the
doubleheader flag and game number, and what the API publishes after the game: attendance, duration
and first pitch. The API reports a game under its *current* schedule (a rescheduled game carries
its new date), which is how ``silver.games`` has it too.

**One listing per game.** A postponed game is listed twice: once for the postponement (its
original start, venue and series position, under the new date) and once as played. The played
listing is kept (status ``Final`` or ``Completed Early``), so a make-up game gets the venue and
series it was played in: two 2021 Blue Jays make-ups were otherwise placed in Dunedin and Buffalo
instead of Anaheim and Toronto, and 280 make-ups carried their original series position. A
suspended game is listed as played twice (where it started and where it finished); the first,
where it started, is kept. A game never played keeps its first listing.

Leakage (README §4). The venue, series and doubleheader fields are known before the game. The
attendance, duration and first pitch are facts *about the game just played*: a model may use them
only from **earlier** games (lag-1), which the family builders enforce. They are never inputs for
their own game.

CLI
---
    python -m src.mlb.fetch_schedule_info             # build the table from the cached files
    python -m src.mlb.fetch_schedule_info --refresh   # download the seasons again first
    python -m src.mlb.fetch_schedule_info --report    # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd
import requests
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.http_client import JsonResponse, RetryPolicy, with_retries
from src.core.sql_helpers import SqlText
from src.mlb.mlb_api import SCHEDULE_URL
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)

logger = get_logger(__name__)

TABLE: Final[str] = "bronze.mlb_schedule_info"
BUILDER_COMMAND: Final[str] = "python -m src.mlb.fetch_schedule_info"
SOURCES: Final[tuple[str, ...]] = (
    "src/mlb/fetch_schedule_info.py",
    "src/mlb/mlb_api.py",
    "src/core/sql_helpers.py",
)
SEASONS: Final[tuple[int, ...]] = tuple(range(2000, 2027))
"""Seasons of the modelled tables."""
PLAYED_STATUSES: Final[frozenset[str]] = frozenset({"Final", "Completed Early"})
"""Listing statuses of a game that was played (preferred when a game is listed more than once)."""
HYDRATE: Final[str] = "gameInfo,venue(location,fieldInfo,timezone)"
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=3, first_wait_seconds=2.0, growth="exponential"
)
REQUEST_TIMEOUT_SECONDS: Final[int] = 120
JsonGetter = Callable[..., JsonResponse]

COLUMNS: Final[tuple[str, ...]] = (
    "game_pk", "season", "official_date", "game_datetime_utc", "status", "game_type", "day_night",
    "double_header", "game_number", "series_game_number", "games_in_series", "scheduled_innings",
    "home_team_id", "away_team_id", "venue_id", "venue_name", "venue_latitude", "venue_longitude",
    "venue_azimuth", "venue_elevation_ft", "venue_time_zone", "roof_type", "turf_type",
    "capacity", "left_line_ft", "left_center_ft", "center_ft", "right_center_ft", "right_line_ft",
    "attendance", "game_duration_minutes", "first_pitch_utc",
)  # fmt: skip


def cache_dir() -> Path:
    """Where the raw season files live."""
    return get_settings().paths.data_dir / "raw" / "mlb_schedule_info"


def _get(mapping: Mapping[str, Any] | None, *path: str) -> Any:
    """``mapping[path[0]][path[1]]...``, or None as soon as a level is missing."""
    value: Any = mapping
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def parse_games(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row of :data:`COLUMNS` for every regular-season game in a schedule response."""
    rows: list[dict[str, Any]] = []
    for day in payload.get("dates", []):
        for game in day.get("games", []):
            if game.get("gameType") != "R":
                continue
            venue = game.get("venue")
            field = _get(venue, "fieldInfo")
            rows.append(
                {
                    "game_pk": game["gamePk"],
                    "season": int(game["season"]),
                    "official_date": game.get("officialDate"),
                    "game_datetime_utc": game.get("gameDate"),
                    "status": _get(game, "status", "detailedState"),
                    "game_type": game.get("gameType"),
                    "day_night": game.get("dayNight"),
                    "double_header": game.get("doubleHeader"),
                    "game_number": game.get("gameNumber"),
                    "series_game_number": game.get("seriesGameNumber"),
                    "games_in_series": game.get("gamesInSeries"),
                    "scheduled_innings": game.get("scheduledInnings"),
                    "home_team_id": _get(game, "teams", "home", "team", "id"),
                    "away_team_id": _get(game, "teams", "away", "team", "id"),
                    "venue_id": _get(venue, "id"),
                    "venue_name": _get(venue, "name"),
                    "venue_latitude": _get(venue, "location", "defaultCoordinates", "latitude"),
                    "venue_longitude": _get(venue, "location", "defaultCoordinates", "longitude"),
                    "venue_azimuth": _get(venue, "location", "azimuthAngle"),
                    "venue_elevation_ft": _get(venue, "location", "elevation"),
                    "venue_time_zone": _get(venue, "timeZone", "id"),
                    "roof_type": _get(field, "roofType"),
                    "turf_type": _get(field, "turfType"),
                    "capacity": _get(field, "capacity"),
                    "left_line_ft": _get(field, "leftLine"),
                    "left_center_ft": _get(field, "leftCenter"),
                    "center_ft": _get(field, "center"),
                    "right_center_ft": _get(field, "rightCenter"),
                    "right_line_ft": _get(field, "rightLine"),
                    "attendance": _get(game, "gameInfo", "attendance"),
                    "game_duration_minutes": _get(game, "gameInfo", "gameDurationMinutes"),
                    "first_pitch_utc": _get(game, "gameInfo", "firstPitch"),
                }
            )
    return rows


def fetch_season(season: int, get: JsonGetter = requests.get) -> dict[str, Any]:
    """One season's schedule response (regular season, every game).

    Raises:
        ValueError: If the response holds no games, which means it came back incomplete.
    """

    def request(_attempt: int) -> dict[str, Any]:
        response = get(
            SCHEDULE_URL,
            params={
                "sportId": 1,
                "gameType": "R",
                "startDate": f"{season}-01-01",
                "endDate": f"{season}-12-31",
                "hydrate": HYDRATE,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        return payload

    payload = with_retries(request, RETRY_POLICY, (requests.RequestException,))
    if not parse_games(payload):
        raise ValueError(f"the MLB schedule returned no games for {season}; nothing was cached")
    return payload


def download(directory: Path, get: JsonGetter = requests.get, refresh: bool = False) -> None:
    """Cache every season in :data:`SEASONS` (a season already cached is not asked for again)."""
    directory.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        path = directory / f"{season}.json"
        if path.exists() and not refresh:
            continue
        logger.info("fetching the %d schedule", season)
        path.write_text(json.dumps(fetch_season(season, get)))


def read_cache(directory: Path) -> pd.DataFrame:
    """All cached seasons as one frame of :data:`COLUMNS`, one listing per game (see the module).

    Raises:
        FileNotFoundError: If a season in :data:`SEASONS` is not cached.
    """
    rows: list[dict[str, Any]] = []
    for season in SEASONS:
        path = directory / f"{season}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run {BUILDER_COMMAND} --refresh")
        rows.extend(parse_games(json.loads(path.read_text())))
    return one_listing_per_game(pd.DataFrame(rows, columns=list(COLUMNS)))


def one_listing_per_game(frame: pd.DataFrame) -> pd.DataFrame:
    """The first played listing of each game, else its first listing (rows keep their order)."""
    played = frame["status"].isin(PLAYED_STATUSES)
    ranked = frame.assign(_unplayed=~played, _order=np.arange(len(frame)))
    chosen = ranked.sort_values(["_unplayed", "_order"], kind="stable").drop_duplicates("game_pk")
    return frame.loc[chosen.sort_values("_order").index].reset_index(drop=True)


def select_sql() -> SqlText:
    """The typed bronze table from the registered frame ``schedule_info_frame``."""
    return """
        SELECT CAST(game_pk AS BIGINT) AS game_pk, CAST(season AS SMALLINT) AS season,
               CAST(official_date AS DATE) AS official_date,
               CAST(game_datetime_utc AS TIMESTAMPTZ) AS game_datetime_utc,
               status, game_type, day_night, double_header,
               CAST(game_number AS SMALLINT) AS game_number,
               CAST(series_game_number AS SMALLINT) AS series_game_number,
               CAST(games_in_series AS SMALLINT) AS games_in_series,
               CAST(scheduled_innings AS SMALLINT) AS scheduled_innings,
               CAST(home_team_id AS INTEGER) AS home_team_id,
               CAST(away_team_id AS INTEGER) AS away_team_id,
               CAST(venue_id AS INTEGER) AS venue_id, venue_name,
               CAST(venue_latitude AS DOUBLE) AS venue_latitude,
               CAST(venue_longitude AS DOUBLE) AS venue_longitude,
               CAST(venue_azimuth AS DOUBLE) AS venue_azimuth,
               CAST(venue_elevation_ft AS DOUBLE) AS venue_elevation_ft,
               venue_time_zone, roof_type, turf_type,
               CAST(capacity AS INTEGER) AS capacity,
               CAST(left_line_ft AS INTEGER) AS left_line_ft,
               CAST(left_center_ft AS INTEGER) AS left_center_ft,
               CAST(center_ft AS INTEGER) AS center_ft,
               CAST(right_center_ft AS INTEGER) AS right_center_ft,
               CAST(right_line_ft AS INTEGER) AS right_line_ft,
               CAST(attendance AS INTEGER) AS attendance,
               CAST(game_duration_minutes AS INTEGER) AS game_duration_minutes,
               CAST(first_pitch_utc AS TIMESTAMPTZ) AS first_pitch_utc
        FROM schedule_info_frame
        ORDER BY season, game_datetime_utc, game_pk
    """


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(table=TABLE, layer="bronze", sources=SOURCES, builder=BUILDER_COMMAND)
    connection.register("schedule_info_frame", frame)
    try:
        return materialize_table(connection, build, select_sql())
    finally:
        connection.unregister("schedule_info_frame")


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class ScheduleInfoReport(BaseModel):
    """Coverage and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    largest_season_games: int
    duplicate_games: int
    games_without_row: int
    games_with_other_date: int
    without_venue: int
    without_time_zone: int
    played_without_duration_share: float
    mean_duration_minutes: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> ScheduleInfoReport:
    """The gates' inputs: every ``silver.games`` game must be here, on its own date."""
    row = connection.execute(
        f"""
        SELECT count(*), count(*) - count(DISTINCT game_pk),
               count(*) FILTER (WHERE venue_id IS NULL),
               count(*) FILTER (WHERE venue_time_zone IS NULL),
               avg((game_duration_minutes IS NULL)::INT)
                   FILTER (WHERE status IN ('Final', 'Completed Early')),
               avg(game_duration_minutes),
               (SELECT max(games) FROM (SELECT count(*) AS games FROM {TABLE} GROUP BY season))
        FROM {TABLE}
        """
    ).fetchone()
    game_row = connection.execute(
        f"""
        SELECT count(*) FILTER (WHERE s.game_pk IS NULL),
               count(*) FILTER (WHERE s.game_pk IS NOT NULL AND s.official_date <> g.local_date)
        FROM silver.games g LEFT JOIN {TABLE} s USING (game_pk)
        """
    ).fetchone()
    assert row is not None and game_row is not None
    return ScheduleInfoReport(
        rows=int(row[0]),
        largest_season_games=int(row[6]),
        duplicate_games=int(row[1]),
        games_without_row=int(game_row[0]),
        games_with_other_date=int(game_row[1]),
        without_venue=int(row[2]),
        without_time_zone=int(row[3]),
        played_without_duration_share=float(row[4]),
        mean_duration_minutes=float(row[5]),
    )


def enforce(
    connection: duckdb.DuckDBPyConnection, report: ScheduleInfoReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        # per season, not in total: a new season adds its whole schedule at once
        range_rule("largest_season_games", report.largest_season_games, 2_400, 2_600),
        range_rule("duplicate_games", report.duplicate_games, 0, 0),
        range_rule("games_without_row", report.games_without_row, 0, 0),
        range_rule("games_with_other_date", report.games_with_other_date, 0, 5),
        range_rule("without_venue", report.without_venue, 0, 0),
        range_rule("without_time_zone", report.without_time_zone, 0, 0),
        range_rule("played_without_duration", report.played_without_duration_share, 0.0, 0.02),
        range_rule("mean_duration_minutes", report.mean_duration_minutes, 150.0, 190.0),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build(refresh: bool = False) -> None:
    """Cache the seasons (if asked or missing), write :data:`TABLE` and enforce its gates."""
    directory = cache_dir()
    download(directory, refresh=refresh)
    with connect() as connection:
        logger.info("MLB schedule info")
        materialize(connection, read_cache(directory))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table (``--refresh``: download again; ``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="MLB schedule info")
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
