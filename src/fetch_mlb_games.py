"""Fetch MLB Stats API schedule and boxscore rows into ``bronze.mlb_boxscore``.

For every Final regular-season game in the requested seasons this pulls the team
batting and pitching lines, the final score and both starting pitchers' lines — the
box-score facts the feature pipeline consumes. Loading is idempotent: games already in
the warehouse are skipped.

    python -m src.fetch_mlb_games --seasons 2016 2017 2018 2019

API payloads are validated by the Pydantic models below (unknown fields ignored, types
strict), so a changed or truncated response surfaces as a skipped game with a logged
reason instead of a silently wrong row.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Final, TypeAlias

import duckdb
import pandas as pd
import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic.alias_generators import to_camel

from src.config import get_logger
from src.sql_helpers import count_rows, table_exists
from src.warehouse import connect
from src.warehouse_meta import TableBuild, record_build, record_ingest

logger = get_logger(__name__)

SCHEDULE_URL: Final[str] = "https://statsapi.mlb.com/api/v1/schedule"
GAME_URL: Final[str] = "https://statsapi.mlb.com/api/v1/game/{game_pk}/{endpoint}"
MAX_ATTEMPTS: Final[int] = 3
REQUEST_TIMEOUT_SECONDS: Final[int] = 15
DEFAULT_WORKERS: Final[int] = 24
PROGRESS_EVERY_GAMES: Final[int] = 500

BronzeValue: TypeAlias = str | int | None
"""A raw box-score value as received from the API (text, integer or missing)."""
BoxscoreRecord: TypeAlias = dict[str, BronzeValue]
"""One flat ``bronze.mlb_boxscore`` row keyed by column name (``homeSP_IP``, …)."""

BOXSCORE_BUILD: Final[TableBuild] = TableBuild(
    table="bronze.mlb_boxscore",
    layer="bronze",
    sources=("src/fetch_mlb_games.py",),
    builder="python -m src.fetch_mlb_games --seasons <seasons>",
)


# ---------------------------------------------------------------------------
# API payload models
# ---------------------------------------------------------------------------
class StatsApiModel(BaseModel):
    """Base for MLB Stats API payloads: camelCase JSON, strict types, unknown fields ignored."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="ignore", alias_generator=to_camel, populate_by_name=True
    )


class TeamReference(StatsApiModel):
    """A team as referenced inside schedule and boxscore payloads."""

    id: int
    name: str | None = None


class ScheduleSide(StatsApiModel):
    """One side of a scheduled game."""

    team: TeamReference


class ScheduleTeams(StatsApiModel):
    """Both sides of a scheduled game."""

    away: ScheduleSide
    home: ScheduleSide


class ScheduleStatus(StatsApiModel):
    """A scheduled game's status."""

    detailed_state: str


class ScheduleGame(StatsApiModel):
    """One game in the schedule."""

    game_pk: int
    game_date: str
    game_type: str
    status: ScheduleStatus
    teams: ScheduleTeams

    def is_final_regular_season(self) -> bool:
        """Whether the game is a completed regular-season game."""
        return self.status.detailed_state == "Final" and self.game_type == "R"


class ScheduleDate(StatsApiModel):
    """The games scheduled on one date."""

    games: list[ScheduleGame] = Field(default_factory=list)


class ScheduleResponse(StatsApiModel):
    """``/api/v1/schedule`` response."""

    dates: list[ScheduleDate] = Field(default_factory=list)


class PitchingLine(StatsApiModel):
    """A pitcher's or a team's pitching line (only the fields the pipeline stores)."""

    innings_pitched: str | None = None
    """Thirds-in-the-decimal notation as text, e.g. ``"5.1"`` = 5 1/3 innings."""
    hits: int | None = None
    runs: int | None = None
    earned_runs: int | None = None
    base_on_balls: int | None = None
    strike_outs: int | None = None
    home_runs: int | None = None
    number_of_pitches: int | None = None
    strikes: int | None = None


class BattingLine(StatsApiModel):
    """A team's batting line (only the fields the pipeline stores)."""

    at_bats: int | None = None
    runs: int | None = None
    hits: int | None = None
    strike_outs: int | None = None
    base_on_balls: int | None = None
    doubles: int | None = None
    triples: int | None = None
    home_runs: int | None = None


class PlayerStats(StatsApiModel):
    """A player's game stats."""

    pitching: PitchingLine | None = None
    """``None`` when the player did not pitch (the API sends an empty object)."""

    @field_validator("pitching", mode="before")
    @classmethod
    def _empty_line_means_did_not_pitch(cls, value: object) -> object:
        return None if value == {} else value


class PlayerPerson(StatsApiModel):
    """A player's identity."""

    full_name: str | None = None


class PlayerPosition(StatsApiModel):
    """A player's listed position (``"1"`` = pitcher)."""

    code: str | None = None


class PlayerGameStatus(StatsApiModel):
    """A player's in-game status flags."""

    is_starter: bool | None = None


class BoxscorePlayer(StatsApiModel):
    """A player entry in a team's boxscore."""

    person: PlayerPerson = PlayerPerson()
    position: PlayerPosition = PlayerPosition()
    stats: PlayerStats = PlayerStats()
    game_status: PlayerGameStatus = PlayerGameStatus()


class TeamStats(StatsApiModel):
    """A team's game batting and pitching lines."""

    batting: BattingLine
    pitching: PitchingLine


class BoxscoreTeam(StatsApiModel):
    """One side of a boxscore."""

    team: TeamReference
    team_stats: TeamStats
    players: dict[str, BoxscorePlayer] = Field(default_factory=dict)
    """Keyed ``ID<mlbam id>``, in the API's order."""
    pitchers: list[int] = Field(default_factory=list)
    """Pitchers in order of appearance."""


class BoxscoreTeams(StatsApiModel):
    """Both sides of a boxscore."""

    away: BoxscoreTeam
    home: BoxscoreTeam


class BoxscoreResponse(StatsApiModel):
    """``/api/v1/game/{game_pk}/boxscore`` response."""

    teams: BoxscoreTeams


class LinescoreSide(StatsApiModel):
    """One side's linescore totals."""

    runs: int | None = None


class LinescoreTeams(StatsApiModel):
    """Both sides' linescore totals."""

    away: LinescoreSide
    home: LinescoreSide


class LinescoreResponse(StatsApiModel):
    """``/api/v1/game/{game_pk}/linescore`` response."""

    teams: LinescoreTeams


class StartingPitcher(BaseModel):
    """The pitcher identified as a side's starter, with his pitching line."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    player_id: str | None
    name: str | None
    pitching: PitchingLine


NO_STARTER: Final[StartingPitcher] = StartingPitcher(
    player_id=None, name=None, pitching=PitchingLine()
)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
_thread_local = threading.local()


def _session() -> requests.Session:
    """One persistent ``requests.Session`` per worker thread."""
    session: requests.Session | None = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        _thread_local.session = session
    return session


def fetch_json(url: str) -> object | None:
    """GET ``url`` with retries and exponential backoff; ``None`` if every attempt fails."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = _session().get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            payload: object = response.json()
            return payload
        except (requests.RequestException, ValueError) as error:
            if attempt == MAX_ATTEMPTS - 1:
                logger.warning("  giving up on %s: %s", url, error)
                return None
            time.sleep(2**attempt)
    return None


# ---------------------------------------------------------------------------
# Schedule and boxscores
# ---------------------------------------------------------------------------
def schedule_url(season: int) -> str:
    """Schedule request for every MLB game in ``season``."""
    return f"{SCHEDULE_URL}?sportId=1&startDate={season}-01-01&endDate={season}-12-31"


def schedule_frame(schedule: ScheduleResponse, season: int) -> pd.DataFrame:
    """One row per Final regular-season game."""
    rows = [
        {
            "game_id": game.game_pk,
            "game_date": game.game_date,
            "away_id": game.teams.away.team.id,
            "home_id": game.teams.home.team.id,
            "away_name": game.teams.away.team.name,
            "home_name": game.teams.home.team.name,
            "season": season,
        }
        for scheduled_date in schedule.dates
        for game in scheduled_date.games
        if game.is_final_regular_season()
    ]
    return pd.DataFrame(rows)


def fetch_schedule(season: int) -> pd.DataFrame:
    """Return one row per Final regular-season game in ``season``.

    Raises:
        RuntimeError: If the schedule cannot be fetched.
        pydantic.ValidationError: If the schedule payload has an unexpected shape.
    """
    payload = fetch_json(schedule_url(season))
    if payload is None:
        raise RuntimeError(f"schedule fetch failed for {season}")
    return schedule_frame(ScheduleResponse.model_validate(payload), season)


def _flagged_starter(team: BoxscoreTeam) -> StartingPitcher | None:
    for player_key, player in team.players.items():
        if player.game_status.is_starter is True and player.stats.pitching is not None:
            return StartingPitcher(
                player_id=player_key[2:],
                name=player.person.full_name,
                pitching=player.stats.pitching,
            )
    return None


def _longest_outing(team: BoxscoreTeam) -> StartingPitcher | None:
    """The pitcher with the most innings; ties keep the API's player order (stable sort)."""
    outings: list[tuple[float, StartingPitcher]] = []
    for player_key, player in team.players.items():
        pitching = player.stats.pitching
        if (
            player.position.code not in ("1", "P")
            or pitching is None
            or not pitching.innings_pitched
        ):
            continue
        try:
            innings = float(pitching.innings_pitched)
        except ValueError:
            continue
        starter = StartingPitcher(
            player_id=player_key[2:], name=player.person.full_name, pitching=pitching
        )
        outings.append((innings, starter))
    if not outings:
        return None
    outings.sort(reverse=True, key=lambda outing: outing[0])
    return outings[0][1]


def _first_listed_pitcher(team: BoxscoreTeam) -> StartingPitcher | None:
    if not team.pitchers or f"ID{team.pitchers[0]}" not in team.players:
        return None
    player = team.players[f"ID{team.pitchers[0]}"]
    return StartingPitcher(
        player_id=str(team.pitchers[0]),
        name=player.person.full_name,
        pitching=player.stats.pitching or PitchingLine(),
    )


def identify_starter(team: BoxscoreTeam) -> StartingPitcher:
    """A side's starting pitcher, by the first strategy that finds one.

    1. a player flagged ``isStarter`` who has a pitching line;
    2. the pitcher with the most innings pitched;
    3. the first pitcher in the team's appearance list.
    """
    return (
        _flagged_starter(team) or _longest_outing(team) or _first_listed_pitcher(team) or NO_STARTER
    )


STARTER_LINE_FIELDS: Final[dict[str, str]] = {
    "IP": "innings_pitched",
    "H": "hits",
    "R": "runs",
    "ER": "earned_runs",
    "BB": "base_on_balls",
    "K": "strike_outs",
    "HR": "home_runs",
    "PC": "number_of_pitches",
    "STR": "strikes",
}
TEAM_BATTING_FIELDS: Final[dict[str, str]] = {
    "AB": "at_bats",
    "R": "runs",
    "H": "hits",
    "K": "strike_outs",
    "BB": "base_on_balls",
    "2B": "doubles",
    "3B": "triples",
    "HR": "home_runs",
}
TEAM_PITCHING_FIELDS: Final[dict[str, str]] = {
    "H": "hits",
    "BB": "base_on_balls",
    "K": "strike_outs",
    "HR": "home_runs",
    "IP": "innings_pitched",
}
"""Bronze column suffix -> payload field, for each block of a side's box-score columns."""


def _side_columns(side: str, team: BoxscoreTeam) -> BoxscoreRecord:
    starter = identify_starter(team)
    starter_line = starter.pitching.model_dump()
    batting_line = team.team_stats.batting.model_dump()
    pitching_line = team.team_stats.pitching.model_dump()
    columns: BoxscoreRecord = {f"{side}SP_ID": starter.player_id, f"{side}SP_name": starter.name}
    columns.update(
        {f"{side}SP_{suffix}": starter_line[field] for suffix, field in STARTER_LINE_FIELDS.items()}
    )
    columns.update(
        {
            f"{side}Batting{suffix}": batting_line[field]
            for suffix, field in TEAM_BATTING_FIELDS.items()
        }
    )
    columns.update(
        {
            f"{side}Pitching{suffix}": pitching_line[field]
            for suffix, field in TEAM_PITCHING_FIELDS.items()
        }
    )
    return columns


def boxscore_record(
    game_pk: int, boxscore: BoxscoreResponse, linescore: LinescoreResponse
) -> BoxscoreRecord:
    """Flatten one game's boxscore and linescore into a ``bronze.mlb_boxscore`` row."""
    record: BoxscoreRecord = {
        "gamePk": game_pk,
        "awayID": boxscore.teams.away.team.id,
        "homeID": boxscore.teams.home.team.id,
        "away_score": linescore.teams.away.runs,
        "home_score": linescore.teams.home.runs,
    }
    record.update(_side_columns("away", boxscore.teams.away))
    record.update(_side_columns("home", boxscore.teams.home))
    return record


def fetch_boxscore(game_pk: int) -> BoxscoreRecord | None:
    """The flat boxscore row for one game, or ``None`` if it cannot be fetched or parsed."""
    boxscore_payload = fetch_json(GAME_URL.format(game_pk=game_pk, endpoint="boxscore"))
    linescore_payload = fetch_json(GAME_URL.format(game_pk=game_pk, endpoint="linescore"))
    if boxscore_payload is None or linescore_payload is None:
        return None
    try:
        boxscore = BoxscoreResponse.model_validate(boxscore_payload)
        linescore = LinescoreResponse.model_validate(linescore_payload)
    except ValidationError as error:
        first_problem = error.errors(include_input=False, include_url=False)[0]
        logger.warning(
            "  game %s: unexpected boxscore payload at %s (%s)",
            game_pk,
            ".".join(str(part) for part in first_problem["loc"]),
            first_problem["msg"],
        )
        return None
    return boxscore_record(game_pk, boxscore, linescore)


def _fetch_boxscores(game_pks: list[int], season: int, max_workers: int) -> pd.DataFrame:
    records: list[BoxscoreRecord] = []
    failed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(fetch_boxscore, game_pk) for game_pk in game_pks]
        for completed, future in enumerate(as_completed(futures), 1):
            record = future.result()
            if record:
                records.append(record)
            else:
                failed += 1
            if completed % PROGRESS_EVERY_GAMES == 0:
                logger.info("  %s: %s/%s boxscores", season, completed, len(futures))
    logger.info("  %s: %s boxscores fetched, %s failed", season, len(records), failed)
    return pd.DataFrame(records)


def fetch_seasons(seasons: list[int], max_workers: int = DEFAULT_WORKERS) -> pd.DataFrame:
    """Schedule plus boxscore for every Final regular-season game in ``seasons``."""
    season_frames: list[pd.DataFrame] = []
    for season in seasons:
        schedule = fetch_schedule(season)
        logger.info("%s: %s scheduled Final regular-season games", season, len(schedule))
        boxscores = _fetch_boxscores(
            [int(game_pk) for game_pk in schedule["game_id"]], season, max_workers
        )
        season_frames.append(
            schedule.merge(boxscores, left_on="game_id", right_on="gamePk", how="inner")
        )
    games = pd.concat(season_frames, ignore_index=True)
    # column aliases carried by bronze.mlb_boxscore since its CSV origin
    games["season_x"] = games["season"]
    games["season_y"] = games["season"]
    games["game_pk"] = games["game_id"]
    return games.drop(columns=["season"])


# ---------------------------------------------------------------------------
# Warehouse load
# ---------------------------------------------------------------------------
def _insert_unseen_games(
    connection: duckdb.DuckDBPyConnection, fetched_columns: pd.Index[str]
) -> int:
    """Append registered ``_mlb_new`` rows whose ``game_pk`` is new, aligned to the table schema."""
    table_columns = [
        row[0] for row in connection.execute("DESCRIBE bronze.mlb_boxscore").fetchall()
    ]
    projection = ", ".join(
        f'"{column}"' if column in fetched_columns else f'NULL AS "{column}"'
        for column in table_columns
    )
    rows_before = count_rows(connection, "bronze.mlb_boxscore")
    connection.execute(f"""
        INSERT INTO bronze.mlb_boxscore
        SELECT {projection} FROM _mlb_new
        WHERE game_pk NOT IN (SELECT game_pk FROM bronze.mlb_boxscore)
    """)
    return count_rows(connection, "bronze.mlb_boxscore") - rows_before


def load_into(
    connection: duckdb.DuckDBPyConnection, new_games: pd.DataFrame, replace: bool = False
) -> int:
    """Upsert fetched games into ``bronze.mlb_boxscore`` and return the rows inserted.

    Idempotent: games whose ``game_pk`` is already stored are skipped. The build is
    recorded only when rows were written, so a no-op run leaves downstream tables fresh.
    """
    connection.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    table_present = table_exists(connection, "bronze", "mlb_boxscore")
    connection.register("_mlb_new", new_games)
    try:
        if replace or not table_present:
            connection.execute(
                "CREATE OR REPLACE TABLE bronze.mlb_boxscore AS SELECT * FROM _mlb_new"
            )
            inserted = len(new_games)
        else:
            inserted = _insert_unseen_games(connection, new_games.columns)
    finally:
        connection.unregister("_mlb_new")
    record_ingest(connection, "mlb_api", f"fetch_mlb_games ({len(new_games)} fetched)", inserted)
    if inserted:
        record_build(connection, BOXSCORE_BUILD)
    return inserted


def load_to_warehouse(new_games: pd.DataFrame, replace: bool = False) -> int:
    """Open the warehouse and :func:`load_into` it."""
    with connect() as connection:
        return load_into(connection, new_games, replace=replace)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Fetch MLB Stats API game rows into the warehouse")
    parser.add_argument("--seasons", type=int, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    arguments = parser.parse_args(argv)

    new_games = fetch_seasons(arguments.seasons, max_workers=arguments.workers)
    print(f"\nfetched {len(new_games)} games across {arguments.seasons}")
    inserted = load_to_warehouse(new_games)
    print(
        f"bronze.mlb_boxscore: inserted {inserted} new games "
        f"({len(new_games) - inserted} already present)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
