"""Fetch MLB Stats API schedule and boxscore rows into ``bronze.mlb_boxscore``.

For every official regular-season game (``Final`` or ``Completed Early``) in the requested
seasons this pulls the team batting and pitching lines, the final score and both starting
pitchers' lines — the box-score facts the feature pipeline consumes. Loading is idempotent: games already in
the warehouse are skipped.

Each raw boxscore response is cached, gzipped, in ``data/raw/mlb_boxscore/`` and shared with
:mod:`src.mlb.mlb_lineups`, so a game is requested once. The final score is the sides' batting
runs, which equalled the linescore's in all 24,295 games stored before 2026-12-08.

    python -m src.mlb.fetch_mlb_games --seasons 2016 2017 2018 2019

API payloads are validated by the Pydantic models below (unknown fields ignored, types
strict), so a changed or truncated response surfaces as a skipped game with a logged
reason instead of a silently wrong row.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Final, TypeAlias

import duckdb
import pandas as pd
import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic.alias_generators import to_camel

from src.core.config import get_logger, get_settings
from src.core.http_client import RetryPolicy, with_retries
from src.core.sql_helpers import count_rows, table_exists
from src.mlb.mlb_api import OFFICIAL_GAME_STATES, SCHEDULE_URL
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, record_build, record_ingest

logger = get_logger(__name__)

GAME_URL: Final[str] = "https://statsapi.mlb.com/api/v1/game/{game_pk}/{endpoint}"
"""One game's endpoint (``boxscore``...)."""
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=3, first_wait_seconds=1.0, growth="exponential"
)
"""Three tries, waiting 1 and then 2 seconds."""
REQUEST_TIMEOUT_SECONDS: Final[int] = 15
DEFAULT_WORKERS: Final[int] = 6
"""Parallel boxscore requests: few on purpose, because a history load is a bulk pull."""
PROGRESS_EVERY_GAMES: Final[int] = 500
"""Log progress after this many boxscores."""

BronzeValue: TypeAlias = str | int | None
"""A raw box-score value as received from the API (text, integer or missing)."""
BoxscoreRecord: TypeAlias = dict[str, BronzeValue]
"""One flat ``bronze.mlb_boxscore`` row keyed by column name (``homeSP_IP``, …)."""

BOXSCORE_BUILD: Final[TableBuild] = TableBuild(
    table="bronze.mlb_boxscore",
    layer="bronze",
    sources=("src/mlb/fetch_mlb_games.py",),
    builder="python -m src.mlb.fetch_mlb_games --seasons <seasons>",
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
        """Whether the game is a completed regular-season game.

        ``"Completed Early"`` games (stopped by rain or wet grounds after they became
        official) count: their results stand and their pitches are in Statcast. Dropping
        them lost 51 games in 2016-2025.
        """
        return self.status.detailed_state in OFFICIAL_GAME_STATES and self.game_type == "R"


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
    games_started: int | None = None
    """1 for the pitcher credited with the game start (only on player lines)."""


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


class BoxscorePlayer(StatsApiModel):
    """A player entry in a team's boxscore."""

    person: PlayerPerson = PlayerPerson()
    stats: PlayerStats = PlayerStats()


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
    """GET ``url`` and decode its JSON, retrying as :data:`RETRY_POLICY` says.

    Returns:
        The decoded body, or ``None`` when every attempt failed (the failure is logged).
    """

    def get_json(_attempt: int) -> object:
        response = _session().get(url, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        payload: object = response.json()
        return payload

    try:
        return with_retries(get_json, RETRY_POLICY, (requests.RequestException, ValueError))
    except (requests.RequestException, ValueError) as error:
        logger.warning("  giving up on %s: %s", url, error)
        return None


# ---------------------------------------------------------------------------
# Schedule and boxscores
# ---------------------------------------------------------------------------
def schedule_url(season: int) -> str:
    """Schedule request for every MLB game in ``season``."""
    return f"{SCHEDULE_URL}?sportId=1&startDate={season}-01-01&endDate={season}-12-31"


SCHEDULE_COLUMNS: Final[list[str]] = [
    "game_id", "game_date", "away_id", "home_id", "away_name", "home_name", "season",
]  # fmt: skip


def schedule_frame(schedule: ScheduleResponse, season: int) -> pd.DataFrame:
    """One row per Final regular-season game.

    A game suspended and resumed on a later day is listed under both dates; it is kept
    once, under the date it started (the dates arrive in order).
    """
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
    return (
        pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)
        .drop_duplicates(subset="game_id", keep="first")
        .reset_index(drop=True)
    )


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


def _appearance(team: BoxscoreTeam, pitcher_id: int) -> StartingPitcher:
    player = team.players[f"ID{pitcher_id}"]
    return StartingPitcher(
        player_id=str(pitcher_id),
        name=player.person.full_name,
        pitching=player.stats.pitching or PitchingLine(),
    )


def identify_starter(team: BoxscoreTeam) -> StartingPitcher:
    """A side's starting pitcher: the one credited with the game start.

    The pitcher whose line has ``gamesStarted == 1`` (first in appearance order if more
    than one), else the first pitcher to appear. Never the longest outing: that swaps in
    the reliever whenever a starter is knocked out early, which ties the starter's
    identity to the game's outcome. The API does not send ``isStarter`` for pitchers.
    """
    for pitcher_id in team.pitchers:
        player = team.players.get(f"ID{pitcher_id}")
        if player and player.stats.pitching and player.stats.pitching.games_started == 1:
            return _appearance(team, pitcher_id)
    if team.pitchers and f"ID{team.pitchers[0]}" in team.players:
        return _appearance(team, team.pitchers[0])
    return NO_STARTER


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


def boxscore_record(game_pk: int, boxscore: BoxscoreResponse) -> BoxscoreRecord:
    """Flatten one game's boxscore into a ``bronze.mlb_boxscore`` row."""
    record: BoxscoreRecord = {
        "gamePk": game_pk,
        "awayID": boxscore.teams.away.team.id,
        "homeID": boxscore.teams.home.team.id,
        "away_score": boxscore.teams.away.team_stats.batting.runs,
        "home_score": boxscore.teams.home.team_stats.batting.runs,
    }
    record.update(_side_columns("away", boxscore.teams.away))
    record.update(_side_columns("home", boxscore.teams.home))
    return record


def was_played(boxscore: BoxscoreResponse) -> bool:
    """Whether anyone batted.

    The schedule lists 35 games of 2000 as ``Final`` that never happened: no score and no
    at-bats. Stored, each would read as a 0-0 tie.
    """
    return any(
        side.team_stats.batting.at_bats for side in (boxscore.teams.away, boxscore.teams.home)
    )


def boxscore_cache_path(game_pk: int) -> Path:
    """Where one game's raw boxscore response is kept."""
    return get_settings().paths.data_dir / "raw" / "mlb_boxscore" / f"{game_pk}.json.gz"


def fetch_boxscore_payload(game_pk: int) -> object | None:
    """One game's boxscore response: from the cache, else requested once and cached.

    A response without the expected shape is returned but not cached, so it is asked for again.

    Returns:
        The decoded body, or ``None`` when it could not be fetched.
    """
    path = boxscore_cache_path(game_pk)
    if path.exists():
        cached: object = json.loads(gzip.decompress(path.read_bytes()))
        return cached
    payload = fetch_json(GAME_URL.format(game_pk=game_pk, endpoint="boxscore"))
    if payload is None:
        return None
    try:
        BoxscoreResponse.model_validate(payload)
    except ValidationError:
        return payload
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{threading.get_ident()}.part")
    partial.write_bytes(gzip.compress(json.dumps(payload).encode()))
    partial.replace(path)
    return payload


def fetch_boxscore(game_pk: int) -> BoxscoreRecord | None:
    """The flat boxscore row for one game, or ``None`` if it cannot be fetched or parsed."""
    payload = fetch_boxscore_payload(game_pk)
    if payload is None:
        return None
    try:
        boxscore = BoxscoreResponse.model_validate(payload)
    except ValidationError as error:
        first_problem = error.errors(include_input=False, include_url=False)[0]
        logger.warning(
            "  game %s: unexpected boxscore payload at %s (%s)",
            game_pk,
            ".".join(str(part) for part in first_problem["loc"]),
            first_problem["msg"],
        )
        return None
    if not was_played(boxscore):
        logger.warning("  game %s: listed as final but never played; skipped", game_pk)
        return None
    return boxscore_record(game_pk, boxscore)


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


def fetch_seasons(
    seasons: list[int],
    max_workers: int = DEFAULT_WORKERS,
    known_game_pks: frozenset[int] = frozenset(),
) -> pd.DataFrame:
    """Schedule plus boxscore for every official regular-season game in ``seasons``.

    Games in ``known_game_pks`` (already stored) are left out before any boxscore is
    requested, so topping up a season costs one schedule call plus its new games.
    """
    season_frames: list[pd.DataFrame] = []
    for season in seasons:
        schedule = fetch_schedule(season)
        new = ~schedule["game_id"].astype(int).isin(known_game_pks)
        logger.info(
            "%s: %s official regular-season games, %s not yet stored",
            season,
            len(schedule),
            int(new.sum()),
        )
        schedule = schedule[new]
        if schedule.empty:
            continue
        boxscores = _fetch_boxscores(
            [int(game_pk) for game_pk in schedule["game_id"]], season, max_workers
        )
        season_frames.append(
            schedule.merge(boxscores, left_on="game_id", right_on="gamePk", how="inner")
        )
    if not season_frames:
        return pd.DataFrame()
    games = pd.concat(season_frames, ignore_index=True)
    # column aliases carried by bronze.mlb_boxscore since its CSV origin (season_y and the
    # legacy per-team Statcast block were dropped 2026-10-18; season_x is the model's season)
    games["season_x"] = games["season"]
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


def stored_game_pks() -> frozenset[int]:
    """``game_pk`` of every game already in ``bronze.mlb_boxscore`` (empty when absent)."""
    with connect(read_only=True) as connection:
        if not table_exists(connection, "bronze", "mlb_boxscore"):
            return frozenset()
        rows = connection.execute("SELECT DISTINCT game_pk FROM bronze.mlb_boxscore").fetchall()
    return frozenset(int(row[0]) for row in rows)


def load_to_warehouse(new_games: pd.DataFrame, replace: bool = False) -> int:
    """Open the warehouse and :func:`load_into` it."""
    with connect() as connection:
        return load_into(connection, new_games, replace=replace)


def main(argv: list[str] | None = None) -> int:
    """Fetch ``--seasons`` from the MLB Stats API into ``bronze.mlb_boxscore``.

    Each official regular-season game's schedule row and box score.
    """
    parser = argparse.ArgumentParser(description="Fetch MLB Stats API game rows into the warehouse")
    parser.add_argument("--seasons", type=int, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    arguments = parser.parse_args(argv)

    new_games = fetch_seasons(
        arguments.seasons, max_workers=arguments.workers, known_game_pks=stored_game_pks()
    )
    print(f"\nfetched {len(new_games)} games across {arguments.seasons}")
    if new_games.empty:
        print("bronze.mlb_boxscore: nothing new to insert")
        return 0
    inserted = load_to_warehouse(new_games)
    print(
        f"bronze.mlb_boxscore: inserted {inserted} new games "
        f"({len(new_games) - inserted} already present)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
