"""What the daily update downloads that the ordinary loaders do not refresh on their own.

In plain words: downloads the finished games the database does not have yet.

``statcast_download`` skips a window file that already exists and ``fetch_schedule_info`` and
``savant_leaderboards`` never ask again for a cached season, so a season in progress would stop
growing. This module finds the games the warehouse does not hold, downloads their pitches into one
landing file per day, and refetches the current season's caches. It reads MLB's Stats API and
Baseball Savant only; it never asks the Odds API.

    python -m src.warehouse.daily_fetch season-caches --season 2026
    python -m src.warehouse.daily_fetch first-pitch
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Final

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.core.config import get_logger
from src.mlb import fetch_mlb_games, fetch_schedule_info
from src.odds.odds_api import close
from src.statcast import savant_leaderboards, statcast_download
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

SAVANT_LAG_DAYS: Final[int] = 3
"""A game this recent must be complete on Savant; an older gap is Savant's and is accepted."""


class FinishedGame(BaseModel):
    """A completed regular-season game as the MLB schedule lists it."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    game_pk: int
    first_day: dt.date
    last_day: dt.date
    """Later than :attr:`first_day` for a suspended game finished on another day."""
    home_score: int
    away_score: int


class _Side(BaseModel):
    """One team's line in a schedule entry (no score before the game is played)."""

    score: int | None = None


class _Teams(BaseModel):
    home: _Side
    away: _Side


class _Entry(BaseModel):
    game_pk: int = Field(validation_alias="gamePk")
    teams: _Teams


class _Day(BaseModel):
    date: dt.date
    games: list[_Entry] = []


class _Scores(BaseModel):
    """The schedule's dates and scores; the other fields of the response are ignored."""

    dates: list[_Day] = []


def finished_games(payload: object) -> list[FinishedGame]:
    """Every completed regular-season game in a schedule response (empty before Opening Day)."""
    statuses = fetch_mlb_games.ScheduleResponse.model_validate(payload)
    finished = {
        game.game_pk
        for day in statuses.dates
        for game in day.games
        if game.is_final_regular_season()
    }
    games: dict[int, FinishedGame] = {}
    for day in _Scores.model_validate(payload).dates:
        for entry in day.games:
            home, away = entry.teams.home.score, entry.teams.away.score
            if entry.game_pk not in finished or home is None or away is None:
                continue
            known = games.get(entry.game_pk)
            games[entry.game_pk] = FinishedGame(
                game_pk=entry.game_pk,
                first_day=min(day.date, known.first_day) if known else day.date,
                last_day=max(day.date, known.last_day) if known else day.date,
                home_score=home,
                away_score=away,
            )
    return list(games.values())


def new_games(season: int, stored: Collection[int]) -> list[FinishedGame]:
    """The season's completed games that ``stored`` does not hold.

    Raises:
        RuntimeError: If the schedule cannot be fetched.
    """
    payload = fetch_mlb_games.fetch_json(fetch_mlb_games.schedule_url(season))
    if payload is None:
        raise RuntimeError(f"schedule fetch failed for {season}")
    return [game for game in finished_games(payload) if game.game_pk not in stored]


def fetch_pitches(games: Sequence[FinishedGame]) -> pd.DataFrame:
    """Savant's pitches for ``games``, one request per day they were played."""
    days = sorted({day for game in games for day in (game.first_day, game.last_day)})
    wanted = {game.game_pk for game in games}
    frames: list[pd.DataFrame] = []
    for day in days:
        request = statcast_download.StatcastDownloadRequest(start_year=day.year, end_year=day.year)
        pitches = statcast_download.fetch_statcast_window(day, day, request)
        if not pitches.empty:
            frames.append(pitches[pitches["game_pk"].isin(wanted)])
        time.sleep(statcast_download.SECONDS_BETWEEN_REQUESTS)
    if not frames:
        return pd.DataFrame(columns=["game_pk", "game_date", "post_home_score", "post_away_score"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["game_pk", "at_bat_number", "pitch_number"]
    )


def incomplete_games(
    games: Sequence[FinishedGame], pitches: pd.DataFrame, today: dt.date
) -> list[int]:
    """Recent games whose pitches have not all arrived: the last score differs from the final."""
    reached = pitches.groupby("game_pk")[["post_home_score", "post_away_score"]].max()
    scores = dict(zip(reached.index, reached.itertuples(index=False, name=None), strict=True))
    cutoff = today - dt.timedelta(days=SAVANT_LAG_DAYS)
    return [
        game.game_pk
        for game in games
        if game.last_day >= cutoff
        and scores.get(game.game_pk) != (game.home_score, game.away_score)
    ]


def write_day_files(pitches: pd.DataFrame, landing_dir: Path, loaded: dt.date) -> list[Path]:
    """One landing CSV per game date, where the bronze step picks them up.

    The load date is in the name, so a suspended game finished weeks later does not overwrite the
    file its first day already has.
    """
    landing_dir.mkdir(parents=True, exist_ok=True)
    dated = pitches.assign(game_date=pd.to_datetime(pitches["game_date"]).dt.date)
    paths: list[Path] = []
    for day in sorted(dated["game_date"].unique()):
        window = statcast_download.chunk_file_path(landing_dir, day, day)
        path = window.with_name(f"{window.stem}_loaded{loaded:%Y%m%d}.csv")
        dated[dated["game_date"] == day].to_csv(path, index=False)
        paths.append(path)
    return paths


def refresh_season_caches(season: int) -> None:
    """Refetch ``season``'s schedule details and Savant boards into their raw caches."""
    schedule_path = fetch_schedule_info.cache_dir() / f"{season}.json"
    schedule_path.write_text(json.dumps(fetch_schedule_info.fetch_season(season)))
    for board in savant_leaderboards.BOARDS:
        if season not in board.seasons:
            continue
        time.sleep(savant_leaderboards.PAUSE_SECONDS)
        text = savant_leaderboards.fetch_text(board.url(season))
        savant_leaderboards.parse(board, text, season)  # a changed file caches nothing
        (savant_leaderboards.cache_dir() / f"{board.name}_{season}.csv").write_text(text)
        logger.info("refreshed the %d %s leaderboard", season, board.name)


def refresh_first_pitch() -> None:
    """Refresh ``bronze.mlb_first_pitch``, which finds the games finished on a later day."""
    frame = close.fetch_first_pitch()
    with connect() as connection:
        close.write_first_pitch(connection, frame)


def main(argv: list[str] | None = None) -> int:
    """Run one of the two refreshes the daily update calls as a step."""
    parser = argparse.ArgumentParser(description="Refresh what the daily update's loaders skip")
    parser.add_argument("what", choices=["season-caches", "first-pitch"])
    parser.add_argument("--season", type=int)
    arguments = parser.parse_args(argv)
    if arguments.what == "first-pitch":
        refresh_first_pitch()
    elif arguments.season is None:
        parser.error("season-caches needs --season")
    else:
        refresh_season_caches(arguments.season)
    return 0


if __name__ == "__main__":
    sys.exit(main())
