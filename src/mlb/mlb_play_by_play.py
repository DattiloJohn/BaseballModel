"""Play-by-play from the MLB Stats API: every plate appearance, event, runner move and credit.

One request per game (``/api/v1/game/{game_pk}/playByPlay``) for every game in ``silver.games``
(2000-2026; 2020 added 2026-12-22). Each response is cached as it was sent, gzipped, under
``data/raw/mlb_play_by_play/{season}/{game_pk}.json.gz`` (about 90 KB a game). A cached game is
never requested again, and the tables are built from the cache alone, so a rebuild makes no
request. A file is written under a temporary name and renamed only once it is complete, so a run
that is stopped never leaves a partial file. A response without plays is not cached, so the next
run asks for that game again.

**Terms.** Every response carries MLB Advanced Media's notice, which limits use to
individual, non-commercial, non-bulk purposes. The user chose to download the full history
anyway (2026-12-03), as they did for the Savant boards. Keep the pull polite: a few workers, and
no game asked for twice.

Four bronze tables, written by a full rebuild from the cache:

``bronze.mlb_pbp_plays``    one row per plate appearance (``game_pk, at_bat_index``): inning,
                            batter, pitcher, hands, result, the score and count after it.
``bronze.mlb_pbp_events``   one row per event inside a plate appearance
                            (``game_pk, at_bat_index, event_index``): pitches, and what happens
                            between them: pickoffs, steals, substitutions, mound visits, timer
                            violations. Pitch tracking (``pitchData``/``hitData``) is left out:
                            Statcast (``silver.pitches``) is the source of truth for it.
``bronze.mlb_pbp_runners``  one row per runner movement (``game_pk, at_bat_index, runner_index``):
                            start and end base, where he was put out, why he moved, whether a run
                            was earned and the pitcher it is charged to. A runner can move more
                            than once in one plate appearance (a wild pitch, then a hit).
``bronze.mlb_pbp_credits``  one row per fielding credit on a runner movement
                            (``game_pk, at_bat_index, runner_index, credit_index``).

``at_bat_index`` counts from 0, so ``at_bat_index + 1`` is Statcast's ``at_bat_number``
(checked by the gates). Times are UTC instants (``TIMESTAMPTZ``). The values are as the API sent
them: nothing is derived or corrected.

Leakage (README §4): these are facts about the game being played. A feature may use them only
from earlier games.

CLI
---
    python -m src.mlb.mlb_play_by_play --download --seasons 2024 2025   # cache games not cached
    python -m src.mlb.mlb_play_by_play --build                          # tables + quality gates
                                                                        # (always every season)
    python -m src.mlb.mlb_play_by_play --report                         # the gates (read-only)
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Final, TypeAlias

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
    record_ingest,
    require_stored_seasons,
)

logger = get_logger(__name__)

PLAY_BY_PLAY_URL: Final[str] = "https://statsapi.mlb.com/api/v1/game/{game_pk}/playByPlay"
SEASONS: Final[tuple[int, ...]] = tuple(range(2000, 2027))
"""Seasons with cached play-by-play."""
SOURCES: Final[tuple[str, ...]] = (
    "src/mlb/mlb_play_by_play.py",
    "src/core/sql_helpers.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.mlb.mlb_play_by_play --build"
DEFAULT_WORKERS: Final[int] = 6
"""Parallel requests: few on purpose (a bulk pull, see the module's note on terms)."""
REQUEST_TIMEOUT_SECONDS: Final[int] = 30
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=4, first_wait_seconds=2.0, growth="exponential"
)
"""Four tries, waiting 2, 4 and 8 seconds."""
PROGRESS_EVERY_GAMES: Final[int] = 250

JsonObject: TypeAlias = Mapping[str, Any]
Row: TypeAlias = dict[str, Any]
Fetcher: TypeAlias = Callable[[int], bytes]
"""Returns one game's raw response body."""


# ---------------------------------------------------------------------------
# Table layout
# ---------------------------------------------------------------------------
class Column(BaseModel):
    """A table column and where its value is in the API's JSON (``path`` from the object)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    path: tuple[str, ...]
    sql_type: str


class TableLayout(BaseModel):
    """A bronze table: its key columns (set by the parser) and its JSON-sourced columns."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    keys: tuple[Column, ...]
    columns: tuple[Column, ...]

    @property
    def stage(self) -> str:
        """Name of the temporary table the seasons are collected in."""
        return "_stage_" + self.table.split(".", 1)[1]

    def build(self) -> TableBuild:
        """What :func:`materialize_table` records for this table."""
        return TableBuild(
            table=self.table, layer="bronze", sources=SOURCES, builder=BUILDER_COMMAND
        )


def _column(name: str, sql_type: str, *path: str) -> Column:
    return Column(name=name, path=path, sql_type=sql_type)


def _key(name: str, sql_type: str) -> Column:
    return Column(name=name, path=(), sql_type=sql_type)


GAME_KEYS: Final[tuple[Column, ...]] = (
    _key("game_pk", "BIGINT"),
    _key("season", "SMALLINT"),
    _key("at_bat_index", "SMALLINT"),
)

PLAYS: Final[TableLayout] = TableLayout(
    table="bronze.mlb_pbp_plays",
    keys=GAME_KEYS,
    columns=(
        _column("inning", "SMALLINT", "about", "inning"),
        _column("half_inning", "VARCHAR", "about", "halfInning"),
        _column("is_top_inning", "BOOLEAN", "about", "isTopInning"),
        _column("batter_id", "BIGINT", "matchup", "batter", "id"),
        _column("batter_name", "VARCHAR", "matchup", "batter", "fullName"),
        _column("bat_side", "VARCHAR", "matchup", "batSide", "code"),
        _column("pitcher_id", "BIGINT", "matchup", "pitcher", "id"),
        _column("pitcher_name", "VARCHAR", "matchup", "pitcher", "fullName"),
        _column("pitch_hand", "VARCHAR", "matchup", "pitchHand", "code"),
        _column("men_on_base", "VARCHAR", "matchup", "splits", "menOnBase"),
        _column("result_type", "VARCHAR", "result", "type"),
        _column("event", "VARCHAR", "result", "event"),
        _column("event_type", "VARCHAR", "result", "eventType"),
        _column("description", "VARCHAR", "result", "description"),
        _column("rbi", "SMALLINT", "result", "rbi"),
        _column("away_score", "SMALLINT", "result", "awayScore"),
        _column("home_score", "SMALLINT", "result", "homeScore"),
        _column("is_out", "BOOLEAN", "result", "isOut"),
        _column("balls", "SMALLINT", "count", "balls"),
        _column("strikes", "SMALLINT", "count", "strikes"),
        _column("outs", "SMALLINT", "count", "outs"),
        _column("is_complete", "BOOLEAN", "about", "isComplete"),
        _column("is_scoring_play", "BOOLEAN", "about", "isScoringPlay"),
        _column("has_review", "BOOLEAN", "about", "hasReview"),
        _column("has_out", "BOOLEAN", "about", "hasOut"),
        _column("start_time", "TIMESTAMPTZ", "about", "startTime"),
        _column("end_time", "TIMESTAMPTZ", "about", "endTime"),
    ),
)

EVENTS: Final[TableLayout] = TableLayout(
    table="bronze.mlb_pbp_events",
    keys=(*GAME_KEYS, _key("event_index", "SMALLINT")),
    columns=(
        _column("event_kind", "VARCHAR", "type"),
        _column("is_pitch", "BOOLEAN", "isPitch"),
        _column("pitch_number", "SMALLINT", "pitchNumber"),
        _column("play_id", "VARCHAR", "playId"),
        _column("action_play_id", "VARCHAR", "actionPlayId"),
        _column("code", "VARCHAR", "details", "code"),
        _column("description", "VARCHAR", "details", "description"),
        _column("event", "VARCHAR", "details", "event"),
        _column("event_type", "VARCHAR", "details", "eventType"),
        _column("pitch_type", "VARCHAR", "details", "type", "code"),
        _column("is_in_play", "BOOLEAN", "details", "isInPlay"),
        _column("is_strike", "BOOLEAN", "details", "isStrike"),
        _column("is_ball", "BOOLEAN", "details", "isBall"),
        _column("is_out", "BOOLEAN", "details", "isOut"),
        _column("has_review", "BOOLEAN", "details", "hasReview"),
        _column("is_scoring_play", "BOOLEAN", "details", "isScoringPlay"),
        _column("away_score", "SMALLINT", "details", "awayScore"),
        _column("home_score", "SMALLINT", "details", "homeScore"),
        _column("runner_going", "BOOLEAN", "details", "runnerGoing"),
        _column("from_catcher", "BOOLEAN", "details", "fromCatcher"),
        _column("disengagement_num", "SMALLINT", "details", "disengagementNum"),
        _column("violation_type", "VARCHAR", "details", "violation", "type"),
        _column("violation_player_id", "BIGINT", "details", "violation", "player", "id"),
        _column("balls", "SMALLINT", "count", "balls"),
        _column("strikes", "SMALLINT", "count", "strikes"),
        _column("outs", "SMALLINT", "count", "outs"),
        _column("player_id", "BIGINT", "player", "id"),
        _column("position_code", "VARCHAR", "position", "code"),
        _column("batting_order", "VARCHAR", "battingOrder"),
        _column("replaced_player_id", "BIGINT", "replacedPlayer", "id"),
        _column("is_substitution", "BOOLEAN", "isSubstitution"),
        _column("is_base_running_play", "BOOLEAN", "isBaseRunningPlay"),
        _column("start_time", "TIMESTAMPTZ", "startTime"),
        _column("end_time", "TIMESTAMPTZ", "endTime"),
    ),
)

RUNNERS: Final[TableLayout] = TableLayout(
    table="bronze.mlb_pbp_runners",
    keys=(*GAME_KEYS, _key("runner_index", "SMALLINT")),
    columns=(
        _column("runner_id", "BIGINT", "details", "runner", "id"),
        _column("runner_name", "VARCHAR", "details", "runner", "fullName"),
        _column("origin_base", "VARCHAR", "movement", "originBase"),
        _column("start_base", "VARCHAR", "movement", "start"),
        _column("end_base", "VARCHAR", "movement", "end"),
        _column("out_base", "VARCHAR", "movement", "outBase"),
        _column("is_out", "BOOLEAN", "movement", "isOut"),
        _column("out_number", "SMALLINT", "movement", "outNumber"),
        _column("event", "VARCHAR", "details", "event"),
        _column("event_type", "VARCHAR", "details", "eventType"),
        _column("movement_reason", "VARCHAR", "details", "movementReason"),
        _column("responsible_pitcher_id", "BIGINT", "details", "responsiblePitcher", "id"),
        _column("is_scoring_event", "BOOLEAN", "details", "isScoringEvent"),
        _column("rbi", "BOOLEAN", "details", "rbi"),
        _column("earned", "BOOLEAN", "details", "earned"),
        _column("team_unearned", "BOOLEAN", "details", "teamUnearned"),
        _column("play_index", "SMALLINT", "details", "playIndex"),
    ),
)

CREDITS: Final[TableLayout] = TableLayout(
    table="bronze.mlb_pbp_credits",
    keys=(*GAME_KEYS, _key("runner_index", "SMALLINT"), _key("credit_index", "SMALLINT")),
    columns=(
        _column("player_id", "BIGINT", "player", "id"),
        _column("position_code", "VARCHAR", "position", "code"),
        _column("credit", "VARCHAR", "credit"),
    ),
)

LAYOUTS: Final[tuple[TableLayout, ...]] = (PLAYS, EVENTS, RUNNERS, CREDITS)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _get(value: Any, path: Sequence[str]) -> Any:
    """``value[path[0]][path[1]]...``, or None as soon as a level is missing."""
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _row(layout: TableLayout, keys: Sequence[int], source: JsonObject) -> Row:
    row: Row = {key.name: value for key, value in zip(layout.keys, keys, strict=True)}
    row.update({column.name: _get(source, column.path) for column in layout.columns})
    return row


def _objects(value: Any) -> list[JsonObject]:
    """The JSON objects of a list (an absent or malformed list reads as empty)."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


class ParsedGame(BaseModel):
    """One game's rows for each table, keyed by table name."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: dict[str, list[Row]]


def plays_of(payload: Any) -> list[JsonObject]:
    """The plate appearances of a ``playByPlay`` response.

    Raises:
        ValueError: If the response has no ``allPlays`` list, or it is empty.
    """
    plays = _get(payload, ("allPlays",))
    if not isinstance(plays, list) or not plays:
        raise ValueError("the response has no plays")
    return _objects(plays)


def parse_game(game_pk: int, season: int, payload: Any) -> ParsedGame:
    """Every table's rows for one game's ``playByPlay`` response.

    Raises:
        ValueError: If the response has no plays, or a play has no ``atBatIndex``.
    """
    rows: dict[str, list[Row]] = {layout.table: [] for layout in LAYOUTS}
    for play in plays_of(payload):
        at_bat_index = play.get("atBatIndex")
        if not isinstance(at_bat_index, int):
            raise ValueError(f"game {game_pk}: a play has no atBatIndex")
        keys = (game_pk, season, at_bat_index)
        rows[PLAYS.table].append(_row(PLAYS, keys, play))
        for event_index, event in enumerate(_objects(play.get("playEvents"))):
            rows[EVENTS.table].append(_row(EVENTS, (*keys, event_index), event))
        for runner_index, runner in enumerate(_objects(play.get("runners"))):
            rows[RUNNERS.table].append(_row(RUNNERS, (*keys, runner_index), runner))
            for credit_index, credit in enumerate(_objects(runner.get("credits"))):
                credit_keys = (*keys, runner_index, credit_index)
                rows[CREDITS.table].append(_row(CREDITS, credit_keys, credit))
    return ParsedGame(rows=rows)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
class CachedGame(BaseModel):
    """A game and where its response is (or will be) cached."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    game_pk: int
    season: int


def cache_dir() -> Path:
    """Where the raw responses live."""
    return get_settings().paths.data_dir / "raw" / "mlb_play_by_play"


def cache_path(directory: Path, game: CachedGame) -> Path:
    """The cache file of one game."""
    return directory / str(game.season) / f"{game.game_pk}.json.gz"


def cached_games(directory: Path, seasons: Sequence[int] = SEASONS) -> list[CachedGame]:
    """Every cached game of ``seasons``, by season and ``game_pk``."""
    games: list[CachedGame] = []
    for season in seasons:
        files = (directory / str(season)).glob("*.json.gz")
        pks = sorted(int(path.name.split(".", 1)[0]) for path in files)
        games.extend(CachedGame(game_pk=game_pk, season=season) for game_pk in pks)
    return games


def read_cached(directory: Path, game: CachedGame) -> Any:
    """The decoded response of a cached game."""
    with gzip.open(cache_path(directory, game), "rb") as handle:
        return json.load(handle)


def write_cached(directory: Path, game: CachedGame, body: bytes) -> None:
    """Cache ``body`` gzipped, under a temporary name first so a stopped run leaves no stub."""
    path = cache_path(directory, game)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(gzip.compress(body, compresslevel=6))
    partial.replace(path)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def fetch_game(game_pk: int) -> bytes:
    """One game's ``playByPlay`` response body, retried as :data:`RETRY_POLICY` says.

    Raises:
        requests.RequestException: If every attempt failed.
    """

    def get(_attempt: int) -> bytes:
        response = requests.get(
            PLAY_BY_PLAY_URL.format(game_pk=game_pk), timeout=REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return response.content

    return with_retries(get, RETRY_POLICY, (requests.RequestException,))


def download_game(directory: Path, game: CachedGame, fetch: Fetcher = fetch_game) -> bool:
    """Fetch, check and cache one game; False (logged, nothing cached) when it fails.

    The body is cached only when it decodes as JSON with at least one play, so a failed or
    empty response is asked for again on the next run.
    """
    try:
        body = fetch(game.game_pk)
        plays_of(json.loads(body))
    except (requests.RequestException, ValueError) as error:
        logger.warning("  game %s: not cached (%s)", game.game_pk, error)
        return False
    write_cached(directory, game, body)
    return True


def games_to_download(
    connection: duckdb.DuckDBPyConnection, directory: Path, seasons: Sequence[int]
) -> list[CachedGame]:
    """The ``silver.games`` games of ``seasons`` that are not cached yet."""
    rows = connection.execute(
        "SELECT game_pk, season FROM silver.games "
        "WHERE season IN (SELECT unnest(?::INTEGER[])) ORDER BY season, game_pk",
        [list(seasons)],
    ).fetchall()
    games = [CachedGame(game_pk=int(row[0]), season=int(row[1])) for row in rows]
    return [game for game in games if not cache_path(directory, game).exists()]


class DownloadSummary(BaseModel):
    """What a download run did."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    requested: int
    cached: int
    failed_game_pks: list[int]


def download(
    directory: Path,
    games: Sequence[CachedGame],
    workers: int = DEFAULT_WORKERS,
    fetch: Fetcher = fetch_game,
) -> DownloadSummary:
    """Cache every game in ``games`` with ``workers`` parallel requests."""
    failed: list[int] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(download_game, directory, game, fetch): game for game in games}
        for completed, future in enumerate(as_completed(futures), 1):
            if not future.result():
                failed.append(futures[future].game_pk)
            if completed % PROGRESS_EVERY_GAMES == 0:
                logger.info("  %s/%s games", completed, len(games))
    return DownloadSummary(
        requested=len(games), cached=len(games) - len(failed), failed_game_pks=sorted(failed)
    )


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def typed_select_sql(layout: TableLayout, source: str) -> SqlText:
    """SELECT of ``layout``'s columns from ``source``, each cast to its type."""
    columns = (*layout.keys, *layout.columns)
    casts = ",\n       ".join(
        f"CAST({column.name} AS {column.sql_type}) AS {column.name}" for column in columns
    )
    return f"SELECT {casts}\nFROM {source}"


def ordered_select_sql(layout: TableLayout) -> SqlText:
    """The final table from its stage, in key order."""
    order = ", ".join(key.name for key in layout.keys if key.name != "season")
    return f"SELECT * FROM {layout.stage} ORDER BY {order}"


def season_frames(directory: Path, games: Sequence[CachedGame]) -> dict[str, pd.DataFrame]:
    """Every table's rows for ``games``, one frame per table (columns in layout order)."""
    rows: dict[str, list[Row]] = {layout.table: [] for layout in LAYOUTS}
    for game in games:
        parsed = parse_game(game.game_pk, game.season, read_cached(directory, game))
        for table, table_rows in parsed.rows.items():
            rows[table].extend(table_rows)
    return {
        layout.table: pd.DataFrame(
            rows[layout.table],
            columns=[column.name for column in (*layout.keys, *layout.columns)],
            dtype=object,
        )
        for layout in LAYOUTS
    }


def _stage(
    connection: duckdb.DuckDBPyConnection, frames: Mapping[str, pd.DataFrame], first: bool
) -> None:
    """Add one batch of frames to the stage tables (created by the first batch)."""
    for layout in LAYOUTS:
        connection.register("_pbp_frame", frames[layout.table])
        try:
            select = typed_select_sql(layout, "_pbp_frame")
            if first:
                connection.execute(f"CREATE OR REPLACE TEMP TABLE {layout.stage} AS {select}")
            else:
                connection.execute(f"INSERT INTO {layout.stage} {select}")
        finally:
            connection.unregister("_pbp_frame")


def build_tables(
    connection: duckdb.DuckDBPyConnection, directory: Path, seasons: Sequence[int] = SEASONS
) -> dict[str, int]:
    """Rebuild the four tables from every cached game of ``seasons``; rows written per table.

    Raises:
        FileNotFoundError: If no game of ``seasons`` is cached.
        SeasonsLostError: If the tables hold a season without cached games in ``seasons``.
    """
    games = cached_games(directory, seasons)
    if not games:
        raise FileNotFoundError(f"no cached games under {directory}: run --download first")
    require_stored_seasons(connection, "mlb_pbp_plays", {game.season for game in games})
    for position, season in enumerate(sorted({game.season for game in games})):
        season_games = [game for game in games if game.season == season]
        logger.info("  %s: parsing %s cached games", season, len(season_games))
        _stage(connection, season_frames(directory, season_games), first=position == 0)
    written = {
        layout.table: materialize_table(connection, layout.build(), ordered_select_sql(layout))
        for layout in LAYOUTS
    }
    for layout in LAYOUTS:
        connection.execute(f"DROP TABLE IF EXISTS {layout.stage}")
    return written


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class PlayByPlayReport(BaseModel):
    """Coverage and agreement with the box score and Statcast."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games: int
    games_without_plays: int
    """``silver.games`` games of the built seasons with no plays."""
    duplicate_keys: int
    """Rows of the four tables that repeat their table's key."""
    final_score_mismatches: int
    """Games whose last play's score is not the final score in ``silver.games``."""
    scored_run_mismatches: int
    """Team-games whose runners reaching ``score`` are not the team's runs."""
    starter_mismatches: int
    """Team-games whose first play's pitcher is not the box score's starter.

    A play's pitcher is the one who finished it, so a starter replaced during the first plate
    appearance he faced (Crochet after four pitches and a rain delay, 746755) is a mismatch.
    Statcast's last pitches put that at 6 of 48,590 team-games in 2016-2026.
    """
    half_innings_over_three_outs: int
    statcast_plate_appearances: int
    """Plate appearances in both sources (``at_bat_index + 1`` = ``at_bat_number``)."""
    statcast_pitch_count_mismatches: int
    """Of those, the ones whose pitches differ from Statcast's pitch rows.

    Pitches here are ``is_pitch`` events plus the ``no_pitch`` ones with a pitch number
    (automatic balls and strikes: intentional walks, pitch-timer violations), which Statcast
    lists as pitches. A ``no_pitch`` without a number (code ``N``) is not in Statcast.
    """
    statcast_batter_mismatches: int
    """Of those, the ones whose batter differs from Statcast's.

    Both name the batter of the last pitch. The API's is whoever finished the plate appearance
    (a pinch hitter sent up mid-count); Statcast now and then keeps the replaced batter (565534,
    at-bat 59). Statcast has 190 plate appearances in 1.84 million whose batter changes.
    """


def duplicate_keys_sql() -> SqlText:
    """Rows beyond the first of each key, summed over the four tables."""
    parts = [
        f"SELECT count(*) - count(DISTINCT ({', '.join(key.name for key in layout.keys)})) AS n "
        f"FROM {layout.table}"
        for layout in LAYOUTS
    ]
    return f"SELECT sum(n) FROM ({' UNION ALL '.join(parts)})"


def coverage_sql() -> SqlText:
    """Games, and ``silver.games`` games of the built seasons without plays."""
    return f"""
        SELECT (SELECT count(DISTINCT game_pk) FROM {PLAYS.table}),
               count(*) FILTER (WHERE p.game_pk IS NULL)
        FROM silver.games g
        LEFT JOIN (SELECT DISTINCT game_pk FROM {PLAYS.table}) p USING (game_pk)
        WHERE g.season IN (SELECT DISTINCT season FROM {PLAYS.table})
    """


def box_score_agreement_sql() -> SqlText:
    """Final-score, scored-run and starter mismatches against the box score."""
    return f"""
        WITH final AS (
            SELECT game_pk, arg_max(away_score, at_bat_index) AS away_score,
                   arg_max(home_score, at_bat_index) AS home_score,
                   arg_min(pitcher_id, at_bat_index) FILTER (WHERE is_top_inning) AS home_first,
                   arg_min(pitcher_id, at_bat_index) FILTER (WHERE NOT is_top_inning)
                       AS away_first
            FROM {PLAYS.table} GROUP BY game_pk
        ), scored AS (
            SELECT p.game_pk,
                   count(*) FILTER (WHERE r.end_base = 'score' AND p.is_top_inning) AS away_runs,
                   count(*) FILTER (WHERE r.end_base = 'score' AND NOT p.is_top_inning)
                       AS home_runs
            FROM {PLAYS.table} p
            LEFT JOIN {RUNNERS.table} r USING (game_pk, at_bat_index)
            GROUP BY p.game_pk
        )
        SELECT count(*) FILTER (WHERE f.away_score IS DISTINCT FROM g.away_score
                                   OR f.home_score IS DISTINCT FROM g.home_score),
               coalesce(sum((s.away_runs IS DISTINCT FROM g.away_score)::INT
                            + (s.home_runs IS DISTINCT FROM g.home_score)::INT), 0),
               coalesce(sum((f.away_first IS DISTINCT FROM b.awaySP_ID)::INT
                            + (f.home_first IS DISTINCT FROM b.homeSP_ID)::INT), 0)
        FROM final f
        JOIN silver.games g USING (game_pk)
        JOIN scored s USING (game_pk)
        JOIN bronze.mlb_boxscore b USING (game_pk)
    """


def outs_sql() -> SqlText:
    """Half innings in which more than three outs were recorded."""
    return f"""
        SELECT count(*) FROM (
            SELECT game_pk, inning, half_inning FROM {PLAYS.table}
            GROUP BY ALL HAVING max(outs) > 3
        )
    """


def statcast_agreement_sql() -> SqlText:
    """Plate appearances in both sources, and their pitch-count and batter mismatches."""
    return f"""
        WITH api AS (
            SELECT p.game_pk, p.at_bat_index + 1 AS at_bat_number, p.batter_id,
                   count(e.event_index) FILTER (WHERE e.is_pitch OR (
                       e.event_kind = 'no_pitch' AND e.pitch_number IS NOT NULL)) AS pitches
            FROM {PLAYS.table} p
            LEFT JOIN {EVENTS.table} e USING (game_pk, at_bat_index)
            GROUP BY ALL
        ), statcast AS (
            SELECT game_pk, at_bat_number, arg_max(batter, pitch_number) AS batter,
                   count(*) AS pitches
            FROM silver.pitches GROUP BY ALL
        )
        SELECT count(*), count(*) FILTER (WHERE a.pitches <> s.pitches),
               count(*) FILTER (WHERE a.batter_id IS DISTINCT FROM s.batter)
        FROM api a JOIN statcast s USING (game_pk, at_bat_number)
    """


def _ints(connection: duckdb.DuckDBPyConnection, sql: SqlText) -> list[int]:
    row = connection.execute(sql).fetchone()
    assert row is not None
    return [int(value) for value in row]


def quality_report(connection: duckdb.DuckDBPyConnection) -> PlayByPlayReport:
    """The gates' inputs, read from the built tables."""
    games, without_plays = _ints(connection, coverage_sql())
    scores, scored_runs, starters = _ints(connection, box_score_agreement_sql())
    compared, pitch_counts, batters = _ints(connection, statcast_agreement_sql())
    return PlayByPlayReport(
        games=games,
        games_without_plays=without_plays,
        duplicate_keys=_ints(connection, duplicate_keys_sql())[0],
        final_score_mismatches=scores,
        scored_run_mismatches=scored_runs,
        starter_mismatches=starters,
        half_innings_over_three_outs=_ints(connection, outs_sql())[0],
        statcast_plate_appearances=compared,
        statcast_pitch_count_mismatches=pitch_counts,
        statcast_batter_mismatches=batters,
    )


def enforce(
    connection: duckdb.DuckDBPyConnection, report: PlayByPlayReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    compared = max(report.statcast_plate_appearances, 1)
    team_games = max(2 * report.games, 1)
    rules = [
        range_rule("games_without_plays", report.games_without_plays, 0, 0),
        range_rule("duplicate_keys", report.duplicate_keys, 0, 0),
        range_rule("final_score_mismatches", report.final_score_mismatches, 0, 0),
        range_rule("scored_run_mismatches", report.scored_run_mismatches, 0, 0),
        range_rule("starter_mismatch_share", report.starter_mismatches / team_games, 0.0, 0.001),
        range_rule("half_innings_over_three_outs", report.half_innings_over_three_outs, 0, 0),
        range_rule(
            "statcast_pitch_count_mismatch_share",
            report.statcast_pitch_count_mismatches / compared,
            0.0,
            0.001,
        ),
        range_rule(
            "statcast_batter_mismatch_share",
            report.statcast_batter_mismatches / compared,
            0.0,
            0.001,
        ),
    ]
    enforce_quality_rules(connection, PLAYS.table, rules, persist=persist)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run_download(seasons: Sequence[int], workers: int, limit: int | None) -> DownloadSummary:
    """Cache the not-yet-cached games of ``seasons`` (the first ``limit`` of them, if given)."""
    directory = cache_dir()
    with connect(read_only=True) as connection:
        games = games_to_download(connection, directory, seasons)
    games = games[:limit] if limit is not None else games
    logger.info("%s games to download", len(games))
    summary = download(directory, games, workers)
    if summary.requested:
        with connect() as connection:
            record_ingest(
                connection, "mlb_api", f"mlb_play_by_play ({summary.requested} requested)",
                summary.cached,
            )  # fmt: skip
    return summary


def run_build(seasons: Sequence[int]) -> PlayByPlayReport:
    """Build the tables from the cache and enforce the gates."""
    with connect() as connection:
        written = build_tables(connection, cache_dir(), seasons)
        logger.info("  rows: %s", written)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)
    return report


def main(argv: list[str] | None = None) -> int:
    """Download (``--download``), build (``--build``) or check (``--report``)."""
    parser = argparse.ArgumentParser(description="MLB Stats API play-by-play")
    parser.add_argument("--download", action="store_true", help="cache games not cached yet")
    parser.add_argument("--build", action="store_true", help="build the tables from the cache")
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    parser.add_argument("--seasons", type=int, nargs="+", default=list(SEASONS))
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--limit", type=int, default=None, help="download at most this many")
    arguments = parser.parse_args(argv)
    if arguments.download:
        summary = run_download(arguments.seasons, arguments.workers, arguments.limit)
        print(summary.model_dump())
    if arguments.build:
        print(run_build(arguments.seasons).model_dump())
    if arguments.report:
        with connect(read_only=True) as connection:
            report = quality_report(connection)
            print(report.model_dump())
            enforce(connection, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
