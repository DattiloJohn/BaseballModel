"""Starting lineups from the MLB Stats API, and their agreement with Retrosheet.

These are the project's lineups: ``lineup_pipeline`` builds ``silver.lineup_actual`` from
``bronze.mlb_lineups`` for every season. Retrosheet's lineups, the source until 2026-10-09,
publish a season only after it ends. The MLB Stats API boxscore lists every player who batted with
a ``battingOrder`` code: the slot times 100, plus the substitution number, so ``300`` is
the starter in slot 3 and ``301`` the first player to replace him. A starter's first entry
in ``allPositions`` is the position he started at (the API's ``position`` is where he
finished). Codes match Retrosheet's: 1 = pitcher, 2-9 = fielders, 10 = DH.

``bronze.mlb_lineups`` stores one row per (game, side, slot) for games whose two sides
both list nine distinct starters in slots 1-9. :func:`retrosheet_agreement` audits it
against Retrosheet's lineups (``bronze.retro_lineups`` through the game and player
crosswalks): on 2016-2025 every batter in every slot agrees, and the only position
differences are Ohtani's two-way starts (P here, DH in Retrosheet).

CLI
---
    python -m src.mlb.mlb_lineups --seasons 2024 2025   # fetch games not stored yet
    python -m src.mlb.mlb_lineups --compare             # agreement with Retrosheet's lineups
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, count_rows, table_exists
from src.mlb.fetch_mlb_games import (
    DEFAULT_WORKERS,
    PROGRESS_EVERY_GAMES,
    StatsApiModel,
    fetch_boxscore_payload,
)
from src.retrosheet.config import SIDES_SWAPPED_METHOD
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, record_build, record_ingest

logger = get_logger(__name__)

LINEUP_SLOTS: Final[int] = 9
STARTER_CODE_STEP: Final[int] = 100
"""``battingOrder`` is ``slot * 100 + substitution number``; starters are multiples of 100."""
MISMATCH_EXAMPLES: Final[int] = 20

LINEUPS_BUILD: Final[TableBuild] = TableBuild(
    table="bronze.mlb_lineups",
    layer="bronze",
    sources=("src/mlb/mlb_lineups.py",),
    builder="python -m src.mlb.mlb_lineups --seasons <seasons>",
)

MLB_LINEUPS_DDL: Final[SqlText] = """
    CREATE TABLE IF NOT EXISTS bronze.mlb_lineups (
        game_pk       BIGINT,
        team_side     VARCHAR,      -- 'home' | 'away'
        batting_order TINYINT,      -- 1..9
        mlbam_id      BIGINT,
        player_name   VARCHAR,
        position_code VARCHAR,      -- the API's code for the starting position, as sent
        fielding_pos  TINYINT,      -- position_code as a number; NULL if not numeric
        PRIMARY KEY (game_pk, team_side, batting_order)
    )"""


# ---------------------------------------------------------------------------
# API payload models (only the fields a lineup needs)
# ---------------------------------------------------------------------------
class LineupPerson(StatsApiModel):
    """A player's identity."""

    id: int
    full_name: str | None = None


class LineupPosition(StatsApiModel):
    """A position the player played."""

    code: str


class LineupPlayer(StatsApiModel):
    """A player entry in a team's boxscore."""

    person: LineupPerson
    batting_order: str | None = None
    """Absent for players who never batted (most pitchers since 2022)."""
    all_positions: list[LineupPosition] = Field(default_factory=list)


class LineupSide(StatsApiModel):
    """One side of a boxscore."""

    players: dict[str, LineupPlayer] = Field(default_factory=dict)


class LineupSides(StatsApiModel):
    """Both sides of a boxscore."""

    away: LineupSide
    home: LineupSide


class LineupBoxscore(StatsApiModel):
    """``/api/v1/game/{game_pk}/boxscore``, reduced to the lineups."""

    teams: LineupSides


class LineupRow(BaseModel):
    """One starter in ``bronze.mlb_lineups``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    game_pk: int
    team_side: str
    batting_order: int
    mlbam_id: int
    player_name: str | None
    position_code: str | None
    fielding_pos: int | None


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _starting_slot(batting_order: str | None) -> int | None:
    """The slot a starter batted in (``"300"`` -> 3); ``None`` for substitutes and non-batters."""
    if batting_order is None or not batting_order.isdigit():
        return None
    code = int(batting_order)
    if code % STARTER_CODE_STEP != 0:
        return None
    return code // STARTER_CODE_STEP


def starting_lineup(game_pk: int, team_side: str, side: LineupSide) -> list[LineupRow]:
    """The side's nine starters in slot order, or ``[]`` unless slots 1-9 each have one."""
    rows: list[LineupRow] = []
    for player in side.players.values():
        slot = _starting_slot(player.batting_order)
        if slot is None:
            continue
        position_code = player.all_positions[0].code if player.all_positions else None
        rows.append(
            LineupRow(
                game_pk=game_pk,
                team_side=team_side,
                batting_order=slot,
                mlbam_id=player.person.id,
                player_name=player.person.full_name,
                position_code=position_code,
                fielding_pos=int(position_code)
                if position_code and position_code.isdigit()
                else None,
            )
        )
    rows.sort(key=lambda row: row.batting_order)
    slots = [row.batting_order for row in rows]
    players = {row.mlbam_id for row in rows}
    if slots != list(range(1, LINEUP_SLOTS + 1)) or len(players) != LINEUP_SLOTS:
        return []
    return rows


def game_lineups(game_pk: int, boxscore: LineupBoxscore) -> list[LineupRow]:
    """Both sides' starters, or ``[]`` if either side is not a clean nine."""
    away = starting_lineup(game_pk, "away", boxscore.teams.away)
    home = starting_lineup(game_pk, "home", boxscore.teams.home)
    if not away or not home:
        return []
    return away + home


def fetch_game_lineups(game_pk: int) -> list[LineupRow] | None:
    """One game's starters; ``None`` if the boxscore cannot be fetched or parsed."""
    payload = fetch_boxscore_payload(game_pk)
    if payload is None:
        return None
    try:
        boxscore = LineupBoxscore.model_validate(payload)
    except ValidationError as error:
        first_problem = error.errors(include_input=False, include_url=False)[0]
        logger.warning(
            "  game %s: unexpected boxscore payload at %s (%s)",
            game_pk,
            ".".join(str(part) for part in first_problem["loc"]),
            first_problem["msg"],
        )
        return None
    return game_lineups(game_pk, boxscore)


# ---------------------------------------------------------------------------
# Fetch and load
# ---------------------------------------------------------------------------
class FetchSummary(BaseModel):
    """How a fetch went."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games_requested: int
    games_with_lineups: int
    games_without_clean_lineups: int
    games_failed: int


def fetch_lineups(
    game_pks: list[int], max_workers: int = DEFAULT_WORKERS
) -> tuple[pd.DataFrame, FetchSummary]:
    """Fetch every game's starters concurrently; returns the rows and a summary."""
    rows: list[LineupRow] = []
    without_clean_lineups = failed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(fetch_game_lineups, game_pk) for game_pk in game_pks]
        for completed, future in enumerate(as_completed(futures), 1):
            game_rows = future.result()
            if game_rows is None:
                failed += 1
            elif not game_rows:
                without_clean_lineups += 1
            else:
                rows.extend(game_rows)
            if completed % PROGRESS_EVERY_GAMES == 0:
                logger.info("  %s/%s boxscores", completed, len(futures))
    frame = pd.DataFrame([row.model_dump() for row in rows], columns=list(LineupRow.model_fields))
    summary = FetchSummary(
        games_requested=len(game_pks),
        games_with_lineups=len(rows) // (2 * LINEUP_SLOTS),
        games_without_clean_lineups=without_clean_lineups,
        games_failed=failed,
    )
    return frame, summary


def games_to_fetch(connection: duckdb.DuckDBPyConnection, seasons: list[int]) -> list[int]:
    """``game_pk`` of the seasons' games in ``silver.games`` not yet in ``bronze.mlb_lineups``."""
    stored = (
        "SELECT game_pk FROM bronze.mlb_lineups"
        if table_exists(connection, "bronze", "mlb_lineups")
        else "SELECT NULL::BIGINT AS game_pk WHERE false"
    )
    rows = connection.execute(
        f"""
        SELECT game_pk FROM silver.games
        WHERE season IN (SELECT unnest(?::INTEGER[]))
          AND game_pk NOT IN ({stored})
        ORDER BY game_pk
        """,
        [seasons],
    ).fetchall()
    return [int(row[0]) for row in rows]


def load_into(connection: duckdb.DuckDBPyConnection, lineups: pd.DataFrame) -> int:
    """Append the fetched games not already stored; returns the rows inserted."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    connection.execute(MLB_LINEUPS_DDL)
    rows_before = count_rows(connection, "bronze.mlb_lineups")
    connection.register("_lineups_new", lineups)
    try:
        connection.execute("""
            INSERT INTO bronze.mlb_lineups
            SELECT game_pk, team_side, batting_order, mlbam_id, player_name,
                   position_code, fielding_pos
            FROM _lineups_new
            WHERE game_pk NOT IN (SELECT game_pk FROM bronze.mlb_lineups)
        """)
    finally:
        connection.unregister("_lineups_new")
    inserted = count_rows(connection, "bronze.mlb_lineups") - rows_before
    record_ingest(connection, "mlb_api", f"mlb_lineups ({len(lineups)} rows fetched)", inserted)
    if inserted:
        record_build(connection, LINEUPS_BUILD)
    return inserted


# ---------------------------------------------------------------------------
# Agreement with Retrosheet
# ---------------------------------------------------------------------------
class SeasonAgreement(BaseModel):
    """One season's comparison of the two lineup sources."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    season: int
    games_in_both: int
    games_retrosheet_only: int
    games_mlb_only: int
    slots_compared: int
    player_mismatches: int
    position_mismatches: int
    games_with_any_mismatch: int


class LineupAgreementReport(BaseModel):
    """Slot-by-slot agreement of ``bronze.mlb_lineups`` with Retrosheet's lineups."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    seasons: list[SeasonAgreement]
    mismatch_examples: list[dict[str, str | int | None]]


def retrosheet_lineups_sql() -> SqlText:
    """Retrosheet's starters resolved to ``game_pk`` and MLBAM id, clean nine-versus-nine games only.

    The project's lineup source before 2026-10-09, kept to audit ``bronze.mlb_lineups``.
    """
    return f"""
        WITH resolved AS (
            SELECT g.game_pk, g.season,
                   -- where the crosswalk exchanged home and away, so does the side
                   CASE WHEN cw.matching_method = '{SIDES_SWAPPED_METHOD}'
                        THEN CASE l.team_side WHEN 'home' THEN 'away' ELSE 'home' END
                        ELSE l.team_side END AS team_side,
                   CAST(l.batting_order AS TINYINT) AS batting_order,
                   x.mlbam_id, l.player_name,
                   CAST(l.fielding_position AS TINYINT) AS fielding_pos
            FROM bronze.retro_lineups l
            JOIN silver.game_crosswalk cw
              ON l.retrosheet_game_id = cw.retrosheet_game_id AND cw.mlb_gamepk IS NOT NULL
            JOIN silver.games g ON g.game_pk = cw.mlb_gamepk
            JOIN silver.player_xwalk x ON l.player_id = x.retro_id
        ),
        complete_games AS (
            SELECT game_pk
            FROM (
                SELECT game_pk, team_side, count(*) AS n,
                       count(DISTINCT batting_order) AS n_slots,
                       count(DISTINCT mlbam_id) AS n_players
                FROM resolved GROUP BY game_pk, team_side
            )
            GROUP BY game_pk
            HAVING count(*) = 2 AND min(n) = 9 AND max(n) = 9
               AND min(n_slots) = 9 AND min(n_players) = 9
        )
        SELECT r.* FROM resolved r JOIN complete_games USING (game_pk)
    """


def _agreement_sql() -> SqlText:
    """Per-season counts over the games each source has, joined slot by slot."""
    return f"""
        WITH mlb AS (
            SELECT m.*, g.season FROM bronze.mlb_lineups m JOIN silver.games g USING (game_pk)
        ),
        retro AS ({retrosheet_lineups_sql()}),
        game_sources AS (
            SELECT coalesce(m.season, r.season) AS season,
                   m.game_pk IS NOT NULL AS in_mlb,
                   r.game_pk IS NOT NULL AS in_retro
            FROM (SELECT DISTINCT season, game_pk FROM mlb) m
            FULL JOIN (SELECT DISTINCT season, game_pk FROM retro) r
              ON m.game_pk = r.game_pk
        ),
        slots AS (
            SELECT m.season, m.game_pk,
                   m.mlbam_id <> r.mlbam_id AS player_differs,
                   m.fielding_pos IS DISTINCT FROM r.fielding_pos AS position_differs
            FROM mlb m
            JOIN retro r USING (game_pk, team_side, batting_order)
        ),
        slot_counts AS (
            SELECT season, count(*) AS slots_compared,
                   count(*) FILTER (WHERE player_differs) AS player_mismatches,
                   count(*) FILTER (WHERE position_differs) AS position_mismatches,
                   count(DISTINCT game_pk) FILTER (WHERE player_differs OR position_differs)
                       AS games_with_any_mismatch
            FROM slots GROUP BY season
        ),
        game_counts AS (
            SELECT season,
                   count(*) FILTER (WHERE in_mlb AND in_retro) AS games_in_both,
                   count(*) FILTER (WHERE in_retro AND NOT in_mlb) AS games_retrosheet_only,
                   count(*) FILTER (WHERE in_mlb AND NOT in_retro) AS games_mlb_only
            FROM game_sources GROUP BY season
        )
        SELECT g.season, g.games_in_both, g.games_retrosheet_only, g.games_mlb_only,
               coalesce(s.slots_compared, 0), coalesce(s.player_mismatches, 0),
               coalesce(s.position_mismatches, 0), coalesce(s.games_with_any_mismatch, 0)
        FROM game_counts g LEFT JOIN slot_counts s USING (season)
        ORDER BY g.season
    """


def _mismatch_examples_sql() -> SqlText:
    return f"""
        SELECT g.season, m.game_pk, CAST(g.local_date AS VARCHAR) AS game_date, m.team_side,
               m.batting_order, m.player_name AS mlb_player, r.player_name AS retro_player,
               m.position_code AS mlb_position, r.fielding_pos AS retro_position
        FROM bronze.mlb_lineups m
        JOIN ({retrosheet_lineups_sql()}) r USING (game_pk, team_side, batting_order)
        JOIN silver.games g USING (game_pk)
        WHERE m.mlbam_id <> r.mlbam_id OR m.fielding_pos IS DISTINCT FROM r.fielding_pos
        ORDER BY g.local_date, m.game_pk, m.team_side, m.batting_order
        LIMIT {MISMATCH_EXAMPLES}
    """


def retrosheet_agreement(connection: duckdb.DuckDBPyConnection) -> LineupAgreementReport:
    """Compare the two sources on every slot of every game both have."""
    fields = list(SeasonAgreement.model_fields)
    seasons = [
        SeasonAgreement(**dict(zip(fields, (int(value) for value in row), strict=True)))
        for row in connection.execute(_agreement_sql()).fetchall()
    ]
    examples = connection.execute(_mismatch_examples_sql())
    columns = [column[0] for column in examples.description or []]
    return LineupAgreementReport(
        seasons=seasons,
        mismatch_examples=[dict(zip(columns, row, strict=True)) for row in examples.fetchall()],
    )


def print_agreement(report: LineupAgreementReport) -> None:
    """The per-season table and the first mismatching slots."""
    table = pd.DataFrame([season.model_dump() for season in report.seasons])
    print(table.to_string(index=False))
    if report.mismatch_examples:
        print(f"\nfirst {len(report.mismatch_examples)} mismatching slots:")
        print(pd.DataFrame(report.mismatch_examples).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    """Fetch the starting lineups of ``--seasons`` into ``bronze.mlb_lineups``.

    ``--compare`` also prints their agreement with Retrosheet's lineups (no writes).
    """
    parser = argparse.ArgumentParser(description="MLB Stats API starting lineups")
    parser.add_argument("--seasons", type=int, nargs="+", help="fetch these seasons' games")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument(
        "--compare", action="store_true", help="agreement with the Retrosheet lineups, no writes"
    )
    arguments = parser.parse_args(argv)
    if arguments.seasons:
        with connect(read_only=True) as connection:
            game_pks = games_to_fetch(connection, arguments.seasons)
        logger.info("fetching %s games for %s", len(game_pks), arguments.seasons)
        lineups, summary = fetch_lineups(game_pks, arguments.workers)
        with connect() as connection:
            inserted = load_into(connection, lineups)
        print(summary.model_dump(), f"rows inserted: {inserted}")
    if arguments.compare:
        with connect(read_only=True) as connection:
            print_agreement(retrosheet_agreement(connection))
    return 0


if __name__ == "__main__":
    sys.exit(main())
