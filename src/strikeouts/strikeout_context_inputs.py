"""``gold.strikeout_context_inputs``: the game's setting and the team's hook, per start.

Items 45/93, 47, 57, 64 and 92 of the research list (``data/research/reports/100 potential
datapoints 2026-10-25.md``), one row per start. The strikeout model reads them as two groups.

==============================  ===================================================================
``game_context`` group
item 45 / 93                    ``no_dh_game``: 1 when pitchers bat for both sides (both posted
                                lineups hold a position-1 slot): the NL parks before 2022, and
                                interleague games there. 0 in every game of 2022 and after (the
                                universal DH)
item 57                         ``is_night``: 1 when the local scheduled start is at or after
                                :attr:`ContextSettings.night_from_hour`
item 64                         ``local_start_hour`` (park-local clock, hours since midnight) and
                                ``twilight_start``: 1 when it falls in
                                [:attr:`ContextSettings.twilight_from_hour`,
                                :attr:`ContextSettings.twilight_to_hour`) (16:00-18:59)
item 92                         ``era_pitch_clock`` (season >= 2023: pitch clock, shift ban, bigger
                                bases) and ``era_abs`` (season >= 2026: ABS challenge zone)
``hook`` group
item 47                         ``team_starter_pitches_r20``, ``team_starter_bf_r20`` and
                                ``team_tto3_share_r20``: his team's starters' mean pitches, mean
                                batters faced and share of starts that reached a third time
                                through the order (19 or more batters), over its previous
                                :attr:`ContextSettings.hook_games` games
==============================  ===================================================================

**Hook is a team proxy.** The warehouse holds no managers, so the hook is read from what the
team's starters were allowed to do. A new manager shows up only as the window fills.

**Local time.** ``silver.games.game_date`` is Eastern wall-clock time with no zone (CLAUDE.md).
It is the game's scheduled start (a rescheduled game carries its new time), known before the
game: the actual first pitch is a median 1 minute later (a rain delay in 1% of games), and using
it would change 34 of 7,390 night flags (2024-2026). The time is *converted* to the park's zone,
not relabelled: a Texas 7:05 pm start is stored as 8:05 pm. The zone is the venue's own from
the MLB schedule (``bronze.mlb_schedule_info``, every game, neutral sites included: London, Tokyo,
Mexico City, Williamsport...); the Retrosheet park, then the home club's usual park, are fallbacks
for a game the schedule table does not hold. (Before the schedule table, the club fallback read 7
games in the wrong zone: 3 in 2017, 1 in 2022 and 3 in 2026.)

**Pitcher bats.** Read from the posted lineups (``silver.lineup_actual.fielding_pos`` = 1), not
from a league rule, so interleague games are right in both directions. It takes a pitcher in
*both* lineups: under the two-way player rule (Shohei Ohtani's 2021 starts) his own lineup lists
him at position 1 while the game has a designated hitter, and only that one lineup does.

Leakage (README §4). The park, the clock, the lineup slots and the season are known before first
pitch; the hook windows end before the game (first-pitch order, ``game_start`` then
``game_pk``), and a game finished on a later day keeps its slot and adds nothing. The raw
Retrosheet ``day_night`` is stored for comparison only and is never an input.

CLI
---
    python -m src.strikeouts.strikeout_context_inputs           # build and enforce the gates
    python -m src.strikeouts.strikeout_context_inputs --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import ALL_COUNTED, SqlText
from src.statcast.coverage import PITCHES_FIRST_SEASON
from src.strikeouts.strikeout_windows import lagged_window_sums
from src.warehouse.finished_later import TABLE as FINISHED_LATER_TABLE
from src.warehouse.finished_later import counted_condition
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.strikeout_context_inputs"
BUILDER_COMMAND: Final[str] = "python -m src.strikeouts.strikeout_context_inputs"
SOURCES: Final[tuple[str, ...]] = (
    "src/strikeouts/strikeout_context_inputs.py",
    "src/strikeouts/strikeout_windows.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/statcast/coverage.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.games",
    "silver.game_boxscore",
    "silver.game_crosswalk",
    "silver.lineup_actual",
    "bronze.retro_games",
    "bronze.mlb_schedule_info",
    "gold.pitcher_appearance",
    FINISHED_LATER_TABLE,
)
KEY_COLUMNS: Final[tuple[str, ...]] = ("game_pk", "pitcher_id", "is_home", "season", "game_start")
INFO_COLUMNS: Final[tuple[str, ...]] = ("park_time_zone", "retro_night")
"""Kept in the table to show how each start was read; not model inputs. ``retro_night`` is
Retrosheet's day/night flag (1 = night; empty until Retrosheet publishes a season)."""
CONTEXT_COLUMNS: Final[tuple[str, ...]] = (
    "no_dh_game", "is_night", "local_start_hour", "twilight_start", "era_pitch_clock", "era_abs",
)  # fmt: skip
HOOK_COLUMNS: Final[tuple[str, ...]] = (
    "team_starter_pitches_r20", "team_starter_bf_r20", "team_tto3_share_r20",
)  # fmt: skip
METRIC_COLUMNS: Final[tuple[str, ...]] = (*CONTEXT_COLUMNS, *HOOK_COLUMNS)
ITEMS: Final[dict[int, tuple[str, ...]]] = {
    45: ("no_dh_game",),
    93: ("no_dh_game",),
    57: ("is_night",),
    64: ("local_start_hour", "twilight_start"),
    92: ("era_pitch_clock", "era_abs"),
    47: HOOK_COLUMNS,
}

EASTERN: Final[str] = "America/New_York"
CENTRAL: Final[str] = "America/Chicago"
MOUNTAIN: Final[str] = "America/Denver"
PACIFIC: Final[str] = "America/Los_Angeles"
ARIZONA: Final[str] = "America/Phoenix"
TORONTO: Final[str] = "America/Toronto"
PARK_TIME_ZONES: Final[dict[str, str]] = {
    "ANA01": PACIFIC, "ARL02": CENTRAL, "ARL03": CENTRAL, "ATL02": EASTERN, "ATL03": EASTERN,
    "BAL12": EASTERN, "BIR01": CENTRAL, "BOS07": EASTERN, "BST01": EASTERN, "BUF05": EASTERN,
    "CHI11": CENTRAL, "CHI12": CENTRAL, "CIN09": EASTERN, "CLE08": EASTERN, "DEN02": MOUNTAIN,
    "DET05": EASTERN, "DUN01": EASTERN, "DYE01": CENTRAL, "FTB01": EASTERN, "HOU03": CENTRAL,
    "KAN06": CENTRAL, "LON01": "Europe/London", "LOS03": PACIFIC, "MEX02": "America/Mexico_City",
    "MIA02": EASTERN, "MIL06": CENTRAL, "MIN04": CENTRAL, "MNT01": "America/Monterrey",
    "NYC20": EASTERN, "NYC21": EASTERN, "OAK01": PACIFIC, "OMA01": CENTRAL, "PHI13": EASTERN,
    "PHO01": ARIZONA, "PIT08": EASTERN, "SAC01": PACIFIC, "SAN02": PACIFIC, "SEA03": PACIFIC,
    "SEO01": "Asia/Seoul", "SFO03": PACIFIC, "SJU01": "America/Puerto_Rico", "STL10": CENTRAL,
    "STP01": EASTERN, "TAM02": EASTERN, "TOK01": "Asia/Tokyo", "TOR02": TORONTO,
    "WAS11": EASTERN, "WIL02": EASTERN,
}  # fmt: skip
"""Time zone of every Retrosheet park in ``bronze.retro_parks`` (checked by the gate: no start
is left without a zone)."""
TEAM_TIME_ZONES: Final[dict[str, str]] = {
    "Arizona Diamondbacks": ARIZONA, "Athletics": PACIFIC, "Atlanta Braves": EASTERN,
    "Baltimore Orioles": EASTERN, "Boston Red Sox": EASTERN, "Chicago Cubs": CENTRAL,
    "Chicago White Sox": CENTRAL, "Cincinnati Reds": EASTERN, "Cleveland Guardians": EASTERN,
    "Cleveland Indians": EASTERN, "Colorado Rockies": MOUNTAIN, "Detroit Tigers": EASTERN,
    "Houston Astros": CENTRAL, "Kansas City Royals": CENTRAL, "Los Angeles Angels": PACIFIC,
    "Los Angeles Dodgers": PACIFIC, "Miami Marlins": EASTERN, "Milwaukee Brewers": CENTRAL,
    "Minnesota Twins": CENTRAL, "New York Mets": EASTERN, "New York Yankees": EASTERN,
    "Oakland Athletics": PACIFIC, "Philadelphia Phillies": EASTERN, "Pittsburgh Pirates": EASTERN,
    "San Diego Padres": PACIFIC, "San Francisco Giants": PACIFIC, "Seattle Mariners": PACIFIC,
    "St. Louis Cardinals": CENTRAL, "Tampa Bay Rays": EASTERN, "Texas Rangers": CENTRAL,
    "Toronto Blue Jays": TORONTO, "Washington Nationals": EASTERN,
}  # fmt: skip
"""Time zone of each club's own park (``silver.games.home_team`` names), for games without a
Retrosheet park."""
PITCHER_SLOT: Final[int] = 1
"""``silver.lineup_actual.fielding_pos`` of a pitcher who bats."""


class ContextSettings(BaseModel):
    """Clock edges, eras and the hook window (fixed in advance, not tuned on the model)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    night_from_hour: float = 17.0
    """A first pitch at or after this local hour is a night game (99.4% agreement with
    Retrosheet's day/night flag on 2016-2021, 99.7% on 2022-2025)."""
    twilight_from_hour: float = 16.0
    """A first pitch from here up to ``twilight_to_hour`` is a twilight start."""
    twilight_to_hour: float = 19.0
    pitch_clock_season: int = 2023
    abs_season: int = 2026
    hook_games: int = 20
    """The team's previous games behind the hook (a game that adds nothing keeps its slot)."""
    hook_min_starts: int = 5
    """Counted starts the window needs; fewer leave the hook empty."""
    third_time_batters: int = 19
    """Batters faced that put a starter into a third time through the order (9 + 9 + 1)."""


SETTINGS: Final[ContextSettings] = ContextSettings()


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def starts_sql() -> SqlText:
    """Every start (box-score starters) with its team, the table's rows."""
    return """
        WITH starters AS (
            SELECT game_pk, TRUE AS is_home, "homeSP_ID" AS pitcher_id
            FROM silver.game_boxscore WHERE "homeSP_ID" IS NOT NULL
            UNION ALL
            SELECT game_pk, FALSE, "awaySP_ID" FROM silver.game_boxscore
            WHERE "awaySP_ID" IS NOT NULL
        )
        SELECT s.game_pk, s.pitcher_id, s.is_home, CAST(g.season AS INTEGER) AS season,
               g.game_date AS game_start,
               CASE WHEN s.is_home THEN g.home_team_id ELSE g.away_team_id END AS team_id
        FROM starters s JOIN silver.games g USING (game_pk)
        ORDER BY g.game_date, s.game_pk, s.is_home
    """


def games_sql() -> SqlText:
    """Per game: the home club, Retrosheet's park and day/night flag, and whether pitchers bat."""
    return f"""
        WITH sides AS (
            SELECT game_pk, is_home, bool_or(fielding_pos = {PITCHER_SLOT}) AS has_pitcher
            FROM silver.lineup_actual GROUP BY game_pk, is_home
        ), lineups AS (
            SELECT game_pk, bool_and(has_pitcher) AS pitcher_bats FROM sides GROUP BY game_pk
        )
        SELECT g.game_pk, g.home_team, r.park_id, v.venue_time_zone,
               CASE r.day_night WHEN 'N' THEN 1 WHEN 'D' THEN 0 END AS retro_night,
               coalesce(l.pitcher_bats, FALSE) AS pitcher_bats
        FROM silver.games g
        LEFT JOIN lineups l USING (game_pk)
        LEFT JOIN silver.game_crosswalk x ON x.mlb_gamepk = g.game_pk
        LEFT JOIN bronze.retro_games r ON r.retrosheet_game_id = x.retrosheet_game_id
        LEFT JOIN bronze.mlb_schedule_info v ON v.game_pk = g.game_pk
    """


def team_starts_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """Each team's starter per game with pitches and batters. ``counted`` is on ``a.game_pk``."""
    return f"""
        SELECT a.game_pk, a.team_id, a.game_start, a.pitches, a.batters,
               {counted} AS counted
        FROM gold.pitcher_appearance a
        WHERE a.is_starter
        ORDER BY a.game_start, a.game_pk, a.team_id
    """


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def park_zones(games: pd.DataFrame) -> pd.Series[str]:
    """The time zone of each game's park.

    The venue's own zone from the MLB schedule (``bronze.mlb_schedule_info``) when the game has
    one, else Retrosheet's park, else the home club's own park.
    """
    by_venue = games.get("venue_time_zone")
    by_park = games["park_id"].map(PARK_TIME_ZONES)
    by_team = games["home_team"].map(TEAM_TIME_ZONES)
    zones: pd.Series[str] = by_park.where(by_park.notna(), by_team)
    if by_venue is not None:
        zones = by_venue.where(by_venue.notna(), zones)
    return zones


def local_start_hours(
    game_start: pd.Series[pd.Timestamp], zones: pd.Series[str]
) -> pd.Series[float]:
    """Park-local first-pitch clock (hours since midnight) from Eastern wall-clock times.

    The Eastern time is converted to the park's zone, not relabelled. A game with no zone gets NaN.
    """
    eastern = pd.to_datetime(game_start).dt.tz_localize(EASTERN, ambiguous="NaT", nonexistent="NaT")
    hours = pd.Series(np.nan, index=game_start.index, dtype=float)
    for zone in zones.dropna().unique():
        rows = zones.index[zones == zone]
        local = eastern.loc[rows].dt.tz_convert(zone)
        hours.loc[rows] = local.dt.hour + local.dt.minute / 60.0
    return hours


def game_context(games: pd.DataFrame, settings: ContextSettings = SETTINGS) -> pd.DataFrame:
    """Per game (``game_pk``): :data:`CONTEXT_COLUMNS` and :data:`INFO_COLUMNS`.

    ``games`` holds ``game_pk``, ``season``, ``game_start``, ``home_team``, ``park_id``,
    ``retro_night`` and ``pitcher_bats``.
    """
    zones = park_zones(games)
    hours = local_start_hours(games["game_start"], zones)
    known = hours.notna()
    night = (hours >= settings.night_from_hour).where(known).astype("Float64")
    twilight = (
        ((hours >= settings.twilight_from_hour) & (hours < settings.twilight_to_hour))
        .where(known)
        .astype("Float64")
    )
    out = pd.DataFrame(
        {
            "game_pk": games["game_pk"],
            "no_dh_game": games["pitcher_bats"].astype(float),
            "is_night": night.astype(float),
            "local_start_hour": hours,
            "twilight_start": twilight.astype(float),
            "era_pitch_clock": (games["season"] >= settings.pitch_clock_season).astype(float),
            "era_abs": (games["season"] >= settings.abs_season).astype(float),
            "park_time_zone": zones,
            "retro_night": games["retro_night"].astype(float),
        }
    )
    return out


def team_hook(team_starts: pd.DataFrame, settings: ContextSettings = SETTINGS) -> pd.DataFrame:
    """Per (``game_pk``, ``team_id``): :data:`HOOK_COLUMNS` over the team's previous games.

    ``team_starts`` holds ``game_pk``, ``team_id``, ``game_start``, ``pitches``, ``batters`` and
    ``counted`` (False for a game finished on a later day). Rows are put in first-pitch order. A
    game that adds nothing keeps its slot in the window; the row's own game never enters.
    """
    rows = team_starts.copy()
    rows["game_start"] = pd.to_datetime(rows["game_start"])
    rows = rows.sort_values(["game_start", "game_pk", "team_id"], kind="stable").reset_index(
        drop=True
    )
    pitches = rows["pitches"].astype(float)
    batters = rows["batters"].astype(float)
    valid = rows["counted"].astype(bool) & pitches.notna() & batters.notna()
    values = pd.DataFrame(
        {
            "starts": valid.astype(float),
            "pitches": pitches.where(valid, 0.0),
            "batters": batters.where(valid, 0.0),
            "third": ((batters >= settings.third_time_batters) & valid).astype(float),
        }
    )
    sums = lagged_window_sums(values, rows["team_id"], settings.hook_games)
    starts = sums["starts"].where(sums["starts"] >= settings.hook_min_starts)
    out = pd.DataFrame(
        {
            "game_pk": rows["game_pk"],
            "team_id": rows["team_id"],
            "team_starter_pitches_r20": sums["pitches"] / starts,
            "team_starter_bf_r20": sums["batters"] / starts,
            "team_tto3_share_r20": sums["third"] / starts,
        }
    )
    return out


class ContextInputs(BaseModel):
    """The raw rows the table is built from, read once."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    starts: pd.DataFrame
    games: pd.DataFrame
    team_starts: pd.DataFrame


def load_inputs(connection: duckdb.DuckDBPyConnection) -> ContextInputs:
    """Read the raw rows on one DuckDB thread (sums are then identical every build)."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        counted = counted_condition(connection, "a.game_pk")
        return ContextInputs(
            starts=connection.execute(starts_sql()).df(),
            games=connection.execute(games_sql()).df(),
            team_starts=connection.execute(team_starts_sql(counted)).df(),
        )
    finally:
        connection.execute(f"SET threads = {threads}")


def build_frame(inputs: ContextInputs, settings: ContextSettings = SETTINGS) -> pd.DataFrame:
    """The table: one row per start, :data:`KEY_COLUMNS`, :data:`INFO_COLUMNS`, :data:`METRIC_COLUMNS`."""
    starts = inputs.starts
    games = inputs.games.merge(
        starts[["game_pk", "season", "game_start"]].drop_duplicates("game_pk"),
        on="game_pk",
        how="inner",
        validate="one_to_one",
    )
    context = game_context(games, settings)
    hook = team_hook(inputs.team_starts, settings)
    frame = starts.merge(context, on="game_pk", how="left", validate="many_to_one")
    frame = frame.merge(hook, on=["game_pk", "team_id"], how="left", validate="many_to_one")
    return frame[[*KEY_COLUMNS, *INFO_COLUMNS, *METRIC_COLUMNS]]


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_context_inputs_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT * FROM _context_inputs_frame ORDER BY game_start, game_pk, is_home",
        )
    finally:
        connection.unregister("_context_inputs_frame")


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class ContextInputsReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    starts: int
    duplicate_starts: int
    without_zone: int
    dh_era_pitcher_bats: int
    no_dh_share_before_2022: float
    night_share: float
    night_agreement: float
    twilight_share: float
    hook_share: float
    mean_hook_pitches: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> ContextInputsReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT (game_pk, pitcher_id)),
               count(*) FILTER (WHERE local_start_hour IS NULL),
               count(*) FILTER (WHERE season >= 2022 AND no_dh_game = 1),
               avg(no_dh_game) FILTER (WHERE season < 2022),
               avg(is_night), avg((is_night = retro_night)::INT) FILTER (WHERE retro_night IS NOT NULL),
               avg(twilight_start),
               avg((team_starter_pitches_r20 IS NOT NULL)::INT) FILTER (WHERE season >= {PITCHES_FIRST_SEASON}),
               avg(team_starter_pitches_r20)
        FROM {TABLE}
        """
    ).fetchone()
    starts = connection.execute(
        'SELECT count("homeSP_ID") + count("awaySP_ID") FROM silver.game_boxscore'
    ).fetchone()
    assert row is not None and starts is not None
    return ContextInputsReport(
        rows=int(row[0]),
        starts=int(starts[0]),
        duplicate_starts=int(row[0]) - int(row[1]),
        without_zone=int(row[2]),
        dh_era_pitcher_bats=int(row[3]),
        no_dh_share_before_2022=float(row[4]),
        night_share=float(row[5]),
        night_agreement=float(row[6]),
        twilight_share=float(row[7]),
        hook_share=float(row[8]),
        mean_hook_pitches=float(row[9]),
    )


def enforce(
    connection: duckdb.DuckDBPyConnection, report: ContextInputsReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_starts", report.rows - report.starts, 0, 0),
        range_rule("duplicate_starts", report.duplicate_starts, 0, 0),
        range_rule("without_zone", report.without_zone, 0, 0),
        range_rule("dh_era_pitcher_bats", report.dh_era_pitcher_bats, 0, 0),
        range_rule("no_dh_share_before_2022", report.no_dh_share_before_2022, 0.2, 0.6),
        range_rule("night_share", report.night_share, 0.5, 0.85),
        range_rule("night_agreement", report.night_agreement, 0.9, 1.0),
        range_rule("twilight_share", report.twilight_share, 0.02, 0.4),
        range_rule("hook_share", report.hook_share, 0.98, 1.0),
        range_rule("mean_hook_pitches", report.mean_hook_pitches, 70.0, 100.0),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Strikeout context inputs")
        materialize(connection, build_frame(load_inputs(connection)))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Strikeout context inputs")
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    arguments = parser.parse_args(argv)
    if not arguments.report:
        build()
        return 0
    with connect(read_only=True) as connection:
        report = quality_report(connection)
        print(report.model_dump())
        enforce(connection, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
