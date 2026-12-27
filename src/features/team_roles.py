"""``gold.team_roles``: how the team's relief corps, defence and manager have been behaving.

Research-list items 30, 47, 48, 49 and 55, one row per game (``home_<c>``, ``away_<c>``,
``<c>_diff``; :mod:`src.features.datapoint_common`). Every value describes a team's *previous*
games of the same season (the hook, of its previous games across seasons).

==============================  ===================================================================
item 49                         ``bp_k_pct_r20``: strikeouts per plate appearance of the team's
                                relievers (every pitcher but that game's starter) over its previous
                                :attr:`RolesSettings.bullpen_games` games; ``bp_whiff_pct_r20``:
                                their misses per swing
item 55                         ``der_r30``: defensive efficiency over the previous
                                :attr:`RolesSettings.defense_games` games: of the balls in play
                                that were not home runs, the share turned into outs
item 30                         ``pp_pitched_share_r30``: the share of the team's previous
                                :attr:`RolesSettings.position_player_games` games in which a
                                *position player pitched* (see below)
item 48                         ``closer_days_rest`` and ``closer_pitches_2d``: for the team's
                                closer (see below), the days since he last pitched (at most
                                :attr:`RolesSettings.rest_cap_days`) and his pitches over the two
                                calendar days before the game
item 47                         ``team_starter_pitches_r20``, ``team_starter_bf_r20`` and
                                ``team_tto3_share_r20``: the manager-hook proxy of
                                :mod:`src.strikeouts.strikeout_context_inputs` (no managers are
                                held), for all four models
==============================  ===================================================================

**Position player pitching.** A relief appearance of at least :attr:`RolesSettings.min_pitches`
pitches whose mean release speed (rounded to 4 decimals, so an exact 80.0 is the same on every
thread count) is below :attr:`RolesSettings.position_player_mph`, by a pitcher who had **started a
game at a fielding position or as the designated hitter** (``silver.lineup_actual``) on or before
that day, and who has never, in an earlier appearance, averaged
:attr:`RolesSettings.real_pitcher_mph` or more. The lineup condition is what separates a catcher
or shortstop on the mound from a soft-tossing reliever: a speed rule alone flags submariners and
knuckleballers (Tyler Rogers alone made 289 of 2,273 slow relief outings) and was replaced after
the independent validation of 2026-10-30. A bench player who has never started is missed.

**Closer.** The reliever with the most *save-situation entries* (first pitch in the 9th inning or
later with his team ahead by 1 to 3 runs) in the team's previous
:attr:`RolesSettings.closer_games` games of the season, at least
:attr:`RolesSettings.min_closer_entries` of them (ties go to the lower pitcher id). His rest is
read from every appearance he made before the game, whichever team he was with.

Leakage (README §4). Windows hold earlier games only, in ``game_start`` then ``game_pk`` order;
a game finished on a later day (``silver.finished_later``) keeps its slot and adds nothing, to
the windows, to a pitcher's rest or to what a pitcher has "never" done.

CLI
---
    python -m src.features.team_roles           # build and enforce the gates
    python -m src.features.team_roles --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from itertools import pairwise
from typing import Any, Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import ALL_COUNTED, SqlText
from src.features.datapoint_common import FamilySpec, pivot_sides
from src.statcast.coverage import PITCHES_FIRST_SEASON
from src.statcast.statcast_sql import SWING, WHIFF
from src.strikeouts.strikeout_context_inputs import HOOK_COLUMNS, team_hook, team_starts_sql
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

TABLE: Final[str] = "gold.team_roles"
BUILDER_COMMAND: Final[str] = "python -m src.features.team_roles"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/team_roles.py",
    "src/features/datapoint_common.py",
    "src/statcast/statcast_sql.py",
    "src/core/functions.py",
    "src/strikeouts/strikeout_context_inputs.py",
    "src/strikeouts/strikeout_windows.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/statcast/coverage.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.games",
    "silver.team_game",
    "silver.pitches",
    "silver.game_boxscore",
    "silver.lineup_actual",
    "gold.pitcher_appearance",
    FINISHED_LATER_TABLE,
)

THROWN: Final[SqlText] = "description NOT IN ('automatic_ball', 'automatic_strike')"
PA_END: Final[SqlText] = "events IS NOT NULL AND events NOT IN ('truncated_pa', 'game_advisory')"
STRIKEOUT_EVENT: Final[SqlText] = "events IN ('strikeout', 'strikeout_double_play')"
OUT_EVENTS: Final[tuple[str, ...]] = (
    "field_out", "force_out", "grounded_into_double_play", "double_play", "sac_fly", "sac_bunt",
    "fielders_choice_out", "triple_play", "sac_fly_double_play", "sac_bunt_double_play",
)  # fmt: skip
SAFE_EVENTS: Final[tuple[str, ...]] = (
    "single",
    "double",
    "triple",
    "field_error",
    "fielders_choice",
)
"""Balls in play that are not outs and not home runs (catcher interference and home runs are not
balls in play for the defence)."""

SIDE_COLUMNS: Final[tuple[str, ...]] = (
    "bp_k_pct_r20", "bp_whiff_pct_r20", "der_r30", "pp_pitched_share_r30", "closer_days_rest",
    "closer_pitches_2d", *HOOK_COLUMNS,
)  # fmt: skip
SPEC: Final[FamilySpec] = FamilySpec(
    name="team_roles",
    table=TABLE,
    builder_command=BUILDER_COMMAND,
    items={
        30: ("pp_pitched_share_r30",),
        47: HOOK_COLUMNS,
        48: ("closer_days_rest", "closer_pitches_2d"),
        49: ("bp_k_pct_r20", "bp_whiff_pct_r20"),
        55: ("der_r30",),
    },
    side_columns=SIDE_COLUMNS,
)


class RolesSettings(BaseModel):
    """Windows and thresholds (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    bullpen_games: int = 20
    min_bullpen_pa: float = 100.0
    min_bullpen_swings: float = 200.0
    defense_games: int = 30
    min_balls_in_play: float = 200.0
    position_player_games: int = 30
    min_position_player_games: int = 10
    min_pitches: int = 3
    position_player_mph: float = 80.0
    real_pitcher_mph: float = 85.0
    closer_games: int = 20
    min_closer_entries: int = 2
    save_entry_inning: int = 9
    save_lead: tuple[int, int] = (1, 3)
    rest_cap_days: int = 10


SETTINGS: Final[RolesSettings] = RolesSettings()


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def appearance_lines_sql() -> SqlText:
    """One row per (game, pitcher): pitches, mean speed and the state at his first pitch.

    ``is_home`` is the pitching side. ``entry_lead`` is the pitching team's lead (negative when
    behind) at his first pitch.
    """
    return f"""
        WITH fielders AS (
            SELECT l.mlbam_id, min(g.local_date) AS first_position_date
            FROM silver.lineup_actual l JOIN silver.games g USING (game_pk)
            WHERE l.fielding_pos BETWEEN 2 AND 10 GROUP BY l.mlbam_id
        )
        SELECT p.game_pk, p.pitcher AS pitcher_id, (p.inning_topbot = 'Top') AS is_home,
               count(*) AS pitches, round(avg(p.release_speed), 4) AS mean_speed,
               arg_min(p.inning, p.at_bat_number * 1000 + p.pitch_number) AS entry_inning,
               arg_min(p.fld_score - p.bat_score, p.at_bat_number * 1000 + p.pitch_number)
                   AS entry_lead,
               fielders.first_position_date,
               bool_or(p.pitcher = CASE WHEN p.inning_topbot = 'Top' THEN b."homeSP_ID"
                                        ELSE b."awaySP_ID" END) AS is_starter
        FROM silver.pitches p
        LEFT JOIN silver.game_boxscore b USING (game_pk)
        LEFT JOIN fielders ON fielders.mlbam_id = p.pitcher
        WHERE p.{THROWN}
        GROUP BY p.game_pk, p.pitcher, (p.inning_topbot = 'Top'), fielders.first_position_date
    """


def team_lines_sql() -> SqlText:
    """One row per (game, fielding side): the bullpen's results and the defence's balls in play.

    The bullpen's plate appearances, strikeouts, swings and misses (every pitcher but the side's
    starter) and the balls in play the defence faced (all pitchers).
    """
    outs = ", ".join(f"'{event}'" for event in OUT_EVENTS)
    safe = ", ".join(f"'{event}'" for event in SAFE_EVENTS)
    bullpen = (
        'p.pitcher <> CASE WHEN p.inning_topbot = \'Top\' THEN b."homeSP_ID" ELSE b."awaySP_ID" END'
    )
    return f"""
        SELECT p.game_pk, (p.inning_topbot = 'Top') AS is_home,
               count(*) FILTER (WHERE {bullpen} AND {PA_END}) AS bp_pa,
               count(*) FILTER (WHERE {bullpen} AND {STRIKEOUT_EVENT}) AS bp_k,
               count(*) FILTER (WHERE {bullpen} AND {SWING}) AS bp_swings,
               count(*) FILTER (WHERE {bullpen} AND {WHIFF}) AS bp_whiffs,
               count(*) FILTER (WHERE p.events IN ({outs})) AS bip_outs,
               count(*) FILTER (WHERE p.events IN ({outs}) OR p.events IN ({safe})) AS bip
        FROM silver.pitches p
        JOIN silver.game_boxscore b USING (game_pk)
        WHERE p.{THROWN}
        GROUP BY p.game_pk, (p.inning_topbot = 'Top')
    """


def team_games_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per (game, team): the schedule slot. ``counted`` is on ``g.game_pk``."""
    return f"""
        SELECT t.game_pk, CAST(g.season AS INTEGER) AS season, g.game_date AS game_start,
               g.local_date, t.team_id, t.is_home, {counted} AS counted
        FROM silver.team_game t JOIN silver.games g USING (game_pk)
        ORDER BY g.game_date, t.game_pk, t.is_home
    """


# ---------------------------------------------------------------------------
# Pieces (pandas)
# ---------------------------------------------------------------------------
def ordered(rows: pd.DataFrame) -> pd.DataFrame:
    """Team-games sorted by team, season, ``game_start``, ``game_pk`` (a fresh index)."""
    out = rows.copy()
    out["game_start"] = pd.to_datetime(out["game_start"])
    return out.sort_values(
        ["team_id", "season", "game_start", "game_pk"], kind="stable"
    ).reset_index(drop=True)


def ratio_window(
    rows: pd.DataFrame,
    numerator: str,
    denominator: str,
    window: int,
    minimum: float,
) -> pd.Series[float]:
    """Windowed ratio of two columns over each team-season's previous games (rows ordered).

    The sum of ``numerator`` over the previous ``window`` games of the team and season, divided by
    the sum of ``denominator``; empty below ``minimum``. Uncounted games add nothing.
    """
    counted = rows["counted"].astype(bool)
    values = pd.DataFrame(
        {
            "top": rows[numerator].astype(float).fillna(0.0).where(counted, 0.0),
            "bottom": rows[denominator].astype(float).fillna(0.0).where(counted, 0.0),
        }
    )
    sums = lagged_window_sums(values, [rows["team_id"], rows["season"]], window)
    bottom = sums["bottom"].where(sums["bottom"] >= minimum)
    ratio: pd.Series[float] = sums["top"] / bottom
    return ratio


def position_player_flags(
    appearances: pd.DataFrame, settings: RolesSettings = SETTINGS
) -> pd.Series[bool]:
    """Whether each appearance is a position player pitching (see the module docstring).

    ``appearances`` holds ``pitcher_id``, ``game_start``, ``local_date``, ``game_pk``, ``pitches``,
    ``mean_speed``, ``first_position_date``, ``is_starter`` and ``counted``, in any order; the
    result is indexed like it.
    """
    rows = appearances.sort_values(["pitcher_id", "game_start", "game_pk"], kind="stable")
    usable = rows["counted"].astype(bool) & (rows["pitches"] >= settings.min_pitches)
    speed = rows["mean_speed"].astype(float).where(usable)
    best_before = speed.groupby(rows["pitcher_id"], sort=False).cummax()
    best_before = best_before.groupby(rows["pitcher_id"], sort=False).shift(1)
    best_before = best_before.groupby(rows["pitcher_id"], sort=False).ffill()
    fielder = pd.to_datetime(rows["first_position_date"]) <= pd.to_datetime(rows["local_date"])
    flag = (
        usable
        & fielder
        & ~rows["is_starter"].astype(bool)
        & (speed < settings.position_player_mph)
        & (best_before.isna() | (best_before < settings.real_pitcher_mph))
    )
    return flag.reindex(appearances.index)


class PitcherHistory(NamedTuple):
    """One pitcher's counted appearances, oldest first."""

    starts: NDArray[np.datetime64]
    days: NDArray[np.datetime64]
    pitches: NDArray[np.float64]


def save_entries(
    appearances: pd.DataFrame, settings: RolesSettings = SETTINGS
) -> dict[tuple[int, int], list[int]]:
    """Save-situation entries by ``(team_id, game_pk)`` (counted games only).

    The relievers who came in with a 1-3 run lead in the 9th inning or later.
    """
    low, high = settings.save_lead
    counted = appearances["counted"].astype(bool)
    entered = (
        counted
        & ~appearances["is_starter"].astype(bool)
        & (appearances["entry_inning"] >= settings.save_entry_inning)
        & appearances["entry_lead"].between(low, high)
    )
    found: dict[tuple[int, int], list[int]] = {}
    for team, game, pitcher in appearances.loc[
        entered, ["team_id", "game_pk", "pitcher_id"]
    ].itertuples(index=False):
        found.setdefault((int(team), int(game)), []).append(int(pitcher))
    return found


def pitcher_histories(appearances: pd.DataFrame) -> dict[int, PitcherHistory]:
    """Every pitcher's counted appearances (start time, date, pitches), oldest first."""
    apps = appearances[appearances["counted"].astype(bool)].sort_values(
        ["pitcher_id", "game_start", "game_pk"], kind="stable"
    )
    pitcher = apps["pitcher_id"].to_numpy()
    starts = pd.to_datetime(apps["game_start"]).to_numpy("datetime64[ns]")
    days = pd.to_datetime(apps["local_date"]).to_numpy("datetime64[D]")
    pitches = apps["pitches"].to_numpy(dtype=np.float64)
    bounds = [0, *(np.flatnonzero(pitcher[1:] != pitcher[:-1]) + 1).tolist(), len(pitcher)]
    return {
        int(pitcher[low]): PitcherHistory(starts[low:high], days[low:high], pitches[low:high])
        for low, high in pairwise(bounds)
    }


def choose_closer(counts: Counter[int], minimum: int) -> int | None:
    """The pitcher with the most save entries in ``counts`` (ties to the lower id), if enough."""
    ranked = sorted(
        ((n, pitcher) for pitcher, n in counts.items() if n > 0), key=lambda t: (-t[0], t[1])
    )
    if not ranked or ranked[0][0] < minimum:
        return None
    return ranked[0][1]


def rest_before(
    history: PitcherHistory, start: pd.Timestamp, day: pd.Timestamp, settings: RolesSettings
) -> tuple[float, float]:
    """``(days since his last earlier appearance, pitches over the two days before day)``."""
    now = np.datetime64(start, "ns")
    today = np.datetime64(day, "D")
    earlier = int(np.searchsorted(history.starts, now, side="left"))
    rest = np.nan
    if earlier:
        gap = (today - history.days[earlier - 1]) / np.timedelta64(1, "D")
        rest = min(float(gap), float(settings.rest_cap_days))
    recent = (history.days[:earlier] >= today - np.timedelta64(2, "D")) & (
        history.days[:earlier] < today
    )
    return rest, float(history.pitches[:earlier][recent].sum())


def closer_features(
    team_games: pd.DataFrame, appearances: pd.DataFrame, settings: RolesSettings = SETTINGS
) -> pd.DataFrame:
    """``closer_days_rest`` and ``closer_pitches_2d`` for every team-game (``game_pk``, ``team_id``).

    ``team_games`` holds ``game_pk``, ``season``, ``game_start``, ``local_date``, ``team_id``,
    ``counted``; ``appearances`` holds ``game_pk``, ``pitcher_id``, ``team_id``, ``game_start``,
    ``local_date``, ``pitches``, ``entry_inning``, ``entry_lead``, ``is_starter``, ``counted``.
    """
    games = ordered(team_games)
    entries = save_entries(appearances, settings)
    histories = pitcher_histories(appearances)
    rest = np.full(len(games), np.nan)
    pitches = np.full(len(games), np.nan)
    for _, block in games.groupby(["team_id", "season"], sort=False):
        counts: Counter[int] = Counter()
        slots = list(block.index)
        for position, row in enumerate(slots):
            if position > 0:  # the previous game's save entries enter the window
                counts.update(_entries_of(block.loc[slots[position - 1]], entries))
            if position > settings.closer_games:  # the oldest game leaves it
                counts.subtract(
                    _entries_of(block.loc[slots[position - settings.closer_games - 1]], entries)
                )
            closer = choose_closer(counts, settings.min_closer_entries)
            if closer is not None:
                rest[row], pitches[row] = rest_before(
                    histories[closer],
                    block.loc[row, "game_start"],
                    block.loc[row, "local_date"],
                    settings,
                )
    return pd.DataFrame(
        {
            "game_pk": games["game_pk"],
            "team_id": games["team_id"],
            "closer_days_rest": rest,
            "closer_pitches_2d": pitches,
        }
    )


def _entries_of(game: pd.Series[Any], entries: dict[tuple[int, int], list[int]]) -> list[int]:
    """The save-entry pitchers of a team-game row (none if it was not counted)."""
    if not bool(game["counted"]):
        return []
    return entries.get((int(str(game["team_id"])), int(str(game["game_pk"]))), [])


def build_frame(
    team_games: pd.DataFrame,
    team_lines: pd.DataFrame,
    appearances: pd.DataFrame,
    team_starts: pd.DataFrame,
    settings: RolesSettings = SETTINGS,
) -> pd.DataFrame:
    """The table: one row per game, ``game_pk`` then :attr:`FamilySpec.model_columns`.

    ``appearances`` is :func:`appearance_lines_sql` plus ``team_id``, ``game_start``,
    ``local_date`` and ``counted`` for its game and side (see :func:`load_inputs`).
    """
    rows = ordered(team_games).merge(team_lines, on=["game_pk", "is_home"], how="left")
    flags = appearances.assign(pp=position_player_flags(appearances, settings))
    pp_games = flags.groupby(["game_pk", "team_id"])["pp"].any().rename("pp_pitched").reset_index()
    rows = rows.merge(pp_games, on=["game_pk", "team_id"], how="left")
    rows["pp_pitched"] = rows["pp_pitched"].astype(float).fillna(0.0)
    rows["one"] = 1.0
    rows["bp_k_pct_r20"] = ratio_window(
        rows, "bp_k", "bp_pa", settings.bullpen_games, settings.min_bullpen_pa
    )
    rows["bp_whiff_pct_r20"] = ratio_window(
        rows, "bp_whiffs", "bp_swings", settings.bullpen_games, settings.min_bullpen_swings
    )
    rows["der_r30"] = ratio_window(
        rows, "bip_outs", "bip", settings.defense_games, settings.min_balls_in_play
    )
    rows["pp_pitched_share_r30"] = ratio_window(
        rows,
        "pp_pitched",
        "one",
        settings.position_player_games,
        settings.min_position_player_games,
    )
    closers = closer_features(rows, appearances, settings)
    hook = team_hook(team_starts)
    rows = rows.merge(closers, on=["game_pk", "team_id"], how="left", validate="one_to_one")
    rows = rows.merge(hook, on=["game_pk", "team_id"], how="left", validate="one_to_one")
    sides = pivot_sides(rows, list(SIDE_COLUMNS))
    return sides[["game_pk", *SPEC.model_columns]]


# ---------------------------------------------------------------------------
# Build and gates
# ---------------------------------------------------------------------------
def load_inputs(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """``(team_games, team_lines, appearances, team_starts)``, read on one DuckDB thread."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        counted = counted_condition(connection, "g.game_pk")
        team_games = connection.execute(team_games_sql(counted)).df()
        lines = connection.execute(team_lines_sql()).df()
        appearances = connection.execute(appearance_lines_sql()).df()
        starts = connection.execute(
            team_starts_sql(counted_condition(connection, "a.game_pk"))
        ).df()
    finally:
        connection.execute(f"SET threads = {threads}")
    slots = team_games[["game_pk", "team_id", "is_home", "game_start", "local_date", "counted"]]
    appearances = appearances.merge(slots, on=["game_pk", "is_home"], how="inner")
    return team_games, lines, appearances, starts


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_team_roles_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT f.* FROM _team_roles_frame f JOIN silver.games g USING (game_pk) "
            "ORDER BY g.game_date, f.game_pk",
        )
    finally:
        connection.unregister("_team_roles_frame")


class RolesReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    games: int
    duplicate_games: int
    mean_bullpen_k_pct: float
    mean_bullpen_whiff_pct: float
    mean_der: float
    mean_pp_share: float
    closer_found_share: float
    mean_closer_rest: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> RolesReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT game_pk),
               avg((home_bp_k_pct_r20 + away_bp_k_pct_r20) / 2),
               avg((home_bp_whiff_pct_r20 + away_bp_whiff_pct_r20) / 2),
               avg((home_der_r30 + away_der_r30) / 2),
               avg((home_pp_pitched_share_r30 + away_pp_pitched_share_r30) / 2),
               avg((home_closer_days_rest IS NOT NULL)::INT) FILTER (WHERE g.season >= {PITCHES_FIRST_SEASON}),
               avg(home_closer_days_rest)
        FROM {TABLE} JOIN silver.games g USING (game_pk)
        """
    ).fetchone()
    games = connection.execute("SELECT count(*) FROM silver.games").fetchone()
    assert row is not None and games is not None
    return RolesReport(
        rows=int(row[0]), games=int(games[0]), duplicate_games=int(row[0]) - int(row[1]),
        mean_bullpen_k_pct=float(row[2]), mean_bullpen_whiff_pct=float(row[3]),
        mean_der=float(row[4]), mean_pp_share=float(row[5]), closer_found_share=float(row[6]),
        mean_closer_rest=float(row[7]),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: RolesReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_games", report.rows - report.games, 0, 0),
        range_rule("duplicate_games", report.duplicate_games, 0, 0),
        range_rule("mean_bullpen_k_pct", report.mean_bullpen_k_pct, 0.18, 0.30),
        range_rule("mean_bullpen_whiff_pct", report.mean_bullpen_whiff_pct, 0.18, 0.34),
        range_rule("mean_der", report.mean_der, 0.65, 0.76),
        range_rule("mean_pp_share", report.mean_pp_share, 0.005, 0.15),
        range_rule("closer_found_share", report.closer_found_share, 0.6, 1.0),
        range_rule("mean_closer_rest", report.mean_closer_rest, 1.0, 6.0),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Team roles")
        materialize(connection, build_frame(*load_inputs(connection)))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Team roles")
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
