"""``gold.game_setting``: the game's clock, rules, pace and crowd, one row per game.

Research-list items 45/93, 57, 64, 66, 68 and 92, for all four models (the strikeout model had
the clock and rule items only, in ``gold.strikeout_context_inputs``; this family reuses that
module's validated functions and adds the two history items).

==============================  ===================================================================
items 45 / 93                   ``no_dh_game``: 1 when pitchers bat for both sides
item 57                         ``is_night``: the local scheduled start is at or after 17:00
item 64                         ``local_start_hour`` and ``twilight_start`` (16:00-18:59 local)
item 92                         ``era_pitch_clock`` (season >= 2023) and ``era_abs`` (>= 2026)
item 66                         ``pace_min_r20`` (team column): the mean duration, in minutes, of
                                the team's previous :attr:`SettingSettings.history_games` games
                                this season
item 68                         ``home_attendance_pct_r20`` (game column): the home team's mean
                                attendance as a share of capacity over its previous
                                :attr:`SettingSettings.history_games` home games this season (an
                                attendance of 0 is treated as missing)
==============================  ===================================================================

The definitions of the first four are those of :mod:`src.strikeouts.strikeout_context_inputs`
(its docstring has the time-zone and no-DH rules); they are known before the game.

**History items and leakage (README §4).** Duration and attendance are facts about a game
already played (``bronze.mlb_schedule_info``, the MLB schedule). They enter a later game only:
each window holds the team's *previous* games of the same season in ``game_start``, ``game_pk``
order, so the 2023 pitch-clock change does not leak into April, and a game finished on a later
day (``silver.finished_later``) keeps its slot and adds nothing. A window needs
:attr:`SettingSettings.min_games` games with a value, else the value is empty (a team's first
games of a season).

CLI
---
    python -m src.features.game_setting           # build and enforce the gates
    python -m src.features.game_setting --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import ALL_COUNTED, SqlText
from src.features.datapoint_common import FamilySpec, pivot_sides
from src.strikeouts.strikeout_context_inputs import CONTEXT_COLUMNS, game_context, games_sql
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

TABLE: Final[str] = "gold.game_setting"
BUILDER_COMMAND: Final[str] = "python -m src.features.game_setting"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/game_setting.py",
    "src/features/datapoint_common.py",
    "src/strikeouts/strikeout_context_inputs.py",
    "src/strikeouts/strikeout_windows.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/statcast/coverage.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.games",
    "silver.team_game",
    "silver.game_boxscore",
    "silver.game_crosswalk",
    "silver.lineup_actual",
    "bronze.retro_games",
    "bronze.mlb_schedule_info",
    FINISHED_LATER_TABLE,
)

SIDE_COLUMNS: Final[tuple[str, ...]] = ("pace_min_r20",)
GAME_COLUMNS: Final[tuple[str, ...]] = (
    "no_dh_game", "is_night", "local_start_hour", "twilight_start", "era_pitch_clock", "era_abs",
    "home_attendance_pct_r20",
)  # fmt: skip
SPEC: Final[FamilySpec] = FamilySpec(
    name="game_setting",
    table=TABLE,
    builder_command=BUILDER_COMMAND,
    items={
        45: ("no_dh_game",),
        93: ("no_dh_game",),
        57: ("is_night",),
        64: ("local_start_hour", "twilight_start"),
        66: ("pace_min_r20",),
        68: ("home_attendance_pct_r20",),
        92: ("era_pitch_clock", "era_abs"),
    },
    side_columns=SIDE_COLUMNS,
    game_columns=GAME_COLUMNS,
)


class SettingSettings(BaseModel):
    """History windows (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    history_games: int = 20
    min_games: int = 5
    """Games with a value a window needs; fewer leave the value empty. A team's first 5 home games
    of a season therefore have no crowd history: 5 / 81 = 6.2%, so 93.8% of games are filled."""


SETTINGS: Final[SettingSettings] = SettingSettings()


def team_games_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per (game, team): duration, attendance, capacity. ``counted`` is on ``g.game_pk``."""
    return f"""
        SELECT t.game_pk, CAST(g.season AS INTEGER) AS season, g.game_date AS game_start,
               t.team_id, t.is_home, v.game_duration_minutes AS duration,
               v.attendance, v.capacity, {counted} AS counted
        FROM silver.team_game t
        JOIN silver.games g USING (game_pk)
        LEFT JOIN bronze.mlb_schedule_info v USING (game_pk)
        ORDER BY g.game_date, t.game_pk, t.is_home
    """


def _ordered(rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    out["game_start"] = pd.to_datetime(out["game_start"])
    return out.sort_values(
        ["team_id", "season", "game_start", "game_pk"], kind="stable"
    ).reset_index(drop=True)


def _window_mean(
    rows: pd.DataFrame, value: pd.Series[float], settings: SettingSettings
) -> pd.Series[float]:
    """Mean of ``value`` over each row's previous games of its team and season (rows ordered).

    Rows that are not counted, or have no value, add nothing; fewer than ``min_games`` rows with a
    value leave the mean empty.
    """
    valid = rows["counted"].astype(bool) & value.notna()
    values = pd.DataFrame({"count": valid.astype(float), "total": value.where(valid, 0.0)})
    keys = [rows["team_id"], rows["season"]]
    sums = lagged_window_sums(values, keys, settings.history_games)
    count = sums["count"].where(sums["count"] >= settings.min_games)
    mean: pd.Series[float] = sums["total"] / count
    return mean


def pace_features(team_games: pd.DataFrame, settings: SettingSettings = SETTINGS) -> pd.DataFrame:
    """``game_pk``, ``team_id`` and ``pace_min_r20`` for every team-game."""
    rows = _ordered(team_games)
    return pd.DataFrame(
        {
            "game_pk": rows["game_pk"],
            "team_id": rows["team_id"],
            "pace_min_r20": _window_mean(rows, rows["duration"].astype(float), settings),
        }
    )


def crowd_features(team_games: pd.DataFrame, settings: SettingSettings = SETTINGS) -> pd.DataFrame:
    """``game_pk`` and ``home_attendance_pct_r20``: the home team's previous home games' crowds.

    A game's value is the mean attendance share of capacity over the home team's previous
    ``history_games`` *home* games of the season (the windows run over home games only). An
    attendance of 0 is a missing value, not an empty park: it appears in every season at big-market
    parks (Citi Field, Yankee Stadium...), 140 times in all, and adds nothing.
    """
    home = _ordered(team_games[team_games["is_home"].astype(bool)])
    capacity = home["capacity"].astype(float)
    attendance = home["attendance"].astype(float)
    share = (attendance / capacity).where((capacity > 0) & (attendance > 0))
    return pd.DataFrame(
        {"game_pk": home["game_pk"], "home_attendance_pct_r20": _window_mean(home, share, settings)}
    )


def build_frame(
    games: pd.DataFrame, team_games: pd.DataFrame, settings: SettingSettings = SETTINGS
) -> pd.DataFrame:
    """The table: one row per game, ``game_pk`` then :attr:`FamilySpec.model_columns`.

    ``games`` is :func:`~src.strikeouts.strikeout_context_inputs.games_sql` joined to the
    games' ``season`` and ``game_start``.
    """
    clock = game_context(games)[["game_pk", *CONTEXT_COLUMNS]]
    pace = pace_features(team_games, settings)
    pace = team_games[["game_pk", "team_id", "is_home"]].merge(pace, on=["game_pk", "team_id"])
    sides = pivot_sides(pace, list(SIDE_COLUMNS))
    crowd = crowd_features(team_games, settings)
    out = (
        clock.merge(sides, on="game_pk", how="left", validate="one_to_one")
        .merge(crowd, on="game_pk", how="left", validate="one_to_one")
    )  # fmt: skip
    return out[["game_pk", *SPEC.model_columns]]


# ---------------------------------------------------------------------------
# Build and gates
# ---------------------------------------------------------------------------
GAMES_SQL: Final[SqlText] = f"""
    SELECT s.*, CAST(g.season AS INTEGER) AS season, g.game_date AS game_start
    FROM ({games_sql()}) s JOIN silver.games g USING (game_pk)
"""


def load_inputs(connection: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(games, team_games)``, read on one DuckDB thread (the sums are then identical every build)."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        counted = counted_condition(connection, "g.game_pk")
        return (
            connection.execute(GAMES_SQL).df(),
            connection.execute(team_games_sql(counted)).df(),
        )
    finally:
        connection.execute(f"SET threads = {threads}")


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_game_setting_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT f.* FROM _game_setting_frame f JOIN silver.games g USING (game_pk) "
            "ORDER BY g.game_date, f.game_pk",
        )
    finally:
        connection.unregister("_game_setting_frame")


class SettingReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    games: int
    duplicate_games: int
    without_clock: int
    dh_era_pitcher_bats: int
    night_share: float
    mean_pace_minutes: float
    pace_filled_share: float
    mean_attendance_pct: float
    attendance_filled_share: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> SettingReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT game_pk), count(*) FILTER (WHERE local_start_hour IS NULL),
               count(*) FILTER (WHERE no_dh_game = 1 AND game_pk IN
                                   (SELECT game_pk FROM silver.games WHERE season >= 2022)),
               avg(is_night), avg((home_pace_min_r20 + away_pace_min_r20) / 2),
               avg((home_pace_min_r20 IS NOT NULL)::INT), avg(home_attendance_pct_r20),
               avg((home_attendance_pct_r20 IS NOT NULL)::INT)
        FROM {TABLE}
        """
    ).fetchone()
    games = connection.execute("SELECT count(*) FROM silver.games").fetchone()
    assert row is not None and games is not None
    return SettingReport(
        rows=int(row[0]), games=int(games[0]), duplicate_games=int(row[0]) - int(row[1]),
        without_clock=int(row[2]), dh_era_pitcher_bats=int(row[3]), night_share=float(row[4]),
        mean_pace_minutes=float(row[5]), pace_filled_share=float(row[6]),
        mean_attendance_pct=float(row[7]), attendance_filled_share=float(row[8]),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: SettingReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_games", report.rows - report.games, 0, 0),
        range_rule("duplicate_games", report.duplicate_games, 0, 0),
        range_rule("without_clock", report.without_clock, 0, 0),
        range_rule("dh_era_pitcher_bats", report.dh_era_pitcher_bats, 0, 0),
        range_rule("night_share", report.night_share, 0.5, 0.85),
        range_rule("mean_pace_minutes", report.mean_pace_minutes, 150.0, 190.0),
        range_rule("pace_filled_share", report.pace_filled_share, 0.95, 1.0),
        range_rule("mean_attendance_pct", report.mean_attendance_pct, 0.45, 1.0),
        range_rule("attendance_filled_share", report.attendance_filled_share, 0.92, 0.95),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Game setting")
        games, team_games = load_inputs(connection)
        materialize(connection, build_frame(games, team_games))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Game setting")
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
