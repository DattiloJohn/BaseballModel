"""Per-game Statcast aggregates computed in DuckDB — the data-access layer of the features.

Pitch-level Statcast (~5.7 M regular-season pitches in ``silver.pitches``) is reduced to
per-game sums and counts entirely inside DuckDB, so the pitches never enter pandas:

``gold.team_game_statcast``     per (game, batting team): batted-ball quality, swings,
                                whiffs, CSW, plus vs-LHP/vs-RHP splits.
``gold.team_batting_statcast``  per (game, batting side): wOBA/xwOBA components, pull-air,
                                plate discipline for both batter and pitcher side.
``gold.sp_game_statcast``       per (game, starting pitcher): stuff and contact allowed.
``gold.sp_platoon``             per (game, starter, batter hand): wOBA/xwOBA allowed.

Aggregates keep ``*_sum`` and paired non-null counts rather than ratios, so the rolling
step can form Σvalue / Σcount means over any window. Sums over an empty filtered set are
COALESCEd to 0 where they pair with a count: SQL's SUM of nothing is NULL while COUNT is 0,
and pandas would then average the 0 denominator but skip the NULL numerator, inflating
the ratio (it once produced a 268 mph "average exit velocity" for games with no batted-ball
tracking such as the Tokyo Dome and Field of Dreams).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Final, NamedTuple

import duckdb
import pandas as pd

from src.config import get_logger, get_settings
from src.functions import BARREL_CODE, HARD_HIT_MPH, SWING_DESCRIPTIONS, WHIFF_DESCRIPTIONS
from src.sql_helpers import SqlText, sql_in_list, table_exists
from src.teams import ATHLETICS_RENAME_SEASON, ATHLETICS_RENAMED, STATCAST_ABBR_TO_FULLNAME
from src.warehouse_meta import TableBuild, read_build_state, record_build, table_freshness

logger = get_logger(__name__)

PITCHER_HANDS: Final[tuple[tuple[str, str], ...]] = (("vsL", "L"), ("vsR", "R"))
"""(column suffix, ``p_throws`` value) pairs for the opposing-pitcher-hand splits."""

FASTBALL_TYPES_FOR_STARTER_STUFF: Final[tuple[str, ...]] = ("FF", "SI", "FT", "FA")
"""Fastball pitch types for the starter Statcast block (includes legacy FT/FA codes)."""

AGGREGATE_SOURCES: Final[tuple[str, ...]] = (
    "src/statcast_aggregates.py",
    "src/functions.py",
    "src/sql_helpers.py",
    "src/teams.py",
)
"""Source files whose contents determine the lazily materialised gold aggregates."""

BATTING_OFFENSE_SPLIT_COMPONENTS: Final[tuple[str, ...]] = (
    "bat_woba_num",
    "bat_woba_den",
    "bat_xwoba_num",
    "bat_xwobacon_sum",
    "bat_xslg_sum",
    "bat_xba_sum",
    "bat_bip",
    "bat_bbe_n",
    "bat_pull_air_n",
)
BATTING_DISCIPLINE_SPLIT_COMPONENTS: Final[tuple[str, ...]] = (
    "bat_pitches",
    "bat_pitches_in_zone",
    "bat_pitches_out_zone",
    "bat_z_swings",
    "bat_o_swings",
    "bat_swings",
    "bat_whiffs",
)
TEAM_GAME_SPLIT_COMPONENTS: Final[tuple[str, ...]] = (
    "sweet_spot_count",
    "csw_count",
    "pitch_count",
    "exit_velocity_sum",
    "exit_velocity_nonnull_count",
    "is_hard_hit_sum",
    "is_barrel_sum",
    "is_ground_ball_sum",
    "batted_events_count",
)

# Spray angle in degrees: negative = left field, positive = right field. Inlined rather
# than using the warehouse's spray_angle() macro because the pitches may be read through
# an in-memory connection that does not have the macro.
_SPRAY_ANGLE = "degrees(atan2(hc_x - 125.42, 198.27 - hc_y))"
_PULLED_TO_PULL_FIELD = (
    f"((stand = 'R' AND {_SPRAY_ANGLE} < -15) OR (stand = 'L' AND {_SPRAY_ANGLE} >  15))"
)
_TRACKED_BATTED_BALL = "type = 'X' AND hc_x IS NOT NULL AND hc_y IS NOT NULL AND la IS NOT NULL"


class StatcastUnavailableError(RuntimeError):
    """Raised when ``silver.pitches`` cannot be read from an up-to-date warehouse."""


class PitchesSource(NamedTuple):
    """A connection plus the relation name to read Statcast pitches from."""

    connection: duckdb.DuckDBPyConnection
    relation: str


def _swing_list() -> SqlText:
    return sql_in_list(sorted(SWING_DESCRIPTIONS))


def _whiff_list() -> SqlText:
    return sql_in_list(sorted(WHIFF_DESCRIPTIONS))


# ---------------------------------------------------------------------------
# Connection handling
# ---------------------------------------------------------------------------
@contextmanager
def open_pitches_source(
    connection: duckdb.DuckDBPyConnection | None = None,
) -> Iterator[PitchesSource]:
    """Yield where to read ``silver.pitches`` from, closing any connection opened here.

    A caller's warehouse connection is reused as-is: DuckDB refuses a second handle to
    a file that is already open with a different configuration. Otherwise an in-memory
    connection attaches the warehouse read-only, so concurrent readers (a notebook) are
    never blocked and registering lookup frames still works.

    Raises:
        StatcastUnavailableError: If the warehouse is missing, older than the Statcast
            landing files, or has no ``silver.pitches``.
    """
    if connection is not None:
        yield PitchesSource(connection=connection, relation="silver.pitches")
        return
    memory_connection = duckdb.connect()
    try:
        _attach_current_warehouse(memory_connection)
        yield PitchesSource(connection=memory_connection, relation="wh.silver.pitches")
    finally:
        memory_connection.close()


def _attach_current_warehouse(memory_connection: duckdb.DuckDBPyConnection) -> None:
    paths = get_settings().paths
    warehouse_path = paths.warehouse_path
    landing_files = sorted(paths.statcast_landing_dir.glob("*.csv"))
    # Landing files are disposable once ingested; when present, a warehouse older than
    # any of them may be missing their pitches, so it must not feed the features.
    warehouse_is_current = warehouse_path.exists() and all(
        landing_file.stat().st_mtime <= warehouse_path.stat().st_mtime
        for landing_file in landing_files
    )
    if warehouse_is_current:
        memory_connection.execute(f"ATTACH '{warehouse_path}' AS wh (READ_ONLY)")
        if table_exists(memory_connection, "silver", "pitches", catalog="wh"):
            return
        memory_connection.execute("DETACH wh")
    raise StatcastUnavailableError(
        f"Statcast not available from the warehouse ({warehouse_path}).\n"
        "silver.pitches is missing, or bronze is older than the landing files. Rebuild:\n"
        "    python -m src.warehouse --layers bronze silver gold"
    )


# ---------------------------------------------------------------------------
# gold.team_batting_statcast — offense and plate discipline per (game, batting side)
# ---------------------------------------------------------------------------
def _offense_split_expressions(suffix: str, hand: str) -> list[str]:
    in_hand = f"p_throws='{hand}'"
    return [
        f"COALESCE(SUM(woba_value) FILTER (WHERE {in_hand}), 0) AS bat_woba_num_{suffix}",
        f"COALESCE(SUM(woba_denom) FILTER (WHERE {in_hand}), 0) AS bat_woba_den_{suffix}",
        f"COALESCE(SUM(CASE WHEN is_bip THEN ew ELSE woba_value END) FILTER (WHERE {in_hand}), 0) "
        f"AS bat_xwoba_num_{suffix}",
        f"COALESCE(SUM(CASE WHEN is_bip THEN ew END) FILTER (WHERE {in_hand}), 0) AS bat_xwobacon_sum_{suffix}",
        f"COALESCE(SUM(CASE WHEN is_bip THEN esl END) FILTER (WHERE {in_hand}), 0) AS bat_xslg_sum_{suffix}",
        f"COALESCE(SUM(CASE WHEN is_bip THEN eba END) FILTER (WHERE {in_hand}), 0) AS bat_xba_sum_{suffix}",
        f"COUNT(*) FILTER (WHERE is_bip AND {in_hand}) AS bat_bip_{suffix}",
        f"COUNT(*) FILTER (WHERE {_TRACKED_BATTED_BALL} AND {in_hand}) AS bat_bbe_n_{suffix}",
        f"COUNT(*) FILTER (WHERE {_TRACKED_BATTED_BALL} AND la >= 10 AND {_PULLED_TO_PULL_FIELD} "
        f"AND {in_hand}) AS bat_pull_air_n_{suffix}",
    ]


def _discipline_expressions(prefix: str, extra_filter: str = "", suffix: str = "") -> list[str]:
    """Pitch, zone, swing and whiff counts; ``prefix`` is ``bat`` or ``pit``."""
    condition = f" AND {extra_filter}" if extra_filter else ""
    plain = f" FILTER (WHERE {extra_filter})" if extra_filter else ""
    swings, whiffs = _swing_list(), _whiff_list()
    name = f"_{suffix}" if suffix else ""
    return [
        f"COUNT(*){plain} AS {prefix}_pitches{name}",
        f"COUNT(*) FILTER (WHERE zone BETWEEN 1 AND 9{condition}) AS {prefix}_pitches_in_zone{name}",
        f"COUNT(*) FILTER (WHERE zone BETWEEN 11 AND 14{condition}) AS {prefix}_pitches_out_zone{name}",
        f"COUNT(*) FILTER (WHERE description IN {swings} AND zone BETWEEN 1 AND 9{condition}) "
        f"AS {prefix}_z_swings{name}",
        f"COUNT(*) FILTER (WHERE description IN {swings} AND zone BETWEEN 11 AND 14{condition}) "
        f"AS {prefix}_o_swings{name}",
        f"COUNT(*) FILTER (WHERE description IN {swings}{condition}) AS {prefix}_swings{name}",
        f"COUNT(*) FILTER (WHERE description IN {whiffs}{condition}) AS {prefix}_whiffs{name}",
    ]


def team_batting_statcast_sql(pitches_relation: str) -> SqlText:
    """SQL for ``gold.team_batting_statcast`` (one row per game and batting side).

    The batting side is the home team in the bottom of the inning, so rows key on
    ``(game_pk, bat_is_home)`` and need no team-name matching. Offense is credited to
    the batting side and contact allowed to the pitching side; wOBA/xwOBA follow the
    Baseball Savant definitions.
    """
    offense_splits = [
        expression
        for suffix, hand in PITCHER_HANDS
        for expression in _offense_split_expressions(suffix, hand)
    ]
    discipline_splits = [
        expression
        for suffix, hand in PITCHER_HANDS
        for expression in _discipline_expressions("bat", f"p_throws='{hand}'", suffix)
    ]
    offense_split_columns = ", ".join(
        f"o.{component}_{suffix}"
        for component in BATTING_OFFENSE_SPLIT_COMPONENTS
        for suffix, _ in PITCHER_HANDS
    )
    discipline_split_columns = ", ".join(
        f"s.{component}_{suffix}"
        for component in BATTING_DISCIPLINE_SPLIT_COMPONENTS
        for suffix, _ in PITCHER_HANDS
    )
    separator = ",\n               "
    return f"""
    WITH base AS (
        SELECT game_pk,
               (inning_topbot = 'Bot')::INT       AS bat_is_home,
               1 - (inning_topbot = 'Bot')::INT   AS pitch_is_home,
               p_throws, type, stand, zone, description,
               woba_value, woba_denom,
               estimated_woba_using_speedangle    AS ew,
               estimated_slg_using_speedangle     AS esl,
               estimated_ba_using_speedangle      AS eba,
               launch_speed                       AS ls,
               launch_speed_angle                 AS lsa,
               hc_x, hc_y, launch_angle           AS la,
               (type = 'X' AND estimated_woba_using_speedangle IS NOT NULL) AS is_bip
        FROM {pitches_relation}
    ),
    off AS (   -- PA-level offense (PA-ending events carry woba_denom > 0)
        SELECT game_pk, bat_is_home AS side,
               SUM(woba_value)                                     AS bat_woba_num,
               SUM(woba_denom)                                     AS bat_woba_den,
               SUM(CASE WHEN is_bip THEN ew ELSE woba_value END)   AS bat_xwoba_num,
               COALESCE(SUM(CASE WHEN is_bip THEN ew  END), 0)     AS bat_xwobacon_sum,
               COALESCE(SUM(CASE WHEN is_bip THEN esl END), 0)     AS bat_xslg_sum,
               COALESCE(SUM(CASE WHEN is_bip THEN eba END), 0)     AS bat_xba_sum,
               COUNT(*) FILTER (WHERE is_bip)                      AS bat_bip,
               COUNT(*) FILTER (WHERE stand = 'L')                 AS bat_lhb_pa,
               COUNT(*) FILTER (WHERE stand = 'R')                 AS bat_rhb_pa,
               -- Pull-air%: balls in the air (LA >= 10) hit to the pull field / all batted balls
               COUNT(*) FILTER (WHERE {_TRACKED_BATTED_BALL})      AS bat_bbe_n,
               COUNT(*) FILTER (WHERE {_TRACKED_BATTED_BALL} AND la >= 10
                                AND {_PULLED_TO_PULL_FIELD})       AS bat_pull_air_n,
               {separator.join(offense_splits)}
        FROM base WHERE woba_denom > 0 GROUP BY 1, 2
    ),
    swing AS (   -- batter-side plate discipline over all pitches
        SELECT game_pk, bat_is_home AS side,
               {separator.join(_discipline_expressions("bat") + discipline_splits)}
        FROM base GROUP BY 1, 2
    ),
    pdisc AS (   -- pitcher-side plate discipline over all pitches
        SELECT game_pk, pitch_is_home AS side,
               {separator.join(_discipline_expressions("pit"))}
        FROM base GROUP BY 1, 2
    ),
    deff AS (   -- contact quality allowed on balls in play
        SELECT game_pk, pitch_is_home AS side,
               SUM(ls)                                        AS pit_ev_sum,
               COUNT(ls)                                      AS pit_bip,
               COUNT(*) FILTER (WHERE ls >= {HARD_HIT_MPH})   AS pit_hard_sum,
               COUNT(*) FILTER (WHERE lsa = {BARREL_CODE})    AS pit_barrel_sum
        FROM base WHERE type = 'X' AND ls IS NOT NULL GROUP BY 1, 2
    )
    SELECT s.game_pk, s.side AS bat_is_home,
           o.bat_woba_num, o.bat_woba_den, o.bat_xwoba_num, o.bat_xwobacon_sum,
           o.bat_xslg_sum, o.bat_xba_sum, o.bat_bip, o.bat_lhb_pa, o.bat_rhb_pa,
           o.bat_bbe_n, o.bat_pull_air_n,
           s.bat_pitches, s.bat_pitches_in_zone, s.bat_pitches_out_zone,
           s.bat_z_swings, s.bat_o_swings, s.bat_swings, s.bat_whiffs,
           p.pit_pitches, p.pit_pitches_in_zone, p.pit_pitches_out_zone,
           p.pit_z_swings, p.pit_o_swings, p.pit_swings, p.pit_whiffs,
           d.pit_ev_sum, d.pit_bip, d.pit_hard_sum, d.pit_barrel_sum,
           {offense_split_columns}, {discipline_split_columns}
    FROM swing s
    LEFT JOIN off   o USING (game_pk, side)
    LEFT JOIN deff  d USING (game_pk, side)
    LEFT JOIN pdisc p USING (game_pk, side)
    """


# ---------------------------------------------------------------------------
# gold.team_game_statcast — batted-ball quality per (game, batting team)
# ---------------------------------------------------------------------------
_TRACKED_SUM_COLUMNS: Final[tuple[str, ...]] = (
    "exit_velocity",
    "launch_angle",
    "hit_distance_sc",
    "bat_speed",
    "swing_length",
    "hc_x",
    "hc_y",
    "plate_x",
    "plate_z",
    "release_speed",
)


def _team_game_split_expressions(suffix: str, hand: str) -> list[str]:
    in_hand = f"p_throws='{hand}'"
    whiffs = _whiff_list()
    return [
        f"COUNT(pitch_number) FILTER (WHERE {in_hand}) AS pitch_count_{suffix}",
        f"COUNT(*) FILTER (WHERE (description IN {whiffs} OR description='called_strike') AND {in_hand}) "
        f"AS csw_count_{suffix}",
        f"COUNT(*) FILTER (WHERE is_batted AND launch_angle BETWEEN 8 AND 32 AND {in_hand}) "
        f"AS sweet_spot_count_{suffix}",
        f"COALESCE(ROUND(SUM(exit_velocity) FILTER (WHERE is_batted AND {in_hand}), 3), 0) "
        f"AS exit_velocity_sum_{suffix}",
        f"COUNT(exit_velocity) FILTER (WHERE is_batted AND {in_hand}) AS exit_velocity_nonnull_count_{suffix}",
        f"COUNT(*) FILTER (WHERE is_batted AND exit_velocity >= {HARD_HIT_MPH} AND {in_hand}) "
        f"AS is_hard_hit_sum_{suffix}",
        f"COUNT(*) FILTER (WHERE is_batted AND launch_speed_angle = {BARREL_CODE} AND {in_hand}) "
        f"AS is_barrel_sum_{suffix}",
        f"COUNT(*) FILTER (WHERE is_batted AND bb_type = 'ground_ball' AND {in_hand}) AS is_ground_ball_sum_{suffix}",
        f"COUNT(exit_velocity) FILTER (WHERE is_batted AND {in_hand}) AS batted_events_count_{suffix}",
    ]


def team_game_statcast_sql(pitches_relation: str) -> SqlText:
    """SQL for ``gold.team_game_statcast`` (one row per game and batting team).

    Teams are named as the MLB spine names them that season (the Athletics' Statcast code
    ATH is "Athletics" from 2025). The batted-ball population is tracked exit velocity
    excluding fouls, and both the sweet-spot numerator and its denominator are restricted
    to it (mixing all pitches into the numerator once produced sweet-spot rates above 1.0).
    """
    team_values = ", ".join(
        f"('{abbreviation}', '{name}')" for abbreviation, name in STATCAST_ABBR_TO_FULLNAME.items()
    )
    swings, whiffs = _swing_list(), _whiff_list()
    tracked_sums = ",\n           ".join(
        f"COALESCE(ROUND(SUM({column}) FILTER (WHERE is_batted), 3), 0) AS {column}_sum,\n"
        f"           COUNT({column}) FILTER (WHERE is_batted) AS {column}_nonnull_count"
        for column in _TRACKED_SUM_COLUMNS
    )
    hand_splits = ",\n           ".join(
        expression
        for suffix, hand in PITCHER_HANDS
        for expression in _team_game_split_expressions(suffix, hand)
    )
    renamed = f"AND year(b.game_date) >= {ATHLETICS_RENAME_SEASON} THEN '{ATHLETICS_RENAMED}'"
    return f"""
    WITH tmap(abbr, full_name) AS (VALUES {team_values}),
    base AS (
        SELECT CAST(game_date AS DATE) AS game_date, game_pk, pitch_number, p_throws,
               (lower(inning_topbot) = 'bot')                    AS bat_is_home,
               CASE WHEN lower(inning_topbot)='bot' THEN home_team ELSE away_team END AS team_abbr,
               CASE WHEN lower(inning_topbot)='bot' THEN away_team ELSE home_team END AS opp_abbr,
               description, type, events, bb_type, launch_speed_angle,
               launch_speed AS exit_velocity, launch_angle, hit_distance_sc,
               bat_speed, swing_length, hc_x, hc_y, plate_x, plate_z, release_speed,
               (launch_speed IS NOT NULL AND coalesce(description,'') <> 'foul') AS is_batted
        FROM {pitches_relation}
    )
    SELECT game_date, game_pk,
           CASE WHEN b.team_abbr = 'ATH' {renamed}
                ELSE coalesce(t.full_name, b.team_abbr) END AS team,
           CASE WHEN b.opp_abbr = 'ATH' {renamed}
                ELSE coalesce(o.full_name, b.opp_abbr) END  AS opponent,
           CAST(bat_is_home AS INTEGER)       AS is_home,
           COUNT(pitch_number)                                        AS pitch_count,
           COUNT(*) FILTER (WHERE description IN {swings})            AS swing_count,
           COUNT(*) FILTER (WHERE description IN {whiffs})            AS whiff_count,
           COUNT(*) FILTER (WHERE description IN {whiffs}
                              OR description = 'called_strike')       AS csw_count,
           COUNT(*) FILTER (WHERE is_batted
                              AND launch_angle BETWEEN 8 AND 32)      AS sweet_spot_count,
           {tracked_sums},
           COUNT(*) FILTER (WHERE is_batted AND exit_velocity >= {HARD_HIT_MPH})     AS is_hard_hit_sum,
           COUNT(*) FILTER (WHERE is_batted AND launch_speed_angle = {BARREL_CODE})  AS is_barrel_sum,
           COUNT(*) FILTER (WHERE is_batted AND events ILIKE '%home_run%')           AS is_hr_sum,
           COUNT(*) FILTER (WHERE is_batted AND type LIKE '%X%')                     AS is_in_play_sum,
           COUNT(*) FILTER (WHERE is_batted AND bb_type = 'ground_ball')             AS is_ground_ball_sum,
           COUNT(*) FILTER (WHERE is_batted AND bb_type = 'line_drive')              AS is_line_drive_sum,
           COUNT(*) FILTER (WHERE is_batted AND bb_type = 'fly_ball')                AS is_fly_ball_sum,
           COUNT(*) FILTER (WHERE is_batted AND bb_type = 'popup')                   AS is_popup_sum,
           COUNT(exit_velocity) FILTER (WHERE is_batted)                             AS batted_events_count,
           {hand_splits}
    FROM base b
    LEFT JOIN tmap t ON t.abbr = b.team_abbr
    LEFT JOIN tmap o ON o.abbr = b.opp_abbr
    GROUP BY game_date, game_pk, team, opponent, is_home
    ORDER BY game_date, game_pk, is_home
    """


# ---------------------------------------------------------------------------
# gold.sp_game_statcast / gold.sp_platoon — starting-pitcher aggregates
# ---------------------------------------------------------------------------
def starter_statcast_sql(pitches_relation: str, starter_ids_relation: str) -> SqlText:
    """SQL for ``gold.sp_game_statcast`` (one row per game and starting pitcher).

    Only pitches thrown by the game's two starters are kept; ``*_sum`` / ``*_n`` pairs
    let the rolling step form Σvalue/Σcount means.
    """
    swings, whiffs = _swing_list(), _whiff_list()
    fastballs = sql_in_list(FASTBALL_TYPES_FOR_STARTER_STUFF)
    return f"""
    WITH sp AS (
        SELECT s.* FROM {pitches_relation} s
        JOIN {starter_ids_relation} i ON s.game_pk = i.game_pk
                     AND (s.pitcher = i.homeSP_ID OR s.pitcher = i.awaySP_ID)
    )
    SELECT game_pk, CAST(game_date AS DATE) AS game_date, pitcher,
           COUNT(type)                                  AS sp_pitch_n,
           SUM(release_speed)                           AS sp_velo_sum,
           COUNT(release_speed)                         AS sp_velo_n,
           SUM(effective_speed)                         AS sp_eff_sum,
           COUNT(effective_speed)                       AS sp_eff_n,
           -- fastball-only perceived velocity (effective_speed folds in extension)
           SUM(effective_speed)   FILTER (WHERE pitch_type IN {fastballs})  AS sp_eff_fb_sum,
           COUNT(effective_speed) FILTER (WHERE pitch_type IN {fastballs})  AS sp_eff_fb_n,
           -- fastball induced-movement magnitude (feet; pfx_* already exclude gravity)
           SUM(SQRT(pfx_x*pfx_x + pfx_z*pfx_z))
               FILTER (WHERE pitch_type IN {fastballs} AND pfx_x IS NOT NULL AND pfx_z IS NOT NULL) AS sp_ivm_fb_sum,
           COUNT(*)
               FILTER (WHERE pitch_type IN {fastballs} AND pfx_x IS NOT NULL AND pfx_z IS NOT NULL) AS sp_ivm_fb_n,
           SUM(release_spin_rate)                       AS sp_spin_sum,
           COUNT(release_spin_rate)                     AS sp_spin_n,
           SUM(release_extension)                       AS sp_ext_sum,
           COUNT(release_extension)                     AS sp_ext_n,
           SUM(pfx_z)                                   AS sp_pfxz_sum,
           COUNT(pfx_z)                                 AS sp_pfxz_n,
           SUM(pfx_x)                                   AS sp_pfxx_sum,
           COUNT(pfx_x)                                 AS sp_pfxx_n,
           SUM(api_break_z_with_gravity)                AS sp_breakz_sum,
           COUNT(api_break_z_with_gravity)              AS sp_breakz_n,
           SUM(api_break_x_arm)                         AS sp_breakx_sum,
           COUNT(api_break_x_arm)                       AS sp_breakx_n,
           SUM(arm_angle)                               AS sp_arm_sum,
           COUNT(arm_angle)                             AS sp_arm_n,
           COUNT(*) FILTER (WHERE description IN {swings})                       AS sp_swing_n,
           COUNT(*) FILTER (WHERE description IN {whiffs})                       AS sp_whiff_n,
           COUNT(*) FILTER (WHERE description IN {whiffs} OR description='called_strike') AS sp_csw_n,
           COUNT(*) FILTER (WHERE type = 'X')                                    AS sp_batted_n,
           COUNT(*) FILTER (WHERE type = 'X' AND launch_speed >= {HARD_HIT_MPH}) AS sp_hard_hit_n,
           COUNT(*) FILTER (WHERE type = 'X' AND launch_speed_angle = {BARREL_CODE}) AS sp_barrel_n,
           SUM(estimated_woba_using_speedangle)         AS sp_xwoba_sum,
           COUNT(estimated_woba_using_speedangle)       AS sp_xwoba_n,
           -- full xwOBA allowed (incl. K/BB) for xERA: xwOBACON on balls in play, actual
           -- woba_value otherwise, over all PA-ending events
           SUM(CASE WHEN woba_denom > 0
                    THEN (CASE WHEN type = 'X' AND estimated_woba_using_speedangle IS NOT NULL
                               THEN estimated_woba_using_speedangle ELSE woba_value END)
                    ELSE 0 END)                          AS sp_xwobafull_num,
           SUM(woba_denom)                               AS sp_wobadenom_sum
    FROM sp
    GROUP BY 1, 2, 3
    """


def starter_platoon_sql(pitches_relation: str, starter_ids_relation: str) -> SqlText:
    """SQL for ``gold.sp_platoon``: wOBA/xwOBA allowed per (game, starter, batter hand)."""
    return f"""
    WITH sp AS (
        SELECT s.* FROM {pitches_relation} s
        JOIN {starter_ids_relation} i ON s.game_pk = i.game_pk
                     AND (s.pitcher = i.homeSP_ID OR s.pitcher = i.awaySP_ID)
        WHERE s.woba_denom > 0
    )
    SELECT game_pk, CAST(game_date AS DATE) AS game_date, pitcher, stand,
           SUM(woba_value) AS sp_woba_num,
           SUM(woba_denom) AS sp_woba_den,
           SUM(CASE WHEN type = 'X' AND estimated_woba_using_speedangle IS NOT NULL
                    THEN estimated_woba_using_speedangle ELSE woba_value END) AS sp_xwoba_num
    FROM sp
    GROUP BY 1, 2, 3, 4
    """


def pitcher_hand_sql(pitches_relation: str) -> SqlText:
    """One throwing hand per pitcher: the mode of ``p_throws`` (guards the switch-pitcher)."""
    return (
        f"SELECT pitcher, mode(p_throws) AS throws FROM {pitches_relation} "
        "WHERE p_throws IS NOT NULL GROUP BY pitcher"
    )


# ---------------------------------------------------------------------------
# Frame builders
# ---------------------------------------------------------------------------
def build_team_batting_statcast(
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Compute ``gold.team_batting_statcast`` rows from ``silver.pitches``."""
    with open_pitches_source(connection) as source:
        return source.connection.execute(team_batting_statcast_sql(source.relation)).df()


def build_team_game_statcast(connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Compute ``gold.team_game_statcast`` rows from ``silver.pitches``."""
    with open_pitches_source(connection) as source:
        return source.connection.execute(team_game_statcast_sql(source.relation)).df()


def _starter_ids(raw_games: pd.DataFrame) -> pd.DataFrame:
    return raw_games[["game_pk", "homeSP_ID", "awaySP_ID"]].drop_duplicates()


def _run_with_starter_ids(
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection | None,
    sql_for: Callable[[str, str], SqlText],
) -> pd.DataFrame:
    """Register the game's starter ids as a lookup relation, run the SQL, then clean up."""
    with open_pitches_source(connection) as source:
        source.connection.register("starter_ids", _starter_ids(raw_games))
        try:
            return source.connection.execute(sql_for(source.relation, "starter_ids")).df()
        finally:
            source.connection.unregister("starter_ids")


def build_starter_statcast(
    raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None
) -> pd.DataFrame:
    """Compute ``gold.sp_game_statcast`` rows for the starters listed in ``raw_games``."""
    return _run_with_starter_ids(raw_games, connection, starter_statcast_sql)


def build_starter_platoon(
    raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None
) -> pd.DataFrame:
    """Compute ``gold.sp_platoon`` rows for the starters listed in ``raw_games``."""
    return _run_with_starter_ids(raw_games, connection, starter_platoon_sql)


def load_starter_hands(
    raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None
) -> pd.DataFrame:
    """Throwing hand of each game's home and away starter, keyed by ``game_id``.

    The hand is known before first pitch, so using it to pick a lagged rolling split
    introduces no leakage.

    Returns:
        Columns ``game_id, home_sp_throws, away_sp_throws``.
    """
    with open_pitches_source(connection) as source:
        hands = source.connection.execute(pitcher_hand_sql(source.relation)).df()
    hand_by_pitcher = dict(zip(hands["pitcher"], hands["throws"], strict=True))
    starters = (
        raw_games[["game_id", "homeSP_ID", "awaySP_ID"]].drop_duplicates(subset=["game_id"]).copy()
    )
    starters["home_sp_throws"] = starters["homeSP_ID"].map(hand_by_pitcher)
    starters["away_sp_throws"] = starters["awaySP_ID"].map(hand_by_pitcher)
    return starters[["game_id", "home_sp_throws", "away_sp_throws"]]


# ---------------------------------------------------------------------------
# Gold caching
# ---------------------------------------------------------------------------
def connection_is_read_only(connection: duckdb.DuckDBPyConnection) -> bool:
    """Return whether ``connection`` was opened read-only."""
    row = connection.execute("SELECT current_setting('access_mode')").fetchone()
    return row is not None and row[0] == "read_only"


def _cached_table_is_usable(connection: duckdb.DuckDBPyConnection, table: str) -> bool:
    """A cached gold table is usable while its freshness verdict is ``ok``.

    That is the verdict ``--check`` reports: its code is unchanged and none of its upstream
    tables (``silver.pitches``, ``bronze.mlb_boxscore``) was rebuilt after it. Checking the
    code alone reused aggregates that lacked newly loaded games. Tables recorded before
    provenance tracking carry no source fingerprint; they are trusted (the previous
    behaviour) until the next rebuild records one.
    """
    record = read_build_state(connection).get(table)
    if record is None or record.code_sources is None:
        return True
    return table_freshness(connection, table) == "ok"


def load_or_build_gold_table(
    connection: duckdb.DuckDBPyConnection,
    table_name: str,
    build: Callable[[duckdb.DuckDBPyConnection], pd.DataFrame],
    depends_on: Sequence[str],
    use_cache: bool = True,
) -> pd.DataFrame:
    """Read ``gold.<table_name>``, rebuilding (and persisting) it when absent or stale.

    DuckDB is the cache: a present table whose recorded source fingerprint still matches
    is a cache hit. On a miss the aggregate is recomputed; it is written back only when
    the connection is writable, so read-only callers still get correct data.
    """
    qualified_name = f"gold.{table_name}"
    if (
        use_cache
        and table_exists(connection, "gold", table_name)
        and _cached_table_is_usable(connection, qualified_name)
    ):
        return connection.execute(f"SELECT * FROM {qualified_name}").df()
    frame = build(connection)
    if use_cache and not connection_is_read_only(connection):
        connection.execute("CREATE SCHEMA IF NOT EXISTS gold")
        connection.register("_gold_frame", frame)
        try:
            connection.execute(
                f"CREATE OR REPLACE TABLE {qualified_name} AS SELECT * FROM _gold_frame"
            )
        finally:
            connection.unregister("_gold_frame")
        record_build(
            connection,
            TableBuild(
                table=qualified_name,
                layer="gold",
                sources=AGGREGATE_SOURCES,
                depends_on=tuple(depends_on),
                builder="python -m src.warehouse --layers platinum",
            ),
        )
        logger.info("  materialised %s (%d rows)", qualified_name, len(frame))
    return frame


def load_optional_gold_table(
    connection: duckdb.DuckDBPyConnection | None,
    table_name: str,
    columns: Sequence[str],
    build_hint: str,
) -> pd.DataFrame | None:
    """Read selected columns of an optional ``gold`` table, or ``None`` if it is not built.

    Args:
        connection: Warehouse connection; ``None`` opens the warehouse read-only.
        table_name: Table in the ``gold`` schema.
        columns: Columns to select.
        build_hint: Command that builds the table, shown when it is missing.
    """
    if connection is None:
        from src.warehouse import connect

        with connect(read_only=True) as owned_connection:
            return load_optional_gold_table(owned_connection, table_name, columns, build_hint)
    if not table_exists(connection, "gold", table_name):
        logger.info("  gold.%s missing — skipping its features (run: %s)", table_name, build_hint)
        return None
    return connection.execute(f"SELECT {', '.join(columns)} FROM gold.{table_name}").df()
