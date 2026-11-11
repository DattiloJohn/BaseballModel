"""``gold.strikeout_pitch_inputs``: pitch-level inputs of the strikeout model, one row per start.

The twenty pitch-level datapoints of the research list (``data/research/reports/100 potential
datapoints 2026-10-25.md``, items 1-20), each lag-1: built from the starter's, the hitters' or the
team's games that began before this start, in first-pitch order, a game finished on a later day
keeping its slot and adding nothing. The strikeout model reads them as the ``pitch_detail`` group.

==============================  ===================================================================
item 1                          ``arm_angle_r10`` (his last 10 starts) and ``arm_angle_change``
                                (last 3 against his career so far); Statcast arm angle, 2021 on
item 2                          ``lineup_whiff_vs_arm_slot``: tonight's hitters' whiff rate against
                                pitchers of the starter's arm slot (low < 30 deg, mid, high >= 45)
item 3                          ``axis_deviation_r10``: seam-shifted wake, measured spin axis minus
                                the movement-implied axis, fastballs and changeups (2020 on)
item 4                          ``release_x_sd_r10``, ``release_z_sd_r10``: pooled within-start
                                spread of his fastball release point (ft)
item 5                          ``ff_vaa_high_r10``: four-seam vertical approach angle at the front
                                of the plate, pitches in the upper half of the zone (deg)
item 6                          ``mix_entropy_r10``, ``usable_pitches_r10`` (types >= 10% of pitches)
item 7                          ``velo_fade_r10``: fastball speed from his 61st pitch on, minus his
                                first 30
item 8                          ``tto_k_drop_r30``, ``tto_xwoba_rise_r30``: third time through the
                                order or later against the first, over his last 30 starts
item 9                          ``edge_called_strike_r10``: called strikes per taken shadow-zone pitch
item 10                         ``ahead_share_r10`` (pitches thrown ahead in the count),
                                ``one_one_strike_r10`` (strike rate on 1-1)
item 11                         ``two_strike_top_share_r10``: share of his two-strike pitches from
                                his best whiff family
item 12                         ``lineup_two_strike_foul``, ``lineup_two_strike_contact``
item 13                         ``lineup_bat_speed``, ``lineup_swing_length`` (2023 on)
item 14                         ``lineup_attack_angle``, ``lineup_swing_tilt`` (2023 on) and
                                ``attack_vaa_gap`` (attack angle plus the four-seam VAA)
item 15                         ``location_matchup_whiff``: hitters' whiff by quadrant weighted by the
                                starter's location mix
item 16                         ``lineup_chase_breaking_low``: swings at breaking balls below the zone
item 17                         ``run_value_per100_r10``: Statcast pitcher run value per 100 pitches
item 18                         ``team_shift_rate_r20``: his team's infield-shift share, last 20 games
item 19                         ``hard_hit_allowed_<family>_r10``, ``barrel_allowed_r10``
item 20                         ``xslg_allowed_r10``: expected slugging on balls in play
==============================  ===================================================================

Rates are shrunk toward the previous season's league rate (``PitchInputSettings``). Statcast
locations are used as stored except the approach-angle location, which is moved to the front of
the plate in 2026 (:func:`src.statcast.pitch_trajectory.plate_at_front_sql`); the 2026 zones are the
ABS zones and are not restated (README §9, gap 19).

CLI
---
    python -m src.strikeouts.strikeout_pitch_inputs           # build and enforce the gates
    python -m src.strikeouts.strikeout_pitch_inputs --report  # the gates only (read-only)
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
from src.core.functions import HARD_HIT_MPH
from src.core.sql_helpers import ALL_COUNTED, SqlText, sql_in_list
from src.statcast.pitch_trajectory import PLATE_FRONT_FT, flight_time_sql, plate_at_front_sql
from src.statcast.statcast_sql import SWING, WHIFF
from src.strikeouts.strikeout_arsenal import FAMILIES, PA_END, STRIKEOUT_EVENT
from src.strikeouts.strikeout_windows import SLOT_WEIGHTS, lagged_window_sums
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

TABLE: Final[str] = "gold.strikeout_pitch_inputs"
BUILDER_COMMAND: Final[str] = "python -m src.strikeouts.strikeout_pitch_inputs"
SOURCES: Final[tuple[str, ...]] = (
    "src/strikeouts/strikeout_pitch_inputs.py",
    "src/strikeouts/strikeout_arsenal.py",
    "src/strikeouts/strikeout_windows.py",
    "src/statcast/pitch_trajectory.py",
    "src/statcast/statcast_sql.py",
    "src/core/functions.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.pitches",
    "silver.games",
    "silver.game_boxscore",
    "silver.lineup_actual",
    FINISHED_LATER_TABLE,
)
KEY_COLUMNS: Final[tuple[str, ...]] = ("game_pk", "pitcher_id", "is_home", "season", "game_start")

THROWN: Final[SqlText] = "description NOT IN ('automatic_ball', 'automatic_strike')"
TAKEN: Final[SqlText] = "description IN ('called_strike', 'ball', 'blocked_ball')"
FASTBALL: Final[SqlText] = "pitch_type IN ('FF', 'SI')"
PITCH_TYPES: Final[tuple[str, ...]] = (
    "FF", "SI", "FC", "SL", "ST", "SV", "CU", "KC", "CS", "CH", "FS", "FO", "SC", "KN", "EP", "FA",
)  # fmt: skip
"""Pitch types counted in the mix (intentional balls, pitchouts and unknowns are not pitches)."""
QUADRANTS: Final[tuple[str, ...]] = ("up_in", "up_out", "down_in", "down_out")
ARM_SLOTS: Final[tuple[str, ...]] = ("low", "mid", "high")

OBSERVED_SPIN_AXIS_FIRST_SEASON: Final[int] = 2020
"""Before 2020 Statcast inferred the spin axis from movement (the deviation is 0); equal to
:data:`src.pitch_metrics.pitch_plus.OBSERVED_SPIN_AXIS_FIRST_SEASON` (tested), not imported so this
table does not depend on the Stuff+ grader."""
SHADOW_INNER: Final[float] = 0.67
SHADOW_OUTER: Final[float] = 1.33
PLATE_HALF_WIDTH_FT: Final[float] = 17.0 / 24.0
BALL_RADIUS_FT: Final[float] = 1.45 / 12.0
"""Savant's shadow region, as the umpire model draws it (:class:`src.features.umpire.UmpireSettings`;
equal, tested): 67%-133% of the zone's half-size, the zone being the plate plus a ball's radius."""

METRIC_COLUMNS: Final[tuple[str, ...]] = (
    "arm_angle_r10", "arm_angle_change", "lineup_whiff_vs_arm_slot", "axis_deviation_r10",
    "release_x_sd_r10", "release_z_sd_r10", "ff_vaa_high_r10", "mix_entropy_r10",
    "usable_pitches_r10", "velo_fade_r10", "tto_k_drop_r30", "tto_xwoba_rise_r30",
    "edge_called_strike_r10", "ahead_share_r10", "one_one_strike_r10",
    "two_strike_top_share_r10", "lineup_two_strike_foul", "lineup_two_strike_contact",
    "lineup_bat_speed", "lineup_swing_length", "lineup_attack_angle", "lineup_swing_tilt",
    "attack_vaa_gap", "location_matchup_whiff", "lineup_chase_breaking_low",
    "run_value_per100_r10", "team_shift_rate_r20",
    *(f"hard_hit_allowed_{family.name}_r10" for family in FAMILIES),
    "barrel_allowed_r10", "xslg_allowed_r10",
)  # fmt: skip


class PitchInputSettings(BaseModel):
    """Windows, slots and shrinkage (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    pitcher_starts: int = 10
    recent_starts: int = 3
    tto_starts: int = 30
    batter_games: int = 120
    team_games: int = 20
    arm_slot_edges: tuple[float, float] = (30.0, 45.0)
    """Arm-angle slots: below 30 deg (low and sidearm), 30-45, 45 and up (Statcast's 2021-2026
    starters: 5th percentile 17 deg, median 40, 95th 56)."""
    usable_share: float = 0.10
    early_pitches: int = 30
    late_from_pitch: int = 61
    min_tracked_bat_speed_mph: float = 50.0
    """Slower tracked swings are check-swing-like and left out (as in swing timing)."""
    family_whiff_min_swings: float = 30.0
    """Swings a family needs over the window to be his best whiff family."""
    rate_prior: float = 50.0
    """Swings (or plate appearances, taken pitches) of league rate mixed into a shrunk rate."""
    contact_prior: float = 20.0
    """Balls in play of league rate mixed into a contact-quality rate."""
    bat_prior: float = 25.0
    """Swings of league mean mixed into a hitter's bat-tracking mean."""
    first_season: dict[str, float] = {
        "tto_k1": 0.24, "tto_k3": 0.20, "tto_x1": 0.300, "tto_x3": 0.330, "edge_called": 0.45,
        "two_foul": 0.38, "two_contact": 0.76, "whiff_q": 0.25, "chase_brk_low": 0.36,
        "whiff_slot": 0.25, "hard": 0.36, "barrel": 0.07, "xslg": 0.40, "bat_speed": 71.5,
        "swing_length": 7.3, "attack_angle": 10.0, "swing_tilt": 31.0,
    }  # fmt: skip
    """League rates or means assumed before the first season with data."""


SETTINGS: Final[PitchInputSettings] = PitchInputSettings()


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def _is(family_codes: tuple[str, ...]) -> SqlText:
    return f"pitch_type IN {sql_in_list(family_codes)}"


def _inside() -> SqlText:
    """The pitch is on the batter's side of the plate's centre (catcher's view x)."""
    return "((stand = 'R' AND plate_x < 0) OR (stand = 'L' AND plate_x > 0))"


def _up() -> SqlText:
    return "(plate_z > (sz_top + sz_bot) / 2)"


def _quadrant(name: str) -> SqlText:
    vertical, horizontal = name.split("_")
    up = _up() if vertical == "up" else f"NOT {_up()}"
    side = _inside() if horizontal == "in" else f"NOT {_inside()}"
    return f"(plate_x IS NOT NULL AND plate_z IS NOT NULL AND sz_top > sz_bot AND {up} AND {side})"


def _axis_deviation() -> SqlText:
    """Measured spin axis minus the movement-implied axis, in degrees (-180 to 180).

    The Stuff+ grader's formula (``pitch_plus``): the axis mirrored for left-handers, against
    ``180 + atan2(-pfx_x * arm side, pfx_z)``.
    """
    arm_side = "(CASE WHEN p_throws = 'L' THEN -1.0 ELSE 1.0 END)"
    return (
        "(((CASE WHEN p_throws = 'L' THEN 360 - spin_axis ELSE spin_axis END)"
        f" - (180 + degrees(atan2(-pfx_x * {arm_side}, pfx_z)) + 360) % 360 + 540) % 360 - 180)"
    )


def _vaa() -> SqlText:
    """Vertical approach angle at the front of the plate (degrees, negative = descending)."""
    time = flight_time_sql("p", PLATE_FRONT_FT)
    return f"degrees(atan2(p.vz0 + p.az * {time}, abs(p.vy0 + p.ay * {time})))"


def _zone_distance() -> SqlText:
    """How far out a pitch is, in zone half-sizes (1 = the edge), as the umpire model measures."""
    half_width = PLATE_HALF_WIDTH_FT + BALL_RADIUS_FT
    return (
        f"greatest(abs(plate_x) / {half_width}, abs(plate_z - (sz_top + sz_bot) / 2)"
        f" / ((sz_top - sz_bot) / 2 + {BALL_RADIUS_FT}))"
    )


def _expected_woba() -> SqlText:
    """Expected wOBA of a plate appearance: Statcast's estimate on contact, else its wOBA value."""
    return (
        "CASE WHEN type = 'X' AND estimated_woba_using_speedangle IS NOT NULL "
        "THEN estimated_woba_using_speedangle ELSE woba_value END"
    )


def _start_counts() -> list[str]:
    fastball_release = f"{FASTBALL} AND release_pos_x IS NOT NULL AND release_pos_z IS NOT NULL"
    high_four_seam = (
        f"pitch_type = 'FF' AND {plate_at_front_sql('p', 'z')} > (sz_top + sz_bot) / 2 "
        "AND sz_top > sz_bot AND vy0 IS NOT NULL"
    )
    measured_axis = (
        f"game_year >= {OBSERVED_SPIN_AXIS_FIRST_SEASON} AND pitch_type IN ('FF', 'SI', 'CH') "
        "AND spin_axis IS NOT NULL AND pfx_x IS NOT NULL AND pfx_z IS NOT NULL"
    )
    shadow = f"{_zone_distance()} BETWEEN {SHADOW_INNER} AND {SHADOW_OUTER}"
    located = "plate_x IS NOT NULL AND plate_z IS NOT NULL AND sz_top > sz_bot"
    counts = [
        "count(arm_angle) AS arm_n", "coalesce(sum(arm_angle), 0) AS arm_sum",
        f"count(*) FILTER (WHERE {measured_axis}) AS axis_n",
        f"coalesce(sum(abs({_axis_deviation()})) FILTER (WHERE {measured_axis}), 0) AS axis_sum",
        f"coalesce(var_pop(release_pos_x) FILTER (WHERE {fastball_release}) "
        f"* count(*) FILTER (WHERE {fastball_release}), 0) AS rel_x_ss",
        f"coalesce(var_pop(release_pos_z) FILTER (WHERE {fastball_release}) "
        f"* count(*) FILTER (WHERE {fastball_release}), 0) AS rel_z_ss",
        f"greatest(count(*) FILTER (WHERE {fastball_release}) - 1, 0) AS rel_df",
        f"count(*) FILTER (WHERE {high_four_seam}) AS vaa_n",
        f"coalesce(sum({_vaa()}) FILTER (WHERE {high_four_seam}), 0) AS vaa_sum",
        f"count(*) FILTER (WHERE {FASTBALL} AND release_speed IS NOT NULL "
        f"AND pitch_index <= {SETTINGS.early_pitches}) AS early_n",
        f"coalesce(sum(release_speed) FILTER (WHERE {FASTBALL} "
        f"AND pitch_index <= {SETTINGS.early_pitches}), 0) AS early_sum",
        f"count(*) FILTER (WHERE {FASTBALL} AND release_speed IS NOT NULL "
        f"AND pitch_index >= {SETTINGS.late_from_pitch}) AS late_n",
        f"coalesce(sum(release_speed) FILTER (WHERE {FASTBALL} "
        f"AND pitch_index >= {SETTINGS.late_from_pitch}), 0) AS late_sum",
        f"count(*) FILTER (WHERE {PA_END} AND n_thruorder_pitcher = 1) AS tto_pa1",
        f"count(*) FILTER (WHERE {STRIKEOUT_EVENT} AND n_thruorder_pitcher = 1) AS tto_k1",
        f"count(*) FILTER (WHERE {PA_END} AND n_thruorder_pitcher >= 3) AS tto_pa3",
        f"count(*) FILTER (WHERE {STRIKEOUT_EVENT} AND n_thruorder_pitcher >= 3) AS tto_k3",
        "coalesce(sum(woba_denom) FILTER (WHERE woba_denom > 0 AND n_thruorder_pitcher = 1), 0)"
        " AS tto_den1",
        f"coalesce(sum({_expected_woba()}) FILTER (WHERE woba_denom > 0 "
        "AND n_thruorder_pitcher = 1), 0) AS tto_x1",
        "coalesce(sum(woba_denom) FILTER (WHERE woba_denom > 0 AND n_thruorder_pitcher >= 3), 0)"
        " AS tto_den3",
        f"coalesce(sum({_expected_woba()}) FILTER (WHERE woba_denom > 0 "
        "AND n_thruorder_pitcher >= 3), 0) AS tto_x3",
        f"count(*) FILTER (WHERE {TAKEN} AND {located} AND {shadow}) AS edge_taken",
        f"count(*) FILTER (WHERE description = 'called_strike' AND {located} AND {shadow})"
        " AS edge_called",
        f"count(*) FILTER (WHERE {THROWN}) AS thrown",
        f"count(*) FILTER (WHERE {THROWN} AND strikes > balls) AS ahead",
        f"count(*) FILTER (WHERE {THROWN} AND balls = 1 AND strikes = 1) AS one_one",
        f"count(*) FILTER (WHERE {THROWN} AND balls = 1 AND strikes = 1 AND type IN ('S', 'X'))"
        " AS one_one_strikes",
        f"coalesce(sum(delta_pitcher_run_exp) FILTER (WHERE {THROWN}), 0) AS run_value",
        "count(*) FILTER (WHERE type = 'X' AND launch_speed_angle IS NOT NULL) AS bip_tracked",
        "count(*) FILTER (WHERE type = 'X' AND launch_speed_angle = 6) AS barrels",
        "count(estimated_slg_using_speedangle) FILTER (WHERE type = 'X') AS xslg_n",
        "coalesce(sum(estimated_slg_using_speedangle) FILTER (WHERE type = 'X'), 0) AS xslg_sum",
        *(f"count(*) FILTER (WHERE pitch_type = '{code}' AND {THROWN}) AS n_{code}"
          for code in PITCH_TYPES),
        *(f"count(*) FILTER (WHERE {_quadrant(name)} AND {THROWN}) AS loc_{name}"
          for name in QUADRANTS),
    ]  # fmt: skip
    for family in FAMILIES:
        name, is_family = family.name, _is(family.codes)
        counts += [
            f"count(*) FILTER (WHERE {is_family} AND {SWING}) AS swings_{name}",
            f"count(*) FILTER (WHERE {is_family} AND {WHIFF}) AS whiffs_{name}",
            f"count(*) FILTER (WHERE {is_family} AND strikes = 2 AND {THROWN}) AS two_{name}",
            f"count(*) FILTER (WHERE {is_family} AND type = 'X' AND launch_speed IS NOT NULL)"
            f" AS bip_{name}",
            f"count(*) FILTER (WHERE {is_family} AND type = 'X' "
            f"AND launch_speed >= {HARD_HIT_MPH}) AS hard_{name}",
        ]
    return counts


def start_lines_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per start (box-score starter): his own pitch-level counts in that game.

    ``counted`` is a condition on ``s.game_pk``. ``pitch_index`` numbers the starter's pitches in
    the game in order (at bat, then pitch).
    """
    counts = ",\n                   ".join(_start_counts())
    return f"""
        WITH starters AS (
            SELECT game_pk, TRUE AS is_home, "homeSP_ID" AS pitcher_id
            FROM silver.game_boxscore WHERE "homeSP_ID" IS NOT NULL
            UNION ALL
            SELECT game_pk, FALSE, "awaySP_ID" FROM silver.game_boxscore
            WHERE "awaySP_ID" IS NOT NULL
        ),
        pitched AS (
            SELECT p.*, row_number() OVER (
                       PARTITION BY p.game_pk, p.pitcher ORDER BY p.at_bat_number, p.pitch_number
                   ) AS pitch_index
            FROM silver.pitches p
            JOIN starters s ON s.game_pk = p.game_pk AND s.pitcher_id = p.pitcher
                           AND s.is_home = (p.inning_topbot = 'Top')
        ),
        lines AS (
            SELECT game_pk, pitcher AS pitcher_id, (inning_topbot = 'Top') AS is_home,
                   {counts}
            FROM pitched p
            GROUP BY game_pk, pitcher, (inning_topbot = 'Top')
        )
        SELECT s.game_pk, s.pitcher_id, s.is_home, CAST(g.season AS INTEGER) AS season,
               g.game_date AS game_start,
               CASE WHEN s.is_home THEN g.home_team_id ELSE g.away_team_id END AS team_id,
               {counted} AS counted, l.* EXCLUDE (game_pk, pitcher_id, is_home)
        FROM starters s
        JOIN silver.games g USING (game_pk)
        LEFT JOIN lines l USING (game_pk, pitcher_id, is_home)
        ORDER BY g.game_date, s.game_pk, s.is_home
    """


def _slot_case(column: str) -> SqlText:
    low, high = SETTINGS.arm_slot_edges
    return (
        f"CASE WHEN {column} < {low} THEN 'low' WHEN {column} < {high} THEN 'mid' ELSE 'high' END"
    )


def batter_lines_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per (game, hitter): two-strike, bat-tracking, quadrant, chase and arm-slot counts.

    ``counted`` is a condition on ``g.game_pk``.
    """
    tracked = f"bat_speed >= {SETTINGS.min_tracked_bat_speed_mph}"
    breaking = _is(FAMILIES[1].codes)
    columns = [
        f"count(*) FILTER (WHERE strikes = 2 AND {SWING}) AS two_swings",
        "count(*) FILTER (WHERE strikes = 2 AND description = 'foul') AS two_fouls",
        f"count(*) FILTER (WHERE strikes = 2 AND {SWING} AND NOT {WHIFF}) AS two_contacts",
        *(f"count({name}) FILTER (WHERE {tracked}) AS {name}_n, "
          f"coalesce(sum({name}) FILTER (WHERE {tracked}), 0) AS {name}_sum"
          for name in ("bat_speed", "swing_length", "attack_angle", "swing_path_tilt")),
        *(f"count(*) FILTER (WHERE {_quadrant(name)} AND {SWING}) AS swings_{name}, "
          f"count(*) FILTER (WHERE {_quadrant(name)} AND {WHIFF}) AS whiffs_{name}"
          for name in QUADRANTS),
        f"count(*) FILTER (WHERE {breaking} AND plate_z < sz_bot AND {THROWN}) AS brk_low",
        f"count(*) FILTER (WHERE {breaking} AND plate_z < sz_bot AND {SWING}) AS brk_low_swings",
        *(f"count(*) FILTER (WHERE arm_angle IS NOT NULL AND {_slot_case('arm_angle')} = '{slot}'"
          f" AND {SWING}) AS slot_swings_{slot}, "
          f"count(*) FILTER (WHERE arm_angle IS NOT NULL AND {_slot_case('arm_angle')} = '{slot}'"
          f" AND {WHIFF}) AS slot_whiffs_{slot}"
          for slot in ARM_SLOTS),
    ]  # fmt: skip
    body = ",\n               ".join(columns)
    return f"""
        SELECT p.game_pk, p.batter AS batter_id, CAST(g.season AS INTEGER) AS season,
               g.game_date AS game_start,
               {body},
               {counted} AS counted
        FROM silver.pitches p JOIN silver.games g ON g.game_pk = p.game_pk
        GROUP BY p.game_pk, p.batter, g.season, g.game_date, g.game_pk
        ORDER BY g.game_date, p.game_pk, p.batter
    """


def team_alignment_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per (game, fielding team): pitches with a recorded alignment, and shifts."""
    return f"""
        SELECT p.game_pk, CASE WHEN p.inning_topbot = 'Top' THEN g.home_team_id
                               ELSE g.away_team_id END AS team_id,
               g.game_date AS game_start,
               count(p.if_fielding_alignment) AS aligned,
               count(*) FILTER (WHERE p.if_fielding_alignment = 'Infield shift') AS shifted,
               {counted} AS counted
        FROM silver.pitches p JOIN silver.games g ON g.game_pk = p.game_pk
        GROUP BY ALL
        ORDER BY g.game_date, p.game_pk, team_id
    """


def lineup_sql() -> SqlText:
    """The hitters each starter faces (the other side's starting lineup)."""
    return """
        WITH starters AS (
            SELECT game_pk, TRUE AS is_home, "homeSP_ID" AS pitcher_id
            FROM silver.game_boxscore WHERE "homeSP_ID" IS NOT NULL
            UNION ALL
            SELECT game_pk, FALSE, "awaySP_ID" FROM silver.game_boxscore
            WHERE "awaySP_ID" IS NOT NULL
        )
        SELECT s.game_pk, s.pitcher_id, l.batting_order, l.mlbam_id AS batter_id
        FROM starters s
        JOIN silver.lineup_actual l ON l.game_pk = s.game_pk AND l.is_home = NOT s.is_home
        ORDER BY s.game_pk, s.pitcher_id, l.batting_order
    """


# ---------------------------------------------------------------------------
# Lag-1 windows
# ---------------------------------------------------------------------------
def _ordered(lines: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = lines.copy()
    rows["game_start"] = pd.to_datetime(rows["game_start"], utc=True)
    rows["counted"] = rows["counted"].fillna(True).astype(bool)
    return rows.sort_values(["game_start", "game_pk", *keys]).reset_index(drop=True)


def _counts(rows: pd.DataFrame, exclude: set[str]) -> pd.DataFrame:
    values = rows[[c for c in rows.columns if c not in exclude]].astype(float).fillna(0.0)
    values.loc[~rows["counted"].to_numpy()] = 0.0
    values["games"] = rows["counted"].astype(float).to_numpy()
    return values


def _ratio(numerator: pd.Series[float], denominator: pd.Series[float]) -> pd.Series[float]:
    result: pd.Series[float] = numerator / denominator.where(denominator > 0)
    return result


def _shrunk(
    numerator: pd.Series[float],
    denominator: pd.Series[float],
    prior: pd.Series[float],
    weight: float,
) -> pd.Series[float]:
    result: pd.Series[float] = (numerator.fillna(0) + weight * prior) / (
        denominator.fillna(0) + weight
    )
    return result


def league_rates(
    counts: pd.DataFrame,
    seasons: pd.Series[int],
    pairs: dict[str, tuple[str, str]],
    settings: PitchInputSettings = SETTINGS,
) -> pd.DataFrame:
    """Each ``name: (numerator, denominator)`` rate over the previous season present, per row.

    ``counts`` is already zero on rows that do not count. A season with no earlier one (or none
    with that denominator) takes :attr:`PitchInputSettings.first_season`.
    """
    by_season: dict[int, dict[str, float]] = {
        int(str(season)): {str(k): float(v) for k, v in row.items()}
        for season, row in counts.groupby(seasons.to_numpy()).sum().to_dict("index").items()
    }
    ordered = sorted(int(season) for season in seasons.unique())
    previous = dict(zip(ordered[1:], ordered[:-1], strict=True))
    columns: dict[str, pd.Series[float]] = {}
    for name, (numerator, denominator) in pairs.items():
        rates: dict[int, float] = {}
        for season in ordered:
            earlier = previous.get(season)
            total = by_season[earlier][denominator] if earlier is not None else 0.0
            rates[season] = (
                by_season[earlier][numerator] / total
                if earlier is not None and total > 0
                else settings.first_season[name]
            )
        columns[name] = seasons.map(rates).astype(float)
    return pd.DataFrame(columns, index=counts.index)


def _entropy(window: pd.DataFrame) -> tuple[pd.Series[float], pd.Series[float]]:
    """Shannon entropy (nats) of the pitch-type mix and the number of types >= the usable share."""
    types = window[[f"n_{code}" for code in PITCH_TYPES]].to_numpy()
    total = types.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = np.where(total > 0, types / total, np.nan)
        logs = np.where(shares > 0, np.log(shares), 0.0)
    entropy = -np.nansum(shares * logs, axis=1)
    usable = (shares >= SETTINGS.usable_share).sum(axis=1).astype(float)
    empty = ~(total[:, 0] > 0)  # no pitches, or no earlier start at all (the window is NaN)
    entropy[empty], usable[empty] = np.nan, np.nan
    return pd.Series(entropy, index=window.index), pd.Series(usable, index=window.index)


def _top_family_share(window: pd.DataFrame, settings: PitchInputSettings) -> pd.Series[float]:
    """Share of two-strike pitches from the family with the best whiff rate (enough swings)."""
    rates = np.column_stack(
        [
            np.where(
                window[f"swings_{family.name}"] >= settings.family_whiff_min_swings,
                window[f"whiffs_{family.name}"]
                / window[f"swings_{family.name}"].where(window[f"swings_{family.name}"] > 0),
                np.nan,
            )
            for family in FAMILIES
        ]
    )
    twos = np.column_stack([window[f"two_{family.name}"].to_numpy() for family in FAMILIES])
    total = twos.sum(axis=1)
    has_top = ~np.isnan(rates).all(axis=1) & (total > 0)
    top = np.nanargmax(np.where(np.isnan(rates), -1.0, rates), axis=1)
    share = np.where(has_top, twos[np.arange(len(twos)), top] / np.maximum(total, 1), np.nan)
    return pd.Series(share, index=window.index)


def pitcher_features(
    start_lines: pd.DataFrame, settings: PitchInputSettings = SETTINGS
) -> pd.DataFrame:
    """The pitcher-side metrics of every start, from his earlier starts only.

    Returns:
        Every start (``KEY_COLUMNS`` and ``team_id``) with the pitcher-side metrics, plus
        ``ff_vaa_high_r10`` (for ``attack_vaa_gap``), the arm angle and the location shares the
        lineup metrics need.
    """
    rows = _ordered(start_lines, ["is_home"])
    keys = {"game_pk", "pitcher_id", "is_home", "season", "game_start", "team_id", "counted"}
    counts = _counts(rows, keys)
    pitcher = rows["pitcher_id"]
    window = lagged_window_sums(counts, pitcher, settings.pitcher_starts)
    recent = lagged_window_sums(counts[["arm_sum", "arm_n"]], pitcher, settings.recent_starts)
    career = lagged_window_sums(counts[["arm_sum", "arm_n"]], pitcher, None)
    tto = lagged_window_sums(counts, pitcher, settings.tto_starts)
    pairs = {
        "tto_k1": ("tto_k1", "tto_pa1"), "tto_k3": ("tto_k3", "tto_pa3"),
        "tto_x1": ("tto_x1", "tto_den1"), "tto_x3": ("tto_x3", "tto_den3"),
        "edge_called": ("edge_called", "edge_taken"),
        "barrel": ("barrels", "bip_tracked"), "xslg": ("xslg_sum", "xslg_n"),
    }  # fmt: skip
    league = league_rates(counts, rows["season"], pairs, settings)
    out = rows[[*KEY_COLUMNS, "team_id"]].copy()
    out["arm_angle_r10"] = _ratio(window["arm_sum"], window["arm_n"])
    out["arm_angle_change"] = _ratio(recent["arm_sum"], recent["arm_n"]) - _ratio(
        career["arm_sum"], career["arm_n"]
    )
    out["axis_deviation_r10"] = _ratio(window["axis_sum"], window["axis_n"])
    out["release_x_sd_r10"] = np.sqrt(_ratio(window["rel_x_ss"], window["rel_df"]))
    out["release_z_sd_r10"] = np.sqrt(_ratio(window["rel_z_ss"], window["rel_df"]))
    out["ff_vaa_high_r10"] = _ratio(window["vaa_sum"], window["vaa_n"])
    out["mix_entropy_r10"], out["usable_pitches_r10"] = _entropy(window)
    out["velo_fade_r10"] = _ratio(window["late_sum"], window["late_n"]) - _ratio(
        window["early_sum"], window["early_n"]
    )
    prior = settings.rate_prior
    out["tto_k_drop_r30"] = _shrunk(
        tto["tto_k3"], tto["tto_pa3"], league["tto_k3"], prior
    ) - _shrunk(tto["tto_k1"], tto["tto_pa1"], league["tto_k1"], prior)
    out["tto_xwoba_rise_r30"] = _shrunk(
        tto["tto_x3"], tto["tto_den3"], league["tto_x3"], prior
    ) - _shrunk(tto["tto_x1"], tto["tto_den1"], league["tto_x1"], prior)
    out["edge_called_strike_r10"] = _shrunk(
        window["edge_called"], window["edge_taken"], league["edge_called"], prior
    )
    out["ahead_share_r10"] = _ratio(window["ahead"], window["thrown"])
    out["one_one_strike_r10"] = _ratio(window["one_one_strikes"], window["one_one"])
    out["two_strike_top_share_r10"] = _top_family_share(window, settings)
    out["run_value_per100_r10"] = 100 * _ratio(window["run_value"], window["thrown"])
    bip = settings.contact_prior
    family_league = league_rates(
        counts,
        rows["season"],
        {f"hard_{f.name}": (f"hard_{f.name}", f"bip_{f.name}") for f in FAMILIES},
        settings.model_copy(
            update={"first_season": {**settings.first_season,
                                     **{f"hard_{f.name}": settings.first_season["hard"]
                                        for f in FAMILIES}}}
        ),
    )  # fmt: skip
    for family in FAMILIES:
        name = family.name
        out[f"hard_hit_allowed_{name}_r10"] = _shrunk(
            window[f"hard_{name}"], window[f"bip_{name}"], family_league[f"hard_{name}"], bip
        )
    out["barrel_allowed_r10"] = _shrunk(
        window["barrels"], window["bip_tracked"], league["barrel"], bip
    )
    out["xslg_allowed_r10"] = _shrunk(window["xslg_sum"], window["xslg_n"], league["xslg"], bip)
    located = window[[f"loc_{name}" for name in QUADRANTS]]
    total = located.sum(axis=1)
    for name in QUADRANTS:
        out[f"share_{name}"] = _ratio(window[f"loc_{name}"], total)
    return out


def batter_rates(
    batter_lines: pd.DataFrame, settings: PitchInputSettings = SETTINGS
) -> pd.DataFrame:
    """Each hitter's rates and means over his previous games, before each game he played."""
    rows = _ordered(batter_lines, ["batter_id"])
    counts = _counts(rows, {"game_pk", "batter_id", "season", "game_start", "counted"})
    window = lagged_window_sums(counts, rows["batter_id"], settings.batter_games)
    pairs = {
        "two_foul": ("two_fouls", "two_swings"),
        "two_contact": ("two_contacts", "two_swings"),
        "chase_brk_low": ("brk_low_swings", "brk_low"),
        **{f"whiff_{name}": (f"whiffs_{name}", f"swings_{name}") for name in QUADRANTS},
        **{f"slot_{slot}": (f"slot_whiffs_{slot}", f"slot_swings_{slot}") for slot in ARM_SLOTS},
        "bat_speed": ("bat_speed_sum", "bat_speed_n"),
        "swing_length": ("swing_length_sum", "swing_length_n"),
        "attack_angle": ("attack_angle_sum", "attack_angle_n"),
        "swing_tilt": ("swing_path_tilt_sum", "swing_path_tilt_n"),
    }
    first = {**settings.first_season,
             **{f"whiff_{name}": settings.first_season["whiff_q"] for name in QUADRANTS},
             **{f"slot_{slot}": settings.first_season["whiff_slot"] for slot in ARM_SLOTS}}  # fmt: skip
    league = league_rates(
        counts, rows["season"], pairs, settings.model_copy(update={"first_season": first})
    )
    rates = rows[["game_pk", "batter_id"]].copy()
    for name, (numerator, denominator) in pairs.items():
        bat = name in ("bat_speed", "swing_length", "attack_angle", "swing_tilt")
        if bat:
            # nothing before bat tracking: no window swings and no league swings yet
            tracked = window[denominator].fillna(0) > 0
            value = _shrunk(
                window[numerator], window[denominator], league[name], settings.bat_prior
            )
            rates[name] = value.where(tracked).to_numpy()
        else:
            rates[name] = _shrunk(
                window[numerator], window[denominator], league[name], settings.rate_prior
            ).to_numpy()
    return rates


def _weighted(hitters: pd.DataFrame, column: str, rows: int) -> pd.Series[float]:
    """Slot-weighted mean of ``column`` over each start's hitters with a value (NaN if none)."""
    known = hitters[column].notna()
    frame = pd.DataFrame(
        {"row": hitters["row"][known], "value": (hitters[column] * hitters["weight"])[known],
         "weight": hitters["weight"][known]}
    )  # fmt: skip
    summed = frame.groupby("row")[["value", "weight"]].sum()
    return _ratio(summed["value"], summed["weight"]).reindex(range(rows))


def lineup_features(
    pitchers: pd.DataFrame,
    lineups: pd.DataFrame,
    rates: pd.DataFrame,
    settings: PitchInputSettings = SETTINGS,
) -> pd.DataFrame:
    """The lineup-side metrics of every start (``pitchers`` from :func:`pitcher_features`)."""
    keyed = pitchers[["game_pk", "pitcher_id"]].assign(row=np.arange(len(pitchers)))
    hitters = lineups.merge(keyed, on=["game_pk", "pitcher_id"], how="inner")
    hitters = hitters.merge(rates, on=["game_pk", "batter_id"], how="left", validate="many_to_one")
    hitters["weight"] = hitters["batting_order"].map(dict(enumerate(SLOT_WEIGHTS, start=1)))
    hitters["weight"] = hitters["weight"].fillna(0.0)
    count = len(pitchers)
    out = pd.DataFrame(index=range(count))
    out["lineup_two_strike_foul"] = _weighted(hitters, "two_foul", count)
    out["lineup_two_strike_contact"] = _weighted(hitters, "two_contact", count)
    out["lineup_bat_speed"] = _weighted(hitters, "bat_speed", count)
    out["lineup_swing_length"] = _weighted(hitters, "swing_length", count)
    out["lineup_attack_angle"] = _weighted(hitters, "attack_angle", count)
    out["lineup_swing_tilt"] = _weighted(hitters, "swing_tilt", count)
    out["lineup_chase_breaking_low"] = _weighted(hitters, "chase_brk_low", count)
    whiff = {name: _weighted(hitters, f"whiff_{name}", count) for name in QUADRANTS}
    shares = pitchers[[f"share_{name}" for name in QUADRANTS]].reset_index(drop=True)
    matchup = pd.Series(0.0, index=shares.index)
    for name in QUADRANTS:
        matchup = matchup + shares[f"share_{name}"] * whiff[name]
    out["location_matchup_whiff"] = matchup.where(shares.notna().all(axis=1))
    slot = slot_of(pitchers["arm_angle_r10"].reset_index(drop=True), settings)
    by_slot = {name: _weighted(hitters, f"slot_{name}", count) for name in ARM_SLOTS}
    out["lineup_whiff_vs_arm_slot"] = np.select(
        [slot == name for name in ARM_SLOTS], [by_slot[name] for name in ARM_SLOTS], np.nan
    )
    out["attack_vaa_gap"] = out["lineup_attack_angle"] + pitchers["ff_vaa_high_r10"].reset_index(
        drop=True
    )
    out.index = pitchers.index
    return out


def slot_of(
    arm_angles: pd.Series[float], settings: PitchInputSettings = SETTINGS
) -> pd.Series[str]:
    """Each arm angle's slot (``low``, ``mid``, ``high``); NaN without an angle."""
    low, high = settings.arm_slot_edges
    slots = np.select([arm_angles < low, arm_angles < high, arm_angles >= high],
                      ["low", "mid", "high"], default="")  # fmt: skip
    return pd.Series(slots, index=arm_angles.index).replace("", np.nan)


def team_shift_rates(
    alignment: pd.DataFrame, settings: PitchInputSettings = SETTINGS
) -> pd.DataFrame:
    """Each fielding team's infield-shift share over its previous games, before each game."""
    rows = _ordered(alignment, ["team_id"])
    counts = _counts(rows, {"game_pk", "team_id", "game_start", "counted"})
    window = lagged_window_sums(counts, rows["team_id"], settings.team_games)
    return rows[["game_pk", "team_id"]].assign(
        team_shift_rate_r20=_ratio(window["shifted"], window["aligned"])
    )


def wall_clock(times: pd.Series[pd.Timestamp]) -> pd.Series[pd.Timestamp]:
    """First-pitch times as ``silver.games`` stores them: Eastern wall-clock time, no time zone.

    The windows sort on these times as if they were UTC (only the order matters); the stored
    column drops that label so it reads as the same clock time as ``silver.games.game_date``.
    """
    stamped = pd.to_datetime(times)
    naive: pd.Series[pd.Timestamp] = (
        stamped.dt.tz_localize(None) if stamped.dt.tz is not None else stamped
    )
    return naive


class PitchInputs(BaseModel):
    """The raw rows the table is built from, read once."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    start_lines: pd.DataFrame
    batter_lines: pd.DataFrame
    alignment: pd.DataFrame
    lineups: pd.DataFrame


def load_inputs(connection: duckdb.DuckDBPyConnection) -> PitchInputs:
    """Read the raw rows on one DuckDB thread (float sums are then bit-identical every build)."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        start_counted = counted_condition(connection, "s.game_pk")
        game_counted = counted_condition(connection, "g.game_pk")
        return PitchInputs(
            start_lines=connection.execute(start_lines_sql(start_counted)).df(),
            batter_lines=connection.execute(batter_lines_sql(game_counted)).df(),
            alignment=connection.execute(team_alignment_sql(game_counted)).df(),
            lineups=connection.execute(lineup_sql()).df(),
        )
    finally:
        connection.execute(f"SET threads = {threads}")


def build_frame(inputs: PitchInputs, settings: PitchInputSettings = SETTINGS) -> pd.DataFrame:
    """The table: one row per start, :data:`KEY_COLUMNS` and :data:`METRIC_COLUMNS`."""
    pitchers = pitcher_features(inputs.start_lines, settings)
    lineup = lineup_features(pitchers, inputs.lineups, batter_rates(inputs.batter_lines, settings))
    frame = pd.concat([pitchers, lineup], axis=1)
    shifts = team_shift_rates(inputs.alignment, settings)
    frame = frame.merge(shifts, on=["game_pk", "team_id"], how="left", validate="one_to_one")
    frame["game_start"] = wall_clock(frame["game_start"])
    return frame[[*KEY_COLUMNS, *METRIC_COLUMNS]]


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_pitch_inputs_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT * FROM _pitch_inputs_frame ORDER BY game_start, game_pk, is_home",
        )
    finally:
        connection.unregister("_pitch_inputs_frame")


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class PitchInputsReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    starts: int
    duplicate_starts: int
    mean_arm_angle: float
    mean_vaa: float
    mean_entropy: float
    mean_two_strike_contact: float
    mean_run_value_per100: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> PitchInputsReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT (game_pk, pitcher_id)),
               avg(arm_angle_r10), avg(ff_vaa_high_r10), avg(mix_entropy_r10),
               avg(lineup_two_strike_contact), avg(run_value_per100_r10)
        FROM {TABLE}
        """
    ).fetchone()
    starts = connection.execute(
        'SELECT count("homeSP_ID") + count("awaySP_ID") FROM silver.game_boxscore'
    ).fetchone()
    assert row is not None and starts is not None
    return PitchInputsReport(
        rows=int(row[0]),
        starts=int(starts[0]),
        duplicate_starts=int(row[0]) - int(row[1]),
        mean_arm_angle=float(row[2]),
        mean_vaa=float(row[3]),
        mean_entropy=float(row[4]),
        mean_two_strike_contact=float(row[5]),
        mean_run_value_per100=float(row[6]),
    )


def enforce(
    connection: duckdb.DuckDBPyConnection, report: PitchInputsReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_starts", report.rows - report.starts, 0, 0),
        range_rule("duplicate_starts", report.duplicate_starts, 0, 0),
        range_rule("mean_arm_angle", report.mean_arm_angle, 30.0, 50.0),
        range_rule("mean_vaa", report.mean_vaa, -7.0, -2.0),
        range_rule("mean_entropy", report.mean_entropy, 0.8, 2.0),
        range_rule("mean_two_strike_contact", report.mean_two_strike_contact, 0.6, 0.9),
        range_rule("mean_run_value_per100", report.mean_run_value_per100, -2.0, 2.0),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Strikeout pitch-level inputs")
        materialize(connection, build_frame(load_inputs(connection)))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Strikeout pitch-level inputs")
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
