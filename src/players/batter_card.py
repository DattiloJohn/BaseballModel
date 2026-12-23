"""``gold.batter_card``: a hitter's season percentile card, in the layout of Baseball Savant's.

One row per (season, hitter, statistic) for every hitter with a regular-season plate appearance,
in the sections Value, Batting, Fielding and Running. The Baseball Analysis page draws the card
from this table: the twenty rows of Savant's card (``shown_by_default``), and further batting
statistics the viewer can add (:data:`EXTRAS`).

``gold.batter_card_splits`` holds the batting rows again for each pitcher hand (``vs L`` and
``vs R``): the same formulas on the pitches that hand threw, each ranked against the hitters of
that season who qualify against that hand (:data:`PA_PER_TEAM_GAME` plate appearances per team
game, times the league's share of plate appearances against the hand that season; this project's
rule). Every split percentile is ``computed``: Savant's ranks cover whole seasons only. Run
values, fielding and speed are not split. The two hands add up to the whole season, which a gate
checks on every count (:func:`split_mismatches`).

**Not a model input.** A row describes the whole season it is filed under.

**Values.** The thirteen batting statistics are computed from ``silver.pitches``
(:func:`batting_totals_sql`, :func:`batting_values`); on the 2026 season they equal Savant's
card for the hitter they were checked against, to its rounding. The run values, outs above
average, arm strength and sprint speed are Savant's season leaderboards
(``bronze.savant_*``, :mod:`src.statcast.savant_leaderboards`); only sprint speed is held for
seasons before :data:`~src.statcast.savant_leaderboards.CARD_SEASONS`, so the others are empty
there. Runs, RBI, stolen bases and caught stealing are the season totals of
``gold.batter_season_stats`` (:mod:`src.players.season_stats`), and OPS is on-base plus slugging.

**Percentiles** run from 1 to 100. ``direction`` says how to read one: ``higher`` and ``lower``
say which values are good, and the percentile is higher for the better one (chase, whiff and
strikeout rates are ``lower``); ``neutral`` statistics (batted-ball mix, spray and swing
tendencies, launch angle) are neither good nor bad, and their percentile is simply higher for a
higher value. ``percentile_source`` says where one came from:

* ``savant``: Savant's own rank, wherever its percentile board gives one (2026).
* ``computed``: ranked here against a pool of the same season: the players Savant ranked on that
  statistic when it ranked any, else the players who meet this table's qualifying rule.

**Qualified** (a solid bar with its number): Savant ranked the player; or, for statistics Savant's
board does not rank, :data:`PA_PER_TEAM_GAME` plate appearances per team game (batting
statistics, batting and baserunning run value), :attr:`CardSettings.fielding_outs` outs in the
field (fielding run value, and arm value among players of the same position group) or a listing
on the sprint-speed board. These fielding and baserunning rules are this project's, not Savant's,
so such a percentile can differ from Savant's by a few points. An unqualified player still gets a
percentile against the pool, drawn faded.

CLI
---
    python -m src.players.batter_card           # build and enforce the gates
    python -m src.players.batter_card --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, Literal, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.functions import (
    BARREL_CODE,
    HARD_HIT_MPH,
    SWING_DESCRIPTIONS,
    WHIFF_DESCRIPTIONS,
)
from src.core.sql_helpers import SqlText, sql_in_list
from src.statcast.statcast_sql import PULL_SIDE_DEGREES, SPRAY_ANGLE
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.batter_card"
SPLIT_TABLE: Final[str] = "gold.batter_card_splits"
HANDS: Final[tuple[str, ...]] = ("L", "R")
BUILDER_COMMAND: Final[str] = "python -m src.players.batter_card"
SOURCES: Final[tuple[str, ...]] = (
    "src/players/batter_card.py",
    "src/core/functions.py",
    "src/statcast/statcast_sql.py",
    "src/core/sql_helpers.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.pitches",
    "silver.team_game",
    "bronze.chadwick_register",
    "bronze.savant_batter_percentiles",
    "bronze.savant_batting_run_value",
    "bronze.savant_baserunning_run_value",
    "bronze.savant_fielding_run_value",
    "bronze.savant_outs_above_average",
    "bronze.savant_arm_strength",
    "bronze.savant_sprint_speed",
    "gold.batter_season_stats",
)
SPLIT_DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.pitches",
    "silver.team_game",
    "bronze.chadwick_register",
)
PA_PER_TEAM_GAME: Final[float] = 2.1
"""Savant's batting qualifier: plate appearances per team game."""

SWINGS: Final[frozenset[str]] = SWING_DESCRIPTIONS | {
    "foul_bunt", "swinging_pitchout", "foul_pitchout",
}  # fmt: skip
"""Swings as Savant counts them (``src.analysis.stat_stability``'s set; a test holds them equal)."""
WHIFFS: Final[frozenset[str]] = WHIFF_DESCRIPTIONS | {"swinging_pitchout"}

Section = Literal["Value", "Batting", "Pitching", "Fielding", "Running"]
Rule = Literal["pa", "fielding", "listed", "savant_only", "innings", "total"]
Direction = Literal["higher", "lower", "neutral"]
Ties = Literal["half", "worst"]
Pool = Literal["ranked", "everyone"]


class Statistic(BaseModel):
    """One row of the card."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    key: str
    """The column of the values frame."""
    section: Section
    label: str
    rule: Rule
    """How a player qualifies where Savant's percentile board does not say."""
    decimals: int = 1
    direction: Direction = "higher"
    """Which values are good; ``neutral``: neither."""
    shown_by_default: bool = True
    """Whether the card shows the row before the viewer adds anything."""
    savant_rank: str | None = None
    """The column of ``bronze.savant_batter_percentiles`` that ranks it."""
    ties: Ties = "half"
    """How tied values share their place: half each, or all at the least favourable end (Savant's
    ranks of pitchers' barrel counts)."""
    pool: Pool = "ranked"
    """Whom a computed percentile is ranked against: the players Savant ranked (or who qualify),
    or ``everyone`` with a value (Savant's pool for maximum exit velocity)."""
    in_splits: bool = True
    """Whether the split table holds the row too: season totals are not split by hand."""


def _stat(key: str, section: Section, label: str, rule: Rule, **extra: object) -> Statistic:
    return Statistic.model_validate(
        {"key": key, "section": section, "label": label, "rule": rule, **extra}
    )


DEFAULT_STATISTICS: Final[tuple[Statistic, ...]] = (
    _stat("batting_runs", "Value", "Batting Run Value", "pa", decimals=0),
    _stat("baserunning_runs", "Value", "Baserunning Run Value", "pa", decimals=0),
    _stat("fielding_runs", "Value", "Fielding Run Value", "fielding", decimals=0),
    _stat("xwoba", "Batting", "xwOBA", "pa", decimals=3, savant_rank="xwoba"),
    _stat("xba", "Batting", "xBA", "pa", decimals=3, savant_rank="xba"),
    _stat("xslg", "Batting", "xSLG", "pa", decimals=3, savant_rank="xslg"),
    _stat("exit_velocity", "Batting", "Avg Exit Velo", "pa", savant_rank="exit_velocity"),
    _stat("barrel_pct", "Batting", "Barrel %", "pa", savant_rank="brl_percent"),
    _stat("hard_hit_pct", "Batting", "Hard-Hit %", "pa", savant_rank="hard_hit_percent"),
    _stat("sweet_spot_pct", "Batting", "LA Sweet-Spot %", "pa"),
    _stat("bat_speed", "Batting", "Bat Speed", "pa", savant_rank="bat_speed"),
    _stat("squared_up_pct", "Batting", "Squared-Up %", "pa", savant_rank="squared_up_rate"),
    _stat("chase_pct", "Batting", "Chase %", "pa", direction="lower",
          savant_rank="chase_percent"),
    _stat("whiff_pct", "Batting", "Whiff %", "pa", direction="lower",
          savant_rank="whiff_percent"),
    _stat("k_pct", "Batting", "K %", "pa", direction="lower", savant_rank="k_percent"),
    _stat("bb_pct", "Batting", "BB %", "pa", savant_rank="bb_percent"),
    _stat("range_oaa", "Fielding", "Range (OAA)", "savant_only", decimals=0, savant_rank="oaa"),
    _stat("arm_runs", "Fielding", "Arm Value", "fielding", decimals=0),
    _stat("arm_strength", "Fielding", "Arm Strength", "savant_only",
          savant_rank="arm_strength"),
    _stat("sprint_speed", "Running", "Sprint Speed", "listed", savant_rank="sprint_speed"),
)  # fmt: skip
"""The rows of Savant's card, in the order it shows them."""


def _extra(key: str, label: str, rule: Rule = "pa", **extra: object) -> Statistic:
    return _stat(key, "Batting", label, rule, shown_by_default=False, **extra)


EXTRAS: Final[tuple[Statistic, ...]] = (
    _extra("avg", "AVG", decimals=3),
    _extra("obp", "OBP", decimals=3),
    _extra("slg", "SLG", decimals=3),
    _extra("iso", "ISO", decimals=3),
    _extra("woba", "wOBA", decimals=3),
    _extra("babip", "BABIP", decimals=3),
    _extra("home_runs", "Home Runs", decimals=0),
    _extra("xobp", "xOBP", decimals=3, savant_rank="xobp"),
    _extra("xiso", "xISO", decimals=3, savant_rank="xiso"),
    _extra("barrels", "Barrels", decimals=0, savant_rank="brl"),
    _extra("max_exit_velocity", "Max Exit Velo", savant_rank="max_ev", pool="everyone"),
    _extra("launch_angle", "Avg Launch Angle", direction="neutral"),
    _extra("ground_ball_pct", "Ground Ball %", direction="neutral"),
    _extra("line_drive_pct", "Line Drive %", direction="neutral"),
    _extra("fly_ball_pct", "Fly Ball %", direction="neutral"),
    _extra("popup_pct", "Popup %", direction="neutral"),
    _extra("pull_pct", "Pull %", direction="neutral"),
    _extra("oppo_pct", "Opposite Field %", direction="neutral"),
    _extra("swing_pct", "Swing %", direction="neutral"),
    _extra("zone_swing_pct", "Zone Swing %", direction="neutral"),
    _extra("zone_contact_pct", "Zone Contact %"),
    _extra("swing_length", "Swing Length", direction="neutral", savant_rank="swing_length"),
    _extra("ops", "OPS", decimals=3),
    _extra("runs_scored", "Runs", decimals=0, rule="total", in_splits=False),
    _extra("rbi", "RBI", decimals=0, rule="total", in_splits=False),
    _stat("stolen_bases", "Running", "Stolen Bases", "total", decimals=0, shown_by_default=False,
          in_splits=False),
    _stat("caught_stealing", "Running", "Caught Stealing", "total", decimals=0,
          direction="neutral", shown_by_default=False, in_splits=False),
)  # fmt: skip
"""Statistics the viewer can add to the card."""
STATISTICS: Final[tuple[Statistic, ...]] = (*DEFAULT_STATISTICS, *EXTRAS)
"""Every row a card holds; ``stat_order`` counts through them, the default rows first."""
SPLIT_STATISTICS: Final[tuple[Statistic, ...]] = tuple(
    stat for stat in STATISTICS if stat.section == "Batting" and stat.in_splits
)
"""The rows that are split by pitcher hand."""


class CardSettings(BaseModel):
    """Qualifying and swing thresholds (fixed in advance)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    fielding_outs: int = 1000
    """Outs in the field that qualify a player for the fielding run values."""
    slowest_swing_share: float = 0.1
    """Savant's "competitive" swings leave out each hitter's slowest tenth..."""
    kept_swing_mph: float = 60.0
    kept_exit_mph: float = 90.0
    """...except swings at least this fast that sent the ball off at least this fast."""
    squared_up_fraction: float = 0.8
    bat_weight: float = 1.23
    pitch_weight: float = 0.23
    """Squared up: exit velocity at least ``fraction`` of ``bat x bat speed + pitch x pitch speed
    at the plate``."""


SETTINGS: Final[CardSettings] = CardSettings()


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def plate_speed_sql() -> SqlText:
    """The pitch's speed (mph) as it reaches the front of the plate, from its flight constants."""
    time = "((-vy0 - sqrt(greatest(vy0 * vy0 - 2 * ay * (50 - 17.0 / 12), 0))) / ay)"
    parts = " + ".join(f"power(v{axis}0 + a{axis} * {time}, 2)" for axis in "xyz")
    return f"sqrt({parts}) * 3600 / 5280"


BATTED_BALL: Final[SqlText] = (
    "description LIKE 'hit_into_play%' AND events IS DISTINCT FROM 'catcher_interf'"
)
"""A batted ball on the cards. Statcast files a catcher's interference as a ball in play; Savant
does not count it (its 2026 pitch-type hard-hit rates match on all 9 rows holding one only with it
left out)."""


def batting_totals_sql(settings: CardSettings = SETTINGS, by_hand: bool = False) -> SqlText:
    """One row per (season, batter): the counts and sums behind the batting statistics.

    With ``by_hand``, one row per (season, batter, ``pitcher_hand``), including a hand the batter
    saw without finishing a plate appearance. Competitive swings are chosen over the hitter's
    whole season either way, so the two hands add up to it.

    A batted ball is a pitch hit into play, except one ruled catcher's interference
    (:data:`BATTED_BALL`). A plate appearance is any ending event but ``truncated_pa`` and
    ``game_advisory``. Average
    exit velocity leaves out bunted balls (a play description that mentions a bunt), as Savant's
    ranks do; barrel and hard-hit rates keep them. Expected wOBA covers the events with a wOBA
    denominator except catcher's interference. A competitive swing is a tracked, unbunted swing
    outside the hitter's slowest tenth, or one at ``kept_swing_mph`` or more that left the bat at
    ``kept_exit_mph`` or more. Expected batting average and slugging are over ``expected_ab``: the
    at-bats less those ending on a ball in play without an estimate, which Savant's ranks suggest
    it leaves out. Expected on-base percentage is
    expected hits (a ball in play without an estimate counting as it ended), unintentional walks
    and hit batters over at-bats, those walks and hit batters: of the forms tried, the one whose
    ranks sit closest to Savant's.
    """
    swings = sql_in_list(sorted(SWINGS))
    whiffs = sql_in_list(sorted(WHIFFS))
    plate = "events IS NOT NULL AND events NOT IN ('truncated_pa', 'game_advisory')"
    no_ab = (
        "('walk', 'intent_walk', 'hit_by_pitch', 'sac_fly', 'sac_fly_double_play', 'sac_bunt', "
        "'sac_bunt_double_play', 'catcher_interf')"
    )
    at_bat = f"{plate} AND events NOT IN {no_ab}"
    hits = "('single', 'double', 'triple', 'home_run')"
    in_play = BATTED_BALL
    # a ball in play carries both estimates or neither
    untracked = f"({in_play} AND xba IS NULL)"
    woba = "woba_denom = 1 AND events <> 'catcher_interf'"
    thrown = "description NOT IN ('automatic_ball', 'automatic_strike')"
    squared = (
        f"{in_play} AND launch_speed >= {settings.squared_up_fraction} * "
        f"({settings.bat_weight} * bat_speed + {settings.pitch_weight} * plate_speed)"
    )
    hand = ", pitcher_hand" if by_hand else ""
    having = "" if by_hand else f"HAVING count(*) FILTER (WHERE {plate}) > 0"
    return f"""
        WITH pitches AS (
            SELECT CAST(year(game_date) AS INTEGER) AS season, batter, events, description,
                   p_throws AS pitcher_hand,
                   zone, launch_speed, launch_angle, launch_speed_angle, bat_speed,
                   bb_type, swing_length,
                   CASE WHEN stand = 'R' THEN -1 ELSE 1 END * {SPRAY_ANGLE} AS pull_angle,
                   woba_value, woba_denom, estimated_woba_using_speedangle AS xwoba,
                   estimated_ba_using_speedangle AS xba,
                   estimated_slg_using_speedangle AS xslg, {plate_speed_sql()} AS plate_speed,
                   description IN {swings} AS swung,
                   regexp_matches(coalesce(des, ''), '(?i)bunt') AS bunted,
                   description IN {swings} AND bat_speed IS NOT NULL
                       AND description NOT IN ('foul_bunt', 'missed_bunt', 'bunt_foul_tip')
                       AND coalesce(events, '') NOT LIKE 'sac_bunt%' AS tracked
            FROM silver.pitches
        ), ranked AS (
            SELECT *, percent_rank() OVER (
                       PARTITION BY season, batter, tracked ORDER BY bat_speed) AS speed_rank
            FROM pitches
        ), flagged AS (
            SELECT *, tracked AND (speed_rank >= {settings.slowest_swing_share}
                       OR (bat_speed >= {settings.kept_swing_mph}
                           AND coalesce(launch_speed, 0) >= {settings.kept_exit_mph}
                           AND {in_play})) AS competitive
            FROM ranked
        )
        SELECT season, batter AS player_id{hand},
               count(*) FILTER (WHERE {plate}) AS pa,
               count(*) FILTER (WHERE {at_bat}) AS ab,
               count(*) FILTER (WHERE {at_bat} AND NOT {untracked}) AS expected_ab,
               count(*) FILTER (WHERE events IN ('strikeout', 'strikeout_double_play')) AS k,
               count(*) FILTER (WHERE events IN ('walk', 'intent_walk')) AS bb,
               count(*) FILTER (WHERE {woba}) AS woba_n,
               fsum(coalesce(xwoba, woba_value)) FILTER (WHERE {woba}) AS xwoba_sum,
               fsum(xba) FILTER (WHERE {in_play} AND {at_bat}) AS xba_sum,
               fsum(xslg) FILTER (WHERE {in_play} AND {at_bat}) AS xslg_sum,
               fsum(coalesce(xba, CAST(events IN {hits} AS DOUBLE)))
                   FILTER (WHERE {in_play} AND {at_bat}) AS xob_sum,
               count(*) FILTER (WHERE {in_play}) AS balls_in_play,
               count(launch_speed) FILTER (WHERE {in_play} AND NOT bunted) AS measured,
               fsum(launch_speed) FILTER (WHERE {in_play} AND NOT bunted) AS exit_sum,
               count(launch_speed_angle) FILTER (WHERE {in_play}) AS coded,
               count(*) FILTER (WHERE {in_play} AND launch_speed_angle = {BARREL_CODE}) AS barrels,
               count(*) FILTER (WHERE {in_play} AND launch_speed >= {HARD_HIT_MPH}) AS hard_hits,
               fsum(CASE WHEN launch_angle BETWEEN 9 AND 31 THEN 1.0
                         WHEN launch_angle IN (8, 32) THEN 0.5 ELSE 0.0 END)
                   FILTER (WHERE {in_play}) AS sweet_spots,
               count(*) FILTER (WHERE competitive) AS competitive_swings,
               fsum(bat_speed) FILTER (WHERE competitive) AS bat_speed_sum,
               count(*) FILTER (WHERE competitive AND {squared}) AS squared_up,
               count(*) FILTER (WHERE zone >= 11 AND {thrown}) AS outside,
               count(*) FILTER (WHERE zone >= 11 AND swung) AS chases,
               count(*) FILTER (WHERE swung) AS swings,
               count(*) FILTER (WHERE description IN {whiffs}) AS whiffs,
               count(*) FILTER (WHERE events IN {hits}) AS hits,
               count(*) FILTER (WHERE events = 'home_run') AS home_runs,
               fsum(CASE events WHEN 'single' THEN 1 WHEN 'double' THEN 2 WHEN 'triple' THEN 3
                                WHEN 'home_run' THEN 4 ELSE 0 END) AS total_bases,
               count(*) FILTER (WHERE events = 'hit_by_pitch') AS hbp,
               count(*) FILTER (WHERE events = 'intent_walk') AS ibb,
               count(*) FILTER (WHERE events IN ('sac_fly', 'sac_fly_double_play')) AS sac_flies,
               fsum(woba_value) FILTER (WHERE {woba}) AS woba_sum,
               max(launch_speed) FILTER (WHERE {in_play}) AS max_exit,
               count(launch_angle) FILTER (WHERE {in_play} AND NOT bunted) AS angled,
               fsum(launch_angle) FILTER (WHERE {in_play} AND NOT bunted) AS angle_sum,
               count(bb_type) FILTER (WHERE {in_play} AND NOT bunted) AS typed,
               count(*) FILTER (WHERE {in_play} AND NOT bunted AND bb_type = 'ground_ball')
                   AS ground_balls,
               count(*) FILTER (WHERE {in_play} AND NOT bunted AND bb_type = 'line_drive')
                   AS line_drives,
               count(*) FILTER (WHERE {in_play} AND NOT bunted AND bb_type = 'fly_ball')
                   AS fly_balls,
               count(*) FILTER (WHERE {in_play} AND NOT bunted AND bb_type = 'popup') AS popups,
               count(pull_angle) FILTER (WHERE {in_play} AND NOT bunted) AS sprayed,
               count(*) FILTER (WHERE {in_play} AND NOT bunted
                                AND pull_angle > {PULL_SIDE_DEGREES}) AS pulled,
               count(*) FILTER (WHERE {in_play} AND NOT bunted
                                AND pull_angle < -{PULL_SIDE_DEGREES}) AS opposite,
               count(*) FILTER (WHERE {thrown}) AS thrown_pitches,
               count(*) FILTER (WHERE zone BETWEEN 1 AND 9 AND {thrown}) AS inside,
               count(*) FILTER (WHERE zone BETWEEN 1 AND 9 AND swung) AS zone_swings,
               count(*) FILTER (WHERE zone BETWEEN 1 AND 9 AND description IN {whiffs})
                   AS zone_whiffs,
               count(swing_length) FILTER (WHERE competitive) AS lengths,
               fsum(swing_length) FILTER (WHERE competitive) AS length_sum
        FROM flagged
        GROUP BY season, batter{hand}
        {having}
        ORDER BY season, player_id{hand}
    """


def team_games_sql() -> SqlText:
    """Each season's games per team (the median over teams)."""
    return """
        SELECT season, median(games) AS team_games
        FROM (SELECT CAST(season AS INTEGER) AS season, team_id, count(*) AS games
              FROM silver.team_game GROUP BY ALL)
        GROUP BY season
    """


def names_sql() -> SqlText:
    """Each player's name by MLB id."""
    return """
        SELECT CAST(key_mlbam AS BIGINT) AS player_id,
               min(concat_ws(' ', name_first, name_last)) AS player_name
        FROM bronze.chadwick_register
        WHERE TRY_CAST(key_mlbam AS BIGINT) IS NOT NULL
        GROUP BY 1
    """


def leaderboard_sql() -> dict[str, SqlText]:
    """The Savant boards' values and the season totals, each keyed by ``(season, player_id)``."""
    outfield = "(outs_7 + outs_8 + outs_9)"
    return {
        "batting": "SELECT season, player_id, runs_all AS batting_runs "
        "FROM bronze.savant_batting_run_value",
        "baserunning": "SELECT season, player_id, runner_runs_tot AS baserunning_runs "
        "FROM bronze.savant_baserunning_run_value",
        "fielding": f"""SELECT season, player_id, total_runs AS fielding_runs, arm_runs,
            outs_total,
            CASE WHEN {outfield} * 2 > outs_total THEN 'outfield'
                 WHEN outs_2 * 2 > outs_total THEN 'catcher' ELSE 'infield' END AS position_group
            FROM bronze.savant_fielding_run_value""",
        "range": "SELECT season, player_id, outs_above_average AS range_oaa "
        "FROM bronze.savant_outs_above_average",
        "arm": "SELECT season, player_id, arm_overall AS arm_strength "
        "FROM bronze.savant_arm_strength",
        "sprint": "SELECT season, player_id, sprint_speed FROM bronze.savant_sprint_speed",
        "totals": "SELECT season, player_id, runs_scored, rbi, stolen_bases, caught_stealing "
        "FROM gold.batter_season_stats",
    }


# ---------------------------------------------------------------------------
# Values and percentiles
# ---------------------------------------------------------------------------
def _ratio(top: pd.Series[float], bottom: pd.Series[float]) -> pd.Series[float]:
    ratio: pd.Series[float] = top.astype(float) / bottom.astype(float).where(bottom > 0)
    return ratio


def batting_values(totals: pd.DataFrame) -> pd.DataFrame:
    """The batting statistics from :func:`batting_totals_sql`'s counts (rates in %).

    A statistic with an empty denominator is empty; one with balls in play but none of its events
    is zero.
    """
    out = totals[["season", "player_id", "pa"]].copy()
    zero_when_none = (
        "xba_sum",
        "xob_sum",
        "xslg_sum",
        "sweet_spots",
        "woba_sum",
        "total_bases",
        "angle_sum",
    )
    filled = totals.fillna(dict.fromkeys(zero_when_none, 0.0))
    reached = filled["bb"] + filled["hbp"]
    filled = filled.assign(
        on_base=filled["hits"] + reached,
        expected_on_base=filled["xob_sum"] + reached - filled["ibb"],
        on_base_chances=filled["ab"] + reached + filled["sac_flies"],
        expected_chances=filled["ab"] + reached - filled["ibb"],
        extra_bases=filled["total_bases"] - filled["hits"],
        hits_in_play=filled["hits"] - filled["home_runs"],
        babip_chances=filled["ab"] - filled["k"] - filled["home_runs"] + filled["sac_flies"],
        zone_contacts=filled["zone_swings"] - filled["zone_whiffs"],
    )
    plain = {
        "xwoba": ("xwoba_sum", "woba_n"),
        "xba": ("xba_sum", "expected_ab"),
        "xslg": ("xslg_sum", "expected_ab"),
        "exit_velocity": ("exit_sum", "measured"),
        "bat_speed": ("bat_speed_sum", "competitive_swings"),
        "avg": ("hits", "ab"),
        "obp": ("on_base", "on_base_chances"),
        "slg": ("total_bases", "ab"),
        "iso": ("extra_bases", "ab"),
        "woba": ("woba_sum", "woba_n"),
        "babip": ("hits_in_play", "babip_chances"),
        "xobp": ("expected_on_base", "expected_chances"),
        "launch_angle": ("angle_sum", "angled"),
        "swing_length": ("length_sum", "lengths"),
    }
    percent = {
        "barrel_pct": ("barrels", "coded"),
        "hard_hit_pct": ("hard_hits", "balls_in_play"),
        "sweet_spot_pct": ("sweet_spots", "balls_in_play"),
        "squared_up_pct": ("squared_up", "competitive_swings"),
        "chase_pct": ("chases", "outside"),
        "whiff_pct": ("whiffs", "swings"),
        "k_pct": ("k", "pa"),
        "bb_pct": ("bb", "pa"),
        "ground_ball_pct": ("ground_balls", "typed"),
        "line_drive_pct": ("line_drives", "typed"),
        "fly_ball_pct": ("fly_balls", "typed"),
        "popup_pct": ("popups", "typed"),
        "pull_pct": ("pulled", "sprayed"),
        "oppo_pct": ("opposite", "sprayed"),
        "swing_pct": ("swings", "thrown_pitches"),
        "zone_swing_pct": ("zone_swings", "inside"),
        "zone_contact_pct": ("zone_contacts", "zone_swings"),
    }
    for name, (top, bottom) in plain.items():
        out[name] = _ratio(filled[top], filled[bottom])
    for name, (top, bottom) in percent.items():
        out[name] = 100.0 * _ratio(filled[top], filled[bottom])
    out["ops"] = out["obp"] + out["slg"]
    out["xiso"] = out["xslg"] - out["xba"]
    out["max_exit_velocity"] = filled["max_exit"].astype(float)
    out["home_runs"] = filled["home_runs"].astype(float)
    out["barrels"] = filled["barrels"].astype(float).where(filled["coded"] > 0)
    return out


def percentile_against(
    values: pd.Series[float], pool: pd.Series[float], higher_is_better: bool, ties: Ties = "half"
) -> pd.Series[float]:
    """Each value's percentile (1-100) against ``pool``: the share it beats, ties counting half.

    With ``ties="worst"`` a value beats only those strictly worse than it.

    Empty values and an empty pool give no percentile.
    """
    ordered = np.sort(pool.dropna().to_numpy(dtype=float))
    out = pd.Series(np.nan, index=values.index, dtype=float)
    known = values.notna()
    if not len(ordered) or not known.any():
        return out
    asked = values[known].to_numpy(dtype=float)
    below = np.searchsorted(ordered, asked, side="left")
    through = np.searchsorted(ordered, asked, side="right")
    if ties == "worst":  # the share below, as it stands once a lower-is-better share is turned
        below = through = below if higher_is_better else through
    share = (below + through) / (2.0 * len(ordered))
    if not higher_is_better:
        share = 1.0 - share
    out[known] = np.clip(np.floor(100.0 * share + 0.5), 1, 100)
    return out


def _meets_rule(
    frame: pd.DataFrame, stat: Statistic, settings: CardSettings, pa_per_game: float
) -> pd.Series[bool]:
    """Who meets this table's own qualifying rule for ``stat``."""
    if stat.rule in ("pa", "total"):
        return frame["pa"] >= pa_per_game * frame["team_games"]
    if stat.rule == "fielding":
        return frame["outs_total"].astype(float).fillna(0.0) >= settings.fielding_outs
    if stat.rule == "innings":  # one inning, three outs, per team game
        return frame["pitching_outs"].astype(float).fillna(0.0) >= 3 * frame["team_games"]
    return pd.Series(stat.rule == "listed", index=frame.index)


def _computed(season: pd.DataFrame, stat: Statistic, pool: pd.Series[bool]) -> pd.Series[float]:
    """Percentiles ranked here; arm value is ranked within the player's position group."""
    values = season[stat.key].astype(float)
    if stat.key != "arm_runs":
        return percentile_against(values, values[pool], stat.direction != "lower", stat.ties)
    out = pd.Series(np.nan, index=season.index, dtype=float)
    for _, group in season.groupby("position_group"):
        rows = group.index
        out.loc[rows] = percentile_against(
            values.loc[rows], values.loc[rows][pool.loc[rows]], stat.direction != "lower"
        )
    return out


def statistic_rows(
    season: pd.DataFrame,
    stat: Statistic,
    settings: CardSettings = SETTINGS,
    statistics: tuple[Statistic, ...] | None = None,
    pa_per_game: float = PA_PER_TEAM_GAME,
) -> pd.DataFrame:
    """One season's card rows for ``stat``: value, percentile, qualified and its source.

    ``statistics`` is the card ``stat`` belongs to (default: the hitters'), which numbers its
    rows; ``pa_per_game`` is the plate appearances per team game its ``pa`` rule asks for.
    """
    values = season[stat.key].astype(float)
    ranks = pd.Series(np.nan, index=season.index, dtype=float)
    if stat.savant_rank is not None:
        ranks = season[f"rank_{stat.savant_rank}"].astype(float).where(values.notna())
    meets = _meets_rule(season, stat, settings, pa_per_game) & values.notna()
    ranked_by_savant = bool(ranks.notna().any())
    pool = ranks.notna() if ranked_by_savant else meets
    if stat.pool == "everyone":
        pool = values.notna()
    computed = _computed(season, stat, pool)
    percentile = ranks.where(ranks.notna(), computed)
    qualified = ranks.notna() if ranked_by_savant else meets
    if stat.rule == "total":  # a season total counts whoever holds it; the pool is still regulars
        qualified = values.notna()
    source = pd.Series(
        np.where(ranks.notna(), "savant", "computed"), index=season.index, dtype=object
    )
    return pd.DataFrame(
        {
            "season": season["season"],
            "player_id": season["player_id"],
            "player_name": season["player_name"],
            "pa": season["pa"],
            "stat_order": (statistics or STATISTICS).index(stat) + 1,
            "section": stat.section,
            "stat": stat.label,
            "shown_by_default": stat.shown_by_default,
            "direction": stat.direction,
            "value": values,
            "display": [format_value(value, stat.decimals) for value in values],
            "percentile": percentile,
            "qualified": qualified & percentile.notna(),
            "percentile_source": source.where(percentile.notna(), None),
        }
    )


def format_value(value: float, decimals: int) -> str | None:
    """``value`` as the card prints it: ``.396`` for a rate of three places, no ``-0``."""
    if value != value:
        return None
    text = f"{value:.{decimals}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    if decimals == 3:
        text = text.replace("0.", ".", 1) if text.startswith(("0.", "-0.")) else text
    return text


def build_frame(
    totals: pd.DataFrame,
    team_games: pd.DataFrame,
    names: pd.DataFrame,
    ranks: pd.DataFrame,
    boards: dict[str, pd.DataFrame],
    settings: CardSettings = SETTINGS,
) -> pd.DataFrame:
    """The table: :data:`STATISTICS` rows for every (season, hitter) of ``totals``."""
    frame = batting_values(totals)
    for board in boards.values():
        frame = frame.merge(board, on=["season", "player_id"], how="left", validate="one_to_one")
    renamed = ranks.rename(
        columns={c: f"rank_{c}" for c in ranks.columns if c not in ("season", "player_id")}
    )
    frame = frame.merge(renamed, on=["season", "player_id"], how="left", validate="one_to_one")
    frame = frame.merge(team_games, on="season", how="left", validate="many_to_one")
    frame = frame.merge(names, on="player_id", how="left", validate="many_to_one")
    frame["player_name"] = frame["player_name"].fillna("Player " + frame["player_id"].astype(str))
    parts = [
        statistic_rows(season, stat, settings)
        for _, season in frame.groupby("season")
        for stat in STATISTICS
    ]
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["season", "player_id", "stat_order"], ignore_index=True)


def savant_gaps(rows: pd.DataFrame, statistics: tuple[Statistic, ...]) -> pd.DataFrame:
    """For each Savant-ranked row, the gap between Savant's rank and the project's.

    ``rows`` are card rows (``season``, ``stat``, ``value``, ``percentile``,
    ``percentile_source``). The project's rank of those players is computed by the statistic's own
    rule (:attr:`Statistic.pool`, :attr:`Statistic.ties`), as it is for everyone Savant does not
    rank. Returns ``stat`` and ``gap`` in percentile points.
    """
    by_label = {stat.label: stat for stat in statistics}
    parts = [pd.DataFrame({"stat": [], "gap": []})]
    for (_, label), group in rows.groupby(["season", "stat"]):
        ranked = group["percentile_source"] == "savant"
        if not ranked.any():
            continue
        stat = by_label[str(label)]
        values = group["value"].astype(float)
        pool = values if stat.pool == "everyone" else values[ranked]
        mine = percentile_against(values[ranked], pool, stat.direction != "lower", stat.ties)
        gap = (group.loc[ranked, "percentile"].astype(float) - mine).abs()
        parts.append(pd.DataFrame({"stat": label, "gap": gap}))
    return pd.concat(parts[1:] or parts, ignore_index=True)


def ranked_season_rows(connection: duckdb.DuckDBPyConnection, table: str) -> pd.DataFrame:
    """The card rows of every season in which Savant ranks anyone."""
    return connection.execute(
        f"""SELECT season, stat, value, percentile, percentile_source FROM {table}
            WHERE season IN (SELECT season FROM {table} WHERE percentile_source = 'savant')"""
    ).df()


# ---------------------------------------------------------------------------
# Splits by pitcher hand
# ---------------------------------------------------------------------------
def split_mismatches(totals: pd.DataFrame, split_totals: pd.DataFrame) -> int:
    """Hitter-seasons whose two hands do not add up to the whole season in some count or sum.

    The hardest batted ball is compared as a maximum; sums of decimals may differ by rounding in
    the last digits.
    """
    keys = ["season", "player_id"]
    columns = [c for c in totals.columns if c not in keys]
    how = {c: "max" if c == "max_exit" else "sum" for c in columns}
    added = split_totals.groupby(keys)[columns].agg(how)
    whole = totals.set_index(keys)[columns]
    added = added.reindex(whole.index)
    gap = (whole.astype(float).fillna(0.0) - added.astype(float).fillna(0.0)).abs()
    return int((gap > 1e-6).any(axis=1).sum())


def build_split_frame(
    totals: pd.DataFrame,
    split_totals: pd.DataFrame,
    team_games: pd.DataFrame,
    names: pd.DataFrame,
    settings: CardSettings = SETTINGS,
) -> pd.DataFrame:
    """The split table: :data:`SPLIT_STATISTICS` rows per (season, hitter, pitcher hand).

    ``totals`` (the whole season) decides which hitters have a card; a hand needs only a pitch
    seen. The qualifying bar of a hand is the full-season bar times the league's share of that
    season's plate appearances against it.
    """
    carded = totals[["season", "player_id"]]
    rows = split_totals.merge(carded, on=["season", "player_id"])
    by_hand = rows.groupby(["season", "pitcher_hand"])["pa"].sum()
    games = team_games.set_index("season")["team_games"]
    ranks = {f"rank_{s.savant_rank}": np.nan for s in SPLIT_STATISTICS if s.savant_rank}
    parts: list[pd.DataFrame] = []
    for (season, hand), group in rows.groupby(["season", "pitcher_hand"]):
        share = float(by_hand[(season, hand)]) / float(by_hand[season].sum())
        frame = batting_values(group.reset_index(drop=True))
        frame = frame.merge(names, on="player_id", how="left", validate="many_to_one")
        frame["player_name"] = frame["player_name"].fillna(
            "Player " + frame["player_id"].astype(str)
        )
        # the PA rule reads team_games: scaled by the share, it is the hand's own bar
        frame = frame.assign(team_games=float(games[season]) * share, **ranks)
        bar = PA_PER_TEAM_GAME * float(games[season]) * share
        parts.extend(
            statistic_rows(frame, stat, settings).assign(pitcher_hand=hand, qualifying_pa=bar)
            for stat in SPLIT_STATISTICS
        )
    out = pd.concat(parts, ignore_index=True)
    order = ["season", "player_id", "pitcher_hand", "stat_order"]
    return out.sort_values(order, ignore_index=True)


# ---------------------------------------------------------------------------
# Build and gates
# ---------------------------------------------------------------------------
class CardInputs(NamedTuple):
    """The frames read from the warehouse."""

    totals: pd.DataFrame
    split_totals: pd.DataFrame
    team_games: pd.DataFrame
    names: pd.DataFrame
    ranks: pd.DataFrame
    boards: dict[str, pd.DataFrame]


def load_inputs(
    connection: duckdb.DuckDBPyConnection,
) -> CardInputs:
    """Every frame the two tables are built from, read on one DuckDB thread."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        columns = sorted({s.savant_rank for s in STATISTICS if s.savant_rank is not None})
        ranks = connection.execute(
            f"SELECT season, player_id, {', '.join(columns)} FROM bronze.savant_batter_percentiles"
        ).df()
        boards = {name: connection.execute(sql).df() for name, sql in leaderboard_sql().items()}
        return CardInputs(
            totals=connection.execute(batting_totals_sql()).df(),
            split_totals=connection.execute(batting_totals_sql(by_hand=True)).df(),
            team_games=connection.execute(team_games_sql()).df(),
            names=connection.execute(names_sql()).df(),
            ranks=ranks,
            boards=boards,
        )
    finally:
        connection.execute(f"SET threads = {threads}")


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_batter_card_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT CAST(season AS INTEGER) AS season, CAST(player_id AS BIGINT) AS player_id, "
            "player_name, CAST(pa AS INTEGER) AS pa, CAST(stat_order AS INTEGER) AS stat_order, "
            "section, stat, shown_by_default, direction, CAST(value AS DOUBLE) AS value, display, "
            "CAST(percentile AS INTEGER) AS percentile, qualified, percentile_source "
            "FROM _batter_card_frame ORDER BY season, player_id, stat_order",
        )
    finally:
        connection.unregister("_batter_card_frame")


def materialize_splits(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`SPLIT_TABLE` and record its build."""
    build = TableBuild(
        table=SPLIT_TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=SPLIT_DEPENDS_ON,
        builder=BUILDER_COMMAND,
    )
    connection.register("_batter_split_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT CAST(season AS INTEGER) AS season, CAST(player_id AS BIGINT) AS player_id, "
            "player_name, pitcher_hand, CAST(pa AS INTEGER) AS pa, "
            "CAST(qualifying_pa AS DOUBLE) AS qualifying_pa, "
            "CAST(stat_order AS INTEGER) AS stat_order, section, stat, shown_by_default, "
            "direction, CAST(value AS DOUBLE) AS value, display, "
            "CAST(percentile AS INTEGER) AS percentile, qualified, percentile_source "
            "FROM _batter_split_frame "
            "ORDER BY season, player_id, pitcher_hand, stat_order",
        )
    finally:
        connection.unregister("_batter_split_frame")


class SplitReport(BaseModel):
    """Grain, consistency and sanity checks on :data:`SPLIT_TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    duplicate_grain: int
    uneven_cards: int
    percentile_outside: int
    not_computed: int
    split_sum_mismatches: int
    """Hitter-seasons whose two hands do not add up to the season (:func:`split_mismatches`)."""
    left_share: float
    """Share of all plate appearances against left-handers."""


def split_report(connection: duckdb.DuckDBPyConnection) -> SplitReport:
    """The gates' inputs: the built table, and the totals it is built from, read again."""
    row = connection.execute(
        f"""
        SELECT count(*),
               count(*) - count(DISTINCT (season, player_id, pitcher_hand, stat_order)),
               (SELECT count(*) FROM (SELECT 1 FROM {SPLIT_TABLE}
                    GROUP BY season, player_id, pitcher_hand
                    HAVING count(*) <> {len(SPLIT_STATISTICS)})),
               count(*) FILTER (WHERE percentile NOT BETWEEN 1 AND 100),
               count(*) FILTER (WHERE percentile_source <> 'computed'),
               sum(pa) FILTER (WHERE pitcher_hand = 'L' AND stat_order = 4) * 1.0
                   / sum(pa) FILTER (WHERE stat_order = 4)
        FROM {SPLIT_TABLE}
        """
    ).fetchone()
    assert row is not None
    totals, split_totals = (
        connection.execute(batting_totals_sql(by_hand=by_hand)).df() for by_hand in (False, True)
    )
    carded = split_totals.merge(totals[["season", "player_id"]], on=["season", "player_id"])
    return SplitReport(
        rows=int(row[0]), duplicate_grain=int(row[1]), uneven_cards=int(row[2]),
        percentile_outside=int(row[3]), not_computed=int(row[4]),
        split_sum_mismatches=split_mismatches(totals, carded), left_share=float(row[5]),
    )  # fmt: skip


def enforce_splits(
    connection: duckdb.DuckDBPyConnection, report: SplitReport, persist: bool = True
) -> None:
    """Fail unless every gate of the split table passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows", report.rows, 300_000, 900_000),
        range_rule("duplicate_grain", report.duplicate_grain, 0, 0),
        range_rule("uneven_cards", report.uneven_cards, 0, 0),
        range_rule("percentile_outside", report.percentile_outside, 0, 0),
        range_rule("not_computed", report.not_computed, 0, 0),
        range_rule("split_sum_mismatches", report.split_sum_mismatches, 0, 0),
        range_rule("left_share", report.left_share, 0.2, 0.35),
    ]
    enforce_quality_rules(connection, SPLIT_TABLE, rules, persist=persist)


class CardReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    duplicate_grain: int
    uneven_cards: int
    percentile_outside: int
    ranked_without_value: int
    mean_qualified_xwoba: float
    savant_gap: float
    """Mean absolute gap between Savant's batting ranks and the ranks computed here for the same
    players, in percentile points."""


def quality_report(connection: duckdb.DuckDBPyConnection) -> CardReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(*) - count(DISTINCT (season, player_id, stat_order)),
               (SELECT count(*) FROM (SELECT season, player_id FROM {TABLE}
                    GROUP BY ALL HAVING count(*) <> {len(STATISTICS)})),
               count(*) FILTER (WHERE percentile NOT BETWEEN 1 AND 100),
               count(*) FILTER (WHERE value IS NULL AND percentile IS NOT NULL),
               avg(value) FILTER (WHERE stat = 'xwOBA' AND qualified)
        FROM {TABLE}
        """
    ).fetchone()
    gaps = savant_gaps(ranked_season_rows(connection, TABLE), STATISTICS)
    batting = {stat.label for stat in STATISTICS if stat.section == "Batting"}
    assert row is not None
    return CardReport(
        rows=int(row[0]), duplicate_grain=int(row[1]), uneven_cards=int(row[2]),
        percentile_outside=int(row[3]), ranked_without_value=int(row[4]),
        mean_qualified_xwoba=float(row[5]),
        savant_gap=float(gaps.loc[gaps["stat"].isin(batting), "gap"].mean()),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: CardReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows", report.rows, 200_000, 600_000),
        range_rule("duplicate_grain", report.duplicate_grain, 0, 0),
        range_rule("uneven_cards", report.uneven_cards, 0, 0),
        range_rule("percentile_outside", report.percentile_outside, 0, 0),
        range_rule("ranked_without_value", report.ranked_without_value, 0, 0),
        range_rule("mean_qualified_xwoba", report.mean_qualified_xwoba, 0.29, 0.36),
        range_rule("savant_gap", report.savant_gap, 0.0, 1.5),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build both tables in the warehouse and enforce their gates."""
    with connect() as connection:
        logger.info("Batter card")
        inputs = load_inputs(connection)
        materialize(
            connection,
            build_frame(
                inputs.totals, inputs.team_games, inputs.names, inputs.ranks, inputs.boards
            ),
        )
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)
        materialize_splits(
            connection,
            build_split_frame(inputs.totals, inputs.split_totals, inputs.team_games, inputs.names),
        )
        splits = split_report(connection)
        logger.info("  dq splits: %s", splits.model_dump())
        enforce_splits(connection, splits)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Batter percentile card and its hand splits")
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    arguments = parser.parse_args(argv)
    if not arguments.report:
        build()
        return 0
    with connect(read_only=True) as connection:
        report = quality_report(connection)
        print(report.model_dump())
        enforce(connection, report, persist=False)
        splits = split_report(connection)
        print(splits.model_dump())
        enforce_splits(connection, splits, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
