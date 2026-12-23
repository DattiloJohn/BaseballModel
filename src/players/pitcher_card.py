"""``gold.pitcher_card`` and ``gold.pitcher_card_splits``: a pitcher's season percentile card.

The pitchers' counterpart of :mod:`src.players.batter_card`, in the layout of Baseball Savant's
card: one row per (season, pitcher, statistic) for every pitcher who faced a regular-season
batter, in the sections Value (pitching run value, and by fastball, breaking and offspeed
pitches) and Pitching. The splits table holds the Pitching rows again against right-handed and
left-handed batters. The Baseball Analysis page draws both: the sixteen rows of Savant's card
(``shown_by_default``), and further pitching statistics the viewer can add (:data:`EXTRAS`), in
``neutral`` ones ranked higher for a higher value.

**Not a model input.** A row describes the whole season it is filed under.

**Values.** ``pa`` is batters faced. The rates come from ``silver.pitches`` with the hitter
card's formulas (:func:`~src.players.batter_card.batting_values`), grouped by pitcher; fastball
velocity, spin and extension are over four-seamers and sinkers and curve spin over curveballs and
knuckle curves, the sets whose ranks sit closest to Savant's; ground balls, line drives, fly balls
and pop-ups are shares of the balls in play with a batted-ball type. **xERA is this project's
estimate**, the fixed anchors of the feature pipeline (4.30 + 30 x (xwOBA allowed - 0.320));
Savant's own formula differs. The run
values are 2026 only. The whole is Savant's run-value board. Each of the three pitch families is
the sum of its pitches' unrounded run values (``delta_pitcher_run_exp``), rounded once for display:
Savant's arsenal board prints each pitch type in whole runs, and adding those can be a run off the
family value Savant shows. The arsenal board decides which pitchers get family values; one with
none of a family's pitches reads ``none thrown``.

Wins, losses, saves, innings, strikeouts, ERA and WHIP are the season totals of
``gold.pitcher_season_stats`` (:mod:`src.players.season_stats`); an ERA or WHIP qualifies from one
inning per team game.

**Percentiles** run from 1 to 100, higher always better for the pitcher. Savant's rank where its
percentile board gives one (its xERA rank equals its xwOBA rank); otherwise computed here against
the pitchers Savant ranked, or, where it ranks none, against those who face
:data:`BF_PER_TEAM_GAME` batters per team game. In the splits every percentile is computed,
against pitchers whose batters of that side reach the same bar times the league's share of
batters of that side. The two sides add up to the season, which a gate checks on every count.

CLI
---
    python -m src.players.pitcher_card           # build and enforce the gates
    python -m src.players.pitcher_card --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.functions import BARREL_CODE, HARD_HIT_MPH
from src.core.sql_helpers import SqlText, sql_in_list
from src.players.batter_card import (
    BATTED_BALL,
    SETTINGS,
    SWINGS,
    WHIFFS,
    Statistic,
    batting_values,
    names_sql,
    ranked_season_rows,
    savant_gaps,
    split_mismatches,
    statistic_rows,
    team_games_sql,
)
from src.statcast.statcast_sql import PULL_SIDE_DEGREES, SPRAY_ANGLE
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.pitcher_card"
SPLIT_TABLE: Final[str] = "gold.pitcher_card_splits"
BUILDER_COMMAND: Final[str] = "python -m src.players.pitcher_card"
SOURCES: Final[tuple[str, ...]] = (
    "src/players/pitcher_card.py",
    "src/players/batter_card.py",
    "src/statcast/statcast_sql.py",
    "src/core/functions.py",
    "src/core/sql_helpers.py",
)
SPLIT_DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.pitches",
    "silver.team_game",
    "bronze.chadwick_register",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    *SPLIT_DEPENDS_ON,
    "bronze.savant_pitcher_percentiles",
    "bronze.savant_pitching_run_value",
    "bronze.savant_pitch_arsenal_run_value",
    "gold.pitcher_season_stats",
)
BF_PER_TEAM_GAME: Final[float] = 1.25
"""Savant's pitching qualifier: batters faced per team game."""
SIDES: Final[tuple[str, ...]] = ("L", "R")
FASTBALL_VELOCITY_TYPES: Final[tuple[str, ...]] = ("FF", "SI")
CURVE_TYPES: Final[tuple[str, ...]] = ("CU", "KC")
NOT_A_STRIKE: Final[tuple[str, ...]] = ("ball", "blocked_ball", "hit_by_pitch", "pitchout")
"""Pitch results that do not count as a strike thrown."""
FAMILY_PITCH_TYPES: Final[dict[str, tuple[str, ...]]] = {
    "fastball": ("FF", "FA", "SI", "FC"),
    "breaking": ("SL", "ST", "CU", "KC", "CS", "SV"),
    "offspeed": ("CH", "FS", "FO"),
}
"""The run-value families: the sequencing package's map (``src.sequencing.pitch_types``; a test
holds them equal). Other pitches (knuckleballs, screwballs) count in none."""
XERA_LEAGUE_ERA: Final[float] = 4.30
XERA_LEAGUE_WOBA: Final[float] = 0.320
XERA_RUNS_PER_WOBA_POINT: Final[float] = 30.0
"""The feature pipeline's xERA anchors (``src.features.data_pipeline``; a test holds them
equal)."""


def _stat(key: str, label: str, **extra: object) -> Statistic:
    section = "Value" if key.endswith("_runs") else "Pitching"
    return Statistic.model_validate(
        {"key": key, "section": section, "label": label, "rule": "pa", **extra}
    )


DEFAULT_STATISTICS: Final[tuple[Statistic, ...]] = (
    _stat("pitching_runs", "Pitching Run Value", decimals=0),
    _stat("fastball_runs", "Fastball Run Value", decimals=0),
    _stat("breaking_runs", "Breaking Run Value", decimals=0),
    _stat("offspeed_runs", "Offspeed Run Value", decimals=0),
    _stat("xera", "xERA", decimals=2, direction="lower", savant_rank="xera"),
    _stat("xba", "xBA", decimals=3, direction="lower", savant_rank="xba"),
    _stat("fb_velocity", "Fastball Velo", savant_rank="fb_velocity"),
    _stat("exit_velocity", "Avg Exit Velo", direction="lower", savant_rank="exit_velocity"),
    _stat("chase_pct", "Chase %", savant_rank="chase_percent"),
    _stat("whiff_pct", "Whiff %", savant_rank="whiff_percent"),
    _stat("k_pct", "K %", savant_rank="k_percent"),
    _stat("bb_pct", "BB %", direction="lower", savant_rank="bb_percent"),
    _stat("barrel_pct", "Barrel %", direction="lower", savant_rank="brl_percent"),
    _stat("hard_hit_pct", "Hard-Hit %", direction="lower", savant_rank="hard_hit_percent"),
    _stat("gb_pct", "GB %"),
    _stat("extension", "Extension"),
)  # fmt: skip
"""The rows of Savant's card, in the order it shows them."""


def _extra(key: str, label: str, **extra: object) -> Statistic:
    return _stat(key, label, shown_by_default=False, **extra)


EXTRAS: Final[tuple[Statistic, ...]] = (
    _extra("xwoba", "xwOBA", decimals=3, direction="lower", savant_rank="xwoba"),
    _extra("xslg", "xSLG", decimals=3, direction="lower", savant_rank="xslg"),
    _extra("xiso", "xISO", decimals=3, direction="lower", savant_rank="xiso"),
    _extra("xobp", "xOBP", decimals=3, direction="lower", savant_rank="xobp"),
    _extra("avg", "AVG", decimals=3, direction="lower"),
    _extra("obp", "OBP", decimals=3, direction="lower"),
    _extra("slg", "SLG", decimals=3, direction="lower"),
    _extra("woba", "wOBA", decimals=3, direction="lower"),
    _extra("babip", "BABIP", decimals=3, direction="lower"),
    _extra("home_run_pct", "Home Run %", direction="lower"),
    _extra("barrels", "Barrels", decimals=0, direction="lower", savant_rank="brl", ties="worst"),
    _extra("max_exit_velocity", "Max Exit Velo", direction="lower", savant_rank="max_ev",
           pool="everyone"),
    _extra("k_bb_pct", "K-BB %"),
    _extra("csw_pct", "CSW %"),
    _extra("swinging_strike_pct", "Swinging Strike %"),
    _extra("first_strike_pct", "First-Pitch Strike %"),
    _extra("zone_contact_pct", "Zone Contact %", direction="lower"),
    _extra("zone_pct", "Zone %", direction="neutral"),
    _extra("swing_pct", "Swing %", direction="neutral"),
    _extra("fb_spin", "Fastball Spin", decimals=0, direction="neutral", savant_rank="fb_spin"),
    _extra("curve_spin", "Curve Spin", decimals=0, direction="neutral", savant_rank="curve_spin"),
    _extra("arm_angle", "Arm Angle", direction="neutral"),
    _extra("launch_angle", "Avg Launch Angle", direction="neutral"),
    _extra("line_drive_pct", "Line Drive %", direction="neutral"),
    _extra("fly_ball_pct", "Fly Ball %", direction="neutral"),
    _extra("popup_pct", "Popup %", direction="neutral"),
    _extra("pull_pct", "Pull %", direction="neutral"),
    _extra("oppo_pct", "Opposite Field %", direction="neutral"),
    _extra("wins", "Wins", decimals=0, rule="total", in_splits=False),
    _extra("losses", "Losses", decimals=0, direction="neutral", rule="total", in_splits=False),
    _extra("saves", "Saves", decimals=0, rule="total", in_splits=False),
    _extra("innings_pitched", "Innings Pitched", rule="total", in_splits=False),
    _extra("strikeout_total", "Strikeouts", decimals=0, rule="total", in_splits=False),
    _extra("era", "ERA", decimals=2, direction="lower", rule="innings", in_splits=False),
    _extra("whip", "WHIP", decimals=2, direction="lower", rule="innings", in_splits=False),
)  # fmt: skip
"""Statistics the viewer can add to the card."""
STATISTICS: Final[tuple[Statistic, ...]] = (*DEFAULT_STATISTICS, *EXTRAS)
"""Every row a card holds; ``stat_order`` counts through them, the default rows first."""
SPLIT_STATISTICS: Final[tuple[Statistic, ...]] = tuple(
    stat for stat in STATISTICS if stat.section == "Pitching" and stat.in_splits
)


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def pitching_totals_sql(by_side: bool = False) -> SqlText:
    """One row per (season, pitcher): the counts and sums behind the pitching statistics.

    With ``by_side``, one row per (season, pitcher, ``batter_side``), including a side he threw
    to without finishing a plate appearance. Plate appearances, expected statistics, exit
    velocity (bunts left out), barrels and swings are defined as on the hitter card.
    """
    swings = sql_in_list(sorted(SWINGS))
    whiffs = sql_in_list(sorted(WHIFFS))
    fastballs = sql_in_list(FASTBALL_VELOCITY_TYPES)
    curves = sql_in_list(CURVE_TYPES)
    no_strike = sql_in_list(NOT_A_STRIKE)
    hits = "('single', 'double', 'triple', 'home_run')"
    plate = "events IS NOT NULL AND events NOT IN ('truncated_pa', 'game_advisory')"
    no_ab = (
        "('walk', 'intent_walk', 'hit_by_pitch', 'sac_fly', 'sac_fly_double_play', 'sac_bunt', "
        "'sac_bunt_double_play', 'catcher_interf')"
    )
    at_bat = f"{plate} AND events NOT IN {no_ab}"
    in_play = BATTED_BALL
    # a ball in play carries both estimates or neither
    untracked = f"({in_play} AND xba IS NULL)"
    woba = "woba_denom = 1 AND events <> 'catcher_interf'"
    thrown = "description NOT IN ('automatic_ball', 'automatic_strike')"
    side = ", batter_side" if by_side else ""
    having = "" if by_side else f"HAVING count(*) FILTER (WHERE {plate}) > 0"
    return f"""
        WITH pitches AS (
            SELECT CAST(year(game_date) AS INTEGER) AS season, pitcher, stand AS batter_side,
                   events, description, zone, launch_speed, launch_speed_angle, bb_type,
                   pitch_type, release_speed, release_extension, woba_value, woba_denom,
                   estimated_woba_using_speedangle AS xwoba,
                   estimated_ba_using_speedangle AS xba,
                   estimated_slg_using_speedangle AS xslg, launch_angle, pitch_number,
                   release_spin_rate AS spin, arm_angle,
                   CASE WHEN stand = 'R' THEN -1 ELSE 1 END * {SPRAY_ANGLE} AS pull_angle,
                   description IN {swings} AS swung,
                   regexp_matches(coalesce(des, ''), '(?i)bunt') AS bunted
            FROM silver.pitches
        )
        SELECT season, pitcher AS player_id{side},
               count(*) FILTER (WHERE {plate}) AS pa,
               count(*) FILTER (WHERE {at_bat}) AS ab,
               count(*) FILTER (WHERE {at_bat} AND NOT {untracked}) AS expected_ab,
               count(*) FILTER (WHERE events IN ('strikeout', 'strikeout_double_play')) AS k,
               count(*) FILTER (WHERE events IN ('walk', 'intent_walk')) AS bb,
               count(*) FILTER (WHERE {woba}) AS woba_n,
               fsum(coalesce(xwoba, woba_value)) FILTER (WHERE {woba}) AS xwoba_sum,
               fsum(xba) FILTER (WHERE {in_play} AND {at_bat}) AS xba_sum,
               count(*) FILTER (WHERE {in_play}) AS balls_in_play,
               count(launch_speed) FILTER (WHERE {in_play} AND NOT bunted) AS measured,
               fsum(launch_speed) FILTER (WHERE {in_play} AND NOT bunted) AS exit_sum,
               count(launch_speed_angle) FILTER (WHERE {in_play}) AS coded,
               count(*) FILTER (WHERE {in_play} AND launch_speed_angle = {BARREL_CODE}) AS barrels,
               count(*) FILTER (WHERE {in_play} AND launch_speed >= {HARD_HIT_MPH}) AS hard_hits,
               count(bb_type) FILTER (WHERE {in_play}) AS typed,
               count(*) FILTER (WHERE {in_play} AND bb_type = 'ground_ball') AS ground_balls,
               count(*) FILTER (WHERE zone >= 11 AND {thrown}) AS outside,
               count(*) FILTER (WHERE zone >= 11 AND swung) AS chases,
               count(*) FILTER (WHERE swung) AS swings,
               count(*) FILTER (WHERE description IN {whiffs}) AS whiffs,
               count(release_speed) FILTER (WHERE pitch_type IN {fastballs}) AS fastballs,
               fsum(release_speed) FILTER (WHERE pitch_type IN {fastballs}) AS velocity_sum,
               count(release_extension) FILTER (WHERE pitch_type IN {fastballs}) AS extensions,
               fsum(release_extension) FILTER (WHERE pitch_type IN {fastballs}) AS extension_sum,
               fsum(xslg) FILTER (WHERE {in_play} AND {at_bat}) AS xslg_sum,
               fsum(coalesce(xba, CAST(events IN {hits} AS DOUBLE)))
                   FILTER (WHERE {in_play} AND {at_bat}) AS xob_sum,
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
               count(*) FILTER (WHERE {in_play} AND bb_type = 'line_drive') AS line_drives,
               count(*) FILTER (WHERE {in_play} AND bb_type = 'fly_ball') AS fly_balls,
               count(*) FILTER (WHERE {in_play} AND bb_type = 'popup') AS popups,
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
               count(*) FILTER (WHERE description = 'called_strike') AS called_strikes,
               count(*) FILTER (WHERE pitch_number = 1 AND {thrown}) AS first_pitches,
               count(*) FILTER (WHERE pitch_number = 1 AND {thrown}
                                AND description NOT IN {no_strike}) AS first_strikes,
               count(spin) FILTER (WHERE pitch_type IN {fastballs}) AS fb_spins,
               fsum(spin) FILTER (WHERE pitch_type IN {fastballs}) AS fb_spin_sum,
               count(spin) FILTER (WHERE pitch_type IN {curves}) AS curve_spins,
               fsum(spin) FILTER (WHERE pitch_type IN {curves}) AS curve_spin_sum,
               count(arm_angle) AS arm_angles,
               fsum(arm_angle) AS arm_angle_sum
        FROM pitches
        GROUP BY season, pitcher{side}
        {having}
        ORDER BY season, player_id{side}
    """


def leaderboard_sql() -> dict[str, SqlText]:
    """The run values and the season totals, each keyed by ``(season, player_id)``.

    The whole value is Savant's. A family's is the unrounded sum of its pitches' run values, over
    the pitchers of Savant's arsenal board. The sums are zero for a family the pitcher never threw;
    ``<family>_pitches`` tells that apart from a value of zero.
    """
    families = ",\n               ".join(
        f"coalesce(fsum(p.delta_pitcher_run_exp) FILTER (WHERE p.pitch_type IN "
        f"{sql_in_list(types)}), 0) AS {name}_runs, "
        f"count(*) FILTER (WHERE p.pitch_type IN {sql_in_list(types)}) AS {name}_pitches"
        for name, types in FAMILY_PITCH_TYPES.items()
    )
    return {
        "whole": "SELECT season, player_id, runs_all AS pitching_runs "
        "FROM bronze.savant_pitching_run_value",
        "families": f"""
            SELECT b.season, b.player_id, {families}
            FROM (SELECT DISTINCT season, player_id
                  FROM bronze.savant_pitch_arsenal_run_value) AS b
            LEFT JOIN silver.pitches AS p
                ON p.pitcher = b.player_id AND year(p.game_date) = b.season
            GROUP BY b.season, b.player_id""",
        "totals": "SELECT season, player_id, wins, losses, saves, innings_pitched, "
        "pitching_outs, strikeout_total, era, whip FROM gold.pitcher_season_stats",
    }


# ---------------------------------------------------------------------------
# Values and rows
# ---------------------------------------------------------------------------
def _ratio(top: pd.Series[float], bottom: pd.Series[float]) -> pd.Series[float]:
    ratio: pd.Series[float] = top.astype(float) / bottom.astype(float).where(bottom > 0)
    return ratio


def pitching_values(totals: pd.DataFrame) -> pd.DataFrame:
    """The pitching statistics from :func:`pitching_totals_sql`'s counts (rates in %).

    What a pitcher allows uses the hitter card's formulas on his own counts; the statistics of the
    pitches he throws are added here.
    """
    swings_not_measured = (
        "sweet_spots", "competitive_swings", "bat_speed_sum", "squared_up", "lengths",
        "length_sum",
    )  # fmt: skip
    allowed = batting_values(totals.assign(**dict.fromkeys(swings_not_measured, 0.0)))
    out = allowed.drop(columns=["sweet_spot_pct", "bat_speed", "squared_up_pct", "swing_length"])
    out["gb_pct"] = out["ground_ball_pct"]
    out["k_bb_pct"] = out["k_pct"] - out["bb_pct"]
    plain = {
        "fb_velocity": ("velocity_sum", "fastballs"),
        "extension": ("extension_sum", "extensions"),
        "fb_spin": ("fb_spin_sum", "fb_spins"),
        "curve_spin": ("curve_spin_sum", "curve_spins"),
        "arm_angle": ("arm_angle_sum", "arm_angles"),
    }
    percent = {
        "home_run_pct": ("home_runs", "pa"),
        "swinging_strike_pct": ("whiffs", "thrown_pitches"),
        "zone_pct": ("inside", "thrown_pitches"),
        "first_strike_pct": ("first_strikes", "first_pitches"),
    }
    for name, (top, bottom) in plain.items():
        out[name] = _ratio(totals[top], totals[bottom])
    for name, (top, bottom) in percent.items():
        out[name] = 100.0 * _ratio(totals[top], totals[bottom])
    called = totals["called_strikes"] + totals["whiffs"]
    out["csw_pct"] = 100.0 * _ratio(called, totals["thrown_pitches"])
    out["xera"] = XERA_LEAGUE_ERA + XERA_RUNS_PER_WOBA_POINT * (out["xwoba"] - XERA_LEAGUE_WOBA)
    return out


def _named(frame: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    out = frame.merge(names, on="player_id", how="left", validate="many_to_one")
    out["player_name"] = out["player_name"].fillna("Player " + out["player_id"].astype(str))
    return out


def build_frame(
    totals: pd.DataFrame,
    team_games: pd.DataFrame,
    names: pd.DataFrame,
    ranks: pd.DataFrame,
    boards: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """The card table: :data:`STATISTICS` rows for every (season, pitcher) of ``totals``."""
    frame = pitching_values(totals)
    for board in boards.values():
        frame = frame.merge(board, on=["season", "player_id"], how="left", validate="one_to_one")
    thrown_none = {}
    for family in FAMILY_PITCH_TYPES:
        none = frame[f"{family}_pitches"] == 0
        thrown_none[f"{family.title()} Run Value"] = set(
            zip(frame.loc[none, "season"], frame.loc[none, "player_id"], strict=True)
        )
        frame[f"{family}_runs"] = frame[f"{family}_runs"].astype(float).where(~none)
    renamed = ranks.rename(
        columns={c: f"rank_{c}" for c in ranks.columns if c not in ("season", "player_id")}
    )
    frame = frame.merge(renamed, on=["season", "player_id"], how="left", validate="one_to_one")
    frame = frame.merge(team_games, on="season", how="left", validate="many_to_one")
    frame = _named(frame, names)
    parts = [
        statistic_rows(season, stat, SETTINGS, STATISTICS, BF_PER_TEAM_GAME)
        for _, season in frame.groupby("season")
        for stat in STATISTICS
    ]
    out = pd.concat(parts, ignore_index=True)
    for label, keys in thrown_none.items():
        rows = out["stat"] == label
        hit = [key in keys for key in zip(out["season"], out["player_id"], strict=True)]
        out.loc[rows & np.array(hit), "percentile_source"] = "none thrown"
    return out.sort_values(["season", "player_id", "stat_order"], ignore_index=True)


def build_split_frame(
    totals: pd.DataFrame,
    split_totals: pd.DataFrame,
    team_games: pd.DataFrame,
    names: pd.DataFrame,
) -> pd.DataFrame:
    """The split table: :data:`SPLIT_STATISTICS` rows per (season, pitcher, batter side).

    ``totals`` decides which pitchers have a card; a side needs only a pitch thrown to it. A
    side's qualifying bar is the season's times the league's share of batters faced of that side.
    """
    rows = split_totals.merge(totals[["season", "player_id"]], on=["season", "player_id"])
    by_side = rows.groupby(["season", "batter_side"])["pa"].sum()
    games = team_games.set_index("season")["team_games"]
    ranks = {f"rank_{s.savant_rank}": np.nan for s in SPLIT_STATISTICS if s.savant_rank}
    parts: list[pd.DataFrame] = []
    for (season, side), group in rows.groupby(["season", "batter_side"]):
        share = float(by_side[(season, side)]) / float(by_side[season].sum())
        frame = _named(pitching_values(group.reset_index(drop=True)), names)
        # the PA rule reads team_games: scaled by the share, it is the side's own bar
        frame = frame.assign(team_games=float(games[season]) * share, **ranks)
        bar = BF_PER_TEAM_GAME * float(games[season]) * share
        parts.extend(
            statistic_rows(frame, stat, SETTINGS, STATISTICS, BF_PER_TEAM_GAME).assign(
                batter_side=side, qualifying_pa=bar
            )
            for stat in SPLIT_STATISTICS
        )
    out = pd.concat(parts, ignore_index=True)
    order = ["season", "player_id", "batter_side", "stat_order"]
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


def load_inputs(connection: duckdb.DuckDBPyConnection) -> CardInputs:
    """Every frame the two tables are built from, read on one DuckDB thread."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        columns = sorted({s.savant_rank for s in STATISTICS if s.savant_rank is not None})
        return CardInputs(
            totals=connection.execute(pitching_totals_sql()).df(),
            split_totals=connection.execute(pitching_totals_sql(by_side=True)).df(),
            team_games=connection.execute(team_games_sql()).df(),
            names=connection.execute(names_sql()).df(),
            ranks=connection.execute(
                f"SELECT season, player_id, {', '.join(columns)} "
                "FROM bronze.savant_pitcher_percentiles"
            ).df(),
            boards={n: connection.execute(sql).df() for n, sql in leaderboard_sql().items()},
        )
    finally:
        connection.execute(f"SET threads = {threads}")


_COLUMNS_SQL: Final[SqlText] = (
    "CAST(stat_order AS INTEGER) AS stat_order, section, stat, shown_by_default, direction, "
    "CAST(value AS DOUBLE) AS value, display, CAST(percentile AS INTEGER) AS percentile, "
    "qualified, percentile_source"
)


def materialize(
    connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame, split: bool = False
) -> int:
    """Write ``frame`` as :data:`TABLE` (``split``: :data:`SPLIT_TABLE`) and record its build."""
    extra = "batter_side, CAST(qualifying_pa AS DOUBLE) AS qualifying_pa, " if split else ""
    order = (
        "season, player_id, batter_side, stat_order" if split else ("season, player_id, stat_order")
    )
    build = TableBuild(
        table=SPLIT_TABLE if split else TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=SPLIT_DEPENDS_ON if split else DEPENDS_ON,
        builder=BUILDER_COMMAND,
    )
    connection.register("_pitcher_card_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT CAST(season AS INTEGER) AS season, CAST(player_id AS BIGINT) AS player_id, "
            f"player_name, CAST(pa AS INTEGER) AS pa, {extra}{_COLUMNS_SQL} "
            f"FROM _pitcher_card_frame ORDER BY {order}",
        )
    finally:
        connection.unregister("_pitcher_card_frame")


class PitcherReport(BaseModel):
    """Grain, consistency and agreement checks on the two tables."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    split_rows: int
    duplicate_grain: int
    uneven_cards: int
    percentile_outside: int
    ranked_without_value: int
    split_sum_mismatches: int
    wrong_directions: int
    """Savant-ranked statistics whose rank moves against the card's ``direction``."""
    savant_gap: float
    """The largest mean absolute gap, over every Savant-ranked statistic, between Savant's ranks
    and the project's for the same pitchers, in percentile points
    (:func:`~src.players.batter_card.savant_gaps`)."""
    rank_agreement: float
    """The weakest agreement in *order* between Savant's ranks and the card's values over every
    ranked statistic (1: the same order)."""


def quality_report(connection: duckdb.DuckDBPyConnection) -> PitcherReport:
    """The gates' inputs: the built tables, and the totals they are built from, read again."""
    row = connection.execute(
        f"""
        SELECT (SELECT count(*) FROM {TABLE}), (SELECT count(*) FROM {SPLIT_TABLE}),
               (SELECT count(*) - count(DISTINCT (season, player_id, stat_order)) FROM {TABLE})
               + (SELECT count(*) - count(DISTINCT (season, player_id, batter_side, stat_order))
                  FROM {SPLIT_TABLE}),
               (SELECT count(*) FROM (SELECT 1 FROM {TABLE} GROUP BY season, player_id
                    HAVING count(*) <> {len(STATISTICS)}))
               + (SELECT count(*) FROM (SELECT 1 FROM {SPLIT_TABLE}
                    GROUP BY season, player_id, batter_side
                    HAVING count(*) <> {len(SPLIT_STATISTICS)})),
               (SELECT count(*) FROM {TABLE} WHERE percentile NOT BETWEEN 1 AND 100)
               + (SELECT count(*) FROM {SPLIT_TABLE} WHERE percentile NOT BETWEEN 1 AND 100),
               (SELECT count(*) FROM {TABLE} WHERE value IS NULL AND percentile IS NOT NULL)
        """
    ).fetchone()
    agreement = connection.execute(
        f"""
        WITH ranked AS (
            SELECT stat, direction, percentile, value,
                   rank() OVER (PARTITION BY season, stat ORDER BY value) AS value_place,
                   rank() OVER (PARTITION BY season, stat ORDER BY percentile) AS rank_place
            FROM {TABLE}
            WHERE percentile_source = 'savant'
        ), signs AS (
            SELECT stat, any_value(direction) AS direction, corr(percentile, value) AS moves
            FROM ranked GROUP BY stat
        )
        SELECT (SELECT count(*) FROM signs
                WHERE (direction = 'lower' AND moves > 0) OR (direction = 'higher' AND moves < 0)),
               (SELECT coalesce(min(agrees), 1)
                FROM (SELECT abs(corr(value_place, rank_place)) AS agrees
                      FROM ranked GROUP BY stat))
        """
    ).fetchone()
    assert row is not None and agreement is not None
    gaps = savant_gaps(ranked_season_rows(connection, TABLE), STATISTICS)
    totals, split_totals = (
        connection.execute(pitching_totals_sql(by_side=by_side)).df() for by_side in (False, True)
    )
    carded = split_totals.merge(totals[["season", "player_id"]], on=["season", "player_id"])
    return PitcherReport(
        rows=int(row[0]), split_rows=int(row[1]), duplicate_grain=int(row[2]),
        uneven_cards=int(row[3]), percentile_outside=int(row[4]),
        ranked_without_value=int(row[5]),
        split_sum_mismatches=split_mismatches(totals, carded.drop(columns="batter_side")),
        wrong_directions=int(agreement[0]), rank_agreement=float(agreement[1]),
        savant_gap=float(gaps.groupby("stat")["gap"].mean().max()),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: PitcherReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows", report.rows, 200_000, 600_000),
        range_rule("split_rows", report.split_rows, 300_000, 900_000),
        range_rule("duplicate_grain", report.duplicate_grain, 0, 0),
        range_rule("uneven_cards", report.uneven_cards, 0, 0),
        range_rule("percentile_outside", report.percentile_outside, 0, 0),
        range_rule("ranked_without_value", report.ranked_without_value, 0, 0),
        range_rule("split_sum_mismatches", report.split_sum_mismatches, 0, 0),
        range_rule("wrong_directions", report.wrong_directions, 0, 0),
        range_rule("savant_gap", report.savant_gap, 0.0, 1.5),
        range_rule("rank_agreement", report.rank_agreement, 0.99, 1.0),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build both tables in the warehouse and enforce their gates."""
    with connect() as connection:
        logger.info("Pitcher card")
        inputs = load_inputs(connection)
        materialize(
            connection,
            build_frame(
                inputs.totals, inputs.team_games, inputs.names, inputs.ranks, inputs.boards
            ),
        )
        materialize(
            connection,
            build_split_frame(inputs.totals, inputs.split_totals, inputs.team_games, inputs.names),
            split=True,
        )
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the tables and enforce their gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Pitcher percentile card and its splits")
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
