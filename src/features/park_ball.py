"""``gold.park_ball``: the park's dimensions and sun, and how far the ball has been carrying.

Research-list items 44, 71, 74, 75 and 76, one row per game (``home_<c>``, ``away_<c>``,
``<c>_diff`` for a team column; :mod:`src.features.datapoint_common`).

==============================  ===================================================================
item 74                         ``wall_*_ft`` (left line, left centre, centre, right centre, right
                                line), ``wall_mean_ft`` and ``elevation_ft`` of the venue, from the
                                MLB schedule's field data
item 76                         ``field_azimuth_deg`` (home plate to centre field, clockwise from
                                north), ``sun_elevation_deg`` and ``sun_relative_azimuth_deg``
                                (the sun's compass bearing minus the field azimuth, -180..180) at
                                the scheduled start, and ``sun_in_fielders_eyes``: the sun is
                                between 0 and :attr:`BallSettings.glare_elevation_deg` above the
                                horizon and within :attr:`BallSettings.glare_azimuth_deg` of the
                                line behind home plate (the fielders face it). The mirror flag for
                                the batter's eyes (sun beyond centre field) is 0 in all 24,166
                                games with a position, because parks point their centre field
                                towards the north-east, away from the low afternoon sun, so it is
                                not stored
item 71                         ``league_carry_30d``: the mean feet by which fly balls travelled
                                further than their exit speed and angle predict, over all parks,
                                on the previous 30 days of the season; ``park_carry_r60``: the same
                                over the venue's previous :attr:`BallSettings.venue_games` games
item 75                         ``park_hr_factor_lhb`` and ``park_hr_factor_rhb``: the venue's home
                                runs per plate appearance for left- (right-) handed batters over
                                its previous :attr:`BallSettings.factor_games` games, shrunk toward
                                the league's rate by :attr:`BallSettings.factor_prior_pa` plate
                                appearances, as a ratio to the league's rate over the same span
item 44                         ``lineup_pull_air_x_porch`` (team column): the lineup's mean
                                pull-air rate (``gold.batter_game_stats.pull_air_pct_eb``) times
                                how much shorter the park's *shorter* foul line is than
                                :attr:`BallSettings.reference_line_ft`
==============================  ===================================================================

**Carry.** A fly ball is a batted ball with a launch angle of 15-50 degrees, an exit speed of at least
:attr:`BallSettings.min_exit_speed_mph` and a projected distance (``hit_distance_sc``). Its
expected distance is the mean of the balls in its exit-speed / launch-angle bin (2 mph by 3 degrees,
at least :attr:`BallSettings.min_bin_balls` balls) **on seasons up to 2021** (frozen, as the graders
are; README §4). The residual is actual minus expected. The league window never crosses a season.

**Leakage (README §4).** Every history item uses earlier days or games only; a game finished on a
later day (``silver.finished_later``) adds nothing. The sun and the walls are known before the game.
The frozen carry baseline uses 2016-2021 balls, so for those seasons the *level* of a residual is
in-sample (the same stance as the Stuff+ graders).

CLI
---
    python -m src.features.park_ball           # build and enforce the gates
    python -m src.features.park_ball --report  # the gates only (read-only)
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
from src.features.datapoint_common import FamilySpec, pivot_sides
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

TABLE: Final[str] = "gold.park_ball"
BUILDER_COMMAND: Final[str] = "python -m src.features.park_ball"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/park_ball.py",
    "src/features/datapoint_common.py",
    "src/strikeouts/strikeout_windows.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/statcast/coverage.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.games",
    "silver.pitches",
    "silver.lineup_actual",
    "bronze.mlb_schedule_info",
    "gold.batter_game_stats",
    FINISHED_LATER_TABLE,
)

WALL_COLUMNS: Final[tuple[str, ...]] = (
    "wall_left_line_ft", "wall_left_center_ft", "wall_center_ft", "wall_right_center_ft",
    "wall_right_line_ft", "wall_mean_ft", "elevation_ft",
)  # fmt: skip
SUN_COLUMNS: Final[tuple[str, ...]] = (
    "field_azimuth_deg", "sun_elevation_deg", "sun_relative_azimuth_deg", "sun_in_fielders_eyes",
)  # fmt: skip
CARRY_COLUMNS: Final[tuple[str, ...]] = ("league_carry_30d", "park_carry_r60")
FACTOR_COLUMNS: Final[tuple[str, ...]] = ("park_hr_factor_lhb", "park_hr_factor_rhb")
SIDE_COLUMNS: Final[tuple[str, ...]] = ("lineup_pull_air_x_porch",)
GAME_COLUMNS: Final[tuple[str, ...]] = (
    *WALL_COLUMNS,
    *SUN_COLUMNS,
    *CARRY_COLUMNS,
    *FACTOR_COLUMNS,
)
SPEC: Final[FamilySpec] = FamilySpec(
    name="park_ball",
    table=TABLE,
    builder_command=BUILDER_COMMAND,
    items={
        44: SIDE_COLUMNS,
        71: CARRY_COLUMNS,
        74: WALL_COLUMNS,
        75: FACTOR_COLUMNS,
        76: SUN_COLUMNS,
    },
    side_columns=SIDE_COLUMNS,
    game_columns=GAME_COLUMNS,
)
FROZEN_LAST_SEASON: Final[int] = 2021
"""The carry baseline is fitted on seasons up to here (the graders' frozen seasons)."""


class BallSettings(BaseModel):
    """Windows, bins and thresholds (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    glare_elevation_deg: float = 25.0
    glare_azimuth_deg: float = 45.0
    min_angle_deg: float = 15.0
    max_angle_deg: float = 50.0
    min_exit_speed_mph: float = 85.0
    speed_bin_mph: float = 2.0
    angle_bin_deg: float = 3.0
    min_bin_balls: int = 30
    league_days: int = 30
    min_league_balls: float = 500.0
    venue_games: int = 60
    min_venue_balls: float = 300.0
    factor_games: int = 243
    min_factor_games: int = 30
    factor_prior_pa: float = 1500.0
    reference_line_ft: float = 330.0
    min_lineup_hitters: int = 7


SETTINGS: Final[BallSettings] = BallSettings()


# ---------------------------------------------------------------------------
# The sun
# ---------------------------------------------------------------------------
def solar_position(
    utc: pd.Series[pd.Timestamp], latitude: pd.Series[float], longitude: pd.Series[float]
) -> tuple[pd.Series[float], pd.Series[float]]:
    """The sun's elevation and compass azimuth (degrees, clockwise from north) at ``utc``.

    The NOAA general solar position calculation (Meeus): good to about 0.01 degrees, which is
    far finer than the 25 and 45 degree thresholds that use it. Longitude is east-positive.
    """
    days = (pd.to_datetime(utc) - pd.Timestamp("2000-01-01 12:00")).dt.total_seconds() / 86_400.0
    t = days / 36_525.0
    mean_longitude = np.radians((280.46646 + t * (36_000.76983 + 0.0003032 * t)) % 360.0)
    mean_anomaly = np.radians(357.52911 + t * (35_999.05029 - 0.0001537 * t))
    eccentricity = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    center = (
        np.sin(mean_anomaly) * (1.914602 - t * (0.004817 + 0.000014 * t))
        + np.sin(2 * mean_anomaly) * (0.019993 - 0.000101 * t)
        + np.sin(3 * mean_anomaly) * 0.000289
    )
    true_longitude = np.degrees(mean_longitude) + center
    omega = np.radians(125.04 - 1934.136 * t)
    apparent = np.radians(true_longitude - 0.00569 - 0.00478 * np.sin(omega))
    mean_obliquity = (
        23.0 + (26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0) / 60.0
    )
    obliquity = np.radians(mean_obliquity + 0.00256 * np.cos(omega))
    declination = np.arcsin(np.sin(obliquity) * np.sin(apparent))
    y = np.tan(obliquity / 2.0) ** 2
    equation_of_time = 4.0 * np.degrees(
        y * np.sin(2 * mean_longitude)
        - 2 * eccentricity * np.sin(mean_anomaly)
        + 4 * eccentricity * y * np.sin(mean_anomaly) * np.cos(2 * mean_longitude)
        - 0.5 * y * y * np.sin(4 * mean_longitude)
        - 1.25 * eccentricity**2 * np.sin(2 * mean_anomaly)
    )
    minutes = (
        pd.to_datetime(utc).dt.hour * 60.0
        + pd.to_datetime(utc).dt.minute
        + (pd.to_datetime(utc).dt.second / 60.0)
    )
    solar_time = (minutes + equation_of_time + 4.0 * longitude) % 1440.0
    hour_angle = np.radians(solar_time / 4.0 - 180.0)
    lat = np.radians(latitude)
    cos_zenith = np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(
        hour_angle
    )
    zenith = np.arccos(np.clip(cos_zenith, -1.0, 1.0))
    elevation = 90.0 - np.degrees(zenith)
    azimuth = (
        np.degrees(
            np.arctan2(
                np.sin(hour_angle),
                np.cos(hour_angle) * np.sin(lat) - np.tan(declination) * np.cos(lat),
            )
        )
        + 180.0
    ) % 360.0
    return pd.Series(elevation, index=utc.index), pd.Series(azimuth, index=utc.index)


def wrap_degrees(angle: pd.Series[float]) -> pd.Series[float]:
    """``angle`` wrapped into (-180, 180]."""
    wrapped: pd.Series[float] = angle - 360.0 * np.ceil((angle - 180.0) / 360.0)
    return wrapped


def sun_features(games: pd.DataFrame, settings: BallSettings = SETTINGS) -> pd.DataFrame:
    """The :data:`SUN_COLUMNS` of every game.

    ``games`` holds ``game_pk``, ``game_start`` (Eastern wall-clock time, no zone),
    ``latitude``, ``longitude`` and ``azimuth``.
    """
    eastern = pd.to_datetime(games["game_start"]).dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT"
    )
    utc = eastern.dt.tz_convert("UTC").dt.tz_localize(None)
    elevation, azimuth = solar_position(utc, games["latitude"], games["longitude"])
    relative = wrap_degrees(azimuth - games["azimuth"])
    known = elevation.notna() & relative.notna()
    glare = (
        (elevation >= 0.0)
        & (elevation <= settings.glare_elevation_deg)
        & (relative.abs() >= 180.0 - settings.glare_azimuth_deg)
    )
    return pd.DataFrame(
        {
            "game_pk": games["game_pk"],
            "field_azimuth_deg": games["azimuth"],
            "sun_elevation_deg": elevation,
            "sun_relative_azimuth_deg": relative,
            "sun_in_fielders_eyes": glare.astype(float).where(known),
        }
    )


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def games_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per game: its venue, walls, position and clock. ``counted`` is on ``g.game_pk``."""
    return f"""
        SELECT g.game_pk, CAST(g.season AS INTEGER) AS season, g.local_date,
               g.game_date AS game_start, v.venue_id, v.venue_latitude AS latitude,
               v.venue_longitude AS longitude, v.venue_azimuth AS azimuth,
               v.venue_elevation_ft AS elevation_ft, v.left_line_ft, v.left_center_ft,
               v.center_ft, v.right_center_ft, v.right_line_ft, {counted} AS counted
        FROM silver.games g LEFT JOIN bronze.mlb_schedule_info v USING (game_pk)
        ORDER BY g.game_date, g.game_pk
    """


def balls_sql(settings: BallSettings = SETTINGS) -> SqlText:
    """Every fly ball with a projected distance (see the module docstring)."""
    return f"""
        SELECT game_pk, launch_speed, launch_angle, hit_distance_sc AS distance
        FROM silver.pitches
        WHERE launch_speed >= {settings.min_exit_speed_mph}
          AND launch_angle BETWEEN {settings.min_angle_deg} AND {settings.max_angle_deg}
          AND hit_distance_sc > 0
    """


def hand_lines_sql() -> SqlText:
    """Plate appearances and home runs per (game, batter hand)."""
    return """
        SELECT game_pk, stand,
               count(*) FILTER (WHERE events IS NOT NULL
                                AND events NOT IN ('truncated_pa', 'game_advisory')) AS pa,
               count(*) FILTER (WHERE events = 'home_run') AS hr
        FROM silver.pitches
        WHERE stand IN ('L', 'R') AND description NOT IN ('automatic_ball', 'automatic_strike')
        GROUP BY game_pk, stand
    """


def lineup_sql() -> SqlText:
    """Each side's hitters with their pre-game pull-air rate."""
    return """
        SELECT l.game_pk, l.is_home, l.mlbam_id, b.pull_air_pct_eb AS pull_air
        FROM silver.lineup_actual l
        LEFT JOIN gold.batter_game_stats b ON b.game_pk = l.game_pk AND b.mlbam_id = l.mlbam_id
    """


# ---------------------------------------------------------------------------
# Carry
# ---------------------------------------------------------------------------
def bin_keys(balls: pd.DataFrame, settings: BallSettings = SETTINGS) -> pd.DataFrame:
    """``speed_bin`` and ``angle_bin`` of every ball."""
    return pd.DataFrame(
        {
            "speed_bin": np.floor(balls["launch_speed"] / settings.speed_bin_mph).astype(int),
            "angle_bin": np.floor(balls["launch_angle"] / settings.angle_bin_deg).astype(int),
        },
        index=balls.index,
    )


def expected_distance(
    balls: pd.DataFrame, seasons: pd.Series[int], settings: BallSettings = SETTINGS
) -> pd.Series[float]:
    """Each ball's expected distance: the mean of its bin on seasons up to :data:`FROZEN_LAST_SEASON`.

    A ball whose bin holds fewer than ``min_bin_balls`` frozen balls has none (NaN).
    """
    keys = bin_keys(balls, settings)
    frozen = (seasons <= FROZEN_LAST_SEASON).to_numpy()
    stats = (
        balls.loc[frozen, "distance"]
        .groupby([keys.loc[frozen, "speed_bin"], keys.loc[frozen, "angle_bin"]])
        .agg(["mean", "size"])
    )
    table = stats[stats["size"] >= settings.min_bin_balls]["mean"].rename("expected")
    joined = keys.join(table, on=["speed_bin", "angle_bin"])
    expected: pd.Series[float] = joined["expected"]
    return expected


def game_residuals(
    balls: pd.DataFrame, games: pd.DataFrame, settings: BallSettings = SETTINGS
) -> pd.DataFrame:
    """Per game: ``resid_sum`` and ``resid_n`` (balls with an expected distance), counted games only."""
    season = balls["game_pk"].map(games.set_index("game_pk")["season"])
    residual = (balls["distance"] - expected_distance(balls, season, settings)).rename("resid")
    kept = pd.concat([balls["game_pk"], residual], axis=1).dropna()
    out = kept.groupby("game_pk")["resid"].agg(resid_sum="sum", resid_n="size").reset_index()
    return (
        games[["game_pk"]]
        .merge(out, on="game_pk", how="left")
        .fillna({"resid_sum": 0.0, "resid_n": 0.0})
    )


def league_carry(
    games: pd.DataFrame, residuals: pd.DataFrame, settings: BallSettings = SETTINGS
) -> pd.Series[float]:
    """The mean residual over all parks on the previous ``league_days`` days of the season."""
    rows = games.merge(residuals, on="game_pk")
    counted = rows["counted"].astype(bool)
    rows = rows.assign(
        date=pd.to_datetime(rows["local_date"]),
        resid_sum=rows["resid_sum"].where(counted, 0.0),
        resid_n=rows["resid_n"].where(counted, 0.0),
    )
    out = pd.Series(np.nan, index=games.index, dtype=float)
    for _, season_rows in rows.groupby("season"):
        daily = season_rows.groupby("date")[["resid_sum", "resid_n"]].sum()
        dense = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0.0)
        total = dense.cumsum()
        positions = np.arange(len(dense))
        start = np.maximum(positions - settings.league_days, 0)
        sums = total["resid_sum"].to_numpy()
        counts = total["resid_n"].to_numpy()
        before = positions - 1  # through the previous day
        window_sum = np.where(before >= 0, sums[np.maximum(before, 0)], 0.0) - np.where(
            start > 0, sums[start - 1], 0.0
        )
        window_n = np.where(before >= 0, counts[np.maximum(before, 0)], 0.0) - np.where(
            start > 0, counts[start - 1], 0.0
        )
        mean = pd.Series(
            np.where(
                window_n >= settings.min_league_balls, window_sum / np.maximum(window_n, 1), np.nan
            ),
            index=dense.index,
        )
        out.loc[
            season_rows["game_pk"].map(pd.Series(games.index, index=games["game_pk"])).to_numpy()
        ] = season_rows["date"].map(mean).to_numpy()
    return out


def venue_carry(
    games: pd.DataFrame, residuals: pd.DataFrame, settings: BallSettings = SETTINGS
) -> pd.Series[float]:
    """The mean residual at the game's venue over its previous ``venue_games`` games."""
    rows = games.merge(residuals, on="game_pk")
    counted = rows["counted"].astype(bool)
    values = pd.DataFrame(
        {
            "n": rows["resid_n"].where(counted, 0.0),
            "total": rows["resid_sum"].where(counted, 0.0),
        }
    )
    ordered = rows["venue_id"].to_numpy()
    sums = lagged_window_sums(values, pd.Series(ordered, index=rows.index), settings.venue_games)
    n = sums["n"].where(sums["n"] >= settings.min_venue_balls)
    carry: pd.Series[float] = sums["total"] / n
    return carry.set_axis(games.index)


# ---------------------------------------------------------------------------
# Park factors by hand
# ---------------------------------------------------------------------------
def park_factors(
    games: pd.DataFrame, lines: pd.DataFrame, settings: BallSettings = SETTINGS
) -> pd.DataFrame:
    """``park_hr_factor_lhb`` and ``park_hr_factor_rhb`` for every game (``games`` ordered)."""
    keys = games[["game_pk", "venue_id", "local_date", "counted"]]
    out = pd.DataFrame({"game_pk": games["game_pk"]})
    all_dates = pd.date_range(
        pd.to_datetime(games["local_date"]).min(), pd.to_datetime(games["local_date"]).max()
    )
    for hand, name in (("L", "park_hr_factor_lhb"), ("R", "park_hr_factor_rhb")):
        side = lines[lines["stand"] == hand][["game_pk", "pa", "hr"]]
        rows = keys.merge(side, on="game_pk", how="left").fillna({"pa": 0.0, "hr": 0.0})
        counted = rows["counted"].astype(bool)
        rows["pa"], rows["hr"] = rows["pa"].where(counted, 0.0), rows["hr"].where(counted, 0.0)
        rows["date"] = pd.to_datetime(rows["local_date"])
        league = (
            rows.groupby("date")[["pa", "hr"]].sum().reindex(all_dates, fill_value=0.0).cumsum()
        )
        league_pa, league_hr = league["pa"].to_numpy(), league["hr"].to_numpy()
        venue_sums = lagged_window_sums(
            rows[["pa", "hr"]].astype(float), rows["venue_id"], settings.factor_games
        )
        oldest = rows.groupby("venue_id")["date"].shift(settings.factor_games)
        first = rows.groupby("venue_id")["date"].transform("min")
        start_date = oldest.fillna(first)
        start = (start_date - all_dates[0]).dt.days.to_numpy()
        end = (rows["date"] - all_dates[0]).dt.days.to_numpy()  # league totals through end - 1
        through_pa = np.where(end > 0, league_pa[np.maximum(end - 1, 0)], 0.0)
        through_hr = np.where(end > 0, league_hr[np.maximum(end - 1, 0)], 0.0)
        before_pa = np.where(start > 0, league_pa[np.maximum(start - 1, 0)], 0.0)
        before_hr = np.where(start > 0, league_hr[np.maximum(start - 1, 0)], 0.0)
        span_pa, span_hr = through_pa - before_pa, through_hr - before_hr
        league_rate = np.where(span_pa > 0, span_hr / np.maximum(span_pa, 1), np.nan)
        k = settings.factor_prior_pa
        park_rate = (venue_sums["hr"] + k * league_rate) / (venue_sums["pa"] + k)
        games_seen = lagged_window_sums(
            pd.DataFrame({"n": counted.astype(float)}), rows["venue_id"], settings.factor_games
        )["n"]
        factor = (park_rate / league_rate).where(games_seen >= settings.min_factor_games)
        out[name] = factor.to_numpy()
    return out


# ---------------------------------------------------------------------------
# Pull-air x porch
# ---------------------------------------------------------------------------
def pull_porch(
    lineup: pd.DataFrame, walls: pd.DataFrame, settings: BallSettings = SETTINGS
) -> pd.DataFrame:
    """``lineup_pull_air_x_porch`` for each (game, side) in ``lineup``.

    The lineup's mean pull-air rate (at least ``min_lineup_hitters`` hitters with a rate) times
    ``reference_line_ft`` minus the park's shorter foul line.
    """
    grouped = lineup.groupby(["game_pk", "is_home"])["pull_air"]
    mean = grouped.mean().where(grouped.count() >= settings.min_lineup_hitters).rename("pull")
    porch = pd.DataFrame(
        {
            "game_pk": walls["game_pk"],
            "porch": settings.reference_line_ft
            - walls[["left_line_ft", "right_line_ft"]].min(axis=1),
        }
    )
    out = mean.reset_index().merge(porch, on="game_pk", how="left")
    out["lineup_pull_air_x_porch"] = out["pull"] * out["porch"]
    return out[["game_pk", "is_home", "lineup_pull_air_x_porch"]]


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build_frame(
    games: pd.DataFrame,
    balls: pd.DataFrame,
    lines: pd.DataFrame,
    lineup: pd.DataFrame,
    settings: BallSettings = SETTINGS,
) -> pd.DataFrame:
    """The table: one row per game, ``game_pk`` then :attr:`FamilySpec.model_columns`."""
    ordered = games.copy()
    ordered["game_start"] = pd.to_datetime(ordered["game_start"])
    ordered = ordered.sort_values(["game_start", "game_pk"], kind="stable").reset_index(drop=True)
    walls = ordered.assign(
        wall_left_line_ft=ordered["left_line_ft"],
        wall_left_center_ft=ordered["left_center_ft"],
        wall_center_ft=ordered["center_ft"],
        wall_right_center_ft=ordered["right_center_ft"],
        wall_right_line_ft=ordered["right_line_ft"],
        wall_mean_ft=ordered[
            ["left_line_ft", "left_center_ft", "center_ft", "right_center_ft", "right_line_ft"]
        ].mean(axis=1),
    )[["game_pk", *WALL_COLUMNS[:-1]]]
    walls["elevation_ft"] = ordered["elevation_ft"]
    residuals = game_residuals(balls, ordered, settings)
    carry = pd.DataFrame(
        {
            "game_pk": ordered["game_pk"],
            "league_carry_30d": league_carry(ordered, residuals, settings),
            "park_carry_r60": venue_carry(ordered, residuals, settings),
        }
    )
    frame = (
        walls.merge(sun_features(ordered, settings), on="game_pk")
        .merge(carry, on="game_pk")
        .merge(park_factors(ordered, lines, settings), on="game_pk")
    )
    sides = pull_porch(lineup, ordered[["game_pk", "left_line_ft", "right_line_ft"]], settings)
    out = frame.merge(pivot_sides(sides, ["lineup_pull_air_x_porch"]), on="game_pk", how="left")
    return out[["game_pk", *SPEC.model_columns]]


def load_inputs(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """``(games, balls, hand_lines, lineup)``, read on one DuckDB thread."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        counted = counted_condition(connection, "g.game_pk")
        return (
            connection.execute(games_sql(counted)).df(),
            connection.execute(balls_sql()).df(),
            connection.execute(hand_lines_sql()).df(),
            connection.execute(lineup_sql()).df(),
        )
    finally:
        connection.execute(f"SET threads = {threads}")


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_park_ball_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT f.* FROM _park_ball_frame f JOIN silver.games g USING (game_pk) "
            "ORDER BY g.game_date, f.game_pk",
        )
    finally:
        connection.unregister("_park_ball_frame")


class BallReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    games: int
    duplicate_games: int
    mean_wall_ft: float
    max_sun_elevation_deg: float
    glare_share: float
    mean_league_carry: float
    carry_filled_share: float
    mean_lhb_factor: float
    mean_rhb_factor: float
    pull_porch_filled_share: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> BallReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT game_pk), avg(wall_mean_ft), max(sun_elevation_deg),
               avg(sun_in_fielders_eyes), avg(league_carry_30d),
               avg((park_carry_r60 IS NOT NULL)::INT) FILTER (WHERE g.season >= {PITCHES_FIRST_SEASON}),
               avg(park_hr_factor_lhb), avg(park_hr_factor_rhb),
               avg((home_lineup_pull_air_x_porch IS NOT NULL)::INT)
                   FILTER (WHERE g.season >= {PITCHES_FIRST_SEASON})
        FROM {TABLE} JOIN silver.games g USING (game_pk)
        """
    ).fetchone()
    games = connection.execute("SELECT count(*) FROM silver.games").fetchone()
    assert row is not None and games is not None
    return BallReport(
        rows=int(row[0]), games=int(games[0]), duplicate_games=int(row[0]) - int(row[1]),
        mean_wall_ft=float(row[2]), max_sun_elevation_deg=float(row[3]), glare_share=float(row[4]),
        mean_league_carry=float(row[5]), carry_filled_share=float(row[6]),
        mean_lhb_factor=float(row[7]), mean_rhb_factor=float(row[8]),
        pull_porch_filled_share=float(row[9]),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: BallReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_games", report.rows - report.games, 0, 0),
        range_rule("duplicate_games", report.duplicate_games, 0, 0),
        range_rule("mean_wall_ft", report.mean_wall_ft, 340.0, 370.0),
        range_rule("max_sun_elevation_deg", report.max_sun_elevation_deg, 30.0, 90.0),
        range_rule("glare_share", report.glare_share, 0.02, 0.4),
        range_rule("mean_league_carry", report.mean_league_carry, -6.0, 6.0),
        range_rule("carry_filled_share", report.carry_filled_share, 0.9, 1.0),
        range_rule("mean_lhb_factor", report.mean_lhb_factor, 0.9, 1.1),
        range_rule("mean_rhb_factor", report.mean_rhb_factor, 0.9, 1.1),
        range_rule("pull_porch_filled_share", report.pull_porch_filled_share, 0.9, 1.0),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Park and ball")
        materialize(connection, build_frame(*load_inputs(connection)))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Park and ball")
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
