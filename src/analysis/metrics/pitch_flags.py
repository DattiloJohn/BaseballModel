"""Pitch-level 0/1 flags: the one place the library defines what a swing, a chase or a hit is.

In plain words: answers yes-or-no questions about every pitch: was it swung at, was it missed, was
it a hit? It also gives each result a value. Statistics are built from these answers and values.

Definitions are those of :mod:`src.analysis.stat_stability`, which were checked against Baseball
Savant's 2024 leaderboards (its swing and whiff sets, plate appearances, at-bats, barrels,
hard-hit, sweet-spot and zone rules), so a rate here equals the registry's rate on the same
pitches. Everything is vectorised; nothing loops over rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import numpy as np
import pandas as pd

from src.analysis.analytics_schemas import Column, require_columns
from src.analysis.stat_stability import (
    SAVANT_SWING_DESCRIPTIONS,
    SAVANT_WHIFF_DESCRIPTIONS,
    WOBA_WEIGHTS,
    WobaWeights,
)
from src.core.functions import BARREL_CODE, HARD_HIT_MPH
from src.statcast.statcast_sql import HOME_PLATE_HC_X, HOME_PLATE_HC_Y, PULL_SIDE_DEGREES

FLAG_INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "game_year", "description", "events", "des", "type", "zone", "bb_type", "balls", "strikes",
    "stand", "launch_speed", "launch_angle", "launch_speed_angle", "hc_x", "hc_y",
    "estimated_ba_using_speedangle", "estimated_woba_using_speedangle",
    "estimated_slg_using_speedangle",
)  # fmt: skip
"""Columns :func:`add_pitch_flags` reads."""

NUMERIC_INPUTS: Final[tuple[str, ...]] = (
    "zone", "balls", "strikes", "launch_speed", "launch_angle", "launch_speed_angle", "hc_x",
    "hc_y", "estimated_ba_using_speedangle", "estimated_woba_using_speedangle",
    "estimated_slg_using_speedangle",
)  # fmt: skip
NOT_AT_BATS: Final[frozenset[str]] = frozenset(
    {
        "walk", "intent_walk", "hit_by_pitch", "sac_fly", "sac_bunt",
        "sac_fly_double_play", "sac_bunt_double_play", "catcher_interf",
    }
)  # fmt: skip
NOT_PLATE_APPEARANCES: Final[frozenset[str]] = frozenset({"truncated_pa", "game_advisory"})
HIT_EVENTS: Final[tuple[str, ...]] = ("single", "double", "triple", "home_run")
SACRIFICE_FLIES: Final[frozenset[str]] = frozenset({"sac_fly", "sac_fly_double_play"})
SACRIFICE_BUNTS: Final[frozenset[str]] = frozenset({"sac_bunt", "sac_bunt_double_play"})
STRIKEOUTS: Final[frozenset[str]] = frozenset({"strikeout", "strikeout_double_play"})
AUTOMATIC: Final[frozenset[str]] = frozenset({"automatic_ball", "automatic_strike"})
SWEET_SPOT_LOW: Final[int] = 8
SWEET_SPOT_HIGH: Final[int] = 32
CENTER_FIELD_ANGLE: Final[float] = float(PULL_SIDE_DEGREES)


def _weights_for_events(
    season: Column, events: Column, weights: Mapping[int, WobaWeights]
) -> Column:
    """Each event's wOBA weight in its season (0 for an out), NaN for a season without weights."""
    columns = {
        "walk": "walk", "hit_by_pitch": "hit_by_pitch", "single": "single",
        "double": "double", "triple": "triple", "home_run": "home_run",
    }  # fmt: skip
    values = pd.Series(0.0, index=season.index)
    for event, field in columns.items():
        by_season = {year: getattr(weight, field) for year, weight in weights.items()}
        values = values.where(events != event, season.map(by_season).astype("float64"))
    return values.where(season.isin(list(weights)), np.nan)


def spray_angle(hc_x: Column, hc_y: Column) -> Column:
    """Direction of a batted ball in degrees: negative toward left field, positive toward right.

    Same geometry as :data:`src.statcast.statcast_sql.SPRAY_ANGLE`. Straight up the middle is 0.
    """
    radians = np.arctan2(hc_x - HOME_PLATE_HC_X, HOME_PLATE_HC_Y - hc_y)
    degrees: Column = pd.Series(np.degrees(radians), index=hc_x.index)
    return degrees


def field_direction(angle: Column, stand: Column) -> Column:
    """``pull``, ``center`` or ``oppo`` for each ball, from the spray angle and batting side.

    Pull is more than 15 degrees toward the batter's pull side, opposite more than 15 toward the
    other side. Missing angle or an unknown side gives ``<NA>``.
    """
    toward_pull = angle.where(stand == "L", -angle)  # positive = toward the pull side
    result = pd.Series("center", index=angle.index, dtype="object")
    result = result.mask(toward_pull > CENTER_FIELD_ANGLE, "pull")
    result = result.mask(toward_pull < -CENTER_FIELD_ANGLE, "oppo")
    return result.where(angle.notna() & stand.isin(["L", "R"]), pd.NA)


def _numeric_copy(pitches: pd.DataFrame) -> pd.DataFrame:
    """A copy whose number columns are plain floats, with NaN for a missing value."""
    frame = pitches.copy()
    for column in NUMERIC_INPUTS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    return frame


def _pitch_flags(frame: pd.DataFrame) -> dict[str, Column]:
    """What happened to the pitch itself: swung at, missed, taken, in the zone, first or 2-strike."""
    description = frame["description"]
    pitch = ~description.isin(AUTOMATIC)
    swing = pitch & description.isin(SAVANT_SWING_DESCRIPTIONS)
    whiff = pitch & description.isin(SAVANT_WHIFF_DESCRIPTIONS)
    contact = swing & ~whiff
    called_strike = pitch & (description == "called_strike")
    in_zone = pitch & frame["zone"].between(1, 9)
    out_zone = pitch & frame["zone"].between(11, 14)
    first = pitch & (frame["balls"] == 0) & (frame["strikes"] == 0)
    two_strike = pitch & (frame["strikes"] == 2)
    return {
        "pitch": pitch,
        "swing": swing,
        "whiff": whiff,
        "contact": contact,
        "called_strike": called_strike,
        "taken": pitch & description.isin(["called_strike", "ball", "blocked_ball"]),
        "csw": called_strike | whiff,
        "in_zone": in_zone,
        "out_zone": out_zone,
        "zone_known": in_zone | out_zone,
        "zone_swing": swing & in_zone,
        "chase": swing & out_zone,
        "zone_contact": contact & in_zone,
        "out_zone_contact": contact & out_zone,
        "first_pitch": first,
        "first_pitch_swing": first & swing,
        "first_pitch_strike": first & frame["type"].isin(["S", "X"]),
        "two_strike_pitch": two_strike,
        "two_strike_whiff": two_strike & whiff,
    }


def _plate_appearance_flags(events: Column) -> dict[str, Column]:
    """How the batter's turn ended: a hit, a walk, a strikeout, an out."""
    plate_appearance = events.notna() & ~events.isin(NOT_PLATE_APPEARANCES)
    at_bat = plate_appearance & ~events.isin(NOT_AT_BATS)
    walk, hit_by_pitch = events == "walk", events == "hit_by_pitch"
    sacrifice_fly = events.isin(SACRIFICE_FLIES)
    return {
        "pa": plate_appearance,
        "ab": at_bat,
        **{event: events == event for event in HIT_EVENTS},
        "hit": events.isin(HIT_EVENTS),
        "ubb": walk,
        "ibb": events == "intent_walk",
        "hbp": hit_by_pitch,
        "sf": sacrifice_fly,
        "sh": events.isin(SACRIFICE_BUNTS),
        "catcher_interference": events == "catcher_interf",
        "strikeout": events.isin(STRIKEOUTS),
        "woba_pa": at_bat | walk | hit_by_pitch | sacrifice_fly,
    }


def _batted_ball_flags(frame: pd.DataFrame) -> dict[str, Column]:
    """How the ball was hit, for balls put in play: its type and how hard."""
    in_play = (frame["description"] == "hit_into_play") & (frame["type"] == "X")
    ball_type, contact_code = frame["bb_type"], frame["launch_speed_angle"]
    return {
        "bip": in_play,
        "bunt": frame["des"]
        .fillna("")
        .str.contains(r"\b(?:bunts?|bunted)\b", case=False, regex=True),
        "tracked_bip": in_play
        & frame["hc_x"].notna()
        & frame["hc_y"].notna()
        & frame["launch_angle"].notna(),
        "gb": in_play & (ball_type == "ground_ball"),
        "ld": in_play & (ball_type == "line_drive"),
        "fb": in_play & (ball_type == "fly_ball"),
        "pu": in_play & (ball_type == "popup"),
        "bb_type_known": in_play & ball_type.notna(),
        "hard_hit": in_play & (frame["launch_speed"] >= HARD_HIT_MPH),
        "barrel_known": in_play & contact_code.notna(),
        "barrel": in_play & (contact_code == BARREL_CODE),
        "has_expected": in_play & frame["estimated_woba_using_speedangle"].notna(),
    }


def _batting_values(
    frame: pd.DataFrame, flags: Mapping[str, Column], woba: Column
) -> dict[str, Column]:
    """What each result was worth, and what the contact was expected to be worth.

    Args:
        frame: The pitches, with float number columns.
        flags: The 0/1 flags of the same pitches.
        woba: The wOBA weight of each pitch's event.
    """
    events, angle, in_play = frame["events"], frame["launch_angle"], flags["bip"]
    has_expected, at_bat, woba_pa = flags["has_expected"], flags["ab"], flags["woba_pa"]
    inside = angle.between(SWEET_SPOT_LOW + 1, SWEET_SPOT_HIGH - 1)
    edge = angle.isin([SWEET_SPOT_LOW, SWEET_SPOT_HIGH])
    bases = (
        (events == "single") * 1 + (events == "double") * 2 + (events == "triple") * 3
        + (events == "home_run") * 4
    ).astype("float64")  # fmt: skip
    expected_woba = frame["estimated_woba_using_speedangle"]
    expected_average = frame["estimated_ba_using_speedangle"]
    expected_slugging = frame["estimated_slg_using_speedangle"]
    hit = flags["hit"].astype("float64")
    return {
        "woba_value": woba.where(woba_pa, 0.0),
        "sweet_spot": (in_play & inside).astype("float64")
        + 0.5 * (in_play & edge).astype("float64"),
        "xwoba_value": expected_woba.where(has_expected, woba).where(woba_pa, 0.0),
        "total_bases": bases,
        "xba_value": expected_average.where(has_expected, hit).where(at_bat, 0.0),
        "xslg_value": expected_slugging.where(has_expected, bases).where(at_bat, 0.0),
        "xwoba_con_value": expected_woba.where(has_expected, 0.0),
        "woba_con_value": woba.where(in_play, 0.0),
    }


def add_pitch_flags(
    pitches: pd.DataFrame, woba_weights: Mapping[int, WobaWeights] | None = None
) -> pd.DataFrame:
    """Copy of ``pitches`` with the 0/1 flags and values every metric aggregates.

    Flagging a frame that already carries the flags is safe: they are recomputed, not duplicated.

    Args:
        pitches: One row per pitch with :data:`FLAG_INPUT_COLUMNS`.
        woba_weights: Season wOBA weights; defaults to the registry's ``WOBA_WEIGHTS``.

    Raises:
        MissingColumnsError: A needed column is absent.
        ValueError: A season in ``pitches`` has no wOBA weights.
    """
    require_columns(pitches, FLAG_INPUT_COLUMNS, "add_pitch_flags")
    weights = woba_weights if woba_weights is not None else WOBA_WEIGHTS
    unknown = sorted(set(pitches["game_year"].dropna().astype(int)) - set(weights))
    if unknown:
        raise ValueError(f"no wOBA weights for seasons {unknown}; add them to WOBA_WEIGHTS")
    frame = _numeric_copy(pitches)
    flags = {
        **_pitch_flags(frame),
        **_plate_appearance_flags(frame["events"]),
        **_batted_ball_flags(frame),
    }
    woba = _weights_for_events(frame["game_year"], frame["events"], weights)
    values = pd.DataFrame(_batting_values(frame, flags, woba))
    counted = pd.DataFrame(
        {name: series.fillna(False).astype("int32") for name, series in flags.items()}
    )
    added = {*counted.columns, *values.columns}
    # flagging an already flagged frame replaces the flags instead of duplicating the columns
    return pd.concat([frame.drop(columns=added & set(frame.columns)), counted, values], axis=1)


FLAG_COLUMNS: Final[tuple[str, ...]] = (
    "pitch", "swing", "whiff", "contact", "called_strike", "taken", "csw", "in_zone", "out_zone",
    "zone_known", "zone_swing", "chase", "zone_contact", "out_zone_contact", "first_pitch",
    "first_pitch_swing", "first_pitch_strike", "two_strike_pitch", "two_strike_whiff", "pa", "ab",
    *HIT_EVENTS, "hit", "ubb", "ibb", "hbp", "sf", "sh", "catcher_interference", "strikeout",
    "woba_pa", "bip", "tracked_bip", "gb", "ld", "fb", "pu", "bb_type_known", "hard_hit",
    "barrel_known", "barrel", "has_expected",
)  # fmt: skip
"""The integer flag columns :func:`add_pitch_flags` adds (summed by every aggregation)."""
VALUE_COLUMNS: Final[tuple[str, ...]] = (
    "woba_value", "xwoba_value", "total_bases", "xba_value", "xslg_value", "xwoba_con_value",
    "woba_con_value", "sweet_spot",
)  # fmt: skip
"""The numeric value columns it adds (summed by every aggregation)."""
PITCHING_COUNT_COLUMNS: Final[tuple[str, ...]] = ("outs", "runs_allowed")
"""Count columns :func:`src.analysis.metrics.pitching.add_pitching_context` adds; summed when present."""
