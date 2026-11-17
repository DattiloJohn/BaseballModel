"""Pitch-level 0/1 flags: the one place the library defines what a swing, a chase or a hit is.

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
    frame = pitches.copy()
    for column in NUMERIC_INPUTS:  # nullable integer / float dtypes become plain floats (NaN)
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    description, events = frame["description"], frame["events"]
    count_events = events.notna() & ~events.isin(NOT_PLATE_APPEARANCES)

    new: dict[str, Column] = {}
    new["pitch"] = ~description.isin(AUTOMATIC)
    new["swing"] = new["pitch"] & description.isin(SAVANT_SWING_DESCRIPTIONS)
    new["whiff"] = new["pitch"] & description.isin(SAVANT_WHIFF_DESCRIPTIONS)
    new["contact"] = new["swing"] & ~new["whiff"]
    new["called_strike"] = new["pitch"] & (description == "called_strike")
    new["taken"] = new["pitch"] & description.isin(["called_strike", "ball", "blocked_ball"])
    new["csw"] = new["called_strike"] | new["whiff"]
    new["in_zone"] = new["pitch"] & frame["zone"].between(1, 9)
    new["out_zone"] = new["pitch"] & frame["zone"].between(11, 14)
    new["zone_known"] = new["in_zone"] | new["out_zone"]
    new["zone_swing"] = new["swing"] & new["in_zone"]
    new["chase"] = new["swing"] & new["out_zone"]
    new["zone_contact"] = new["contact"] & new["in_zone"]
    new["out_zone_contact"] = new["contact"] & new["out_zone"]
    first = new["pitch"] & (frame["balls"] == 0) & (frame["strikes"] == 0)
    new["first_pitch"] = first
    new["first_pitch_swing"] = first & new["swing"]
    new["first_pitch_strike"] = first & frame["type"].isin(["S", "X"])
    new["two_strike_pitch"] = new["pitch"] & (frame["strikes"] == 2)
    new["two_strike_whiff"] = new["two_strike_pitch"] & new["whiff"]

    new["pa"] = count_events
    new["ab"] = count_events & ~events.isin(NOT_AT_BATS)
    for event in HIT_EVENTS:
        new[event] = events == event
    new["hit"] = events.isin(HIT_EVENTS)
    new["ubb"] = events == "walk"
    new["ibb"] = events == "intent_walk"
    new["hbp"] = events == "hit_by_pitch"
    new["sf"] = events.isin(SACRIFICE_FLIES)
    new["sh"] = events.isin(SACRIFICE_BUNTS)
    new["catcher_interference"] = events == "catcher_interf"
    new["strikeout"] = events.isin(STRIKEOUTS)
    new["woba_pa"] = new["ab"] | new["ubb"] | new["hbp"] | new["sf"]

    value = _weights_for_events(frame["game_year"], events, weights)
    new_numeric: dict[str, Column] = {"woba_value": value.where(new["woba_pa"], 0.0)}

    bip = (description == "hit_into_play") & (frame["type"] == "X")
    bunt = frame["des"].fillna("").str.contains(r"\b(?:bunts?|bunted)\b", case=False, regex=True)
    new["bip"] = bip
    new["bunt"] = bunt
    new["tracked_bip"] = (
        bip & frame["hc_x"].notna() & frame["hc_y"].notna() & frame["launch_angle"].notna()
    )
    for short, kind in (
        ("gb", "ground_ball"),
        ("ld", "line_drive"),
        ("fb", "fly_ball"),
        ("pu", "popup"),
    ):
        new[short] = bip & (frame["bb_type"] == kind)
    new["bb_type_known"] = bip & frame["bb_type"].notna()
    speed, angle = frame["launch_speed"], frame["launch_angle"]
    new["hard_hit"] = bip & (speed >= HARD_HIT_MPH)
    new["barrel_known"] = bip & frame["launch_speed_angle"].notna()
    new["barrel"] = bip & (frame["launch_speed_angle"] == BARREL_CODE)
    inside = angle.between(SWEET_SPOT_LOW + 1, SWEET_SPOT_HIGH - 1)
    edge = angle.isin([SWEET_SPOT_LOW, SWEET_SPOT_HIGH])
    new_numeric["sweet_spot"] = (bip & inside).astype("float64") + 0.5 * (bip & edge).astype(
        "float64"
    )

    expected_woba = frame["estimated_woba_using_speedangle"]
    has_expected = bip & expected_woba.notna()
    new["has_expected"] = has_expected
    new_numeric["xwoba_value"] = expected_woba.where(has_expected, value).where(new["woba_pa"], 0.0)
    bases = (
        (events == "single") * 1 + (events == "double") * 2 + (events == "triple") * 3
        + (events == "home_run") * 4
    )  # fmt: skip
    new_numeric["total_bases"] = bases.astype("float64")
    new_numeric["xba_value"] = (
        frame["estimated_ba_using_speedangle"].where(has_expected, new["hit"].astype("float64"))
        .where(new["ab"], 0.0)
    )  # fmt: skip
    new_numeric["xslg_value"] = (
        frame["estimated_slg_using_speedangle"].where(has_expected, bases.astype("float64"))
        .where(new["ab"], 0.0)
    )  # fmt: skip
    new_numeric["xwoba_con_value"] = expected_woba.where(has_expected, 0.0)
    new_numeric["woba_con_value"] = value.where(bip, 0.0)

    flags = pd.DataFrame(
        {name: series.fillna(False).astype("int32") for name, series in new.items()}
    )
    numeric = pd.DataFrame(new_numeric)
    added = [*flags.columns, *numeric.columns]
    # flagging an already flagged frame replaces the flags instead of duplicating the columns
    return pd.concat(
        [frame.drop(columns=[c for c in added if c in frame.columns]), flags, numeric], axis=1
    )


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
