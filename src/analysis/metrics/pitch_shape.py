"""Pitch shape: movement, approach angles and release consistency.

In plain words: measures how pitches move, the angle they arrive at and how repeatable the release
is.

Movement is Statcast's own: induced vertical break (``pfx_z``, feet, gravity removed), arm-side
break (``api_break_x_arm``) and drop with gravity (``api_break_z_with_gravity``), shown in
inches. Approach angles come from each pitch's measured 9-parameter trajectory fit, the same
constant-acceleration model and plate-front plane as :mod:`src.statcast.pitch_trajectory`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd

from src.analysis.analytics_schemas import require_columns
from src.statcast.pitch_trajectory import PLATE_FRONT_FT, REFERENCE_PLANE_FT

SHAPE_INPUTS: Final[tuple[str, ...]] = (
    "pfx_z", "api_break_x_arm", "api_break_z_with_gravity", "vx0", "vy0", "vz0", "ax", "ay", "az",
)  # fmt: skip
INCHES_PER_FOOT: Final[int] = 12


def add_pitch_shape(pitches: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``pitches`` with movement in inches and the approach angles at the plate front.

    Adds ``ivb_in`` (induced vertical break), ``arm_side_break_in`` (positive toward the
    pitcher's arm side, either hand), ``drop_in`` (vertical drop including gravity),
    ``vaa_deg`` (vertical approach angle: negative = descending) and ``haa_deg`` (horizontal
    approach angle: positive = moving toward the first-base side of the plate as seen from
    the catcher). A pitch without a trajectory fit gets NaN approach angles.
    """
    require_columns(pitches, SHAPE_INPUTS, "add_pitch_shape")
    frame = pitches.copy()
    frame["ivb_in"] = frame["pfx_z"] * INCHES_PER_FOOT
    frame["arm_side_break_in"] = frame["api_break_x_arm"] * INCHES_PER_FOOT
    frame["drop_in"] = frame["api_break_z_with_gravity"] * INCHES_PER_FOOT
    vy0, ay = frame["vy0"], frame["ay"]
    distance = REFERENCE_PLANE_FT - PLATE_FRONT_FT
    root = np.sqrt(np.maximum(vy0 * vy0 - 2 * ay * distance, 0))
    time = (-vy0 - root) / ay
    vy_front = vy0 + ay * time
    vz_front = frame["vz0"] + frame["az"] * time
    vx_front = frame["vx0"] + frame["ax"] * time
    frame["vaa_deg"] = np.degrees(np.arctan2(vz_front, -vy_front))
    frame["haa_deg"] = np.degrees(np.arctan2(vx_front, -vy_front))
    return frame


def circular_mean_degrees(angles: pd.Series[float]) -> float:
    """Mean of angles in degrees on a circle (350 and 10 average to 0, not 180), in [0, 360).

    NaN when there are no angles or they cancel exactly.
    """
    clean = angles.dropna()
    if clean.empty:
        return float("nan")
    radians = np.radians(clean.astype("float64"))
    sin_mean, cos_mean = float(np.sin(radians).mean()), float(np.cos(radians).mean())
    if abs(sin_mean) < 1e-12 and abs(cos_mean) < 1e-12:
        return float("nan")
    return float(np.degrees(np.arctan2(sin_mean, cos_mean)) % 360)


def release_consistency(
    pitches: pd.DataFrame, by: Sequence[str], minimum: int = 20
) -> pd.DataFrame:
    """Spread of the release point per group: standard deviations in inches.

    Columns: ``pitches``, ``release_x_sd_in``, ``release_z_sd_in``, ``extension_sd_in`` and
    ``release_spread_in`` (the root of the two release variances, a single radius).
    Groups with fewer than ``minimum`` pitches with a release point are dropped, not shown as 0.

    Args:
        pitches: Pitches with ``release_pos_x``, ``release_pos_z`` and ``release_extension``.
        by: Group columns, such as ``["pitcher", "pitch_type", "game_year"]``.
        minimum: Smallest group reported.
    """
    require_columns(
        pitches, [*by, "release_pos_x", "release_pos_z", "release_extension"], "release_consistency"
    )
    grouped = pitches.dropna(subset=["release_pos_x", "release_pos_z"]).groupby(
        list(by), dropna=False
    )
    out = grouped.agg(
        pitches=("release_pos_x", "size"),
        release_x_sd=("release_pos_x", "std"),
        release_z_sd=("release_pos_z", "std"),
        extension_sd=("release_extension", "std"),
    )
    out = out[out["pitches"] >= minimum].reset_index()
    out["release_x_sd_in"] = out.pop("release_x_sd") * INCHES_PER_FOOT
    out["release_z_sd_in"] = out.pop("release_z_sd") * INCHES_PER_FOOT
    out["extension_sd_in"] = out.pop("extension_sd") * INCHES_PER_FOOT
    out["release_spread_in"] = np.hypot(out["release_x_sd_in"], out["release_z_sd_in"])
    return out
