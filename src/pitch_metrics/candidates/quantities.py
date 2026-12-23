"""Shared per-pitch physical quantities, cached on the context.

In plain words: works out each pitch's physical facts once, so they are not recalculated.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from src.pitch_metrics.candidates.context import FeatureContext, FloatArray
from src.pitch_metrics.candidates.kinematics import (
    GRAVITY_FT_S2,
    MPH_PER_FT_S,
    aim_flight_time,
    launch_velocity,
    norm,
    time_to_plane,
    velocity_at,
)
from src.pitch_metrics.pitch_plus import (
    BALL_RADIUS_FT,
    LIFT_CONSTANT_PER_FT,
    MAX_SPIN_EFFICIENCY,
    OBSERVED_SPIN_AXIS_FIRST_SEASON,
)
from src.pitch_metrics.pitch_tunnel import COMMIT_POINT_FT
from src.statcast.pitch_trajectory import PLATE_FRONT_FT

STANDARD_TARGET_X_FT: Final[float] = 0.0
STANDARD_TARGET_Z_FT: Final[float] = 2.5
"""The fixed point (middle of the plate, 2.5 ft up, at the plate front) every pitch is
re-aimed at, so approach geometry does not depend on where the pitch actually went."""


def release_time(context: FeatureContext) -> FloatArray:
    """Time of the release point."""
    return context.cached(
        "t_release",
        lambda: time_to_plane(
            context.column("vy0"), context.column("ay"), context.column("release_pos_y")
        ),
    )


def plate_time(context: FeatureContext) -> FloatArray:
    """Time at the front of the plate."""
    return context.cached(
        "t_plate",
        lambda: time_to_plane(context.column("vy0"), context.column("ay"), PLATE_FRONT_FT),
    )


def commit_time(context: FeatureContext) -> FloatArray:
    """Time at the batter's commit point."""
    return context.cached(
        "t_commit",
        lambda: time_to_plane(context.column("vy0"), context.column("ay"), COMMIT_POINT_FT),
    )


def velocity(context: FeatureContext, t: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``(vx, vy, vz)`` at time ``t``."""
    vx, vy, vz = (
        velocity_at(context.column(f"v{axis}0"), context.column(f"a{axis}"), t) for axis in "xyz"
    )
    return vx, vy, vz


def release_speed_fit(context: FeatureContext) -> FloatArray:
    """Speed (ft/s) of the fitted trajectory at the release point."""
    return context.cached("speed_release", lambda: norm(*velocity(context, release_time(context))))


def arm_slot(context: FeatureContext) -> FloatArray:
    """The graders' geometric arm-slot angle (degrees) from the release point."""
    return context.cached(
        "arm_slot",
        lambda: np.degrees(
            np.arctan2(
                context.column("release_pos_z") - 5.0, np.abs(context.column("release_pos_x"))
            )
        ),
    )


def movement(context: FeatureContext) -> FloatArray:
    """``(n, 2)``: hand-mirrored horizontal and vertical Statcast movement (ft)."""
    return np.column_stack([context.column("pfx_x") * context.arm_mirror, context.column("pfx_z")])


def release_point(context: FeatureContext) -> FloatArray:
    """``(n, 3)``: hand-mirrored release side, release height and extension (ft)."""
    return np.column_stack(
        [
            context.column("release_pos_x") * context.arm_mirror,
            context.column("release_pos_z"),
            context.column("release_extension"),
        ]
    )


def movement_axis_degrees(context: FeatureContext) -> FloatArray:
    """Spin axis implied by the movement, hand-mirrored (180 = pure backspin)."""

    def compute() -> FloatArray:
        x = context.column("pfx_x") * context.arm_mirror
        angle = np.degrees(np.arctan2(-x, context.column("pfx_z")))
        axis: FloatArray = np.mod(180.0 + angle + 360.0, 360.0)
        return axis

    return context.cached("movement_axis", compute)


def measured_axis_degrees(context: FeatureContext) -> FloatArray:
    """Measured spin axis, hand-mirrored; ``NaN`` before it was measured (2020)."""

    def compute() -> FloatArray:
        raw = context.column("spin_axis")
        mirrored = np.where(context.arm_mirror < 0, 360.0 - raw, raw)
        observed = context.season >= OBSERVED_SPIN_AXIS_FIRST_SEASON
        return np.where(observed, mirrored, np.nan)

    return context.cached("measured_axis", compute)


def magnus_acceleration(context: FeatureContext) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Mid-flight ``(perpendicular acceleration, along-velocity acceleration, speed)``.

    Gravity is removed. Mid-flight is half the plate time from ``y = 50``, as in the
    Stuff+ grader's spin efficiency.
    """
    vx, vy, vz = velocity(context, plate_time(context) / 2)
    speed = norm(vx, vy, vz)
    gx, gy, gz = context.column("ax"), context.column("ay"), context.column("az") + GRAVITY_FT_S2
    along: FloatArray = (gx * vx + gy * vy + gz * vz) / speed
    # |g × v| / |v|: subtracting along² from |g|² loses precision when they are nearly equal
    cross = norm(gy * vz - gz * vy, gz * vx - gx * vz, gx * vy - gy * vx)
    perpendicular: FloatArray = cross / speed
    return perpendicular, along, speed


def spin_efficiency(context: FeatureContext) -> FloatArray:
    """The grader's transverse / total spin estimate (Nathan lift model), capped."""

    def compute() -> FloatArray:
        perpendicular, _, speed = magnus_acceleration(context)
        lift = perpendicular / (LIFT_CONSTANT_PER_FT * speed**2)
        denominator = 1 - 2.32 * lift
        factor = 0.4 * lift / np.where(denominator == 0, np.nan, denominator)
        transverse_rpm = factor * speed / BALL_RADIUS_FT * 60 / (2 * np.pi)
        spin = context.column("release_spin_rate")
        ratio = transverse_rpm / np.where(spin > 0, spin, np.nan)
        clipped: FloatArray = np.clip(ratio, 0.0, MAX_SPIN_EFFICIENCY)
        return clipped

    return context.cached("spin_efficiency", compute)


def aimed_pitch(context: FeatureContext) -> dict[str, FloatArray]:
    """Each pitch re-aimed from its release point at the standard target.

    Release speed and accelerations are kept. Returns the flight time, the launch velocity
    ``v0x/v0y/v0z`` and the velocity at the target ``v1x/v1y/v1z``.
    """
    rx, ry, rz = (context.column(f"release_pos_{axis}") for axis in "xyz")
    ax, ay, az = (context.column(f"a{axis}") for axis in "xyz")
    d = (STANDARD_TARGET_X_FT - rx, PLATE_FRONT_FT - ry, STANDARD_TARGET_Z_FT - rz)
    flight = context.cached(
        "aim_time", lambda: aim_flight_time(*d, ax, ay, az, release_speed_fit(context))
    )
    out = {"time": flight}
    for axis, delta, acceleration in zip("xyz", d, (ax, ay, az), strict=True):
        start = _launch(context, axis, delta, acceleration, flight)
        out[f"v0{axis}"] = start
        out[f"v1{axis}"] = velocity_at(start, acceleration, flight)
    return out


def _launch(
    context: FeatureContext,
    axis: str,
    delta: FloatArray,
    acceleration: FloatArray,
    flight: FloatArray,
) -> FloatArray:
    return context.cached(f"aim_v0{axis}", lambda: launch_velocity(delta, acceleration, flight))


def aimed_commit_position(context: FeatureContext) -> tuple[FloatArray, FloatArray]:
    """``(x, z)`` of the re-aimed pitch at the commit point."""
    aimed = aimed_pitch(context)
    ry, ay = context.column("release_pos_y"), context.column("ay")
    vy = aimed["v0y"]
    squared = vy**2 - 2 * ay * (ry - COMMIT_POINT_FT)
    root = np.sqrt(np.where(np.isnan(squared), np.nan, np.maximum(squared, 0.0)))
    t: FloatArray = (-vy - root) / ay
    x, z = (
        context.column(f"release_pos_{axis}")
        + aimed[f"v0{axis}"] * t
        + 0.5 * context.column(f"a{axis}") * t**2
        for axis in "xz"
    )
    return x, z


def speed_mph(components: tuple[FloatArray, FloatArray, FloatArray]) -> FloatArray:
    """Speed in mph of velocity components in ft/s."""
    return norm(*components) * MPH_PER_FT_S
