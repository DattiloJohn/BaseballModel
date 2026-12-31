"""Constant-acceleration pitch flight from Statcast's 9-parameter fit.

In plain words: works out where a pitch is at any moment of its flight.

``vx0/vy0/vz0`` are velocities at the plane ``y = 50 ft``; ``release_pos_*`` is the position
at release. Time ``t`` is measured from the ``y = 50`` plane (negative before it), so a
position is the release position plus the displacement between release time and ``t``.
Anchored this way, the fit reproduces the stored plate location to a median 0.0025 ft for
2017 onward. The 2016 fit is referenced at the release point instead of ``y = 50`` (see
``pitch_tunnel.FIT_AT_RELEASE_SEASON``), so its velocities need re-referencing to 50 ft before
use here.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from src.pitch_metrics.candidates.context import FloatArray
from src.statcast.pitch_trajectory import REFERENCE_PLANE_FT

GRAVITY_FT_S2: Final[float] = 32.174
MPH_PER_FT_S: Final[float] = 3600 / 5280


def time_to_plane(vy0: FloatArray, ay: FloatArray, y: FloatArray | float) -> FloatArray:
    """Time (s, from ``y = 50``) at which the approaching pitch reaches ``y`` ft from the plate."""
    discriminant = vy0**2 - 2 * ay * (REFERENCE_PLANE_FT - y)
    clipped = np.where(np.isnan(discriminant), np.nan, np.maximum(discriminant, 0.0))
    time: FloatArray = (-vy0 - np.sqrt(clipped)) / ay
    return time


def velocity_at(v0: FloatArray, a: FloatArray, t: FloatArray) -> FloatArray:
    """Velocity component at time ``t``."""
    return v0 + a * t


def norm(*components: FloatArray) -> FloatArray:
    """Euclidean length of component arrays."""
    length: FloatArray = np.sqrt(sum(component**2 for component in components))
    return length


def aim_flight_time(
    dx: FloatArray,
    dy: FloatArray,
    dz: FloatArray,
    ax: FloatArray,
    ay: FloatArray,
    az: FloatArray,
    speed: FloatArray,
) -> FloatArray:
    """Flight time of a pitch re-aimed to move by ``(dx, dy, dz)`` at release speed ``speed``.

    With ``d = v·T + a·T²/2`` and ``|v| = speed``, ``u = T²`` solves
    ``|a|²u²/4 - (d·a + speed²)u + |d|² = 0``; the smaller root is the direct flight.
    The form ``2|d|²/(b + √(b² - |a|²|d|²))`` avoids cancellation.
    """
    distance_squared = dx**2 + dy**2 + dz**2
    b = dx * ax + dy * ay + dz * az + speed**2
    discriminant = b**2 - (ax**2 + ay**2 + az**2) * distance_squared
    root = np.sqrt(np.where(discriminant >= 0, discriminant, np.nan))
    time: FloatArray = np.sqrt(2 * distance_squared / (b + root))
    return time


def launch_velocity(d: FloatArray, a: FloatArray, flight_time: FloatArray) -> FloatArray:
    """Release velocity component that covers ``d`` in ``flight_time`` under ``a``."""
    return d / flight_time - a * flight_time / 2


def vertical_angle_degrees(v_up: FloatArray, vy: FloatArray) -> FloatArray:
    """Angle of the velocity above (+) or below (-) horizontal, toward the plate."""
    angle: FloatArray = np.degrees(np.arctan2(v_up, np.abs(vy)))
    return angle


def wrap_degrees(angle: FloatArray) -> FloatArray:
    """An angle wrapped to ``[-180, 180)``."""
    wrapped: FloatArray = np.mod(angle + 180.0, 360.0) - 180.0
    return wrapped
