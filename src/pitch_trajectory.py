"""Constant-acceleration pitch-flight SQL shared by the pitch-level feature builders.

Statcast describes each pitch with a 9-parameter fit (``vx0, vy0, vz0, ax, ay, az``
plus the release point) referenced at ``y = 50 ft`` from home plate. Both
``pitch_tunnel`` (positions at the commit point) and ``pitch_plus`` (approach angles
at the plate) need the flight time to a given plane. The solve lives here, apart from
either builder, so editing one builder never changes the other's recorded provenance.
"""

from __future__ import annotations

from typing import Final

from src.sql_helpers import SqlText

REFERENCE_PLANE_FT: Final[float] = 50.0
"""Distance from the plate (ft) at which the 9-parameter fit is referenced."""
PLATE_FRONT_FT: Final[float] = 1.417
"""Front of home plate (17 in), where ``plate_x``/``plate_z`` are measured."""


def flight_time_sql(alias: str, distance_from_plate_ft: float | str) -> SqlText:
    """SQL for the flight time (s) from the reference plane to a plane ``distance`` ft out.

    Solves ``y(t) = 50 + vy0·t + ay·t²/2`` for the approaching root. ``GREATEST(…, 0)``
    guards the square root against fit noise. The distance may be a number or a SQL
    expression (e.g. a per-row release extension). Requires ``alias`` to expose ``vy0``
    and ``ay``.
    """
    velocity, acceleration = f"{alias}.vy0", f"{alias}.ay"
    return (
        f"((-{velocity} - sqrt(GREATEST({velocity}*{velocity} - 2*{acceleration}*"
        f"({REFERENCE_PLANE_FT} - ({distance_from_plate_ft})), 0))) / {acceleration})"
    )
