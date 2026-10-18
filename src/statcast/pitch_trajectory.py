"""Constant-acceleration pitch-flight SQL shared by the pitch-level feature builders.

Statcast describes each pitch with a 9-parameter fit (``vx0, vy0, vz0, ax, ay, az``
plus the release point) referenced at ``y = 50 ft`` from home plate. Both
``pitch_tunnel`` (positions at the commit point) and ``pitch_plus`` (approach angles
at the plate) need the flight time to a given plane. The solve lives here, apart from
either builder, so editing one builder never changes the other's recorded provenance.

From 2026 Statcast measures ``plate_x``/``plate_z`` at the middle of home plate instead
of the front. :func:`plate_at_front_sql` moves those pitches back to the front along
their own trajectory, so features that use the plate as a physical position keep one
plane across seasons.
"""

from __future__ import annotations

from typing import Final, Literal

from src.core.sql_helpers import SqlText

REFERENCE_PLANE_FT: Final[float] = 50.0
"""Distance from the plate (ft) at which the 9-parameter fit is referenced."""
PLATE_FRONT_FT: Final[float] = 1.417
"""Front of home plate (17 in), where ``plate_x``/``plate_z`` are measured through 2025."""
PLATE_MIDDLE_FT: Final[float] = 8.5 / 12
"""Middle of home plate (8.5 in), where ``plate_x``/``plate_z`` are measured from 2026."""
PLATE_AT_MIDDLE_FIRST_SEASON: Final[int] = 2026
"""First season whose ``plate_x``/``plate_z`` are measured at the middle of the plate.

Savant's CSV documentation states the change. Each pitch's 9-parameter fit confirms it:
stored ``plate_z`` equals the trajectory at the front in 2017-2025 and at the middle in
2026, both to a median 0.0025 ft. Moving a 2026 pitch back to the front raises it 0.96 in
on average (four-seamers 0.69 in, curveballs 1.45 in), so no constant shift fits.
"""

PlateAxis = Literal["x", "z"]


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


def _displacement_sql(alias: str, axis: PlateAxis, distance_from_plate_ft: float) -> SqlText:
    """``v·t + a·t²/2`` along ``axis`` from the reference plane to a plane ``distance`` ft out."""
    time = flight_time_sql(alias, distance_from_plate_ft)
    return f"({alias}.v{axis}0*{time} + {alias}.a{axis}*{time}*{time}/2)"


def plate_at_front_sql(alias: str, axis: PlateAxis) -> SqlText:
    """SQL for ``plate_x`` or ``plate_z`` at the front of home plate, in every season.

    Seasons before :data:`PLATE_AT_MIDDLE_FIRST_SEASON` return the stored column itself,
    so their features are unchanged to the bit. Later seasons add the displacement between
    the middle and the front of the plate along the pitch's own trajectory; a pitch without
    a trajectory fit gets NULL. Requires ``alias`` to expose ``game_year``, the plate
    column and the fit (``vy0``, ``ay`` and the ``axis`` velocity and acceleration).
    """
    front = _displacement_sql(alias, axis, PLATE_FRONT_FT)
    middle = _displacement_sql(alias, axis, PLATE_MIDDLE_FT)
    stored = f"{alias}.plate_{axis}"
    return (
        f"(CASE WHEN {alias}.game_year >= {PLATE_AT_MIDDLE_FIRST_SEASON} "
        f"THEN {stored} + ({front} - {middle}) ELSE {stored} END)"
    )
