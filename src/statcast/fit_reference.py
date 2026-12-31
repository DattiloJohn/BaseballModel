"""Put every season's pitch fit at the same reference distance, 50 ft from home plate.

In plain words: Statcast wrote down 2016 pitch speeds as the ball left the hand, and every later
season 50 feet from the plate. This restates 2016 the later way, so one formula fits all seasons.

In 2016 ``vx0/vy0/vz0`` are referenced at ``release_pos_y`` (a constant 54.5 ft). From the release
point the 2016 fit reaches the stored plate location to a median 0.0035 ft and ``release_speed``
equals the length of ``v0``; 2017 onward only the 50 ft reference does both. The release
position itself is sound. ``silver.pitches`` keeps the values as Statcast sends them.
"""

from __future__ import annotations

from typing import Final

from src.core.sql_helpers import SqlText
from src.statcast.pitch_trajectory import REFERENCE_PLANE_FT, flight_time_sql

FIT_AT_RELEASE_SEASON: Final[int] = 2016
"""Season whose ``vx0/vy0/vz0`` are referenced at ``release_pos_y``, not at 50 ft."""


def pitches_at_reference_sql(relation: str = "silver.pitches") -> SqlText:
    """Subquery of ``relation`` with ``vx0/vy0/vz0`` referenced at 50 ft in every season.

    Use it in place of the table (``FROM {pitches_at_reference_sql()} p``) wherever the velocities
    are read. Other seasons and every other column keep their stored values to the bit. The
    fit's acceleration is constant, so ``v + a·t`` is exact, with ``t`` the flight time from
    release to 50 ft. A 2016 pitch without ``release_pos_y`` gets NULL velocities (DuckDB's
    ``GREATEST`` would otherwise turn the NULL into a number). ``relation`` needs ``game_year``,
    ``release_pos_y``, ``vx0, vy0, vz0`` and ``ax, ay, az``.
    """
    # flight_time_sql starts at 50 ft and this fit at release_pos_y: mirror the target about 50 ft
    to_reference = flight_time_sql("fit", f"{2 * REFERENCE_PLANE_FT} - fit.release_pos_y")
    restated = ", ".join(
        f"CASE WHEN fit.game_year IS DISTINCT FROM {FIT_AT_RELEASE_SEASON} THEN fit.v{axis}0 "
        f"WHEN fit.release_pos_y IS NOT NULL THEN fit.v{axis}0 + fit.a{axis} * {to_reference} "
        f"END AS v{axis}0"
        for axis in "xyz"
    )
    return f"(SELECT fit.* REPLACE ({restated}) FROM {relation} AS fit)"
