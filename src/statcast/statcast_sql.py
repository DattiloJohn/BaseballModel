"""Pitch-level Statcast definitions as SQL conditions, shared by the warehouse builders.

Each constant is a condition (or expression) on the unqualified columns of ``silver.pitches``,
for use inside a ``WHERE`` or ``FILTER (WHERE ...)``. The descriptions behind a swing and a
whiff are :data:`src.core.functions.SWING_DESCRIPTIONS` and :data:`src.core.functions.WHIFF_DESCRIPTIONS`.

Models that classify pitches their own way keep their own sets on purpose: Swing Decision+
leaves bunts and pitchouts out of its decisions (``src.pitch_metrics.swing_decision``), Stuff+ groups the
descriptions into outcome classes (``src.pitch_metrics.pitch_plus``), and the stat-stability registry uses
Baseball Savant's swing set (``src.analysis.stat_stability``).
"""

from __future__ import annotations

from typing import Final

from src.core.functions import SWING_DESCRIPTIONS, WHIFF_DESCRIPTIONS
from src.core.sql_helpers import SqlText, sql_in_list

SWING_IN_LIST: Final[SqlText] = sql_in_list(sorted(SWING_DESCRIPTIONS))
"""The swing descriptions as a SQL list, for ``description IN ...``."""
WHIFF_IN_LIST: Final[SqlText] = sql_in_list(sorted(WHIFF_DESCRIPTIONS))
"""The whiff descriptions as a SQL list, for ``description IN ...``."""
SWING: Final[SqlText] = f"description IN {SWING_IN_LIST}"
"""The batter swung: a miss, a foul or a ball in play, bunts included."""
WHIFF: Final[SqlText] = f"description IN {WHIFF_IN_LIST}"
"""The batter swung and missed (a foul tip and a missed bunt count as misses)."""

IN_ZONE: Final[SqlText] = "zone BETWEEN 1 AND 9"
"""The pitch crossed the strike zone (Statcast zones 1-9)."""
OUT_OF_ZONE: Final[SqlText] = "zone BETWEEN 11 AND 14"
"""The pitch crossed outside the strike zone (Statcast zones 11-14)."""

HOME_PLATE_HC_X: Final[float] = 125.42
"""Home plate's x in Statcast's spray-chart coordinates (``hc_x``)."""
HOME_PLATE_HC_Y: Final[float] = 198.27
"""Home plate's y in Statcast's spray-chart coordinates (``hc_y``, which grows toward the plate)."""
PULL_SIDE_DEGREES: Final[int] = 15
"""A ball hit more than this many degrees toward the batter's pull side counts as pulled."""

SPRAY_ANGLE: Final[SqlText] = f"degrees(atan2(hc_x - {HOME_PLATE_HC_X}, {HOME_PLATE_HC_Y} - hc_y))"
"""The batted ball's direction in degrees: negative toward left field, positive toward right.

Written out rather than calling the warehouse's ``spray_angle()`` macro, because the pitches may
be read through an in-memory connection that does not have the macro.
"""
PULLED_TO_PULL_FIELD: Final[SqlText] = (
    f"((stand = 'R' AND {SPRAY_ANGLE} < -{PULL_SIDE_DEGREES}) "
    f"OR (stand = 'L' AND {SPRAY_ANGLE} > {PULL_SIDE_DEGREES}))"
)
"""The ball went to the batter's pull field: left field for a righty, right field for a lefty."""


def tracked_batted_ball(launch_angle_column: str = "launch_angle") -> SqlText:
    """A ball in play whose spray coordinates and launch angle were both tracked.

    Args:
        launch_angle_column: The launch angle's name where the condition is used (a query that
            renames it, as ``src.statcast.statcast_aggregates`` does with ``la``, passes that name).
    """
    return f"type = 'X' AND hc_x IS NOT NULL AND hc_y IS NOT NULL AND {launch_angle_column} IS NOT NULL"
