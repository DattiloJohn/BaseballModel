"""Features 67-82: where the pitch crossed, against the zone and the two hands.

In plain words: measures how close a pitch came to the zone's edges and to the batter.

Inputs are the plate location and zone as Statcast stores them (from 2026 the middle of the
plate and the ABS zone, which the frozen Location+ grader also uses). "Expanded zone" is the
rulebook zone widened by one ball radius on every side: a ball touching it can be a strike.
Batter frame: ``x`` is mirrored by batter side, so negative is inside.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from src.pitch_metrics.candidates.context import FeatureContext, FloatArray
from src.pitch_metrics.candidates.kinematics import norm

HALF_PLATE_FT: Final[float] = 8.5 / 12
BALL_RADIUS_ZONE_FT: Final[float] = 1.45 / 12
HALF_ZONE_WIDTH_FT: Final[float] = HALF_PLATE_FT + BALL_RADIUS_ZONE_FT
HEART_LIMIT: Final[float] = 0.67
SHADOW_LIMIT: Final[float] = 1.33
CHASE_LIMIT: Final[float] = 2.0
"""Attack-region limits as multiples of the expanded zone's half width and half height."""


def batter_x(context: FeatureContext) -> FloatArray:
    """Plate location side to side in the batter frame (negative = inside)."""
    return context.column("plate_x") * context.batter_mirror


def _zone_edges(context: FeatureContext) -> tuple[FloatArray, FloatArray]:
    """``(bottom, top)`` of the expanded zone; ``NaN`` where the stored zone is invalid."""
    low, high = context.column("sz_bot"), context.column("sz_top")
    valid = high > low
    bottom = np.where(valid, low - BALL_RADIUS_ZONE_FT, np.nan)
    top = np.where(valid, high + BALL_RADIUS_ZONE_FT, np.nan)
    return bottom, top


def zone_units(context: FeatureContext) -> tuple[FloatArray, FloatArray]:
    """``(x, z)`` from the zone centre in half widths and half heights (±1 = the edge)."""
    bottom, top = _zone_edges(context)
    x = batter_x(context) / HALF_ZONE_WIDTH_FT
    z = (context.column("plate_z") - (bottom + top) / 2) / ((top - bottom) / 2)
    return x, z


def edge_dist(context: FeatureContext) -> FloatArray:
    """67. Signed distance (ft) to the expanded zone's boundary: positive outside."""
    bottom, top = _zone_edges(context)
    height = context.column("plate_z")
    side = np.abs(context.column("plate_x")) - HALF_ZONE_WIDTH_FT
    vertical = np.maximum(bottom - height, height - top)
    outside = norm(np.maximum(side, 0.0), np.maximum(vertical, 0.0))
    inside = np.maximum(side, vertical)
    return np.where((side <= 0) & (vertical <= 0), inside, outside)


def side_edge_dist(context: FeatureContext) -> FloatArray:
    """68. ``|plate_x|`` minus the expanded half width (ft; negative = within the sides)."""
    distance: FloatArray = np.abs(context.column("plate_x")) - HALF_ZONE_WIDTH_FT
    return distance


def top_dist(context: FeatureContext) -> FloatArray:
    """69. ``plate_z - sz_top`` (ft)."""
    return context.column("plate_z") - context.column("sz_top")


def bottom_dist(context: FeatureContext) -> FloatArray:
    """70. ``plate_z - sz_bot`` (ft)."""
    return context.column("plate_z") - context.column("sz_bot")


def attack_region(context: FeatureContext) -> FloatArray:
    """71. 0 heart, 1 shadow, 2 chase, 3 waste, by the larger zone-unit coordinate."""
    x, z = zone_units(context)
    reach = np.maximum(np.abs(x), np.abs(z))
    region = np.select(
        [reach <= HEART_LIMIT, reach <= SHADOW_LIMIT, reach <= CHASE_LIMIT], [0.0, 1.0, 2.0], 3.0
    )
    return np.where(np.isnan(reach), np.nan, region)


def attack_cell(context: FeatureContext) -> FloatArray:
    """72. ``100 × attack_region + Statcast zone`` (1-9 in the zone, 11-14 outside)."""
    return 100 * attack_region(context) + context.column("zone")


def center_dist(context: FeatureContext) -> FloatArray:
    """73. Distance from the zone centre in zone units."""
    return norm(*zone_units(context))


def center_angle(context: FeatureContext) -> FloatArray:
    """74. Direction from the zone centre (degrees; 0 = away, 90 = up, batter frame)."""
    x, z = zone_units(context)
    angle: FloatArray = np.degrees(np.arctan2(z, x))
    return angle


def corner_dist(context: FeatureContext) -> FloatArray:
    """75. Distance (ft) to the nearest corner of the expanded zone."""
    bottom, top = _zone_edges(context)
    height = context.column("plate_z")
    side = np.abs(context.column("plate_x")) - HALF_ZONE_WIDTH_FT
    vertical = np.minimum(np.abs(height - bottom), np.abs(height - top))
    return norm(side, vertical)


def in_zone(context: FeatureContext) -> FloatArray:
    """76. 1 when Statcast's ``zone`` is 1-9, 0 when outside it."""
    zone = context.column("zone")
    return np.where(np.isnan(zone), np.nan, (zone <= 9).astype("float64"))


def zone_height(context: FeatureContext) -> FloatArray:
    """77. ``sz_top - sz_bot`` (ft)."""
    return context.column("sz_top") - context.column("sz_bot")


def x_arm_side(context: FeatureContext) -> FloatArray:
    """78. Plate location toward the pitcher's arm side (ft; positive = arm side).

    A right-hander's arm side is the catcher's left (negative ``plate_x``).
    """
    return -context.column("plate_x") * context.arm_mirror


def same_hand(context: FeatureContext) -> FloatArray:
    """79. 1 when batter and pitcher are on the same side."""
    return context.same_hand.copy()


def quadrant(context: FeatureContext) -> FloatArray:
    """80. 0 down-inside, 1 down-away, 2 up-inside, 3 up-away (about the zone centre)."""
    x, z = zone_units(context)
    code = 2 * (z > 0) + (x > 0)
    return np.where(np.isnan(x) | np.isnan(z), np.nan, code.astype("float64"))


def inside_excess(context: FeatureContext) -> FloatArray:
    """81. Distance (ft) beyond the expanded zone toward the batter, else 0."""
    excess: FloatArray = np.maximum(-batter_x(context) - HALF_ZONE_WIDTH_FT, 0.0)
    return excess


def away_excess(context: FeatureContext) -> FloatArray:
    """82. Distance (ft) beyond the expanded zone away from the batter, else 0."""
    excess: FloatArray = np.maximum(batter_x(context) - HALF_ZONE_WIDTH_FT, 0.0)
    return excess
