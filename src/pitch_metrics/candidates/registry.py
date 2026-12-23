"""The 100 candidate features by their number in the plan.

In plain words: the numbered list of the 100 tested pitch measurements.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from types import ModuleType
from typing import Final

from pydantic import BaseModel, ConfigDict

from src.pitch_metrics.candidates import (
    location_geometry,
    location_league,
    stuff_history,
    stuff_relative,
    stuff_shape,
    stuff_spin,
)
from src.pitch_metrics.candidates.context import FeatureContext, FloatArray

FeatureFunction = Callable[[FeatureContext], FloatArray]


class Feature(BaseModel):
    """One row of the plan: its number, name, grader and function."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    number: int
    name: str
    function: FeatureFunction

    @property
    def grader(self) -> str:
        """``stuff`` for features 1-66, ``location`` for 67-100."""
        return "stuff" if self.number <= 66 else "location"


_NAMES: Final[tuple[tuple[ModuleType, str], ...]] = (
    (
        stuff_shape,
        "ivb_over_slot hb_over_slot move_angle_over_slot slot_surprise ivb_over_release "
        "hb_over_release release_rarity slot_vs_type ax_adj ay az vertical_move_share "
        "velo_over_type shape_rarity between_types flight_time speed_loss drag_ratio "
        "effective_speed extension_gain post_commit_time late_break_x late_break_z "
        "late_break_share vaa_std haa_std launch_v_std vaa_std_over_height",
    ),
    (
        stuff_spin,
        "move_axis_sin move_axis_cos spin_axis_sin spin_axis_cos transverse_rpm gyro_rpm "
        "gyro_angle move_per_spin spin_over_velo magnus_accel seam_break",
    ),
    (
        stuff_relative,
        "ax_diff_fb az_diff_fb spin_diff_fb axis_diff_fb move_dist_fb velo_ratio_fb "
        "time_diff_fb vaa_diff_fb rel_x_diff_fb rel_z_diff_fb ext_diff_fb velo_diff_primary "
        "move_diff_primary",
    ),
    (
        stuff_history,
        "air_density ivb_std_air hb_std_air air_temp elevation velo_vs_prior move_vs_prior "
        "spin_vs_prior release_vs_prior velo_fade release_drift",
    ),
    (stuff_relative, "shape_surprise velo_gap_nearest commit_gap_fb"),
    (
        location_geometry,
        "edge_dist side_edge_dist top_dist bottom_dist attack_region attack_cell center_dist "
        "center_angle corner_dist in_zone zone_height x_arm_side same_hand quadrant "
        "inside_excess away_excess",
    ),
    (
        location_league,
        "type_target_dist count_target_dist x_z_type z_z_type location_density "
        "nearest_target_dist intent_weighted_miss miss_direction count_target_dz "
        "called_strike_prob whiff_map swing_map contact_map value_map_runs foul_map "
        "count_group call_stakes strike_prob_x_stakes",
    ),
)

PLAN_NAMES: Final[dict[str, str]] = {"value_map_runs": "value_map"}
"""Function names that differ from the plan's (``value_map`` is the shared map builder)."""


def _registry() -> tuple[Feature, ...]:
    functions = [(module, name) for module, names in _NAMES for name in names.split()]
    return tuple(
        Feature(number=number, name=PLAN_NAMES.get(name, name), function=getattr(module, name))
        for number, (module, name) in enumerate(functions, start=1)
    )


FEATURES: Final[tuple[Feature, ...]] = _registry()


def compute_features(
    context: FeatureContext, numbers: Iterable[int] | None = None
) -> Iterator[tuple[Feature, FloatArray]]:
    """Yield each requested feature with its values (all 100 by default), one at a time.

    Args:
        context: The pitches.
        numbers: Plan numbers to compute.

    Raises:
        ValueError: If a number is not in the plan.
    """
    wanted = None if numbers is None else set(numbers)
    unknown = (wanted or set()) - {feature.number for feature in FEATURES}
    if unknown:
        raise ValueError(f"unknown feature number(s) {sorted(unknown)}")
    for feature in FEATURES:
        if wanted is None or feature.number in wanted:
            yield feature, feature.function(context)
