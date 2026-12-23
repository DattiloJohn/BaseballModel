"""Features 1-28: movement over expected, trajectory and standard-target approach angle.

In plain words: measures how much more or less a pitch moves than expected.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.pitch_metrics.candidates import quantities as q
from src.pitch_metrics.candidates.context import BoolArray, FeatureContext, FloatArray, IntArray
from src.pitch_metrics.candidates.kinematics import (
    GRAVITY_FT_S2,
    norm,
    vertical_angle_degrees,
)
from src.pitch_metrics.candidates.references import (
    MIN_GROUP_ROWS,
    by_group,
    cross_fitted,
    group_codes,
    group_mean,
    mahalanobis,
    ols_residual,
)


def _type_codes(context: FeatureContext) -> IntArray:
    return group_codes([context.pitch_type])


def _over_slot(context: FeatureContext, axis: int) -> FloatArray:
    return context.cached(
        f"over_slot_{axis}",
        lambda: ols_residual(
            context,
            _type_codes(context),
            q.movement(context)[:, axis],
            q.arm_slot(context)[:, None],
        ),
    )


def ivb_over_slot(context: FeatureContext) -> FloatArray:
    """1. Vertical movement minus its per-type linear expectation from arm slot (ft)."""
    return _over_slot(context, 1)


def hb_over_slot(context: FeatureContext) -> FloatArray:
    """2. Mirrored horizontal movement minus its expectation from arm slot (ft)."""
    return _over_slot(context, 0)


def move_angle_over_slot(context: FeatureContext) -> FloatArray:
    """3. Signed angle (degrees) from the slot-expected movement vector to the actual one."""
    actual = q.movement(context)
    expected_x = actual[:, 0] - hb_over_slot(context)
    expected_z = actual[:, 1] - ivb_over_slot(context)
    cross = expected_x * actual[:, 1] - expected_z * actual[:, 0]
    dot = expected_x * actual[:, 0] + expected_z * actual[:, 1]
    angle: FloatArray = np.degrees(np.arctan2(cross, dot))
    return angle


def slot_surprise(context: FeatureContext) -> FloatArray:
    """4. Mahalanobis length of the (horizontal, vertical) slot residual within type.

    The slot fit, the residual mean and the residual covariance all come from the same
    training pitches, so a pitch's own pitcher never enters its reference.
    """
    moves, slot = q.movement(context), q.arm_slot(context)
    inputs = np.column_stack([slot, moves])

    def model(fit_at: IntArray, apply_at: IntArray) -> FloatArray:
        design = np.column_stack([np.ones(len(fit_at)), slot[fit_at]])
        coefficients = np.linalg.lstsq(design, moves[fit_at], rcond=None)[0]
        fitted = moves[fit_at] - design @ coefficients
        applied = np.column_stack([np.ones(len(apply_at)), slot[apply_at]])
        delta = moves[apply_at] - applied @ coefficients - fitted.mean(axis=0)
        inverse = np.linalg.inv(np.cov(fitted, rowvar=False))
        distance: FloatArray = np.sqrt(np.einsum("ij,jk,ik->i", delta, inverse, delta))
        return distance

    return by_group(context, _type_codes(context), inputs, model)


def _over_release(context: FeatureContext, axis: int) -> FloatArray:
    return ols_residual(
        context, _type_codes(context), q.movement(context)[:, axis], q.release_point(context)
    )


def ivb_over_release(context: FeatureContext) -> FloatArray:
    """5. Vertical movement minus its expectation from release side, height and extension."""
    return _over_release(context, 1)


def hb_over_release(context: FeatureContext) -> FloatArray:
    """6. Mirrored horizontal movement minus its expectation from the release point."""
    return _over_release(context, 0)


def release_rarity(context: FeatureContext) -> FloatArray:
    """7. Mahalanobis distance of the release point from same-hand pitchers' releases."""
    return mahalanobis(context, group_codes([context.throws]), q.release_point(context))


def slot_vs_type(context: FeatureContext) -> FloatArray:
    """8. Arm slot minus the pitch type's league mean arm slot (degrees)."""
    slot = q.arm_slot(context)
    return slot - group_mean(context, _type_codes(context), slot[:, None])


def ax_adj(context: FeatureContext) -> FloatArray:
    """9. Horizontal acceleration, mirrored by pitcher hand (ft/s²)."""
    return context.column("ax") * context.arm_mirror


def ay(context: FeatureContext) -> FloatArray:
    """10. Acceleration toward/away from the plate (ft/s²; positive slows the pitch)."""
    return context.column("ay").copy()


def az(context: FeatureContext) -> FloatArray:
    """11. Vertical acceleration, gravity included (ft/s²)."""
    return context.column("az").copy()


def vertical_move_share(context: FeatureContext) -> FloatArray:
    """12. ``|pfx_z| / sqrt(pfx_x² + pfx_z²)``."""
    x, z = context.column("pfx_x"), context.column("pfx_z")
    total = norm(x, z)
    share: FloatArray = np.abs(z) / np.where(total > 0, total, np.nan)
    return share


def velo_over_type(context: FeatureContext) -> FloatArray:
    """13. Release speed minus the league mean for the pitch type and pitcher hand (mph)."""
    velo = context.column("release_speed")
    codes = group_codes([context.pitch_type, context.throws])
    return velo - group_mean(context, codes, velo[:, None])


def _shape(context: FeatureContext) -> FloatArray:
    return np.column_stack([context.column("release_speed"), q.movement(context)])


def shape_rarity(context: FeatureContext) -> FloatArray:
    """14. Mahalanobis distance of (velo, movement) from the pitch type's league shape."""
    return mahalanobis(context, _type_codes(context), _shape(context))


def _nearest_other_type(
    context: FeatureContext, fit_rows: BoolArray, apply_rows: BoolArray
) -> FloatArray:
    shape = _shape(context)
    complete: BoolArray = np.asarray(np.isfinite(shape).all(axis=1), dtype=bool)
    usable: BoolArray = np.asarray(fit_rows & complete, dtype=bool)
    scale = shape[usable].std(axis=0, ddof=1)
    frame = pd.DataFrame(shape[usable] / scale)
    groups = frame.groupby(context.pitch_type.to_numpy()[usable])
    centroids = groups.mean()[groups.size() >= MIN_GROUP_ROWS]
    scaled = shape[apply_rows] / scale
    types = context.pitch_type.to_numpy()[apply_rows]
    distances = np.full((len(scaled), len(centroids)), np.inf)
    for position, (name, centroid) in enumerate(centroids.iterrows()):
        distance = norm(*(scaled - centroid.to_numpy()).T)
        distances[:, position] = np.where(types == name, np.inf, distance)
    nearest = distances.min(axis=1)
    typed: BoolArray = pd.Series(types).notna().to_numpy(dtype=bool)
    known: BoolArray = np.logical_and(typed, complete[apply_rows])
    return np.where(known & np.isfinite(nearest), nearest, np.nan)


def between_types(context: FeatureContext) -> FloatArray:
    """15. Distance to the nearest *other* pitch type's league shape, in pooled SDs."""
    return cross_fitted(
        context, lambda fit_rows, apply_rows: _nearest_other_type(context, fit_rows, apply_rows)
    )


def flight_time(context: FeatureContext) -> FloatArray:
    """16. Seconds from release to the front of the plate."""
    return q.plate_time(context) - q.release_time(context)


def speed_loss(context: FeatureContext) -> FloatArray:
    """17. Release speed minus the speed at the front of the plate (mph)."""
    at_plate = q.speed_mph(q.velocity(context, q.plate_time(context)))
    return context.column("release_speed") - at_plate


def drag_ratio(context: FeatureContext) -> FloatArray:
    """18. Mid-flight along-velocity acceleration (gravity removed) over speed² (1/ft)."""
    _, along, speed = q.magnus_acceleration(context)
    ratio: FloatArray = along / speed**2
    return ratio


def effective_speed(context: FeatureContext) -> FloatArray:
    """19. Statcast's extension-adjusted speed (mph), as stored."""
    return context.column("effective_speed").copy()


def extension_gain(context: FeatureContext) -> FloatArray:
    """20. ``effective_speed - release_speed`` (mph)."""
    return context.column("effective_speed") - context.column("release_speed")


def post_commit_time(context: FeatureContext) -> FloatArray:
    """21. Seconds from the 23.8 ft commit point to the front of the plate."""
    return q.plate_time(context) - q.commit_time(context)


def late_break_x(context: FeatureContext) -> FloatArray:
    """22. Mirrored horizontal displacement from acceleration after the commit point (ft)."""
    return 0.5 * ax_adj(context) * post_commit_time(context) ** 2


def late_break_z(context: FeatureContext) -> FloatArray:
    """23. Vertical displacement from non-gravity acceleration after the commit point (ft)."""
    induced = context.column("az") + GRAVITY_FT_S2
    displacement: FloatArray = 0.5 * induced * post_commit_time(context) ** 2
    return displacement


def late_break_share(context: FeatureContext) -> FloatArray:
    """24. Late break over the same displacement measured from release.

    With constant acceleration this equals ``(post_commit_time / flight_time)²``.
    """
    induced = context.column("az") + GRAVITY_FT_S2
    whole = 0.5 * norm(context.column("ax"), induced) * flight_time(context) ** 2
    late = norm(late_break_x(context), late_break_z(context))
    share: FloatArray = late / np.where(whole > 0, whole, np.nan)
    return share


def vaa_std(context: FeatureContext) -> FloatArray:
    """25. Vertical approach angle (degrees) when re-aimed at the standard target."""
    aimed = q.aimed_pitch(context)
    return context.cached("vaa_std", lambda: vertical_angle_degrees(aimed["v1z"], aimed["v1y"]))


def haa_std(context: FeatureContext) -> FloatArray:
    """26. Mirrored horizontal approach angle (degrees) at the standard target."""
    aimed = q.aimed_pitch(context)
    return vertical_angle_degrees(aimed["v1x"], aimed["v1y"]) * context.arm_mirror


def launch_v_std(context: FeatureContext) -> FloatArray:
    """27. Vertical release angle (degrees) needed to reach the standard target."""
    aimed = q.aimed_pitch(context)
    return vertical_angle_degrees(aimed["v0z"], aimed["v0y"])


def vaa_std_over_height(context: FeatureContext) -> FloatArray:
    """28. ``vaa_std`` minus its per-type linear expectation from release height."""
    codes = _type_codes(context)
    height = context.column("release_pos_z")[:, None]
    return ols_residual(context, codes, vaa_std(context), height)
