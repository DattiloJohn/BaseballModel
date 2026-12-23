"""Features 29-39: spin axis, spin split and seam effects.

In plain words: measures how a pitch spins.
"""

from __future__ import annotations

import numpy as np

from src.pitch_metrics.candidates import quantities as q
from src.pitch_metrics.candidates.context import FeatureContext, FloatArray, IntArray
from src.pitch_metrics.candidates.kinematics import norm
from src.pitch_metrics.candidates.references import by_group, group_codes, ols_residual


def move_axis_sin(context: FeatureContext) -> FloatArray:
    """29. Sine of the movement-implied spin axis (hand-mirrored)."""
    sine: FloatArray = np.sin(np.radians(q.movement_axis_degrees(context)))
    return sine


def move_axis_cos(context: FeatureContext) -> FloatArray:
    """30. Cosine of the movement-implied spin axis."""
    cosine: FloatArray = np.cos(np.radians(q.movement_axis_degrees(context)))
    return cosine


def spin_axis_sin(context: FeatureContext) -> FloatArray:
    """31. Sine of the measured spin axis (hand-mirrored; 2020 onward)."""
    sine: FloatArray = np.sin(np.radians(q.measured_axis_degrees(context)))
    return sine


def spin_axis_cos(context: FeatureContext) -> FloatArray:
    """32. Cosine of the measured spin axis (2020 onward)."""
    cosine: FloatArray = np.cos(np.radians(q.measured_axis_degrees(context)))
    return cosine


def transverse_rpm(context: FeatureContext) -> FloatArray:
    """33. Spin rate times the estimated spin efficiency (rpm)."""
    return context.column("release_spin_rate") * q.spin_efficiency(context)


def _capped_efficiency(context: FeatureContext) -> FloatArray:
    capped: FloatArray = np.minimum(q.spin_efficiency(context), 1.0)
    return capped


def gyro_rpm(context: FeatureContext) -> FloatArray:
    """34. ``spin × sqrt(1 - min(efficiency, 1)²)`` (rpm)."""
    gyro = np.sqrt(1.0 - _capped_efficiency(context) ** 2)
    rpm: FloatArray = context.column("release_spin_rate") * gyro
    return rpm


def gyro_angle(context: FeatureContext) -> FloatArray:
    """35. ``arccos(min(efficiency, 1))`` in degrees (0 = all transverse spin)."""
    angle: FloatArray = np.degrees(np.arccos(_capped_efficiency(context)))
    return angle


def move_per_spin(context: FeatureContext) -> FloatArray:
    """36. Total Statcast movement (ft) per transverse rpm."""
    rpm = transverse_rpm(context)
    total = norm(context.column("pfx_x"), context.column("pfx_z"))
    ratio: FloatArray = total / np.where(rpm > 0, rpm, np.nan)
    return ratio


def _type_codes(context: FeatureContext) -> IntArray:
    return group_codes([context.pitch_type])


def spin_over_velo(context: FeatureContext) -> FloatArray:
    """37. Spin rate minus its per-type linear expectation from release speed (rpm)."""
    speed = context.column("release_speed")[:, None]
    spin = context.column("release_spin_rate")
    return ols_residual(context, _type_codes(context), spin, speed)


def magnus_accel(context: FeatureContext) -> FloatArray:
    """38. Mid-flight acceleration perpendicular to the velocity, gravity removed (ft/s²)."""
    perpendicular, _, _ = q.magnus_acceleration(context)
    return perpendicular


def seam_break(context: FeatureContext) -> FloatArray:
    """39. Movement (ft) left unexplained by the measured spin axis, spin rate and speed.

    Per pitch type, each movement component is predicted linearly from ``spin·sin(axis)``,
    ``spin·cos(axis)`` and speed, fitted on training pitches with a measured axis (2021).
    The feature is the length of the two residuals.
    """
    axis = np.radians(q.measured_axis_degrees(context))
    spin = context.column("release_spin_rate")
    predictors = np.column_stack(
        [spin * np.sin(axis), spin * np.cos(axis), context.column("release_speed")]
    )
    moves = q.movement(context)
    inputs = np.column_stack([predictors, moves])

    def model(fit_at: IntArray, apply_at: IntArray) -> FloatArray:
        design = np.column_stack([np.ones(len(fit_at)), predictors[fit_at]])
        coefficients = np.linalg.lstsq(design, moves[fit_at], rcond=None)[0]
        applied = np.column_stack([np.ones(len(apply_at)), predictors[apply_at]])
        residual = moves[apply_at] - applied @ coefficients
        return norm(residual[:, 0], residual[:, 1])

    return by_group(context, _type_codes(context), inputs, model)
