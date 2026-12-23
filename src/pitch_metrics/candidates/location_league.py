"""Features 83-100: league targets, value maps and count, all fitted on training seasons.

In plain words: compares where a pitch went with where such pitches usually do well.

Every fit is cross-fitted by pitcher fold on training seasons and frozen afterwards
(see :mod:`~src.pitch_metrics.candidates.references`). Locations are in the batter frame.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.mixture import GaussianMixture

from src.core.config import get_logger
from src.features.umpire import EXPECTED_STRIKE_PARAMS, TAKEN_DESCRIPTIONS
from src.pitch_metrics.candidates.context import BoolArray, FeatureContext, FloatArray, IntArray
from src.pitch_metrics.candidates.kinematics import norm
from src.pitch_metrics.candidates.location_geometry import batter_x
from src.pitch_metrics.candidates.references import (
    by_group,
    cross_fitted,
    group_codes,
    group_mean,
    group_slices,
)

logger = get_logger(__name__)

MIXTURE_COMPONENTS: Final[int] = 3
MIXTURE_SAMPLE_ROWS: Final[int] = 40_000
MIXTURE_SEED: Final[int] = 17
GRID_STEP_FT: Final[float] = 0.1
GRID_X_FT: Final[tuple[float, float]] = (-3.0, 3.0)
GRID_Z_FT: Final[tuple[float, float]] = (-1.0, 6.0)
SMOOTHING_BINS: Final[float] = 2.0
"""Gaussian smoothing bandwidth of the maps, in grid bins (0.2 ft)."""
MAP_PSEUDO_COUNT: Final[float] = 5.0
"""Pitches at the group's overall rate mixed into every map cell."""


def location(context: FeatureContext) -> FloatArray:
    """``(n, 2)``: batter-frame ``x`` and stored ``plate_z``."""
    return np.column_stack([batter_x(context), context.column("plate_z")])


def _hand_keys(context: FeatureContext) -> list[pd.Series[str]]:
    same = pd.Series(context.same_hand).astype("object")
    return [context.pitch_type, context.stand, same]


def _count_keys(context: FeatureContext) -> list[pd.Series[str]]:
    balls = context.pitches["balls"].astype("object")
    strikes = context.pitches["strikes"].astype("object")
    return [*_hand_keys(context), balls, strikes]


def _type_centroid(context: FeatureContext) -> FloatArray:
    return group_mean(context, group_codes(_hand_keys(context)), location(context))


def _count_centroid(context: FeatureContext) -> FloatArray:
    """The count-specific target, or the type target where the count group is too small."""
    detailed = group_mean(context, group_codes(_count_keys(context)), location(context))
    return np.where(np.isnan(detailed), _type_centroid(context), detailed)


def _distance(points: FloatArray, centre: FloatArray) -> FloatArray:
    delta = points - centre
    return norm(delta[:, 0], delta[:, 1])


def type_target_dist(context: FeatureContext) -> FloatArray:
    """83. Distance (ft) from the league centroid for type × batter side × hand match."""
    return _distance(location(context), _type_centroid(context))


def count_target_dist(context: FeatureContext) -> FloatArray:
    """84. The same, also by count (falls back to 83's centroid for rare groups)."""
    return _distance(location(context), _count_centroid(context))


def _z_score(context: FeatureContext, axis: int) -> FloatArray:
    values = location(context)

    def model(fit_at: IntArray, apply_at: IntArray) -> FloatArray:
        column = values[fit_at, axis]
        score: FloatArray = (values[apply_at, axis] - column.mean()) / column.std(ddof=1)
        return score

    return by_group(context, group_codes(_hand_keys(context)), values, model)


def x_z_type(context: FeatureContext) -> FloatArray:
    """85. Side-to-side z-score against the type × side × hand-match distribution."""
    return _z_score(context, 0)


def z_z_type(context: FeatureContext) -> FloatArray:
    """86. Height z-score against the same distribution."""
    return _z_score(context, 1)


def grid_cells(points: FloatArray) -> tuple[IntArray, IntArray]:
    """Grid column and row of each ``(x, z)``; outside points go to the edge cells."""
    columns = round((GRID_X_FT[1] - GRID_X_FT[0]) / GRID_STEP_FT)
    rows = round((GRID_Z_FT[1] - GRID_Z_FT[0]) / GRID_STEP_FT)
    x = np.floor((np.nan_to_num(points[:, 0]) - GRID_X_FT[0]) / GRID_STEP_FT)
    z = np.floor((np.nan_to_num(points[:, 1]) - GRID_Z_FT[0]) / GRID_STEP_FT)
    return (
        np.clip(x, 0, columns - 1).astype("int64"),
        np.clip(z, 0, rows - 1).astype("int64"),
    )


def smoothed_grid(points: FloatArray, weights: FloatArray) -> FloatArray:
    """Gaussian-smoothed sum of ``weights`` per grid cell (mass beyond the grid is lost)."""
    columns = round((GRID_X_FT[1] - GRID_X_FT[0]) / GRID_STEP_FT)
    rows = round((GRID_Z_FT[1] - GRID_Z_FT[0]) / GRID_STEP_FT)
    x, z = grid_cells(points)
    totals = np.zeros((columns, rows))
    np.add.at(totals, (x, z), weights)
    smoothed: FloatArray = gaussian_filter(totals, SMOOTHING_BINS, mode="constant")
    return smoothed


def _type_side_codes(context: FeatureContext) -> IntArray:
    return group_codes([context.pitch_type, context.stand])


def location_density(context: FeatureContext) -> FloatArray:
    """87. Smoothed league pitch density (per ft²) at the spot, by type and batter side."""
    points = location(context)

    def model(fit_at: IntArray, apply_at: IntArray) -> FloatArray:
        grid = smoothed_grid(points[fit_at], np.ones(len(fit_at)))
        x, z = grid_cells(points[apply_at])
        density: FloatArray = grid[x, z] / (len(fit_at) * GRID_STEP_FT**2)
        finite = np.isfinite(points[apply_at]).all(axis=1)
        return np.where(finite, density, np.nan)

    return by_group(context, _type_side_codes(context), points, model)


def fit_mixture(points: FloatArray) -> GaussianMixture:
    """League target mixture from at most ``MIXTURE_SAMPLE_ROWS`` evenly spaced rows."""
    step = max(1, int(np.ceil(len(points) / MIXTURE_SAMPLE_ROWS)))
    mixture = GaussianMixture(
        n_components=MIXTURE_COMPONENTS,
        covariance_type="full",
        reg_covar=1e-4,
        max_iter=200,
        random_state=MIXTURE_SEED,
    )
    mixture.fit(points[::step])
    return mixture


def _mixture_values(context: FeatureContext) -> FloatArray:
    """``(n, 3)``: nearest-target distance, posterior-weighted distance, angle."""
    points = location(context)

    def model(fit_at: IntArray, apply_at: IntArray) -> FloatArray:
        mixture = fit_mixture(points[fit_at])
        applied = points[apply_at]
        out = np.full((len(apply_at), 3), np.nan)
        finite = np.isfinite(applied).all(axis=1)
        offsets = applied[finite][:, None, :] - mixture.means_[None, :, :]
        distances = np.sqrt((offsets**2).sum(axis=2))
        posterior = mixture.predict_proba(applied[finite])
        nearest = distances.argmin(axis=1)
        chosen = offsets[np.arange(len(nearest)), nearest]
        out[finite, 0] = distances.min(axis=1)
        out[finite, 1] = (posterior * distances).sum(axis=1)
        out[finite, 2] = np.degrees(np.arctan2(chosen[:, 1], chosen[:, 0]))
        return out

    codes = group_codes(_hand_keys(context))
    return by_group(context, codes, points, model, width=3)


def _mixture_column(context: FeatureContext, position: int) -> FloatArray:
    values = context.cached("mixtures", lambda: _mixture_values(context))
    column: FloatArray = values[:, position]
    return column


def nearest_target_dist(context: FeatureContext) -> FloatArray:
    """88. Distance (ft) to the nearest of the group's three league target centres."""
    return _mixture_column(context, 0).copy()


def intent_weighted_miss(context: FeatureContext) -> FloatArray:
    """89. Target distances weighted by each target's posterior probability (ft)."""
    return _mixture_column(context, 1).copy()


def miss_direction(context: FeatureContext) -> FloatArray:
    """90. Angle (degrees; 0 = away, 90 = above) from the nearest target to the pitch."""
    return _mixture_column(context, 2).copy()


def count_target_dz(context: FeatureContext) -> FloatArray:
    """91. Height above (+) or below (-) the count-specific target (ft)."""
    return context.column("plate_z") - _count_centroid(context)[:, 1]


def strike_inputs(context: FeatureContext) -> pd.DataFrame:
    """The umpire module's expected-strike inputs, computed from the raw columns."""
    height = context.column("sz_top") - context.column("sz_bot")
    height = np.where(height > 0, height, np.nan)
    return pd.DataFrame(
        {
            "plate_x": context.column("plate_x"),
            "zone_height": (context.column("plate_z") - context.column("sz_bot")) / height,
            "right_handed_batter": (context.stand.to_numpy() == "R").astype("int64"),
            "right_handed_pitcher": (context.throws.to_numpy() == "R").astype("int64"),
            "balls": context.pitches["balls"].to_numpy(dtype="int64"),
            "strikes": context.pitches["strikes"].to_numpy(dtype="int64"),
        }
    )


def called_strike_prob(context: FeatureContext) -> FloatArray:
    """92. Chance a take here is called a strike (umpire recipe, cross-fitted).

    The recipe has no umpire input. Training takes of the apply fold are held out.
    """

    def compute() -> FloatArray:
        inputs = strike_inputs(context)
        complete = inputs[["plate_x", "zone_height"]].notna().all(axis=1).to_numpy()
        taken = context.description.isin(TAKEN_DESCRIPTIONS).to_numpy(dtype=bool)
        strike = (context.description == "called_strike").to_numpy().astype("int64")

        def fit_apply(fit_rows: BoolArray, apply_rows: BoolArray) -> FloatArray:
            usable = fit_rows & taken & complete
            model = EXPECTED_STRIKE_PARAMS.classifier(n_jobs=context.n_jobs)
            model.fit(inputs[usable], strike[usable])
            out = np.full(int(apply_rows.sum()), np.nan)
            rows = complete[apply_rows]
            out[rows] = model.predict_proba(inputs[apply_rows][rows])[:, 1]
            return out

        return cross_fitted(context, fit_apply)

    return context.cached("called_strike_prob", compute)


def value_map(context: FeatureContext, numerator: FloatArray, denominator: BoolArray) -> FloatArray:
    """Smoothed mean of ``numerator`` over ``denominator`` pitches near each spot.

    By type and batter side. Each cell mixes ``MAP_PSEUDO_COUNT`` pitches at the group's
    overall mean into the smoothed counts. Groups need ``MIN_GROUP_ROWS`` such pitches.
    """
    points = location(context)
    codes = _type_side_codes(context)
    usable = denominator & np.isfinite(numerator)

    def fit_apply(fit_rows: BoolArray, apply_rows: BoolArray) -> FloatArray:
        out = np.full(len(context), np.nan)
        for fit_at, apply_at in group_slices(codes, fit_rows & usable, apply_rows, points):
            totals = smoothed_grid(points[fit_at], numerator[fit_at])
            counts = smoothed_grid(points[fit_at], np.ones(len(fit_at)))
            overall = numerator[fit_at].mean()
            x, z = grid_cells(points[apply_at])
            estimate = (totals[x, z] + MAP_PSEUDO_COUNT * overall) / (
                counts[x, z] + MAP_PSEUDO_COUNT
            )
            finite = np.isfinite(points[apply_at]).all(axis=1)
            out[apply_at] = np.where(finite, estimate, np.nan)
        selected: FloatArray = out[apply_rows]
        return selected

    return cross_fitted(context, fit_apply)


def _swing(context: FeatureContext) -> BoolArray:
    return context.outcome("whiff") | context.outcome("foul") | context.outcome("in_play")


def whiff_map(context: FeatureContext) -> FloatArray:
    """93. Smoothed league whiffs per swing at the spot."""
    whiff = context.outcome("whiff").astype("float64")
    return value_map(context, whiff, _swing(context))


def swing_map(context: FeatureContext) -> FloatArray:
    """94. Smoothed league swing rate at the spot."""
    swing = _swing(context).astype("float64")
    return value_map(context, swing, np.ones(len(context), dtype=bool))


def contact_map(context: FeatureContext) -> FloatArray:
    """95. Smoothed league expected wOBA on balls in play at the spot."""
    xwoba = context.column("estimated_woba_using_speedangle")
    return value_map(context, xwoba, context.outcome("in_play"))


def value_map_runs(context: FeatureContext) -> FloatArray:
    """96. Smoothed league run value per pitch at the spot (batting team's view)."""
    runs = context.column("delta_run_exp")
    return value_map(context, runs, np.ones(len(context), dtype=bool))


def foul_map(context: FeatureContext) -> FloatArray:
    """97. Smoothed league fouls per swing at the spot."""
    foul = context.outcome("foul").astype("float64")
    return value_map(context, foul, _swing(context))


def count_group(context: FeatureContext) -> FloatArray:
    """98. +1 pitcher ahead (more strikes than balls), 0 even, -1 behind."""
    balls = context.pitches["balls"].to_numpy(dtype="float64")
    strikes = context.pitches["strikes"].to_numpy(dtype="float64")
    group: FloatArray = np.sign(strikes - balls)
    return group


def call_stakes(context: FeatureContext) -> FloatArray:
    """99. League run value of a ball minus that of a called strike, in this count."""

    def compute() -> FloatArray:
        codes = group_codes(
            [context.pitches["balls"].astype("object"), context.pitches["strikes"].astype("object")]
        )
        runs = context.column("delta_run_exp")
        ball = context.outcome("ball")
        called = context.outcome("called_strike")

        def fit_apply(fit_rows: BoolArray, apply_rows: BoolArray) -> FloatArray:
            usable = fit_rows & np.isfinite(runs)
            means = [
                pd.Series(runs[usable & kind]).groupby(codes[usable & kind]).mean()
                for kind in (ball, called)
            ]
            stakes = means[0] - means[1]
            out: FloatArray = pd.Series(codes[apply_rows]).map(stakes).to_numpy(dtype="float64")
            return out

        return cross_fitted(context, fit_apply)

    return context.cached("call_stakes", compute)


def strike_prob_x_stakes(context: FeatureContext) -> FloatArray:
    """100. ``called_strike_prob × call_stakes``."""
    return called_strike_prob(context) * call_stakes(context)
