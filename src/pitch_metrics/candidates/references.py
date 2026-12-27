"""League references fitted on training seasons and applied without self-influence.

In plain words: works out what a typical league pitch looks like, for comparison.

A pitch of the training seasons gets a reference fitted on the *other* pitcher folds, so none
of its pitcher's pitches contribute. Later seasons get the reference fitted on every training
pitch, so appending a season never changes an earlier value.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.pitch_metrics.candidates.context import FOLDS, BoolArray, FeatureContext, FloatArray

MIN_GROUP_ROWS: Final[int] = 200
"""Fewest training pitches a group needs for a fit; smaller groups give ``NaN``."""

FitApply = Callable[[BoolArray, BoolArray], FloatArray]
"""``(fit_rows, apply_rows) -> values``; ``values`` has one row per true ``apply_rows``."""


def cross_fitted(context: FeatureContext, fit_apply: FitApply, width: int = 1) -> FloatArray:
    """Run ``fit_apply`` fold by fold and once for the seasons after training.

    Args:
        context: The pitches.
        fit_apply: Fits on its first mask and returns values for its second.
        width: Values per pitch.

    Returns:
        ``(n,)`` values, or ``(n, width)`` when ``width > 1``.
    """
    values = np.full((len(context), width), np.nan)
    trained = context.season <= GRADER_LAST_TRAINING_SEASON
    partitions = [
        (context.training & (context.fold != fold), trained & (context.fold == fold))
        for fold in range(FOLDS)
    ]
    partitions.append((context.training, ~trained))
    for fit_rows, apply_rows in partitions:
        if apply_rows.any():
            values[apply_rows] = fit_apply(fit_rows, apply_rows).reshape(-1, width)
    return values[:, 0] if width == 1 else values


def group_codes(keys: Sequence[pd.Series[str]]) -> NDArray[np.int64]:
    """One integer per combination of ``keys``; ``-1`` where any key is missing."""
    frame = pd.concat([key.reset_index(drop=True) for key in keys], axis=1, ignore_index=True)
    codes = frame.groupby(list(frame.columns), sort=True, dropna=True).ngroup()
    return codes.fillna(-1).to_numpy(dtype="int64")


def type_codes(context: FeatureContext) -> NDArray[np.int64]:
    """One integer per pitch type; ``-1`` where it is missing."""
    return group_codes([context.pitch_type])


def _finite_rows(matrix: FloatArray) -> BoolArray:
    finite: BoolArray = np.asarray(np.isfinite(matrix).all(axis=1), dtype=bool)
    return finite


def _positions_by_code(
    codes: NDArray[np.int64], positions: NDArray[np.int64]
) -> dict[int, NDArray[np.int64]]:
    """``positions`` split by their group code, codes ascending."""
    ordered = positions[np.argsort(codes[positions], kind="stable")]
    values, starts = np.unique(codes[ordered], return_index=True)
    return {
        int(value): group
        for value, group in zip(values, np.split(ordered, starts[1:]), strict=False)
    }


def group_slices(
    codes: NDArray[np.int64], fit_rows: BoolArray, apply_rows: BoolArray, inputs: FloatArray
) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Per group with enough complete training rows: (fit positions, apply positions).

    Positions index the full frame. Apply positions keep rows with missing inputs.
    """
    complete: BoolArray = np.logical_and(_finite_rows(inputs), codes >= 0)
    usable: BoolArray = np.asarray(fit_rows & complete, dtype=bool)
    fit_positions = _positions_by_code(codes, np.flatnonzero(usable))
    wanted = _positions_by_code(codes, np.flatnonzero(apply_rows & (codes >= 0)))
    return [
        (positions, wanted[code])
        for code, positions in fit_positions.items()
        if len(positions) >= MIN_GROUP_ROWS and code in wanted
    ]


GroupModel = Callable[[NDArray[np.int64], NDArray[np.int64]], FloatArray]


def by_group(
    context: FeatureContext,
    codes: NDArray[np.int64],
    inputs: FloatArray,
    model: GroupModel,
    width: int = 1,
) -> FloatArray:
    """Cross-fit ``model(fit_positions, apply_positions)`` separately in every group."""

    def fit_apply(fit_rows: BoolArray, apply_rows: BoolArray) -> FloatArray:
        out = np.full((len(context), width), np.nan)
        for fit_at, apply_at in group_slices(codes, fit_rows, apply_rows, inputs):
            out[apply_at] = model(fit_at, apply_at).reshape(-1, width)
        selected: FloatArray = out[apply_rows]
        return selected

    return cross_fitted(context, fit_apply, width)


def group_mean(context: FeatureContext, codes: NDArray[np.int64], values: FloatArray) -> FloatArray:
    """Each pitch's league mean of the ``(n, k)`` ``values`` in its group."""
    width = values.shape[1]

    def model(fit_at: NDArray[np.int64], apply_at: NDArray[np.int64]) -> FloatArray:
        return np.tile(values[fit_at].mean(axis=0), (len(apply_at), 1))

    return by_group(context, codes, values, model, width)


def ols_residual(
    context: FeatureContext,
    codes: NDArray[np.int64],
    target: FloatArray,
    predictors: FloatArray,
    width: int = 1,
) -> FloatArray:
    """``target`` (``width`` columns) minus its per-group least-squares fit on ``predictors``."""
    inputs = np.column_stack([predictors, target])

    def model(fit_at: NDArray[np.int64], apply_at: NDArray[np.int64]) -> FloatArray:
        design = np.column_stack([np.ones(len(fit_at)), predictors[fit_at]])
        coefficients = np.linalg.lstsq(design, target[fit_at], rcond=None)[0]
        applied = np.column_stack([np.ones(len(apply_at)), predictors[apply_at]])
        residual: FloatArray = target[apply_at] - applied @ coefficients
        return residual

    return by_group(context, codes, inputs, model, width)


def mahalanobis(
    context: FeatureContext, codes: NDArray[np.int64], values: FloatArray
) -> FloatArray:
    """Mahalanobis distance of each ``(n, k)`` row from its group's training mean."""

    def model(fit_at: NDArray[np.int64], apply_at: NDArray[np.int64]) -> FloatArray:
        mean = values[fit_at].mean(axis=0)
        inverse = np.linalg.inv(np.cov(values[fit_at], rowvar=False))
        delta = values[apply_at] - mean
        distance: FloatArray = np.sqrt(np.einsum("ij,jk,ik->i", delta, inverse, delta))
        return distance

    return by_group(context, codes, values, model)
