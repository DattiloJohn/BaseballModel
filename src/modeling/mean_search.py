"""The parts of a regression model search that do not depend on what is predicted.

In plain words: shared steps for finding the best model that predicts a number, such as total runs.

The totals search (:mod:`src.totals.total_models`, which the strikeout model also runs) and the
spread search (:mod:`src.spreads.spread_models`) differ in their registries, in how they keep a
mean in range and in the distribution they fit around it. The rest is the same and lives here:
the hyper-parameter search of every family, the squared-error scores, and the choice between a
fitted model's own mean and a straight-line correction of it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import Any, Final, Protocol, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from tqdm import tqdm  # type: ignore[import-untyped]  # no stubs installed

from src.modeling.calibration_metrics import PairedBrierComparison, paired_brier_difference
from src.modeling.run_models import Features, ModelSpec, make_search, search_fit_count

SCORING: Final[str] = "neg_mean_squared_error"
"""What every family's search maximises: squared error of the predicted mean."""
RECALIBRATION_METHODS: Final[tuple[str, ...]] = ("identity", "linear")
"""The corrections a fitted model's mean can get; on a tie the first (no correction) wins."""

Search: TypeAlias = GridSearchCV | RandomizedSearchCV


class Predictor(Protocol):
    """Anything with a fitted ``predict``."""

    def predict(self, features: Features) -> NDArray[np.float64]:
        """One predicted mean per row."""
        ...


def squared_error(actual: ArrayLike, means: ArrayLike) -> float:
    """Mean squared error of ``means`` as predictions of ``actual``."""
    return float(
        np.mean((np.asarray(means, dtype=np.float64) - np.asarray(actual, dtype=np.float64)) ** 2)
    )


def paired_squared_error_difference(
    actual: ArrayLike,
    baseline: ArrayLike,
    candidate: ArrayLike,
    dates: ArrayLike,
    seasons: ArrayLike,
) -> PairedBrierComparison:
    """Candidate minus baseline squared error per game, with a calendar-day bootstrap interval.

    :func:`src.modeling.calibration_metrics.paired_brier_difference` applied to expected values:
    the Brier score is the squared error of a probability, so the same code compares runs,
    margins or strikeouts. Negative means the candidate's means are closer.
    """
    return paired_brier_difference(actual, baseline, candidate, dates, seasons)


def search_regressors(
    registry: Mapping[str, ModelSpec],
    x_fit: Features,
    y_fit: ArrayLike,
    cv: TimeSeriesSplit,
    show_progress: bool = False,
) -> dict[str, Search]:
    """Fit every family's hyper-parameter search on the fit slice, scored by squared error."""
    searches: dict[str, Search] = {}
    progress = tqdm(registry.items(), total=len(registry), unit="model", disable=not show_progress)
    for name, spec in progress:
        progress.set_postfix_str(f"searching {name} ({search_fit_count(spec, cv)} fits)")
        search = make_search(spec, cv, scoring=SCORING)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            search.fit(x_fit, y_fit)
        searches[name] = search
    return searches


def fitted_line(means: ArrayLike, actual: ArrayLike) -> tuple[float, float] | None:
    """Intercept and slope of the least-squares line from ``means`` to ``actual``.

    None when every mean is the same, so there is no line to fit.
    """
    raw = np.asarray(means, dtype=np.float64)
    if np.ptp(raw) == 0:
        return None
    slope, intercept = np.polyfit(raw, np.asarray(actual, dtype=np.float64), 1)
    return float(intercept), float(slope)


def choose_recalibration[Model: Predictor](
    searches: Mapping[str, Search],
    identity: Callable[[Any], Model],
    linear: Callable[[Any], Model],
    x_sel: Features,
    y_sel: ArrayLike,
) -> tuple[dict[str, Model], dict[str, str]]:
    """Keep each best estimator's better correction (identity or linear) on the selection slice.

    Args:
        searches: Each family's fitted search.
        identity: Wraps a fitted estimator without a correction.
        linear: Wraps it with the straight-line correction fitted on the calibration slice.
        x_sel: The selection slice's features.
        y_sel: Its actual values.

    Returns:
        Each family's chosen model, and the name of the correction it got.
    """
    models: dict[str, Model] = {}
    methods: dict[str, str] = {}
    for name, search in searches.items():
        candidates = {
            "identity": identity(search.best_estimator_),
            "linear": linear(search.best_estimator_),
        }
        errors = {
            method: squared_error(y_sel, model.predict(x_sel))
            for method, model in candidates.items()
        }
        chosen = min(RECALIBRATION_METHODS, key=lambda method: errors[method])
        models[name], methods[name] = candidates[chosen], chosen
    return models, methods
