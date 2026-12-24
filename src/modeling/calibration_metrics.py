"""Whether the model's win chances match what really happened.

In plain words: when the model says 60%, the home team should win about 60 times in 100. The
checks themselves are shared code (:mod:`sports_core.calibration`); this file lets them take a
fitted model directly, by asking it for its win chances first.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sports_core import calibration
from sports_core.calibration import (
    NORMAL_97_5,
    BinStrategy,
    CalibrationBin,
    CalibrationLine,
    CalibrationSummary,
    PairedBrierComparison,
    calendar_day_codes,
    calibration_slope_intercept,
    paired_brier_difference,
    paired_loss_difference,
)

from src.modeling.run_models import Features, ProbabilityModel, home_win_probability

__all__ = [
    "NORMAL_97_5",
    "UNNAMED_MODEL",
    "BinStrategy",
    "CalibrationBin",
    "CalibrationLine",
    "CalibrationSummary",
    "PairedBrierComparison",
    "ProbabilitySource",
    "calendar_day_codes",
    "calibration_slope_intercept",
    "calibration_summary",
    "calibration_table",
    "paired_brier_difference",
    "paired_loss_difference",
    "paired_squared_error_difference",
    "probability_columns",
]

ProbabilitySource: TypeAlias = "ArrayLike | Mapping[str, ArrayLike | ProbabilityModel]"
"""A bare probability array, ``{name: probabilities}`` or ``{name: fitted model}``."""
UNNAMED_MODEL: Final[str] = "model"


def probability_columns(
    probabilities: ProbabilitySource, features: Features | None = None
) -> dict[str, NDArray[np.float64]]:
    """Normalise ``probabilities`` to ``{name: 1-D home-win probabilities}``.

    Raises:
        ValueError: If a fitted model is given without ``features``.
    """
    if not isinstance(probabilities, Mapping):
        return {UNNAMED_MODEL: np.asarray(probabilities, dtype=np.float64).ravel()}
    columns: dict[str, NDArray[np.float64]] = {}
    for name, source in probabilities.items():
        if isinstance(source, ProbabilityModel):
            if features is None:
                raise ValueError(f"{name!r} is a model, so `features` must be supplied")
            columns[name] = home_win_probability(source, features)
        else:
            columns[name] = np.asarray(source, dtype=np.float64).ravel()
    return columns


def calibration_table(
    y_true: ArrayLike,
    probabilities: ProbabilitySource,
    features: Features | None = None,
    n_bins: int = 10,
    strategy: BinStrategy = "quantile",
) -> pd.DataFrame:
    """:func:`sports_core.calibration.calibration_table`, for probabilities or fitted models."""
    columns = probability_columns(probabilities, features)
    return calibration.calibration_table(y_true, columns, n_bins, strategy)


def calibration_summary(
    y_true: ArrayLike,
    probabilities: ProbabilitySource,
    features: Features | None = None,
    n_bins: int = 10,
    strategy: BinStrategy = "quantile",
) -> pd.DataFrame:
    """:func:`sports_core.calibration.calibration_summary`, for probabilities or fitted models."""
    columns = probability_columns(probabilities, features)
    return calibration.calibration_summary(y_true, columns, n_bins, strategy)


def paired_squared_error_difference(
    actual: ArrayLike,
    baseline: ArrayLike,
    candidate: ArrayLike,
    dates: ArrayLike,
    seasons: ArrayLike,
) -> PairedBrierComparison:
    """Candidate minus baseline squared error per game, with a calendar-day bootstrap interval.

    :func:`paired_brier_difference` applied to expected values:
    the Brier score is the squared error of a probability, so the same code compares runs,
    margins or strikeouts. Negative means the candidate's means are closer.
    """
    return paired_brier_difference(actual, baseline, candidate, dates, seasons)
