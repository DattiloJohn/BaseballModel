"""Reliability tables and the Brier-score decomposition for home-win probabilities.

``sklearn.calibration.calibration_curve`` returns only the bin means: it drops the
per-bin counts and silently omits empty bins. Predicted win probabilities pile up near
0.5, so an eye-catching gap at 0.8 often rests on a handful of games; these tables keep
the counts and a binomial standard error so real miscalibration can be told apart from
small-sample noise.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict

from src.run_models import Features, ProbabilityModel, home_win_probability

BinStrategy = Literal["quantile", "uniform"]
ProbabilitySource: TypeAlias = "ArrayLike | Mapping[str, ArrayLike | ProbabilityModel]"
"""A bare probability array, ``{name: probabilities}`` or ``{name: fitted model}``."""
UNNAMED_MODEL: Final[str] = "model"


class CalibrationBin(BaseModel):
    """One probability bin of a reliability curve."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    model: str
    bin: int
    bin_lo: float
    bin_hi: float
    n: int
    share: float
    """Share of all rows in this bin."""
    mean_pred: float
    frac_pos: float
    gap: float
    """``frac_pos - mean_pred``."""
    se: float
    """Binomial standard error of ``frac_pos``."""
    gap_sigma: float
    """Gap in standard errors (``NaN`` when the SE is 0); ``|gap_sigma| > 2`` is notable."""


class CalibrationSummary(BaseModel):
    """Brier score, its Murphy decomposition, ECE and MCE for one model."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    model: str
    brier: float
    reliability: float
    """Count-weighted squared distance from the diagonal; what calibration fixes."""
    resolution: float
    """Count-weighted squared distance of the bins from the base rate; discrimination."""
    uncertainty: float
    """``base_rate * (1 - base_rate)``, the irreducible floor."""
    ece: float
    mce: float
    base_rate: float
    n_bins_used: int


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


def _bin_edges(
    probabilities: NDArray[np.float64], bin_count: int, strategy: BinStrategy
) -> NDArray[np.float64]:
    if strategy == "quantile":
        edges: NDArray[np.float64] = np.unique(
            np.quantile(probabilities, np.linspace(0, 1, bin_count + 1))
        )
        return edges
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, bin_count + 1).astype(np.float64)
    raise ValueError("strategy must be 'quantile' or 'uniform'")


def _model_bins(
    name: str,
    probabilities: NDArray[np.float64],
    outcomes: NDArray[np.float64],
    edges: NDArray[np.float64],
) -> list[CalibrationBin]:
    # right-closed bins; clipping puts the minimum value in bin 0
    bin_index = np.clip(np.searchsorted(edges, probabilities, side="left") - 1, 0, len(edges) - 2)
    bins: list[CalibrationBin] = []
    for bin_number in range(len(edges) - 1):
        in_bin = bin_index == bin_number
        count = int(in_bin.sum())
        if count == 0:
            continue
        fraction_positive = float(outcomes[in_bin].mean())
        mean_prediction = float(probabilities[in_bin].mean())
        standard_error = float(
            np.sqrt(max(fraction_positive * (1 - fraction_positive), 0.0) / count)
        )
        gap = fraction_positive - mean_prediction
        bins.append(
            CalibrationBin(
                model=name,
                bin=bin_number,
                bin_lo=float(edges[bin_number]),
                bin_hi=float(edges[bin_number + 1]),
                n=count,
                share=count / len(outcomes),
                mean_pred=mean_prediction,
                frac_pos=fraction_positive,
                gap=gap,
                se=standard_error,
                gap_sigma=gap / standard_error if standard_error > 0 else float("nan"),
            )
        )
    return bins


def calibration_table(
    y_true: ArrayLike,
    probabilities: ProbabilitySource,
    features: Features | None = None,
    n_bins: int = 10,
    strategy: BinStrategy = "quantile",
) -> pd.DataFrame:
    """Reliability curve as a tidy frame, one :class:`CalibrationBin` row per non-empty bin.

    Args:
        y_true: Outcomes (0/1).
        probabilities: Arrays or fitted models (see :data:`ProbabilitySource`).
        features: Required only when ``probabilities`` holds fitted models.
        n_bins: Bins per model.
        strategy: ``quantile`` puts equal counts in each bin, so every row is equally
            trustworthy (right for tightly clustered predictions); ``uniform`` cuts
            [0, 1] into equal widths, the usual reliability-diagram axis.

    Raises:
        ValueError: If a model's probabilities do not align with ``y_true``.
    """
    outcomes = np.asarray(y_true, dtype=np.float64).ravel()
    rows: list[CalibrationBin] = []
    for name, model_probabilities in probability_columns(probabilities, features).items():
        if len(model_probabilities) != len(outcomes):
            raise ValueError(
                f"{name!r}: {len(model_probabilities)} probabilities vs {len(outcomes)} labels"
            )
        edges = _bin_edges(model_probabilities, n_bins, strategy)
        rows.extend(_model_bins(name, model_probabilities, outcomes, edges))
    return pd.DataFrame([row.model_dump() for row in rows])


def calibration_summary(
    y_true: ArrayLike,
    probabilities: ProbabilitySource,
    features: Features | None = None,
    n_bins: int = 10,
    strategy: BinStrategy = "quantile",
) -> pd.DataFrame:
    """One :class:`CalibrationSummary` row per model, sorted by Brier score.

    ``Brier = reliability - resolution + uncertainty`` separates the two things a
    calibration curve shows at once. A well-calibrated model with near-zero resolution
    scores almost exactly the base-rate Brier while looking perfect on a reliability
    diagram. ``ece`` is the count-weighted mean |gap|; ``mce`` the worst bin.
    """
    table = calibration_table(
        y_true, probabilities, features=features, n_bins=n_bins, strategy=strategy
    )
    outcomes = np.asarray(y_true, dtype=np.float64).ravel()
    base_rate = float(outcomes.mean())
    columns = probability_columns(probabilities, features)
    summaries: list[CalibrationSummary] = []
    for name, model_bins in table.groupby("model", sort=False):
        bin_weights = model_bins["n"] / model_bins["n"].sum()
        model_name = str(name)
        summaries.append(
            CalibrationSummary(
                model=model_name,
                brier=float(np.mean((columns[model_name] - outcomes) ** 2)),
                reliability=float(
                    (bin_weights * (model_bins["mean_pred"] - model_bins["frac_pos"]) ** 2).sum()
                ),
                resolution=float((bin_weights * (model_bins["frac_pos"] - base_rate) ** 2).sum()),
                uncertainty=base_rate * (1 - base_rate),
                ece=float((bin_weights * model_bins["gap"].abs()).sum()),
                mce=float(model_bins["gap"].abs().max()),
                base_rate=base_rate,
                n_bins_used=len(model_bins),
            )
        )
    frame = pd.DataFrame([summary.model_dump() for summary in summaries])
    return frame.sort_values("brier").reset_index(drop=True)
