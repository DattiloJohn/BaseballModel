"""Reliability tables and the Brier-score decomposition for home-win probabilities.

``sklearn.calibration.calibration_curve`` returns only the bin means: it drops the
per-bin counts and silently omits empty bins. Predicted win probabilities pile up near
0.5, so an eye-catching gap at 0.8 often rests on a handful of games; these tables keep
the counts and a binomial standard error so real miscalibration can be told apart from
small-sample noise. :func:`calibration_slope_intercept` summarises calibration in two
numbers (1 and 0 when calibrated).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict
from sklearn.linear_model import LogisticRegression

from src.modeling.run_models import Features, ProbabilityModel, home_win_probability

BinStrategy = Literal["quantile", "uniform"]
ProbabilitySource: TypeAlias = "ArrayLike | Mapping[str, ArrayLike | ProbabilityModel]"
"""A bare probability array, ``{name: probabilities}`` or ``{name: fitted model}``."""
UNNAMED_MODEL: Final[str] = "model"
NORMAL_97_5: Final[float] = 1.959963984540054
"""The standard normal's 97.5% point: a 95% interval is ``2 * NORMAL_97_5`` standard errors."""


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
        if len(edges) == 1:  # every probability equal: one bin holding them all
            return np.repeat(edges, 2)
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


class CalibrationLine(BaseModel):
    """Logistic recalibration ``logit(P(y=1)) = intercept + slope * logit(p)``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    slope: float
    """< 1: predictions too extreme (overconfident); > 1: too timid."""
    intercept: float
    """> 0: home wins under-predicted overall; < 0: over-predicted."""


def calibration_slope_intercept(labels: ArrayLike, probabilities: ArrayLike) -> CalibrationLine:
    """Fit the calibration line by unpenalised logistic regression on the predicted log-odds.

    Probabilities are clipped to ``[1e-6, 1 - 1e-6]`` so certain predictions stay finite.
    """
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    log_odds = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    fitted = LogisticRegression(penalty=None).fit(log_odds, np.asarray(labels))
    return CalibrationLine(slope=float(fitted.coef_[0][0]), intercept=float(fitted.intercept_[0]))


class PairedBrierComparison(BaseModel):
    """Candidate-minus-baseline Brier on identical games (negative = candidate better)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games: int
    mean_difference: float
    ci_low: float
    ci_high: float
    """Bootstrap interval of the mean difference, resampling whole game dates."""
    season_differences: dict[int, float]
    seasons_improved: int

    def meets_adoption_rule(
        self, min_seasons_share: float = 6 / 7, min_gain: float = 0.0003
    ) -> bool:
        """Whether the pre-registered adoption rule holds.

        The interval excludes 0, or nearly every season improves and the mean gain is at
        least ``min_gain``.
        """
        seasons = len(self.season_differences)
        consistent = self.seasons_improved >= min_seasons_share * seasons
        return self.ci_high < 0 or (consistent and self.mean_difference <= -min_gain)

    def z_score(self, spread: float = 1.0) -> float:
        """The mean difference in standard errors, the error inflated by ``spread``.

        The standard error is read off the 95% bootstrap interval (its width / 3.92), as the
        power calculator measured it; ``spread`` is the measured spread of this z under pure
        noise (README §9 item 31). Negative is better; a zero-width interval gives ±inf (or 0).
        """
        error = (self.ci_high - self.ci_low) / (2 * NORMAL_97_5) * spread
        if error > 0:
            return self.mean_difference / error
        return float(np.sign(self.mean_difference)) * float("inf") if self.mean_difference else 0.0


def calendar_day_codes(dates: ArrayLike) -> NDArray[np.int64]:
    """Integer code of the calendar day of each game.

    First-pitch times are reduced to the Eastern calendar date, so the two games of a doubleheader
    share a day and an evening game belongs to the day it was played. Plain dates pass through.
    """
    stamps = pd.Series(np.asarray(dates)).reset_index(drop=True)
    stamps = pd.to_datetime(stamps)
    if isinstance(stamps.dtype, pd.DatetimeTZDtype):
        stamps = stamps.dt.tz_convert("America/New_York").dt.tz_localize(None)
    codes, _ = pd.factorize(stamps.dt.normalize())
    return codes.astype(np.int64)


def paired_brier_difference(
    labels: ArrayLike,
    baseline: ArrayLike,
    candidate: ArrayLike,
    dates: ArrayLike,
    seasons: ArrayLike,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> PairedBrierComparison:
    """Compare two sets of probabilities on the same games.

    Games on one calendar day share conditions (and doubleheaders share teams), so the bootstrap
    resamples calendar days, not games and not first-pitch times.
    """
    outcome = np.asarray(labels, dtype=float)
    difference = (np.asarray(candidate, dtype=float) - outcome) ** 2 - (
        np.asarray(baseline, dtype=float) - outcome
    ) ** 2
    date_codes = calendar_day_codes(dates)
    date_sums = np.bincount(date_codes, weights=difference)
    date_counts = np.bincount(date_codes).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(date_sums), size=(n_resamples, len(date_sums)))
    resampled = date_sums[draws].sum(axis=1) / date_counts[draws].sum(axis=1)
    tail = (1 - confidence) / 2
    by_season = pd.Series(difference).groupby(np.asarray(seasons)).mean()
    return PairedBrierComparison(
        games=len(difference),
        mean_difference=float(difference.mean()),
        ci_low=float(np.quantile(resampled, tail)),
        ci_high=float(np.quantile(resampled, 1 - tail)),
        season_differences={int(season): float(value) for season, value in by_season.items()},
        seasons_improved=int((by_season < 0).sum()),
    )
