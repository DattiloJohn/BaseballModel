"""Run margin of an MLB game: model search, the margin distribution and walk-forward evaluation.

In plain words: trains and tests the model that predicts by how many runs the home team wins or
loses.

The totals twin (:mod:`src.totals.total_models`) predicts how many runs both teams score; this
module predicts the home team's **margin** (home minus away runs) and is scored, like the
totals, by mean squared error of the expected value. A run line also needs the chance the margin
clears a line (home -1.5 covers on a margin of 2 or more), so every model carries a distribution
of the margin around its mean.

The distribution is an **ordered logit** in the predicted mean (:class:`MarginDistribution`):
``P(margin <= k) = sigmoid(cut_k - slope * mean)`` for each margin ``k`` from -10 to 10 except 0
(a regulation game never ends level; margins beyond 10 are lumped into the end categories). Its
cut points are free, which a symmetric distribution such as the Skellam would not allow: home
wins end at +1 far more often than home losses end at -1 (16.8% against 11.1% of games), because
a home team leading after the top of the ninth does not bat and a walk-off stops at the winning
run. The slope and the cut points are fitted on held-out rows, as the totals' negative-binomial
size is; the chance of a home win is ``P(margin >= 1)``, so the model gives a home-win
probability too.

:func:`run_spread_models` mirrors :func:`src.totals.total_models.run_total_models` step by step
(fit / calibration / selection slices, a search per family scored by squared error, identity or
straight-line recalibration, a blend of the boosters weighted on the calibration slice,
shrinkage toward the training mean, the distribution fitted on the calibration and selection
slices, the winner chosen on the selection slice). :func:`walk_forward_spreads` is the
season-by-season estimate with a fixed preset (:func:`build_spread_ensemble`). Every split is
positional, so rows must be in time order.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Final, NamedTuple, TypeAlias

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sports_core.model_lists import ModelSpec, margin_models, specs_fingerprint
from sports_core.model_search import (
    MeanEnsemble,
    MeanSearch,
    MeanTypes,
    RecalibratedMean,
    ShrunkMean,
    optimize_ensemble_weights,
    recalibrate,
    search_means,
)
from sports_core.model_search import MeanModel as MeanModel
from sports_core.model_search import squared_error as squared_error
from xgboost import XGBRegressor

from src.core.config import get_logger
from src.modeling import store_common
from src.modeling.calibration_metrics import (
    paired_squared_error_difference as paired_squared_error_difference,
)
from src.modeling.model_runs import environment, input_hash
from src.modeling.model_store import SEARCHES_DIR
from src.modeling.run_models import (
    CALIBRATION_FRACTION,
    N_JOBS,
    SEARCH_SETTINGS,
    SEED,
    Features,
    concat_folds,
    fold_slices,
    season_folds,
)

logger = get_logger(__name__)

Margins: TypeAlias = "pd.Series[int]"
Means: TypeAlias = NDArray[np.float64]


MARGIN_LIMIT: Final[int] = 10
"""Margins beyond this many runs either way share the end category of the distribution."""
SUPPORT: Final[tuple[int, ...]] = tuple(
    margin for margin in range(-MARGIN_LIMIT, MARGIN_LIMIT + 1) if margin != 0
)
"""The margins the distribution gives a chance to, in order (no 0: a game never ends level)."""
SPREAD_SEARCH_PREFIX: Final[str] = "spread_search_"
"""File-name prefix of saved spread searches, so they never mix with the other searches."""


# ---------------------------------------------------------------------------
# The margin distribution
# ---------------------------------------------------------------------------
def _category(margins: ArrayLike) -> NDArray[np.int64]:
    """Each margin's position in :data:`SUPPORT` (beyond the limit: the end category).

    Raises:
        ValueError: If a margin is 0 or not a whole number.
    """
    values = np.asarray(margins, dtype=np.float64)
    if not np.all(np.isfinite(values)) or not np.allclose(values, np.round(values)):
        raise ValueError("every margin must be a whole number")
    if (values == 0).any():
        raise ValueError("a margin of 0 is not a result: regulation games never end level")
    clipped = np.clip(values, -MARGIN_LIMIT, MARGIN_LIMIT)
    # SUPPORT skips 0, so positive margins sit one place lower than margin + limit
    index = np.where(clipped < 0, clipped + MARGIN_LIMIT, clipped + MARGIN_LIMIT - 1)
    return index.astype(np.int64)


class MarginDistribution(BaseModel):
    """Ordered logit of the margin given its predicted mean: ``P(margin <= SUPPORT[j])``.

    ``cutpoints[j]`` is the ``j``-th cut (increasing, one fewer than :data:`SUPPORT`), and the
    cumulative chance is ``sigmoid(cutpoints[j] - slope * mean)``. A larger mean moves every
    chance toward the higher margins; ``slope`` says how far.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    slope: float
    cutpoints: tuple[float, ...]

    def cumulative(self, means: ArrayLike) -> NDArray[np.float64]:
        """``P(margin <= SUPPORT[j])`` for every row and every cut: shape ``(rows, cuts)``."""
        location = self.slope * np.asarray(means, dtype=np.float64)[:, None]
        result: NDArray[np.float64] = expit(np.asarray(self.cutpoints)[None, :] - location)
        return result

    def probabilities(self, means: ArrayLike) -> NDArray[np.float64]:
        """The chance of every margin of :data:`SUPPORT`, per row: shape ``(rows, margins)``."""
        cumulative = self.cumulative(means)
        rows = cumulative.shape[0]
        bounded = np.hstack([np.zeros((rows, 1)), cumulative, np.ones((rows, 1))])
        result: NDArray[np.float64] = np.diff(bounded, axis=1)
        return result

    def at_least(self, means: ArrayLike, margins: ArrayLike) -> NDArray[np.float64]:
        """``P(margin >= k)`` per row, for each row's whole number ``k`` (one, or one per row)."""
        mean = np.asarray(means, dtype=np.float64)
        threshold = np.broadcast_to(np.asarray(margins, dtype=np.float64), mean.shape)
        # cuts strictly below k: P(margin >= k) = 1 - P(margin <= the last support value below k)
        below = np.searchsorted(np.asarray(SUPPORT, dtype=np.float64), threshold, side="left")
        cumulative = np.hstack([np.zeros((len(mean), 1)), self.cumulative(mean)])
        at_or_below = cumulative[np.arange(len(mean)), np.minimum(below, len(SUPPORT) - 1)]
        result: NDArray[np.float64] = np.where(below >= len(SUPPORT), 0.0, 1.0 - at_or_below)
        return result

    def home_win(self, means: ArrayLike) -> NDArray[np.float64]:
        """The home team's chance of winning: ``P(margin >= 1)``."""
        return self.at_least(means, 1)

    def log_pmf(self, margins: ArrayLike, means: ArrayLike) -> NDArray[np.float64]:
        """Log chance of each actual margin (beyond the limit: of its end category)."""
        chances = self.probabilities(means)
        picked = chances[np.arange(chances.shape[0]), _category(margins)]
        result: NDArray[np.float64] = np.log(np.maximum(picked, 1e-300))
        return result


def _unpack(parameters: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
    """Slope and increasing cut points from ``[slope, first cut, log gaps...]``."""
    cuts = parameters[1] + np.concatenate([[0.0], np.cumsum(np.exp(parameters[2:]))])
    return float(parameters[0]), cuts


def _negative_log_likelihood(
    parameters: NDArray[np.float64], category: NDArray[np.int64], means: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64]]:
    """Mean negative log-likelihood of the ordered logit and its gradient in ``parameters``."""
    slope, cuts = _unpack(parameters)
    rows, n_cuts = len(category), len(cuts)
    bounded = np.concatenate([[-np.inf], cuts, [np.inf]])
    upper = expit(bounded[category + 1] - slope * means)
    lower = expit(bounded[category] - slope * means)
    chance = np.maximum(upper - lower, 1e-300)
    density_upper, density_lower = upper * (1 - upper), lower * (1 - lower)
    # d log chance / d cut: + density at the upper cut, - density at the lower cut
    gradient_cuts = np.zeros(n_cuts)
    has_upper, has_lower = category < n_cuts, category > 0
    np.add.at(gradient_cuts, category[has_upper], (density_upper / chance)[has_upper])
    np.add.at(gradient_cuts, category[has_lower] - 1, -(density_lower / chance)[has_lower])
    gradient_slope = float(np.sum(-means * (density_upper - density_lower) / chance))
    # chain rule to the first cut and the log gaps: cut_j = first + sum of exp(gap_m), m <= j
    gradient_first = gradient_cuts.sum()
    gradient_gaps = np.exp(parameters[2:]) * np.cumsum(gradient_cuts[::-1])[::-1][1:]
    gradient = np.concatenate([[gradient_slope, gradient_first], gradient_gaps])
    return float(-np.log(chance).sum() / rows), -gradient / rows


def fit_margin_distribution(margins: ArrayLike, means: ArrayLike) -> MarginDistribution:
    """Maximum-likelihood ordered logit of the margins given the predicted means.

    The means are taken as known (they come from a model fitted on other rows), so only how the
    margins spread and lean around them is estimated.

    Raises:
        ValueError: If there are no games, a mean is not finite, or a margin is 0 or fractional.
    """
    category = _category(margins)
    mean = np.asarray(means, dtype=np.float64)
    if category.size == 0:
        raise ValueError("no games to fit")
    if len(mean) != len(category) or not np.all(np.isfinite(mean)):
        raise ValueError("every game needs one finite predicted mean")
    # start from the margins' own cumulative shares, with a slope near a logistic of the margins'
    # spread (a logistic's standard deviation is pi / sqrt(3) over its scale)
    counts = np.bincount(category, minlength=len(SUPPORT)) + 0.5
    shares = np.clip(np.cumsum(counts)[:-1] / counts.sum(), 1e-4, 1 - 1e-4)
    slope = float(np.pi / np.sqrt(3) / max(float(np.std(np.asarray(margins, dtype=float))), 1.0))
    cuts = np.log(shares / (1 - shares)) + slope * float(mean.mean())
    gaps = np.log(np.maximum(np.diff(cuts), 1e-3))
    start = np.concatenate([[slope, cuts[0]], gaps])
    solution = minimize(
        _negative_log_likelihood, start, args=(category, mean), jac=True, method="L-BFGS-B"
    )
    if not solution.success:
        logger.warning("margin distribution did not fully converge (%s)", solution.message)
    fitted_slope, fitted_cuts = _unpack(np.asarray(solution.x, dtype=np.float64))
    return MarginDistribution(
        slope=fitted_slope, cutpoints=tuple(float(cut) for cut in fitted_cuts)
    )


class LineProbabilities(NamedTuple):
    """Chance of each outcome against a run line, per game (the line is the home team's)."""

    home: NDArray[np.float64]
    """The home team covers: ``margin + line > 0``."""
    away: NDArray[np.float64]
    push: NDArray[np.float64]
    """Only a whole-number line other than 0 can push."""

    def home_without_push(self) -> NDArray[np.float64]:
        """The home side's chance once a push (stake returned) is set aside."""
        decided = self.home + self.away
        result: NDArray[np.float64] = np.divide(
            self.home, decided, out=np.full_like(self.home, np.nan), where=decided > 0
        )
        return result


def line_probabilities(
    distribution: MarginDistribution, means: ArrayLike, home_lines: ArrayLike
) -> LineProbabilities:
    """Home, away and push chances against each game's home run line.

    A home -1.5 covers on a margin of 2 or more; +1.5 on any margin of -1 or more. A whole line
    -1 pushes on a margin of exactly 1. The home side covers when ``margin > -line``.
    """
    mean = np.asarray(means, dtype=np.float64)
    target = -np.broadcast_to(np.asarray(home_lines, dtype=np.float64), mean.shape)
    whole = np.isclose(target, np.round(target))
    lowest_home = np.where(whole, np.round(target) + 1, np.floor(target) + 1)
    highest_away = np.where(whole, np.round(target) - 1, np.floor(target))
    home = distribution.at_least(mean, lowest_home)
    away = 1.0 - distribution.at_least(mean, highest_away + 1)
    push = np.clip(1.0 - home - away, 0.0, 1.0)
    return LineProbabilities(home=home, away=away, push=push)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
class SpreadMetrics(BaseModel):
    """How close a model's margins came, and how well its distribution fits."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games: int
    mse: float
    """Mean squared error of the predicted mean margin: the primary score (lower is better)."""
    rmse: float
    mae: float
    bias: float
    """Mean of predicted minus actual: positive when the model leans too far toward home."""
    log_score: float
    """Mean negative log chance of the actual margin under the model's distribution."""
    win_brier: float
    """Brier score of the model's home-win chance, ``P(margin >= 1)``."""


def spread_metrics(
    margins: ArrayLike, means: ArrayLike, log_chances: ArrayLike, win_chances: ArrayLike
) -> SpreadMetrics:
    """Every score of :class:`SpreadMetrics` from per-game means and distribution values.

    Raises:
        ValueError: If there are no games or a value is not a finite number.
    """
    observed = np.asarray(margins, dtype=np.float64)
    mean = np.asarray(means, dtype=np.float64)
    logs = np.asarray(log_chances, dtype=np.float64)
    wins = np.asarray(win_chances, dtype=np.float64)
    if observed.size == 0:
        raise ValueError("no games to score")
    if not all(np.isfinite(values).all() for values in (observed, mean, logs, wins)):
        raise ValueError("every margin, mean and chance must be a finite number")
    errors = mean - observed
    mse = float(np.mean(errors**2))
    return SpreadMetrics(
        games=len(observed),
        mse=mse,
        rmse=float(np.sqrt(mse)),
        mae=float(np.mean(np.abs(errors))),
        bias=float(np.mean(errors)),
        log_score=float(-np.mean(logs)),
        win_brier=float(np.mean((wins - (observed > 0)) ** 2)),
    )


# ---------------------------------------------------------------------------
# Fitted models
# ---------------------------------------------------------------------------


RecalibratedMargin: TypeAlias = RecalibratedMean
MarginBlend: TypeAlias = MeanEnsemble
ShrunkMargin: TypeAlias = ShrunkMean
"""The shared wrappers; saved spread models look them up here, by these names."""


class SpreadModel:
    """A fitted mean model with the margin distribution around it."""

    def __init__(self, mean_model: MeanModel, distribution: MarginDistribution) -> None:
        """Store the fitted mean model and the distribution."""
        self.mean_model = mean_model
        self.distribution = distribution

    def fit(self, features: Features, margins: Margins | None = None) -> SpreadModel:
        """Nothing to fit: the mean model and the distribution already are."""
        return self

    def predict(self, features: Features) -> Means:
        """Expected home margin per game."""
        return np.asarray(self.mean_model.predict(features), dtype=np.float64)

    def home_win_probability(self, features: Features) -> NDArray[np.float64]:
        """The home team's chance of winning each game."""
        return self.distribution.home_win(self.predict(features))

    def line_probabilities(self, features: Features, home_lines: ArrayLike) -> LineProbabilities:
        """Home, away and push chances against each game's home run line."""
        return line_probabilities(self.distribution, self.predict(features), home_lines)

    def metrics(self, features: Features, margins: Margins) -> SpreadMetrics:
        """Every score of :class:`SpreadMetrics` on these games."""
        means = self.predict(features)
        return spread_metrics(
            margins,
            means,
            self.distribution.log_pmf(margins, means),
            self.distribution.home_win(means),
        )


SpreadBuilder: TypeAlias = Callable[[Features, Margins, Features, Margins], SpreadModel]
"""``(x_fit, y_fit, x_cal, y_cal) -> fitted model with its distribution``."""


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


def build_spread_registry() -> dict[str, ModelSpec]:
    """The families :func:`run_spread_models` searches (:func:`sports_core.model_lists.margin_models`)."""
    return margin_models(SEED)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
class SpreadSearchScore(BaseModel):
    """The best hyper-parameters found for a family and their cross-validated squared error."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    best_params: dict[str, object]
    best_cv_mse: float


class SpreadShrinkage(BaseModel):
    """Shrinkage weight toward the training mean, its selection error and the distribution."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    recalibration: str
    weight: float
    selection_mse: float
    distribution: MarginDistribution


class SpreadSearchResult(BaseModel):
    """Everything :func:`run_spread_models` produces."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    best_model_name: str
    """The model with the lowest deployed-form squared error on the selection slice."""
    best_estimator: SpreadModel
    search_scores: dict[str, SpreadSearchScore]
    models: dict[str, MeanModel]
    """Recalibrated mean models plus the blend, unshrunk."""
    deployed_models: dict[str, SpreadModel]
    shrinkage: dict[str, SpreadShrinkage]
    test_metrics: dict[str, SpreadMetrics]
    """Deployed-form holdout scores per model: honest, never used to choose."""
    training_mean: float
    training_seconds: float


def deploy(found: MeanSearch) -> tuple[dict[str, SpreadModel], dict[str, SpreadShrinkage]]:
    """Fit each model's margin distribution on the rows no family learned from, and score it."""
    held_out_x, held_out_y = found.held_out()
    deployed: dict[str, SpreadModel] = {}
    shrinkage: dict[str, SpreadShrinkage] = {}
    for name, (model, weight) in found.shrunk.items():
        distribution = fit_margin_distribution(held_out_y, model.predict(held_out_x))
        deployed[name] = SpreadModel(model, distribution)
        shrinkage[name] = SpreadShrinkage(
            recalibration=found.recalibration[name],
            weight=weight,
            selection_mse=squared_error(
                found.splits.y_sel, deployed[name].predict(found.splits.x_sel)
            ),
            distribution=distribution,
        )
    return deployed, shrinkage


def run_spread_models(
    x_train: Features,
    x_test: Features,
    y_train: Margins,
    y_test: Margins,
    registry: Mapping[str, ModelSpec] | None = None,
    show_progress: bool = True,
) -> SpreadSearchResult:
    """Search, recalibrate, blend and shrink every model; pick the best on the selection slice.

    Args:
        x_train: Training features, in time order, with no missing values.
        x_test: Holdout features.
        y_train: Training margins aligned to ``x_train``.
        y_test: Holdout margins aligned to ``x_test``.
        registry: Families to search; defaults to :func:`build_spread_registry`.
        show_progress: Show a bar counting the families searched so far.
    """
    started_at = time.time()
    found = search_means(
        x_train,
        y_train,
        registry if registry is not None else build_spread_registry(),
        SEARCH_SETTINGS,
        MeanTypes(),
        show_progress,
    )
    deployed, shrinkage = deploy(found)
    best_model_name = min(shrinkage, key=lambda name: shrinkage[name].selection_mse)
    return SpreadSearchResult(
        best_model_name=best_model_name,
        best_estimator=deployed[best_model_name],
        search_scores={
            name: SpreadSearchScore(
                best_params=dict(search.best_params_), best_cv_mse=float(-search.best_score_)
            )
            for name, search in found.searches.items()
        },
        models=found.models,
        deployed_models=deployed,
        shrinkage=shrinkage,
        test_metrics={name: model.metrics(x_test, y_test) for name, model in deployed.items()},
        training_mean=found.training_mean,
        training_seconds=time.time() - started_at,
    )


# ---------------------------------------------------------------------------
# Saved searches
# ---------------------------------------------------------------------------
class SavedSpreadSearch(NamedTuple):
    """A spread search as written to disk, with what is needed to trust it on load."""

    result: SpreadSearchResult
    input_hash: str
    environment: dict[str, str]
    saved_at: datetime
    registry: str
    """:func:`registry_fingerprint` of the families searched."""


def registry_fingerprint(registry: Mapping[str, ModelSpec] | None = None) -> str:
    """SHA-256 of the families, their estimators, search spaces and budgets.

    A saved search is reused only under the same registry, so widening a search space or a
    budget runs the search again instead of quietly loading the old one.
    """
    specs = registry if registry is not None else build_spread_registry()
    return specs_fingerprint(specs)


def spread_search_path(
    features: pd.DataFrame, margins: Margins, directory: Path = SEARCHES_DIR
) -> Path:
    """Where the spread search for exactly these features and margins is (or would be) saved."""
    return store_common.search_file(directory, SPREAD_SEARCH_PREFIX, features, margins)


def save_spread_search(
    result: SpreadSearchResult,
    features: pd.DataFrame,
    margins: Margins,
    directory: Path = SEARCHES_DIR,
) -> Path:
    """Write a whole spread search, replacing an earlier one for the same data."""
    saved = SavedSpreadSearch(
        result, input_hash(features, margins), environment(), datetime.now(), registry_fingerprint()
    )
    return store_common.write_search(saved, spread_search_path(features, margins, directory))


def load_spread_search(
    features: pd.DataFrame,
    margins: Margins,
    directory: Path = SEARCHES_DIR,
    *,
    allow_version_mismatch: bool = False,
) -> SpreadSearchResult:
    """The spread search saved for exactly these features and margins, under the current registry.

    Raises:
        ModelLoadError: If none was saved for this data, it was run with other families or search
            spaces (:func:`registry_fingerprint`), or it was built with other library versions
            (unless ``allow_version_mismatch``).
    """
    saved = store_common.read_search(
        spread_search_path(features, margins, directory),
        SavedSpreadSearch,
        registry=registry_fingerprint(),
        kind="spread",
        label_name="margins",
        allow_version_mismatch=allow_version_mismatch,
    )
    return saved.result


# ---------------------------------------------------------------------------
# Walk-forward and the backtest predictions
# ---------------------------------------------------------------------------
PRESET_RIDGE_ALPHA: Final[float] = 10000.0
"""L2 strength of the walk-forward preset's ridge member (on standardised inputs).

Chosen on the 2017-2021 walk-forward folds (frame cut at 2021) from 100 / 300 / 1000 / 3000 /
10000 / 30000 / 100000: mean squared error 20.330 / 20.318 / 20.292 / 20.263 / 20.254 / 20.270 /
20.281 (2026-10-23)."""
COMPACT_RIDGE_ALPHA: Final[float] = 10000.0
"""L2 strength of the compact model's ridge regression (on standardised inputs).

Chosen on the 2017-2021 walk-forward folds (frame cut at 2021) from 1 / 10 / 100 / 1000 / 3000 /
10000 / 30000: mean squared error 20.478 / 20.467 / 20.409 / 20.309 / 20.271 / 20.261 / 20.266
(2026-10-23)."""


def default_spread_estimators() -> dict[str, object]:
    """Fixed walk-forward members: a ridge regression and the three boosters as stumps.

    The home-win and totals walk-forward choice (depth-1 trees, leaves of 200+ games, strong L2),
    fixed rather than searched per fold so walk-forward stays fast.
    """
    return {
        "Ridge": Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=PRESET_RIDGE_ALPHA))]
        ),
        "XGBoost": XGBRegressor(
            objective="reg:squarederror", n_estimators=400, max_depth=1, learning_rate=0.02,
            min_child_weight=200, reg_lambda=50, subsample=0.7, colsample_bytree=0.5,
            random_state=SEED, n_jobs=N_JOBS, verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            objective="regression", n_estimators=400, num_leaves=2, learning_rate=0.02,
            min_child_samples=200, reg_lambda=50, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.5, random_state=SEED, verbose=-1, n_jobs=N_JOBS,
        ),
        "CatBoost": CatBoostRegressor(
            loss_function="RMSE", iterations=400, depth=1, learning_rate=0.03,
            l2_leaf_reg=30, rsm=0.5, verbose=False, random_seed=SEED,
            allow_writing_files=False, thread_count=N_JOBS,
        ),
    }  # fmt: skip


def build_spread_ensemble(
    x_fit: Features,
    y_fit: Margins,
    x_cal: Features,
    y_cal: Margins,
    estimators: Mapping[str, object] | None = None,
) -> SpreadModel:
    """Fit each member, recalibrate it on the calibration slice, weight the blend, fit the distribution.

    The walk-forward and backtest model: the search's approach with fixed hyper-parameters
    (:func:`default_spread_estimators`). The members are fitted on the fit slice; the
    recalibration lines, the weights and the distribution all use the calibration slice.
    """
    members = [
        recalibrate(clone(estimator).fit(x_fit, y_fit), x_cal, y_cal, RecalibratedMargin)
        for estimator in (
            estimators if estimators is not None else default_spread_estimators()
        ).values()
    ]
    weights = optimize_ensemble_weights([member.predict(x_cal) for member in members], y_cal)
    blend = MarginBlend(members, weights)
    return SpreadModel(blend, fit_margin_distribution(y_cal, blend.predict(x_cal)))


def compact_spread_estimators() -> dict[str, object]:
    """The compact baseline: one ridge regression, the margin twin of the Elo-anchored logistic."""
    return {
        "Ridge": Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=COMPACT_RIDGE_ALPHA))]
        )
    }


def build_compact_spread_model(
    x_fit: Features, y_fit: Margins, x_cal: Features, y_cal: Margins
) -> SpreadModel:
    """:func:`build_spread_ensemble` with the single ridge of :func:`compact_spread_estimators`."""
    return build_spread_ensemble(x_fit, y_fit, x_cal, y_cal, compact_spread_estimators())


class FoldPrediction(NamedTuple):
    """One test season's predicted means and the distribution of the model behind them."""

    means: Means
    distribution: MarginDistribution


def fold_spreads(
    train: tuple[Features, Margins],
    x_test: Features,
    builder: SpreadBuilder,
    calibration_fraction: float = CALIBRATION_FRACTION,
) -> FoldPrediction:
    """Fit on ``train`` (time-ordered fit/calibration split) and predict ``x_test``."""
    slices = fold_slices(train, x_test, calibration_fraction)
    model = builder(slices.x_fit, slices.y_fit, slices.x_cal, slices.y_cal)
    return FoldPrediction(model.predict(slices.x_test), model.distribution)


class SpreadWalkForward(NamedTuple):
    """Walk-forward output: one row per test game, and each test season's distribution."""

    games: pd.DataFrame
    """Indexed like the features: ``season``, ``label`` (the actual margin), ``mean``,
    ``p_home_win`` and ``log_chance`` (log chance of the actual margin)."""
    distributions: dict[int, MarginDistribution]


def walk_forward_spreads(
    features: Features,
    margins: Margins,
    seasons: pd.Series[int],
    builder: SpreadBuilder = build_spread_ensemble,
    min_train_seasons: int = 1,
) -> SpreadWalkForward:
    """Per-game out-of-sample means, season by season with an expanding window.

    Each season is predicted by a model fitted on every earlier season (missing values filled
    with the fit slice's medians), as :func:`src.totals.total_models.walk_forward_totals` does.

    Raises:
        ValueError: If no season has earlier seasons to train on and games to score.
    """
    folds: list[pd.DataFrame] = []
    distributions: dict[int, MarginDistribution] = {}
    for fold in season_folds(features, margins, seasons, min_train_seasons):
        prediction = fold_spreads(fold.train, fold.x_test, builder)
        distribution = prediction.distribution
        distributions[int(fold.season)] = distribution
        folds.append(
            pd.DataFrame(
                {
                    "season": fold.season,
                    "label": fold.test_labels,
                    "mean": prediction.means,
                    "p_home_win": distribution.home_win(prediction.means),
                    "log_chance": distribution.log_pmf(fold.test_labels, prediction.means),
                },
                index=fold.test_labels.index,
            )
        )
    return SpreadWalkForward(concat_folds(folds, min_train_seasons), distributions)


def walk_forward_metrics(games: pd.DataFrame) -> SpreadMetrics:
    """:class:`SpreadMetrics` of walk-forward games (:attr:`SpreadWalkForward.games` rows)."""
    return spread_metrics(games["label"], games["mean"], games["log_chance"], games["p_home_win"])


class SpreadFold(BaseModel):
    """Out-of-sample scores for one test season, with the training-season baselines."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    season: int
    n_train: int
    n_test: int
    mse: float
    rmse: float
    mae: float
    bias: float
    log_score: float
    win_brier: float
    baseline_mse: float
    """Squared error of predicting every game at the training seasons' mean margin."""
    baseline_win_brier: float
    """Brier score of giving every home team the training seasons' home-win rate."""


def spread_season_table(
    games: pd.DataFrame, margins: Margins, seasons: pd.Series[int]
) -> pd.DataFrame:
    """Season-by-season scores of :func:`walk_forward_spreads` games.

    Args:
        games: Its ``games``.
        margins: Every row's margin of the full frame, aligned by position with ``seasons``.
        seasons: Every row's season of the full frame.
    """
    margin_values = np.asarray(margins, dtype=np.float64)
    season_values = np.asarray(seasons)
    rows: list[SpreadFold] = []
    for test_season in sorted(games["season"].unique()):
        fold = games[games["season"] == test_season]
        earlier = season_values < test_season
        metrics = walk_forward_metrics(fold)
        home_rate = float((margin_values[earlier] > 0).mean())
        rows.append(
            SpreadFold(
                season=int(test_season),
                n_train=int(earlier.sum()),
                n_test=metrics.games,
                mse=metrics.mse,
                rmse=metrics.rmse,
                mae=metrics.mae,
                bias=metrics.bias,
                log_score=metrics.log_score,
                win_brier=metrics.win_brier,
                baseline_mse=squared_error(
                    fold["label"], np.full(len(fold), margin_values[earlier].mean())
                ),
                baseline_win_brier=float(np.mean((home_rate - (fold["label"] > 0)) ** 2)),
            )
        )
    return pd.DataFrame([row.model_dump() for row in rows]).set_index("season")
