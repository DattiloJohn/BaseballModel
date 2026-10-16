"""Total runs of an MLB game: model search, the run distribution and walk-forward evaluation.

The home-win model (:mod:`src.run_models`) predicts a probability and is scored by Brier. This
module predicts the *total* runs both teams score and is scored by mean squared error, the
same proper score applied to a count instead of a 0/1 outcome (Brier is the squared error of a
probability). A betting total also needs the chance the game goes over a line, so every model
carries a distribution around its mean: a negative binomial (a Poisson whose rate varies from
game to game), whose one shape parameter is fitted on held-out rows. Its variance is
``mean + mean**2 / size``; MLB totals are about twice as spread out as a Poisson.

:func:`run_total_models` mirrors :func:`src.run_models.run_all_models` step by step:

1. the training rows are split by position into fit / calibration / selection slices
   (:func:`src.run_models.split_for_selection`);
2. every family's hyper-parameters are searched on the fit slice under time-series
   cross-validation, scored by mean squared error;
3. each best estimator is recalibrated on the calibration slice (identity or a straight line
   ``a + b * mean``, whichever scores better on the selection slice), as the classifiers
   choose between sigmoid and isotonic;
4. the three boosters are blended with squared-error-optimal convex weights, fitted on the
   calibration slice;
5. each model is shrunk toward the training mean when that lowers the selection error, as the
   classifiers are shrunk toward the base rate;
6. the negative-binomial size is fitted on the calibration and selection slices;
7. the winner is the lowest selection-slice squared error, so every test score is an honest
   holdout score.

:func:`walk_forward_totals` is the season-by-season estimate with a fixed preset
(:func:`build_total_ensemble`), and :func:`out_of_sample_totals` predicts one season from the
seasons before it for the backtest. Every split is positional, so rows must be in time order.
"""

from __future__ import annotations

import hashlib
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Final, NamedTuple, Protocol, TypeAlias, runtime_checkable

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TimeSeriesSplit,
    train_test_split,
)
from sklearn.model_selection import ParameterGrid as GridCandidates
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm  # type: ignore[import-untyped]  # no stubs installed
from xgboost import XGBRegressor

from src.calibration_metrics import PairedBrierComparison, paired_brier_difference
from src.config import get_logger
from src.model_runs import environment, input_hash
from src.model_store import SEARCHES_DIR, ModelLoadError
from src.run_models import (
    CALIBRATION_FRACTION,
    CV_SPLITS,
    N_JOBS,
    SEED,
    Features,
    ModelSpec,
    fill_with_training_medians,
    optimize_ensemble_weights,
    optimize_shrinkage,
    split_for_selection,
)

logger = get_logger(__name__)

Totals: TypeAlias = "pd.Series[int]"
Means: TypeAlias = NDArray[np.float64]


@runtime_checkable
class MeanModel(Protocol):
    """Anything fitted that predicts an expected total per row (a regressor or a wrapper)."""

    def predict(self, features: Features) -> ArrayLike:
        """Expected total runs for each row."""
        ...


SCORING: Final[str] = "neg_mean_squared_error"
"""What the hyper-parameter search maximises: minus the squared error of the mean."""
MINIMUM_MEAN: Final[float] = 0.5
"""Floor on a predicted mean: a linear model can stray toward zero, and the Poisson deviance
and the negative binomial need a positive mean. No real game is expected to total under 1."""
SIZE_BOUNDS: Final[tuple[float, float]] = (0.5, 1000.0)
"""Range searched for the negative-binomial size; 1000 is practically a Poisson."""
RECALIBRATION_METHODS: Final[tuple[str, ...]] = ("identity", "linear")
SHRINKAGE_IDENTITY_THRESHOLD: Final[float] = 0.999
ENSEMBLE_NAME: Final[str] = "Ensemble (XGB+LGBM+Cat)"
ENSEMBLE_MEMBERS: Final[tuple[str, ...]] = ("XGBoost", "LightGBM", "CatBoost")
TOTAL_SEARCH_PREFIX: Final[str] = "total_search_"
"""File-name prefix of saved totals searches, so they never mix with the home-win searches."""


# ---------------------------------------------------------------------------
# The run distribution
# ---------------------------------------------------------------------------
class LineProbabilities(NamedTuple):
    """Chance of each outcome against a betting total, per game."""

    over: NDArray[np.float64]
    under: NDArray[np.float64]
    push: NDArray[np.float64]
    """Only a whole-number line can push."""

    def over_without_push(self) -> NDArray[np.float64]:
        """The over's chance once a push (stake returned) is set aside."""
        decided = self.over + self.under
        result: NDArray[np.float64] = np.divide(
            self.over, decided, out=np.full_like(self.over, np.nan), where=decided > 0
        )
        return result


def _floor_means(means: ArrayLike) -> NDArray[np.float64]:
    floored: NDArray[np.float64] = np.maximum(np.asarray(means, dtype=np.float64), MINIMUM_MEAN)
    return floored


def negative_binomial_log_pmf(
    totals: ArrayLike, means: ArrayLike, size: ArrayLike
) -> NDArray[np.float64]:
    """Log probability of each total under a negative binomial with these means and size.

    ``size`` is one number or one per game (walk-forward games carry their fold's size).
    """
    mean = _floor_means(means)
    shape = np.asarray(size, dtype=np.float64)
    result: NDArray[np.float64] = stats.nbinom.logpmf(
        np.asarray(totals, dtype=np.float64), shape, shape / (shape + mean)
    )
    return result


def _checked(
    totals: ArrayLike, means: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Totals and floored means as arrays, refusing what would make a meaningless score."""
    observed = np.asarray(totals, dtype=np.float64)
    raw = np.asarray(means, dtype=np.float64)
    if observed.size == 0:
        raise ValueError("no games to score")
    if not (np.isfinite(observed).all() and np.isfinite(raw).all()):
        raise ValueError("every total and expected total must be a finite number")
    return observed, _floor_means(raw)


def fit_dispersion(totals: ArrayLike, means: ArrayLike) -> float:
    """Maximum-likelihood negative-binomial size for totals around the given means.

    The means are taken as known (they come from a model fitted on other rows), so only the
    spread is estimated. A small size means a wide distribution.

    Raises:
        ValueError: If there are no games, or a total or mean is not a finite number.
    """
    observed, mean = _checked(totals, means)
    low, high = np.log(SIZE_BOUNDS[0]), np.log(SIZE_BOUNDS[1])
    solution = minimize_scalar(
        lambda log_size: -negative_binomial_log_pmf(observed, mean, float(np.exp(log_size))).sum(),
        bounds=(low, high),
        method="bounded",
    )
    return float(np.exp(solution.x))


def line_probabilities(means: ArrayLike, size: ArrayLike, lines: ArrayLike) -> LineProbabilities:
    """Over, under and push chances against each game's line.

    A half-run line (8.5) cannot push: over is ``P(total >= 9)``. A whole-run line (8) pushes
    on exactly 8: over is ``P(total >= 9)`` and under ``P(total <= 7)``.
    """
    mean = _floor_means(means)
    line = np.asarray(lines, dtype=np.float64)
    size = np.asarray(size, dtype=np.float64)
    success = size / (size + mean)
    whole = np.isclose(line, np.round(line))
    highest_under = np.where(whole, np.round(line) - 1, np.floor(line))
    lowest_over = np.where(whole, np.round(line) + 1, np.floor(line) + 1)
    under = stats.nbinom.cdf(highest_under, size, success)
    over = stats.nbinom.sf(lowest_over - 1, size, success)
    push = np.where(whole, stats.nbinom.pmf(np.round(line), size, success), 0.0)
    return LineProbabilities(
        over=np.asarray(over, dtype=np.float64),
        under=np.asarray(under, dtype=np.float64),
        push=np.asarray(push, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
class TotalMetrics(BaseModel):
    """How close a model's totals came, and how well its distribution fits."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games: int
    mse: float
    """Mean squared error of the predicted mean: the primary score (lower is better)."""
    rmse: float
    mae: float
    bias: float
    """Mean of predicted minus actual: positive when the model expects too many runs."""
    poisson_deviance: float
    log_score: float
    """Mean negative log probability of the actual total under the model's distribution."""


def total_metrics(totals: ArrayLike, means: ArrayLike, size: ArrayLike) -> TotalMetrics:
    """Every score of :class:`TotalMetrics` for one set of games (``size``: one or per game).

    Raises:
        ValueError: If there are no games, or a total or mean is not a finite number.
    """
    observed, mean = _checked(totals, means)
    errors = mean - observed
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where(observed > 0, observed * np.log(observed / mean), 0.0)
    deviance = 2 * (log_ratio - (observed - mean))
    mse = float(np.mean(errors**2))
    return TotalMetrics(
        games=len(observed),
        mse=mse,
        rmse=float(np.sqrt(mse)),
        mae=float(np.mean(np.abs(errors))),
        bias=float(np.mean(errors)),
        poisson_deviance=float(np.mean(deviance)),
        log_score=float(-np.mean(negative_binomial_log_pmf(observed, mean, size))),
    )


# ---------------------------------------------------------------------------
# Fitted models
# ---------------------------------------------------------------------------
class RecalibratedMean:
    """``intercept + slope * model.predict(x)``; the identity when slope 1 and intercept 0.

    ``estimator`` is the fitted regressor inside (for its split importances).
    """

    def __init__(self, model: MeanModel, intercept: float = 0.0, slope: float = 1.0) -> None:
        """Wrap a fitted regressor with a straight-line correction of its mean."""
        self.model = model
        self.intercept = intercept
        self.slope = slope

    @property
    def estimator(self) -> MeanModel:
        """The wrapped fitted regressor."""
        return self.model

    def fit(self, features: Features, totals: Totals | None = None) -> RecalibratedMean:
        """Nothing to fit: the wrapped model and the line already are."""
        return self

    def predict(self, features: Features) -> Means:
        """Corrected means, floored at :data:`MINIMUM_MEAN`."""
        raw = np.asarray(self.model.predict(features), dtype=np.float64)
        return _floor_means(self.intercept + self.slope * raw)


class MeanEnsemble:
    """Weighted average of already-fitted members' means (weights convex, summing to 1)."""

    def __init__(self, members: Sequence[MeanModel], weights: NDArray[np.float64]) -> None:
        """Store the fitted members and their weights."""
        self.members = list(members)
        self.weights = np.asarray(weights, dtype=np.float64)

    def fit(self, features: Features, totals: Totals | None = None) -> MeanEnsemble:
        """Nothing to fit: the members and weights already are."""
        return self

    def predict(self, features: Features) -> Means:
        """The blended mean."""
        stacked = np.column_stack(
            [np.asarray(member.predict(features), dtype=np.float64) for member in self.members]
        )
        return _floor_means(stacked @ self.weights)


class ShrunkMean:
    """``weight * mean + (1 - weight) * training_mean``: the totals twin of base-rate shrinkage."""

    def __init__(self, model: MeanModel, weight: float, training_mean: float) -> None:
        """Wrap a fitted model with its blend weight toward the training mean."""
        self.model = model
        self.weight = weight
        self.training_mean = training_mean

    def fit(self, features: Features, totals: Totals | None = None) -> ShrunkMean:
        """Nothing to fit: the wrapped model and the weight already are."""
        return self

    def predict(self, features: Features) -> Means:
        """Shrunk means."""
        raw = np.asarray(self.model.predict(features), dtype=np.float64)
        return _floor_means(self.weight * raw + (1 - self.weight) * self.training_mean)


class TotalRunsModel:
    """A fitted mean model with the negative-binomial size of the totals around it."""

    def __init__(self, mean_model: MeanModel, size: float) -> None:
        """Store the fitted mean model and the distribution's size."""
        self.mean_model = mean_model
        self.size = size

    def fit(self, features: Features, totals: Totals | None = None) -> TotalRunsModel:
        """Nothing to fit: the mean model and the size already are."""
        return self

    def predict(self, features: Features) -> Means:
        """Expected total runs per game."""
        return _floor_means(self.mean_model.predict(features))

    def line_probabilities(self, features: Features, lines: ArrayLike) -> LineProbabilities:
        """Over, under and push chances against each game's line."""
        return line_probabilities(self.predict(features), self.size, lines)


TotalBuilder: TypeAlias = Callable[[Features, Totals, Features, Totals], TotalRunsModel]
"""``(x_fit, y_fit, x_cal, y_cal) -> fitted model with its size``."""


def recalibrate(model: MeanModel, x_cal: Features, y_cal: Totals) -> RecalibratedMean:
    """Least-squares straight line from the model's means to the totals of the calibration rows."""
    raw = np.asarray(model.predict(x_cal), dtype=np.float64)
    if np.ptp(raw) == 0:
        return RecalibratedMean(model)
    slope, intercept = np.polyfit(raw, np.asarray(y_cal, dtype=np.float64), 1)
    return RecalibratedMean(model, float(intercept), float(slope))


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
def _linear_specs() -> dict[str, ModelSpec]:
    return {
        # the totals surface is close to additive (each side's offense against the other's
        # pitching, the park and the weather), so the linear families are the reference
        "Ridge": ModelSpec(
            estimator=Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())]),
            parameter_space={
                "ridge__alpha": [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]
            },
            search_iterations=None,
        ),
        # a log link: effects multiply, as run environments do (a hitters' park inflates a
        # strong lineup's runs more than a weak one's)
        "Poisson GLM": ModelSpec(
            estimator=Pipeline(
                [("scaler", StandardScaler()), ("glm", PoissonRegressor(max_iter=3000))]
            ),
            parameter_space={"glm__alpha": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]},
            search_iterations=None,
        ),
    }


def _booster_specs() -> dict[str, ModelSpec]:
    return {
        "XGBoost": ModelSpec(
            estimator=XGBRegressor(
                objective="count:poisson", random_state=SEED, n_jobs=1, verbosity=0,
                max_delta_step=0.7,
            ),
            parameter_space={
                "n_estimators": [200, 400, 800, 1200, 2000, 3000],
                "max_depth": [1, 2, 3, 4, 5],
                "learning_rate": [0.003, 0.005, 0.01, 0.02, 0.03, 0.05],
                "subsample": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                "colsample_bytree": [0.2, 0.3, 0.4, 0.5, 0.6, 0.8],
                "min_child_weight": [100, 250, 500, 1000, 2000, 4000, 8000],
                "reg_lambda": [10, 25, 50, 100, 250, 500, 1000],
                "reg_alpha": [0, 0.1, 0.5, 1, 5, 10, 25],
                "gamma": [0, 0.1, 0.5, 1, 2, 5],
            },
            search_iterations=150,
        ),
        "LightGBM": ModelSpec(
            estimator=LGBMRegressor(
                objective="poisson", random_state=SEED, verbose=-1, n_jobs=1, subsample_freq=1
            ),
            parameter_space={
                "n_estimators": [200, 400, 800, 1200, 2000, 3000],
                "num_leaves": [2, 3, 5, 7, 10, 15, 20, 31],
                "max_depth": [-1, 2, 3, 4, 5, 6],
                "learning_rate": [0.003, 0.005, 0.01, 0.02, 0.03, 0.05],
                "subsample": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                "colsample_bytree": [0.2, 0.3, 0.4, 0.5, 0.6, 0.8],
                "min_child_samples": [20, 40, 60, 100, 200, 400, 800],
                "reg_lambda": [1, 5, 10, 25, 50, 100, 250, 500],
                "reg_alpha": [0, 0.1, 0.5, 1, 5, 10, 25],
                "min_split_gain": [0, 0.1, 0.5, 1, 2, 5],
                "path_smoothing": [0, 0.1, 1, 5, 10, 25],
            },
            search_iterations=150,
        ),
        # squared error, not Poisson: CatBoost's Poisson loss starts every game at a mean of 1
        # and cannot boost from the average, so slow learning rates never reach ~9 runs
        "CatBoost": ModelSpec(
            estimator=CatBoostRegressor(
                loss_function="RMSE", verbose=False, random_seed=SEED, thread_count=1,
                bootstrap_type="Bernoulli", allow_writing_files=False,
            ),
            parameter_space={
                "iterations": [200, 400, 800, 1200, 2000, 3000],
                "depth": [1, 2, 3, 4, 5, 6],
                "learning_rate": [0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
                "l2_leaf_reg": [1, 3, 5, 10, 20, 30, 50, 100],
                "random_strength": [0.1, 0.5, 1, 5, 10, 20],
                "rsm": [0.2, 0.3, 0.4, 0.5, 0.6, 0.8],
                "subsample": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            },
            search_iterations=150,
        ),
    }  # fmt: skip


def _tree_specs() -> dict[str, ModelSpec]:
    return {
        "Random Forest": ModelSpec(
            estimator=RandomForestRegressor(random_state=SEED, n_jobs=1),
            parameter_space={
                "n_estimators": [300, 500, 800, 1200, 1600],
                "max_depth": [None, 3, 4, 6, 8, 10, 15, 20],
                "min_samples_leaf": [10, 25, 50, 75, 100, 200, 400],
                "min_samples_split": [20, 50, 100, 200, 400],
                "max_features": ["sqrt", 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
                "max_samples": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, None],
            },
            search_iterations=100,
        ),
        "HistGradientBoosting": ModelSpec(
            estimator=HistGradientBoostingRegressor(
                loss="poisson", random_state=SEED, early_stopping=False
            ),
            parameter_space={
                "learning_rate": [0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
                "max_iter": [200, 400, 800, 1200, 2000],
                "max_leaf_nodes": [3, 5, 7, 10, 15, 20, 31],
                "max_depth": [1, 2, 3, 4, 5, None],
                "l2_regularization": [0, 0.1, 1, 10, 50, 150, 500],
                "min_samples_leaf": [10, 25, 50, 100, 200, 400, 800],
                "max_features": [0.3, 0.5, 0.7, 0.9, 1.0],
            },
            search_iterations=100,
        ),
    }


def _neural_specs() -> dict[str, ModelSpec]:
    return {
        "MLP": ModelSpec(
            estimator=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPRegressor(
                            solver="adam", random_state=SEED, early_stopping=True,
                            n_iter_no_change=10, tol=1e-6, max_iter=20000,
                        ),
                    ),
                ]
            ),
            parameter_space={
                "mlp__hidden_layer_sizes": [
                    (1,), (2,), (4,), (8,), (16,), (32,),
                    (4, 2), (8, 4), (16, 8), (32, 16),
                    (16, 8, 4),
                ],
                "mlp__alpha": [0.001, 0.01, 0.1, 0.3, 1, 3, 10, 30],
                "mlp__learning_rate_init": [
                    0.0001, 0.0003, 0.001, 0.003, 0.01
                ],
                "mlp__activation": ["relu", "tanh"],
                "mlp__batch_size": [32, 64, 128, 256, 512],
            },
            search_iterations=75,
        ),
    }  # fmt: skip


def build_total_registry() -> dict[str, ModelSpec]:
    """Every family searched by :func:`run_total_models`, in search order.

    The home-win registry's families as regressors: the linear reference (Ridge, and a Poisson
    GLM with a log link), XGBoost and LightGBM with a Poisson objective and CatBoost with squared
    error (its Poisson loss cannot boost from the average; see its spec), Random Forest,
    histogram boosting with a Poisson loss, and a small MLP. LDA, logistic regression and
    AdaBoost have no counterpart here; gradient boosting is covered by the histogram version.
    """
    return {**_linear_specs(), **_booster_specs(), **_tree_specs(), **_neural_specs()}


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
class TotalSearchScore(BaseModel):
    """The best hyper-parameters found for a family and their cross-validated squared error."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    best_params: dict[str, object]
    best_cv_mse: float


class TotalShrinkage(BaseModel):
    """Shrinkage weight toward the training mean, its selection error and the fitted size."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    recalibration: str
    weight: float
    selection_mse: float
    size: float


class TotalSearchResult(BaseModel):
    """Everything :func:`run_total_models` produces."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    best_model_name: str
    """The model with the lowest deployed-form squared error on the selection slice."""
    best_estimator: TotalRunsModel
    search_scores: dict[str, TotalSearchScore]
    models: dict[str, MeanModel]
    """Recalibrated mean models plus the ensemble, unshrunk (a recalibrated model's
    ``.estimator`` is its fitted regressor; the ensemble's ``.members`` are recalibrated models)."""
    deployed_models: dict[str, TotalRunsModel]
    shrinkage: dict[str, TotalShrinkage]
    test_metrics: dict[str, TotalMetrics]
    """Deployed-form holdout scores per model: honest, never used to choose."""
    training_mean: float
    training_seconds: float


def make_total_search(spec: ModelSpec, cv: TimeSeriesSplit) -> GridSearchCV | RandomizedSearchCV:
    """Full grid search for small spaces, randomised search otherwise, scored by squared error."""
    if spec.search_iterations is None:
        return GridSearchCV(
            spec.estimator, spec.parameter_space, scoring=SCORING, cv=cv, n_jobs=N_JOBS
        )
    return RandomizedSearchCV(
        spec.estimator,
        spec.parameter_space,
        n_iter=spec.search_iterations,
        scoring=SCORING,
        cv=cv,
        n_jobs=N_JOBS,
        random_state=SEED,
    )


def search_total_models(
    registry: Mapping[str, ModelSpec],
    x_fit: Features,
    y_fit: Totals,
    cv: TimeSeriesSplit,
    show_progress: bool = False,
) -> dict[str, GridSearchCV | RandomizedSearchCV]:
    """Fit every family's hyper-parameter search on the fit slice."""
    searches: dict[str, GridSearchCV | RandomizedSearchCV] = {}
    progress = tqdm(registry.items(), total=len(registry), unit="model", disable=not show_progress)
    for name, spec in progress:
        candidates = spec.search_iterations or len(GridCandidates(spec.parameter_space))
        progress.set_postfix_str(f"searching {name} ({candidates * cv.get_n_splits()} fits)")
        search = make_total_search(spec, cv)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            search.fit(x_fit, y_fit)
        searches[name] = search
    return searches


def squared_error(totals: ArrayLike, means: ArrayLike) -> float:
    """Mean squared error of ``means`` as predictions of ``totals``."""
    return float(
        np.mean((np.asarray(means, dtype=np.float64) - np.asarray(totals, dtype=np.float64)) ** 2)
    )


def recalibrate_best_estimators(
    searches: Mapping[str, GridSearchCV | RandomizedSearchCV],
    x_cal: Features,
    y_cal: Totals,
    x_sel: Features,
    y_sel: Totals,
) -> tuple[dict[str, RecalibratedMean], dict[str, str]]:
    """Keep each best estimator's better correction (identity or linear) on the selection slice."""
    models: dict[str, RecalibratedMean] = {}
    methods: dict[str, str] = {}
    for name, search in searches.items():
        candidates = {
            "identity": RecalibratedMean(search.best_estimator_),
            "linear": recalibrate(search.best_estimator_, x_cal, y_cal),
        }
        errors = {
            method: squared_error(y_sel, model.predict(x_sel))
            for method, model in candidates.items()
        }
        chosen = min(RECALIBRATION_METHODS, key=lambda method: errors[method])
        models[name], methods[name] = candidates[chosen], chosen
    return models, methods


def weighted_booster_mean(
    models: Mapping[str, RecalibratedMean], x_cal: Features, y_cal: Totals
) -> MeanEnsemble | None:
    """Squared-error-weighted blend of the recalibrated boosters (``None`` if fewer than two).

    The weights are fitted on the calibration slice, so the selection slice that picks the
    winner never sees a fitted weight (unlike the home-win search, whose ensemble weights are
    fitted on its selection slice).
    """
    members = [models[name] for name in ENSEMBLE_MEMBERS if name in models]
    if len(members) < 2:
        return None
    # the blend's squared error is what optimize_ensemble_weights minimises (it is the Brier
    # score's formula, applied here to runs instead of a probability)
    weights = optimize_ensemble_weights([member.predict(x_cal) for member in members], y_cal)
    return MeanEnsemble(members, weights)


def deploy(
    models: Mapping[str, MeanModel],
    methods: Mapping[str, str],
    training_mean: float,
    x_cal: Features,
    y_cal: Totals,
    x_sel: Features,
    y_sel: Totals,
) -> tuple[dict[str, TotalRunsModel], dict[str, TotalShrinkage]]:
    """Shrink each model toward the training mean when it helps, and fit its size."""
    deployed: dict[str, TotalRunsModel] = {}
    shrinkage: dict[str, TotalShrinkage] = {}
    held_out_x = pd.concat([x_cal, x_sel])
    held_out_y = pd.concat([pd.Series(np.asarray(y_cal)), pd.Series(np.asarray(y_sel))])
    for name, model in models.items():
        selection_means = np.asarray(model.predict(x_sel), dtype=np.float64)
        # optimize_shrinkage minimises the squared error of w*mean + (1-w)*training_mean
        weight = optimize_shrinkage(selection_means, y_sel, training_mean)
        mean_model: MeanModel = (
            ShrunkMean(model, weight, training_mean)
            if weight < SHRINKAGE_IDENTITY_THRESHOLD
            else model
        )
        size = fit_dispersion(held_out_y, mean_model.predict(held_out_x))
        deployed[name] = TotalRunsModel(mean_model, size)
        shrinkage[name] = TotalShrinkage(
            recalibration=methods.get(name, "weighted blend"),
            weight=float(weight),
            selection_mse=squared_error(y_sel, deployed[name].predict(x_sel)),
            size=size,
        )
    return deployed, shrinkage


def run_total_models(
    x_train: Features,
    x_test: Features,
    y_train: Totals,
    y_test: Totals,
    registry: Mapping[str, ModelSpec] | None = None,
    show_progress: bool = True,
) -> TotalSearchResult:
    """Search, recalibrate, blend and shrink every model; pick the best on the selection slice.

    Args:
        x_train: Training features, in time order, with no missing values.
        x_test: Holdout features.
        y_train: Training totals aligned to ``x_train``.
        y_test: Holdout totals aligned to ``x_test``.
        registry: Families to search; defaults to :func:`build_total_registry`.
        show_progress: Show a bar counting the families searched so far.
    """
    started_at = time.time()
    training_mean = float(np.asarray(y_train, dtype=np.float64).mean())
    splits = split_for_selection(x_train, y_train)
    searches = search_total_models(
        registry if registry is not None else build_total_registry(),
        splits.x_fit,
        splits.y_fit,
        TimeSeriesSplit(n_splits=CV_SPLITS),
        show_progress=show_progress,
    )
    recalibrated, methods = recalibrate_best_estimators(
        searches, splits.x_cal, splits.y_cal, splits.x_sel, splits.y_sel
    )
    models: dict[str, MeanModel] = dict(recalibrated)
    ensemble = weighted_booster_mean(recalibrated, splits.x_cal, splits.y_cal)
    if ensemble is not None:
        models[ENSEMBLE_NAME] = ensemble
    deployed, shrinkage = deploy(
        models, methods, training_mean, splits.x_cal, splits.y_cal, splits.x_sel, splits.y_sel
    )
    best_model_name = min(shrinkage, key=lambda name: shrinkage[name].selection_mse)
    return TotalSearchResult(
        best_model_name=best_model_name,
        best_estimator=deployed[best_model_name],
        search_scores={
            name: TotalSearchScore(
                best_params=dict(search.best_params_), best_cv_mse=float(-search.best_score_)
            )
            for name, search in searches.items()
        },
        models=models,
        deployed_models=deployed,
        shrinkage=shrinkage,
        test_metrics={
            name: total_metrics(y_test, model.predict(x_test), model.size)
            for name, model in deployed.items()
        },
        training_mean=training_mean,
        training_seconds=time.time() - started_at,
    )


# ---------------------------------------------------------------------------
# Saved searches
# ---------------------------------------------------------------------------
class SavedTotalSearch(NamedTuple):
    """A totals search as written to disk, with what is needed to trust it on load."""

    result: TotalSearchResult
    input_hash: str
    environment: dict[str, str]
    saved_at: datetime
    registry: str | None = None
    """:func:`registry_fingerprint` of the families searched (``None`` in files saved before it
    was recorded, which are therefore never reused)."""


def registry_fingerprint(registry: Mapping[str, ModelSpec] | None = None) -> str:
    """SHA-256 of the families, their estimators, search spaces and budgets.

    A saved search is reused only under the same registry, so widening a search space or a
    budget runs the search again instead of quietly loading the old one.
    """
    specs = registry if registry is not None else build_total_registry()
    text = "|".join(
        f"{name}:{spec.estimator!r}:{spec.parameter_space!r}:{spec.search_iterations}"
        for name, spec in specs.items()
    )
    return hashlib.sha256(text.encode()).hexdigest()


def total_search_path(
    features: pd.DataFrame, totals: Totals, directory: Path = SEARCHES_DIR
) -> Path:
    """Where the totals search for exactly these features and totals is (or would be) saved."""
    return directory / f"{TOTAL_SEARCH_PREFIX}{input_hash(features, totals)[:20]}.joblib"


def save_total_search(
    result: TotalSearchResult,
    features: pd.DataFrame,
    totals: Totals,
    directory: Path = SEARCHES_DIR,
) -> Path:
    """Write a whole totals search, replacing an earlier one for the same data."""
    path = total_search_path(features, totals, directory)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        SavedTotalSearch(
            result,
            input_hash(features, totals),
            environment(),
            datetime.now(),
            registry_fingerprint(),
        ),
        path,
    )
    return path


def load_total_search(
    features: pd.DataFrame,
    totals: Totals,
    directory: Path = SEARCHES_DIR,
    *,
    allow_version_mismatch: bool = False,
) -> TotalSearchResult:
    """The totals search saved for exactly these features and totals, under the current registry.

    Raises:
        ModelLoadError: If none was saved for this data, it was run with other families or search
            spaces (:func:`registry_fingerprint`), or it was built with other library versions
            (unless ``allow_version_mismatch``).
    """
    path = total_search_path(features, totals, directory)
    if not path.exists():
        raise ModelLoadError(
            f"no saved totals search for these features and totals ({path.name}); "
            "run the search once and save it"
        )
    saved: SavedTotalSearch = joblib.load(path)
    if saved.registry != registry_fingerprint():
        raise ModelLoadError(
            "the saved totals search was run with other model families or search spaces; "
            "run the search again"
        )
    if saved.environment != environment() and not allow_version_mismatch:
        raise ModelLoadError(
            "the saved totals search was built with different library versions; "
            "pass allow_version_mismatch=True to load it anyway"
        )
    return saved.result


# ---------------------------------------------------------------------------
# Walk-forward and the backtest predictions
# ---------------------------------------------------------------------------
def default_total_estimators() -> dict[str, object]:
    """Fixed walk-forward members: a Poisson GLM and the three boosters as stumps.

    The same choice as the home-win walk-forward (depth-1 trees, leaves of 100+ games, strong
    L2), fixed rather than searched per fold so walk-forward stays fast. The GLM is the linear
    reference the totals surface is expected to be close to.
    """
    return {
        "Poisson GLM": Pipeline(
            [("scaler", StandardScaler()), ("glm", PoissonRegressor(alpha=0.01, max_iter=3000))]
        ),
        "XGBoost": XGBRegressor(
            objective="count:poisson", n_estimators=400, max_depth=1, learning_rate=0.02,
            min_child_weight=2000, reg_lambda=50, subsample=0.7, colsample_bytree=0.5,
            max_delta_step=0.7, random_state=SEED, n_jobs=N_JOBS, verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            objective="poisson", n_estimators=400, num_leaves=2, learning_rate=0.02,
            min_child_samples=200, reg_lambda=50, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.5, random_state=SEED, verbose=-1, n_jobs=N_JOBS,
        ),
        "CatBoost": CatBoostRegressor(
            loss_function="RMSE", iterations=400, depth=1, learning_rate=0.03,
            l2_leaf_reg=30, rsm=0.5, verbose=False, random_seed=SEED,
            allow_writing_files=False, thread_count=N_JOBS,
        ),
    }  # fmt: skip


def build_total_ensemble(
    x_fit: Features,
    y_fit: Totals,
    x_cal: Features,
    y_cal: Totals,
    estimators: Mapping[str, object] | None = None,
) -> TotalRunsModel:
    """Fit each member, recalibrate it on the calibration slice, weight the blend, fit the size.

    The walk-forward and backtest model: the search's approach (recalibrated members,
    squared-error weights) with fixed hyper-parameters (:func:`default_total_estimators`).
    The members are fitted on the fit slice; the recalibration lines, the weights and the size
    all use the calibration slice (the size is therefore slightly optimistic; measured on the
    walk-forward seasons, the log-score cost is at most 0.002).
    """
    members = [
        recalibrate(clone(estimator).fit(x_fit, y_fit), x_cal, y_cal)
        for estimator in (
            estimators if estimators is not None else default_total_estimators()
        ).values()
    ]
    weights = optimize_ensemble_weights([member.predict(x_cal) for member in members], y_cal)
    blend = MeanEnsemble(members, weights)
    return TotalRunsModel(blend, fit_dispersion(y_cal, blend.predict(x_cal)))


COMPACT_GLM_ALPHA: Final[float] = 0.01
"""L2 strength of the compact model's Poisson GLM (on standardised inputs)."""


def compact_total_estimators() -> dict[str, object]:
    """The compact baseline: one Poisson GLM, the totals twin of the Elo-anchored logistic."""
    return {
        "Poisson GLM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("glm", PoissonRegressor(alpha=COMPACT_GLM_ALPHA, max_iter=3000)),
            ]
        )
    }


def build_compact_total_model(
    x_fit: Features, y_fit: Totals, x_cal: Features, y_cal: Totals
) -> TotalRunsModel:
    """:func:`build_total_ensemble` with the single GLM of :func:`compact_total_estimators`."""
    return build_total_ensemble(x_fit, y_fit, x_cal, y_cal, compact_total_estimators())


def paired_squared_error_difference(
    totals: ArrayLike,
    baseline: ArrayLike,
    candidate: ArrayLike,
    dates: ArrayLike,
    seasons: ArrayLike,
) -> PairedBrierComparison:
    """Candidate minus baseline squared error per game, with a calendar-day bootstrap interval.

    :func:`src.calibration_metrics.paired_brier_difference` applied to expected totals: the
    Brier score is the squared error of a probability, so the same code compares runs.
    Negative means the candidate's expected totals are closer.
    """
    return paired_brier_difference(totals, baseline, candidate, dates, seasons)


class FoldPrediction(NamedTuple):
    """One test season's predicted means and the distribution size of the model behind them."""

    means: Means
    size: float


def fold_totals(
    train: tuple[Features, Totals],
    x_test: Features,
    builder: TotalBuilder,
    calibration_fraction: float = CALIBRATION_FRACTION,
) -> FoldPrediction:
    """Fit on ``train`` (time-ordered fit/calibration split) and predict ``x_test``."""
    x_train, y_train = train
    x_fit, x_cal, y_fit, y_cal = train_test_split(
        x_train, y_train, test_size=calibration_fraction, shuffle=False
    )
    x_fit, x_cal, x_test_filled = fill_with_training_medians(x_fit, x_cal, x_test)
    model = builder(x_fit, y_fit, x_cal, y_cal)
    return FoldPrediction(model.predict(x_test_filled), model.size)


def walk_forward_totals(
    features: Features,
    totals: Totals,
    seasons: pd.Series[int],
    builder: TotalBuilder = build_total_ensemble,
    min_train_seasons: int = 1,
) -> pd.DataFrame:
    """Per-game out-of-sample means, season by season with an expanding window.

    Each season is predicted by a model fitted on every earlier season (missing values filled
    with the fit slice's medians), as :func:`src.run_models.walk_forward_predictions` does.

    Returns:
        One row per test game, indexed like ``features``: ``season``, ``label`` (the actual
        total), ``mean`` and ``size``.

    Raises:
        ValueError: If no season has earlier seasons to train on and games to score.
    """
    labels = pd.Series(np.asarray(totals), index=features.index)
    season_values = pd.Series(np.asarray(seasons), index=features.index)
    folds: list[pd.DataFrame] = []
    for test_season in sorted(season_values.unique())[min_train_seasons:]:
        in_train, in_test = season_values < test_season, season_values == test_season
        if not in_train.any() or not in_test.any():
            continue
        prediction = fold_totals(
            (
                features[in_train].reset_index(drop=True),
                labels[in_train].reset_index(drop=True),
            ),
            features[in_test].reset_index(drop=True),
            builder,
        )
        folds.append(
            pd.DataFrame(
                {
                    "season": test_season,
                    "label": labels[in_test],
                    "mean": prediction.means,
                    "size": prediction.size,
                },
                index=features.index[in_test],
            )
        )
    if not folds:
        raise ValueError(
            f"no season has {min_train_seasons} earlier season(s) to train on and games to score"
        )
    return pd.concat(folds)


class TotalFold(BaseModel):
    """Out-of-sample scores for one test season, with the training-mean baseline."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    season: int
    n_train: int
    n_test: int
    mse: float
    rmse: float
    mae: float
    bias: float
    poisson_deviance: float
    log_score: float
    baseline_mse: float
    """Squared error of predicting every game at the training seasons' mean total."""


def total_season_table(
    games: pd.DataFrame, totals: Totals, seasons: pd.Series[int]
) -> pd.DataFrame:
    """Season-by-season scores of :func:`walk_forward_totals` output.

    Args:
        games: Its output.
        totals: Every row's total of the full frame, aligned by position with ``seasons``.
        seasons: Every row's season of the full frame.
    """
    total_values = np.asarray(totals, dtype=np.float64)
    season_values = np.asarray(seasons)
    rows: list[TotalFold] = []
    for test_season in sorted(games["season"].unique()):
        fold = games[games["season"] == test_season]
        earlier = season_values < test_season
        metrics = total_metrics(fold["label"], fold["mean"], fold["size"].to_numpy())
        rows.append(
            TotalFold(
                season=int(test_season),
                n_train=int(earlier.sum()),
                n_test=metrics.games,
                mse=metrics.mse,
                rmse=metrics.rmse,
                mae=metrics.mae,
                bias=metrics.bias,
                poisson_deviance=metrics.poisson_deviance,
                log_score=metrics.log_score,
                baseline_mse=squared_error(
                    fold["label"], np.full(len(fold), total_values[earlier].mean())
                ),
            )
        )
    return pd.DataFrame([row.model_dump() for row in rows]).set_index("season")
