"""Model search, calibration, ensembling and walk-forward evaluation.

In plain words: trains many kinds of model, keeps the best, and tests it on seasons it has never
seen.

:func:`run_all_models` searches a registry of classifiers for the best Brier score under
time-series cross-validation, calibrates each on a held-out slice (Platt/sigmoid and
isotonic, keeping whichever calibrates better on a clean selection slice), builds a
Brier-weighted soft-voting ensemble of the boosters, fits base-rate shrinkage, picks the
winner on the selection slice and returns everything — with each model's test Brier as an
honest holdout score — in a :class:`ModelSearchResult`. :func:`walk_forward_validation`
gives the season-by-season estimate. Printing and plotting live in
:mod:`src.modeling.reporting`; reliability tables in :mod:`src.modeling.calibration_metrics`.

The models, their settings and the search itself are shared with NBA and live in the
``sports_core`` package (:mod:`sports_core.model_lists`, :mod:`sports_core.model_search`); this
module adds the seed, the decision threshold and the walk-forward evaluation.

Brier-focused design choices:

1. the calibration method is chosen per model on a clean selection slice;
2. regularised hyper-parameter spaces are explored by randomised search;
3. ensemble weights minimise Brier rather than averaging;
4. the deployed model is shrunk toward the base rate;
5. the winner is chosen on the selection slice, never on the test set.

Every split is positional, so the rows must be in time order (the model frame is sorted
by game time).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Final, Literal, NamedTuple, TypeAlias

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import (
    train_test_split,
)
from sports_core import model_search
from sports_core.model_lists import ModelSpec as ModelSpec
from sports_core.model_lists import classifier_models
from sports_core.model_search import Features as Features
from sports_core.model_search import FloatArray, SearchSettings, run_classifier_search
from sports_core.model_search import Labels as Labels
from sports_core.model_search import ModelSearchResult as ModelSearchResult
from sports_core.model_search import ModelSearchScore as ModelSearchScore
from sports_core.model_search import ProbabilityModel as ProbabilityModel
from sports_core.model_search import ShrinkageFit as ShrinkageFit
from sports_core.model_search import calibrate_prefit as calibrate_prefit
from sports_core.model_search import home_win_probability as home_win_probability
from sports_core.model_search import optimize_ensemble_weights as optimize_ensemble_weights
from xgboost import XGBClassifier

from src.core.config import get_logger, get_settings

logger = get_logger(__name__)

SEED: Final[int] = 2025
CALIBRATION_FRACTION: Final[float] = 0.2
"""Tail share of the training seasons used for calibration in walk-forward evaluation."""

N_JOBS: Final[int] = get_settings().runtime.n_jobs
"""CPU cap for model search and permutation importance (env ``BASEBALL_N_JOBS``)."""

DECISION_THRESHOLD: Final[float] = 0.534
"""Probability above which a game is called a home win.

A fixed historical home-win base rate (June–September games), not recomputed from the
data: a home win is called only when the model is more confident than the home-field
prior. Affects accuracy only, never Brier, log-loss or AUC. Shared by the leaderboard and
every ``predict`` so they cannot drift.
"""


Probabilities: TypeAlias = FloatArray

SEARCH_SETTINGS: Final[SearchSettings] = SearchSettings(seed=SEED, n_jobs=N_JOBS)
"""What the shared search (:mod:`sports_core.model_search`) takes from this project."""

EstimatorBuilder: TypeAlias = Callable[[Features, Labels, Features, Labels], ProbabilityModel]
"""``(x_fit, y_fit, x_cal, y_cal) -> fitted, calibrated model``."""


# ---------------------------------------------------------------------------
# The model search (shared code, with this project's settings)
# ---------------------------------------------------------------------------
class ProbabilityEnsemble(model_search.ProbabilityEnsemble):
    """The shared blend, calling a home win at :data:`DECISION_THRESHOLD`."""

    decision_threshold = DECISION_THRESHOLD


class ShrinkageWrapper(model_search.ShrinkageWrapper):
    """The shared pull toward the base rate, calling a home win at :data:`DECISION_THRESHOLD`."""

    decision_threshold = DECISION_THRESHOLD


def build_model_registry() -> dict[str, ModelSpec]:
    """The families :func:`run_all_models` searches (:func:`sports_core.model_lists.classifier_models`)."""
    return classifier_models(SEED)


def underlying_estimator(model: CalibratedClassifierCV) -> object:
    """The fitted estimator inside a calibrated model."""
    estimator: object = model.estimator
    return estimator


def run_all_models(
    x_train: Features,
    x_test: Features,
    y_train: Labels,
    y_test: Labels,
    registry: Mapping[str, ModelSpec] | None = None,
    show_progress: bool = True,
) -> ModelSearchResult:
    """:func:`sports_core.model_search.run_classifier_search` with this project's settings.

    The selection slice that picks the winner is small (~20% of the training rows), so close
    runners-up can swap places between runs of different data;
    :func:`walk_forward_validation` is the season-by-season estimate.

    Args:
        x_train: Training features, in time order.
        x_test: Holdout features.
        y_train: Training labels aligned to ``x_train``.
        y_test: Holdout labels aligned to ``x_test``.
        registry: Model families to search; defaults to :func:`build_model_registry`.
        show_progress: Show a bar counting the model families searched so far.
    """
    return run_classifier_search(
        x_train,
        x_test,
        y_train,
        y_test,
        registry if registry is not None else build_model_registry(),
        SEARCH_SETTINGS,
        show_progress,
        ProbabilityEnsemble,
        ShrinkageWrapper,
    )


# ---------------------------------------------------------------------------
# Walk-forward evaluation
# ---------------------------------------------------------------------------
class BoosterCapacity(BaseModel):
    """Tree size and minimum leaf size of the ``shallow`` walk-forward boosters.

    CatBoost's default symmetric trees have no minimum leaf size, so only its depth is set.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    xgboost_max_depth: PositiveInt = 2
    lightgbm_num_leaves: int = Field(default=7, ge=2)
    """2 leaves = a stump (depth 1); LightGBM grows leaf-wise, so leaves, not depth, cap size."""
    catboost_depth: PositiveInt = 3
    xgboost_min_child_weight: float = Field(default=100.0, gt=0)
    """Minimum hessian per leaf; with p ≈ 0.5 each game adds ~0.25, so 100 ≈ 400 games."""
    lightgbm_min_child_samples: PositiveInt = 200


SHALLOW_CAPACITY: Final[BoosterCapacity] = BoosterCapacity()
STUMP_CAPACITY: Final[BoosterCapacity] = BoosterCapacity(
    xgboost_max_depth=1, lightgbm_num_leaves=2, catboost_depth=1
)
"""Depth-1 trees (one split each): an additive model with no feature interactions."""

EnsembleCapacity: TypeAlias = Literal["stumps", "shallow", "deep"]
DEFAULT_ENSEMBLE_CAPACITY: Final[EnsembleCapacity] = "stumps"
"""Booster preset for walk-forward and the backtest.

Each step was adopted on 2026-09-27 under the pre-registered rule (choose on 2017-2021,
confirm on 2022-2025, June-September, paired date-block bootstrap), V2 walk-forward Brier:

* ``deep`` -> ``shallow``: 0.24465 -> 0.24143 (-0.0032, CI -0.0045..-0.0020, 4/4 seasons)
  on 2017-2021; 0.24455 -> 0.24264 (-0.0019, CI -0.0028..-0.0010, 4/4) on 2022-2025.
* ``shallow`` -> ``stumps`` (depth-1 trees, same leaf sizes): 0.24143 -> 0.24082 (-0.0006,
  CI -0.0012..-0.0001, 3/4) and 0.24264 -> 0.24208 (-0.0006, CI -0.0010..-0.0001, 4/4).
  Smaller minimum leaves (XGBoost 50/20, LightGBM 100/50) did worse at either depth.

``shallow`` and ``deep`` are kept to reproduce results recorded before each change.
"""


def default_ensemble_estimators(
    capacity: EnsembleCapacity = DEFAULT_ENSEMBLE_CAPACITY,
) -> dict[str, object]:
    """Fixed configurations for the three ensemble boosters.

    Fixed rather than searched per fold, so walk-forward stays fast. ``stumps`` (the
    default) are depth-1 trees — an additive model with no feature interactions;
    ``shallow`` follows the registry's capacity budget (depth 2-3); both use leaves of
    100+ games and strong L2 (:data:`STUMP_CAPACITY`, :data:`SHALLOW_CAPACITY`). ``deep`` is
    the original default (depth 4-6, small leaves, no extra L2), which overfits. Threads
    are capped at :data:`N_JOBS`.
    """
    if capacity == "deep":
        return {
            "XGBoost": XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", n_estimators=200,
                max_depth=4, learning_rate=0.05, random_state=SEED, n_jobs=N_JOBS, verbosity=0,
            ),
            "LightGBM": LGBMClassifier(
                objective="binary", n_estimators=500, num_leaves=31, learning_rate=0.05,
                random_state=SEED, verbose=-1, n_jobs=N_JOBS,
            ),
            "CatBoost": CatBoostClassifier(
                loss_function="Logloss", iterations=500, depth=6, learning_rate=0.05,
                verbose=False, random_seed=SEED, allow_writing_files=False, thread_count=N_JOBS,
            ),
        }  # fmt: skip
    return shallow_ensemble_estimators(STUMP_CAPACITY if capacity == "stumps" else SHALLOW_CAPACITY)


def shallow_ensemble_estimators(
    capacity: BoosterCapacity = SHALLOW_CAPACITY,
) -> dict[str, object]:
    """The regularised boosters (``stumps`` / ``shallow`` presets), sized by ``capacity``."""
    return {
        "XGBoost": XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", n_estimators=400,
            max_depth=capacity.xgboost_max_depth, learning_rate=0.02,
            min_child_weight=capacity.xgboost_min_child_weight, reg_lambda=50, subsample=0.7,
            colsample_bytree=0.5, random_state=SEED, n_jobs=N_JOBS, verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            objective="binary", n_estimators=400, num_leaves=capacity.lightgbm_num_leaves,
            learning_rate=0.02, min_child_samples=capacity.lightgbm_min_child_samples,
            reg_lambda=50, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
            random_state=SEED, verbose=-1, n_jobs=N_JOBS,
        ),
        "CatBoost": CatBoostClassifier(
            loss_function="Logloss", iterations=400, depth=capacity.catboost_depth,
            learning_rate=0.03, l2_leaf_reg=30, rsm=0.5, verbose=False, random_seed=SEED,
            allow_writing_files=False, thread_count=N_JOBS,
        ),
    }  # fmt: skip


def build_calibrated_ensemble(
    x_fit: Features,
    y_fit: Labels,
    x_cal: Features,
    y_cal: Labels,
    estimators: Mapping[str, object] | None = None,
    calibrate: Callable[[object, Features, Labels], ProbabilityModel] | None = None,
) -> ProbabilityEnsemble:
    """Fit each booster, sigmoid-calibrate it on the calibration slice, weight the vote.

    This is the walk-forward and backtest model: the *approach* of :func:`run_all_models`'
    ensemble (calibrated boosters, Brier-optimised weights) with fixed hyper-parameters
    (:func:`default_ensemble_estimators`, the ``stumps`` preset) and sigmoid calibration only — no per-fold search
    or isotonic option — so it estimates the ensemble approach, not the exact searched
    model. Each estimator is cloned before fitting, so the caller's objects stay unfitted.
    ``calibrate`` replaces the sigmoid with another calibrator of the same fitted booster.
    """
    boosters = estimators if estimators is not None else default_ensemble_estimators()
    members: list[ProbabilityModel] = []
    for estimator in boosters.values():
        fitted = clone(estimator).fit(x_fit, y_fit)
        members.append(
            calibrate_prefit(fitted, "sigmoid", x_cal, y_cal)
            if calibrate is None
            else calibrate(fitted, x_cal, y_cal)
        )
    member_probabilities = [home_win_probability(member, x_cal) for member in members]
    weights = optimize_ensemble_weights(member_probabilities, y_cal)
    return ProbabilityEnsemble(members, weights).fit(x_cal, y_cal)


class WalkForwardFold(BaseModel):
    """Out-of-sample metrics for one test season."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    season: int
    n_train: int
    n_test: int
    accuracy: float
    log_loss: float
    brier: float
    roc_auc: float


def fill_with_training_medians(x_fit: Features, *others: Features) -> tuple[Features, ...]:
    """Fill missing values with the fit slice's medians (then 0 for all-missing columns)."""
    medians = x_fit.median()
    return tuple(frame.fillna(medians).fillna(0) for frame in (x_fit, *others))


class SeasonFold[Label: (int, float)](NamedTuple):
    """One walk-forward fold: a test season and every earlier season to train on."""

    season: int
    """The test season, as the seasons column holds it."""
    train: tuple[Features, pd.Series[Label]]
    """Features and labels of every earlier season, re-indexed from 0."""
    x_test: Features
    """The test season's features, re-indexed from 0."""
    test_labels: pd.Series[Label]
    """The test season's labels, indexed like the caller's features."""


def season_folds[Label: (int, float)](
    features: Features,
    labels: pd.Series[Label] | NDArray[np.generic],
    seasons: pd.Series[int] | NDArray[np.generic],
    min_train_seasons: int = 1,
) -> Iterator[SeasonFold[Label]]:
    """The expanding-window folds every walk-forward shares, oldest test season first.

    ``labels`` and ``seasons`` are aligned to ``features`` by position. A season with no
    earlier season to train on, or no games, is skipped.
    """
    label_values: pd.Series[Label] = pd.Series(np.asarray(labels), index=features.index)
    season_values = pd.Series(np.asarray(seasons), index=features.index)
    for test_season in sorted(season_values.unique())[min_train_seasons:]:
        in_train, in_test = season_values < test_season, season_values == test_season
        if not in_train.any() or not in_test.any():
            continue
        yield SeasonFold(
            test_season,
            (
                features[in_train].reset_index(drop=True),
                label_values[in_train].reset_index(drop=True),
            ),
            features[in_test].reset_index(drop=True),
            label_values[in_test],
        )


def concat_folds(folds: Sequence[pd.DataFrame], min_train_seasons: int) -> pd.DataFrame:
    """The folds' prediction rows as one frame.

    Raises:
        ValueError: If there is no fold, i.e. no season had both earlier training seasons and
            games to score.
    """
    if not folds:
        raise ValueError(
            f"no season has {min_train_seasons} earlier season(s) to train on and games to score"
        )
    return pd.concat(folds)


class FoldSlices[Label: (int, float)](NamedTuple):
    """A fold's training rows split in time order, and all three slices filled."""

    x_fit: Features
    y_fit: pd.Series[Label]
    x_cal: Features
    y_cal: pd.Series[Label]
    x_test: Features


def fold_slices[Label: (int, float)](
    train: tuple[Features, pd.Series[Label]], x_test: Features, calibration_fraction: float
) -> FoldSlices[Label]:
    """Split ``train`` into fit and calibration slices (the tail), filled with the fit medians."""
    x_train, y_train = train
    x_fit, x_cal, y_fit, y_cal = train_test_split(
        x_train, y_train, test_size=calibration_fraction, shuffle=False
    )
    x_fit, x_cal, x_test_filled = fill_with_training_medians(x_fit, x_cal, x_test)
    return FoldSlices(x_fit, y_fit, x_cal, y_cal, x_test_filled)


def fold_probabilities(
    train: tuple[Features, Labels],
    x_test: Features,
    estimator_builder: EstimatorBuilder,
    calibration_fraction: float,
) -> Probabilities:
    """Fit on ``train`` (time-ordered fit/calibration split) and predict ``x_test``."""
    slices = fold_slices(train, x_test, calibration_fraction)
    model = estimator_builder(slices.x_fit, slices.y_fit, slices.x_cal, slices.y_cal)
    return home_win_probability(model, slices.x_test)


def season_metrics(
    season: int, n_train: int, labels: Labels, probabilities: Probabilities
) -> WalkForwardFold:
    """Out-of-sample metrics for one test season's games."""
    calls = (np.asarray(probabilities) >= DECISION_THRESHOLD).astype(int)
    return WalkForwardFold(
        season=season,
        n_train=n_train,
        n_test=len(labels),
        accuracy=float(accuracy_score(labels, calls)),
        log_loss=float(log_loss(labels, probabilities)),
        brier=float(brier_score_loss(labels, probabilities)),
        roc_auc=float(roc_auc_score(labels, probabilities)),
    )


def walk_forward_predictions(
    features: Features,
    labels: Labels,
    seasons: pd.Series[int],
    estimator_builder: EstimatorBuilder = build_calibrated_ensemble,
    min_train_seasons: int = 1,
    calibration_fraction: float = CALIBRATION_FRACTION,
) -> pd.DataFrame:
    """Per-game out-of-sample probabilities from the same folds as :func:`walk_forward_validation`.

    Returns:
        One row per test game, indexed like ``features``, with ``season``, ``label`` and
        ``probability`` — for paired, game-by-game model comparisons.

    Raises:
        ValueError: If no season has both earlier training seasons and games to score.
    """
    folds = [
        pd.DataFrame(
            {
                "season": fold.season,
                "label": fold.test_labels,
                "probability": fold_probabilities(
                    fold.train, fold.x_test, estimator_builder, calibration_fraction
                ),
            },
            index=fold.test_labels.index,
        )
        for fold in season_folds(features, labels, seasons, min_train_seasons)
    ]
    return concat_folds(folds, min_train_seasons)


def walk_forward_validation(
    features: Features,
    labels: Labels,
    seasons: pd.Series[int],
    estimator_builder: EstimatorBuilder = build_calibrated_ensemble,
    min_train_seasons: int = 1,
    calibration_fraction: float = CALIBRATION_FRACTION,
) -> pd.DataFrame:
    """Expanding-window, season-by-season out-of-sample evaluation.

    Each season after the first ``min_train_seasons`` is scored by a model trained on
    every earlier season and calibrated on the tail of that training data — showing
    whether the edge is stable across seasons or one lucky split. The metrics are
    computed from :func:`walk_forward_predictions`, so both always share their folds.

    Args:
        features: Feature columns, in time order.
        labels: Home-win labels, aligned to ``features`` by position.
        seasons: Each row's season, aligned to ``features`` by position.
        estimator_builder: Builds the fitted model; defaults to the deployed ensemble.
        min_train_seasons: Seasons that must precede the first test season.
        calibration_fraction: Tail share of the training rows used for calibration.

    Returns:
        One row per test season (indexed by season) with
        ``n_train, n_test, accuracy, log_loss, brier, roc_auc``.

    Raises:
        ValueError: If no season has both earlier training seasons and games to score.
    """
    games = walk_forward_predictions(
        features, labels, seasons, estimator_builder, min_train_seasons, calibration_fraction
    )
    return season_table(games, seasons)


def season_table(games: pd.DataFrame, seasons: pd.Series[int]) -> pd.DataFrame:
    """Season-by-season metrics of :func:`walk_forward_predictions` output.

    Args:
        games: That function's output: ``season``, ``label`` and ``probability`` per game.
        seasons: Each row's season of the full feature frame, aligned by position; the
            training rows of a test season are those with an earlier season.

    Returns:
        One row per test season (indexed by season), as :func:`walk_forward_validation`.
    """
    season_values = np.asarray(seasons)
    folds = []
    for test_season in sorted(games["season"].unique()):
        fold = games[games["season"] == test_season]
        folds.append(
            season_metrics(
                int(test_season),
                int((season_values < test_season).sum()),
                fold["label"],
                fold["probability"].to_numpy(),
            )
        )
    return pd.DataFrame([fold.model_dump() for fold in folds]).set_index("season")
