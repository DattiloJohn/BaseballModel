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

Brier-focused design choices, all made here:

1. the calibration method is chosen per model on a clean selection slice;
2. regularised hyper-parameter spaces are explored by randomised search;
3. ensemble weights minimise Brier rather than averaging;
4. the deployed model is shrunk toward the base rate;
5. the winner is chosen on the selection slice, never on the test set.

Every split is positional, so the rows must be in time order (the model frame is sorted
by game time).
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Final, Literal, NamedTuple, Protocol, TypeAlias, runtime_checkable

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from scipy.optimize import minimize, minimize_scalar
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TimeSeriesSplit,
    train_test_split,
)
from sklearn.model_selection import ParameterGrid as GridCandidates
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm  # type: ignore[import-untyped]  # no stubs installed
from xgboost import XGBClassifier

from src.core.config import get_logger, get_settings

logger = get_logger(__name__)

SEED: Final[int] = 2025
CV_SPLITS: Final[int] = 5
SCORING: Final[str] = "neg_brier_score"
CALIBRATION_SLICE_FRACTION: Final[float] = 0.2
"""Share of the training rows (after the fit slice) used to fit calibrators."""
SELECTION_SLICE_FRACTION: Final[float] = 0.2
"""Final share of the training rows used to choose calibration, weights and shrinkage."""
CALIBRATION_FRACTION: Final[float] = 0.2
"""Tail share of the training seasons used for calibration in walk-forward evaluation."""
CALIBRATION_METHODS: Final[tuple[str, ...]] = ("sigmoid", "isotonic")
SHRINKAGE_IDENTITY_THRESHOLD: Final[float] = 0.999
"""Shrinkage weights at or above this are treated as no shrinkage."""

N_JOBS: Final[int] = get_settings().runtime.n_jobs
"""CPU cap for model search and permutation importance (env ``BASEBALL_N_JOBS``)."""

DECISION_THRESHOLD: Final[float] = 0.534
"""Probability above which a game is called a home win.

A fixed historical home-win base rate (June–September games), not recomputed from the
data: a home win is called only when the model is more confident than the home-field
prior. Affects accuracy only, never Brier, log-loss or AUC. Shared by the leaderboard and
every ``predict`` so they cannot drift.
"""

ENSEMBLE_NAME: Final[str] = "Ensemble (XGB+LGBM+Cat)"
ENSEMBLE_MEMBERS: Final[tuple[str, ...]] = ("XGBoost", "LightGBM", "CatBoost")

Features: TypeAlias = pd.DataFrame
Labels: TypeAlias = "pd.Series[int]"
Probabilities: TypeAlias = NDArray[np.float64]


@runtime_checkable
class ProbabilityModel(Protocol):
    """Anything that returns ``(n, 2)`` class probabilities."""

    def predict_proba(self, features: Features) -> Probabilities:
        """Probabilities of (away win, home win) for each row."""
        ...


EstimatorBuilder: TypeAlias = Callable[[Features, Labels, Features, Labels], ProbabilityModel]
"""``(x_fit, y_fit, x_cal, y_cal) -> fitted, calibrated model``."""


def home_win_probability(model: ProbabilityModel, features: Features) -> Probabilities:
    """The model's home-win probability for each row."""
    probabilities: Probabilities = model.predict_proba(features)[:, 1]
    return probabilities


# ---------------------------------------------------------------------------
# Composite estimators
# ---------------------------------------------------------------------------
class ProbabilityEnsemble(ClassifierMixin, BaseEstimator):  # type: ignore[misc]  # sklearn is untyped
    """Weighted soft vote over already-fitted members' calibrated probabilities.

    ``weights`` (convex, summing to 1) are optimised for Brier; ``None`` averages.
    Every member is calibrated, so the blend stays calibrated while its variance shrinks.
    """

    def __init__(
        self,
        members: Sequence[ProbabilityModel] | None = None,
        weights: NDArray[np.float64] | None = None,
    ) -> None:
        """Store the fitted members and their weights (``None`` = equal weights)."""
        self.members = members
        self.weights = weights

    def fit(self, features: Features, labels: Labels | None = None) -> ProbabilityEnsemble:
        """Mark the ensemble fitted; the members already are."""
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: Features) -> Probabilities:
        """Weighted average of the members' class probabilities.

        Raises:
            ValueError: If the ensemble has no members.
        """
        members = list(self.members or [])
        if not members:
            raise ValueError("ProbabilityEnsemble has no members")
        stacked = np.stack([member.predict_proba(features) for member in members])  # (M, n, 2)
        weights: NDArray[np.float64]
        if self.weights is None:
            weights = np.full(len(members), 1 / len(members), dtype=np.float64)
        else:
            weights = np.asarray(self.weights, dtype=np.float64)
        blended = np.asarray(np.tensordot(weights, stacked, axes=(0, 0)), dtype=np.float64)
        return blended

    def predict(self, features: Features) -> NDArray[np.int64]:
        """Home win (1) when the blended probability reaches :data:`DECISION_THRESHOLD`."""
        calls: NDArray[np.int64] = (
            self.predict_proba(features)[:, 1] >= DECISION_THRESHOLD
        ).astype(int)
        return calls


class ShrinkageWrapper(ClassifierMixin, BaseEstimator):  # type: ignore[misc]  # sklearn is untyped
    """Blend a model's home-win probability toward the base rate.

    ``p' = weight * p + (1 - weight) * base_rate``. A slightly overconfident model (common
    on a low-signal target) scores a lower Brier when shrunk; ``weight = 1`` is the
    identity, so the optimiser can always decline to shrink.
    """

    def __init__(
        self, model: ProbabilityModel | None = None, weight: float = 1.0, base_rate: float = 0.5
    ) -> None:
        """Store the fitted model, the blend weight and the base rate to shrink toward."""
        self.model = model
        self.weight = weight
        self.base_rate = base_rate

    def fit(self, features: Features, labels: Labels | None = None) -> ShrinkageWrapper:
        """Mark the wrapper fitted; the wrapped model already is."""
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: Features) -> Probabilities:
        """Class probabilities after shrinkage."""
        if self.model is None:
            raise ValueError("ShrinkageWrapper has no model to wrap")
        home = home_win_probability(self.model, features)
        home = self.weight * home + (1 - self.weight) * self.base_rate
        shrunk: Probabilities = np.column_stack([1 - home, home])
        return shrunk

    def predict(self, features: Features) -> NDArray[np.int64]:
        """Home win (1) when the shrunk probability reaches :data:`DECISION_THRESHOLD`."""
        calls: NDArray[np.int64] = (
            self.predict_proba(features)[:, 1] >= DECISION_THRESHOLD
        ).astype(int)
        return calls


def optimize_ensemble_weights(
    member_probabilities: Sequence[Probabilities], labels: Labels
) -> NDArray[np.float64]:
    """Convex weights (non-negative, summing to 1) minimising the blend's Brier score.

    Falls back to equal weights if the optimiser does not converge.
    """
    probability_matrix = np.column_stack(member_probabilities)
    outcomes = np.asarray(labels, dtype=float)
    member_count = probability_matrix.shape[1]
    equal_weights = np.full(member_count, 1 / member_count)
    solution = minimize(
        lambda weights: np.mean((probability_matrix @ weights - outcomes) ** 2),
        equal_weights,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * member_count,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
    )
    if not solution.success:
        logger.warning(
            "ensemble weights did not converge (%s); using equal weights", solution.message
        )
        return equal_weights
    weights: NDArray[np.float64] = solution.x
    return weights


def optimize_shrinkage(probabilities: Probabilities, labels: Labels, base_rate: float) -> float:
    """Blend weight in [0, 1] minimising the Brier score of ``w*p + (1-w)*base_rate``."""
    predicted = np.asarray(probabilities, dtype=float)
    outcomes = np.asarray(labels, dtype=float)
    solution = minimize_scalar(
        lambda weight: np.mean((weight * predicted + (1 - weight) * base_rate - outcomes) ** 2),
        bounds=(0.0, 1.0),
        method="bounded",
    )
    return float(solution.x)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
ParameterGrid: TypeAlias = dict[str, list[object]]


class ModelSpec(BaseModel):
    """One model family: an unfitted estimator, its search space and search budget."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    estimator: object
    parameter_space: ParameterGrid | list[ParameterGrid]
    search_iterations: PositiveInt | None
    """Randomised-search samples; ``None`` searches the full grid."""


def _linear_specs() -> dict[str, ModelSpec]:
    return {
        "LDA": ModelSpec(
            estimator=Pipeline(
                [("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis())]
            ),
            parameter_space=[
                # the svd solver cannot shrink; only lsqr/eigen can
                {"lda__solver": ["svd"], "lda__shrinkage": [None]},
                # shrinkage is this family's only capacity control, and LDA generalises
                # best in the registry — give it room to shrink hard
                {
                    "lda__solver": ["lsqr", "eigen"],
                    "lda__shrinkage": [None, "auto", 0.1, 0.25, 0.5, 0.75],
                },
            ],
            search_iterations=None,
        ),
        # LDA winning says the surface is near-linear, but its only knob is shrinkage;
        # this gives the linear family a real L2 path and an L1 path that can drop
        # features. saga (elastic net) is far slower here for no measured gain.
        "Logistic": ModelSpec(
            estimator=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
                ]
            ),
            parameter_space=[
                {
                    "lr__penalty": ["l2"],
                    "lr__solver": ["lbfgs"],
                    "lr__C": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0],
                },
                {
                    "lr__penalty": ["l1"],
                    "lr__solver": ["liblinear"],
                    "lr__C": [0.003, 0.01, 0.03, 0.1, 1.0],
                },
            ],
            search_iterations=None,
        ),
    }


def _booster_specs() -> dict[str, ModelSpec]:
    return {
        "XGBoost": ModelSpec(
            estimator=XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                random_state=SEED, n_jobs=1, verbosity=0,
            ),
            parameter_space={
                "n_estimators": [200, 400, 800, 2000],
                "max_depth": [1, 2, 3, None],  # depth 1 = additive stumps
                "learning_rate": [0.001, 0.005, 0.01, 0.02, 0.03],
                "subsample": [0.5, 0.6, 0.7],
                "colsample_bytree": [0.3, 0.4, 0.5],
                "colsample_bylevel": [0.5, 0.7, 1.0],
                # ~13.5k rows: a leaf holding <100 games is fitting individual games
                "min_child_weight": [100, 200, 400],
                "reg_lambda": [50, 150, 400, 1000],
                "reg_alpha": [0, 1, 10],
                # minimum loss reduction to split: refuses marginal splits outright
                "gamma": [0, 0.5, 2.0],
            },
            search_iterations=60,
        ),
        "LightGBM": ModelSpec(
            estimator=LGBMClassifier(
                objective="binary", random_state=SEED, verbose=-1, n_jobs=1, subsample_freq=1
            ),
            parameter_space={
                "n_estimators": [200, 400, 800, 2000],
                "num_leaves": [3, 5, 7, 15],  # 63 leaves on this little signal memorises
                "max_depth": [2, 3, -1],
                "learning_rate": [0.005, 0.01, 0.02],
                "subsample": [0.5, 0.6, 0.7],
                "colsample_bytree": [0.3, 0.4, 0.5],
                "min_child_samples": [200, 400, 800],
                "reg_lambda": [50, 150, 400, 1000],
                "reg_alpha": [0, 1, 10],
                "min_split_gain": [0.0, 0.5, 2.0],  # LightGBM's gamma
                # pulls leaf values toward their parent: shrinks exactly the
                # small-sample leaves early-season features produce
                "path_smoothing": [0.0, 1.0, 10.0],
                "extra_trees": [False, True],
            },
            search_iterations=60,
        ),
        "CatBoost": ModelSpec(
            estimator=CatBoostClassifier(
                loss_function="Logloss", eval_metric="Logloss", verbose=False,
                random_seed=SEED, thread_count=1, bootstrap_type="Bernoulli",
                allow_writing_files=False,
            ),
            parameter_space={
                "iterations": [200, 400, 800],
                "depth": [1, 2, 3, 4],
                "learning_rate": [0.005, 0.01, 0.02],
                "l2_leaf_reg": [10, 30, 100, 300],
                "random_strength": [1.0, 5.0, 20.0],  # split-score noise
                "rsm": [0.3, 0.4, 0.5],
                "subsample": [0.5, 0.7],  # needs the Bernoulli bootstrap
                "border_count": [32, 64, 128],  # feature discretisation
                "leaf_estimation_iterations": [1, 5],
            },
            search_iterations=50,
        ),
    }  # fmt: skip


def _tree_specs() -> dict[str, ModelSpec]:
    return {
        "Random Forest": ModelSpec(
            estimator=RandomForestClassifier(random_state=SEED, n_jobs=1),
            parameter_space={
                "n_estimators": [300, 500, 1000, 2000],
                # unlimited depth grew pure leaves: train Brier 0.2253, worst test Brier
                "max_depth": [3, 4, 6, 8, 10, 20],
                "min_samples_leaf": [50, 100, 200, 400],
                "min_samples_split": [20, 50, 100],
                "max_features": ["sqrt", 0.2, 0.3, 0.5],
                "max_samples": [0.5, 0.7, 0.9],
                "ccp_alpha": [0.0, 1e-5, 1e-4],
                "criterion": ["gini", "log_loss"],  # log_loss splits on the scored metric
            },
            search_iterations=40,
        ),
        "Gradient Boosting": ModelSpec(
            estimator=GradientBoostingClassifier(random_state=SEED),
            parameter_space={
                "n_estimators": [200, 400, 800, 2000],
                "learning_rate": [0.001, 0.005, 0.01, 0.02],
                "max_depth": [1, 2, 5, 10, 20, 40],
                "subsample": [0.5, 0.6, 0.8],
                "min_samples_leaf": [50, 100, 200, 400],
                "min_samples_split": [20, 50, 100],
                "max_features": ["sqrt", 0.3, 0.5],
                "ccp_alpha": [0.0, 1e-5, 1e-4],
            },
            search_iterations=40,
        ),
        "HistGradientBoosting": ModelSpec(
            # early_stopping='auto' would switch on above 10,000 rows with a random
            # validation slice; the other boosters have no internal stopping either
            estimator=HistGradientBoostingClassifier(random_state=SEED, early_stopping=False),
            parameter_space={
                "learning_rate": [0.001, 0.005, 0.01, 0.02],
                "max_iter": [200, 400, 800, 2000],
                "max_leaf_nodes": [3, 7, 15, 20],
                "max_depth": [2, 3, None],
                "l2_regularization": [10.0, 50.0, 150.0, 500.0],
                "min_samples_leaf": [100, 200, 400, 800],
                "max_features": [0.3, 0.5, 1.0],
                "max_bins": [32, 64, 255],  # coarser bins = fewer candidate splits
            },
            search_iterations=40,
        ),
        # AdaBoost (SAMME) reweights the games it gets wrong, and on a near coin-flip
        # target most of those are noise; small learning rates and shallow trees with
        # large leaves keep it from chasing them. Its raw probabilities are weighted vote
        # shares, not calibrated probabilities (on the V2 features they are too extreme:
        # test Brier 0.2450 raw vs 0.2439 calibrated), which calibration corrects.
        "AdaBoost": ModelSpec(
            # AdaBoost seeds every tree from its own random_state, so the tree needs none
            estimator=AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1), random_state=SEED
            ),
            parameter_space={
                "n_estimators": [50, 100, 200, 400, 800],
                "learning_rate": [0.01, 0.03, 0.1, 0.3, 1.0],
                "estimator__max_depth": [1, 2, 3],  # depth 1 = additive stumps
                "estimator__min_samples_leaf": [50, 100, 200, 400],
            },
            search_iterations=30,
        ),
    }


def _neural_specs() -> dict[str, ModelSpec]:
    # A small MLP ties the linear models (0.2431 vs Logistic's 0.2430 on the temporal
    # holdout) at ~30x the fit cost: a check on "this target is basically linear".
    #   * Architectures stay small — a 100-unit layer has more parameters than the
    #     problem has signal; 32 units is the ceiling.
    #   * alpha tops out at 5: 0.1 -> 0.2441, 1 -> 0.2433, 10 -> 0.2482, >=100 -> the
    #     base rate (the penalty crushes the net to a constant).
    #   * early_stopping=True: training stops once validation *accuracy* has not
    #     improved by tol=1e-6 for 10 or 20 epochs (searched). The validation slice is a
    #     random 10% or 20% (searched) of each CV training fold — never the fold being
    #     scored, so nothing leaks into the CV score — but it mixes seasons and monitors
    #     accuracy rather than Brier, the metric everything else here optimises. max_iter
    #     is a ceiling the stopping rule reaches first (the ConvergenceWarning it could
    #     raise is silenced in :func:`search_models`).
    #   * Scaled inputs, so high-variance columns do not dominate.
    return {
        "MLP": ModelSpec(
            estimator=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPClassifier(
                            solver="adam", random_state=SEED, early_stopping=True,
                            n_iter_no_change=10, tol=1e-6, max_iter=20000,
                        ),
                    ),
                ]
            ),
            parameter_space={
                "mlp__hidden_layer_sizes": [
                    (1,), (2,), (4,), (8,), (16,), (32,), (4, 2), (8, 4), (16, 8), (32, 16),
                ],
                "mlp__alpha": [0.03, 0.1, 0.3, 1.0, 2.0, 3.0, 5.0],
                "mlp__learning_rate_init": [0.0001, 0.0003, 0.001, 0.003, 0.01],
                "mlp__activation": ["relu", "tanh", "logistic"],
                "mlp__batch_size": [32, 64, 128, 256, 512],
                # patience and the size of the random validation slice early stopping uses
                "mlp__n_iter_no_change": [10, 20],
                "mlp__validation_fraction": [0.1, 0.2],
            },
            search_iterations=30,
        ),
    }  # fmt: skip


def build_model_registry() -> dict[str, ModelSpec]:
    """Every model family searched by :func:`run_all_models`, in search order.

    Capacity budget
    ---------------
    Home-win prediction carries very little signal: the base rate scores ~0.2494 Brier
    and the best achievable here is ~0.2440 — about 0.005 of skill in ~13.5k rows. Test
    Brier correlates with *train* Brier at r = -0.81 across families: every model that
    fit the training set harder generalised worse, and a plain LDA beat every boosted
    ensemble. So the boosters' depth stays mostly shallow (LightGBM/CatBoost/HGB at 1-4
    or their leaf caps; XGBoost at 1-3 or its default 6 via ``max_depth=None``), leaves
    must hold hundreds of games, and L2 starts where older spaces ended. Random Forest and
    Gradient Boosting also sample deep trees (``max_depth`` up to 20 and 40) but only with
    large leaves (``min_samples_leaf`` >= 50); AdaBoost boosts trees of depth 1-3 with the
    same leaf floor (widening it to 1600 trees and 25-game leaves scored no better
    and tripled the search time, 2026-10-06). On a temporal holdout the shallow spaces
    cut the train/test Brier gap ~3x while improving test Brier only ~0.0003 (about one
    standard error): the aim is stable, trustworthy selection; the remaining headroom
    (the market scores ~0.2402) lives in features, not hyper-parameters.

    Search budget
    -------------
    ``search_iterations`` scales with each space, since randomised search samples a
    fixed number of points however large the grid. Every booster space includes a
    "refuse the split" control (``gamma`` / ``min_split_gain`` / ``ccp_alpha``): on a
    target this weak the best decision is often not to split. Internal early stopping is
    off for every tree family, because scikit-learn draws its validation slice at random;
    only the MLP uses it (see :func:`_neural_specs` for the trade-off).
    """
    return {**_linear_specs(), **_booster_specs(), **_tree_specs(), **_neural_specs()}


# ---------------------------------------------------------------------------
# Search, calibration, ensemble and selection
# ---------------------------------------------------------------------------
class SelectionSplits(NamedTuple):
    """The training rows split, in time order, into fit, calibration and selection slices.

    A ``NamedTuple`` rather than a Pydantic model: its fields are pandas objects, which
    Pydantic could only pass through unvalidated.
    """

    x_fit: Features
    y_fit: Labels
    x_cal: Features
    y_cal: Labels
    x_sel: Features
    y_sel: Labels


class ModelSearchScore(BaseModel):
    """The best hyper-parameters found for a family and their cross-validated score."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    best_params: dict[str, object]
    best_cv_negative_brier: float


class ShrinkageFit(BaseModel):
    """Shrinkage weight fitted on the selection slice and the resulting Brier score."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    weight: float
    selection_brier: float


class ModelSearchResult(BaseModel):
    """Everything :func:`run_all_models` produces."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    best_model_name: str
    """The model with the lowest deployed-form Brier on the selection slice."""
    best_estimator: object
    """The deployed winner: calibrated model or ensemble, shrunk when that helped."""
    search_scores: dict[str, ModelSearchScore]
    models: dict[str, object]
    """Calibrated models plus the ensemble, unshrunk (``model.estimator`` stays reachable)."""
    deployed_models: dict[str, object]
    shrinkage: dict[str, ShrinkageFit]
    test_brier: dict[str, float]
    """Deployed-form test Brier per model: an honest holdout score, never used to choose."""
    base_rate: float
    training_seconds: float


def split_for_selection(x_train: Features, y_train: Labels) -> SelectionSplits:
    """Split the training rows by position into fit / calibration / selection slices.

    Raises:
        ValueError: If a slice would be empty (too few training rows).
    """
    row_count = len(x_train)
    fit_end = int(row_count * (1 - CALIBRATION_SLICE_FRACTION - SELECTION_SLICE_FRACTION))
    calibration_end = int(row_count * (1 - SELECTION_SLICE_FRACTION))
    if not 0 < fit_end < calibration_end < row_count:
        raise ValueError(
            f"{row_count} training rows are too few for non-empty fit / calibration / "
            "selection slices"
        )
    return SelectionSplits(
        x_fit=x_train.iloc[:fit_end],
        y_fit=y_train.iloc[:fit_end],
        x_cal=x_train.iloc[fit_end:calibration_end],
        y_cal=y_train.iloc[fit_end:calibration_end],
        x_sel=x_train.iloc[calibration_end:],
        y_sel=y_train.iloc[calibration_end:],
    )


def make_search(
    spec: ModelSpec, cv: TimeSeriesSplit, scoring: str = SCORING
) -> GridSearchCV | RandomizedSearchCV:
    """A hyper-parameter search over ``spec``'s space, scored by ``scoring``.

    The full grid when ``spec`` sets no ``search_iterations``, otherwise that many random draws
    (seeded by :data:`SEED`). ``scoring`` is the scikit-learn scorer to maximise: the Brier score
    here, squared error for the totals model (:mod:`src.totals.total_models`).
    """
    if spec.search_iterations is None:
        return GridSearchCV(
            spec.estimator, spec.parameter_space, scoring=scoring, cv=cv, n_jobs=N_JOBS
        )
    return RandomizedSearchCV(
        spec.estimator,
        spec.parameter_space,
        n_iter=spec.search_iterations,
        scoring=scoring,
        cv=cv,
        n_jobs=N_JOBS,
        random_state=SEED,
    )


def search_fit_count(spec: ModelSpec, cv: TimeSeriesSplit) -> int:
    """Model fits one family's search runs: its candidates times the folds."""
    candidates = spec.search_iterations or len(GridCandidates(spec.parameter_space))
    return int(candidates * cv.get_n_splits())


def search_models(
    registry: Mapping[str, ModelSpec],
    x_fit: Features,
    y_fit: Labels,
    cv: TimeSeriesSplit,
    show_progress: bool = False,
) -> dict[str, GridSearchCV | RandomizedSearchCV]:
    """Fit every family's hyper-parameter search on the fit slice.

    ``ConvergenceWarning`` is silenced here only: the MLP's stopping rule usually ends
    training before ``max_iter``, and a warning when it does not is expected, not news.

    With ``show_progress`` a bar counts the families searched and names the one in progress
    with its number of fits. A family's own fits run in parallel workers, so the bar moves
    once per family, not once per fit.
    """
    searches: dict[str, GridSearchCV | RandomizedSearchCV] = {}
    progress = tqdm(registry.items(), total=len(registry), unit="model", disable=not show_progress)
    for name, spec in progress:
        progress.set_postfix_str(f"searching {name} ({search_fit_count(spec, cv)} fits)")
        search = make_search(spec, cv)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            search.fit(x_fit, y_fit)
        searches[name] = search
    return searches


def calibrate_prefit(
    estimator: object, method: str, x_cal: Features, y_cal: Labels
) -> CalibratedClassifierCV:
    """Calibrate an already-fitted estimator on ``(x_cal, y_cal)`` without refitting it.

    The single place calibration is built. It still uses ``cv="prefit"``, deprecated in
    scikit-learn 1.6 and removed in 1.8 (the warning is silenced here only). Its
    replacement, ``CalibratedClassifierCV(FrozenEstimator(estimator))``, fits the sigmoid
    to a marginally different optimum — XGBoost's calibrated probabilities move by up to
    7e-8 (checked 2026-09-27) — so it is not adopted yet to keep every recorded result
    reproducible; switch here before upgrading to 1.8.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*cv='prefit'.*deprecated", category=UserWarning)
        calibrated: CalibratedClassifierCV = CalibratedClassifierCV(
            estimator, method=method, cv="prefit"
        ).fit(x_cal, y_cal)
    return calibrated


def underlying_estimator(model: CalibratedClassifierCV) -> object:
    """The fitted estimator inside a :func:`calibrate_prefit` model."""
    estimator: object = model.estimator
    return estimator


def calibrate_best_estimators(
    searches: Mapping[str, GridSearchCV | RandomizedSearchCV], splits: SelectionSplits
) -> dict[str, CalibratedClassifierCV]:
    """Keep each best estimator's better calibration (sigmoid or isotonic).

    The searches' ``best_estimator_`` is already refitted on the fit slice (``refit=True``),
    so it is calibrated as is. Calibrators are fit on the calibration slice and compared on
    the selection slice; :func:`underlying_estimator` recovers the fitted model for tree
    feature importances.

    Raises:
        ValueError: If no calibration of a model scores a finite selection Brier.
    """
    models: dict[str, CalibratedClassifierCV] = {}
    for name, search in searches.items():
        best_calibrated, best_brier = None, np.inf
        for method in CALIBRATION_METHODS:
            calibrated = calibrate_prefit(
                search.best_estimator_, method, splits.x_cal, splits.y_cal
            )
            brier = brier_score_loss(splits.y_sel, home_win_probability(calibrated, splits.x_sel))
            if brier < best_brier:
                best_calibrated, best_brier = calibrated, brier
        if best_calibrated is None:
            raise ValueError(f"no calibration of {name} gave a finite selection Brier")
        models[name] = best_calibrated
    return models


def weighted_booster_ensemble(
    models: Mapping[str, ProbabilityModel], splits: SelectionSplits
) -> ProbabilityEnsemble | None:
    """Brier-weighted soft vote of the calibrated boosters (``None`` if fewer than two)."""
    members = [models[name] for name in ENSEMBLE_MEMBERS if name in models]
    if len(members) < 2:
        return None
    member_probabilities = [home_win_probability(member, splits.x_sel) for member in members]
    weights = optimize_ensemble_weights(member_probabilities, splits.y_sel)
    return ProbabilityEnsemble(members, weights).fit(splits.x_sel, splits.y_sel)


def fit_shrinkage(
    models: Mapping[str, ProbabilityModel], splits: SelectionSplits, base_rate: float
) -> dict[str, ShrinkageFit]:
    """Per-model shrinkage weight fitted on the selection slice (never the test set)."""
    fits: dict[str, ShrinkageFit] = {}
    for name, model in models.items():
        probabilities = home_win_probability(model, splits.x_sel)
        weight = optimize_shrinkage(probabilities, splits.y_sel, base_rate)
        shrunk = weight * probabilities + (1 - weight) * base_rate
        fits[name] = ShrinkageFit(
            weight=weight, selection_brier=float(brier_score_loss(splits.y_sel, shrunk))
        )
    return fits


def deploy_with_shrinkage(
    models: Mapping[str, ProbabilityModel],
    shrinkage: Mapping[str, ShrinkageFit],
    base_rate: float,
    splits: SelectionSplits,
) -> dict[str, ProbabilityModel]:
    """Wrap each model in its shrinkage unless the fitted weight is effectively 1."""
    deployed: dict[str, ProbabilityModel] = {}
    for name, model in models.items():
        weight = shrinkage[name].weight
        if weight < SHRINKAGE_IDENTITY_THRESHOLD:
            deployed[name] = ShrinkageWrapper(model, weight, base_rate).fit(
                splits.x_sel, splits.y_sel
            )
        else:
            deployed[name] = model
    return deployed


def run_all_models(
    x_train: Features,
    x_test: Features,
    y_train: Labels,
    y_test: Labels,
    registry: Mapping[str, ModelSpec] | None = None,
    show_progress: bool = True,
) -> ModelSearchResult:
    """Search, calibrate, ensemble and shrink every model; pick the best on the selection slice.

    The winner is the model whose deployed (shrunk) form scores the lowest Brier on the
    selection slice — the same slice that chose its calibration and shrinkage — so the
    test set never influences any choice and every ``test_brier`` is an honest holdout
    score. The selection slice is small (~20% of the training rows), so close runners-up
    can swap places between runs of different data; :func:`walk_forward_validation` is the
    season-by-season estimate.

    Args:
        x_train: Training features, in time order.
        x_test: Holdout features.
        y_train: Training labels aligned to ``x_train``.
        y_test: Holdout labels aligned to ``x_test``.
        registry: Model families to search; defaults to :func:`build_model_registry`.
        show_progress: Show a bar counting the model families searched so far.
    """
    started_at = time.time()
    base_rate = float(np.asarray(y_train).mean())
    splits = split_for_selection(x_train, y_train)
    searches = search_models(
        registry if registry is not None else build_model_registry(),
        splits.x_fit,
        splits.y_fit,
        TimeSeriesSplit(n_splits=CV_SPLITS),
        show_progress=show_progress,
    )
    models: dict[str, ProbabilityModel] = dict(calibrate_best_estimators(searches, splits))
    ensemble = weighted_booster_ensemble(models, splits)
    if ensemble is not None:
        models[ENSEMBLE_NAME] = ensemble
    shrinkage = fit_shrinkage(models, splits, base_rate)
    deployed = deploy_with_shrinkage(models, shrinkage, base_rate, splits)
    test_brier = {
        name: float(brier_score_loss(y_test, home_win_probability(model, x_test)))
        for name, model in deployed.items()
    }
    best_model_name = min(shrinkage, key=lambda name: shrinkage[name].selection_brier)
    return ModelSearchResult(
        best_model_name=best_model_name,
        best_estimator=deployed[best_model_name],
        search_scores={
            name: ModelSearchScore(
                best_params=dict(search.best_params_),
                best_cv_negative_brier=float(search.best_score_),
            )
            for name, search in searches.items()
        },
        models=dict(models),
        deployed_models=dict(deployed),
        shrinkage=shrinkage,
        test_brier=test_brier,
        base_rate=base_rate,
        training_seconds=time.time() - started_at,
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
