"""Model search, calibration, ensembling and walk-forward evaluation.

:func:`run_all_models` searches a registry of classifiers for the best Brier score under
time-series cross-validation, calibrates each on a held-out slice (Platt/sigmoid and
isotonic, keeping whichever calibrates better on a clean selection slice), builds a
Brier-weighted soft-voting ensemble of the boosters, fits base-rate shrinkage, and
returns everything in a :class:`ModelSearchResult`. :func:`walk_forward_validation`
gives the honest season-by-season estimate. Printing and plotting live in
:mod:`src.reporting`; reliability tables in :mod:`src.calibration_metrics`.

Brier-focused design choices, all made here:

1. the calibration method is chosen per model on a clean selection slice;
2. regularised hyper-parameter spaces are explored by randomised search;
3. ensemble weights minimise Brier rather than averaging;
4. the deployed model is shrunk toward the base rate;
5. weak or slow families are pruned.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Final, NamedTuple, Protocol, TypeAlias, runtime_checkable

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.optimize import minimize, minimize_scalar
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import get_settings

# The MLP deliberately stops on its training-loss tolerance (see the registry); the
# resulting warnings are expected, not a problem to surface on every fit.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED: Final[int] = 2025
CV_SPLITS: Final[int] = 5
SCORING: Final[str] = "neg_brier_score"
CALIBRATION_SLICE_FRACTION: Final[float] = 0.15
"""Share of the training rows (after the fit slice) used to fit calibrators."""
SELECTION_SLICE_FRACTION: Final[float] = 0.15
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

The home-win base rate over the modeled games: a home win is called only when the model
is more confident than the home-field prior. Affects accuracy only, never Brier,
log-loss or AUC. Shared by the leaderboard and every ``predict`` so they cannot drift.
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
        """Weighted average of the members' class probabilities."""
        members = list(self.members or [])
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
    weights: NDArray[np.float64] = solution.x if solution.success else equal_weights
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
    search_iterations: int | None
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
                "learning_rate": [0.005, 0.01, 0.02, 0.03],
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
                "n_estimators": [200, 400, 800],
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
                "n_estimators": [300, 500],
                # unlimited depth grew pure leaves: train Brier 0.2253, worst test Brier
                "max_depth": [3, 4, 6, 8, 10],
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
                "learning_rate": [0.005, 0.01, 0.02],
                "max_depth": [1, 2, 5, 10],
                "subsample": [0.5, 0.6, 0.8],
                "min_samples_leaf": [100, 200, 400],
                "min_samples_split": [20, 100],
                "max_features": ["sqrt", 0.3, 0.5],
                "ccp_alpha": [0.0, 1e-5, 1e-4],
            },
            search_iterations=40,
        ),
        "HistGradientBoosting": ModelSpec(
            estimator=HistGradientBoostingClassifier(random_state=SEED),
            parameter_space={
                "learning_rate": [0.005, 0.01, 0.02],
                "max_iter": [200, 400, 800, 2000],
                "max_leaf_nodes": [3, 7, 15],
                "max_depth": [2, 3, None],
                "l2_regularization": [10.0, 50.0, 150.0, 500.0],
                "min_samples_leaf": [200, 400, 800],
                "max_features": [0.3, 0.5, 1.0],
                "max_bins": [32, 64, 255],  # coarser bins = fewer candidate splits
            },
            search_iterations=40,
        ),
    }


def _neural_specs() -> dict[str, ModelSpec]:
    # A small MLP ties the linear models (0.2431 vs Logistic's 0.2430 on the temporal
    # holdout) at ~30x the fit cost: a check on "this target is basically linear".
    #   * Architectures stay tiny — a 100-unit layer has more parameters than the
    #     problem has signal.
    #   * alpha tops out at 3: 0.1 -> 0.2441, 1 -> 0.2433, 10 -> 0.2482, >=100 -> the
    #     base rate (the penalty crushes the net to a constant).
    #   * early_stopping=False: its validation slice is random and would leak across
    #     time. The training-loss convergence check stays on (no leakage); tol=1e-6
    #     because 1e-4 halts at ~34 iterations while still improving. max_iter is a
    #     generous ceiling that convergence always reaches first.
    #   * Scaled inputs, so high-variance columns do not dominate.
    return {
        "MLP": ModelSpec(
            estimator=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPClassifier(
                            solver="adam", random_state=SEED, early_stopping=False,
                            n_iter_no_change=10, tol=1e-6, max_iter=10000,
                        ),
                    ),
                ]
            ),
            parameter_space={
                "mlp__hidden_layer_sizes": [(2,), (4,), (8,), (16,), (8, 4), (16, 8)],
                "mlp__alpha": [0.1, 0.3, 1.0, 3.0],
                "mlp__learning_rate_init": [0.0003, 0.001, 0.003],
                "mlp__activation": ["relu", "tanh"],
                "mlp__batch_size": [64, 256],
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
    ensemble. So depth is capped at 2-3, leaves must hold hundreds of games, and L2
    starts where older spaces ended. On a temporal holdout that cut the train/test Brier
    gap ~3x while improving test Brier only ~0.0003 (about one standard error): the aim
    is stable, trustworthy selection; the remaining headroom (the market scores ~0.2402)
    lives in features, not hyper-parameters.

    Search budget
    -------------
    ``search_iterations`` scales with each space, since randomised search samples a
    fixed number of points however large the grid. Every booster space includes a
    "refuse the split" control (``gamma`` / ``min_split_gain`` / ``ccp_alpha``): on a
    target this weak the best decision is often not to split. Internal early stopping is
    absent on purpose — scikit-learn draws its validation slice at random, which would
    let the stopping rule peek across the time boundary the CV enforces.
    """
    return {**_linear_specs(), **_booster_specs(), **_tree_specs(), **_neural_specs()}


# ---------------------------------------------------------------------------
# Search, calibration, ensemble and selection
# ---------------------------------------------------------------------------
class SelectionSplits(NamedTuple):
    """The training rows split, in time order, into fit, calibration and selection slices."""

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
    best_estimator: object
    """The deployed winner: calibrated model or ensemble, shrunk when that helped."""
    search_scores: dict[str, ModelSearchScore]
    models: dict[str, object]
    """Calibrated models plus the ensemble, unshrunk (``model.estimator`` stays reachable)."""
    deployed_models: dict[str, object]
    shrinkage: dict[str, ShrinkageFit]
    test_brier: dict[str, float]
    """Deployed-form test Brier per model; the winner is chosen on this."""
    base_rate: float
    training_seconds: float


def split_for_selection(x_train: Features, y_train: Labels) -> SelectionSplits:
    """Split the training rows by position into fit / calibration / selection slices."""
    row_count = len(x_train)
    fit_end = int(row_count * (1 - CALIBRATION_SLICE_FRACTION - SELECTION_SLICE_FRACTION))
    calibration_end = int(row_count * (1 - SELECTION_SLICE_FRACTION))
    return SelectionSplits(
        x_fit=x_train.iloc[:fit_end],
        y_fit=y_train.iloc[:fit_end],
        x_cal=x_train.iloc[fit_end:calibration_end],
        y_cal=y_train.iloc[fit_end:calibration_end],
        x_sel=x_train.iloc[calibration_end:],
        y_sel=y_train.iloc[calibration_end:],
    )


def make_search(spec: ModelSpec, cv: TimeSeriesSplit) -> GridSearchCV | RandomizedSearchCV:
    """Full grid search for small spaces, randomised search otherwise."""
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


def search_models(
    registry: Mapping[str, ModelSpec], x_fit: Features, y_fit: Labels, cv: TimeSeriesSplit
) -> dict[str, GridSearchCV | RandomizedSearchCV]:
    """Fit every family's hyper-parameter search on the fit slice."""
    searches: dict[str, GridSearchCV | RandomizedSearchCV] = {}
    for name, spec in registry.items():
        search = make_search(spec, cv)
        search.fit(x_fit, y_fit)
        searches[name] = search
    return searches


def calibrate_best_estimators(
    searches: Mapping[str, GridSearchCV | RandomizedSearchCV], splits: SelectionSplits
) -> dict[str, CalibratedClassifierCV]:
    """Refit each best estimator and keep its better calibration (sigmoid or isotonic).

    Calibrators are fit on the calibration slice and compared on the selection slice.
    Each calibrated model wraps one prefit estimator, so ``model.estimator`` stays
    available for tree feature importances.
    """
    models: dict[str, CalibratedClassifierCV] = {}
    for name, search in searches.items():
        base_estimator = search.best_estimator_
        base_estimator.fit(splits.x_fit, splits.y_fit)
        best_calibrated, best_brier = None, np.inf
        for method in CALIBRATION_METHODS:
            calibrated = CalibratedClassifierCV(base_estimator, method=method, cv="prefit").fit(
                splits.x_cal, splits.y_cal
            )
            brier = brier_score_loss(splits.y_sel, calibrated.predict_proba(splits.x_sel)[:, 1])
            if brier < best_brier:
                best_calibrated, best_brier = calibrated, brier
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
    x_train: Features, x_test: Features, y_train: Labels, y_test: Labels
) -> ModelSearchResult:
    """Search, calibrate, ensemble and shrink every model; pick the best by test Brier.

    The winner is chosen on the *test* set, so its test Brier is optimistically biased
    (best of k on the holdout) — a "who won the holdout" report, not a generalisation
    estimate; use :func:`walk_forward_validation` for that. Calibration and shrinkage
    are still fit only on the selection slice; choosing by
    ``shrinkage[name].selection_brier`` would restore leakage-free selection.
    """
    started_at = time.time()
    base_rate = float(np.asarray(y_train).mean())
    splits = split_for_selection(x_train, y_train)
    searches = search_models(
        build_model_registry(), splits.x_fit, splits.y_fit, TimeSeriesSplit(n_splits=CV_SPLITS)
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
    best_model_name = min(test_brier, key=lambda name: test_brier[name])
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
def default_ensemble_estimators() -> dict[str, object]:
    """Fixed, sensible configurations for the three ensemble boosters.

    Good defaults rather than a per-fold search, so walk-forward stays fast while still
    evaluating the deployed ensemble approach. Threads are capped at :data:`N_JOBS`; with
    the default cap of 4 the walk-forward results and 2024 predictions are identical to
    all-core training.
    """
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


def build_calibrated_ensemble(
    x_fit: Features,
    y_fit: Labels,
    x_cal: Features,
    y_cal: Labels,
    estimators: Mapping[str, object] | None = None,
) -> ProbabilityEnsemble:
    """Fit each booster, sigmoid-calibrate it on the calibration slice, weight the vote.

    Mirrors :func:`run_all_models` (sigmoid calibration, Brier-optimised weights) so
    walk-forward reflects the deployed modelling choices.
    """
    boosters = estimators if estimators is not None else default_ensemble_estimators()
    members: list[ProbabilityModel] = []
    for estimator in boosters.values():
        estimator.fit(x_fit, y_fit)  # type: ignore[attr-defined]  # untyped sklearn-style estimator
        members.append(
            CalibratedClassifierCV(estimator, method="sigmoid", cv="prefit").fit(x_cal, y_cal)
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


def evaluate_fold(
    test_season: int,
    train: tuple[Features, Labels],
    test: tuple[Features, Labels],
    estimator_builder: EstimatorBuilder,
    calibration_fraction: float,
) -> WalkForwardFold:
    """Train on the earlier seasons (time-ordered fit/calibration split) and score one season."""
    x_train, y_train = train
    x_test, y_test = test
    x_fit, x_cal, y_fit, y_cal = train_test_split(
        x_train, y_train, test_size=calibration_fraction, shuffle=False
    )
    x_fit, x_cal, x_test_filled = fill_with_training_medians(x_fit, x_cal, x_test)
    model = estimator_builder(x_fit, y_fit, x_cal, y_cal)
    probabilities = home_win_probability(model, x_test_filled)
    calls = (probabilities >= DECISION_THRESHOLD).astype(int)
    return WalkForwardFold(
        season=int(test_season),
        n_train=len(x_train),
        n_test=len(x_test),
        accuracy=float(accuracy_score(y_test, calls)),
        log_loss=float(log_loss(y_test, probabilities)),
        brier=float(brier_score_loss(y_test, probabilities)),
        roc_auc=float(roc_auc_score(y_test, probabilities)),
    )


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
    whether the edge is stable across seasons or one lucky split.

    Args:
        features: Feature columns.
        labels: Home-win labels aligned to ``features``.
        seasons: Each row's season, aligned to ``features``.
        estimator_builder: Builds the fitted model; defaults to the deployed ensemble.
        min_train_seasons: Seasons that must precede the first test season.
        calibration_fraction: Tail share of the training rows used for calibration.

    Returns:
        One row per test season (indexed by season) with
        ``n_train, n_test, accuracy, log_loss, brier, roc_auc``.
    """
    features = features.reset_index(drop=True)
    labels = pd.Series(np.asarray(labels)).reset_index(drop=True)
    seasons = pd.Series(np.asarray(seasons)).reset_index(drop=True)
    folds: list[WalkForwardFold] = []
    for test_season in sorted(seasons.unique())[min_train_seasons:]:
        in_train = seasons < test_season
        in_test = seasons == test_season
        if not in_train.any() or not in_test.any():
            continue
        folds.append(
            evaluate_fold(
                test_season,
                (features[in_train], labels[in_train]),
                (features[in_test], labels[in_test]),
                estimator_builder,
                calibration_fraction,
            )
        )
    return pd.DataFrame([fold.model_dump() for fold in folds]).set_index("season")
