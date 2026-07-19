"""
Model training, calibration, and evaluation for the MLB win-probability model.

``run_all_models`` searches a registry of classifiers (optimising Brier score
under time-series CV), calibrates each on a held-out slice — trying both Platt
(sigmoid) and isotonic and keeping whichever calibrates better — builds a
weight-optimised soft-voting ensemble, applies base-rate shrinkage, and returns
the best model. Adding/removing a family is a one-line change to
``build_model_registry``.

Brier-focused design choices (all live here):
  1. calibration method chosen per model on a clean selection set (sigmoid vs isotonic)
  2. regularised hyper-parameter distributions searched via randomised search
  3. ensemble weights optimised to minimise Brier (not a plain average)
  4. base-rate shrinkage on the deployed model
  5. weak/slow families pruned; HistGradientBoosting added
"""
import os
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score, brier_score_loss, log_loss, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, TimeSeriesSplit, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
SEED = 2025
CV_SPLITS = 5
SCORING = "neg_brier_score"
# Three-way time-ordered split of train: fit (base + search), cal (calibrators),
# sel (choose calibration method, ensemble weights, shrinkage, best model).
CAL_FRACTION = 0.15
SEL_FRACTION = 0.15
CALIBRATION_FRACTION = 0.2   # kept for the 2-way split used by walk-forward
# Calibration methods compared per model (best-by-Brier on the selection set).
CAL_METHODS = ("sigmoid", "isotonic")
# CPU cap for the search (and the notebook's permutation importance).
# Override per run with the BASEBALL_N_JOBS env var; -1 uses all cores.
N_JOBS = int(os.environ.get("BASEBALL_N_JOBS", "4"))

# Weight-optimised soft-voting ensemble of the calibrated boosters.
ENSEMBLE_NAME = "Ensemble (XGB+LGBM+Cat)"
ENSEMBLE_BASE = ("XGBoost", "LightGBM", "CatBoost")


class ProbabilityEnsemble(ClassifierMixin, BaseEstimator):
    """Weighted soft-voting over member models' calibrated ``predict_proba``.

    Members must already be fitted. ``weights`` (convex, summing to 1) are
    optimised to minimise Brier; ``None`` falls back to a simple average. Because
    every member is individually calibrated, the blend stays well-calibrated
    while shrinking variance.
    """

    def __init__(self, members=None, weights=None):
        self.members = members
        self.weights = weights

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        probs = np.stack([m.predict_proba(X) for m in self.members])  # (M, n, 2)
        w = (np.full(len(self.members), 1 / len(self.members))
             if self.weights is None else np.asarray(self.weights, dtype=float))
        return np.tensordot(w, probs, axes=(0, 0))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class ShrinkageWrapper(ClassifierMixin, BaseEstimator):
    """Blend a model's win probability toward the base rate.

    ``p' = weight · p + (1 - weight) · base_rate``. When a model is even slightly
    overconfident (common in low-signal regimes) this lowers Brier; ``weight=1``
    is the identity, so the optimiser can always fall back to no shrinkage.
    """

    def __init__(self, model=None, weight=1.0, base_rate=0.5):
        self.model = model
        self.weight = weight
        self.base_rate = base_rate

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.model.predict_proba(X)[:, 1]
        p = self.weight * p + (1 - self.weight) * self.base_rate
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _optimize_weights(prob_cols, y):
    """Convex weights (>=0, sum to 1) over member probability columns minimising Brier."""
    P = np.column_stack(prob_cols)
    y = np.asarray(y, dtype=float)
    m = P.shape[1]
    res = minimize(
        lambda w: np.mean((P @ w - y) ** 2),
        np.full(m, 1 / m), method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
    )
    return res.x if res.success else np.full(m, 1 / m)


def _optimize_shrinkage(p, y, base_rate):
    """Blend weight in [0, 1] minimising Brier of ``w·p + (1-w)·base_rate``."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    res = minimize_scalar(
        lambda w: np.mean((w * p + (1 - w) * base_rate - y) ** 2),
        bounds=(0.0, 1.0), method="bounded",
    )
    return float(res.x)


def build_model_registry():
    """Return ``{name: (estimator, param_space, n_iter)}`` for every model family.

    Weak/slow families (Decision Tree, SVC, KNN, Naive Bayes) are pruned; a
    regularised ``HistGradientBoosting`` is added. Booster spaces include
    overfitting controls (subsample/colsample/min-child/L2) and are explored with
    randomised search (``n_iter`` samples); small spaces use the full grid
    (``n_iter=None``).
    """
    registry = {
        "LDA": (
            Pipeline([("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis())]),
            [  # svd solver does not support shrinkage; only lsqr/eigen do
                {"lda__solver": ["svd"], "lda__shrinkage": [None]},
                {"lda__solver": ["lsqr", "eigen"], "lda__shrinkage": [None, "auto", 0.1, 0.25]},
            ],
            None,
        ),
        "XGBoost": (
            XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                          random_state=SEED, n_jobs=1, verbosity=0),
            {
                "n_estimators": [300, 500, 800],
                "max_depth": [3, 4, 6],
                "learning_rate": [0.01, 0.03, 0.05],
                "subsample": [0.7, 0.8, 1.0],
                "colsample_bytree": [0.7, 0.8, 1.0],
                "min_child_weight": [1, 5, 10],
                "reg_lambda": [1, 5, 10],
            },
            25,
        ),
        "LightGBM": (
            LGBMClassifier(objective="binary", random_state=SEED, verbose=-1,
                           n_jobs=1, subsample_freq=1),
            {
                "n_estimators": [300, 500, 800],
                "num_leaves": [15, 31, 63],
                "learning_rate": [0.01, 0.03, 0.05],
                "subsample": [0.7, 0.8, 1.0],
                "colsample_bytree": [0.7, 0.8, 1.0],
                "min_child_samples": [20, 50, 100],
                "reg_lambda": [1, 5, 10],
            },
            25,
        ),
        "CatBoost": (
            CatBoostClassifier(loss_function="Logloss", eval_metric="Logloss",
                               verbose=False, random_seed=SEED, thread_count=1),
            {
                "iterations": [300, 500, 800],
                "depth": [4, 6, 8],
                "learning_rate": [0.01, 0.03, 0.05],
                "l2_leaf_reg": [3, 5, 10],
            },
            20,
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {
                "n_estimators": [300, 500],
                "max_depth": [6, 10, None],
                "min_samples_leaf": [5, 10, 20],
                "max_features": ["sqrt", 0.5],
            },
            15,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {
                "n_estimators": [300, 500],
                "learning_rate": [0.01, 0.03, 0.05],
                "max_depth": [2, 3],
                "subsample": [0.8, 1.0],
            },
            12,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=SEED),
            {
                "learning_rate": [0.01, 0.03, 0.05],
                "max_iter": [300, 500],
                "max_leaf_nodes": [15, 31],
                "l2_regularization": [0.0, 1.0, 5.0],
                "min_samples_leaf": [20, 50],
            },
            15,
        ),
    }
    return registry


def _make_search(estimator, params, n_iter, cv):
    """GridSearchCV for small spaces (n_iter is None) else RandomizedSearchCV."""
    if n_iter is None:
        return GridSearchCV(estimator, params, scoring=SCORING, cv=cv, n_jobs=N_JOBS)
    return RandomizedSearchCV(estimator, params, n_iter=n_iter, scoring=SCORING,
                              cv=cv, n_jobs=N_JOBS, random_state=SEED)


def _search_all(x_fit, y_fit, cv):
    """Search every registry model on (x_fit, y_fit); return searches + results."""
    searches, results = {}, {}
    for name, (estimator, params, n_iter) in build_model_registry().items():
        search = _make_search(estimator, params, n_iter, cv)
        search.fit(x_fit, y_fit)
        searches[name] = search
        results[name] = (search.best_params_, search.best_score_)
    return searches, results


def _calibrate_and_select(searches, x_fit, y_fit, x_cal, y_cal, x_sel, y_sel):
    """Refit each best estimator on x_fit; calibrate on x_cal with both sigmoid and
    isotonic, keeping whichever has the lower Brier on the clean selection set.

    The base estimator is a single prefit model, so ``model.estimator`` stays
    available for tree feature-importance in the notebook.
    """
    models = {}
    for name, search in searches.items():
        base = search.best_estimator_
        base.fit(x_fit, y_fit)
        best_cal, best_b = None, np.inf
        for method in CAL_METHODS:
            cal = CalibratedClassifierCV(base, method=method, cv="prefit").fit(x_cal, y_cal)
            b = brier_score_loss(y_sel, cal.predict_proba(x_sel)[:, 1])
            if b < best_b:
                best_cal, best_b = cal, b
        models[name] = best_cal
    return models


def _print_metrics(models, x_test, y_test):
    """Rank every model by test-set Brier score (the primary evaluation metric).

    Brier score (mean squared error of the predicted win probability) is what we
    optimise and select on, so the leaderboard is sorted by it, lowest first.
    Log-loss / accuracy / AUC are shown only as secondary context.
    """
    rows = []
    for name, model in models.items():
        prob = model.predict_proba(x_test)[:, 1]
        pred = (prob >= 0.52).astype(int)
        rows.append({
            "model": name,
            "brier": brier_score_loss(y_test, prob),
            "log_loss": log_loss(y_test, prob),
            "accuracy": accuracy_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, prob),
        })
    table = pd.DataFrame(rows).sort_values("brier").reset_index(drop=True)

    print("\n===== MODEL EVALUATION — RANKED BY BRIER SCORE (lower = better) =====")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    base = float(y_test.mean())
    print(f"\nBaseline Brier (always predict base rate {base:.3f}): {base * (1 - base):.4f}")
    return table


def _plot_curves(models, x_test, y_test):
    """Plot ROC and calibration curves for all calibrated models."""
    plt.figure(figsize=(10, 6))
    for name, model in models.items():
        prob = model.predict_proba(x_test)[:, 1]
        auc = roc_auc_score(y_test, prob)
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves for All Models")
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    for name, model in models.items():
        prob = model.predict_proba(x_test)[:, 1]
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=20)
        bs = brier_score_loss(y_test, prob)
        plt.plot(mean_pred, frac_pos, marker="o", label=f"{name} (BS={bs:.4f})")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration Curves (Reliability Diagrams)")
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()
    plt.show()


def run_all_models(x_train, x_test, y_train, y_test):
    """Search, calibrate, ensemble, shrink, evaluate; return the best model.

    Returns
    -------
    best_estimator : the deployed model (a calibrated model / ensemble, possibly
        wrapped in base-rate shrinkage) chosen on the selection set.
    best_model_name : str
    results : dict[str, tuple[dict, float]]  ``name -> (best_params, best_cv_neg_brier)``
    models : dict[str, model]  all calibrated models plus the weighted ensemble
        (unshrunk, so ``model.estimator`` stays available for the notebook).
    """
    total_start = time.time()
    cv = TimeSeriesSplit(n_splits=CV_SPLITS)
    base_rate = float(np.asarray(y_train).mean())

    # Three-way time-ordered split of train (positional, index-agnostic).
    n = len(x_train)
    i_fit = int(n * (1 - CAL_FRACTION - SEL_FRACTION))
    i_cal = int(n * (1 - SEL_FRACTION))
    x_fit, y_fit = x_train.iloc[:i_fit], y_train.iloc[:i_fit]
    x_cal, y_cal = x_train.iloc[i_fit:i_cal], y_train.iloc[i_fit:i_cal]
    x_sel, y_sel = x_train.iloc[i_cal:], y_train.iloc[i_cal:]

    searches, results = _search_all(x_fit, y_fit, cv)
    models = _calibrate_and_select(searches, x_fit, y_fit, x_cal, y_cal, x_sel, y_sel)

    # Weight-optimised soft-voting ensemble of the calibrated boosters.
    members = [models[nm] for nm in ENSEMBLE_BASE if nm in models]
    if len(members) >= 2:
        cols = [m.predict_proba(x_sel)[:, 1] for m in members]
        weights = _optimize_weights(cols, y_sel)
        models[ENSEMBLE_NAME] = ProbabilityEnsemble(members, weights).fit(x_sel, y_sel)

    # Per-model base-rate shrinkage + selection, all on the clean selection set.
    sel_brier, shrink_w = {}, {}
    for name, m in models.items():
        p = m.predict_proba(x_sel)[:, 1]
        w = _optimize_shrinkage(p, y_sel, base_rate)
        shrink_w[name] = w
        sel_brier[name] = brier_score_loss(y_sel, w * p + (1 - w) * base_rate)

    best_model_name = min(sel_brier, key=sel_brier.get)
    w_best = shrink_w[best_model_name]
    best_estimator = models[best_model_name]
    if w_best < 0.999:  # only wrap when shrinkage actually helps
        best_estimator = ShrinkageWrapper(best_estimator, w_best, base_rate).fit(x_sel, y_sel)

    print("\n===== BEST MODEL OVERALL (by selection-set Brier) =====")
    print(f"Model: {best_model_name}  (shrinkage weight={w_best:.3f}, base_rate={base_rate:.3f})")
    print(f"Selection Brier: {sel_brier[best_model_name]:.5f}")
    if best_model_name in results:
        print("Params:", results[best_model_name][0])
    print(f"\n===== TOTAL TRAINING TIME =====\n{time.time() - total_start:.2f} seconds")

    _print_metrics(models, x_test, y_test)
    print(f"\nDeployed model ({best_model_name}, shrunk) test Brier: "
          f"{brier_score_loss(y_test, best_estimator.predict_proba(x_test)[:, 1]):.4f}")
    _plot_curves(models, x_test, y_test)

    return best_estimator, best_model_name, results, models


def default_ensemble_estimators():
    """Fixed, sensible hyper-parameters for the three boosters in the ensemble.

    Uses good default configs (not a per-fold grid search) so walk-forward stays
    fast while still evaluating the deployed *ensemble* approach.
    """
    return {
        "XGBoost": XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            n_estimators=200, max_depth=4, learning_rate=0.05,
            random_state=SEED, n_jobs=-1, verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            objective="binary", n_estimators=500, num_leaves=31,
            learning_rate=0.05, random_state=SEED, verbose=-1,
        ),
        "CatBoost": CatBoostClassifier(
            loss_function="Logloss", iterations=500, depth=6,
            learning_rate=0.05, verbose=False, random_seed=SEED,
        ),
    }


def build_calibrated_ensemble(x_fit, y_fit, x_cal, y_cal, estimators=None):
    """Fit each booster on x_fit, sigmoid-calibrate on x_cal, weight-optimised vote.

    Mirrors the ``run_all_models`` approach (sigmoid calibration + Brier-optimised
    weights) so walk-forward reflects the deployed modelling choices.
    """
    estimators = estimators if estimators is not None else default_ensemble_estimators()
    members = []
    for est in estimators.values():
        est.fit(x_fit, y_fit)
        members.append(CalibratedClassifierCV(est, method="sigmoid", cv="prefit").fit(x_cal, y_cal))
    cols = [m.predict_proba(x_cal)[:, 1] for m in members]
    weights = _optimize_weights(cols, y_cal)
    return ProbabilityEnsemble(members, weights).fit(x_cal, y_cal)


def walk_forward_validation(x, y, seasons, estimator_builder=build_calibrated_ensemble,
                            min_train_seasons=1, calibration_fraction=CALIBRATION_FRACTION):
    """Expanding-window, season-by-season out-of-sample evaluation.

    For each test season (after the first ``min_train_seasons``), train on all
    earlier seasons, isotonic-calibrate on the tail of that training data, and
    score the held-out season. This reveals whether the edge is stable across
    seasons or an artefact of one lucky split.

    Parameters
    ----------
    x : pd.DataFrame
    y : pd.Series
    seasons : array-like aligned to x/y giving each game's season.
    estimator_builder : callable ``(x_fit, y_fit, x_cal, y_cal) -> fitted model``.
        Defaults to :func:`build_calibrated_ensemble` (the deployed best model).
    min_train_seasons : how many seasons must precede the first test season.
    calibration_fraction : tail fraction of train used to fit the calibrator.

    Returns
    -------
    pd.DataFrame indexed by test season with columns
    ``n_train, n_test, accuracy, log_loss, brier, roc_auc``.
    """
    x = x.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    seasons = pd.Series(np.asarray(seasons)).reset_index(drop=True)

    ordered_seasons = sorted(seasons.unique())
    rows = []
    for test_season in ordered_seasons[min_train_seasons:]:
        train_mask = seasons < test_season
        test_mask = seasons == test_season
        x_tr, y_tr = x[train_mask], y[train_mask]
        x_te, y_te = x[test_mask], y[test_mask]
        if len(x_tr) == 0 or len(x_te) == 0:
            continue

        # Time-ordered fit/calibration split within the training seasons.
        x_fit, x_cal, y_fit, y_cal = train_test_split(
            x_tr, y_tr, test_size=calibration_fraction, shuffle=False
        )

        medians = x_fit.median()
        x_fit = x_fit.fillna(medians).fillna(0)
        x_cal = x_cal.fillna(medians).fillna(0)
        x_te_f = x_te.fillna(medians).fillna(0)

        model = estimator_builder(x_fit, y_fit, x_cal, y_cal)

        prob = model.predict_proba(x_te_f)[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append({
            "season": test_season,
            "n_train": int(len(x_tr)),
            "n_test": int(len(x_te)),
            "accuracy": accuracy_score(y_te, pred),
            "log_loss": log_loss(y_te, prob),
            "brier": brier_score_loss(y_te, prob),
            "roc_auc": roc_auc_score(y_te, prob),
        })

    return pd.DataFrame(rows).set_index("season")
