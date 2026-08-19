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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, log_loss, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, TimeSeriesSplit, train_test_split,
)
from sklearn.neural_network import MLPClassifier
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

# Single decision threshold for probability -> home-win/loss (accuracy leaderboard
# and every .predict()). Centralised so the leaderboard and the deployed models can
# never drift apart. Set to the home-win base rate (0.534 over the modeled games):
# a game is called a home win only when the model is more confident than the league's
# home-field prior. (0.50 is the Bayes-optimal cutoff for accuracy on calibrated
# probabilities; the threshold affects only accuracy, not Brier/log-loss/AUC.)
DECISION_THRESHOLD = 0.534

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
        return (self.predict_proba(X)[:, 1] >= DECISION_THRESHOLD).astype(int)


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
        return (self.predict_proba(X)[:, 1] >= DECISION_THRESHOLD).astype(int)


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
    regularised ``HistGradientBoosting``, an L1/L2 ``Logistic`` and a small
    ``MLP`` are added. Booster spaces include
    overfitting controls (subsample/colsample/min-child/L2) and are explored with
    randomised search (``n_iter`` samples); small spaces use the full grid
    (``n_iter=None``).

    Capacity budget
    ---------------
    These spaces are deliberately narrow at the high-capacity end. Home-win
    prediction carries very little signal: the base rate scores ~0.2494 Brier and
    the best achievable here is ~0.2440, so there is ~0.005 of skill to find in
    ~13.5k training rows. Measured across the model families, test Brier
    correlates with *train* Brier at r = -0.81 — every model that fit the training
    set harder generalised worse, and a plain LDA beat every boosted ensemble.

    So the grids cap depth (2-3, not 6), demand leaves in the hundreds rather than
    ~1-20, and start L2 where the old spaces ended. Measured effect on a temporal
    holdout: the train/test Brier gap falls ~3x (0.0148 -> 0.0045 for LightGBM,
    0.0125 -> 0.0045 for XGBoost) while test Brier improves only ~0.0003 — about
    the standard error of a 5.8k-row test set. The point is stable, trustworthy
    model selection, not a better score; the remaining headroom (the market prices
    these games at ~0.2402) lives in features, not hyperparameters.

    Search budget
    -------------
    ``n_iter`` scales with the size of each space — adding parameters without
    raising it *reduces* coverage, since RandomizedSearchCV samples a fixed number
    of points however large the grid gets. Every booster space here also carries a
    "refuse the split" control (``gamma`` / ``min_split_gain`` / ``ccp_alpha``)
    alongside the usual shrinkage knobs, because on a target this weak the useful
    decision is often *not to split at all* rather than to split and regularise.

    Internal early stopping (``n_iter_no_change`` + ``validation_fraction``) is
    deliberately absent: scikit-learn carves that validation slice out at random,
    which on time-ordered rows would let the stopping rule peek across the time
    boundary the ``TimeSeriesSplit`` CV exists to enforce. Iteration count is
    tuned through the CV instead.
    """
    registry = {
        "LDA": (
            Pipeline([("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis())]),
            [  # svd solver does not support shrinkage; only lsqr/eigen do
                {"lda__solver": ["svd"], "lda__shrinkage": [None]},
                # Shrinkage is this family's only capacity control, and it is the
                # best generaliser in the registry — give it room to shrink hard.
                {"lda__solver": ["lsqr", "eigen"],
                 "lda__shrinkage": [None, "auto", 0.1, 0.25, 0.5, 0.75]},
            ],
            None,
        ),
        # Regularised logistic regression. LDA wins this problem, which says the
        # decision surface is close to linear — but LDA's only capacity knob is
        # shrinkage. This gives the linear family a real regularisation path (an
        # L2 sweep plus an L1 sweep that can zero out features outright), which is
        # where extra search effort is most likely to pay on a near-linear target.
        # lbfgs/liblinear only: saga would be the elastic-net option but is far
        # slower here for no measured gain.
        "Logistic": (
            Pipeline([("scaler", StandardScaler()),
                      ("lr", LogisticRegression(max_iter=2000, random_state=SEED))]),
            [
                {"lr__penalty": ["l2"], "lr__solver": ["lbfgs"],
                 "lr__C": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0]},
                {"lr__penalty": ["l1"], "lr__solver": ["liblinear"],
                 "lr__C": [0.003, 0.01, 0.03, 0.1, 1.0]},
            ],
            None,
        ),
        "XGBoost": (
            XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                          random_state=SEED, n_jobs=1, verbosity=0),
            {
                "n_estimators": [200, 400, 800,2000],
                "max_depth": [1, 2, 3, None],            # depth-1 = additive stumps
                "learning_rate": [0.005, 0.01, 0.02, 0.03],
                "subsample": [0.5, 0.6, 0.7],
                "colsample_bytree": [0.3, 0.4, 0.5],
                "colsample_bylevel": [0.5, 0.7, 1.0],
                # ~13.5k rows: a leaf holding <100 games is fitting individual games.
                "min_child_weight": [100, 200, 400],
                "reg_lambda": [50, 150, 400, 1000],
                "reg_alpha": [0, 1, 10],
                # Minimum loss reduction to split at all — refuses marginal splits
                # outright rather than shrinking them after the fact.
                "gamma": [0, 0.5, 2.0],
            },
            60,
        ),
        "LightGBM": (
            LGBMClassifier(objective="binary", random_state=SEED, verbose=-1,
                           n_jobs=1, subsample_freq=1),
            {
                "n_estimators": [200, 400, 800],
                # num_leaves 63 on this much signal is pure memorisation.
                "num_leaves": [3, 5, 7, 15],
                "max_depth": [2, 3, -1],           # depth cap on top of leaf count
                "learning_rate": [0.005, 0.01, 0.02],
                "subsample": [0.5, 0.6, 0.7],
                "colsample_bytree": [0.3, 0.4, 0.5],
                "min_child_samples": [200, 400, 800],
                "reg_lambda": [50, 150, 400, 1000],
                "reg_alpha": [0, 1, 10],
                "min_split_gain": [0.0, 0.5, 2.0],   # LightGBM's gamma
                # Pulls leaf values toward their parent — shrinks exactly the
                # small-sample leaves that early-season features produce.
                "path_smoothing": [0.0, 1.0, 10.0],
                "extra_trees": [False, True],        # random split thresholds
            },
            60,
        ),
        "CatBoost": (
            CatBoostClassifier(loss_function="Logloss", eval_metric="Logloss",
                               verbose=False, random_seed=SEED, thread_count=1,
                               bootstrap_type="Bernoulli"),
            {
                "iterations": [200, 400, 800],
                "depth": [1, 2, 3, 4],
                "learning_rate": [0.005, 0.01, 0.02],
                "l2_leaf_reg": [10, 30, 100, 300],
                "random_strength": [1.0, 5.0, 20.0],   # split-score noise
                "rsm": [0.3, 0.4, 0.5],
                "subsample": [0.5, 0.7],               # needs Bernoulli bootstrap
                "border_count": [32, 64, 128],         # feature discretisation
                "leaf_estimation_iterations": [1, 5],
            },
            50,
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {
                "n_estimators": [300, 500],
                # max_depth=None let trees grow until leaves were pure — it drove
                # train Brier to 0.2253 and test to the bottom of the table.
                "max_depth": [3, 4, 6, 8,10],
                "min_samples_leaf": [50, 100, 200, 400],
                "min_samples_split": [20, 50, 100],
                "max_features": ["sqrt", 0.2, 0.3, 0.5],
                "max_samples": [0.5, 0.7, 0.9],        # bootstrap fraction
                "ccp_alpha": [0.0, 1e-5, 1e-4],        # cost-complexity pruning
                # log_loss splits on the metric we actually score.
                "criterion": ["gini", "log_loss"],
            },
            40,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {
                "n_estimators": [200, 400, 800, 2000],
                "learning_rate": [0.005, 0.01, 0.02],
                "max_depth": [1, 2, 5,10 ],           # depth-1 = additive stumps
                "subsample": [0.5, 0.6, 0.8],
                "min_samples_leaf": [100, 200, 400],
                "min_samples_split": [20, 100],
                "max_features": ["sqrt", 0.3, 0.5],
                "ccp_alpha": [0.0, 1e-5, 1e-4],
            },
            40,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=SEED),
            {
                "learning_rate": [0.005, 0.01, 0.02],
                "max_iter": [200, 400, 800,2000],
                "max_leaf_nodes": [3, 7, 15],
                "max_depth": [2, 3, None],
                "l2_regularization": [10.0, 50.0, 150.0, 500.0],
                "min_samples_leaf": [200, 400, 800],
                "max_features": [0.3, 0.5, 1.0],
                # Coarser bins are a genuine regulariser: fewer candidate splits.
                "max_bins": [32, 64, 255],
            },
            40,
        ),
        # Small MLP. Ties the linear models rather than beating them (0.2431 vs
        # Logistic's 0.2430 on the temporal holdout) at ~30x the fit cost, so it
        # earns its place as a check on the "this target is basically linear"
        # conclusion, not as the expected winner.
        #
        # Two measured constraints shape this space:
        #   * Architectures stay tiny. The search picked a single 4-unit hidden
        #     layer (~110 parameters) on the L1-selected feature set — a 100-unit
        #     layer has more parameters than this problem has signal.
        #   * alpha tops out at 3. Swept directly: 0.1 -> 0.2441, 1.0 -> 0.2433,
        #     10 -> 0.2482, and >=100 -> 0.2494, i.e. exactly the base rate — the
        #     penalty crushes the net into a constant predictor. The values that
        #     regularise the boosters usefully are lethal here.
        #
        # Convergence: ``early_stopping=False`` (that flag's validation slice is
        # drawn at random, which would leak across the time boundary), but the
        # *training-loss* convergence check is left enabled — it reads only
        # training loss, so it carries no leakage risk. tol is tightened to 1e-6
        # because the 1e-4 default halts at ~34 iterations while the net is still
        # improving; 1e-6 settles at ~93 and 1e-7 changes nothing. max_iter is a
        # fixed, generous ceiling rather than a search axis: with convergence
        # detection working it is never the binding constraint, so tuning it only
        # burns search budget. 3000 is ~3x the slowest config measured (954, for
        # ``(16,8)`` at alpha=0.1 / lr=3e-4 / batch=256); headroom matters because
        # each CV fold trains on a different slice, and a config converging at 954
        # on one fold can need more on another. The ceiling is free — every fit
        # stops at its own convergence point. (Disabling the check instead — the earlier
        # ``n_iter_no_change=10_000`` — forced every fit to run the full max_iter
        # and emit a ConvergenceWarning, for 0.0002 Brier, i.e. half a standard
        # error.) Unscaled inputs would let the high-variance columns dominate,
        # hence the pipeline.
        "MLP": (
            Pipeline([("scaler", StandardScaler()),
                      ("mlp", MLPClassifier(solver="adam", random_state=SEED,
                                            early_stopping=False,
                                            n_iter_no_change=10, tol=1e-6,
                                            max_iter=10000))]),
            {
                "mlp__hidden_layer_sizes": [(2,), (4,), (8,), (16,), (8, 4), (16, 8)],
                "mlp__alpha": [0.1, 0.3, 1.0, 3.0],
                "mlp__learning_rate_init": [0.0003, 0.001, 0.003],
                "mlp__activation": ["relu", "tanh"],
                "mlp__batch_size": [64, 256],
            },
            30,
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


def _print_metrics(models, x_test, y_test, x_train=None, y_train=None):
    """Rank every model by test-set Brier score (the primary evaluation metric).

    Brier score (mean squared error of the predicted win probability) is what we
    optimise and select on, so the leaderboard is sorted by it, lowest first.
    Log-loss / accuracy / AUC are shown only as secondary context.

    When ``x_train``/``y_train`` are supplied, training accuracy and the
    train-minus-test gap are shown alongside. The gap is the overfitting signal:
    MLB single-game outcomes carry little signal, so a model separating the two
    by more than a couple of points is fitting noise, not skill.
    """
    has_train = x_train is not None and y_train is not None
    rows = []
    for name, model in models.items():
        prob = model.predict_proba(x_test)[:, 1]
        pred = (prob >= DECISION_THRESHOLD).astype(int)
        row = {
            "model": name,
            "test_brier": brier_score_loss(y_test, prob),
            "test_logloss": log_loss(y_test, prob),
            "test_acc": accuracy_score(y_test, pred),
            "test_auc": roc_auc_score(y_test, prob),
        }
        if has_train:
            tr_prob = model.predict_proba(x_train)[:, 1]
            # same DECISION_THRESHOLD as the test side, so the two are comparable
            tr_pred = (tr_prob >= DECISION_THRESHOLD).astype(int)
            row["train_brier"] = brier_score_loss(y_train, tr_prob)
            row["train_logloss"] = log_loss(y_train, tr_prob)
            row["train_acc"] = accuracy_score(y_train, tr_pred)
            # Gaps are oriented so POSITIVE always means "better on train than on
            # test", i.e. overfitting — regardless of whether the underlying metric
            # is lower-is-better (brier/logloss) or higher-is-better (accuracy).
            row["brier_gap"] = row["test_brier"] - row["train_brier"]
            row["acc_gap"] = row["train_acc"] - row["test_acc"]
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("test_brier").reset_index(drop=True)

    order = ["model",
             "test_brier", "test_logloss", "test_acc", "test_auc",
             "train_brier", "train_logloss", "train_acc",
             "brier_gap", "acc_gap"]
    table = table[[c for c in order if c in table.columns]]

    print("\n===== MODEL EVALUATION — RANKED BY TEST BRIER (lower = better) =====")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    base = float(y_test.mean())
    print(f"\nBaseline test Brier (always predict base rate {base:.3f}): {base * (1 - base):.4f}")
    if has_train:
        print(f"train n={len(y_train):,} | test n={len(y_test):,}   "
              "(test_* = held-out, train_* = in-sample)")
        print("brier_gap = test_brier - train_brier | acc_gap = train_acc - test_acc")
        print("both gaps: positive = better on train than test = overfitting")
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


def _as_prob_map(probs, x=None):
    """Normalise the ``probs`` argument to ``{name: 1-D probability array}``.

    Accepts a bare array, a ``{name: array}`` mapping, or a ``{name: model}``
    mapping (in which case ``x`` is required and ``predict_proba`` is called).
    """
    if not isinstance(probs, dict):
        return {"model": np.asarray(probs, dtype=float).ravel()}
    out = {}
    for name, v in probs.items():
        if hasattr(v, "predict_proba"):
            if x is None:
                raise ValueError(f"{name!r} is a model, so `x` must be supplied")
            out[name] = v.predict_proba(x)[:, 1]
        else:
            out[name] = np.asarray(v, dtype=float).ravel()
    return out


def calibration_table(y_true, probs, x=None, n_bins=10, strategy="quantile"):
    """Reliability (calibration) curve as a tidy DataFrame — one row per bin.

    ``sklearn.calibration.calibration_curve`` returns only ``(frac_pos,
    mean_pred)``: it drops the per-bin counts and silently omits empty bins. That
    is the information you need most here — predicted win probabilities pile up
    near 0.5, so an eye-catching gap out at 0.8 routinely rests on a handful of
    games. This keeps the counts and attaches a binomial standard error so a real
    miscalibration is distinguishable from small-sample noise.

    Parameters
    ----------
    y_true : array-like of {0, 1}
    probs : array, ``{name: array}``, or ``{name: fitted model}``
        With fitted models, pass ``x`` too.
    x : feature frame, required only when ``probs`` holds models.
    n_bins : int
    strategy : {"quantile", "uniform"}
        ``quantile`` (default) puts equal *counts* per bin, so every row is
        equally trustworthy — the right choice for tightly-clustered predictions.
        ``uniform`` cuts [0, 1] into equal widths, matching sklearn's default and
        the usual reliability-diagram x-axis.

    Returns
    -------
    DataFrame with columns: model, bin, bin_lo, bin_hi, n, share, mean_pred,
    frac_pos, gap (frac_pos - mean_pred), se (binomial SE of frac_pos), and
    gap_sigma (gap in standard errors; |gap_sigma| > 2 is the interesting case).
    """
    y = np.asarray(y_true, dtype=float).ravel()
    rows = []
    for name, p in _as_prob_map(probs, x).items():
        if len(p) != len(y):
            raise ValueError(f"{name!r}: {len(p)} probabilities vs {len(y)} labels")
        if strategy == "quantile":
            edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        elif strategy == "uniform":
            edges = np.linspace(0.0, 1.0, n_bins + 1)
        else:
            raise ValueError("strategy must be 'quantile' or 'uniform'")
        # right-closed bins; clip so the minimum value lands in bin 0
        idx = np.clip(np.searchsorted(edges, p, side="left") - 1, 0, len(edges) - 2)
        for b in range(len(edges) - 1):
            m = idx == b
            n = int(m.sum())
            if n == 0:
                continue
            frac, mean_p = float(y[m].mean()), float(p[m].mean())
            se = float(np.sqrt(max(frac * (1 - frac), 0.0) / n))
            rows.append({
                "model": name, "bin": b,
                "bin_lo": float(edges[b]), "bin_hi": float(edges[b + 1]),
                "n": n, "share": n / len(y),
                "mean_pred": mean_p, "frac_pos": frac,
                "gap": frac - mean_p, "se": se,
                "gap_sigma": (frac - mean_p) / se if se > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def calibration_summary(y_true, probs, x=None, n_bins=10, strategy="quantile"):
    """One row per model: Brier, its three-way decomposition, ECE and MCE.

    The Murphy decomposition ``Brier = reliability - resolution + uncertainty``
    separates the two things a calibration curve shows at once:

    * ``reliability`` — squared distance from the diagonal, weighted by bin count
      (lower is better; this is what calibration fixes).
    * ``resolution``  — how far bins move away from the base rate, i.e. how much
      the model actually discriminates (higher is better; calibration cannot
      create it).
    * ``uncertainty`` — ``base_rate * (1 - base_rate)``, the irreducible floor.

    Useful here because a well-calibrated model with near-zero resolution scores
    almost exactly the base-rate Brier while looking perfect on a reliability
    diagram.  ``ece`` is the count-weighted mean |gap|, ``mce`` the worst bin.
    """
    tab = calibration_table(y_true, probs, x=x, n_bins=n_bins, strategy=strategy)
    y = np.asarray(y_true, dtype=float).ravel()
    base = float(y.mean())
    pm = _as_prob_map(probs, x)
    out = []
    for name, g in tab.groupby("model", sort=False):
        w = g["n"] / g["n"].sum()
        rel = float((w * (g["mean_pred"] - g["frac_pos"]) ** 2).sum())
        res = float((w * (g["frac_pos"] - base) ** 2).sum())
        out.append({
            "model": name,
            "brier": float(np.mean((pm[name] - y) ** 2)),
            "reliability": rel, "resolution": res,
            "uncertainty": base * (1 - base),
            "ece": float((w * g["gap"].abs()).sum()),
            "mce": float(g["gap"].abs().max()),
            "base_rate": base,
            "n_bins_used": int(len(g)),
        })
    return pd.DataFrame(out).sort_values("brier").reset_index(drop=True)


def run_all_models(x_train, x_test, y_train, y_test):
    """Search, calibrate, ensemble, shrink, evaluate; return the best model.

    Returns
    -------
    best_estimator : the deployed model (a calibrated model / ensemble, possibly
        wrapped in base-rate shrinkage) chosen by **test-set Brier**. NOTE: this is
        selection on the test set, so its test Brier is optimistically biased — it is
        a "who won the holdout" report, not an unbiased generalisation estimate (use
        ``walk_forward_validation`` for that). Calibration and shrinkage are still fit
        only on the selection set; pick by ``sel_brier`` inside to restore leakage-safe
        selection.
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

    # Per-model base-rate shrinkage, optimised on the clean selection set (NEVER the
    # test set), plus each model's selection-set Brier for reference.
    sel_brier, shrink_w = {}, {}
    for name, m in models.items():
        p = m.predict_proba(x_sel)[:, 1]
        w = _optimize_shrinkage(p, y_sel, base_rate)
        shrink_w[name] = w
        sel_brier[name] = brier_score_loss(y_sel, w * p + (1 - w) * base_rate)

    # Wrap each model in its (selection-set-tuned) shrinkage so it is evaluated in
    # deployed form. Only the shrinkage weight is tuned here — on x_sel, not test.
    deployed = {}
    for name, m in models.items():
        w = shrink_w[name]
        deployed[name] = (ShrinkageWrapper(m, w, base_rate).fit(x_sel, y_sel)
                          if w < 0.999 else m)

    # Best model chosen by TEST-set Brier (the caller's requested primary metric).
    # CAVEAT: this is selection *on the test set* — best-of-k on the holdout — so the
    # winner's test Brier is optimistically biased and is NOT an unbiased estimate of
    # generalisation. Calibration + shrinkage are still fit only on the selection set;
    # only this final pick uses the test score. For an unbiased number use
    # walk_forward_validation. (To restore leakage-safe selection, pick by sel_brier.)
    test_brier = {name: brier_score_loss(y_test, deployed[name].predict_proba(x_test)[:, 1])
                  for name in models}
    best_model_name = min(test_brier, key=test_brier.get)
    w_best = shrink_w[best_model_name]
    best_estimator = deployed[best_model_name]

    print("\n===== BEST MODEL OVERALL (by TEST-set Brier) =====")
    print(f"Model: {best_model_name}  (shrinkage weight={w_best:.3f}, base_rate={base_rate:.3f})")
    print(f"Test Brier: {test_brier[best_model_name]:.5f}   "
          f"(selection-set Brier: {sel_brier[best_model_name]:.5f})")
    print("  NOTE: selected on the test set → this Brier is optimistically biased; "
          "use walk_forward_validation for an unbiased estimate.")
    if best_model_name in results:
        print("Params:", results[best_model_name][0])
    print(f"\n===== TOTAL TRAINING TIME =====\n{time.time() - total_start:.2f} seconds")

    _print_metrics(models, x_test, y_test, x_train, y_train)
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
        pred = (prob >= DECISION_THRESHOLD).astype(int)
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
