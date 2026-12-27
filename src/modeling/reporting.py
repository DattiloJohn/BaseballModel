"""Console reports and plots for model search, calibration, importance and walk-forward.

In plain words: prints the scores and draws the charts seen in the main notebook.

Library modules compute; this module presents. Everything here prints or draws and
returns the tables it shows, so notebooks can keep working with them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score, roc_curve

from src.modeling import backtest
from src.modeling.run_models import (
    DECISION_THRESHOLD,
    SEED,
    Features,
    Labels,
    ModelSearchResult,
    ProbabilityModel,
    home_win_probability,
    underlying_estimator,
)

TREE_MODEL_NAMES: Final[tuple[str, ...]] = (
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "Random Forest",
    "Gradient Boosting",
    "AdaBoost",
)
"""Families whose calibrated wrapper exposes ``estimator.feature_importances_``."""
TOP_FEATURES: Final[int] = 20
PERMUTATION_REPEATS: Final[int] = 10
CALIBRATION_PLOT_BINS: Final[int] = 20
SWEEP_NOISE_SPREAD: Final[float] = 0.0005
"""A walk-forward Brier spread below this across a window dimension is within noise."""
LEADERBOARD_COLUMNS: Final[tuple[str, ...]] = (
    "model", "test_brier", "test_logloss", "test_acc", "test_auc",
    "train_brier", "train_logloss", "train_acc", "brier_gap", "acc_gap",
)  # fmt: skip


def _format_four_decimals(value: float) -> str:
    return f"{value:.4f}"


# ---------------------------------------------------------------------------
# Model search
# ---------------------------------------------------------------------------
def _classification_metrics(
    model: ProbabilityModel, features: Features, labels: Labels
) -> dict[str, float]:
    probabilities = home_win_probability(model, features)
    calls = (probabilities >= DECISION_THRESHOLD).astype(int)
    return {
        "brier": float(brier_score_loss(labels, probabilities)),
        "logloss": float(log_loss(labels, probabilities)),
        "acc": float(accuracy_score(labels, calls)),
        "auc": float(roc_auc_score(labels, probabilities)),
    }


def _metric_row(
    name: str,
    model: ProbabilityModel,
    test: tuple[Features, Labels],
    train: tuple[Features, Labels] | None,
) -> dict[str, object]:
    test_metrics = _classification_metrics(model, *test)
    row: dict[str, object] = {
        "model": name,
        **{f"test_{key}": value for key, value in test_metrics.items()},
    }
    if train is None:
        return row
    train_metrics = _classification_metrics(model, *train)
    row.update(
        {
            "train_brier": train_metrics["brier"],
            "train_logloss": train_metrics["logloss"],
            "train_acc": train_metrics["acc"],
            # both gaps are oriented so positive means "better on train than test"
            "brier_gap": test_metrics["brier"] - train_metrics["brier"],
            "acc_gap": train_metrics["acc"] - test_metrics["acc"],
        }
    )
    return row


def model_leaderboard(
    models: Mapping[str, ProbabilityModel],
    x_test: Features,
    y_test: Labels,
    x_train: Features | None = None,
    y_train: Labels | None = None,
) -> pd.DataFrame:
    """Every model ranked by test Brier (the metric optimised and selected on).

    With training data, in-sample metrics and the train/test gaps are added: a model that
    separates the two by more than a couple of points is fitting noise.
    """
    train = (x_train, y_train) if x_train is not None and y_train is not None else None
    rows = [_metric_row(name, model, (x_test, y_test), train) for name, model in models.items()]
    table = pd.DataFrame(rows).sort_values("test_brier").reset_index(drop=True)
    return table[[column for column in LEADERBOARD_COLUMNS if column in table.columns]]


def print_model_leaderboard(
    table: pd.DataFrame, y_test: Labels, y_train: Labels | None = None
) -> None:
    """Print :func:`model_leaderboard` with the base-rate baseline."""
    print("\n===== MODEL EVALUATION — RANKED BY TEST BRIER (lower = better) =====")
    print(table.to_string(index=False, float_format=_format_four_decimals))
    base_rate = float(y_test.mean())
    print(
        f"\nBaseline test Brier (always predict base rate {base_rate:.3f}): "
        f"{base_rate * (1 - base_rate):.4f}"
    )
    if y_train is not None:
        print(
            f"train n={len(y_train):,} | test n={len(y_test):,}   "
            "(test_* = held-out, train_* = in-sample)"
        )
        print("brier_gap = test_brier - train_brier | acc_gap = train_acc - test_acc")
        print("both gaps: positive = better on train than test = overfitting")


def plot_roc_and_calibration(
    models: Mapping[str, ProbabilityModel], x_test: Features, y_test: Labels
) -> None:
    """ROC curves and reliability diagrams for every model."""
    plt.figure(figsize=(10, 6))
    for name, model in models.items():
        probabilities = home_win_probability(model, x_test)
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
        auc = roc_auc_score(y_test, probabilities)
        plt.plot(false_positive_rate, true_positive_rate, label=f"{name} (AUC = {auc:.2f})")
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
        probabilities = home_win_probability(model, x_test)
        fraction_positive, mean_prediction = calibration_curve(
            y_test, probabilities, n_bins=CALIBRATION_PLOT_BINS
        )
        brier = brier_score_loss(y_test, probabilities)
        plt.plot(mean_prediction, fraction_positive, marker="o", label=f"{name} (BS={brier:.4f})")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration Curves (Reliability Diagrams)")
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()
    plt.show()


def print_model_search_report(
    result: ModelSearchResult,
    x_train: Features,
    x_test: Features,
    y_train: Labels,
    y_test: Labels,
    plot: bool = True,
) -> pd.DataFrame:
    """Print the winner, the leaderboard and the deployed Brier; plot the curves.

    Returns:
        The leaderboard table.
    """
    best_name = result.best_model_name
    print("\n===== BEST MODEL OVERALL (by selection-slice Brier) =====")
    print(
        f"Model: {best_name}  (shrinkage weight={result.shrinkage[best_name].weight:.3f}, "
        f"base_rate={result.base_rate:.3f})"
    )
    print(
        f"Test Brier: {result.test_brier[best_name]:.5f}   "
        f"(selection-set Brier: {result.shrinkage[best_name].selection_brier:.5f})"
    )
    print(
        "  NOTE: chosen on the selection slice, so the test Brier is an honest holdout "
        "score; walk_forward_validation gives the season-by-season estimate."
    )
    if best_name in result.search_scores:
        print("Params:", result.search_scores[best_name].best_params)
    print(f"\n===== TOTAL TRAINING TIME =====\n{result.training_seconds:.2f} seconds")
    models: dict[str, ProbabilityModel] = {
        name: model for name, model in result.models.items() if isinstance(model, ProbabilityModel)
    }
    table = model_leaderboard(models, x_test, y_test, x_train, y_train)
    print_model_leaderboard(table, y_test, y_train)
    print(f"\nDeployed model ({best_name}, shrunk) test Brier: {result.test_brier[best_name]:.4f}")
    if plot:
        plot_roc_and_calibration(models, x_test, y_test)
    return table


# ---------------------------------------------------------------------------
# Calibration and walk-forward
# ---------------------------------------------------------------------------
def print_calibration_report(
    summary: pd.DataFrame,
    reliability_curve: pd.DataFrame,
    best_model_name: str,
    market_games: int,
    test_games: int,
) -> None:
    """Print the calibration summary (with the market reference) and the best model's curve."""
    print("===== CALIBRATION SUMMARY (Brier = reliability - resolution + uncertainty) =====")
    print(
        f"market comparison uses {market_games} of {test_games} test games "
        "(those with a closing line in platinum.game_odds)\n"
    )
    print(summary.round(5).to_string(index=False))
    print("\n  reliability : distance from the diagonal — what calibration fixes (lower better)")
    print("  resolution  : how far bins move off the base rate — discrimination (higher better)")
    print("  uncertainty : base_rate*(1-base_rate), the irreducible floor")
    print(f"\n===== RELIABILITY CURVE — {best_model_name} (quantile bins) =====")
    best_curve = reliability_curve[reliability_curve["model"] == best_model_name]
    print(best_curve.round(4).to_string(index=False))


def print_walk_forward(folds: pd.DataFrame, labels: Labels) -> None:
    """Print walk-forward results with their mean and the base-rate baseline."""
    base_rate = float(labels.mean())
    print("===== WALK-FORWARD VALIDATION (train on all prior seasons) =====")
    print(folds.round(4))
    print(
        f"\nMean Brier across seasons: {folds['brier'].mean():.4f}  "
        f"(std {folds['brier'].std():.4f})"
    )
    print(f"Baseline Brier (predict base rate): {base_rate * (1 - base_rate):.4f}")


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
def tree_feature_importances(
    models: Mapping[str, object], columns: Sequence[str]
) -> dict[str, pd.Series[float]]:
    """Raw split importances of each tree family's underlying (uncalibrated) estimator."""
    return {
        name: pd.Series(underlying_estimator(model).feature_importances_, index=list(columns))  # type: ignore[attr-defined]  # untyped sklearn estimators
        for name, model in models.items()
        if name in TREE_MODEL_NAMES
    }


def plot_tree_feature_importances(importances: Mapping[str, pd.Series[float]]) -> None:
    """One horizontal bar chart of importances per tree family."""
    _figure, axes = plt.subplots(len(importances), 1, figsize=(12, 6 * len(importances)))
    for axis, (name, family_importances) in zip(
        np.atleast_1d(axes), importances.items(), strict=True
    ):
        ordered = family_importances.sort_values(ascending=True)
        ordered.plot(kind="barh", ax=axis, color="steelblue")
        axis.set_title(f"{name} — Feature Importance", fontsize=13, fontweight="bold")
        axis.set_xlabel("Importance Score")
        axis.axvline(x=ordered.mean(), color="red", linestyle="--", label="Mean")
        axis.legend()
    plt.tight_layout()
    plt.show()


def consensus_importance(importances: Mapping[str, pd.Series[float]]) -> pd.DataFrame:
    """Importances normalised per family, with their mean and spread across families."""
    first = next(iter(importances.values()))
    table = pd.DataFrame(index=first.index)
    for name, family_importances in importances.items():
        table[name] = family_importances / family_importances.sum()
    # both from the families alone: the mean must not count as one of them in the spread
    summary = table.assign(mean_importance=table.mean(axis=1), std_importance=table.std(axis=1))
    return summary.sort_values("mean_importance", ascending=False)


def report_consensus_importance(table: pd.DataFrame) -> None:
    """Print and plot the top consensus importances with their spread."""
    print(f"\n===== CONSENSUS FEATURE IMPORTANCE (Top {TOP_FEATURES}) =====")
    print(table[["mean_importance", "std_importance"]].head(TOP_FEATURES).round(4))
    _figure, axis = plt.subplots(figsize=(12, 10))
    top = table["mean_importance"].head(TOP_FEATURES).sort_values(ascending=True)
    top.plot(
        kind="barh",
        ax=axis,
        color="steelblue",
        xerr=table["std_importance"].loc[top.index],
        capsize=3,
    )
    families = [name for name in table.columns if name not in ("mean_importance", "std_importance")]
    axis.set_title(
        f"Consensus Feature Importance (Top {TOP_FEATURES})\naveraged across {', '.join(families)}",
        fontsize=13,
        fontweight="bold",
    )
    axis.set_xlabel("Normalised Importance (avg across models)")
    axis.axvline(x=top.mean(), color="red", linestyle="--", label="Mean")
    axis.legend()
    plt.tight_layout()
    plt.show()


def permutation_importance_table(
    models: Mapping[str, object], x_test: Features, y_test: Labels, n_jobs: int
) -> pd.DataFrame:
    """Mean Brier improvement from each feature, per model and averaged, best first."""
    per_model: dict[str, pd.Series[float]] = {}
    for name, model in models.items():
        print(f"Computing permutation importance for {name}...")
        permuted = permutation_importance(
            model, x_test, y_test, scoring="neg_brier_score",
            n_repeats=PERMUTATION_REPEATS, random_state=SEED, n_jobs=n_jobs,
        )  # fmt: skip
        per_model[name] = pd.Series(permuted.importances_mean, index=x_test.columns)
    table = pd.DataFrame(per_model)
    table["mean_importance"] = table.mean(axis=1)
    return table.sort_values("mean_importance", ascending=False)


def report_permutation_importance(table: pd.DataFrame) -> pd.Series[float]:
    """Print and plot the top permutation importances; return the harmful features."""
    print(f"\n===== PERMUTATION IMPORTANCE (Top {TOP_FEATURES}) =====")
    print(table[["mean_importance"]].head(TOP_FEATURES).round(4))
    _figure, axis = plt.subplots(figsize=(12, 10))
    top = table["mean_importance"].head(TOP_FEATURES).sort_values(ascending=True)
    top.plot(kind="barh", ax=axis, color="darkorange")
    axis.set_title(
        f"Permutation Importance (Top {TOP_FEATURES})\naveraged across all models",
        fontsize=13,
        fontweight="bold",
    )
    axis.set_xlabel("Mean Brier Score improvement when feature is present")
    axis.axvline(x=0, color="red", linestyle="--", label="No effect")
    axis.legend()
    plt.tight_layout()
    plt.show()
    harmful = table[table["mean_importance"] < 0]["mean_importance"].sort_values()
    if harmful.empty:
        print("\nNo features with negative permutation importance found.")
    else:
        print("\n===== FEATURES WITH NEGATIVE PERMUTATION IMPORTANCE =====")
        print("These features are hurting model performance and should be reviewed:")
        print(harmful.round(4))
    return harmful


# ---------------------------------------------------------------------------
# Betting backtest
# ---------------------------------------------------------------------------
def print_backtest_report(games: pd.DataFrame, settings: backtest.BacktestSettings) -> None:
    """Print band coverage, band Brier (model vs market), the value-bet tables and the baseline."""
    band = backtest.in_probability_band(games, settings)
    band_label = f"[{settings.band_low},{settings.band_high}]"
    model_brier = ((games["p_home"][band] - games["home_win"][band]) ** 2).mean()
    market_brier = ((games["close_home_prob_novig"][band] - games["home_win"][band]) ** 2).mean()
    print(f"{settings.test_season} games with pred + usable odds: {len(games)}")
    print(f"in calibrated band p_home in {band_label}: {band.sum()} of {len(games)}")
    print(f"  band Brier: model {model_brier:.4f} | market {market_brier:.4f}\n")
    print(
        f"===== {settings.test_season} VALUE-BET RETURN — calibrated band p_home in {band_label} ====="
    )
    print(backtest.value_bet_table(games, settings).to_string(index=False))
    print("\n----- (for contrast) full range, no band filter -----")
    print(backtest.value_bet_table(games, settings, use_band=False).to_string(index=False))
    print(
        f"\nbaseline  bet-all-home   ROI={backtest.bet_all_home_roi_pct(games, settings.stake):+.2f}%"
    )
    print("\nNote: a negative ROI means the model does not beat the ~5% vig at the close.")


# ---------------------------------------------------------------------------
# Window sweep
# ---------------------------------------------------------------------------
def print_sweep_report(results: pd.DataFrame) -> None:
    """Best window per dimension, with the spread that says whether the choice matters."""
    print("\n" + "=" * 60)
    print("BEST WINDOW PER DIMENSION (lower Brier = better)")
    print("=" * 60)
    for dimension, candidates in results.groupby("dimension"):
        ranked = candidates.sort_values("brier")
        best = ranked.iloc[0]
        spread = ranked["brier"].max() - ranked["brier"].min()
        flag = "  <-- within noise" if spread < SWEEP_NOISE_SPREAD else ""
        print(
            f"  {dimension!s:8} best = {best['value']!s:<12} "
            f"brier={best['brier']:.5f}  (spread {spread:.5f}){flag}"
        )
    print(
        f"\nNote: a spread < ~{SWEEP_NOISE_SPREAD} across a dimension means the choice barely "
        "moves the needle on this low-signal target — don't over-tune it."
    )


def print_setting_choices(
    label: str,
    bettable: Mapping[int, pd.DataFrame],
    rule: backtest.BetsAtEdge,
    bet_seasons: Sequence[int] = (2025, 2026),
) -> None:
    """Print each season's bets at the setting chosen on the season before, and the best settings.

    ``bettable`` holds each season's bettable games with out-of-sample predictions, and ``rule``
    is the market's value-bet function (:func:`src.modeling.backtest.choose_then_bet`).
    """
    grid = backtest.setting_grid()
    print(f"===== {label}: setting chosen on season N-1, bet on season N =====")
    chosen = backtest.choose_then_bet(bettable, bet_seasons, rule, grid)
    print(chosen.to_string(index=False))
    for season in bet_seasons:
        results = backtest.grid_results(bettable[season - 1], grid, rule)
        eligible = results[results["n_bets"] >= backtest.MIN_CHOICE_BETS]
        print(f"\n  {season - 1}: best eligible settings (the choice for {season})")
        print(eligible.sort_values("roi_pct", ascending=False).head(3).to_string(index=False))
    print()
