"""Printing and plotting for the totals notebook (``BaseballModelTotal.ipynb``).

In plain words: prints the scores and draws the charts of the total-runs notebook.

The totals twin of :mod:`src.modeling.reporting`: the model-search leaderboard (ranked by holdout
squared error), the over/under calibration at common lines with the closing market as a
reference, the walk-forward table and the over/under backtest.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.calibration_metrics import calibration_summary, calibration_table
from src.modeling.run_models import Features
from src.totals.total_backtest import (
    TotalBacktestSettings,
    bet_every_side_roi_pct,
    in_over_band,
    total_value_bet_table,
)
from src.totals.total_models import (
    MeanModel,
    TotalRunsModel,
    Totals,
    TotalSearchResult,
    squared_error,
    total_metrics,
)

REFERENCE_LINES: Final[tuple[float, ...]] = (7.5, 8.5, 9.5)
"""Half-run lines the over/under calibration is shown at (no pushes)."""


def _four(value: float) -> str:
    return f"{value:.4f}"


# ---------------------------------------------------------------------------
# Model search
# ---------------------------------------------------------------------------
def total_leaderboard(
    result: TotalSearchResult,
    x_train: Features,
    x_test: Features,
    y_train: Totals,
    y_test: Totals,
) -> pd.DataFrame:
    """Every deployed model ranked by holdout squared error, with its gain over the training mean.

    A raw train-minus-test gap would mostly measure how variable the seasons are (the test
    seasons happen to be less variable, so even predicting the training mean looks better on
    test). The gain over predicting every game at the training mean removes that:
    ``train_gain`` and ``test_gain`` are the squared-error reductions on each set, and
    ``gain_drop`` is how much of the training gain is lost on the holdout (large = overfitting).
    """
    rows: list[dict[str, object]] = []
    train_baseline = squared_error(y_train, np.full(len(y_train), result.training_mean))
    test_baseline = squared_error(y_test, np.full(len(y_test), result.training_mean))
    for name, model in result.deployed_models.items():
        test = result.test_metrics[name]
        train_mse = squared_error(y_train, model.predict(x_train))
        shrinkage = result.shrinkage[name]
        rows.append(
            {
                "model": name,
                "test_mse": test.mse,
                "test_rmse": test.rmse,
                "test_mae": test.mae,
                "test_bias": test.bias,
                "test_log_score": test.log_score,
                "train_gain": train_baseline - train_mse,
                "test_gain": test_baseline - test.mse,
                "gain_drop": (train_baseline - train_mse) - (test_baseline - test.mse),
                "selection_mse": shrinkage.selection_mse,
                "recalibration": shrinkage.recalibration,
                "shrink_weight": shrinkage.weight,
                "size": shrinkage.size,
            }
        )
    return pd.DataFrame(rows).sort_values("test_mse").reset_index(drop=True)


def plot_predicted_against_actual(
    models: Mapping[str, TotalRunsModel], x_test: Features, y_test: Totals, bins: int = 10
) -> None:
    """Mean actual total in each decile of predicted total, one line per model."""
    actual = np.asarray(y_test, dtype=np.float64)
    _figure, axis = plt.subplots(figsize=(7, 6))
    low, high = np.inf, -np.inf
    for name, model in models.items():
        predicted = model.predict(x_test)
        edges = np.unique(np.quantile(predicted, np.linspace(0, 1, bins + 1)))
        index = np.clip(np.searchsorted(edges, predicted, side="left") - 1, 0, len(edges) - 2)
        means = (
            pd.DataFrame({"bin": index, "predicted": predicted, "actual": actual})
            .groupby("bin")
            .mean()
        )
        axis.plot(means["predicted"], means["actual"], marker="o", label=name)
        low, high = min(low, means.min().min()), max(high, means.max().max())
    axis.plot([low, high], [low, high], linestyle="--", color="grey", label="perfect")
    axis.set_xlabel("predicted total (decile mean)")
    axis.set_ylabel("actual total (decile mean)")
    axis.set_title("Holdout: predicted vs actual total runs")
    axis.legend(fontsize=8)
    plt.show()


def print_total_search_report(
    result: TotalSearchResult,
    x_train: Features,
    x_test: Features,
    y_train: Totals,
    y_test: Totals,
    plot: bool = True,
    *,
    row: str = "game",
    plot_curves: Callable[
        [Mapping[str, TotalRunsModel], Features, Totals], None
    ] = plot_predicted_against_actual,
) -> pd.DataFrame:
    """Print the winner, the leaderboard and the training-mean baseline; plot the decile curves.

    ``row`` names what one row is (a game, or a strikeout model's start).

    Returns:
        The leaderboard table.
    """
    best = result.best_model_name
    shrinkage = result.shrinkage[best]
    test = result.test_metrics[best]
    print("\n===== BEST MODEL OVERALL (by selection-slice squared error) =====")
    print(
        f"Model: {best}  (recalibration={shrinkage.recalibration}, "
        f"shrink weight={shrinkage.weight:.3f}, training mean={result.training_mean:.3f}, "
        f"negative-binomial size={shrinkage.size:.2f})"
    )
    print(
        f"Test MSE: {test.mse:.4f}  RMSE: {test.rmse:.4f}  MAE: {test.mae:.4f}  "
        f"bias: {test.bias:+.3f}  (selection MSE: {shrinkage.selection_mse:.4f})"
    )
    print(
        "  NOTE: chosen on the selection slice, so the test scores are honest holdout scores; "
        "walk-forward gives the season-by-season estimate."
    )
    if best in result.search_scores:
        print("Params:", result.search_scores[best].best_params)
    print(f"\n===== TOTAL TRAINING TIME =====\n{result.training_seconds:.2f} seconds")
    table = total_leaderboard(result, x_train, x_test, y_train, y_test)
    print("\n===== MODEL EVALUATION — RANKED BY TEST MSE (lower = better) =====")
    print(table.to_string(index=False, float_format=_four))
    baseline = total_metrics(y_test, np.full(len(y_test), result.training_mean), shrinkage.size)
    print(
        f"\nBaseline (every {row} at the training mean {result.training_mean:.3f}): "
        f"MSE {baseline.mse:.4f}  RMSE {baseline.rmse:.4f}  MAE {baseline.mae:.4f}  "
        f"bias {baseline.bias:+.3f}"
    )
    print(
        f"train n={len(y_train):,} | test n={len(y_test):,} {row}s   train_gain / test_gain = "
        "squared-error reduction against the training mean; gain_drop = train_gain - test_gain "
        "(large = overfitting)"
    )
    if plot:
        top = table["model"].head(4).tolist()
        plot_curves({name: result.deployed_models[name] for name in top}, x_test, y_test)
    return table


# ---------------------------------------------------------------------------
# Over/under calibration
# ---------------------------------------------------------------------------
def over_probabilities(
    models: Mapping[str, TotalRunsModel], features: Features, line: float
) -> dict[str, NDArray[np.float64]]:
    """Each model's chance that the total goes over ``line`` (a half-run line: no push)."""
    lines = np.full(len(features), line)
    return {name: model.line_probabilities(features, lines).over for name, model in models.items()}


def over_calibration(
    models: Mapping[str, TotalRunsModel],
    features: Features,
    totals: Totals,
    lines: Sequence[float] = REFERENCE_LINES,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Brier decomposition and reliability bins of every model's over chance at each line.

    Returns:
        ``(summary, curve)``: :func:`src.modeling.calibration_metrics.calibration_summary` and
        :func:`~src.modeling.calibration_metrics.calibration_table` rows with a ``line`` column.
    """
    summaries, curves = [], []
    actual = np.asarray(totals, dtype=np.float64)
    for line in lines:
        outcomes = (actual > line).astype(int)
        chances = over_probabilities(models, features, line)
        summaries.append(calibration_summary(outcomes, chances, n_bins=n_bins).assign(line=line))
        curves.append(calibration_table(outcomes, chances, n_bins=n_bins).assign(line=line))
    return pd.concat(summaries, ignore_index=True), pd.concat(curves, ignore_index=True)


def market_comparison(
    model: TotalRunsModel,
    features: Features,
    totals: Totals,
    market: pd.DataFrame,
    *,
    row: str = "game",
    line_column: str = "total_close_total",
    over_column: str = "total_close_over_prob_novig",
) -> pd.DataFrame:
    """Model against the closing line on the rows that have one, pushes set aside.

    Args:
        model: The deployed winner.
        features: Rows aligned with ``totals`` and ``market``.
        totals: Actual counts.
        market: ``line_column`` and ``over_column`` per row (NaN without).
        row: What one row is, for the column names.
        line_column: The closing line.
        over_column: The closing no-vig chance of going over.

    Returns:
        One row each for the model and the market: rows, squared error of the expected count
        (the line for the market), and the Brier score of the over chance at the closing line.
    """
    has_line = market[line_column].notna().to_numpy()
    if not has_line.any():
        return pd.DataFrame()
    line = market[line_column].to_numpy()[has_line]
    actual = np.asarray(totals, dtype=np.float64)[has_line]
    decided = actual != line
    chances = model.line_probabilities(features[has_line], line).over_without_push()
    model_mean = model.predict(features[has_line])
    over = (actual > line).astype(float)
    market_over = market[over_column].to_numpy()[has_line]
    return pd.DataFrame(
        [
            {
                "source": source,
                f"{row}s": int(has_line.sum()),
                "mse": squared_error(actual, mean),
                f"decided_{row}s": int(decided.sum()),
                "over_brier": float(np.mean((chance[decided] - over[decided]) ** 2)),
                "mean_minus_actual": float(np.mean(mean - actual)),
            }
            for source, mean, chance in (
                ("model", model_mean, chances),
                ("market close", line, market_over),
            )
        ]
    )


def print_total_calibration_report(
    summary: pd.DataFrame,
    curve: pd.DataFrame,
    best_model_name: str,
    market: pd.DataFrame,
    *,
    row: str = "game",
    count: str = "total",
) -> None:
    """Print the over/under calibration at each line, the winner's curve and the market check.

    ``row`` names what one row is and ``count`` what the line is on (a game's total, a start's
    strikeouts).
    """
    print("===== OVER/UNDER CALIBRATION (Brier = reliability - resolution + uncertainty) =====")
    for line, rows in summary.groupby("line"):
        print(f"\n--- over {line} ---")
        print(rows.drop(columns="line").sort_values("brier").round(5).to_string(index=False))
    print("\n  reliability : distance from the diagonal (lower better)")
    print("  resolution  : how far bins move off the base rate — discrimination (higher better)")
    best_curve = curve[curve["model"] == best_model_name]
    for line, rows in best_curve.groupby("line"):
        print(f"\n===== {best_model_name}: reliability at over {line} =====")
        columns = ["bin_lo", "bin_hi", "n", "mean_pred", "frac_pos", "gap", "gap_sigma"]
        print(rows[columns].round(4).to_string(index=False))
    if market.empty:
        print(f"\nno test {row} has a closing {count} line (the closing lines start in 2024)")
        return
    print(
        f"\n===== AGAINST THE CLOSING {count.upper()} LINE "
        f"(test {row}s with a line; pushes set aside) ====="
    )
    print(market.round(5).to_string(index=False))
    print(
        f"  mse: of the expected {count} (the market's is the line itself, a median-type number)\n"
        "  over_brier: of the chance of going over the closing line (0.25 is a coin flip)"
    )


# ---------------------------------------------------------------------------
# Walk-forward and the backtest
# ---------------------------------------------------------------------------
def print_total_walk_forward(table: pd.DataFrame, incomplete: Sequence[int] = ()) -> None:
    """Print walk-forward scores with their means and the training-mean baseline.

    ``incomplete`` names seasons scored without some inputs (a season Retrosheet has not
    published has no temperature or umpire yet); they are flagged so they are not read as like-for-like.
    """
    print("===== WALK-FORWARD VALIDATION (train on all prior seasons) =====")
    print(table.round(4).to_string())
    print(
        f"\nMean MSE across seasons: {table['mse'].mean():.4f} (std {table['mse'].std():.4f})  "
        f"| RMSE of that mean {np.sqrt(table['mse'].mean()):.4f}"
    )
    print(f"Baseline MSE (predict the training seasons' mean): {table['baseline_mse'].mean():.4f}")
    print(
        f"Model better than the baseline in {(table['mse'] < table['baseline_mse']).sum()} of "
        f"{len(table)} seasons"
    )
    flagged = [season for season in incomplete if season in table.index]
    if flagged:
        print(
            f"WARNING: {', '.join(map(str, flagged))} scored without temperature or umpire data "
            "(filled with training medians): not like-for-like with the other seasons"
        )


def print_total_backtest_report(games: pd.DataFrame, settings: TotalBacktestSettings) -> None:
    """Print band coverage, the over-chance Brier (model vs market), value bets and baselines."""
    band = in_over_band(games, settings)
    decided = games["result"] != "push"
    over = (games["result"] == "over").astype(float)
    in_band = band & decided
    model_brier = float(((games["p_over_decided"] - over)[in_band] ** 2).mean())
    market_brier = float(((games["total_close_over_prob_novig"] - over)[in_band] ** 2).mean())
    band_label = f"[{settings.band_low},{settings.band_high}]"
    print(f"{settings.test_season} games with a prediction and a closing total: {len(games)}")
    print(f"pushes: {int((~decided).sum())}  |  in band p_over in {band_label}: {int(band.sum())}")
    print(
        f"  band over Brier (pushes set aside): model {model_brier:.4f} | market {market_brier:.4f}"
    )
    print(
        f"  mean expected total {games['mean'].mean():.3f} | mean line "
        f"{games['total_close_total'].mean():.3f} | mean actual {games['total_runs'].mean():.3f}\n"
    )
    print(f"===== {settings.test_season} OVER/UNDER RETURN — band p_over in {band_label} =====")
    print(total_value_bet_table(games, settings).to_string(index=False))
    print("\n----- (for contrast) full range, no band filter -----")
    print(total_value_bet_table(games, settings, use_band=False).to_string(index=False))
    over_roi = bet_every_side_roi_pct(games, "over", settings.stake)
    under_roi = bet_every_side_roi_pct(games, "under", settings.stake)
    print(
        f"\nbaselines  bet-every-over ROI={over_roi:+.2f}%   bet-every-under ROI={under_roi:+.2f}%"
    )
    print(
        "\nNote: at -110 a bet needs 52.4% to break even; a negative ROI means no edge after vig. "
        "ROI is per bet placed: a push is a bet whose stake came back."
    )


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
def total_permutation_importance(
    model: MeanModel,
    features: Features,
    totals: Totals,
    n_repeats: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """How much the squared error rises when each input is shuffled (holdout rows).

    Positive: the model leans on the input. Near zero or negative: it does not, or the input
    hurts. Each column is shuffled ``n_repeats`` times with its own draws.

    Returns:
        ``feature, mse_increase, std`` sorted by ``mse_increase``, largest first.
    """
    rng = np.random.default_rng(seed)
    base = squared_error(totals, model.predict(features))
    rows = []
    for column in features.columns:
        increases = []
        for _ in range(n_repeats):
            shuffled = features.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            increases.append(squared_error(totals, model.predict(shuffled)) - base)
        rows.append(
            {
                "feature": column,
                "mse_increase": float(np.mean(increases)),
                "std": float(np.std(increases)),
            }
        )
    return pd.DataFrame(rows).sort_values("mse_increase", ascending=False).reset_index(drop=True)
