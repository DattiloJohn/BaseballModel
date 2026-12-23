"""Printing and plotting for the strikeout notebook (``BaseballModelStrikeouts.ipynb``).

In plain words: prints the scores and draws the charts of the strikeout notebook.

The strikeout twin of :mod:`src.totals.total_reporting`: the model-search leaderboard (ranked
by holdout squared error), the over/under calibration at common prop lines with the closing
market as a reference, the decile check of the expected strikeouts, the walk-forward table, the
over/under backtest and the group ablation. The generic pieces (leaderboard, calibration at a
line, permutation importance) are the totals' functions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.modeling.run_models import Features
from src.strikeouts.strikeout_backtest import (
    StrikeoutBacktestSettings,
    bet_every_side_roi_pct,
    in_over_band,
    strikeout_value_bet_table,
)
from src.strikeouts.strikeout_features import STRIKEOUT_COLUMN
from src.strikeouts.strikeout_models import StrikeoutModel, Strikeouts, StrikeoutSearchResult
from src.totals import total_reporting
from src.totals.total_models import squared_error, total_metrics

REFERENCE_LINES: Final[tuple[float, ...]] = (3.5, 4.5, 5.5, 6.5)
"""Half-strikeout lines the over/under calibration is shown at (no pushes): 4.5 is the most
common closing line, 3.5-6.5 cover 92% of them."""


def _four(value: float) -> str:
    return f"{value:.4f}"


# ---------------------------------------------------------------------------
# Model search
# ---------------------------------------------------------------------------
def mean_calibration_table(means: ArrayLike, actual: ArrayLike, bins: int = 10) -> pd.DataFrame:
    """Mean predicted and actual strikeouts in each decile of the prediction, with a z-score.

    ``z`` is the gap over its standard error (the actual counts' spread in the bin over the root
    of its size); about 95% of bins of a calibrated model fall within ±2.
    """
    predicted = np.asarray(means, dtype=np.float64)
    observed = np.asarray(actual, dtype=np.float64)
    edges = np.unique(np.quantile(predicted, np.linspace(0, 1, bins + 1)))
    index = np.clip(np.searchsorted(edges, predicted, side="right") - 1, 0, len(edges) - 2)
    frame = pd.DataFrame({"bin": index, "predicted": predicted, "actual": observed})
    table = frame.groupby("bin").agg(
        n=("actual", "size"),
        mean_predicted=("predicted", "mean"),
        mean_actual=("actual", "mean"),
        actual_std=("actual", "std"),
    )
    table["gap"] = table["mean_actual"] - table["mean_predicted"]
    table["z"] = table["gap"] / (table["actual_std"] / np.sqrt(table["n"]))
    return table.drop(columns="actual_std").reset_index(drop=True)


def plot_predicted_against_actual(
    models: Mapping[str, StrikeoutModel],
    x_test: Features,
    y_test: Strikeouts,
    bins: int = 10,
    title: str = "Holdout: predicted vs actual strikeouts",
) -> None:
    """Mean actual strikeouts in each decile of predicted strikeouts, one line per model."""
    _figure, axis = plt.subplots(figsize=(7, 6))
    low, high = np.inf, -np.inf
    for name, model in models.items():
        table = mean_calibration_table(model.predict(x_test), y_test, bins)
        axis.plot(table["mean_predicted"], table["mean_actual"], marker="o", label=name)
        low = min(low, table[["mean_predicted", "mean_actual"]].min().min())
        high = max(high, table[["mean_predicted", "mean_actual"]].max().max())
    axis.plot([low, high], [low, high], linestyle="--", color="grey", label="perfect")
    axis.set_xlabel("predicted strikeouts (decile mean)")
    axis.set_ylabel("actual strikeouts (decile mean)")
    axis.set_title(title)
    axis.legend(fontsize=8)
    plt.show()


def print_strikeout_search_report(
    result: StrikeoutSearchResult,
    x_train: Features,
    x_test: Features,
    y_train: Strikeouts,
    y_test: Strikeouts,
    plot: bool = True,
) -> pd.DataFrame:
    """Print the winner, the leaderboard and the training-mean baseline; plot the decile curves.

    Returns:
        The leaderboard table (:func:`src.totals.total_reporting.total_leaderboard`).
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
    table = total_reporting.total_leaderboard(result, x_train, x_test, y_train, y_test)
    print("\n===== MODEL EVALUATION — RANKED BY TEST MSE (lower = better) =====")
    print(table.to_string(index=False, float_format=_four))
    baseline = total_metrics(y_test, np.full(len(y_test), result.training_mean), shrinkage.size)
    print(
        f"\nBaseline (every start at the training mean {result.training_mean:.3f}): "
        f"MSE {baseline.mse:.4f}  RMSE {baseline.rmse:.4f}  MAE {baseline.mae:.4f}  "
        f"bias {baseline.bias:+.3f}"
    )
    print(
        f"train n={len(y_train):,} | test n={len(y_test):,} starts   train_gain / test_gain = "
        "squared-error reduction against the training mean; gain_drop = train_gain - test_gain "
        "(large = overfitting)"
    )
    if plot:
        top = table["model"].head(4).tolist()
        plot_predicted_against_actual(
            {name: result.deployed_models[name] for name in top}, x_test, y_test
        )
    return table


# ---------------------------------------------------------------------------
# Over/under calibration and the market
# ---------------------------------------------------------------------------
def over_calibration(
    models: Mapping[str, StrikeoutModel],
    features: Features,
    strikeouts: Strikeouts,
    lines: Sequence[float] = REFERENCE_LINES,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Brier decomposition and reliability bins of every model's over chance at each line."""
    return total_reporting.over_calibration(models, features, strikeouts, lines, n_bins)


def market_comparison(
    model: StrikeoutModel,
    features: Features,
    strikeouts: Strikeouts,
    market: pd.DataFrame,
) -> pd.DataFrame:
    """Model against the closing strikeout line on the starts that have one, pushes set aside.

    Args:
        model: The deployed winner.
        features: Rows aligned with ``strikeouts`` and ``market``.
        strikeouts: Actual strikeouts.
        market: ``k_close_line`` and ``k_close_over_prob_novig`` per row (NaN without).

    Returns:
        One row each for the model and the market: starts, squared error of the expected count
        (the line itself for the market), and the Brier score of the over chance at the line.
    """
    has_line = market["k_close_line"].notna().to_numpy()
    if not has_line.any():
        return pd.DataFrame()
    line = market["k_close_line"].to_numpy()[has_line]
    actual = np.asarray(strikeouts, dtype=np.float64)[has_line]
    decided = actual != line
    chances = model.line_probabilities(features[has_line], line).over_without_push()
    model_mean = model.predict(features[has_line])
    over = (actual > line).astype(float)
    market_over = market["k_close_over_prob_novig"].to_numpy()[has_line]
    rows = []
    for source, mean, chance in (
        ("model", model_mean, chances),
        ("market close", line, market_over),
    ):
        rows.append(
            {
                "source": source,
                "starts": int(has_line.sum()),
                "mse": squared_error(actual, mean),
                "decided_starts": int(decided.sum()),
                "over_brier": float(np.mean((chance[decided] - over[decided]) ** 2)),
                "mean_minus_actual": float(np.mean(mean - actual)),
            }
        )
    return pd.DataFrame(rows)


def print_strikeout_calibration_report(
    summary: pd.DataFrame,
    curve: pd.DataFrame,
    best_model_name: str,
    market: pd.DataFrame,
) -> None:
    """Print the over/under calibration at each line, the winner's curve and the market check."""
    print("===== OVER/UNDER CALIBRATION (Brier = reliability - resolution + uncertainty) =====")
    for line, rows in summary.groupby("line"):
        print(f"\n--- over {line} strikeouts ---")
        print(rows.drop(columns="line").sort_values("brier").round(5).to_string(index=False))
    print("\n  reliability : distance from the diagonal (lower better)")
    print("  resolution  : how far bins move off the base rate — discrimination (higher better)")
    best_curve = curve[curve["model"] == best_model_name]
    for line, rows in best_curve.groupby("line"):
        print(f"\n===== {best_model_name}: reliability at over {line} =====")
        columns = ["bin_lo", "bin_hi", "n", "mean_pred", "frac_pos", "gap", "gap_sigma"]
        print(rows[columns].round(4).to_string(index=False))
    if market.empty:
        print("\nno test start has a closing strikeout line (the prop pull starts in 2024)")
        return
    print("\n===== AGAINST THE CLOSING STRIKEOUT LINE (test starts with a line) =====")
    print(market.round(5).to_string(index=False))
    print(
        "  mse: of the expected strikeouts (the market's is the line itself, a median-type number)\n"
        "  over_brier: of the chance of going over the closing line (0.25 is a coin flip)"
    )


# ---------------------------------------------------------------------------
# Walk-forward, the backtest and the ablation
# ---------------------------------------------------------------------------
def print_strikeout_walk_forward(table: pd.DataFrame, incomplete: Sequence[int] = ()) -> None:
    """Print walk-forward scores with their means and the training-mean baseline.

    ``incomplete`` names seasons scored without some inputs (a season Retrosheet has not
    published has no temperature or umpire yet); they are flagged so they are not read as like-for-like.
    """
    print("===== WALK-FORWARD VALIDATION (train on all prior seasons) =====")
    print(table.round(4).rename(columns={"n_test": "n_test_starts"}).to_string())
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


def print_strikeout_backtest_report(
    starts: pd.DataFrame, settings: StrikeoutBacktestSettings
) -> None:
    """Print band coverage, the over-chance Brier (model vs market), value bets and baselines."""
    band = in_over_band(starts, settings)
    decided = starts["result"] != "push"
    over = (starts["result"] == "over").astype(float)
    in_band = band & decided
    model_brier = float(((starts["p_over_decided"] - over)[in_band] ** 2).mean())
    market_brier = float(((starts["k_close_over_prob_novig"] - over)[in_band] ** 2).mean())
    band_label = f"[{settings.band_low},{settings.band_high}]"
    print(f"{settings.test_season} starts with a prediction and a closing line: {len(starts)}")
    print(f"pushes: {int((~decided).sum())}  |  in band p_over in {band_label}: {int(band.sum())}")
    print(
        f"  band over Brier (pushes set aside): model {model_brier:.4f} | market {market_brier:.4f}"
    )
    print(
        f"  mean expected strikeouts {starts['mean'].mean():.3f} | mean line "
        f"{starts['k_close_line'].mean():.3f} | mean actual {starts[STRIKEOUT_COLUMN].mean():.3f}\n"
    )
    print(f"===== {settings.test_season} OVER/UNDER RETURN — band p_over in {band_label} =====")
    print(strikeout_value_bet_table(starts, settings).to_string(index=False))
    print("\n----- (for contrast) full range, no band filter -----")
    print(strikeout_value_bet_table(starts, settings, use_band=False).to_string(index=False))
    over_roi = bet_every_side_roi_pct(starts, "over", settings.stake)
    under_roi = bet_every_side_roi_pct(starts, "under", settings.stake)
    print(
        f"\nbaselines  bet-every-over ROI={over_roi:+.2f}%   bet-every-under ROI={under_roi:+.2f}%"
    )
    print(
        "\nNote: at -110 a bet needs 52.4% to break even; a negative ROI means no edge after vig."
    )


def strikeout_permutation_importance(
    model: StrikeoutModel,
    features: Features,
    strikeouts: Strikeouts,
    n_repeats: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """:func:`src.totals.total_reporting.total_permutation_importance` on strikeouts."""
    return total_reporting.total_permutation_importance(
        model, features, strikeouts, n_repeats, seed
    )


def print_group_ablation(table: pd.DataFrame) -> None:
    """Print :func:`src.strikeouts.strikeout_models.group_ablation` with how to read it."""
    print("===== WHICH INPUT GROUPS HELP (walk-forward preset, mean squared error) =====")
    print(table.round(4).to_string())
    print(
        "\n  change_* = this row's error minus the full set's (positive = the group helps).\n"
        "  Choices are read off 2017-2021; 2022-2026 only confirms them (README §4)."
    )
