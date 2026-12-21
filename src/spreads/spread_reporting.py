"""Printing and plotting for the spread notebook (``BaseballModelSpread.ipynb``).

The spread twin of :mod:`src.totals.total_reporting`: the model-search leaderboard (ranked by
holdout squared error of the margin), the run-line calibration at home -1.5, home -0.5 (the home
win) and home +1.5 with the closing market as a reference, the walk-forward table, permutation
importance and the run-line backtest.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict

from src.modeling.calibration_metrics import calibration_summary, calibration_table
from src.modeling.run_models import Features
from src.spreads.spread_backtest import (
    SpreadBacktestSettings,
    bet_every_side_roi_pct,
    in_home_band,
    spread_value_bet_table,
)
from src.spreads.spread_features import MARGIN_COLUMN
from src.spreads.spread_models import (
    Margins,
    SpreadModel,
    SpreadSearchResult,
    spread_metrics,
    squared_error,
)

REFERENCE_LINES: Final[tuple[float, ...]] = (-1.5, -0.5, 1.5)
"""Home run lines the cover calibration is shown at: home -1.5 (wins by 2 or more), -0.5 (wins)
and +1.5 (loses by at most 1). Half-run lines, so no pushes."""
LEADERBOARD_COLUMNS: Final[tuple[str, ...]] = (
    "model", "test_mse", "test_rmse", "test_mae", "test_bias", "test_log_score",
    "test_win_brier", "train_gain", "test_gain", "gain_drop", "selection_mse", "recalibration",
    "shrink_weight", "slope",
)  # fmt: skip


def _four(value: float) -> str:
    return f"{value:.4f}"


def line_label(home_line: float) -> str:
    """``home -1.5``, ``home -0.5 (win)`` or ``home +1.5``."""
    return f"home {home_line:+.1f}" + (" (win)" if home_line == -0.5 else "")


# ---------------------------------------------------------------------------
# Model search
# ---------------------------------------------------------------------------
def spread_leaderboard(
    result: SpreadSearchResult,
    x_train: Features,
    x_test: Features,
    y_train: Margins,
    y_test: Margins,
) -> pd.DataFrame:
    """Every deployed model ranked by holdout squared error, with its gain over the training mean.

    ``train_gain`` and ``test_gain`` are the squared-error reductions against predicting every
    game at the training mean margin; ``gain_drop`` is how much of the training gain is lost on
    the holdout (large = overfitting). ``slope`` is the distribution's: how far one run of
    expected margin moves the chances.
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
                "test_win_brier": test.win_brier,
                "train_gain": train_baseline - train_mse,
                "test_gain": test_baseline - test.mse,
                "gain_drop": (train_baseline - train_mse) - (test_baseline - test.mse),
                "selection_mse": shrinkage.selection_mse,
                "recalibration": shrinkage.recalibration,
                "shrink_weight": shrinkage.weight,
                "slope": shrinkage.distribution.slope,
            }
        )
    table = pd.DataFrame(rows).sort_values("test_mse").reset_index(drop=True)
    return table[list(LEADERBOARD_COLUMNS)]


class MarginCalibration(BaseModel):
    """How well expected margins match actual margins, with the noise a perfect model would show."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games: int
    bias: float
    """Mean of predicted minus actual (calibration in the large; 0 is perfect)."""
    slope: float
    """Slope of actual on predicted (1 is perfect; below 1, the predictions are too spread out)."""
    decile_chi2: float
    """Sum over the bins of the squared gap in standard errors. A perfectly calibrated model
    scores about the number of bins (95% of the time below about 18 for ten bins)."""
    max_abs_z: float
    """The largest single bin's gap, in standard errors."""


def margin_bins(predicted: ArrayLike, actual: ArrayLike, bins: int = 10) -> pd.DataFrame:
    """Predicted and actual mean margin per quantile bin of the prediction, with the standard error.

    Returns:
        ``predicted, actual, se, n, z`` per bin; ``se`` is the actual mean's standard error and
        ``z`` the gap ``(actual - predicted) / se``.
    """
    pred = np.asarray(predicted, dtype=np.float64)
    real = np.asarray(actual, dtype=np.float64)
    edges = np.unique(np.quantile(pred, np.linspace(0, 1, bins + 1)))
    index = np.clip(np.searchsorted(edges, pred, side="left") - 1, 0, len(edges) - 2)
    table = (
        pd.DataFrame({"bin": index, "predicted": pred, "actual": real})
        .groupby("bin")
        .agg(
            predicted=("predicted", "mean"),
            actual=("actual", "mean"),
            sd=("actual", "std"),
            n=("actual", "size"),
        )
    )
    table["se"] = table["sd"] / np.sqrt(table["n"])
    table["z"] = (table["actual"] - table["predicted"]) / table["se"]
    return table.drop(columns="sd")


def margin_calibration(
    predicted: ArrayLike, actual: ArrayLike, bins: int = 10
) -> MarginCalibration:
    """Bias, slope and the bins' chi-square of expected margins against actual margins."""
    pred = np.asarray(predicted, dtype=np.float64)
    real = np.asarray(actual, dtype=np.float64)
    table = margin_bins(pred, real, bins)
    slope = float(np.polyfit(pred, real, 1)[0])
    return MarginCalibration(
        games=len(pred),
        bias=float(np.mean(pred - real)),
        slope=slope,
        decile_chi2=float((table["z"] ** 2).sum()),
        max_abs_z=float(table["z"].abs().max()),
    )


def plot_margin_calibration(
    predictions: Mapping[str, NDArray[np.float64]],
    actual: ArrayLike,
    title: str,
    bins: int = 10,
) -> None:
    """Mean actual against mean predicted margin per decile, one line per model, with a noise band.

    The grey band is where a perfectly calibrated model's bins land 95% of the time (the
    diagonal plus or minus 1.96 standard errors of a bin's mean): a point inside it is not
    evidence of miscalibration. Each label carries the model's bias and slope.
    """
    real = np.asarray(actual, dtype=np.float64)
    _figure, axis = plt.subplots(figsize=(7, 6))
    low, high, half_band = np.inf, -np.inf, 0.0
    for name, predicted in predictions.items():
        table = margin_bins(predicted, real, bins)
        summary = margin_calibration(predicted, real, bins)
        axis.plot(
            table["predicted"],
            table["actual"],
            marker="o",
            label=f"{name} (bias {summary.bias:+.2f}, slope {summary.slope:.2f})",
        )
        low = min(low, table[["predicted", "actual"]].min().min())
        high = max(high, table[["predicted", "actual"]].max().max())
        half_band = max(half_band, 1.96 * float(table["se"].mean()))
    line = np.array([low, high])
    axis.fill_between(
        line, line - half_band, line + half_band, color="grey", alpha=0.2,
        label=f"95% noise band (±{half_band:.2f})",
    )  # fmt: skip
    axis.plot(line, line, linestyle="--", color="grey", label="perfect")
    axis.set_xlabel("predicted home margin (decile mean)")
    axis.set_ylabel("actual home margin (decile mean)")
    axis.set_title(title)
    axis.legend(fontsize=8)
    plt.show()


def plot_predicted_against_actual(
    models: Mapping[str, SpreadModel], x_test: Features, y_test: Margins, bins: int = 10
) -> None:
    """:func:`plot_margin_calibration` of each model's holdout predictions."""
    plot_margin_calibration(
        {name: model.predict(x_test) for name, model in models.items()},
        y_test,
        "Holdout: predicted vs actual run margin",
        bins,
    )


def plot_walk_forward_calibration(games: pd.DataFrame, bins: int = 10) -> MarginCalibration:
    """:func:`plot_margin_calibration` of walk-forward games, every game out of sample.

    Returns:
        Their :class:`MarginCalibration`.
    """
    predicted = games["mean"].to_numpy(dtype=np.float64)
    plot_margin_calibration(
        {"walk-forward preset": predicted},
        games["label"],
        f"Walk-forward: predicted vs actual run margin ({len(games):,} games)",
        bins,
    )
    return margin_calibration(predicted, games["label"], bins)


def print_spread_search_report(
    result: SpreadSearchResult,
    x_train: Features,
    x_test: Features,
    y_train: Margins,
    y_test: Margins,
    plot: bool = True,
) -> pd.DataFrame:
    """Print the winner, the leaderboard and the training-mean baseline; plot the decile curves.

    Returns:
        The leaderboard table.
    """
    best = result.best_model_name
    shrinkage = result.shrinkage[best]
    test = result.test_metrics[best]
    print("\n===== BEST MODEL OVERALL (by selection-slice squared error) =====")
    print(
        f"Model: {best}  (recalibration={shrinkage.recalibration}, "
        f"shrink weight={shrinkage.weight:.3f}, training mean={result.training_mean:+.3f}, "
        f"distribution slope={shrinkage.distribution.slope:.3f})"
    )
    print(
        f"Test MSE: {test.mse:.4f}  RMSE: {test.rmse:.4f}  MAE: {test.mae:.4f}  "
        f"bias: {test.bias:+.3f}  home-win Brier: {test.win_brier:.5f}  "
        f"(selection MSE: {shrinkage.selection_mse:.4f})"
    )
    print(
        "  NOTE: chosen on the selection slice, so the test scores are honest holdout scores; "
        "walk-forward gives the season-by-season estimate."
    )
    if best in result.search_scores:
        print("Params:", result.search_scores[best].best_params)
    print(f"\n===== TOTAL TRAINING TIME =====\n{result.training_seconds:.2f} seconds")
    table = spread_leaderboard(result, x_train, x_test, y_train, y_test)
    print("\n===== MODEL EVALUATION — RANKED BY TEST MSE (lower = better) =====")
    print(table.to_string(index=False, float_format=_four))
    baseline_mean = np.full(len(y_test), result.training_mean)
    baseline = spread_metrics(
        y_test,
        baseline_mean,
        shrinkage.distribution.log_pmf(y_test, baseline_mean),
        np.full(len(y_test), float((np.asarray(y_train) > 0).mean())),
    )
    print(
        f"\nBaseline (every game at the training mean {result.training_mean:+.3f}, home-win "
        f"chance at the training home-win rate): MSE {baseline.mse:.4f}  RMSE {baseline.rmse:.4f}"
        f"  MAE {baseline.mae:.4f}  bias {baseline.bias:+.3f}  home-win Brier "
        f"{baseline.win_brier:.5f}"
    )
    print(
        f"train n={len(y_train):,} | test n={len(y_test):,}   train_gain / test_gain = squared-error "
        "reduction against the training mean; gain_drop = train_gain - test_gain (large = overfitting)"
    )
    if plot:
        top = table["model"].head(4).tolist()
        plot_predicted_against_actual(
            {name: result.deployed_models[name] for name in top}, x_test, y_test
        )
    return table


# ---------------------------------------------------------------------------
# Run-line calibration
# ---------------------------------------------------------------------------
def cover_probabilities(
    models: Mapping[str, SpreadModel], features: Features, home_line: float
) -> dict[str, NDArray[np.float64]]:
    """Each model's chance that the home team covers ``home_line`` (a half-run line: no push)."""
    lines = np.full(len(features), home_line)
    return {name: model.line_probabilities(features, lines).home for name, model in models.items()}


def cover_calibration(
    models: Mapping[str, SpreadModel],
    features: Features,
    margins: Margins,
    home_lines: Sequence[float] = REFERENCE_LINES,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Brier decomposition and reliability bins of every model's home-cover chance at each line.

    Returns:
        ``(summary, curve)``: :func:`src.modeling.calibration_metrics.calibration_summary` and
        :func:`~src.modeling.calibration_metrics.calibration_table` rows with a ``line`` column.
    """
    summaries, curves = [], []
    actual = np.asarray(margins, dtype=np.float64)
    for home_line in home_lines:
        outcomes = (actual + home_line > 0).astype(int)
        chances = cover_probabilities(models, features, home_line)
        label = line_label(home_line)
        summaries.append(calibration_summary(outcomes, chances, n_bins=n_bins).assign(line=label))
        curves.append(calibration_table(outcomes, chances, n_bins=n_bins).assign(line=label))
    return pd.concat(summaries, ignore_index=True), pd.concat(curves, ignore_index=True)


def market_comparison(
    model: SpreadModel,
    features: Features,
    margins: Margins,
    market: pd.DataFrame,
) -> pd.DataFrame:
    """Model against the closing run line on the games that have one, pushes set aside.

    Args:
        model: The deployed winner.
        features: Rows aligned with ``margins`` and ``market``.
        margins: Actual margins.
        market: ``spread_close_home_spread`` and ``spread_close_home_cover_prob_novig`` per row
            (NaN without).

    Returns:
        One row each for the model and the market: games, the Brier score of the home-cover
        chance at the closing line, and the share of home covers each expects.
    """
    has_line = market["spread_close_home_spread"].notna().to_numpy()
    if not has_line.any():
        return pd.DataFrame()
    line = market["spread_close_home_spread"].to_numpy()[has_line]
    actual = np.asarray(margins, dtype=np.float64)[has_line]
    decided = actual + line != 0
    covered = (actual + line > 0).astype(float)
    chances = model.line_probabilities(features[has_line], line).home_without_push()
    market_chances = market["spread_close_home_cover_prob_novig"].to_numpy()[has_line]
    rows = []
    for source, chance in (("model", chances), ("market close", market_chances)):
        rows.append(
            {
                "source": source,
                "games": int(has_line.sum()),
                "decided_games": int(decided.sum()),
                "cover_brier": float(np.mean((chance[decided] - covered[decided]) ** 2)),
                "mean_cover_chance": float(np.mean(chance[decided])),
                "actual_cover_rate": float(np.mean(covered[decided])),
            }
        )
    return pd.DataFrame(rows)


def print_spread_calibration_report(
    summary: pd.DataFrame,
    curve: pd.DataFrame,
    best_model_name: str,
    market: pd.DataFrame,
) -> None:
    """Print the cover calibration at each line, the winner's curve and the market check."""
    print("===== RUN-LINE CALIBRATION (Brier = reliability - resolution + uncertainty) =====")
    for line, rows in summary.groupby("line", sort=False):
        print(f"\n--- {line} ---")
        print(rows.drop(columns="line").sort_values("brier").round(5).to_string(index=False))
    print("\n  reliability : distance from the diagonal (lower better)")
    print("  resolution  : how far bins move off the base rate — discrimination (higher better)")
    best_curve = curve[curve["model"] == best_model_name]
    for line, rows in best_curve.groupby("line", sort=False):
        print(f"\n===== {best_model_name}: reliability at {line} =====")
        columns = ["bin_lo", "bin_hi", "n", "mean_pred", "frac_pos", "gap", "gap_sigma"]
        print(rows[columns].round(4).to_string(index=False))
    if market.empty:
        print("\nno test game has a closing run line (platinum.game_spread_total starts in 2024)")
        return
    print("\n===== AGAINST THE CLOSING RUN LINE (test games with a line; pushes set aside) =====")
    print(market.round(5).to_string(index=False))
    print("  cover_brier: of the chance the home team covers the closing line (0.25 = coin flip)")


# ---------------------------------------------------------------------------
# Walk-forward and the backtest
# ---------------------------------------------------------------------------
def print_spread_walk_forward(table: pd.DataFrame, incomplete: Sequence[int] = ()) -> None:
    """Print walk-forward scores with their means and the training-season baselines.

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
    print(
        f"Home-win Brier from the margin distribution: {table['win_brier'].mean():.5f} "
        f"(home-win rate baseline {table['baseline_win_brier'].mean():.5f})"
    )
    flagged = [season for season in incomplete if season in table.index]
    if flagged:
        print(
            f"WARNING: {', '.join(map(str, flagged))} scored without temperature or umpire data "
            "(filled with training medians): not like-for-like with the other seasons"
        )


def print_spread_backtest_report(games: pd.DataFrame, settings: SpreadBacktestSettings) -> None:
    """Print band coverage, the cover Brier (model vs market), value bets and baselines."""
    band = in_home_band(games, settings)
    decided = games["result"] != "push"
    covered = (games["result"] == "home").astype(float)
    in_band = band & decided
    model_brier = float(((games["p_home_decided"] - covered)[in_band] ** 2).mean())
    market_brier = float(
        ((games["spread_close_home_cover_prob_novig"] - covered)[in_band] ** 2).mean()
    )
    band_label = f"[{settings.band_low},{settings.band_high}]"
    lines = games["spread_close_home_spread"].value_counts().sort_index()
    print(f"{settings.test_season} games with a prediction and a closing run line: {len(games)}")
    print("home lines: " + ", ".join(f"{line:+.1f} x{count}" for line, count in lines.items()))
    print(f"pushes: {int((~decided).sum())}  |  in band p_home in {band_label}: {int(band.sum())}")
    print(
        f"  band cover Brier (pushes set aside): model {model_brier:.4f} | market {market_brier:.4f}"
    )
    print(
        f"  mean expected margin {games['mean'].mean():+.3f} | mean actual "
        f"{games[MARGIN_COLUMN].mean():+.3f} | home covered {covered[decided].mean():.3f}\n"
    )
    print(f"===== {settings.test_season} RUN-LINE RETURN — band p_home in {band_label} =====")
    print(spread_value_bet_table(games, settings).to_string(index=False))
    print("\n----- (for contrast) full range, no band filter -----")
    print(spread_value_bet_table(games, settings, use_band=False).to_string(index=False))
    rois = {
        side: bet_every_side_roi_pct(games, side, settings.stake)
        for side in ("home", "away", "favorite", "underdog")
    }
    print(
        "\nbaselines  "
        + "   ".join(f"bet-every-{side} ROI={roi:+.2f}%" for side, roi in rois.items())
    )
    print(
        "\nNote: a negative ROI means no edge after vig. Run lines are priced away from -110 "
        "(the -1.5 favourite usually pays better than even money), so the break-even rate "
        "differs by game."
    )


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
def spread_permutation_importance(
    model: SpreadModel,
    features: Features,
    margins: Margins,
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
    base = squared_error(margins, model.predict(features))
    rows = []
    for column in features.columns:
        increases = []
        for _ in range(n_repeats):
            shuffled = features.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            increases.append(squared_error(margins, model.predict(shuffled)) - base)
        rows.append(
            {
                "feature": column,
                "mse_increase": float(np.mean(increases)),
                "std": float(np.std(increases)),
            }
        )
    return pd.DataFrame(rows).sort_values("mse_increase", ascending=False).reset_index(drop=True)
