"""Printing and plotting for the strikeout notebook (``BaseballModelStrikeouts.ipynb``).

In plain words: prints the scores and draws the charts of the strikeout notebook.

What :mod:`src.totals.total_reporting` does not cover: the common prop lines, the decile check of
the expected strikeouts, the over/under backtest and the group ablation. The leaderboard, the
calibration and market checks, the walk-forward table and the permutation importance are the
totals' functions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.modeling.run_models import Features
from src.strikeouts.strikeout_backtest import (
    bet_every_side_roi_pct,
    in_over_band,
    strikeout_value_bet_table,
)
from src.strikeouts.strikeout_features import STRIKEOUT_COLUMN
from src.strikeouts.strikeout_models import StrikeoutModel, Strikeouts
from src.totals.total_backtest import TotalBacktestSettings

REFERENCE_LINES: Final[tuple[float, ...]] = (3.5, 4.5, 5.5, 6.5)
"""Half-strikeout lines the over/under calibration is shown at (no pushes): 4.5 is the most
common closing line, 3.5-6.5 cover 92% of them."""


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


# ---------------------------------------------------------------------------
# The backtest and the ablation
# ---------------------------------------------------------------------------
def print_strikeout_backtest_report(starts: pd.DataFrame, settings: TotalBacktestSettings) -> None:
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


def print_group_ablation(table: pd.DataFrame) -> None:
    """Print :func:`src.strikeouts.strikeout_models.group_ablation` with how to read it."""
    print("===== WHICH INPUT GROUPS HELP (walk-forward preset, mean squared error) =====")
    print(table.round(4).to_string())
    print(
        "\n  change_* = this row's error minus the full set's (positive = the group helps).\n"
        "  Choices are read off 2017-2021; 2022-2026 only confirms them (README §4)."
    )
