"""Printing and plotting for the strikeout notebook (``BaseballModelStrikeouts.ipynb``).

In plain words: prints the scores and draws the charts of the strikeout notebook.

What :mod:`src.totals.total_reporting` does not cover: the common prop lines, the decile check of
the expected strikeouts, the over/under backtest and the group ablation. The leaderboard, the
calibration and market checks, the walk-forward table and the permutation importance are the
totals' functions.
"""

from __future__ import annotations

from functools import partial
from typing import Final

import pandas as pd
from numpy.typing import ArrayLike

from src.modeling.calibration_metrics import mean_bins
from src.strikeouts.strikeout_features import STRIKEOUT_COLUMN
from src.totals import total_reporting
from src.totals.total_backtest import TotalBacktestSettings

REFERENCE_LINES: Final[tuple[float, ...]] = (3.5, 4.5, 5.5, 6.5)
"""Half-strikeout lines the over/under calibration is shown at (no pushes): 4.5 is the most
common closing line, 3.5-6.5 cover 92% of them."""
TOTALS_NAMES: Final[dict[str, str]] = {
    STRIKEOUT_COLUMN: "total_runs",
    "k_close_line": "total_close_total",
    "k_close_over_dec": "total_close_over_dec",
    "k_close_under_dec": "total_close_under_dec",
    "k_close_over_prob_novig": "total_close_over_prob_novig",
}
"""The strikeout backtest's columns under the names the totals report reads."""


# ---------------------------------------------------------------------------
# Model search
# ---------------------------------------------------------------------------
def mean_calibration_table(means: ArrayLike, actual: ArrayLike, bins: int = 10) -> pd.DataFrame:
    """Mean predicted and actual strikeouts in each decile of the prediction, with a z-score.

    ``z`` is the gap over its standard error (the actual counts' spread in the bin over the root
    of its size); about 95% of bins of a calibrated model fall within ±2.
    """
    table = mean_bins(means, actual, bins).rename(
        columns={"predicted": "mean_predicted", "actual": "mean_actual"}
    )
    table["gap"] = table["mean_actual"] - table["mean_predicted"]
    return table[["n", "mean_predicted", "mean_actual", "gap", "z"]].reset_index(drop=True)


plot_predicted_against_actual = partial(
    total_reporting.plot_predicted_against_actual,
    unit="strikeouts",
    title="Holdout: predicted vs actual strikeouts",
)
"""The totals' decile chart in strikeouts (the ``plot_curves`` of the search report)."""


# ---------------------------------------------------------------------------
# The backtest and the ablation
# ---------------------------------------------------------------------------
def print_strikeout_backtest_report(starts: pd.DataFrame, settings: TotalBacktestSettings) -> None:
    """The totals' over/under report (:func:`print_total_backtest_report`) on a season's starts."""
    renamed = starts[["mean", "p_over_decided", "result", *TOTALS_NAMES]].rename(
        columns=TOTALS_NAMES
    )
    total_reporting.print_total_backtest_report(
        renamed, settings, rows="starts", unit="strikeouts", line="line"
    )


def print_group_ablation(table: pd.DataFrame) -> None:
    """Print :func:`src.strikeouts.strikeout_models.group_ablation` with how to read it."""
    print("===== WHICH INPUT GROUPS HELP (walk-forward preset, mean squared error) =====")
    print(table.round(4).to_string())
    print(
        "\n  change_* = this row's error minus the full set's (positive = the group helps).\n"
        "  Choices are read off 2017-2021; 2022-2026 only confirms them (README §4)."
    )
