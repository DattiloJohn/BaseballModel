"""Building blocks shared by the strikeout feature builders: lag-1 window sums, slot weights."""

from __future__ import annotations

from typing import Final

import pandas as pd

SLOT_WEIGHTS: Final[tuple[float, ...]] = (2.93, 2.84, 2.75, 2.65, 2.55, 2.43, 2.30, 2.16, 1.87)
"""Plate appearances per game against the starting pitcher by batting slot (1-9), measured on
2016-2021 only (``silver.pitches`` joined to ``silver.lineup_actual``): the leadoff hitter faces
a starter about 2.9 times, the ninth 1.9 times, so his strikeout rate matters less."""


def lagged_window_sums(
    values: pd.DataFrame, keys: pd.Series[int] | list[pd.Series[int]], window: int | None
) -> pd.DataFrame:
    """Sums over each key's previous ``window`` rows (all previous rows when ``None``).

    Rows must be in time order. The row itself is never included: the first row of a key gets
    0 for an all-history sum and NaN for a window.
    """
    grouper = keys if isinstance(keys, list) else [keys]
    if window is None:
        # shift before summing, so the row's own value never enters, not even in the last bit
        # (a running total minus the row would carry its rounding)
        before = values.groupby(grouper, sort=False).shift(1, fill_value=0.0)
        cumulative: pd.DataFrame = before.groupby(grouper, sort=False).cumsum()
        return cumulative
    shifted = values.groupby(grouper, sort=False).shift(1)
    rolled = shifted.groupby(grouper, sort=False).rolling(window, min_periods=1).sum()
    result: pd.DataFrame = rolled.reset_index(level=list(range(len(grouper))), drop=True)
    return result.reindex(values.index)
