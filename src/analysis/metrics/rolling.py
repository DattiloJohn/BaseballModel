"""Chronological rolling statistics over events, without look-ahead.

In plain words: follows a statistic over time, using only what had already happened at each point.

Rolling here counts **events** (plate appearances, pitches, batted balls ...), not days: a
hitter's "last 100 plate appearances" is his 100 most recent rows whose event flag is 1. Rows must
be in play order (first-pitch time, game, pitch number); ``analytics_data`` returns them that way.

``lag_one=True`` ends each window at the *previous* event, the only setting safe for anything
that predicts that event. ``lag_one=False`` includes the event itself and is for descriptive charts.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from src.analysis.analytics_schemas import Column, require_columns


def rolling_rate(
    events: pd.DataFrame,
    numerator: str,
    event_flag: str,
    window: int,
    by: Sequence[str] = (),
    min_events: int | None = None,
    lag_one: bool = False,
) -> Column:
    """Rolling mean of ``numerator`` over the last ``window`` events of each group.

    Only rows whose ``event_flag`` is 1 are events; the result is indexed by those rows (rows that
    are not events get no value, so a pitch-level frame can be rolled over its plate appearances).

    Args:
        events: Rows in chronological order.
        numerator: Column averaged over the window (for example ``"xwoba_value"``).
        event_flag: 0/1 column marking the rows that count (for example ``"woba_pa"``).
        window: Events per window.
        by: Group columns (the player), so one player's window never reaches another's rows.
        min_events: Events needed before a value appears; default ``window`` (full windows only).
        lag_one: End each window at the previous event of the group.

    Raises:
        ValueError: ``window`` is below 1 or ``min_events`` outside ``1..window``.
    """
    require_columns(events, [numerator, event_flag, *by], "rolling_rate")
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    needed = window if min_events is None else min_events
    if not 1 <= needed <= window:
        raise ValueError(f"min_events must be within 1..{window}, got {needed}")
    counting = events[events[event_flag] > 0]
    values = counting[numerator].astype("float64")
    if not by:
        series = values.shift(1) if lag_one else values
        return series.rolling(window, min_periods=needed).mean()
    keys = [counting[column] for column in by]
    grouped = values.groupby(keys, dropna=False)
    series = grouped.shift(1) if lag_one else values
    rolled = series.groupby(keys, dropna=False).rolling(window, min_periods=needed).mean()
    return rolled.reset_index(level=list(range(len(by))), drop=True).reindex(counting.index)
