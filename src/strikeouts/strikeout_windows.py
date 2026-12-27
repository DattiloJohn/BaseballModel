"""Building blocks shared by the strikeout feature builders.

The starters and lineups queries, first-pitch order, lag-1 window sums, rates and their shrinkage
toward the previous season, and slot-weighted lineup means.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import pandas as pd

from src.core.sql_helpers import SqlText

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


STARTERS_SQL: Final[SqlText] = """
            SELECT game_pk, TRUE AS is_home, "homeSP_ID" AS pitcher_id
            FROM silver.game_boxscore WHERE "homeSP_ID" IS NOT NULL
            UNION ALL
            SELECT game_pk, FALSE, "awaySP_ID" FROM silver.game_boxscore
            WHERE "awaySP_ID" IS NOT NULL
        """
"""Every box-score starter, one row per (game, side)."""


def lineup_sql() -> SqlText:
    """The hitters each starter faces (the other side's starting lineup)."""
    return f"""
        WITH starters AS ({STARTERS_SQL})
        SELECT s.game_pk, s.pitcher_id, l.batting_order, l.mlbam_id AS batter_id
        FROM starters s
        JOIN silver.lineup_actual l ON l.game_pk = s.game_pk AND l.is_home = NOT s.is_home
        ORDER BY s.game_pk, s.pitcher_id, l.batting_order
    """


def pitcher_hands_sql() -> SqlText:
    """Each pitcher's throwing hand: the one he threw with most (a tie goes to ``L``)."""
    return """
        SELECT pitcher AS pitcher_id, first(p_throws ORDER BY pitches DESC, p_throws)
                   AS pitcher_hand
        FROM (SELECT pitcher, p_throws, count(*) AS pitches FROM silver.pitches
              WHERE p_throws IS NOT NULL GROUP BY pitcher, p_throws)
        GROUP BY pitcher
    """


def in_time_order(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Rows in first-pitch order (then game and ``keys``), ``counted`` filled in (missing: True)."""
    ordered = rows.copy()
    ordered["game_start"] = pd.to_datetime(ordered["game_start"], utc=True)
    ordered["counted"] = ordered["counted"].fillna(True).astype(bool)
    return ordered.sort_values(["game_start", "game_pk", *keys]).reset_index(drop=True)


def wall_clock(times: pd.Series[pd.Timestamp]) -> pd.Series[pd.Timestamp]:
    """First-pitch times as ``silver.games`` stores them: Eastern wall-clock time, no time zone.

    The windows sort on these times as if they were UTC (only the order matters); the stored
    column drops that label so it reads as the same clock time as ``silver.games.game_date``.
    """
    stamped = pd.to_datetime(times)
    naive: pd.Series[pd.Timestamp] = (
        stamped.dt.tz_localize(None) if stamped.dt.tz is not None else stamped
    )
    return naive


def ratio(numerator: pd.Series[float], denominator: pd.Series[float]) -> pd.Series[float]:
    """``numerator / denominator``, NaN where the denominator is 0 or missing."""
    result: pd.Series[float] = numerator / denominator.where(denominator > 0)
    return result


def shrunk(
    numerator: pd.Series[float],
    denominator: pd.Series[float],
    prior: pd.Series[float],
    weight: float,
) -> pd.Series[float]:
    """The rate with ``weight`` observations of ``prior`` mixed in."""
    result: pd.Series[float] = (numerator.fillna(0) + weight * prior) / (
        denominator.fillna(0) + weight
    )
    return result


def league_rates(
    counts: pd.DataFrame,
    seasons: pd.Series[int],
    pairs: dict[str, tuple[str, str]],
    first_season: Mapping[str, float],
) -> pd.DataFrame:
    """Each ``name: (numerator, denominator)`` rate over the previous season present, per row.

    ``counts`` is already zero on rows that do not count. A season with no earlier one (or none
    with that denominator) takes ``first_season[name]``.
    """
    by_season: dict[int, dict[str, float]] = {
        int(str(season)): {str(k): float(v) for k, v in row.items()}
        for season, row in counts.groupby(seasons.to_numpy()).sum().to_dict("index").items()
    }
    ordered = sorted(int(season) for season in seasons.unique())
    previous = dict(zip(ordered[1:], ordered[:-1], strict=True))
    columns: dict[str, pd.Series[float]] = {}
    for name, (numerator, denominator) in pairs.items():
        rates: dict[int, float] = {}
        for season in ordered:
            earlier = previous.get(season)
            total = by_season[earlier][denominator] if earlier is not None else 0.0
            rates[season] = (
                by_season[earlier][numerator] / total
                if earlier is not None and total > 0
                else first_season[name]
            )
        columns[name] = seasons.map(rates).astype(float)
    return pd.DataFrame(columns, index=counts.index)


def slot_weighted(hitters: pd.DataFrame, values: pd.Series[float], rows: int) -> pd.Series[float]:
    """Slot-weighted mean of ``values`` over each start's hitters with a value (NaN if none)."""
    known = values.notna()
    frame = pd.DataFrame(
        {"row": hitters["row"][known], "value": (values * hitters["weight"])[known],
         "weight": hitters["weight"][known]}
    )  # fmt: skip
    summed = frame.groupby("row")[["value", "weight"]].sum()
    return ratio(summed["value"], summed["weight"]).reindex(range(rows))
