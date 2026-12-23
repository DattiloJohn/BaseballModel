"""Hitters' and pitchers' shrunk event rates and projected wOBA, as of each game.

In plain words: estimates how often each player does something, trusting small samples less.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.bundles import base

HITTER_PRIOR_PA: Final[int] = 220
PITCHER_PRIOR_PA: Final[int] = 300


def event_rates(
    history: pd.DataFrame, queries: pd.DataFrame, k: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per query: rates of :data:`base.EVENTS` per PA, and the previous season's league rates."""
    events = list(base.EVENTS)
    sums = base.prior_sums(history, queries, ["player_id"], [*events, "pa"], base.HISTORY_DAYS)
    league = np.column_stack(
        [base.league_rate(history, event, "pa", queries["season"]) for event in events]
    )
    rates = (sums[:, :-1] + k * league) / (sums[:, -1:] + k)
    return rates, league


def projected_woba(
    history: pd.DataFrame, queries: pd.DataFrame
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each query's 1095-day wOBA shrunk to the previous season's league, and that league wOBA."""
    sums = base.prior_sums(
        history, queries, ["player_id"], ["woba_num", "woba_den"], base.HISTORY_DAYS
    )
    league = base.league_rate(history, "woba_num", "woba_den", queries["season"])
    value = base.shrunk(sums[:, 0], sums[:, 1], league, HITTER_PRIOR_PA)
    return value, league


def by_order(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Lineup-ordered rows (nine per side) as (sides, 9, ...)."""
    return values.reshape((-1, 9, *values.shape[1:]))


def side_order(lineups: pd.DataFrame, sides: pd.DataFrame) -> NDArray[np.int64]:
    """Position in ``lineups``' nine-blocks of each row of ``sides``."""
    blocks = lineups.iloc[::9][["game_pk", "is_home"]]
    index = pd.MultiIndex.from_frame(blocks)
    positions: NDArray[np.int64] = index.get_indexer(  # type: ignore[no-untyped-call]
        pd.MultiIndex.from_frame(sides[["game_pk", "is_home"]])
    ).astype(np.int64)
    return positions
