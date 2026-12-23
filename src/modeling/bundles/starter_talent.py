"""B2: a SIERA-type estimate and a Kalman talent state for the starting pitcher.

In plain words: tested ideas for judging how good the starting pitcher is. None made the predictions
better.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.bundles import base, filters, plays

SIERA_MIN_PA: Final[int] = 100
SIERA_WINDOW_DAYS: Final[int] = 730
SIERA_PRIOR_PA: Final[int] = 150


def siera_terms(rates: NDArray[np.float64]) -> NDArray[np.float64]:
    """Design matrix from columns (K, BB, ground share)."""
    k, bb, ground = rates[:, 0], rates[:, 1], rates[:, 2]
    return np.column_stack(
        [np.ones(len(k)), k, bb, ground, k**2, bb**2, ground**2, k * ground, bb * ground]
    )


def pitcher_seasons(lines: pd.DataFrame) -> pd.DataFrame:
    """Counted totals per pitcher and season."""
    held = lines[lines["counted"]]
    return held.groupby(["player_id", "season"])[["pa", "runs", "k", "bb", "ground", "air"]].sum()


def siera_weights(seasons: pd.DataFrame) -> NDArray[np.float64]:
    """Next season's runs per batter on this season's rates, pairs within 2001-2015."""
    first, last = filters.FIT_SEASONS
    now = seasons[seasons["pa"] >= SIERA_MIN_PA].reset_index()
    later = now.assign(season=now["season"] - 1)
    pairs = now.merge(later, on=["player_id", "season"], suffixes=("", "_next"))
    pairs = pairs[pairs["season"].between(first, last - 1) & (pairs["ground"] + pairs["air"] > 0)]
    rates = np.column_stack(
        [
            pairs["k"] / pairs["pa"],
            pairs["bb"] / pairs["pa"],
            pairs["ground"] / (pairs["ground"] + pairs["air"]),
        ]
    )
    root = np.sqrt(pairs["pa_next"].to_numpy(dtype=float))
    target = (pairs["runs_next"] / pairs["pa_next"]).to_numpy()
    weights, *_ = np.linalg.lstsq(siera_terms(rates) * root[:, None], target * root, rcond=None)
    return np.asarray(weights, dtype=float)


def siera_values(lines: pd.DataFrame, starts: pd.DataFrame) -> NDArray[np.float64]:
    """Each starter's predicted runs per batter minus the prediction at league rates."""
    weights = siera_weights(pitcher_seasons(lines))
    history = lines.assign(batted=lines["ground"] + lines["air"])
    totals = ["k", "bb", "pa", "ground", "batted"]
    sums = base.prior_sums(history, starts, ["player_id"], totals, SIERA_WINDOW_DAYS)
    league = np.column_stack(
        [
            base.league_rate(history, "k", "pa", starts["season"]),
            base.league_rate(history, "bb", "pa", starts["season"]),
            base.league_rate(history, "ground", "batted", starts["season"]),
        ]
    )
    rates = np.column_stack(
        [
            base.shrunk(sums[:, 0], sums[:, 2], league[:, 0], SIERA_PRIOR_PA),
            base.shrunk(sums[:, 1], sums[:, 2], league[:, 1], SIERA_PRIOR_PA),
            base.shrunk(sums[:, 3], sums[:, 4], league[:, 2], SIERA_PRIOR_PA),
        ]
    )
    value = siera_terms(rates) @ weights - siera_terms(league) @ weights
    result: NDArray[np.float64] = np.nan_to_num(value)
    return result


def kalman_values(starts: pd.DataFrame) -> NDArray[np.float64]:
    """Each starter's filtered runs per batter against the league before tonight."""
    held = starts[starts["pa"] > 0].copy()
    league = base.league_rate(held, "runs", "pa", held["season"])
    held["observed"] = held["runs"] / held["pa"] - league
    held["size"] = held["pa"]
    states, _ = filters.kalman_states(held)
    state = base.latest_before(states, starts, "player_id", ["state"])["state"]
    result: NDArray[np.float64] = np.nan_to_num(state.to_numpy())
    return result


def table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """The two B2 columns."""
    context = base.load_context(connection, last_season)
    pitchers = base.load_lines(connection, "pitcher", last_season)
    batted = connection.execute(plays.batted_outs_sql("pitcher")).df()
    pitchers = pitchers.merge(batted, on=["game_pk", "player_id"], how="left").fillna(
        {"ground": 0, "air": 0}
    )
    starts = base.starter_lines(context, pitchers)
    values = {
        "siera_diff": siera_values(pitchers, starts),
        "kalman_diff": kalman_values(starts),
    }
    return base.finish(
        context, {name: base.home_minus_away(starts, value) for name, value in values.items()}
    )
