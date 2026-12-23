"""The Kalman filter (N83, N92) and the score-driven update (N98), run over many players at once.

In plain words: keeps a running estimate of each player's ability, updated a little after every
game.

Both walk each player's games in order. Settings are fitted on 2001-2015 only, and a game reads
the state left by the player's last game on an earlier day.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize

from src.modeling.bundles import base

FIT_SEASONS: Final[tuple[int, int]] = (2001, 2015)


class Sequences(NamedTuple):
    """Player games sorted by player then time, with each row's place in the player's career."""

    order: NDArray[np.int64]
    player: NDArray[np.int64]
    steps: tuple[NDArray[np.int64], ...]
    gap_days: NDArray[np.float64]


def sequences(history: pd.DataFrame) -> Sequences:
    """Group ``history`` (``player_id``, ``day``, ``start_time``, ``game_pk``) for one pass."""
    ordered = history.reset_index(drop=True).sort_values(
        ["player_id", "day", "start_time", "game_pk"], kind="mergesort"
    )
    player = ordered.groupby("player_id", sort=False).ngroup().to_numpy(dtype=np.int64)
    number = ordered.groupby("player_id", sort=False).cumcount().to_numpy(dtype=np.int64)
    days: pd.Series[int] = pd.Series(base.day_number(ordered["day"]))
    gaps = days.groupby(player).diff().fillna(0).to_numpy(dtype=float)
    by_number = np.argsort(number, kind="stable")
    edges = np.searchsorted(number[by_number], np.arange(number.max() + 2))
    steps = tuple(by_number[edges[i] : edges[i + 1]] for i in range(len(edges) - 1))
    return Sequences(ordered.index.to_numpy(dtype=np.int64), player, steps, gaps)


def kalman_pass(
    runs: Sequences,
    observed: NDArray[np.float64],
    size: NDArray[np.float64],
    noise: float,
    drift: float,
    spread: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Posterior state after each row and the row's one-step predictive negative log likelihood.

    State starts at mean 0, variance ``spread``; it drifts by ``drift`` per day and each row
    observes it with variance ``noise / size``. ``observed``, ``size`` are in ``runs``' order;
    a row with NaN or zero size leaves the state unchanged.
    """
    players = int(runs.player.max()) + 1
    mean = np.zeros(players)
    variance = np.full(players, spread)
    after = np.zeros(len(observed))
    loss = np.zeros(len(observed))
    usable = np.isfinite(observed) & (size > 0)
    for rows in runs.steps:
        who = runs.player[rows]
        prior = variance[who] + drift * runs.gap_days[rows]
        seen = usable[rows]
        total = prior + noise / np.where(seen, size[rows], 1.0)
        error = np.where(seen, observed[rows] - mean[who], 0.0)
        gain = np.where(seen, prior / total, 0.0)
        loss[rows] = np.where(seen, 0.5 * (np.log(total) + error**2 / total), 0.0)
        mean[who] = mean[who] + gain * error
        variance[who] = prior * (1 - gain)
        after[rows] = mean[who]
    return after, loss


def fit_kalman(
    runs: Sequences,
    observed: NDArray[np.float64],
    size: NDArray[np.float64],
    seasons: NDArray[np.int64],
) -> tuple[float, float, float]:
    """``(noise, drift, spread)`` maximising the predictive likelihood on :data:`FIT_SEASONS`."""
    chosen = (seasons >= FIT_SEASONS[0]) & (seasons <= FIT_SEASONS[1])

    def total_loss(logs: NDArray[np.float64]) -> float:
        noise, drift, spread = np.exp(logs)
        _, loss = kalman_pass(runs, observed, size, noise, drift, spread)
        return float(loss[chosen].sum())

    start = np.log([0.2, 1e-6, 1e-3])
    result = minimize(
        total_loss, start, method="Nelder-Mead", options={"xatol": 0.01, "fatol": 0.5}
    )
    noise, drift, spread = np.exp(result.x)
    return float(noise), float(drift), float(spread)


def kalman_states(history: pd.DataFrame) -> tuple[pd.DataFrame, tuple[float, float, float]]:
    """``history`` with ``state`` after each row, and the fitted settings.

    ``history`` has ``player_id``, ``day``, ``start_time``, ``game_pk``, ``season``, ``counted``,
    ``observed`` (relative to the league) and ``size``. Rows that do not count or have no
    observation (no previous-season league) are dropped, so they neither change a state nor
    start a player's clock.
    """
    history = history[history["counted"] & np.isfinite(history["observed"])]
    runs = sequences(history)
    observed = history["observed"].to_numpy(dtype=float)[runs.order]
    size = history["size"].to_numpy(dtype=float)[runs.order]
    seasons = history["season"].to_numpy(dtype=np.int64)[runs.order]
    settings = fit_kalman(runs, observed, size, seasons)
    after, _ = kalman_pass(runs, observed, size, *settings)
    state = np.empty(len(history))
    state[runs.order] = after
    return history.assign(state=state), settings


def score_driven_pass(
    runs: Sequences,
    observed: NDArray[np.float64],
    weight: NDArray[np.float64],
    step: float,
    keep: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """State after and before each row of ``s = keep * s + step * weight * (observed - s)``."""
    state = np.zeros(int(runs.player.max()) + 1)
    after = np.zeros(len(observed))
    before = np.zeros(len(observed))
    usable = np.isfinite(observed)
    for rows in runs.steps:
        who = runs.player[rows]
        before[rows] = state[who]
        error = np.where(usable[rows], observed[rows] - state[who], 0.0)
        moved = keep * state[who] + step * weight[rows] * error
        state[who] = np.where(usable[rows], moved, state[who])
        after[rows] = state[who]
    return after, before


def score_driven_states(history: pd.DataFrame) -> tuple[pd.DataFrame, tuple[float, float]]:
    """``history`` with ``state`` after each row; ``step`` and ``keep`` fitted on 2001-2015.

    Settings minimise the size-weighted squared one-step error. ``size`` divided by its mean over
    the fit seasons scales each row's update. Rows that do not count are dropped.
    """
    history = history[history["counted"]]
    runs = sequences(history)
    observed = history["observed"].to_numpy(dtype=float)[runs.order]
    size = history["size"].to_numpy(dtype=float)[runs.order]
    seasons = history["season"].to_numpy(dtype=np.int64)[runs.order]
    chosen = (seasons >= FIT_SEASONS[0]) & (seasons <= FIT_SEASONS[1]) & np.isfinite(observed)
    weight = size / size[chosen].mean()

    def squared_error(values: NDArray[np.float64]) -> float:
        step, keep = values
        if not (0 < step < 0.5 and 0.9 < keep <= 1.0):
            return 1e12
        _, before = score_driven_pass(runs, observed, weight, step, keep)
        return float((size[chosen] * (observed[chosen] - before[chosen]) ** 2).sum())

    result = minimize(
        squared_error, np.array([0.02, 0.995]), method="Nelder-Mead", options={"xatol": 1e-4}
    )
    step, keep = (float(value) for value in result.x)
    after, _ = score_driven_pass(runs, observed, weight, step, keep)
    state = np.empty(len(history))
    state[runs.order] = after
    return history.assign(state=state), (step, keep)
