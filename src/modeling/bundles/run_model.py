"""Expected runs of a batting order: a Markov chain over the 24 base-out states.

In plain words: estimates how many runs a batting order should score, by working through every
situation on the bases.

Events are out, walk or hit batter, single, double, triple and home run. A runner on second
scores on a single, a runner on first reaches third on a double, a walk forces runners along, and
outs move nobody. Nine innings from the top of the order, many games at once.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

SLOTS: Final[int] = 9
INNINGS: Final[int] = 9
MAX_BATTERS_PER_INNING: Final[int] = 30
_BASES: Final[int] = 8


def _advance(bases: int, event: int) -> tuple[int, int]:
    """(new bases, runs) for event 0 free base, 1 single, 2 double, 3 triple, 4 homer."""
    first, second, third = bases & 1, (bases >> 1) & 1, (bases >> 2) & 1
    runners = first + second + third
    if event == 0:
        forced_second = first
        forced_third = first & second
        new_second = second | forced_second
        new_third = third | forced_third
        return 1 | (new_second << 1) | (new_third << 2), int(first & second & third)
    if event == 1:
        return 1 | (first << 1), second + third
    if event == 2:
        return 2 | (first << 2), second + third
    if event == 3:
        return 4, runners
    return 0, runners + 1


TRANSITIONS: Final[tuple[tuple[tuple[int, int], ...], ...]] = tuple(
    tuple(_advance(bases, event) for bases in range(_BASES)) for event in range(5)
)


def half_inning(
    events: NDArray[np.float64], leadoff: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Expected runs and next-leadoff distribution of a half-inning started by slot ``leadoff``.

    ``events`` is (games, 9 slots, 5) probabilities of free base, 1B, 2B, 3B, HR; the rest is out.
    """
    games = len(events)
    state = np.zeros((games, 3, _BASES))
    state[:, 0, 0] = 1.0
    runs = np.zeros(games)
    following = np.zeros((games, SLOTS))
    for step in range(MAX_BATTERS_PER_INNING):
        slot = (leadoff + step) % SLOTS
        chances = events[:, slot, :]
        out = 1.0 - chances.sum(axis=1)
        advanced = np.zeros_like(state)
        advanced[:, 1:, :] += state[:, :2, :] * out[:, None, None]
        following[:, (slot + 1) % SLOTS] += state[:, 2, :].sum(axis=1) * out
        for event in range(5):
            chance = chances[:, event]
            for bases in range(_BASES):
                new_bases, scored = TRANSITIONS[event][bases]
                moved = state[:, :, bases] * chance[:, None]
                advanced[:, :, new_bases] += moved
                if scored:
                    runs += scored * moved.sum(axis=1)
        state = advanced
        if state.sum(axis=(1, 2)).max() < 1e-9:
            break
    return runs, following


def expected_runs(events: NDArray[np.float64]) -> NDArray[np.float64]:
    """Nine innings of expected runs for each row of ``events`` (games, 9, 5)."""
    halves = [half_inning(events, leadoff) for leadoff in range(SLOTS)]
    runs = np.column_stack([half[0] for half in halves])
    following = np.stack([half[1] for half in halves], axis=1)
    leadoffs = np.zeros((len(events), SLOTS))
    leadoffs[:, 0] = 1.0
    total = np.zeros(len(events))
    for _ in range(INNINGS):
        total += (leadoffs * runs).sum(axis=1)
        leadoffs = np.einsum("gs,gsn->gn", leadoffs, following)
    return total
