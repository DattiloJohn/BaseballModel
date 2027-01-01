"""Search the batting orders of nine given hitters for the most expected runs.

In plain words: tries swapping pairs of hitters until no swap helps, or tries every order.

Orders are rows of nine hitter numbers (0 to 8), leadoff first.
"""

from __future__ import annotations

from itertools import combinations, permutations
from typing import Final, NamedTuple

import numpy as np
from numpy.typing import NDArray

from src.lineup_optimizer.engine import BULLPEN, SLOTS, STARTER, batter_steps
from src.lineup_optimizer.transitions import END, ORDER_GROUPS, STATES, Transitions
from src.modeling.bundles.base import WOBA_WEIGHTS

Floats = NDArray[np.float64]
Orders = NDArray[np.int64]
INNINGS: Final[int] = 9
MAX_BATTERS: Final[int] = 400
MASS_LEFT: Final[float] = 1e-10
STARTER_SHARE: Final[float] = 0.6
"""Weight of the starter against the bullpen in a hitter's quality."""
THUMB_SLOTS: Final[tuple[int, ...]] = (1, 3, 0, 4, 2, 5, 6, 7, 8)
"""Batting slot (from 0) of the best hitter, the second best, and so on."""
RANDOM_STARTS: Final[int] = 8
SWAPS: Final[tuple[tuple[int, int], ...]] = tuple(combinations(range(SLOTS), 2))
CHUNK: Final[int] = 5040
WOBA: Final[Floats] = np.array(
    [0, 0, WOBA_WEIGHTS["bb"], *(WOBA_WEIGHTS[hit] for hit in ("singles", "doubles", "triples", "hr"))]
)  # fmt: skip


class OrderScorer:
    """Exact expected runs of any order of the same nine hitters.

    Equal to :func:`~src.lineup_optimizer.engine.expected_runs`, but each hitter's moves are
    worked out once and lineups with the same man at bat are moved together.
    """

    def __init__(self, hitters: Floats, transitions: Transitions) -> None:
        """Prepare nine hitters, (starter or bullpen, 9, 7) outcome chances."""
        steps = batter_steps(hitters[None], transitions)
        self.states, self.runs = steps.states()[0], steps.runs()[0]
        self.transitions = transitions

    def _open(self, mass: Floats, number: int) -> None:
        """Innings that end on the bases and the starter's exit, in place."""
        lost = mass * self.transitions.stranded
        mass -= lost
        mass[:, 1:, :, 0] += lost[:, :-1].sum(axis=-1)
        exits = self.transitions.starter_exit[min(number, len(self.transitions.starter_exit) - 1)]
        leaving = np.r_[exits[1], np.full(STATES - 1, exits[0])]
        gone = mass[:, :, STARTER] * leaving
        mass[:, :, STARTER] -= gone
        mass[:, :, BULLPEN] += gone

    def score(self, orders: Orders) -> Floats:
        """Expected runs of each row of ``orders``.

        Raises:
            RuntimeError: If the innings do not end.
        """
        mass = np.zeros((len(orders), INNINGS, 2, STATES))
        mass[:, 0, STARTER, 0] = 1
        total = np.zeros(len(orders))
        for number in range(MAX_BATTERS):
            self._open(mass, number)
            if mass.sum(axis=(1, 2, 3)).max() < MASS_LEFT:
                return total
            groups = (min(number // SLOTS, 2), len(ORDER_GROUPS) - 1)
            batter = orders[:, number % SLOTS]
            moved = np.empty((len(orders), INNINGS, 2, STATES + 1))
            for hitter in np.unique(batter):
                rows = np.flatnonzero(batter == hitter)
                for pitcher, group in enumerate(groups):
                    part = mass[rows, :, pitcher]
                    total[rows] += (part @ self.runs[group, hitter]).sum(axis=1)
                    moved[rows, :, pitcher] = part @ self.states[group, hitter]
            mass[:] = moved[..., :END]
            mass[:, 1:, :, 0] += moved[:, :-1, :, END]
        raise RuntimeError("the innings do not end")


def quality(hitters: Floats) -> Floats:
    """Each hitter's wOBA over his starter and bullpen plate appearances."""
    value: Floats = (
        STARTER_SHARE * hitters[STARTER] + (1 - STARTER_SHARE) * hitters[BULLPEN]
    ) @ WOBA
    return value


def sorted_order(hitters: Floats) -> Orders:
    """Best to worst by :func:`quality`."""
    order: Orders = np.argsort(-quality(hitters), kind="stable")
    return order


def thumb_order(hitters: Floats) -> Orders:
    """The rule of thumb of :data:`THUMB_SLOTS`."""
    order = np.empty(SLOTS, dtype=np.int64)
    order[list(THUMB_SLOTS)] = sorted_order(hitters)
    return order


class Searched(NamedTuple):
    """Every order a search met, best first, with its expected runs."""

    orders: Orders
    runs: Floats


def _neighbours(order: Orders) -> Orders:
    """``order`` with each pair of hitters swapped."""
    near = np.tile(order, (len(SWAPS), 1))
    first, second = np.array(SWAPS).T
    rows = np.arange(len(SWAPS))
    near[rows, first], near[rows, second] = order[second], order[first]
    return near


def swap_search(scorer: OrderScorer, starts: Orders) -> Searched:
    """Take the best swap while one helps, from each row of ``starts``."""
    met: dict[tuple[int, ...], float] = {}

    def runs_of(orders: Orders) -> Floats:
        keys = [tuple(order) for order in orders.tolist()]
        fresh = [number for number, key in enumerate(keys) if key not in met]
        if fresh:
            met.update(
                zip([keys[n] for n in fresh], scorer.score(orders[fresh]).tolist(), strict=True)
            )
        return np.array([met[key] for key in keys])

    for order in starts:
        best = float(runs_of(order[None])[0])
        while True:
            near = _neighbours(order)
            runs = runs_of(near)
            if runs.max() <= best:
                break
            best, order = float(runs.max()), near[int(runs.argmax())]
    return _best_first(np.array(list(met)), np.array(list(met.values())))


def every_order(scorer: OrderScorer) -> Searched:
    """All 362,880 orders."""
    orders = np.array(list(permutations(range(SLOTS))), dtype=np.int64)
    parts = [scorer.score(orders[at : at + CHUNK]) for at in range(0, len(orders), CHUNK)]
    return _best_first(orders, np.concatenate(parts))


def _best_first(orders: Orders, runs: Floats) -> Searched:
    rank = np.argsort(-runs, kind="stable")
    return Searched(orders[rank], runs[rank])


def find_order(hitters: Floats, transitions: Transitions, seed: int) -> Searched:
    """:func:`swap_search` from the sort, the rule of thumb and :data:`RANDOM_STARTS` random orders."""
    random = np.random.default_rng(seed)
    shuffled = [random.permutation(SLOTS) for _ in range(RANDOM_STARTS)]
    starts = np.stack([sorted_order(hitters), thumb_order(hitters), *shuffled])
    return swap_search(OrderScorer(hitters, transitions), starts)


def best_on_average(draws: Floats, transitions: Transitions, orders: Orders) -> Orders:
    """The row of ``orders`` with the most runs averaged over ``draws`` of the nine hitters."""
    total = sum(OrderScorer(hitters, transitions).score(orders) for hitters in draws)
    best: Orders = orders[int(np.argmax(total))]
    return best
