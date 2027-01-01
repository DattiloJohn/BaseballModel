"""Play games at random, to check :mod:`src.lineup_optimizer.engine`.

In plain words: rolls the dice for thousands of games with the same rules and averages the
runs. If the exact calculation is right, the two must agree.

Written apart from the engine on purpose: it draws from the raw counts of what runners did, asks
the yes/no questions one at a time, and shares no calculation with the engine. Use it only as a check.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.lineup_optimizer.transitions import Transitions

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
LAST_GROUP: Final[int] = 3


class RunnerBook:
    """Draws what runners did from the observed counts of each (outcome, state)."""

    def __init__(self, counts: pd.DataFrame) -> None:
        """Keep the rows ordered by outcome and state with their cumulative shares."""
        rows = counts.sort_values(["code", "state"], kind="mergesort")
        key = rows["code"].to_numpy(np.int64) * 24 + rows["state"].to_numpy(np.int64)
        share = rows["count"] / rows.groupby(key)["count"].transform("sum")
        self.ladder = key + share.groupby(key).cumsum().to_numpy()
        self.next_state = rows["next_state"].to_numpy(np.int64)
        self.runs = rows["runs"].to_numpy(np.int64)
        self.seen = np.isin(np.arange(8 * 24), key)

    def draw(self, code: Ints, state: Ints, random: np.random.Generator) -> tuple[Ints, Ints]:
        """New states and runs; a pair never seen is an out that moves nobody."""
        key = code * 24 + state
        found = np.searchsorted(self.ladder, key + random.random(len(key)) * (1 - 1e-9))
        found = np.minimum(found, len(self.ladder) - 1)
        known = self.seen[key]
        new = np.where(known, self.next_state[found], np.minimum(state + 8, 24))
        return new, np.where(known, self.runs[found], 0)


def _shifted(chance: Floats, shift: Floats) -> Floats:
    """``chance`` after multiplying its odds by ``exp(shift)``."""
    odds = chance / (1 - chance) * np.exp(shift)
    result: Floats = odds / (1 + odds)
    return result


def draw_outcome(rates: Floats, shifts: Floats, random: np.random.Generator) -> Ints:
    """One outcome code per row of ``rates`` (7 chances), asking the five questions in turn."""
    out, strikeout, free, single, double, triple, homer = rates.T
    ask = random.random((6, len(rates)))
    result = np.zeros(len(rates), dtype=np.int64)
    walked = ask[0] < _shifted(free, shifts[0])
    fanned = ~walked & (ask[1] < _shifted(strikeout / (1 - free), shifts[1]))
    contact = ~walked & ~fanned
    left = contact & (ask[2] < _shifted(homer / (1 - free - strikeout), shifts[2]))
    in_park = contact & ~left
    hits = single + double + triple
    safe = in_park & (ask[3] < _shifted(hits / (out + hits), shifts[3]))
    long = safe & (ask[4] < _shifted((double + triple) / hits, shifts[4]))
    three = long & (ask[5] < triple / (double + triple))
    for code, happened in ((2, walked), (1, fanned), (6, left), (3, safe), (4, long), (5, three)):
        result[happened] = code
    return result


def simulate(
    hitters: Floats, transitions: Transitions, counts: pd.DataFrame, games: int, seed: int
) -> Ints:
    """Runs in each of ``games`` nine-inning games of one lineup.

    Args:
        hitters: Outcome chances, (starter or bullpen, 9 slots, 7 outcomes).
        transitions: Used for its league chances and shifts only, not its movement table.
        counts: :func:`~src.lineup_optimizer.transitions.movement_counts`.
        games: Games to play.
        seed: Random seed.
    """
    random = np.random.default_rng(seed)
    book = RunnerBook(counts)
    inning, state, batter, score = (np.zeros(games, dtype=np.int64) for _ in range(4))
    relieved = np.zeros(games, dtype=bool)
    active = np.arange(games)
    while len(active):
        # The inning may end on the bases, with the same man due up next inning.
        ended = active[random.random(len(active)) < transitions.stranded[state[active]]]
        inning[ended] += 1
        state[ended] = 0
        active = active[inning[active] < 9]
        # A new pitcher?
        row = np.minimum(batter[active], len(transitions.starter_exit) - 1)
        pulled = transitions.starter_exit[row, (state[active] == 0).astype(int)]
        relieved[active] |= random.random(len(active)) < pulled
        # The plate appearance.
        slot, where = batter[active] % 9, state[active]
        group = np.where(relieved[active], LAST_GROUP, np.minimum(batter[active] // 9, 2))
        shifts = transitions.state_shift[:, where] + transitions.order_shift[:, group]
        code = draw_outcome(hitters[relieved[active].astype(int), slot], shifts, random)
        code[random.random(len(active)) < transitions.managed[where]] = 7
        new, runs = book.draw(code, where, random)
        score[active] += runs
        batter[active] += 1
        over = new == 24
        inning[active] += over
        state[active] = np.where(over, 0, new)
        active = active[inning[active] < 9]
    return score
