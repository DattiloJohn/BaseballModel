"""Exact expected runs, and the chance of each run total, for a batting order.

In plain words: follows every way a game can unfold, batter by batter, and adds up the runs each
way would score, weighted by how likely it is. Nothing is random, so the same lineup always gets
the same answer.

The state is (batter number, inning, outs and bases, starter or bullpen pitching). One step per
batter moves all the probability at once. What happens between the hitters' outcomes and the
runners comes from :class:`~src.lineup_optimizer.transitions.Transitions`.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, logit

from src.lineup_optimizer.inputs import (
    DOUBLE,
    FREE,
    HOMER,
    OUT,
    SINGLE,
    STEPS,
    STRIKEOUT,
    TRIPLE,
    outcome_probabilities,
)
from src.lineup_optimizer.transitions import END, MAX_RUNS, ORDER_GROUPS, STATES, Transitions

Floats = NDArray[np.float64]
SLOTS: Final[int] = 9
INNINGS: Final[int] = 9
MAX_BATTERS: Final[int] = 400
MASS_LEFT: Final[float] = 1e-13
MAX_TOTAL: Final[int] = 40
"""Run totals above this are counted as this."""
CHANCE_FLOOR: Final[float] = 1e-12
STARTER, BULLPEN = 0, 1


class Steps(NamedTuple):
    """What one batter does, by lineup, order group, slot and state."""

    move: Floats
    """Chance of each new state and number of runs: (lineups, 4, 9, 24, 25, 5)."""

    def states(self) -> Floats:
        """Chance of each new state, runs summed out."""
        chances: Floats = self.move.sum(axis=-1)
        return chances

    def runs(self) -> Floats:
        """Expected runs on the play."""
        expected: Floats = self.move.sum(axis=-2) @ np.arange(MAX_RUNS + 1)
        return expected


def step_chances(outcomes: Floats) -> tuple[dict[str, Floats], Floats]:
    """The five step chances and the triple share behind the seven outcomes (last axis)."""
    free, strikeout = outcomes[..., FREE], outcomes[..., STRIKEOUT]
    extra = outcomes[..., DOUBLE] + outcomes[..., TRIPLE]
    hit = outcomes[..., SINGLE] + extra
    in_park = hit + outcomes[..., OUT]
    parts = {
        "free": (free, np.ones_like(free)),
        "strikeout": (strikeout, 1 - free),
        "hr": (outcomes[..., HOMER], in_park + outcomes[..., HOMER]),
        "hit": (hit, in_park),
        "extra": (extra, hit),
    }
    steps = {
        step: np.clip(part / np.maximum(whole, CHANCE_FLOOR), CHANCE_FLOOR, 1 - CHANCE_FLOOR)
        for step, (part, whole) in parts.items()
    }
    return steps, outcomes[..., TRIPLE] / np.maximum(extra, CHANCE_FLOOR)


def batter_steps(hitters: Floats, transitions: Transitions) -> Steps:
    """Each slot's moves against the starter (by time through the order) and the bullpen.

    Args:
        hitters: Outcome chances, (lineups, starter or bullpen, 9 slots, 7 outcomes).
        transitions: The measured runner movement and shifts.
    """
    faced = [STARTER] * (len(ORDER_GROUPS) - 1) + [BULLPEN]
    steps, triple = step_chances(hitters[:, faced])
    shifted = {}
    for number, step in enumerate(STEPS):
        shift = transitions.order_shift[number][:, None, None] + transitions.state_shift[number]
        shifted[step] = expit(logit(steps[step])[..., None] + shift)
    chances = outcome_probabilities(shifted, triple[..., None])
    managed = np.broadcast_to(transitions.managed, chances.shape[:-1])[..., None]
    everything = np.concatenate([chances * (1 - managed), managed], axis=-1)
    return Steps(np.einsum("lgbsc,csnr->lgbsnr", everything, transitions.move, optimize=True))


def before_batter(mass: Floats, number: int, transitions: Transitions) -> Floats:
    """Move ``mass`` (lineups, innings, states, starter or bullpen, ...) to the next batter's start.

    First the innings that end on the bases (the same batter opens the next one), then the
    starter's chance of being replaced.
    """
    shape = (1, 1, STATES) + (1,) * (mass.ndim - 3)
    lost = mass * transitions.stranded.reshape(shape)
    mass = mass - lost
    mass[:, 1:, 0] += lost[:, :-1].sum(axis=2)
    leaving = np.full(
        STATES, transitions.starter_exit[min(number, len(transitions.starter_exit) - 1), 0]
    )
    leaving[0] = transitions.starter_exit[min(number, len(transitions.starter_exit) - 1), 1]
    gone = mass[:, :, :, STARTER] * leaving.reshape((1, 1, STATES) + (1,) * (mass.ndim - 4))
    mass[:, :, :, STARTER] -= gone
    mass[:, :, :, BULLPEN] += gone
    return mass


def _start(lineups: int, innings: int, start_state: int, totals: int = 1) -> Floats:
    """All the probability at the first batter, by (lineup, inning, state, pitcher, runs so far)."""
    mass = np.zeros((lineups, innings, STATES, 2, totals))
    mass[:, 0, start_state, STARTER, 0] = 1
    return mass


def _next_inning(moved: Floats) -> Floats:
    """Drop the end-of-inning state and open the next inning with its mass."""
    mass = moved[:, :, :END].copy()
    mass[:, 1:, 0] += moved[:, :-1, END]
    return mass


def expected_runs(
    hitters: Floats, transitions: Transitions, innings: int = INNINGS, start_state: int = 0
) -> Floats:
    """Expected runs of each lineup (see :func:`batter_steps` for ``hitters``).

    Raises:
        RuntimeError: If the innings do not end.
    """
    steps = batter_steps(hitters, transitions)
    states, runs = steps.states(), steps.runs()
    mass = _start(len(hitters), innings, start_state)[..., 0]
    total = np.zeros(len(hitters))
    for number in range(MAX_BATTERS):
        mass = before_batter(mass, number, transitions)
        if mass.sum(axis=(1, 2, 3)).max() < MASS_LEFT:
            return total
        slot, groups = number % SLOTS, [min(number // SLOTS, 2), len(ORDER_GROUPS) - 1]
        total += np.einsum("lisp,lps->l", mass, runs[:, groups, slot])
        moved = np.einsum("lisp,lpsn->linp", mass, states[:, groups, slot], optimize=True)
        mass = _next_inning(moved)
    raise RuntimeError("the innings do not end")


def run_distribution(hitters: Floats, transitions: Transitions, innings: int = INNINGS) -> Floats:
    """Chance of each run total from 0 to :data:`MAX_TOTAL`, one row per lineup.

    Raises:
        RuntimeError: If the innings do not end.
    """
    move = batter_steps(hitters, transitions).move
    mass = _start(len(hitters), innings, 0, MAX_TOTAL + 1)
    finished = np.zeros((len(hitters), MAX_TOTAL + 1))
    for number in range(MAX_BATTERS):
        out_on_bases = mass[:, -1] * transitions.stranded[None, :, None, None]
        finished += out_on_bases.sum(axis=(1, 2))
        mass = before_batter(mass, number, transitions)
        if mass.sum(axis=(1, 2, 3, 4)).max() < MASS_LEFT:
            return finished
        slot, groups = number % SLOTS, [min(number // SLOTS, 2), len(ORDER_GROUPS) - 1]
        moved = np.zeros((len(hitters), innings, STATES + 1, 2, MAX_TOTAL + 1))
        for runs in range(MAX_RUNS + 1):
            reached = np.einsum(
                "lispt,lpsn->linpt", mass, move[..., runs][:, groups, slot], optimize=True
            )
            moved[..., runs:] += reached[..., : MAX_TOTAL + 1 - runs]
            if runs:
                moved[..., -1] += reached[..., MAX_TOTAL + 1 - runs :].sum(axis=-1)
        finished += moved[:, -1, END].sum(axis=1)
        mass = _next_inning(moved)
    raise RuntimeError("the innings do not end")
