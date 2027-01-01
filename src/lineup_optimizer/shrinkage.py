"""Pulls hitters' estimates toward their lineup's average, because they are too spread out.

In plain words: the hitter model makes good hitters look a little too good and weak ones a little
too weak, which makes every gain from ordering them look too large. This moves each hitter a
fixed share of the way back to the average of his own nine.

Used by the backtest. The ``order`` command does not use it: it narrowly missed one of its rules
(README §9 item 62).
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit, logit

from src.lineup_optimizer.engine import step_chances
from src.lineup_optimizer.inputs import outcome_probabilities, step_results

Floats = NDArray[np.float64]

PULLS: Final[dict[str, float]] = {
    "free": -0.121,
    "strikeout": -0.072,
    "hr": -0.142,
    "hit": 0.009,
    "extra": -0.150,
}
"""Change in log-odds per unit of distance from the lineup's mean: :func:`fit_pulls`, 2017-2021."""
NEWTON_STEPS: Final[int] = 8


def toward_lineup(chances: Floats, pulls: dict[str, float] = PULLS) -> Floats:
    """(..., 9, 7) ``chances`` with every step pulled toward the nine hitters' mean log-odds."""
    steps, triple_share = step_chances(chances)
    odds = {step: logit(chance) for step, chance in steps.items()}
    pulled = {
        step: expit(value + pulls[step] * (value - value.mean(axis=-1, keepdims=True)))
        for step, value in odds.items()
    }
    return outcome_probabilities(pulled, triple_share)


def distances(rows: pd.DataFrame, chances: Floats) -> tuple[dict[str, Floats], dict[str, Floats]]:
    """Log-odds of each plate appearance's steps, and their distance from the lineup's mean.

    The lineup is every hitter one pitcher faced in a game, each counted once.
    """
    steps, _ = step_chances(chances)
    lineup = rows.groupby(["game_pk", "batter_home", "pitcher_id"]).ngroup()
    first = ~pd.DataFrame({"lineup": lineup, "batter": rows["batter_id"]}).duplicated()
    odds = {step: logit(chance) for step, chance in steps.items()}
    away = {
        step: value
        - pd.Series(value, rows.index)[first].groupby(lineup[first]).mean()[lineup].to_numpy()
        for step, value in odds.items()
    }
    return odds, away


def fit_pulls(rows: pd.DataFrame, chances: Floats) -> dict[str, float]:
    """The pulls that best fit what happened, by logistic regression with the odds held fixed."""
    odds, away = distances(rows, chances)
    found = {}
    for step, (reached, yes) in step_results(rows["outcome"].to_numpy(np.int64)).items():
        design = np.column_stack([np.ones(int(reached.sum())), away[step][reached]])
        offset, answer = odds[step][reached], yes[reached]
        level = np.zeros(2)
        for _ in range(NEWTON_STEPS):
            chance = expit(offset + design @ level)
            curve = design.T @ (design * (chance * (1 - chance))[:, None])
            level += np.linalg.solve(curve, design.T @ (answer - chance))
        found[step] = float(level[1])
    return found


def pulled_rows(rows: pd.DataFrame, chances: Floats) -> Floats:
    """``chances`` of single plate appearances after :data:`PULLS`, for scoring them."""
    odds, away = distances(rows, chances)
    steps = {step: expit(odds[step] + PULLS[step] * away[step]) for step in odds}
    return outcome_probabilities(steps, step_chances(chances)[1])
