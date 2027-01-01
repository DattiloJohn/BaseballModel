"""The two simpler methods the Bayesian hitter model is compared with.

In plain words: the project's existing way of estimating hitters, and a quick Bayesian version
of it that learns how far to trust each kind of outcome.

``existing``: :mod:`src.modeling.bundles.rates`'s shrunk rates per plate appearance (one prior
strength for every outcome) combined by :func:`src.modeling.bundles.matchup.log5`, with
strikeouts added. ``simple``: a Beta distribution per step and player, whose prior strength
is fitted per step, combined on the log-odds scale.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.special import betaln, expit, logit

from src.lineup_optimizer.inputs import (
    DOUBLE,
    FREE,
    HOMER,
    OUTCOMES,
    SINGLE,
    STEPS,
    STRIKEOUT,
    TRIPLE,
    step_results,
)
from src.modeling.bundles import base, matchup, rates

Floats = NDArray[np.float64]
EXISTING_EVENTS: Final[tuple[int, ...]] = (STRIKEOUT, FREE, SINGLE, DOUBLE, TRIPLE, HOMER)
RATE_FLOOR: Final[float] = 1e-6
MAX_STRENGTH: Final[float] = 1e5
ROLES: Final[tuple[str, str]] = ("batter_id", "pitcher_id")


def daily_counts(rows: pd.DataFrame, player: str) -> pd.DataFrame:
    """Per player and day: plate appearances, each outcome, and each step's tries and yeses."""
    outcome = rows["outcome"].to_numpy(np.int64)
    counts = {name: (outcome == code).astype(float) for code, name in enumerate(OUTCOMES)}
    for step, (reached, yes) in step_results(outcome).items():
        counts[f"{step}_n"], counts[f"{step}_y"] = reached.astype(float), yes.astype(float)
    frame = rows[[player, "day", "season", "counted"]].rename(columns={player: "player_id"})
    frame = frame.assign(pa=1.0, **counts)
    keys = ["player_id", "day", "season", "counted"]
    return frame.groupby(keys, as_index=False, sort=True).sum()


def _queries(rows: pd.DataFrame, player: str, cutoff: str) -> pd.DataFrame:
    """One row per plate appearance: the player, the season and the day to look back from."""
    return pd.DataFrame(
        {
            "player_id": rows[player].to_numpy(),
            "season": rows["season"].to_numpy(),
            "day": rows[cutoff].to_numpy(),
        }
    )


def existing_rates(
    histories: dict[str, pd.DataFrame], rows: pd.DataFrame, cutoff: str
) -> NDArray[np.float64]:
    """Chances of each outcome by the existing method, using days before ``rows[cutoff]``."""
    names = [OUTCOMES[code] for code in EXISTING_EVENTS]
    parts = []
    for player, strength in zip(
        ROLES, (rates.HITTER_PRIOR_PA, rates.PITCHER_PRIOR_PA), strict=True
    ):
        history, queries = histories[player], _queries(rows, player, cutoff)
        league = np.column_stack(
            [base.league_rate(history, name, "pa", queries["season"]) for name in names]
        )
        sums = base.prior_sums(history, queries, ["player_id"], [*names, "pa"], base.HISTORY_DAYS)
        parts.append((sums[:, :-1] + strength * league) / (sums[:, -1:] + strength))
    clipped = [np.clip(part, RATE_FLOOR, 0.9) for part in (*parts, league)]
    chance = matchup.log5(clipped[0], clipped[1], clipped[2])
    result = np.empty((len(rows), len(OUTCOMES)))
    result[:, list(EXISTING_EVENTS)] = chance
    result[:, 0] = 1 - chance.sum(axis=1)
    return result


def fit_strength(yes: Floats, tries: Floats) -> float:
    """The Beta prior strength, in tries, that best explains players' counts (beta-binomial)."""
    used = tries > 0
    yes, tries = yes[used], tries[used]
    mean = yes.sum() / tries.sum()

    def loss(log_strength: float) -> float:
        a, b = mean * np.exp(log_strength), (1 - mean) * np.exp(log_strength)
        return float(-(betaln(yes + a, tries - yes + b) - betaln(a, b)).sum())

    found = minimize_scalar(loss, bounds=(0.0, np.log(MAX_STRENGTH)), method="bounded")
    return float(np.exp(found.x))


def fit_strengths(histories: dict[str, pd.DataFrame]) -> dict[str, dict[str, float]]:
    """Prior strength per role and step; ``triple`` is the share of extra-base hits."""
    strengths: dict[str, dict[str, float]] = {}
    for player in ROLES:
        totals = histories[player].groupby("player_id").sum(numeric_only=True)
        strengths[player] = {
            step: fit_strength(totals[f"{step}_y"].to_numpy(), totals[f"{step}_n"].to_numpy())
            for step in STEPS
        }
        strengths[player]["triple"] = fit_strength(
            totals["triple"].to_numpy(), totals["extra_y"].to_numpy()
        )
    return strengths


def simple_steps(
    histories: dict[str, pd.DataFrame],
    strengths: dict[str, dict[str, float]],
    rows: pd.DataFrame,
    cutoff: str,
) -> tuple[dict[str, Floats], Floats]:
    """Each step's chance and the hitter's triple share, using days before ``rows[cutoff]``."""
    odds = dict.fromkeys(STEPS, np.zeros(len(rows)))
    triple: Floats = np.zeros(len(rows))
    for player in ROLES:
        history, queries = histories[player], _queries(rows, player, cutoff)
        columns = [f"{step}_{part}" for step in STEPS for part in "yn"] + ["triple"]
        sums = base.prior_sums(history, queries, ["player_id"], columns, base.HISTORY_DAYS)
        for number, step in enumerate(STEPS):
            league = base.league_rate(history, f"{step}_y", f"{step}_n", queries["season"])
            own = base.shrunk(
                sums[:, 2 * number], sums[:, 2 * number + 1], league, strengths[player][step]
            )
            odds[step] = odds[step] + logit(own) - (logit(league) if player == ROLES[1] else 0.0)
        if player == ROLES[0]:
            league = base.league_rate(history, "triple", "extra_y", queries["season"])
            extra = sums[:, 2 * STEPS.index("extra")]
            triple = base.shrunk(sums[:, -1], extra, league, strengths[player]["triple"])
    return {step: expit(value) for step, value in odds.items()}, triple
