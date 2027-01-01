"""Does the chosen batting order truly score more than sorting by quality?

In plain words: invents worlds where every player's true talent is known, lets the model guess
that talent from invented results, picks orders from the guesses, and scores them with the truth.

Rules: ``data/research/recovery_study_2026-12-31/PREREGISTRATION.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.special import expit

from src.lineup_optimizer import solvers
from src.lineup_optimizer.engine import SLOTS
from src.lineup_optimizer.engine_checks import combine_matchups, matchup_rows, usual_sides
from src.lineup_optimizer.hitter_model import CELL_KEYS, Spreads, StepFit, fit_all
from src.lineup_optimizer.inputs import STEPS, outcome_probabilities
from src.lineup_optimizer.transitions import Transitions
from src.modeling.run_models import N_JOBS, SEED

Floats = NDArray[np.float64]
WORLDS: Final[int] = 24
LINEUPS: Final[int] = 30
POSTERIOR_DRAWS: Final[int] = 50
CANDIDATES: Final[int] = 200
SEARCH_CHECKS: Final[int] = 10
TRIPLE_SHARE: Final[float] = 0.08
"""Triples among extra-base hits short of a homer, the same for everyone."""
BOOTSTRAP_DRAWS: Final[int] = 10_000
TRUTH, HISTORY, ESTIMATE = 1, 2, 3
"""What a stream of random numbers is for (see :func:`stream`)."""
METHODS: Final[tuple[str, ...]] = ("bayes", "average", "thumb", "used", "oracle")


class September(NamedTuple):
    """Real history, the model fitted to it, and the real lineups that followed."""

    cells: pd.DataFrame
    fits: dict[str, StepFit]
    lineups: list[pd.DataFrame]


def real_lineups(
    rows: pd.DataFrame, cutoff: pd.Timestamp, known: set[int], count: int = LINEUPS
) -> list[pd.DataFrame]:
    """``count`` random starting nines from ``cutoff`` on, in the order the team used.

    Only nines whose hitters all have earlier plate appearances (``known``).
    """
    later = rows[rows["day"] >= cutoff]
    side = ["game_pk", "batter_home"]
    nines = later[later.groupby(side).cumcount() < SLOTS]
    nines = nines.assign(known=nines["batter_id"].isin(known))
    groups = nines.groupby(side)
    whole = (groups["batter_id"].transform("nunique") == SLOTS) & groups["known"].transform("all")
    nines = nines[whole]
    games = nines[side].drop_duplicates().sample(count, random_state=SEED)
    lineups = []
    for game, home in games.itertuples(index=False):
        nine = nines[(nines["game_pk"] == game) & (nines["batter_home"] == home)]
        nine = nine.assign(pitcher_id=nine["pitcher_id"].iloc[0]).reset_index(drop=True)
        lineups.append(nine.join(usual_sides(rows, nine["batter_id"].tolist())))
    return lineups


def invent_history(
    cells: pd.DataFrame, chances: dict[str, Floats], random: np.random.Generator
) -> pd.DataFrame:
    """``cells`` with new results: each step's yeses drawn from ``chances``, in turn."""
    invented = cells[list(CELL_KEYS)].copy()
    left = cells["free_n"].to_numpy(np.int64)
    for step in STEPS:
        yes = random.binomial(left, chances[step])
        invented[f"{step}_n"], invented[f"{step}_y"] = left.astype(float), yes.astype(float)
        # Only a hit goes on to the last question; for the others a "no" goes on.
        left = yes if step == "hit" else left - yes
    return invented


def coefficient_chances(
    fits: dict[str, StepFit], nine: pd.DataFrame, draws: dict[str, Floats]
) -> Floats:
    """(draws, starter or bullpen, 9, 7) chances of a lineup for columns of coefficients."""
    rows, weights = matchup_rows(nine, bool(nine["throws_left"].iloc[0]))
    steps = {
        step: expit(fit.center + fit.layout.design(rows) @ draws[step]).T
        for step, fit in fits.items()
    }
    return combine_matchups(outcome_probabilities(steps, TRIPLE_SHARE), weights)


def compare_orders(truth: Floats, draws: Floats, rules: Transitions, seed: int) -> dict[str, float]:
    """True expected runs of every method's order, and the gain the tool would claim.

    Args:
        truth: The nine hitters' true chances, (starter or bullpen, 9, 7), in the team's order.
        draws: Posterior draws of the same, (draws, starter or bullpen, 9, 7).
        rules: The engine's rules.
        seed: For the search's random start.
    """
    estimate = draws.mean(axis=0)
    found = solvers.find_order(estimate, rules, seed)
    sort = solvers.sorted_order(estimate)
    candidates = np.vstack([found.orders[:CANDIDATES], sort])
    claimed = np.stack([solvers.OrderScorer(draw, rules).score(candidates) for draw in draws])
    best = int(claimed.mean(axis=0).argmax())
    orders = {
        "sort": sort,
        "bayes": candidates[best],
        "average": found.orders[0],
        "thumb": solvers.thumb_order(estimate),
        "used": np.arange(SLOTS),
        "oracle": solvers.find_order(truth, rules, seed).orders[0],
    }
    runs = solvers.OrderScorer(truth, rules).score(np.stack(list(orders.values())))
    edge = claimed[:, best] - claimed[:, -1]
    return dict(zip(orders, runs.tolist(), strict=True)) | {
        "claimed": float(edge.mean()),
        "chance_better": float((edge > 0).mean()),
    }


def stream(seed: int, world: int, purpose: int) -> np.random.Generator:
    """Random numbers shared with no other world or purpose."""
    return np.random.default_rng([seed, world, purpose])


def draw_steps(
    fits: dict[str, StepFit], draws: int, random: np.random.Generator
) -> dict[str, Floats]:
    """Posterior draws of every step, independent of each other."""
    return {step: fit.draw(draws, random) for step, fit in fits.items()}


def run_world(
    month: September,
    truth: dict[str, Floats],
    spreads: dict[str, Spreads],
    rules: Transitions,
    seed: int,
    world: int,
) -> pd.DataFrame:
    """One invented world: a row per lineup with :func:`compare_orders`."""
    chances = {
        step: expit(fit.center + fit.layout.design(month.cells) @ truth[step])
        for step, fit in month.fits.items()
    }
    invented = invent_history(month.cells, chances, stream(seed, world, HISTORY))
    fits = fit_all(invented, spreads, True, STEPS)
    draws = draw_steps(fits, POSTERIOR_DRAWS, stream(seed, world, ESTIMATE))
    columns = {step: values[:, None] for step, values in truth.items()}
    results = [
        compare_orders(
            coefficient_chances(month.fits, nine, columns)[0],
            coefficient_chances(fits, nine, draws),
            rules,
            world,
        )
        for nine in month.lineups
    ]
    return pd.DataFrame(results).assign(world=world, lineup=np.arange(len(results)))


def run_worlds(
    month: September, spreads: dict[str, Spreads], rules: Transitions, worlds: int, seed: int
) -> pd.DataFrame:
    """:func:`run_world` for ``worlds`` posterior draws of the real fit."""
    truths = draw_steps(month.fits, worlds, stream(seed, 0, TRUTH))
    parts = Parallel(n_jobs=N_JOBS)(
        delayed(run_world)(
            month, {step: draws[:, number] for step, draws in truths.items()}, spreads, rules,
            seed, number,
        )
        for number in range(worlds)
    )  # fmt: skip
    results: pd.DataFrame = pd.concat(parts, ignore_index=True)
    return results


def search_gaps(
    month: September, rules: Transitions, lineups: Sequence[int] = range(SEARCH_CHECKS)
) -> pd.Series[float]:
    """Runs the swap search leaves on the table against every order, for some of the lineups."""

    def gap(nine: pd.DataFrame) -> float:
        modes = {step: fit.mode[:, None] for step, fit in month.fits.items()}
        hitters = coefficient_chances(month.fits, nine, modes)[0]
        best = solvers.every_order(solvers.OrderScorer(hitters, rules)).runs[0]
        return float(best - solvers.find_order(hitters, rules, SEED).runs[0])

    gaps = Parallel(n_jobs=N_JOBS)(delayed(gap)(month.lineups[n]) for n in lineups)
    found: pd.Series[float] = pd.Series(gaps, index=list(lineups), name="search_gap")
    return found


def block_interval(values: pd.Series[float], blocks: pd.Series[Any]) -> tuple[float, float]:
    """95% interval of the mean, resampling whole ``blocks`` (worlds, or teams)."""
    sums = values.groupby(blocks).agg(["sum", "size"]).to_numpy()
    random = np.random.default_rng(SEED)
    picks = sums[random.integers(0, len(sums), (BOOTSTRAP_DRAWS, len(sums)))].sum(axis=1)
    low, high = np.quantile(picks[:, 0] / picks[:, 1], [0.025, 0.975])
    return float(low), float(high)


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """Each method's true gain over the sort, and ``bayes`` against ``average`` and ``thumb``."""
    pairs = [(method, "sort") for method in METHODS] + [("bayes", "average"), ("bayes", "thumb")]
    rows = {}
    for method, against in pairs:
        gain = results[method] - results[against]
        low, high = block_interval(gain, results["world"])
        rows[f"{method} - {against}"] = {
            "gain": gain.mean(), "low": low, "high": high, "per_season": 162 * gain.mean(),
            "worse": (gain < -1e-9).mean(), "worst": gain.min(), "best": gain.max(),
        }  # fmt: skip
    return pd.DataFrame(rows).T


def readings(results: pd.DataFrame) -> pd.Series[float]:
    """Share of the possible gain recovered, claimed against true gain, and how honest the odds are."""
    gain = results["bayes"] - results["sort"]
    sure = results["chance_better"] >= 0.8
    return pd.Series(
        {
            "recovered": gain.mean() / (results["oracle"] - results["sort"]).mean(),
            "claimed": results["claimed"].mean(),
            "true": gain.mean(),
            "claimed_chance_better": results["chance_better"].mean(),
            "truly_better": (gain > 1e-9).mean(),
            "sure_share": sure.mean(),
            "sure_truly_better": (gain[sure] > 1e-9).mean(),
        }
    )
