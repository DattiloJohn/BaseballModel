"""Score the hitter models on later plate appearances.

In plain words: predicts every plate appearance using only earlier months, and measures which
method is closest to what happened.

Rules: ``data/research/hitter_model_2026-12-31/PREREGISTRATION.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.special import expit

from src.lineup_optimizer import count_rates
from src.lineup_optimizer.hitter_model import (
    Spreads,
    StepFit,
    fit_all,
    group_cells,
    window,
)
from src.lineup_optimizer.inputs import STEPS, outcome_probabilities, step_results
from src.modeling.bundles import base
from src.modeling.run_models import SEED
from src.pitch_metrics.tunnel_gate import date_block_interval

Floats = NDArray[np.float64]
WINDOW_YEARS: Final[dict[str, int]] = {"static": 3, "drift": 5}
MIN_SEASON_PA: Final[int] = 100
INTERVAL_DRAWS: Final[int] = 200


class Comparison(BaseModel):
    """Mean log-loss difference per plate appearance (negative: ``method`` is better)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    method: str
    against: str
    rows: int
    difference: float
    low: float
    high: float


def with_cutoffs(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with ``cutoff``: the first day of the month; March counts as April, October as September."""
    month = rows["day"].dt.month.clip(4, 9)
    start = pd.to_datetime(pd.DataFrame({"year": rows["day"].dt.year, "month": month, "day": 1}))
    opening = rows.groupby("season")["day"].transform("min")
    return rows.assign(cutoff=start.where(month > 4, opening))


def monthly_steps(
    rows: pd.DataFrame, cutoff: pd.Timestamp, spreads: dict[str, Spreads], drift: bool
) -> dict[str, Floats]:
    """Each step's chance for the plate appearances of one cutoff, fitted on earlier days."""
    wanted = rows[rows["cutoff"] == cutoff]
    years = WINDOW_YEARS["drift" if drift else "static"]
    fits = fit_all(group_cells(window(rows, cutoff, years)), spreads, drift, STEPS)
    return {step: fit.probability(wanted) for step, fit in fits.items()}


def model_steps(
    rows: pd.DataFrame, seasons: Sequence[int], spreads: dict[str, Spreads], drift: bool, jobs: int
) -> dict[str, Floats]:
    """:func:`monthly_steps` for every month of ``seasons``, in ``rows``' order."""
    scored = rows[rows["season"].isin(seasons)]
    cutoffs = np.sort(scored["cutoff"].unique())
    years = max(WINDOW_YEARS.values())
    parts = Parallel(n_jobs=jobs)(
        delayed(monthly_steps)(
            rows[rows["season"].between(stamp.year - years, stamp.year)], stamp, spreads, drift
        )
        for stamp in map(pd.Timestamp, cutoffs)
    )
    place = np.concatenate([np.flatnonzero(scored["cutoff"] == cutoff) for cutoff in cutoffs])
    result: dict[str, Floats] = {}
    for step in STEPS:
        values = np.empty(len(scored))
        values[place] = np.concatenate([part[step] for part in parts])
        result[step] = values
    return result


def log_loss(chances: Floats, outcome: NDArray[np.int64]) -> Floats:
    """Minus the log chance given to what happened, per plate appearance."""
    loss: Floats = -np.log(chances[np.arange(len(outcome)), outcome])
    return loss


def compare(losses: pd.DataFrame, method: str, against: str) -> Comparison:
    """The paired difference with its game-block bootstrap 95% interval."""
    difference = (losses[method] - losses[against]).to_numpy()
    low, high = date_block_interval(difference, losses["game_pk"].to_numpy())
    return Comparison(
        method=method,
        against=against,
        rows=len(losses),
        difference=float(difference.mean()),
        low=low,
        high=high,
    )


def season_ranks(
    fits: dict[str, StepFit], season_rows: pd.DataFrame, seed: int = SEED
) -> pd.DataFrame:
    """Where each hitter's season count fell among its predictive draws (0 to 1), per step.

    Each draw takes one set of coefficients, gives an unseen player an effect from his group's
    spread, and then draws the count, so it holds both the doubt about skill and luck. Ties are
    split at random. An 80% interval holds the ranks from 0.1 to 0.9.
    """
    random = np.random.default_rng(seed)
    results = step_results(season_rows["outcome"].to_numpy(np.int64))
    codes, hitters = pd.factorize(season_rows["batter_id"], sort=True)
    ranks = {}
    for step, fit in fits.items():
        reached, yes = results[step]
        rows, who = season_rows[reached], codes[reached]
        odds = fit.center + fit.layout.design(rows) @ fit.draw(INTERVAL_DRAWS, random)
        odds += unseen_effects(fit, rows, random)
        counts = random.binomial(1, expit(odds))
        drawn = np.stack([np.bincount(who, column, len(hitters)) for column in counts.T])
        seen = np.bincount(who, yes[reached], len(hitters))
        below, ties = (drawn < seen).mean(axis=0), (drawn == seen).mean(axis=0)
        ranks[step] = below + random.random(len(hitters)) * ties
    frame = pd.DataFrame(ranks, index=pd.Index(hitters, name="batter_id"))
    return frame[np.bincount(codes) >= MIN_SEASON_PA]


def unseen_effects(fit: StepFit, rows: pd.DataFrame, random: np.random.Generator) -> Floats:
    """Draws of the levels the fit does not know: new players, and drift since a player's last season."""
    total = np.zeros((len(rows), INTERVAL_DRAWS))
    layout, spreads = fit.layout, fit.spreads
    for player, levels, first, drift in (
        ("batter_id", layout.hitters, spreads.hitter, spreads.hitter_drift),
        ("pitcher_id", layout.pitchers, spreads.pitcher, spreads.pitcher_drift),
    ):
        codes, ids = pd.factorize(rows[player])
        season = int(rows["season"].iloc[0])
        place = levels.rows(np.asarray(ids, dtype=np.int64), np.full(len(ids), season))
        since = np.maximum(season - levels.season[place], 0) if levels.drift else 0 * place
        sd = np.where(place < 0, first, drift * np.sqrt(since))
        total += (sd[:, None] * random.standard_normal((len(ids), INTERVAL_DRAWS)))[codes]
    return total


def coverage(ranks: pd.DataFrame) -> pd.Series[float]:
    """Share of ``ranks`` inside the central 80%, per step."""
    return ((ranks >= 0.1) & (ranks <= 0.9)).mean()


def count_methods(
    rows: pd.DataFrame, scored: pd.DataFrame, strengths: dict[str, dict[str, float]]
) -> tuple[dict[str, Floats], Floats]:
    """Outcome chances of ``existing``, ``existing_daily`` and ``simple``, and the triple shares."""
    histories = {player: count_rates.daily_counts(rows, player) for player in count_rates.ROLES}
    steps, triple = count_rates.simple_steps(histories, strengths, scored, "cutoff")
    chances = {
        "existing": count_rates.existing_rates(histories, scored, "cutoff"),
        "existing_daily": count_rates.existing_rates(histories, scored, "day"),
        "simple": outcome_probabilities(steps, triple),
    }
    return chances, triple


def prior_pa(rows: pd.DataFrame, scored: pd.DataFrame) -> Floats:
    """Each scored hitter's plate appearances in the 1,095 days before the cutoff."""
    history = count_rates.daily_counts(rows, "batter_id")
    queries = scored[["batter_id", "cutoff"]].set_axis(["player_id", "day"], axis=1)
    sums: Floats = base.prior_sums(history, queries, ["player_id"], ["pa"], base.HISTORY_DAYS)[:, 0]
    return sums
