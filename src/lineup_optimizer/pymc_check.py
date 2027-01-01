"""Check :mod:`src.lineup_optimizer.hitter_model` against full sampling with PyMC.

In plain words: fits the same model the slow, exact way, to confirm the fast way gives the same
answer.

The PyMC model is the same regression with one level per player and every spread unknown.
"""

from __future__ import annotations

import time
from typing import Final

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from pydantic import BaseModel, ConfigDict
from scipy.special import logit

from src.core.config import get_logger
from src.lineup_optimizer.hitter_model import (
    FIXED_SD,
    HAND_GROUPS,
    SCALE_SD,
    SEASON_WALK_SD,
    Layout,
    build_layout,
)
from src.modeling.run_models import N_JOBS, SEED

logger = get_logger(__name__)

NAMES: Final[tuple[str, ...]] = ("hitter", "pitcher", "hitter_gap", "pitcher_gap", "park")
MAX_R_HAT: Final[float] = 1.01
MIN_ESS: Final[float] = 400.0


class SamplerSettings(BaseModel):
    """Sampler settings, fixed in advance."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    draws: int = 1500
    tune: int = 1000
    chains: int = 4
    target_accept: float = 0.9
    seed: int = SEED


class SampledSpread(BaseModel):
    """One spread's posterior and whether its chains can be trusted."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    mean: float
    low: float
    high: float
    """Central 95% interval."""
    r_hat: float
    ess: float
    divergences: int
    """Over the whole run."""

    def healthy(self) -> bool:
        """Whether the chains agree, mix and never diverge."""
        return self.r_hat <= MAX_R_HAT and self.ess >= MIN_ESS and self.divergences == 0


def step_model(cells: pd.DataFrame, step: str, layout: Layout) -> pm.Model:
    """The PyMC model of one step."""
    used = cells[cells[f"{step}_n"] > 0]
    tries, yes = used[f"{step}_n"].to_numpy(), used[f"{step}_y"].to_numpy()
    batter, pitcher, season, venue = (
        used[column].to_numpy(np.int64)
        for column in ("batter_id", "pitcher_id", "season", "venue_id")
    )
    throws_left, bats_left = used["throws_left"].to_numpy(), used["bats_left"].to_numpy()
    shared = layout.design(used)[:, len(layout.seasons) : len(layout.seasons) + 5].toarray()
    with pm.Model() as model:
        walk = pm.Normal("season_step", 0.0, 1.0, shape=len(layout.seasons))
        scales = np.r_[FIXED_SD, np.full(len(layout.seasons) - 1, SEASON_WALK_SD)]
        seasons = pt.cumsum(scales * walk)
        fixed = pm.Normal("fixed", 0.0, FIXED_SD, shape=5)
        hitter_sd = pm.HalfNormal("hitter", SCALE_SD)
        hitter = pm.Normal("hitter_raw", 0.0, 1.0, shape=len(layout.hitters.player))
        pitcher_sd = pm.HalfNormal("pitcher", SCALE_SD)
        pitcher_level = pm.Normal("pitcher_raw", 0.0, 1.0, shape=len(layout.pitchers.player))
        gap_sd = pm.HalfNormal("hitter_gap", SCALE_SD, shape=3)
        gap = pm.Normal("hitter_gap_raw", 0.0, 1.0, shape=len(layout.hand_group))
        pitcher_gap_sd = pm.HalfNormal("pitcher_gap", SCALE_SD)
        pitcher_gap = pm.Normal("pitcher_gap_raw", 0.0, 1.0, shape=len(layout.pitcher_gaps.player))
        park_sd = pm.HalfNormal("park", SCALE_SD)
        park = pm.Normal("park_raw", 0.0, 1.0, shape=len(layout.parks.player))
        log_odds = (
            float(logit(yes.sum() / tries.sum()))
            + seasons[np.searchsorted(layout.seasons, season)]
            + pt.dot(shared, fixed)
            + (hitter_sd * hitter)[layout.hitters.rows(batter, season)]
            + (pitcher_sd * pitcher_level)[layout.pitchers.rows(pitcher, season)]
            + (throws_left - 0.5)
            * (gap_sd[layout.hand_group] * gap)[layout.hitter_gaps.rows(batter, season)]
            + (bats_left - 0.5)
            * (pitcher_gap_sd * pitcher_gap)[layout.pitcher_gaps.rows(pitcher, season)]
            + (park_sd * park)[layout.parks.rows(venue, season)]
        )
        pm.Potential("likelihood", pt.sum(yes * log_odds - tries * pt.softplus(log_odds)))
    return model


def sample_spreads(
    cells: pd.DataFrame, step: str, settings: SamplerSettings | None = None
) -> list[SampledSpread]:
    """Sample one step; the spreads in :func:`~.hitter_model.spreads_from` order."""
    settings = settings or SamplerSettings()
    started = time.perf_counter()
    with step_model(cells, step, build_layout(cells, drift=False)):
        trace = pm.sample(
            draws=settings.draws,
            tune=settings.tune,
            chains=settings.chains,
            cores=min(settings.chains, N_JOBS),
            target_accept=settings.target_accept,
            nuts_sampler="nutpie",
            random_seed=settings.seed,
            progressbar=False,
        )
    logger.info("%s sampled in %.0f s", step, time.perf_counter() - started)
    posterior, divergences = trace.posterior.dataset, trace.sample_stats.dataset["diverging"].sum()
    r_hat, ess = (
        az.rhat(trace, var_names=list(NAMES)).dataset,
        az.ess(trace, var_names=list(NAMES)).dataset,
    )
    results = []
    for name in NAMES:
        draws = np.atleast_2d(posterior[name].stack(sample=("chain", "draw")).values)
        for number, values in enumerate(draws):
            low, high = np.quantile(values, [0.025, 0.975])
            results.append(
                SampledSpread(
                    name=f"{name}_{HAND_GROUPS[number]}" if len(draws) > 1 else name,
                    mean=float(values.mean()),
                    low=float(low),
                    high=float(high),
                    r_hat=float(np.ravel(r_hat[name].values)[number]),
                    ess=float(np.ravel(ess[name].values)[number]),
                    divergences=int(divergences),
                )
            )
    return results
