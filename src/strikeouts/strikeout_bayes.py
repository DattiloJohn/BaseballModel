"""Starting-pitcher strikeouts: a Bayesian hierarchical model fitted with PyMC.

In plain words: a tested strikeout model that shares information between pitchers. It did not beat
the simpler ones.

The count of a starter's strikeouts is modelled as a negative binomial whose log mean is a
straight line in the twelve compact inputs plus two partially pooled effects::

    K ~ NegativeBinomial(mu, size)
    log mu = intercept + inputs . coefficients + pitcher effect + opponent effect

The **pitcher effect** is one level per pitcher, drawn around zero with spread
``tau_pitcher``; the **opponent effect** is the same for the team he faces. Pooling is the
point: a pitcher with few starts is pulled toward the group, one with many keeps his own level,
and how strongly is learned from the data.

Two variants are kept because the contrast is the finding (README, "Bayesian strikeout model"):
``effect_form="walk"`` lets each level drift from season to season (a random walk), and
``season_noise`` adds a one-season deviation on top. Both lost to the static level out of
sample: a level fitted to a whole season, later starts included, knows more about that season
than the lagged inputs can, so the sampler leans on it and discounts the inputs, and the next
season's inputs are then under-weighted against a stale level.

Leakage. The model is fitted on earlier seasons only (the walk-forward splits are positional,
see :func:`src.totals.total_models.walk_forward_totals`). For a start in a later season, the
pitcher's effect is his latest fitted season's, with the walk's extra variance for the seasons
since; a pitcher (or team) never fitted gets a draw around zero. Both go into the expected count
exactly: ``E[exp(x)] = exp(mean + variance / 2)``, so an unseen pitcher is not under-predicted by
the log link. Nothing from the start being predicted enters.

The model plugs into the strikeout walk-forward and backtest as a
:data:`~src.totals.total_models.TotalBuilder` (:class:`BayesStrikeoutBuilder`): the feature frame
carries the three key columns (:data:`KEY_COLUMNS`) next to the inputs, and the builder fits on
the fit and calibration slices together (the posterior size replaces the recalibration).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Final, Literal, NamedTuple

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.modeling.calibration_metrics import PairedBrierComparison
from src.modeling.run_models import N_JOBS, SEED, Features
from src.strikeouts import strikeout_backtest, strikeout_features, strikeout_models
from src.totals import total_models
from src.totals.total_models import LineProbabilities, Means, TotalRunsModel, Totals

logger = get_logger(__name__)

PITCHER_COLUMN: Final[str] = strikeout_features.PITCHER_COLUMN
OPPONENT_COLUMN: Final[str] = "opponent_team_id"
SEASON_COLUMN: Final[str] = strikeout_features.SEASON_COLUMN
KEY_COLUMNS: Final[tuple[str, ...]] = (PITCHER_COLUMN, OPPONENT_COLUMN, SEASON_COLUMN)
"""Columns that identify the pitcher, the opposing team and the season; never numeric inputs."""

MAX_R_HAT: Final[float] = 1.01
MIN_ESS: Final[float] = 400.0
"""A fit is healthy when r-hat stays under :data:`MAX_R_HAT`, the bulk effective sample size of
every global parameter reaches :data:`MIN_ESS`, and no iteration diverges."""


class BayesStrikeoutSettings(BaseModel):
    """Priors and sampler settings, fixed in advance and not tuned."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    intercept_sd: float = 0.5
    """Spread of the intercept's prior around the log of the mean strikeouts."""
    coefficient_sd: float = 0.5
    """Prior spread of each standardised input's coefficient (on the log scale)."""
    scale_sd: float = 0.2
    """Spread of the half-normal priors of the four pooling and drift scales."""
    size_shape: float = 2.0
    size_rate: float = 0.1
    """Gamma prior of the negative-binomial size (mean 20: close to a Poisson, free to be wider)."""
    draws: int = 500
    tune: int = 500
    chains: int = 4
    target_accept: float = 0.9
    kept_draws: int = 400
    """Draws kept for prediction, evenly spaced over all chains."""
    seed: int = SEED
    sampler: Literal["nutpie", "pymc"] = "nutpie"
    pitcher_effect: bool = True
    opponent_effect: bool = True
    """False leaves that pooled effect out of the model (for ablations)."""
    effect_form: Literal["static", "walk"] = "static"
    """``static``: one level per pitcher or team. ``walk``: a level per season that drifts from
    the previous one (a random walk)."""
    season_noise: bool = False
    """Give every pitcher-season and team-season a one-season deviation on top of its level. The
    deviation is not carried forward, so luck and a single year's form do not pass into the next
    season as if they were skill."""


DEFAULT_SETTINGS: Final[BayesStrikeoutSettings] = BayesStrikeoutSettings()


class FitDiagnostics(BaseModel):
    """How one fit went: its size, its time and whether the chains agree."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    through_season: int
    starts: int
    pitcher_seasons: int
    seconds: float
    divergences: int
    max_r_hat: float
    min_ess_global: float
    """Smallest bulk effective sample size among the global parameters."""
    min_ess_all: float
    """Smallest over every parameter, the per-pitcher effects included."""

    def healthy(self) -> bool:
        """Whether the chains agree, mix and never diverge (see :data:`MAX_R_HAT`)."""
        return (
            self.divergences == 0 and self.max_r_hat < MAX_R_HAT and self.min_ess_global >= MIN_ESS
        )


# ---------------------------------------------------------------------------
# The random-walk layout
# ---------------------------------------------------------------------------
class EffectTable(NamedTuple):
    """The (entity, season) pairs of one grouping, sorted by entity then season.

    One random-walk step belongs to each row: the first season of an entity starts at zero with
    the pooling spread; every later one moves by the drift spread times the square root of the
    seasons since the previous row.
    """

    entity: NDArray[np.int64]
    season: NDArray[np.int64]
    is_first: NDArray[np.bool_]
    start: NDArray[np.int64]
    """Row where this row's entity begins."""
    sqrt_gap: NDArray[np.float64]
    """Square root of the seasons since the entity's previous row (0 on its first row)."""
    entity_index: NDArray[np.int64]
    """Which entity (0, 1, 2, ...) the row belongs to."""

    def entities(self) -> int:
        """How many distinct entities the rows cover."""
        return int(self.entity_index.max()) + 1 if len(self.entity_index) else 0


def empty_table() -> EffectTable:
    """A layout with no rows: the stand-in for a pooled effect left out of the model."""
    no_ints = np.zeros(0, dtype=np.int64)
    return EffectTable(
        entity=no_ints,
        season=no_ints,
        is_first=np.zeros(0, dtype=np.bool_),
        start=no_ints,
        sqrt_gap=np.zeros(0, dtype=np.float64),
        entity_index=no_ints,
    )


def season_ranks(seasons: NDArray[np.int64], fit_seasons: NDArray[np.int64]) -> NDArray[np.int64]:
    """Position of each season among the fitted seasons (a season after them is one step on).

    Counting positions, not years, keeps the missing 2020 from lengthening a step.
    """
    return np.searchsorted(fit_seasons, seasons).astype(np.int64)


def effect_table(
    entity: pd.Series[int], season: pd.Series[int], fit_seasons: NDArray[np.int64]
) -> EffectTable:
    """The random-walk layout for these starts' entities and seasons."""
    pairs = (
        pd.DataFrame({"entity": entity.to_numpy(np.int64), "season": season.to_numpy(np.int64)})
        .drop_duplicates()
        .sort_values(["entity", "season"])
        .reset_index(drop=True)
    )
    is_first = ~pairs["entity"].duplicated().to_numpy()
    position = np.arange(len(pairs), dtype=np.int64)
    ranks = season_ranks(pairs["season"].to_numpy(np.int64), fit_seasons)
    gap = np.where(is_first, 0, ranks - np.roll(ranks, 1))
    return EffectTable(
        entity=pairs["entity"].to_numpy(np.int64),
        season=pairs["season"].to_numpy(np.int64),
        is_first=is_first,
        start=np.maximum.accumulate(np.where(is_first, position, 0)).astype(np.int64),
        sqrt_gap=np.sqrt(gap.astype(np.float64)),
        entity_index=(np.cumsum(is_first) - 1).astype(np.int64),
    )


def rows_of(
    table: EffectTable, entity: pd.Series[int], season: pd.Series[int]
) -> NDArray[np.int64]:
    """Each start's row in ``table`` (the pair must be in it)."""
    wanted = pd.DataFrame(
        {"entity": entity.to_numpy(np.int64), "season": season.to_numpy(np.int64)}
    )
    known = pd.DataFrame(
        {"entity": table.entity, "season": table.season, "row": np.arange(len(table.entity))}
    )
    merged = wanted.merge(known, on=["entity", "season"], how="left", validate="many_to_one")
    if merged["row"].isna().any():
        raise ValueError("a start's pitcher or team and season is missing from the layout")
    return merged["row"].to_numpy(np.int64)


def latest_rows(
    table: EffectTable, entity: NDArray[np.int64], season: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Each start's latest fitted row of its entity at or before its season (-1 if none)."""
    wanted = pd.DataFrame(
        {"entity": entity, "season": season, "position": np.arange(len(entity))}
    ).sort_values("season", kind="stable")
    known = pd.DataFrame(
        {
            "entity": table.entity,
            "season": table.season,
            "row": np.arange(len(table.entity), dtype=np.int64),
        }
    ).sort_values("season", kind="stable")
    merged = pd.merge_asof(
        wanted, known, on="season", by="entity", direction="backward"
    ).sort_values("position")
    return merged["row"].fillna(-1).to_numpy(np.int64)


# ---------------------------------------------------------------------------
# The PyMC model
# ---------------------------------------------------------------------------
class BayesData(NamedTuple):
    """What the model is fitted to."""

    inputs: NDArray[np.float64]
    """Standardised inputs, one row per start."""
    strikeouts: NDArray[np.int64]
    pitchers: EffectTable
    pitcher_row: NDArray[np.int64]
    opponents: EffectTable
    opponent_row: NDArray[np.int64]


def _pooled_effect(
    name: str, table: EffectTable, settings: BayesStrikeoutSettings
) -> pt.TensorVariable:
    """One value per row of ``table``: a level per entity, or a walk over its seasons.

    Creates the group's spreads (``tau_<name>``; ``drift_<name>`` for the walk;
    ``noise_<name>`` with :attr:`BayesStrikeoutSettings.season_noise`) and stores the effect as
    ``<name>_effect``. The returned effect adds the one-season deviation; the stored one does
    not, because only the level (or walk) carries into later seasons. All are non-centred.
    """
    first_sd = pm.HalfNormal(f"tau_{name}", settings.scale_sd)
    if settings.effect_form == "walk":
        drift_sd = pm.HalfNormal(f"drift_{name}", settings.scale_sd)
        steps = pm.Normal(f"z_{name}", 0.0, 1.0, shape=len(table.entity))
        scale = pt.where(table.is_first, first_sd, drift_sd * table.sqrt_gap)
        cumulative = pt.concatenate([pt.zeros(1), pt.cumsum(scale * steps)])
        level = cumulative[1:] - cumulative[table.start]
    else:
        raw = pm.Normal(f"z_{name}", 0.0, 1.0, shape=table.entities())
        level = (first_sd * raw)[table.entity_index]
    stored = pm.Deterministic(f"{name}_effect", level)
    if not settings.season_noise:
        return stored
    noise_sd = pm.HalfNormal(f"noise_{name}", settings.scale_sd)
    return stored + noise_sd * pm.Normal(f"e_{name}", 0.0, 1.0, shape=len(table.entity))


def strikeout_bayes_model(
    data: BayesData, settings: BayesStrikeoutSettings = DEFAULT_SETTINGS
) -> pm.Model:
    """The hierarchical negative-binomial model for these starts (see the module docstring)."""
    with pm.Model() as model:
        intercept = pm.Normal("a", float(np.log(data.strikeouts.mean())), settings.intercept_sd)
        coefficients = pm.Normal("b", 0.0, settings.coefficient_sd, shape=data.inputs.shape[1])
        log_mean = intercept + pt.dot(data.inputs, coefficients)
        if settings.pitcher_effect:
            log_mean = (
                log_mean + _pooled_effect("pitcher", data.pitchers, settings)[data.pitcher_row]
            )
        if settings.opponent_effect:
            log_mean = (
                log_mean + _pooled_effect("opponent", data.opponents, settings)[data.opponent_row]
            )
        size = pm.Gamma("phi", settings.size_shape, settings.size_rate)
        pm.NegativeBinomial("strikeouts", mu=pt.exp(log_mean), alpha=size, observed=data.strikeouts)
    return model


# ---------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------
class Standardiser(NamedTuple):
    """The fit rows' mean and spread of each input."""

    center: NDArray[np.float64]
    scale: NDArray[np.float64]


class Grouping(NamedTuple):
    """One pooled effect as fitted: its layout and the kept draws of it and of its spreads."""

    table: EffectTable
    effect: NDArray[np.float64]
    """``(draws, rows)``: the effect of every fitted (entity, season)."""
    first_sd: NDArray[np.float64]
    drift_sd: NDArray[np.float64]
    noise_sd: NDArray[np.float64]
    """Spread of the one-season deviation, which a start in a new season has not yet had."""


class Posterior(NamedTuple):
    """The kept draws, evenly spaced over the chains (the first axis is the draw)."""

    intercept: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    size: NDArray[np.float64]
    pitchers: Grouping
    opponents: Grouping


class BayesMean:
    """A fitted hierarchical model: expected strikeouts and over/under chances per start.

    Predictions are made draw by draw and averaged, so the uncertainty about the coefficients and
    the effects reaches the expected count and the chances.
    """

    def __init__(
        self,
        columns: Sequence[str],
        standardiser: Standardiser,
        fit_seasons: NDArray[np.int64],
        posterior: Posterior,
        diagnostics: FitDiagnostics,
        seed: int = SEED,
    ) -> None:
        """Store the fit; ``columns`` are the numeric inputs in the order they were fitted."""
        self.columns = list(columns)
        self.standardiser = standardiser
        self.fit_seasons = fit_seasons
        self.posterior = posterior
        self.diagnostics = diagnostics
        self.seed = seed

    @property
    def size(self) -> float:
        """Posterior mean of the negative-binomial size."""
        return float(self.posterior.size.mean())

    def fit(self, features: Features, totals: Totals | None = None) -> BayesMean:
        """Nothing to fit: the posterior already is."""
        return self

    def _effect(
        self, grouping: Grouping, entity: pd.Series[int], season: pd.Series[int]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Each start's effect draws ``(n, draws)`` and the variance the walk adds since fitting."""
        entities, seasons = entity.to_numpy(np.int64), season.to_numpy(np.int64)
        draws = grouping.effect.shape[0]
        if len(grouping.table.entity) == 0:  # the group was left out of the model
            return np.zeros((len(entities), draws)), np.zeros((len(entities), draws))
        rows = latest_rows(grouping.table, entities, seasons)
        seen = rows >= 0
        effect = np.zeros((len(rows), draws))
        effect[seen] = grouping.effect[:, rows[seen]].T
        steps = np.zeros(len(rows))
        steps[seen] = season_ranks(seasons[seen], self.fit_seasons) - season_ranks(
            grouping.table.season[rows[seen]], self.fit_seasons
        )
        variance = grouping.noise_sd[None, :] ** 2 + np.where(
            seen[:, None],
            steps[:, None] * grouping.drift_sd[None, :] ** 2,
            grouping.first_sd[None, :] ** 2,
        )
        return effect, variance

    def _linear_predictor(
        self, features: Features
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Log mean ``(n, draws)`` before the walks' new variance, and that variance."""
        inputs = features[self.columns].to_numpy(np.float64)
        if np.isnan(inputs).any():
            raise ValueError("the inputs have gaps; fill them as the walk-forward does")
        z = (inputs - self.standardiser.center) / self.standardiser.scale
        post = self.posterior
        log_mean = post.intercept[None, :] + z @ post.coefficients.T
        pitcher, pitcher_var = self._effect(
            post.pitchers, features[PITCHER_COLUMN], features[SEASON_COLUMN]
        )
        opponent, opponent_var = self._effect(
            post.opponents, features[OPPONENT_COLUMN], features[SEASON_COLUMN]
        )
        return log_mean + pitcher + opponent, pitcher_var + opponent_var

    def predict(self, features: Features) -> Means:
        """Expected strikeouts per start: the mean over draws of ``exp(mean + variance / 2)``."""
        log_mean, variance = self._linear_predictor(features)
        expected: Means = np.exp(log_mean + 0.5 * variance).mean(axis=1)
        return expected

    def sampled_means(self, features: Features) -> NDArray[np.float64]:
        """One mean per start and draw, the walks' new steps and unseen effects drawn at random."""
        log_mean, variance = self._linear_predictor(features)
        noise = np.random.default_rng(self.seed).standard_normal(log_mean.shape)
        means: NDArray[np.float64] = np.exp(log_mean + np.sqrt(variance) * noise)
        return means

    def line_probabilities(self, features: Features, lines: object) -> LineProbabilities:
        """Over, under and push chances, mixing the negative binomial of every kept draw."""
        means = self.sampled_means(features)
        line = np.asarray(lines, dtype=np.float64)[:, None]
        chances = total_models.line_probabilities(means, self.posterior.size[None, :], line)
        return LineProbabilities(
            over=chances.over.mean(axis=1),
            under=chances.under.mean(axis=1),
            push=chances.push.mean(axis=1),
        )

    def global_summary(self) -> pd.DataFrame:
        """Mean and 90% interval of the pooling, drift and size parameters."""
        post = self.posterior
        draws = {
            "pitcher spread (tau_pitcher)": post.pitchers.first_sd,
            "pitcher drift per season": post.pitchers.drift_sd,
            "pitcher one-season deviation": post.pitchers.noise_sd,
            "opponent spread (tau_opponent)": post.opponents.first_sd,
            "opponent drift per season": post.opponents.drift_sd,
            "opponent one-season deviation": post.opponents.noise_sd,
            "negative-binomial size": post.size,
        }
        rows = {
            name: [values.mean(), *np.quantile(values, [0.05, 0.95])]
            for name, values in draws.items()
        }
        return pd.DataFrame.from_dict(rows, orient="index", columns=["mean", "5%", "95%"])

    def pitcher_effects(self) -> pd.DataFrame:
        """Each pitcher's latest fitted effect (posterior mean and spread) and seasons fitted."""
        table = self.posterior.pitchers.table
        frame = pd.DataFrame(
            {
                PITCHER_COLUMN: table.entity,
                SEASON_COLUMN: table.season,
                "effect": self.posterior.pitchers.effect.mean(axis=0),
                "sd": self.posterior.pitchers.effect.std(axis=0),
            }
        )
        seasons_fitted = frame.groupby(PITCHER_COLUMN)[SEASON_COLUMN].transform("count")
        return frame.assign(seasons_fitted=seasons_fitted).drop_duplicates(
            PITCHER_COLUMN, keep="last"
        )


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def _variable_extreme(tree: Any, largest: bool) -> float:
    """Largest (or smallest) value over every variable of an ArviZ diagnostic result."""
    dataset = getattr(tree, "dataset", tree)
    values = [
        float(np.nanmax(v.values) if largest else np.nanmin(v.values))
        for v in dataset.data_vars.values()
    ]
    return max(values) if largest else min(values)


def global_names(settings: BayesStrikeoutSettings) -> list[str]:
    """The parameters shared by every start in this configuration (the effects are per entity)."""
    names = ["a", "b", "phi"]
    for group, used in (
        ("pitcher", settings.pitcher_effect),
        ("opponent", settings.opponent_effect),
    ):
        if not used:
            continue
        names.append(f"tau_{group}")
        if settings.effect_form == "walk":
            names.append(f"drift_{group}")
        if settings.season_noise:
            names.append(f"noise_{group}")
    return names


def _diagnostics(
    idata: Any,
    settings: BayesStrikeoutSettings,
    through_season: int,
    starts: int,
    pitcher_seasons: int,
    seconds: float,
) -> FitDiagnostics:
    """r-hat, effective sample sizes and divergences of a finished sampling run."""
    divergent = idata.sample_stats.dataset["diverging"]
    names = global_names(settings)
    return FitDiagnostics(
        through_season=through_season,
        starts=starts,
        pitcher_seasons=pitcher_seasons,
        seconds=seconds,
        divergences=int(divergent.sum()),
        max_r_hat=_variable_extreme(az.rhat(idata), largest=True),
        min_ess_global=_variable_extreme(az.ess(idata, var_names=names), largest=False),
        min_ess_all=_variable_extreme(az.ess(idata), largest=False),
    )


def _kept(idata: Any, name: str, kept: int) -> NDArray[np.float64]:
    """The variable's draws as ``(kept, ...)``, evenly spaced over all chains."""
    variable = idata.posterior.dataset[name]
    flat = variable.stack(sample=("chain", "draw")).transpose("sample", ...).values
    chosen = np.linspace(0, flat.shape[0] - 1, min(kept, flat.shape[0])).astype(np.int64)
    result: NDArray[np.float64] = np.asarray(flat[chosen], dtype=np.float64)
    return result


def _grouping(
    idata: Any, name: str, table: EffectTable, kept: int, settings: BayesStrikeoutSettings
) -> Grouping:
    """One group's kept draws; a spread the configuration lacks is zero, a left-out group empty."""
    if not getattr(settings, f"{name}_effect"):
        zeros = np.zeros(kept)
        return Grouping(empty_table(), np.zeros((kept, 0)), zeros, zeros, zeros)
    drift = settings.effect_form == "walk"
    return Grouping(
        table=table,
        effect=_kept(idata, f"{name}_effect", kept),
        first_sd=_kept(idata, f"tau_{name}", kept),
        drift_sd=_kept(idata, f"drift_{name}", kept) if drift else np.zeros(kept),
        noise_sd=_kept(idata, f"noise_{name}", kept) if settings.season_noise else np.zeros(kept),
    )


def fit_bayes_strikeouts(
    features: Features,
    strikeouts: Totals,
    settings: BayesStrikeoutSettings = DEFAULT_SETTINGS,
) -> BayesMean:
    """Fit the hierarchical model to these starts.

    Args:
        features: The numeric inputs (any gaps already filled) plus the three
            :data:`KEY_COLUMNS`.
        strikeouts: The starts' strikeouts, aligned to ``features``.
        settings: Priors and sampler settings.

    Raises:
        ValueError: If a key column is missing, or an input has gaps.
    """
    missing = [column for column in KEY_COLUMNS if column not in features.columns]
    if missing:
        raise ValueError(f"the features need the key columns {missing}")
    columns = [column for column in features.columns if column not in KEY_COLUMNS]
    raw = features[columns].to_numpy(np.float64)
    if np.isnan(raw).any():
        raise ValueError("the inputs have gaps; fill them as the walk-forward does")
    center = raw.mean(axis=0)
    scale = np.where(raw.std(axis=0) > 0, raw.std(axis=0), 1.0)
    fit_seasons = np.sort(features[SEASON_COLUMN].unique()).astype(np.int64)
    seasons = features[SEASON_COLUMN]
    pitchers = effect_table(features[PITCHER_COLUMN], seasons, fit_seasons)
    opponents = effect_table(features[OPPONENT_COLUMN], seasons, fit_seasons)
    data = BayesData(
        inputs=(raw - center) / scale,
        strikeouts=strikeouts.to_numpy(np.int64),
        pitchers=pitchers,
        pitcher_row=rows_of(pitchers, features[PITCHER_COLUMN], seasons),
        opponents=opponents,
        opponent_row=rows_of(opponents, features[OPPONENT_COLUMN], seasons),
    )
    started = time.perf_counter()
    with strikeout_bayes_model(data, settings):
        idata = pm.sample(
            draws=settings.draws,
            tune=settings.tune,
            chains=settings.chains,
            cores=min(settings.chains, N_JOBS),
            target_accept=settings.target_accept,
            nuts_sampler=settings.sampler,
            random_seed=settings.seed,
            progressbar=False,
        )
    seconds = time.perf_counter() - started
    diagnostics = _diagnostics(
        idata, settings, int(fit_seasons.max()), len(raw), len(pitchers.entity), seconds
    )
    kept = settings.kept_draws
    posterior = Posterior(
        intercept=_kept(idata, "a", kept),
        coefficients=_kept(idata, "b", kept),
        size=_kept(idata, "phi", kept),
        pitchers=_grouping(idata, "pitcher", pitchers, kept, settings),
        opponents=_grouping(idata, "opponent", opponents, kept, settings),
    )
    logger.info(
        "bayes fit through %s: %d starts, %.0fs, r-hat %.3f, divergences %d",
        diagnostics.through_season,
        diagnostics.starts,
        seconds,
        diagnostics.max_r_hat,
        diagnostics.divergences,
    )
    return BayesMean(
        columns,
        Standardiser(center, scale),
        fit_seasons,
        posterior,
        diagnostics,
        settings.seed,
    )


# ---------------------------------------------------------------------------
# Walk-forward and the backtest
# ---------------------------------------------------------------------------
class BayesStrikeoutBuilder:
    """A :data:`~src.totals.total_models.TotalBuilder` that fits the hierarchical model.

    The fit and calibration slices are fitted together (the recent seasons matter most to the
    pitcher effects, and the posterior size replaces the recalibration); every fit's diagnostics
    are kept in :attr:`fits`, in the order the folds ran, and the latest fitted model in
    :attr:`last` (for its spreads and pitcher effects).
    """

    def __init__(self, settings: BayesStrikeoutSettings | None = None) -> None:
        """Remember the settings; ``fits`` starts empty."""
        self.settings = settings if settings is not None else DEFAULT_SETTINGS
        self.fits: list[FitDiagnostics] = []
        self.last: BayesMean | None = None

    def __call__(
        self, x_fit: Features, y_fit: Totals, x_cal: Features, y_cal: Totals
    ) -> TotalRunsModel:
        """Fit on both slices and wrap the model with its posterior-mean size."""
        model = fit_bayes_strikeouts(
            pd.concat([x_fit, x_cal], ignore_index=True),
            pd.concat([y_fit, y_cal], ignore_index=True),
            self.settings,
        )
        self.fits.append(model.diagnostics)
        self.last = model
        return TotalRunsModel(model, model.size)

    def diagnostics(self) -> pd.DataFrame:
        """One row per fit: seed, size, time and the chain checks."""
        return pd.DataFrame([fit.model_dump() | {"healthy": fit.healthy()} for fit in self.fits])


def bayes_inputs(frame: pd.DataFrame, columns: Sequence[str]) -> Features:
    """``columns`` plus the three key columns of a strikeout frame, ready for the builder.

    Raises:
        ValueError: If a numeric input is one of the key columns.
    """
    clash = [column for column in columns if column in KEY_COLUMNS]
    if clash:
        raise ValueError(f"{clash} are keys; they cannot also be numeric inputs")
    return frame[[*columns, *KEY_COLUMNS]]


def walk_forward_bayes(
    frame: pd.DataFrame,
    columns: Sequence[str],
    builder: BayesStrikeoutBuilder | None = None,
) -> pd.DataFrame:
    """:func:`~src.strikeouts.strikeout_models.walk_forward_strikeouts` with the Bayesian model."""
    return strikeout_models.walk_forward_strikeouts(
        bayes_inputs(frame, columns),
        frame[strikeout_features.STRIKEOUT_COLUMN],
        frame[SEASON_COLUMN],
        builder=builder if builder is not None else BayesStrikeoutBuilder(),
    )


def fitted_model(model: TotalRunsModel) -> BayesMean:
    """The :class:`BayesMean` inside a model built by :class:`BayesStrikeoutBuilder`.

    Raises:
        TypeError: If the model is some other kind.
    """
    inner = model.mean_model
    if not isinstance(inner, BayesMean):
        raise TypeError(f"expected a BayesMean, got {type(inner).__name__}")
    return inner


# ---------------------------------------------------------------------------
# Levels on top of another model's prediction
# ---------------------------------------------------------------------------
OFFSET_COLUMN: Final[str] = "log_preset_mean"
"""The single numeric input of the offset variant: the log of another model's expected count."""


def offset_inputs(frame: pd.DataFrame, preset: pd.DataFrame) -> Features:
    """The key columns plus the log of each start's expected count from another model.

    The variant keeps a stronger model's prediction (the 153-input preset) as the base and lets
    the pooled pitcher and team levels, a slope and an intercept correct it. ``preset`` is that
    model's walk-forward output: every start's mean came from a model fitted on earlier seasons
    only, so using it as a base for any start, training or test, adds no look-ahead. (Earlier
    seasons' means come from models with less data, so the fitted slope is a little too trusting
    of the base for the newest season.) Starts the preset did not predict, the first season
    among them, are left out.

    Args:
        frame: The strikeout frame the preset was run on.
        preset: Its walk-forward output (``mean`` per start, indexed like ``frame``).
    """
    ordered = preset.sort_index()
    features = frame.loc[ordered.index, list(KEY_COLUMNS)].copy()
    features[OFFSET_COLUMN] = np.log(ordered["mean"].to_numpy(np.float64))
    return features


def walk_forward_offset(
    frame: pd.DataFrame,
    preset: pd.DataFrame,
    builder: BayesStrikeoutBuilder | None = None,
) -> pd.DataFrame:
    """:func:`walk_forward_bayes` with the preset's prediction as the only numeric input.

    The first season the preset predicted is training-only, so the first test season is the
    next one (2018 for a preset that starts in 2017).
    """
    features = offset_inputs(frame, preset)
    return strikeout_models.walk_forward_strikeouts(
        features,
        frame.loc[features.index, strikeout_features.STRIKEOUT_COLUMN],
        frame.loc[features.index, SEASON_COLUMN],
        builder=builder if builder is not None else BayesStrikeoutBuilder(),
    )


# ---------------------------------------------------------------------------
# Comparing two walk-forwards
# ---------------------------------------------------------------------------
def season_comparison(
    frame: pd.DataFrame, candidate: pd.DataFrame, reference: pd.DataFrame
) -> pd.DataFrame:
    """Season-by-season scores of two walk-forwards over the same starts.

    Args:
        frame: The strikeout frame both were run on (for the targets and seasons).
        candidate: Walk-forward output of the model under test.
        reference: Walk-forward output of the model it is compared with.

    Returns:
        One row per season: both models' squared error and log score, the candidate's change
        in each (negative squared error or positive log score = better), and the training-mean
        baseline's squared error.
    """
    strikeouts, seasons = frame[strikeout_features.STRIKEOUT_COLUMN], frame[SEASON_COLUMN]
    new = strikeout_models.strikeout_season_table(candidate, strikeouts, seasons)
    old = strikeout_models.strikeout_season_table(reference, strikeouts, seasons)
    return pd.DataFrame(
        {
            "reference_mse": old["mse"],
            "candidate_mse": new["mse"],
            "mse_change": new["mse"] - old["mse"],
            "reference_log_score": old["log_score"],
            "candidate_log_score": new["log_score"],
            "log_score_change": new["log_score"] - old["log_score"],
            "baseline_mse": new["baseline_mse"],
        }
    )


def paired_periods(
    frame: pd.DataFrame,
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    last_choice_season: int = strikeout_models.SELECTION_LAST_SEASON,
) -> dict[str, PairedBrierComparison]:
    """Squared-error change of the candidate, paired by start, for the choosing and confirming seasons.

    Choices are read off the seasons up to ``last_choice_season``; the later seasons only confirm
    them (README §4). Each period's interval resamples whole calendar days.

    Returns:
        ``{"2017-2021": ..., "2022-2026": ...}`` (the seasons present), each the candidate minus
        the reference squared error: negative means the candidate's expected counts are closer.
    """
    shared = candidate.index.intersection(reference.index)
    seasons = frame.loc[shared, SEASON_COLUMN]
    result: dict[str, PairedBrierComparison] = {}
    for in_period in (seasons <= last_choice_season, seasons > last_choice_season):
        rows = shared[in_period.to_numpy()]
        if len(rows) == 0:
            continue
        label = f"{int(seasons[rows].min())}-{int(seasons[rows].max())}"
        result[label] = strikeout_models.paired_squared_error_difference(
            frame.loc[rows, strikeout_features.STRIKEOUT_COLUMN],
            reference.loc[rows, "mean"],
            candidate.loc[rows, "mean"],
            frame.loc[rows, "local_date"],
            seasons[rows],
        )
    return result


MARKET_FIRST_SEASON: Final[int] = 2024
"""The Odds API pitcher props start here (README §3)."""


def over_brier(
    frame: pd.DataFrame,
    walk_forward: pd.DataFrame,
    closes: pd.DataFrame,
    first_season: int = MARKET_FIRST_SEASON,
) -> dict[str, float]:
    """Brier score of the over chance against the market's no-vig chance, on the same starts.

    Each start's over chance comes from a negative binomial at the walk-forward mean and size,
    at the consensus closing line; pushes are set aside. Lower is better.

    Args:
        frame: The strikeout frame the walk-forward was run on.
        walk_forward: Its output (``mean`` and ``size`` per start).
        closes: :func:`~src.strikeouts.strikeout_backtest.load_strikeout_closes`.
        first_season: Earliest season to score (before it there are no closing lines).

    Returns:
        ``starts`` (decided starts scored), ``model`` and ``market`` Brier scores.
    """
    keys = [strikeout_features.GAME_ID_COLUMN, strikeout_features.PITCHER_COLUMN]
    rows = walk_forward.index[frame.loc[walk_forward.index, SEASON_COLUMN] >= first_season]
    predictions = frame.loc[rows, keys].assign(
        mean=walk_forward.loc[rows, "mean"].to_numpy(),
        size=walk_forward.loc[rows, "size"].to_numpy(),
    )
    starts = strikeout_backtest.strikeout_bettable_starts(
        predictions, closes, frame[[*keys, strikeout_features.STRIKEOUT_COLUMN]]
    )
    decided = starts[starts["result"] != "push"]
    over = (decided["result"] == "over").astype(np.float64)
    return {
        "starts": float(len(decided)),
        "model": float(((decided["p_over_decided"] - over) ** 2).mean()),
        "market": float(((decided["k_close_over_prob_novig"] - over) ** 2).mean()),
    }
