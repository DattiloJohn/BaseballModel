"""Pre-registered model experiments with experiment tracking in the warehouse.

In plain words: tests ideas fairly. Each one is written down first, compared with the current model
on the same games, and the result is kept.

Every experiment is a named, configured model scored by the same protocol against its
suite's baseline, so results are comparable and reproducible:

* **Walk-forward** out-of-sample predictions (:func:`src.modeling.run_models.walk_forward_predictions`):
  each season is predicted by a model fitted on earlier seasons only.
* **Scored** on June–September games (:data:`ValidationProtocol.scored_months`) that both
  the candidate and the baseline predict.
* **Chosen on 2017-2021, confirmed on 2022-2026** (ends at ``CONFIRMATION_LAST_SEASON``). The adoption rule
  (:meth:`src.modeling.calibration_metrics.PairedBrierComparison.meets_adoption_rule`, or for the
  Elo-anchored feature suites since 2026-11-17 :data:`ELO_ANCHORED_RULE`) must hold
  in *both* periods; the confirmation period never informs a choice.
* **Metrics:** Brier (primary), log loss, ROC AUC, accuracy at
  :data:`src.modeling.run_models.DECISION_THRESHOLD`, the calibration line, and the paired Brier
  difference against the baseline with a date-block bootstrap interval.

Two suites exist:

``compact``
    The Elo-anchored model (:mod:`src.modeling.elo_model`): regularisation, the Brier training
    objective, recency weighting, spline and interaction terms, and LightGBM on the same
    inputs.
``market``
    The consensus no-vig opening line (2021 on) alone, as an input of the Elo-anchored
    model, or as its prior (a fixed offset the features adjust). Scored on games with an
    opening line and chosen on 2022-2023, confirmed on 2024-2025 (:data:`MARKET_PROTOCOL`).
``v2``
    The V2 walk-forward booster ensemble: the ``stumps`` (default), ``shallow`` and ``deep``
    booster presets, smaller minimum leaves, and all-months training.
``weather_compact`` / ``weather_v2``
    Game-time weather (:mod:`src.features.weather`) added to the Elo-anchored model / the V2
    ensemble: the temperature and wind category indicators alone, with the matchup-power
    interactions, with the Elo interactions, and with both.
``umpire_compact`` / ``umpire_v2``
    The plate umpire's tendency (:mod:`src.features.umpire`) added to the same two models: the five
    category indicators, the single pitcher-friendly flag, the border-pitcher terms (umpire
    score, starters' border-share gap and their product), and categories with the
    border-pitcher terms.

``bullpen_compact`` / ``bullpen_v2``
    Bullpen availability (:mod:`src.players.bullpen_availability`) added to the same two models: how
    rested the relievers on hand are, the quality of everyone on hand, the quality of the
    rested ones, and all three together.
``platoon_compact`` / ``platoon_v2``
    Same- and opposite-hand splits (:mod:`src.players.platoon_splits`) added to the same two models:
    hitters with the platoon advantage, the shrunk split projection against the opposing starter,
    the neutral / platoon / reverse groups, groups with the projection, and everything.
``platoon_fix_compact`` / ``platoon_fix_v2``
    Corrected definitions (:mod:`src.players.platoon_corrected`) *in place of* the platoon inputs
    the models already read: the same columns, at the same positions, with new values (as-of
    starter hand; career splits shrunk toward the league gap; the starter's shrunk splits).
``defense_compact`` / ``defense_v2``
    Catcher framing and team defence (:mod:`src.players.defense`) added to the same two models:
    the starting catcher's framing, tonight's fielders' outs above expected, the team's own
    defence, framing with the fielders, and all three.

``offset`` / ``offset_v2``
    Elo's log-odds as a fixed offset (:mod:`src.modeling.offset_models`): in the Elo-anchored
    logistic (coefficient 1, or fitted without penalty), and under the booster ensemble, on the
    compact inputs and on V2's; ``offset_v2`` compares the latter with V2 itself. 2025 and 2026
    are never predicted.

Each weather, umpire, player and bullpen suite tests a :class:`FeatureFamily`: its baseline is
the same model on the same frame with every column of the family removed.

Results go to ``meta.model_experiments`` (one row per experiment and period) with the
code version, seed, protocol and configuration.

CLI
---
    python -m src.modeling.model_experiments --suite compact           # run and print
    python -m src.modeling.model_experiments --suite v2 --record       # also record in the warehouse
    python -m src.modeling.model_experiments --suite weather_compact   # weather in the Elo-anchored model
    python -m src.modeling.model_experiments --suite bullpen_v2        # bullpen availability in V2
    python -m src.modeling.model_experiments --suite platoon_v2        # platoon splits in V2
    python -m src.modeling.model_experiments --suite platoon_fix_v2    # corrected platoon inputs
    python -m src.modeling.model_experiments --suite defense_v2        # framing and defence in V2
    python -m src.modeling.model_experiments --suite offset            # Elo log-odds as a fixed offset
    python -m src.modeling.model_experiments --suite park_compact --selection-only  # a Phase 5 bundle
    python -m src.modeling.model_experiments --history                 # recorded experiments
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime
from functools import partial
from types import MappingProxyType
from typing import Any, Final, Literal, NamedTuple, TypeAlias, get_args

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.special import expit, ndtri
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

from src.core.config import PROJECT_ROOT
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.features import feature_sets
from src.features.datapoint_common import load_family_columns
from src.features.datapoint_registry import load_specs
from src.modeling import club_prior, comps, elo_model, opener_elo, rapm
from src.modeling.bundles.suites import (
    BUNDLE_COLUMNS,
    BUNDLE_SUITES,
    BundleSuite,
    bundle_table,
    noise_names,
)
from src.modeling.calibration_metrics import (
    PairedBrierComparison,
    calibration_slope_intercept,
    calibration_summary,
    paired_brier_difference,
)
from src.modeling.offset_models import OffsetLogistic, ResidualBooster, offset_boosters
from src.modeling.post_calibrators import BetaCalibrated, VennAbersCalibrated
from src.modeling.probability_objectives import BrierLightGBMClassifier, BrierLogisticRegression
from src.modeling.rating_inputs import RATING_SETTINGS, rating_table
from src.modeling.refit_models import choose_by_earlier_seasons, refit_predictions
from src.modeling.run_models import (
    DECISION_THRESHOLD,
    N_JOBS,
    SEED,
    SHALLOW_CAPACITY,
    STUMP_CAPACITY,
    BoosterCapacity,
    EnsembleCapacity,
    EstimatorBuilder,
    ProbabilityEnsemble,
    ProbabilityModel,
    build_calibrated_ensemble,
    default_ensemble_estimators,
    shallow_ensemble_estimators,
    walk_forward_predictions,
)
from src.pitch_metrics import swing_timing
from src.players import bullpen_availability, defense, platoon_corrected, platoon_splits
from src.warehouse.warehouse import EARLY_SEASON_MONTHS, connect

Suite: TypeAlias = Literal[
    "compact",
    "v2",
    "market",
    "weather_compact",
    "weather_v2",
    "umpire_compact",
    "umpire_v2",
    "player_v2",
    "bullpen_compact",
    "bullpen_v2",
    "swing_compact",
    "swing_v2",
    "platoon_compact",
    "platoon_v2",
    "platoon_fix_compact",
    "platoon_fix_v2",
    "defense_compact",
    "defense_v2",
    "offset",
    "offset_v2",
    "in_season",
    "online",
    "residual_booster",
    "penalty",
    "calibrators",
    "pi_ratings",
    "dixon_coles",
    "gas",
    "segment_elo",
    "starter_gas",
    "state_space",
    "rating_stack",
    "dma",
    "openers",
    "club_debut_compact",
    "rapm_compact",
    "comps_compact",
    "starter_splits_compact",
    "starter_talent_compact",
    "starter_change_compact",
    "lineup_use_compact",
    "hitter_talent_compact",
    "matchup_compact",
    "bullpen_more_compact",
    "calendar_compact",
    "park_compact",
    "people_compact",
]
Period: TypeAlias = Literal["selection", "confirmation"]
ALL_PERIODS: Final[tuple[Period, ...]] = ("selection", "confirmation")
ParameterValue: TypeAlias = float | int | str | bool | None

SEASON_HELPER: Final[str] = "_training_season"
"""Column the compact suite appends so builders can weight rows by season; dropped before fitting."""
COMPACT_LIGHTGBM_PARAMETERS: Final[dict[str, Any]] = {
    "n_estimators": 400, "learning_rate": 0.02, "num_leaves": 7, "min_child_samples": 200,
    "reg_lambda": 50.0, "subsample": 0.7, "subsample_freq": 1, "colsample_bytree": 0.8,
    "random_state": SEED, "n_jobs": 1, "verbose": -1,
}  # fmt: skip
"""Shallow LightGBM for the 13 compact inputs (single-threaded, so fits are deterministic)."""
SPLINE_FEATURES: Final[tuple[str, ...]] = (elo_model.ELO_LOGIT, "strength_rd_pg_diff")


CONFIRMATION_LAST_SEASON: Final[int] = 2026
"""The last season of the confirmation period. Until 2026-10-11 the period had no end, so it grew
with the warehouse: experiments recorded before the 2026 season was ingested (2026-10-09) were
confirmed on 2022-2025, and those recorded since on 2022-2026. Each row of
``meta.model_experiments`` stores its own protocol and game count. The market suite stops at 2025,
as its opening lines are documented to be confirmed on 2024-2025."""


class AdoptionRule(BaseModel):
    """When a period's paired comparison counts as a win (it must hold in both periods).

    ``pre_registered``: the bootstrap interval excludes 0, or nearly every season improves by
    at least 0.0003 (:meth:`PairedBrierComparison.meets_adoption_rule`). ``calibrated_two_stage``
    (2026-11-17, the Elo-anchored feature suites): a one-sided test at ``alpha`` in each period
    on z = difference / standard error, the error inflated by the spread of z the power
    calculator measured under pure noise for that model and period (README §9 item 31). Each
    period is still tested on its own, so 2022-2026 never informs the choice.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    kind: Literal["pre_registered", "calibrated_two_stage"] = "pre_registered"
    alpha: float = 0.10
    spreads: dict[Period, float] = {}
    """Measured noise spread of z per period (1 where absent; never below 1)."""

    def holds(self, comparison: PairedBrierComparison, period: Period) -> bool:
        """Whether ``comparison`` (one period's) passes this rule."""
        if self.kind == "pre_registered":
            return comparison.meets_adoption_rule()
        spread = max(1.0, self.spreads.get(period, 1.0))
        return comparison.z_score(spread) < float(norm.ppf(self.alpha))


ELO_ANCHORED_RULE: Final[AdoptionRule] = AdoptionRule(
    kind="calibrated_two_stage", alpha=0.10, spreads={"selection": 1.0, "confirmation": 1.03}
)
"""The Elo-anchored logistic's rule: z spread under noise 0.86 (taken as 1) and 1.03 (robust,
200 noise replicates, 2026-11-17). Adopts a 0.0009 Brier gain with 80% power, against 0.0014."""


class ValidationProtocol(BaseModel):
    """How every experiment is scored."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    adoption_rule: AdoptionRule = AdoptionRule()

    selection_first_season: int = 2017
    selection_last_season: int = GRADER_LAST_TRAINING_SEASON
    confirmation_first_season: int = GRADER_LAST_TRAINING_SEASON + 1
    confirmation_last_season: int = CONFIRMATION_LAST_SEASON
    """Fixed in the protocol, like the other periods: a season ingested later is not scored
    until this is raised deliberately, so no new season enters a comparison by accident."""
    scored_months: tuple[int, ...] = elo_model.SCORED_MONTHS

    def period_of(self, seasons: pd.Series[int]) -> pd.Series[str]:
        """``selection`` / ``confirmation`` / ``""`` (unscored) for each season."""
        selection = seasons.between(self.selection_first_season, self.selection_last_season)
        confirmation = seasons.between(
            self.confirmation_first_season, self.confirmation_last_season
        )
        periods: pd.Series[str] = pd.Series(
            np.select([selection, confirmation], ["selection", "confirmation"], ""),
            index=seasons.index,
        )
        return periods


PROTOCOL: Final[ValidationProtocol] = ValidationProtocol()
MARKET_PROTOCOL: Final[ValidationProtocol] = ValidationProtocol(
    selection_first_season=2022,
    selection_last_season=2023,
    confirmation_first_season=2024,
    confirmation_last_season=2025,
)
"""Opening lines start in 2021, so the first walk-forward season with a trained market model
is 2022: choose on 2022-2023, confirm on 2024-2025."""
ELO_ANCHORED_PROTOCOL: Final[ValidationProtocol] = ValidationProtocol(
    adoption_rule=ELO_ANCHORED_RULE
)
"""The feature suites of the Elo-anchored logistic (``*_compact``) since 2026-11-17. The
``compact`` suite keeps the pre-registered rule: its candidates are other model structures
(LightGBM, splines), whose noise spread was not measured."""
SEALED_LAST_SEASON: Final[int] = 2024
"""2025 and 2026 are kept for a final check: new suites confirm on 2022-2024, and ``run_suite``
cuts the data to the protocol's last season, so the sealed games are never predicted."""
SEALED_PROTOCOL: Final[ValidationProtocol] = ValidationProtocol(
    confirmation_last_season=SEALED_LAST_SEASON
)
"""For new suites under the pre-registered rule (model structure and ratings)."""
SEALED_ELO_ANCHORED_PROTOCOL: Final[ValidationProtocol] = ValidationProtocol(
    adoption_rule=ELO_ANCHORED_RULE, confirmation_last_season=SEALED_LAST_SEASON
)
"""For new ``*_compact`` feature suites. The rule's noise spreads (1.0, 1.03) were measured on
2022-2026; on 2022-2024 they came out at or below that (power re-measure of 2026-12-12)."""
OFFSET_PROTOCOL: Final[ValidationProtocol] = SEALED_PROTOCOL
"""The offset suites (model structure)."""
SUITE_PROTOCOLS: Final[dict[Suite, ValidationProtocol]] = {
    "in_season": SEALED_PROTOCOL,
    "online": SEALED_PROTOCOL,
    "residual_booster": SEALED_PROTOCOL,
    "penalty": SEALED_PROTOCOL,
    "calibrators": SEALED_PROTOCOL,
    "pi_ratings": SEALED_PROTOCOL,
    "dixon_coles": SEALED_PROTOCOL,
    "gas": SEALED_PROTOCOL,
    "segment_elo": SEALED_PROTOCOL,
    "starter_gas": SEALED_PROTOCOL,
    "state_space": SEALED_PROTOCOL,
    "rating_stack": SEALED_PROTOCOL,
    "dma": SEALED_PROTOCOL,
    "openers": SEALED_PROTOCOL,
    "club_debut_compact": SEALED_ELO_ANCHORED_PROTOCOL,
    "rapm_compact": SEALED_ELO_ANCHORED_PROTOCOL,
    "comps_compact": SEALED_ELO_ANCHORED_PROTOCOL,
    **{suite: SEALED_ELO_ANCHORED_PROTOCOL for suite in BUNDLE_SUITES},
    "offset": OFFSET_PROTOCOL,
    "offset_v2": OFFSET_PROTOCOL,
    "compact": PROTOCOL,
    "v2": PROTOCOL,
    "market": MARKET_PROTOCOL,
    "weather_compact": ELO_ANCHORED_PROTOCOL,
    "weather_v2": PROTOCOL,
    "umpire_compact": ELO_ANCHORED_PROTOCOL,
    "umpire_v2": PROTOCOL,
    "player_v2": PROTOCOL,
    "bullpen_compact": ELO_ANCHORED_PROTOCOL,
    "bullpen_v2": PROTOCOL,
    "swing_compact": ELO_ANCHORED_PROTOCOL,
    "swing_v2": PROTOCOL,
    "platoon_compact": ELO_ANCHORED_PROTOCOL,
    "platoon_v2": PROTOCOL,
    "platoon_fix_compact": ELO_ANCHORED_PROTOCOL,
    "platoon_fix_v2": PROTOCOL,
    "defense_compact": ELO_ANCHORED_PROTOCOL,
    "defense_v2": PROTOCOL,
}
MIN_MARKET_TRAINING_GAMES: Final[int] = 500
"""A market model trains only once this many earlier games have an opening line."""


class ExperimentSpec(BaseModel):
    """One named, configured experiment."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    suite: Suite
    description: str
    parameters: dict[str, ParameterValue]


class PeriodResult(BaseModel):
    """An experiment's scores over one period, and its difference from the baseline."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games: int
    brier: float
    log_loss: float
    roc_auc: float
    accuracy: float
    calibration_slope: float
    calibration_intercept: float
    reliability: float
    """Murphy decomposition over ten quantile bins: miscalibration (lower is better) and
    how far the bins spread from the base rate (higher is better)."""
    resolution: float
    brier_difference: float
    """Candidate − baseline Brier on identical games (0 for the baseline itself)."""
    ci_low: float
    ci_high: float
    seasons_improved: int
    seasons: int
    meets_rule: bool


class ExperimentResult(BaseModel):
    """A scored experiment, ready to record."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    experiment_id: str
    run_at: datetime
    code_version: str
    spec: ExperimentSpec
    baseline: str
    seed: int
    protocol: ValidationProtocol
    periods: dict[Period, PeriodResult]

    @property
    def adopted(self) -> bool:
        """The rule holds on both the selection and the confirmation period."""
        both = set(self.periods) == set(ALL_PERIODS)
        return both and all(result.meets_rule for result in self.periods.values())


class ExperimentData(NamedTuple):
    """What a suite models: aligned features, labels, seasons, dates and game ids."""

    features: pd.DataFrame
    labels: pd.Series[int]
    seasons: pd.Series[int]
    dates: pd.Series[pd.Timestamp]
    game_ids: pd.Series[int]


# ---------------------------------------------------------------------------
# Compact-suite builders
# ---------------------------------------------------------------------------
BOOKKEEPING_COLUMNS: Final[tuple[str, ...]] = (
    SEASON_HELPER,
    elo_model.OPEN_LOGIT,
    elo_model.HAS_OPEN,
)
"""Columns carried for weighting or the market suite, never inputs of the compact models."""


def without_bookkeeping(features: pd.DataFrame) -> pd.DataFrame:
    """``features`` minus whichever :data:`BOOKKEEPING_COLUMNS` it has."""
    return features.drop(columns=[c for c in BOOKKEEPING_COLUMNS if c in features.columns])


class WithoutBookkeeping:
    """A fitted model that never sees :data:`BOOKKEEPING_COLUMNS` when predicting."""

    def __init__(self, model: ProbabilityModel) -> None:
        """Wrap a model fitted without the bookkeeping columns."""
        self.model = model

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """The wrapped model's probabilities for ``features`` minus the bookkeeping columns."""
        probabilities: NDArray[np.float64] = self.model.predict_proba(without_bookkeeping(features))
        return probabilities


def season_weights(
    seasons: NDArray[np.int64], half_life: float | None
) -> NDArray[np.float64] | None:
    """``0.5 ** ((latest - season) / half_life)``; ``None`` weights every row equally."""
    if half_life is None:
        return None
    weights: NDArray[np.float64] = np.power(0.5, (seasons.max() - seasons) / half_life)
    return weights


def compact_builder(
    make_model: Callable[[], Pipeline], half_life: float | None = None
) -> EstimatorBuilder:
    """A walk-forward builder fitting ``make_model()`` on the fit and calibration rows together.

    Like :func:`src.modeling.elo_model.compact_logistic`, the calibration slice is folded back
    into the fit (a logistic model needs no separate calibration). With ``half_life``,
    rows are weighted by season recency.
    """

    def build(
        x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
    ) -> ProbabilityModel:
        features = pd.concat([x_fit, x_cal])
        labels = pd.concat([pd.Series(np.asarray(y_fit)), pd.Series(np.asarray(y_cal))])
        seasons = features[SEASON_HELPER].to_numpy()
        model = make_model()
        weights = season_weights(seasons, half_life)
        final_step = model.steps[-1][0]
        fit_arguments = {} if weights is None else {f"{final_step}__sample_weight": weights}
        model.fit(without_bookkeeping(features), labels, **fit_arguments)
        return WithoutBookkeeping(model)

    return build


def logistic_model(inverse_regularization: float) -> Callable[[], Pipeline]:
    """Standardised L2 logistic regression (the production compact model at C = 0.01)."""
    return lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=inverse_regularization, max_iter=2000)
    )


RIDGE_STRENGTHS: Final[tuple[float, ...]] = tuple(float(value) for value in np.logspace(0, 5, 11))
"""Ridge strengths tried in each training set; the best by leave-one-out error is used."""
RIDGE_PROBABILITY_FLOOR: Final[float] = 0.01
"""A linear model of the 0/1 label can stray outside (0, 1); its output is kept this far inside."""


class LinearProbability:
    """A fitted linear model of the 0/1 home-win label, read as a probability."""

    def __init__(self, model: Pipeline) -> None:
        """Wrap ``model``, whose ``predict`` returns the fitted value of the home-win label."""
        self.model = model

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """Probabilities of (away win, home win), inside :data:`RIDGE_PROBABILITY_FLOOR`."""
        home = np.clip(
            np.asarray(self.model.predict(features), dtype=np.float64),
            RIDGE_PROBABILITY_FLOOR,
            1 - RIDGE_PROBABILITY_FLOOR,
        )
        return np.column_stack([1 - home, home])


def ridge_builder() -> EstimatorBuilder:
    """A walk-forward builder fitting a standardised ridge regression of the label.

    Like :func:`compact_builder`, the calibration slice is folded back into the fit: the
    model is linear in the inputs and its strength is chosen inside the training rows, so
    nothing is left to calibrate.
    """

    def build(
        x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
    ) -> ProbabilityModel:
        features = pd.concat([x_fit, x_cal])
        labels = np.concatenate([np.asarray(y_fit, dtype=float), np.asarray(y_cal, dtype=float)])
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_STRENGTHS))
        model.fit(features, labels)
        return LinearProbability(model)

    return build


def brier_logistic_model(l2_strength: float) -> Callable[[], Pipeline]:
    """Standardised linear-logistic model fitted on the Brier score."""
    return lambda: make_pipeline(StandardScaler(), BrierLogisticRegression(l2_strength=l2_strength))


def spline_model(inverse_regularization: float, knots: int = 5) -> Callable[[], Pipeline]:
    """Cubic splines on :data:`SPLINE_FEATURES` (a GAM-style additive curve), linear otherwise."""
    linear = [feature for feature in elo_model.COMPACT_FEATURES if feature not in SPLINE_FEATURES]
    return lambda: make_pipeline(
        ColumnTransformer(
            [
                ("splines", make_pipeline(StandardScaler(), SplineTransformer(n_knots=knots)), list(SPLINE_FEATURES)),
                ("linear", StandardScaler(), linear),
            ]
        ),
        StandardScaler(),
        LogisticRegression(C=inverse_regularization, max_iter=3000),
    )  # fmt: skip


def interaction_model(inverse_regularization: float) -> Callable[[], Pipeline]:
    """Every pairwise product of the standardised inputs, strongly regularised."""
    return lambda: make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        StandardScaler(),
        LogisticRegression(C=inverse_regularization, max_iter=3000),
    )


def lightgbm_model(brier_objective: bool) -> Callable[[], Pipeline]:
    """Shallow LightGBM on the compact inputs, boosted on log loss or on the Brier score."""
    from lightgbm import LGBMClassifier

    def make() -> Pipeline:
        estimator = (
            BrierLightGBMClassifier(**COMPACT_LIGHTGBM_PARAMETERS)
            if brier_objective
            else LGBMClassifier(objective="binary", **COMPACT_LIGHTGBM_PARAMETERS)
        )
        return Pipeline([("model", estimator)])

    return make


# ---------------------------------------------------------------------------
# Market-suite builders
# ---------------------------------------------------------------------------
MarketUse: TypeAlias = Literal["alone", "feature", "prior"]


class MarketModel:
    """Predicts only games with an opening line; ``NaN`` for the rest.

    ``alone`` returns the no-vig opening line itself; ``feature`` and ``prior`` wrap a model
    fitted on games with a line (``None`` when too few earlier games had one).
    """

    def __init__(self, use: MarketUse, model: ProbabilityModel | None) -> None:
        """Store how the opening line is used and the fitted model, if any."""
        self.use = use
        self.model = model

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """``(n, 2)`` probabilities, ``NaN`` where there is no opening line or no model."""
        with_line = features[elo_model.HAS_OPEN].to_numpy() == 1
        if self.use == "alone":
            home = expit(features[elo_model.OPEN_LOGIT].to_numpy(dtype=float))
        elif self.model is None:
            home = np.full(len(features), np.nan)
        else:
            home = self.model.predict_proba(_market_inputs(features, self.use))[:, 1]
        home = np.where(with_line, home, np.nan)
        probabilities: NDArray[np.float64] = np.column_stack([1 - home, home])
        return probabilities


def _market_inputs(features: pd.DataFrame, use: MarketUse) -> pd.DataFrame:
    """The columns a market model sees: the prior model needs the line and its flag."""
    dropped = [SEASON_HELPER] if use == "prior" else [SEASON_HELPER, elo_model.HAS_OPEN]
    return features.drop(columns=dropped)


def market_builder(use: MarketUse, inverse_regularization: float = 0.01) -> EstimatorBuilder:
    """A walk-forward builder using the opening line alone, as a feature, or as a prior.

    ``feature`` adds the line's log-odds to the compact inputs (a learned weight);
    ``prior`` uses it as a fixed offset (:class:`src.modeling.elo_model.MarketPriorLogistic`). Both
    fit on the earlier games that have a line, fit and calibration rows together.
    """

    def build(
        x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
    ) -> ProbabilityModel:
        features = pd.concat([x_fit, x_cal])
        labels = pd.concat([pd.Series(np.asarray(y_fit)), pd.Series(np.asarray(y_cal))])
        with_line = (features[elo_model.HAS_OPEN] == 1).to_numpy()
        if use == "alone" or with_line.sum() < MIN_MARKET_TRAINING_GAMES:
            return MarketModel(use, None)
        rows, outcomes = _market_inputs(features[with_line], use), labels[with_line]
        model: ProbabilityModel
        if use == "prior":
            model = elo_model.MarketPriorLogistic(inverse_regularization).fit(rows, outcomes)
        else:
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=inverse_regularization, max_iter=2000)
            ).fit(rows, outcomes)
        return MarketModel(use, model)

    return build


# ---------------------------------------------------------------------------
# V2-suite builders
# ---------------------------------------------------------------------------
def ensemble_builder(
    capacity: EnsembleCapacity, booster: BoosterCapacity | None = None
) -> EstimatorBuilder:
    """The walk-forward booster ensemble: a preset, or the ``shallow`` boosters resized by ``booster``."""

    def build(
        x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
    ) -> ProbabilityModel:
        estimators = (
            default_ensemble_estimators(capacity)
            if booster is None
            else shallow_ensemble_estimators(booster)
        )
        return build_calibrated_ensemble(x_fit, y_fit, x_cal, y_cal, estimators)

    return build


# ---------------------------------------------------------------------------
# Feature-family suites (weather, umpire, player, bullpen)
# ---------------------------------------------------------------------------
Variant: TypeAlias = tuple[str, str, tuple[str, ...]]
"""A pre-registered experiment: name, description and the column groups it keeps."""


class FeatureFamily(NamedTuple):
    """A block of optional columns, tested as pre-registered variants of one model."""

    name: str
    """Parameter key recorded with each experiment, e.g. ``weather``."""
    group_columns: dict[str, tuple[str, ...]]
    variants: tuple[Variant, ...]
    """The first keeps no group: the baseline."""
    replaces: Mapping[str, str] = MappingProxyType({})
    """Replacement family: each of its columns -> the model column whose values it takes. A kept
    group's columns are copied over those columns (same name and position) and then dropped, so
    the model sees the baseline's columns with new values. Empty: the columns are added."""

    @property
    def columns(self) -> tuple[str, ...]:
        """Every column of the family, in group order (what its suites load)."""
        return tuple(column for columns in self.group_columns.values() for column in columns)


WEATHER_FAMILY: Final[FeatureFamily] = FeatureFamily(
    name="weather",
    group_columns=dict(feature_sets.WEATHER_GROUP_COLUMNS.items()),
    variants=(
        ("no weather", "the same model without weather (baseline)", ()),
        ("weather categories", "temperature and wind category indicators", ("indicators",)),
        (
            "weather categories + power",
            "indicators, the matchup power gap and indicator x power gap",
            ("indicators", "power"),
        ),
        (
            "weather categories + Elo",
            "indicators and indicator x Elo log-odds",
            ("indicators", "favorite"),
        ),
        (
            "weather categories + power + Elo",
            "indicators with both sets of interactions",
            ("indicators", "power", "favorite"),
        ),
    ),
)
UMPIRE_FAMILY: Final[FeatureFamily] = FeatureFamily(
    name="umpire",
    group_columns=dict(feature_sets.UMPIRE_GROUP_COLUMNS.items()),
    variants=(
        ("no umpire", "the same model without umpire columns (baseline)", ()),
        ("umpire categories", "the five plate-umpire category indicators", ("categories",)),
        (
            "pitcher-friendly umpire flag",
            "one 0/1 column: the umpire's pre-game score is +0.5 or more",
            ("flag",),
        ),
        (
            "umpire border pitchers",
            "umpire score, starters' border-share gap and score x gap",
            ("border",),
        ),
        (
            "umpire categories + border pitchers",
            "the category indicators plus the border-pitcher terms",
            ("categories", "border"),
        ),
    ),
)
PLAYER_FAMILY: Final[FeatureFamily] = FeatureFamily(
    name="player",
    group_columns=dict(feature_sets.PLAYER_GROUP_COLUMNS.items()),
    variants=(
        ("no player features", "the V2 baseline without player-level columns (baseline)", ()),
        (
            "batter expected",
            "each batting slot's xwOBA (empirical Bayes and last 30 games) and xBA",
            ("batter_expected",),
        ),
        (
            "batter plate discipline",
            "slot K%, BB%, chase, Z-swing and whiff rates (empirical Bayes)",
            ("batter_discipline",),
        ),
        (
            "batter contact",
            "slot barrel, hard-hit, exit velocity, sweet-spot and pull-air rates (empirical Bayes)",
            ("batter_contact",),
        ),
        (
            "batter decision",
            "slot Swing Decision+, Chase, Two-Strike and Take Quality+ (season to date)",
            ("batter_decision",),
        ),
        (
            "batter slots",
            "every batter group except the platoon matchup",
            ("batter_expected", "batter_discipline", "batter_contact", "batter_decision"),
        ),
        (
            "starter extension",
            "starter K%, BB%, K-BB%, innings per start, Stuff-prior rates, "
            "last-10-start FIP and xwOBA allowed, barrels allowed",
            ("starter_rates", "starter_stuff", "starter_recent", "starter_contact"),
        ),
        (
            "batter slots and starter extension",
            "the batter slots and the starter extension together",
            (
                "batter_expected",
                "batter_discipline",
                "batter_contact",
                "batter_decision",
                "starter_rates",
                "starter_stuff",
                "starter_recent",
                "starter_contact",
            ),
        ),
        (
            "slot matchup",
            "each hitter's split against the opposing starter's hand (empirical Bayes)",
            ("batter_matchup",),
        ),
        (
            "everything",
            "batter slots, the platoon matchup and the starter extension",
            (
                "batter_expected",
                "batter_discipline",
                "batter_contact",
                "batter_decision",
                "batter_matchup",
                "starter_rates",
                "starter_stuff",
                "starter_recent",
                "starter_contact",
            ),
        ),
    ),
)
BULLPEN_FAMILY: Final[FeatureFamily] = FeatureFamily(
    name="bullpen",
    group_columns=dict(feature_sets.BULLPEN_GROUP_COLUMNS.items()),
    variants=(
        ("no bullpen availability", "the same model without the columns (baseline)", ()),
        (
            "bullpen rest",
            "share of the bullpen's usual work that is rested, and relief pitches in three days",
            ("rest",),
        ),
        (
            "bullpen roster quality",
            "expected wOBA allowed of the relievers on hand, weighted by their recent work",
            ("roster",),
        ),
        (
            "bullpen available quality",
            "the same weighted again by availability, and its gap to everyone on hand",
            ("available",),
        ),
        (
            "bullpen availability: everything",
            "rest, roster quality and available quality together",
            ("rest", "roster", "available"),
        ),
    ),
)
SWING_FAMILY: Final[FeatureFamily] = FeatureFamily(
    name="swing",
    group_columns={
        group: columns
        for group, columns in feature_sets.SWING_GROUP_COLUMNS.items()
        if group
        not in swing_timing.RECENT_ONLY_GROUPS  # 2023 on only: evaluated on its own seasons
    },
    variants=(
        ("no swing features", "the same model without swing-timing columns (baseline)", ()),
        (
            "swing velocity",
            "lineup whiff rates in three fastball velocity bands and hard-hit rate on 96+ mph",
            ("velocity",),
        ),
        (
            "swing contact and direction",
            "lineup zone contact, two-strike and high-fastball whiff, pull share and "
            "opposite-field share on 96+ mph fastballs",
            ("contact_direction",),
        ),
        (
            "swing starter matchup",
            "each lineup's expected whiff rate against the opposing starter's pitch-family "
            "and fastball-velocity mix",
            ("matchup",),
        ),
        (
            "swing compact: all",
            "velocity, contact and direction, and the starter matchup together",
            ("velocity", "contact_direction", "matchup"),
        ),
        (
            "swing slots",
            "each batting slot's whiff rate on 96+ mph fastballs, zone contact and starter "
            "matchup (54 columns)",
            ("slots",),
        ),
    ),
)
PLATOON_FAMILY: Final[FeatureFamily] = FeatureFamily(
    name="platoon",
    group_columns=dict(feature_sets.PLATOON_GROUP_COLUMNS.items()),
    variants=(
        ("no platoon splits", "the same model without the platoon-split columns (baseline)", ()),
        (
            "platoon advantage",
            "hitters with the platoon advantage against the opposing starter, count and share",
            ("advantage_count", "advantage_share"),
        ),
        (
            "platoon split projection",
            "the lineup's shrunk same/opposite-hand expected wOBA against the starter, the "
            "starter's against tonight's nine, and their sum",
            ("projection",),
        ),
        (
            "platoon groups",
            "neutral / platoon / reverse hitters with and without the advantage, the starter's "
            "group and group x same-hand share",
            ("groups",),
        ),
        (
            "platoon groups + projection",
            "the groups and the split projection together",
            ("projection", "groups"),
        ),
        (
            "platoon splits: everything",
            "advantage, projection and groups together",
            ("advantage_count", "advantage_share", "projection", "groups"),
        ),
        (
            "platoon advantage share",
            "home minus away share of hitters with the platoon advantage against the opposing "
            "starter, alone (registered 2026-10-19 by the user's request)",
            ("advantage_share",),
        ),
        (
            "platoon advantage share by side",
            "each lineup's share of hitters with the platoon advantage, home and away as two "
            "columns; each starter's share of same-handed hitters is one minus the other side's "
            "(registered 2026-10-19 by the user's request)",
            ("share_by_side",),
        ),
    ),
)


def _platoon_fix_family(compact: bool) -> FeatureFamily:
    """Corrected platoon inputs in place of the current ones (``compact``: ``net_matchup_woba``)."""
    groups: tuple[platoon_corrected.CorrectionGroup, ...] = (
        ("hand", "offset_lineup", "rates_lineup")
        if compact
        else ("hand", "offset_lineup", "offset_starter", "rates_lineup", "rates_starter")
    )
    targets = ("net_matchup_woba",) if compact else None
    replaces = {
        column: target
        for group in groups
        for column, target in platoon_corrected.GROUP_REPLACEMENTS[group].items()
        if targets is None or target in targets
    }
    group_columns: dict[str, tuple[str, ...]] = {
        group: tuple(c for c in platoon_corrected.GROUP_REPLACEMENTS[group] if c in replaces)
        for group in groups
    }
    variants: list[Variant] = [
        ("current platoon inputs", "the model's own platoon columns (baseline)", ()),
        (
            "as-of starter hand",
            "lineup wOBA vs the starter with his hand from earlier pitches only",
            ("hand",),
        ),
        (
            "shrunk hitter splits",
            "each hitter's level plus his career split shrunk toward his hand group's gap",
            ("offset_lineup",),
        ),
    ]
    if not compact:
        variants.append(
            (
                "shrunk hitter and starter splits",
                "the shrunk hitter splits and the starters' vs L / vs R from the level plus "
                "their shrunk career splits",
                ("offset_lineup", "offset_starter"),
            )
        )
    variants.append(
        (
            "platoon split rates",
            "the split rates of gold.platoon_player_game directly (career level, expected wOBA)",
            ("rates_lineup",) if compact else ("rates_lineup", "rates_starter"),
        )
    )
    return FeatureFamily(
        name="platoon_fix",
        group_columns=group_columns,
        variants=tuple(variants),
        replaces=MappingProxyType(replaces),
    )


PLATOON_FIX_COMPACT_FAMILY: Final[FeatureFamily] = _platoon_fix_family(compact=True)
PLATOON_FIX_V2_FAMILY: Final[FeatureFamily] = _platoon_fix_family(compact=False)
DEFENSE_FAMILY: Final[FeatureFamily] = FeatureFamily(
    name="defense",
    group_columns=dict(feature_sets.DEFENSE_GROUP_COLUMNS.items()),
    variants=(
        ("no defence", "the same model without the framing and defence columns (baseline)", ()),
        (
            "catcher framing",
            "the starting catcher's extra strikes per game from earlier games",
            ("framing",),
        ),
        (
            "lineup defence",
            "tonight's fielders' outs above expected per game from their earlier games",
            ("lineup",),
        ),
        (
            "team defence",
            "the team's own outs above expected per game, whoever fielded",
            ("team",),
        ),
        ("framing + lineup defence", "framing and tonight's fielders", ("framing", "lineup")),
        (
            "defence: everything",
            "framing, tonight's fielders and the team",
            ("framing", "lineup", "team"),
        ),
    ),
)
FAMILY_SUITES: Final[dict[Suite, tuple[FeatureFamily, Literal["compact", "v2"]]]] = {
    "weather_compact": (WEATHER_FAMILY, "compact"),
    "weather_v2": (WEATHER_FAMILY, "v2"),
    "umpire_compact": (UMPIRE_FAMILY, "compact"),
    "umpire_v2": (UMPIRE_FAMILY, "v2"),
    "player_v2": (PLAYER_FAMILY, "v2"),
    "bullpen_compact": (BULLPEN_FAMILY, "compact"),
    "bullpen_v2": (BULLPEN_FAMILY, "v2"),
    "swing_compact": (SWING_FAMILY, "compact"),
    "swing_v2": (SWING_FAMILY, "v2"),
    "platoon_compact": (PLATOON_FAMILY, "compact"),
    "platoon_v2": (PLATOON_FAMILY, "v2"),
    "platoon_fix_compact": (PLATOON_FIX_COMPACT_FAMILY, "compact"),
    "platoon_fix_v2": (PLATOON_FIX_V2_FAMILY, "v2"),
    "defense_compact": (DEFENSE_FAMILY, "compact"),
    "defense_v2": (DEFENSE_FAMILY, "v2"),
}
"""Each feature-family suite: the family and the model it is added to."""


def family_features(
    features: pd.DataFrame, unused: list[str], replaced: Mapping[str, str]
) -> pd.DataFrame:
    """``features`` without ``unused``, each ``replaced`` column copied over its target and dropped."""
    kept = features.drop(columns=unused)
    if not replaced:
        return kept
    kept = kept.copy()
    for column, target in replaced.items():
        kept[target] = kept[column]
    return kept.drop(columns=list(replaced))


class WithoutColumns:
    """A fitted model that is handed ``features`` minus ``columns`` when predicting."""

    def __init__(
        self,
        model: ProbabilityModel,
        columns: list[str],
        replaced: Mapping[str, str] = MappingProxyType({}),
    ) -> None:
        """Wrap a model fitted without ``columns`` (and with ``replaced`` swapped in)."""
        self.model = model
        self.columns = columns
        self.replaced = replaced

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """The wrapped model's probabilities for ``features`` as it was fitted on them."""
        probabilities: NDArray[np.float64] = self.model.predict_proba(
            family_features(features, self.columns, self.replaced)
        )
        return probabilities


def feature_group_builder(
    builder: EstimatorBuilder, family: FeatureFamily, groups: tuple[str, ...]
) -> EstimatorBuilder:
    """``builder`` fitted and applied without the ``family`` columns outside ``groups``.

    For a replacement family the kept groups' columns take the place of the columns they
    replace (:func:`family_features`).
    """
    unused = [
        column
        for group, columns in family.group_columns.items()
        if group not in groups
        for column in columns
    ]
    replaced = {
        column: family.replaces[column]
        for group in groups
        for column in family.group_columns[group]
        if column in family.replaces
    }

    def build(
        x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
    ) -> ProbabilityModel:
        model = builder(
            family_features(x_fit, unused, replaced),
            y_fit,
            family_features(x_cal, unused, replaced),
            y_cal,
        )
        return WithoutColumns(model, unused, replaced)

    return build


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------
Predictor: TypeAlias = Callable[[duckdb.DuckDBPyConnection, "ExperimentData"], pd.DataFrame]
"""Out-of-sample predictions that need more than one fit per test season."""


class CatalogEntry(NamedTuple):
    """A spec, how to build its model, and (V2 only) whether it trains on every month."""

    spec: ExperimentSpec
    builder: EstimatorBuilder
    all_months: bool = False
    v2_frame: bool = False
    """Read the V2 frame even though the suite's baseline reads the compact one."""
    predictions: Predictor | None = None
    """Replaces the season-by-season walk-forward of ``builder`` when set."""


def _compact(
    name: str, description: str, builder: EstimatorBuilder, **parameters: ParameterValue
) -> CatalogEntry:
    return CatalogEntry(
        ExperimentSpec(name=name, suite="compact", description=description, parameters=parameters),
        builder,
    )


def _v2(
    name: str,
    description: str,
    capacity: EnsembleCapacity,
    all_months: bool,
    booster: BoosterCapacity | None = None,
) -> CatalogEntry:
    parameters: dict[str, ParameterValue] = {
        "booster_capacity": capacity,
        "train_all_months": all_months,
    }
    if booster is not None:
        parameters |= booster.model_dump()
    spec = ExperimentSpec(name=name, suite="v2", description=description, parameters=parameters)
    return CatalogEntry(spec, ensemble_builder(capacity, booster), all_months)


def _leaf_sizes(base: BoosterCapacity, level: Literal["half", "small"]) -> BoosterCapacity:
    """``base`` with smaller minimum leaves: half (50 / 100) or small (20 / 50) for XGBoost / LightGBM."""
    xgboost, lightgbm = {"half": (50.0, 100), "small": (20.0, 50)}[level]
    return base.model_copy(
        update={"xgboost_min_child_weight": xgboost, "lightgbm_min_child_samples": lightgbm}
    )


def _market(
    name: str, description: str, builder: EstimatorBuilder, **parameters: ParameterValue
) -> CatalogEntry:
    spec = ExperimentSpec(name=name, suite="market", description=description, parameters=parameters)
    return CatalogEntry(spec, builder)


# ---------------------------------------------------------------------------
# Offset suites (ideas N41 and N36)
# ---------------------------------------------------------------------------
def offset_logistic_model(free_slope: bool) -> Callable[[], Pipeline]:
    """The Elo-anchored inputs with Elo's log-odds as an offset (:class:`OffsetLogistic`)."""
    return lambda: Pipeline([("model", OffsetLogistic(elo_model.ELO_LOGIT, 0.01, free_slope))])


def offset_ensemble_builder(offset_column: str, offset_is_probability: bool) -> EstimatorBuilder:
    """The ``stumps`` booster ensemble, each member boosting from Elo's log-odds."""

    def build(
        x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
    ) -> ProbabilityModel:
        estimators = offset_boosters(
            default_ensemble_estimators("stumps"), offset_column, offset_is_probability
        )
        return build_calibrated_ensemble(x_fit, y_fit, x_cal, y_cal, estimators)

    return build


def compact_ensemble_builder(offset: bool) -> EstimatorBuilder:
    """The booster ensemble on the compact inputs, with or without the Elo offset."""
    inner = (
        offset_ensemble_builder(elo_model.ELO_LOGIT, offset_is_probability=False)
        if offset
        else ensemble_builder("stumps")
    )

    def build(
        x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
    ) -> ProbabilityModel:
        model = inner(without_bookkeeping(x_fit), y_fit, without_bookkeeping(x_cal), y_cal)
        return WithoutBookkeeping(model)

    return build


def _offset(
    suite: Suite,
    name: str,
    description: str,
    builder: EstimatorBuilder,
    v2_frame: bool = False,
    **parameters: ParameterValue,
) -> CatalogEntry:
    spec = ExperimentSpec(name=name, suite=suite, description=description, parameters=parameters)
    return CatalogEntry(spec, builder, v2_frame=v2_frame)


def offset_catalog(suite: Literal["offset", "offset_v2"]) -> list[CatalogEntry]:
    """Pre-registered on 2026-12-12: Elo's log-odds as a fixed offset (N41, N36)."""
    boosted_v2 = _offset(
        suite,
        "V2 boosters on elo offset",
        "V2 stumps ensemble boosting from Elo's log-odds, V2 inputs",
        offset_ensemble_builder("elo_prob_home", offset_is_probability=True),
        v2_frame=True,
        booster_capacity="stumps",
        offset="elo_prob_home",
    )
    if suite == "offset_v2":
        baseline = _offset(
            suite,
            "V2 ensemble",
            "V2 stumps ensemble (baseline)",
            ensemble_builder("stumps"),
            booster_capacity="stumps",
        )
        return [baseline, boosted_v2]
    return [
        _offset(
            suite,
            "production compact model",
            "Elo-anchored model, elo_logit penalised with the rest (baseline)",
            compact_builder(logistic_model(0.01)),
            C=0.01,
        ),
        _offset(
            suite,
            "elo offset",
            "elo_logit as an offset with coefficient 1, other inputs penalised",
            compact_builder(offset_logistic_model(free_slope=False)),
            C=0.01,
            offset="elo_logit",
        ),
        _offset(
            suite,
            "elo free slope",
            "elo_logit's coefficient fitted without penalty, other inputs penalised",
            compact_builder(offset_logistic_model(free_slope=True)),
            C=0.01,
            offset="elo_logit, free slope",
        ),
        _offset(
            suite,
            "boosters on compact inputs, elo offset",
            "stumps ensemble on the compact inputs, boosting from Elo's log-odds",
            compact_ensemble_builder(offset=True),
            booster_capacity="stumps",
            offset="elo_logit",
        ),
        _offset(
            suite,
            "boosters on compact inputs",
            "stumps ensemble on the compact inputs, no offset (control)",
            compact_ensemble_builder(offset=False),
            booster_capacity="stumps",
        ),
        boosted_v2,
    ]


# ---------------------------------------------------------------------------
# Model-structure suites of the testing plan's Phase 1 (pre-registered 2026-12-12)
# ---------------------------------------------------------------------------
StructureSuite: TypeAlias = Literal[
    "in_season", "online", "residual_booster", "penalty", "calibrators"
]
STRUCTURE_SUITES: Final[tuple[StructureSuite, ...]] = get_args(StructureSuite)
ONLINE_HALF_LIVES: Final[tuple[int, ...]] = (180, 720)
"""Game dates over which a training row's weight halves (about one and four seasons)."""
NESTED_C_GRID: Final[tuple[float, ...]] = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
BAGGED_C: Final[tuple[float, ...]] = (0.003, 0.01, 0.03)
RESIDUAL_PARAMETERS: Final[dict[str, Any]] = {
    "linear_tree": True, "n_estimators": 200, "learning_rate": 0.01, "num_leaves": 4,
    "min_child_samples": 300, "linear_lambda": 10.0, "reg_lambda": 10.0, "subsample": 0.8,
    "subsample_freq": 1, "colsample_bytree": 0.8, "random_state": SEED, "n_jobs": N_JOBS,
    "verbose": -1,
}  # fmt: skip
CALIBRATORS: Final[tuple[str, ...]] = ("sigmoid", "beta", "venn_abers")


def refit_predictor(block_days: int, half_life: float | None = None) -> Predictor:
    """The Elo-anchored model refitted inside each test season (:mod:`src.modeling.refit_models`)."""

    def predict(connection: duckdb.DuckDBPyConnection, data: ExperimentData) -> pd.DataFrame:
        unfinished = connection.execute("SELECT game_pk FROM silver.finished_later").df()
        return refit_predictions(
            data.features, data.labels, data.seasons, data.dates, data.game_ids,
            logistic_model(0.01), block_days=block_days, half_life=half_life,
            unfinished=set(unfinished["game_pk"]), dropped=BOOKKEEPING_COLUMNS,
        )  # fmt: skip

    return predict


def chosen_predictor(builders: Mapping[str, EstimatorBuilder], default: str) -> Predictor:
    """Per test season, the builder whose predictions of earlier test seasons scored best."""

    def predict(connection: duckdb.DuckDBPyConnection, data: ExperimentData) -> pd.DataFrame:
        candidates = {name: out_of_sample(data, builder) for name, builder in builders.items()}
        return choose_by_earlier_seasons(candidates, default, elo_model.SCORED_MONTHS)

    return predict


def bagged_builder(inverse_regularizations: tuple[float, ...]) -> EstimatorBuilder:
    """The mean probability of the Elo-anchored model at each ``C``."""

    def build(
        x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
    ) -> ProbabilityModel:
        members = [
            compact_builder(logistic_model(c))(x_fit, y_fit, x_cal, y_cal)
            for c in inverse_regularizations
        ]
        return ProbabilityEnsemble(members)

    return build


def residual_builder() -> EstimatorBuilder:
    """Linear trees boosted from the Elo-anchored model's log-odds (model 2)."""
    from lightgbm import LGBMClassifier

    return compact_builder(
        lambda: make_pipeline(
            ResidualBooster(logistic_model(0.01)(), LGBMClassifier(**RESIDUAL_PARAMETERS))
        )
    )


def calibrated_builder(calibrator: str) -> EstimatorBuilder:
    """The V2 stumps ensemble with ``calibrator`` on each booster (``sigmoid`` is production)."""
    if calibrator == "sigmoid":
        return ensemble_builder("stumps")
    calibrators: dict[str, Callable[[Any, pd.DataFrame, pd.Series[int]], ProbabilityModel]] = {
        "beta": BetaCalibrated,
        "venn_abers": VennAbersCalibrated,
    }
    calibrate = calibrators[calibrator]

    def build(
        x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
    ) -> ProbabilityModel:
        return build_calibrated_ensemble(
            x_fit, y_fit, x_cal, y_cal, default_ensemble_estimators("stumps"), calibrate
        )

    return build


def structure_catalog(suite: StructureSuite) -> list[CatalogEntry]:
    """Baseline first, then the pre-registered variants of one Phase 1 suite."""
    compact = compact_builder(logistic_model(0.01))
    v2 = suite == "calibrators"

    def entry(
        name: str,
        description: str,
        builder: EstimatorBuilder = compact,
        predictions: Predictor | None = None,
        **parameters: ParameterValue,
    ) -> CatalogEntry:
        spec = ExperimentSpec(
            name=name, suite=suite, description=description, parameters=parameters
        )
        return CatalogEntry(spec, builder, v2_frame=v2, predictions=predictions)

    if v2:
        builders = {name: calibrated_builder(name) for name in CALIBRATORS}
        return [
            entry("V2 ensemble", "V2 stumps ensemble, sigmoid calibration (baseline)",
                  builders["sigmoid"], calibrator="sigmoid"),
            entry("beta calibration", "beta calibration of each booster", builders["beta"],
                  calibrator="beta"),
            entry("venn-abers calibration", "Venn-Abers calibration of each booster",
                  builders["venn_abers"], calibrator="venn_abers"),
            entry("calibrator per season", "the calibrator best on earlier test seasons",
                  predictions=chosen_predictor(builders, "sigmoid"), calibrator="chosen"),
        ]  # fmt: skip
    baseline = entry("production compact model", "Elo-anchored model (baseline)", C=0.01)
    if suite == "in_season":
        return [
            baseline,
            entry("weekly refit", "refitted every 7 days of the test season",
                  predictions=refit_predictor(7), C=0.01, block_days=7),
        ]  # fmt: skip
    if suite == "online":
        return [baseline] + [
            entry(f"daily refit, half-life {days}", f"weights halve every {days} game dates",
                  predictions=refit_predictor(1, days), C=0.01, block_days=1, half_life=days)
            for days in ONLINE_HALF_LIVES
        ]  # fmt: skip
    if suite == "residual_booster":
        return [
            baseline,
            entry("linear trees on the model's log-odds", "LightGBM linear_tree on compact inputs",
                  residual_builder(), booster="lightgbm linear_tree"),
        ]  # fmt: skip
    by_c = {str(c): compact_builder(logistic_model(c)) for c in NESTED_C_GRID}
    return [
        baseline,
        entry("C chosen per window", "C from earlier test seasons",
              predictions=chosen_predictor(by_c, "0.01"), C="nested"),
        entry("C bagging", "mean over C = 0.003, 0.01, 0.03", bagged_builder(BAGGED_C),
              C="bagged"),
    ]  # fmt: skip


# ---------------------------------------------------------------------------
# Rating suites of the testing plan's Phase 2 (pre-registered 2026-12-12)
# ---------------------------------------------------------------------------
RatingSuite: TypeAlias = Literal[
    "pi_ratings", "dixon_coles", "gas", "segment_elo", "starter_gas", "state_space",
    "rating_stack", "dma",
]  # fmt: skip
RATING_SUITES: Final[tuple[RatingSuite, ...]] = get_args(RatingSuite)
RatingInputs: TypeAlias = Mapping[str, tuple[str, ...]]
"""Input name to the :func:`~src.modeling.rating_inputs.rating_table` columns it adds up."""
_STACK: Final[tuple[str, ...]] = ("pi", "gas", "dixon_coles")
_EVERY_RATING: Final[tuple[str, ...]] = (
    *_STACK, "early", "late", "starter_gas", "kalman", "bradley_terry", "trueskill",
    "trueskill_spread",
)  # fmt: skip


def with_ratings(
    data: ExperimentData, table: pd.DataFrame, inputs: RatingInputs, *, replace_elo: bool
) -> ExperimentData:
    """``data`` with rating inputs joined on game id, optionally in place of ``elo_logit``.

    Raises:
        ValueError: If a game has no rating.
    """
    rows = table.reindex(data.game_ids.to_numpy())
    added = pd.DataFrame(
        {name: rows[list(columns)].sum(axis=1, min_count=len(columns)).to_numpy()
         for name, columns in inputs.items()},
        index=data.features.index,
    )  # fmt: skip
    if added.isna().to_numpy().any():
        raise ValueError("some games have no rating")
    dropped = [elo_model.ELO_LOGIT] if replace_elo else []
    features = pd.concat([data.features.drop(columns=dropped), added], axis=1)
    return data._replace(features=features)


class RatingVariant(NamedTuple):
    """One pre-registered variant: the inputs it adds and whether they replace ``elo_logit``."""

    name: str
    inputs: RatingInputs
    replaces_elo: bool = False


def _beside(name: str, *columns: str) -> RatingVariant:
    return RatingVariant(name, {column: (column,) for column in columns})


def _against_elo(system: str, label: str) -> tuple[RatingVariant, ...]:
    """In place of Elo (with Elo's starter shift added back), and beside Elo."""
    replaced = {"rating_logit": (system, "starter_shift")}
    return (
        RatingVariant(f"{label} in place of elo", replaced, replaces_elo=True),
        _beside(f"{label} beside elo", system),
    )


RATING_VARIANTS: Final[Mapping[RatingSuite, tuple[RatingVariant, ...]]] = {
    "pi_ratings": _against_elo("pi", "pi"),
    "dixon_coles": _against_elo("dixon_coles", "dixon_coles"),
    "gas": _against_elo("gas", "gas"),
    "segment_elo": (
        RatingVariant(
            "segment elo in place of elo",
            {"early_logit": ("early", "starter_shift"), "late_logit": ("late",)},
            replaces_elo=True,
        ),
        _beside("segment elo beside elo", "early", "late"),
    ),
    # already an Elo rating with its own starters, so no shift is added back
    "starter_gas": (
        RatingVariant(
            "score-driven starters in place of elo",
            {"rating_logit": ("starter_gas",)},
            replaces_elo=True,
        ),
        _beside("score-driven starters beside elo", "starter_gas"),
    ),
    "state_space": (
        _beside("kalman beside elo", "kalman"),
        _beside("bradley-terry beside elo", "bradley_terry"),
        _beside("trueskill beside elo", "trueskill", "trueskill_spread"),
    ),
    "rating_stack": (
        _beside("elo, pi, gas, dixon-coles", *_STACK),
        _beside("elo and every rating", *_EVERY_RATING),
    ),
    "dma": tuple(
        RatingVariant(
            f"model averaging {number} in place of elo",
            {"rating_logit": (f"dma_{number}",)},
            replaces_elo=True,
        )
        for number in (1, 2)
    ),
}


def table_catalog(
    suite: Suite,
    table: Callable[[duckdb.DuckDBPyConnection], pd.DataFrame],
    variants: tuple[RatingVariant, ...],
) -> list[CatalogEntry]:
    """Baseline first, then each variant's inputs from ``table`` (one row per ``game_pk``)."""
    tables: dict[str, pd.DataFrame] = {}
    builder = compact_builder(logistic_model(0.01))

    def entry(variant: RatingVariant) -> CatalogEntry:
        def predict(connection: duckdb.DuckDBPyConnection, data: ExperimentData) -> pd.DataFrame:
            if not tables:
                tables["inputs"] = table(connection)
            augmented = with_ratings(
                data, tables["inputs"], variant.inputs, replace_elo=variant.replaces_elo
            )
            return out_of_sample(augmented, builder)

        spec = ExperimentSpec(
            name=variant.name,
            suite=suite,
            description="in place of elo_logit" if variant.replaces_elo else "beside elo_logit",
            parameters={
                "inputs": ",".join(variant.inputs),
                "replaces_elo": variant.replaces_elo,
                "C": 0.01,
            },
        )
        return CatalogEntry(spec, builder, predictions=predict)

    baseline = ExperimentSpec(
        name="production compact model",
        suite=suite,
        description="Elo-anchored model (baseline)",
        parameters={"C": 0.01},
    )
    return [CatalogEntry(baseline, builder), *(entry(v) for v in variants)]


def rating_catalog(suite: RatingSuite) -> list[CatalogEntry]:
    """Baseline first, then the pre-registered variants of one rating suite."""
    return table_catalog(
        suite,
        lambda connection: rating_table(connection, RATING_SETTINGS),
        RATING_VARIANTS[suite],
    )


# ---------------------------------------------------------------------------
# Player suites of the testing plan's Phase 3 (pre-registered 2026-12-12)
# ---------------------------------------------------------------------------
PlayerSuite: TypeAlias = Literal["openers", "club_debut_compact", "rapm_compact", "comps_compact"]
PLAYER_SUITES: Final[tuple[PlayerSuite, ...]] = get_args(PlayerSuite)


def _in_place_of_elo(name: str, column: str) -> RatingVariant:
    return RatingVariant(name, {"rating_logit": (column,)}, replaces_elo=True)


PLAYER_VARIANTS: Final[Mapping[PlayerSuite, tuple[RatingVariant, ...]]] = {
    "openers": (
        _in_place_of_elo("opener neutral", "opener_neutral"),
        _in_place_of_elo("opener neutral, bulk line", "opener_bulk"),
        _in_place_of_elo("score per batter faced", "per_batter"),
    ),
    "club_debut_compact": (
        _beside("club debut prior", "club_prior_diff"),
        _beside("club debut prior and flag", "club_prior_diff", "thin_diff"),
    ),
    "rapm_compact": (
        _beside("margin ratings beside elo", "margin"),
        _beside("player effects over elo beside elo", "effects"),
    ),
    "comps_compact": (
        _beside("comparable hitters", "hitters_diff"),
        _beside("comparable starters", "starters_diff"),
        _beside("comparable hitters and starters", "hitters_diff", "starters_diff"),
    ),
}
PLAYER_TABLES: Final[
    Mapping[PlayerSuite, Callable[[duckdb.DuckDBPyConnection, int], pd.DataFrame]]
] = {
    "openers": opener_elo.opener_table,
    "club_debut_compact": club_prior.club_table,
    "rapm_compact": rapm.rapm_table,
    "comps_compact": comps.comps_table,
}
"""Each suite's per-game inputs from the warehouse, through a last season."""


def player_catalog(suite: PlayerSuite) -> list[CatalogEntry]:
    """Baseline first, then the pre-registered variants of one Phase 3 suite."""
    return table_catalog(
        suite,
        lambda connection: PLAYER_TABLES[suite](connection, SEALED_LAST_SEASON),
        PLAYER_VARIANTS[suite],
    )


def bundle_catalog(suite: BundleSuite) -> list[CatalogEntry]:
    """Baseline, the whole bundle, and as many noise columns as the bundle has (Phase 5)."""
    variants = tuple(
        RatingVariant(name, {column: (column,) for column in columns}, replaces_elo=False)
        for name, columns in (
            ("bundle", BUNDLE_COLUMNS[suite]),
            ("placebo: noise columns", noise_names(suite)),
        )
    )
    return table_catalog(
        suite,
        lambda connection: bundle_table(connection, suite, SEALED_LAST_SEASON, SEED),
        variants,
    )


def experiment_catalog(suite: Suite) -> list[CatalogEntry]:
    """Every experiment of ``suite``; the first entry is the baseline."""
    if suite in RATING_SUITES:
        return rating_catalog(suite)
    if suite in PLAYER_SUITES:
        return player_catalog(suite)
    if suite in BUNDLE_SUITES:
        return bundle_catalog(suite)
    if suite == "offset" or suite == "offset_v2":
        return offset_catalog(suite)
    if suite in STRUCTURE_SUITES:
        return structure_catalog(suite)
    if suite in FAMILY_SUITES:
        family, base_model = FAMILY_SUITES[suite]
        model: EstimatorBuilder
        model_parameters: dict[str, ParameterValue]
        if base_model == "compact":
            model, model_parameters = compact_builder(logistic_model(0.01)), {"C": 0.01}
        else:
            model, model_parameters = ensemble_builder("stumps"), {"booster_capacity": "stumps"}
        return [
            CatalogEntry(
                ExperimentSpec(
                    name=name,
                    suite=suite,
                    description=description,
                    parameters={family.name: ",".join(groups) or "none", **model_parameters},
                ),
                feature_group_builder(model, family, groups),
            )
            for name, description, groups in family.variants
        ]
    if suite == "market":
        return [
            _market(
                "production compact model",
                "Elo-anchored model without the market (baseline)",
                compact_builder(logistic_model(0.01)),
                C=0.01,
            ),
            _market(
                "opening line alone",
                "the no-vig consensus opening line, no model",
                market_builder("alone"),
                market="alone",
            ),
            _market(
                "market as feature",
                "opening-line log-odds as a learned input",
                market_builder("feature", 0.01),
                market="feature",
                C=0.01,
            ),
            _market(
                "market as prior",
                "opening line as a fixed offset; features adjust it",
                market_builder("prior", 0.01),
                market="prior",
                C=0.01,
            ),
            _market(
                "market as prior, C=0.001",
                "stronger pull toward the opening line",
                market_builder("prior", 0.001),
                market="prior",
                C=0.001,
            ),
        ]
    if suite == "compact":
        return [
            _compact(
                "logistic C=0.01",
                "production compact model (baseline)",
                compact_builder(logistic_model(0.01)),
                C=0.01,
            ),
            _compact(
                "logistic C=0.003", "stronger L2", compact_builder(logistic_model(0.003)), C=0.003
            ),
            _compact("logistic C=0.03", "weaker L2", compact_builder(logistic_model(0.03)), C=0.03),
            _compact(
                "Brier objective l2=30",
                "trained on the Brier score",
                compact_builder(brier_logistic_model(30.0)),
                objective="brier",
                l2=30.0,
            ),
            _compact(
                "Brier objective l2=300",
                "trained on the Brier score",
                compact_builder(brier_logistic_model(300.0)),
                objective="brier",
                l2=300.0,
            ),
            _compact(
                "recency half-life 2",
                "seasons weighted 0.5^(age/2)",
                compact_builder(logistic_model(0.01), half_life=2.0),
                C=0.01,
                half_life=2.0,
            ),
            _compact(
                "recency half-life 4",
                "seasons weighted 0.5^(age/4)",
                compact_builder(logistic_model(0.01), half_life=4.0),
                C=0.01,
                half_life=4.0,
            ),
            _compact(
                "splines",
                "cubic splines on Elo log-odds and run differential",
                compact_builder(spline_model(0.01)),
                C=0.01,
                knots=5,
            ),
            _compact(
                "pairwise interactions",
                "all pairwise products",
                compact_builder(interaction_model(0.003)),
                C=0.003,
            ),
            _compact(
                "LightGBM log loss",
                "shallow LightGBM on the compact inputs",
                compact_builder(lightgbm_model(False)),
                objective="binary",
            ),
            _compact(
                "LightGBM Brier objective",
                "shallow LightGBM boosted on the Brier score",
                compact_builder(lightgbm_model(True)),
                objective="brier",
            ),
        ]
    return [
        _v2("stumps", "current walk-forward default: depth-1 trees (baseline)", "stumps", False),
        _v2(
            "shallow boosters",
            "depth 2-3 preset, default 2026-09-27 before stumps",
            "shallow",
            False,
        ),
        _v2("deep boosters", "original default (depth 4-6)", "deep", False),
        _v2("stumps, all months", "stumps trained on March-September", "stumps", True),
        _v2(
            "shallow boosters, all months",
            "shallow preset trained on March-September",
            "shallow",
            True,
        ),
        _v2("deep boosters, all months", "deep preset trained on March-September", "deep", True),
        _v2(
            "shallow, half leaves",
            "shallow depth, leaves 50 / 100",
            "shallow",
            False,
            _leaf_sizes(SHALLOW_CAPACITY, "half"),
        ),
        _v2(
            "shallow, small leaves",
            "shallow depth, leaves 20 / 50",
            "shallow",
            False,
            _leaf_sizes(SHALLOW_CAPACITY, "small"),
        ),
        _v2(
            "stumps, half leaves",
            "depth-1 trees, leaves 50 / 100",
            "stumps",
            False,
            _leaf_sizes(STUMP_CAPACITY, "half"),
        ),
        _v2(
            "stumps, small leaves",
            "depth-1 trees, leaves 20 / 50",
            "stumps",
            False,
            _leaf_sizes(STUMP_CAPACITY, "small"),
        ),
        CatalogEntry(
            ExperimentSpec(
                name="ridge linear model",
                suite="v2",
                description=(
                    "a ridge regression of the 0/1 home-win label on the same inputs, read as a "
                    "probability (registered after the win-explainer screen of 2026-10-13 had "
                    "shown its result on these periods)"
                ),
                parameters={
                    "model": "ridge",
                    "strengths": "1 to 1e5, 11 log-spaced, chosen by leave-one-out in each fold",
                    "probability_floor": RIDGE_PROBABILITY_FLOOR,
                },
            ),
            ridge_builder(),
        ),
    ]


# ---------------------------------------------------------------------------
# Data, scoring and the runner
# ---------------------------------------------------------------------------
class FamilyTable(NamedTuple):
    """A feature family's own game-level table, joined to the model frame by ``game_pk``.

    Such a table is lag-1 by construction and gated on it in its own module. It is not part of
    the ``game_features`` allowlist, so only its model columns can be asked for.
    """

    table: str
    builder_command: str
    model_columns: tuple[str, ...]
    load: Callable[[duckdb.DuckDBPyConnection], pd.DataFrame | None]


BULLPEN_TABLE: Final[FamilyTable] = FamilyTable(
    bullpen_availability.BULLPEN_TABLE,
    bullpen_availability.BUILDER_COMMAND,
    bullpen_availability.MODEL_COLUMNS,
    bullpen_availability.load_game_features,
)
SWING_TABLE: Final[FamilyTable] = FamilyTable(
    swing_timing.LINEUP_TABLE,
    swing_timing.BUILDER_COMMAND,
    swing_timing.MODEL_COLUMNS,
    swing_timing.load_game_features,
)
PLATOON_TABLE: Final[FamilyTable] = FamilyTable(
    platoon_splits.GAME_TABLE,
    platoon_splits.BUILDER_COMMAND,
    platoon_splits.MODEL_COLUMNS,
    platoon_splits.load_game_features,
)
PLATOON_FIX_TABLE: Final[FamilyTable] = FamilyTable(
    platoon_corrected.TABLE,
    platoon_corrected.BUILDER_COMMAND,
    platoon_corrected.MODEL_COLUMNS,
    platoon_corrected.load_game_features,
)
DEFENSE_TABLE: Final[FamilyTable] = FamilyTable(
    defense.GAME_TABLE,
    defense.BUILDER_COMMAND,
    defense.MODEL_COLUMNS,
    defense.load_game_features,
)


def datapoint_family_tables() -> tuple[FamilyTable, ...]:
    """A :class:`FamilyTable` for each built datapoint family (research list items 24-100).

    The columns are the family's levels, differences and game columns
    (:attr:`src.features.datapoint_common.FamilySpec.model_columns`).
    """
    return tuple(
        FamilyTable(
            spec.table,
            spec.builder_command,
            spec.model_columns,
            partial(load_family_columns, spec=spec),
        )
        for spec in load_specs().values()
    )


FAMILY_TABLES: Final[tuple[FamilyTable, ...]] = (
    BULLPEN_TABLE,
    SWING_TABLE,
    PLATOON_TABLE,
    PLATOON_FIX_TABLE,
    DEFENSE_TABLE,
    *datapoint_family_tables(),
)


def family_table_columns(columns: tuple[str, ...]) -> tuple[str, ...]:
    """The ``columns`` that some family table supplies."""
    return tuple(
        column for column in columns if any(column in t.model_columns for t in FAMILY_TABLES)
    )


def with_family_table(
    connection: duckdb.DuckDBPyConnection,
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    table: FamilyTable,
) -> pd.DataFrame:
    """``frame`` with ``columns`` of ``table`` joined by ``game_pk``; rows keep order and index.

    Raises:
        FeatureLeakageError: If a column is not one of the table's model columns.
        ValueError: If the table is not built.
    """
    if not columns:
        return frame
    unknown = [column for column in columns if column not in table.model_columns]
    if unknown:
        raise feature_sets.FeatureLeakageError(f"not {table.table} model columns: {unknown}")
    loaded = table.load(connection)
    if loaded is None:
        raise ValueError(f"{table.table} is not built: {table.builder_command}")
    merged = frame.merge(
        loaded[["game_pk", *columns]], on="game_pk", how="left", validate="many_to_one"
    )
    merged.index = frame.index
    return merged


def with_family_tables(
    connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame, columns: tuple[str, ...]
) -> pd.DataFrame:
    """``frame`` with each family table's share of ``columns`` joined (see :func:`with_family_table`)."""
    for table in FAMILY_TABLES:
        own = tuple(column for column in columns if column in table.model_columns)
        frame = with_family_table(connection, frame, own, table)
    return frame


def bullpen_columns(columns: tuple[str, ...]) -> tuple[str, ...]:
    """The ``columns`` that ``gold.bullpen_availability`` supplies."""
    return tuple(column for column in columns if column in BULLPEN_TABLE.model_columns)


def with_bullpen_availability(
    connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame, columns: tuple[str, ...]
) -> pd.DataFrame:
    """``frame`` with ``columns`` of ``gold.bullpen_availability`` joined by ``game_pk``."""
    return with_family_table(connection, frame, columns, BULLPEN_TABLE)


def compact_data(
    connection: duckdb.DuckDBPyConnection,
    include_market: bool = False,
    extra_game_features: tuple[str, ...] = (),
) -> ExperimentData:
    """The Elo-anchored model's frame with :data:`SEASON_HELPER` (and the opening line).

    ``extra_game_features`` appends a feature family's columns: those of
    ``platinum.game_features``, or of a family table such as ``gold.bullpen_availability``
    or ``gold.lineup_swing_matchup`` (:func:`with_family_tables`).

    Raises:
        ValueError: If ``include_market`` and no game has an opening line. ``platinum.game_odds``
            holds the Odds API closing lines, which have no opening line; the SBR opening lines
            are in ``archive.platinum_game_odds``.
    """
    # a family column the model already reads (an adopted one) comes with the model's frame
    extra = tuple(c for c in extra_game_features if c not in elo_model.COMPACT_FEATURES)
    from_tables = family_table_columns(extra)
    from_game_features = tuple(column for column in extra if column not in from_tables)
    frame = with_family_tables(
        connection, elo_model.load_compact_frame(connection, from_game_features), from_tables
    )
    if include_market and not frame[elo_model.HAS_OPEN].any():
        raise ValueError(
            "no game has an opening line, so the market experiments cannot run: "
            "platinum.game_odds now holds closing lines only (src.odds.odds_api.close); "
            "the SBR opening lines are in archive.platinum_game_odds"
        )
    market = [elo_model.OPEN_LOGIT, elo_model.HAS_OPEN] if include_market else []
    features = frame[[*elo_model.COMPACT_FEATURES, *market, *extra]].copy()
    features[SEASON_HELPER] = frame["season"].to_numpy()
    return ExperimentData(
        features, frame["home_win"], frame["season"], pd.to_datetime(frame["local_date"]), frame["game_pk"]
    )  # fmt: skip


def v2_data(
    connection: duckdb.DuckDBPyConnection,
    all_months: bool,
    extra_columns: tuple[str, ...] = (),
) -> ExperimentData:
    """The V2 notebook's frame and columns (with team strength), optionally every month.

    ``extra_columns`` appends a feature family's columns, from ``platinum.game_features`` (weather,
    umpire), ``platinum.lineup_features`` (player) or a family table (bullpen, swing).
    Every ``game_features`` column must be in the pre-game allowlist; only columns that really are
    in the lineup table, or are model columns of a family table, are exempt from it.
    """
    from src.features.data_pipeline import build_game_features

    # built on the suite's own connection: DuckDB refuses a second handle to the file with
    # different settings, so the module-level cache (its own read-write handle) would fail
    # under a read-only run
    game_features = build_game_features(connection=connection).game_features
    lineup_features = connection.execute("SELECT * FROM platinum.lineup_features").df()
    columns = (
        feature_sets.build_feature_set(
            "v2",
            feature_sets.lineup_feature_columns(lineup_features),
            include_team_strength=True,
        ).columns
        + extra_columns
    )
    from_tables = family_table_columns(extra_columns)
    frame = with_family_tables(
        connection,
        feature_sets.prepare_model_frame(
            game_features,
            lineup_features,
            exclude_months=() if all_months else EARLY_SEASON_MONTHS,
        ),
        from_tables,
    )
    lineup_table_columns = set(lineup_features.columns)
    feature_sets.require_pre_game_features(
        feature_sets.FeatureSet(version="v2", columns=columns),
        feature_sets.load_allowed_feature_columns(connection),
        lineup_columns=[
            *feature_sets.LINEUP_BASE_COLUMNS,
            *(column for column in extra_columns if column in lineup_table_columns),
            *from_tables,
        ],
    )
    return ExperimentData(
        frame[list(columns)], frame[feature_sets.LABEL_COLUMN], frame[feature_sets.SEASON_COLUMN],
        pd.to_datetime(frame["game_date"]), frame[feature_sets.GAME_ID_COLUMN],
    )  # fmt: skip


def data_through(data: ExperimentData, last_season: int) -> ExperimentData:
    """``data`` cut to seasons up to ``last_season``, so later games are never predicted.

    A walk-forward fold trains on earlier seasons only, so no kept prediction changes.
    """
    kept = (data.seasons <= last_season).to_numpy()
    return ExperimentData(
        data.features[kept],
        data.labels[kept],
        data.seasons[kept],
        data.dates[kept],
        data.game_ids[kept],
    )


def out_of_sample(data: ExperimentData, builder: EstimatorBuilder) -> pd.DataFrame:
    """Walk-forward predictions keyed by game id, with season, label and date."""
    predictions = walk_forward_predictions(data.features, data.labels, data.seasons, builder)
    predictions["date"] = data.dates.loc[predictions.index].to_numpy()
    predictions["game_id"] = data.game_ids.loc[predictions.index].to_numpy()
    return predictions.set_index("game_id")


def period_result(
    labels: pd.Series[int],
    candidate: pd.Series[float],
    baseline: pd.Series[float],
    dates: pd.Series[pd.Timestamp],
    seasons: pd.Series[int],
    passes: Callable[[PairedBrierComparison], bool] = PairedBrierComparison.meets_adoption_rule,
) -> PeriodResult:
    """All metrics for one period's games; ``passes`` is the period's adoption rule."""
    comparison = paired_brier_difference(labels, baseline, candidate, dates, seasons)
    line = calibration_slope_intercept(labels, candidate)
    parts = calibration_summary(labels, candidate).iloc[0]
    return PeriodResult(
        games=len(labels),
        brier=float(((candidate - labels) ** 2).mean()),
        log_loss=float(log_loss(labels, candidate.clip(1e-15, 1 - 1e-15))),
        roc_auc=float(roc_auc_score(labels, candidate)),
        accuracy=float(((candidate >= DECISION_THRESHOLD).astype(int) == labels).mean()),
        calibration_slope=line.slope,
        calibration_intercept=line.intercept,
        reliability=float(parts["reliability"]),
        resolution=float(parts["resolution"]),
        brier_difference=comparison.mean_difference,
        ci_low=comparison.ci_low,
        ci_high=comparison.ci_high,
        seasons_improved=comparison.seasons_improved,
        seasons=len(comparison.season_differences),
        meets_rule=passes(comparison),
    )


def score_experiment(
    candidate: pd.DataFrame,
    baseline: pd.DataFrame,
    protocol: ValidationProtocol = PROTOCOL,
    scored_periods: tuple[Period, ...] = ALL_PERIODS,
) -> dict[Period, PeriodResult]:
    """Score ``candidate`` against ``baseline`` on the scored games both predict."""
    joined = baseline[["label", "probability", "date", "season"]].join(
        candidate[["probability"]].rename(columns={"probability": "candidate"}), how="inner"
    )
    joined = joined[pd.to_datetime(joined["date"]).dt.month.isin(protocol.scored_months)]
    # a market model predicts only games with an opening line
    joined = joined.dropna(subset=["probability", "candidate"])
    periods = protocol.period_of(joined["season"])
    results: dict[Period, PeriodResult] = {}
    for period in scored_periods:
        rows = joined[periods == period]
        results[period] = period_result(
            rows["label"], rows["candidate"], rows["probability"], rows["date"], rows["season"],
            partial(protocol.adoption_rule.holds, period=period),
        )  # fmt: skip
    return results


def code_version() -> str:
    """Short git commit of the working tree, marked ``-dirty`` when it has local changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit  # fmt: skip


PLACEBO_NAME: Final[str] = "placebo noise column"
PLACEBO_COLUMN: Final[str] = "placebo_noise"


def with_placebo(data: ExperimentData, seed: int = SEED) -> ExperimentData:
    """``data`` with one more input: standard-normal noise keyed on the game id.

    A game gets the same value wherever it appears: in either gate, in any suite and in
    either frame, however the rows are ordered or cut.
    """
    hashed = pd.util.hash_array(data.game_ids.to_numpy(dtype=np.int64) ^ seed)
    noise = ndtri(((hashed >> np.uint64(11)) + 0.5) / 2.0**53)
    return data._replace(features=data.features.assign(**{PLACEBO_COLUMN: noise}))


def placebo_entry(baseline: CatalogEntry) -> CatalogEntry:
    """The baseline's model under the placebo's name (it is run on :func:`with_placebo` data)."""
    spec = baseline.spec.model_copy(
        update={
            "name": PLACEBO_NAME,
            "description": "the baseline plus one column of noise",
            "parameters": {**baseline.spec.parameters, "placebo_seed": SEED},
        }
    )
    return baseline._replace(spec=spec)


def suite_entries(suite: Suite, only: list[str] | None, placebo: bool) -> list[CatalogEntry]:
    """The baseline first, then the experiments to score (the placebo last, if asked for).

    Raises:
        ValueError: If ``only`` names an experiment the suite does not have.
    """
    catalog = experiment_catalog(suite)
    names = [entry.spec.name for entry in catalog]
    if unknown := sorted(set(only or ()) - set(names)):
        raise ValueError(f"suite {suite} has no experiment {unknown}; it has {names}")
    chosen = [entry for entry in catalog[1:] if not only or entry.spec.name in only]
    if placebo:
        chosen.append(placebo_entry(catalog[0]))
    return [catalog[0], *chosen]


def run_suite(
    connection: duckdb.DuckDBPyConnection,
    suite: Suite,
    only: list[str] | None = None,
    selection_only: bool = False,
    placebo: bool = False,
) -> list[ExperimentResult]:
    """Run ``suite`` (or the named experiments of it) against its baseline.

    With ``selection_only`` (the first gate) the data stop at the selection period, so no
    confirmation game is predicted and no result can count as adopted. With ``placebo``, the
    baseline plus a noise column is scored too.
    """
    entries = suite_entries(suite, only, placebo)
    baseline_entry = entries[0]
    datasets: dict[tuple[bool, bool], ExperimentData] = {}
    protocol = SUITE_PROTOCOLS[suite]
    last_season = (
        protocol.selection_last_season if selection_only else protocol.confirmation_last_season
    )
    scored_periods: tuple[Period, ...] = ("selection",) if selection_only else ALL_PERIODS
    v2_suite = suite in ("v2", "offset_v2") or FAMILY_SUITES.get(suite, (None, ""))[1] == "v2"

    def data_for(entry: CatalogEntry) -> ExperimentData:
        key = (v2_suite or entry.v2_frame, entry.all_months)
        if key not in datasets:
            family_columns = FAMILY_SUITES[suite][0].columns if suite in FAMILY_SUITES else ()
            if key[0]:
                data = v2_data(connection, entry.all_months, family_columns)
            else:
                data = compact_data(
                    connection,
                    include_market=suite == "market",
                    extra_game_features=family_columns,
                )
            datasets[key] = data_through(data, last_season)
        data = datasets[key]
        return with_placebo(data) if entry.spec.name == PLACEBO_NAME else data

    def predict(entry: CatalogEntry) -> pd.DataFrame:
        if entry.predictions is None:
            return out_of_sample(data_for(entry), entry.builder)
        return entry.predictions(connection, data_for(entry))

    baseline = predict(baseline_entry)
    version, run_at = code_version(), datetime.now()
    results = []
    for entry in entries:
        if only and entry.spec.name not in {*only, PLACEBO_NAME}:
            continue
        predictions = baseline if entry is baseline_entry else predict(entry)
        results.append(
            ExperimentResult(
                experiment_id=uuid.uuid4().hex,
                run_at=run_at,
                code_version=version,
                spec=entry.spec,
                baseline=baseline_entry.spec.name,
                seed=SEED,
                protocol=protocol,
                periods=score_experiment(predictions, baseline, protocol, scored_periods),
            )
        )
    return results


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------
EXPERIMENTS_TABLE: Final[str] = "meta.model_experiments"


def ensure_experiment_table(connection: duckdb.DuckDBPyConnection) -> None:
    """Create :data:`EXPERIMENTS_TABLE` (one row per experiment and period) if absent."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS meta")
    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS {EXPERIMENTS_TABLE} (
            experiment_id VARCHAR, run_at TIMESTAMP, code_version VARCHAR, suite VARCHAR,
            name VARCHAR, description VARCHAR, parameters VARCHAR, baseline VARCHAR,
            seed INTEGER, protocol VARCHAR, period VARCHAR, games INTEGER, brier DOUBLE,
            log_loss DOUBLE, roc_auc DOUBLE, accuracy DOUBLE, calibration_slope DOUBLE,
            calibration_intercept DOUBLE, brier_difference DOUBLE, ci_low DOUBLE,
            ci_high DOUBLE, seasons_improved INTEGER, seasons INTEGER, meets_rule BOOLEAN,
            adopted BOOLEAN
        )""")
    for column in ("reliability", "resolution"):  # added 2026-12-12; earlier rows stay NULL
        connection.execute(
            f"ALTER TABLE {EXPERIMENTS_TABLE} ADD COLUMN IF NOT EXISTS {column} DOUBLE"
        )


def result_rows(results: list[ExperimentResult]) -> pd.DataFrame:
    """Flatten results into :data:`EXPERIMENTS_TABLE` rows."""
    rows = []
    for result in results:
        for period, scores in result.periods.items():
            rows.append(
                {
                    "experiment_id": result.experiment_id, "run_at": result.run_at,
                    "code_version": result.code_version, "suite": result.spec.suite,
                    "name": result.spec.name, "description": result.spec.description,
                    "parameters": json.dumps(result.spec.parameters, sort_keys=True),
                    "baseline": result.baseline, "seed": result.seed,
                    "protocol": result.protocol.model_dump_json(), "period": period,
                    **scores.model_dump(), "adopted": result.adopted,
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def record_results(connection: duckdb.DuckDBPyConnection, results: list[ExperimentResult]) -> int:
    """Append ``results`` to :data:`EXPERIMENTS_TABLE`; return the rows written."""
    ensure_experiment_table(connection)
    rows = result_rows(results)
    connection.register("_experiment_rows", rows)
    try:
        connection.execute(
            f"INSERT INTO {EXPERIMENTS_TABLE} BY NAME SELECT * FROM _experiment_rows"
        )
    finally:
        connection.unregister("_experiment_rows")
    return len(rows)


def load_history(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every recorded experiment row, newest first (empty if nothing is recorded yet)."""
    exists = connection.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_schema = 'meta' AND table_name = 'model_experiments'"
    ).fetchone()
    if not exists or not exists[0]:
        return pd.DataFrame()
    return connection.execute(
        f"SELECT * FROM {EXPERIMENTS_TABLE} ORDER BY run_at DESC, suite, name, period"
    ).df()


def format_results(results: list[ExperimentResult]) -> str:
    """A compact comparison table."""
    table = result_rows(results)[
        ["name", "period", "games", "brier", "brier_difference", "ci_low", "ci_high", "seasons_improved",
         "seasons", "log_loss", "roc_auc", "accuracy", "calibration_slope", "meets_rule", "adopted"]
    ]  # fmt: skip
    return table.round(5).to_string(index=False)


def main(argv: list[str] | None = None) -> int:
    """Run a pre-registered experiment suite and print its comparison table.

    ``--only`` runs some of its experiments, ``--selection-only`` stops at the selection
    period, ``--placebo`` adds a noise column, ``--record`` stores the results in the
    warehouse, and ``--history`` lists the recorded ones.
    """
    parser = argparse.ArgumentParser(description="Pre-registered model experiments")
    parser.add_argument("--suite", choices=get_args(Suite))
    parser.add_argument("--only", nargs="+", help="run only these experiment names")
    parser.add_argument("--record", action="store_true", help="record results in the warehouse")
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help="first gate: stop at the selection period, predicting no confirmation game",
    )
    parser.add_argument("--placebo", action="store_true", help="also score a noise column")
    parser.add_argument("--history", action="store_true", help="print recorded experiments")
    args = parser.parse_args(argv)
    if args.history:
        with connect(read_only=True) as connection:
            print(load_history(connection).to_string(index=False))
        return 0
    if args.suite is None:
        parser.error("--suite is required unless --history is given")
    # the suite only reads; the write lock (which shuts every other process out of the
    # warehouse) is taken just long enough to record the finished results
    with connect(read_only=True) as connection:
        results = run_suite(connection, args.suite, args.only, args.selection_only, args.placebo)
    print(format_results(results))
    if args.record:
        with connect(read_only=False) as connection:
            print(f"recorded {record_results(connection, results)} rows in {EXPERIMENTS_TABLE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
