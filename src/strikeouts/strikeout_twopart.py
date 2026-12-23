"""Starting-pitcher strikeouts as batters faced times strikeouts per batter.

In plain words: predicts strikeouts in two steps: how many batters the pitcher will face, then how
often each strikes out.

A starter's strikeouts are the product of two things that behave differently: how many batters he
faces (his workload: openers, short leashes, blowouts) and how often he strikes one out (his
skill against that lineup). Across 48,000 starts the two are uncorrelated (0.001), so the
expected strikeouts are their product::

    E[strikeouts] = E[batters faced] * E[strikeouts per batter]

The one-part models learn both in a single count. This module fits them apart:

* **batters faced**: the totals recipe on a count (:func:`~src.totals.total_models.build_total_ensemble`
  with the ``batters`` column as the target);
* **strikeouts per batter**: each member is fitted to ``strikeouts / batters`` with the start's
  batters faced as its weight, which is a Poisson model with batters faced as the exposure. A start
  that ended after three batters therefore counts for three batters of evidence, not for a whole
  start, and workload noise stays out of the rate.

Each member's product with the batters-faced model is recalibrated on the calibration slice and the
products are blended, as :func:`~src.totals.total_models.build_total_ensemble` does for one part.

Leakage. A start's own batters faced is in the frame (:data:`BATTERS_COLUMN`) because the fit
needs it as a target and a weight. The fitted model reads only the numeric inputs it was fitted
on, never that column, so a test start's batters faced cannot reach its prediction (a test
scrambles it). Both parts are fitted on earlier seasons only, as in the other walk-forwards.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.modeling.run_models import (
    CALIBRATION_FRACTION,
    N_JOBS,
    SEED,
    Features,
    fold_slices,
    optimize_ensemble_weights,
)
from src.strikeouts import strikeout_backtest, strikeout_features, strikeout_models
from src.totals import total_models
from src.totals.total_models import (
    MeanEnsemble,
    MeanModel,
    Means,
    TotalRunsModel,
    Totals,
    build_total_ensemble,
    fit_dispersion,
    recalibrate,
)

BATTERS_COLUMN: Final[str] = "batters"
"""The start's own batters faced: a target and a weight for the fit, never a prediction input."""


# ---------------------------------------------------------------------------
# Members
# ---------------------------------------------------------------------------
def _glm(alpha: float) -> Pipeline:
    return Pipeline(
        [("scaler", StandardScaler()), ("glm", PoissonRegressor(alpha=alpha, max_iter=3000))]
    )


# The batters-faced count averages 22, against 4.8 strikeouts: a Poisson booster's leaf weight
# (min_child_weight) is a sum of means, so it is scaled by that ratio to keep leaves about as
# large, in starts, as the strikeout model's.
BATTERS_LEAF_WEIGHT: Final[float] = 4500.0


def default_batters_estimators() -> dict[str, object]:
    """The strikeout preset's four members, for the batters-faced count."""
    depth = strikeout_models.PRESET_TREE_DEPTH
    return {
        "Poisson GLM": _glm(BATTERS_GLM_ALPHA),
        "XGBoost": XGBRegressor(
            objective="count:poisson", n_estimators=600, max_depth=depth, learning_rate=0.03,
            min_child_weight=BATTERS_LEAF_WEIGHT, reg_lambda=50, subsample=0.7,
            colsample_bytree=0.5, max_delta_step=0.7, random_state=SEED, n_jobs=N_JOBS,
            verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            objective="poisson", n_estimators=600, num_leaves=2**depth, max_depth=depth,
            learning_rate=0.03, min_child_samples=200, reg_lambda=50, subsample=0.7,
            subsample_freq=1, colsample_bytree=0.5, random_state=SEED, verbose=-1, n_jobs=N_JOBS,
        ),
        "CatBoost": CatBoostRegressor(
            loss_function="RMSE", iterations=600, depth=depth, learning_rate=0.05,
            l2_leaf_reg=30, rsm=0.5, verbose=False, random_seed=SEED,
            allow_writing_files=False, thread_count=N_JOBS,
        ),
    }  # fmt: skip


def default_rate_estimators() -> dict[str, object]:
    """The strikeout preset's four members, for strikeouts per batter (fitted with weights).

    A weighted Poisson fit of the rate has the same leaf sizes as the strikeout model's
    (weight times rate is about the strikeouts), so the preset's settings carry over unchanged.
    """
    members = strikeout_models.default_strikeout_estimators()
    members["Poisson GLM"] = _glm(RATE_GLM_ALPHA)
    return members


RATE_GLM_ALPHA: Final[float] = 0.0002
BATTERS_GLM_ALPHA: Final[float] = 0.005
"""L2 strengths (standardised inputs) of the preset-sized GLM members. Not tuned: the strikeout
preset's 0.001 scaled so the penalty keeps its strength against the data. A Poisson fit's
information per start is its mean, so the rate part (about 4.8 strikeouts per start) takes the
penalty times 4.8 / 22.3 and the batters-faced part (22.3 per start) divides by it."""

COMPACT_BATTERS_ALPHA: Final[float] = 0.01
COMPACT_RATE_ALPHA: Final[float] = 0.03
"""L2 strengths of the compact two-part model's GLMs, chosen on the 2017-2021 folds with the
frame cut at 2021 (mean squared error of the walk-forward; the one-part compact GLM scores
5.4093). Rows are the batters-faced strengths 0.01, 0.1, 1 and 3, columns the rate strengths
0.01, 0.03, 0.1, 0.3 and 1:
    0.01  5.3970 5.3907 5.3955 5.4483 5.6687
    0.1   5.3970 5.3907 5.3954 5.4479 5.6679
    1     5.3988 5.3919 5.3953 5.4458 5.6633
    3     5.4014 5.3937 5.3954 5.4435 5.6579
The batters-faced strength hardly matters; the rate wants about 0.03."""


def compact_estimators(
    batters_alpha: float = COMPACT_BATTERS_ALPHA, rate_alpha: float = COMPACT_RATE_ALPHA
) -> tuple[dict[str, object], dict[str, object]]:
    """The compact two-part model: a Poisson GLM for each part, on the twelve compact inputs."""
    return {"Poisson GLM": _glm(batters_alpha)}, {"Poisson GLM": _glm(rate_alpha)}


def fit_rate_member(
    estimator: object, inputs: Features, strikeouts: Totals, batters: Totals
) -> MeanModel:
    """A copy of ``estimator`` fitted to strikeouts per batter, weighted by batters faced.

    Starts with no batter faced get weight 0 (their rate is undefined).
    """
    exposure = batters.to_numpy(np.float64)
    rate = np.divide(
        strikeouts.to_numpy(np.float64), exposure, out=np.zeros(len(exposure)), where=exposure > 0
    )
    member = clone(estimator)
    if isinstance(member, Pipeline):
        member.fit(inputs, rate, **{f"{member.steps[-1][0]}__sample_weight": exposure})
    else:
        member.fit(inputs, rate, sample_weight=exposure)
    fitted: MeanModel = member
    return fitted


# ---------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------
class ProductMean:
    """Expected batters faced times expected strikeouts per batter.

    Reads only ``columns`` of the frame it is given, so extra columns (the start's own batters
    faced among them) never reach either part.
    """

    def __init__(self, columns: Sequence[str], batters: MeanModel, rate: MeanModel) -> None:
        """Store the inputs' names and the two fitted parts."""
        self.columns = list(columns)
        self.batters = batters
        self.rate = rate

    def fit(self, features: Features, totals: Totals | None = None) -> ProductMean:
        """Nothing to fit: both parts already are."""
        return self

    def predict(self, features: Features) -> Means:
        """Each start's expected strikeouts."""
        inputs = features[self.columns]
        batters = np.asarray(self.batters.predict(inputs), dtype=np.float64)
        rate = np.asarray(self.rate.predict(inputs), dtype=np.float64)
        product: Means = batters * rate
        return product


class TwoPartBuilder:
    """A :data:`~src.totals.total_models.TotalBuilder`: batters faced times strikeouts per batter.

    The features it is given carry :data:`BATTERS_COLUMN` after the numeric inputs
    (:func:`twopart_inputs`). The batters-faced part is the totals recipe on that column; each rate
    member is fitted with batters faced as its weight; the products are recalibrated on the
    calibration slice and blended there, and the negative-binomial size is fitted around the blend.
    """

    def __init__(
        self,
        batters_estimators: Mapping[str, object] | None = None,
        rate_estimators: Mapping[str, object] | None = None,
    ) -> None:
        """Remember the members of each part (the strikeout preset's by default)."""
        self.batters_estimators = (
            batters_estimators if batters_estimators is not None else default_batters_estimators()
        )
        self.rate_estimators = (
            rate_estimators if rate_estimators is not None else default_rate_estimators()
        )
        self.last: ProductBlend | None = None

    def __call__(
        self, x_fit: Features, y_fit: Totals, x_cal: Features, y_cal: Totals
    ) -> TotalRunsModel:
        """Fit both parts on the fit slice, then recalibrate and blend on the calibration slice."""
        columns = [column for column in x_fit.columns if column != BATTERS_COLUMN]
        batters_fit = x_fit[BATTERS_COLUMN].astype(int)
        batters_cal = x_cal[BATTERS_COLUMN].astype(int)
        batters_model = build_total_ensemble(
            x_fit[columns], batters_fit, x_cal[columns], batters_cal, self.batters_estimators
        )
        members = [
            recalibrate(
                ProductMean(
                    columns,
                    batters_model,
                    fit_rate_member(estimator, x_fit[columns], y_fit, batters_fit),
                ),
                x_cal,
                y_cal,
            )
            for estimator in self.rate_estimators.values()
        ]
        weights = optimize_ensemble_weights([member.predict(x_cal) for member in members], y_cal)
        blend = MeanEnsemble(members, weights)
        self.last = ProductBlend(batters_model, blend, list(self.rate_estimators))
        return TotalRunsModel(blend, fit_dispersion(y_cal, blend.predict(x_cal)))


class ProductBlend:
    """What the latest fold fitted: the batters-faced model, the blend, and the rate members' names."""

    def __init__(
        self, batters_model: TotalRunsModel, blend: MeanEnsemble, names: Sequence[str]
    ) -> None:
        """Keep the parts for inspection."""
        self.batters_model = batters_model
        self.blend = blend
        self.names = list(names)

    def weights(self) -> dict[str, float]:
        """The blend weight of each rate member."""
        return dict(zip(self.names, self.blend.weights.tolist(), strict=True))


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def twopart_inputs(frame: pd.DataFrame, columns: Sequence[str]) -> Features:
    """``columns`` plus the start's own batters faced, which the builder uses to fit and only to fit.

    Raises:
        ValueError: If a numeric input is the batters column.
    """
    if BATTERS_COLUMN in columns:
        raise ValueError(f"{BATTERS_COLUMN!r} is the start's own result; it cannot be an input")
    return frame[[*columns, BATTERS_COLUMN]]


def walk_forward_twopart(
    frame: pd.DataFrame,
    columns: Sequence[str],
    builder: TwoPartBuilder | None = None,
) -> pd.DataFrame:
    """:func:`~src.strikeouts.strikeout_models.walk_forward_strikeouts` with the two-part model."""
    return strikeout_models.walk_forward_strikeouts(
        twopart_inputs(frame, columns),
        frame[strikeout_features.STRIKEOUT_COLUMN],
        frame[strikeout_features.SEASON_COLUMN],
        builder=builder if builder is not None else TwoPartBuilder(),
    )


def out_of_sample_twopart(
    frame: pd.DataFrame,
    columns: Sequence[str],
    test_season: int,
    builder: TwoPartBuilder | None = None,
) -> strikeout_backtest.SeasonStrikeouts:
    """:func:`~src.strikeouts.strikeout_backtest.out_of_sample_strikeouts` with the two-part model.

    The same predictions as that season's :func:`walk_forward_twopart` fold, keyed by start.
    """
    twopart_inputs(frame, columns)  # refuses the batters column as an input
    return strikeout_backtest.out_of_sample_strikeouts(
        frame,
        [*columns, BATTERS_COLUMN],
        test_season,
        builder=builder if builder is not None else TwoPartBuilder(),
    )


def fit_twopart(
    starts: pd.DataFrame,
    columns: Sequence[str],
    medians: pd.Series[float],
    builder: TwoPartBuilder | None = None,
) -> TotalRunsModel:
    """The two-part model fitted on ``starts``, the latest of them as the calibration slice.

    ``medians`` fill the missing inputs, so the fitted model and the values saved with it agree.
    The model reads only ``columns``, so it scores rows without the batters column.
    """
    inputs = twopart_inputs(starts, columns).fillna(medians).fillna(0).reset_index(drop=True)
    strikeouts = starts[strikeout_features.STRIKEOUT_COLUMN].reset_index(drop=True)
    slices = fold_slices((inputs, strikeouts), inputs.iloc[:0], CALIBRATION_FRACTION)
    build = builder if builder is not None else TwoPartBuilder()
    return build(slices.x_fit, slices.y_fit, slices.x_cal, slices.y_cal)


def batters_walk_forward(
    frame: pd.DataFrame, columns: Sequence[str], estimators: Mapping[str, object] | None = None
) -> pd.DataFrame:
    """Out-of-sample expected batters faced per start, season by season (the first part alone).

    One row per test start: ``season``, ``label`` (batters faced), ``mean`` and ``size``.
    """
    return total_models.walk_forward_totals(
        frame[list(columns)],
        frame[BATTERS_COLUMN].astype(int),
        frame[strikeout_features.SEASON_COLUMN],
        builder=lambda x_fit, y_fit, x_cal, y_cal: build_total_ensemble(
            x_fit,
            y_fit,
            x_cal,
            y_cal,
            estimators if estimators is not None else default_batters_estimators(),
        ),
    )
