"""Starting-pitcher strikeouts: model search, the strikeout distribution and walk-forward evaluation.

In plain words: trains and tests the model that predicts a starting pitcher's strikeouts.

A starter's strikeouts are a count, like a game's total runs, so this module runs the totals
machinery (:mod:`src.totals.total_models`) on starts instead of games: the same search on
fit / calibration / selection slices scored by squared error, identity or straight-line
recalibration, the boosters blended with weights fitted on the calibration slice, shrinkage
toward the training mean, a negative-binomial distribution around each expected count (its size
fitted on held-out rows; a size near 1000 is a Poisson), and the winner chosen on the selection
slice. The distribution gives the chance of going over a prop line (4.5 strikeouts and so on).

What differs from the totals is the registry (:func:`build_strikeout_registry`: the same
families, with search budgets sized for about 48,000 starts), the saved-search files (their own
prefix and registry fingerprint), and the one-part fixed presets
(:func:`default_strikeout_estimators`, :func:`compact_strikeout_estimators`; walk-forward and the
backtest use :mod:`src.strikeouts.strikeout_twopart` since 2026-12-21). Every split is
positional, so rows must be in time order (both starts of a game share a first pitch; their
order is fixed by :func:`src.strikeouts.strikeout_features.order_starts`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Final, NamedTuple

import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sports_core.model_lists import ModelSpec, count_models, specs_fingerprint
from xgboost import XGBRegressor

from src.modeling import store_common
from src.modeling.model_runs import environment, input_hash
from src.modeling.model_store import SEARCHES_DIR
from src.modeling.run_models import N_JOBS, SEED, Features
from src.totals import total_models
from src.totals.total_models import (
    FoldPrediction,
    TotalBuilder,
    TotalRunsModel,
    Totals,
    TotalSearchResult,
    build_total_ensemble,
)
from src.totals.total_models import (
    paired_squared_error_difference as paired_squared_error_difference,
)

StrikeoutModel = TotalRunsModel
"""A fitted mean model with the negative-binomial size of the strikeouts around it."""
StrikeoutSearchResult = TotalSearchResult
"""Everything :func:`run_strikeout_models` produces (the totals search's result)."""
Strikeouts = Totals
STRIKEOUT_SEARCH_PREFIX: Final[str] = "strikeout_search_"
"""File-name prefix of saved strikeout searches, so they never mix with the other searches."""


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


def build_strikeout_registry() -> dict[str, ModelSpec]:
    """The families :func:`run_strikeout_models` searches (:func:`sports_core.model_lists.count_models`)."""
    return count_models(SEED)


def run_strikeout_models(
    x_train: Features,
    x_test: Features,
    y_train: Strikeouts,
    y_test: Strikeouts,
    registry: Mapping[str, ModelSpec] | None = None,
    show_progress: bool = True,
) -> StrikeoutSearchResult:
    """:func:`src.totals.total_models.run_total_models` with :func:`build_strikeout_registry`.

    Args:
        x_train: Training features, in time order, with no missing values.
        x_test: Holdout features.
        y_train: Training strikeouts aligned to ``x_train``.
        y_test: Holdout strikeouts aligned to ``x_test``.
        registry: Families to search; defaults to :func:`build_strikeout_registry`.
        show_progress: Show a bar counting the families searched so far.
    """
    return total_models.run_total_models(
        x_train,
        x_test,
        y_train,
        y_test,
        registry=registry if registry is not None else build_strikeout_registry(),
        show_progress=show_progress,
    )


# ---------------------------------------------------------------------------
# Saved searches
# ---------------------------------------------------------------------------
class SavedStrikeoutSearch(NamedTuple):
    """A strikeout search as written to disk, with what is needed to trust it on load."""

    result: StrikeoutSearchResult
    input_hash: str
    environment: dict[str, str]
    saved_at: datetime
    registry: str


def registry_fingerprint(registry: Mapping[str, ModelSpec] | None = None) -> str:
    """SHA-256 of the families, their estimators, search spaces and budgets.

    A saved search is reused only under the same registry, so widening a search space or a
    budget runs the search again instead of quietly loading the old one.
    """
    specs = registry if registry is not None else build_strikeout_registry()
    return specs_fingerprint(specs, "strikeouts|")


def strikeout_search_path(
    features: pd.DataFrame, strikeouts: Strikeouts, directory: Path = SEARCHES_DIR
) -> Path:
    """Where the search for exactly these features and strikeouts is (or would be) saved."""
    return store_common.search_file(directory, STRIKEOUT_SEARCH_PREFIX, features, strikeouts)


def save_strikeout_search(
    result: StrikeoutSearchResult,
    features: pd.DataFrame,
    strikeouts: Strikeouts,
    directory: Path = SEARCHES_DIR,
) -> Path:
    """Write a whole strikeout search, replacing an earlier one for the same data."""
    saved = SavedStrikeoutSearch(
        result,
        input_hash(features, strikeouts),
        environment(),
        datetime.now(),
        registry_fingerprint(),
    )
    return store_common.write_search(saved, strikeout_search_path(features, strikeouts, directory))


def load_strikeout_search(
    features: pd.DataFrame,
    strikeouts: Strikeouts,
    directory: Path = SEARCHES_DIR,
    *,
    allow_version_mismatch: bool = False,
) -> StrikeoutSearchResult:
    """The search saved for exactly these features and strikeouts, under the current registry.

    Raises:
        ModelLoadError: If none was saved for this data, it was run with other families or
            search spaces, or it was built with other library versions (unless
            ``allow_version_mismatch``).
    """
    saved = store_common.read_search(
        strikeout_search_path(features, strikeouts, directory),
        SavedStrikeoutSearch,
        registry=registry_fingerprint(),
        kind="strikeout",
        label_name="strikeouts",
        allow_version_mismatch=allow_version_mismatch,
    )
    return saved.result


# ---------------------------------------------------------------------------
# Walk-forward and the backtest predictions
# ---------------------------------------------------------------------------
PRESET_GLM_ALPHA: Final[float] = 0.001
"""L2 strength of the preset's Poisson GLM (standardised inputs). Chosen on the 2017-2021 folds
with the frame cut at 2021 (mean squared error of a lone GLM at 0.0003, 0.001, 0.003, 0.01 and
0.03: 5.3389, 5.3369, 5.3422, 5.3576, 5.3592)."""
PRESET_TREE_DEPTH: Final[int] = 3
"""Depth of the preset's boosters. Unlike the totals (stumps), interactions pay here: a
strikeout count is a rate times a workload. On the 2017-2021 folds, 600 trees at depth 1, 2, 3
and 4 scored 5.2498, 5.2373, 5.2322 and 5.2274 (depth 4 with 1,200 trees 5.2569); the middle
depth is kept, as the last steps are within noise."""


def default_strikeout_estimators() -> dict[str, object]:
    """Fixed walk-forward members: a Poisson GLM and the three boosters at depth 3.

    The totals preset's members (strong L2, row and column sampling) with deeper trees
    (:data:`PRESET_TREE_DEPTH`), fixed rather than searched per fold so walk-forward stays fast.
    Under a Poisson objective the trees add up on the log scale, so a strikeout rate and a
    workload multiply, and depth 3 lets their effects interact further.
    """
    return {
        "Poisson GLM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("glm", PoissonRegressor(alpha=PRESET_GLM_ALPHA, max_iter=3000)),
            ]
        ),
        "XGBoost": XGBRegressor(
            objective="count:poisson", n_estimators=600, max_depth=PRESET_TREE_DEPTH,
            learning_rate=0.03,
            min_child_weight=1000, reg_lambda=50, subsample=0.7, colsample_bytree=0.5,
            max_delta_step=0.7, random_state=SEED, n_jobs=N_JOBS, verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            objective="poisson", n_estimators=600, num_leaves=2**PRESET_TREE_DEPTH,
            max_depth=PRESET_TREE_DEPTH, learning_rate=0.03,
            min_child_samples=200, reg_lambda=50, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.5, random_state=SEED, verbose=-1, n_jobs=N_JOBS,
        ),
        "CatBoost": CatBoostRegressor(
            loss_function="RMSE", iterations=600, depth=PRESET_TREE_DEPTH, learning_rate=0.05,
            l2_leaf_reg=30, rsm=0.5, verbose=False, random_seed=SEED,
            allow_writing_files=False, thread_count=N_JOBS,
        ),
    }  # fmt: skip


def build_strikeout_ensemble(
    x_fit: Features,
    y_fit: Strikeouts,
    x_cal: Features,
    y_cal: Strikeouts,
    estimators: Mapping[str, object] | None = None,
) -> StrikeoutModel:
    """:func:`src.totals.total_models.build_total_ensemble` with the strikeout preset."""
    return build_total_ensemble(
        x_fit,
        y_fit,
        x_cal,
        y_cal,
        estimators if estimators is not None else default_strikeout_estimators(),
    )


COMPACT_GLM_ALPHA: Final[float] = 3.0
"""L2 strength of the compact model's Poisson GLM (standardised inputs). Chosen on the 2017-2021
folds with the frame cut at 2021 (0.03, 0.3, 1, 3, 10, 30: 5.4367, 5.4295, 5.4190, 5.4099,
5.4132, 5.4286); its twelve inputs overlap, so it wants a strong penalty."""


def compact_strikeout_estimators() -> dict[str, object]:
    """The compact baseline: one Poisson GLM on the twelve compact inputs."""
    return {
        "Poisson GLM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("glm", PoissonRegressor(alpha=COMPACT_GLM_ALPHA, max_iter=3000)),
            ]
        )
    }


def build_compact_strikeout_model(
    x_fit: Features, y_fit: Strikeouts, x_cal: Features, y_cal: Strikeouts
) -> StrikeoutModel:
    """:func:`build_strikeout_ensemble` with the single GLM of :func:`compact_strikeout_estimators`."""
    return build_total_ensemble(x_fit, y_fit, x_cal, y_cal, compact_strikeout_estimators())


def walk_forward_strikeouts(
    features: Features,
    strikeouts: Strikeouts,
    seasons: pd.Series[int],
    builder: TotalBuilder = build_strikeout_ensemble,
    min_train_seasons: int = 1,
) -> pd.DataFrame:
    """Per-start out-of-sample means, season by season with an expanding window.

    :func:`src.totals.total_models.walk_forward_totals` with the strikeout preset: each season is
    predicted by a model fitted on every earlier season.

    Returns:
        One row per test start, indexed like ``features``: ``season``, ``label`` (the actual
        strikeouts), ``mean`` and ``size``.
    """
    return total_models.walk_forward_totals(
        features, strikeouts, seasons, builder=builder, min_train_seasons=min_train_seasons
    )


def strikeout_season_table(
    starts: pd.DataFrame, strikeouts: Strikeouts, seasons: pd.Series[int]
) -> pd.DataFrame:
    """Season-by-season scores of :func:`walk_forward_strikeouts` output, with the baseline.

    ``baseline_mse`` predicts every start at the earlier seasons' mean strikeouts.
    """
    return total_models.total_season_table(starts, strikeouts, seasons)


def fold_strikeouts(
    train: tuple[Features, Strikeouts],
    x_test: Features,
    builder: TotalBuilder = build_strikeout_ensemble,
) -> FoldPrediction:
    """Fit on ``train`` (time-ordered fit/calibration split) and predict ``x_test``."""
    return total_models.fold_totals(train, x_test, builder)


SELECTION_LAST_SEASON: Final[int] = 2021
"""Model choices are read off the folds up to this season; later seasons only confirm them."""


def _mean_season_mse(
    frame: pd.DataFrame, columns: list[str], target: str, season_column: str, builder: TotalBuilder
) -> pd.Series[float]:
    games = walk_forward_strikeouts(frame[columns], frame[target], frame[season_column], builder)
    table = strikeout_season_table(games, frame[target], frame[season_column])
    mse: pd.Series[float] = table["mse"]
    return mse


def group_ablation(
    frame: pd.DataFrame,
    groups: Mapping[str, Sequence[str]],
    target: str,
    season_column: str,
    builder: TotalBuilder = build_strikeout_ensemble,
) -> pd.DataFrame:
    """Walk-forward squared error of the full input set, without each group, and grown group by group.

    The choosing folds (up to :data:`SELECTION_LAST_SEASON`) are fitted on a frame cut at that
    season, so a later season never informs them; the confirming folds (later seasons) are
    fitted on the whole frame.

    Returns:
        One row per input set: ``inputs``, ``mse_choose`` (mean over the choosing folds),
        ``mse_confirm`` (mean over the later folds), and each one's change against the full set
        (positive = worse without the group, so the group helps).
    """
    choosing = frame[frame[season_column] <= SELECTION_LAST_SEASON].reset_index(drop=True)
    names = list(groups)
    sets: dict[str, list[str]] = {"all groups": [c for g in names for c in groups[g]]}
    for name in names:
        sets[f"without {name}"] = [c for g in names if g != name for c in groups[g]]
    for size in range(1, len(names)):
        sets[" + ".join(names[:size])] = [c for g in names[:size] for c in groups[g]]
    scores: dict[str, tuple[int, float, float]] = {}
    for label, columns in sets.items():
        unique = list(dict.fromkeys(columns))
        choose = _mean_season_mse(choosing, unique, target, season_column, builder)
        confirm = _mean_season_mse(frame, unique, target, season_column, builder)
        later = confirm[confirm.index > SELECTION_LAST_SEASON]
        scores[label] = (len(unique), float(choose.mean()), float(later.mean()))
    _, full_choose, full_confirm = scores["all groups"]
    table = pd.DataFrame.from_dict(
        scores, orient="index", columns=["n_inputs", "mse_choose", "mse_confirm"]
    )
    table.index.name = "inputs"
    table["change_choose"] = table["mse_choose"] - full_choose
    table["change_confirm"] = table["mse_confirm"] - full_confirm
    return table
