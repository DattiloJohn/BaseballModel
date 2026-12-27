"""Search for the best feature-window lengths by walk-forward Brier score.

In plain words: finds how many recent games to look back over when judging form.

Sweeps the window knobs of the feature pipeline — the team rolling-average window, the
starting-pitcher Statcast window, the bullpen-usage window and the schedule-density
window — one dimension at a time with the others at their defaults. Each candidate
rebuilds the features, prepares the same model frame the notebooks train on (March-May
excluded) and scores the curated feature set with the leakage-safe, season-by-season
:func:`~src.modeling.run_models.walk_forward_validation`.

The signal is thin (recorded models score about 0.241 Brier against a 0.249 base rate), so differences
between windows are often within noise: the report prints each dimension's spread so a
"winner" can be judged. Lower Brier is better.

    python -m src.modeling.tune_windows
    python -m src.modeling.tune_windows --dims rolling sp        # only some dimensions
    python -m src.modeling.tune_windows --feature-set v1         # score the v1 set instead of v2
    python -m src.modeling.tune_windows --full-ensemble          # slow: the deployed ensemble
    python -m src.modeling.tune_windows --out data/window_sweep.csv

By default candidates are scored with a fast single calibrated HistGradientBoosting
model, which is good enough to *rank* windows.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Final, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier

from src.core.config import get_logger
from src.features.data_pipeline import (
    DEFAULT_FEATURE_WINDOWS,
    FeatureWindowSettings,
    build_game_features,
)
from src.features.feature_sets import (
    LABEL_COLUMN,
    MODELED_BULLPEN_WINDOW,
    SEASON_COLUMN,
    FeatureSetVersion,
    build_feature_set,
    lineup_feature_columns,
    prepare_model_frame,
)
from src.modeling.reporting import print_sweep_report
from src.modeling.run_models import (
    SEED,
    EstimatorBuilder,
    Features,
    Labels,
    build_calibrated_ensemble,
    calibrate_prefit,
    walk_forward_validation,
)
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

WindowDimension = Literal["rolling", "sp", "bullpen", "rest"]
DIMENSIONS: Final[tuple[WindowDimension, ...]] = ("rolling", "sp", "bullpen", "rest")


class WindowSearchSpace(BaseModel):
    """Candidate lengths for each swept window."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rolling: tuple[int, ...] = (20, 30, 40, 45, 55, 70, 90, 120, 162)
    """Team rolling-average window, in games."""
    sp: tuple[int, ...] = (20, 30, 40, 50, 60, 75, 90)
    """Starting-pitcher Statcast window, in starts."""
    bullpen: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 10)
    """The single bullpen-usage window the model uses, in games."""
    rest: tuple[int, ...] = (1, 3, 5, 7, 10, 14, 21)
    """The single game-density window used per candidate, in days."""

    def candidates(self, dimension: WindowDimension) -> tuple[int, ...]:
        """The grid for ``dimension``."""
        grid: tuple[int, ...] = getattr(self, dimension)
        return grid


DEFAULT_SEARCH_SPACE: Final[WindowSearchSpace] = WindowSearchSpace()
BASELINE_WINDOWS: Final[FeatureWindowSettings] = DEFAULT_FEATURE_WINDOWS.model_copy(
    update={"bullpen_windows": (MODELED_BULLPEN_WINDOW,)}
)
"""Defaults for the dimensions not being swept (the model uses one bullpen window)."""


class WindowSweepResult(BaseModel):
    """Walk-forward score of one window candidate."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    dimension: WindowDimension
    value: int
    brier: float
    n_features: int
    seconds: float


def fast_calibrated_model(
    x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels
) -> CalibratedClassifierCV:
    """A quick, well-calibrated single model — enough to rank windows.

    Calibrated through :func:`src.modeling.run_models.calibrate_prefit`, the project's one
    calibration point, so it raises no scikit-learn deprecation warning.
    """
    base_model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, random_state=SEED
    ).fit(x_fit, y_fit)
    return calibrate_prefit(base_model, "sigmoid", x_cal, y_cal)


def candidate_windows(dimension: WindowDimension, value: int) -> FeatureWindowSettings:
    """Baseline windows with ``dimension`` set to ``value``."""
    overrides: dict[WindowDimension, dict[str, object]] = {
        "rolling": {"team_window": value},
        "sp": {"starter_window": value},
        "bullpen": {"bullpen_windows": (value,)},
        "rest": {"rest_windows": (value,)},
    }
    return FeatureWindowSettings.model_validate(
        {**BASELINE_WINDOWS.model_dump(), **overrides[dimension]}
    )


def evaluate_windows(
    windows: FeatureWindowSettings,
    connection: duckdb.DuckDBPyConnection,
    version: FeatureSetVersion,
    lineup_features: pd.DataFrame | None,
    estimator_builder: EstimatorBuilder,
) -> tuple[float, int]:
    """Rebuild the features with ``windows`` and return (mean walk-forward Brier, feature count).

    Raises:
        ValueError: If the rebuilt frame lacks a column of the feature set.
    """
    artifacts = build_game_features(windows, connection, use_gold_cache=True)
    model_frame = prepare_model_frame(artifacts.game_features, lineup_features)
    lineup_columns = lineup_feature_columns(lineup_features) if lineup_features is not None else []
    feature_set = build_feature_set(
        version,
        lineup_columns,
        bullpen_window=windows.bullpen_windows[0],
        rest_windows=windows.rest_windows,
    )
    missing = feature_set.missing_from(list(model_frame.columns))
    if missing:
        raise ValueError(f"feature columns missing for windows {windows}: {missing}")
    folds = walk_forward_validation(
        model_frame[list(feature_set.columns)],
        model_frame[LABEL_COLUMN],
        model_frame[SEASON_COLUMN],
        estimator_builder=estimator_builder,
    )
    return float(folds["brier"].mean()), len(feature_set.columns)


def sweep(
    dimensions: tuple[WindowDimension, ...],
    estimator_builder: EstimatorBuilder = fast_calibrated_model,
    version: FeatureSetVersion = "v2",
    search_space: WindowSearchSpace = DEFAULT_SEARCH_SPACE,
) -> pd.DataFrame:
    """Score every candidate of each dimension; one :class:`WindowSweepResult` row per candidate."""
    results: list[WindowSweepResult] = []
    with connect(read_only=True) as connection:
        lineup_features = (
            connection.execute("SELECT * FROM platinum.lineup_features").df()
            if version == "v2"
            else None
        )
        for dimension in dimensions:
            grid = search_space.candidates(dimension)
            logger.info("\n=== sweeping %s over %s ===", dimension, list(grid))
            for value in grid:
                started_at = time.time()
                brier, feature_count = evaluate_windows(
                    candidate_windows(dimension, value),
                    connection,
                    version,
                    lineup_features,
                    estimator_builder,
                )
                result = WindowSweepResult(
                    dimension=dimension,
                    value=value,
                    brier=brier,
                    n_features=feature_count,
                    seconds=round(time.time() - started_at, 1),
                )
                results.append(result)
                logger.info(
                    "  %-8s = %-20s brier=%.5f  (%d feats, %.0fs)",
                    dimension,
                    value,
                    brier,
                    feature_count,
                    result.seconds,
                )
    return pd.DataFrame([result.model_dump() for result in results])


def main(argv: list[str] | None = None) -> int:
    """Sweep the feature-window lengths by walk-forward Brier score.

    ``--dims`` picks the windows to sweep; the results go to ``--out``.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dims", nargs="+", default=list(DIMENSIONS), choices=DIMENSIONS)
    parser.add_argument("--feature-set", choices=("v1", "v2"), default="v2")
    parser.add_argument(
        "--full-ensemble", action="store_true", help="score with the deployed ensemble (slow)"
    )
    parser.add_argument("--out", type=str, default=None, help="write the results table to this CSV")
    arguments = parser.parse_args(argv)
    builder: EstimatorBuilder = (
        build_calibrated_ensemble if arguments.full_ensemble else fast_calibrated_model
    )
    print(f"Scoring with: {'deployed ensemble' if arguments.full_ensemble else 'fast HGB'}")
    results = sweep(tuple(arguments.dims), builder, arguments.feature_set)
    print_sweep_report(results)
    if arguments.out:
        results.to_csv(arguments.out, index=False)
        print(f"\nwrote {arguments.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
