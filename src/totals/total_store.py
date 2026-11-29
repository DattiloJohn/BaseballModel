"""Saved totals models and recorded totals walk-forward runs.

The totals twin of :mod:`src.modeling.model_store` and :mod:`src.modeling.model_runs`. Totals live in their own
tables and folder so they never mix with the home-win models, whose tables the dashboards read
by name and list in full (Brier, AUC and the 0.534 accuracy cut mean nothing for a total):

==================================  ==========================================================
``meta.total_model_artifacts``      one row per saved totals model (file under
                                    ``data/models/totals/``): code, data and library
                                    versions, training window and holdout scores
``meta.total_model_runs``           one row per recorded totals walk-forward run
``meta.total_model_run_seasons``    its per-season scores
``meta.total_model_run_predictions`` every game's actual total, predicted mean and the
                                    distribution size
==================================  ==========================================================

Scores are those of :class:`src.totals.total_models.TotalMetrics`: squared error (the primary
score), RMSE, MAE, bias, Poisson deviance and the negative-binomial log score.

Security: joblib files are pickles; load only files this project wrote. The checksum guards
against corruption and accidental edits.

CLI
---
    python -m src.totals.total_store --list       # saved totals models, newest first
    python -m src.totals.total_store --history    # recorded totals runs, newest first
"""

from __future__ import annotations

import sys
import uuid
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import PROJECT_ROOT
from src.modeling import store_common
from src.modeling.model_runs import create_meta_tables, data_versions, to_json
from src.modeling.model_store import MODELS_DIR
from src.totals.total_models import TotalMetrics, TotalRunsModel, total_metrics, total_season_table

TOTAL_MODELS_DIR: Final[Path] = MODELS_DIR / "totals"
ARTIFACTS_TABLE: Final[str] = "meta.total_model_artifacts"
RUNS_TABLE: Final[str] = "meta.total_model_runs"
RUN_SEASONS_TABLE: Final[str] = "meta.total_model_run_seasons"
RUN_PREDICTIONS_TABLE: Final[str] = "meta.total_model_run_predictions"
DATA_TABLES: Final[tuple[str, ...]] = (
    "platinum.game_features",
    "platinum.lineup_features",
    "gold.bullpen_availability",
    "gold.bullpen_game_stats",
    "gold.game_weather",
    "silver.games",
    "silver.game_boxscore",
    "silver.game_crosswalk",
    "bronze.retro_games",
    "bronze.mlb_schedule_info",
    "platinum.game_spread_total",
)
"""The warehouse tables a totals model reads; their builds are recorded with it."""

HOLDOUT_SCORES: Final[tuple[str, ...]] = (
    "games", "mse", "rmse", "mae", "bias", "poisson_deviance", "log_score",
)  # fmt: skip
"""The holdout scores an artifact row keeps, each as ``test_<name>``."""

_METRIC_COLUMNS: Final[str] = (
    "games INTEGER, mse DOUBLE, rmse DOUBLE, mae DOUBLE, bias DOUBLE, "
    "poisson_deviance DOUBLE, log_score DOUBLE"
)
_TABLE_DDL: Final[tuple[str, ...]] = (
    f"""CREATE TABLE IF NOT EXISTS {ARTIFACTS_TABLE} (
        artifact_id VARCHAR PRIMARY KEY, saved_at TIMESTAMP, name VARCHAR, file_name VARCHAR,
        sha256 VARCHAR, size_bytes BIGINT, code_version VARCHAR, dirty BOOLEAN,
        data_versions VARCHAR, environment VARCHAR, feature_columns VARCHAR,
        training_seasons VARCHAR, training_rows INTEGER, training_mean DOUBLE,
        distribution_size DOUBLE, test_games INTEGER, test_mse DOUBLE, test_rmse DOUBLE,
        test_mae DOUBLE, test_bias DOUBLE, test_poisson_deviance DOUBLE, test_log_score DOUBLE
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUNS_TABLE} (
        run_id VARCHAR PRIMARY KEY, run_at TIMESTAMP, name VARCHAR, code_version VARCHAR,
        dirty BOOLEAN, input_hash VARCHAR, data_versions VARCHAR, seed INTEGER,
        config VARCHAR, environment VARCHAR, {_METRIC_COLUMNS}
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUN_SEASONS_TABLE} (
        run_id VARCHAR, season INTEGER, n_train INTEGER, n_test INTEGER, mse DOUBLE,
        rmse DOUBLE, mae DOUBLE, bias DOUBLE, poisson_deviance DOUBLE, log_score DOUBLE,
        baseline_mse DOUBLE, PRIMARY KEY (run_id, season)
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUN_PREDICTIONS_TABLE} (
        run_id VARCHAR, game_pk BIGINT, season INTEGER, total INTEGER, mean DOUBLE,
        size DOUBLE, PRIMARY KEY (run_id, game_pk)
    )""",
)


class FittedTotalModel(NamedTuple):
    """A fitted totals model and what it needs to score raw feature rows.

    ``feature_columns`` is the order it was fitted on; ``medians`` are the training medians
    missing values are filled with (then 0 for any still missing).
    """

    model: TotalRunsModel
    feature_columns: tuple[str, ...]
    medians: pd.Series[float]


class TotalModelArtifact(BaseModel):
    """One saved totals model, as indexed in :data:`ARTIFACTS_TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    artifact_id: str
    saved_at: datetime
    name: str
    file_name: str
    sha256: str
    size_bytes: int
    code_version: str
    dirty: bool
    data_versions: str
    environment: str
    feature_columns: str
    training_seasons: str
    training_rows: int
    training_mean: float
    distribution_size: float
    test_games: int | None = None
    test_mse: float | None = None
    test_rmse: float | None = None
    test_mae: float | None = None
    test_bias: float | None = None
    test_poisson_deviance: float | None = None
    test_log_score: float | None = None


class SavedTotalModel(NamedTuple):
    """A totals model read back from disk, with its index row."""

    artifact: TotalModelArtifact
    fitted: FittedTotalModel


class TotalModelRun(BaseModel):
    """One recorded totals walk-forward run, as stored in :data:`RUNS_TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    run_id: str
    run_at: datetime
    name: str
    code_version: str
    dirty: bool
    input_hash: str
    data_versions: str
    seed: int
    config: str
    environment: str
    games: int
    mse: float
    rmse: float
    mae: float
    bias: float
    poisson_deviance: float
    log_score: float


def ensure_total_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the four totals tables in the ``meta`` schema if they are absent."""
    create_meta_tables(connection, _TABLE_DDL)


def total_data_versions(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, dict[str, object] | None]:
    """The build of each totals input table (:data:`DATA_TABLES`), as :func:`data_versions` gives it."""
    return data_versions(connection, DATA_TABLES)


# ---------------------------------------------------------------------------
# Saved models
# ---------------------------------------------------------------------------
def save_total_model(
    connection: duckdb.DuckDBPyConnection,
    fitted: FittedTotalModel,
    *,
    name: str,
    training_seasons: str,
    training_rows: int,
    training_mean: float,
    holdout: TotalMetrics | None = None,
    directory: Path = TOTAL_MODELS_DIR,
    root: Path = PROJECT_ROOT,
) -> TotalModelArtifact:
    """Write ``fitted`` to ``directory`` and index it in :data:`ARTIFACTS_TABLE`.

    Args:
        connection: A read-write warehouse connection.
        fitted: The model and the columns and medians it scores with.
        name: A short label, e.g. ``"total Ridge (model search winner)"``.
        training_seasons: The seasons it was trained on, e.g. ``"2016-2022"``.
        training_rows: Rows it was trained on.
        training_mean: The training games' mean total.
        holdout: Its holdout scores (:func:`src.totals.total_models.total_metrics`), if it has one.
        directory: Where the file goes.
        root: The checkout whose git state is recorded.
    """
    content = store_common.serialize(fitted)
    artifact = TotalModelArtifact(
        **store_common.artifact_stamp(connection, content, DATA_TABLES, root),
        name=name,
        feature_columns=to_json(list(fitted.feature_columns)),
        training_seasons=training_seasons,
        training_rows=training_rows,
        training_mean=float(training_mean),
        distribution_size=float(fitted.model.size),
        **store_common.holdout_fields(holdout, HOLDOUT_SCORES),
    )
    store_common.write_artifact(
        connection,
        artifact,
        content,
        file_name=artifact.file_name,
        directory=directory,
        table=ARTIFACTS_TABLE,
        ddl=_TABLE_DDL,
    )
    return artifact


def load_total_model(
    connection: duckdb.DuckDBPyConnection,
    artifact_id: str,
    *,
    directory: Path = TOTAL_MODELS_DIR,
    allow_version_mismatch: bool = False,
) -> SavedTotalModel:
    """Read a saved totals model back, after checking its checksum and library versions.

    Raises:
        ModelLoadError: If the id is unknown, the file is missing or altered, or it was built
            with other library versions (unless ``allow_version_mismatch``).
    """
    artifact, fitted = store_common.read_artifact(
        connection,
        artifact_id,
        table=ARTIFACTS_TABLE,
        directory=directory,
        artifact_type=TotalModelArtifact,
        fitted_type=FittedTotalModel,
        kind="totals",
        allow_version_mismatch=allow_version_mismatch,
    )
    return SavedTotalModel(artifact, fitted)


def expected_totals(fitted: FittedTotalModel, features: pd.DataFrame) -> NDArray[np.float64]:
    """Expected totals for raw feature rows, filled and ordered as at training time.

    Raises:
        ValueError: If a feature column the model was fitted on is missing.
    """
    filled = store_common.filled_features(fitted.feature_columns, fitted.medians, features)
    return fitted.model.predict(filled)


def load_total_artifacts(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every saved totals model, newest first (empty if none is saved yet)."""
    return store_common.newest_first(connection, ARTIFACTS_TABLE, "saved_at")


# ---------------------------------------------------------------------------
# Recorded runs
# ---------------------------------------------------------------------------
def total_prediction_rows(
    run_id: str, games: pd.DataFrame, game_pks: pd.Series[int]
) -> pd.DataFrame:
    """One :data:`RUN_PREDICTIONS_TABLE` row per game of ``games``.

    Raises:
        ValueError: If a game has no ``game_pk``, a mean is missing or not positive, or a game
            appears twice.
    """
    if not games.index.isin(game_pks.index).all():
        raise ValueError("every predicted game needs a game_pk")
    means = games["mean"].to_numpy(dtype="float64")
    if np.isnan(means).any() or (means <= 0).any():
        raise ValueError("every prediction needs a positive expected total")
    rows = pd.DataFrame(
        {
            "run_id": run_id,
            "game_pk": game_pks.loc[games.index].to_numpy(dtype="int64"),
            "season": games["season"].to_numpy(dtype="int64"),
            "total": games["label"].to_numpy(dtype="int64"),
            "mean": means,
            "size": games["size"].to_numpy(dtype="float64"),
        }
    )
    if rows["game_pk"].duplicated().any():
        raise ValueError("a game appears twice in the predictions")
    return rows


def record_total_run(
    connection: duckdb.DuckDBPyConnection,
    *,
    name: str,
    features: pd.DataFrame,
    totals: pd.Series[int],
    seasons: pd.Series[int],
    game_pks: pd.Series[int],
    games: pd.DataFrame,
    config: Mapping[str, object],
    root: Path = PROJECT_ROOT,
) -> TotalModelRun:
    """Save one totals walk-forward run and return its record.

    Args:
        connection: A read-write warehouse connection.
        name: A short label, e.g. ``"total walk-forward"``.
        features: The matrix walk-forward saw, in time order.
        totals: Each row's actual total, aligned to ``features``.
        seasons: Each row's season, aligned to ``features``.
        game_pks: Each row's ``gamePk``, indexed like ``features``.
        games: :func:`src.totals.total_models.walk_forward_totals` output, indexed like ``features``.
        config: What the run was configured with; stored as JSON.
        root: The checkout whose git state is recorded.

    Raises:
        ValueError: If ``totals`` or ``seasons`` is not indexed exactly like ``features``,
            ``games`` is not indexed like ``features`` or its labels are not those totals, or its
            predictions fail :func:`total_prediction_rows`' checks.
    """
    store_common.check_run_inputs(
        features, totals, seasons, games, label_name="totals", row_name="games"
    )
    run_id = uuid.uuid4().hex
    predictions = total_prediction_rows(run_id, games, game_pks)
    pooled = total_metrics(games["label"], games["mean"], games["size"].to_numpy())
    run = TotalModelRun(
        **store_common.run_stamp(
            connection,
            run_id,
            name=name,
            features=features,
            labels=totals,
            data_tables=DATA_TABLES,
            config=config,
            root=root,
        ),
        **pooled.model_dump(),
    )
    season_rows = total_season_table(games, totals, seasons).reset_index().assign(run_id=run_id)
    store_common.write_run(
        connection,
        _TABLE_DDL,
        [
            (RUNS_TABLE, pd.DataFrame([run.model_dump()])),
            (RUN_SEASONS_TABLE, season_rows),
            (RUN_PREDICTIONS_TABLE, predictions),
        ],
    )
    return run


def load_total_runs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every recorded totals run, newest first (empty if none is recorded yet)."""
    return store_common.newest_first(connection, RUNS_TABLE, "run_at")


def main(argv: list[str] | None = None) -> int:
    """List the saved totals models or the recorded totals runs.

    ``--list`` lists the models, ``--history`` the runs.
    """
    return store_common.store_cli(
        argv,
        kind="totals",
        load_artifacts=load_total_artifacts,
        load_runs=load_total_runs,
        artifact_columns=(
            "saved_at",
            "name",
            "file_name",
            "training_seasons",
            "test_rmse",
            "dirty",
        ),
        run_columns=("run_at", "name", "games", "rmse", "mae", "bias", "code_version", "dirty"),
    )


if __name__ == "__main__":
    sys.exit(main())
