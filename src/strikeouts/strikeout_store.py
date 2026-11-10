"""Saved strikeout models and recorded strikeout walk-forward runs.

The strikeout twin of :mod:`src.totals.total_store`. Strikeout models live in their own tables
and folder so they never mix with the home-win, totals or spread models:

=======================================  =====================================================
``meta.strikeout_model_artifacts``       one row per saved strikeout model (file under
                                         ``data/models/strikeouts/``): code, data and library
                                         versions, training window and holdout scores
``meta.strikeout_model_runs``            one row per recorded strikeout walk-forward run
``meta.strikeout_model_run_seasons``     its per-season scores
``meta.strikeout_model_run_predictions`` every start's actual strikeouts, predicted mean and
                                         the distribution size (key: run, game, pitcher)
=======================================  =====================================================

Scores are those of :class:`src.totals.total_models.TotalMetrics`: squared error (the primary
score), RMSE, MAE, bias, Poisson deviance and the negative-binomial log score.

Security: joblib files are pickles; load only files this project wrote. The checksum guards
against corruption and accidental edits.

CLI
---
    python -m src.strikeouts.strikeout_store --list       # saved models, newest first
    python -m src.strikeouts.strikeout_store --history    # recorded runs, newest first
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import uuid
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Final, NamedTuple

import duckdb
import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import PROJECT_ROOT
from src.core.duckdb_queries import qualified_table_exists
from src.core.moved_modules import load_pickle
from src.modeling.model_runs import (
    code_state,
    create_meta_tables,
    data_versions,
    environment,
    input_hash,
    insert_frame,
    to_json,
)
from src.modeling.model_store import MODELS_DIR, ModelLoadError
from src.modeling.run_models import SEED
from src.strikeouts.strikeout_models import StrikeoutModel, strikeout_season_table
from src.totals.total_models import TotalMetrics, total_metrics
from src.warehouse.warehouse import connect

STRIKEOUT_MODELS_DIR: Final[Path] = MODELS_DIR / "strikeouts"
ARTIFACTS_TABLE: Final[str] = "meta.strikeout_model_artifacts"
RUNS_TABLE: Final[str] = "meta.strikeout_model_runs"
RUN_SEASONS_TABLE: Final[str] = "meta.strikeout_model_run_seasons"
RUN_PREDICTIONS_TABLE: Final[str] = "meta.strikeout_model_run_predictions"
DATA_TABLES: Final[tuple[str, ...]] = (
    "silver.games",
    "silver.game_boxscore",
    "silver.pitches",
    "silver.lineup_actual",
    "silver.finished_later",
    "gold.pitcher_game_stats",
    "gold.pitcher_rolling_plus_metrics",
    "gold.starter_pitch_mix",
    "gold.batter_game_stats",
    "gold.platoon_player_game",
    "gold.bullpen_availability",
    "gold.team_strength",
    "gold.game_weather",
    "platinum.game_features",
    "silver.odds_api_pitcher_prop_prices",
    "silver.odds_api_pitcher_prop_players",
)
"""The warehouse tables a strikeout model reads; their builds are recorded with it."""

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
        run_id VARCHAR, game_pk BIGINT, pitcher_id BIGINT, season INTEGER, strikeouts INTEGER,
        mean DOUBLE, size DOUBLE, PRIMARY KEY (run_id, game_pk, pitcher_id)
    )""",
)


class FittedStrikeoutModel(NamedTuple):
    """A fitted strikeout model and what it needs to score raw feature rows.

    ``feature_columns`` is the order it was fitted on; ``medians`` are the training medians
    missing values are filled with (then 0 for any still missing).
    """

    model: StrikeoutModel
    feature_columns: tuple[str, ...]
    medians: pd.Series[float]


class StrikeoutModelArtifact(BaseModel):
    """One saved strikeout model, as indexed in :data:`ARTIFACTS_TABLE`."""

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


class SavedStrikeoutModel(NamedTuple):
    """A strikeout model read back from disk, with its index row."""

    artifact: StrikeoutModelArtifact
    fitted: FittedStrikeoutModel


class StrikeoutModelRun(BaseModel):
    """One recorded strikeout walk-forward run, as stored in :data:`RUNS_TABLE`."""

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
    """Starts scored (the column keeps the totals tables' name)."""
    mse: float
    rmse: float
    mae: float
    bias: float
    poisson_deviance: float
    log_score: float


def ensure_strikeout_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the four strikeout tables in the ``meta`` schema if they are absent."""
    create_meta_tables(connection, _TABLE_DDL)


def strikeout_data_versions(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, dict[str, object] | None]:
    """The build of each input table (:data:`DATA_TABLES`), as :func:`data_versions` gives it."""
    return data_versions(connection, DATA_TABLES)


# ---------------------------------------------------------------------------
# Saved models
# ---------------------------------------------------------------------------
def save_strikeout_model(
    connection: duckdb.DuckDBPyConnection,
    fitted: FittedStrikeoutModel,
    *,
    name: str,
    training_seasons: str,
    training_rows: int,
    training_mean: float,
    holdout: TotalMetrics | None = None,
    directory: Path = STRIKEOUT_MODELS_DIR,
    root: Path = PROJECT_ROOT,
) -> StrikeoutModelArtifact:
    """Write ``fitted`` to ``directory`` and index it in :data:`ARTIFACTS_TABLE`.

    Args:
        connection: A read-write warehouse connection.
        fitted: The model and the columns and medians it scores with.
        name: A short label, e.g. ``"strikeout Ridge (model search winner)"``.
        training_seasons: The seasons it was trained on, e.g. ``"2016-2022"``.
        training_rows: Starts it was trained on.
        training_mean: The training starts' mean strikeouts.
        holdout: Its holdout scores (:func:`src.totals.total_models.total_metrics`), if any.
        directory: Where the file goes.
        root: The checkout whose git state is recorded.
    """
    payload = io.BytesIO()
    joblib.dump(fitted, payload)
    content = payload.getvalue()
    state = code_state(root)
    artifact_id = uuid.uuid4().hex
    artifact = StrikeoutModelArtifact(
        artifact_id=artifact_id,
        saved_at=datetime.now(),
        name=name,
        file_name=f"{artifact_id}.joblib",
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        code_version=state.version,
        dirty=state.dirty,
        data_versions=to_json(strikeout_data_versions(connection)),
        environment=to_json(environment()),
        feature_columns=to_json(list(fitted.feature_columns)),
        training_seasons=training_seasons,
        training_rows=training_rows,
        training_mean=float(training_mean),
        distribution_size=float(fitted.model.size),
        test_games=None if holdout is None else holdout.games,
        test_mse=None if holdout is None else holdout.mse,
        test_rmse=None if holdout is None else holdout.rmse,
        test_mae=None if holdout is None else holdout.mae,
        test_bias=None if holdout is None else holdout.bias,
        test_poisson_deviance=None if holdout is None else holdout.poisson_deviance,
        test_log_score=None if holdout is None else holdout.log_score,
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / artifact.file_name
    path.write_bytes(content)
    try:
        ensure_strikeout_tables(connection)
        insert_frame(connection, ARTIFACTS_TABLE, pd.DataFrame([artifact.model_dump()]))
    except duckdb.Error:
        path.unlink(missing_ok=True)
        raise
    return artifact


def load_strikeout_model(
    connection: duckdb.DuckDBPyConnection,
    artifact_id: str,
    *,
    directory: Path = STRIKEOUT_MODELS_DIR,
    allow_version_mismatch: bool = False,
) -> SavedStrikeoutModel:
    """Read a saved strikeout model back, after checking its checksum and library versions.

    Raises:
        ModelLoadError: If the id is unknown, the file is missing or altered, or it was built
            with other library versions (unless ``allow_version_mismatch``).
    """
    if not qualified_table_exists(connection, ARTIFACTS_TABLE):
        raise ModelLoadError(f"no saved strikeout model with id {artifact_id}")
    result = connection.execute(
        f"SELECT * FROM {ARTIFACTS_TABLE} WHERE artifact_id = ?", [artifact_id]
    )
    row = result.fetchone()
    if row is None:
        raise ModelLoadError(f"no saved strikeout model with id {artifact_id}")
    columns = [description[0] for description in result.description]
    artifact = StrikeoutModelArtifact(**dict(zip(columns, row, strict=True)))
    path = directory / artifact.file_name
    if not path.exists():
        raise ModelLoadError(f"{path} is missing")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != artifact.sha256:
        raise ModelLoadError(f"{path} does not match the checksum recorded for it")
    if json.loads(artifact.environment) != environment() and not allow_version_mismatch:
        raise ModelLoadError(
            "built with different library versions; pass allow_version_mismatch=True to load it"
        )
    fitted = load_pickle(content, FittedStrikeoutModel)
    return SavedStrikeoutModel(artifact, fitted)


def expected_strikeouts(
    fitted: FittedStrikeoutModel, features: pd.DataFrame
) -> NDArray[np.float64]:
    """Expected strikeouts for raw feature rows, filled and ordered as at training time.

    Raises:
        ValueError: If a feature column the model was fitted on is missing.
    """
    missing = [column for column in fitted.feature_columns if column not in features.columns]
    if missing:
        raise ValueError(
            f"features are missing {len(missing)} column(s) the model needs, e.g. {missing[:3]}"
        )
    filled = features[list(fitted.feature_columns)].fillna(fitted.medians).fillna(0)
    return fitted.model.predict(filled)


def load_strikeout_artifacts(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every saved strikeout model, newest first (empty if none is saved yet)."""
    if not qualified_table_exists(connection, ARTIFACTS_TABLE):
        return pd.DataFrame()
    return connection.execute(f"SELECT * FROM {ARTIFACTS_TABLE} ORDER BY saved_at DESC").df()


# ---------------------------------------------------------------------------
# Recorded runs
# ---------------------------------------------------------------------------
def strikeout_prediction_rows(
    run_id: str, starts: pd.DataFrame, keys: pd.DataFrame
) -> pd.DataFrame:
    """One :data:`RUN_PREDICTIONS_TABLE` row per start of ``starts``.

    Args:
        run_id: The run's id.
        starts: :func:`src.strikeouts.strikeout_models.walk_forward_strikeouts` output.
        keys: ``game_pk`` and ``pitcher_id`` of every row, indexed like the features.

    Raises:
        ValueError: If a start has no keys, a mean is missing or not positive, or a start
            appears twice.
    """
    if not starts.index.isin(keys.index).all():
        raise ValueError("every predicted start needs a game_pk and a pitcher_id")
    means = starts["mean"].to_numpy(dtype="float64")
    if np.isnan(means).any() or (means <= 0).any():
        raise ValueError("every prediction needs positive expected strikeouts")
    rows = pd.DataFrame(
        {
            "run_id": run_id,
            "game_pk": keys.loc[starts.index, "game_pk"].to_numpy(dtype="int64"),
            "pitcher_id": keys.loc[starts.index, "pitcher_id"].to_numpy(dtype="int64"),
            "season": starts["season"].to_numpy(dtype="int64"),
            "strikeouts": starts["label"].to_numpy(dtype="int64"),
            "mean": means,
            "size": starts["size"].to_numpy(dtype="float64"),
        }
    )
    if rows.duplicated(["game_pk", "pitcher_id"]).any():
        raise ValueError("a start appears twice in the predictions")
    return rows


def record_strikeout_run(
    connection: duckdb.DuckDBPyConnection,
    *,
    name: str,
    features: pd.DataFrame,
    strikeouts: pd.Series[int],
    seasons: pd.Series[int],
    keys: pd.DataFrame,
    starts: pd.DataFrame,
    config: Mapping[str, object],
    root: Path = PROJECT_ROOT,
) -> StrikeoutModelRun:
    """Save one strikeout walk-forward run and return its record.

    Args:
        connection: A read-write warehouse connection.
        name: A short label, e.g. ``"strikeout walk-forward"``.
        features: The matrix walk-forward saw, in time order.
        strikeouts: Each row's actual strikeouts, aligned to ``features``.
        seasons: Each row's season, aligned to ``features``.
        keys: ``game_pk`` and ``pitcher_id`` of each row, indexed like ``features``.
        starts: :func:`src.strikeouts.strikeout_models.walk_forward_strikeouts` output.
        config: What the run was configured with; stored as JSON.
        root: The checkout whose git state is recorded.

    Raises:
        ValueError: If ``strikeouts`` or ``seasons`` is not indexed exactly like ``features``,
            ``starts`` is not indexed like ``features`` or its labels are not those strikeouts,
            or its predictions fail :func:`strikeout_prediction_rows`' checks.
    """
    if not (strikeouts.index.equals(features.index) and seasons.index.equals(features.index)):
        raise ValueError("strikeouts and seasons must be indexed exactly like features, in order")
    if not starts.index.isin(features.index).all():
        raise ValueError("starts must be indexed like features")
    if not np.array_equal(starts["label"].to_numpy(), strikeouts.loc[starts.index].to_numpy()):
        raise ValueError("the starts' labels are not the strikeouts of the same starts")
    run_id = uuid.uuid4().hex
    state = code_state(root)
    predictions = strikeout_prediction_rows(run_id, starts, keys)
    pooled = total_metrics(starts["label"], starts["mean"], starts["size"].to_numpy())
    run = StrikeoutModelRun(
        run_id=run_id,
        run_at=datetime.now(),
        name=name,
        code_version=state.version,
        dirty=state.dirty,
        input_hash=input_hash(features, strikeouts),
        data_versions=to_json(strikeout_data_versions(connection)),
        seed=SEED,
        config=to_json(config),
        environment=to_json(environment()),
        games=pooled.games,
        mse=pooled.mse,
        rmse=pooled.rmse,
        mae=pooled.mae,
        bias=pooled.bias,
        poisson_deviance=pooled.poisson_deviance,
        log_score=pooled.log_score,
    )
    season_rows = (
        strikeout_season_table(starts, strikeouts, seasons).reset_index().assign(run_id=run_id)
    )
    ensure_strikeout_tables(connection)
    connection.execute("BEGIN TRANSACTION")
    try:
        insert_frame(connection, RUNS_TABLE, pd.DataFrame([run.model_dump()]))
        insert_frame(connection, RUN_SEASONS_TABLE, season_rows)
        insert_frame(connection, RUN_PREDICTIONS_TABLE, predictions)
        connection.execute("COMMIT")
    except duckdb.Error:
        connection.execute("ROLLBACK")
        raise
    return run


def load_strikeout_runs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every recorded strikeout run, newest first (empty if none is recorded yet)."""
    if not qualified_table_exists(connection, RUNS_TABLE):
        return pd.DataFrame()
    return connection.execute(f"SELECT * FROM {RUNS_TABLE} ORDER BY run_at DESC").df()


def main(argv: list[str] | None = None) -> int:
    """List the saved strikeout models or the recorded strikeout runs.

    ``--list`` lists the models, ``--history`` the runs.
    """
    parser = argparse.ArgumentParser(
        description="Saved strikeout models and recorded strikeout runs"
    )
    parser.add_argument("--list", action="store_true", help="print the saved strikeout models")
    parser.add_argument("--history", action="store_true", help="print the recorded strikeout runs")
    args = parser.parse_args(argv)
    if not args.list and not args.history:
        parser.error("nothing to do: pass --list or --history")
    with connect(read_only=True) as connection:
        artifacts = load_strikeout_artifacts(connection) if args.list else pd.DataFrame()
        runs = load_strikeout_runs(connection) if args.history else pd.DataFrame()
    if args.list:
        if artifacts.empty:
            print("no strikeout models saved")
        else:
            columns = ["saved_at", "name", "file_name", "training_seasons", "test_rmse", "dirty"]
            print(artifacts[columns].round(4).to_string(index=False))
    if args.history:
        if runs.empty:
            print("no strikeout runs recorded")
        else:
            columns = ["run_at", "name", "games", "rmse", "mae", "bias", "code_version", "dirty"]
            print(runs[columns].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
