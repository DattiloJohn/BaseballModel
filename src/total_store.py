"""Saved totals models and recorded totals walk-forward runs.

The totals twin of :mod:`src.model_store` and :mod:`src.model_runs`. Totals live in their own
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

Scores are those of :class:`src.total_models.TotalMetrics`: squared error (the primary
score), RMSE, MAE, bias, Poisson deviance and the negative-binomial log score.

Security: joblib files are pickles; load only files this project wrote. The checksum guards
against corruption and accidental edits.

CLI
---
    python -m src.total_store --list       # saved totals models, newest first
    python -m src.total_store --history    # recorded totals runs, newest first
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

from src.config import PROJECT_ROOT
from src.model_runs import code_state, environment, input_hash, insert_frame, to_json
from src.model_store import MODELS_DIR, ModelLoadError
from src.run_models import SEED
from src.total_models import TotalMetrics, TotalRunsModel, total_metrics, total_season_table
from src.warehouse import connect
from src.warehouse_meta import read_build_state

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
    "platinum.game_spread_total",
)
"""The warehouse tables a totals model reads; their builds are recorded with it."""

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
    connection.execute("CREATE SCHEMA IF NOT EXISTS meta")
    for ddl in _TABLE_DDL:
        connection.execute(ddl)


def total_data_versions(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, dict[str, object] | None]:
    """Rows, build time and code fingerprint of each :data:`DATA_TABLES` build (None if absent)."""
    state = read_build_state(connection)
    versions: dict[str, dict[str, object] | None] = {}
    for table in DATA_TABLES:
        row = state.get(table)
        versions[table] = (
            None
            if row is None
            else {
                "rows": row.rows,
                "built_at": row.built_at.isoformat(),
                "code_fingerprint": row.code_fingerprint,
            }
        )
    return versions


def _table_exists(connection: duckdb.DuckDBPyConnection, qualified: str) -> bool:
    schema, table = qualified.split(".")
    row = connection.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_schema = ? AND table_name = ?",
        [schema, table],
    ).fetchone()
    return bool(row and row[0])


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
        holdout: Its holdout scores (:func:`src.total_models.total_metrics`), if it has one.
        directory: Where the file goes.
        root: The checkout whose git state is recorded.
    """
    payload = io.BytesIO()
    joblib.dump(fitted, payload)
    content = payload.getvalue()
    state = code_state(root)
    artifact_id = uuid.uuid4().hex
    artifact = TotalModelArtifact(
        artifact_id=artifact_id,
        saved_at=datetime.now(),
        name=name,
        file_name=f"{artifact_id}.joblib",
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        code_version=state.version,
        dirty=state.dirty,
        data_versions=to_json(total_data_versions(connection)),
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
        ensure_total_tables(connection)
        insert_frame(connection, ARTIFACTS_TABLE, pd.DataFrame([artifact.model_dump()]))
    except duckdb.Error:
        path.unlink(missing_ok=True)
        raise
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
    if not _table_exists(connection, ARTIFACTS_TABLE):
        raise ModelLoadError(f"no saved totals model with id {artifact_id}")
    result = connection.execute(
        f"SELECT * FROM {ARTIFACTS_TABLE} WHERE artifact_id = ?", [artifact_id]
    )
    row = result.fetchone()
    if row is None:
        raise ModelLoadError(f"no saved totals model with id {artifact_id}")
    columns = [description[0] for description in result.description]
    artifact = TotalModelArtifact(**dict(zip(columns, row, strict=True)))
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
    fitted: FittedTotalModel = joblib.load(io.BytesIO(content))
    return SavedTotalModel(artifact, fitted)


def expected_totals(fitted: FittedTotalModel, features: pd.DataFrame) -> NDArray[np.float64]:
    """Expected totals for raw feature rows, filled and ordered as at training time.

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


def load_total_artifacts(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every saved totals model, newest first (empty if none is saved yet)."""
    if not _table_exists(connection, ARTIFACTS_TABLE):
        return pd.DataFrame()
    return connection.execute(f"SELECT * FROM {ARTIFACTS_TABLE} ORDER BY saved_at DESC").df()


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
        games: :func:`src.total_models.walk_forward_totals` output, indexed like ``features``.
        config: What the run was configured with; stored as JSON.
        root: The checkout whose git state is recorded.

    Raises:
        ValueError: If ``totals`` or ``seasons`` is not indexed exactly like ``features``,
            ``games`` is not indexed like ``features`` or its labels are not those totals, or its
            predictions fail :func:`total_prediction_rows`' checks.
    """
    if not (totals.index.equals(features.index) and seasons.index.equals(features.index)):
        raise ValueError("totals and seasons must be indexed exactly like features, in order")
    if not games.index.isin(features.index).all():
        raise ValueError("games must be indexed like features")
    if not np.array_equal(games["label"].to_numpy(), totals.loc[games.index].to_numpy()):
        raise ValueError("the games' labels are not the totals of the same games")
    run_id = uuid.uuid4().hex
    state = code_state(root)
    predictions = total_prediction_rows(run_id, games, game_pks)
    pooled = total_metrics(games["label"], games["mean"], games["size"].to_numpy())
    run = TotalModelRun(
        run_id=run_id,
        run_at=datetime.now(),
        name=name,
        code_version=state.version,
        dirty=state.dirty,
        input_hash=input_hash(features, totals),
        data_versions=to_json(total_data_versions(connection)),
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
    season_rows = total_season_table(games, totals, seasons).reset_index().assign(run_id=run_id)
    ensure_total_tables(connection)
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


def load_total_runs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every recorded totals run, newest first (empty if none is recorded yet)."""
    if not _table_exists(connection, RUNS_TABLE):
        return pd.DataFrame()
    return connection.execute(f"SELECT * FROM {RUNS_TABLE} ORDER BY run_at DESC").df()


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Saved totals models and recorded totals runs")
    parser.add_argument("--list", action="store_true", help="print the saved totals models")
    parser.add_argument("--history", action="store_true", help="print the recorded totals runs")
    args = parser.parse_args(argv)
    if not args.list and not args.history:
        parser.error("nothing to do: pass --list or --history")
    with connect(read_only=True) as connection:
        artifacts = load_total_artifacts(connection) if args.list else pd.DataFrame()
        runs = load_total_runs(connection) if args.history else pd.DataFrame()
    if args.list:
        if artifacts.empty:
            print("no totals models saved")
        else:
            columns = ["saved_at", "name", "file_name", "training_seasons", "test_rmse", "dirty"]
            print(artifacts[columns].round(4).to_string(index=False))
    if args.history:
        if runs.empty:
            print("no totals runs recorded")
        else:
            columns = ["run_at", "name", "games", "rmse", "mae", "bias", "code_version", "dirty"]
            print(runs[columns].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
