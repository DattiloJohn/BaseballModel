"""Saved spread models and recorded spread walk-forward runs.

The spread twin of :mod:`src.totals.total_store`. Spread models live in their own tables and
folder, so they never mix with the home-win models (which the dashboards list in full) or the
totals models:

====================================  ========================================================
``meta.spread_model_artifacts``       one row per saved spread model (file under
                                      ``data/models/spreads/``): code, data and library
                                      versions, training window, distribution, holdout scores
``meta.spread_model_runs``            one row per recorded spread walk-forward run
``meta.spread_model_run_seasons``     its per-season scores and each season's distribution
``meta.spread_model_run_predictions`` every game's actual margin, predicted mean, home-win
                                      chance and the log chance of the actual margin
====================================  ========================================================

Scores are those of :class:`src.spreads.spread_models.SpreadMetrics`: squared error (the primary
score), RMSE, MAE, bias, the distribution's log score and the home-win Brier score.

Security: joblib files are pickles; load only files this project wrote. The checksum guards
against corruption and accidental edits.

CLI
---
    python -m src.spreads.spread_store --list       # saved spread models, newest first
    python -m src.spreads.spread_store --history    # recorded spread runs, newest first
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
from src.spreads.spread_models import (
    SpreadMetrics,
    SpreadModel,
    SpreadWalkForward,
    spread_season_table,
    walk_forward_metrics,
)
from src.warehouse.warehouse import connect

SPREAD_MODELS_DIR: Final[Path] = MODELS_DIR / "spreads"
ARTIFACTS_TABLE: Final[str] = "meta.spread_model_artifacts"
RUNS_TABLE: Final[str] = "meta.spread_model_runs"
RUN_SEASONS_TABLE: Final[str] = "meta.spread_model_run_seasons"
RUN_PREDICTIONS_TABLE: Final[str] = "meta.spread_model_run_predictions"
DATA_TABLES: Final[tuple[str, ...]] = (
    "platinum.game_features",
    "platinum.lineup_features",
    "gold.bullpen_availability",
    "gold.game_weather",
    "gold.team_strength",
    "gold.pitcher_game_stats",
    "gold.pitcher_rolling_plus_metrics",
    "gold.defense_game",
    "silver.games",
    "silver.game_boxscore",
    "silver.game_crosswalk",
    "bronze.retro_games",
    "bronze.mlb_first_pitch",
    "platinum.game_spread_total",
)
"""The warehouse tables a spread model reads; their builds are recorded with it."""

_METRIC_COLUMNS: Final[str] = (
    "games INTEGER, mse DOUBLE, rmse DOUBLE, mae DOUBLE, bias DOUBLE, log_score DOUBLE, "
    "win_brier DOUBLE"
)
_TABLE_DDL: Final[tuple[str, ...]] = (
    f"""CREATE TABLE IF NOT EXISTS {ARTIFACTS_TABLE} (
        artifact_id VARCHAR PRIMARY KEY, saved_at TIMESTAMP, name VARCHAR, file_name VARCHAR,
        sha256 VARCHAR, size_bytes BIGINT, code_version VARCHAR, dirty BOOLEAN,
        data_versions VARCHAR, environment VARCHAR, feature_columns VARCHAR,
        training_seasons VARCHAR, training_rows INTEGER, training_mean DOUBLE,
        distribution VARCHAR, test_games INTEGER, test_mse DOUBLE, test_rmse DOUBLE,
        test_mae DOUBLE, test_bias DOUBLE, test_log_score DOUBLE, test_win_brier DOUBLE
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUNS_TABLE} (
        run_id VARCHAR PRIMARY KEY, run_at TIMESTAMP, name VARCHAR, code_version VARCHAR,
        dirty BOOLEAN, input_hash VARCHAR, data_versions VARCHAR, seed INTEGER,
        config VARCHAR, environment VARCHAR, {_METRIC_COLUMNS}
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUN_SEASONS_TABLE} (
        run_id VARCHAR, season INTEGER, n_train INTEGER, n_test INTEGER, mse DOUBLE,
        rmse DOUBLE, mae DOUBLE, bias DOUBLE, log_score DOUBLE, win_brier DOUBLE,
        baseline_mse DOUBLE, baseline_win_brier DOUBLE, distribution VARCHAR,
        PRIMARY KEY (run_id, season)
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUN_PREDICTIONS_TABLE} (
        run_id VARCHAR, game_pk BIGINT, season INTEGER, margin INTEGER, mean DOUBLE,
        p_home_win DOUBLE, log_chance DOUBLE, PRIMARY KEY (run_id, game_pk)
    )""",
)


class FittedSpreadModel(NamedTuple):
    """A fitted spread model and what it needs to score raw feature rows.

    ``feature_columns`` is the order it was fitted on; ``medians`` are the training medians
    missing values are filled with (then 0 for any still missing).
    """

    model: SpreadModel
    feature_columns: tuple[str, ...]
    medians: pd.Series[float]


class SpreadModelArtifact(BaseModel):
    """One saved spread model, as indexed in :data:`ARTIFACTS_TABLE`."""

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
    distribution: str
    """The margin distribution's slope and cut points, as JSON."""
    test_games: int | None = None
    test_mse: float | None = None
    test_rmse: float | None = None
    test_mae: float | None = None
    test_bias: float | None = None
    test_log_score: float | None = None
    test_win_brier: float | None = None


class SavedSpreadModel(NamedTuple):
    """A spread model read back from disk, with its index row."""

    artifact: SpreadModelArtifact
    fitted: FittedSpreadModel


class SpreadModelRun(BaseModel):
    """One recorded spread walk-forward run, as stored in :data:`RUNS_TABLE`."""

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
    log_score: float
    win_brier: float


def ensure_spread_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the four spread tables in the ``meta`` schema if they are absent."""
    create_meta_tables(connection, _TABLE_DDL)


def spread_data_versions(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, dict[str, object] | None]:
    """The build of each spread input table (:data:`DATA_TABLES`), as :func:`data_versions` gives it."""
    return data_versions(connection, DATA_TABLES)


# ---------------------------------------------------------------------------
# Saved models
# ---------------------------------------------------------------------------
def save_spread_model(
    connection: duckdb.DuckDBPyConnection,
    fitted: FittedSpreadModel,
    *,
    name: str,
    training_seasons: str,
    training_rows: int,
    training_mean: float,
    holdout: SpreadMetrics | None = None,
    directory: Path = SPREAD_MODELS_DIR,
    root: Path = PROJECT_ROOT,
) -> SpreadModelArtifact:
    """Write ``fitted`` to ``directory`` and index it in :data:`ARTIFACTS_TABLE`.

    Args:
        connection: A read-write warehouse connection.
        fitted: The model and the columns and medians it scores with.
        name: A short label, e.g. ``"spread Ridge (model search winner)"``.
        training_seasons: The seasons it was trained on, e.g. ``"2016-2022"``.
        training_rows: Rows it was trained on.
        training_mean: The training games' mean margin.
        holdout: Its holdout scores (:meth:`src.spreads.spread_models.SpreadModel.metrics`).
        directory: Where the file goes.
        root: The checkout whose git state is recorded.
    """
    payload = io.BytesIO()
    joblib.dump(fitted, payload)
    content = payload.getvalue()
    state = code_state(root)
    artifact_id = uuid.uuid4().hex
    artifact = SpreadModelArtifact(
        artifact_id=artifact_id,
        saved_at=datetime.now(),
        name=name,
        file_name=f"{artifact_id}.joblib",
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        code_version=state.version,
        dirty=state.dirty,
        data_versions=to_json(spread_data_versions(connection)),
        environment=to_json(environment()),
        feature_columns=to_json(list(fitted.feature_columns)),
        training_seasons=training_seasons,
        training_rows=training_rows,
        training_mean=float(training_mean),
        distribution=fitted.model.distribution.model_dump_json(),
        test_games=None if holdout is None else holdout.games,
        test_mse=None if holdout is None else holdout.mse,
        test_rmse=None if holdout is None else holdout.rmse,
        test_mae=None if holdout is None else holdout.mae,
        test_bias=None if holdout is None else holdout.bias,
        test_log_score=None if holdout is None else holdout.log_score,
        test_win_brier=None if holdout is None else holdout.win_brier,
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / artifact.file_name
    path.write_bytes(content)
    try:
        ensure_spread_tables(connection)
        insert_frame(connection, ARTIFACTS_TABLE, pd.DataFrame([artifact.model_dump()]))
    except duckdb.Error:
        path.unlink(missing_ok=True)
        raise
    return artifact


def load_spread_model(
    connection: duckdb.DuckDBPyConnection,
    artifact_id: str,
    *,
    directory: Path = SPREAD_MODELS_DIR,
    allow_version_mismatch: bool = False,
) -> SavedSpreadModel:
    """Read a saved spread model back, after checking its checksum and library versions.

    Raises:
        ModelLoadError: If the id is unknown, the file is missing or altered, or it was built
            with other library versions (unless ``allow_version_mismatch``).
    """
    if not qualified_table_exists(connection, ARTIFACTS_TABLE):
        raise ModelLoadError(f"no saved spread model with id {artifact_id}")
    result = connection.execute(
        f"SELECT * FROM {ARTIFACTS_TABLE} WHERE artifact_id = ?", [artifact_id]
    )
    row = result.fetchone()
    if row is None:
        raise ModelLoadError(f"no saved spread model with id {artifact_id}")
    columns = [description[0] for description in result.description]
    artifact = SpreadModelArtifact(**dict(zip(columns, row, strict=True)))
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
    fitted = load_pickle(content, FittedSpreadModel)
    return SavedSpreadModel(artifact, fitted)


def expected_margins(fitted: FittedSpreadModel, features: pd.DataFrame) -> NDArray[np.float64]:
    """Expected home margins for raw feature rows, filled and ordered as at training time.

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


def load_spread_artifacts(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every saved spread model, newest first (empty if none is saved yet)."""
    if not qualified_table_exists(connection, ARTIFACTS_TABLE):
        return pd.DataFrame()
    return connection.execute(f"SELECT * FROM {ARTIFACTS_TABLE} ORDER BY saved_at DESC").df()


# ---------------------------------------------------------------------------
# Recorded runs
# ---------------------------------------------------------------------------
def spread_prediction_rows(
    run_id: str, games: pd.DataFrame, game_pks: pd.Series[int]
) -> pd.DataFrame:
    """One :data:`RUN_PREDICTIONS_TABLE` row per game of ``games``.

    Raises:
        ValueError: If a game has no ``game_pk``, a prediction is missing, a home-win chance is
            outside 0-1, or a game appears twice.
    """
    if not games.index.isin(game_pks.index).all():
        raise ValueError("every predicted game needs a game_pk")
    values = games[["mean", "p_home_win", "log_chance"]].to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError("every prediction needs a finite mean, home-win chance and log chance")
    if ((games["p_home_win"] < 0) | (games["p_home_win"] > 1)).any():
        raise ValueError("a home-win chance is outside 0-1")
    rows = pd.DataFrame(
        {
            "run_id": run_id,
            "game_pk": game_pks.loc[games.index].to_numpy(dtype="int64"),
            "season": games["season"].to_numpy(dtype="int64"),
            "margin": games["label"].to_numpy(dtype="int64"),
            "mean": games["mean"].to_numpy(dtype="float64"),
            "p_home_win": games["p_home_win"].to_numpy(dtype="float64"),
            "log_chance": games["log_chance"].to_numpy(dtype="float64"),
        }
    )
    if rows["game_pk"].duplicated().any():
        raise ValueError("a game appears twice in the predictions")
    return rows


def record_spread_run(
    connection: duckdb.DuckDBPyConnection,
    *,
    name: str,
    features: pd.DataFrame,
    margins: pd.Series[int],
    seasons: pd.Series[int],
    game_pks: pd.Series[int],
    walk_forward: SpreadWalkForward,
    config: Mapping[str, object],
    root: Path = PROJECT_ROOT,
) -> SpreadModelRun:
    """Save one spread walk-forward run and return its record.

    Args:
        connection: A read-write warehouse connection.
        name: A short label, e.g. ``"spread walk-forward"``.
        features: The matrix walk-forward saw, in time order.
        margins: Each row's actual margin, aligned to ``features``.
        seasons: Each row's season, aligned to ``features``.
        game_pks: Each row's ``gamePk``, indexed like ``features``.
        walk_forward: :func:`src.spreads.spread_models.walk_forward_spreads` output.
        config: What the run was configured with; stored as JSON.
        root: The checkout whose git state is recorded.

    Raises:
        ValueError: If ``margins`` or ``seasons`` is not indexed exactly like ``features``, the
            games are not indexed like ``features`` or their labels are not those margins, a
            season has no distribution, or the predictions fail :func:`spread_prediction_rows`.
    """
    games = walk_forward.games
    if not (margins.index.equals(features.index) and seasons.index.equals(features.index)):
        raise ValueError("margins and seasons must be indexed exactly like features, in order")
    if not games.index.isin(features.index).all():
        raise ValueError("games must be indexed like features")
    if not np.array_equal(games["label"].to_numpy(), margins.loc[games.index].to_numpy()):
        raise ValueError("the games' labels are not the margins of the same games")
    if set(games["season"].astype(int)) - set(walk_forward.distributions):
        raise ValueError("every predicted season needs its distribution")
    run_id = uuid.uuid4().hex
    state = code_state(root)
    predictions = spread_prediction_rows(run_id, games, game_pks)
    pooled = walk_forward_metrics(games)
    run = SpreadModelRun(
        run_id=run_id,
        run_at=datetime.now(),
        name=name,
        code_version=state.version,
        dirty=state.dirty,
        input_hash=input_hash(features, margins),
        data_versions=to_json(spread_data_versions(connection)),
        seed=SEED,
        config=to_json(config),
        environment=to_json(environment()),
        **pooled.model_dump(),
    )
    season_rows = spread_season_table(games, margins, seasons).reset_index().assign(run_id=run_id)
    season_rows["distribution"] = [
        walk_forward.distributions[int(season)].model_dump_json()
        for season in season_rows["season"]
    ]
    ensure_spread_tables(connection)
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


def load_spread_runs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every recorded spread run, newest first (empty if none is recorded yet)."""
    if not qualified_table_exists(connection, RUNS_TABLE):
        return pd.DataFrame()
    return connection.execute(f"SELECT * FROM {RUNS_TABLE} ORDER BY run_at DESC").df()


def main(argv: list[str] | None = None) -> int:
    """List the saved spread models or the recorded spread runs.

    ``--list`` lists the models, ``--history`` the runs.
    """
    parser = argparse.ArgumentParser(description="Saved spread models and recorded spread runs")
    parser.add_argument("--list", action="store_true", help="print the saved spread models")
    parser.add_argument("--history", action="store_true", help="print the recorded spread runs")
    args = parser.parse_args(argv)
    if not args.list and not args.history:
        parser.error("nothing to do: pass --list or --history")
    with connect(read_only=True) as connection:
        artifacts = load_spread_artifacts(connection) if args.list else pd.DataFrame()
        runs = load_spread_runs(connection) if args.history else pd.DataFrame()
    if args.list:
        if artifacts.empty:
            print("no spread models saved")
        else:
            columns = ["saved_at", "name", "file_name", "training_seasons", "test_rmse", "dirty"]
            print(artifacts[columns].round(4).to_string(index=False))
    if args.history:
        if runs.empty:
            print("no spread runs recorded")
        else:
            columns = ["run_at", "name", "games", "rmse", "win_brier", "code_version", "dirty"]
            print(runs[columns].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
