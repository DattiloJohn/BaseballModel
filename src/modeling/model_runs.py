"""Saved model runs: the walk-forward results of a model, recorded in the warehouse.

A recorded run answers "what produced this number?" later on. :func:`record_run` writes
three ``meta`` tables in one transaction:

* ``meta.model_runs``: one row per run. When it ran, the code (the git commit, plus a digest
  of any uncommitted changes), the training matrix (``input_hash``), the data builds it read,
  the seed, the configuration, the environment and the pooled out-of-sample metrics.
* ``meta.model_run_seasons``: the season-by-season walk-forward metrics.
* ``meta.model_run_predictions``: every out-of-sample probability, keyed by ``game_pk``, so
  two runs can be compared game by game without retraining.

Nothing is recorded unless a caller asks, so exploratory runs stay out of the tables. Fitted
models are saved separately by :mod:`src.modeling.model_store`; a run is reproduced from its commit,
seed and ``input_hash``.

CLI
---
    python -m src.modeling.model_runs --history      # recorded runs, newest first
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from src.core.config import PROJECT_ROOT
from src.modeling.run_models import DECISION_THRESHOLD, SEED, season_table
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import read_build_state

ADOPTED_V2_RUN_ID: Final[str] = "334a0ea18bc2406d8092441fd2b73d07"
"""The recorded walk-forward run of the adopted V2 model (README §2; recorded 2026-12-21 from
commit ``8201534`` with Retrosheet 2026 loaded and 2020 in the frame, 150 inputs, pooled Brier
0.24140 on 15,295 games; before it ``2e53e2d1``). Dashboards pin it by id, so a later run saved
under the same name cannot change which run they describe."""
ADOPTED_ELO_RUN_ID: Final[str] = "a4fe784b6bf34671b3545a3e66590a85"
"""The recorded walk-forward run of the Elo-anchored model, the primary home-win model
(recorded 2026-12-21 from commit ``8201534``, June-September, pooled Brier 0.23976 on 15,140
games)."""
RUNS_TABLE: Final[str] = "meta.model_runs"
RUN_SEASONS_TABLE: Final[str] = "meta.model_run_seasons"
RUN_PREDICTIONS_TABLE: Final[str] = "meta.model_run_predictions"
DATA_TABLES: Final[tuple[str, ...]] = (
    "platinum.game_features",
    "platinum.lineup_features",
    "platinum.game_odds",
)
"""The warehouse tables a walk-forward run reads; their builds are recorded with the run."""
ENVIRONMENT_PACKAGES: Final[tuple[str, ...]] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "catboost",
    "duckdb",
)

_TABLE_DDL: Final[tuple[str, ...]] = (
    f"""CREATE TABLE IF NOT EXISTS {RUNS_TABLE} (
        run_id VARCHAR PRIMARY KEY, run_at TIMESTAMP, name VARCHAR, code_version VARCHAR,
        dirty BOOLEAN, input_hash VARCHAR, data_versions VARCHAR, seed INTEGER,
        config VARCHAR, environment VARCHAR, games INTEGER, brier DOUBLE, log_loss DOUBLE,
        roc_auc DOUBLE, accuracy DOUBLE
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUN_SEASONS_TABLE} (
        run_id VARCHAR, season INTEGER, n_train INTEGER, n_test INTEGER, accuracy DOUBLE,
        log_loss DOUBLE, brier DOUBLE, roc_auc DOUBLE, PRIMARY KEY (run_id, season)
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUN_PREDICTIONS_TABLE} (
        run_id VARCHAR, game_pk BIGINT, season INTEGER, label INTEGER, probability DOUBLE,
        PRIMARY KEY (run_id, game_pk)
    )""",
)


class ModelRun(BaseModel):
    """One recorded walk-forward run, as stored in :data:`RUNS_TABLE`."""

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
    brier: float
    log_loss: float
    roc_auc: float
    accuracy: float


class CodeState(NamedTuple):
    """The git state of the checkout a run came from."""

    version: str
    dirty: bool


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def code_state(root: Path = PROJECT_ROOT) -> CodeState:
    """The commit of ``root``, and whether it has uncommitted changes.

    A dirty tree is versioned as ``<commit>+<digest>``. The digest covers the diff against
    HEAD and the contents of untracked files, so two dirty runs with different edits never
    share a version. Without git the version is ``unknown`` and the run counts as dirty.
    """
    try:
        commit = _git(root, "rev-parse", "--short", "HEAD").decode().strip()
        if not _git(root, "status", "--porcelain").strip():
            return CodeState(commit, dirty=False)
        digest = hashlib.sha256(_git(root, "diff", "HEAD", "--binary"))
        untracked = _git(root, "ls-files", "--others", "--exclude-standard").decode().splitlines()
        for name in untracked:
            digest.update(name.encode())
            if (root / name).is_file():  # a link to a directory is listed as one entry
                digest.update((root / name).read_bytes())
    except (OSError, subprocess.CalledProcessError):
        return CodeState("unknown", dirty=True)
    return CodeState(f"{commit}+{digest.hexdigest()[:12]}", dirty=True)


def input_hash(features: pd.DataFrame, labels: pd.Series[int]) -> str:
    """SHA-256 of the training matrix: column names, then each row's features and label.

    Row order is part of the hash, since walk-forward training depends on it.
    """
    table = features.reset_index(drop=True).assign(__label__=np.asarray(labels))
    digest = hashlib.sha256(",".join(table.columns).encode())
    digest.update(pd.util.hash_pandas_object(table, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def environment() -> dict[str, str]:
    """Python and the numerical packages a run depends on, by version."""
    versions = {"python": platform.python_version()}
    for package in ENVIRONMENT_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "missing"
    return versions


def data_versions(
    connection: duckdb.DuckDBPyConnection, tables: Sequence[str] = DATA_TABLES
) -> dict[str, dict[str, object] | None]:
    """The build each of ``tables`` was read from: its rows, build time and code fingerprint.

    Recorded with a run or a saved model so the exact inputs can be identified later. A table
    with no build record maps to None.
    """
    state = read_build_state(connection)
    versions: dict[str, dict[str, object] | None] = {}
    for table in tables:
        build = state.get(table)
        versions[table] = (
            None
            if build is None
            else {
                "rows": build.rows,
                "built_at": build.built_at.isoformat(),
                "code_fingerprint": build.code_fingerprint,
            }
        )
    return versions


def to_json(value: object) -> str:
    """Canonical JSON text (sorted keys), for the JSON columns of the ``meta`` tables."""
    return json.dumps(value, sort_keys=True, default=str)


def prediction_rows(run_id: str, games: pd.DataFrame, game_pks: pd.Series[int]) -> pd.DataFrame:
    """One :data:`RUN_PREDICTIONS_TABLE` row per game of ``games``.

    Raises:
        ValueError: If a game has no ``game_pk``, a probability is missing or outside [0, 1],
            or a game appears twice.
    """
    if not games.index.isin(game_pks.index).all():
        raise ValueError("every predicted game needs a game_pk")
    probabilities = games["probability"].to_numpy(dtype="float64")
    if np.isnan(probabilities).any() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("every prediction needs a probability between 0 and 1")
    rows = pd.DataFrame(
        {
            "run_id": run_id,
            "game_pk": game_pks.loc[games.index].to_numpy(dtype="int64"),
            "season": games["season"].to_numpy(dtype="int64"),
            "label": games["label"].to_numpy(dtype="int64"),
            "probability": probabilities,
        }
    )
    if rows["game_pk"].duplicated().any():
        raise ValueError("a game appears twice in the predictions")
    return rows


def insert_frame(connection: duckdb.DuckDBPyConnection, table: str, rows: pd.DataFrame) -> None:
    """Append ``rows`` to ``table``, matching columns by name."""
    connection.register("_run_rows", rows)
    try:
        connection.execute(f"INSERT INTO {table} BY NAME SELECT * FROM _run_rows")
    finally:
        connection.unregister("_run_rows")


def record_run(
    connection: duckdb.DuckDBPyConnection,
    *,
    name: str,
    features: pd.DataFrame,
    labels: pd.Series[int],
    seasons: pd.Series[int],
    game_pks: pd.Series[int],
    games: pd.DataFrame,
    config: Mapping[str, object],
    root: Path = PROJECT_ROOT,
    data_tables: Sequence[str] = DATA_TABLES,
) -> ModelRun:
    """Save one walk-forward run and return its record.

    Args:
        connection: A read-write warehouse connection.
        name: A short label for the run, e.g. ``"v2 walk-forward"``.
        features: The training matrix, in time order, exactly as walk-forward saw it.
        labels: Home-win labels aligned to ``features``.
        seasons: Each row's season, aligned to ``features``.
        game_pks: Each row's ``gamePk``, indexed like ``features``.
        games: :func:`src.modeling.run_models.walk_forward_predictions` output for these inputs,
            indexed like ``features``.
        config: What the run was configured with (feature columns, boosters, settings). Stored
            as JSON.
        root: The checkout whose git state is recorded.
        data_tables: The tables the inputs were read from; their builds are recorded.

    Raises:
        ValueError: If ``games`` is not indexed like ``features``, or its predictions fail
            :func:`prediction_rows`' checks.
    """
    if not games.index.isin(features.index).all():
        raise ValueError("games must be indexed like features")
    run_id = uuid.uuid4().hex
    state = code_state(root)
    predictions = prediction_rows(run_id, games, game_pks)
    outcomes = games["label"].to_numpy()
    probabilities = games["probability"].to_numpy(dtype="float64")
    calls = (probabilities >= DECISION_THRESHOLD).astype(int)
    run = ModelRun(
        run_id=run_id,
        run_at=datetime.now(),
        name=name,
        code_version=state.version,
        dirty=state.dirty,
        input_hash=input_hash(features, labels),
        data_versions=to_json(data_versions(connection, data_tables)),
        seed=SEED,
        config=to_json(config),
        environment=to_json(environment()),
        games=len(games),
        brier=float(brier_score_loss(outcomes, probabilities)),
        log_loss=float(log_loss(outcomes, probabilities)),
        roc_auc=float(roc_auc_score(outcomes, probabilities)),
        accuracy=float(accuracy_score(outcomes, calls)),
    )
    seasons_rows = season_table(games, seasons).reset_index().assign(run_id=run_id)
    ensure_run_tables(connection)
    connection.execute("BEGIN TRANSACTION")
    try:
        insert_frame(connection, RUNS_TABLE, pd.DataFrame([run.model_dump()]))
        insert_frame(connection, RUN_SEASONS_TABLE, seasons_rows)
        insert_frame(connection, RUN_PREDICTIONS_TABLE, predictions)
        connection.execute("COMMIT")
    except duckdb.Error:
        connection.execute("ROLLBACK")
        raise
    return run


def create_meta_tables(connection: duckdb.DuckDBPyConnection, ddl: Sequence[str]) -> None:
    """Create the ``meta`` schema and run each ``CREATE TABLE IF NOT EXISTS`` statement in ``ddl``."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS meta")
    for statement in ddl:
        connection.execute(statement)


def ensure_run_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the three run tables in the ``meta`` schema if they are absent."""
    create_meta_tables(connection, _TABLE_DDL)


def load_runs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every recorded run, newest first (empty if none is recorded yet)."""
    exists = connection.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_schema = 'meta' AND table_name = 'model_runs'"
    ).fetchone()
    if not exists or not exists[0]:
        return pd.DataFrame()
    return connection.execute(f"SELECT * FROM {RUNS_TABLE} ORDER BY run_at DESC").df()


def main(argv: list[str] | None = None) -> int:
    """List the recorded walk-forward runs (``--history``)."""
    parser = argparse.ArgumentParser(description="Saved model runs")
    parser.add_argument("--history", action="store_true", help="print recorded runs")
    args = parser.parse_args(argv)
    if not args.history:
        parser.error("nothing to do: pass --history")
    with connect(read_only=True) as connection:
        runs = load_runs(connection)
    if runs.empty:
        print("no runs recorded")
        return 0
    columns = [
        "run_at",
        "name",
        "code_version",
        "dirty",
        "games",
        "brier",
        "log_loss",
        "roc_auc",
        "accuracy",
    ]
    print(runs[columns].round(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
