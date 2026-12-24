"""Saved fitted models: joblib files under ``data/models/``, indexed in ``meta.model_artifacts``.

In plain words: saves finished models to disk and refuses to load a damaged or outdated one.

:func:`save_model` writes a :class:`FittedModel`: the estimator, the feature columns in the
order it was fitted on, and the training medians that missing values are filled with. Each
file is indexed by one row of ``meta.model_artifacts``: its SHA-256, the library versions it
was built with, the code and data builds, the training window and its holdout scores (the
same metrics a recorded run stores: Brier, log loss, AUC and accuracy).

:func:`save_search` and :func:`load_search` keep a whole model search (every calibrated model,
not only the winner) so a notebook can reuse it instead of searching again. A saved search is
filed under the hash of the features and labels it was run on, so it is only ever loaded for
exactly that data.

:func:`load_model` checks the file's SHA-256 against the index, and the library versions
against the saved ones, before unpickling. :func:`home_win_probabilities` then scores raw
feature rows the way the V2 notebook scores its test set.

Security: joblib files are pickles, and loading one runs code. Load only files this project
wrote. The checksum guards against corruption and accidental edits, not against someone who
can rewrite both the file and its index row.

CLI
---
    python -m src.modeling.model_store --list      # saved models, newest first
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import uuid
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Final, NamedTuple

import duckdb
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from src.core.config import PROJECT_ROOT
from src.core.moved_modules import load_pickle
from src.modeling.model_runs import (
    DATA_TABLES,
    code_state,
    data_versions,
    environment,
    input_hash,
    insert_frame,
    to_json,
)
from src.modeling.run_models import (
    DECISION_THRESHOLD,
    ModelSearchResult,
    Probabilities,
    ProbabilityModel,
    home_win_probability,
)
from src.warehouse.warehouse import connect

MODELS_DIR: Final[Path] = PROJECT_ROOT / "data" / "models"
ARTIFACTS_TABLE: Final[str] = "meta.model_artifacts"
ADOPTED_V2_ARTIFACT_ID: Final[str] = "cf0b32705c6e4ec2b776024feae18e35"
"""The saved copy of the adopted V2 model (Gradient Boosting search winner, 150 inputs, holdout
Brier 0.24362 on the last 40% of games; saved 2026-12-21, before it ``f689a789`` with 0.24398
on a warehouse without 2020 in the frame). Pinned by id: later notebook runs saved models under
the same name with extra experiment inputs, so "the newest model with this name" is not it."""
ADOPTED_ELO_ARTIFACT_ID: Final[str] = "227ea7c17f0a4013aad1c4bf9bedca9f"
"""The saved Elo-anchored model, the primary home-win model: fitted on every season 2016-2026
(saved 2026-12-21), so it has no holdout scores; its run is its out-of-sample record."""
SEARCHES_DIR: Final[Path] = MODELS_DIR / "searches"
"""Saved model searches, one file per training matrix: ``search_<input hash>.joblib``."""
_TABLE_DDL: Final[str] = f"""
    CREATE TABLE IF NOT EXISTS {ARTIFACTS_TABLE} (
        artifact_id VARCHAR PRIMARY KEY, saved_at TIMESTAMP, name VARCHAR, file_name VARCHAR,
        sha256 VARCHAR, size_bytes BIGINT, code_version VARCHAR, dirty BOOLEAN,
        data_versions VARCHAR, environment VARCHAR, feature_columns VARCHAR,
        training_seasons VARCHAR, training_rows INTEGER, base_rate DOUBLE, test_brier DOUBLE,
        test_games INTEGER, test_log_loss DOUBLE, test_roc_auc DOUBLE, test_accuracy DOUBLE
    )"""
# Added after the first models were saved; an older table gains them on the next save.
_ADDED_COLUMNS: Final[dict[str, str]] = {
    "test_games": "INTEGER",
    "test_log_loss": "DOUBLE",
    "test_roc_auc": "DOUBLE",
    "test_accuracy": "DOUBLE",
}


class ModelLoadError(RuntimeError):
    """A saved model cannot be loaded safely: unknown, altered, or built with other libraries."""


class FittedModel(NamedTuple):
    """A fitted model and what it needs to score raw feature rows.

    ``feature_columns`` is the order the estimator was fitted on. ``medians`` are the training
    medians missing values are filled with, and zeros for any still missing after that.
    """

    estimator: ProbabilityModel
    feature_columns: tuple[str, ...]
    medians: pd.Series[float]


class HoldoutMetrics(NamedTuple):
    """A model's scores on its holdout games: the metrics a recorded run stores."""

    games: int
    brier: float
    log_loss: float
    roc_auc: float
    accuracy: float


class ModelArtifact(BaseModel):
    """One saved model, as indexed in :data:`ARTIFACTS_TABLE`."""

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
    base_rate: float
    test_brier: float | None
    test_games: int | None = None
    test_log_loss: float | None = None
    test_roc_auc: float | None = None
    test_accuracy: float | None = None


class SavedModel(NamedTuple):
    """A model read back from disk, with its index row."""

    artifact: ModelArtifact
    fitted: FittedModel


def ensure_artifact_table(connection: duckdb.DuckDBPyConnection) -> None:
    """Create :data:`ARTIFACTS_TABLE` in the ``meta`` schema if it is absent."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS meta")
    connection.execute(_TABLE_DDL)
    for column, column_type in _ADDED_COLUMNS.items():
        connection.execute(
            f"ALTER TABLE {ARTIFACTS_TABLE} ADD COLUMN IF NOT EXISTS {column} {column_type}"
        )


def holdout_metrics(labels: pd.Series[int], probabilities: Probabilities) -> HoldoutMetrics:
    """Score holdout probabilities as :func:`src.modeling.model_runs.record_run` scores a run.

    Accuracy calls a home win when the probability reaches
    :data:`src.modeling.run_models.DECISION_THRESHOLD`.
    """
    outcomes = np.asarray(labels)
    calls = (probabilities >= DECISION_THRESHOLD).astype(int)
    return HoldoutMetrics(
        games=len(outcomes),
        brier=float(brier_score_loss(outcomes, probabilities)),
        log_loss=float(log_loss(outcomes, probabilities)),
        roc_auc=float(roc_auc_score(outcomes, probabilities)),
        accuracy=float(accuracy_score(outcomes, calls)),
    )


def save_model(
    connection: duckdb.DuckDBPyConnection,
    fitted: FittedModel,
    *,
    name: str,
    training_seasons: str,
    training_rows: int,
    base_rate: float,
    holdout: HoldoutMetrics | None = None,
    directory: Path = MODELS_DIR,
    root: Path = PROJECT_ROOT,
    data_tables: Sequence[str] = DATA_TABLES,
) -> ModelArtifact:
    """Write ``fitted`` to ``directory`` and index it in :data:`ARTIFACTS_TABLE`.

    Args:
        connection: A read-write warehouse connection.
        fitted: The model and the columns and medians it scores with.
        name: A short label, e.g. ``"v2 XGBoost (model search winner)"``.
        training_seasons: The seasons it was trained on, e.g. ``"2016-2020"``.
        training_rows: Rows it was trained on.
        base_rate: The training home-win rate.
        holdout: Its holdout scores (:func:`holdout_metrics`), if it has a holdout.
        directory: Where the file goes.
        root: The checkout whose git state is recorded.
        data_tables: The tables the model was trained from; their builds are recorded.
    """
    payload = io.BytesIO()
    joblib.dump(fitted, payload)
    content = payload.getvalue()
    state = code_state(root)
    artifact_id = uuid.uuid4().hex
    artifact = ModelArtifact(
        artifact_id=artifact_id,
        saved_at=datetime.now(),
        name=name,
        file_name=f"{artifact_id}.joblib",
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        code_version=state.version,
        dirty=state.dirty,
        data_versions=to_json(data_versions(connection, data_tables)),
        environment=to_json(environment()),
        feature_columns=to_json(list(fitted.feature_columns)),
        training_seasons=training_seasons,
        training_rows=training_rows,
        base_rate=base_rate,
        test_brier=None if holdout is None else holdout.brier,
        test_games=None if holdout is None else holdout.games,
        test_log_loss=None if holdout is None else holdout.log_loss,
        test_roc_auc=None if holdout is None else holdout.roc_auc,
        test_accuracy=None if holdout is None else holdout.accuracy,
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / artifact.file_name
    path.write_bytes(content)
    try:
        ensure_artifact_table(connection)
        insert_frame(connection, ARTIFACTS_TABLE, pd.DataFrame([artifact.model_dump()]))
    except duckdb.Error:
        path.unlink(missing_ok=True)
        raise
    return artifact


def _has_artifact_table(connection: duckdb.DuckDBPyConnection) -> bool:
    exists = connection.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_schema = 'meta' AND table_name = 'model_artifacts'"
    ).fetchone()
    return bool(exists and exists[0])


def _artifact_row(connection: duckdb.DuckDBPyConnection, artifact_id: str) -> ModelArtifact:
    if not _has_artifact_table(connection):
        raise ModelLoadError(f"no saved model with id {artifact_id}")
    result = connection.execute(
        f"SELECT * FROM {ARTIFACTS_TABLE} WHERE artifact_id = ?", [artifact_id]
    )
    row = result.fetchone()
    if row is None:
        raise ModelLoadError(f"no saved model with id {artifact_id}")
    columns = [description[0] for description in result.description]
    return ModelArtifact(**dict(zip(columns, row, strict=True)))


def load_model(
    connection: duckdb.DuckDBPyConnection,
    artifact_id: str,
    *,
    directory: Path = MODELS_DIR,
    allow_version_mismatch: bool = False,
) -> SavedModel:
    """Read a saved model back, after checking its checksum and library versions.

    Raises:
        ModelLoadError: If the id is unknown, the file is missing or its checksum differs
            from the index, or it was built with other library versions (unless
            ``allow_version_mismatch``).
    """
    artifact = _artifact_row(connection, artifact_id)
    path = directory / artifact.file_name
    if not path.exists():
        raise ModelLoadError(f"{path} is missing")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != artifact.sha256:
        raise ModelLoadError(f"{path} does not match the checksum recorded for it")
    saved = json.loads(artifact.environment)
    current = environment()
    if saved != current and not allow_version_mismatch:
        changed = [
            f"{key} {saved.get(key)} -> {current.get(key)}"
            for key in sorted(set(saved) | set(current))
            if saved.get(key) != current.get(key)
        ]
        raise ModelLoadError(
            "built with different library versions ("
            + ", ".join(changed)
            + "); pass allow_version_mismatch=True to load it anyway"
        )
    fitted = load_pickle(content, FittedModel)
    return SavedModel(artifact, fitted)


class SavedSearch(NamedTuple):
    """A model search as written to disk, with what is needed to trust it on load."""

    result: ModelSearchResult
    input_hash: str
    environment: dict[str, str]
    saved_at: datetime


def search_path(
    features: pd.DataFrame, labels: pd.Series[int], directory: Path = SEARCHES_DIR
) -> Path:
    """Where the search for exactly these features and labels is (or would be) saved."""
    return directory / f"search_{input_hash(features, labels)[:20]}.joblib"


def save_search(
    result: ModelSearchResult,
    features: pd.DataFrame,
    labels: pd.Series[int],
    directory: Path = SEARCHES_DIR,
) -> Path:
    """Write a whole model search to ``directory``, replacing an earlier one for the same data.

    Args:
        result: What :func:`src.modeling.run_models.run_all_models` returned.
        features: The full feature matrix the train and test sets were cut from, in order.
        labels: Its labels.
        directory: Where the file goes.
    """
    saved = SavedSearch(result, input_hash(features, labels), environment(), datetime.now())
    return write_search_file(saved, search_path(features, labels, directory))


def write_search_file(saved: object, path: Path) -> Path:
    """Write a saved search, replacing an earlier one only once the new file is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    try:
        joblib.dump(saved, partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def read_search_file[Saved](path: Path, saved_type: type[Saved]) -> Saved:
    """What a saved search's file holds.

    Raises:
        ModelLoadError: If the file is damaged, as when the computer stopped while writing it.
    """
    content = path.read_bytes()
    try:
        return load_pickle(content, saved_type)
    except Exception as error:  # a damaged file can raise almost anything
        raise ModelLoadError(f"{path.name} cannot be read ({error!r}); run it again") from error


def load_search(
    features: pd.DataFrame,
    labels: pd.Series[int],
    directory: Path = SEARCHES_DIR,
    *,
    allow_version_mismatch: bool = False,
) -> ModelSearchResult:
    """The model search saved for exactly these features and labels.

    The file is found by the hash of the data, so a search run on other columns, other rows or
    another row order is never returned.

    Raises:
        ModelLoadError: If no search was saved for this data, its file is damaged, or it was
            built with other library versions (unless ``allow_version_mismatch``).
    """
    path = search_path(features, labels, directory)
    if not path.exists():
        raise ModelLoadError(
            f"no saved model search for these features and labels ({path.name}); "
            "run the search once and save it"
        )
    saved = read_search_file(path, SavedSearch)
    current = environment()
    if saved.environment != current and not allow_version_mismatch:
        changed = [
            f"{key} {saved.environment.get(key)} -> {current.get(key)}"
            for key in sorted(set(saved.environment) | set(current))
            if saved.environment.get(key) != current.get(key)
        ]
        raise ModelLoadError(
            "the saved search was built with different library versions ("
            + ", ".join(changed)
            + "); pass allow_version_mismatch=True to load it anyway"
        )
    return saved.result


def home_win_probabilities(fitted: FittedModel, features: pd.DataFrame) -> Probabilities:
    """Home-win probabilities for raw feature rows, filled and ordered as at training time.

    Raises:
        ValueError: If a feature column the model was fitted on is missing.
    """
    missing = [column for column in fitted.feature_columns if column not in features.columns]
    if missing:
        raise ValueError(
            f"features are missing {len(missing)} column(s) the model needs, e.g. {missing[:3]}"
        )
    filled = features[list(fitted.feature_columns)].fillna(fitted.medians).fillna(0)
    probabilities: Probabilities = home_win_probability(fitted.estimator, filled)
    return probabilities


def load_artifacts(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every indexed model, newest first (empty if none is saved yet)."""
    if not _has_artifact_table(connection):
        return pd.DataFrame()
    return connection.execute(f"SELECT * FROM {ARTIFACTS_TABLE} ORDER BY saved_at DESC").df()


def main(argv: list[str] | None = None) -> int:
    """List the saved fitted models (``--list``)."""
    parser = argparse.ArgumentParser(description="Saved fitted models")
    parser.add_argument("--list", action="store_true", help="print the saved models")
    args = parser.parse_args(argv)
    if not args.list:
        parser.error("nothing to do: pass --list")
    with connect(read_only=True) as connection:
        artifacts = load_artifacts(connection)
    if artifacts.empty:
        print("no models saved")
        return 0
    columns = [
        "saved_at",
        "name",
        "file_name",
        "training_seasons",
        "test_brier",
        "code_version",
        "dirty",
    ]
    print(artifacts[columns].round(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
