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
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sports_core.run_records import input_hash, to_json

from src.core.config import PROJECT_ROOT
from src.modeling import store_common
from src.modeling.model_runs import DATA_TABLES
from src.modeling.run_models import (
    DECISION_THRESHOLD,
    ModelSearchResult,
    Probabilities,
    ProbabilityModel,
    home_win_probability,
)
from src.modeling.store_common import ModelLoadError as ModelLoadError
from src.warehouse.warehouse import connect

MODELS_DIR: Final[Path] = PROJECT_ROOT / "data" / "models"
ARTIFACTS_TABLE: Final[str] = "meta.model_artifacts"
ADOPTED_V2_ARTIFACT_ID: Final[str] = "cf0b32705c6e4ec2b776024feae18e35"
"""The saved copy of the adopted V2 model (Gradient Boosting search winner, 150 inputs, holdout
Brier 0.24362 on the last 40% of games; saved 2026-12-21, before it ``f689a789`` with 0.24398
on a warehouse without 2020 in the frame). Pinned by id: later notebook runs saved models under
the same name with extra experiment inputs, so "the newest model with this name" is not it."""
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
    content = store_common.serialize(fitted)
    artifact = ModelArtifact(
        **store_common.artifact_stamp(connection, content, data_tables, root),
        name=name,
        feature_columns=to_json(list(fitted.feature_columns)),
        training_seasons=training_seasons,
        training_rows=training_rows,
        base_rate=base_rate,
        **store_common.holdout_fields(holdout, HoldoutMetrics._fields),
    )
    store_common.write_artifact(
        connection,
        artifact,
        content,
        file_name=artifact.file_name,
        directory=directory,
        table=ARTIFACTS_TABLE,
        ddl=[_TABLE_DDL],
    )
    return artifact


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
    artifact, fitted = store_common.read_artifact(
        connection,
        artifact_id,
        table=ARTIFACTS_TABLE,
        directory=directory,
        artifact_type=ModelArtifact,
        fitted_type=FittedModel,
        kind="model",
        allow_version_mismatch=allow_version_mismatch,
    )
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
    saved = SavedSearch(
        result, input_hash(features, labels), store_common.environment(), datetime.now()
    )
    return store_common.write_search(saved, search_path(features, labels, directory))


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
    saved = store_common.read_search_file(path, SavedSearch)
    if not allow_version_mismatch:
        store_common.require_same_environment(saved.environment, "the saved search was built")
    return saved.result


def home_win_probabilities(fitted: FittedModel, features: pd.DataFrame) -> Probabilities:
    """Home-win probabilities for raw feature rows, filled and ordered as at training time.

    Raises:
        ValueError: If a feature column the model was fitted on is missing.
    """
    filled = store_common.filled_features(fitted.feature_columns, fitted.medians, features)
    probabilities: Probabilities = home_win_probability(fitted.estimator, filled)
    return probabilities


def load_artifacts(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every indexed model, newest first (empty if none is saved yet)."""
    return store_common.newest_first(connection, ARTIFACTS_TABLE, "saved_at")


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
