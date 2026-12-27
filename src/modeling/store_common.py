"""The mechanics every model store shares: saving, loading and recording.

In plain words: the shared steps for saving, loading and recording models of runs, margins and
strikeouts.

:mod:`src.totals.total_store`, :mod:`src.spreads.spread_store` and
:mod:`src.strikeouts.strikeout_store` each keep their own tables, schemas and scores. What they
do with them is the same, and lives here once:

* a saved model is a joblib file plus one index row (checksum, code, data and library
  versions), and is read back only if the checksum and the library versions still match;
* a recorded walk-forward run is one run row, its per-season rows and its per-game
  predictions, written in one transaction.

Security: joblib files are pickles; load only files this project wrote. The checksum guards
against corruption and accidental edits.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import duckdb
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sports_core.database import create_meta_tables, insert_frame
from sports_core.run_records import input_hash, to_json

from src.core.duckdb_queries import qualified_table_exists
from src.core.moved_modules import load_pickle
from src.modeling.model_runs import code_state, data_versions, environment, run_environment
from src.modeling.model_store import ModelLoadError, read_search_file, write_search_file
from src.modeling.run_models import SEED
from src.warehouse.warehouse import connect


# ---------------------------------------------------------------------------
# Saved models
# ---------------------------------------------------------------------------
class ArtifactRow(BaseModel):
    """The index columns every saved model has (:func:`artifact_stamp` and the training rows)."""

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


class RunRow(BaseModel):
    """The columns every recorded walk-forward run has, before its scores."""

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


def serialize(fitted: object) -> bytes:
    """``fitted`` as the bytes of a joblib file."""
    payload = io.BytesIO()
    joblib.dump(fitted, payload)
    return payload.getvalue()


def artifact_stamp(
    connection: duckdb.DuckDBPyConnection,
    content: bytes,
    data_tables: Sequence[str],
    root: Path,
) -> dict[str, Any]:
    """The index fields every saved model has: id, file, checksum and versions.

    Args:
        connection: A warehouse connection (the input tables' builds are read from it).
        content: The joblib file's bytes.
        data_tables: The warehouse tables the model reads.
        root: The checkout whose git state is recorded.
    """
    state = code_state(root)
    artifact_id = uuid.uuid4().hex
    return {
        "artifact_id": artifact_id,
        "saved_at": datetime.now(),
        "file_name": f"{artifact_id}.joblib",
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
        "code_version": state.version,
        "dirty": state.dirty,
        "data_versions": to_json(data_versions(connection, data_tables)),
        "environment": to_json(environment()),
    }


def holdout_fields(holdout: BaseModel | None, names: Sequence[str]) -> dict[str, Any]:
    """``test_<name>`` for each score in ``names``: the holdout's value, or None without one."""
    return {f"test_{name}": None if holdout is None else getattr(holdout, name) for name in names}


def write_artifact(
    connection: duckdb.DuckDBPyConnection,
    artifact: BaseModel,
    content: bytes,
    *,
    file_name: str,
    directory: Path,
    table: str,
    ddl: Sequence[str],
) -> None:
    """Write the model file and its index row; the file is removed if the row cannot be written."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / file_name
    path.write_bytes(content)
    try:
        create_meta_tables(connection, ddl)
        insert_frame(connection, table, pd.DataFrame([artifact.model_dump()]))
    except duckdb.Error:
        path.unlink(missing_ok=True)
        raise


def read_artifact[Artifact: BaseModel, Fitted](
    connection: duckdb.DuckDBPyConnection,
    artifact_id: str,
    *,
    table: str,
    directory: Path,
    artifact_type: type[Artifact],
    fitted_type: type[Fitted],
    kind: str,
    allow_version_mismatch: bool = False,
) -> tuple[Artifact, Fitted]:
    """Read a saved model back, after checking its checksum and library versions.

    Args:
        connection: A warehouse connection.
        artifact_id: The model's id in ``table``.
        table: The index table.
        directory: Where the model files are.
        artifact_type: The index row's Pydantic model; it needs ``file_name``, ``sha256`` and
            ``environment``.
        fitted_type: What the file must hold.
        kind: The model family as the error message names it, e.g. ``"totals"``.
        allow_version_mismatch: Load a model built with other library versions.

    Raises:
        ModelLoadError: If the id is unknown, the file is missing or altered, or it was built
            with other library versions (unless ``allow_version_mismatch``).
    """
    if not qualified_table_exists(connection, table):
        raise ModelLoadError(f"no saved {kind} model with id {artifact_id}")
    result = connection.execute(f"SELECT * FROM {table} WHERE artifact_id = ?", [artifact_id])
    row = result.fetchone()
    if row is None:
        raise ModelLoadError(f"no saved {kind} model with id {artifact_id}")
    columns = [description[0] for description in result.description]
    values: dict[str, Any] = dict(zip(columns, row, strict=True))
    artifact = artifact_type(**values)
    path = directory / str(values["file_name"])
    if not path.exists():
        raise ModelLoadError(f"{path} is missing")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != values["sha256"]:
        raise ModelLoadError(f"{path} does not match the checksum recorded for it")
    if json.loads(values["environment"]) != environment() and not allow_version_mismatch:
        raise ModelLoadError(
            "built with different library versions; pass allow_version_mismatch=True to load it"
        )
    return artifact, load_pickle(content, fitted_type)


def filled_features(
    feature_columns: Sequence[str], medians: pd.Series[float], features: pd.DataFrame
) -> pd.DataFrame:
    """Raw feature rows ordered and filled as at training time (medians, then 0).

    Raises:
        ValueError: If a feature column the model was fitted on is missing.
    """
    missing = [column for column in feature_columns if column not in features.columns]
    if missing:
        raise ValueError(
            f"features are missing {len(missing)} column(s) the model needs, e.g. {missing[:3]}"
        )
    return features[list(feature_columns)].fillna(medians).fillna(0)


def newest_first(
    connection: duckdb.DuckDBPyConnection, table: str, time_column: str
) -> pd.DataFrame:
    """Every row of ``table``, newest first (empty if the table does not exist yet)."""
    if not qualified_table_exists(connection, table):
        return pd.DataFrame()
    return connection.execute(f"SELECT * FROM {table} ORDER BY {time_column} DESC").df()


# ---------------------------------------------------------------------------
# Saved searches
# ---------------------------------------------------------------------------
class SavedSearchFile(Protocol):
    """What a saved search holds so that it can be trusted on load."""

    @property
    def environment(self) -> dict[str, str]:
        """The library versions it was built with."""

    @property
    def registry(self) -> str | None:
        """:func:`sports_core.model_lists.specs_fingerprint` of the families searched (None in the oldest files)."""


def search_file(
    directory: Path, prefix: str, features: pd.DataFrame, labels: pd.Series[Any]
) -> Path:
    """Where the search for exactly these features and labels is (or would be) saved."""
    return directory / f"{prefix}{input_hash(features, labels)[:20]}.joblib"


def write_search(saved: object, path: Path) -> Path:
    """Write a saved search to ``path``, replacing an earlier one for the same data."""
    return write_search_file(saved, path)


def read_search[Saved: SavedSearchFile](
    path: Path,
    saved_type: type[Saved],
    *,
    registry: str,
    kind: str,
    label_name: str,
    allow_version_mismatch: bool = False,
) -> Saved:
    """The search saved at ``path``, if it was run under ``registry`` and these library versions.

    Args:
        path: :func:`search_file` of the data.
        saved_type: What the file must hold.
        registry: The current :func:`sports_core.model_lists.specs_fingerprint`.
        kind: The model family as the messages name it, e.g. ``"totals"``.
        label_name: The labels' plural name in the messages, e.g. ``"margins"``.
        allow_version_mismatch: Load a search built with other library versions.

    Raises:
        ModelLoadError: If none was saved for this data, its file is damaged, it was run with other
            families or search spaces, or it was built with other library versions (unless
            ``allow_version_mismatch``).
    """
    if not path.exists():
        raise ModelLoadError(
            f"no saved {kind} search for these features and {label_name} ({path.name}); "
            "run the search once and save it"
        )
    saved = read_search_file(path, saved_type)
    if saved.registry != registry:
        raise ModelLoadError(
            f"the saved {kind} search was run with other model families or search spaces; "
            "run the search again"
        )
    if saved.environment != environment() and not allow_version_mismatch:
        raise ModelLoadError(
            f"the saved {kind} search was built with different library versions; "
            "pass allow_version_mismatch=True to load it anyway"
        )
    return saved


# ---------------------------------------------------------------------------
# Recorded runs
# ---------------------------------------------------------------------------
def check_run_inputs(
    features: pd.DataFrame,
    labels: pd.Series[int],
    seasons: pd.Series[int],
    predictions: pd.DataFrame,
    *,
    label_name: str,
    row_name: str,
) -> None:
    """Refuse a run whose labels, seasons or predictions do not line up with its features.

    Args:
        features: The matrix walk-forward saw.
        labels: Each row's actual value.
        seasons: Each row's season.
        predictions: The walk-forward output, with a ``label`` column.
        label_name: The labels' plural name in the messages, e.g. ``"totals"``.
        row_name: The rows' plural name in the messages, ``"games"`` or ``"starts"``.

    Raises:
        ValueError: If ``labels`` or ``seasons`` is not indexed exactly like ``features``, or
            ``predictions`` is not indexed like ``features`` or its labels are not ``labels``.
    """
    if not (labels.index.equals(features.index) and seasons.index.equals(features.index)):
        raise ValueError(
            f"{label_name} and seasons must be indexed exactly like features, in order"
        )
    if not predictions.index.isin(features.index).all():
        raise ValueError(f"{row_name} must be indexed like features")
    if not np.array_equal(
        predictions["label"].to_numpy(), labels.loc[predictions.index].to_numpy()
    ):
        raise ValueError(f"the {row_name}' labels are not the {label_name} of the same {row_name}")


def run_stamp(
    connection: duckdb.DuckDBPyConnection,
    run_id: str,
    *,
    name: str,
    features: pd.DataFrame,
    labels: pd.Series[int],
    data_tables: Sequence[str],
    config: Mapping[str, object],
    root: Path,
) -> dict[str, Any]:
    """The fields every recorded run has: when, which code, which inputs, which settings."""
    state = code_state(root)
    return {
        "run_id": run_id,
        "run_at": datetime.now(),
        "name": name,
        "code_version": state.version,
        "dirty": state.dirty,
        "input_hash": input_hash(features, labels),
        "data_versions": to_json(data_versions(connection, data_tables)),
        "seed": SEED,
        "config": to_json(config),
        "environment": to_json(run_environment()),
    }


def write_run(
    connection: duckdb.DuckDBPyConnection,
    ddl: Sequence[str],
    tables: Sequence[tuple[str, pd.DataFrame]],
) -> None:
    """Append each frame to its table in one transaction (all rows are written, or none)."""
    create_meta_tables(connection, ddl)
    connection.execute("BEGIN TRANSACTION")
    try:
        for table, rows in tables:
            insert_frame(connection, table, rows)
        connection.execute("COMMIT")
    except duckdb.Error:
        connection.execute("ROLLBACK")
        raise


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def print_table(rows: pd.DataFrame, columns: Sequence[str], empty_message: str) -> None:
    """Print ``columns`` of ``rows`` rounded to four places, or ``empty_message``."""
    if rows.empty:
        print(empty_message)
    else:
        print(rows[list(columns)].round(4).to_string(index=False))


def store_cli(
    argv: list[str] | None,
    *,
    kind: str,
    load_artifacts: Callable[[duckdb.DuckDBPyConnection], pd.DataFrame],
    load_runs: Callable[[duckdb.DuckDBPyConnection], pd.DataFrame],
    artifact_columns: Sequence[str],
    run_columns: Sequence[str],
) -> int:
    """The stores' shared command line: ``--list`` the saved models, ``--history`` the runs.

    Args:
        argv: The command-line arguments (None reads ``sys.argv``).
        kind: The model family as the messages name it, e.g. ``"totals"``.
        load_artifacts: Reads the saved models.
        load_runs: Reads the recorded runs.
        artifact_columns: The columns ``--list`` prints.
        run_columns: The columns ``--history`` prints.
    """
    parser = argparse.ArgumentParser(description=f"Saved {kind} models and recorded {kind} runs")
    parser.add_argument("--list", action="store_true", help=f"print the saved {kind} models")
    parser.add_argument("--history", action="store_true", help=f"print the recorded {kind} runs")
    args = parser.parse_args(argv)
    if not args.list and not args.history:
        parser.error("nothing to do: pass --list or --history")
    with connect(read_only=True) as connection:
        artifacts = load_artifacts(connection) if args.list else pd.DataFrame()
        runs = load_runs(connection) if args.history else pd.DataFrame()
    if args.list:
        print_table(artifacts, artifact_columns, f"no {kind} models saved")
    if args.history:
        print_table(runs, run_columns, f"no {kind} runs recorded")
    return 0
