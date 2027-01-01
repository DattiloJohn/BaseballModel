"""Saved model runs: the walk-forward results of a model, recorded in the warehouse.

In plain words: keeps a diary of finished tests: the scores, every prediction and the code that made
them.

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
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from src.core.config import PROJECT_ROOT
from src.modeling import store_common
from src.modeling.run_models import DECISION_THRESHOLD, season_table
from src.warehouse.warehouse import connect

ADOPTED_V2_RUN_ID: Final[str] = "bcaec8f1b52c45d0abefdd1c5de2660f"
"""The recorded walk-forward run of the adopted V2 model (README §2; recorded 2026-12-31 from
commit ``01db81c`` on the warehouse rebuilt with the 2016 pitch-fit fix, 150 inputs, pooled Brier
0.24142 on 15,295 games; before it ``e1185219``). Dashboards pin it by id, so a later run saved
under the same name cannot change which run they describe."""
RUNS_TABLE: Final[str] = "meta.model_runs"
RUN_SEASONS_TABLE: Final[str] = "meta.model_run_seasons"
RUN_PREDICTIONS_TABLE: Final[str] = "meta.model_run_predictions"
DATA_TABLES: Final[tuple[str, ...]] = (
    "platinum.game_features",
    "platinum.lineup_features",
    "platinum.game_odds",
)
"""The warehouse tables a walk-forward run reads; their builds are recorded with the run."""
_TABLE_DDL: Final[tuple[str, ...]] = (
    f"""CREATE TABLE IF NOT EXISTS {RUNS_TABLE} (
        run_id VARCHAR PRIMARY KEY, run_at TIMESTAMP, name VARCHAR, code_version VARCHAR,
        dirty BOOLEAN, input_hash VARCHAR, data_versions VARCHAR, seed INTEGER,
        config VARCHAR, environment VARCHAR, games INTEGER, brier DOUBLE, log_loss DOUBLE,
        roc_auc DOUBLE, accuracy DOUBLE
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUN_SEASONS_TABLE} (
        run_id VARCHAR REFERENCES {RUNS_TABLE} (run_id),
        season INTEGER, n_train INTEGER, n_test INTEGER, accuracy DOUBLE,
        log_loss DOUBLE, brier DOUBLE, roc_auc DOUBLE, PRIMARY KEY (run_id, season)
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUN_PREDICTIONS_TABLE} (
        run_id VARCHAR REFERENCES {RUNS_TABLE} (run_id),
        game_pk BIGINT, season INTEGER, label INTEGER, probability DOUBLE,
        PRIMARY KEY (run_id, game_pk)
    )""",
)


class ModelRun(store_common.RunRow):
    """One recorded walk-forward run, as stored in :data:`RUNS_TABLE`."""

    games: int
    brier: float
    log_loss: float
    roc_auc: float
    accuracy: float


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
    predictions = prediction_rows(run_id, games, game_pks)
    outcomes = games["label"].to_numpy()
    probabilities = games["probability"].to_numpy(dtype="float64")
    calls = (probabilities >= DECISION_THRESHOLD).astype(int)
    run = ModelRun(
        **store_common.run_stamp(
            connection,
            run_id,
            name=name,
            features=features,
            labels=labels,
            data_tables=data_tables,
            config=config,
            root=root,
        ),
        games=len(games),
        brier=float(brier_score_loss(outcomes, probabilities)),
        log_loss=float(log_loss(outcomes, probabilities)),
        roc_auc=float(roc_auc_score(outcomes, probabilities)),
        accuracy=float(accuracy_score(outcomes, calls)),
    )
    seasons_rows = season_table(games, seasons).reset_index().assign(run_id=run_id)
    store_common.write_run(
        connection,
        _TABLE_DDL,
        [
            (RUNS_TABLE, pd.DataFrame([run.model_dump()])),
            (RUN_SEASONS_TABLE, seasons_rows),
            (RUN_PREDICTIONS_TABLE, predictions),
        ],
    )
    return run


def load_runs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every recorded run, newest first (empty if none is recorded yet)."""
    return store_common.newest_first(connection, RUNS_TABLE, "run_at")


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
