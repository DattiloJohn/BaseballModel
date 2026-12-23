"""Recorded next-pitch runs and the saved model.

In plain words: saves the next-pitch model and its test results.

Three tables, separate from the home-win, totals, spread and strikeout run tables (their scores
are binary; these are multiclass):

* ``meta.next_pitch_runs``: one row per recorded run: the code version (and whether the tree was
  dirty), the settings, the feature blocks and the seasons scored;
* ``meta.next_pitch_seasons``: each model's scores on each test season (log loss, Brier, accuracy,
  top-2, top-3, calibration error);
* ``meta.next_pitch_predictions``: the walk-forward class probabilities of one model for every
  scored pitch (``p_ff`` … ``p_other``) with its true class ``y``.

The fitted winner is saved with :func:`src.modeling.model_store.save_model` (file, checksum,
library versions, index row in ``meta.model_artifacts``), as every model run is (README §7).

CLI
---
    python -m src.sequencing.next_pitch_store --list
    python -m src.sequencing.next_pitch_store --seasons 2017 2018 2019 2021 --name selection --save-model
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd

from src.core.config import get_logger, get_settings
from src.modeling.model_runs import code_state
from src.modeling.model_store import FittedModel, ModelArtifact, ensure_artifact_table, save_model
from src.sequencing.next_pitch import (
    ALL_SEASONS,
    FoldScores,
    NextPitchSettings,
    WalkForward,
    fit_lightgbm,
    scores_table,
    summary_by_model,
)
from src.sequencing.next_pitch_data import DEFAULT_BLOCKS, LOWER, feature_columns
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

RUNS_TABLE: Final[str] = "meta.next_pitch_runs"
SEASONS_TABLE: Final[str] = "meta.next_pitch_seasons"
PREDICTIONS_TABLE: Final[str] = "meta.next_pitch_predictions"
PREDICTION_MODEL: Final[str] = "lightgbm"
"""The model whose per-pitch probabilities are stored."""


def ensure_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the three tables if absent."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS meta")
    connection.execute(
        f"""CREATE TABLE IF NOT EXISTS {RUNS_TABLE} (
            run_id VARCHAR PRIMARY KEY, run_at TIMESTAMP, name VARCHAR, code_version VARCHAR,
            dirty BOOLEAN, blocks VARCHAR, seasons VARCHAR, settings VARCHAR)"""
    )
    connection.execute(
        f"""CREATE TABLE IF NOT EXISTS {SEASONS_TABLE} (
            run_id VARCHAR, model VARCHAR, season INTEGER, "rows" INTEGER, log_loss DOUBLE,
            brier DOUBLE, accuracy DOUBLE, top2 DOUBLE, top3 DOUBLE, calibration_error DOUBLE)"""
    )
    columns = ", ".join(f"p_{name} DOUBLE" for name in LOWER)
    connection.execute(
        f"""CREATE TABLE IF NOT EXISTS {PREDICTIONS_TABLE} (
            run_id VARCHAR, model VARCHAR, season INTEGER, game_pk INTEGER, at_bat_number INTEGER,
            pitch_number INTEGER, pitcher INTEGER, y TINYINT, {columns})"""
    )


def record_run(
    connection: duckdb.DuckDBPyConnection,
    name: str,
    scores: Sequence[FoldScores],
    kept: dict[int, tuple[pd.DataFrame, dict[str, Any]]],
    settings: NextPitchSettings,
    blocks: Sequence[str],
) -> str:
    """Write one run, its season scores and the stored model's per-pitch probabilities."""
    ensure_tables(connection)
    run_id = uuid.uuid4().hex
    state = code_state()
    connection.execute(
        f"INSERT INTO {RUNS_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [run_id, datetime.now(), name, state.version, state.dirty, ",".join(blocks),
         ",".join(str(season) for season in sorted(kept)), json.dumps(settings.model_dump())],
    )  # fmt: skip
    table = scores_table(scores).assign(run_id=run_id)
    connection.register("_scores", table)
    connection.execute(
        f"""INSERT INTO {SEASONS_TABLE} SELECT run_id, model, season, "rows", log_loss, brier,
            accuracy, top2, top3, calibration_error FROM _scores"""
    )
    connection.unregister("_scores")
    for season, (test, probabilities) in kept.items():
        if PREDICTION_MODEL not in probabilities:
            continue
        frame = test[["game_pk", "at_bat_number", "pitch_number", "pitcher", "y"]].copy()
        for position, label in enumerate(LOWER):
            frame[f"p_{label}"] = np.asarray(probabilities[PREDICTION_MODEL])[:, position]
        frame.insert(0, "season", season)
        frame.insert(0, "model", PREDICTION_MODEL)
        frame.insert(0, "run_id", run_id)
        connection.register("_predictions", frame)
        connection.execute(f"INSERT INTO {PREDICTIONS_TABLE} SELECT * FROM _predictions")
        connection.unregister("_predictions")
    logger.info("recorded next-pitch run %s (%s)", run_id, name)
    return run_id


def save_final_model(
    connection: duckdb.DuckDBPyConnection,
    runner: WalkForward,
    through_season: int,
    name: str = "next-pitch LightGBM",
) -> ModelArtifact:
    """Fit LightGBM on every season up to ``through_season`` and save it.

    The fit uses the runner's training samples (a fixed random sample per season) and its
    blocks and settings, so the saved model is the one the walk-forward scored, trained on more
    seasons. It has no holdout: the walk-forward folds are its evidence.
    """
    seasons = [season for season in ALL_SEASONS if season <= through_season]
    train = pd.concat([runner.sample(season) for season in seasons], ignore_index=True)
    booster = fit_lightgbm(train, runner.columns, runner.settings)
    top_share = float(train["y"].value_counts(normalize=True).iloc[0])
    fitted = FittedModel(booster, tuple(runner.columns), pd.Series(dtype="float64"))
    return save_model(
        connection, fitted, name=name, training_seasons=f"{min(seasons)}-{max(seasons)}",
        training_rows=len(train), base_rate=top_share,
    )  # fmt: skip


def list_runs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Recorded runs, newest first, with their weighted mean log loss per model."""
    ensure_tables(connection)
    return connection.execute(
        f"""SELECT r.run_at, r.name, r.code_version, r.dirty, s.model,
                   sum(s.log_loss * s."rows") / sum(s."rows") AS log_loss,
                   sum(s.brier * s."rows") / sum(s."rows") AS brier
            FROM {RUNS_TABLE} r JOIN {SEASONS_TABLE} s USING (run_id)
            GROUP BY ALL ORDER BY r.run_at DESC, log_loss"""
    ).df()


def main(argv: list[str] | None = None) -> int:
    """List recorded runs, or run the walk-forward and record it."""
    parser = argparse.ArgumentParser(description="Record next-pitch runs")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--seasons", type=int, nargs="+")
    parser.add_argument("--name", default="walk-forward")
    parser.add_argument("--blocks", nargs="+", default=list(DEFAULT_BLOCKS))
    parser.add_argument("--models", nargs="+", default=["lightgbm", "logistic"])
    parser.add_argument("--save-model", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.list:
        with connect(read_only=True) as connection:
            print(list_runs(connection).to_string())
        return 0
    if not arguments.seasons:
        parser.error("--seasons is required to record a run")
    settings = NextPitchSettings(n_jobs=get_settings().runtime.n_jobs)
    feature_columns(arguments.blocks)  # refuses a block that is not known before the pitch
    with connect() as connection:
        runner = WalkForward(connection, settings, arguments.blocks, arguments.models)
        scores, kept = runner.run(arguments.seasons)
        print(summary_by_model(scores_table(scores)).round(4).to_string())
        record_run(connection, arguments.name, scores, kept, settings, arguments.blocks)
        if arguments.save_model:
            artifact = save_final_model(connection, runner, max(arguments.seasons) - 1)
            logger.info("saved model %s", artifact.artifact_id)
    return 0


_ = ensure_artifact_table  # the index table save_model writes
if __name__ == "__main__":
    sys.exit(main())
