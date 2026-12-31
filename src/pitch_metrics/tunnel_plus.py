"""Tunnel+ stage 1: do the tunnel inputs help predict what a pitch produces?

In plain words: checks whether knowing a pitch's look-alikes predicts its result better.

A **baseline** outcome model (the graders' five classes) sees the pitch itself: the Stuff+ and
Location+ inputs, the previous pitch and the history counts of
:mod:`src.pitch_metrics.tunnel_plus_inputs`. A shallow **layer** starts from the baseline's raw
scores and may add only the tunnel inputs and pitch type. Both are fitted on five folds grouped
by pitcher; a layer learns from baseline scores of models that saw neither the row's own fold
nor the fold being scored.

The screen passes only when the layer's holdout log loss is below both the baseline's and that
of the same layer fitted on tunnel inputs shuffled within (season, pitch type, batter side),
each with a 95% pitcher-bootstrap interval below zero. Passing is necessary, not sufficient:
whether Tunnel+ is a useful pitcher grade is stage 2.

Seasons 2017-2021. Read-only on the warehouse; the report is written to ``data/research``.

CLI
---
    python -m src.pitch_metrics.tunnel_plus                  # the full screen
    python -m src.pitch_metrics.tunnel_plus --sample 0.05    # a quick wiring run
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any, Final

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.lightgbm_params import LightGBMParams
from src.pitch_metrics.pitch_plus import (
    LOCATION_FEATURES,
    OUTCOME_MODEL_PARAMS,
    STUFF_FEATURES,
    TRAINING_SAMPLE_ROWS,
    pitch_features_sql,
)
from src.pitch_metrics.tunnel_gate import date_block_interval
from src.pitch_metrics.tunnel_plus_inputs import (
    FIRST_SEASON,
    FOLDS,
    HISTORY_INPUTS,
    KEY_COLUMNS,
    LAST_SEASON,
    SEQUENCE_INPUTS,
    TUNNEL_INPUTS,
    build_tunnel_inputs,
    load_tunnel_pitches,
)
from src.warehouse.finished_later import counted_condition
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

SEEDS: Final[tuple[int, ...]] = (17, 29, 43)
MAXIMUM_BASELINE_ROUNDS: Final[int] = 2000
EARLY_STOPPING_ROUNDS: Final[int] = 50
CATEGORICAL_INPUTS: Final[tuple[str, ...]] = ("pitch_type", "prev_pitch_type")
BASELINE_INPUTS: Final[tuple[str, ...]] = (
    *STUFF_FEATURES,
    *LOCATION_FEATURES,
    *SEQUENCE_INPUTS,
    *HISTORY_INPUTS,
    *CATEGORICAL_INPUTS,
)
LAYER_PARAMS: Final[LightGBMParams] = OUTCOME_MODEL_PARAMS.model_copy(
    update={"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 2000}
)
ARMS: Final[dict[str, tuple[str, ...]]] = {
    "tunnel": (*TUNNEL_INPUTS, "pitch_type"),
    "placebo": (*TUNNEL_INPUTS, "pitch_type"),
    "within_pitcher": (*TUNNEL_INPUTS, "pitch_type"),
    "stuff": (*STUFF_FEATURES, "pitch_type"),
}
"""Layer arms: the real inputs, the deciding placebo and two diagnostics."""
SHUFFLE_GROUPS: Final[dict[str, list[str]]] = {
    "placebo": ["season", "pitch_type", "stand"],
    "within_pitcher": ["pitcher", "season", "pitch_type", "stand"],
}
REPORT_DIRECTORY: Final[Path] = Path("data/research/tunnel_plus_stage1")

Scores = NDArray[np.float64]


class Comparison(BaseModel):
    """One arm's holdout log loss minus another's; negative favours ``candidate``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    candidate: str
    base: str
    mean_difference: float
    pitcher_ci: tuple[float, float]
    """95% interval resampling pitchers (decides)."""
    date_ci: tuple[float, float]
    """95% interval resampling game dates (reported)."""
    seed_differences: list[float]


class ScreenReport(BaseModel):
    """Stage 1's verdict and what it rests on."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    seasons: tuple[int, int]
    sample: float
    seeds: list[int]
    baseline_rounds: int
    pitches: int
    scored_pitches: int
    pitchers: int
    log_loss: dict[str, float]
    """Holdout log loss on the scored pitches: ``baseline`` and each layer arm."""
    deciding: list[Comparison]
    diagnostics: list[Comparison]

    @property
    def passes(self) -> bool:
        """The layer beats the baseline and the placebo, both intervals below zero."""
        return all(comparison.pitcher_ci[1] < 0 for comparison in self.deciding)


def screen_features_sql(counted: str) -> str:
    """The graders' per-pitch features for the screened seasons."""
    return f"""
        SELECT * FROM ({pitch_features_sql(counted)})
        WHERE season BETWEEN {FIRST_SEASON} AND {LAST_SEASON}
        ORDER BY game_pk, at_bat_number, pitch_number
    """


def assemble_frame(features: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    """Join the grader features with the previous pitch and tunnel inputs on the pitch keys.

    Args:
        features: Rows shaped like :func:`screen_features_sql`.
        context: The previous-pitch columns and :func:`build_tunnel_inputs` output by key.

    Raises:
        pandas.errors.MergeError: If a pitch key repeats on either side.
    """
    frame = features.merge(context, on=list(KEY_COLUMNS), how="left", validate="one_to_one")
    for column in CATEGORICAL_INPUTS:
        frame[column] = frame[column].astype("category")
    floats = frame.select_dtypes("float64").columns
    frame[floats] = frame[floats].astype("float32")
    frame["outcome_class"] = frame["outcome_class"].astype("category")
    frame["fold"] = frame["pitcher"] % FOLDS
    return frame


def load_screen_frame(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every gradable 2017-2021 pitch with the baseline and tunnel inputs (read-only)."""
    pitches = load_tunnel_pitches(connection)
    logger.info("  %d pitches: building tunnel inputs", len(pitches))
    inputs = build_tunnel_inputs(pitches)
    previous = pitches[[*KEY_COLUMNS, "stand", "prev_pitch_type", *SEQUENCE_INPUTS]]
    context = previous.merge(inputs, on=list(KEY_COLUMNS), how="left", validate="one_to_one")
    features = connection.execute(
        screen_features_sql(counted_condition(connection, "p.game_pk"))
    ).df()
    return assemble_frame(features, context)


def shuffled_inputs(frame: pd.DataFrame, groups: list[str], seed: int) -> pd.DataFrame:
    """The tunnel inputs permuted row-wise, jointly, within each of ``groups``."""
    codes = frame.groupby(groups, observed=True, sort=False).ngroup().to_numpy()
    generator = np.random.default_rng(seed)
    by_group = np.argsort(codes, kind="stable")
    by_draw = np.lexsort((generator.random(len(frame)), codes))
    source = np.empty(len(frame), dtype="int64")
    source[by_group] = by_draw
    values = frame[list(TUNNEL_INPUTS)].to_numpy()[source]
    return pd.DataFrame(values, columns=list(TUNNEL_INPUTS), index=frame.index)


def _sample_positions(rows: int, seed: int) -> NDArray[np.int64]:
    """Positions of at most :data:`TRAINING_SAMPLE_ROWS` training rows, fixed by ``seed``."""
    if rows <= TRAINING_SAMPLE_ROWS:
        return np.arange(rows)
    chosen = np.random.default_rng(seed).choice(rows, TRAINING_SAMPLE_ROWS, replace=False)
    return np.sort(chosen)


def _categorical(inputs: Sequence[str]) -> list[str]:
    return [column for column in CATEGORICAL_INPUTS if column in inputs]


def baseline_rounds(frame: pd.DataFrame, params: LightGBMParams = OUTCOME_MODEL_PARAMS) -> int:
    """Boosting rounds with the lowest baseline log loss on fold 0, fitted on the others."""
    inputs = list(BASELINE_INPUTS)
    training = frame.loc[frame["fold"] != 0]
    training = training.iloc[_sample_positions(len(training), params.random_state)]
    holdout = frame.loc[frame["fold"] == 0]
    model = params.model_copy(update={"n_estimators": MAXIMUM_BASELINE_ROUNDS}).classifier(
        n_jobs=get_settings().runtime.n_jobs
    )
    model.fit(
        training[inputs],
        training["outcome_class"],
        eval_set=[(holdout[inputs], holdout["outcome_class"])],
        eval_metric="multi_logloss",
        categorical_feature=_categorical(inputs),
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return int(model.best_iteration_)


def _raw_scores(model: Any, rows: pd.DataFrame, inputs: list[str]) -> Scores:
    """Raw class scores; a fit with ``init_score`` leaves that offset out."""
    return np.asarray(model.predict(rows[inputs], raw_score=True), dtype="float64")


def nested_baseline_scores(
    frame: pd.DataFrame, rounds: int
) -> tuple[dict[int, Scores], dict[tuple[int, int], Scores]]:
    """Baseline raw scores that never saw the rows they score.

    Returns ``outer[k]``: fold ``k``'s scores from a model fitted without fold ``k``; and
    ``inner[j, k]``: fold ``j``'s scores from a model fitted without folds ``j`` and ``k``.
    """
    inputs = list(BASELINE_INPUTS)
    params = OUTCOME_MODEL_PARAMS.model_copy(update={"n_estimators": rounds})
    outer: dict[int, Scores] = {}
    inner: dict[tuple[int, int], Scores] = {}
    left_out = [(k,) for k in range(FOLDS)] + list(combinations(range(FOLDS), 2))
    for folds in left_out:
        training = frame.loc[~frame["fold"].isin(folds)]
        training = training.iloc[_sample_positions(len(training), params.random_state)]
        model = params.classifier(n_jobs=get_settings().runtime.n_jobs)
        model.fit(
            training[inputs],
            training["outcome_class"],
            categorical_feature=_categorical(inputs),
        )
        if len(folds) == 1:
            outer[folds[0]] = _raw_scores(model, frame.loc[frame["fold"] == folds[0]], inputs)
        else:
            first, second = folds
            for scored, other in ((first, second), (second, first)):
                rows = frame.loc[frame["fold"] == scored]
                inner[scored, other] = _raw_scores(model, rows, inputs)
        logger.info("  baseline without folds %s fitted and scored", folds)
    return outer, inner


def row_log_loss(scores: Scores, labels: NDArray[np.int64]) -> Scores:
    """Per-row multiclass log loss of raw scores (softmax applied here)."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_sum = np.log(np.exp(shifted).sum(axis=1))
    losses: Scores = log_sum - shifted[np.arange(len(labels)), labels]
    return losses


def layer_scores(
    training: pd.DataFrame,
    offsets: Scores,
    holdout: pd.DataFrame,
    holdout_offsets: Scores,
    inputs: list[str],
    params: LightGBMParams,
) -> Scores:
    """Holdout raw scores: the baseline's plus what a layer on ``inputs`` adds to them."""
    model = params.classifier(n_jobs=get_settings().runtime.n_jobs)
    positions = _sample_positions(len(training), params.random_state)
    model.fit(
        training.iloc[positions][inputs],
        training.iloc[positions]["outcome_class"],
        init_score=offsets[positions],
        categorical_feature=_categorical(inputs),
    )
    return holdout_offsets + _raw_scores(model, holdout, inputs)


def _complete(frame: pd.DataFrame) -> NDArray[np.bool_]:
    """Pitches with every tunnel input."""
    return np.asarray(frame[list(TUNNEL_INPUTS)].notna().all(axis=1), dtype=bool)


def screen_losses(
    frame: pd.DataFrame,
    outer: dict[int, Scores],
    inner: dict[tuple[int, int], Scores],
    seeds: Sequence[int] = SEEDS,
    params: LightGBMParams = LAYER_PARAMS,
) -> tuple[pd.DataFrame, dict[str, Scores]]:
    """The scored pitches and, per arm, a ``(seeds, rows)`` array of holdout log losses.

    Layers train and score on pitches with every tunnel input. ``baseline`` has one row per
    seed too (the same fit each time).
    """
    complete = _complete(frame)
    classes = list(frame["outcome_class"].cat.categories)
    scored = frame.loc[complete].copy()
    fold_of_row = frame["fold"].to_numpy()
    complete_in = {fold: complete[fold_of_row == fold] for fold in range(FOLDS)}
    losses: dict[str, Scores] = {
        name: np.zeros((len(seeds), len(scored))) for name in ("baseline", *ARMS)
    }
    scored_fold = scored["fold"].to_numpy()
    labels = pd.Categorical(scored["outcome_class"], categories=classes).codes.astype("int64")
    for index, seed in enumerate(seeds):
        layer = params.model_copy(update={"random_state": seed})
        for arm, inputs in ARMS.items():
            arm_frame = scored
            if arm in SHUFFLE_GROUPS:
                arm_frame = scored.copy()
                arm_frame[list(TUNNEL_INPUTS)] = shuffled_inputs(scored, SHUFFLE_GROUPS[arm], seed)
            for fold in range(FOLDS):
                held = scored_fold == fold
                others = [other for other in range(FOLDS) if other != fold]
                training = pd.concat([arm_frame.loc[scored_fold == other] for other in others])
                offsets = np.concatenate(
                    [inner[other, fold][complete_in[other]] for other in others]
                )
                holdout_offsets = outer[fold][complete_in[fold]]
                scores = layer_scores(
                    training,
                    offsets,
                    arm_frame.loc[held],
                    holdout_offsets,
                    list(inputs),
                    layer,
                )
                losses[arm][index, held] = row_log_loss(scores, labels[held])
                losses["baseline"][index, held] = row_log_loss(holdout_offsets, labels[held])
            logger.info("  seed %d %s: holdout log loss %.6f", seed, arm, losses[arm][index].mean())
    return scored, losses


def compare(
    candidate: str,
    base: str,
    losses: dict[str, Scores],
    scored: pd.DataFrame,
) -> Comparison:
    """The mean loss difference (seeds averaged per pitch) with both bootstrap intervals."""
    by_seed = losses[candidate] - losses[base]
    difference = by_seed.mean(axis=0)
    dates = scored["game_start"].dt.normalize().to_numpy()
    return Comparison(
        candidate=candidate,
        base=base,
        mean_difference=float(difference.mean()),
        pitcher_ci=date_block_interval(difference, scored["pitcher"].to_numpy()),
        date_ci=date_block_interval(difference, dates),
        seed_differences=[float(value) for value in by_seed.mean(axis=1)],
    )


def run_screen(frame: pd.DataFrame, sample: float = 1.0) -> ScreenReport:
    """Choose the baseline's size, fit every model and compare the arms."""
    rounds = baseline_rounds(frame)
    logger.info("  baseline rounds: %d", rounds)
    outer, inner = nested_baseline_scores(frame, rounds)
    scored, losses = screen_losses(frame, outer, inner)
    return ScreenReport(
        seasons=(FIRST_SEASON, LAST_SEASON),
        sample=sample,
        seeds=list(SEEDS),
        baseline_rounds=rounds,
        pitches=len(frame),
        scored_pitches=len(scored),
        pitchers=int(scored["pitcher"].nunique()),
        log_loss={name: float(loss.mean()) for name, loss in losses.items()},
        deciding=[compare("tunnel", base, losses, scored) for base in ("baseline", "placebo")],
        diagnostics=[
            compare("tunnel", "within_pitcher", losses, scored),
            compare("stuff", "baseline", losses, scored),
        ],
    )


def format_report(report: ScreenReport) -> str:
    """The report as a plain-text table."""
    lines = [
        f"seasons {report.seasons[0]}-{report.seasons[1]}, sample {report.sample:g}, "
        f"{report.scored_pitches:,} of {report.pitches:,} pitches scored, "
        f"{report.pitchers} pitchers, {report.baseline_rounds} baseline rounds",
        *(f"  log loss {name:15} {loss:.6f}" for name, loss in report.log_loss.items()),
    ]
    for label, comparisons in (("decides", report.deciding), ("diagnostic", report.diagnostics)):
        for item in comparisons:
            lines.append(
                f"{label:10} {item.candidate} - {item.base:14} {item.mean_difference:+.6f}  "
                f"pitcher CI ({item.pitcher_ci[0]:+.6f}, {item.pitcher_ci[1]:+.6f})  "
                f"date CI ({item.date_ci[0]:+.6f}, {item.date_ci[1]:+.6f})"
            )
    lines.append(f"stage 1: {'PASS' if report.passes else 'FAIL'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run stage 1 of the Tunnel+ plan and save its report."""
    parser = argparse.ArgumentParser(description="Tunnel+ stage 1 screen (read-only)")
    parser.add_argument(
        "--sample", type=float, default=1.0, help="share of pitches, to check wiring"
    )
    arguments = parser.parse_args(argv)
    if not 0 < arguments.sample <= 1:
        parser.error("--sample must be in (0, 1]")
    with connect(read_only=True) as connection:
        frame = load_screen_frame(connection)
    if arguments.sample < 1:
        frame = frame.sample(frac=arguments.sample, random_state=SEEDS[0]).sort_index()
        frame = frame.reset_index(drop=True)
    report = run_screen(frame, arguments.sample)
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    name = "report.json" if arguments.sample == 1 else "report_sample.json"
    (REPORT_DIRECTORY / name).write_text(report.model_dump_json(indent=2))
    print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
