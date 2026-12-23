"""Scoring of multiclass pitch probabilities: log loss, Brier, accuracy, top-k, calibration.

In plain words: scores how good the next-pitch guesses were.

Log loss and the multiclass Brier score are the primary metrics (lower is better); accuracy and
top-k accuracy are read beside them. All functions take integer class codes ``y`` (0..K-1, see
:data:`src.sequencing.pitch_types.PITCH_CLASSES`) and a probability matrix ``proba`` of shape
``rows x K``. Intervals resample whole calendar days (pitches of one day share umpires and
lineups), as :func:`src.pitch_metrics.tunnel_gate.date_block_interval` does.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.analysis.analytics_schemas import Column
from src.pitch_metrics.tunnel_gate import date_block_interval
from src.sequencing.pitch_types import PITCH_CLASSES

N_CLASSES: Final[int] = len(PITCH_CLASSES)
PROBABILITY_FLOOR: Final[float] = 1e-9
Codes = NDArray[np.int64]
Matrix = NDArray[np.float64]


class ProbabilityMetrics(BaseModel):
    """One set of scores."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    log_loss: float
    brier: float
    accuracy: float
    top2: float
    top3: float


def row_log_loss(y: Codes, proba: Matrix) -> NDArray[np.float64]:
    """Per-row ``-log p(true class)``."""
    picked = proba[np.arange(len(y)), y]
    loss: NDArray[np.float64] = -np.log(np.clip(picked, PROBABILITY_FLOOR, 1.0))
    return loss


def row_brier(y: Codes, proba: Matrix) -> NDArray[np.float64]:
    """Per-row multiclass Brier score: ``sum_k (p_k - 1[k = y])^2`` (0 perfect, 2 worst)."""
    truth = np.zeros_like(proba)
    truth[np.arange(len(y)), y] = 1.0
    score: NDArray[np.float64] = ((proba - truth) ** 2).sum(axis=1)
    return score


def top_k_accuracy(y: Codes, proba: Matrix, k: int) -> float:
    """Share of rows whose true class is among the ``k`` most probable."""
    if len(y) == 0:
        return float("nan")
    order = np.argsort(-proba, axis=1)[:, :k]
    return float((order == y[:, None]).any(axis=1).mean())


def score_probabilities(y: Codes, proba: Matrix) -> ProbabilityMetrics:
    """All scores of ``proba`` against ``y``."""
    return ProbabilityMetrics(
        rows=len(y),
        log_loss=float(row_log_loss(y, proba).mean()) if len(y) else float("nan"),
        brier=float(row_brier(y, proba).mean()) if len(y) else float("nan"),
        accuracy=top_k_accuracy(y, proba, 1),
        top2=top_k_accuracy(y, proba, 2),
        top3=top_k_accuracy(y, proba, 3),
    )


def scores_by_group(y: Codes, proba: Matrix, groups: Column) -> pd.DataFrame:
    """Scores for each value of ``groups`` (e.g. pitcher, count, true class, season)."""
    losses = pd.DataFrame(
        {
            "group": groups.to_numpy(),
            "log_loss": row_log_loss(y, proba),
            "brier": row_brier(y, proba),
            "hit": (proba.argmax(axis=1) == y).astype(float),
        }
    )
    table = losses.groupby("group", sort=True).agg(
        rows=("hit", "size"), log_loss=("log_loss", "mean"), brier=("brier", "mean"),
        accuracy=("hit", "mean"),
    )  # fmt: skip
    return table.reset_index()


def calibration_table(y: Codes, proba: Matrix, bins: int = 10) -> pd.DataFrame:
    """Reliability table: per class and probability bin, mean predicted vs observed frequency.

    Bins are equal-width on [0, 1]. Columns: ``pitch_class``, ``bin``, ``rows``,
    ``mean_predicted``, ``observed``.
    """
    edges = np.linspace(0.0, 1.0, bins + 1)
    frames = []
    for index, name in enumerate(PITCH_CLASSES):
        predicted = proba[:, index]
        hit = (y == index).astype(float)
        bin_id = np.clip(np.digitize(predicted, edges[1:-1]), 0, bins - 1)
        frame = pd.DataFrame({"bin": bin_id, "predicted": predicted, "hit": hit})
        grouped = frame.groupby("bin").agg(
            rows=("hit", "size"), mean_predicted=("predicted", "mean"), observed=("hit", "mean")
        )
        grouped.insert(0, "pitch_class", name)
        frames.append(grouped.reset_index())
    return pd.concat(frames, ignore_index=True)


def expected_calibration_error(y: Codes, proba: Matrix, bins: int = 10) -> float:
    """Row-weighted mean ``|predicted - observed|`` over all class-bins (0 is calibrated)."""
    table = calibration_table(y, proba, bins)
    weights = table["rows"].to_numpy(dtype=np.float64)
    gaps = (table["mean_predicted"] - table["observed"]).abs().to_numpy(dtype=np.float64)
    return float((weights * gaps).sum() / weights.sum())


def confusion_matrix(y: Codes, proba: Matrix) -> pd.DataFrame:
    """Counts of true class (rows) by most-probable class (columns)."""
    predicted = proba.argmax(axis=1)
    table = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(table, (y, predicted), 1)
    return pd.DataFrame(table, index=list(PITCH_CLASSES), columns=list(PITCH_CLASSES))


class LossComparison(BaseModel):
    """A candidate against a baseline on the same pitches (negative: the candidate is better)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    metric: str
    mean_difference: float
    ci_low: float
    ci_high: float

    @property
    def significant(self) -> bool:
        """The 95% interval excludes zero."""
        return self.ci_low > 0 or self.ci_high < 0


def compare_losses(
    y: Codes,
    baseline: Matrix,
    candidate: Matrix,
    game_start: Column,
    metrics: Sequence[str] = ("log_loss", "brier"),
) -> list[LossComparison]:
    """Per-metric mean difference ``candidate - baseline`` with a calendar-day bootstrap."""
    days = pd.to_datetime(game_start).dt.normalize().to_numpy()
    losses = {"log_loss": row_log_loss, "brier": row_brier}
    out = []
    for metric in metrics:
        difference = losses[metric](y, candidate) - losses[metric](y, baseline)
        low, high = date_block_interval(difference, days)
        out.append(
            LossComparison(
                metric=metric, mean_difference=float(difference.mean()), ci_low=low, ci_high=high
            )
        )
    return out
