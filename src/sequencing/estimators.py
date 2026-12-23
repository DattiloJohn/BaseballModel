"""Shrinkage-chain estimators of the next-pitch distribution: league, pitcher, count, Markov.

In plain words: estimates which pitch comes next from the pitcher's habits and the count.

One estimator covers every count-based baseline. A **chain** is a list of *levels*, from the
general to the specific, each a list of integer key columns. The league mix is the root
(``(n + 1) / (N + K)``, add-one smoothing over the ``K`` classes); each level then shrinks its
group's counts toward the level above it:

    p_level = (n_group + s * p_parent) / (N_group + s)

with ``s`` pseudo-pitches. A group never seen in training has ``N = 0`` and so returns its
parent unchanged: this is the back-off (third-order Markov falls to second, to first, to the
league), and it keeps every probability positive and every row summing to 1. Because the
parent's estimate is itself shrunk, no level needs a minimum sample size.

Fit on training rows only (a test season never informs a count). The estimator is a plain class,
not a Pydantic model: it holds fitted frames. Its settings are :class:`ChainSettings`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.sequencing.pitch_types import PITCH_CLASSES

N_CLASSES: Final[int] = len(PITCH_CLASSES)
TARGET: Final[str] = "cur_code"
CHUNK_ROWS: Final[int] = 500_000
"""Rows scored at a time, so a level's ``rows x classes`` count matrix stays small."""

Probabilities = NDArray[np.float64]


class ChainSettings(BaseModel):
    """Pseudo-pitches each level lends to its group (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    strength: float = 20.0
    """A group with 20 pitches weighs its own mix and its parent's equally."""


class ShrinkageChain:
    """Fit counts by level on training rows, then score any rows: see the module docstring."""

    def __init__(
        self, levels: Sequence[Sequence[str]], settings: ChainSettings | None = None
    ) -> None:
        """Declare the chain's levels (lists of key columns, general to specific)."""
        self.levels: list[list[str]] = [list(level) for level in levels]
        self.strength = (settings or ChainSettings()).strength
        self.root: Probabilities = np.full(N_CLASSES, 1.0 / N_CLASSES)
        self.counts: list[pd.DataFrame] = []

    def fit(self, train: pd.DataFrame) -> Self:
        """Count training pitches (rows with a known class) at the root and at every level."""
        known = train[train[TARGET] >= 0]
        totals = np.bincount(known[TARGET].to_numpy(dtype=np.int64), minlength=N_CLASSES)
        self.root = (totals + 1.0) / (totals.sum() + N_CLASSES)
        self.counts = [self._level_counts(known, keys) for keys in self.levels]
        return self

    @staticmethod
    def _level_counts(known: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        table = known.groupby([*keys, TARGET], sort=False).size().unstack(fill_value=0)
        return table.reindex(columns=range(N_CLASSES), fill_value=0)

    def predict_proba(self, rows: pd.DataFrame) -> Probabilities:
        """The distribution over classes for each row (shape ``rows x classes``, rows sum to 1)."""
        if len(rows) <= CHUNK_ROWS:
            return self._predict(rows)
        parts = [
            self._predict(rows.iloc[start : start + CHUNK_ROWS])
            for start in range(0, len(rows), CHUNK_ROWS)
        ]
        return np.vstack(parts)

    def _predict(self, rows: pd.DataFrame) -> Probabilities:
        probabilities = np.tile(self.root, (len(rows), 1))
        for keys, counts in zip(self.levels, self.counts, strict=True):
            index = (
                pd.Index(rows[keys[0]]) if len(keys) == 1 else pd.MultiIndex.from_frame(rows[keys])
            )
            group = counts.reindex(index).to_numpy(dtype=np.float64, na_value=0.0)
            group = np.nan_to_num(group, nan=0.0)
            size = group.sum(axis=1, keepdims=True)
            probabilities = (group + self.strength * probabilities) / (size + self.strength)
        return probabilities


BASELINE_LEVELS: Final[dict[str, list[list[str]]]] = {
    "league": [],
    "pitcher": [["pitcher"]],
    "count": [["count_code"]],
    "pitcher_count": [["pitcher"], ["pitcher", "count_code"]],
    "markov1": [["prev1_code"]],
    "markov2": [["prev1_code"], ["prev1_code", "prev2_code"]],
    "markov3": [
        ["prev1_code"],
        ["prev1_code", "prev2_code"],
        ["prev1_code", "prev2_code", "prev3_code"],
    ],
    "pitcher_markov1": [["pitcher"], ["pitcher", "prev1_code"]],
    "pitcher_markov2": [
        ["pitcher"],
        ["pitcher", "prev1_code"],
        ["pitcher", "prev1_code", "prev2_code"],
    ],
    "pitcher_count_markov": [
        ["pitcher"],
        ["pitcher", "count_code"],
        ["pitcher", "count_code", "prev1_code"],
    ],
}
"""The count-based baselines, name to chain levels. The pitcher chains are fitted once on the
training seasons, so they are static; the rolling pitcher baselines (trailing games, updated
every game) live in :mod:`src.sequencing.priors`."""


def baseline(name: str, settings: ChainSettings | None = None) -> ShrinkageChain:
    """An unfitted chain for the named baseline in :data:`BASELINE_LEVELS`."""
    return ShrinkageChain(BASELINE_LEVELS[name], settings)
