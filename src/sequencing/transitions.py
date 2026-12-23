"""Pitch-to-pitch transitions: probabilities, Markov matrices and discovered sequences.

In plain words: counts how often one kind of pitch follows another.

A *context* is the last ``order`` pitch classes of a plate appearance (oldest first, ``"FF>SL"``
means a four-seam then a slider); the *next* pitch is the class thrown after it. Counts are
smoothed by back-off (:mod:`src.sequencing.estimators`): a third-order context with few pitches
leans on its second-order parent, then the first-order, then the group's mix. Raw probabilities
are returned beside the smoothed ones so thin contexts are visible.

Only pitches with ``order`` earlier pitches in the sequence enter an order-``k`` table.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.analysis.analytics_schemas import Column
from src.sequencing.estimators import ChainSettings, ShrinkageChain
from src.sequencing.features import create_pitch_transition_features
from src.sequencing.pitch_types import PITCH_CLASSES
from src.sequencing.stats import MIN_PITCHES

N_CLASSES: Final[int] = len(PITCH_CLASSES)
CLASS_NAMES: Final[NDArray[np.str_]] = np.array(PITCH_CLASSES)
MAX_ORDER: Final[int] = 4
MAX_NGRAM: Final[int] = 5


def _with_features(pitches: pd.DataFrame) -> pd.DataFrame:
    """``pitches`` with the transition features (added once; existing ones are kept)."""
    if "cur_code" in pitches.columns and "prev1_code" in pitches.columns:
        return pitches
    return create_pitch_transition_features(pitches)


def _context_codes(order: int) -> list[str]:
    """Code columns of the context, oldest pitch first."""
    return [f"prev{lag}_code" for lag in range(order, 0, -1)]


def _context_label(frame: pd.DataFrame, order: int) -> Column:
    """``"FF>SL"`` labels of each row's context."""
    label = pd.Series(CLASS_NAMES[frame[f"prev{order}_code"].to_numpy()], index=frame.index)
    for lag in range(order - 1, 0, -1):
        label = label + ">" + CLASS_NAMES[frame[f"prev{lag}_code"].to_numpy()]
    result: Column = label
    return result


def _chain_levels(by: Sequence[str], order: int) -> list[list[str]]:
    """Chain levels: the group's mix (if grouped), then each longer context."""
    levels: list[list[str]] = [list(by)] if by else []
    for depth in range(1, order + 1):
        levels.append([*by, *[f"prev{lag}_code" for lag in range(1, depth + 1)]])
    return levels


def _transition_frame(
    pitches: pd.DataFrame, order: int, by: Sequence[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Rows with a known next pitch and ``order`` known earlier pitches, and the group columns."""
    if not 1 <= order <= MAX_ORDER:
        raise ValueError(f"order must be 1..{MAX_ORDER}, got {order}")
    frame = _with_features(pitches)
    keep = frame["cur_code"] >= 0
    for lag in range(1, order + 1):
        keep &= frame[f"prev{lag}_code"] >= 0
    return frame[keep], list(by)


def _dense_tables(
    frame: pd.DataFrame, order: int, by: list[str], settings: ChainSettings
) -> tuple[pd.DataFrame, NDArray[np.float64], NDArray[np.float64]]:
    """Per context: its identifying columns, smoothed probabilities and raw counts (dense)."""
    keys = [*by, *_context_codes(order)]
    chain = ShrinkageChain(_chain_levels(by, order), settings).fit(frame)
    contexts = frame[keys].drop_duplicates().reset_index(drop=True)
    smoothed = chain.predict_proba(contexts)
    counts = (
        frame.groupby([*keys, "cur_code"], sort=False).size().unstack(fill_value=0)
        .reindex(columns=range(N_CLASSES), fill_value=0)
    )  # fmt: skip
    index = (
        pd.Index(contexts[keys[0]]) if len(keys) == 1 else pd.MultiIndex.from_frame(contexts[keys])
    )  # a one-level MultiIndex would match nothing in a plain Index
    aligned = counts.reindex(index).to_numpy(dtype=np.float64)
    return contexts, smoothed, np.nan_to_num(aligned)


def calculate_transition_probabilities(
    pitches: pd.DataFrame,
    order: int = 1,
    by: Sequence[str] = (),
    settings: ChainSettings | None = None,
) -> pd.DataFrame:
    """Long table of next-pitch probabilities after each context, optionally within groups.

    Args:
        pitches: A ``gold.pitch_sequence`` frame (any filter).
        order: How many earlier pitches form the context (1-4).
        by: Columns to split by (``pitcher``, ``count_label``, ``stand``, ``prev1_result``,
            ``seq_pitches``, ``inning``, ``bases``…): every group has its own table, backing off
            to its own mix and then the league's.
        settings: Smoothing strength.

    Returns:
        One row per observed ``(group, context, next_class)`` with ``n`` (pitches),
        ``n_context``, ``probability`` (raw) and ``smoothed_probability``.
    """
    frame, groups = _transition_frame(pitches, order, by)
    contexts, smoothed, counts = _dense_tables(frame, order, groups, settings or ChainSettings())
    totals = counts.sum(axis=1)
    out = contexts[groups].copy()
    out["context"] = _context_label(contexts, order)
    long = []
    for index, name in enumerate(PITCH_CLASSES):
        part = out.copy()
        part["next_class"] = name
        part["n"] = counts[:, index].astype(np.int64)
        part["n_context"] = totals.astype(np.int64)
        part["probability"] = np.divide(
            counts[:, index], totals, out=np.zeros_like(totals), where=totals > 0
        )
        part["smoothed_probability"] = smoothed[:, index]
        long.append(part[part["n"] > 0])
    return pd.concat(long, ignore_index=True)


def calculate_markov_transition_matrix(
    pitches: pd.DataFrame,
    order: int = 1,
    by: Sequence[str] = (),
    settings: ChainSettings | None = None,
) -> pd.DataFrame:
    """The Markov matrix of smoothed next-pitch probabilities.

    One row per context and one column per class (rows sum to 1). Rows are indexed by the
    group columns and ``context``.

    First order is the usual 9x9 matrix; second and third order have ``9**k`` possible rows, of
    which only observed contexts appear.
    """
    frame, groups = _transition_frame(pitches, order, by)
    contexts, smoothed, _ = _dense_tables(frame, order, groups, settings or ChainSettings())
    labels = _context_label(contexts, order)
    index = pd.MultiIndex.from_arrays(
        [*[contexts[column] for column in groups], labels], names=[*groups, "context"]
    )
    matrix = pd.DataFrame(smoothed, index=index, columns=list(PITCH_CLASSES))
    return matrix.sort_index()


def _ngram_label(frame: pd.DataFrame, length: int) -> Column:
    """``"FF>SL>CH"``: the last ``length - 1`` earlier pitches then the pitch itself."""
    label = frame[f"prev{length - 1}_class"]
    for lag in range(length - 2, 0, -1):
        label = label + ">" + frame[f"prev{lag}_class"]
    return label + ">" + frame["cur_class"]


def analyze_pitch_sequence_frequency(
    pitches: pd.DataFrame, length: int = 3, min_count: int = MIN_PITCHES, by: Sequence[str] = ()
) -> pd.DataFrame:
    """Discover the sequences of ``length`` consecutive pitches and how often they occur.

    Nothing is predefined: every observed ``length``-gram with at least ``min_count`` pitches is
    returned. ``lift`` is the observed share over the share if each position were drawn
    independently from the class mix (above 1: the sequence is chosen more than chance alone
    would give); ``pitchers`` counts distinct pitchers, so a sequence one man throws is visible.

    Returns columns ``sequence`` (and ``by``), ``count``, ``share``, ``expected_share``,
    ``lift``, ``pitchers``, ``low_sample``, most common first.
    """
    if not 2 <= length <= MAX_NGRAM:
        raise ValueError(f"length must be 2..{MAX_NGRAM}, got {length}")
    keep = pitches["cur_class"].notna()
    for lag in range(1, length):
        keep &= pitches[f"prev{lag}_class"].notna()
    frame = pitches[keep]
    label = _ngram_label(frame, length)
    mix = pitches["cur_class"].value_counts(
        normalize=True
    )  # every pitch, not just the eligible ones
    groups = list(by)
    table = (
        frame.assign(sequence=label)
        .groupby([*groups, "sequence"], sort=False)
        .agg(count=("sequence", "size"), pitchers=("pitcher", "nunique"))
        .reset_index()
    )
    total = table.groupby(groups)["count"].transform("sum") if groups else table["count"].sum()
    table["share"] = table["count"] / total
    table["expected_share"] = [
        float(np.prod([mix.get(name, 0.0) for name in sequence.split(">")]))
        for sequence in table["sequence"]
    ]
    table["lift"] = table["share"] / table["expected_share"].replace(0.0, np.nan)
    table["low_sample"] = table["count"] < MIN_PITCHES
    table = table[table["count"] >= min_count]
    return table.sort_values("count", ascending=False).reset_index(drop=True)


def usage_after(pitches: pd.DataFrame, by: Sequence[str] = ()) -> pd.DataFrame:
    """Share of pitches that follow each previous class, and of sequences ending in each class.

    Returns one row per ``(group, prev1_class, cur_class)`` with ``n``, ``share_of_previous``
    (the transition probability) and ``share_of_all_pitches`` (the cell's share of every pitch).
    """
    keep = pitches["cur_class"].notna() & pitches["prev1_class"].notna()
    frame = pitches[keep]
    groups = [*by, "prev1_class", "cur_class"]
    table = frame.groupby(groups, sort=False).size().rename("n").reset_index()
    parent = [*by, "prev1_class"]
    table["share_of_previous"] = table["n"] / table.groupby(parent)["n"].transform("sum")
    scope = list(by)
    table["share_of_all_pitches"] = table["n"] / (
        table.groupby(scope)["n"].transform("sum") if scope else table["n"].sum()
    )
    return table
