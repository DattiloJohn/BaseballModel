"""Pitch-transition features: integer codes, repeats and label strings from the table's lags.

``gold.pitch_sequence`` holds the raw lags. This module adds what models and groupings need:
integer class codes (``-1`` for none, so a context is a tuple of integers), the count as one
code, transition labels (``FF>SL``), repetition flags and the change between the last two
pitches. Everything is vectorised and uses only pre-pitch columns, except where a column is
named ``cur_`` (the pitch itself), which :func:`create_pitch_transition_features` reads only to
label the *target* transition.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.analysis.analytics_schemas import Column
from src.sequencing.pitch_types import CLASS_INDEX, FAMILY_BY_CLASS, PITCH_CLASSES

NO_CLASS: Final[int] = -1
"""Code of a missing pitch (the start of a sequence, or an unknown ``pitch_type``)."""
LAG_ORDERS: Final[tuple[int, ...]] = (1, 2, 3, 4)
SEQUENCE_ENTROPY_FLOOR: Final[float] = 1e-12


def class_codes(classes: Column) -> Column:
    """Class names to integer codes in :data:`PITCH_CLASSES` order; missing becomes ``-1``."""
    codes = classes.map(CLASS_INDEX)
    return codes.fillna(NO_CLASS).astype("int8")


def count_code(balls: Column, strikes: Column) -> Column:
    """One integer per count: ``balls * 3 + strikes`` (0 is 0-0, 11 is 3-2)."""
    return (balls.astype("int16") * 3 + strikes.astype("int16")).astype("int8")


def count_label(balls: Column, strikes: Column) -> Column:
    """The count as ``"1-2"``."""
    return balls.astype(str) + "-" + strikes.astype(str)


def create_pitch_transition_features(pitches: pd.DataFrame) -> pd.DataFrame:
    """Add transition features to ``pitches`` (a ``gold.pitch_sequence`` frame); a new frame.

    Added columns:

    * ``prev{n}_code`` (n = 1..4): the lagged classes as integers (``-1`` = none).
    * ``count_code``, ``count_label``.
    * ``prev_transition``: the last transition ``"prev2>prev1"``, empty before two pitches.
    * ``repeat_prev``: the last pitch repeated the one before it (pre-pitch, 0/1).
    * ``change_speed``, ``change_plate_x``, ``change_plate_z``: last pitch minus the one before
      (pre-pitch; NaN with fewer than two pitches).
    * ``target_transition``: ``"prev1>cur"``, the transition this pitch completes (an outcome
      label for transition tables, never an input).
    * ``target_repeat``: this pitch repeats the previous one (0/1, outcome side).
    """
    out = pitches.copy()
    for n in LAG_ORDERS:
        out[f"prev{n}_code"] = class_codes(out[f"prev{n}_class"])
    out["cur_code"] = class_codes(out["cur_class"])
    out["count_code"] = count_code(out["balls"], out["strikes"])
    out["count_label"] = count_label(out["balls"], out["strikes"])
    both = (out["prev1_code"] >= 0) & (out["prev2_code"] >= 0)
    out["prev_transition"] = (out["prev2_class"] + ">" + out["prev1_class"]).where(both, "")
    out["repeat_prev"] = (out["prev1_code"] == out["prev2_code"]).where(both, False).astype("int8")
    out["change_speed"] = out["prev1_speed"] - out["prev2_speed"]
    out["change_plate_x"] = out["prev1_plate_x"] - out["prev2_plate_x"]
    out["change_plate_z"] = out["prev1_plate_z"] - out["prev2_plate_z"]
    has_target = (out["prev1_code"] >= 0) & (out["cur_code"] >= 0)
    out["target_transition"] = (out["prev1_class"] + ">" + out["cur_class"]).where(has_target, "")
    out["target_repeat"] = (out["prev1_code"] == out["cur_code"]).where(has_target, False)
    out["target_repeat"] = out["target_repeat"].astype("int8")
    return out


def family_of(classes: Column) -> Column:
    """The family (fastball, breaking, offspeed, other) of each class name."""
    return classes.map(FAMILY_BY_CLASS)


def class_entropy(probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
    """Shannon entropy in bits of each row of a probability matrix (rows sum to 1).

    0 is a pitcher who always throws one pitch; ``log2(9)`` is uniform over all classes.
    """
    clipped = np.clip(probabilities, SEQUENCE_ENTROPY_FLOOR, 1.0)
    entropy: NDArray[np.float64] = -(probabilities * np.log2(clipped)).sum(axis=1)
    return entropy


N_CLASSES: Final[int] = len(PITCH_CLASSES)
