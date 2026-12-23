"""Every datapoint-family variable as extra model inputs, for the "all datapoints" notebook runs.

In plain words: gathers every tested piece of information, for the trial that used all of them at
once.

The model notebooks keep their own inputs. A run of a notebook *copy* that should also use every
variable of the seven datapoint families (research list items 24-100, README §9 item 29) calls
:func:`add_datapoints` once, after the notebook has built its ``model_frame`` and ``columns``:

    model_frame, added = datapoint_inputs.add_datapoints(model_frame, connection, "totals")
    columns = [*columns, *added]

The columns are those the pre-registered test matrix used (:mod:`src.modeling.datapoint_ablation`):
differences for the home-win and spread models, both sides for totals, the starter's own side, the
opponent and their difference for strikeouts, plus the game-level columns. A column the frame
already holds (the adopted ``humidity`` group of totals, the strikeout context columns) is not
added twice. Nothing here changes a notebook's defaults.
"""

from __future__ import annotations

from typing import Final, Literal

import duckdb
import pandas as pd

from src.features.datapoint_common import FamilySpec, orient_for_start
from src.features.datapoint_registry import load_specs
from src.modeling.datapoint_ablation import Style, family_columns, merge_family, merged_family_frame

Model = Literal["home", "totals", "spread", "strikeouts"]
STYLES: Final[dict[Model, Style]] = {
    "home": "diff",
    "totals": "levels",
    "spread": "diff",
    "strikeouts": "oriented",
}


def all_columns(specs: list[FamilySpec], style: Style) -> tuple[str, ...]:
    """Every column of every item of ``specs`` in ``style`` (each once)."""
    return tuple(
        dict.fromkeys(c for spec in specs for c in family_columns(spec, spec.items, style))
    )


def add_datapoints(
    frame: pd.DataFrame, connection: duckdb.DuckDBPyConnection, model: Model
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """``frame`` with every datapoint column it does not already hold, and the names added.

    The rows and the index of ``frame`` are unchanged. The game key is ``gamePk`` (home win, totals,
    spread) or ``game_pk`` with an ``is_home`` column (strikeouts, one row per start).

    Raises:
        ValueError: If a family table is not built.
    """
    specs = list(load_specs().values())
    style = STYLES[model]
    family = merged_family_frame(connection, specs)
    if model != "strikeouts":
        merged = merge_family(frame, family)
        added = tuple(
            c for c in all_columns(specs, style) if c in merged.columns and c not in frame.columns
        )
        return merged, added
    aligned = frame[["game_pk"]].merge(family, on="game_pk", how="left", validate="many_to_one")
    aligned.index = frame.index
    parts = [orient_for_start(aligned, frame["is_home"], spec) for spec in specs]
    fresh = [part.loc[:, ~part.columns.isin(frame.columns)] for part in parts]
    merged = pd.concat([frame, *fresh], axis=1)
    if merged.columns.duplicated().any():
        raise ValueError("a datapoint column is named like another family's")
    added = tuple(c for part in fresh for c in part.columns)
    return merged, added
