"""Pitch location grids at the plate, for heat maps and zone tables.

In plain words: divides the plate area into squares and counts what happens in each.

``plate_x`` is feet from the middle of the plate as seen from the catcher (positive toward
first base), ``plate_z`` feet above the ground; the library loads both at the front of the plate
in every season (:mod:`src.analysis.analytics_data`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.analysis.analytics_schemas import require_columns


def location_grid(
    flagged: pd.DataFrame,
    numerator: str,
    denominator: str = "pitch",
    step_ft: float = 0.25,
    x_range: tuple[float, float] = (-1.5, 1.5),
    z_range: tuple[float, float] = (0.5, 4.5),
    min_denominator: int = 1,
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """Rate of ``numerator`` per ``denominator`` in square cells of the plate view.

    Args:
        flagged: Pitches with the flags of ``add_pitch_flags`` (and ``plate_x`` / ``plate_z``).
        numerator: Flag or value column summed on top (``whiff``, ``chase``, ``xwoba_value`` ...).
        denominator: Flag column summed below (``pitch`` for a rate per pitch, ``swing`` for a rate
            per swing).
        step_ft: Cell size in feet.
        x_range: Plate-side limits; pitches outside are left out, not clipped to an edge.
        z_range: Height limits, likewise.
        min_denominator: Cells with fewer are dropped.
        by: Optional groups (one grid per pitcher, pitch type ...).

    Returns:
        ``plate_x_bin`` and ``plate_z_bin`` (cell centres), ``events`` (the denominator sum),
        ``total`` (the numerator sum) and ``rate``.
    """
    require_columns(flagged, [*by, "plate_x", "plate_z", numerator, denominator], "location_grid")
    if step_ft <= 0:
        raise ValueError(f"step_ft must be positive, got {step_ft}")
    inside = flagged["plate_x"].between(*x_range) & flagged["plate_z"].between(*z_range)
    cells = flagged[inside & (flagged[denominator] > 0)].copy()
    cells["plate_x_bin"] = (
        np.floor((cells["plate_x"] - x_range[0]) / step_ft) + 0.5
    ) * step_ft + x_range[0]
    cells["plate_z_bin"] = (
        np.floor((cells["plate_z"] - z_range[0]) / step_ft) + 0.5
    ) * step_ft + z_range[0]
    keys = [*by, "plate_x_bin", "plate_z_bin"]
    grid = (
        cells.groupby(keys).agg(events=(denominator, "sum"), total=(numerator, "sum")).reset_index()
    )
    grid = grid[grid["events"] >= min_denominator].copy()
    grid["rate"] = grid["total"] / grid["events"]
    return grid.reset_index(drop=True)
