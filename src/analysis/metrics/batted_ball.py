"""Batted-ball classification and contact-quality tables.

In plain words: sorts batted balls into grounders, line drives and fly balls, and measures how well
they were hit.

:func:`classify_batted_balls` keeps the balls in play of flagged pitches and adds:

* ``contact_quality``: Statcast's own six categories from ``launch_speed_angle`` (weak, topped,
  under, flare_burner, solid_contact, barrel);
* ``launch_angle_type``: ground ball (below 10 degrees), line drive (10-25), fly ball (25-50) or
  pop-up (above 50), from the launch angle alone (Statcast's ``bb_type`` is a separate label);
* ``ev_bucket``: exit-velocity band;
* ``spray_angle``, ``direction`` (pull, center, oppo) and the landing spot in feet,
  ``spray_x_ft`` / ``spray_y_ft``, with ``estimated_distance_ft`` from home plate.

Spray feet are **estimated**: Statcast gives the landing spot in image pixels, and
``2.5 ft per pixel`` about home plate (125.42, 198.27) reproduces ``hit_distance_sc`` to a median
of 0.6% on 2024 fly balls and line drives (home runs: 0.9%). Ground balls are the least
reliable, as the pixel marks where the fielder stopped the ball.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd

from src.analysis.analytics_schemas import Column, require_columns
from src.analysis.metrics.pitch_flags import field_direction, spray_angle
from src.statcast.statcast_sql import HOME_PLATE_HC_X, HOME_PLATE_HC_Y

FEET_PER_PIXEL: Final[float] = 2.5
"""Feet per Statcast spray-chart pixel (checked against ``hit_distance_sc``, see the module)."""
CONTACT_QUALITY: Final[dict[int, str]] = {
    1: "weak",
    2: "topped",
    3: "under",
    4: "flare_burner",
    5: "solid_contact",
    6: "barrel",
}
"""Baseball Savant's ``launch_speed_angle`` categories, in increasing quality."""
CONTACT_QUALITY_ORDER: Final[tuple[str, ...]] = tuple(CONTACT_QUALITY.values())
LAUNCH_ANGLE_EDGES: Final[tuple[float, ...]] = (10.0, 25.0, 50.0)
EXIT_VELOCITY_EDGES: Final[tuple[float, ...]] = (70.0, 80.0, 90.0, 95.0, 100.0, 105.0)


def spray_feet(hc_x: Column, hc_y: Column) -> tuple[Column, Column]:
    """Landing spot in feet from home plate: ``x`` toward right field, ``y`` toward center."""
    return (
        FEET_PER_PIXEL * (hc_x - HOME_PLATE_HC_X),
        FEET_PER_PIXEL * (HOME_PLATE_HC_Y - hc_y),
    )


def launch_angle_type(angle: Column) -> Column:
    """``ground_ball`` / ``line_drive`` / ``fly_ball`` / ``popup`` from the launch angle.

    An angle exactly on an edge (10, 25, 50) belongs to the higher type, as Savant's "10 up to 25".
    A missing angle gives ``<NA>``.
    """
    labels = np.array(["ground_ball", "line_drive", "fly_ball", "popup"], dtype=object)
    index = np.searchsorted(np.array(LAUNCH_ANGLE_EDGES), angle.to_numpy(dtype="float64"), "right")
    result = pd.Series(labels[index], index=angle.index, dtype="object")
    return result.where(angle.notna(), pd.NA)


def exit_velocity_bucket(speed: Column) -> Column:
    """Band of the exit velocity: ``<70``, ``70-80``, ``80-90``, ``90-95``, ``95-100``, ``100-105``, ``105+``."""
    edges = [-np.inf, *EXIT_VELOCITY_EDGES, np.inf]
    labels = ["<70", "70-80", "80-90", "90-95", "95-100", "100-105", "105+"]
    return pd.cut(speed, edges, labels=labels, right=False).astype("object")


def classify_batted_balls(flagged: pd.DataFrame) -> pd.DataFrame:
    """The balls in play of ``flagged`` pitches, with the classification columns of this module.

    Raises:
        MissingColumnsError: A needed column is absent.
    """
    require_columns(
        flagged,
        ["bip", "launch_speed", "launch_angle", "launch_speed_angle", "hc_x", "hc_y", "stand"],
        "classify_batted_balls",
    )
    balls = flagged[flagged["bip"] == 1].copy()
    balls["contact_quality"] = balls["launch_speed_angle"].map(CONTACT_QUALITY)
    balls["launch_angle_type"] = launch_angle_type(balls["launch_angle"])
    balls["ev_bucket"] = exit_velocity_bucket(balls["launch_speed"])
    balls["spray_angle"] = spray_angle(balls["hc_x"], balls["hc_y"])
    balls["direction"] = field_direction(balls["spray_angle"], balls["stand"])
    balls["spray_x_ft"], balls["spray_y_ft"] = spray_feet(balls["hc_x"], balls["hc_y"])
    balls["estimated_distance_ft"] = np.hypot(balls["spray_x_ft"], balls["spray_y_ft"])
    return balls


def contact_quality_table(classified: pd.DataFrame, by: Sequence[str] = ()) -> pd.DataFrame:
    """Balls, share and results of each Savant contact category per group.

    Columns: the ``by`` keys, ``contact_quality``, ``balls``, ``share`` (of the group's balls with
    a category), ``hit_rate`` (hits per ball), ``hr_rate``, and the mean ``xba``, ``xslg`` and
    ``xwoba`` (Savant's per-ball estimates, balls that have one). Categories a group lacks
    are absent, not zero rows.
    """
    need = ["contact_quality", "hit", "home_run"]
    expected = [
        "estimated_ba_using_speedangle",
        "estimated_slg_using_speedangle",
        "estimated_woba_using_speedangle",
    ]
    require_columns(classified, [*by, *need, *expected], "contact_quality_table")
    known = classified[classified["contact_quality"].notna()].copy()
    known["contact_quality"] = pd.Categorical(
        known["contact_quality"], categories=CONTACT_QUALITY_ORDER, ordered=True
    )
    keys = [*by, "contact_quality"]
    table = known.groupby(keys, dropna=False, observed=True).agg(
        balls=("hit", "size"),
        hit_rate=("hit", "mean"),
        hr_rate=("home_run", "mean"),
        xba=(expected[0], "mean"),
        xslg=(expected[1], "mean"),
        xwoba=(expected[2], "mean"),
    )
    table = table.reset_index()
    group_total = table.groupby(list(by))["balls"].transform("sum") if by else table["balls"].sum()
    table["share"] = table["balls"] / group_total
    return table.sort_values(keys).reset_index(drop=True)


def ev_la_cells(
    classified: pd.DataFrame, ev_step: float = 2.0, la_step: float = 4.0, min_balls: int = 30
) -> pd.DataFrame:
    """Empirical results of balls in play in exit-velocity x launch-angle cells.

    One row per cell with at least ``min_balls`` balls: ``ev_low`` and ``la_low`` (the cell's lower
    edges), ``balls``, ``hit_rate``, ``hr_rate``, ``barrel_rate`` and ``xwoba`` (mean Savant
    estimate). These are descriptive rates of the frame passed in; to attach them to balls
    that will be predicted or tested, build them from earlier seasons only.
    """
    require_columns(
        classified,
        [
            "launch_speed",
            "launch_angle",
            "hit",
            "home_run",
            "barrel",
            "estimated_woba_using_speedangle",
        ],
        "ev_la_cells",
    )
    if ev_step <= 0 or la_step <= 0 or min_balls < 1:
        raise ValueError("ev_step, la_step and min_balls must be positive")
    known = classified.dropna(subset=["launch_speed", "launch_angle"]).copy()
    known["ev_low"] = np.floor(known["launch_speed"] / ev_step) * ev_step
    known["la_low"] = np.floor(known["launch_angle"] / la_step) * la_step
    cells = known.groupby(["ev_low", "la_low"]).agg(
        balls=("hit", "size"),
        hit_rate=("hit", "mean"),
        hr_rate=("home_run", "mean"),
        barrel_rate=("barrel", "mean"),
        xwoba=("estimated_woba_using_speedangle", "mean"),
    )
    return cells[cells["balls"] >= min_balls].reset_index()


def attach_cell_rates(
    classified: pd.DataFrame, cells: pd.DataFrame, ev_step: float = 2.0, la_step: float = 4.0
) -> pd.DataFrame:
    """Add each ball's cell rates as ``cell_hit_rate``, ``cell_hr_rate`` and ``cell_barrel_rate``.

    A ball in a cell the table lacks (too few balls) or with no measurement gets NaN.
    ``ev_step`` and ``la_step`` must be those the cells were built with.
    """
    require_columns(
        cells, ["ev_low", "la_low", "hit_rate", "hr_rate", "barrel_rate"], "attach_cell_rates"
    )
    out = classified.copy()
    out["ev_low"] = np.floor(out["launch_speed"] / ev_step) * ev_step
    out["la_low"] = np.floor(out["launch_angle"] / la_step) * la_step
    renamed = cells[["ev_low", "la_low", "hit_rate", "hr_rate", "barrel_rate"]].rename(
        columns={c: f"cell_{c}" for c in ("hit_rate", "hr_rate", "barrel_rate")}
    )
    merged = (
        out.reset_index().merge(renamed, on=["ev_low", "la_low"], how="left").set_index("index")
    )
    merged.index.name = classified.index.name
    return merged.drop(columns=["ev_low", "la_low"])
