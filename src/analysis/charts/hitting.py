"""Hitting charts: spray chart, exit velocity against launch angle, and their cell heat map.

In plain words: draws where a hitter's batted balls went and how hard they were hit.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.analysis.analytics_schemas import Column, require_columns
from src.analysis.charts.field import GENERIC_PARK, ParkDimensions, add_field
from src.analysis.charts.theme import (
    QUALITY_COLORS,
    base_layout,
    drop_unplottable,
    note_dropped,
)
from src.analysis.metrics.batted_ball import CONTACT_QUALITY_ORDER

HOVER_COLUMNS: tuple[tuple[str, str], ...] = (
    ("game_date", "Date"),
    ("events", "Result"),
    ("launch_speed", "Exit velocity (mph)"),
    ("launch_angle", "Launch angle"),
    ("estimated_distance_ft", "Distance (ft, est.)"),
    ("contact_quality", "Contact"),
)


def hover_text(frame: pd.DataFrame) -> Column:
    """One hover line per row from the columns of :data:`HOVER_COLUMNS` the frame has."""
    parts = [
        label + ": " + frame[column].astype(str)
        for column, label in HOVER_COLUMNS
        if column in frame.columns
    ]
    if not parts:
        return pd.Series("", index=frame.index)
    text = parts[0]
    for part in parts[1:]:
        text = text + "<br>" + part
    return text


def _quality_traces(fig: go.Figure, balls: pd.DataFrame, x: str, y: str, size: int) -> None:
    for quality in CONTACT_QUALITY_ORDER:
        subset = balls[balls["contact_quality"] == quality]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset[x],
                y=subset[y],
                mode="markers",
                name=quality.replace("_", " "),
                marker={
                    "size": size,
                    "color": QUALITY_COLORS[quality],
                    "opacity": 0.75,
                    "line": {"width": 0},
                },
                text=hover_text(subset),
                hoverinfo="text",
            )
        )


def spray_chart(
    balls: pd.DataFrame, park: ParkDimensions = GENERIC_PARK, title: str = "Spray chart"
) -> go.Figure:
    """Where batted balls landed, coloured by contact category, on the field.

    Needs ``classify_batted_balls`` output (``spray_x_ft``, ``spray_y_ft``, ``contact_quality``).
    Balls with no landing spot or no category are not drawn and the footnote counts them. The landing
    spot is an estimate from image pixels (see ``batted_ball``), and the fence is the park's sketch.
    """
    require_columns(balls, ["spray_x_ft", "spray_y_ft", "contact_quality"], "spray_chart")
    shown, dropped = drop_unplottable(balls, ["spray_x_ft", "spray_y_ft", "contact_quality"])
    fig = go.Figure()
    _quality_traces(fig, shown, "spray_x_ft", "spray_y_ft", size=7)
    add_field(fig, park)
    base_layout(
        fig, title, f"{park.name}; landing spots estimated from Statcast's pixel coordinates"
    )
    return note_dropped(fig, len(shown), dropped, "batted balls")


def exit_velocity_launch_angle(
    balls: pd.DataFrame, title: str = "Exit velocity and launch angle"
) -> go.Figure:
    """Exit velocity against launch angle, coloured by contact category.

    Marks the 95 mph hard-hit line and the 8-32 degree sweet-spot band. Balls without both
    measurements are left out and counted.
    """
    require_columns(
        balls, ["launch_speed", "launch_angle", "contact_quality"], "exit_velocity_launch_angle"
    )
    shown, dropped = drop_unplottable(balls, ["launch_speed", "launch_angle", "contact_quality"])
    fig = go.Figure()
    fig.add_vrect(
        x0=8,
        x1=32,
        fillcolor="#56B4E9",
        opacity=0.10,
        line_width=0,
        annotation_text="sweet spot",
        annotation_position="top left",
    )
    fig.add_hline(
        y=95,
        line={"color": "#888888", "dash": "dash", "width": 1},
        annotation_text="95 mph",
        annotation_position="bottom right",
    )
    _quality_traces(fig, shown, "launch_angle", "launch_speed", size=6)
    fig.update_xaxes(title="Launch angle (degrees)")
    fig.update_yaxes(title="Exit velocity (mph)")
    base_layout(fig, title)
    return note_dropped(fig, len(shown), dropped, "batted balls")


def ev_la_heatmap(cells: pd.DataFrame, value: str = "xwoba", title: str | None = None) -> go.Figure:
    """Heat map of a cell rate (``xwoba``, ``hr_rate``, ``hit_rate`` ...) over exit velocity x launch angle.

    Takes the table of ``ev_la_cells``; cells with too few balls are absent from it and stay blank.
    """
    require_columns(cells, ["ev_low", "la_low", value], "ev_la_heatmap")
    grid = cells.pivot(index="ev_low", columns="la_low", values=value)
    fig = go.Figure(
        go.Heatmap(
            x=grid.columns,
            y=grid.index,
            z=grid.to_numpy(),
            colorscale="YlOrRd",
            hoverongaps=False,
            colorbar={"title": value},
        )
    )
    fig.update_xaxes(title="Launch angle (degrees, cell start)")
    fig.update_yaxes(title="Exit velocity (mph, cell start)")
    return base_layout(
        fig, title or f"{value} by exit velocity and launch angle", "blank cells: too few balls"
    )
