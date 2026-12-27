"""Pitching charts: movement, release point, location, location heat map and usage.

In plain words: draws how a pitcher's pitches move, where they are released and where they cross the
plate.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.analysis.analytics_schemas import require_columns
from src.analysis.charts.strike_zone import StrikeZone, View, add_strike_zone, view_x
from src.analysis.charts.theme import (
    LINE_COLOR,
    OKABE_ITO,
    PITCH_COLORS,
    base_layout,
    drop_unplottable,
    note_dropped,
)


def _color(pitch_type: str) -> str:
    return PITCH_COLORS.get(pitch_type, OKABE_ITO[-1])


def _by_pitch_type(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    order = frame["pitch_type"].value_counts().index
    return [(str(name), frame[frame["pitch_type"] == name]) for name in order]


def pitch_movement_chart(
    shaped: pd.DataFrame, title: str = "Pitch movement", max_points: int = 400
) -> go.Figure:
    """Induced vertical break against arm-side break (inches, the pitcher's arm side to the right).

    One cloud per pitch type (a random ``max_points`` of each, seed 0, for speed) and the mean as a
    large marker. Needs ``add_pitch_shape`` output.
    """
    columns = ["arm_side_break_in", "ivb_in", "pitch_type"]
    require_columns(shaped, columns, "pitch_movement_chart")
    shown, dropped = drop_unplottable(shaped, columns)
    fig, drawn = go.Figure(), 0
    for name, group in _by_pitch_type(shown):
        sample = group.sample(min(len(group), max_points), random_state=0)
        drawn += len(sample)
        fig.add_trace(
            go.Scatter(
                x=sample["arm_side_break_in"],
                y=sample["ivb_in"],
                mode="markers",
                name=name,
                legendgroup=name,
                marker={"size": 5, "opacity": 0.35, "color": _color(name)},
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[group["arm_side_break_in"].mean()],
                y=[group["ivb_in"].mean()],
                mode="markers+text",
                text=[name],
                textposition="top center",
                name=f"{name} average",
                legendgroup=name,
                showlegend=False,
                marker={
                    "size": 14,
                    "color": _color(name),
                    "line": {"color": LINE_COLOR, "width": 1.5},
                },
            )
        )
    fig.add_hline(y=0, line={"color": "#999999", "width": 1})
    fig.add_vline(x=0, line={"color": "#999999", "width": 1})
    fig.update_xaxes(title="Arm-side break (in)")
    fig.update_yaxes(title="Induced vertical break (in)", scaleanchor="x", scaleratio=1)
    base_layout(fig, title, "Statcast movement; gravity removed for the vertical axis")
    return note_dropped(fig, drawn, dropped, "pitches")


def release_point_chart(
    shaped: pd.DataFrame,
    view: View = "pitcher",
    title: str = "Release points",
    max_points: int = 400,
) -> go.Figure:
    """Where pitches were released: side against height (feet), by pitch type.

    ``view="pitcher"`` (default) puts the pitcher's right hand on the right.
    """
    columns = ["release_pos_x", "release_pos_z", "pitch_type"]
    require_columns(shaped, columns, "release_point_chart")
    shown, dropped = drop_unplottable(shaped, columns)
    fig, drawn = go.Figure(), 0
    for name, group in _by_pitch_type(shown):
        sample = group.sample(min(len(group), max_points), random_state=0)
        drawn += len(sample)
        # release_pos_x is the catcher's view, so the pitcher's view is mirrored
        side = view_x(sample["release_pos_x"], "pitcher" if view == "catcher" else "catcher")
        fig.add_trace(
            go.Scatter(
                x=side,
                y=sample["release_pos_z"],
                mode="markers",
                name=name,
                marker={"size": 5, "opacity": 0.45, "color": _color(name)},
                hoverinfo="skip",
            )
        )
    fig.update_xaxes(title=f"Release side (ft, {view}'s view)")
    fig.update_yaxes(title="Release height (ft)", scaleanchor="x", scaleratio=1)
    base_layout(fig, title)
    return note_dropped(fig, drawn, dropped, "pitches")


def pitch_location_chart(
    pitches: pd.DataFrame,
    zone: StrikeZone | None = None,
    view: View = "catcher",
    title: str = "Pitch locations",
    max_points: int = 1500,
) -> go.Figure:
    """Pitch locations at the plate with the strike zone, coloured by pitch type."""
    columns = ["plate_x", "plate_z", "pitch_type"]
    require_columns(pitches, columns, "pitch_location_chart")
    shown, dropped = drop_unplottable(pitches, columns)
    if len(shown) > max_points:
        shown = shown.sample(max_points, random_state=0)
    fig = go.Figure()
    for name, group in _by_pitch_type(shown):
        fig.add_trace(
            go.Scatter(
                x=view_x(group["plate_x"], view),
                y=group["plate_z"],
                mode="markers",
                name=name,
                marker={"size": 6, "opacity": 0.55, "color": _color(name)},
                hoverinfo="skip",
            )
        )
    add_strike_zone(fig, zone, view)
    base_layout(fig, title)
    return note_dropped(fig, len(shown), dropped, "pitches")


def location_heatmap(
    grid: pd.DataFrame,
    zone: StrikeZone | None = None,
    view: View = "catcher",
    title: str = "Location heat map",
    value_label: str = "rate",
) -> go.Figure:
    """Heat map of a ``location_grid`` rate over the plate view, with the strike zone.

    Cells the grid dropped (too few events) are blank, not drawn as zero.
    """
    require_columns(grid, ["plate_x_bin", "plate_z_bin", "rate"], "location_heatmap")
    x = view_x(grid["plate_x_bin"], view)
    table = pd.DataFrame({"x": x, "z": grid["plate_z_bin"], "rate": grid["rate"]}).pivot(
        index="z", columns="x", values="rate"
    )
    fig = go.Figure(
        go.Heatmap(
            x=table.columns,
            y=table.index,
            z=table.to_numpy(),
            colorscale="YlOrRd",
            hoverongaps=False,
            colorbar={"title": value_label},
        )
    )
    add_strike_zone(fig, zone, view)
    return base_layout(fig, title, "blank cells: too few pitches")


def usage_chart(arsenal: pd.DataFrame, pitcher: int, title: str | None = None) -> go.Figure:
    """Usage share of each pitch type for one pitcher, from ``arsenal_table``."""
    require_columns(arsenal, ["pitcher", "pitch_type", "usage_pct", "pitches"], "usage_chart")
    rows = arsenal[arsenal["pitcher"] == pitcher].sort_values("usage_pct", ascending=False)
    if rows.empty:
        raise ValueError(f"no arsenal rows for pitcher {pitcher}")
    fig = go.Figure(
        go.Bar(
            x=rows["pitch_type"],
            y=rows["usage_pct"],
            marker_color=[_color(p) for p in rows["pitch_type"]],
            text=[f"{u:.0%}" for u in rows["usage_pct"]],
            textposition="outside",
            customdata=rows["pitches"],
            hovertemplate="%{x}: %{y:.1%} (%{customdata} pitches)<extra></extra>",
        )
    )
    fig.update_yaxes(
        tickformat=".0%", title="Share of pitches", range=[0, float(rows["usage_pct"].max()) * 1.2]
    )
    return base_layout(fig, title or "Pitch usage")
