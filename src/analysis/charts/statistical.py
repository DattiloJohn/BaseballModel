"""General statistical charts: rolling lines, bars and distributions.

In plain words: draws everyday charts: lines over time, bars, and how spread out a set of numbers
is.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analysis.analytics_schemas import Column, require_columns
from src.analysis.charts.theme import OKABE_ITO, base_layout, drop_unplottable, note_dropped


def rolling_chart(
    frame: pd.DataFrame,
    x: str,
    y: str,
    by: str | None = None,
    reference: float | None = None,
    reference_label: str = "league",
    title: str = "Rolling rate",
    y_title: str | None = None,
) -> go.Figure:
    """Lines of a rolling rate against its order (game, plate appearance or date).

    Rows with no value (the start of a rolling window) are left out of the line and counted in
    the footnote, never drawn as zero. ``reference`` adds a dashed horizontal line.
    """
    require_columns(frame, [x, y, *([by] if by else [])], "rolling_chart")
    shown, dropped = drop_unplottable(frame, [x, y])
    fig = go.Figure()
    groups = [(str(k), g) for k, g in shown.groupby(by, sort=False)] if by else [(y, shown)]
    for index, (name, group) in enumerate(groups):
        fig.add_trace(
            go.Scatter(
                x=group[x],
                y=group[y],
                mode="lines",
                name=name,
                line={"color": OKABE_ITO[index % len(OKABE_ITO)], "width": 2},
            )
        )
    if reference is not None:
        fig.add_hline(
            y=reference,
            line={"color": "#888888", "dash": "dash", "width": 1},
            annotation_text=reference_label,
            annotation_position="bottom right",
        )
    fig.update_xaxes(title=x)
    fig.update_yaxes(title=y_title or y)
    base_layout(fig, title)
    return note_dropped(fig, len(shown), dropped, "points")


def bar_chart(
    frame: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    title: str = "Bar chart",
    percent: bool = False,
) -> go.Figure:
    """Bars of ``y`` for each ``x``; ``color`` (optional) makes grouped bars. Missing values are dropped and counted."""
    require_columns(frame, [x, y, *([color] if color else [])], "bar_chart")
    shown, dropped = drop_unplottable(frame, [x, y])
    fig = go.Figure()
    if color:
        for index, (name, group) in enumerate(shown.groupby(color, sort=False)):
            fig.add_trace(
                go.Bar(
                    x=group[x],
                    y=group[y],
                    name=str(name),
                    marker_color=OKABE_ITO[index % len(OKABE_ITO)],
                )
            )
        fig.update_layout(barmode="group")
    else:
        fig.add_trace(go.Bar(x=shown[x], y=shown[y], marker_color=OKABE_ITO[0], showlegend=False))
    fig.update_yaxes(title=y, tickformat=".0%" if percent else None)
    base_layout(fig, title)
    return note_dropped(fig, len(shown), dropped, "bars")


def distribution_chart(
    groups: Mapping[str, Sequence[float] | Column],
    title: str = "Distribution",
    bins: int = 30,
    x_title: str = "value",
) -> go.Figure:
    """Overlaid histograms (as shares of each group) so groups of different sizes compare fairly."""
    fig = go.Figure()
    for index, (name, values) in enumerate(groups.items()):
        clean = pd.Series(values, dtype="float64").dropna()
        if clean.empty:
            continue
        fig.add_trace(
            go.Histogram(
                x=clean,
                name=f"{name} (n={len(clean):,})",
                histnorm="probability",
                nbinsx=bins,
                opacity=0.6,
                marker_color=OKABE_ITO[index % len(OKABE_ITO)],
            )
        )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title="Share", tickformat=".0%")
    return base_layout(fig, title)


def regression_chart(frame: pd.DataFrame, x: str, y: str, title: str | None = None) -> go.Figure:
    """Scatter of ``y`` on ``x`` with the least-squares line and its correlation."""
    require_columns(frame, [x, y], "regression_chart")
    shown, dropped = drop_unplottable(frame, [x, y])
    if len(shown) < 3:
        raise ValueError("a regression chart needs at least 3 complete rows")
    slope, intercept = np.polyfit(shown[x], shown[y], 1)
    r = float(np.corrcoef(shown[x], shown[y])[0, 1])
    line_x = np.array([shown[x].min(), shown[x].max()])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=shown[x],
            y=shown[y],
            mode="markers",
            name="data",
            marker={"color": OKABE_ITO[0], "opacity": 0.5, "size": 6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=intercept + slope * line_x,
            mode="lines",
            name=f"fit (r = {r:.2f})",
            line={"color": OKABE_ITO[1], "width": 2},
        )
    )
    fig.update_xaxes(title=x)
    fig.update_yaxes(title=y)
    base_layout(fig, title or f"{y} against {x}")
    return note_dropped(fig, len(shown), dropped, "points")
