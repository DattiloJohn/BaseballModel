"""Plotly charts for pitch sequencing: transitions, sequences, locations, models.

In plain words: draws which pitch tends to follow which.

Every function takes the DataFrames the :mod:`src.sequencing` library returns and a title, and
returns a ``plotly.graph_objects.Figure``; none reads the warehouse. Low-sample rows are drawn
faded rather than hidden, so a thin result is never mistaken for a firm one. Colours are the
library's pitch colours (``OTHER`` is grey). The strike zone is drawn in the catcher's view.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analysis.analytics_schemas import Column
from src.analysis.charts.strike_zone import StrikeZone, add_strike_zone
from src.analysis.charts.theme import PITCH_COLORS, base_layout
from src.sequencing.pitch_types import PITCH_CLASSES as PITCH_CLASSES

CLASS_COLORS: Final[dict[str, str]] = {**PITCH_COLORS, "OTHER": "#999999"}
PLOT_X_RANGE: Final[tuple[float, float]] = (-2.0, 2.0)
PLOT_Z_RANGE: Final[tuple[float, float]] = (0.4, 4.8)
LOW_SAMPLE_OPACITY: Final[float] = 0.35


def _color(name: str) -> str:
    return CLASS_COLORS.get(name, "#999999")


def plot_pitch_transition_heatmap(
    matrix: pd.DataFrame,
    title: str = "Next-pitch probability by previous pitch(es)",
    max_rows: int = 40,
) -> go.Figure:
    """Heat map of a Markov matrix: rows are the context, columns the next class.

    Works for any order (``calculate_markov_transition_matrix``); with more than ``max_rows``
    contexts only the first are drawn, so pass a filtered matrix for high orders.
    """
    shown = matrix.iloc[:max_rows]
    labels = [
        " | ".join(map(str, key)) if isinstance(key, tuple) else str(key) for key in shown.index
    ]
    fig = go.Figure(
        go.Heatmap(
            z=shown.to_numpy(),
            x=list(shown.columns),
            y=labels,
            colorscale="Blues",
            zmin=0,
            zmax=1,
            text=np.round(shown.to_numpy() * 100).astype(int),
            texttemplate="%{text}",
            hovertemplate="after %{y}<br>next %{x}: %{z:.1%}<extra></extra>",
            colorbar={"title": "probability"},
        )
    )
    fig.update_yaxes(autorange="reversed", title="previous pitch(es), oldest first")
    fig.update_xaxes(title="next pitch")
    subtitle = f"{len(matrix)} contexts" + (
        f", first {max_rows} shown" if len(matrix) > max_rows else ""
    )
    return base_layout(fig, title, subtitle)


def plot_sequence_frequency(
    frequency: pd.DataFrame, title: str = "Most common pitch sequences", top: int = 20
) -> go.Figure:
    """Bars of the most common sequences, coloured by lift over chance (``analyze_pitch_sequence_frequency``)."""
    shown = frequency.head(top).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=shown["count"],
            y=shown["sequence"],
            orientation="h",
            marker={
                "color": shown["lift"],
                "colorscale": "RdBu",
                "cmid": 1.0,
                "colorbar": {"title": "lift"},
                "opacity": np.where(shown["low_sample"], LOW_SAMPLE_OPACITY, 1.0).tolist(),
            },
            customdata=np.column_stack([shown["lift"], shown["pitchers"]]),
            hovertemplate="%{y}: %{x:,} pitches<br>lift %{customdata[0]:.2f}, "
            "%{customdata[1]} pitchers<extra></extra>",
        )
    )
    fig.update_xaxes(title="pitches")
    return base_layout(fig, title, "lift > 1: thrown more than the pitch mix alone would give")


def plot_sequence_effectiveness(
    table: pd.DataFrame,
    rate: str = "csw_rate",
    title: str | None = None,
    top: int = 15,
) -> go.Figure:
    """Residual effect of each sequence on ``rate`` with a 95% interval (``evaluate_sequence_effectiveness``).

    The ``top`` sequences by size are drawn, sorted by effect; those with a Benjamini-Hochberg
    q-value under 0.05 are solid, the rest hollow, low-sample faded.
    """
    shown = table.head(top).sort_values(f"{rate}_excess_ipw")
    effect, se = shown[f"{rate}_excess_ipw"], shown[f"{rate}_se"]
    significant = shown[f"{rate}_q"] < 0.05
    fig = go.Figure(
        go.Scatter(
            x=effect,
            y=shown["sequence"],
            mode="markers",
            error_x={"type": "data", "array": (1.96 * se).tolist(), "thickness": 1.5},
            marker={
                "size": 9,
                "color": np.where(significant, "#0072B2", "white"),
                "line": {"color": "#0072B2", "width": 1.5},
                "opacity": np.where(shown["low_sample"], LOW_SAMPLE_OPACITY, 1.0).tolist(),
            },
            customdata=np.column_stack([shown["pitches"], shown[f"{rate}_q"]]),
            hovertemplate="%{y}: %{x:+.3f}<br>%{customdata[0]:,} pitches, q=%{customdata[1]:.3f}"
            "<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#888888", line_dash="dot")
    fig.update_xaxes(title=f"{rate}: actual minus expected for the pitch itself")
    return base_layout(
        fig,
        title or f"Sequence effect on {rate}",
        "solid: q < 0.05 across all sequences tested; an association, not a cause",
    )


def plot_usage_by_count(usage: pd.DataFrame, title: str = "Pitch usage by count") -> go.Figure:
    """Stacked class shares for each row of a ``usage_table`` (first column after ``pitches`` onward)."""
    index = usage.columns[0]
    fig = go.Figure()
    for name in PITCH_CLASSES:
        if name in usage.columns and usage[name].sum() > 0:
            fig.add_bar(
                name=name, x=usage[index].astype(str), y=usage[name], marker_color=_color(name)
            )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="share of pitches", tickformat=".0%")
    fig.update_xaxes(title=str(index))
    return base_layout(fig, title)


def plot_pitch_sequence(
    plate_appearance: pd.DataFrame, zone: StrikeZone | None = None, title: str | None = None
) -> go.Figure:
    """One plate appearance's pitches in order on the zone: numbered, joined, coloured by class."""
    frame = plate_appearance.sort_values("pitch_number").dropna(
        subset=["cur_plate_x", "cur_plate_z"]
    )
    fig = go.Figure()
    add_strike_zone(fig, zone)
    fig.add_trace(
        go.Scatter(
            x=frame["cur_plate_x"],
            y=frame["cur_plate_z"],
            mode="lines",
            line={"color": "#BBBBBB", "dash": "dot"},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    for name, group in frame.groupby("cur_class"):
        fig.add_trace(
            go.Scatter(
                x=group["cur_plate_x"],
                y=group["cur_plate_z"],
                mode="markers+text",
                name=str(name),
                text=group["pitch_in_seq"].astype(str),
                textposition="middle center",
                textfont={"color": "white", "size": 11},
                marker={"size": 24, "color": _color(str(name))},
                customdata=np.column_stack([group["cur_speed"], group["cur_result"]]),
                hovertemplate="pitch %{text}: %{customdata[0]:.1f} mph, %{customdata[1]}<extra></extra>",
            )
        )
    return base_layout(fig, title or "Pitch sequence", "numbered in order, catcher's view")


def location_density(pitches: pd.DataFrame, bins: int = 24) -> pd.DataFrame:
    """Share of pitches in each plate cell: columns ``x``, ``z`` (cell centres), ``share``, ``n``."""
    frame = pitches.dropna(subset=["cur_plate_x", "cur_plate_z"])
    counts, x_edges, z_edges = np.histogram2d(
        frame["cur_plate_x"], frame["cur_plate_z"], bins=bins, range=[PLOT_X_RANGE, PLOT_Z_RANGE]
    )
    x = (x_edges[:-1] + x_edges[1:]) / 2
    z = (z_edges[:-1] + z_edges[1:]) / 2
    grid = pd.DataFrame(
        [(xi, zj, counts[i, j]) for i, xi in enumerate(x) for j, zj in enumerate(z)],
        columns=["x", "z", "n"],
    )
    total = grid["n"].sum()
    grid["share"] = grid["n"] / total if total else 0.0
    return grid


def plot_pitch_location_by_sequence(
    pitches: pd.DataFrame,
    mask: Column,
    label: str,
    zone: StrikeZone | None = None,
    bins: int = 24,
    relative: bool = True,
    title: str | None = None,
) -> go.Figure:
    """Where the pitch goes after a sequence (``mask`` rows) against all of ``pitches``.

    With ``relative`` the map shows the sequence's share of pitches in a cell minus the share of
    all pitches (red: thrown there more often after the sequence); otherwise the raw share.
    """
    chosen = location_density(pitches[mask], bins)
    if relative:
        value = chosen["share"] - location_density(pitches, bins)["share"]
        scale, mid = "RdBu_r", 0.0
    else:
        value, scale, mid = chosen["share"], "YlOrRd", None
    table = pd.DataFrame({"x": chosen["x"], "z": chosen["z"], "v": value}).pivot(
        index="z", columns="x", values="v"
    )
    fig = go.Figure(
        go.Heatmap(
            x=table.columns,
            y=table.index,
            z=table.to_numpy(),
            colorscale=scale,
            zmid=mid,
            colorbar={"title": "share diff" if relative else "share"},
        )
    )
    add_strike_zone(fig, zone)
    return base_layout(
        fig, title or f"Location after {label}", f"{int(mask.sum()):,} pitches, catcher's view"
    )


def plot_pitch_location_comparison(
    pitches: pd.DataFrame,
    class_a: str,
    class_b: str,
    zone: StrikeZone | None = None,
    bins: int = 24,
) -> go.Figure:
    """Side-by-side location densities of two pitch classes."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=(class_a, class_b), shared_yaxes=True)
    for column, name in enumerate((class_a, class_b), start=1):
        grid = location_density(pitches[pitches["cur_class"] == name], bins)
        table = grid.pivot(index="z", columns="x", values="share")
        fig.add_trace(
            go.Heatmap(
                x=table.columns,
                y=table.index,
                z=table.to_numpy(),
                colorscale="YlOrRd",
                showscale=column == 2,
                colorbar={"title": "share"},
            ),
            row=1,
            col=column,
        )
    for shape in add_strike_zone(go.Figure(), zone, show_plate=False).layout.shapes:
        for column in (1, 2):
            fig.add_shape(shape, row=1, col=column)
    return base_layout(fig, f"Location: {class_a} vs {class_b}", "catcher's view")


def plot_hitter_vulnerability(
    table: pd.DataFrame,
    group: str,
    rate: str = "whiff_per_swing",
    title: str | None = None,
) -> go.Figure:
    """A hitter's shrunk rate by group beside the league's (``analyze_hitter_sequence_vulnerabilities``)."""
    fig = go.Figure()
    labels = table[group].astype(str)
    fig.add_bar(
        name="hitter (shrunk)",
        x=labels,
        y=table[f"{rate}_shrunk"],
        marker_color="#0072B2",
        opacity=0.9,
    )
    if f"{rate}_league" in table.columns:
        fig.add_bar(name="league", x=labels, y=table[f"{rate}_league"], marker_color="#BBBBBB")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title=rate, tickformat=".0%")
    return base_layout(
        fig, title or f"{rate} by {group}", "low-sample groups are noisy: see `pitches`"
    )


def plot_next_pitch_calibration(
    calibration: pd.DataFrame, title: str = "Next-pitch calibration"
) -> go.Figure:
    """Reliability curves, one line per class (``calibration_table``): on the diagonal is calibrated."""
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"color": "#888888", "dash": "dot"})
    for name in PITCH_CLASSES:
        part = calibration[(calibration["pitch_class"] == name) & (calibration["rows"] >= 200)]
        if len(part):
            fig.add_trace(
                go.Scatter(
                    x=part["mean_predicted"],
                    y=part["observed"],
                    mode="lines+markers",
                    name=name,
                    line={"color": _color(name)},
                )
            )
    fig.update_xaxes(title="predicted probability", range=[0, 1])
    fig.update_yaxes(title="observed frequency", range=[0, 1])
    return base_layout(fig, title, "bins with fewer than 200 pitches omitted")


def plot_confusion(
    confusion: pd.DataFrame, title: str = "Next-pitch confusion matrix"
) -> go.Figure:
    """True class (rows) against the most probable class (columns), as shares of each true class."""
    shares = confusion.div(confusion.sum(axis=1).replace(0, np.nan), axis=0)
    fig = go.Figure(
        go.Heatmap(
            z=shares.to_numpy(),
            x=list(shares.columns),
            y=list(shares.index),
            colorscale="Blues",
            zmin=0,
            zmax=1,
            text=np.round(shares.fillna(0).to_numpy() * 100).astype(int),
            texttemplate="%{text}",
            colorbar={"title": "share of true class"},
        )
    )
    fig.update_yaxes(autorange="reversed", title="true class")
    fig.update_xaxes(title="predicted class")
    return base_layout(fig, title)


def plot_usage_trend(usage: pd.DataFrame, title: str = "Pitch usage by season") -> go.Figure:
    """Class shares over seasons from a ``usage_table`` grouped by season."""
    fig = go.Figure()
    for name in PITCH_CLASSES:
        if name in usage.columns and usage[name].sum() > 0:
            fig.add_trace(
                go.Scatter(
                    x=usage["season"],
                    y=usage[name],
                    mode="lines+markers",
                    name=name,
                    line={"color": _color(name)},
                )
            )
    fig.update_yaxes(title="share of pitches", tickformat=".0%")
    fig.update_xaxes(title="season", dtick=1)
    return base_layout(fig, title)


def plot_model_comparison(
    summary: pd.DataFrame, metric: str = "log_loss", title: str | None = None
) -> go.Figure:
    """Bars of one metric per model (``summary_by_model``), best first (lower is better)."""
    ordered = summary.sort_values(metric)
    fig = go.Figure(
        go.Bar(
            x=ordered[metric], y=ordered.index.astype(str), orientation="h", marker_color="#0072B2"
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(
        title=metric, range=[ordered[metric].min() * 0.95, ordered[metric].max() * 1.01]
    )
    return base_layout(fig, title or f"Next-pitch {metric} by model", "lower is better")


def plot_features_importance(
    importance: Column, top: int = 25, title: str = "Feature importance"
) -> go.Figure:
    """Horizontal bars of the ``top`` importances."""
    shown = importance.sort_values().tail(top)
    fig = go.Figure(
        go.Bar(x=shown.to_numpy(), y=list(shown.index), orientation="h", marker_color="#0072B2")
    )
    return base_layout(fig, title)


__all__: Sequence[str] = [
    "location_density",
    "plot_confusion",
    "plot_features_importance",
    "plot_hitter_vulnerability",
    "plot_model_comparison",
    "plot_next_pitch_calibration",
    "plot_pitch_location_by_sequence",
    "plot_pitch_location_comparison",
    "plot_pitch_sequence",
    "plot_pitch_transition_heatmap",
    "plot_sequence_effectiveness",
    "plot_sequence_frequency",
    "plot_sequence_rate_difference",
    "plot_usage_by_count",
    "plot_usage_trend",
]


def plot_sequence_rate_difference(
    table: pd.DataFrame, rate: str = "csw_rate", top: int = 10, title: str | None = None
) -> go.Figure:
    """Best and worst sequences by shrunk difference from the same pitch class's rate.

    ``table`` is :func:`src.sequencing.outcomes.evaluate_pitch_sequences` output.
    """
    column = f"{rate}_shrunk_diff"
    ranked = table.sort_values(column)
    shown = pd.concat([ranked.head(top), ranked.tail(top)]).drop_duplicates("sequence")
    colors = np.where(shown[column] >= 0, "#0072B2", "#D55E00")
    fig = go.Figure(
        go.Bar(
            x=shown[column],
            y=shown["sequence"],
            orientation="h",
            marker={
                "color": colors,
                "opacity": np.where(shown["low_sample"], LOW_SAMPLE_OPACITY, 1.0).tolist(),
            },
            customdata=np.column_stack([shown["pitches"], shown[f"{rate}_q"]]),
            hovertemplate="%{y}: %{x:+.3f}<br>%{customdata[0]:,} pitches, q=%{customdata[1]:.3f}"
            "<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title=f"{rate}, shrunk difference from the same pitch after anything")
    return base_layout(fig, title or f"Sequence effect on {rate}", "small samples pulled toward 0")
