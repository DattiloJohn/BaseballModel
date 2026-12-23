"""Charts of how well the next-pitch model works and what the sequences do (Plotly).

In plain words: draws how well the computer guesses the next pitch.

Each function takes the small table built by :mod:`src.sequencing.chart_data` (or by the
analytics library) and returns a figure in the library's look (:mod:`.theme`). The ten charts:

1. :func:`plot_predictability_by_pitcher` 2. :func:`plot_predictability_by_count`
3. :func:`plot_ablation_waterfall` 4. :func:`plot_at_bat_predictions`
5. :func:`plot_season_drift` 6. :func:`plot_gain_by_pitch_number`
7. :func:`plot_pitcher_fingerprints` 8. :func:`plot_sequence_volcano`
9. :func:`plot_tunnel_plane` 10. :func:`plot_top_k_curve`

"Gain" always means the trailing-mix baseline's log loss minus the model's, so higher is better.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analysis.charts.theme import PITCH_COLORS, base_layout
from src.sequencing.pitch_types import PITCH_CLASSES

CLASS_COLORS: Final[dict[str, str]] = {**PITCH_COLORS, "OTHER": "#999999"}
MODEL_COLOR: Final[str] = "#0072B2"
BASELINE_COLOR: Final[str] = "#999999"
GAIN_COLOR: Final[str] = "#009E73"
LOSS_COLOR: Final[str] = "#D55E00"
SIGNIFICANCE: Final[float] = 0.05


def _color(name: str) -> str:
    return CLASS_COLORS.get(name, "#999999")


# ---------------------------------------------------------------------------
# 1 and 2: where the model is predictable
# ---------------------------------------------------------------------------
def plot_predictability_by_pitcher(
    by_pitcher: pd.DataFrame,
    names: Mapping[int, str],
    top: int = 12,
    title: str = "Next-pitch log loss by pitcher: model against his own trailing mix",
) -> go.Figure:
    """Dumbbell chart: each pitcher's log loss under the trailing mix and under the model.

    Draws the ``top`` pitchers with the largest gain and the ``top`` with the smallest
    (``scores_by_pitcher``). A long line is a pitcher whose context (count, earlier pitches,
    today's mix) tells the model much more than his average does.
    """
    ranked = by_pitcher.sort_values("gain", ascending=False)
    shown = pd.concat([ranked.head(top), ranked.tail(top)]).drop_duplicates("pitcher")
    shown = shown.sort_values("gain")
    labels = [names.get(int(pitcher), str(pitcher)) for pitcher in shown["pitcher"]]
    fig = go.Figure()
    for baseline, model, label in zip(shown["baseline"], shown["model"], labels, strict=True):
        fig.add_trace(
            go.Scatter(
                x=[model, baseline], y=[label, label], mode="lines", showlegend=False,
                line={"color": "#CCCCCC", "width": 2}, hoverinfo="skip",
            )
        )  # fmt: skip
    for column, name, color in (
        ("baseline", "trailing 40-game mix", BASELINE_COLOR),
        ("model", "model", MODEL_COLOR),
    ):
        fig.add_trace(
            go.Scatter(
                x=shown[column], y=labels, mode="markers", name=name,
                marker={"color": color, "size": 10},
                customdata=shown["pitches"],
                hovertemplate="%{y}: %{x:.3f}<br>%{customdata:,} pitches<extra></extra>",
            )
        )  # fmt: skip
    fig.update_xaxes(title="log loss (lower is better)")
    return base_layout(
        fig, title, f"{top} pitchers with the largest and {top} with the smallest gain; 2022-2026"
    )


def plot_predictability_by_count(
    by_count: pd.DataFrame, title: str = "Where the next pitch is predictable: by count"
) -> go.Figure:
    """Two heat maps over the 12 counts: the model's log loss, and its gain over the trailing mix."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.16,
        subplot_titles=("model log loss (darker is harder)", "gain over trailing mix"),
    )  # fmt: skip
    for column, colorscale, position in (("model", "Blues", 1), ("gain", "Greens", 2)):
        grid = by_count.pivot(index="balls", columns="strikes", values=column)
        fig.add_trace(
            go.Heatmap(
                z=grid.to_numpy(), x=[f"{s} strikes" for s in grid.columns],
                y=[f"{b} balls" for b in grid.index], colorscale=colorscale,
                texttemplate="%{z:.3f}",
                colorbar={"x": 0.43 if position == 1 else 1.0, "len": 0.85, "thickness": 12},
                hovertemplate="%{y}, %{x}: %{z:.3f}<extra></extra>",
            ),
            row=1, col=position,
        )  # fmt: skip
    fig.update_yaxes(autorange="reversed")
    base_layout(fig, title, "log loss over 2022-2026; the 3-ball counts have few pitches")
    return fig.update_layout(margin={"t": 110})


# ---------------------------------------------------------------------------
# 3: what each feature family adds
# ---------------------------------------------------------------------------
def plot_ablation_waterfall(
    steps: pd.DataFrame, title: str = "What each family of inputs adds to the next-pitch model"
) -> go.Figure:
    """Waterfall of log loss as input blocks are added (``ablation_steps``): falling is better."""
    start = float(steps["log_loss"].iloc[0])
    end = float(steps["log_loss"].iloc[-1])
    deltas = [float(d) for d in steps["delta"].iloc[1:]]
    fig = go.Figure(
        go.Waterfall(
            x=[*steps["label"], "All inputs"],
            y=[start, *deltas, end],
            measure=["absolute", *["relative"] * len(deltas), "total"],
            text=[f"{start:.3f}", *[f"{d:+.3f}" for d in deltas], f"{end:.3f}"],
            textposition="outside",
            decreasing={"marker": {"color": GAIN_COLOR}},
            increasing={"marker": {"color": LOSS_COLOR}},
            totals={"marker": {"color": MODEL_COLOR}},
            connector={"line": {"color": "#BBBBBB"}},
        )
    )  # fmt: skip
    fig.update_yaxes(
        title="log loss, selection seasons 2017-2021 (lower is better)",
        range=[end - 0.12, start + 0.08],
    )
    fig.update_xaxes(tickangle=-20)
    return base_layout(
        fig, title, "LightGBM, blocks added one at a time; the axis does not start at zero"
    )


# ---------------------------------------------------------------------------
# 4: one at-bat
# ---------------------------------------------------------------------------
def plot_at_bat_predictions(
    table: pd.DataFrame, title: str = "What the model expected, pitch by pitch"
) -> go.Figure:
    """Stacked bars of the nine class probabilities at each pitch of one at-bat (``at_bat_predictions``).

    A marker over each bar names the pitch actually thrown, so a surprise (a low bar under the
    marker) is easy to see.
    """
    fig = go.Figure()
    numbers = table["pitch_number"].astype(str)
    for name in PITCH_CLASSES:
        fig.add_trace(
            go.Bar(
                x=numbers, y=table[f"p_{name.lower()}"], name=name,
                marker={"color": _color(name)},
                hovertemplate=f"{name}: " + "%{y:.0%}<extra></extra>",
            )
        )  # fmt: skip
    fig.add_trace(
        go.Scatter(
            x=numbers, y=[1.07] * len(table), mode="text", text=table["thrown"],
            textfont={"size": 15}, showlegend=False, hoverinfo="skip",
        )
    )  # fmt: skip
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="pitch number in the at-bat (thrown pitch above each bar)")
    fig.update_yaxes(title="probability", range=[0, 1.15], tickformat=".0%")
    return base_layout(fig, title)


# ---------------------------------------------------------------------------
# 5 and 6: over time and over the at-bat
# ---------------------------------------------------------------------------
def plot_season_drift(
    scores: pd.DataFrame,
    events: Mapping[int, str] | None = None,
    title: str = "Log loss by season: the model and the trailing mix",
) -> go.Figure:
    """Lines of log loss by season (``season_scores``); selection seasons solid, later dashed.

    ``events`` maps a season to a note drawn as a vertical marker (for example the sweeper's
    reclassification in 2023 or the plate and zone change of 2026).
    """
    fig = go.Figure()
    styles = {
        "lightgbm": ("model", MODEL_COLOR),
        "rolling_pitcher": ("trailing 40-game mix", BASELINE_COLOR),
        "rolling_pitcher_side": ("trailing mix by batter side", "#CC79A7"),
    }
    for model, (label, color) in styles.items():
        part = scores[scores["model"] == model].sort_values("season")
        if part.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=part["season"], y=part["log_loss"], mode="lines+markers", name=label,
                line={"color": color}, marker={"symbol": np.where(
                    part["period"] == "selection", "circle", "diamond").tolist()},
                hovertemplate="%{x}: %{y:.3f}<extra></extra>",
            )
        )  # fmt: skip
    for season, note in (events or {}).items():
        fig.add_vline(x=season, line_dash="dot", line_color="#888888")
        fig.add_annotation(
            x=season, y=1.0, yref="paper", text=note, showarrow=False, xanchor="left",
            font={"size": 11, "color": "#666666"},
        )  # fmt: skip
    fig.update_xaxes(title="season (2020 is not in the data)", dtick=1, range=[2016.6, 2026.8])
    fig.update_yaxes(title="log loss (lower is better)")
    return base_layout(fig, title, "circles: selection seasons; diamonds: confirmation seasons")


def plot_gain_by_pitch_number(
    table: pd.DataFrame, title: str = "How much the model gains as the at-bat goes on"
) -> go.Figure:
    """Bars of the mean log-loss gain over the trailing mix by pitch number, with 95% intervals."""
    labels = [
        f"{int(number)}+" if index == len(table) - 1 and len(table) > 1 else str(int(number))
        for index, number in enumerate(table["pitch_number"])
    ]
    fig = go.Figure(
        go.Bar(
            x=labels, y=table["gain"], marker={"color": GAIN_COLOR},
            error_y={"type": "data", "array": (table["high"] - table["gain"]).tolist(),
                     "color": "#555555"},
            customdata=table["pitches"],
            hovertemplate="pitch %{x}: %{y:+.3f}<br>%{customdata:,} pitches<extra></extra>",
        )
    )  # fmt: skip
    fig.update_xaxes(title="pitch number in the plate appearance")
    fig.update_yaxes(title="gain in log loss over the trailing mix")
    return base_layout(fig, title, "pitch 9+ pools every later pitch; bars show 95% intervals")


# ---------------------------------------------------------------------------
# 7: a pitcher's habits
# ---------------------------------------------------------------------------
def plot_pitcher_fingerprints(
    tables: Mapping[str, pd.DataFrame],
    columns: int = 3,
    title: str = "Pitcher fingerprints: the next pitch after each pitch",
) -> go.Figure:
    """Small multiples of each pitcher's raw transition shares (``pitcher_transition_table``).

    One panel per pitcher; rows are the previous pitch, columns the next, cells the share of that
    row. Empty cells are rows too small to trust.
    """
    names = list(tables)
    rows = -(-len(names) // columns)
    fig = make_subplots(rows=rows, cols=columns, subplot_titles=names, vertical_spacing=0.12)
    for index, name in enumerate(names):
        grid = tables[name]
        fig.add_trace(
            go.Heatmap(
                z=grid.to_numpy(), x=list(grid.columns), y=list(grid.index), colorscale="Blues",
                zmin=0, zmax=1, showscale=index == 0,
                text=np.where(np.isnan(grid.to_numpy()), "", np.round(grid.to_numpy() * 100)),
                texttemplate="%{text:.0f}",
                hovertemplate="after %{y}, next %{x}: %{z:.0%}<extra></extra>",
            ),
            row=index // columns + 1, col=index % columns + 1,
        )  # fmt: skip
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=330 * rows)
    base_layout(fig, title, "rows: previous pitch; columns: next pitch; share of the row")
    return fig.update_layout(margin={"t": 100})


# ---------------------------------------------------------------------------
# 8: which sequences are real
# ---------------------------------------------------------------------------
def plot_sequence_volcano(
    table: pd.DataFrame,
    rate: str = "csw_rate",
    label_top: int = 8,
    title: str | None = None,
) -> go.Figure:
    """Effect of each sequence on ``rate`` against its sample size, coloured by significance.

    Uses the columns ``<rate>_excess_ipw`` and ``<rate>_q`` of ``evaluate_sequence_effectiveness``.
    The ``label_top`` largest effects among the significant sequences are named. Small samples
    scatter widely around zero; a real effect stays away from it as the sample grows.
    """
    effect = table[f"{rate}_excess_ipw"] * 100
    significant = table[f"{rate}_q"] < SIGNIFICANCE
    fig = go.Figure()
    for flag, name, color in ((False, "q >= 0.05", "#BBBBBB"), (True, "q < 0.05", MODEL_COLOR)):
        mask = significant == flag
        fig.add_trace(
            go.Scatter(
                x=table.loc[mask, "pitches"], y=effect[mask], mode="markers", name=name,
                marker={"color": color, "size": 8, "opacity": 0.85},
                customdata=table.loc[mask, "sequence"],
                hovertemplate="%{customdata}: %{y:+.1f} points<br>%{x:,} pitches<extra></extra>",
            )
        )  # fmt: skip
    top = table[significant].assign(effect=effect[significant]).copy()
    top = top.reindex(top["effect"].abs().sort_values(ascending=False).index).head(label_top)
    fig.add_trace(
        go.Scatter(
            x=top["pitches"], y=top["effect"], mode="text", text=top["sequence"],
            textposition="top center", showlegend=False, hoverinfo="skip",
        )
    )  # fmt: skip
    fig.add_hline(y=0, line_color="#888888", line_dash="dot")
    fig.update_xaxes(title="pitches thrown after the sequence", type="log")
    fig.update_yaxes(title=f"{rate}: points above what the pitch itself earns")
    return base_layout(
        fig,
        title or f"Which sequences really change {rate}",
        "an association, not a cause: pitchers choose their sequences",
    )


# ---------------------------------------------------------------------------
# 9: the tunnel plane
# ---------------------------------------------------------------------------
def plot_tunnel_plane(
    grid: pd.DataFrame, title: str = "Whiff rate by release separation and plate separation"
) -> go.Figure:
    """Heat map of whiffs per swing on release separation (x) against plate separation (y).

    ``grid`` is :func:`src.sequencing.chart_data.tunnel_grid`. Tunneling would put a high whiff
    rate where the pair starts alike (small release separation) and ends apart (large plate
    separation), beyond what the plate separation alone gives.
    """
    release = sorted(grid["release_bin"].unique())
    plate = sorted(grid["plate_bin"].unique())
    z = grid.pivot(index="plate_bin", columns="release_bin", values="whiff_rate").reindex(
        index=plate, columns=release
    )
    fig = go.Figure(
        go.Heatmap(
            z=z.to_numpy(), x=[f"{r:.2f}" for r in release], y=[f"{p:.1f}" for p in plate],
            colorscale="Oranges", colorbar={"title": "whiffs per swing", "tickformat": ".0%"},
            hovertemplate="release %{x} ft, plate %{y} ft: %{z:.1%}<extra></extra>",
        )
    )  # fmt: skip
    fig.update_xaxes(title="separation at release (ft), bin midpoint")
    fig.update_yaxes(title="separation at the plate (ft), bin midpoint")
    return base_layout(
        fig,
        title,
        "a trajectory fit, not what the hitter sees; the gradient runs along the plate axis",
    )


# ---------------------------------------------------------------------------
# 10: top-k accuracy
# ---------------------------------------------------------------------------
def plot_top_k_curve(
    curve: pd.DataFrame, title: str = "How often the pitch is among the model's top guesses"
) -> go.Figure:
    """Share of pitches whose true class is among the ``k`` most probable, model against baseline."""
    fig = go.Figure()
    for column, name, color in (
        ("baseline", "trailing 40-game mix", BASELINE_COLOR),
        ("model", "model", MODEL_COLOR),
    ):
        fig.add_trace(
            go.Scatter(
                x=curve["k"], y=curve[column], mode="lines+markers", name=name,
                line={"color": color},
                hovertemplate="top %{x}: %{y:.1%}<extra></extra>",
            )
        )  # fmt: skip
    fig.update_xaxes(title="number of guesses allowed (k)", dtick=1)
    fig.update_yaxes(title="share of pitches covered", tickformat=".0%", range=[0, 1.02])
    return base_layout(fig, title, "nine pitch classes: k = 9 always covers the pitch")
