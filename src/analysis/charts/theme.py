"""Shared look of the library's charts: palette, layout and honest handling of missing data.

In plain words: gives every chart the same colours and style.

Colours are the Okabe-Ito colour-blind-safe set. A pitch type or contact category always has the
same colour, in every chart.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import pandas as pd
import plotly.graph_objects as go

OKABE_ITO: Final[tuple[str, ...]] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#000000",
)
PITCH_COLORS: Final[dict[str, str]] = {
    "FF": "#D55E00",
    "SI": "#E69F00",
    "FC": "#CC79A7",
    "SL": "#0072B2",
    "ST": "#56B4E9",
    "SV": "#6A51A3",
    "CU": "#009E73",
    "KC": "#117733",
    "CS": "#88CCEE",
    "CH": "#B8860B",
    "FS": "#8C564B",
    "FO": "#A0522D",
    "SC": "#999933",
    "KN": "#7F7F7F",
    "EP": "#BBBBBB",
}
"""One colour per Statcast pitch type (fastballs warm, breaking balls cool, off-speed earthy)."""
QUALITY_COLORS: Final[dict[str, str]] = {
    "weak": "#B8B8B8",
    "topped": "#8C8C8C",
    "under": "#56B4E9",
    "flare_burner": "#009E73",
    "solid_contact": "#E69F00",
    "barrel": "#D55E00",
}
"""Contact categories, cold and grey for poor contact to orange-red for a barrel."""
GRID_COLOR: Final[str] = "#E6E6E6"
LINE_COLOR: Final[str] = "#444444"
FONT: Final[str] = "Helvetica, Arial, sans-serif"


def drop_unplottable(frame: pd.DataFrame, columns: Sequence[str]) -> tuple[pd.DataFrame, int]:
    """Rows with a value in every one of ``columns``, and how many rows were left out.

    A missing coordinate is never drawn at zero or at an edge: the row is dropped and the chart
    says so through :func:`note_dropped`.
    """
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"cannot plot: columns {missing} are missing")
    complete = frame.dropna(subset=list(columns))
    return complete, len(frame) - len(complete)


def base_layout(fig: go.Figure, title: str, subtitle: str | None = None) -> go.Figure:
    """Apply the library's layout: white background, light grid, readable fonts."""
    text = f"<b>{title}</b>" + (f"<br><sup>{subtitle}</sup>" if subtitle else "")
    fig.update_layout(
        title={"text": text, "x": 0.01, "xanchor": "left"},
        template="plotly_white",
        font={"family": FONT, "size": 13, "color": LINE_COLOR},
        margin={"l": 60, "r": 20, "t": 70, "b": 60},
        legend={"orientation": "v", "yanchor": "top", "y": 1, "xanchor": "left", "x": 1.01},
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False)
    return fig


def note_dropped(fig: go.Figure, shown: int, dropped: int, what: str = "points") -> go.Figure:
    """Footnote under the plot when rows could not be drawn, so a gap is never silent."""
    if dropped > 0:
        fig.add_annotation(
            text=f"{shown:,} {what} shown; {dropped:,} left out (missing values)",
            xref="paper",
            yref="paper",
            x=0,
            y=-0.14,
            showarrow=False,
            font={"size": 11, "color": "#777777"},
            xanchor="left",
        )
    return fig
