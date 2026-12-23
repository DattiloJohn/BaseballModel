"""The strike zone as the batter's pitch-location view, in feet.

In plain words: draws the strike zone seen from behind the plate.

``plate_x`` is feet from the middle of the plate as the catcher sees it (positive toward first
base); ``plate_z`` is height above the ground. The default view is the catcher's; ``view="pitcher"``
mirrors the x axis, the way a pitcher or the broadcast center-field camera sees the plate.

The zone is Statcast's: 0.83 feet either side of the middle (a 17-inch plate plus the radius of a
ball) and the batter's own ``sz_bot`` / ``sz_top`` for height, in thirds as zones 1-9. The
drawn home plate is schematic.
"""

from __future__ import annotations

from typing import Final, Literal, TypeAlias

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator

from src.analysis.analytics_schemas import Column, require_columns
from src.analysis.charts.theme import LINE_COLOR

View: TypeAlias = Literal["catcher", "pitcher"]
ZONE_HALF_WIDTH_FT: Final[float] = 0.83
"""Half the width of Statcast's zone: the 8.5-inch half plate plus a 1.45-inch ball radius."""
HOME_PLATE_HALF_WIDTH_FT: Final[float] = 8.5 / 12


class StrikeZone(BaseModel):
    """The zone for one batter (or the average batter), in feet."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    bottom_ft: float = 1.6
    top_ft: float = 3.4
    half_width_ft: float = ZONE_HALF_WIDTH_FT

    @model_validator(mode="after")
    def _top_above_bottom(self) -> StrikeZone:
        if not 0 < self.bottom_ft < self.top_ft:
            raise ValueError(f"need 0 < bottom < top, got {self.bottom_ft} and {self.top_ft}")
        return self

    def contains(
        self, plate_x: NDArray[np.float64], plate_z: NDArray[np.float64]
    ) -> NDArray[np.bool_]:
        """Whether locations are inside the zone's rectangle (its edge counts as inside)."""
        return np.asarray(
            (np.abs(plate_x) <= self.half_width_ft)
            & (plate_z >= self.bottom_ft)
            & (plate_z <= self.top_ft)
        )


def median_zone(pitches: pd.DataFrame) -> StrikeZone:
    """The zone of the median ``sz_bot`` / ``sz_top`` in ``pitches`` (the typical batter in them)."""
    require_columns(pitches, ["sz_bot", "sz_top"], "median_zone")
    bottoms, tops = pitches["sz_bot"].dropna(), pitches["sz_top"].dropna()
    if bottoms.empty or tops.empty:
        raise ValueError("no strike-zone heights in these pitches")
    return StrikeZone(bottom_ft=float(bottoms.median()), top_ft=float(tops.median()))


def view_x(plate_x: Column, view: View = "catcher") -> Column:
    """``plate_x`` as drawn: unchanged for the catcher's view, mirrored for the pitcher's."""
    if view not in ("catcher", "pitcher"):
        raise ValueError(f"view must be 'catcher' or 'pitcher', got {view!r}")
    return plate_x if view == "catcher" else -plate_x


def zone_shapes(zone: StrikeZone, show_thirds: bool = True) -> list[go.layout.Shape]:
    """The zone rectangle and, optionally, its nine cells as Plotly shapes."""
    shapes = [
        go.layout.Shape(
            type="rect",
            x0=-zone.half_width_ft,
            x1=zone.half_width_ft,
            y0=zone.bottom_ft,
            y1=zone.top_ft,
            line={"color": LINE_COLOR, "width": 2},
            layer="above",
        )
    ]
    if show_thirds:
        for fraction in (1 / 3, 2 / 3):
            x = -zone.half_width_ft + 2 * zone.half_width_ft * fraction
            y = zone.bottom_ft + (zone.top_ft - zone.bottom_ft) * fraction
            line = {"color": "#888888", "width": 1, "dash": "dot"}
            shapes.append(
                go.layout.Shape(
                    type="line", x0=x, x1=x, y0=zone.bottom_ft, y1=zone.top_ft, line=line
                )
            )
            shapes.append(
                go.layout.Shape(
                    type="line",
                    x0=-zone.half_width_ft,
                    x1=zone.half_width_ft,
                    y0=y,
                    y1=y,
                    line=line,
                )
            )
    return shapes


def add_strike_zone(
    fig: go.Figure,
    zone: StrikeZone | None = None,
    view: View = "catcher",
    show_thirds: bool = True,
    show_plate: bool = True,
) -> go.Figure:
    """Draw the zone (and a schematic home plate) on ``fig`` and set equal-feet axes."""
    zone = zone or StrikeZone()
    for shape in zone_shapes(zone, show_thirds):
        fig.add_shape(shape)
    if show_plate:
        half = HOME_PLATE_HALF_WIDTH_FT
        fig.add_trace(
            go.Scatter(
                x=[-half, half, half, 0, -half, -half],
                y=[0.9, 0.9, 0.75, 0.6, 0.75, 0.9],
                fill="toself",
                fillcolor="white",
                mode="lines",
                hoverinfo="skip",
                showlegend=False,
                line={"color": LINE_COLOR, "width": 1.5},
            )
        )
    fig.update_xaxes(range=[-2.0, 2.0], title="Horizontal location (ft, " + view + "'s view)")
    fig.update_yaxes(range=[0.4, 4.8], scaleanchor="x", scaleratio=1, title="Height (ft)")
    return fig
