"""A baseball field in feet, with configurable outfield fence.

In plain words: draws the baseball field that batted balls are plotted on.

Coordinates: home plate's back point is the origin, ``x`` runs toward right field and ``y``
toward center field, as seen from behind the plate. This is the frame of
:func:`src.analysis.metrics.batted_ball.spray_feet`, so a batted ball plots as it was hit.

The infield is the regulation diamond (90-foot bases, the mound 60.5 feet out). The outfield fence is
drawn from five distances you supply, left line to right line, joined smoothly (monotone
interpolation in the angle from the center-field line): **it is a smooth sketch of the fence, not
a survey**. :data:`GENERIC_PARK` is no real park.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_validator
from scipy.interpolate import PchipInterpolator

from src.analysis.charts.theme import LINE_COLOR, base_layout

BASE_DISTANCE_FT: Final[float] = 90.0
MOUND_DISTANCE_FT: Final[float] = 60.5
INFIELD_DIRT_RADIUS_FT: Final[float] = 95.0
"""Radius of the dirt arc around the mound's center, in feet."""
FOUL_LINE_ANGLE_DEG: Final[float] = 45.0
FENCE_ANGLES_DEG: Final[tuple[float, ...]] = (-45.0, -22.5, 0.0, 22.5, 45.0)
HALF_PLATE_FT: Final[float] = 8.5 / 12
FLOAT_ARRAY = NDArray[np.float64]


class ParkDimensions(BaseModel):
    """Fence distances in feet at five angles: left line, left-center, center, right-center, right line."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    left_line_ft: float
    left_center_ft: float
    center_ft: float
    right_center_ft: float
    right_line_ft: float
    warning_track_ft: float = 15.0

    @field_validator(
        "left_line_ft", "left_center_ft", "center_ft", "right_center_ft", "right_line_ft"
    )
    @classmethod
    def _plausible_distance(cls, value: float) -> float:
        if not 250.0 <= value <= 500.0:
            raise ValueError(f"fence distance {value} ft is outside 250-500 ft")
        return value

    @property
    def distances_ft(self) -> tuple[float, ...]:
        """The five distances, left line first."""
        return (
            self.left_line_ft,
            self.left_center_ft,
            self.center_ft,
            self.right_center_ft,
            self.right_line_ft,
        )


GENERIC_PARK: Final[ParkDimensions] = ParkDimensions(
    name="Generic park (not a real park)",
    left_line_ft=330.0,
    left_center_ft=375.0,
    center_ft=400.0,
    right_center_ft=375.0,
    right_line_ft=330.0,
)


def landing_angle_deg(x_ft: FLOAT_ARRAY, y_ft: FLOAT_ARRAY) -> FLOAT_ARRAY:
    """Angle from the center-field line: negative toward left field, positive toward right."""
    return np.asarray(np.degrees(np.arctan2(x_ft, y_ft)), dtype="float64")


def is_fair(x_ft: FLOAT_ARRAY, y_ft: FLOAT_ARRAY) -> NDArray[np.bool_]:
    """Whether landing spots are between the foul lines (on a line counts as fair)."""
    return np.asarray(y_ft >= np.abs(x_ft) - 1e-9)


def fence_distance_ft(park: ParkDimensions, angle_deg: FLOAT_ARRAY) -> FLOAT_ARRAY:
    """Fence distance at each angle between the foul lines; NaN for an angle in foul territory."""
    curve = PchipInterpolator(FENCE_ANGLES_DEG, park.distances_ft)
    angle = np.asarray(angle_deg, dtype="float64")
    distance = np.asarray(curve(np.clip(angle, -FOUL_LINE_ANGLE_DEG, FOUL_LINE_ANGLE_DEG)))
    return np.where(np.abs(angle) <= FOUL_LINE_ANGLE_DEG + 1e-9, distance, np.nan)


def beyond_fence(park: ParkDimensions, x_ft: FLOAT_ARRAY, y_ft: FLOAT_ARRAY) -> NDArray[np.bool_]:
    """Whether fair landing spots are at or past the fence (a home run, were the ball in the air)."""
    reach = np.hypot(x_ft, y_ft)
    limit = fence_distance_ft(park, landing_angle_deg(x_ft, y_ft))
    return np.asarray(is_fair(x_ft, y_ft) & (reach >= limit - 1e-9))


def fence_outline(
    park: ParkDimensions, points: int = 181, inset_ft: float = 0.0
) -> tuple[FLOAT_ARRAY, FLOAT_ARRAY]:
    """``x`` and ``y`` of the fence from the left foul line to the right, ``inset_ft`` inside it."""
    angle = np.linspace(-FOUL_LINE_ANGLE_DEG, FOUL_LINE_ANGLE_DEG, points, dtype="float64")
    radius = fence_distance_ft(park, angle) - inset_ft
    radians = np.radians(angle)
    return radius * np.sin(radians), radius * np.cos(radians)


def base_positions() -> dict[str, tuple[float, float]]:
    """Home, first, second and third base and the mound, in feet."""
    leg = BASE_DISTANCE_FT / np.sqrt(2)
    return {
        "home": (0.0, 0.0),
        "first": (float(leg), float(leg)),
        "second": (0.0, float(2 * leg)),
        "third": (float(-leg), float(leg)),
        "mound": (0.0, MOUND_DISTANCE_FT),
    }


def home_plate_outline() -> tuple[list[float], list[float]]:
    """The five corners of home plate (17 inches wide), closed, point toward the catcher."""
    front = 2 * HALF_PLATE_FT
    xs = [0.0, HALF_PLATE_FT, HALF_PLATE_FT, -HALF_PLATE_FT, -HALF_PLATE_FT, 0.0]
    ys = [0.0, HALF_PLATE_FT, front, front, HALF_PLATE_FT, 0.0]
    return xs, ys


def _infield_arc(points: int = 61) -> tuple[FLOAT_ARRAY, FLOAT_ARRAY]:
    """The outer edge of the infield dirt: a 95 ft arc about the mound, between the foul lines."""
    angles = np.linspace(np.radians(-67.0), np.radians(67.0), points)
    xs = INFIELD_DIRT_RADIUS_FT * np.sin(angles)
    ys = MOUND_DISTANCE_FT + INFIELD_DIRT_RADIUS_FT * np.cos(angles)
    keep = ys >= np.abs(xs)
    return xs[keep], ys[keep]


def field_traces(
    park: ParkDimensions = GENERIC_PARK, show_warning_track: bool = True
) -> list[go.Scatter]:
    """The field as non-interactive Plotly traces: fence, foul lines, infield, bases, plate, mound."""
    style = {"mode": "lines", "hoverinfo": "skip", "showlegend": False}
    traces: list[go.Scatter] = []
    fence_x, fence_y = fence_outline(park)
    edge = {"x": [0.0, fence_x[0]], "y": [0.0, fence_y[0]]}
    traces.append(go.Scatter(**edge, line={"color": LINE_COLOR, "width": 1.5}, **style))
    traces.append(
        go.Scatter(
            x=[0.0, fence_x[-1]],
            y=[0.0, fence_y[-1]],
            line={"color": LINE_COLOR, "width": 1.5},
            **style,
        )
    )
    traces.append(go.Scatter(x=fence_x, y=fence_y, line={"color": LINE_COLOR, "width": 3}, **style))
    if show_warning_track and park.warning_track_ft > 0:
        track_x, track_y = fence_outline(park, inset_ft=park.warning_track_ft)
        traces.append(
            go.Scatter(
                x=track_x, y=track_y, line={"color": "#B59B7A", "width": 1, "dash": "dot"}, **style
            )
        )
    arc_x, arc_y = _infield_arc()
    traces.append(go.Scatter(x=arc_x, y=arc_y, line={"color": "#B59B7A", "width": 1.5}, **style))
    bases = base_positions()
    path = [bases[k] for k in ("home", "first", "second", "third", "home")]
    traces.append(
        go.Scatter(
            x=[p[0] for p in path],
            y=[p[1] for p in path],
            line={"color": LINE_COLOR, "width": 1},
            **style,
        )
    )
    corners = [bases[k] for k in ("first", "second", "third")]
    traces.append(
        go.Scatter(
            x=[p[0] for p in corners],
            y=[p[1] for p in corners],
            mode="markers",
            hoverinfo="skip",
            showlegend=False,
            marker={
                "symbol": "square",
                "size": 8,
                "color": "white",
                "line": {"color": LINE_COLOR, "width": 1.5},
            },
        )
    )
    plate_x, plate_y = home_plate_outline()
    traces.append(
        go.Scatter(
            x=plate_x,
            y=plate_y,
            fill="toself",
            fillcolor="white",
            line={"color": LINE_COLOR, "width": 1.5},
            **style,
        )
    )
    mound = bases["mound"]
    traces.append(
        go.Scatter(
            x=[mound[0]],
            y=[mound[1]],
            mode="markers",
            hoverinfo="skip",
            showlegend=False,
            marker={"size": 9, "color": "#B59B7A", "line": {"color": LINE_COLOR, "width": 1}},
        )
    )
    return traces


def add_field(
    fig: go.Figure, park: ParkDimensions = GENERIC_PARK, show_warning_track: bool = True
) -> go.Figure:
    """Draw the field under whatever is on ``fig`` and fix the axes to equal feet."""
    existing = list(fig.data)
    fig.data = ()
    for trace in field_traces(park, show_warning_track):
        fig.add_trace(trace)
    for trace in existing:
        fig.add_trace(trace)
    reach = max(park.distances_ft) + 30
    fig.update_xaxes(range=[-reach, reach], showticklabels=False, title=None, showgrid=False)
    fig.update_yaxes(
        range=[-25, reach],
        scaleanchor="x",
        scaleratio=1,
        showticklabels=False,
        title=None,
        showgrid=False,
    )
    return fig


def empty_field(park: ParkDimensions = GENERIC_PARK, title: str | None = None) -> go.Figure:
    """A figure holding only the field."""
    fig = go.Figure()
    add_field(fig, park)
    return base_layout(fig, title or park.name)
