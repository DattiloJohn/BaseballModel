"""Reconstruct and animate pitches from Statcast's 9-parameter trajectory fit.

In plain words: draws a moving picture of a pitch, or a whole at-bat, from the flight that was
measured in the ballpark.

**What is measured and what is not.** For every tracked pitch Statcast publishes the release
point and a constant-acceleration fit of the flight (velocity ``vx0, vy0, vz0`` and acceleration
``ax, ay, az`` at y = 50 ft). The path drawn here is that fit evaluated between the release point
and the front of the plate: it is Statcast's *model of the measured flight*, not video, and it is
not extended past the plate. Nothing is invented: a pitch without the fit raises
:class:`MissingTrajectoryError` instead of getting a made-up path. The strike zone is the batter's
own ``sz_bot`` / ``sz_top`` for that pitch. A batter's body, the catcher and the umpire are not in
the public data and are not drawn.

Coordinates are feet. ``x`` is toward first base as the catcher sees it, ``y`` the distance from
the front of home plate (so a pitch starts near 54 ft and ends at 1.417 ft) and ``z`` the height.

Animations: :func:`animate_pitches` flies one or several pitches at once on a common clock (a
single pitch, a pitcher comparison, or a tunnel pair), :func:`animate_at_bat` shows a plate
appearance pitch by pitch. Both have play, pause, restart, speed buttons and a frame slider.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.typing import NDArray
from plotly.subplots import make_subplots

from src.analysis.analytics_schemas import require_columns
from src.analysis.charts.strike_zone import StrikeZone, zone_shapes
from src.analysis.charts.theme import LINE_COLOR, PITCH_COLORS, base_layout
from src.statcast.pitch_trajectory import PLATE_FRONT_FT, REFERENCE_PLANE_FT

TRAJECTORY_INPUTS: Final[tuple[str, ...]] = (
    "vx0",
    "vy0",
    "vz0",
    "ax",
    "ay",
    "az",
    "release_pos_x",
    "release_pos_y",
    "release_pos_z",
)
PITCH_NAMES: Final[dict[str, str]] = {
    "FF": "Four-seam fastball",
    "SI": "Sinker",
    "FC": "Cutter",
    "SL": "Slider",
    "ST": "Sweeper",
    "SV": "Slurve",
    "CU": "Curveball",
    "KC": "Knuckle curve",
    "CS": "Slow curve",
    "CH": "Changeup",
    "FS": "Splitter",
    "FO": "Forkball",
    "SC": "Screwball",
    "KN": "Knuckleball",
    "EP": "Eephus",
}
OUTCOMES: Final[dict[str, str]] = {
    "called_strike": "Called strike",
    "ball": "Ball",
    "blocked_ball": "Ball in the dirt",
    "swinging_strike": "Swing and miss",
    "swinging_strike_blocked": "Swing and miss (in the dirt)",
    "foul": "Foul ball",
    "foul_tip": "Foul tip",
    "foul_bunt": "Foul bunt",
    "missed_bunt": "Missed bunt",
    "hit_into_play": "Ball in play",
    "hit_by_pitch": "Hit by pitch",
    "intent_ball": "Intentional ball",
    "pitchout": "Pitchout",
    "automatic_ball": "Automatic ball",
    "automatic_strike": "Automatic strike",
}
SPEED_STEPS: Final[tuple[tuple[str, float], ...]] = (
    ("Real time", 1.0),
    ("0.25x", 0.25),
    ("0.1x", 0.1),
)
DEFAULT_SPEED: Final[float] = 0.25
MAX_AT_BAT_PITCHES: Final[int] = 20


class MissingTrajectoryError(ValueError):
    """A pitch has no trajectory fit (an untracked pitch): no path is made up for it."""


def _time_at_distance(
    vy0: float, ay: float, y_ft: float | NDArray[np.floating[Any]]
) -> NDArray[np.floating[Any]]:
    """Seconds from the reference plane (y = 50 ft) to each distance ``y_ft`` from the plate.

    The approaching root of ``y(t) = 50 + vy0 t + ay t^2 / 2``; negative for a release point
    in front of the reference plane (y above 50 ft).
    """
    squared = vy0 * vy0 - 2 * ay * (REFERENCE_PLANE_FT - np.asarray(y_ft, dtype="float64"))
    return np.asarray((-vy0 - np.sqrt(np.maximum(squared, 0.0))) / ay)


def _position_at_time(
    pitch: Mapping[str, Any], t: NDArray[np.floating[Any]]
) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
    """``x`` and ``z`` of the fit at ``t`` seconds from the reference plane."""
    t_release = _time_at_distance(
        float(pitch["vy0"]), float(pitch["ay"]), float(pitch["release_pos_y"])
    )

    def along(axis: str) -> NDArray[np.floating[Any]]:
        release, velocity, acceleration = (
            float(pitch[name]) for name in (f"release_pos_{axis}", f"v{axis}0", f"a{axis}")
        )
        # the fit's own start, at y = 50 ft
        start = release - velocity * t_release - acceleration * t_release**2 / 2
        return np.asarray(start + velocity * t + acceleration * t**2 / 2)

    return along("x"), along("z")


def position_at_distance(
    pitch: Mapping[str, Any], y_ft: float | NDArray[np.floating[Any]]
) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
    """``x`` and ``z`` in feet of a pitch (or an average pitch) at each distance from the plate."""
    _check_pitch(pitch)
    return _position_at_time(
        pitch, _time_at_distance(float(pitch["vy0"]), float(pitch["ay"]), y_ft)
    )


def _check_pitch(pitch: Mapping[str, Any]) -> None:
    missing = [name for name in TRAJECTORY_INPUTS if name not in pitch or pd.isna(pitch[name])]
    if missing:
        raise MissingTrajectoryError(
            f"no trajectory fit for this pitch (missing {missing}); a path is not invented"
        )


def pitch_path(pitch: Mapping[str, Any], points: int = 40) -> pd.DataFrame:
    """The measured-fit path of one pitch from release to the front of the plate.

    Args:
        pitch: A pitch row (or mapping) with :data:`TRAJECTORY_INPUTS`.
        points: Samples along the flight (at least 2), evenly spaced in time.

    Returns:
        ``t`` (seconds since release), ``x``, ``y`` (distance from the plate) and ``z`` in feet.
        The first row is the release point and the last is at ``y = PLATE_FRONT_FT``.

    Raises:
        MissingTrajectoryError: The pitch lacks the trajectory fit.
        ValueError: ``points`` is below 2.
    """
    if points < 2:
        raise ValueError(f"points must be at least 2, got {points}")
    _check_pitch(pitch)
    vy, ay = float(pitch["vy0"]), float(pitch["ay"])
    t_release = float(_time_at_distance(vy, ay, float(pitch["release_pos_y"])))
    t = np.linspace(t_release, float(_time_at_distance(vy, ay, PLATE_FRONT_FT)), points)
    x, z = _position_at_time(pitch, t)
    return pd.DataFrame(
        {"t": t - t_release, "x": x, "y": REFERENCE_PLANE_FT + vy * t + ay * t**2 / 2, "z": z}
    )


def pitch_label(pitch: Mapping[str, Any]) -> str:
    """``94.6 mph Four-seam fastball`` (with the spin rate when it is known)."""
    kind = PITCH_NAMES.get(str(pitch.get("pitch_type")), str(pitch.get("pitch_type") or "Pitch"))
    speed = pitch.get("release_speed")
    text = f"{float(speed):.1f} mph {kind}" if speed is not None and not pd.isna(speed) else kind
    spin = pitch.get("release_spin_rate")
    if spin is not None and not pd.isna(spin):
        text += f", {float(spin):,.0f} rpm"
    return text


def outcome_label(pitch: Mapping[str, Any]) -> str:
    """Plain-English result of the pitch from Statcast's ``description`` (and ``events`` in play)."""
    description = str(pitch.get("description") or "")
    text = OUTCOMES.get(description, description.replace("_", " ").capitalize() or "Result unknown")
    events = pitch.get("events")
    if description == "hit_into_play" and events is not None and not pd.isna(events):
        text = str(events).replace("_", " ").capitalize()
    return text


def _color(pitch: Mapping[str, Any], index: int) -> str:
    fallback = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")[index % 4]
    return PITCH_COLORS.get(str(pitch.get("pitch_type")), fallback)


def _zone_of(pitches: Sequence[Mapping[str, Any]], zone: StrikeZone | None) -> StrikeZone:
    if zone is not None:
        return zone
    tops = [
        float(p["sz_top"])
        for p in pitches
        if p.get("sz_top") is not None and not pd.isna(p["sz_top"])
    ]
    bots = [
        float(p["sz_bot"])
        for p in pitches
        if p.get("sz_bot") is not None and not pd.isna(p["sz_bot"])
    ]
    if tops and bots:
        return StrikeZone(bottom_ft=float(np.mean(bots)), top_ft=float(np.mean(tops)))
    return StrikeZone()


def _empty_stage(zone: StrikeZone, title: str, subtitle: str) -> go.Figure:
    """Side view (left) and catcher's view (right) with the zone, ground and plate plane."""
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.55, 0.45],
        horizontal_spacing=0.08,
        subplot_titles=("Side view (pitcher on the left)", "Catcher's view"),
    )
    for shape in zone_shapes(zone):
        shape.update(xref="x2", yref="y2")
        fig.add_shape(shape)
    fig.add_shape(
        type="line",
        x0=57,
        x1=-1,
        y0=0,
        y1=0,
        xref="x",
        yref="y",
        line={"color": "#8B7355", "width": 3},
    )
    fig.add_shape(
        type="line",
        x0=PLATE_FRONT_FT,
        x1=PLATE_FRONT_FT,
        y0=0,
        y1=7,
        xref="x",
        yref="y",
        line={"color": "#999999", "dash": "dot", "width": 1},
    )
    fig.update_xaxes(range=[57, -1], title="Distance from the plate (ft)", row=1, col=1)
    fig.update_yaxes(range=[0, 8], title="Height (ft)", row=1, col=1)
    fig.update_xaxes(range=[-2.2, 2.2], title="Horizontal (ft, catcher's view)", row=1, col=2)
    fig.update_yaxes(range=[0, 7.0], scaleanchor="x2", scaleratio=1, row=1, col=2)
    base_layout(fig, title, subtitle)
    fig.update_layout(height=760, margin={"l": 60, "r": 20, "t": 150, "b": 210}, showlegend=False)
    return fig


def _header(text: str, detail: str) -> list[dict[str, Any]]:
    return [
        {
            "text": text,
            "xref": "paper",
            "yref": "paper",
            "x": 0.0,
            "y": 1.1,
            "showarrow": False,
            "xanchor": "left",
            "font": {"size": 14, "color": LINE_COLOR},
        },
        {
            "text": detail,
            "xref": "paper",
            "yref": "paper",
            "x": 0.0,
            "y": -0.17,
            "showarrow": False,
            "xanchor": "left",
            "font": {"size": 13, "color": "#B03A00"},
        },
    ]


def _controls(
    frame_ms: float, names: Sequence[str], slider_labels: Sequence[str]
) -> dict[str, Any]:
    def play(speed: float) -> dict[str, Any]:
        return {
            "frame": {"duration": max(frame_ms / speed, 1.0), "redraw": True},
            "fromcurrent": True,
            "transition": {"duration": 0},
            "mode": "immediate",
        }

    buttons: list[dict[str, Any]] = [
        {"label": "Play", "method": "animate", "args": [None, play(DEFAULT_SPEED)]},
        {
            "label": "Pause",
            "method": "animate",
            "args": [
                [None],
                {
                    "frame": {"duration": 0, "redraw": False},
                    "mode": "immediate",
                    "transition": {"duration": 0},
                },
            ],
        },
        {
            "label": "Restart",
            "method": "animate",
            "args": [
                [names[0]],
                {
                    "frame": {"duration": 0, "redraw": True},
                    "mode": "immediate",
                    "transition": {"duration": 0},
                },
            ],
        },
    ]
    buttons += [
        {"label": label, "method": "animate", "args": [None, play(speed)]}
        for label, speed in SPEED_STEPS
    ]
    steps = [
        {
            "label": label,
            "method": "animate",
            "args": [
                [name],
                {
                    "frame": {"duration": 0, "redraw": True},
                    "mode": "immediate",
                    "transition": {"duration": 0},
                },
            ],
        }
        for name, label in zip(names, slider_labels, strict=True)
    ]
    return {
        "updatemenus": [
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0,
                "y": -0.56,
                "xanchor": "left",
                "buttons": buttons,
            }
        ],
        "sliders": [
            {
                "active": 0,
                "x": 0.0,
                "y": -0.3,
                "len": 1.0,
                "steps": steps,
                "currentvalue": {"prefix": "Frame: "},
                "pad": {"t": 0, "b": 0},
            }
        ],
    }


def _ball_traces(color: str, name: str) -> list[go.Scatter]:
    """Trail and ball for one pitch, in each of the two panels (four traces)."""
    line = {"color": color, "width": 3}
    ball = {"size": 13, "color": color, "line": {"color": LINE_COLOR, "width": 1.5}}
    return [
        go.Scatter(
            x=[], y=[], mode="lines", line=line, name=name, hoverinfo="skip", xaxis="x", yaxis="y"
        ),
        go.Scatter(x=[], y=[], mode="lines", line=line, hoverinfo="skip", xaxis="x2", yaxis="y2"),
        go.Scatter(x=[], y=[], mode="markers", marker=ball, hoverinfo="skip", xaxis="x", yaxis="y"),
        go.Scatter(
            x=[], y=[], mode="markers", marker=ball, hoverinfo="skip", xaxis="x2", yaxis="y2"
        ),
    ]


def _position(path: pd.DataFrame, t: float) -> tuple[float, float, float, int]:
    """Position at clock time ``t`` (held at the plate after the pitch arrives) and the last index."""
    last = int(np.searchsorted(path["t"].to_numpy(), t, side="right")) - 1
    last = min(max(last, 0), len(path) - 1)
    if last == len(path) - 1:
        row = path.iloc[-1]
        return float(row["x"]), float(row["y"]), float(row["z"]), last
    a, b = path.iloc[last], path.iloc[last + 1]
    w = (t - a["t"]) / (b["t"] - a["t"])
    return (
        float(a["x"] + w * (b["x"] - a["x"])),
        float(a["y"] + w * (b["y"] - a["y"])),
        float(a["z"] + w * (b["z"] - a["z"])),
        last,
    )


def _dynamic_data(path: pd.DataFrame, t: float) -> list[dict[str, Any]]:
    """The four dynamic traces of one pitch at clock time ``t``."""
    x, y, z, last = _position(path, t)
    done = path.iloc[: last + 1]
    trail_y = [*done["y"], y]
    trail_z = [*done["z"], z]
    trail_x = [*done["x"], x]
    return [
        {"x": trail_y, "y": trail_z},
        {"x": trail_x, "y": trail_z},
        {"x": [y], "y": [z]},
        {"x": [x], "y": [z]},
    ]


def animate_pitches(
    pitches: pd.DataFrame | Sequence[Mapping[str, Any]],
    labels: Sequence[str] | None = None,
    zone: StrikeZone | None = None,
    frames: int = 45,
    title: str = "Pitch reconstruction",
) -> go.Figure:
    """Fly one or more pitches at once on a common clock, from release to the plate.

    One pitch is a pitch animation; two or more overlay (a pitcher comparison, or a tunneling pair:
    the paths stay together early and part late). Each pitch is shown in the side view and the
    catcher's view, with its measured-fit path faint behind it. Where it crosses the plate is
    marked and labelled by the pitch's result.

    Args:
        pitches: Rows with :data:`TRAJECTORY_INPUTS` (a DataFrame or a list of mappings).
        labels: One label per pitch; the default is :func:`pitch_label`.
        zone: The strike zone to draw; the mean of the pitches' ``sz_bot`` / ``sz_top`` by default.
        frames: Frames across the longest flight.
        title: Figure title.

    Raises:
        MissingTrajectoryError: A pitch has no trajectory fit.
        ValueError: No pitches, or a label count that does not match.
    """
    rows = _as_rows(pitches)
    if not rows:
        raise ValueError("animate_pitches needs at least one pitch")
    if labels is not None and len(labels) != len(rows):
        raise ValueError(f"{len(labels)} labels for {len(rows)} pitches")
    names = list(labels) if labels is not None else [pitch_label(r) for r in rows]
    paths = [pitch_path(r, points=max(frames, 20)) for r in rows]
    flight = max(float(p["t"].iloc[-1]) for p in paths)
    clock = np.linspace(0.0, flight, frames)
    zone_ = _zone_of(rows, zone)
    fig = _empty_stage(
        zone_, title, "Statcast's measured trajectory fit, release to the front of the plate"
    )
    for path, color in zip(paths, [_color(r, i) for i, r in enumerate(rows)], strict=True):
        faint = {"color": color, "width": 1, "dash": "dot"}
        fig.add_trace(
            go.Scatter(
                x=path["y"],
                y=path["z"],
                mode="lines",
                line=faint,
                hoverinfo="skip",
                xaxis="x",
                yaxis="y",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=path["x"],
                y=path["z"],
                mode="lines",
                line=faint,
                hoverinfo="skip",
                xaxis="x2",
                yaxis="y2",
            )
        )
    static = len(fig.data)
    for index, name in enumerate(names):
        for trace in _ball_traces(_color(rows[index], index), name):
            fig.add_trace(trace)
    last_x = [float(p["x"].iloc[-1]) for p in paths]
    last_z = [float(p["z"].iloc[-1]) for p in paths]
    results = [outcome_label(r) for r in rows]
    frame_list: list[go.Frame] = []
    for i, t in enumerate(clock):
        data: list[dict[str, Any]] = []
        for path in paths:
            data += _dynamic_data(path, float(t))
        arrived = [t >= p["t"].iloc[-1] - 1e-12 for p in paths]
        detail = f"t = {t * 1000:.0f} ms after release"
        if all(arrived):
            detail += " · " + " | ".join(f"{n}: {r}" for n, r in zip(names, results, strict=True))
        marks = [
            {
                "x": px,
                "y": pz,
                "xref": "x2",
                "yref": "y2",
                "text": res,
                "showarrow": False,
                "yshift": 14,
                "font": {"size": 11},
            }
            for px, pz, res, ok in zip(last_x, last_z, results, arrived, strict=True)
            if ok
        ]
        frame_list.append(
            go.Frame(
                name=str(i),
                data=data,
                traces=list(range(static, static + 4 * len(paths))),
                layout={"annotations": [*_header(" ·  ".join(names), detail), *marks]},
            )
        )
    fig.frames = frame_list
    fig.update_layout(
        annotations=frame_list[0].layout.annotations,
        **_controls(
            flight / frames * 1000,
            [str(i) for i in range(frames)],
            [f"{t * 1000:.0f} ms" for t in clock],
        ),
    )
    return fig


def _as_rows(pitches: pd.DataFrame | Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(pitches, pd.DataFrame):
        return [row.to_dict() for _, row in pitches.iterrows()]
    return list(pitches)


def _pitches_in_order(plate_appearance: pd.DataFrame) -> list[Mapping[str, Any]]:
    """The pitches of one plate appearance, first to last.

    Raises:
        ValueError: The rows are not exactly one plate appearance, or there are too many pitches.
    """
    needed = [*TRAJECTORY_INPUTS, "balls", "strikes", "description", "pitch_type"]
    keys = ["game_pk", "at_bat_number", "pitch_number"]
    require_columns(plate_appearance, [*needed, *keys], "animate_at_bat")
    found = len(plate_appearance[["game_pk", "at_bat_number"]].drop_duplicates())
    if found != 1:
        raise ValueError(f"animate_at_bat needs one plate appearance, got {found}")
    if len(plate_appearance) > MAX_AT_BAT_PITCHES:
        raise ValueError(f"expected 1-{MAX_AT_BAT_PITCHES} pitches, got {len(plate_appearance)}")
    return _as_rows(plate_appearance.sort_values("pitch_number").reset_index(drop=True))


def _numbered_marks() -> go.Scatter:
    """The numbered dots where pitches crossed the plate, empty before the first one lands."""
    return go.Scatter(
        x=[],
        y=[],
        mode="markers+text",
        text=[],
        textposition="middle center",
        marker={"size": 20, "color": []},
        textfont={"color": "white", "size": 11},
        hoverinfo="skip",
        xaxis="x2",
        yaxis="y2",
    )


def _landed(paths: Sequence[pd.DataFrame], colors: Sequence[str]) -> dict[str, Any]:
    """The numbered dots of the pitches in ``paths``, which have all reached the plate."""
    return {
        "x": [float(path["x"].iloc[-1]) for path in paths],
        "y": [float(path["z"].iloc[-1]) for path in paths],
        "text": [str(number) for number in range(1, len(paths) + 1)],
        "marker": {"size": 20, "color": list(colors)},
    }


def _final_outcome(pitch: Mapping[str, Any]) -> str:
    """How the plate appearance ended, as the last words of the caption ("" if unknown)."""
    event = pitch.get("events")
    if event is None or pd.isna(event):
        return ""
    return f" · plate appearance: {str(event).replace('_', ' ')}"


def _pitch_frames(
    index: int,
    rows: Sequence[Mapping[str, Any]],
    paths: Sequence[pd.DataFrame],
    colors: Sequence[str],
    clock: Sequence[float],
    hold_frames: int,
) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """The still pictures of one pitch: its flight, then its result held on screen.

    Returns:
        For each picture, the data of the moving traces and the caption above the figure.
    """
    row, path = rows[index], paths[index]
    count = f"{int(row['balls'])}-{int(row['strikes'])}"
    caption = f"Pitch {index + 1} of {len(rows)} · count {count} · {pitch_label(row)}"
    before = _landed(paths[:index], colors[:index])
    after = _landed(paths[: index + 1], colors[: index + 1])
    result = outcome_label(row) + (_final_outcome(row) if index == len(rows) - 1 else "")
    flight = [
        ([before, *_dynamic_data(path, t)], _header(caption, f"{t * 1000:.0f} ms after release"))
        for t in clock
    ]
    held = ([after, *_dynamic_data(path, clock[-1])], _header(caption, result))
    return flight + [held] * hold_frames


def animate_at_bat(
    plate_appearance: pd.DataFrame,
    zone: StrikeZone | None = None,
    frames_per_pitch: int = 28,
    hold_frames: int = 10,
    title: str = "At-bat reconstruction",
) -> go.Figure:
    """Animate one plate appearance, pitch by pitch, in order.

    Each pitch flies from release to the plate on its own measured-fit path; where it crossed the
    plate stays on the catcher's-view panel numbered by pitch (coloured by pitch type), the caption
    shows the pitch number, the count before it, the pitch and its result, and the last frame names
    the outcome of the plate appearance. The slider jumps to the start of any pitch.

    Args:
        plate_appearance: The pitches of one plate appearance with :data:`TRAJECTORY_INPUTS`,
            ``balls``, ``strikes``, ``description``, ``pitch_type``, ``game_pk``,
            ``at_bat_number`` and ``pitch_number``.
        zone: The zone to draw; the batter's average ``sz_bot`` / ``sz_top`` by default.
        frames_per_pitch: Frames while a pitch is in flight.
        hold_frames: Frames each pitch's result stays on screen.
        title: Figure title.

    Raises:
        MissingTrajectoryError: A pitch has no trajectory fit.
        ValueError: The rows are not exactly one plate appearance, or there are too many pitches.
    """
    rows = _pitches_in_order(plate_appearance)
    paths = [pitch_path(row, points=max(frames_per_pitch, 20)) for row in rows]
    colors = [_color(row, index) for index, row in enumerate(rows)]
    fig = _empty_stage(
        _zone_of(rows, zone),
        title,
        "Each pitch is Statcast's measured trajectory fit; the zone is this batter's",
    )
    first_moving = len(fig.data)
    for trace in [_numbered_marks(), *_ball_traces(colors[0], "ball")]:
        fig.add_trace(trace)
    moving = list(range(first_moving, len(fig.data)))

    frames: list[go.Frame] = []
    starts: list[int] = []
    flight_seconds = [float(path["t"].iloc[-1]) for path in paths]
    for index, seconds in enumerate(flight_seconds):
        starts.append(len(frames))
        clock = np.linspace(0.0, seconds, frames_per_pitch).tolist()
        for data, header in _pitch_frames(index, rows, paths, colors, clock, hold_frames):
            name = str(len(frames))
            frames.append(
                go.Frame(name=name, data=data, traces=moving, layout={"annotations": header})
            )
    fig.frames = frames
    names = [frame.name for frame in frames]
    slider_labels = [f"frame {number + 1}" for number in range(len(names))]
    frame_ms = [seconds * 1000 / frames_per_pitch for seconds in flight_seconds]
    controls = _controls(float(np.median(frame_ms)), names, slider_labels)
    slider = controls["sliders"][0]
    slider["steps"] = [
        slider["steps"][start] | {"label": f"Pitch {number + 1}"}
        for number, start in enumerate(starts)
    ]
    fig.update_layout(annotations=frames[0].layout.annotations, **controls)
    return fig
