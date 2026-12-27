"""Tests of the chart geometry (field, strike zone) and of how charts treat missing data."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from pydantic import ValidationError

from src.analysis.analytics_schemas import MissingColumnsError
from src.analysis.charts.field import (
    GENERIC_PARK,
    ParkDimensions,
    add_field,
    base_positions,
    beyond_fence,
    empty_field,
    fence_distance_ft,
    fence_outline,
    field_traces,
    home_plate_outline,
    is_fair,
    landing_angle_deg,
)
from src.analysis.charts.hitting import ev_la_heatmap, exit_velocity_launch_angle, spray_chart
from src.analysis.charts.pitching import (
    location_heatmap,
    pitch_location_chart,
    pitch_movement_chart,
    release_point_chart,
    usage_chart,
)
from src.analysis.charts.statistical import (
    bar_chart,
    distribution_chart,
    regression_chart,
    rolling_chart,
)
from src.analysis.charts.strike_zone import StrikeZone, add_strike_zone, median_zone, view_x
from src.analysis.charts.theme import drop_unplottable

SHORT_PORCH = ParkDimensions(
    name="Short porch", left_line_ft=310.0, left_center_ft=360.0, center_ft=390.0,
    right_center_ft=370.0, right_line_ft=300.0,
)  # fmt: skip


def test_fence_passes_through_the_five_distances() -> None:
    angles = np.array([-45.0, -22.5, 0.0, 22.5, 45.0])
    assert fence_distance_ft(SHORT_PORCH, angles).tolist() == pytest.approx(
        [310.0, 360.0, 390.0, 370.0, 300.0]
    )


def test_fence_is_nan_in_foul_territory_and_stays_between_neighbours() -> None:
    assert np.isnan(fence_distance_ft(GENERIC_PARK, np.array([46.0, -90.0]))).all()
    angles = np.linspace(-45, 45, 91, dtype="float64")
    distance = fence_distance_ft(GENERIC_PARK, angles)
    assert distance.min() >= 330.0 - 1e-9 and distance.max() <= 400.0 + 1e-9  # no overshoot


def test_a_ball_at_dead_center_clears_a_400_foot_fence_only_at_400() -> None:
    assert beyond_fence(GENERIC_PARK, np.array([0.0]), np.array([400.0])).tolist() == [True]
    assert beyond_fence(GENERIC_PARK, np.array([0.0]), np.array([399.0])).tolist() == [False]


def test_foul_balls_are_never_beyond_the_fence() -> None:
    x, y = np.array([-300.0, 200.0]), np.array([100.0, -50.0])
    assert is_fair(x, y).tolist() == [False, False]
    assert not beyond_fence(GENERIC_PARK, x, y).any()
    assert is_fair(np.array([70.0]), np.array([70.0])).tolist() == [True]  # on the line is fair


def test_landing_angle_signs() -> None:
    angle = landing_angle_deg(np.array([-100.0, 0.0, 100.0]), np.array([100.0, 100.0, 100.0]))
    assert angle.tolist() == pytest.approx([-45.0, 0.0, 45.0])


def test_fence_outline_ends_on_the_foul_lines() -> None:
    x, y = fence_outline(SHORT_PORCH)
    assert (x[0], y[0]) == pytest.approx((-310 * np.sin(np.pi / 4), 310 * np.cos(np.pi / 4)))
    assert np.hypot(x[-1], y[-1]) == pytest.approx(300.0)
    inner = fence_outline(SHORT_PORCH, inset_ft=15.0)
    assert np.hypot(inner[0][90], inner[1][90]) == pytest.approx(390.0 - 15.0)


def test_infield_dimensions_are_regulation() -> None:
    bases = base_positions()
    first, second, third, mound = bases["first"], bases["second"], bases["third"], bases["mound"]
    assert np.hypot(*first) == pytest.approx(90.0)
    assert np.hypot(second[0] - first[0], second[1] - first[1]) == pytest.approx(90.0)
    assert np.hypot(third[0] - second[0], third[1] - second[1]) == pytest.approx(90.0)
    assert mound == (0.0, 60.5)
    assert first[0] == pytest.approx(-third[0])  # symmetric about the center-field line


def test_home_plate_is_17_inches_wide_and_closed() -> None:
    xs, ys = home_plate_outline()
    assert (max(xs) - min(xs)) * 12 == pytest.approx(17.0)
    assert (xs[0], ys[0]) == (xs[-1], ys[-1])
    assert max(ys) == pytest.approx(1.417, abs=1e-3)  # the plate's front, as in pitch_trajectory


def test_park_dimensions_reject_implausible_distances() -> None:
    with pytest.raises(ValidationError, match="outside 250-500"):
        ParkDimensions(
            name="x",
            left_line_ft=100.0,
            left_center_ft=360.0,
            center_ft=390.0,
            right_center_ft=370.0,
            right_line_ft=300.0,
        )


def test_add_field_puts_data_on_top_with_equal_axes() -> None:
    import plotly.graph_objects as go

    fig = go.Figure(go.Scatter(x=[0], y=[100], name="ball"))
    add_field(fig, SHORT_PORCH)
    assert fig.data[-1].name == "ball"  # drawn after (over) the field
    assert len(fig.data) == len(field_traces(SHORT_PORCH)) + 1
    assert fig.layout.yaxis.scaleanchor == "x" and fig.layout.yaxis.scaleratio == 1
    assert fig.layout.xaxis.range[1] >= 390.0
    assert len(empty_field().data) == len(field_traces())


def test_warning_track_is_optional() -> None:
    assert len(field_traces(show_warning_track=False)) == len(field_traces()) - 1


def test_strike_zone_contains_and_validates() -> None:
    zone = StrikeZone(bottom_ft=1.5, top_ft=3.5)
    inside = zone.contains(np.array([0.0, 0.83, 0.84, 0.0]), np.array([2.5, 3.5, 2.5, 1.49]))
    assert inside.tolist() == [True, True, False, False]
    with pytest.raises(ValidationError, match="need 0 < bottom < top"):
        StrikeZone(bottom_ft=3.0, top_ft=2.0)


def test_median_zone_and_view() -> None:
    pitches = pd.DataFrame({"sz_bot": [1.5, 1.7, 1.6], "sz_top": [3.3, 3.5, 3.4]})
    zone = median_zone(pitches)
    assert (zone.bottom_ft, zone.top_ft) == (1.6, 3.4)
    with pytest.raises(ValueError, match="no strike-zone heights"):
        median_zone(pd.DataFrame({"sz_bot": [np.nan], "sz_top": [np.nan]}))
    assert view_x(pd.Series([0.5]), "pitcher").tolist() == [-0.5]
    assert view_x(pd.Series([0.5]), "catcher").tolist() == [0.5]
    with pytest.raises(ValueError, match="view must be"):
        view_x(pd.Series([0.5]), "umpire")  # type: ignore[arg-type]


def test_add_strike_zone_draws_the_zone_and_thirds() -> None:
    import plotly.graph_objects as go

    fig = add_strike_zone(go.Figure(), StrikeZone())
    assert len(fig.layout.shapes) == 5  # the rectangle and four dividers
    assert len(fig.data) == 1  # the plate
    assert len(add_strike_zone(go.Figure(), show_thirds=False, show_plate=False).layout.shapes) == 1


def test_drop_unplottable_counts_and_names_missing_columns() -> None:
    frame_ = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, np.nan]})
    kept, dropped = drop_unplottable(frame_, ["a", "b"])
    assert len(kept) == 1 and dropped == 2
    with pytest.raises(KeyError, match="missing"):
        drop_unplottable(frame_, ["c"])


def _balls() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spray_x_ft": [0.0, 50.0, np.nan, 100.0],
            "spray_y_ft": [300.0, 200.0, 150.0, np.nan],
            "contact_quality": ["barrel", "weak", "weak", "barrel"],
            "launch_speed": [105.0, 70.0, 80.0, 99.0],
            "launch_angle": [27.0, -5.0, np.nan, 20.0],
        }
    )


def _plotted_points(fig: object) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for trace in fig.data:  # type: ignore[attr-defined]
        if trace.name in {"barrel", "weak"}:
            points += list(zip(trace.x, trace.y, strict=True))
    return points


def test_spray_chart_does_not_plot_missing_landing_spots() -> None:
    fig = spray_chart(_balls())
    points = _plotted_points(fig)
    assert len(points) == 2 and not any(np.isnan(v) for p in points for v in p)
    notes = [a.text for a in fig.layout.annotations]
    assert any("2 left out" in note for note in notes)  # the gap is declared, not silent


def test_spray_chart_requires_classified_balls() -> None:
    with pytest.raises(MissingColumnsError, match="contact_quality"):
        spray_chart(_balls().drop(columns=["contact_quality"]))


def test_exit_velocity_chart_marks_hard_hit_line() -> None:
    fig = exit_velocity_launch_angle(_balls())
    assert len(_plotted_points(fig)) == 3
    assert any(shape.y0 == 95 for shape in fig.layout.shapes)


def test_heatmap_leaves_thin_cells_blank() -> None:
    cells = pd.DataFrame(
        {"ev_low": [90.0, 90.0, 92.0], "la_low": [0.0, 4.0, 0.0], "xwoba": [0.4, 0.5, 0.6]}
    )
    z = ev_la_heatmap(cells).data[0].z
    assert np.isnan(z).sum() == 1 and z.shape == (2, 2)  # (92, 4) was not in the table


def _pitches() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 60
    return pd.DataFrame(
        {
            "pitch_type": ["FF"] * 40 + ["SL"] * 20,
            "plate_x": np.r_[rng.normal(0, 0.4, n - 1), np.nan],
            "plate_z": rng.normal(2.5, 0.5, n),
            "arm_side_break_in": rng.normal(8, 1, n),
            "ivb_in": rng.normal(15, 1, n),
            "release_pos_x": rng.normal(-2, 0.1, n),
            "release_pos_z": rng.normal(6, 0.1, n),
        }
    )


def test_pitch_location_chart_mirrors_for_the_pitchers_view() -> None:
    pitches = _pitches()
    catcher = pitch_location_chart(pitches, view="catcher")
    pitcher = pitch_location_chart(pitches, view="pitcher")
    assert catcher.data[0].x.tolist() == pytest.approx((-pd.Series(pitcher.data[0].x)).tolist())
    assert sum(len(t.x) for t in catcher.data if t.name in {"FF", "SL"}) == 59  # the NaN is dropped
    assert any("1 left out" in a.text for a in catcher.layout.annotations)


def test_movement_chart_has_a_mean_marker_per_pitch_type() -> None:
    fig = pitch_movement_chart(_pitches())
    averages = [t for t in fig.data if str(t.name).endswith("average")]
    assert sorted(t.text[0] for t in averages) == ["FF", "SL"]
    assert all(np.isfinite(t.x[0]) for t in averages)


def test_release_chart_flips_between_views() -> None:
    pitches = _pitches()
    a = release_point_chart(pitches, view="pitcher").data[0].x
    b = release_point_chart(pitches, view="catcher").data[0].x
    assert np.allclose(np.asarray(a), -np.asarray(b))


def test_location_heatmap_blank_not_zero_for_missing_cells() -> None:
    grid = pd.DataFrame(
        {"plate_x_bin": [0.0, 0.25, 0.0], "plate_z_bin": [2.0, 2.0, 2.25], "rate": [0.1, 0.2, 0.3]}
    )
    z = location_heatmap(grid).data[0].z
    assert np.isnan(z).sum() == 1 and np.nansum(z) == pytest.approx(0.6)


def test_usage_chart_checks_the_pitcher() -> None:
    arsenal = pd.DataFrame(
        {
            "pitcher": [1, 1],
            "pitch_type": ["FF", "SL"],
            "usage_pct": [0.6, 0.4],
            "pitches": [60, 40],
        }
    )
    fig = usage_chart(arsenal, 1)
    assert list(fig.data[0].x) == ["FF", "SL"]
    with pytest.raises(ValueError, match="no arsenal rows"):
        usage_chart(arsenal, 2)


def test_rolling_chart_skips_the_unfilled_window_and_says_so() -> None:
    frame_ = pd.DataFrame({"pa": range(6), "xwoba": [np.nan, np.nan, 0.3, 0.32, 0.31, 0.35]})
    fig = rolling_chart(frame_, "pa", "xwoba", reference=0.32)
    assert list(fig.data[0].y) == [0.3, 0.32, 0.31, 0.35]
    assert any("2 left out" in a.text for a in fig.layout.annotations)
    assert any(s.y0 == 0.32 for s in fig.layout.shapes)


def test_rolling_chart_by_group_gives_a_line_each() -> None:
    frame_ = pd.DataFrame(
        {"pa": [1, 2, 1, 2], "v": [1.0, 2.0, 3.0, 4.0], "who": ["a", "a", "b", "b"]}
    )
    assert [t.name for t in rolling_chart(frame_, "pa", "v", by="who").data] == ["a", "b"]


def test_bar_distribution_and_regression_charts() -> None:
    bars = bar_chart(pd.DataFrame({"x": ["a", "b"], "y": [1.0, np.nan]}), "x", "y")
    assert list(bars.data[0].x) == ["a"]
    dist = distribution_chart({"full": [1.0, 2.0, 3.0], "empty": [np.nan]})
    assert [t.name for t in dist.data] == ["full (n=3)"]
    line = regression_chart(
        pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.1, 5.9, 8.0]}), "x", "y"
    )
    assert "r = 1.00" in line.data[1].name
    with pytest.raises(ValueError, match="at least 3"):
        regression_chart(pd.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]}), "x", "y")


@pytest.mark.parametrize("chart", [pitch_movement_chart, release_point_chart])
def test_the_footnote_counts_the_pitches_drawn(chart: Callable[..., go.Figure]) -> None:
    pitches = _pitches()
    column = "ivb_in" if chart is pitch_movement_chart else "release_pos_z"
    pitches.loc[pitches.index[0], column] = np.nan
    fig = chart(pitches, max_points=2)
    drawn = sum(len(t.x) for t in fig.data if t.mode == "markers")
    assert drawn == 4  # two of each of the two pitch types
    assert any(a.text.startswith("4 pitches shown; 1 left out") for a in fig.layout.annotations)
