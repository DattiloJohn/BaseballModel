"""Tests of batted-ball classification, contact-quality tables and location grids."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.analytics_schemas import MissingColumnsError
from src.analysis.metrics.batted_ball import (
    attach_cell_rates,
    classify_batted_balls,
    contact_quality_table,
    ev_la_cells,
    exit_velocity_bucket,
    launch_angle_type,
    spray_feet,
)
from src.analysis.metrics.location import location_grid
from src.analysis.metrics.pitch_flags import add_pitch_flags
from tests.test_analytics_metrics import ended, frame, pitch


def ball(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "launch_speed": 100.0, "launch_angle": 28, "launch_speed_angle": 6, "hc_x": 125.42,
        "hc_y": 198.27 - 160.0, "estimated_woba_using_speedangle": 1.2, "bb_type": "fly_ball",
        "estimated_ba_using_speedangle": 0.8, "estimated_slg_using_speedangle": 2.0, "events": "home_run",
    }  # fmt: skip
    merged = {**base, **overrides}
    event = str(merged.pop("events"))
    return ended(event, **merged)


def test_spray_feet_scale_and_orientation() -> None:
    x, y = spray_feet(pd.Series([125.42, 125.42, 165.42]), pd.Series([198.27, 98.27, 148.27]))
    assert x.tolist() == pytest.approx([0.0, 0.0, 100.0])  # 40 px toward right field = 100 ft
    assert y.tolist() == pytest.approx([0.0, 250.0, 125.0])  # 100 px toward center = 250 ft


def test_launch_angle_types_and_edges() -> None:
    angles = pd.Series([-20.0, 9.9, 10.0, 24.9, 25.0, 49.9, 50.0, np.nan])
    kinds = launch_angle_type(angles)
    assert kinds.iloc[:7].tolist() == [
        "ground_ball", "ground_ball", "line_drive", "line_drive", "fly_ball", "fly_ball", "popup",
    ]  # fmt: skip
    assert pd.isna(kinds.iloc[7])


def test_exit_velocity_buckets() -> None:
    buckets = exit_velocity_bucket(pd.Series([60.0, 70.0, 94.9, 95.0, 110.0, np.nan]))
    assert buckets.iloc[:5].tolist() == ["<70", "70-80", "90-95", "95-100", "105+"]
    assert pd.isna(buckets.iloc[5])


def test_classification_keeps_balls_in_play_only() -> None:
    rows = [ball(), ball(launch_speed_angle=1, events="field_out"), pitch(description="ball")]
    classified = classify_batted_balls(add_pitch_flags(frame(rows)))
    assert len(classified) == 2
    assert classified["contact_quality"].tolist() == ["barrel", "weak"]
    assert classified["estimated_distance_ft"].iloc[0] == pytest.approx(400.0)
    assert classified["direction"].iloc[0] == "center"
    assert classified["launch_angle_type"].iloc[0] == "fly_ball"


def test_unclassified_contact_stays_missing_not_weak() -> None:
    classified = classify_batted_balls(
        add_pitch_flags(frame([ball(launch_speed_angle=np.nan, launch_speed=np.nan)]))
    )
    assert pd.isna(classified["contact_quality"].iloc[0])
    assert pd.isna(classified["ev_bucket"].iloc[0])


def test_classification_names_missing_columns() -> None:
    flagged = add_pitch_flags(frame([ball()])).drop(columns=["hc_x"])
    with pytest.raises(MissingColumnsError, match="hc_x"):
        classify_batted_balls(flagged)


def test_contact_quality_table_shares_and_order() -> None:
    rows = [
        ball(),
        ball(),
        ball(launch_speed_angle=3, events="single"),
        ball(launch_speed_angle=1, events="field_out"),
    ]
    classified = classify_batted_balls(add_pitch_flags(frame(rows)))
    table = contact_quality_table(classified)
    assert table["contact_quality"].tolist() == ["weak", "under", "barrel"]  # weakest first
    assert table["share"].sum() == pytest.approx(1.0)
    barrel = table[table["contact_quality"] == "barrel"].iloc[0]
    assert (
        barrel["balls"] == 2 and barrel["hr_rate"] == 1.0 and barrel["xwoba"] == pytest.approx(1.2)
    )


def test_contact_quality_table_by_group() -> None:
    rows = [ball(batter=1), ball(batter=1, launch_speed_angle=2), ball(batter=2)]
    classified = classify_batted_balls(add_pitch_flags(frame(rows)))
    table = contact_quality_table(classified, ["batter"])
    assert table.groupby("batter")["share"].sum().tolist() == pytest.approx([1.0, 1.0])


def test_cells_drop_thin_cells_and_attach_by_bin() -> None:
    rows = [ball(launch_speed=100.5, launch_angle=28)] * 4 + [
        ball(launch_speed=71.0, launch_angle=-30, events="field_out")
    ]
    classified = classify_batted_balls(add_pitch_flags(frame(rows)))
    cells = ev_la_cells(classified, ev_step=2.0, la_step=4.0, min_balls=3)
    assert len(cells) == 1  # the lone soft ball's cell is too thin
    assert (cells.iloc[0]["ev_low"], cells.iloc[0]["la_low"]) == (100.0, 28.0)
    attached = attach_cell_rates(classified, cells)
    assert attached["cell_hr_rate"].iloc[:4].tolist() == [1.0] * 4
    assert pd.isna(attached["cell_hr_rate"].iloc[4])  # a ball in a thin cell has no estimate
    assert "ev_low" not in attached.columns
    named = classified.set_index(pd.Index(range(10, 10 + len(classified)), name="game_pk"))
    pd.testing.assert_index_equal(attach_cell_rates(named, cells).index, named.index)
    with pytest.raises(ValueError, match="positive"):
        ev_la_cells(classified, ev_step=0)


def _pitches_with_location() -> pd.DataFrame:
    rows = [
        pitch(plate_x=0.0, plate_z=2.5, description="swinging_strike", type="S", zone=5),
        pitch(plate_x=0.05, plate_z=2.6, description="foul", type="S", zone=5),
        pitch(plate_x=0.9, plate_z=2.5, description="ball", zone=12),
        pitch(plate_x=5.0, plate_z=2.5, description="ball", zone=14),  # far outside the view
        pitch(plate_x=np.nan, plate_z=2.5, description="ball"),
    ]
    return add_pitch_flags(frame(rows))


def test_location_grid_rates_and_bins() -> None:
    grid = location_grid(_pitches_with_location(), "whiff", "swing", step_ft=0.25)
    assert len(grid) == 1  # only the two swings; one cell
    row = grid.iloc[0]
    assert row["events"] == 2 and row["total"] == 1 and row["rate"] == pytest.approx(0.5)
    assert row["plate_x_bin"] == pytest.approx(0.125) and row["plate_z_bin"] == pytest.approx(2.625)


def test_location_grid_leaves_out_far_and_missing_pitches() -> None:
    grid = location_grid(_pitches_with_location(), "pitch", "pitch")
    assert (
        grid["events"].sum() == 3
    )  # the pitch at x=5 and the one with no location are not clipped in


def test_location_grid_minimum_and_validation() -> None:
    assert location_grid(_pitches_with_location(), "whiff", "swing", min_denominator=3).empty
    with pytest.raises(ValueError, match="positive"):
        location_grid(_pitches_with_location(), "whiff", "swing", step_ft=0)
    with pytest.raises(MissingColumnsError):
        location_grid(_pitches_with_location().drop(columns=["plate_z"]), "whiff", "swing")
