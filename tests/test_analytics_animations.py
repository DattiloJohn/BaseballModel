"""Tests of the pitch and at-bat animations: paths, frames, controls and honesty about missing data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.analytics_schemas import MissingColumnsError
from src.analysis.animations.pitch_reconstruction import (
    MAX_AT_BAT_PITCHES,
    MissingTrajectoryError,
    animate_at_bat,
    animate_pitches,
    outcome_label,
    pitch_label,
    pitch_path,
)
from src.statcast.pitch_trajectory import PLATE_FRONT_FT


def tracked(**overrides: object) -> dict[str, object]:
    """A fastball with a full trajectory fit (feet, seconds), and the columns the at-bat needs."""
    base: dict[str, object] = {
        "vx0": 2.0, "vy0": -135.0, "vz0": -4.0, "ax": -5.0, "ay": 28.0, "az": -17.0,
        "release_pos_x": -2.0, "release_pos_y": 54.5, "release_pos_z": 6.0,
        "pitch_type": "FF", "release_speed": 94.6, "release_spin_rate": 2300, "description": "called_strike",
        "sz_top": 3.4, "sz_bot": 1.6, "balls": 0, "strikes": 0, "game_pk": 1, "at_bat_number": 1,
        "pitch_number": 1, "events": None,
    }  # fmt: skip
    return {**base, **overrides}


def at_bat() -> pd.DataFrame:
    return pd.DataFrame(
        [
            tracked(pitch_number=1, balls=0, strikes=0, description="ball"),
            tracked(pitch_number=2, balls=1, strikes=0, pitch_type="SL", vx0=-4.0, description="swinging_strike"),
            tracked(pitch_number=3, balls=1, strikes=1, description="hit_into_play", events="field_out"),
        ]
    )  # fmt: skip


def test_path_starts_at_the_release_point_and_ends_at_the_plate_front() -> None:
    path = pitch_path(tracked(), points=30)
    assert path[["x", "y", "z"]].iloc[0].tolist() == pytest.approx([-2.0, 54.5, 6.0])
    assert path["y"].iloc[-1] == pytest.approx(PLATE_FRONT_FT)
    assert path["t"].iloc[0] == 0.0
    assert len(path) == 30


def test_path_time_and_distance_move_one_way() -> None:
    path = pitch_path(tracked())
    assert path["t"].is_monotonic_increasing and path["y"].is_monotonic_decreasing
    assert 0.35 < path["t"].iloc[-1] < 0.5  # a 95 mph pitch takes about 0.4 s


def test_path_matches_the_equations_solved_numerically() -> None:
    row = tracked()
    path = pitch_path(row, points=10)
    t_plate = min(t for t in np.roots([14.0, -135.0, 50 - PLATE_FRONT_FT]) if t > 0)
    t_release = min(t for t in np.roots([14.0, -135.0, 50 - 54.5]) if abs(t) < 0.2)
    x0 = -2.0 - 2.0 * t_release - (-5.0) * t_release**2 / 2
    expected_x = x0 + 2.0 * t_plate + (-5.0) * t_plate**2 / 2
    assert path["x"].iloc[-1] == pytest.approx(float(expected_x), abs=1e-9)
    assert path["t"].iloc[-1] == pytest.approx(float(t_plate - t_release), abs=1e-9)


def test_a_pitch_without_a_fit_raises_instead_of_inventing_a_path() -> None:
    with pytest.raises(MissingTrajectoryError, match="vy0"):
        pitch_path(tracked(vy0=np.nan))
    with pytest.raises(MissingTrajectoryError, match="release_pos_z"):
        pitch_path({k: v for k, v in tracked().items() if k != "release_pos_z"})
    with pytest.raises(ValueError, match="points must be"):
        pitch_path(tracked(), points=1)


def test_labels_and_outcomes() -> None:
    assert pitch_label(tracked()) == "94.6 mph Four-seam fastball, 2,300 rpm"
    assert pitch_label({"pitch_type": "ZZ"}) == "ZZ"
    assert outcome_label(tracked(description="swinging_strike")) == "Swing and miss"
    assert outcome_label(tracked(description="hit_into_play", events="home_run")) == "Home run"
    assert outcome_label(tracked(description="odd_new_thing")) == "Odd new thing"


def test_one_pitch_animation_frames_and_controls() -> None:
    fig = animate_pitches([tracked()], frames=20)
    assert len(fig.frames) == 20
    labels = [b.label for b in fig.layout.updatemenus[0].buttons]
    assert labels == ["Play", "Pause", "Restart", "Real time", "0.25x", "0.1x"]
    assert len(fig.layout.sliders[0].steps) == 20  # frame-by-frame stepping
    assert "Called strike" in " ".join(a.text for a in fig.frames[-1].layout.annotations)
    assert "Called strike" not in " ".join(a.text for a in fig.frames[0].layout.annotations)


def test_frames_agree_with_the_figure_and_each_other() -> None:
    fig = animate_pitches([tracked(), tracked(pitch_type="SL", vx0=-4.0)], frames=15)
    indices = {tuple(f.traces) for f in fig.frames}
    assert len(indices) == 1 and max(next(iter(indices))) < len(fig.data)
    assert all(len(f.data) == len(fig.frames[0].data) for f in fig.frames)
    times = [a.text for f in fig.frames for a in f.layout.annotations if a.text.startswith("t = ")]
    assert times == sorted(
        times, key=lambda text: float(text.split()[2])
    )  # the clock only moves forward


def test_the_ball_ends_where_the_path_ends_and_never_leaves_it() -> None:
    row = tracked()
    path = pitch_path(row, points=45)
    fig = animate_pitches([row], frames=45)
    ball_side, ball_catcher = fig.frames[-1].data[2], fig.frames[-1].data[3]
    assert ball_side["x"][0] == pytest.approx(path["y"].iloc[-1]) and ball_side["y"][
        0
    ] == pytest.approx(path["z"].iloc[-1])
    assert ball_catcher["x"][0] == pytest.approx(path["x"].iloc[-1])
    for frame in fig.frames:
        x, z = frame.data[3]["x"][0], frame.data[3]["y"][0]
        assert (
            min(path["x"]) - 1e-9 <= x <= max(path["x"]) + 1e-9
            and min(path["z"]) - 1e-9 <= z <= max(path["z"]) + 1e-9
        )


def test_two_pitches_share_a_clock_and_the_shorter_one_waits_at_the_plate() -> None:
    slow = tracked(pitch_type="CU", vy0=-110.0, ay=22.0)
    fig = animate_pitches([tracked(), slow], labels=["fast", "slow"], frames=20)
    first_arrival = fig.frames[-1].data[2]["x"][0]  # the fast ball, side view distance
    assert first_arrival == pytest.approx(PLATE_FRONT_FT)
    mid = fig.frames[10].data
    assert mid[2]["x"][0] < pitch_path(tracked())["y"].iloc[0]  # both are moving by mid-flight
    assert mid[6]["x"][0] > PLATE_FRONT_FT


def test_animate_pitches_validation() -> None:
    with pytest.raises(ValueError, match="at least one pitch"):
        animate_pitches([])
    with pytest.raises(ValueError, match="2 labels for 1 pitches"):
        animate_pitches([tracked()], labels=["a", "b"])
    with pytest.raises(MissingTrajectoryError):
        animate_pitches([tracked(vz0=np.nan)])


def test_the_pitch_dataframe_input_matches_the_list_input() -> None:
    a = animate_pitches(pd.DataFrame([tracked()]), frames=12)
    b = animate_pitches([tracked()], frames=12)
    assert a.frames[5].data[2]["x"] == b.frames[5].data[2]["x"]


def test_at_bat_frames_are_in_pitch_order_with_one_slider_step_per_pitch() -> None:
    fig = animate_at_bat(at_bat(), frames_per_pitch=12, hold_frames=4)
    assert len(fig.frames) == 3 * (12 + 4)
    steps = fig.layout.sliders[0].steps
    assert [s.label for s in steps] == ["Pitch 1", "Pitch 2", "Pitch 3"]
    first = [fig.frames[int(s.args[0][0])].layout.annotations[0].text for s in steps]
    assert [text.split(" · ")[0] for text in first] == [
        "Pitch 1 of 3",
        "Pitch 2 of 3",
        "Pitch 3 of 3",
    ]
    assert "count 1-1" in first[2]


def test_at_bat_shows_each_result_and_keeps_earlier_pitch_locations() -> None:
    fig = animate_at_bat(at_bat(), frames_per_pitch=12, hold_frames=4)
    holds = [fig.frames[i].layout.annotations[1].text for i in (15, 31, 47)]
    assert holds[0] == "Ball" and holds[1] == "Swing and miss"
    assert holds[2] == "Field out · plate appearance: field out"
    markers = [len(f.data[0]["x"]) for f in fig.frames]
    assert (
        markers[0] == 0 and markers[15] == 1 and markers[31] == 2 and markers[47] == 3
    )  # never shrinks
    assert markers == sorted(markers)
    assert list(fig.frames[47].data[0]["text"]) == ["1", "2", "3"]


def test_at_bat_validation() -> None:
    two = pd.concat([at_bat(), at_bat().assign(at_bat_number=2)])
    with pytest.raises(ValueError, match="one plate appearance, got 2"):
        animate_at_bat(two)
    with pytest.raises(MissingColumnsError, match="balls"):
        animate_at_bat(at_bat().drop(columns=["balls"]))
    too_long = pd.DataFrame([tracked(pitch_number=i + 1) for i in range(MAX_AT_BAT_PITCHES + 1)])
    with pytest.raises(ValueError, match="pitches"):
        animate_at_bat(too_long)
    with pytest.raises(MissingTrajectoryError):
        animate_at_bat(at_bat().assign(vy0=np.nan))


def test_at_bat_orders_pitches_even_if_given_out_of_order() -> None:
    shuffled = at_bat().iloc[[2, 0, 1]]
    fig = animate_at_bat(shuffled, frames_per_pitch=8, hold_frames=2)
    assert fig.frames[0].layout.annotations[0].text.startswith("Pitch 1 of 3 · count 0-0")
