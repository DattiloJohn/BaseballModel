"""Tests of the analytics library's hitting, discipline and rolling metrics (synthetic pitches)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.analytics_data import PitchQuery, pitch_query_sql
from src.analysis.analytics_schemas import MissingColumnsError, Qualification
from src.analysis.metrics.hitting import (
    compare_to_league,
    contact_rates,
    exit_velocity_summary,
    group_counts,
    hitting_rates,
    pull_center_oppo,
)
from src.analysis.metrics.pitch_flags import FLAG_INPUT_COLUMNS, add_pitch_flags, field_direction
from src.analysis.metrics.plate_discipline import discipline_rates, with_count
from src.analysis.metrics.rolling import rolling_rate
from src.analysis.stat_stability import WOBA_WEIGHTS


def pitch(**overrides: object) -> dict[str, object]:
    """One pitch with every input column, defaulting to a called ball in the zone's edge."""
    base: dict[str, object] = {
        "game_year": 2024, "description": "ball", "events": None, "des": None, "type": "B",
        "zone": 12, "bb_type": None, "balls": 0, "strikes": 0, "stand": "R",
        "launch_speed": np.nan, "launch_angle": np.nan, "launch_speed_angle": np.nan,
        "hc_x": np.nan, "hc_y": np.nan, "estimated_ba_using_speedangle": np.nan,
        "estimated_woba_using_speedangle": np.nan, "estimated_slg_using_speedangle": np.nan,
        "hit_distance_sc": np.nan, "batter": 1,
    }  # fmt: skip
    base.update(overrides)
    return base


def frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def ended(event: str, **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "events": event,
        "description": "hit_into_play",
        "type": "X",
        "zone": 5,
    }
    return pitch(**{**base, **overrides})


def test_counting_stats_follow_definitions() -> None:
    rows = [
        ended("single"), ended("double"), ended("home_run"), ended("field_out"),
        ended("strikeout", description="swinging_strike", type="S"),
        pitch(events="walk"), pitch(events="intent_walk"), pitch(events="hit_by_pitch"),
        ended("sac_fly"), ended("sac_bunt"),
    ]  # fmt: skip
    rates = hitting_rates(group_counts(add_pitch_flags(frame(rows)), []))
    row = rates.iloc[0]
    assert (row["pa"], row["ab"], row["hits"], row["walks"]) == (10, 5, 3, 2)
    assert row["avg"] == pytest.approx(3 / 5)
    assert row["obp"] == pytest.approx((3 + 2 + 1) / (5 + 2 + 1 + 1))
    assert row["slg"] == pytest.approx((1 + 2 + 4) / 5)
    assert row["ops"] == pytest.approx(row["obp"] + row["slg"])
    assert row["iso"] == pytest.approx(row["slg"] - row["avg"])
    assert row["babip"] == pytest.approx((3 - 1) / (5 - 1 - 1 + 1))
    assert row["k_pct"] == pytest.approx(1 / 10)
    assert row["bb_pct"] == pytest.approx(2 / 10)


def test_woba_uses_season_weights_and_excludes_intentional_walks() -> None:
    rows = [ended("single"), pitch(events="walk"), pitch(events="intent_walk"), ended("field_out")]
    rates = hitting_rates(group_counts(add_pitch_flags(frame(rows)), []))
    weights = WOBA_WEIGHTS[2024]
    assert rates["woba"].iloc[0] == pytest.approx((weights.single + weights.walk) / 3)


def test_missing_season_weights_raise() -> None:
    with pytest.raises(ValueError, match="no wOBA weights"):
        add_pitch_flags(frame([pitch(game_year=1999)]))


def test_missing_columns_are_named() -> None:
    with pytest.raises(MissingColumnsError, match="zone"):
        add_pitch_flags(frame([pitch()]).drop(columns=["zone"]))


def test_expected_stats_fall_back_to_actual_without_an_estimate() -> None:
    rows = [
        ended(
            "single", estimated_ba_using_speedangle=0.2, estimated_woba_using_speedangle=0.25,
            estimated_slg_using_speedangle=0.3,
        ),
        ended("home_run"),  # no estimate: counts as a home run
    ]  # fmt: skip
    row = hitting_rates(group_counts(add_pitch_flags(frame(rows)), [])).iloc[0]
    assert row["xba"] == pytest.approx((0.2 + 1) / 2)
    assert row["xslg"] == pytest.approx((0.3 + 4) / 2)
    assert row["xwoba"] == pytest.approx((0.25 + WOBA_WEIGHTS[2024].home_run) / 2)
    assert row["xwoba_con"] == pytest.approx(0.25)


def test_discipline_rates() -> None:
    rows = [
        pitch(description="swinging_strike", type="S", zone=5),  # zone whiff
        pitch(description="foul", type="S", zone=5),  # zone contact
        pitch(description="swinging_strike", type="S", zone=12),  # chase whiff
        pitch(description="foul", type="S", zone=12),  # chase contact
        pitch(description="ball", zone=13),  # take outside
        pitch(description="called_strike", type="S", zone=5),
        pitch(description="automatic_ball", zone=5),  # not a pitch
    ]  # fmt: skip
    row = discipline_rates(group_counts(add_pitch_flags(frame(rows)), [])).iloc[0]
    assert row["pitches"] == 6
    assert row["swing_pct"] == pytest.approx(4 / 6)
    assert row["chase_pct"] == pytest.approx(2 / 3)
    assert row["zone_swing_pct"] == pytest.approx(2 / 3)
    assert row["whiff_pct"] == pytest.approx(2 / 4)
    assert row["contact_pct"] == pytest.approx(2 / 4)
    assert row["zone_contact_pct"] == pytest.approx(1 / 2)
    assert row["out_zone_contact_pct"] == pytest.approx(1 / 2)
    assert row["csw_pct"] == pytest.approx(3 / 6)
    assert row["called_strike_pct"] == pytest.approx(1 / 2)


def test_first_pitch_and_empty_denominators() -> None:
    rows = [
        pitch(description="called_strike", type="S", balls=0, strikes=0),
        pitch(description="foul", type="S", balls=0, strikes=0),
        pitch(description="ball", balls=1, strikes=0),
    ]
    row = discipline_rates(group_counts(add_pitch_flags(frame(rows)), [])).iloc[0]
    assert row["first_pitch_strike_pct"] == pytest.approx(1.0)
    assert row["first_pitch_swing_pct"] == pytest.approx(0.5)
    assert np.isnan(row["two_strike_whiff_pct"])  # no two-strike pitch: NaN, not 0


def test_empty_frame_gives_nan_rates_not_errors() -> None:
    empty = add_pitch_flags(frame([pitch()]).iloc[0:0])
    rates = hitting_rates(group_counts(empty, []))
    assert rates["pa"].iloc[0] == 0
    assert np.isnan(rates["avg"].iloc[0])


def test_groups_split_by_key_and_keep_missing_keys() -> None:
    rows = [ended("single", pitch_type="FF"), ended("field_out", pitch_type=None)]
    rates = hitting_rates(group_counts(add_pitch_flags(frame(rows)), ["pitch_type"]))
    assert len(rates) == 2
    assert sorted(rates["avg"].tolist()) == [0.0, 1.0]


def test_contact_rates_and_exit_velocity() -> None:
    rows = [
        ended("single", launch_speed=100.0, launch_angle=10, launch_speed_angle=6,
              bb_type="line_drive", hit_distance_sc=200),
        ended("field_out", launch_speed=80.0, launch_angle=8, launch_speed_angle=1,
              bb_type="ground_ball", hit_distance_sc=50),
        ended("field_out", launch_speed=90.0, launch_angle=40, launch_speed_angle=2,
              bb_type="popup", hit_distance_sc=100, des="bunts softly"),
    ]  # fmt: skip
    flagged = add_pitch_flags(frame(rows))
    contact = contact_rates(group_counts(flagged, [])).iloc[0]
    assert contact["hard_hit_pct"] == pytest.approx(1 / 3)
    assert contact["barrel_pct"] == pytest.approx(1 / 3)
    assert contact["sweet_spot_pct"] == pytest.approx((1 + 0.5) / 3)  # 10 inside, 8 on the edge
    assert contact["gb_pct"] == pytest.approx(1 / 3)
    ev = exit_velocity_summary(flagged, []).iloc[0]
    assert ev["avg_ev"] == pytest.approx(90.0)  # the bunt (90) is excluded: (100 + 80) / 2
    assert ev["max_ev"] == 100.0
    assert ev["batted_balls"] == 2


def test_spray_direction_is_relative_to_batting_side() -> None:
    angle = pd.Series([-30.0, 0.0, 30.0])
    right = field_direction(angle, pd.Series(["R", "R", "R"]))
    left = field_direction(angle, pd.Series(["L", "L", "L"]))
    assert right.tolist() == ["pull", "center", "oppo"]
    assert left.tolist() == ["oppo", "center", "pull"]
    assert field_direction(pd.Series([np.nan]), pd.Series(["R"])).isna().all()


def test_pull_center_oppo_shares_sum_to_one() -> None:
    rows = [
        ended("single", hc_x=60.0, hc_y=150.0, launch_angle=10),  # left of centre
        ended("single", hc_x=125.42, hc_y=100.0, launch_angle=10),  # up the middle
        ended("single", hc_x=190.0, hc_y=150.0, launch_angle=10),  # right of centre
    ]
    shares = pull_center_oppo(add_pitch_flags(frame(rows)), []).iloc[0]
    assert shares["pull_pct"] + shares["center_pct"] + shares["oppo_pct"] == pytest.approx(1.0)
    assert shares["tracked_balls"] == 3


def test_compare_to_league_needs_one_row() -> None:
    rates = pd.DataFrame({"batter": [1, 2], "avg": [0.3, 0.2]})
    league = pd.DataFrame({"avg": [0.25]})
    out = compare_to_league(rates, league, ["avg"])
    assert out["avg_vs_league"].tolist() == pytest.approx([0.05, -0.05])
    with pytest.raises(ValueError, match="exactly one row"):
        compare_to_league(rates, pd.concat([league, league]), ["avg"])


def test_with_count_and_input_contract() -> None:
    labelled = with_count(frame([pitch(balls=3, strikes=2)]))
    assert labelled["count"].tolist() == ["3-2"]
    assert set(FLAG_INPUT_COLUMNS) <= set(frame([pitch()]).columns)


def test_qualification_filters_by_minimum() -> None:
    rates = pd.DataFrame({"pa": [10, 300, 500]})
    assert Qualification(column="pa", minimum=300).apply(rates)["pa"].tolist() == [300, 500]
    with pytest.raises(MissingColumnsError):
        Qualification(column="ab", minimum=1).apply(rates)


def _rolling_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "batter": [1, 1, 1, 2, 2, 1, 1, 2],
            "value": [1.0, 0.0, 1.0, 5.0, 7.0, 1.0, 0.0, 9.0],
            "counts": [1, 1, 0, 1, 1, 1, 1, 1],
        }
    )


def test_rolling_rate_is_per_player_and_skips_non_events() -> None:
    events = _rolling_events()
    rolled = rolling_rate(events, "value", "counts", window=2, by=["batter"])
    assert 2 not in rolled.index  # not an event
    assert rolled[1] == pytest.approx(0.5)  # batter 1: 1, 0
    assert rolled[4] == pytest.approx(6.0)  # batter 2: 5, 7
    assert rolled[5] == pytest.approx(0.5)  # batter 1: 0, 1 (the row-2 non-event is skipped)
    assert np.isnan(rolled[0])  # window not yet full


def test_rolling_rate_lag_one_never_sees_the_current_event() -> None:
    events = _rolling_events()
    lagged = rolling_rate(events, "value", "counts", window=2, by=["batter"], lag_one=True)
    assert np.isnan(lagged[1])  # only one earlier event
    assert lagged[5] == pytest.approx(0.5)  # events 0 and 1 of batter 1
    # changing the current and later values must not move earlier-or-equal rows
    changed = events.copy()
    changed.loc[5:, "value"] = 1000.0
    again = rolling_rate(changed, "value", "counts", window=2, by=["batter"], lag_one=True)
    assert np.allclose(again[:5], lagged[:5], equal_nan=True)
    assert again[5] == pytest.approx(lagged[5])


def test_rolling_rate_validates_arguments() -> None:
    events = _rolling_events()
    with pytest.raises(ValueError, match="window"):
        rolling_rate(events, "value", "counts", window=0)
    with pytest.raises(ValueError, match="min_events"):
        rolling_rate(events, "value", "counts", window=3, min_events=4)


def test_pitch_query_sql_filters_and_orders() -> None:
    sql = pitch_query_sql(PitchQuery(batters=(660271,), seasons=(2024, 2025)))
    assert "p.batter IN (660271)" in sql
    assert "p.game_year IN (2024, 2025)" in sql
    assert "silver.pitches" in sql
    assert "ORDER BY g.game_date, p.game_pk, p.at_bat_number, p.pitch_number" in sql
    assert "isolated.pitches_all" in pitch_query_sql(PitchQuery(include_isolated=True))
    # 2026 plate location is moved back to the front of the plate
    assert "game_year >= 2026" in sql


def test_pitch_query_rejects_unsafe_column_names() -> None:
    with pytest.raises(ValueError, match="not plain column names"):
        PitchQuery(columns=("game_pk; DROP TABLE x",))


def test_large_counts_do_not_wrap_around() -> None:
    """Regression: 113 walks + 20 intentional walks summed to -123 when flags were int8."""
    rows = [pitch(events="walk") for _ in range(113)] + [
        pitch(events="intent_walk") for _ in range(20)
    ]
    for _ in range(300):
        rows.append(ended("single"))
    rates = hitting_rates(group_counts(add_pitch_flags(frame(rows)), ["batter"]))
    assert rates["walks"].iloc[0] == 133
    assert rates["bb_pct"].iloc[0] == pytest.approx(133 / 433)
    assert rates["hits"].iloc[0] == 300


def test_flagging_twice_replaces_the_flags_instead_of_duplicating_columns() -> None:
    once = add_pitch_flags(frame([ended("single"), pitch(description="swinging_strike")]))
    twice = add_pitch_flags(once)
    assert not twice.columns.duplicated().any()
    assert list(twice.columns) == list(once.columns)
    pd.testing.assert_frame_equal(once, twice)
