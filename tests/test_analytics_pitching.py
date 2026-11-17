"""Tests of the pitching, pitch-shape and arsenal metrics (synthetic pitches)."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.analysis.analytics_data import PitchQuery, pitch_query_sql
from src.analysis.analytics_schemas import DataUnavailableError, MissingColumnsError
from src.analysis.metrics.arsenal import arsenal_table, compare_arsenals, shape_means
from src.analysis.metrics.pitch_flags import add_pitch_flags
from src.analysis.metrics.pitch_shape import (
    add_pitch_shape,
    circular_mean_degrees,
    release_consistency,
)
from src.analysis.metrics.pitching import (
    add_pitching_context,
    earned_run_average,
    game_log_volatility,
    group_pitching_counts,
    incomplete_games,
    league_hr_per_fly_ball,
    pitching_rates,
    siera,
)
from src.statcast.pitch_trajectory import PLATE_FRONT_FT, flight_time_sql
from tests.test_analytics_metrics import pitch


def game(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Pitches of one game in play order, with the context columns filled in."""
    base: dict[str, object] = {
        "game_pk": 1, "inning": 1, "inning_topbot": "Top", "outs_when_up": 0, "bat_score": 0,
        "post_bat_score": 0, "fld_score": 0, "post_fld_score": 0, "post_home_score": 0,
        "post_away_score": 0, "n_thruorder_pitcher": 1, "on_1b": np.nan, "on_2b": np.nan,
        "on_3b": np.nan, "pitcher": 10, "at_bat_number": 1, "pitch_number": 1, "delta_run_exp": 0.0,
    }  # fmt: skip
    frame = pd.DataFrame([{**pitch(), **base, **row} for row in rows])
    frame["pitch_number"] = frame.groupby(["game_pk", "at_bat_number"]).cumcount() + 1
    return frame


def context(rows: list[dict[str, object]]) -> pd.DataFrame:
    return add_pitching_context(add_pitch_flags(game(rows)))


def test_outs_include_outs_on_the_bases() -> None:
    rows = [
        {"at_bat_number": 1, "events": "field_out", "description": "hit_into_play"},  # 1 out
        # at-bat 2: a runner is caught stealing between pitches, so the next pitch shows 2 outs
        {"at_bat_number": 2, "outs_when_up": 1, "description": "ball"},
        {"at_bat_number": 2, "outs_when_up": 2, "events": "strikeout", "description": "swinging_strike"},
    ]  # fmt: skip
    out = context(rows)
    assert out["outs"].tolist() == [1, 1, 1]  # field out, the caught stealing, the strikeout
    assert out["outs"].sum() == 3


def test_a_half_inning_ending_on_the_bases_is_credited_to_the_last_pitcher() -> None:
    rows = [
        {"at_bat_number": 1, "outs_when_up": 2, "description": "ball"},  # then caught stealing
        {"at_bat_number": 2, "inning_topbot": "Bot", "outs_when_up": 0, "description": "ball"},
    ]  # fmt: skip
    out = context(rows)
    assert out["outs"].iloc[0] == 1  # 3 - 2 outs, no plate-appearance event at all


def test_the_games_last_half_inning_uses_the_play_not_a_third_out() -> None:
    rows = [
        {"inning": 9, "inning_topbot": "Bot", "outs_when_up": 1, "events": "single",
         "description": "hit_into_play", "bat_score": 3, "post_bat_score": 4},
    ]  # fmt: skip
    out = context(rows)
    assert out["outs"].iloc[0] == 0  # a walk-off ends the game before three outs
    assert out["runs_allowed"].iloc[0] == 1


def test_runs_are_credited_to_the_pitch_before_they_score() -> None:
    rows = [
        {"at_bat_number": 1, "description": "ball", "pitcher": 10},  # then a wild pitch scores one
        {"at_bat_number": 1, "description": "ball", "bat_score": 1, "pitcher": 11},
        {"at_bat_number": 1, "description": "hit_into_play", "events": "home_run", "bat_score": 1,
         "post_bat_score": 3, "pitcher": 11},
    ]  # fmt: skip
    out = context(rows)
    assert out["runs_allowed"].tolist() == [1, 0, 2]
    assert out.groupby("pitcher")["runs_allowed"].sum().to_dict() == {10: 1, 11: 2}


def test_role_times_through_order_pitch_count_and_runners() -> None:
    rows: list[dict[str, object]] = [{"pitcher": 10, "at_bat_number": 1} for _ in range(30)]
    rows += [{"pitcher": 11, "at_bat_number": 2, "on_2b": 5, "n_thruorder_pitcher": 6}]
    rows += [{"pitcher": 20, "inning_topbot": "Bot", "at_bat_number": 3, "on_1b": 7}]
    out = context(rows)
    assert out.loc[out["pitcher"] == 10, "role"].unique().tolist() == ["SP"]
    assert out.loc[out["pitcher"] == 11, "role"].tolist() == ["RP"]
    assert out.loc[out["pitcher"] == 20, "role"].tolist() == ["SP"]  # the other side's starter
    assert out["pitch_count_bucket"].iloc[0] == "1-25"
    assert out["pitch_count_bucket"].iloc[29] == "26-50"
    assert out["times_through_order"].iloc[30] == 4  # capped
    assert out.loc[out["pitcher"] == 11, "risp"].tolist() == [1]
    assert out.loc[out["pitcher"] == 20, "runners"].tolist() == ["on"]
    assert out.loc[out["pitcher"] == 20, "pitching_home"].tolist() == [0]
    assert (
        out.loc[out["pitcher"] == 10, "pitching_home"].iloc[0] == 1
    )  # the home team pitches in the top


def test_context_names_missing_columns() -> None:
    with pytest.raises(MissingColumnsError, match="outs_when_up"):
        add_pitching_context(add_pitch_flags(game([{}])).drop(columns=["outs_when_up"]))


def _line() -> pd.DataFrame:
    """Nine batters faced, seven outs: 2 K, 1 BB, 1 IBB, 1 HR, 2 singles, a double, 2 flyouts."""
    rows: list[dict[str, object]] = []
    events = [
        ("strikeout", "swinging_strike"), ("strikeout", "swinging_strike"), ("walk", "ball"),
        ("intent_walk", "ball"), ("home_run", "hit_into_play"), ("single", "hit_into_play"),
        ("single", "hit_into_play"), ("double", "hit_into_play"), ("field_out", "hit_into_play"),
        ("field_out", "hit_into_play"),
    ]  # fmt: skip
    for number, (event, description) in enumerate(events, start=1):
        rows.append(
            {"at_bat_number": number, "events": event, "description": description,
             "type": "X" if description == "hit_into_play" else "S" if "strike" in description else "B",
             "bb_type": "fly_ball" if event == "field_out" else None,
             "outs_when_up": min(number // 4, 2), "inning": 1 + number // 6}
        )  # fmt: skip
    return add_pitching_context(add_pitch_flags(game(rows)))


def test_pitching_rates_follow_definitions() -> None:
    flagged = _line()
    flagged["outs"] = [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]  # set outs directly: 4 outs
    flagged["runs_allowed"] = [0, 0, 0, 0, 2, 0, 0, 1, 0, 0]
    rates = pitching_rates(
        group_pitching_counts(flagged, []), fip_constant=3.0, league_hr_fb=0.103
    ).iloc[0]
    assert rates["ip"] == pytest.approx(4 / 3)
    assert rates["k_pct"] == pytest.approx(2 / 10)
    assert rates["bb_pct"] == pytest.approx(2 / 10)
    assert rates["whip"] == pytest.approx((2 + 4) / (4 / 3))
    assert rates["k9"] == pytest.approx(2 / (4 / 3) * 9)
    assert rates["ra9"] == pytest.approx(3 / (4 / 3) * 9)
    assert rates["fip"] == pytest.approx(
        (13 * 1 + 3 * 2 - 2 * 2) / (4 / 3) + 3.0
    )  # two walks, one of them intentional: the constant is derived with all walks
    on_base = 4 + 2
    assert rates["lob_pct"] == pytest.approx((on_base - 3) / (on_base - 1.4))
    assert rates["xfip"] == pytest.approx((13 * 2 * 0.103 + 3 * 2 - 2 * 2) / (4 / 3) + 3.0)


def test_pitching_rates_zero_innings_is_nan_not_infinite() -> None:
    flagged = _line()
    flagged["outs"] = 0
    flagged["runs_allowed"] = 0
    rates = pitching_rates(group_pitching_counts(flagged, []), fip_constant=3.0).iloc[0]
    assert np.isnan(rates["fip"]) and np.isnan(rates["whip"]) and np.isnan(rates["ra9"])


def test_fip_constant_by_season_and_unknown_season() -> None:
    flagged = _line()
    counts = group_pitching_counts(flagged, ["game_year"])
    default = pitching_rates(counts).iloc[0]["fip"]  # the project's 2024 constant
    custom = pitching_rates(counts, fip_constant={2024: 3.166}).iloc[0]["fip"]
    assert default == pytest.approx(custom)
    with pytest.raises(ValueError, match="no FIP constant"):
        pitching_rates(counts, fip_constant={1999: 3.0})


def test_unavailable_metrics_say_why() -> None:
    with pytest.raises(DataUnavailableError, match="earned runs"):
        earned_run_average()
    with pytest.raises(DataUnavailableError, match="SIERA"):
        siera()


def test_game_log_volatility() -> None:
    log = pd.DataFrame({"pitcher": [1, 1, 1, 2], "k9": [8.0, 10.0, 12.0, 9.0]})
    out = game_log_volatility(log, "k9", ["pitcher"]).set_index("pitcher")
    assert out.loc[1, "mean"] == pytest.approx(10.0)
    assert out.loc[1, "sd"] == pytest.approx(2.0)
    assert out.loc[1, "cv"] == pytest.approx(0.2)
    assert pd.isna(out.loc[2, "sd"])  # one game has no spread


def shaped_pitch(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "pfx_z": 1.25, "api_break_x_arm": 0.5, "api_break_z_with_gravity": 1.5,
        "vx0": 2.0, "vy0": -135.0, "vz0": -4.0, "ax": -5.0, "ay": 28.0, "az": -17.0,
    }  # fmt: skip
    return {**base, **overrides}


def test_shape_converts_feet_to_inches() -> None:
    out = add_pitch_shape(pd.DataFrame([shaped_pitch()]))
    assert out["ivb_in"].iloc[0] == pytest.approx(15.0)
    assert out["arm_side_break_in"].iloc[0] == pytest.approx(6.0)
    assert out["drop_in"].iloc[0] == pytest.approx(18.0)


def test_approach_angle_matches_the_trajectory_and_the_repo_flight_time() -> None:
    row = shaped_pitch()
    out = add_pitch_shape(pd.DataFrame([row]))
    connection = duckdb.connect()
    connection.execute(
        "CREATE TABLE t AS SELECT ?::DOUBLE AS vy0, ?::DOUBLE AS ay", [row["vy0"], row["ay"]]
    )
    time = connection.execute(f"SELECT {flight_time_sql('t', PLATE_FRONT_FT)} FROM t").fetchone()
    assert time is not None
    vy = float(row["vy0"]) + float(row["ay"]) * time[0]  # type: ignore[arg-type]
    vz = float(row["vz0"]) + float(row["az"]) * time[0]  # type: ignore[arg-type]
    assert out["vaa_deg"].iloc[0] == pytest.approx(np.degrees(np.arctan2(vz, -vy)))
    assert out["vaa_deg"].iloc[0] < 0  # a pitch comes down


def test_a_flatter_pitch_has_a_flatter_approach_angle() -> None:
    steep = add_pitch_shape(pd.DataFrame([shaped_pitch(vz0=-8.0, az=-20.0)]))
    flat = add_pitch_shape(pd.DataFrame([shaped_pitch(vz0=2.0, az=-10.0)]))
    assert flat["vaa_deg"].iloc[0] > steep["vaa_deg"].iloc[0]


def test_missing_trajectory_gives_nan_angles() -> None:
    out = add_pitch_shape(pd.DataFrame([shaped_pitch(vy0=np.nan, vz0=np.nan)]))
    assert np.isnan(out["vaa_deg"].iloc[0]) and np.isnan(out["haa_deg"].iloc[0])


def test_circular_mean_wraps() -> None:
    assert circular_mean_degrees(pd.Series([350.0, 10.0])) == pytest.approx(0.0, abs=1e-9) or (
        circular_mean_degrees(pd.Series([350.0, 10.0])) == pytest.approx(360.0, abs=1e-9)
    )
    assert circular_mean_degrees(pd.Series([90.0, 100.0])) == pytest.approx(95.0)
    assert np.isnan(circular_mean_degrees(pd.Series([0.0, 180.0])))
    assert np.isnan(circular_mean_degrees(pd.Series([], dtype="float64")))


def test_release_consistency_drops_small_groups() -> None:
    rng = np.random.default_rng(0)
    steady = pd.DataFrame({"pitcher": 1, "release_pos_x": rng.normal(-2, 0.05, 30),
                           "release_pos_z": rng.normal(6, 0.05, 30), "release_extension": 6.5})  # fmt: skip
    wild = steady.assign(pitcher=2, release_pos_x=rng.normal(-2, 0.4, 30))
    few = steady.head(5).assign(pitcher=3)
    out = release_consistency(pd.concat([steady, wild, few]), ["pitcher"], minimum=20)
    assert out["pitcher"].tolist() == [1, 2]
    spread = out.set_index("pitcher")["release_spread_in"]
    assert spread[2] > spread[1]


def _arsenal_pitches() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for pitcher, mix in ((1, {"FF": 6, "SL": 4}), (2, {"FF": 3, "CH": 7})):
        for pitch_type, count in mix.items():
            for index in range(count):
                whiff = pitch_type != "FF" and index % 2 == 0
                rows.append(
                    {
                        **shaped_pitch(),
                        "pitcher": pitcher,
                        "pitch_type": pitch_type,
                        "description": "swinging_strike" if whiff else "ball",
                        "zone": 12,
                        "release_speed": 95.0 if pitch_type == "FF" else 85.0,
                        "release_spin_rate": 2200,
                        "spin_axis": 200,
                        "release_extension": 6.5,
                        "release_pos_x": -2.0,
                        "release_pos_z": 6.0,
                        "delta_run_exp": -0.1 if whiff else 0.05,
                        "stand": "R" if index % 2 else "L",
                    }
                )
    return add_pitch_shape(add_pitch_flags(game(rows)))


def test_arsenal_usage_velocity_and_results() -> None:
    table = arsenal_table(_arsenal_pitches())
    usage = table.groupby("pitcher")["usage_pct"].sum()
    assert usage.tolist() == pytest.approx([1.0, 1.0])
    row = table[(table["pitcher"] == 1) & (table["pitch_type"] == "SL")].iloc[0]
    assert row["pitches"] == 4
    assert row["usage_pct"] == pytest.approx(0.4)
    assert row["avg_velo"] == pytest.approx(85.0)
    assert row["avg_ivb_in"] == pytest.approx(15.0)
    assert row["whiff_pct"] == pytest.approx(1.0)  # every swing missed
    assert row["runs_saved_per_100"] == pytest.approx(-100 * np.mean([-0.1, 0.05, -0.1, 0.05]))
    assert row["avg_spin_axis_deg"] == pytest.approx(200.0)


def test_arsenal_by_batter_side_and_minimum() -> None:
    pitches = _arsenal_pitches()
    split = arsenal_table(
        pitches, by=("pitcher", "stand", "pitch_type"), usage_within=("pitcher", "stand")
    )
    assert split.groupby(["pitcher", "stand"])["usage_pct"].sum().tolist() == pytest.approx(
        [1.0] * 4
    )
    small = arsenal_table(pitches, minimum_pitches=5)
    assert (small["pitches"] >= 5).all()
    first = small[(small["pitcher"] == 1) & (small["pitch_type"] == "FF")]
    assert first["usage_pct"].iloc[0] == pytest.approx(0.6)  # usage is computed before the cut
    with pytest.raises(ValueError, match="subset"):
        arsenal_table(pitches, usage_within=("stand",))


def test_compare_arsenals_two_pitchers() -> None:
    table = arsenal_table(_arsenal_pitches())
    out = compare_arsenals(table, [1, 2], ["usage_pct"]).set_index("pitch_type")
    assert out.loc["FF", "usage_pct_diff"] == pytest.approx(0.3 - 0.6)
    assert pd.isna(out.loc["SL", "usage_pct_diff"])  # only pitcher 1 throws a slider
    with pytest.raises(ValueError, match="at least two"):
        compare_arsenals(table, [1], ["usage_pct"])
    with pytest.raises(ValueError, match="no arsenal rows"):
        compare_arsenals(table, [1, 99], ["usage_pct"])


def test_shape_means_need_their_columns() -> None:
    with pytest.raises(MissingColumnsError):
        shape_means(pd.DataFrame({"pitcher": [1]}), ["pitcher"])


def test_whole_games_query_selects_every_pitch_of_matching_games() -> None:
    sql = pitch_query_sql(PitchQuery(pitchers=(669373,), seasons=(2024,), whole_games=True))
    assert "p.game_pk IN (SELECT p.game_pk FROM silver.pitches p WHERE" in sql
    assert "p.pitcher IN (669373)" in sql
    plain = pitch_query_sql(PitchQuery(whole_games=True))
    assert "WHERE TRUE" in plain


def test_a_hit_that_ends_the_inning_on_a_runner_out_still_makes_three_outs() -> None:
    """A single with a runner thrown out for the third out: the event alone says 0 outs."""
    rows = [
        {"inning": 3, "outs_when_up": 2, "events": "single", "description": "hit_into_play"},
        {"inning": 3, "inning_topbot": "Bot", "at_bat_number": 2, "description": "ball"},
        {"inning": 9, "inning_topbot": "Bot", "at_bat_number": 3, "description": "ball"},
    ]
    out = context(rows)
    assert out["outs"].iloc[0] == 1  # the one out left to three


def test_a_walk_off_is_decided_by_the_score_not_the_inning() -> None:
    walk_off = {
        "inning": 9, "inning_topbot": "Bot", "outs_when_up": 2, "events": "single",
        "description": "hit_into_play", "bat_score": 3, "post_bat_score": 4, "fld_score": 3,
        "post_fld_score": 3,
    }  # fmt: skip
    assert context([walk_off])["outs"].iloc[0] == 0  # home went ahead: the inning never ended
    lost = {**walk_off, "post_bat_score": 3, "events": "field_out"}
    assert context([lost])["outs"].iloc[0] == 1  # the home team made the last out


def test_a_game_ended_before_the_ninth_uses_the_play_not_three_outs() -> None:
    called = {"inning": 6, "outs_when_up": 0, "events": "field_out", "description": "hit_into_play"}
    assert context([called])["outs"].iloc[0] == 1  # rain: the inning stopped at one out


def test_a_run_posted_only_on_the_next_half_inning_still_counts() -> None:
    """Statcast sometimes posts a run that scored on the inning-ending play a half inning late."""
    rows = [
        {"inning": 1, "at_bat_number": 1, "outs_when_up": 2, "events": "field_out", "description": "hit_into_play"},
        {"inning": 1, "inning_topbot": "Bot", "at_bat_number": 2, "description": "ball"},
        {"inning": 2, "at_bat_number": 3, "bat_score": 1, "description": "ball"},  # the away score is now 1
    ]  # fmt: skip
    out = context(rows)
    assert out["runs_allowed"].tolist() == [1, 0, 0]


def test_incomplete_games_are_the_ones_that_end_tied() -> None:
    rows: list[dict[str, object]] = [
        {"game_pk": 1, "post_home_score": 3, "post_away_score": 3},
        {"game_pk": 2, "post_home_score": 4, "post_away_score": 3},
    ]
    assert incomplete_games(game(rows)) == [1]
    with pytest.raises(MissingColumnsError, match="post_home_score"):
        incomplete_games(game(rows).drop(columns=["post_home_score"]))


def test_xfip_needs_a_league_rate_and_it_comes_from_the_league_counts() -> None:
    counts = group_pitching_counts(_line().assign(outs=1, runs_allowed=0), ["game_year"])
    assert "xfip" not in pitching_rates(counts, fip_constant=3.0).columns  # no silent default
    league = pd.DataFrame(
        {"game_year": [2023, 2024], "home_run": [10, 20], "fb": [60, 70], "pu": [40, 30]}
    )
    by_season = league_hr_per_fly_ball(league)
    assert isinstance(by_season, dict) and by_season == pytest.approx({2023: 0.1, 2024: 0.2})
    assert league_hr_per_fly_ball(league.drop(columns="game_year")) == pytest.approx(0.15)
    with_rate = pitching_rates(counts, fip_constant=3.0, league_hr_fb={2024: 0.2})
    assert np.isfinite(with_rate["xfip"].iloc[0])
    with pytest.raises(ValueError, match="no league HR/FB"):
        pitching_rates(counts, fip_constant=3.0, league_hr_fb={1999: 0.1})
