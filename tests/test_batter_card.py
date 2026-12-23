"""Tests for src/players/batter_card.py on hand-made pitches and leaderboards."""

from __future__ import annotations

import unittest
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.analysis import stat_stability
from src.players import batter_card as bc

PITCH_COLUMNS = (
    "game_date", "batter", "events", "description", "des", "zone", "launch_speed",
    "launch_angle", "launch_speed_angle", "bat_speed", "woba_value", "woba_denom",
    "estimated_woba_using_speedangle", "estimated_ba_using_speedangle",
    "estimated_slg_using_speedangle", "vx0", "vy0", "vz0", "ax", "ay", "az", "bb_type",
    "swing_length", "stand", "hc_x", "hc_y", "p_throws",
)  # fmt: skip


def pitch(**values: Any) -> dict[str, Any]:
    """One pitch of batter 1 in 2026: a ball taken in the zone unless ``values`` says otherwise.

    The flight constants give a pitch that crosses the plate at about 82 mph.
    """
    row: dict[str, Any] = dict.fromkeys(PITCH_COLUMNS)
    row.update(
        game_date="2026-05-01", batter=1, description="ball", zone=5,
        vx0=0.0, vy0=-130.0, vz0=0.0, ax=0.0, ay=25.0, az=0.0,
    )  # fmt: skip
    row.update(values)
    return row


def ball_in_play(events: str, speed: float, angle: int, **values: Any) -> dict[str, Any]:
    """A plate appearance ending on a batted ball."""
    row: dict[str, Any] = {
        "events": events, "description": "hit_into_play", "des": "He lines out.",
        "launch_speed": speed, "launch_angle": angle, "launch_speed_angle": 4,
        "woba_value": 0.0, "woba_denom": 1,
        "estimated_woba_using_speedangle": 0.5, "estimated_ba_using_speedangle": 0.4,
        "estimated_slg_using_speedangle": 0.8,
    }  # fmt: skip
    row.update(values)
    return pitch(**row)


def totals(rows: list[dict[str, Any]], by_hand: bool = False) -> pd.DataFrame:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    connection.register("rows_frame", pd.DataFrame(rows, columns=list(PITCH_COLUMNS)))
    connection.execute(
        "CREATE TABLE silver.pitches AS SELECT * REPLACE (CAST(game_date AS DATE) AS game_date, "
        "CAST(events AS VARCHAR) AS events, CAST(des AS VARCHAR) AS des, "
        "CAST(zone AS INTEGER) AS zone, CAST(launch_speed AS DOUBLE) AS launch_speed, "
        "CAST(bat_speed AS DOUBLE) AS bat_speed, CAST(bb_type AS VARCHAR) AS bb_type, "
        "CAST(stand AS VARCHAR) AS stand, CAST(swing_length AS DOUBLE) AS swing_length, "
        "CAST(hc_x AS DOUBLE) AS hc_x, CAST(hc_y AS DOUBLE) AS hc_y, "
        "CAST(p_throws AS VARCHAR) AS p_throws) FROM rows_frame"
    )
    return connection.execute(bc.batting_totals_sql(by_hand=by_hand)).df()


class TestBattingValues(unittest.TestCase):
    def test_swings_are_the_projects_savant_sets(self) -> None:
        self.assertEqual(bc.SWINGS, stat_stability.SAVANT_SWING_DESCRIPTIONS)
        self.assertEqual(bc.WHIFFS, stat_stability.SAVANT_WHIFF_DESCRIPTIONS)

    def test_rates_follow_the_card_denominators(self) -> None:
        rows = [
            ball_in_play("home_run", 110.0, 28, launch_speed_angle=6, woba_value=2.0),
            ball_in_play("field_out", 90.0, 32),
            pitch(events="strikeout", description="swinging_strike", zone=13, woba_value=0.0,
                  woba_denom=1, estimated_woba_using_speedangle=0.0),
            pitch(events="walk", woba_value=0.7, woba_denom=1,
                  estimated_woba_using_speedangle=0.7),
            pitch(events="intent_walk", description="automatic_ball", zone=14),
            pitch(events="catcher_interf", description="foul", woba_value=0.7, woba_denom=1),
            pitch(events="truncated_pa"),
            pitch(zone=14),
        ]  # fmt: skip
        values = bc.batting_values(totals(rows)).iloc[0]
        self.assertEqual(values["pa"], 6)  # every ending event but the truncated one
        self.assertAlmostEqual(values["k_pct"], 100 / 6)
        self.assertAlmostEqual(values["bb_pct"], 200 / 6)  # walks include the intentional one
        # xwOBA: the two balls in play, the strikeout and the walk; not the interference
        self.assertAlmostEqual(values["xwoba"], (0.5 + 0.5 + 0.0 + 0.7) / 4)
        self.assertAlmostEqual(values["xba"], 0.8 / 3)  # three at bats
        self.assertAlmostEqual(values["xslg"], 1.6 / 3)
        self.assertAlmostEqual(values["barrel_pct"], 50.0)
        self.assertAlmostEqual(values["hard_hit_pct"], 50.0)
        self.assertAlmostEqual(values["sweet_spot_pct"], 75.0)  # 28 counts 1, 32 counts a half
        self.assertAlmostEqual(values["whiff_pct"], 25.0)  # swings: 2 in play, 1 miss, 1 foul
        self.assertAlmostEqual(values["chase_pct"], 50.0)  # the pitch-clock ball is no pitch

    def test_an_at_bat_without_an_estimate_leaves_the_expected_stats_only(self) -> None:
        untracked = {"estimated_ba_using_speedangle": None, "estimated_slg_using_speedangle": None}
        rows = [
            ball_in_play("single", 90.0, 10),
            ball_in_play("double", 95.0, 20, **untracked),
            pitch(events="strikeout", description="swinging_strike"),
        ]
        row = totals(rows)
        self.assertEqual((row.loc[0, "ab"], row.loc[0, "expected_ab"]), (3, 2))
        values = bc.batting_values(row).iloc[0]
        self.assertAlmostEqual(values["xba"], 0.4 / 2)
        self.assertAlmostEqual(values["xslg"], 0.8 / 2)
        self.assertAlmostEqual(values["xiso"], 0.4 / 2)
        self.assertAlmostEqual(values["avg"], 2 / 3)  # the real average keeps the at-bat
        self.assertAlmostEqual(values["slg"], 3 / 3)
        # expected on-base still counts that ball as it ended
        self.assertAlmostEqual(values["xobp"], (0.4 + 1.0) / 3)

    def test_only_untracked_at_bats_give_no_expected_average(self) -> None:
        rows = [ball_in_play("single", 90.0, 10, estimated_ba_using_speedangle=None,
                             estimated_slg_using_speedangle=None)]  # fmt: skip
        values = bc.batting_values(totals(rows)).iloc[0]
        self.assertTrue(pd.isna(values["xba"]))
        self.assertAlmostEqual(values["avg"], 1.0)

    def test_a_catchers_interference_is_a_swing_but_not_a_batted_ball(self) -> None:
        rows = [
            ball_in_play("field_out", 80.0, 40),
            ball_in_play("catcher_interf", 100.0, 20, launch_speed_angle=None,
                         woba_value=0.7),
        ]  # fmt: skip
        row = totals(rows)
        self.assertEqual((row.loc[0, "balls_in_play"], row.loc[0, "swings"]), (1, 2))
        values = bc.batting_values(row).iloc[0]
        self.assertAlmostEqual(values["exit_velocity"], 80.0)
        self.assertAlmostEqual(values["max_exit_velocity"], 80.0)
        self.assertAlmostEqual(values["hard_hit_pct"], 0.0)
        self.assertAlmostEqual(values["launch_angle"], 40.0)
        self.assertEqual(values["pa"], 2)  # still a plate appearance

    def test_bunts_leave_the_exit_velocity_only(self) -> None:
        rows = [
            ball_in_play("field_out", 100.0, 10),
            ball_in_play("single", 30.0, -20, des="He singles on a bunt."),
        ]
        values = bc.batting_values(totals(rows)).iloc[0]
        self.assertAlmostEqual(values["exit_velocity"], 100.0)
        self.assertAlmostEqual(values["hard_hit_pct"], 50.0)

    def test_the_slowest_tenth_of_swings_is_left_out_unless_hit_hard(self) -> None:
        swings = [pitch(description="foul", bat_speed=float(speed)) for speed in range(70, 80)]
        slow_hit_hard = ball_in_play("single", 95.0, 10, bat_speed=61.0)
        slow_miss = pitch(description="swinging_strike", bat_speed=40.0)
        row = totals([*swings, slow_hit_hard, slow_miss]).iloc[0]
        self.assertEqual(row["competitive_swings"], 11)  # all but the 40 mph miss
        self.assertAlmostEqual(row["bat_speed_sum"], sum(range(70, 80)) + 61.0)

    def test_squared_up_needs_eighty_percent_of_the_best_exit_speed(self) -> None:
        # best = 1.23 * 70 + 0.23 * about 82 = about 105 mph, so the bar is about 84 mph
        rows = [
            ball_in_play("single", 90.0, 10, bat_speed=70.0),
            ball_in_play("field_out", 70.0, 10, bat_speed=70.0),
            pitch(description="swinging_strike", bat_speed=50.0),  # the slowest swing, left out
        ]
        values = bc.batting_values(totals(rows)).iloc[0]
        self.assertAlmostEqual(values["squared_up_pct"], 50.0)

    def test_a_hitter_without_swings_has_empty_swing_rates(self) -> None:
        values = bc.batting_values(totals([pitch(events="walk", woba_value=0.7, woba_denom=1)]))
        self.assertTrue(pd.isna(values.loc[0, "whiff_pct"]))
        self.assertTrue(pd.isna(values.loc[0, "bat_speed"]))
        self.assertTrue(pd.isna(values.loc[0, "xba"]))  # no at bat


class TestAddedStatistics(unittest.TestCase):
    def test_slash_line_expected_values_and_power(self) -> None:
        rows = [
            ball_in_play("home_run", 110.0, 28, launch_speed_angle=6, woba_value=2.0),
            ball_in_play("single", 90.0, 10, woba_value=0.9),
            ball_in_play("field_out", 80.0, 40),
            ball_in_play("sac_fly", 95.0, 30),
            pitch(events="strikeout", description="swinging_strike", woba_value=0.0, woba_denom=1,
                  estimated_woba_using_speedangle=0.0),
            pitch(events="walk", woba_value=0.7, woba_denom=1),
            pitch(events="intent_walk", description="automatic_ball"),
            pitch(events="hit_by_pitch", description="hit_by_pitch", woba_value=0.7,
                  woba_denom=1),
        ]  # fmt: skip
        values = bc.batting_values(totals(rows)).iloc[0]
        self.assertAlmostEqual(values["avg"], 2 / 4)  # 4 at bats
        self.assertAlmostEqual(values["obp"], 5 / 8)  # 2 hits, 2 walks, 1 hit batter; 4+2+1+1
        self.assertAlmostEqual(values["slg"], 5 / 4)
        self.assertAlmostEqual(values["iso"], 3 / 4)
        self.assertAlmostEqual(values["babip"], 1 / 3)  # (2-1) / (4 - 1 K - 1 HR + 1 SF)
        self.assertEqual((values["home_runs"], values["barrels"]), (1, 1))
        self.assertAlmostEqual(values["max_exit_velocity"], 110.0)
        self.assertAlmostEqual(values["woba"], (2.0 + 0.9 + 0.7 + 0.7) / 7)
        # expected values leave the intentional walk out; xBA counts balls in play in at bats
        self.assertAlmostEqual(values["xobp"], (1.2 + 1 + 1) / 6)  # no sacrifice fly in it
        self.assertAlmostEqual(values["xiso"], values["xslg"] - values["xba"])

    def test_batted_ball_mix_spray_and_swing_tendencies(self) -> None:
        # home plate is at (125.42, 198.27); a right-handed hitter pulls to the left (smaller x)
        rows = [
            ball_in_play("single", 90.0, 5, bb_type="ground_ball", stand="R", hc_x=60.0,
                         hc_y=120.0, bat_speed=70.0, swing_length=7.0),
            ball_in_play("field_out", 90.0, 35, bb_type="fly_ball", stand="R", hc_x=190.0,
                         hc_y=120.0, bat_speed=72.0, swing_length=8.0),
            ball_in_play("single", 20.0, -30, bb_type="ground_ball", stand="R", hc_x=60.0,
                         hc_y=120.0, des="He singles on a bunt."),
            pitch(description="swinging_strike", zone=5),
            pitch(description="called_strike", zone=5),
            pitch(description="ball", zone=12),
        ]  # fmt: skip
        values = bc.batting_values(totals(rows)).iloc[0]
        self.assertAlmostEqual(values["ground_ball_pct"], 50.0)  # the bunt counts in no mix
        self.assertAlmostEqual(values["fly_ball_pct"], 50.0)
        self.assertAlmostEqual(values["pull_pct"], 50.0)
        self.assertAlmostEqual(values["oppo_pct"], 50.0)
        self.assertAlmostEqual(values["launch_angle"], 20.0)
        self.assertAlmostEqual(values["swing_pct"], 400 / 6)
        self.assertAlmostEqual(values["zone_swing_pct"], 80.0)  # 4 of 5 zone pitches
        self.assertAlmostEqual(values["zone_contact_pct"], 75.0)
        self.assertGreater(values["swing_length"], 6.9)

    def test_the_default_rows_come_first_and_extras_are_marked(self) -> None:
        self.assertEqual(bc.STATISTICS[:20], bc.DEFAULT_STATISTICS)
        self.assertTrue(all(item.shown_by_default for item in bc.DEFAULT_STATISTICS))
        self.assertFalse(any(item.shown_by_default for item in bc.EXTRAS))
        labels = [item.label for item in bc.STATISTICS]
        self.assertEqual(len(labels), len(set(labels)))
        keys = {item.key for item in bc.EXTRAS if item.in_splits}  # season totals come from a board
        self.assertTrue(keys <= set(bc.batting_values(totals([pitch(events="walk")])).columns))

    def test_a_neutral_statistic_ranks_higher_values_higher(self) -> None:
        frame = season_frame()
        frame["pull_pct"] = [10.0, 30.0, 20.0, 25.0]
        rows = bc.statistic_rows(frame, statistic("Pull %"))
        self.assertEqual(rows["direction"].unique().tolist(), ["neutral"])
        # ranked against the three who qualify (10, 20, 30)
        self.assertEqual(rows["percentile"].tolist()[:2], [17.0, 83.0])


class TestPercentiles(unittest.TestCase):
    def test_ties_count_half_and_lower_can_be_better(self) -> None:
        pool = pd.Series([1.0, 2.0, 3.0, 4.0])
        asked = pd.Series([0.0, 2.0, 9.0, np.nan])
        higher = bc.percentile_against(asked, pool, higher_is_better=True)
        self.assertEqual(higher.iloc[:3].tolist(), [1.0, 38.0, 100.0])
        self.assertTrue(np.isnan(higher.iloc[3]))
        lower = bc.percentile_against(asked, pool, higher_is_better=False)
        self.assertEqual(lower.iloc[:3].tolist(), [100.0, 63.0, 1.0])

    def test_ties_can_all_take_the_least_favourable_place(self) -> None:
        pool = pd.Series([1.0, 2.0, 2.0, 4.0])
        asked = pd.Series([2.0])
        self.assertEqual(bc.percentile_against(asked, pool, True, "worst").tolist(), [25.0])
        self.assertEqual(bc.percentile_against(asked, pool, False, "worst").tolist(), [25.0])
        self.assertEqual(bc.percentile_against(asked, pool, False).tolist(), [50.0])

    def test_an_empty_pool_gives_no_percentile(self) -> None:
        out = bc.percentile_against(pd.Series([1.0]), pd.Series([], dtype=float), True)
        self.assertTrue(out.isna().all())

    def test_values_print_as_the_card_shows_them(self) -> None:
        self.assertEqual(bc.format_value(0.3962, 3), ".396")
        self.assertEqual(bc.format_value(1.0, 3), "1.000")
        self.assertEqual(bc.format_value(-0.25, 0), "0")
        self.assertEqual(bc.format_value(-1.06, 0), "-1")
        self.assertEqual(bc.format_value(94.04, 1), "94.0")
        self.assertIsNone(bc.format_value(float("nan"), 1))


def season_frame() -> pd.DataFrame:
    """Four hitters: two ranked by Savant on K%, one more qualified by PA, one not."""
    return pd.DataFrame(
        {
            "season": 2026, "player_id": [1, 2, 3, 4], "player_name": list("abcd"),
            "pa": [600, 500, 400, 100], "team_games": 162.0,
            "k_pct": [10.0, 30.0, 20.0, 25.0], "rank_k_percent": [90.0, 10.0, np.nan, np.nan],
            "sweet_spot_pct": [30.0, 40.0, np.nan, 50.0],
            "arm_runs": [1.0, 3.0, 2.0, 5.0],
            "outs_total": [2000, 2000, 2000, 50],
            "position_group": ["outfield", "outfield", "infield", "outfield"],
        }
    )  # fmt: skip


def statistic(label: str) -> bc.Statistic:
    return next(item for item in bc.STATISTICS if item.label == label)


class TestSavantRules(unittest.TestCase):
    def test_maximum_exit_velocity_is_ranked_against_everyone(self) -> None:
        frame = season_frame()
        frame["rank_max_ev"] = [60.0, 90.0, np.nan, np.nan]
        frame["max_exit_velocity"] = [100.0, 110.0, 90.0, 95.0]
        rows = bc.statistic_rows(frame, statistic("Max Exit Velo"))
        # the two unranked are placed among all four, not among the two Savant ranked
        self.assertEqual(rows["percentile"].tolist(), [60.0, 90.0, 13.0, 38.0])

    def test_the_gap_to_savant_follows_each_statistics_rule(self) -> None:
        rows = pd.DataFrame(
            {"season": 2026, "stat": "Max Exit Velo", "value": [100.0, 110.0, 90.0, 95.0],
             "percentile": [63.0, 88.0, 13.0, 38.0],
             "percentile_source": ["savant", "savant", "computed", "computed"]}
        )  # fmt: skip
        gaps = bc.savant_gaps(rows, bc.STATISTICS)
        self.assertEqual(gaps["gap"].tolist(), [0.0, 0.0])
        self.assertTrue(bc.savant_gaps(rows.assign(percentile_source="computed"),
                                       bc.STATISTICS).empty)  # fmt: skip


class TestStatisticRows(unittest.TestCase):
    def test_savant_ranks_win_and_others_are_ranked_against_them(self) -> None:
        rows = bc.statistic_rows(season_frame(), statistic("K %"))
        self.assertEqual(rows["percentile"].tolist(), [90.0, 10.0, 50.0, 50.0])
        self.assertEqual(rows["qualified"].tolist(), [True, True, False, False])
        self.assertEqual(
            rows["percentile_source"].tolist(), ["savant", "savant", "computed", "computed"]
        )

    def test_without_savant_ranks_the_pa_rule_qualifies(self) -> None:
        rows = bc.statistic_rows(season_frame(), statistic("LA Sweet-Spot %"))
        self.assertEqual(rows["qualified"].tolist(), [True, True, False, False])
        self.assertEqual(rows["percentile"].iloc[3], 100.0)
        self.assertTrue(pd.isna(rows["percentile"].iloc[2]))
        self.assertIsNone(rows["percentile_source"].iloc[2])

    def test_arm_value_is_ranked_within_the_position_group(self) -> None:
        rows = bc.statistic_rows(season_frame(), statistic("Arm Value"))
        self.assertEqual(rows["percentile"].tolist(), [25.0, 75.0, 50.0, 100.0])
        self.assertEqual(rows["qualified"].tolist(), [True, True, True, False])


class TestBuildFrame(unittest.TestCase):
    def test_every_hitter_gets_every_row_even_without_the_data(self) -> None:
        frame = totals([ball_in_play("single", 100.0, 10)])
        empty = {
            "batting": "batting_runs", "baserunning": "baserunning_runs",
            "range": "range_oaa", "arm": "arm_strength", "sprint": "sprint_speed",
        }  # fmt: skip
        boards = {
            name: pd.DataFrame(columns=["season", "player_id", column]).astype(
                {"season": "int32", "player_id": "int64", column: float}
            )
            for name, column in empty.items()
        }
        boards["fielding"] = pd.DataFrame(
            columns=["season", "player_id", "fielding_runs", "arm_runs", "outs_total",
                     "position_group"]
        ).astype({"season": "int32", "player_id": "int64"})  # fmt: skip
        counted = [item.key for item in bc.STATISTICS if not item.in_splits]
        boards["totals"] = pd.DataFrame(columns=["season", "player_id", *counted]).astype(
            {"season": "int32", "player_id": "int64", **dict.fromkeys(counted, float)}
        )
        ranks = pd.DataFrame(
            columns=[
                "season",
                "player_id",
                *{s.savant_rank for s in bc.STATISTICS if s.savant_rank},
            ]
        ).astype({"season": "int32", "player_id": "int64"})
        card = bc.build_frame(
            frame,
            pd.DataFrame({"season": [2026], "team_games": [162.0]}),
            pd.DataFrame(columns=["player_id", "player_name"]).astype({"player_id": "int64"}),
            ranks,
            boards,
        )
        self.assertEqual(card["stat"].tolist(), [item.label for item in bc.STATISTICS])
        self.assertEqual(card["player_name"].unique().tolist(), ["Player 1"])
        missing = card.set_index("stat").loc["Batting Run Value"]
        self.assertIsNone(missing["display"])
        self.assertTrue(pd.isna(missing["percentile"]))


def hand_season() -> list[dict[str, Any]]:
    """Two hitters, 2026: 10 plate appearances each against left- and right-handers."""
    rows = []
    for batter, strikeouts_vs_left in ((1, 8), (2, 2)):
        for hand, strikeouts in (("L", strikeouts_vs_left), ("R", 5)):
            for number in range(10):
                if number < strikeouts:
                    rows.append(
                        pitch(batter=batter, p_throws=hand, events="strikeout",
                              description="swinging_strike", bat_speed=60.0 + number,
                              woba_value=0.0, woba_denom=1)
                    )  # fmt: skip
                else:
                    speed = 80.0 + number + (10 if hand == "R" else 0)
                    rows.append(
                        ball_in_play(
                            "single",
                            speed,
                            10,
                            batter=batter,
                            p_throws=hand,
                            bat_speed=70.0 + number,
                            woba_value=0.9,
                        )
                    )
    # a hitter who saw a left-hander's pitch but finished no plate appearance against one
    rows.append(pitch(batter=1, p_throws="L", events="truncated_pa"))
    return rows


class TestHandSplits(unittest.TestCase):
    def test_the_two_hands_add_up_to_the_season(self) -> None:
        whole, split = totals(hand_season()), totals(hand_season(), by_hand=True)
        self.assertEqual(sorted(split["pitcher_hand"].unique().tolist()), ["L", "R"])
        self.assertEqual(len(split), 4)
        self.assertEqual(bc.split_mismatches(whole, split), 0)
        broken = split.copy()
        broken["swings"] = broken["swings"] + (broken.index == 0).astype(int)
        self.assertEqual(bc.split_mismatches(whole, broken), 1)
        self.assertEqual(bc.split_mismatches(whole, split.iloc[1:]), 1)  # a hand left out

    def test_a_split_is_ranked_within_its_hand_against_its_own_bar(self) -> None:
        whole, split = totals(hand_season()), totals(hand_season(), by_hand=True)
        # team games chosen so that each hand's bar (2.1 x games x half) is 8.4 plate appearances
        games = pd.DataFrame({"season": [2026], "team_games": [8.0]})
        names = pd.DataFrame({"player_id": [1], "player_name": ["One"]})
        card = bc.build_split_frame(whole, split, games, names)
        self.assertEqual(len(card), 2 * 2 * len(bc.SPLIT_STATISTICS))
        self.assertEqual(set(card["percentile_source"].dropna()), {"computed"})
        self.assertEqual(set(card["section"]), {"Batting"})
        self.assertAlmostEqual(card["qualifying_pa"].iloc[0], 8.4)
        strikeouts = card[card["stat"] == "K %"].set_index(["player_id", "pitcher_hand"])
        self.assertEqual(strikeouts.loc[(1, "L"), "value"], 80.0)
        self.assertEqual(strikeouts.loc[(1, "L"), "percentile"], 25.0)  # the worse of two
        self.assertEqual(strikeouts.loc[(2, "L"), "percentile"], 75.0)
        self.assertEqual(strikeouts.loc[(1, "R"), "percentile"], 50.0)  # the two tie
        self.assertTrue(strikeouts["qualified"].all())
        few = bc.build_split_frame(
            whole, split, games.assign(team_games=100.0), names
        )  # a bar no one reaches: nothing to rank against
        everyone = few["stat"] == "Max Exit Velo"  # ranked against all, not the qualified
        self.assertTrue(few.loc[~everyone, "percentile"].isna().all())
        self.assertTrue(few.loc[everyone, "percentile"].notna().all())
        self.assertFalse(few["qualified"].any())

    def test_only_batting_rows_are_split(self) -> None:
        self.assertEqual(
            [stat.label for stat in bc.SPLIT_STATISTICS],
            [stat.label for stat in bc.STATISTICS if stat.section == "Batting" and stat.in_splits],
        )
        self.assertNotIn("RBI", [stat.label for stat in bc.SPLIT_STATISTICS])
        self.assertIn("OPS", [stat.label for stat in bc.SPLIT_STATISTICS])
        self.assertNotIn("Batting Run Value", [stat.label for stat in bc.SPLIT_STATISTICS])


if __name__ == "__main__":
    unittest.main()
