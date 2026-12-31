"""Tests for src/strikeouts/strikeout_pitch_inputs.py (gold.strikeout_pitch_inputs).

Hand-made pitches in an in-memory DuckDB and small frames: no warehouse file, no network.
"""

from __future__ import annotations

import math
import unittest

import duckdb
import numpy as np
import pandas as pd

from src.features.umpire import SETTINGS as UMPIRE_SETTINGS
from src.pitch_metrics.pitch_plus import OBSERVED_SPIN_AXIS_FIRST_SEASON
from src.strikeouts import strikeout_pitch_inputs as spi
from src.strikeouts.strikeout_arsenal import FAMILIES
from src.strikeouts.strikeout_windows import SLOT_WEIGHTS, league_rates
from tests.support import number


class TestCopiedConstants(unittest.TestCase):
    def test_equal_to_the_umpire_model_and_the_grader(self) -> None:
        self.assertEqual(spi.SHADOW_INNER, UMPIRE_SETTINGS.shadow_inner)
        self.assertEqual(spi.SHADOW_OUTER, UMPIRE_SETTINGS.shadow_outer)
        self.assertEqual(spi.PLATE_HALF_WIDTH_FT, UMPIRE_SETTINGS.plate_half_width_ft)
        self.assertEqual(spi.BALL_RADIUS_FT, UMPIRE_SETTINGS.ball_radius_ft)
        self.assertEqual(spi.OBSERVED_SPIN_AXIS_FIRST_SEASON, OBSERVED_SPIN_AXIS_FIRST_SEASON)


PITCH_COLUMNS = (
    "at_bat_number", "pitch_number", "pitch_type", "description", "type", "events", "balls",
    "strikes", "n_thruorder_pitcher", "plate_x", "plate_z", "stand",
)  # fmt: skip
PITCHES = [
    # at bat 1, first time through: a high four-seamer taken for a strike on the edge, a 1-1
    # slider in play hard, a changeup whiffed for strike three (third time through)
    (1, 1, "FF", "called_strike", "S", None, 0, 0, 1, 0.80, 3.0, "R"),
    (1, 2, "SL", "ball", "B", None, 1, 1, 1, 1.5, 1.0, "R"),
    (1, 3, "SL", "hit_into_play", "X", "single", 1, 1, 1, -0.2, 2.0, "R"),
    (2, 1, "CH", "swinging_strike", "S", "strikeout", 0, 2, 3, 0.3, 1.2, "L"),
    (3, 1, None, "automatic_ball", "B", None, 0, 0, 3, None, None, "R"),
    # a cutter in play at 92 mph: a ball in play, but not hard hit
    (4, 1, "FC", "hit_into_play", "X", "field_out", 0, 0, 1, 0.1, 2.6, "R"),
]


class TestSql(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA silver")
        self.connection.execute(
            "CREATE TABLE silver.games AS SELECT 1 AS game_pk, 2024 AS season, "
            "TIMESTAMPTZ '2024-04-01 20:05:00+00' AS game_date, 100 AS home_team_id, "
            "200 AS away_team_id"
        )
        self.connection.execute(
            'CREATE TABLE silver.game_boxscore AS SELECT 1 AS game_pk, 10 AS "homeSP_ID", '
            '20 AS "awaySP_ID"'
        )
        rows = pd.DataFrame(PITCHES, columns=list(PITCH_COLUMNS)).assign(
            game_pk=1, pitcher=10, batter=500, inning_topbot="Top", game_year=2024,
            p_throws="R", arm_angle=40.0, spin_axis=210.0, pfx_x=-0.6, pfx_z=1.3,
            release_pos_x=-2.0, release_pos_z=5.8, release_speed=95.0, sz_top=3.4, sz_bot=1.6,
            vx0=0.0, vy0=-130.0, vz0=-5.0, ax=0.0, ay=25.0, az=-15.0, release_pos_y=54.0, woba_denom=0, woba_value=0.0,
            estimated_woba_using_speedangle=np.nan, delta_pitcher_run_exp=0.05,
            launch_speed=np.nan, launch_speed_angle=np.nan, estimated_slg_using_speedangle=np.nan,
            bat_speed=np.nan, swing_length=np.nan, attack_angle=np.nan, swing_path_tilt=np.nan,
            if_fielding_alignment="Standard",
        )  # fmt: skip
        rows.loc[2, ["launch_speed", "launch_speed_angle", "estimated_slg_using_speedangle"]] = [
            101.0,
            6,
            0.9,
        ]
        rows.loc[5, ["launch_speed", "launch_speed_angle"]] = [92.0, 3]
        rows.loc[3, "if_fielding_alignment"] = "Infield shade"  # not a shift
        rows.loc[2, ["woba_denom", "woba_value", "estimated_woba_using_speedangle"]] = [1, 0.9, 0.7]
        rows.loc[3, ["woba_denom", "woba_value"]] = [1, 0.0]
        rows.loc[[1, 2], "release_pos_x"] = [-2.2, -1.9]
        rows.loc[1, "if_fielding_alignment"] = "Infield shift"
        self.connection.register("rows", rows)
        self.connection.execute("CREATE TABLE silver.pitches AS SELECT * FROM rows")

    def tearDown(self) -> None:
        self.connection.close()

    def test_start_counts(self) -> None:
        line = self.connection.execute(spi.start_lines_sql()).df().set_index("pitcher_id").loc[10]
        self.assertEqual(line["thrown"], 5)  # the automatic ball is not a pitch
        self.assertEqual(line["arm_n"], 6)
        self.assertEqual([line["bip_hard"], line["hard_hard"]], [1, 0])  # 92 mph is not hard
        self.assertEqual([line["n_FF"], line["n_SL"], line["n_CH"]], [1, 2, 1])
        self.assertEqual([line["vaa_n"], line["early_n"], line["late_n"]], [1, 1, 0])
        self.assertLess(number(line["vaa_sum"]), 0)  # a descending pitch
        self.assertEqual([line["tto_pa1"], line["tto_pa3"], line["tto_k3"]], [2, 1, 1])
        self.assertEqual([line["one_one"], line["one_one_strikes"]], [2, 1])
        self.assertEqual(line["ahead"], 1)  # the 0-2 changeup
        self.assertEqual([line["bip_breaking"], line["hard_breaking"], line["barrels"]], [1, 1, 1])
        self.assertEqual([line["swings_offspeed"], line["whiffs_offspeed"], line["two_offspeed"]],
                         [1, 1, 1])  # fmt: skip
        self.assertEqual(line["edge_taken"], 1)  # the 0.80 ft four-seamer sits in the shadow
        self.assertAlmostEqual(number(line["run_value"]), 0.25)
        # the four-seamer to a right-handed hitter at x = 0.80 is up and away; the slider at
        # x = -0.2 to him and the changeup at x = +0.3 to a left-hander are both low and inside
        self.assertEqual(
            [line["loc_up_out"], line["loc_down_in"]], [2, 2]
        )  # and the cutter: up, away

    def _vaa_sum(self, season: int, vy0: float, vz0: float) -> float:
        self.connection.execute(
            "UPDATE silver.pitches SET game_year = ?, vy0 = ?, vz0 = ?", [season, vy0, vz0]
        )
        lines = self.connection.execute(spi.start_lines_sql()).df().set_index("pitcher_id")
        return number(lines.loc[10, "vaa_sum"])

    def test_a_2016_pitch_has_the_approach_angle_of_the_same_flight_in_2017(self) -> None:
        # one flight: velocity at the 54 ft release (as 2016 stores it), then at 50 ft
        to_50_ft = float(min(root for root in np.roots([12.5, -130.0, 4.0]).real if root > 0))
        at_release = self._vaa_sum(2016, -130.0, -5.0)
        at_50_ft = self._vaa_sum(2017, -130.0 + 25.0 * to_50_ft, -5.0 - 15.0 * to_50_ft)
        self.assertAlmostEqual(at_release, at_50_ft, places=9)

    def test_team_and_hitter_lines(self) -> None:
        teams = self.connection.execute(spi.team_alignment_sql()).df()
        self.assertEqual(teams[["team_id", "aligned", "shifted"]].values.tolist(), [[100, 6, 1]])
        hitter = self.connection.execute(spi.batter_lines_sql()).df().iloc[0]
        self.assertEqual([hitter["two_swings"], hitter["two_contacts"]], [1, 0])
        self.assertEqual(hitter["slot_swings_mid"], 3)  # 40 deg is the middle slot


def start_rows(counts: list[dict[str, float]], counted: list[bool]) -> pd.DataFrame:
    """Starts of pitcher 7 (team 1), one a day in 2024, with the given counts (others 0)."""
    names = [
        "arm_n", "arm_sum", "axis_n", "axis_sum", "rel_x_ss", "rel_z_ss", "rel_df", "vaa_n",
        "vaa_sum", "early_n", "early_sum", "late_n", "late_sum", "tto_pa1", "tto_k1", "tto_pa3",
        "tto_k3", "tto_den1", "tto_x1", "tto_den3", "tto_x3", "edge_taken", "edge_called",
        "thrown", "ahead", "one_one", "one_one_strikes", "run_value", "bip_tracked", "barrels",
        "xslg_n", "xslg_sum", *(f"n_{code}" for code in spi.PITCH_TYPES),
        *(f"loc_{name}" for name in spi.QUADRANTS),
        *(f"{kind}_{family.name}" for kind in ("swings", "whiffs", "two", "bip", "hard")
          for family in FAMILIES),
    ]  # fmt: skip
    rows = []
    for game, (values, flag) in enumerate(zip(counts, counted, strict=True), start=1):
        row = dict.fromkeys(names, 0.0)
        row.update(values)
        rows.append({"game_pk": game, "pitcher_id": 7, "is_home": True, "season": 2024,
                     "game_start": pd.Timestamp(f"2024-04-{game:02d} 20:00", tz="UTC"),
                     "team_id": 1, "counted": flag, **row})  # fmt: skip
    return pd.DataFrame(rows)


class TestPitcherFeatures(unittest.TestCase):
    def test_lag_one_slots_and_the_debut(self) -> None:
        lines = start_rows(
            [
                {"arm_n": 10, "arm_sum": 400, "n_FF": 60, "n_SL": 40, "thrown": 100, "ahead": 30,
                 "rel_x_ss": 0.9, "rel_df": 9},
                {"arm_n": 10, "arm_sum": 999, "n_FF": 100, "thrown": 100, "ahead": 99},
                {"arm_n": 10, "arm_sum": 300, "n_FF": 50, "n_CH": 50, "thrown": 100, "ahead": 20,
                 "rel_x_ss": 0.4, "rel_df": 4},
                {"arm_n": 10, "arm_sum": 1.0, "n_FF": 1, "thrown": 1, "ahead": 1},
            ],
            [True, False, True, True],
        )  # fmt: skip
        built = spi.pitcher_features(lines)
        # debut: no earlier start, so every windowed metric is missing (entropy too)
        self.assertTrue(np.isnan(built["mix_entropy_r10"].iloc[0]))
        self.assertTrue(np.isnan(built["usable_pitches_r10"].iloc[0]))
        self.assertTrue(np.isnan(built["arm_angle_r10"].iloc[0]))
        # start 4: starts 1 and 3 count; start 2 (finished later) keeps its slot, adds nothing
        self.assertAlmostEqual(number(built["arm_angle_r10"].iloc[3]), 35.0)
        self.assertAlmostEqual(number(built["ahead_share_r10"].iloc[3]), 50 / 200)
        self.assertAlmostEqual(number(built["release_x_sd_r10"].iloc[3]), math.sqrt(1.3 / 13))
        shares = np.array([110, 40, 50]) / 200  # FF, SL, CH
        self.assertAlmostEqual(
            number(built["mix_entropy_r10"].iloc[3]), float(-(shares * np.log(shares)).sum())
        )
        self.assertEqual(built["usable_pitches_r10"].iloc[3], 3)

    def test_two_strike_top_family_and_its_own_counts(self) -> None:
        lines = start_rows(
            [
                {"swings_hard": 60, "whiffs_hard": 6, "swings_breaking": 40, "whiffs_breaking": 16,
                 "swings_offspeed": 10, "whiffs_offspeed": 9, "two_hard": 30, "two_breaking": 10,
                 "two_offspeed": 5},
                {"two_breaking": 1e6, "arm_n": 1, "arm_sum": 1e6},
            ],
            [True, True],
        )  # fmt: skip
        built = spi.pitcher_features(lines)
        # off-speed has the best rate but too few swings; breaking (0.40) beats hard (0.10)
        self.assertAlmostEqual(number(built["two_strike_top_share_r10"].iloc[1]), 10 / 45)
        changed = lines.copy()
        changed.loc[1, ["two_breaking", "arm_sum"]] = [5.0, 5.0]
        again = spi.pitcher_features(changed)
        pd.testing.assert_series_equal(again.iloc[1], built.iloc[1])


class TestLeagueRates(unittest.TestCase):
    def test_previous_season_present_and_the_first_season(self) -> None:
        counts = pd.DataFrame({"a": [1.0, 3.0, 5.0], "b": [10.0, 10.0, 10.0]})
        rates = league_rates(counts, pd.Series([2019, 2021, 2022]), {"r": ("a", "b")}, {"r": 0.9})
        self.assertEqual(rates["r"].tolist(), [0.9, 0.1, 0.3])  # 2021 takes 2019 (no 2020)


class TestLineupAndTeam(unittest.TestCase):
    def test_slots_matchups_and_weights(self) -> None:
        pitchers = pd.DataFrame(
            {"game_pk": [1], "pitcher_id": [7], "arm_angle_r10": [50.0], "ff_vaa_high_r10": [-4.0],
             "share_up_in": [0.1], "share_up_out": [0.2], "share_down_in": [0.3],
             "share_down_out": [0.4]}
        )  # fmt: skip
        lineups = pd.DataFrame(
            {"game_pk": 1, "pitcher_id": 7, "batting_order": [1, 2], "batter_id": [11, 12]}
        )
        rates = pd.DataFrame(
            {"game_pk": 1, "batter_id": [11, 12], "two_foul": [0.4, 0.3], "two_contact": [0.7, 0.8],
             "chase_brk_low": [0.3, 0.4], "bat_speed": [72.0, np.nan], "swing_length": [7.0, 7.5],
             "attack_angle": [10.0, 12.0], "swing_tilt": [30.0, 32.0],
             "whiff_up_in": [0.1, 0.2], "whiff_up_out": [0.2, 0.3], "whiff_down_in": [0.3, 0.4],
             "whiff_down_out": [0.4, 0.5], "slot_low": [0.9, 0.9], "slot_mid": [0.8, 0.8],
             "slot_high": [0.2, 0.3]}
        )  # fmt: skip
        built = spi.lineup_features(pitchers, lineups, rates)
        w1, w2 = SLOT_WEIGHTS[:2]

        def mean(first: float, second: float) -> float:
            return (w1 * first + w2 * second) / (w1 + w2)

        self.assertAlmostEqual(
            number(built["lineup_bat_speed"].iloc[0]), 72.0
        )  # hitter 12 untracked
        self.assertAlmostEqual(number(built["lineup_whiff_vs_arm_slot"].iloc[0]), mean(0.2, 0.3))
        expected = sum(
            share * mean(a, b)
            for share, (a, b) in zip((0.1, 0.2, 0.3, 0.4),
                                     ((0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)), strict=True)
        )  # fmt: skip
        self.assertAlmostEqual(number(built["location_matchup_whiff"].iloc[0]), expected)
        self.assertAlmostEqual(number(built["attack_vaa_gap"].iloc[0]), mean(10.0, 12.0) - 4.0)
        self.assertEqual(spi.slot_of(pd.Series([29.9, 30.0, 45.0, np.nan])).tolist()[:3],
                         ["low", "mid", "high"])  # fmt: skip

    def test_team_shift_rate_from_earlier_games(self) -> None:
        alignment = pd.DataFrame(
            {"game_pk": [1, 2, 3], "team_id": 5, "aligned": [100, 100, 100],
             "shifted": [50, 0, 90], "counted": [True, True, False],
             "game_start": pd.to_datetime(["2024-04-01", "2024-04-02", "2024-04-03"], utc=True)}
        )  # fmt: skip
        rates = spi.team_shift_rates(alignment).set_index("game_pk")["team_shift_rate_r20"]
        self.assertTrue(np.isnan(rates.loc[1]))
        self.assertAlmostEqual(number(rates.loc[3]), 50 / 200)
