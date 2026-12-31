"""The candidate Stuff+/Location+ features on synthetic pitches (no warehouse)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.pitch_metrics.candidates import (
    kinematics,
    location_geometry,
    location_league,
    quantities,
    stuff_history,
    stuff_relative,
    stuff_shape,
)
from src.pitch_metrics.candidates.context import NUMERIC_COLUMNS, FeatureContext, raw_pitch_sql
from src.pitch_metrics.candidates.registry import FEATURES, compute_features
from src.statcast.fit_reference import pitches_at_reference_sql

HALF_WIDTH = location_geometry.HALF_ZONE_WIDTH_FT
RADIUS = location_geometry.BALL_RADIUS_ZONE_FT


def pitches(rows: int = 1, **columns: object) -> pd.DataFrame:
    """Plain four-seamers of one game; keyword columns override any default."""
    defaults: dict[str, object] = {
        "game_pk": 1,
        "at_bat_number": 1,
        "pitch_number": np.arange(1, rows + 1),
        "season": 2021,
        "game_start": pd.Timestamp("2021-05-01 19:00"),
        "counted": True,
        "pitcher": 10,
        "pitch_type": "FF",
        "description": "ball",
        "stand": "R",
        "p_throws": "R",
        "balls": 0,
        "strikes": 0,
        "release_speed": 95.0,
        "release_spin_rate": 2300.0,
        "release_extension": 6.4,
        "release_pos_x": -2.0,
        "release_pos_y": 54.1,
        "release_pos_z": 5.8,
        "pfx_x": -0.6,
        "pfx_z": 1.4,
        "vx0": 6.0,
        "vy0": -138.0,
        "vz0": -4.5,
        "ax": -8.0,
        "ay": 28.0,
        "az": -15.0,
        "effective_speed": 95.2,
        "spin_axis": 210.0,
        "plate_x": 0.1,
        "plate_z": 2.4,
        "sz_top": 3.4,
        "sz_bot": 1.6,
        "zone": 5,
        "delta_run_exp": 0.0,
        "estimated_woba_using_speedangle": np.nan,
        "air_temp_f_pre": 70.0,
        "air_density_kgm3": 1.2,
        "elevation_ft": 20.0,
    }
    unknown = set(columns) - set(defaults)
    if unknown:
        raise KeyError(unknown)
    return pd.DataFrame({**defaults, **columns}, index=range(rows))


def league(rows: int = 6000, seed: int = 3) -> pd.DataFrame:
    """A random league: ten pitchers, two pitch types, seasons 2019, 2021 and 2023."""
    rng = np.random.default_rng(seed)
    frame = pitches(rows)
    frame["game_pk"] = np.sort(rng.integers(1, 121, rows))
    season = np.select([frame.game_pk <= 40, frame.game_pk <= 80], [2019, 2021], 2023)
    frame["season"] = season
    first_day = pd.Series(pd.to_datetime([f"{year}-05-01" for year in season]))
    frame["game_start"] = first_day + pd.to_timedelta(frame.game_pk % 40, unit="D")
    frame["at_bat_number"] = frame.groupby("game_pk").cumcount() + 1
    frame["pitch_number"] = 1
    frame["pitcher"] = rng.integers(100, 110, rows)
    frame["pitch_type"] = rng.choice(["FF", "SL"], rows)
    frame["p_throws"] = np.where(frame.pitcher % 3 == 0, "L", "R")
    frame["stand"] = rng.choice(["L", "R"], rows)
    frame["balls"] = rng.integers(0, 2, rows)
    frame["strikes"] = rng.integers(0, 2, rows)
    frame["description"] = rng.choice(
        ["ball", "called_strike", "swinging_strike", "foul", "hit_into_play"], rows
    )
    for column in NUMERIC_COLUMNS:
        if column in ("zone", "sz_top", "sz_bot"):
            continue
        frame[column] = frame[column].fillna(0.3) + rng.normal(0, 0.05, rows)
    frame["plate_x"] = rng.normal(0, 0.7, rows)
    frame["plate_z"] = rng.normal(2.4, 0.7, rows)
    return frame.sort_values(["game_start", "game_pk", "at_bat_number"]).reset_index(drop=True)


class TestRegistry(unittest.TestCase):
    def test_one_function_per_plan_row(self) -> None:
        self.assertEqual([f.number for f in FEATURES], list(range(1, 101)))
        self.assertEqual(len({f.name for f in FEATURES}), 100)
        self.assertEqual(FEATURES[95].name, "value_map")
        for feature in FEATURES:
            self.assertEqual(
                feature.function.__doc__.split(".")[0],  # type: ignore[union-attr]
                str(feature.number),
                feature.name,
            )

    def test_all_hundred_return_one_value_per_pitch(self) -> None:
        context = FeatureContext(league(), n_jobs=1)
        seen = 0
        for feature, values in compute_features(context):
            self.assertEqual(values.shape, (len(context),), feature.name)
            self.assertFalse(np.isinf(values).any(), feature.name)
            self.assertTrue(np.isfinite(values).any(), feature.name)
            seen += 1
        self.assertEqual(seen, 100)

    def test_unknown_number_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "101"):
            list(compute_features(FeatureContext(pitches()), [101]))

    def test_context_refuses_duplicate_or_unordered_rows(self) -> None:
        with self.assertRaisesRegex(ValueError, "unique"):
            FeatureContext(pitches(2, pitch_number=1))
        with self.assertRaisesRegex(ValueError, "sorted"):
            FeatureContext(pitches(2, pitch_number=[2, 1]))


class TestKinematics(unittest.TestCase):
    def test_the_raw_pitches_reference_the_fit_at_50_ft_in_every_season(self) -> None:
        self.assertIn(pitches_at_reference_sql(), raw_pitch_sql("TRUE"))

    def test_time_to_plane_lands_on_the_plane(self) -> None:
        vy0, ay = np.array([-138.0]), np.array([28.0])
        t = kinematics.time_to_plane(vy0, ay, 1.417)
        self.assertAlmostEqual(float((50 + vy0 * t + 0.5 * ay * t**2)[0]), 1.417, places=10)

    def test_reaimed_pitch_keeps_speed_and_hits_the_target(self) -> None:
        context = FeatureContext(pitches())
        aimed = quantities.aimed_pitch(context)
        t = aimed["time"]
        speed = kinematics.norm(aimed["v0x"], aimed["v0y"], aimed["v0z"])
        np.testing.assert_allclose(speed, quantities.release_speed_fit(context), rtol=1e-12)
        for axis, target in (("x", 0.0), ("y", 1.417), ("z", 2.5)):
            landed = (
                context.column(f"release_pos_{axis}")
                + aimed[f"v0{axis}"] * t
                + 0.5 * context.column(f"a{axis}") * t**2
            )
            np.testing.assert_allclose(landed, target, atol=1e-10)

    def test_standard_angle_ignores_where_the_pitch_went(self) -> None:
        low = stuff_shape.vaa_std(FeatureContext(pitches(plate_z=1.0, plate_x=-1.0)))
        high = stuff_shape.vaa_std(FeatureContext(pitches(plate_z=4.0, plate_x=1.0)))
        np.testing.assert_array_equal(low, high)

    def test_unreachable_target_is_missing(self) -> None:
        lob = pitches(vx0=16.8, vy0=-26.6, vz0=-3.3, ax=-1.1, ay=1.5, az=-30.5)
        self.assertTrue(np.isnan(stuff_shape.vaa_std(FeatureContext(lob)))[0])

    def test_perpendicular_acceleration_survives_near_parallel_vectors(self) -> None:
        # velocity and non-gravity acceleration nearly along y: |g|² - along² would be noise
        half = float(kinematics.time_to_plane(np.array([-130.0]), np.array([25.0]), 1.417)[0]) / 2
        frame = pitches(vx0=0.0, vy0=-130.0, vz0=32.174 * half, ax=1e-6, ay=25.0, az=-32.174)
        perpendicular, _, speed = quantities.magnus_acceleration(FeatureContext(frame))
        expected = 1e-6 * 130.0 / float(speed[0])
        self.assertAlmostEqual(float(perpendicular[0]) / expected, 1.0, places=6)

    def test_missing_input_stays_missing(self) -> None:
        context = FeatureContext(pitches(vy0=np.nan))
        for function in (stuff_shape.flight_time, stuff_shape.late_break_x, stuff_shape.vaa_std):
            self.assertTrue(np.isnan(function(context))[0], function.__name__)


class TestMirroring(unittest.TestCase):
    def test_horizontal_physics_mirrors_by_pitcher_hand(self) -> None:
        context = FeatureContext(pitches(2, p_throws=["R", "L"]))
        np.testing.assert_array_equal(stuff_shape.ax_adj(context), [-8.0, 8.0])
        np.testing.assert_array_equal(quantities.movement(context)[:, 0], [-0.6, 0.6])

    def test_arm_side_is_the_catchers_left_for_a_right_hander(self) -> None:
        context = FeatureContext(pitches(2, p_throws=["R", "L"], plate_x=-0.5))
        np.testing.assert_array_equal(location_geometry.x_arm_side(context), [0.5, -0.5])

    def test_inside_is_negative_for_both_batter_sides(self) -> None:
        context = FeatureContext(pitches(2, stand=["R", "L"], plate_x=[-1.5, 1.5]))
        np.testing.assert_allclose(location_geometry.inside_excess(context), 1.5 - HALF_WIDTH)
        np.testing.assert_array_equal(location_geometry.away_excess(context), 0.0)


class TestZone(unittest.TestCase):
    def test_signed_edge_distance_inside_outside_and_past_a_corner(self) -> None:
        context = FeatureContext(
            pitches(
                3,
                plate_x=[0.0, HALF_WIDTH + 0.3, HALF_WIDTH + 0.3],
                plate_z=[1.6, 2.5, 3.4 + RADIUS + 0.4],
            )
        )
        np.testing.assert_allclose(location_geometry.edge_dist(context), [-RADIUS, 0.3, 0.5])

    def test_regions_quadrants_and_zone_flag(self) -> None:
        middle, half_height = 2.5, 0.9 + RADIUS
        reach = np.array([0.5, 1.0, 1.7, 2.5])
        context = FeatureContext(
            pitches(
                4,
                plate_x=0.01,
                plate_z=middle + reach * half_height,
                zone=[5, 9, 11, 14],
            )
        )
        np.testing.assert_array_equal(location_geometry.attack_region(context), [0, 1, 2, 3])
        np.testing.assert_array_equal(location_geometry.attack_cell(context), [5, 109, 211, 314])
        np.testing.assert_array_equal(location_geometry.in_zone(context), [1, 1, 0, 0])
        np.testing.assert_array_equal(location_geometry.quadrant(context), 3)

    def test_the_zone_is_widened_by_one_ball_radius(self) -> None:
        # 17 in plate and a 1.45 in ball radius, typed here rather than imported
        context = FeatureContext(pitches(plate_x=1.0, sz_top=3.4, plate_z=2.5))
        np.testing.assert_allclose(
            location_geometry.side_edge_dist(context), 1.0 - (8.5 + 1.45) / 12
        )
        above = FeatureContext(pitches(plate_x=0.0, plate_z=3.6))
        np.testing.assert_allclose(location_geometry.edge_dist(above), 0.2 - 1.45 / 12)

    def test_quadrant_codes(self) -> None:
        context = FeatureContext(
            pitches(4, plate_x=[-0.3, 0.3, -0.3, 0.3], plate_z=[2.0, 2.0, 3.0, 3.0])
        )
        np.testing.assert_array_equal(location_geometry.quadrant(context), [0, 1, 2, 3])

    def test_count_group(self) -> None:
        context = FeatureContext(pitches(3, balls=[0, 1, 3], strikes=[2, 1, 2]))
        np.testing.assert_array_equal(location_league.count_group(context), [1, 0, -1])


class TestSameStart(unittest.TestCase):
    def test_fastball_reference_is_the_same_start_only(self) -> None:
        frame = pitches(
            4,
            game_pk=[1, 1, 1, 2],
            pitch_type=["FF", "SI", "SL", "SL"],
            release_speed=[96.0, 94.0, 85.0, 84.0],
        )
        values = stuff_relative.velo_ratio_fb(FeatureContext(frame))
        np.testing.assert_allclose(values[:3], [96 / 95, 94 / 95, 85 / 95])
        self.assertTrue(np.isnan(values[3]))

    def test_primary_fastball_ties_go_to_the_four_seamer(self) -> None:
        frame = pitches(3, pitch_type=["SI", "FF", "SL"], release_speed=[93.0, 96.0, 85.0])
        np.testing.assert_allclose(
            stuff_relative.velo_diff_primary(FeatureContext(frame)), [-3.0, 0.0, -11.0]
        )

    def test_surprise_and_nearest_gap_use_only_other_types(self) -> None:
        frame = pitches(
            4,
            pitch_type=["FF", "SL", "CU", "CU"],
            pfx_x=[0.0, 1.0, -1.0, -1.0],
            pfx_z=[0.0, 0.0, 0.0, 0.0],
            release_speed=[95.0, 85.0, 78.0, 80.0],
        )
        context = FeatureContext(frame)
        # four-seamer: both others are 1 ft away, so 1; the tie in distance takes CU first
        self.assertAlmostEqual(stuff_relative.shape_surprise(context)[0], 1.0)
        self.assertAlmostEqual(stuff_relative.velo_gap_nearest(context)[0], 95.0 - 79.0)
        # slider: 1 pitch at 1 ft and 2 at 2 ft
        self.assertAlmostEqual(stuff_relative.shape_surprise(context)[1], 5 / 3)


class TestHistory(unittest.TestCase):
    def _games(self, counted: list[bool]) -> FeatureContext:
        starts = pd.to_datetime(["2021-05-01", "2021-05-06", "2021-05-11"])
        return FeatureContext(
            pitches(
                3,
                game_pk=[1, 2, 3],
                game_start=starts,
                release_speed=[90.0, 94.0, 95.0],
                counted=counted,
            )
        )

    def test_prior_mean_excludes_the_current_game(self) -> None:
        values = stuff_history.velo_vs_prior(self._games([True, True, True]))
        self.assertTrue(np.isnan(values[0]))
        np.testing.assert_allclose(values[1:], [4.0, 3.0])

    def test_a_game_finished_later_enters_no_history_but_keeps_its_own(self) -> None:
        values = stuff_history.velo_vs_prior(self._games([True, False, True]))
        np.testing.assert_allclose(values[1:], [4.0, 5.0])

    def test_fade_references_the_first_five_pitches_of_the_type(self) -> None:
        speeds = [90.0, 91.0, 92.0, 93.0, 94.0, 99.0, 99.0]
        fade = stuff_history.velo_fade(FeatureContext(pitches(7, release_speed=speeds)))
        self.assertTrue(np.isnan(fade[0]))
        np.testing.assert_allclose(fade[1:], [1.0, 1.5, 2.0, 2.5, 7.0, 7.0])

    def test_release_drift_uses_earlier_pitches_only(self) -> None:
        drift = stuff_history.release_drift(
            FeatureContext(pitches(3, release_pos_z=[5.0, 6.0, 5.5]))
        )
        self.assertTrue(np.isnan(drift[0]))
        np.testing.assert_allclose(drift[1:], [1.0, 0.0], atol=1e-12)


class TestCrossFitting(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = league()
        self.season = self.frame.season.to_numpy()
        self.fold = self.frame.pitcher.to_numpy() % 5
        self.fitted = (stuff_shape.slot_surprise, stuff_shape.velo_over_type)

    def _changed(self, rows: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]) -> FeatureContext:
        changed = self.frame.copy()
        for column in ("release_speed", "pfx_x", "pfx_z", "release_pos_z", "delta_run_exp"):
            changed.loc[rows, column] = changed.loc[rows, column] * 1.1 + 0.02
        return FeatureContext(changed, n_jobs=1)

    def test_a_pitchers_fold_never_informs_its_own_reference(self) -> None:
        own = (self.season <= 2021) & (self.fold == 0)
        changed = own & (np.arange(len(own)) % 2 == 0)
        base, new = FeatureContext(self.frame), self._changed(changed)
        for function in (*self.fitted, location_league.call_stakes):
            before, after = function(base), function(new)
            np.testing.assert_array_equal(before[own & ~changed], after[own & ~changed])
        other = (self.season <= 2021) & (self.fold == 1)
        self.assertFalse(
            np.array_equal(
                stuff_shape.velo_over_type(base)[other], stuff_shape.velo_over_type(new)[other]
            )
        )

    def test_later_seasons_never_change_training_season_values(self) -> None:
        base, new = FeatureContext(self.frame), self._changed(self.season >= 2023)
        for function in (*self.fitted, location_league.whiff_map):
            earlier = self.season <= 2021
            np.testing.assert_array_equal(function(base)[earlier], function(new)[earlier])

    def test_later_seasons_are_graded_by_training_seasons_only(self) -> None:
        later = self.season >= 2023
        changed = later & (np.arange(len(later)) % 2 == 0)
        base, new = FeatureContext(self.frame), self._changed(changed)
        for function in (*self.fitted, location_league.call_stakes):
            kept = later & ~changed
            np.testing.assert_array_equal(function(base)[kept], function(new)[kept])

    def test_small_groups_give_no_value(self) -> None:
        small = FeatureContext(league(300))
        self.assertTrue(np.isnan(stuff_shape.velo_over_type(small)).all())


class TestMaps(unittest.TestCase):
    def test_smoothing_keeps_mass_away_from_the_edges(self) -> None:
        grid = location_league.smoothed_grid(np.array([[0.0, 2.5]]), np.array([3.0]))
        self.assertAlmostEqual(float(grid.sum()), 3.0)

    def test_outside_points_go_to_the_edge_cells(self) -> None:
        x, z = location_league.grid_cells(np.array([[-9.0, 99.0], [9.0, -99.0]]))
        np.testing.assert_array_equal(x, [0, 59])
        np.testing.assert_array_equal(z, [69, 0])


if __name__ == "__main__":
    unittest.main()
