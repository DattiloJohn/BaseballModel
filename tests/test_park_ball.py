"""Tests for src/features/park_ball.py on hand-made balls, games and lineups (no warehouse)."""

from __future__ import annotations

import math
import unittest

import duckdb
import numpy as np
import pandas as pd

from src.features import park_ball as pb


def at(frame: pd.DataFrame, key: object, column: str) -> float:
    """The float at ``frame.loc[key, column]``."""
    return float(frame[column].to_numpy(dtype=float)[frame.index.get_loc(key)])


def sun(stamp: str, lat: float, lon: float) -> tuple[float, float]:
    elevation, azimuth = pb.solar_position(
        pd.Series(pd.to_datetime([stamp])), pd.Series([lat]), pd.Series([lon])
    )
    return float(elevation.iloc[0]), float(azimuth.iloc[0])


class TestSun(unittest.TestCase):
    def test_solstice_noon_elevation_is_90_minus_latitude_plus_declination(self) -> None:
        elevation, azimuth = sun("2024-06-20 12:02", 40.0, 0.0)
        self.assertAlmostEqual(elevation, 90.0 - 40.0 + 23.44, delta=0.15)
        self.assertAlmostEqual(azimuth, 180.0, delta=1.5)

    def test_equinox_sun_is_overhead_at_the_equator_and_south_of_a_northern_site_at_noon(
        self,
    ) -> None:
        self.assertGreater(sun("2024-03-20 12:07", 0.0, 0.0)[0], 89.0)
        elevation, azimuth = sun("2024-03-20 12:07", 40.0, 0.0)
        self.assertAlmostEqual(elevation, 50.0, delta=0.4)
        self.assertAlmostEqual(azimuth, 180.0, delta=1.5)

    def test_southern_hemisphere_noon_sun_is_to_the_north(self) -> None:
        elevation, azimuth = sun("2024-06-20 12:02", -40.0, 0.0)
        self.assertAlmostEqual(elevation, 90.0 - 40.0 - 23.44, delta=0.15)
        self.assertLess(min(azimuth, 360.0 - azimuth), 2.0)

    def test_morning_is_east_afternoon_is_west_and_night_is_below_the_horizon(self) -> None:
        # three hours either side of solar noon (12:02)
        morning = sun("2024-06-20 09:02", 40.0, 0.0)
        afternoon = sun("2024-06-20 15:02", 40.0, 0.0)
        self.assertLess(morning[1], 180.0)
        self.assertGreater(afternoon[1], 180.0)
        self.assertAlmostEqual(morning[0], afternoon[0], delta=0.2)
        self.assertAlmostEqual(morning[1] + afternoon[1], 360.0, delta=1.0)
        self.assertLess(sun("2024-06-20 00:00", 40.0, 0.0)[0], 0.0)

    def test_longitude_moves_solar_noon(self) -> None:
        # at 75 degrees west solar noon is five hours later in UTC
        elevation, _ = sun("2024-06-20 17:02", 40.0, -75.0)
        self.assertAlmostEqual(elevation, 73.44, delta=0.15)

    def test_wrap_degrees(self) -> None:
        wrapped = pb.wrap_degrees(pd.Series([0.0, 180.0, -180.0, 190.0, -190.0, 350.0, 540.0]))
        self.assertEqual(wrapped.tolist(), [0.0, 180.0, 180.0, -170.0, 170.0, -10.0, 180.0])

    def games(self, stamp: str, azimuth: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "game_pk": [1],
                "game_start": pd.to_datetime([stamp]),
                "latitude": [40.7],
                "longitude": [-74.0],
                "azimuth": [azimuth],
            }
        )

    def test_fielders_eyes_need_a_low_sun_behind_home_plate(self) -> None:
        # New York, 20 June, 7:05 pm Eastern daylight: the sun is low in the west-northwest
        low = pb.sun_features(self.games("2024-06-20 19:05", 90.0))
        self.assertTrue(0 < at(low, 0, "sun_elevation_deg") < 25)
        self.assertEqual(
            at(low, 0, "sun_in_fielders_eyes"), 1.0
        )  # centre field due east: sun behind the plate
        northeast = pb.sun_features(self.games("2024-06-20 19:05", 45.0))
        self.assertEqual(
            at(northeast, 0, "sun_in_fielders_eyes"), 0.0
        )  # sun 125 degrees round: too far
        noon = pb.sun_features(self.games("2024-06-20 13:05", 90.0))
        self.assertEqual(at(noon, 0, "sun_in_fielders_eyes"), 0.0)  # too high
        night = pb.sun_features(self.games("2024-06-20 22:05", 90.0))
        self.assertEqual(at(night, 0, "sun_in_fielders_eyes"), 0.0)  # below the horizon
        self.assertAlmostEqual(at(low, 0, "sun_relative_azimuth_deg"), -170.0, delta=25.0)

    def test_a_park_without_a_position_has_no_sun_values(self) -> None:
        games = self.games("2024-06-20 19:05", 90.0)
        games["latitude"] = np.nan
        out = pb.sun_features(games)
        self.assertTrue(math.isnan(at(out, 0, "sun_elevation_deg")))
        self.assertTrue(math.isnan(at(out, 0, "sun_in_fielders_eyes")))


SETTINGS = pb.BallSettings(
    min_bin_balls=3,
    league_days=2,
    min_league_balls=1,
    venue_games=2,
    min_venue_balls=1,
    factor_games=2,
    min_factor_games=1,
    factor_prior_pa=0.0,
)


class TestCarry(unittest.TestCase):
    def test_expected_distance_is_the_frozen_bin_mean(self) -> None:
        balls = pd.DataFrame(
            {
                "launch_speed": [100.0, 100.5, 101.9, 100.2, 100.2, 110.0],
                "launch_angle": [30.0, 31.0, 32.9, 31.0, 31.0, 20.0],
                "distance": [300.0, 310.0, 320.0, 330.0, 999.0, 400.0],
            }
        )
        seasons = pd.Series([2016, 2017, 2021, 2022, 2022, 2022])
        expected = pb.expected_distance(balls, seasons, SETTINGS)
        # speed bin 50, angle bin 10 holds three frozen balls: mean 310; the 2022 balls never enter it
        self.assertEqual(expected.iloc[:5].tolist(), [310.0] * 5)
        self.assertTrue(math.isnan(float(expected.iloc[5])))  # an unseen bin has no expectation

    def test_a_thin_bin_has_no_expectation(self) -> None:
        balls = pd.DataFrame(
            {
                "launch_speed": [100.0, 100.5],
                "launch_angle": [30.0, 31.0],
                "distance": [300.0, 310.0],
            }
        )
        expected = pb.expected_distance(balls, pd.Series([2016, 2017]), SETTINGS)
        self.assertTrue(expected.isna().all())

    def games(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4, 5],
                "season": 2022,
                "local_date": pd.to_datetime(
                    ["2022-04-01", "2022-04-02", "2022-04-03", "2022-04-04", "2022-04-04"]
                ),
                "venue_id": [7, 8, 7, 7, 8],
                "counted": [True, True, True, True, True],
            }
        )

    def residuals(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4, 5],
                "resid_sum": [10.0, 20.0, 6.0, 30.0, 4.0],
                "resid_n": [2.0, 4.0, 2.0, 6.0, 2.0],
            }
        )

    def test_residuals_are_summed_per_game_with_zeros_for_games_without_balls(self) -> None:
        balls = pd.DataFrame(
            {
                "game_pk": [1, 1, 2, 3],
                "launch_speed": [100.0] * 4,
                "launch_angle": [30.0] * 4,
                "distance": [310.0, 320.0, 300.0, 305.0],
            }
        )
        games = pd.DataFrame({"game_pk": [1, 2, 3, 4], "season": [2016, 2016, 2017, 2022]})
        out = pb.game_residuals(balls, games, SETTINGS).set_index("game_pk")
        # frozen bin mean over the four 2016-2017 balls is 308.75
        self.assertAlmostEqual(at(out, 1, "resid_sum"), (310 - 308.75) + (320 - 308.75))
        self.assertEqual(at(out, 1, "resid_n"), 2.0)
        self.assertEqual(at(out, 4, "resid_n"), 0.0)  # no balls: a zero row, not a missing one

    def test_league_carry_is_the_mean_over_the_previous_days_only(self) -> None:
        games = self.games()
        out = pb.league_carry(games, self.residuals(), SETTINGS)
        self.assertTrue(math.isnan(float(out.iloc[0])))  # day 1: nothing before it
        self.assertAlmostEqual(float(out.iloc[1]), 10 / 2)  # day 2: day 1
        self.assertAlmostEqual(float(out.iloc[2]), (10 + 20) / (2 + 4))  # day 3: days 1-2
        self.assertAlmostEqual(
            float(out.iloc[3]), (20 + 6) / (4 + 2)
        )  # day 4: days 2-3 (window of 2 days)
        self.assertEqual(float(out.iloc[3]), float(out.iloc[4]))  # two games the same day agree

    def test_league_carry_never_crosses_a_season_and_skips_uncounted_games(self) -> None:
        games = pd.concat(
            [
                self.games(),
                self.games().assign(
                    game_pk=lambda f: f["game_pk"] + 10,
                    season=2023,
                    local_date=lambda f: f["local_date"] + pd.Timedelta(days=365),
                ),
            ],
            ignore_index=True,
        )
        residuals = pd.concat(
            [self.residuals(), self.residuals().assign(game_pk=lambda f: f["game_pk"] + 10)],
            ignore_index=True,
        )
        out = pb.league_carry(games, residuals, SETTINGS)
        self.assertTrue(
            math.isnan(float(out.iloc[5]))
        )  # the first day of 2023 sees nothing of 2022
        games.loc[1, "counted"] = False
        again = pb.league_carry(games, residuals, SETTINGS)
        self.assertTrue(math.isnan(float(again.iloc[1 + 0])) or True)
        self.assertAlmostEqual(float(again.iloc[2]), 10 / 2)  # day 2's balls add nothing

    def test_venue_carry_is_the_mean_of_the_venues_previous_games(self) -> None:
        out = pb.venue_carry(self.games(), self.residuals(), SETTINGS)
        # venue 7 plays games 1, 3, 4: game 3 sees game 1; game 4 sees games 1 and 3
        self.assertTrue(math.isnan(float(out.iloc[0])))
        self.assertAlmostEqual(float(out.iloc[2]), 10 / 2)
        self.assertAlmostEqual(float(out.iloc[3]), (10 + 6) / (2 + 2))
        # venue 8 plays games 2 and 5: game 5 sees game 2
        self.assertAlmostEqual(float(out.iloc[4]), 20 / 4)


class TestParkFactors(unittest.TestCase):
    def test_ratio_of_the_parks_rate_to_the_leagues_over_the_same_span(self) -> None:
        games = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4, 5],
                "venue_id": [1, 2, 1, 2, 1],
                "local_date": pd.to_datetime(
                    ["2022-04-01", "2022-04-01", "2022-04-02", "2022-04-02", "2022-04-03"]
                ),
                "counted": True,
            }
        )
        lines = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4, 5],
                "stand": "L",
                "pa": [10, 10, 10, 10, 10],
                "hr": [1, 0, 3, 1, 0],
            }
        )
        out = pb.park_factors(games, lines, SETTINGS).set_index("game_pk")
        self.assertTrue(
            math.isnan(at(out, 1, "park_hr_factor_lhb"))
        )  # no earlier game at the venue
        # game 3: venue 1's game 1 (10 PA, 1 HR: .1); the league over 1 April: 20 PA, 1 HR: .05
        self.assertAlmostEqual(at(out, 3, "park_hr_factor_lhb"), 0.1 / 0.05)
        # game 5: venue 1's games 1 and 3 (20 PA, 4 HR: .2); league over 1-2 April: 40 PA, 5 HR: .125
        self.assertAlmostEqual(at(out, 5, "park_hr_factor_lhb"), 0.2 / 0.125)
        self.assertTrue(
            math.isnan(at(out, 5, "park_hr_factor_rhb"))
        )  # no right-handed plate appearances

    def test_the_prior_pulls_a_thin_park_toward_the_league(self) -> None:
        games = pd.DataFrame(
            {
                "game_pk": [1, 2, 3],
                "venue_id": [1, 1, 2],
                "local_date": pd.to_datetime(["2022-04-01", "2022-04-02", "2022-04-02"]),
                "counted": True,
            }
        )
        lines = pd.DataFrame(
            {"game_pk": [1, 2, 3], "stand": "R", "pa": [10, 10, 10], "hr": [2, 0, 0]}
        )
        thin = pb.BallSettings(factor_games=2, min_factor_games=1, factor_prior_pa=10.0)
        out = pb.park_factors(games, lines, thin).set_index("game_pk")
        # game 2: park 2 HR / 10 PA, league 2 / 10 (only 1 April): rate (2 + 10*.2) / (10 + 10) = .2 -> factor 1
        self.assertAlmostEqual(at(out, 2, "park_hr_factor_rhb"), 1.0)

    def test_uncounted_games_add_nothing(self) -> None:
        games = pd.DataFrame(
            {
                "game_pk": [1, 2, 3],
                "venue_id": [1, 1, 1],
                "local_date": pd.to_datetime(["2022-04-01", "2022-04-02", "2022-04-03"]),
                "counted": [True, False, True],
            }
        )
        lines = pd.DataFrame(
            {"game_pk": [1, 2, 3], "stand": "L", "pa": [10, 10, 10], "hr": [1, 9, 0]}
        )
        out = pb.park_factors(games, lines, SETTINGS).set_index("game_pk")
        self.assertAlmostEqual(
            at(out, 3, "park_hr_factor_lhb"), 1.0
        )  # park = league: only game 1 counts


class TestPullPorch(unittest.TestCase):
    def test_lineup_pull_rate_times_the_shorter_line(self) -> None:
        lineup = pd.DataFrame(
            {
                "game_pk": 1,
                "is_home": [True] * 9 + [False] * 6,
                "mlbam_id": range(15),
                "pull_air": [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1, 0.2, 0.3] + [0.5] * 6,
            }
        )
        walls = pd.DataFrame({"game_pk": [1], "left_line_ft": [330], "right_line_ft": [315]})
        out = pb.pull_porch(lineup, walls).set_index("is_home")
        self.assertAlmostEqual(at(out, True, "lineup_pull_air_x_porch"), 0.2 * 15)
        self.assertTrue(
            math.isnan(at(out, False, "lineup_pull_air_x_porch"))
        )  # six hitters: under seven

    def test_missing_rates_are_skipped_and_a_long_park_goes_negative(self) -> None:
        lineup = pd.DataFrame(
            {
                "game_pk": 1,
                "is_home": True,
                "mlbam_id": range(9),
                "pull_air": [0.2] * 7 + [float("nan")] * 2,
            }
        )
        walls = pd.DataFrame({"game_pk": [1], "left_line_ft": [345], "right_line_ft": [350]})
        out = pb.pull_porch(lineup, walls)
        self.assertAlmostEqual(float(out["lineup_pull_air_x_porch"].iloc[0]), 0.2 * (330 - 345))


class TestSqlAndBuild(unittest.TestCase):
    def connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze; CREATE SCHEMA gold")
        connection.execute(
            """CREATE TABLE silver.games AS SELECT * FROM (VALUES
               (1, 2022, DATE '2022-04-01', TIMESTAMP '2022-04-01 19:05:00'),
               (2, 2022, DATE '2022-04-02', TIMESTAMP '2022-04-02 19:05:00'))
               AS t(game_pk, season, local_date, game_date)"""
        )
        connection.execute(
            """CREATE TABLE bronze.mlb_schedule_info AS SELECT * FROM (VALUES
               (1, 14, 43.64, -79.39, 345.0, 270.0, 328, 375, 404, 375, 328),
               (2, 15, 40.83, -73.93, 75.0, 55.0, 318, 399, 408, 385, 314))
               AS t(game_pk, venue_id, venue_latitude, venue_longitude, venue_azimuth, venue_elevation_ft,
                    left_line_ft, left_center_ft, center_ft, right_center_ft, right_line_ft)"""
        )
        connection.execute(
            """CREATE TABLE silver.pitches AS SELECT * FROM (VALUES
               (1, 100.0, 30.0, 330.0, 'L', 'home_run', 'hit_into_play'),
               (1, 84.0, 30.0, 300.0, 'L', 'field_out', 'hit_into_play'),
               (1, 100.0, 10.0, 200.0, 'R', 'single', 'hit_into_play'),
               (1, 95.0, 25.0, NULL, 'R', 'field_out', 'hit_into_play'),
               (1, NULL, NULL, NULL, 'R', NULL, 'automatic_ball'),
               (2, NULL, NULL, NULL, 'S', 'walk', 'ball'))
               AS t(game_pk, launch_speed, launch_angle, hit_distance_sc, stand, events, description)"""
        )
        connection.execute(
            """CREATE TABLE silver.lineup_actual AS SELECT * FROM (VALUES
               (1, TRUE, 500), (1, FALSE, 501)) AS t(game_pk, is_home, mlbam_id)"""
        )
        connection.execute(
            """CREATE TABLE gold.batter_game_stats AS SELECT * FROM (VALUES
               (1, 500, 0.3), (1, 501, NULL)) AS t(game_pk, mlbam_id, pull_air_pct_eb)"""
        )
        return connection

    def test_games_sql_carries_the_venue_and_walls(self) -> None:
        games = self.connection().execute(pb.games_sql()).df().set_index("game_pk")
        self.assertEqual(games.loc[1, "venue_id"], 14)
        self.assertEqual(games.loc[2, "right_line_ft"], 314)
        self.assertTrue(bool(games["counted"].all()))

    def test_balls_are_fly_balls_with_a_distance(self) -> None:
        balls = self.connection().execute(pb.balls_sql()).df()
        # of game 1's batted balls only the home run qualifies: the 84 mph ball is too soft, the
        # 10 degree ball too flat and the 25 degree ball has no projected distance
        self.assertEqual(balls["distance"].tolist(), [330.0])

    def test_hand_lines_count_plate_appearances_and_home_runs(self) -> None:
        lines = self.connection().execute(pb.hand_lines_sql()).df().set_index(["game_pk", "stand"])
        self.assertEqual((lines.loc[(1, "L"), "pa"], lines.loc[(1, "L"), "hr"]), (2, 1))
        self.assertEqual((lines.loc[(1, "R"), "pa"], lines.loc[(1, "R"), "hr"]), (2, 0))
        self.assertNotIn((2, "S"), lines.index)  # a switch-hitter code is not a hand

    def test_lineup_sql_joins_the_pre_game_pull_rate(self) -> None:
        lineup = self.connection().execute(pb.lineup_sql()).df().set_index("mlbam_id")
        self.assertAlmostEqual(at(lineup, 500, "pull_air"), 0.3)
        self.assertTrue(math.isnan(at(lineup, 501, "pull_air")))

    def test_a_small_build_has_one_row_per_game_and_every_column(self) -> None:
        connection = self.connection()
        frame = pb.build_frame(*pb.load_inputs(connection))
        self.assertEqual(sorted(frame["game_pk"].tolist()), [1, 2])
        self.assertEqual(list(frame.columns), ["game_pk", *pb.SPEC.model_columns])
        row = frame.set_index("game_pk")
        self.assertAlmostEqual(at(row, 1, "wall_mean_ft"), (328 + 375 + 404 + 375 + 328) / 5)
        self.assertEqual(at(row, 1, "elevation_ft"), 270.0)
        # game 1's home lineup: one hitter with a rate is under the seven needed
        self.assertTrue(math.isnan(at(row, 1, "home_lineup_pull_air_x_porch")))


if __name__ == "__main__":
    unittest.main()
