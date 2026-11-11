"""Tests for src/features/air_weather.py on hand-made reports and games (no warehouse)."""

from __future__ import annotations

import math
import unittest

import duckdb
import pandas as pd

from src.features import air_weather as aw


def at(frame: pd.DataFrame, key: object, column: str) -> float:
    """The float at ``frame.loc[key, column]``."""
    return float(frame[column].to_numpy(dtype=float)[frame.index.get_loc(key)])


def series(*values: float) -> pd.Series[float]:
    return pd.Series(list(values), dtype=float)


class TestPhysics(unittest.TestCase):
    def test_temperature_conversion(self) -> None:
        self.assertEqual(
            aw.fahrenheit_to_celsius(series(32.0, 212.0, 50.0)).tolist(), [0.0, 100.0, 10.0]
        )

    def test_vapor_pressure_at_known_temperatures(self) -> None:
        out = aw.vapor_pressure_hpa(series(0.0, 20.0, 30.0))
        self.assertAlmostEqual(float(out.iloc[0]), 6.1121, places=4)
        self.assertAlmostEqual(float(out.iloc[1]), 23.37, delta=0.05)
        self.assertAlmostEqual(float(out.iloc[2]), 42.4, delta=0.1)

    def test_station_pressure_from_the_altimeter_setting_and_elevation(self) -> None:
        sea = aw.station_pressure_hpa(series(29.92), series(0.0))
        self.assertAlmostEqual(float(sea.iloc[0]), 29.92 * 33.8639, places=3)  # 1013.2 hPa
        coors = aw.station_pressure_hpa(series(29.92), series(5190.0))
        self.assertAlmostEqual(float(coors.iloc[0]), 837.0, delta=1.0)

    def test_dry_air_density_matches_the_standard_atmosphere(self) -> None:
        density = aw.air_density_kgm3(series(1013.25), series(0.0), series(15.0))
        self.assertAlmostEqual(float(density.iloc[0]), 1.225, places=3)

    def test_humid_air_is_lighter_and_thin_air_is_lighter_still(self) -> None:
        dry = aw.air_density_kgm3(series(1013.25), series(0.0), series(25.0))
        humid = aw.air_density_kgm3(series(1013.25), series(30.0), series(25.0))
        high = aw.air_density_kgm3(series(837.0), series(0.0), series(25.0))
        self.assertLess(float(humid.iloc[0]), float(dry.iloc[0]))
        self.assertLess(float(high.iloc[0]), float(humid.iloc[0]))
        self.assertAlmostEqual(float(high.iloc[0]) / float(dry.iloc[0]), 837.0 / 1013.25, places=3)

    def test_derived_columns_by_hand(self) -> None:
        readings = pd.DataFrame(
            {"tmpf": [68.0], "dwpf": [50.0], "alti_inhg": [29.92], "elevation_ft": [0.0]}
        )
        out = aw.derived_columns(readings).iloc[0]
        self.assertEqual(float(out["air_temp_f_pre"]), 68.0)
        self.assertEqual(float(out["dew_point_f"]), 50.0)
        self.assertAlmostEqual(float(out["vapor_pressure_hpa"]), 12.28, delta=0.05)
        self.assertAlmostEqual(float(out["humidity_pct"]), 52.5, delta=0.3)
        self.assertAlmostEqual(float(out["station_pressure_hpa"]), 1013.2, delta=0.1)
        self.assertAlmostEqual(float(out["air_density_kgm3"]), 1.2, delta=0.01)

    def test_missing_elevation_gives_no_pressure_or_density(self) -> None:
        readings = pd.DataFrame(
            {"tmpf": [68.0], "dwpf": [50.0], "alti_inhg": [29.92], "elevation_ft": [float("nan")]}
        )
        out = aw.derived_columns(readings).iloc[0]
        self.assertTrue(math.isnan(float(out["station_pressure_hpa"])))
        self.assertTrue(math.isnan(float(out["air_density_kgm3"])))
        self.assertAlmostEqual(float(out["humidity_pct"]), 52.5, delta=0.3)  # needs no elevation


def games(*rows: tuple[int, str, int, float]) -> pd.DataFrame:
    """Games of ``(game_pk, Eastern start, venue id, elevation)``."""
    return pd.DataFrame(
        {
            "game_pk": [r[0] for r in rows],
            "game_start": pd.to_datetime([r[1] for r in rows]),
            "venue_id": [r[2] for r in rows],
            "elevation_ft": [r[3] for r in rows],
        }
    )


def reports(*rows: tuple[str, str, float]) -> pd.DataFrame:
    """Reports of ``(station, UTC time, temperature)`` with fixed dew point and altimeter."""
    return pd.DataFrame(
        {
            "station": [r[0] for r in rows],
            "valid_utc": pd.to_datetime([r[1] for r in rows]),
            "tmpf": [r[2] for r in rows],
            "dwpf": 50.0,
            "alti_inhg": 29.92,
        }
    )


class TestBuild(unittest.TestCase):
    # 7:05 pm Eastern daylight on 1 July 2022 is 23:05 UTC: the cutoff is 22:05 UTC
    start = "2022-07-01 19:05"

    def test_the_latest_report_before_the_cutoff_is_used(self) -> None:
        out = aw.build_frame(
            games((1, self.start, 3, 21.0)),  # Fenway Park -> BOS
            reports(
                ("BOS", "2022-07-01 20:51", 60.0),
                ("BOS", "2022-07-01 21:51", 70.0),
                ("BOS", "2022-07-01 22:10", 99.0),
            ),
        ).set_index("game_pk")
        self.assertEqual(
            at(out, 1, "air_temp_f_pre"), 70.0
        )  # not the 22:10 report: after the cutoff
        self.assertAlmostEqual(at(out, 1, "obs_age_min"), 14.0)
        self.assertEqual(out.loc[1, "station"], "BOS")

    def test_a_report_exactly_at_the_cutoff_counts(self) -> None:
        out = aw.build_frame(
            games((1, self.start, 3, 21.0)), reports(("BOS", "2022-07-01 22:05", 70.0))
        )
        self.assertEqual(float(out["air_temp_f_pre"].iloc[0]), 70.0)

    def test_a_stale_report_is_not_used(self) -> None:
        out = aw.build_frame(
            games((1, self.start, 3, 21.0)), reports(("BOS", "2022-07-01 18:50", 70.0))
        )
        self.assertTrue(math.isnan(float(out["air_temp_f_pre"].iloc[0])))  # 3 hours 15 minutes old

    def test_each_venue_reads_its_own_station(self) -> None:
        out = aw.build_frame(
            games((1, self.start, 3, 21.0), (2, self.start, 3289, 10.0)),
            reports(("BOS", "2022-07-01 21:55", 70.0), ("LGA", "2022-07-01 21:55", 80.0)),
        ).set_index("game_pk")
        self.assertEqual(at(out, 1, "air_temp_f_pre"), 70.0)
        self.assertEqual(at(out, 2, "air_temp_f_pre"), 80.0)

    def test_a_venue_without_a_station_is_empty_but_kept(self) -> None:
        out = aw.build_frame(
            games((1, self.start, 99999, 0.0), (2, self.start, 3, 21.0)),
            reports(("BOS", "2022-07-01 21:55", 70.0)),
        ).set_index("game_pk")
        self.assertEqual(sorted(out.index.tolist()), [1, 2])
        self.assertTrue(math.isnan(at(out, 1, "air_density_kgm3")))
        self.assertFalse(math.isnan(at(out, 2, "air_density_kgm3")))

    def test_the_lead_time_is_a_setting(self) -> None:
        late = aw.AirSettings(lead_minutes=0)
        out = aw.build_frame(
            games((1, self.start, 3, 21.0)), reports(("BOS", "2022-07-01 22:50", 90.0)), late
        )
        self.assertEqual(float(out["air_temp_f_pre"].iloc[0]), 90.0)  # 22:50 is before 23:05

    def test_elevation_lowers_the_pressure_and_density(self) -> None:
        out = aw.build_frame(
            games((1, self.start, 19, 5190.0), (2, self.start, 3, 21.0)),
            reports(("DEN", "2022-07-01 21:55", 80.0), ("BOS", "2022-07-01 21:55", 80.0)),
        ).set_index("game_pk")
        self.assertLess(
            at(out, 1, "station_pressure_hpa"), at(out, 2, "station_pressure_hpa") - 150
        )
        self.assertLess(at(out, 1, "air_density_kgm3"), at(out, 2, "air_density_kgm3") * 0.85)

    def test_columns_are_the_spec_plus_the_info_columns(self) -> None:
        out = aw.build_frame(
            games((1, self.start, 3, 21.0)), reports(("BOS", "2022-07-01 21:55", 70.0))
        )
        self.assertEqual(list(out.columns), ["game_pk", *aw.GAME_COLUMNS, *aw.INFO_COLUMNS])
        self.assertTrue(set(aw.SPEC.model_columns) <= set(out.columns))

    def test_a_later_report_never_changes_an_earlier_games_value(self) -> None:
        base = reports(("BOS", "2022-07-01 21:55", 70.0))
        more = pd.concat([base, reports(("BOS", "2022-07-02 21:55", 55.0))], ignore_index=True)
        a = aw.build_frame(games((1, self.start, 3, 21.0)), base)
        b = aw.build_frame(games((1, self.start, 3, 21.0)), more)
        self.assertEqual(a["air_density_kgm3"].tolist(), b["air_density_kgm3"].tolist())


class TestSql(unittest.TestCase):
    def test_only_complete_reports_are_read_and_games_carry_their_venue(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze")
        connection.execute(
            """CREATE TABLE bronze.asos_observations AS SELECT * FROM (VALUES
               ('BOS', TIMESTAMP '2022-07-01 21:55:00', 70.0, 50.0, 29.92),
               ('BOS', TIMESTAMP '2022-07-01 22:00:00', 70.0, NULL, 29.92),
               ('BOS', TIMESTAMP '2022-07-01 22:02:00', NULL, 50.0, 29.92),
               ('BOS', TIMESTAMP '2022-07-01 22:03:00', 70.0, 50.0, NULL))
               AS t(station, valid_utc, tmpf, dwpf, alti_inhg)"""
        )
        connection.execute(
            """CREATE TABLE silver.games AS SELECT 1 AS game_pk, TIMESTAMP '2022-07-01 19:05:00' AS game_date"""
        )
        connection.execute(
            """CREATE TABLE bronze.mlb_schedule_info AS
               SELECT 1 AS game_pk, 3 AS venue_id, 21.0 AS venue_elevation_ft"""
        )
        observations = connection.execute(aw.observations_sql()).df()
        self.assertEqual(len(observations), 1)
        games_frame = connection.execute(aw.games_sql()).df()
        self.assertEqual(
            (games_frame["venue_id"].iloc[0], games_frame["elevation_ft"].iloc[0]), (3, 21.0)
        )
        out = aw.build_frame(games_frame, observations)
        self.assertEqual(float(out["air_temp_f_pre"].iloc[0]), 70.0)


if __name__ == "__main__":
    unittest.main()
