"""Tests for src/features/weather.py and its feature wiring (pipeline, feature sets, experiments).

An in-memory DuckDB with synthetic bronze/silver tables — no warehouse file.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import ValidationError

from src.features import data_pipeline, feature_sets, weather
from src.modeling import model_experiments as me
from src.retrosheet import config as retrosheet_config

# game_pk, retrosheet id, temperature, wind speed, wind direction, sky
CONDITIONS: list[tuple[int, str, float | None, float | None, str, str]] = [
    (1, "G1", 54.0, 5.0, "tocf", "sunny"),
    (2, "G2", 55.0, 10.0, "tocf", "sunny"),
    (3, "G3", 69.9, 9.0, "fromlf", "cloudy"),
    (4, "G4", 70.0, 15.0, "fromrf", "cloudy"),
    (5, "G5", 89.0, 3.0, "ltor", "overcast"),
    (6, "G6", 90.0, 12.0, "unknown", "sunny"),
    (7, "G7", 95.0, 12.0, "tocf", "dome"),
    (8, "G8", None, 11.0, "rtol", "cloudy"),
]
UNMATCHED_GAME: int = 9
EXPECTED: dict[int, tuple[str | None, str | None]] = {
    1: ("cold", "out_light"),
    2: ("cool", "out_strong"),
    3: ("cool", "in_light"),
    4: ("mild", "in_strong"),
    5: ("warm", "across_light"),
    6: ("hot", "unknown"),
    7: ("dome", "dome"),
    8: (None, "across_strong"),
    UNMATCHED_GAME: (None, None),
}


def _connection() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    for schema in ("bronze", "silver", "gold"):
        connection.execute(f"CREATE SCHEMA {schema}")
    connection.execute("""
        CREATE TABLE bronze.retro_weather (
            retrosheet_game_id VARCHAR, temperature_f DOUBLE, wind_speed_mph DOUBLE,
            wind_direction VARCHAR, sky VARCHAR, precipitation VARCHAR, field_condition VARCHAR
        )""")
    connection.executemany(
        "INSERT INTO bronze.retro_weather VALUES (?, ?, ?, ?, ?, NULL, NULL)",
        [row[1:] for row in CONDITIONS],
    )
    connection.execute(
        "CREATE TABLE silver.game_crosswalk (retrosheet_game_id VARCHAR, mlb_gamepk BIGINT)"
    )
    connection.executemany(
        "INSERT INTO silver.game_crosswalk VALUES (?, ?)",
        [(row[1], row[0]) for row in CONDITIONS] + [("G_UNMATCHED", None)],
    )
    connection.execute(
        "CREATE TABLE silver.games (game_pk BIGINT, season INTEGER, local_date DATE)"
    )
    connection.executemany(
        "INSERT INTO silver.games VALUES (?, 2024, DATE '2024-07-01' + CAST(? AS INTEGER))",
        [(game_pk, game_pk) for game_pk in [*(row[0] for row in CONDITIONS), UNMATCHED_GAME]],
    )
    return connection


class TestCategories(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = _connection()

    def tearDown(self) -> None:
        self.connection.close()

    def test_every_game_gets_its_expected_categories(self) -> None:
        rows = self.connection.execute(
            f"SELECT game_pk, temperature_category, wind_category FROM ({weather.game_weather_sql()})"
        ).fetchall()
        self.assertEqual({row[0]: (row[1], row[2]) for row in rows}, EXPECTED)

    def test_built_table_passes_its_quality_checks(self) -> None:
        self.assertEqual(weather.build_game_weather(self.connection), len(EXPECTED))
        report = weather.quality_report(self.connection)
        for check in weather.QUALITY_ZERO_CHECKS:
            self.assertEqual(getattr(report, check), 0, check)
        self.assertEqual(report.games_without_categories, 2)  # unmatched + no temperature
        self.assertEqual(report.games_awaiting_retrosheet, 0)

    def test_a_season_retrosheet_has_not_published_is_reported_not_gated(self) -> None:
        later = retrosheet_config.LAST_SEASON + 1
        self.connection.execute(
            f"INSERT INTO silver.games VALUES (99, {later}, DATE '{later}-07-01')"
        )
        weather.build_game_weather(self.connection)
        report = weather.quality_report(self.connection)
        self.assertEqual(
            (report.games_without_categories, report.games_awaiting_retrosheet), (2, 1)
        )
        self.assertEqual(report.missing_games, 0)

    def test_bins_must_increase(self) -> None:
        with self.assertRaises(ValidationError):
            weather.WeatherBins(mild_from_f=50.0)
        moved = weather.WeatherBins(hot_from_f=95.0)
        rows = dict(
            self.connection.execute(
                f"SELECT game_pk, temperature_category FROM ({weather.game_weather_sql(moved)})"
            ).fetchall()
        )
        self.assertEqual(rows[6], "warm")  # 90 °F is no longer hot


def _at(frame: pd.DataFrame, row: int, column: str) -> float:
    return float(frame[column].to_numpy(dtype=float)[row])


def _categories() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "temperature_category": ["hot", "dome", None, "cold"],
            "wind_category": ["out_strong", "dome", None, "unknown"],
        }
    )


class TestIndicators(unittest.TestCase):
    def test_one_indicator_per_category_and_none_without_weather(self) -> None:
        indicators = weather.weather_indicators(_categories())
        self.assertEqual(list(indicators.columns), list(weather.INDICATOR_COLUMNS))
        temperature = indicators[list(weather.TEMPERATURE_COLUMNS)].sum(axis=1).tolist()
        wind = indicators[list(weather.WIND_COLUMNS)].sum(axis=1).tolist()
        self.assertEqual(temperature, [1, 1, 0, 1])
        self.assertEqual(wind, [1, 0, 0, 1])  # a dome is marked once, by weather_temp_dome
        self.assertEqual(indicators.loc[0, "weather_wind_out_strong"], 1)
        self.assertEqual(indicators.loc[1, "weather_temp_dome"], 1)
        self.assertNotIn("weather_wind_dome", indicators.columns)

    def test_interactions_multiply_each_indicator(self) -> None:
        frame = weather.weather_indicators(_categories())
        frame[weather.BATTING_POWER_DIFF] = [0.02, 0.01, 0.0, np.nan]
        frame[weather.PITCHING_POWER_DIFF] = [-0.01, 0.01, 0.0, 0.0]
        frame[weather.FAVORITE_PROBABILITY] = [0.6, 0.5, 0.55, 0.4]
        interactions = weather.weather_interactions(frame)
        self.assertEqual(
            list(interactions.columns),
            [
                weather.POWER_GAP_COLUMN,
                *(
                    column
                    for pair in zip(
                        weather.POWER_INTERACTION_COLUMNS,
                        weather.FAVORITE_INTERACTION_COLUMNS,
                        strict=True,
                    )
                    for column in pair
                ),
            ],
        )
        self.assertAlmostEqual(_at(interactions, 0, weather.POWER_GAP_COLUMN), 0.03)
        self.assertAlmostEqual(_at(interactions, 0, "weather_temp_hot_x_power"), 0.03)
        self.assertEqual(_at(interactions, 0, "weather_temp_cold_x_power"), 0.0)
        self.assertAlmostEqual(_at(interactions, 0, "weather_temp_hot_x_elo"), np.log(0.6 / 0.4))
        self.assertTrue(np.isnan(_at(interactions, 3, "weather_temp_cold_x_power")))
        self.assertAlmostEqual(_at(interactions, 3, "weather_temp_cold_x_elo"), np.log(0.4 / 0.6))


class TestPipelineStep(unittest.TestCase):
    def test_add_weather_joins_by_game_without_fan_out(self) -> None:
        connection = _connection()
        weather.build_game_weather(connection)
        raw_games = pd.DataFrame({"game_id": [10, 20, 30], "game_pk": [7, 1, 99]})
        game_features = pd.DataFrame(
            {
                "game_id": [10, 20, 30],
                "game_date": ["2024-07-01"] * 3,
                weather.BATTING_POWER_DIFF: [0.01, 0.02, 0.0],
                weather.PITCHING_POWER_DIFF: [0.0, 0.0, 0.0],
                weather.FAVORITE_PROBABILITY: [0.5, 0.6, 0.55],
            }
        )
        added = data_pipeline.add_weather(game_features, raw_games, connection)
        connection.close()
        self.assertEqual(len(added), 3)
        self.assertNotIn("temperature_category", added.columns)
        expected = set(feature_sets.WEATHER_GROUP_COLUMNS["indicators"])
        expected |= {weather.POWER_GAP_COLUMN, *weather.POWER_INTERACTION_COLUMNS}
        expected |= set(weather.FAVORITE_INTERACTION_COLUMNS)
        self.assertTrue(expected <= set(added.columns))
        self.assertEqual(added.loc[0, "weather_temp_dome"], 1)  # game_pk 7
        self.assertEqual(added.loc[1, "weather_temp_cold"], 1)  # game_pk 1
        self.assertEqual(int(added[list(weather.INDICATOR_COLUMNS)].iloc[2].sum()), 0)  # no weather

    def test_add_weather_blanks_the_seasons_before_retrosheet_only(self) -> None:
        connection = _connection()
        weather.build_game_weather(connection)
        raw_games = pd.DataFrame({"game_id": [10, 20, 30], "game_pk": [7, 99, 99]})
        before = f"{retrosheet_config.FIRST_SEASON - 1}-07-01"
        game_features = pd.DataFrame(
            {
                "game_id": [10, 20, 30],
                "game_date": [before, before, "2024-07-01"],
                weather.BATTING_POWER_DIFF: [0.01, 0.02, 0.0],
                weather.PITCHING_POWER_DIFF: [0.0, 0.0, 0.0],
                weather.FAVORITE_PROBABILITY: [0.5, 0.6, 0.55],
            }
        )
        added = data_pipeline.add_weather(game_features, raw_games, connection)
        connection.close()
        blanked = [
            *weather.INDICATOR_COLUMNS,
            *weather.POWER_INTERACTION_COLUMNS,
            *weather.FAVORITE_INTERACTION_COLUMNS,
        ]
        self.assertTrue(added.loc[:1, blanked].isna().all().all())  # no source before Retrosheet
        indicators = added[list(weather.INDICATOR_COLUMNS)].iloc[2]
        self.assertEqual(float(indicators.sum()), 0.0)  # a game without a record keeps its 0
        self.assertFalse(indicators.isna().any())

    def test_add_weather_is_a_no_op_without_the_gold_table(self) -> None:
        connection = duckdb.connect()
        frame = pd.DataFrame({"game_id": [1]})
        unchanged = data_pipeline.add_weather(
            frame, pd.DataFrame({"game_id": [1], "game_pk": [1]}), connection
        )
        connection.close()
        self.assertEqual(list(unchanged.columns), ["game_id"])


class TestFeatureSetsAndExperiments(unittest.TestCase):
    def test_weather_groups_are_opt_in(self) -> None:
        default = feature_sets.build_feature_set("v2").columns
        self.assertFalse(any(column.startswith("weather_") for column in default))
        with_weather = feature_sets.build_feature_set(
            "v2", weather_groups=("indicators", "power")
        ).columns
        added = with_weather[len(default) :]
        self.assertEqual(
            added,
            (
                *weather.INDICATOR_COLUMNS,
                weather.POWER_GAP_COLUMN,
                *weather.POWER_INTERACTION_COLUMNS,
            ),
        )

    def test_weather_suites_share_variants_with_a_baseline_first(self) -> None:
        for suite in ("weather_compact", "weather_v2"):
            catalog = me.experiment_catalog(suite)
            names = [entry.spec.name for entry in catalog]
            self.assertEqual(names, [variant[0] for variant in me.WEATHER_FAMILY.variants])
            self.assertEqual(catalog[0].spec.parameters["weather"], "none")
            self.assertIn("baseline", catalog[0].spec.description)

    def test_weather_builder_hides_the_other_groups(self) -> None:
        seen: list[list[str]] = []

        class Constant:
            def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
                seen.append(list(features.columns))
                return np.full((len(features), 2), 0.5)

        def builder(
            x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
        ) -> Constant:
            seen.append(list(x_fit.columns))
            return Constant()

        features = pd.DataFrame(
            0.0, index=range(3), columns=["elo_logit", *me.WEATHER_FAMILY.columns]
        )
        labels = pd.Series([0, 1, 0])
        model = me.feature_group_builder(builder, me.WEATHER_FAMILY, ("indicators",))(
            features, labels, features[:0], labels[:0]
        )
        model.predict_proba(features)
        expected = ["elo_logit", *weather.INDICATOR_COLUMNS]
        self.assertEqual(seen, [expected, expected])


if __name__ == "__main__":
    unittest.main()
