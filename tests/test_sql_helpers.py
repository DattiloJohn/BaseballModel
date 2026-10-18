"""Tests for src.core.sql_helpers: SQL fragments shared by the feature builders."""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.core.sql_helpers import (
    RollingWindowSpec,
    rolling_table_sql,
    sql_in_list,
    starting_pitchers_sql,
    table_exists,
)
from tests.support import create_game_spine


def _per_game_scores() -> pd.DataFrame:
    """One pitcher: three 2021 starts (10, 20, 30) and one 2022 start (40)."""
    return pd.DataFrame(
        {
            "pitcher_id": [1, 1, 1, 1],
            "game_pk": [100, 101, 102, 200],
            "game_date": pd.to_datetime(["2021-04-01", "2021-04-06", "2021-04-11", "2022-04-01"]),
            "season": [2021, 2021, 2021, 2022],
            "score": [10.0, 20.0, 30.0, 40.0],
        }
    )


class TestSqlInList(unittest.TestCase):
    def test_renders_quoted_values_in_order(self) -> None:
        self.assertEqual(sql_in_list(["FF", "SI"]), "('FF', 'SI')")

    def test_escapes_embedded_quotes(self) -> None:
        self.assertEqual(sql_in_list(["O'Neil"]), "('O''Neil')")


class TestRollingWindowSpec(unittest.TestCase):
    def test_rejects_empty_or_non_positive_windows(self) -> None:
        with self.assertRaises(ValueError):
            RollingWindowSpec(entity_column="pitcher_id", window_sizes=())
        with self.assertRaises(ValueError):
            RollingWindowSpec(entity_column="pitcher_id", window_sizes=(0,))

    def test_window_names_are_in_output_order(self) -> None:
        spec = RollingWindowSpec(entity_column="pitcher_id", window_sizes=(2, 5))
        self.assertEqual(
            spec.window_names(),
            [("w_r2", "2"), ("w_r5", "5"), ("w_season", "season"), ("w_career", "career")],
        )


class TestRollingTableSql(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.register("scores", _per_game_scores())
        create_game_spine(self.connection, _per_game_scores())
        spec = RollingWindowSpec(entity_column="pitcher_id", window_sizes=(2,))
        sql = rolling_table_sql("scores", ["pitcher_id", "game_pk", "season"], ["score"], spec, 1)
        self.rolled = self.connection.execute(sql).df()

    def tearDown(self) -> None:
        self.connection.close()

    def test_output_columns(self) -> None:
        self.assertEqual(
            list(self.rolled.columns),
            [
                "pitcher_id",
                "game_pk",
                "season",
                "rolling_score_2",
                "rolling_score_season",
                "rolling_score_career",
            ],
        )

    def test_first_game_has_no_prior_data(self) -> None:
        first = self.rolled.iloc[0]
        self.assertTrue(pd.isna(first["rolling_score_2"]))
        self.assertTrue(pd.isna(first["rolling_score_career"]))

    def test_windows_exclude_the_current_game(self) -> None:
        third = self.rolled[self.rolled["game_pk"] == 102].iloc[0]
        self.assertAlmostEqual(third["rolling_score_2"], 15.0)
        self.assertAlmostEqual(third["rolling_score_season"], 15.0)

    def test_season_resets_but_career_spans(self) -> None:
        next_season = self.rolled[self.rolled["game_pk"] == 200].iloc[0]
        self.assertTrue(pd.isna(next_season["rolling_score_season"]))
        self.assertAlmostEqual(next_season["rolling_score_career"], 20.0)


class TestRollingTableSqlFollowsFirstPitch(unittest.TestCase):
    """A doubleheader whose early game (13:05) has the larger ``game_pk``.

    Ordered by ``game_pk`` the late game would come first, and the early game's window
    would hold a score that had not happened yet.
    """

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        scores = pd.DataFrame(
            {
                "pitcher_id": [1, 1],
                "game_pk": [500, 400],
                "game_date": pd.to_datetime(["2021-04-01", "2021-04-01"]),
                "season": [2021, 2021],
                "score": [10.0, 99.0],
            }
        )
        self.connection.register("scores", scores)
        create_game_spine(
            self.connection,
            pd.DataFrame(
                {
                    "game_pk": [500, 400],
                    "game_date": ["2021-04-01 13:05:00", "2021-04-01 19:05:00"],
                }
            ),
        )
        spec = RollingWindowSpec(entity_column="pitcher_id", window_sizes=(2,))
        sql = rolling_table_sql("scores", ["pitcher_id", "game_pk", "season"], ["score"], spec, 1)
        self.rolled = self.connection.execute(sql).df().set_index("game_pk")

    def tearDown(self) -> None:
        self.connection.close()

    def _value(self, game_pk: int, window: str) -> float:
        return float(self.rolled.loc[[game_pk], window].to_numpy(dtype=float)[0])

    def test_the_early_game_does_not_see_the_late_game(self) -> None:
        for window in ("rolling_score_2", "rolling_score_season", "rolling_score_career"):
            self.assertTrue(pd.isna(self._value(500, window)), window)

    def test_the_late_game_sees_the_early_game(self) -> None:
        for window in ("rolling_score_2", "rolling_score_season", "rolling_score_career"):
            self.assertAlmostEqual(self._value(400, window), 10.0)


class TestStartingPitchersSql(unittest.TestCase):
    def test_one_row_per_side_and_nulls_dropped(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        connection.execute(
            "CREATE TABLE silver.games AS SELECT * FROM (VALUES (1, DATE '2023-05-01', 2023), "
            "(2, DATE '2023-05-02', 2023)) t(game_pk, local_date, season)"
        )
        connection.execute(
            "CREATE TABLE silver.game_boxscore AS SELECT * FROM (VALUES (1, 11, 12), (2, 21, NULL)) "
            "t(game_pk, homeSP_ID, awaySP_ID)"
        )
        starters = connection.execute(starting_pitchers_sql()).df()
        self.assertEqual(sorted(starters["pitcher_id"]), [11, 12, 21])
        self.assertEqual(int(starters["is_home"].sum()), 2)
        connection.close()


class TestTableExists(unittest.TestCase):
    def test_detects_tables_and_views(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA gold")
        connection.execute("CREATE TABLE gold.t AS SELECT 1 AS x")
        connection.execute("CREATE VIEW gold.v AS SELECT * FROM gold.t")
        self.assertTrue(table_exists(connection, "gold", "t"))
        self.assertTrue(table_exists(connection, "gold", "v"))
        self.assertFalse(table_exists(connection, "gold", "missing"))
        connection.close()


if __name__ == "__main__":
    unittest.main()
