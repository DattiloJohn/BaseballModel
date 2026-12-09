"""Tests for src/warehouse/finished_later.py."""

from __future__ import annotations

import unittest

import duckdb

from src.core.sql_helpers import ALL_COUNTED
from src.odds.odds_api import close
from src.warehouse import finished_later as fl


def late_warehouse(with_table: bool = True) -> duckdb.DuckDBPyConnection:
    """A small warehouse with games finished later and games that only look like it.

    Retrosheet marks 10 and an unmatched game suspended; 21 is played on two dates, 20
    postponed and then played, 22 played once.
    """
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver")
    connection.execute(
        "CREATE TABLE silver.games AS SELECT * FROM (VALUES (10), (11), (20), (21), (22), (23)) t(game_pk)"
    )
    connection.execute(
        "CREATE TABLE bronze.retro_games AS SELECT * FROM (VALUES ('A', 'suspended'), "
        "('B', NULL), ('C', 'suspended')) t(retrosheet_game_id, game_status)"
    )
    connection.execute(
        "CREATE TABLE silver.game_crosswalk AS SELECT * FROM (VALUES ('A', 10), ('B', 11), "
        "('C', NULL)) t(retrosheet_game_id, mlb_gamepk)"
    )
    connection.execute(
        "CREATE TABLE bronze.mlb_first_pitch AS SELECT * FROM (VALUES "
        "(20, DATE '2024-04-11', 'Postponed', 1), (20, DATE '2024-08-30', 'Final', 2), "
        "(21, DATE '2024-05-01', 'Final', 3), (21, DATE '2024-05-02', 'Final', 4), "
        "(22, DATE '2024-06-01', 'Final', 5), "
        "(23, DATE '2024-07-01', 'Final', 6), (23, DATE '2024-07-01', 'Final', 7)) "
        "t(game_pk, local_date, status, scheduled_ts)"
    )
    if with_table:
        connection.execute(f"CREATE TABLE {fl.TABLE} AS {fl.finished_later_sql()}")
    return connection


class TestRule(unittest.TestCase):
    def test_both_sources_are_read(self) -> None:
        connection = late_warehouse()
        try:
            rows = connection.execute(f"SELECT game_pk, source FROM {fl.TABLE}").fetchall()
        finally:
            connection.close()
        # postponed-then-played and unmatched Retrosheet games are not finished later
        # 23 has two start times on one date (a resumption stamped with a placeholder time)
        self.assertEqual(rows, [(10, "retrosheet"), (21, "first_pitch"), (23, "first_pitch")])

    def test_the_played_statuses_match_the_odds_module(self) -> None:
        self.assertEqual(fl.PLAYED_STATUSES_SQL, close.PLAYED_SQL)

    def test_the_condition_and_the_set(self) -> None:
        connection = late_warehouse()
        try:
            condition = fl.counted_condition(connection)
            counted = connection.execute(
                f"SELECT game_pk FROM silver.games WHERE {condition} ORDER BY game_pk"
            ).fetchall()
            late = fl.load_finished_later(connection)
        finally:
            connection.close()
        self.assertEqual(counted, [(11,), (20,), (22,)])
        self.assertEqual(late, frozenset({10, 21, 23}))

    def test_without_the_table_every_game_counts(self) -> None:
        connection = late_warehouse(with_table=False)
        try:
            self.assertEqual(fl.counted_condition(connection), ALL_COUNTED)
            self.assertEqual(fl.load_finished_later(connection), frozenset())
        finally:
            connection.close()

    def test_the_totals_model_drops_the_same_games(self) -> None:
        """The totals history's own rule (``was_suspended``) uses the same two sources."""
        from src.totals import total_features

        sql = total_features.history_sql()
        self.assertIn("game_status = 'suspended'", sql)
        self.assertIn("count(DISTINCT local_date) > 1 OR count(DISTINCT scheduled_ts) > 1", sql)


if __name__ == "__main__":
    unittest.main()
