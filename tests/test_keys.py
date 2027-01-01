"""Tests for src.warehouse.keys: adding the declared keys without changing a row."""

from __future__ import annotations

import unittest
from unittest import mock

import duckdb

from src.modeling import model_runs
from src.warehouse import keys
from src.warehouse.contracts import META_CONTRACTS, enforced_keys
from src.warehouse.warehouse_meta import DataQualityError, TableBuild, materialize_table

BUILD = TableBuild(
    table="silver.finished_later",
    layer="silver",
    sources=("src/warehouse/finished_later.py",),
    builder="python -m src.warehouse.finished_later",
)
SEASONS_TABLE = model_runs.RUN_SEASONS_TABLE
OLD_SEASONS = (
    f"CREATE OR REPLACE TABLE {SEASONS_TABLE} AS SELECT * FROM "
    "(VALUES ('a', 2017, 0.24), ('a', 2018, NULL), ('b', 2017, 0.25)) t(run_id, season, brier)"
)


class KeyTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.addCleanup(self.connection.close)
        for schema in ("silver", "meta"):
            self.connection.execute(f"CREATE SCHEMA {schema}")

    def rows(self, table: str) -> list[tuple[object, ...]]:
        return self.connection.execute(f"FROM {table} ORDER BY ALL").fetchall()


class PrimaryKeyTests(KeyTestCase):
    def build(self, values: str) -> int:
        select = f"SELECT * FROM (VALUES {values}) t(game_pk, finished_date)"
        return materialize_table(self.connection, BUILD, select)

    def test_a_recorded_build_has_its_primary_key_each_time(self) -> None:
        for values in ("(1, 1), (2, 2)", "(1, 1), (2, 2), (3, 3)"):
            self.build(values)
            self.assertEqual(
                enforced_keys(self.connection, BUILD.table, "PRIMARY KEY"), {"game_pk"}
            )
        with self.assertRaises(duckdb.ConstraintException):
            self.connection.execute(f"INSERT INTO {BUILD.table} VALUES (1, 9)")

    def test_a_repeated_or_empty_key_stops_the_build(self) -> None:
        for values in ("(1, 1), (1, 2)", "(1, 1), (NULL, 2)"):
            with self.subTest(values), self.assertRaisesRegex(DataQualityError, "primary key"):
                self.build(values)

    def test_a_table_with_its_key_or_without_a_contract_is_left_alone(self) -> None:
        self.build("(1, 1)")
        self.assertFalse(keys.add_primary_key(self.connection, BUILD.table))
        self.assertFalse(keys.add_primary_key(self.connection, "silver.unknown"))

    def test_the_build_works_inside_a_transaction(self) -> None:
        self.build("(1, 1)")
        self.connection.execute("BEGIN")
        self.build("(1, 1), (2, 2)")
        self.connection.execute("ROLLBACK")
        self.assertEqual(self.rows(BUILD.table), [(1, 1)])
        self.assertTrue(enforced_keys(self.connection, BUILD.table, "PRIMARY KEY"))


class ApplyKeysTests(KeyTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.connection.execute(f"CREATE TABLE {model_runs.RUNS_TABLE} (run_id VARCHAR)")
        self.connection.execute(f"INSERT INTO {model_runs.RUNS_TABLE} VALUES ('a'), ('b')")
        self.connection.execute(OLD_SEASONS)

    def test_old_tables_get_both_kinds_of_key_and_keep_their_rows(self) -> None:
        before = self.rows(SEASONS_TABLE)
        changed = keys.apply_keys(self.connection)
        self.assertEqual(changed, [model_runs.RUNS_TABLE, SEASONS_TABLE])
        self.assertEqual(self.rows(SEASONS_TABLE), before)
        self.assertEqual(
            enforced_keys(self.connection, SEASONS_TABLE, "PRIMARY KEY"), {"run_id", "season"}
        )
        with self.assertRaises(duckdb.ConstraintException):
            self.connection.execute(f"INSERT INTO {SEASONS_TABLE} VALUES ('zz', 2017, 0.2)")
        self.assertEqual(keys.apply_keys(self.connection), [])

    def test_a_run_can_still_be_deleted_afterwards(self) -> None:
        keys.apply_keys(self.connection)
        self.connection.execute(f"DELETE FROM {SEASONS_TABLE} WHERE run_id = 'b'")
        self.connection.execute(f"DELETE FROM {model_runs.RUNS_TABLE} WHERE run_id = 'b'")
        self.assertEqual(self.rows(model_runs.RUNS_TABLE), [("a",)])

    def test_an_orphan_row_stops_it_and_loses_nothing(self) -> None:
        self.connection.execute(f"INSERT INTO {SEASONS_TABLE} VALUES ('zz', 2017, 0.2)")
        before = self.rows(SEASONS_TABLE)
        with self.assertRaises(duckdb.ConstraintException):
            keys.apply_keys(self.connection)
        self.assertEqual(self.rows(SEASONS_TABLE), before)

    def test_a_table_without_its_key_column_stops_it(self) -> None:
        self.connection.execute(f"CREATE OR REPLACE TABLE {model_runs.RUNS_TABLE} AS SELECT 1 AS x")
        with self.assertRaisesRegex(DataQualityError, "lacks a column"):
            keys.apply_keys(self.connection)

    def test_a_change_to_any_row_is_undone(self) -> None:
        before = self.rows(SEASONS_TABLE)

        def damage(connection: duckdb.DuckDBPyConnection, table: str, _: object) -> None:
            connection.execute(f"UPDATE {table} SET brier = 0.9 WHERE season = 2018")

        with (
            mock.patch.object(keys, "add_foreign_keys", damage),
            self.assertRaisesRegex(DataQualityError, "rows changed"),
        ):
            keys.apply_keys(self.connection)
        self.assertEqual(self.rows(SEASONS_TABLE), before)

    def test_the_digest_sees_every_column_and_ignores_order(self) -> None:
        digest = keys.row_digest(self.connection, SEASONS_TABLE)
        for column, value in (("run_id", "'b'"), ("season", "2030"), ("brier", "0.1")):
            self.connection.execute(OLD_SEASONS)
            self.connection.execute(
                f"UPDATE {SEASONS_TABLE} SET {column} = {value} WHERE season = 2018"
            )
            with self.subTest(column):
                self.assertNotEqual(keys.row_digest(self.connection, SEASONS_TABLE), digest)
        self.connection.execute(f"{OLD_SEASONS} ORDER BY brier")
        self.assertEqual(keys.row_digest(self.connection, SEASONS_TABLE), digest)


class NewStoreTests(KeyTestCase):
    def test_a_new_run_store_needs_no_keys_added(self) -> None:
        from src.modeling import model_experiments, model_store
        from src.sequencing import next_pitch_store
        from src.spreads import spread_store
        from src.strikeouts import strikeout_store
        from src.totals import total_store

        stores = (model_runs, total_store, spread_store, strikeout_store)
        for statement in (model_store._TABLE_DDL, *(d for s in stores for d in s._TABLE_DDL)):
            self.connection.execute(statement)
        next_pitch_store.ensure_tables(self.connection)
        model_experiments.ensure_experiment_table(self.connection)
        self.assertEqual(keys.missing_keys(self.connection), [])
        created = {
            row[0]
            for row in self.connection.execute(
                "SELECT schema_name || '.' || table_name FROM duckdb_tables()"
            ).fetchall()
        }
        documented = {contract.table for contract in META_CONTRACTS}
        self.assertLessEqual(created, documented)
        self.assertEqual(documented - created, {"meta.build_state", "meta.feature_columns"})


if __name__ == "__main__":
    unittest.main()
