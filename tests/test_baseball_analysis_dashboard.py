"""Tests for dashboards/build_baseball_analysis_dashboard.py: the snapshot's columns and files."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import duckdb

from dashboards import build_baseball_analysis_dashboard as analysis


class TestColumns(unittest.TestCase):
    def test_roles_follow_the_duckdb_type(self) -> None:
        for column_type in ("BIGINT", "DOUBLE", "SMALLINT", "DECIMAL(10,2)", "FLOAT"):
            self.assertEqual(analysis.column_role(column_type), "numeric", column_type)
        for column_type in ("DATE", "TIMESTAMP", "TIMESTAMP WITH TIME ZONE", "TIMESTAMP_NS"):
            self.assertEqual(analysis.column_role(column_type), "date", column_type)
        for column_type in ("VARCHAR", "BOOLEAN", "UUID"):
            self.assertEqual(analysis.column_role(column_type), "category", column_type)

    def test_types_the_browser_cannot_read_as_numbers_are_cast(self) -> None:
        self.assertEqual(analysis.export_type("HUGEINT"), "DOUBLE")
        self.assertEqual(analysis.export_type("UBIGINT"), "DOUBLE")
        self.assertEqual(analysis.export_type("TIME"), "VARCHAR")
        self.assertEqual(analysis.export_type("INTERVAL"), "VARCHAR")
        self.assertIsNone(analysis.export_type("BIGINT"))
        self.assertIsNone(analysis.export_type("TIMESTAMP WITH TIME ZONE"))

    def test_dropped_columns_are_left_out_and_casts_are_named(self) -> None:
        original = {"a": "BIGINT", "b": "HUGEINT", "blob": "VARCHAR"}
        columns = analysis.export_columns(list(original.items()), ["blob"])
        self.assertEqual(columns, [("a", "BIGINT"), ("b", "DOUBLE")])
        self.assertEqual(
            analysis.select_sql("gold.t", columns, original),
            'SELECT "a", CAST("b" AS DOUBLE) AS "b" FROM "gold"."t"',
        )

    def test_identifiers_are_quoted(self) -> None:
        self.assertEqual(analysis.quoted('odd"name'), '"odd""name"')


class TestExport(unittest.TestCase):
    def test_a_table_is_written_to_one_file_with_every_row(self) -> None:
        connection = duckdb.connect()
        columns = ", ".join(f"random() AS c{index}" for index in range(20))
        connection.execute(f"CREATE TABLE wide AS SELECT range AS id, {columns} FROM range(5000)")
        with tempfile.TemporaryDirectory() as directory:
            path = analysis.write_table(
                connection, "main.wide", "SELECT * FROM wide", Path(directory)
            )
            self.assertEqual(path.name, "main.wide.parquet")
            self.assertEqual(analysis.parquet_rows(connection, path), 5_000)
            restored = f"read_parquet('{path}')"
            for left, right in ((restored, "wide"), ("wide", restored)):
                differing = connection.execute(
                    f"SELECT count(*) FROM (SELECT * FROM {left} EXCEPT ALL SELECT * FROM {right})"
                ).fetchone()
                self.assertEqual(differing, (0,), f"rows of {left} missing from {right}")

    def test_an_empty_table_has_no_rows(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE TABLE empty (id BIGINT)")
        with tempfile.TemporaryDirectory() as directory:
            path = analysis.write_table(
                connection, "main.empty", "SELECT * FROM empty", Path(directory)
            )
            self.assertEqual(analysis.parquet_rows(connection, path), 0)

    def test_the_isolated_and_meta_schemas_are_never_exported(self) -> None:
        for schema in ("isolated", "meta", "archive"):
            self.assertNotIn(schema, analysis.SCHEMAS)


if __name__ == "__main__":
    unittest.main()
