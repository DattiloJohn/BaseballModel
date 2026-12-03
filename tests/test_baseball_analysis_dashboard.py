"""Tests for dashboards/build_baseball_analysis_dashboard.py: the snapshot's columns and files."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import duckdb

from dashboards import baseball_analysis_definitions as definitions
from dashboards import build_baseball_analysis_dashboard as analysis
from dashboards.page_builder import DashboardData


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


class TestSnapshotReplacement(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.snapshot = self.root / "snapshot"
        self.snapshot.mkdir()
        (self.snapshot / "old.parquet").write_bytes(b"old")

    def build(self, column: str, rows: int = 1) -> DashboardData:
        """Run :func:`analysis.compute` on one table ``gold.t`` with one column."""
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA gold")
        connection.execute(f"CREATE TABLE gold.t AS SELECT range AS {column} FROM range({rows})")
        with (
            mock.patch.object(analysis, "PARQUET_DIRECTORY", self.snapshot),
            mock.patch.object(analysis, "connect", return_value=connection),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return analysis.compute()

    def files(self) -> list[str]:
        return sorted(str(path.relative_to(self.root)) for path in self.root.rglob("*"))

    def test_a_finished_build_replaces_the_old_snapshot(self) -> None:
        self.build("game_pk")
        self.assertEqual(self.files(), ["snapshot", "snapshot/gold.t.parquet"])

    def test_a_stopped_build_keeps_the_old_snapshot(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no definition"):
            self.build("no_such_column_xyz")
        self.assertEqual(self.files(), ["snapshot", "snapshot/old.parquet"])
        self.assertEqual((self.snapshot / "old.parquet").read_bytes(), b"old")

    def test_files_left_by_a_killed_build_are_cleared(self) -> None:
        leftover = self.root / "snapshot.staging"
        leftover.mkdir()
        (leftover / "half.parquet").write_bytes(b"half")
        self.build("game_pk")
        self.assertEqual(self.files(), ["snapshot", "snapshot/gold.t.parquet"])

    def test_large_files_are_marked_for_range_reads_and_nothing_is_left_out(self) -> None:
        with mock.patch.object(analysis, "RANGE_READ_BYTES", 10_000):
            data = self.build("game_pk", rows=50_000)
        table = data["tables"][0]
        self.assertGreater(table["bytes"], 10_000)
        self.assertTrue(table["range_read"])
        self.assertEqual(table["rows"], 50_000)
        self.assertEqual(data["left_out"], [])
        self.assertFalse(self.build("game_pk")["tables"][0]["range_read"])

    def test_the_first_build_needs_no_old_snapshot(self) -> None:
        shutil.rmtree(self.snapshot)
        self.build("game_pk")
        self.assertEqual(self.files(), ["snapshot", "snapshot/gold.t.parquet"])


class TestDefinitions(unittest.TestCase):
    def test_pitch_tables_describe_each_pitch_not_the_game(self) -> None:
        for table in ("bronze.statcast_pitches", "silver.pitches"):
            pitcher = definitions.column_definition(table, "pitcher") or ""
            self.assertIn("threw the pitch", pitcher)
            self.assertIn(
                "before this pitch", definitions.column_definition(table, "home_score") or ""
            )
            self.assertIn(
                "README §9 item 19", definitions.column_definition(table, "plate_x") or ""
            )
        self.assertIn(
            "threw the pitch", definitions.column_definition("gold.pitch_sequence", "pitcher") or ""
        )
        self.assertIn(
            "Retrosheet id", definitions.column_definition("bronze.retro_events", "batter_id") or ""
        )
        self.assertIn(
            "MLB (MLBAM)",
            definitions.column_definition("gold.platoon_game_splits", "player_id") or "",
        )

    def test_every_column_in_the_saved_manifest_has_a_definition(self) -> None:
        manifest = json.loads(analysis.FILES.data.read_text(encoding="utf-8"))
        for table in manifest["tables"]:
            for column in table["columns"]:
                text = definitions.column_definition(table["table"], column["name"])
                self.assertTrue(text, f"{table['table']}.{column['name']}")

    def test_sides_and_differences_compose_with_the_stem(self) -> None:
        table = "platinum.game_features"
        stem = definitions.column_definition(table, "teamOBP_rolling_avg")
        assert stem is not None
        self.assertIn(f"{definitions.GAME_FEATURES_TEAM_WINDOW} games", stem)
        self.assertEqual(
            definitions.column_definition(table, "home_teamOBP_rolling_avg"),
            f"{stem} The home team's value.",
        )
        self.assertEqual(
            definitions.column_definition(table, "teamOBP_rolling_avg_diff"),
            f"{stem} Home team's value minus the away team's.",
        )

    def test_batter_windows_and_slots(self) -> None:
        table = "platinum.lineup_features"
        self.assertIn(
            "previous 15 games",
            definitions.column_definition("gold.batter_game_stats", "woba_r15") or "",
        )
        slot = definitions.column_definition(table, "away_batter_3_k_pct_eb") or ""
        self.assertIn("3rd hitter in the away team's starting lineup", slot)
        self.assertIn("strikeout rate", slot.lower())

    def test_pitcher_tables_read_windows_as_starts(self) -> None:
        rolled = definitions.column_definition(
            "gold.pitch_tunnel_rolling", "rolling_fb_slider_tunnel_5"
        )
        self.assertIn("previous 5 starts", rolled or "")
        decision = definitions.column_definition(
            "gold.swing_decision_rolling", "rolling_take_quality_plus_25"
        )
        self.assertIn("previous 25 games", decision or "")
        self.assertIn(
            "not shrunk",
            definitions.column_definition("gold.pitcher_game_stats", "xwoba_allowed_vs_L") or "",
        )

    def test_unknown_columns_have_no_definition_and_stop_the_build(self) -> None:
        self.assertIsNone(definitions.column_definition("gold.anything", "no_such_column_xyz"))
        with self.assertRaisesRegex(RuntimeError, "no definition"):
            definitions.table_definitions("gold.anything", ["game_pk", "no_such_column_xyz"])

    def test_game_features_built_with_other_windows_stops_the_build(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "other rolling windows"):
            definitions.table_definitions("platinum.game_features", ["game_pk", "bullpen_ip_999g"])


if __name__ == "__main__":
    unittest.main()
