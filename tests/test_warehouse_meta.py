"""Tests for src.warehouse_meta: per-table provenance, freshness and quality gates."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import duckdb

from src import warehouse_meta
from src.warehouse_meta import (
    DataQualityError,
    QualityRule,
    TableBuild,
    adopt_existing_table,
    enforce_quality_rules,
    freshness_report,
    materialize_table,
    range_rule,
    record_build,
)


class _FreshnessTestCase(unittest.TestCase):
    """In-memory warehouse with a fake project root holding editable source files."""

    def setUp(self) -> None:
        self.project_root = Path(tempfile.mkdtemp())
        (self.project_root / "src").mkdir()
        for name in ("upstream.py", "downstream.py", "loader.py"):
            (self.project_root / "src" / name).write_text(f"# {name}\n")
        self.root_patch = mock.patch.object(warehouse_meta, "PROJECT_ROOT", self.project_root)
        self.root_patch.start()
        self.connection = duckdb.connect()
        for schema in ("bronze", "silver", "gold"):
            self.connection.execute(f"CREATE SCHEMA {schema}")
        self.connection.execute("CREATE TABLE bronze.raw AS SELECT 1 AS x")
        self.connection.execute("CREATE TABLE silver.upstream AS SELECT 1 AS x")
        self.connection.execute("CREATE TABLE gold.downstream AS SELECT 1 AS x")

    def tearDown(self) -> None:
        self.connection.close()
        self.root_patch.stop()

    def record(self, table: str, layer: str, source: str, depends_on: tuple[str, ...] = ()) -> None:
        record_build(
            self.connection,
            TableBuild(
                table=table,
                layer=layer,  # type: ignore[arg-type]  # literal checked by the model at runtime
                sources=(f"src/{source}",),
                depends_on=depends_on,
                builder=f"python -m src.{source[:-3]}",
            ),
        )

    def statuses(self) -> dict[str, str]:
        return {verdict.table: verdict.status for verdict in freshness_report(self.connection)}


class TestFreshness(_FreshnessTestCase):
    def test_everything_ok_right_after_building_in_order(self) -> None:
        self.record("silver.upstream", "silver", "upstream.py")
        self.record("gold.downstream", "gold", "downstream.py", ("silver.upstream",))
        statuses = self.statuses()
        self.assertEqual(statuses["silver.upstream"], "ok")
        self.assertEqual(statuses["gold.downstream"], "ok")

    def test_editing_a_source_file_makes_only_its_tables_stale(self) -> None:
        self.record("silver.upstream", "silver", "upstream.py")
        self.record("gold.downstream", "gold", "downstream.py")
        (self.project_root / "src" / "downstream.py").write_text("# changed\n")
        statuses = self.statuses()
        self.assertEqual(statuses["silver.upstream"], "ok")
        self.assertEqual(statuses["gold.downstream"], "stale")

    def test_rebuilding_an_upstream_makes_dependents_stale(self) -> None:
        self.record("silver.upstream", "silver", "upstream.py")
        self.record("gold.downstream", "gold", "downstream.py", ("silver.upstream",))
        time.sleep(0.01)
        self.record("silver.upstream", "silver", "upstream.py")
        self.assertEqual(self.statuses()["gold.downstream"], "stale")

    def test_stale_upstream_propagates(self) -> None:
        self.record("silver.upstream", "silver", "upstream.py")
        self.record("gold.downstream", "gold", "downstream.py", ("silver.upstream",))
        (self.project_root / "src" / "upstream.py").write_text("# changed\n")
        self.assertEqual(self.statuses()["gold.downstream"], "stale")

    def test_cached_aggregate_is_rebuilt_after_its_upstream(self) -> None:
        # a cached gold aggregate must not be reused once its upstream data was rebuilt,
        # even though its own code is unchanged (it would miss newly loaded games)
        from src import statcast_aggregates

        self.record("silver.upstream", "silver", "upstream.py")
        self.record("gold.downstream", "gold", "downstream.py", ("silver.upstream",))
        self.assertEqual(warehouse_meta.table_freshness(self.connection, "gold.downstream"), "ok")
        self.assertTrue(
            statcast_aggregates._cached_table_is_usable(self.connection, "gold.downstream")
        )
        time.sleep(0.01)
        self.record("silver.upstream", "silver", "upstream.py")
        self.assertFalse(
            statcast_aggregates._cached_table_is_usable(self.connection, "gold.downstream")
        )
        self.assertIsNone(warehouse_meta.table_freshness(self.connection, "gold.unrecorded"))

    def test_rebuilding_restores_convergence(self) -> None:
        self.record("silver.upstream", "silver", "upstream.py")
        self.record("gold.downstream", "gold", "downstream.py", ("silver.upstream",))
        (self.project_root / "src" / "upstream.py").write_text("# changed\n")
        self.record("silver.upstream", "silver", "upstream.py")
        time.sleep(0.01)
        self.record("gold.downstream", "gold", "downstream.py", ("silver.upstream",))
        self.assertEqual(set(self.statuses().values()) - {"untracked"}, {"ok"})

    def test_rows_without_provenance_are_legacy(self) -> None:
        warehouse_meta.ensure_meta_tables(self.connection)
        self.connection.execute(
            "INSERT INTO meta.build_state (table_name, layer, rows, code_fingerprint, built_at) "
            "VALUES ('silver.upstream', 'silver', 1, 'abc', now())"
        )
        self.assertEqual(self.statuses()["silver.upstream"], "legacy")

    def test_tables_without_a_record_are_untracked(self) -> None:
        self.assertEqual(self.statuses()["gold.downstream"], "untracked")

    def test_bronze_is_fresh_regardless_of_loader_edits(self) -> None:
        self.record("bronze.raw", "bronze", "loader.py")
        (self.project_root / "src" / "loader.py").write_text("# changed\n")
        self.assertEqual(self.statuses()["bronze.raw"], "ok")

    def test_adopting_an_existing_table_keeps_its_build_time(self) -> None:
        self.record("bronze.raw", "bronze", "loader.py")
        before = self.connection.execute("SELECT built_at FROM meta.build_state").fetchone()
        time.sleep(0.01)
        build = TableBuild(
            table="bronze.raw", layer="bronze", sources=("src/loader.py",), builder="load"
        )
        self.assertFalse(adopt_existing_table(self.connection, build))
        after = self.connection.execute("SELECT built_at FROM meta.build_state").fetchone()
        self.assertEqual(before, after)


class TestMaterializeTable(_FreshnessTestCase):
    def test_creates_schema_and_table_and_records_the_build(self) -> None:
        build = TableBuild(
            table="platinum.summary",
            layer="platinum",
            sources=("src/downstream.py",),
            depends_on=("gold.downstream",),
            builder="python -m src.downstream",
        )
        row_count = materialize_table(
            self.connection, build, "SELECT x FROM gold.downstream UNION ALL SELECT 2"
        )
        self.assertEqual(row_count, 2)
        recorded = self.connection.execute(
            "SELECT rows, builder FROM meta.build_state WHERE table_name = 'platinum.summary'"
        ).fetchone()
        self.assertEqual(recorded, (2, "python -m src.downstream"))

    def test_replaces_an_existing_table(self) -> None:
        build = TableBuild(
            table="gold.downstream", layer="gold", sources=("src/downstream.py",), builder="x"
        )
        materialize_table(self.connection, build, "SELECT 5 AS x")
        values = self.connection.execute("SELECT x FROM gold.downstream").fetchall()
        self.assertEqual(values, [(5,)])


class TestTableBuildValidation(unittest.TestCase):
    def test_table_names_must_be_schema_qualified(self) -> None:
        with self.assertRaises(ValueError):
            TableBuild(table="pitches", layer="silver", sources=(), builder="x")

    def test_unknown_layer_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TableBuild(table="x.y", layer="diamond", sources=(), builder="x")  # type: ignore[arg-type]  # invalid on purpose


class TestQualityRules(unittest.TestCase):
    def test_failures_are_persisted_and_raised(self) -> None:
        connection = duckdb.connect()
        rules = [
            QualityRule(check_name="dup_grain", passed=True, detail="dup_grain = 0"),
            range_rule("mean_plus", 120.0, 95.0, 105.0),
        ]
        with self.assertRaisesRegex(DataQualityError, "mean_plus"):
            enforce_quality_rules(connection, "gold.example", rules)
        stored = connection.execute(
            "SELECT check_name, passed FROM meta.dq_results ORDER BY 1"
        ).fetchall()
        self.assertEqual(stored, [("dup_grain", True), ("mean_plus", False)])
        connection.close()

    def test_passing_rules_do_not_raise(self) -> None:
        connection = duckdb.connect()
        enforce_quality_rules(
            connection, "gold.example", [range_rule("mean_plus", 100.0, 95.0, 105.0)]
        )
        connection.close()


if __name__ == "__main__":
    unittest.main()
