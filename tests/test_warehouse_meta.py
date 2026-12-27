"""Tests for src.warehouse.warehouse_meta: per-table provenance, freshness and quality gates."""

from __future__ import annotations

import contextlib
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import duckdb

from src.warehouse import warehouse, warehouse_meta
from src.warehouse.warehouse_meta import (
    DataQualityError,
    QualityRule,
    RestampedBuild,
    TableBuild,
    TableFreshness,
    adopt_existing_table,
    enforce_quality_rules,
    freshness_report,
    materialize_table,
    range_rule,
    record_build,
    restamp_moved_sources,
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


class TestBuildSeconds(_FreshnessTestCase):
    def seconds(self, table: str) -> float | None:
        return warehouse_meta.read_build_state(self.connection)[table].build_seconds

    def test_a_build_records_the_time_since_the_previous_one(self) -> None:
        with (
            mock.patch.object(warehouse_meta, "_last_build_recorded", 90.0),
            mock.patch("src.warehouse.warehouse_meta.time.monotonic", side_effect=[100.0, 112.5]),
        ):
            self.record("silver.upstream", "silver", "upstream.py")
            self.record("gold.downstream", "gold", "downstream.py", ("silver.upstream",))
        self.assertEqual(self.seconds("silver.upstream"), 10.0)
        self.assertEqual(self.seconds("gold.downstream"), 12.5)

    def test_an_adopted_table_has_no_build_time(self) -> None:
        build = TableBuild(
            table="bronze.raw", layer="bronze", sources=("src/loader.py",), builder="python -m x"
        )
        self.assertTrue(warehouse_meta.adopt_existing_table(self.connection, build))
        self.assertIsNone(self.seconds("bronze.raw"))

    def test_a_warehouse_from_before_the_column_reads_as_untimed_and_gains_it(self) -> None:
        self.record("silver.upstream", "silver", "upstream.py")
        self.connection.execute("ALTER TABLE meta.build_state DROP COLUMN build_seconds")
        self.assertIsNone(self.seconds("silver.upstream"))
        self.record("gold.downstream", "gold", "downstream.py")
        self.assertIsNone(self.seconds("silver.upstream"))
        self.assertIsNotNone(self.seconds("gold.downstream"))

    def test_timings_list_the_slowest_first_and_untimed_tables_last(self) -> None:
        with mock.patch(
            "src.warehouse.warehouse_meta.time.monotonic", side_effect=[10.0, 13.0, 43.0]
        ):
            self.record("bronze.raw", "bronze", "loader.py")
            self.record("silver.upstream", "silver", "upstream.py")
            self.record("gold.downstream", "gold", "downstream.py")
        self.connection.execute(
            "UPDATE meta.build_state SET build_seconds = NULL WHERE table_name = 'bronze.raw'"
        )
        timings = warehouse_meta.build_timings(self.connection)
        self.assertEqual(
            timings["table"].tolist(), ["gold.downstream", "silver.upstream", "bronze.raw"]
        )
        self.assertEqual(timings["build_seconds"].tolist()[:2], [30.0, 3.0])

    def test_timings_of_an_untracked_warehouse_are_empty(self) -> None:
        self.assertTrue(warehouse_meta.build_timings(self.connection).empty)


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
        from src.statcast import statcast_aggregates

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


class TestRestampMovedSources(_FreshnessTestCase):
    def move(self, name: str, folder: str) -> None:
        """Move ``src/<name>`` into ``src/<folder>/`` and change its import line, as the move did."""
        (self.project_root / "src" / folder).mkdir(exist_ok=True)
        old = self.project_root / "src" / name
        (self.project_root / "src" / folder / name).write_text(f"# {name} moved\n")
        old.unlink()

    def previous(self, *names: str) -> dict[str, bytes]:
        return {f"src/{name}": (self.project_root / "src" / name).read_bytes() for name in names}

    @staticmethod
    def moved(text: str) -> str:
        return text.replace("src/upstream.py", "src/core/upstream.py").replace(
            "src.upstream", "src.core.upstream"
        )

    def built_at(self, table: str) -> object:
        row = self.connection.execute(
            "SELECT built_at FROM meta.build_state WHERE table_name = ?", [table]
        ).fetchone()
        return row[0] if row else None

    def test_a_current_table_stays_current_under_its_new_path(self) -> None:
        self.record("silver.upstream", "silver", "upstream.py")
        self.record("gold.downstream", "gold", "downstream.py", ("silver.upstream",))
        previous = self.previous("upstream.py", "downstream.py")
        built_at = self.built_at("silver.upstream")
        self.move("upstream.py", "core")
        self.assertEqual(self.statuses()["silver.upstream"], "stale")  # what a plain move does

        restamped = restamp_moved_sources(self.connection, previous, self.moved)

        self.assertEqual(restamped, [RestampedBuild("silver.upstream", was_current=True)])
        statuses = self.statuses()
        self.assertEqual((statuses["silver.upstream"], statuses["gold.downstream"]), ("ok", "ok"))
        self.assertEqual(self.built_at("silver.upstream"), built_at)
        row = self.connection.execute(
            "SELECT code_sources, builder FROM meta.build_state WHERE table_name = 'silver.upstream'"
        ).fetchone()
        self.assertEqual(row, (["src/core/upstream.py"], "python -m src.core.upstream"))

    def test_a_stale_table_stays_stale(self) -> None:
        self.record("silver.upstream", "silver", "upstream.py")
        (self.project_root / "src" / "upstream.py").write_text("# edited, never rebuilt\n")
        previous = self.previous("upstream.py")
        self.move("upstream.py", "core")

        restamped = restamp_moved_sources(self.connection, previous, self.moved)

        self.assertEqual(restamped, [RestampedBuild("silver.upstream", was_current=False)])
        self.assertEqual(self.statuses()["silver.upstream"], "stale")

    def test_a_record_naming_an_unknown_old_file_is_left_alone(self) -> None:
        self.record("silver.upstream", "silver", "upstream.py")
        self.move("upstream.py", "core")
        self.assertEqual(restamp_moved_sources(self.connection, {}, self.moved), [])
        self.assertEqual(self.statuses()["silver.upstream"], "stale")

    def test_a_second_run_changes_nothing(self) -> None:
        self.record("silver.upstream", "silver", "upstream.py")
        self.record("gold.downstream", "gold", "downstream.py")
        previous = self.previous("upstream.py", "downstream.py")
        self.move("upstream.py", "core")
        restamp_moved_sources(self.connection, previous, self.moved)
        before = self.connection.execute("SELECT * FROM meta.build_state ORDER BY 1").fetchall()

        self.assertEqual(restamp_moved_sources(self.connection, previous, self.moved), [])
        after = self.connection.execute("SELECT * FROM meta.build_state ORDER BY 1").fetchall()
        self.assertEqual(after, before)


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


class TestAutoRebuild(unittest.TestCase):
    @staticmethod
    def verdict(table: str, builder: str, status: str = "stale") -> TableFreshness:
        return TableFreshness.model_validate(
            {"table": table, "layer": "gold", "status": status, "reason": "", "built_at": None,
             "builder": builder}
        )  # fmt: skip

    def test_a_stale_table_of_a_rebuilt_layer_is_still_listed(self) -> None:
        owned = "python -m src.warehouse.warehouse --layers gold"
        other = self.verdict("gold.b", "python -m src.b")
        reports = [
            [self.verdict("gold.a", owned), other],
            [self.verdict("gold.a", owned, "ok"), other],
        ]
        printed = io.StringIO()
        with (
            mock.patch.object(warehouse, "connect"),
            mock.patch.object(warehouse, "freshness_report", side_effect=reports),
            mock.patch.object(warehouse, "build_layers") as built,
            contextlib.redirect_stdout(printed),
        ):
            warehouse.run_auto_rebuild()
        built.assert_called_once_with(["gold"])
        self.assertIn("still stale: gold.b", printed.getvalue())
        self.assertNotIn("gold.a", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
