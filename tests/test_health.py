"""Tests for src.warehouse.health: what fails the check-up and what is only a note."""

from __future__ import annotations

import contextlib
import io
import unittest
from unittest import mock

import duckdb

from src.warehouse import health
from src.warehouse.health import Section, TimedQuery
from src.warehouse.warehouse_meta import ensure_meta_tables


class HealthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.addCleanup(self.connection.close)
        ensure_meta_tables(self.connection)

    def gate(self, check: str, passed: bool, day: int) -> None:
        self.connection.execute(
            "INSERT INTO meta.dq_results VALUES (1, 'gold.t', ?, ?, 'x = 2', "
            "TIMESTAMP '2026-10-01' + to_days(?::INTEGER))",
            [check, passed, day],
        )

    def test_only_the_latest_result_of_a_gate_counts(self) -> None:
        self.gate("fixed", False, 0)
        self.gate("fixed", True, 1)
        self.gate("broken", True, 0)
        self.gate("broken", False, 1)
        self.assertEqual(health.gates_section(self.connection).problems, ("gold.t broken: x = 2",))

    def test_a_failed_gate_the_later_checks_left_out_is_a_note(self) -> None:
        self.gate("renamed", False, 0)
        self.gate("current", False, 9)
        section = health.gates_section(self.connection)
        self.assertEqual(section.problems, ("gold.t current: x = 2",))
        self.assertEqual(section.notes, ("no longer run: gold.t renamed: x = 2",))

    def test_a_rebuild_without_checks_does_not_clear_a_failure(self) -> None:
        self.gate("current", False, 0)
        self.connection.execute(
            "INSERT INTO meta.build_state (table_name, layer, built_at) "
            "VALUES ('gold.t', 'gold', TIMESTAMP '2026-12-01')"
        )
        self.assertEqual(health.gates_section(self.connection).problems, ("gold.t current: x = 2",))

    def test_a_slow_query_is_a_problem(self) -> None:
        queries = (
            TimedQuery(name="fast", sql="SELECT 1", limit_ms=60_000),
            TimedQuery(name="slow", sql="SELECT 1", limit_ms=-1),
        )
        with mock.patch.object(health, "TIMED_QUERIES", queries):
            problems = health.speed_section(self.connection).problems
        self.assertEqual([problem.split(":")[0] for problem in problems], ["slow"])

    def test_storage_reads_the_open_database(self) -> None:
        self.assertIn("unused", health.storage_section(self.connection).summary)

    def test_notes_pass_and_problems_fail(self) -> None:
        for section, status in (
            (Section(name="a", summary="s", notes=("n",)), 0),
            (Section(name="a", summary="s", problems=("p",)), 1),
        ):
            output = io.StringIO()
            with (
                mock.patch.object(health, "connect", return_value=duckdb.connect()),
                mock.patch.object(health, "SECTIONS", (lambda _, found=section: found,)),
                contextlib.redirect_stdout(output),
            ):
                self.assertEqual(health.main(["--no-speed"]), status)
            self.assertIn("a: s", output.getvalue())


if __name__ == "__main__":
    unittest.main()
