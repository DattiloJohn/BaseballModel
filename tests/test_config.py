"""Tests for src.core.config: environment parsing and validation of project settings."""

from __future__ import annotations

import unittest

from src.core.config import DEFAULT_N_JOBS, PROJECT_ROOT, ProjectSettings, SettingsError


class TestProjectSettingsFromEnvironment(unittest.TestCase):
    def test_defaults_when_variables_are_absent(self) -> None:
        settings = ProjectSettings.from_environment({})
        self.assertEqual(settings.runtime.n_jobs, DEFAULT_N_JOBS)
        self.assertIsNone(settings.runtime.duckdb_threads)
        self.assertEqual(settings.paths.warehouse_path, PROJECT_ROOT / "data" / "warehouse.duckdb")

    def test_paths_are_rooted_at_the_repository_not_the_working_directory(self) -> None:
        settings = ProjectSettings.from_environment({})
        self.assertEqual(settings.paths.project_root, PROJECT_ROOT)
        self.assertTrue(settings.paths.statcast_landing_dir.is_relative_to(PROJECT_ROOT))

    def test_reads_resource_limits(self) -> None:
        settings = ProjectSettings.from_environment(
            {"BASEBALL_N_JOBS": "8", "BASEBALL_DUCKDB_THREADS": "1"}
        )
        self.assertEqual(settings.runtime.n_jobs, 8)
        self.assertEqual(settings.runtime.duckdb_threads, 1)

    def test_all_cores_is_allowed(self) -> None:
        self.assertEqual(
            ProjectSettings.from_environment({"BASEBALL_N_JOBS": "-1"}).runtime.n_jobs, -1
        )

    def test_warehouse_override(self) -> None:
        settings = ProjectSettings.from_environment({"BASEBALL_WAREHOUSE": "/tmp/scratch.duckdb"})
        self.assertEqual(str(settings.paths.warehouse_path), "/tmp/scratch.duckdb")

    def test_non_integer_is_rejected_with_the_variable_name(self) -> None:
        with self.assertRaisesRegex(SettingsError, "BASEBALL_N_JOBS"):
            ProjectSettings.from_environment({"BASEBALL_N_JOBS": "abc"})

    def test_zero_jobs_is_rejected(self) -> None:
        with self.assertRaises(SettingsError):
            ProjectSettings.from_environment({"BASEBALL_N_JOBS": "0"})

    def test_zero_duckdb_threads_is_rejected(self) -> None:
        with self.assertRaises(SettingsError):
            ProjectSettings.from_environment({"BASEBALL_DUCKDB_THREADS": "0"})


if __name__ == "__main__":
    unittest.main()
