"""Tests for dashboards/page_builder.py: file locations, JSON cleaning and the page write."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from dashboards import page_builder


def files_in(directory: Path) -> page_builder.DashboardFiles:
    return page_builder.DashboardFiles(
        template=directory / "demo_template.html",
        page=directory / "demo_dashboard.html",
        data=directory / "demo_data.json",
    )


class TestJsonSafe(unittest.TestCase):
    def test_non_finite_and_missing_values_become_none(self) -> None:
        for value in (None, float("nan"), float("inf"), np.float64("-inf"), np.float32("nan")):
            self.assertIsNone(page_builder.json_safe(value, 4), value)

    def test_floats_are_rounded_and_numpy_scalars_become_python_values(self) -> None:
        self.assertEqual(page_builder.json_safe(np.float64(0.123456), 4), 0.1235)
        self.assertEqual(page_builder.json_safe(0.123456, 6), 0.123456)
        rounded_integer = page_builder.json_safe(np.int64(7), 4)
        self.assertEqual((rounded_integer, type(rounded_integer)), (7, int))

    def test_booleans_stay_booleans(self) -> None:
        for value in (True, np.bool_(True)):
            safe = page_builder.json_safe(value, 4)
            self.assertIs(safe, True)

    def test_other_values_pass_through(self) -> None:
        self.assertEqual(page_builder.json_safe("text", 4), "text")

    def test_records_keep_only_the_named_columns(self) -> None:
        frame = pd.DataFrame({"a": [0.123456, np.nan], "b": [1, 2], "c": ["x", "y"]})
        self.assertEqual(
            page_builder.json_records(frame, ["a", "b"], 2),
            [{"a": 0.12, "b": 1}, {"a": None, "b": 2}],
        )


class TestFiles(unittest.TestCase):
    def test_a_dashboards_three_files_sit_next_to_the_builders(self) -> None:
        files = page_builder.dashboard_files("betting_roi")
        self.assertEqual(files.template.name, "betting_roi_template.html")
        self.assertEqual(files.page.name, "betting_roi_dashboard.html")
        self.assertEqual(files.data.name, "betting_roi_data.json")
        self.assertEqual(files.template.parent, page_builder.DASHBOARD_DIRECTORY)
        self.assertTrue(files.template.exists())


class TestPageWrite(unittest.TestCase):
    def test_the_page_is_the_template_with_the_data_embedded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            files = files_in(Path(directory))
            files.template.write_text("<script>const DATA = __DATA__;</script>", encoding="utf-8")
            page_builder.write_page(files, {"games": [1, 2], "name": "é"})
            page = files.page.read_text(encoding="utf-8")
        self.assertEqual(page, '<script>const DATA = {"games":[1,2],"name":"\\u00e9"};</script>')

    def test_reuse_reads_the_saved_data_without_computing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            files = files_in(Path(directory))
            page_builder.save_data(files, {"saved": 1})
            compute = mock.Mock(return_value={"fresh": 1})
            self.assertEqual(page_builder.compute_or_reuse(files, True, compute), {"saved": 1})
            compute.assert_not_called()

    def test_a_fresh_build_computes_and_saves_the_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            files = files_in(Path(directory))
            data = page_builder.compute_or_reuse(files, False, lambda: {"fresh": 1})
            saved = json.loads(files.data.read_text(encoding="utf-8"))
        self.assertEqual((data, saved), ({"fresh": 1}, {"fresh": 1}))


if __name__ == "__main__":
    unittest.main()
