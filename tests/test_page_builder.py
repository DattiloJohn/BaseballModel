"""Tests for dashboards/page_builder.py: file locations, JSON cleaning and the page write."""

from __future__ import annotations

import datetime
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sports_core.dashboard_page import PAGE_FOLDER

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
            page_builder.write_page(files, {"built": "2026-10-13", "name": "é"})
            page = files.page.read_text(encoding="utf-8")
        self.assertEqual(
            page,
            '<script>const DATA = {"built":"2026-10-13","name":"\\u00e9","refreshed":"10/13/2026"};</script>',
        )

    def test_the_shared_script_goes_where_the_template_asks_for_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            files = files_in(Path(directory))
            files.template.write_text("const DATA = __DATA__;\n__SHARED_SCRIPT__", encoding="utf-8")
            page_builder.write_page(files, {"built": "2026-10-13", "note": "__SHARED_SCRIPT__"})
            page = files.page.read_text(encoding="utf-8")
        shared = page_builder.SHARED_SCRIPT.read_text(encoding="utf-8")
        self.assertTrue(page.endswith(shared))
        self.assertIn('"note":"__SHARED_SCRIPT__"', page)  # the data itself is never rewritten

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

    def test_the_page_carries_the_refresh_label_and_the_saved_data_does_not(self) -> None:
        built = "2026-10-17T20:05:31-04:00"
        with tempfile.TemporaryDirectory() as directory:
            files = files_in(Path(directory))
            files.template.write_text("const DATA = __DATA__;", encoding="utf-8")
            data = page_builder.compute_or_reuse(files, False, lambda: {"built": built})
            page_builder.write_page(files, data)
            page = files.page.read_text(encoding="utf-8")
            saved = json.loads(files.data.read_text(encoding="utf-8"))
        self.assertEqual(
            page, f'const DATA = {{"built":"{built}","refreshed":"10/17/2026 8:05 PM EDT"}};'
        )
        self.assertEqual(saved, {"built": built})


class TestRefreshTime(unittest.TestCase):
    def test_the_label_is_eastern_time_with_the_zone_of_that_date(self) -> None:
        cases = {
            "2026-10-17T20:05:31-04:00": "10/17/2026 8:05 PM EDT",
            "2026-01-05T09:07:00-05:00": "01/05/2026 9:07 AM EST",
            "2026-10-18T00:05:00+00:00": "10/17/2026 8:05 PM EDT",  # UTC turned into Eastern
            "2026-07-04T12:00:00-04:00": "07/04/2026 12:00 PM EDT",
            "2026-07-04T00:30:00-04:00": "07/04/2026 12:30 AM EDT",
        }
        for built, label in cases.items():
            self.assertEqual(page_builder.refreshed_label(built), label, built)

    def test_data_saved_with_only_a_date_shows_the_date(self) -> None:
        self.assertEqual(page_builder.refreshed_label("2026-10-13"), "10/13/2026")

    def test_the_stored_time_is_now_in_eastern_time_to_the_second(self) -> None:
        stored = page_builder.refresh_time()
        moment = datetime.datetime.fromisoformat(stored)
        self.assertEqual(moment.microsecond, 0)
        self.assertEqual(
            moment.utcoffset(), moment.astimezone(page_builder.DISPLAY_TIME_ZONE).utcoffset()
        )
        self.assertLess(abs((datetime.datetime.now(datetime.UTC) - moment).total_seconds()), 60)

    def test_every_dashboard_stores_and_shows_the_refresh_time(self) -> None:
        directory = page_builder.DASHBOARD_DIRECTORY
        pages = {
            path.name.removesuffix("_template.html"): path
            for path in directory.glob("*_template.html")
        }
        self.assertEqual(len(pages), 3)  # the others are built from the shared pages
        pages["stat_stability"] = PAGE_FOLDER / "stability" / "3_page.js"
        for name, page in pages.items():
            text = page.read_text(encoding="utf-8")
            self.assertIn("Last refreshed", text, name)
            self.assertIn("DATA.refreshed", text, name)
            self.assertNotIn("DATA.built", text, name)
            builder = directory / f"build_{name}_dashboard.py"
            self.assertIn(
                '"built": refresh_time(),', builder.read_text(encoding="utf-8"), builder.name
            )


if __name__ == "__main__":
    unittest.main()
