"""Tests for src/weather/iem_asos.py on hand-made station files."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import duckdb
import requests

from src.weather import iem_asos as ia

HEADER = "station,valid,lon,lat,tmpf,dwpf,relh,alti,mslp\n"
ROWS = (
    "BOS,2019-07-01 00:54,-71.0097,42.3606,67.00,61.00,81.33,29.77,1008.2\n"
    "BOS,2019-07-01 01:05,-71.0097,42.3606,67.00,61.00,81.05,29.78,\n"
    "BOS,2020-07-01 01:05,-71.0097,42.3606,70.00,60.00,70.0,29.90,1012.0\n"
    "BOS,2021-07-01 01:05,-71.0097,42.3606,M,M,,29.95,\n"
)


class FakeResponse:
    def __init__(self, text: str, status: int = 200) -> None:
        self.text, self.status = text, status

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise requests.HTTPError(str(self.status))


class TestParse(unittest.TestCase):
    def test_rows_are_typed_and_2020_is_dropped(self) -> None:
        frame = ia.parse_station(HEADER + ROWS, "BOS")
        self.assertEqual(list(frame.columns), list(ia.COLUMNS))
        self.assertEqual(len(frame), 3)  # the 2020 row is gone
        self.assertEqual(frame["valid_utc"].dt.year.tolist(), [2019, 2019, 2021])
        self.assertEqual(frame["tmpf"].iloc[0], 67.0)
        self.assertEqual(frame["alti_inhg"].iloc[1], 29.78)
        self.assertEqual(frame["latitude"].iloc[0], 42.3606)

    def test_missing_markers_become_nan(self) -> None:
        frame = ia.parse_station(HEADER + ROWS, "BOS")
        self.assertTrue(math.isnan(float(frame["mslp_hpa"].iloc[1])))
        self.assertTrue(math.isnan(float(frame["tmpf"].iloc[2])))  # 'M'
        self.assertEqual(float(frame["alti_inhg"].iloc[2]), 29.95)

    def test_a_report_without_a_time_is_dropped(self) -> None:
        text = HEADER + ROWS + "BOS,,-71.0,42.3,60.0,50.0,70.0,29.9,\n"
        self.assertEqual(len(ia.parse_station(text, "BOS")), 3)


class TestStations(unittest.TestCase):
    def test_every_station_serves_some_venue_and_every_venue_has_a_station(self) -> None:
        self.assertEqual(set(ia.STATIONS), set(ia.VENUE_STATIONS.values()))
        self.assertEqual(len(ia.STATIONS), len(set(ia.STATIONS)))
        self.assertTrue(all(isinstance(v, int) for v in ia.VENUE_STATIONS))

    def test_the_query_covers_the_seasons_and_the_variables(self) -> None:
        params = ia.request_params("BOS")
        self.assertEqual((params["year1"], params["year2"]), (ia.FIRST_YEAR, ia.LAST_YEAR))
        self.assertEqual(params["station"], "BOS")
        data = params["data"]
        assert isinstance(data, list)
        self.assertEqual(sorted(data), ["alti", "dwpf", "mslp", "relh", "tmpf"])


class TestFetchAndCache(unittest.TestCase):
    big = HEADER + ROWS * 40

    def test_a_nearly_empty_download_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            ia.fetch_station("BOS", lambda *a, **k: FakeResponse(HEADER + ROWS))

    def test_a_failed_request_is_retried(self) -> None:
        attempts: list[int] = []

        def get(url: str, params: dict[str, Any], timeout: int) -> FakeResponse:
            attempts.append(1)
            return FakeResponse(self.big, status=500 if len(attempts) < 2 else 200)

        with mock.patch("src.core.http_client.time.sleep"):
            self.assertEqual(ia.fetch_station("BOS", get), self.big)
        self.assertEqual(len(attempts), 2)

    def test_each_station_is_asked_for_once_unless_refreshed(self) -> None:
        asked: list[str] = []

        def get(url: str, params: dict[str, Any], timeout: int) -> FakeResponse:
            asked.append(str(params["station"]))
            return FakeResponse(HEADER + ROWS.replace("BOS", str(params["station"])) * 40)

        with tempfile.TemporaryDirectory() as folder:
            ia.download(Path(folder), get)
            self.assertEqual(sorted(asked), sorted(ia.STATIONS))
            ia.download(Path(folder), get)
            self.assertEqual(len(asked), len(ia.STATIONS))
            ia.download(Path(folder), get, refresh=True)
            self.assertEqual(len(asked), 2 * len(ia.STATIONS))
            frame = ia.read_cache(Path(folder))
            self.assertEqual(set(frame["station"]), set(ia.STATIONS))
            self.assertTrue((frame["valid_utc"].dt.year != 2020).all())

    def test_a_missing_station_file_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(FileNotFoundError):
            ia.read_cache(Path(folder))


class TestTyped(unittest.TestCase):
    def test_select_types_the_columns(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.register("asos_frame", ia.parse_station(HEADER + ROWS, "BOS"))
        described = connection.execute(f"DESCRIBE {ia.select_sql()}").fetchall()
        types = {str(row[0]): str(row[1]) for row in described}
        self.assertEqual(types["valid_utc"], "TIMESTAMP")
        self.assertEqual(types["tmpf"], "DOUBLE")
        self.assertEqual(connection.execute(ia.select_sql()).fetchall()[0][0], "BOS")


if __name__ == "__main__":
    unittest.main()
