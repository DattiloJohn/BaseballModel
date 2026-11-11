"""Tests for src/statcast/savant_leaderboards.py on hand-made leaderboard files."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import duckdb
import pandas as pd
import requests

from src.statcast import savant_leaderboards as sl

SPRINT_CSV = (
    '"last_name, first_name",player_id,team_id,team,position,age,competitive_runs,bolts,hp_to_1b,sprint_speed\n'
    '"Locastro, Tim",641796,109,AZ,LF,26,104,61.0,3.94,30.7\n'
    '"Turner, Trea",607208,120,WSH,SS,26,244,114.0,4.05,30.3\n'
)
POP_CSV = (
    "entity_name,entity_id,team_id,age,maxeff_arm_2b_3b_sba,exchange_2b_3b_sba,pop_2b_sba_count,"
    "pop_2b_sba,pop_2b_cs,pop_2b_sb,pop_3b_sba_count,pop_3b_sba,pop_3b_cs,pop_3b_sb\n"
    '"Nido, Tomás",621512,121,25,80.1,0.67,16,1.92,1.86,1.93,1,1.58,,1.58\n'
    '"Realmuto, J.T.",592663,143,28,88.4,0.68,38,1.88,1.88,1.89,2,1.42,1.34,1.51\n'
)


class FakeResponse:
    def __init__(self, text: str, status: int = 200) -> None:
        self.content = text.encode("utf-8-sig")
        self.status = status

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise requests.HTTPError(str(self.status))


class TestParse(unittest.TestCase):
    def test_sprint_rows_get_the_season_and_the_project_columns(self) -> None:
        frame = sl.parse_sprint(SPRINT_CSV, 2019)
        self.assertEqual(list(frame.columns), list(sl.SPRINT_COLUMNS))
        self.assertEqual(frame["season"].tolist(), [2019, 2019])
        self.assertEqual(frame["player_id"].tolist(), [641796, 607208])
        self.assertEqual(frame["sprint_speed"].tolist(), [30.7, 30.3])
        self.assertEqual(frame["position"].tolist(), ["LF", "SS"])

    def test_pop_rows_rename_the_entity_id_and_keep_missing_times(self) -> None:
        frame = sl.parse_pop(POP_CSV, 2019)
        self.assertEqual(list(frame.columns), list(sl.POP_COLUMNS))
        self.assertEqual(frame["catcher_id"].tolist(), [621512, 592663])
        self.assertTrue(pd.isna(frame.loc[0, "pop_3b_cs"]))
        self.assertEqual(frame["pop_2b_sba"].tolist(), [1.92, 1.88])

    def test_a_byte_order_mark_is_ignored(self) -> None:
        frame = sl.parse_sprint("﻿" + SPRINT_CSV, 2019)
        self.assertEqual(len(frame), 2)


class TestFetchAndCache(unittest.TestCase):
    def test_an_empty_download_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            sl.fetch_text("http://x", lambda *a, **k: FakeResponse("header only\n"))

    def test_a_failed_request_is_retried(self) -> None:
        attempts: list[int] = []

        def get(url: str, timeout: int) -> FakeResponse:
            attempts.append(1)
            return FakeResponse(SPRINT_CSV, status=500 if len(attempts) < 2 else 200)

        with mock.patch("src.core.http_client.time.sleep"):
            text = sl.fetch_text("http://x", get)
        self.assertEqual(len(attempts), 2)
        self.assertIn("Locastro", text)

    def test_every_season_is_asked_for_once_and_2020_never(self) -> None:
        asked: list[str] = []

        def get(url: str, timeout: int) -> Any:
            asked.append(url)
            return FakeResponse(POP_CSV if "poptime" in url else SPRINT_CSV)

        with tempfile.TemporaryDirectory() as folder:
            sl.download(Path(folder), get)
            self.assertEqual(len(asked), 2 * len(sl.SEASONS))
            self.assertFalse(any("year=2020" in url for url in asked))
            sl.download(Path(folder), get)
            self.assertEqual(len(asked), 2 * len(sl.SEASONS))  # nothing asked twice
            sl.download(Path(folder), get, refresh=True)
            self.assertEqual(len(asked), 4 * len(sl.SEASONS))
            sprint, pop = sl.read_cache(Path(folder))
            self.assertEqual(len(sprint), 2 * len(sl.SEASONS))
            self.assertEqual(sorted(pop["season"].unique().tolist()), list(sl.SEASONS))

    def test_a_missing_file_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(FileNotFoundError):
            sl.read_cache(Path(folder))


class TestTypedTables(unittest.TestCase):
    def test_select_types_the_columns(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.register("frame", sl.parse_sprint(SPRINT_CSV, 2019))
        sql = sl.select_sql(
            "frame",
            sl.SPRINT_COLUMNS,
            ("season", "player_id", "team_id", "age", "competitive_runs", "bolts"),
        )
        described = connection.execute(f"DESCRIBE {sql}").fetchall()
        types = {str(row[0]): str(row[1]) for row in described}
        self.assertEqual(types["player_id"], "INTEGER")
        self.assertEqual(types["sprint_speed"], "DOUBLE")
        self.assertEqual(types["position"], "VARCHAR")
        rows = connection.execute(sql).fetchall()
        self.assertEqual([row[1] for row in rows], [607208, 641796])  # ordered by season, player


if __name__ == "__main__":
    unittest.main()
