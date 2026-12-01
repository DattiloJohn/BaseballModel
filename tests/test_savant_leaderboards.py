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
from src.warehouse.warehouse_meta import DataQualityError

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


def fake_file(url: str) -> str:
    """A two-player file of the board and season ``url`` asks for, with the file's own headers."""
    for board in sl.BOARDS:
        for season in board.seasons:
            if board.url(season) != url:
                continue
            if board.name == "sprint_speed":
                return SPRINT_CSV
            if board.name == "pop_time":
                return POP_CSV
            original = {new: old for old, new in board.renames.items()}
            names = [original.get(column, column) for column in board.columns]
            if board.name in ("fielding_run_value", "arm_strength", "pitch_arsenal_run_value"):
                names = names[1:]  # these files name no season
            lines = [",".join(names)]
            for player in (1, 2):
                values = {"season": season, board.id_column: player}
                columns = board.columns[len(board.columns) - len(names) :]
                lines.append(",".join(str(values.get(column, 50)) for column in columns))
            return "\n".join(lines) + "\n"
    raise AssertionError(f"unexpected address {url}")


class TestParse(unittest.TestCase):
    def test_sprint_rows_get_the_season_and_the_project_columns(self) -> None:
        frame = sl.parse(sl.SPRINT, SPRINT_CSV, 2019)
        self.assertEqual(list(frame.columns), list(sl.SPRINT.columns))
        self.assertEqual(frame["season"].tolist(), [2019, 2019])
        self.assertEqual(frame["player_id"].tolist(), [641796, 607208])
        self.assertEqual(frame["sprint_speed"].tolist(), [30.7, 30.3])
        self.assertEqual(frame["position"].tolist(), ["LF", "SS"])

    def test_pop_rows_rename_the_entity_id_and_keep_missing_times(self) -> None:
        frame = sl.parse(sl.POP, POP_CSV, 2019)
        self.assertEqual(list(frame.columns), list(sl.POP.columns))
        self.assertEqual(frame["catcher_id"].tolist(), [621512, 592663])
        self.assertTrue(pd.isna(frame.loc[0, "pop_3b_cs"]))
        self.assertEqual(frame["pop_2b_sba"].tolist(), [1.92, 1.88])

    def test_a_byte_order_mark_is_ignored(self) -> None:
        frame = sl.parse(sl.SPRINT, "\ufeff" + SPRINT_CSV, 2019)
        self.assertEqual(len(frame), 2)


class TestCardBoards(unittest.TestCase):
    def test_the_files_own_names_become_the_table_names(self) -> None:
        text = (
            '"name","id","total_runs","inf_of_runs","range_runs","arm_runs","dp_runs",'
            '"fielding_runs_prevented_on_rec1b","catching_runs","framing_runs","throwing_runs",'
            '"blocking_runs","abs_runs","outs_total","outs_2","outs_3","outs_4","outs_5","outs_6","outs_7","outs_8","outs_9"\n'
            '"Judge, Aaron",592450,-1.06,-1.06,-1.72,0.66,,,,,,,,1513,0,0,0,0,0,0,0,1513\n'
        )
        frame = sl.parse(sl.FIELDING_RUNS, text, 2026)
        self.assertEqual(list(frame.columns), list(sl.FIELDING_RUNS.columns))
        self.assertEqual(frame.loc[0, "season"], 2026)
        self.assertEqual(frame.loc[0, "player_id"], 592450)
        self.assertTrue(pd.isna(frame.loc[0, "framing_runs"]))

    def test_unranked_percentiles_stay_empty(self) -> None:
        header = ",".join(["player_name", "player_id", "year", *sl.PERCENTILE_RANKS])
        ranks = ["30" if name == "sprint_speed" else "" for name in sl.PERCENTILE_RANKS]
        text = header + "\n" + ",".join(['"Judge, Aaron"', "592450", "2026", *ranks]) + "\n"
        connection = duckdb.connect(":memory:")
        connection.register("frame", sl.parse(sl.PERCENTILES, text, 2026))
        sql = sl.select_sql("frame", sl.PERCENTILES.columns, sl.PERCENTILES.integers)
        row = connection.execute(f"SELECT player_name, xwoba, sprint_speed FROM ({sql})").fetchone()
        self.assertEqual(row, ("Judge, Aaron", None, 30))

    def test_an_empty_year_column_takes_the_season_asked_for(self) -> None:
        text = (
            '"player_id","year","primary_pos_formatted","fielding_runs_prevented",'
            '"outs_above_average"\n"592450","","RF","-2",-2\n'
        )
        frame = sl.parse(sl.OUTS_ABOVE_AVERAGE, text, 2026)
        self.assertEqual(frame["season"].tolist(), [2026])
        self.assertEqual(frame["position"].tolist(), ["RF"])

    def test_a_missing_column_is_an_error(self) -> None:
        with self.assertRaises(KeyError):
            sl.parse(sl.ARM_STRENGTH, "player_id,total_throws\n1,60\n", 2026)

    def test_the_gates_pass_on_a_sound_table_and_fail_on_a_duplicate(self) -> None:
        board = sl.ARM_STRENGTH.model_copy(update={"min_rows": 2, "max_rows": 10})
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA bronze")
        connection.execute(
            f"CREATE TABLE {board.table} AS SELECT 2026 AS season, range AS player_id, "
            "85.0 AS arm_overall FROM range(3)"
        )
        sl.enforce(connection, board, sl.quality_report(connection, board), persist=False)
        connection.execute(f"INSERT INTO {board.table} VALUES (2026, 0, 85.0)")
        with self.assertRaises(DataQualityError):
            sl.enforce(connection, board, sl.quality_report(connection, board), persist=False)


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

    def test_every_board_and_season_is_asked_for_once_and_2020_never(self) -> None:
        asked: list[str] = []

        def get(url: str, timeout: int) -> Any:
            asked.append(url)
            return FakeResponse(fake_file(url))

        files = sum(len(board.seasons) for board in sl.BOARDS)
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch("src.statcast.savant_leaderboards.time.sleep") as sleep,
        ):
            sl.download(Path(folder), get)
            self.assertEqual(len(asked), files)
            self.assertEqual(sleep.call_count, files - 1)  # a pause between two requests
            self.assertEqual(len(set(asked)), files)
            self.assertFalse(any("2020" in url for url in asked))
            sl.download(Path(folder), get)
            self.assertEqual(len(asked), files)  # nothing asked twice
            sl.download(Path(folder), get, refresh=True)
            self.assertEqual(len(asked), 2 * files)
            frames = sl.read_cache(Path(folder))
        self.assertEqual(sorted(frames), sorted(board.name for board in sl.BOARDS))
        for board in sl.BOARDS:
            frame = frames[board.name]
            self.assertEqual(list(frame.columns), list(board.columns), board.name)
            self.assertEqual(sorted(frame["season"].unique().tolist()), list(board.seasons))
            self.assertEqual(len(frame), 2 * len(board.seasons), board.name)

    def test_a_file_of_another_season_is_not_cached(self) -> None:
        def get(url: str, timeout: int) -> Any:
            return FakeResponse(fake_file(url).replace("2026", "2025"))

        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch("src.statcast.savant_leaderboards.time.sleep"),
        ):
            directory = Path(folder)
            for board in (sl.SPRINT, sl.POP):
                for season in board.seasons:
                    (directory / f"{board.name}_{season}.csv").write_text(
                        fake_file(board.url(season))
                    )
            with self.assertRaisesRegex(ValueError, "holds season"):
                sl.download(directory, get)
            self.assertEqual(list(directory.glob("batter_percentiles_*")), [])

    def test_a_missing_file_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(FileNotFoundError):
            sl.read_cache(Path(folder))


class TestTypedTables(unittest.TestCase):
    def test_select_types_the_columns(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.register("frame", sl.parse(sl.SPRINT, SPRINT_CSV, 2019))
        sql = sl.select_sql("frame", sl.SPRINT.columns, sl.SPRINT.integers)
        described = connection.execute(f"DESCRIBE {sql}").fetchall()
        types = {str(row[0]): str(row[1]) for row in described}
        self.assertEqual(types["player_id"], "INTEGER")
        self.assertEqual(types["sprint_speed"], "DOUBLE")
        self.assertEqual(types["position"], "VARCHAR")
        rows = connection.execute(sql).fetchall()
        self.assertEqual([row[1] for row in rows], [607208, 641796])  # ordered by season, player


if __name__ == "__main__":
    unittest.main()
