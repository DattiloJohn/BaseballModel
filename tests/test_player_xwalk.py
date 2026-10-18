"""Tests for the player-ID crosswalk (src/warehouse/player_xwalk.py).

Synthetic in-memory DuckDB — no network and no warehouse file. Covers the
conform/dedup/filter SQL, the uniqueness invariant every Retrosheet join depends on,
and the coverage report. The live Chadwick download is exercised by the CLI.
"""

from __future__ import annotations

import unittest
from unittest import mock

import duckdb
import pandas as pd

from src.warehouse import player_xwalk as px
from tests.support import create_table, query_int, query_value

REGISTER_COLUMNS = [
    "key_mlbam", "key_retro", "key_fangraphs", "key_bbref", "name_first",
    "name_last", "birth_year", "mlb_played_first", "mlb_played_last",
]  # fmt: skip


def _fake_register() -> pd.DataFrame:
    """A minimal register exercising every conform rule.

    A normal player (Trout); a less complete duplicate of his MLBAM id that must lose;
    a second player (Judge); a minor-league-only person (no ``mlb_played_last``) and a
    person without an MLBAM id, both of which must be dropped.
    """
    rows = [
        ["545361", "troum001", "10155", "troutmi01", "Mike", "Trout", "1991", "2011", "2024"],
        ["545361", "", "10155", "troutmi01", "Mike", "Trout", "1991", "2011", "2020"],
        ["592450", "judga001", "15640", "judgeaa01", "Aaron", "Judge", "1992", "2016", "2024"],
        ["700001", "prospx001", "", "prospx01", "Some", "Prospect", "2003", "", ""],
        ["", "oldtimer99", "", "oldti01", "Old", "Timer", "1901", "1921", "1930"],
    ]
    return pd.DataFrame(rows, columns=REGISTER_COLUMNS)


class TestBuildPlayerXwalk(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA bronze")
        create_table(self.connection, "bronze.chadwick_register", _fake_register())
        self.row_count = px.build_player_xwalk(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_only_mlb_players_with_ids_are_kept(self) -> None:
        ids = {
            row[0]
            for row in self.connection.execute(
                "SELECT mlbam_id FROM silver.player_xwalk"
            ).fetchall()
        }
        self.assertEqual(ids, {545361, 592450})
        self.assertEqual(self.row_count, 2)

    def test_mlbam_id_is_unique(self) -> None:
        report = px.uniqueness_report(self.connection)
        self.assertEqual(report.duplicate_mlbam_ids, 0)
        self.assertEqual(report.rows, 2)
        self.assertEqual(report.rows_with_retro_id, 2)

    def test_duplicate_resolves_to_the_most_complete_row(self) -> None:
        row = self.connection.execute(
            "SELECT retro_id, mlb_last_year FROM silver.player_xwalk WHERE mlbam_id = 545361"
        ).fetchone()
        self.assertEqual(row, ("troum001", 2024))

    def test_mlbam_id_is_integer_typed(self) -> None:
        # Statcast batter/pitcher are BIGINT; the key must join without a cast
        data_type = query_value(
            self.connection,
            "SELECT data_type FROM information_schema.columns "
            "WHERE table_name='player_xwalk' AND column_name='mlbam_id'",
        )
        self.assertEqual(str(data_type).upper(), "BIGINT")

    def test_blank_ids_become_null(self) -> None:
        blank_ids = query_int(
            self.connection, "SELECT count(*) FROM silver.player_xwalk WHERE retro_id = ''"
        )
        self.assertEqual(blank_ids, 0)

    def test_the_build_is_recorded(self) -> None:
        builder = query_value(
            self.connection,
            "SELECT builder FROM meta.build_state WHERE table_name = 'silver.player_xwalk'",
        )
        self.assertEqual(builder, "python -m src.warehouse.player_xwalk")


class TestCoverageReport(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver")
        create_table(self.connection, "bronze.chadwick_register", _fake_register())
        px.build_player_xwalk(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_sources_that_are_not_built_are_reported_as_none(self) -> None:
        report = px.coverage_report(self.connection)
        self.assertIsNone(report.statcast_batters_total)
        self.assertIsNone(report.retro_players_unmatched)

    def test_unresolved_ids_are_counted(self) -> None:
        create_table(self.connection, "silver.pitches", pd.DataFrame({"batter": [545361, 999999]}))
        create_table(
            self.connection,
            "bronze.retro_lineups",
            pd.DataFrame({"player_id": ["troum001", "judga001", "nobody01"]}),
        )
        report = px.coverage_report(self.connection)
        self.assertEqual((report.statcast_batters_total, report.statcast_batters_unmatched), (2, 1))
        self.assertEqual((report.retro_players_total, report.retro_players_unmatched), (3, 1))


class TestIngestChadwick(unittest.TestCase):
    def test_existing_register_is_not_downloaded_again(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA bronze")
        create_table(connection, "bronze.chadwick_register", _fake_register())
        with mock.patch.object(px, "download_register") as download:
            row_count = px.ingest_chadwick(connection)
        connection.close()
        download.assert_not_called()
        self.assertEqual(row_count, 5)

    def test_refresh_replaces_the_register_and_logs_the_ingest(self) -> None:
        connection = duckdb.connect(":memory:")
        with mock.patch.object(px, "download_register", return_value=_fake_register().head(2)):
            row_count = px.ingest_chadwick(connection, refresh=True)
        logged_rows = query_int(connection, "SELECT rows FROM meta.ingest_log")
        connection.close()
        self.assertEqual((row_count, logged_rows), (2, 2))

    def test_shard_urls_cover_every_hex_key(self) -> None:
        urls = px.CHADWICK_REGISTER.shard_urls()
        self.assertEqual(len(urls), 16)
        self.assertTrue(urls[-1].endswith("/people-f.csv"))


if __name__ == "__main__":
    unittest.main()
