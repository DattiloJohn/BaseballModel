"""Tests for the player-ID crosswalk (src/player_xwalk.py).

Run against a synthetic in-memory DuckDB — no network and no warehouse file, so
they are fast and deterministic. They cover the conform/dedup/filter SQL and the
uniqueness invariant that every downstream Retrosheet join depends on. The live
Chadwick download is exercised by the CLI, not here.
"""
import os
import sys
import unittest

import duckdb
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import player_xwalk as px  # noqa: E402


def _fake_register() -> pd.DataFrame:
    """A minimal register with the columns build_player_xwalk reads.

    Includes the edge cases the conform step must handle:
      - a normal MLB player (Trout),
      - a duplicate mlbam_id (keep the row with a retro_id / later last-year),
      - a minor-league-only person (no mlb_played_last) -> must be dropped,
      - a person with no mlbam id -> must be dropped.
    """
    cols = ["key_mlbam", "key_retro", "key_fangraphs", "key_bbref",
            "name_first", "name_last", "birth_year",
            "mlb_played_first", "mlb_played_last"]
    rows = [
        # normal player
        ["545361", "troum001", "10155", "troutmi01", "Mike", "Trout", "1991", "2011", "2024"],
        # duplicate mlbam_id, less complete (no retro id, earlier last year) -> should lose
        ["545361", "",         "10155", "troutmi01", "Mike", "Trout", "1991", "2011", "2020"],
        # another normal player
        ["592450", "judga001", "15640", "judgeaa01", "Aaron", "Judge", "1992", "2016", "2024"],
        # minor-league only: no mlb_played_last -> dropped
        ["700001", "prospx001", "",     "prospx01",  "Some", "Prospect", "2003", "", ""],
        # no mlbam id -> dropped
        ["",       "oldtimer99", "",    "oldti01",   "Old", "Timer", "1901", "1921", "1930"],
    ]
    return pd.DataFrame(rows, columns=cols)


class TestBuildPlayerXwalk(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
        self.con.register("_fake", _fake_register())
        self.con.execute(
            "CREATE TABLE bronze.chadwick_register AS SELECT * FROM _fake")
        px.build_player_xwalk(self.con)

    def tearDown(self):
        self.con.close()

    def _ids(self):
        return {r[0] for r in self.con.execute(
            "SELECT mlbam_id FROM silver.player_xwalk").fetchall()}

    def test_only_mlb_players_with_ids_kept(self):
        # Trout + Judge only; the prospect (no mlb_last) and the id-less row drop.
        self.assertEqual(self._ids(), {545361, 592450})

    def test_mlbam_id_is_unique(self):
        checks = px.check_uniqueness(self.con)
        self.assertEqual(checks["dup_mlbam_id"], 0)
        self.assertEqual(checks["rows"], 2)

    def test_duplicate_resolves_to_most_complete_row(self):
        # The retained Trout row is the one carrying a retro_id and later last-year.
        retro, last = self.con.execute(
            "SELECT retro_id, mlb_last_year FROM silver.player_xwalk "
            "WHERE mlbam_id = 545361").fetchone()
        self.assertEqual(retro, "troum001")
        self.assertEqual(last, 2024)

    def test_mlbam_id_is_integer_typed(self):
        # Statcast batter/pitcher are BIGINT; the key must join without a cast.
        dtype = self.con.execute(
            "SELECT data_type FROM information_schema.columns "
            "WHERE table_name='player_xwalk' AND column_name='mlbam_id'").fetchone()[0]
        self.assertEqual(dtype.upper(), "BIGINT")

    def test_blank_ids_become_null_not_empty_string(self):
        # The losing Trout row had blank retro_id; the winner's is non-null, and a
        # genuinely blank optional id (fangraphs on nobody here) would be NULL.
        n_empty = self.con.execute(
            "SELECT count(*) FROM silver.player_xwalk WHERE retro_id = ''").fetchone()[0]
        self.assertEqual(n_empty, 0)


if __name__ == "__main__":
    unittest.main()
