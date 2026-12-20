"""Tests for dashboards/data_health.py: the facts on the Data health tab."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import duckdb

from dashboards import data_health
from src.odds.odds_join import BUILDER_COMMAND as SBR_ODDS_BUILDER
from src.warehouse.warehouse import WarehouseNotBuiltError
from src.warehouse.warehouse_meta import TableFreshness


def entry(table: str, **columns: str) -> dict[str, Any]:
    """A manifest entry with ``columns`` as name=role."""
    return {"table": table, "columns": [{"name": n, "role": r} for n, r in columns.items()]}


class TestDateColumns(unittest.TestCase):
    def test_game_date_comes_first_and_load_times_are_ignored(self) -> None:
        columns = entry("gold.t", _built_at="date", close_ts="date", game_date="date")
        self.assertEqual(data_health.date_columns(columns), ["game_date", "close_ts"])
        self.assertEqual(data_health.date_columns(entry("gold.t", created_at="date")), [])
        columns = entry("gold.t", first_date="date", birth_date="date", last_date="date")
        self.assertEqual(data_health.date_columns(columns), ["last_date", "first_date"])

    def test_the_games_a_key_points_to_come_before_a_scheduled_time(self) -> None:
        odds = entry("isolated.odds", gamePk="numeric", commence_ts="date")
        tiers = data_health.latest_queries(odds)
        labels = [[label for label, _ in tier] for tier in tiers]
        self.assertEqual(labels, [[], ["game_date of gamePk"], ["commence_ts"], []])
        self.assertIn("JOIN isolated.games AS", tiers[1][0][1])
        union = {**odds, "union_of": ["silver.odds", "isolated.odds"]}
        self.assertIn("JOIN isolated.games_all", data_health.latest_queries(union)[1][0][1])


class TestWarehouseHealth(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.addCleanup(self.connection.close)
        self.connection.execute(
            """
            CREATE SCHEMA meta; CREATE SCHEMA silver; CREATE SCHEMA gold;
            CREATE TABLE silver.games (game_pk BIGINT, game_date DATE, season BIGINT);
            INSERT INTO silver.games VALUES (1, '2026-09-27', 2026), (2, '2025-04-01', 2025);
            CREATE TABLE gold.by_game (game_pk BIGINT);
            INSERT INTO gold.by_game VALUES (2);
            CREATE TABLE gold.by_season (season BIGINT);
            INSERT INTO gold.by_season VALUES (2024);
            CREATE TABLE meta.dq_results (run_id BIGINT, table_name VARCHAR, check_name VARCHAR,
                passed BOOLEAN, detail VARCHAR, checked_at TIMESTAMP);
            INSERT INTO meta.dq_results VALUES
                (1, 'silver.games', 'keys', false, 'old failure', '2026-01-01'),
                (2, 'silver.games', 'keys', true, '', '2026-02-01'),
                (2, 'gold.by_game', 'rows', false, 'rows = 0', '2026-02-01');
            """
        )

    def test_latest_values_row_counts_and_only_current_failures(self) -> None:
        health = data_health.warehouse_health(
            self.connection,
            [
                entry("silver.games", game_pk="numeric", game_date="date", season="numeric"),
                entry("gold.by_game", game_pk="numeric"),
                entry("gold.by_season", season="numeric"),
                entry("gold.gone", season="numeric"),
            ],
        )
        games, by_game, by_season, gone = health.tables
        self.assertEqual((games.latest, games.latest_from), ("2026-09-27", "game_date"))
        self.assertEqual(
            (by_game.latest, by_game.latest_from), ("2025-04-01", "game_date of game_pk")
        )
        self.assertEqual((by_season.latest, by_season.latest_from), ("2024", "season"))
        self.assertEqual((gone.status, gone.warehouse_rows), ("missing", None))
        self.assertEqual(games.warehouse_rows, 2)
        self.assertEqual(health.checks_run, 2)
        self.assertEqual([c.table for c in health.failed_checks], ["gold.by_game"])

    def test_a_dropped_check_is_retired_but_another_recorders_check_is_not(self) -> None:
        self.connection.execute(
            """
            INSERT INTO meta.dq_results VALUES
                (3, 'silver.games', 'nulls', true, '', '2026-03-01'),
                (3, 'silver.games', 'renamed', false, 'renamed = 2', '2026-03-01'),
                (4, 'silver.games', 'nulls', true, '', '2026-04-01'),
                (5, 'gold.by_game', 'other', true, '', '2026-05-01')
            """
        )
        checks_run, failed = data_health.failed_checks(self.connection)
        self.assertEqual((checks_run, [c.check for c in failed]), (4, ["rows"]))

    def test_a_postseason_time_beats_the_regular_season_game_dates(self) -> None:
        self.connection.execute(
            "CREATE TABLE silver.odds AS SELECT 1 AS game_pk, TIMESTAMP '2026-10-03' AS close_ts"
        )
        odds = entry("silver.odds", game_pk="numeric", close_ts="date")
        latest = data_health.latest_value(self.connection, odds)
        self.assertEqual(latest, ("2026-10-03", "close_ts"))

    def test_postseason_keys_and_retrosheet_ids_are_dated(self) -> None:
        self.connection.execute(
            """
            CREATE SCHEMA bronze;
            CREATE TABLE bronze.mlb_first_pitch AS SELECT 9 AS game_pk, DATE '2026-10-28' AS local_date;
            CREATE TABLE silver.props AS SELECT * FROM (VALUES (1), (9)) AS t(game_pk);
            CREATE TABLE bronze.retro_weather AS
                SELECT * FROM (VALUES ('ANA201604040'), ('CHN201504050')) AS t(retrosheet_game_id);
            CREATE TABLE silver.shares AS SELECT 1.0 AS share;
            """
        )
        health = data_health.warehouse_health(
            self.connection,
            [
                entry("silver.props", game_pk="numeric"),
                entry("bronze.retro_weather", retrosheet_game_id="category"),
                entry("silver.shares", share="numeric"),
            ],
        )
        props, weather, shares = health.tables
        self.assertEqual(
            (props.latest, props.latest_from), ("2026-10-28", "postseason date of game_pk")
        )
        self.assertEqual(weather.latest, "2016-04-04")
        self.assertEqual((shares.latest, shares.reason), (None, "no build record; no date column"))

    def test_a_table_with_no_feed_left_is_frozen_only_while_it_matches_the_archive(self) -> None:
        self.connection.execute(
            """
            CREATE SCHEMA archive;
            CREATE TABLE archive.silver_games AS FROM silver.games;
            CREATE TABLE archive.gold_by_season AS SELECT 1999 AS season;
            """
        )
        verdicts = [
            TableFreshness(
                table=table,
                layer=table.split(".")[0],
                status="stale",
                reason="source code changed since it was built",
                built_at=None,
                builder=SBR_ODDS_BUILDER,
            )
            for table in ("silver.games", "gold.by_season")
        ]
        entries = [entry("silver.games", season="numeric"), entry("gold.by_season")]
        gone, here = (Path("no-such-feed.json"),) * 2, (Path(__file__),) * 2
        with patch.object(data_health, "freshness_report", return_value=verdicts):
            with patch.object(data_health, "sbr_odds_feeds", return_value=gone):
                matching, drifted = data_health.warehouse_health(self.connection, entries).tables
            with patch.object(data_health, "sbr_odds_feeds", return_value=here):
                rebuildable = data_health.warehouse_health(self.connection, entries).tables[0]
        self.assertEqual((matching.status, matching.rebuild), ("frozen", None))
        self.assertEqual((drifted.status, drifted.rebuild), ("stale", SBR_ODDS_BUILDER))
        self.assertEqual(rebuildable.status, "stale")

    def test_a_date_column_the_warehouse_lost_is_a_note_on_its_row(self) -> None:
        stale = entry("silver.games", game_date="date", gone_date="date", season="numeric")
        stale["columns"][0]["name"] = "official_date"
        (games,) = data_health.warehouse_health(self.connection, [stale]).tables
        self.assertIn("latest date unreadable", games.reason)
        self.assertEqual(games.warehouse_rows, 2)


class TestUnreadableWarehouse(unittest.TestCase):
    def test_a_missing_warehouse_is_reported_not_raised(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            health = data_health.read_health([], Path(folder) / "absent.duckdb")
        self.assertIsNotNone(health.error)
        self.assertEqual(health.tables, ())

    def test_the_default_warehouse_being_absent_is_reported_too(self) -> None:
        absent = WarehouseNotBuiltError("no warehouse")
        with patch.object(data_health, "connect", side_effect=absent):
            self.assertEqual(data_health.read_health([]).error, "no warehouse")


if __name__ == "__main__":
    unittest.main()
