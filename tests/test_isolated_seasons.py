"""Tests for src/warehouse/isolated_seasons.py on in-memory DuckDB: the copy, the views and the checks.

A tiny "main" warehouse holds 2019 and 2021; an attached in-memory "scratch" holds 2020 with
slightly different column types, one missing column and one extra column.
"""

from __future__ import annotations

import unittest

import duckdb

from src.warehouse import isolated_seasons as iso

SEASONS = (2020,)


def _main_warehouse() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    for schema in ("bronze", "silver"):
        connection.execute(f"CREATE SCHEMA {schema}")
    connection.execute(
        "CREATE TABLE silver.games AS SELECT * FROM (VALUES "
        "(1, TIMESTAMP '2019-06-01 19:00', DATE '2019-06-01', 2019::SMALLINT), "
        "(2, TIMESTAMP '2021-06-01 19:00', DATE '2021-06-01', 2021::SMALLINT)"
        ") t(game_pk, game_date, local_date, season)"
    )
    connection.execute(
        "CREATE TABLE silver.team_game AS "
        "SELECT game_pk, local_date, season, 10 AS team_id FROM silver.games"
    )
    connection.execute(
        "CREATE TABLE silver.game_boxscore AS SELECT game_pk, 5.0 AS homeSP_ip FROM silver.games"
    )
    connection.execute(
        "CREATE TABLE bronze.statcast_pitches AS SELECT game_pk, year(game_date) AS game_year, "
        "local_date AS _game_date, 1 AS at_bat_number, 1 AS pitch_number, 93.5 AS release_speed, "
        "70.1 AS bat_speed FROM silver.games"
    )
    connection.execute("CREATE TABLE silver.pitches AS SELECT * FROM bronze.statcast_pitches")
    connection.execute(
        "CREATE TABLE bronze.mlb_boxscore AS "
        "SELECT game_pk, game_date, 5.0 AS homeSP_ip FROM silver.games"
    )
    connection.execute(
        "CREATE TABLE bronze.mlb_lineups AS "
        "SELECT game_pk, 'home' AS team_side, 1 AS batting_order, 99 AS mlbam_id FROM silver.games"
    )
    return connection


def _attach_scratch(connection: duckdb.DuckDBPyConnection, season: int = 2020) -> None:
    connection.execute(f"ATTACH ':memory:' AS {iso.SCRATCH_ALIAS}")
    scratch = iso.SCRATCH_ALIAS
    for schema in ("bronze", "silver"):
        connection.execute(f"CREATE SCHEMA {scratch}.{schema}")
    connection.execute(
        f"CREATE TABLE {scratch}.silver.games AS SELECT * FROM (VALUES "
        f"(7, TIMESTAMP '{season}-08-01 19:00', DATE '{season}-08-01', {season}::SMALLINT)"
        ") t(game_pk, game_date, local_date, season)"
    )
    connection.execute(
        f"CREATE TABLE {scratch}.silver.team_game AS "
        f"SELECT game_pk, local_date, season, 10 AS team_id FROM {scratch}.silver.games"
    )
    connection.execute(
        f"CREATE TABLE {scratch}.silver.game_boxscore AS "
        f"SELECT game_pk, 6 AS homeSP_ip FROM {scratch}.silver.games"
    )
    # release_speed arrives as text, bat_speed is absent, and one column is new
    connection.execute(
        f"CREATE TABLE {scratch}.bronze.statcast_pitches AS "
        f"SELECT game_pk, {season} AS game_year, local_date AS _game_date, 1 AS at_bat_number, "
        f"1 AS pitch_number, '91.0' AS release_speed, 'x' AS only_in_scratch "
        f"FROM {scratch}.silver.games "
        f"UNION ALL SELECT 8, {season}, DATE '{season}-10-05', 1, 1, '95.0', 'x'"
    )
    connection.execute(
        f"CREATE TABLE {scratch}.silver.pitches AS "
        f"SELECT * FROM {scratch}.bronze.statcast_pitches WHERE game_pk = 7"
    )
    connection.execute(
        f"CREATE TABLE {scratch}.bronze.mlb_boxscore AS "
        f"SELECT game_pk, game_date, 6 AS homeSP_ip FROM {scratch}.silver.games"
    )
    connection.execute(
        f"CREATE TABLE {scratch}.bronze.mlb_lineups AS SELECT game_pk, 'home' AS team_side, "
        f"1 AS batting_order, 99 AS mlbam_id FROM {scratch}.silver.games"
    )


class TestCopy(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = _main_warehouse()
        _attach_scratch(self.connection)
        self.counts = iso.copy_from_scratch(self.connection, SEASONS)
        iso.create_all_season_views(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def _columns(self, table: str) -> list[tuple[str, str]]:
        return [(r[0], r[1]) for r in self.connection.execute(f"DESCRIBE {table}").fetchall()]

    def test_every_isolated_table_takes_the_main_tables_columns_and_types(self) -> None:
        for table in iso.COPIED_TABLES:
            self.assertEqual(
                self._columns(f"{iso.SCHEMA}.{table.name}"), self._columns(table.reference)
            )

    def test_a_missing_column_is_null_and_text_is_cast(self) -> None:
        self.assertEqual(
            self.connection.execute(
                f"SELECT release_speed, bat_speed FROM {iso.SCHEMA}.pitches"
            ).fetchall(),
            [(91.0, None)],
        )

    def test_raw_pitches_keep_the_postseason_and_modeled_pitches_do_not(self) -> None:
        self.assertEqual(self.counts["statcast_pitches"], 2)
        self.assertEqual(self.counts["pitches"], 1)

    def test_the_modeled_tables_are_untouched(self) -> None:
        self.assertEqual(
            self.connection.execute("SELECT season FROM silver.games ORDER BY 1").fetchall(),
            [(2019,), (2021,)],
        )
        self.assertEqual(
            self.connection.execute("SELECT count(*) FROM silver.pitches").fetchone(), (2,)
        )

    def test_the_all_season_views_hold_every_season(self) -> None:
        self.assertEqual(
            self.connection.execute(
                f"SELECT season FROM {iso.SCHEMA}.games_all ORDER BY 1"
            ).fetchall(),
            [(2019,), (2020,), (2021,)],
        )
        self.assertEqual(
            self.connection.execute(f"SELECT count(*) FROM {iso.SCHEMA}.pitches_all").fetchone(),
            (3,),
        )

    def test_a_clean_warehouse_passes_the_check(self) -> None:
        iso.check_isolation(self.connection, SEASONS)

    def test_an_isolated_season_in_a_modeled_table_is_refused(self) -> None:
        self.connection.execute(
            "INSERT INTO silver.games VALUES "
            "(9, TIMESTAMP '2020-08-02 19:00', DATE '2020-08-02', 2020)"
        )
        with self.assertRaises(iso.IsolationError):
            iso.check_isolation(self.connection, SEASONS)

    def test_a_game_in_both_spines_is_refused(self) -> None:
        self.connection.execute(f"UPDATE {iso.SCHEMA}.games SET game_pk = 1")
        with self.assertRaises(iso.IsolationError):
            iso.check_isolation(self.connection, SEASONS)


class TestSeasonFilter(unittest.TestCase):
    def test_another_seasons_rows_in_the_scratch_warehouse_are_not_copied(self) -> None:
        connection = _main_warehouse()
        try:
            _attach_scratch(connection, season=2018)
            counts = iso.copy_from_scratch(connection, SEASONS)
            self.assertEqual(set(counts.values()), {0})
        finally:
            connection.close()

    def test_season_list_is_a_sql_list_body(self) -> None:
        self.assertEqual(iso.season_list((2020, 1994)), "2020, 1994")


if __name__ == "__main__":
    unittest.main()
