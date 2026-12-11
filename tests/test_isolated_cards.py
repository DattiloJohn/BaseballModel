"""Tests for src/players/isolated_cards.py: the source views, the typed copy, the views, the gates.

A tiny warehouse file holds a 2019 gold card and 2020 isolated pitches; the frames written are
hand-made, since the card builders themselves are tested in their own files and the module only
wires them to other inputs.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

from dashboards import build_baseball_analysis_dashboard as analysis
from src.players import isolated_cards as ic
from src.warehouse.warehouse_meta import DataQualityError


def _card_frame(season: int, statistics: int, players: tuple[int, ...] = (1, 2)) -> pd.DataFrame:
    """A card of ``statistics`` rows per player, with an int64 season the copy must narrow."""
    return pd.DataFrame(
        [
            {
                "season": season,
                "player_id": player,
                "stat_order": order,
                "value": 0.5 * order,
                "percentile": 50,
                "pitcher_hand": "L",
                "batter_side": "R",
                "pitch_order": order,
            }
            for player in players
            for order in range(1, statistics + 1)
        ]
    )


def _gold_columns() -> dict[str, list[tuple[str, str]]]:
    """Every card table typed like the gold ones (narrow integers, one percentile)."""
    base = [("season", "INTEGER"), ("player_id", "BIGINT"), ("stat_order", "INTEGER")]
    extra = {
        "batter_card_splits": [("pitcher_hand", "VARCHAR")],
        "pitcher_card_splits": [("batter_side", "VARCHAR")],
        "pitcher_pitch_usage": [("pitch_order", "INTEGER"), ("batter_side", "VARCHAR")],
    }
    tail = [("value", "DOUBLE"), ("percentile", "INTEGER")]
    return {t.name: base + extra.get(t.name, []) + tail for t in ic.CARD_TABLES}


def _frames(season: int = 2020) -> dict[str, pd.DataFrame]:
    return {t.name: _card_frame(season, ic.CARD_SIZES.get(t.name, 3)) for t in ic.CARD_TABLES}


def _with_gold(connection: duckdb.DuckDBPyConnection) -> None:
    """Gold card tables holding one 2019 card each (the main side of the ``_all`` views)."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS gold")
    columns = _gold_columns()
    for table in ic.CARD_TABLES:
        connection.register("_gold", _card_frame(2019, ic.CARD_SIZES.get(table.name, 3), (9,)))
        connection.execute(
            f"CREATE TABLE {table.gold} AS "
            + ic.typed_select("_gold", columns[table.name], table.grain)
        )
        connection.unregister("_gold")


class TestTypedCopy(unittest.TestCase):
    def test_columns_take_the_gold_types_in_order(self) -> None:
        connection = duckdb.connect()
        _with_gold(connection)
        ic.write_tables(connection, _frames(), _gold_columns())
        for table in ic.CARD_TABLES:
            mine = connection.execute(f"DESCRIBE isolated.{table.name}").fetchall()
            gold = connection.execute(f"DESCRIBE {table.gold}").fetchall()
            self.assertEqual([r[:2] for r in mine], [r[:2] for r in gold], table.name)

    def test_the_all_views_add_the_isolated_rows_to_the_gold_ones(self) -> None:
        connection = duckdb.connect()
        _with_gold(connection)
        counts = ic.write_tables(connection, _frames(), _gold_columns())
        for table in ic.CARD_TABLES:
            seasons = connection.execute(
                f"SELECT season, count(*) FROM isolated.{table.name}_all GROUP BY 1 ORDER BY 1"
            ).fetchall()
            self.assertEqual(seasons[1], (2020, counts[table.name]))
            self.assertEqual(seasons[0][0], 2019)
            gold_2020 = connection.execute(
                f"SELECT count(*) FROM {table.gold} WHERE season = 2020"
            ).fetchone()
            self.assertEqual(gold_2020, (0,))

    def test_rows_are_written_in_grain_order(self) -> None:
        connection = duckdb.connect()
        frames = {name: frame.sample(frac=1, random_state=0) for name, frame in _frames().items()}
        ic.write_tables(connection, frames, _gold_columns(), with_views=False)
        first = connection.execute("SELECT player_id, stat_order FROM isolated.batter_card LIMIT 1")
        self.assertEqual(first.fetchone(), (1, 1))


class TestGates(unittest.TestCase):
    def _written(self, frames: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect()
        ic.write_tables(connection, frames, _gold_columns(), with_views=False)
        return connection

    def test_complete_isolated_cards_pass(self) -> None:
        ic.enforce(self._written(_frames()), persist=False)

    def test_a_modeled_season_fails(self) -> None:
        with self.assertRaises(DataQualityError):
            ic.enforce(self._written(_frames(season=2021)), persist=False)

    def test_a_repeated_row_fails(self) -> None:
        frames = _frames()
        frames["pitcher_card"] = pd.concat([frames["pitcher_card"]] * 2, ignore_index=True)
        with self.assertRaises(DataQualityError):
            ic.enforce(self._written(frames), persist=False)

    def test_a_card_missing_a_statistic_fails(self) -> None:
        frames = _frames()
        frames["batter_card"] = frames["batter_card"].iloc[1:]
        with self.assertRaises(DataQualityError):
            ic.enforce(self._written(frames), persist=False)

    def test_a_percentile_out_of_range_fails(self) -> None:
        frames = _frames()
        frames["batter_card_splits"].loc[0, "percentile"] = 0
        with self.assertRaises(DataQualityError):
            ic.enforce(self._written(frames), persist=False)


class TestSourceConnection(unittest.TestCase):
    def test_the_builders_read_the_isolated_season_as_silver(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "warehouse.duckdb"
            with duckdb.connect(str(path)) as warehouse:
                for schema in ("silver", "bronze", "isolated"):
                    warehouse.execute(f"CREATE SCHEMA {schema}")
                warehouse.execute("CREATE TABLE silver.pitches AS SELECT 2019 AS game_year")
                warehouse.execute(
                    "CREATE TABLE isolated.pitches AS SELECT 2020 AS game_year FROM range(3)"
                )
                warehouse.execute("CREATE TABLE isolated.team_game AS SELECT 2020 AS season")
                warehouse.execute("CREATE TABLE bronze.chadwick_register AS SELECT 1 AS key")
                warehouse.execute("CREATE TABLE bronze.savant_sprint_speed AS SELECT 2019 AS s")
                warehouse.execute("CREATE TABLE bronze.retro_games AS SELECT 1 AS key")
            with ic.source_connection(path) as source:
                self.assertEqual(
                    source.execute(
                        "SELECT game_year, count(*) FROM silver.pitches GROUP BY 1"
                    ).fetchall(),
                    [(2020, 3)],
                )
                self.assertEqual(source.execute("FROM silver.team_game").fetchall(), [(2020,)])
                self.assertEqual(
                    source.execute("FROM bronze.savant_sprint_speed").fetchall(), [(2019,)]
                )
                bronze = source.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_catalog = 'memory' AND table_schema = 'bronze' ORDER BY 1"
                ).fetchall()
                self.assertEqual(bronze, [("chadwick_register",), ("savant_sprint_speed",)])
            with duckdb.connect(str(path), read_only=True) as warehouse:
                tables = warehouse.execute(
                    "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'isolated'"
                ).fetchone()
                self.assertEqual(tables, (2,))  # the source connection wrote nothing


class TestDashboardMapping(unittest.TestCase):
    def test_the_page_exports_every_isolated_card_table_and_its_union(self) -> None:
        for table in ic.CARD_TABLES:
            self.assertEqual(analysis.ISOLATED_COUNTERPARTS[f"isolated.{table.name}"], table.gold)
            self.assertEqual(
                analysis.UNION_VIEWS[f"isolated.{table.name}_all"],
                (table.gold, f"isolated.{table.name}"),
            )


if __name__ == "__main__":
    unittest.main()
