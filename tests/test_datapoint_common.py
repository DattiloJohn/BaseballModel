"""Tests for src/features/datapoint_common.py and datapoint_registry.py on hand-made frames."""

from __future__ import annotations

import math
import unittest
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from unittest import mock

import duckdb
import pandas as pd
from pydantic import BaseModel, ValidationError

from src.features import datapoint_common as dc
from src.features import datapoint_registry as reg
from src.warehouse.warehouse_meta import DataQualityError
from tests.support import cell

STRIKEOUT_BATCH = {45, 47, 57, 64, 92, 93}
"""Built for the strikeout model only on 2026-10-30; the families make them game-level."""


def spec() -> dc.FamilySpec:
    return dc.FamilySpec(
        name="demo",
        table="gold.demo",
        builder_command="python -m demo",
        items={1: ("rest",), 2: ("night", "rest")},
        side_columns=("rest",),
        game_columns=("night",),
    )


class TestOrdered(unittest.TestCase):
    def test_first_pitch_decides_the_order_and_game_pk_only_breaks_ties(self) -> None:
        rows = pd.DataFrame(
            [
                (1, 2021, "2021-05-03 19:05", 5),  # a low game_pk played last
                (1, 2021, "2021-05-01 19:05", 9),
                (1, 2021, "2021-05-01 19:05", 8),
                (1, 2019, "2019-05-01 19:05", 7),
                (0, 2021, "2021-06-01 19:05", 6),
            ],
            columns=["team_id", "season", "game_start", "game_pk"],
        )
        self.assertEqual(list(dc.ordered(rows)["game_pk"]), [6, 7, 8, 9, 5])


class Gates(BaseModel):
    """A family's report, for the command-line tests."""

    bad_rows: int = 0


class TestRunFamily(unittest.TestCase):
    def run_family(self, *arguments: str, fail: bool = False) -> list[str]:
        """The steps taken, in order, by one run of a family's command line."""
        steps: list[str] = []

        @contextmanager
        def connect(read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
            steps.append("read-only" if read_only else "read-write")
            with duckdb.connect() as connection:
                yield connection

        def enforce(_: duckdb.DuckDBPyConnection, report: Gates, persist: bool) -> None:
            steps.append(f"enforce persist={persist}")
            if fail:
                raise DataQualityError(str(report))

        def quality_report(_: duckdb.DuckDBPyConnection) -> Gates:
            steps.append("report")
            return Gates()

        with mock.patch.object(dc, "connect", connect), redirect_stdout(StringIO()):
            dc.run_family(
                "demo", list(arguments), lambda _: steps.append("build"), quality_report, enforce
            )
        return steps

    def test_a_build_enforces_and_records_its_gates(self) -> None:
        self.assertEqual(
            self.run_family(), ["read-write", "build", "report", "enforce persist=True"]
        )

    def test_a_report_reads_only_and_builds_nothing(self) -> None:
        self.assertEqual(
            self.run_family("--report"), ["read-only", "report", "enforce persist=False"]
        )

    def test_a_failed_gate_stops_the_command(self) -> None:
        with self.assertRaises(DataQualityError):
            self.run_family(fail=True)


class TestRegistry(unittest.TestCase):
    def test_every_item_is_accounted_for_exactly_once(self) -> None:
        built = {item for items in reg.FAMILY_ITEMS.values() for item in items}
        done = set(reg.DONE_BEFORE)
        skipped = set(reg.NOT_BUILT)
        self.assertFalse(built & skipped, "an item cannot be both built and skipped")
        self.assertFalse(done & skipped)
        self.assertFalse((done & built) - STRIKEOUT_BATCH)
        covered = built | done | skipped
        self.assertEqual(sorted(set(range(1, 101)) - covered), [])
        self.assertEqual(sorted(i for i in covered if not 1 <= i <= 100), [])

    def test_no_item_sits_in_two_families(self) -> None:
        seen: dict[int, str] = {}
        for family, items in reg.FAMILY_ITEMS.items():
            for item in items:
                self.assertNotIn(item, seen, f"{item} is in {seen.get(item)} and {family}")
                seen[item] = family

    def test_market_items_are_all_skipped(self) -> None:
        for item in range(79, 89):
            self.assertIn(item, reg.NOT_BUILT)
            self.assertIn("market", reg.NOT_BUILT[item])

    def test_every_skip_has_a_reason(self) -> None:
        self.assertTrue(all(len(reason) > 10 for reason in reg.NOT_BUILT.values()))

    def test_the_test_matrix_is_fixed(self) -> None:
        self.assertEqual(reg.PREREGISTERED.tests, 5 * 8)
        self.assertEqual(reg.PREREGISTERED.protocol.choose_seasons, (2017, 2021))
        self.assertEqual(reg.PREREGISTERED.protocol.confirm_seasons, (2022, 2026))
        with self.assertRaises(ValidationError):
            reg.PREREGISTERED.registered_on = "2027-01-01"  # type: ignore[misc]

    def test_unbuilt_items_are_registered_but_no_built_family_has_them(self) -> None:
        registered = {item for items in reg.FAMILY_ITEMS.values() for item in items}
        self.assertTrue(set(reg.UNBUILT) <= registered)
        for spec in reg.load_specs().values():
            self.assertFalse(set(spec.items) & set(reg.UNBUILT), spec.name)
        self.assertTrue(all(len(reason) > 20 for reason in reg.UNBUILT.values()))

    def test_every_registered_item_is_built_or_explained(self) -> None:
        built = {item for spec in reg.load_specs().values() for item in spec.items}
        registered = {item for items in reg.FAMILY_ITEMS.values() for item in items}
        self.assertEqual(sorted(registered - built - set(reg.UNBUILT)), [])

    def test_loaded_specs_are_registered_families(self) -> None:
        for name, family in reg.load_specs().items():
            self.assertEqual(family.name, name)
            self.assertTrue(set(family.items) <= set(reg.FAMILY_ITEMS[name]))


class TestSpec(unittest.TestCase):
    def test_item_columns_expand_sides_and_keep_game_columns(self) -> None:
        s = spec()
        self.assertEqual(s.item_columns(1), ("home_rest", "away_rest", "rest_diff"))
        self.assertEqual(s.item_columns(2), ("night", "home_rest", "away_rest", "rest_diff"))

    def test_model_columns_are_levels_differences_and_game_columns(self) -> None:
        self.assertEqual(spec().model_columns, ("home_rest", "away_rest", "rest_diff", "night"))

    def test_an_item_naming_an_unknown_column_is_refused(self) -> None:
        bad = dc.FamilySpec(
            name="bad", table="gold.bad", builder_command="x", items={1: ("nope",)},
            side_columns=("rest",),
        )  # fmt: skip
        with self.assertRaises(KeyError):
            bad.item_columns(1)


class TestPivot(unittest.TestCase):
    def rows(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "game_pk": [1, 1, 2, 3],
                "is_home": [True, False, True, False],
                "rest": [2.0, 5.0, 3.0, 4.0],
                "trip": [1.0, 4.0, 2.0, 7.0],
            }
        )

    def test_sides_and_home_minus_away(self) -> None:
        out = dc.pivot_sides(self.rows(), ["rest", "trip"]).set_index("game_pk")
        self.assertEqual(out.loc[1, "home_rest"], 2.0)
        self.assertEqual(out.loc[1, "away_rest"], 5.0)
        self.assertEqual(out.loc[1, "rest_diff"], -3.0)
        self.assertEqual(out.loc[1, "trip_diff"], -3.0)

    def test_a_game_with_one_side_has_nan_for_the_other_and_the_difference(self) -> None:
        out = dc.pivot_sides(self.rows(), ["rest"]).set_index("game_pk")
        self.assertTrue(math.isnan(cell(out, 2, "away_rest")))
        self.assertTrue(math.isnan(cell(out, 2, "rest_diff")))
        self.assertTrue(math.isnan(cell(out, 3, "home_rest")))
        self.assertEqual(len(out), 3)

    def test_two_home_rows_for_a_game_are_refused(self) -> None:
        rows = pd.concat([self.rows(), self.rows().iloc[[0]]])
        with self.assertRaises(ValueError):
            dc.pivot_sides(rows, ["rest"])

    def test_column_order_is_home_away_diff_per_column(self) -> None:
        out = dc.pivot_sides(self.rows(), ["rest", "trip"])
        self.assertEqual(
            list(out.columns),
            [
                "game_pk",
                "home_rest",
                "away_rest",
                "rest_diff",
                "home_trip",
                "away_trip",
                "trip_diff",
            ],
        )


class TestOrient(unittest.TestCase):
    def test_own_and_opponent_follow_the_starters_team(self) -> None:
        frame = pd.DataFrame(
            {"home_rest": [2.0, 2.0], "away_rest": [5.0, 5.0], "night": [1.0, 1.0]}
        )
        out = dc.orient_for_start(frame, pd.Series([True, False]), spec())
        self.assertEqual(out["own_rest"].tolist(), [2.0, 5.0])
        self.assertEqual(out["opp_rest"].tolist(), [5.0, 2.0])
        self.assertEqual(out["own_rest_diff"].tolist(), [-3.0, 3.0])
        self.assertEqual(out["night"].tolist(), [1.0, 1.0])


class TestCaps(unittest.TestCase):
    def capped_spec(self) -> dc.FamilySpec:
        return dc.FamilySpec(
            name="demo", table="gold.demo", builder_command="x", items={1: ("pa", "night")},
            side_columns=("pa",), game_columns=("night",), caps={"pa": 100.0, "night": 0.5},
        )  # fmt: skip

    def connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA gold")
        connection.execute(
            """CREATE TABLE gold.demo AS SELECT * FROM (VALUES
               (1, 300.0, 40.0, 260.0, 1.0), (2, 20.0, 30.0, -10.0, 0.0))
               AS t(game_pk, home_pa, away_pa, pa_diff, night)"""
        )
        return connection

    def test_caps_limit_both_sides_and_recompute_the_difference(self) -> None:
        frame = dc.load_family_columns(self.connection(), self.capped_spec())
        assert frame is not None
        first = frame.set_index("game_pk").loc[1]
        self.assertEqual(
            (first["home_pa"], first["away_pa"], first["pa_diff"]), (100.0, 40.0, 60.0)
        )
        second = frame.set_index("game_pk").loc[2]
        self.assertEqual(
            (second["home_pa"], second["away_pa"], second["pa_diff"]), (20.0, 30.0, -10.0)
        )
        self.assertEqual(frame["night"].tolist(), [0.5, 0.0])  # a game column is capped too

    def test_no_caps_reads_the_table_as_it_is(self) -> None:
        plain = dc.FamilySpec(
            name="demo", table="gold.demo", builder_command="x", items={1: ("pa",)},
            side_columns=("pa",),
        )  # fmt: skip
        frame = dc.load_family_columns(self.connection(), plain)
        assert frame is not None
        self.assertEqual(frame["home_pa"].tolist(), [300.0, 20.0])


class TestLoader(unittest.TestCase):
    def connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA gold")
        return connection

    def test_a_table_that_is_not_built_gives_none(self) -> None:
        self.assertIsNone(dc.load_family_columns(self.connection(), spec()))

    def test_only_model_columns_can_be_read(self) -> None:
        connection = self.connection()
        connection.execute(
            """CREATE TABLE gold.demo AS SELECT * FROM (VALUES
               (1, 2.0, 5.0, -3.0, 1.0, 99.0)) AS t(game_pk, home_rest, away_rest, rest_diff,
               night, secret_outcome)"""
        )
        frame = dc.load_family_columns(connection, spec())
        assert frame is not None
        self.assertEqual(
            list(frame.columns), ["game_pk", "home_rest", "away_rest", "rest_diff", "night"]
        )


if __name__ == "__main__":
    unittest.main()
