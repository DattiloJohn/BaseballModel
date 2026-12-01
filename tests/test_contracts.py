"""Tests for src.warehouse.contracts: table contracts and the checks that run them."""

from __future__ import annotations

import contextlib
import io
import unittest
from collections import Counter
from unittest import mock

import duckdb
from pydantic import ValidationError

from src.warehouse import warehouse
from src.warehouse.contracts import (
    UNCONTRACTED_DETAIL,
    WAREHOUSE_CONTRACTS,
    TableContract,
    ValidationIssue,
    _contract,
    validate_warehouse,
)


class ContractListTests(unittest.TestCase):
    def test_grain_text_is_split_and_trimmed(self) -> None:
        contract = _contract("gold.t", " game_pk ,is_home,, ", game_key="game_pk")
        self.assertEqual(contract.grain, ("game_pk", "is_home"))
        self.assertEqual(contract.game_key, "game_pk")

    def test_no_grain_means_no_uniqueness_check(self) -> None:
        self.assertEqual(_contract("bronze.raw").grain, ())

    def test_every_table_has_one_contract_in_a_data_layer(self) -> None:
        names = [contract.table for contract in WAREHOUSE_CONTRACTS]
        self.assertEqual([name for name, n in Counter(names).items() if n > 1], [])
        layers = {name.split(".")[0] for name in names}
        self.assertLessEqual(layers, {"bronze", "silver", "gold", "platinum"})

    def test_no_grain_repeats_a_column(self) -> None:
        for contract in WAREHOUSE_CONTRACTS:
            self.assertEqual(len(set(contract.grain)), len(contract.grain), contract.table)

    def test_the_validate_command_reports_what_is_missing(self) -> None:
        connection = duckdb.connect()
        output = io.StringIO()
        with (
            mock.patch.object(warehouse, "connect", return_value=connection),
            contextlib.redirect_stdout(output),
        ):
            status = warehouse.run_validation()
        self.assertEqual(status, 1)
        self.assertIn("[exists] silver.games: missing", output.getvalue())

    def test_a_contract_is_immutable_and_strict(self) -> None:
        contract = TableContract(table="gold.t")
        with self.assertRaises(ValidationError):
            contract.table = "gold.u"  # type: ignore[misc]
        with self.assertRaises(ValidationError):
            TableContract(table="gold.t", extra="x")  # type: ignore[call-arg]


class ValidateWarehouseTests(unittest.TestCase):
    """A small in-memory warehouse with `silver.games` and tables that break one rule each."""

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        for schema in ("bronze", "silver", "gold", "platinum"):
            self.connection.execute(f"CREATE SCHEMA {schema}")
        self.connection.execute("CREATE TABLE silver.games AS SELECT * FROM range(1, 4) t(game_pk)")

    def tearDown(self) -> None:
        self.connection.close()

    def issues(self, *contracts_: TableContract) -> list[ValidationIssue]:
        everything = (TableContract(table="silver.games", grain=("game_pk",)), *contracts_)
        return validate_warehouse(self.connection, everything)

    def checks(self, *contracts_: TableContract) -> set[tuple[str, str]]:
        return {(issue.table, issue.check) for issue in self.issues(*contracts_)}

    def test_a_clean_warehouse_has_no_issues(self) -> None:
        self.connection.execute(
            "CREATE TABLE gold.ok AS SELECT game_pk, true AS is_home FROM silver.games"
        )
        contract = _contract("gold.ok", "game_pk, is_home", game_key="game_pk")
        self.assertEqual(self.issues(contract), [])

    def test_a_missing_table_is_reported(self) -> None:
        self.assertEqual(self.checks(_contract("gold.absent", "x")), {("gold.absent", "exists")})

    def test_a_view_that_no_longer_binds_is_reported(self) -> None:
        self.connection.execute("CREATE TABLE gold.base AS SELECT 1 AS a")
        self.connection.execute("CREATE VIEW gold.broken AS SELECT a FROM gold.base")
        self.connection.execute("ALTER TABLE gold.base RENAME COLUMN a TO b")
        found = self.checks(TableContract(table="gold.broken", kind="view"))
        self.assertIn(("gold.broken", "binds"), found)

    def test_a_repeated_grain_is_counted(self) -> None:
        self.connection.execute(
            "CREATE TABLE gold.dup AS SELECT * FROM (VALUES (1), (1), (1), (2), (2), (3)) t(k)"
        )
        issues = self.issues(_contract("gold.dup", "k"))
        self.assertEqual(
            [i for i in issues if i.table == "gold.dup"],
            [ValidationIssue(table="gold.dup", check="grain", detail="2 duplicate (k)")],
        )

    def test_empty_grain_columns_count_as_equal(self) -> None:
        self.connection.execute(
            "CREATE TABLE gold.nulls AS SELECT * FROM (VALUES (1, NULL), (2, NULL)) t(k, v)"
        )
        self.assertEqual(self.issues(_contract("gold.nulls", "k, v")), [])
        self.connection.execute("INSERT INTO gold.nulls VALUES (1, NULL)")
        self.assertEqual(self.checks(_contract("gold.nulls", "k, v")), {("gold.nulls", "grain")})

    def test_a_game_that_is_not_in_silver_games_is_reported(self) -> None:
        self.connection.execute("CREATE TABLE gold.orphan AS SELECT * FROM range(2, 6) t(game_pk)")
        issues = self.issues(_contract("gold.orphan", "game_pk", game_key="game_pk"))
        self.assertEqual(
            [i.detail for i in issues if i.table == "gold.orphan"], ["2 rows not in silver.games"]
        )

    def test_a_row_with_no_game_key_is_reported(self) -> None:
        self.connection.execute(
            "CREATE TABLE gold.blank AS SELECT * FROM (VALUES (1), (NULL), (NULL)) t(game_pk)"
        )
        issues = self.issues(_contract("gold.blank", game_key="game_pk"))
        self.assertEqual(
            [i.detail for i in issues if i.table == "gold.blank"], ["2 rows with no game key"]
        )

    def test_a_table_without_a_contract_is_reported(self) -> None:
        self.connection.execute("CREATE TABLE gold.undocumented AS SELECT 1 AS x")
        self.assertIn(
            ValidationIssue(
                table="gold.undocumented", check="documented", detail=UNCONTRACTED_DETAIL
            ),
            self.issues(),
        )

    def test_a_contract_without_game_key_ignores_games(self) -> None:
        self.connection.execute("CREATE TABLE gold.loose AS SELECT * FROM range(90, 93) t(game_pk)")
        self.assertEqual(self.issues(_contract("gold.loose", "game_pk")), [])


if __name__ == "__main__":
    unittest.main()
