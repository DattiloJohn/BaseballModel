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
    EMPTY_KEY_VALUES,
    META_CONTRACTS,
    PLAYER,
    TEAM,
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

    def test_meta_contracts_are_optional_and_named_once(self) -> None:
        names = [contract.table for contract in META_CONTRACTS]
        self.assertEqual(len(set(names)), len(names))
        self.assertTrue(all(c.optional and c.table.startswith("meta.") for c in META_CONTRACTS))

    def test_only_parents_that_are_never_replaced_have_enforced_references(self) -> None:
        enforced = {
            key.parent.table
            for contract in (*WAREHOUSE_CONTRACTS, *META_CONTRACTS)
            for key in contract.foreign_keys
            if key.parent.enforced
        }
        self.assertTrue(enforced)
        self.assertTrue(all(t.startswith("meta.") and t.endswith("_runs") for t in enforced))

    def test_every_parent_has_a_contract(self) -> None:
        contracts_ = (*WAREHOUSE_CONTRACTS, *META_CONTRACTS)
        parents = {key.parent.table for contract in contracts_ for key in contract.foreign_keys}
        self.assertLessEqual(parents, {contract.table for contract in contracts_})

    def test_no_grain_repeats_a_column(self) -> None:
        for contract in (*WAREHOUSE_CONTRACTS, *META_CONTRACTS):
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
        """Every issue except a key missing from DuckDB, which has its own test."""
        everything = (TableContract(table="silver.games", grain=("game_pk",)), *contracts_)
        found = validate_warehouse(self.connection, everything)
        return [issue for issue in found if issue.check != "constraint"]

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
        found = self.checks(_contract("gold.broken"))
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

    def test_an_empty_key_value_is_reported_unless_allowed(self) -> None:
        self.connection.execute(
            "CREATE TABLE gold.gap AS SELECT * FROM (VALUES (1, 1), (1, NULL)) t(k, v)"
        )
        issues = self.issues(_contract("gold.gap", "k, v"))
        self.assertEqual(
            [i.detail for i in issues if i.table == "gold.gap"], ["1 rows with an empty (k, v)"]
        )
        self.assertEqual(
            self.issues(_contract("gold.gap", "k, v", unenforced=EMPTY_KEY_VALUES)), []
        )

    def test_a_reference_missing_from_its_parent_is_reported(self) -> None:
        self.connection.execute("CREATE TABLE silver.teams AS SELECT 1 AS team_id")
        self.connection.execute(
            "CREATE TABLE gold.t AS SELECT * FROM (VALUES (1), (2), (NULL)) t(team_id)"
        )
        issues = self.issues(
            _contract("silver.teams"), _contract("gold.t", references={"team_id": TEAM})
        )
        self.assertEqual(
            issues,
            [
                ValidationIssue(
                    table="gold.t",
                    check="foreign_key",
                    detail="1 rows not in silver.teams (team_id)",
                )
            ],
        )

    def test_an_unknown_player_is_a_warning(self) -> None:
        self.connection.execute("CREATE TABLE silver.player_xwalk AS SELECT 1 AS mlbam_id")
        self.connection.execute("CREATE TABLE gold.p AS SELECT 2 AS pitcher")
        contracts_ = (
            _contract("silver.player_xwalk"),
            _contract("gold.p", references={"pitcher": PLAYER}),
        )
        with self.assertLogs("src.warehouse.contracts", "WARNING") as logs:
            self.assertEqual(self.issues(*contracts_), [])
        self.assertIn("1 rows not in silver.player_xwalk (pitcher)", logs.output[0])

    def test_a_named_column_the_table_lacks_is_reported(self) -> None:
        self.connection.execute("CREATE TABLE gold.narrow AS SELECT 1 AS game_pk")
        issues = self.issues(
            _contract("gold.narrow", "game_pk, side", references={"team_id": TEAM})
        )
        self.assertEqual(
            [(i.check, i.detail) for i in issues if i.table == "gold.narrow"],
            [("columns", "no column side, team_id")],
        )

    def test_an_optional_table_may_be_absent(self) -> None:
        self.assertEqual(self.issues(_contract("meta.later", "x", optional=True)), [])

    def test_a_key_missing_from_duckdb_is_reported(self) -> None:
        found = validate_warehouse(self.connection, (_contract("silver.games", "game_pk"),))
        self.assertEqual([issue.check for issue in found], ["constraint"])
        self.connection.execute("ALTER TABLE silver.games ADD PRIMARY KEY (game_pk)")
        self.assertEqual(
            validate_warehouse(self.connection, (_contract("silver.games", "game_pk"),)), []
        )

    def test_empty_grain_columns_count_as_equal(self) -> None:
        self.connection.execute(
            "CREATE TABLE gold.nulls AS SELECT * FROM (VALUES (1, NULL), (2, NULL)) t(k, v)"
        )
        contract = _contract("gold.nulls", "k, v", unenforced=EMPTY_KEY_VALUES)
        self.assertEqual(self.issues(contract), [])
        self.connection.execute("INSERT INTO gold.nulls VALUES (1, NULL)")
        self.assertEqual(self.checks(contract), {("gold.nulls", "grain")})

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
