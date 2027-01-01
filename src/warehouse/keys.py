"""Primary and foreign keys that DuckDB itself enforces.

In plain words: makes the database refuse a repeated or orphaned row, instead of finding it later.

The contracts (:mod:`src.warehouse.contracts`) say which keys each table has. This module puts
them into the database:

* :func:`add_primary_key` runs after every recorded build, because ``CREATE OR REPLACE TABLE ... AS``
  always makes a table without one.
* :func:`apply_keys` adds every key still missing, for a warehouse built before the keys existed. It
  compares an order-free hash of each table's rows before and after, and undoes a table that differs.

DuckDB cannot add a foreign key to an existing table, so that table is created again with the key and
refilled. It must not be swapped in by renaming: DuckDB then keeps a reference to the old name, and
deleting a parent row fails.

CLI
---
    python -m src.warehouse.keys            # list the keys still missing; exit 1 if any
    python -m src.warehouse.keys --apply    # add them (to a copy of the warehouse, never the live file)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Final

import duckdb

from src.core.config import get_logger
from src.core.sql_helpers import QualifiedTableName, table_exists
from src.warehouse.contracts import (
    META_CONTRACTS,
    WAREHOUSE_CONTRACTS,
    ForeignKey,
    TableContract,
    missing_columns,
    missing_foreign_keys,
    primary_key_is_missing,
)
from src.warehouse.warehouse_meta import DataQualityError

logger = get_logger(__name__)

CONTRACTS: Final[dict[QualifiedTableName, TableContract]] = {
    contract.table: contract for contract in (*WAREHOUSE_CONTRACTS, *META_CONTRACTS)
}

RowDigest = tuple[int, int | None, int | None]
"""A table's row count and two order-free combinations of its row hashes."""


def add_primary_key(connection: duckdb.DuckDBPyConnection, table: QualifiedTableName) -> bool:
    """Add the primary key ``table``'s contract declares; returns False if there was none to add.

    A table without the key's columns is left as it is: ``--validate`` reports it.

    Raises:
        DataQualityError: If a key value is repeated or empty.
    """
    contract = CONTRACTS.get(table)
    if contract is None or not primary_key_is_missing(connection, contract):
        return False
    if missing_columns(connection, contract).intersection(contract.primary_key):
        return False
    columns = ", ".join(f'"{column}"' for column in contract.primary_key)
    try:
        connection.execute(f"ALTER TABLE {table} ADD PRIMARY KEY ({columns})")
    except duckdb.ConstraintException as error:
        reason = str(error).splitlines()[0]
        raise DataQualityError(f"{table} breaks its primary key ({columns}): {reason}") from error
    return True


def add_foreign_keys(
    connection: duckdb.DuckDBPyConnection, table: QualifiedTableName, keys: Sequence[ForeignKey]
) -> None:
    """Create ``table`` again with ``keys`` enforced and the same columns, other keys and rows."""
    schema, name = table.split(".")
    columns = connection.execute(
        "SELECT '\"' || column_name || '\" ' || data_type FROM duckdb_columns() "
        "WHERE database_name = current_database() AND schema_name = ? AND table_name = ? "
        "ORDER BY column_index",
        [schema, name],
    ).fetchall()
    constraints = connection.execute(
        "SELECT constraint_text FROM duckdb_constraints() "
        "WHERE database_name = current_database() AND schema_name = ? AND table_name = ? "
        "AND constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY', 'UNIQUE', 'CHECK')",
        [schema, name],
    ).fetchall()
    definitions = [row[0] for row in (*columns, *constraints)] + [
        f"FOREIGN KEY ({key.column}) REFERENCES {key.parent.table} ({key.parent.column})"
        for key in keys
    ]
    connection.execute(f"CREATE OR REPLACE TEMP TABLE _keyed_rows AS FROM {table}")
    connection.execute(f"CREATE OR REPLACE TABLE {table} ({', '.join(definitions)})")
    connection.execute(f"INSERT INTO {table} FROM _keyed_rows")
    connection.execute("DROP TABLE _keyed_rows")


def row_digest(connection: duckdb.DuckDBPyConnection, table: QualifiedTableName) -> RowDigest:
    """A fingerprint of the table's rows that does not depend on their order."""
    count, total, mixed = connection.execute(
        f"SELECT count(*), sum(row_hash::HUGEINT), bit_xor(row_hash) "
        f"FROM (SELECT hash(whole_row) AS row_hash FROM {table} AS whole_row)"
    ).fetchall()[0]
    return count, total, mixed


def _keeping_rows(
    connection: duckdb.DuckDBPyConnection, table: QualifiedTableName, change: Callable[[], object]
) -> None:
    """Run ``change`` in one transaction and undo it unless ``table`` keeps exactly its rows."""
    connection.execute("BEGIN TRANSACTION")
    try:
        before = row_digest(connection, table)
        change()
        if row_digest(connection, table) != before:
            raise DataQualityError(f"{table}: its rows changed while a key was added")
        connection.execute("COMMIT")
    except (duckdb.Error, DataQualityError):
        connection.execute("ROLLBACK")
        raise


def missing_keys(
    connection: duckdb.DuckDBPyConnection,
) -> list[tuple[TableContract, list[ForeignKey]]]:
    """Each present table without its primary key, or with foreign keys to add (listed)."""
    present = [
        contract
        for contract in CONTRACTS.values()
        if table_exists(connection, *contract.table.split("."))
    ]
    wanted = [(contract, missing_foreign_keys(connection, contract)) for contract in present]
    return [
        (contract, foreign_keys)
        for contract, foreign_keys in wanted
        if foreign_keys or primary_key_is_missing(connection, contract)
    ]


def apply_keys(connection: duckdb.DuckDBPyConnection) -> list[QualifiedTableName]:
    """Add every missing key, one transaction per table; returns the tables changed.

    Raises:
        DataQualityError: If a table's rows break a key, or changed. Tables done before it keep
            their keys.
    """
    changed: list[QualifiedTableName] = []
    for contract, foreign_keys in missing_keys(connection):
        table = contract.table

        def add(table: str = table, foreign_keys: Sequence[ForeignKey] = foreign_keys) -> None:
            added = add_primary_key(connection, table)
            if not added and not foreign_keys:
                raise DataQualityError(f"{table} lacks a column of its key: see --validate")
            if foreign_keys:
                add_foreign_keys(connection, table, foreign_keys)

        _keeping_rows(connection, table, add)
        logger.info("  keys added: %s", table)
        changed.append(table)
    return changed


def main(argv: list[str] | None = None) -> int:
    """List the missing keys, or add them (``--apply``)."""
    from src.warehouse.warehouse import connect  # warehouse.py imports the contracts

    parser = argparse.ArgumentParser(description="Primary and foreign keys of the warehouse")
    parser.add_argument("--apply", action="store_true", help="add the missing keys")
    arguments = parser.parse_args(argv)
    with connect(read_only=not arguments.apply) as connection:
        if arguments.apply:
            print(f"keys added to {len(apply_keys(connection))} table(s)")
            return 0
        tables = [contract.table for contract, _ in missing_keys(connection)]
    for table in tables:
        print(f"  missing: {table}")
    print(f"{len(tables)} table(s) without a declared key")
    return 1 if tables else 0


if __name__ == "__main__":
    sys.exit(main())
