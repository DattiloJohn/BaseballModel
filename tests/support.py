"""Shared helpers for the test suite: small in-memory tables and typed scalar queries."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterable
from typing import Any

import duckdb
import numpy as np
import pandas as pd


def create_table(
    connection: duckdb.DuckDBPyConnection, qualified_name: str, frame: pd.DataFrame
) -> None:
    """Create ``qualified_name`` (schema must exist) from a DataFrame."""
    connection.register("_test_frame", frame)
    try:
        connection.execute(f"CREATE TABLE {qualified_name} AS SELECT * FROM _test_frame")
    finally:
        connection.unregister("_test_frame")


TYPICAL_FIRST_PITCH: str = " 19:05:00"
"""Start time given to a date-only game (a typical evening first pitch)."""


def create_game_spine(connection: duckdb.DuckDBPyConnection, games: pd.DataFrame) -> None:
    """Create ``silver.games`` with the start times the rolling windows order by.

    Args:
        connection: Connection whose ``silver`` schema is created if missing.
        games: One row per game with ``game_pk`` and ``game_date``. A date-only
            ``game_date`` starts at :data:`TYPICAL_FIRST_PITCH`; a timestamp is used as given,
            which is how a doubleheader's start order is set.
    """
    spine = games[["game_pk", "game_date"]].drop_duplicates(subset=["game_pk"]).copy()
    spine["game_date"] = pd.to_datetime(
        spine["game_date"]
        .astype(str)
        .where(
            spine["game_date"].astype(str).str.contains(":"),
            spine["game_date"].astype(str) + TYPICAL_FIRST_PITCH,
        )
    )
    connection.execute("CREATE SCHEMA IF NOT EXISTS silver")
    connection.register("_test_spine", spine)
    try:
        connection.execute(
            "CREATE OR REPLACE TABLE silver.games AS "
            "SELECT CAST(game_pk AS BIGINT) AS game_pk, CAST(game_date AS TIMESTAMP) AS game_date "
            "FROM _test_spine"
        )
    finally:
        connection.unregister("_test_spine")


def query_value(connection: duckdb.DuckDBPyConnection, sql: str) -> object:
    """First column of the first row (``None`` for SQL NULL)."""
    row = connection.execute(sql).fetchone()
    assert row is not None, f"query returned no rows: {sql}"
    value: object = row[0]
    return value


def query_float(connection: duckdb.DuckDBPyConnection, sql: str) -> float:
    """First column of the first row as a float; fails the test if it is NULL."""
    value = query_value(connection, sql)
    assert isinstance(value, int | float), f"expected a number, got {value!r}"
    return float(value)


def query_int(connection: duckdb.DuckDBPyConnection, sql: str) -> int:
    """First column of the first row as an integer; fails the test if it is NULL."""
    value = query_value(connection, sql)
    assert isinstance(value, int), f"expected an integer, got {value!r}"
    return value


def number(value: Any) -> float:
    """A single value as a float (NaN for NULL)."""
    return float("nan") if value is None or pd.isna(value) else float(value)


def value_at(frame: pd.DataFrame, row: int, column: str) -> float:
    """The value at row position ``row`` as a float (NaN for NULL)."""
    return float(frame[column].to_numpy(dtype=float)[row])


def cell(frame: pd.DataFrame, key: object, column: str) -> float:
    """``frame.loc[key, column]`` as a float (NaN for NULL); ``key`` may be a tuple."""
    return float(frame[column].to_numpy(dtype=float)[frame.index.get_loc(key)])


FRONT_OF_PLATE_FT: float = 1.417
"""Front of home plate as the builders place it (17 in), written out independently of the source."""
MIDDLE_OF_PLATE_FT: float = 8.5 / 12
"""Middle of home plate (8.5 in), where Statcast measures the plate from 2026."""


def flight_time_to_plane(velocity_y: float, acceleration_y: float, plane_ft: float) -> float:
    """Seconds from the y = 50 ft reference plane to ``plane_ft``, from numpy's polynomial roots."""
    roots = np.roots([acceleration_y / 2, velocity_y, 50.0 - plane_ft])
    return float(min(root.real for root in roots if abs(root.imag) < 1e-12 and root.real > 0))


def front_minus_middle_ft(
    velocity: float, acceleration: float, velocity_y: float, acceleration_y: float
) -> float:
    """How far a pitch is displaced along one axis between the middle and the front of the plate.

    Positive when the pitch sits higher (or further toward +x) at the front than at the middle.
    """

    def position(plane_ft: float) -> float:
        time = flight_time_to_plane(velocity_y, acceleration_y, plane_ft)
        return velocity * time + acceleration * time * time / 2

    return position(FRONT_OF_PLATE_FT) - position(MIDDLE_OF_PLATE_FT)


def run_script(script: str) -> Any:
    """What ``script`` prints under Node, read as JSON; Node's own message if it fails."""
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


def page_function(page: str, name: str) -> str:
    """The source of a top-level function or constant of a dashboard page's script."""
    function = rf"(?:async )?function {name}\([^\n]*(?:(?<=}})$|\n.*?\n}}$)"
    constant = rf"const {name} = [^\n]*(?:\n[ \])}}][^\n]*)*"  # and its indented or closing lines
    found = re.search(rf"^(?:{function}|{constant})", page, re.M | re.S)
    if found is None:
        raise AssertionError(f"the page has no {name}")
    return found[0]


def run_page_functions(page: str, names: Iterable[str], script: str, prelude: str = "") -> Any:
    """What ``script`` prints, run in Node after ``prelude`` and the named functions of ``page``."""
    return run_script("\n".join([prelude, *(page_function(page, name) for name in names), script]))


def drop_constraints(connection: duckdb.DuckDBPyConnection, table: str) -> None:
    """Keep ``table``'s rows but not its keys, so a test can plant a row they would refuse."""
    connection.execute(f"CREATE OR REPLACE TABLE {table} AS FROM {table}")
