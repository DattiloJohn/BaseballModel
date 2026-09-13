"""Small, pure helpers for generating and running DuckDB SQL.

The feature builders assemble their SQL from Python so windows, metric lists and
thresholds live in one place. The fragments they share — IN-lists, the leakage-safe
lag-1 rolling windows, the starting-pitcher identity — are defined here once.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TypeAlias

import duckdb
from pydantic import BaseModel, ConfigDict, field_validator

SqlText: TypeAlias = str
"""A SQL statement or fragment."""

QualifiedTableName: TypeAlias = str
"""A ``schema.table`` name such as ``gold.pitch_tunnel_game``."""


def sql_string_literal(value: str) -> SqlText:
    """Quote ``value`` as a SQL string literal, escaping embedded quotes."""
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


def sql_in_list(values: Iterable[str]) -> SqlText:
    """Render strings as a parenthesised SQL ``IN`` list, e.g. ``('FF', 'SI')``."""
    return "(" + ", ".join(sql_string_literal(value) for value in values) + ")"


def table_exists(
    connection: duckdb.DuckDBPyConnection, schema: str, table: str, catalog: str | None = None
) -> bool:
    """Return whether ``schema.table`` (a table or view) exists.

    Args:
        connection: Open DuckDB connection.
        schema: Schema name, e.g. ``gold``.
        table: Table or view name.
        catalog: Restrict to an attached database (e.g. ``wh``); ``None`` searches all.
    """
    sql = "SELECT count(*) FROM information_schema.tables WHERE table_schema = ? AND table_name = ?"
    parameters: list[str] = [schema, table]
    if catalog is not None:
        sql += " AND table_catalog = ?"
        parameters.append(catalog)
    return fetch_count(connection, sql, parameters) > 0


def fetch_count(
    connection: duckdb.DuckDBPyConnection, sql: SqlText, parameters: Sequence[object] | None = None
) -> int:
    """Run a query whose first column of the first row is an integer and return it."""
    if parameters:
        row = connection.execute(sql, parameters).fetchone()
    else:
        row = connection.execute(sql).fetchone()
    if row is None or row[0] is None:
        return 0
    return int(row[0])


def fetch_optional_float(connection: duckdb.DuckDBPyConnection, sql: SqlText) -> float | None:
    """Run a query returning a single number (or NULL) and return it as ``float | None``."""
    row = connection.execute(sql).fetchone()
    if row is None or row[0] is None:
        return None
    return float(row[0])


def count_rows(connection: duckdb.DuckDBPyConnection, table: QualifiedTableName) -> int:
    """Return the number of rows in ``table``."""
    return fetch_count(connection, f"SELECT count(*) FROM {table}")


class RollingWindowSpec(BaseModel):
    """Leakage-safe rolling windows over one entity's prior games.

    Every frame ends at ``1 PRECEDING``, so a game never contributes to its own
    feature. Fixed-length windows and the season-to-date window reset each season;
    the career window spans seasons.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    entity_column: str
    window_sizes: tuple[int, ...]

    @field_validator("window_sizes")
    @classmethod
    def _window_sizes_are_positive(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value or any(size < 1 for size in value):
            raise ValueError("window_sizes must be a non-empty tuple of positive integers")
        return value

    def window_names(self) -> list[tuple[str, str]]:
        """Return ``(window_name, column_suffix)`` pairs in output-column order."""
        names = [(f"w_r{size}", str(size)) for size in self.window_sizes]
        return [*names, ("w_season", "season"), ("w_career", "career")]


def lag1_window_clause(spec: RollingWindowSpec) -> SqlText:
    """Named ``WINDOW`` definitions for :func:`rolling_average_columns`.

    Returns:
        The body of a ``WINDOW`` clause defining ``w_r<N>``, ``w_season`` and
        ``w_career``.
    """
    entity = spec.entity_column
    definitions = [
        f"w_r{size} AS (PARTITION BY {entity}, season ORDER BY game_date, game_pk "
        f"ROWS BETWEEN {size} PRECEDING AND 1 PRECEDING)"
        for size in spec.window_sizes
    ]
    definitions.append(
        f"w_season AS (PARTITION BY {entity}, season ORDER BY game_date, game_pk "
        "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)"
    )
    definitions.append(
        f"w_career AS (PARTITION BY {entity} ORDER BY season, game_date, game_pk "
        "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)"
    )
    return ",\n            ".join(definitions)


def rolling_average_columns(
    metrics: Sequence[str], spec: RollingWindowSpec, round_digits: int
) -> SqlText:
    """Select-list expressions averaging each metric over every window in ``spec``.

    Output columns are named ``rolling_<metric>_<suffix>`` (suffix = window size,
    ``season`` or ``career``), grouped by metric.
    """
    expressions = [
        f"round(avg({metric}) OVER {window_name}, {round_digits}) AS rolling_{metric}_{suffix}"
        for metric in metrics
        for window_name, suffix in spec.window_names()
    ]
    return ",\n               ".join(expressions)


def rolling_table_sql(
    source_table: QualifiedTableName,
    key_columns: Sequence[str],
    metrics: Sequence[str],
    spec: RollingWindowSpec,
    round_digits: int,
) -> SqlText:
    """``SELECT`` producing one lag-1 rolling row per source row.

    Args:
        source_table: Per-game table holding the metrics to roll.
        key_columns: Identifier columns copied through unchanged.
        metrics: Columns to average.
        spec: Entity and window sizes.
        round_digits: Decimal places kept in the averages.
    """
    ordering = f"{spec.entity_column}, season, game_date, game_pk"
    return f"""
        SELECT {", ".join(key_columns)},
               {rolling_average_columns(metrics, spec, round_digits)}
        FROM {source_table}
        WINDOW {lag1_window_clause(spec)}
        ORDER BY {ordering}
    """


def starting_pitchers_sql() -> SqlText:
    """One row per (game, side) starting pitcher, taken from the box score.

    The box-score starter id is the authoritative identity: it excludes relief
    appearances, which Statcast alone cannot distinguish.

    Columns: ``game_pk, game_date, season, is_home, pitcher_id``.
    """
    return """
        SELECT g.game_pk, g.local_date AS game_date, CAST(g.season AS SMALLINT) AS season,
               TRUE AS is_home, b.homeSP_ID AS pitcher_id
        FROM silver.game_boxscore b JOIN silver.games g USING (game_pk)
        WHERE b.homeSP_ID IS NOT NULL
        UNION ALL
        SELECT g.game_pk, g.local_date, CAST(g.season AS SMALLINT), FALSE, b.awaySP_ID
        FROM silver.game_boxscore b JOIN silver.games g USING (game_pk)
        WHERE b.awaySP_ID IS NOT NULL
    """
