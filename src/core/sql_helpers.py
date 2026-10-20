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

COUNTED_COLUMN: SqlText = "counted"
"""Boolean column of a builder's per-game rows: False for a game finished on a later day
(:mod:`src.warehouse.finished_later`), which no history may count."""
COUNTED_FILTER: SqlText = f"FILTER (WHERE {COUNTED_COLUMN})"
"""Placed before ``OVER`` in a window aggregate: the game's row keeps its slot and adds nothing."""
ALL_COUNTED: SqlText = "TRUE"
"""The counted condition when no game is excluded: the default of the pure SQL generators."""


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


GAME_ORDER_SQL: SqlText = "game_start, game_pk"
"""Order of an entity's games within a window: start time, then ``game_pk``.

Ordering by the game date alone ties the two games of a doubleheader, and ordering by
``game_pk`` alone does not follow start time (the second game of a doubleheader often has
the smaller id). Either way the earlier game's window could hold the later game's result.
"""


def game_start_source_sql(
    source_table: QualifiedTableName, counted: SqlText = ALL_COUNTED
) -> SqlText:
    """A per-game table with its start time attached as ``game_start``.

    ``silver.games.game_date`` is the first-pitch timestamp of each game, so it orders the
    two games of a doubleheader correctly where the calendar date cannot. ``counted`` (a
    condition on ``game_pk``) becomes the :data:`COUNTED_COLUMN`.
    """
    return (
        f"(SELECT src.*, spine.game_date AS game_start, {counted} AS {COUNTED_COLUMN} "
        f"FROM {source_table} src JOIN silver.games spine USING (game_pk))"
    )


def lag1_window_clause(spec: RollingWindowSpec) -> SqlText:
    """Named ``WINDOW`` definitions for :func:`rolling_average_columns`.

    Returns:
        The body of a ``WINDOW`` clause defining ``w_r<N>``, ``w_season`` and
        ``w_career``, each ordered by :data:`GAME_ORDER_SQL`.
    """
    entity = spec.entity_column
    definitions = [
        f"w_r{size} AS (PARTITION BY {entity}, season ORDER BY {GAME_ORDER_SQL} "
        f"ROWS BETWEEN {size} PRECEDING AND 1 PRECEDING)"
        for size in spec.window_sizes
    ]
    definitions.append(
        f"w_season AS (PARTITION BY {entity}, season ORDER BY {GAME_ORDER_SQL} "
        "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)"
    )
    definitions.append(
        f"w_career AS (PARTITION BY {entity} ORDER BY season, {GAME_ORDER_SQL} "
        "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)"
    )
    return ",\n            ".join(definitions)


def rolling_average_columns(
    metrics: Sequence[str], spec: RollingWindowSpec, round_digits: int
) -> SqlText:
    """Select-list expressions averaging each metric over every window in ``spec``.

    Output columns are named ``rolling_<metric>_<suffix>`` (suffix = window size,
    ``season`` or ``career``), grouped by metric. Rows whose :data:`COUNTED_COLUMN` is False
    keep their slot in an N-game window and add nothing.
    """
    expressions = [
        f"round(avg({metric}) {COUNTED_FILTER} OVER {window_name}, {round_digits}) "
        f"AS rolling_{metric}_{suffix}"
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
    counted: SqlText = ALL_COUNTED,
) -> SqlText:
    """``SELECT`` producing one lag-1 rolling row per source row.

    The source is joined to ``silver.games`` for each game's start time, so a doubleheader's
    games are rolled in the order they were played (see :data:`GAME_ORDER_SQL`).

    Args:
        source_table: Per-game table (with a ``game_pk`` column) holding the metrics to roll.
        key_columns: Identifier columns copied through unchanged.
        metrics: Columns to average.
        spec: Entity and window sizes.
        round_digits: Decimal places kept in the averages.
        counted: Condition on ``game_pk`` for the games that count toward the windows
            (:func:`src.warehouse.finished_later.counted_condition`).
    """
    ordering = f"{spec.entity_column}, season, game_start, game_pk"
    return f"""
        SELECT {", ".join(key_columns)},
               {rolling_average_columns(metrics, spec, round_digits)}
        FROM {game_start_source_sql(source_table, counted)} AS games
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
