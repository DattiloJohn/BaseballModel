# `src.sql_helpers`

## Purpose

Small, pure helpers for generating and running DuckDB SQL.

The feature builders assemble their SQL from Python so windows, metric lists and
thresholds live in one place. The fragments they share — IN-lists, the leakage-safe
lag-1 rolling windows, the starting-pitcher identity — are defined here once.

## Constants

### `SqlText`

```python
SqlText: TypeAlias = str
```

A SQL statement or fragment.

### `QualifiedTableName`

```python
QualifiedTableName: TypeAlias = str
```

A ``schema.table`` name such as ``gold.pitch_tunnel_game``.

## Classes

### `RollingWindowSpec`

Leakage-safe rolling windows over one entity's prior games.

Every frame ends at ``1 PRECEDING``, so a game never contributes to its own
feature. Fixed-length windows and the season-to-date window reset each season;
the career window spans seasons.

*Bases:* `BaseModel`

**Fields:**

- `entity_column: str`
- `window_sizes: tuple[int, ...]`

#### `window_names`

```python
def window_names(self) -> list[tuple[str, str]]
```

Return ``(window_name, column_suffix)`` pairs in output-column order.

## Functions

### `sql_string_literal`

```python
def sql_string_literal(value: str) -> SqlText
```

Quote ``value`` as a SQL string literal, escaping embedded quotes.

### `sql_in_list`

```python
def sql_in_list(values: Iterable[str]) -> SqlText
```

Render strings as a parenthesised SQL ``IN`` list, e.g. ``('FF', 'SI')``.

### `table_exists`

```python
def table_exists(connection: duckdb.DuckDBPyConnection, schema: str, table: str, catalog: str | None = None) -> bool
```

Return whether ``schema.table`` (a table or view) exists.

Args:
    connection: Open DuckDB connection.
    schema: Schema name, e.g. ``gold``.
    table: Table or view name.
    catalog: Restrict to an attached database (e.g. ``wh``); ``None`` searches all.

### `fetch_count`

```python
def fetch_count(connection: duckdb.DuckDBPyConnection, sql: SqlText, parameters: Sequence[object] | None = None) -> int
```

Run a query whose first column of the first row is an integer and return it.

### `fetch_optional_float`

```python
def fetch_optional_float(connection: duckdb.DuckDBPyConnection, sql: SqlText) -> float | None
```

Run a query returning a single number (or NULL) and return it as ``float | None``.

### `count_rows`

```python
def count_rows(connection: duckdb.DuckDBPyConnection, table: QualifiedTableName) -> int
```

Return the number of rows in ``table``.

### `lag1_window_clause`

```python
def lag1_window_clause(spec: RollingWindowSpec) -> SqlText
```

Named ``WINDOW`` definitions for :func:`rolling_average_columns`.

Returns:
    The body of a ``WINDOW`` clause defining ``w_r<N>``, ``w_season`` and
    ``w_career``.

### `rolling_average_columns`

```python
def rolling_average_columns(metrics: Sequence[str], spec: RollingWindowSpec, round_digits: int) -> SqlText
```

Select-list expressions averaging each metric over every window in ``spec``.

Output columns are named ``rolling_<metric>_<suffix>`` (suffix = window size,
``season`` or ``career``), grouped by metric.

### `rolling_table_sql`

```python
def rolling_table_sql(source_table: QualifiedTableName, key_columns: Sequence[str], metrics: Sequence[str], spec: RollingWindowSpec, round_digits: int) -> SqlText
```

``SELECT`` producing one lag-1 rolling row per source row.

Args:
    source_table: Per-game table holding the metrics to roll.
    key_columns: Identifier columns copied through unchanged.
    metrics: Columns to average.
    spec: Entity and window sizes.
    round_digits: Decimal places kept in the averages.

### `starting_pitchers_sql`

```python
def starting_pitchers_sql() -> SqlText
```

One row per (game, side) starting pitcher, taken from the box score.

The box-score starter id is the authoritative identity: it excludes relief
appearances, which Statcast alone cannot distinguish.

Columns: ``game_pk, game_date, season, is_home, pitcher_id``.

## Change of 2026-10-11: start-time ordering

`rolling_table_sql` now orders each entity's games by start time, then `game_pk`
(`GAME_ORDER_SQL`). A doubleheader's two games share a calendar date, and their `game_pk`
order often disagrees with the order they were played, so ordering by date and `game_pk` let an
earlier game's window hold the later game's result. `game_start_source_sql(table)` joins
`silver.games` (whose `game_date` is the first-pitch timestamp) to provide `game_start`, so
callers pass the same per-game tables as before. Rolling tables that use it now depend on
`silver.games`. Tests: `tests/test_sql_helpers.py` (the spine is created from the fixture).
