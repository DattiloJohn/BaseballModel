# `src.warehouse_meta`

## Purpose

Warehouse ``meta`` schema: build provenance, freshness and data-quality results.

Every table a builder writes is recorded in ``meta.build_state`` together with

* the source files that produced it and a fingerprint of their contents,
* the upstream tables it was built from, and
* the command that rebuilds it.

That makes freshness a per-table question with a precise answer. A table is
**stale** when its own code has changed since it was built, or when one of its
upstream tables was rebuilt later (or is itself stale). Rows written before
provenance was tracked are reported as **legacy** rather than guessed at. Bronze
tables are raw, as-received data: editing a loader does not invalidate data that has
already been ingested, so bronze freshness depends only on being present.

Data-quality checks run by the builders are persisted to ``meta.dq_results`` and a
failing gate raises :class:`DataQualityError` (explicit exceptions, not ``assert``,
which ``python -O`` would strip).

## Constants

### `Layer`

```python
Layer: TypeAlias = Literal['bronze', 'silver', 'gold', 'platinum']
```

### `FreshnessStatus`

```python
FreshnessStatus: TypeAlias = Literal['ok', 'stale', 'legacy', 'untracked']
```

### `LAYER_ORDER`

```python
LAYER_ORDER: Final[tuple[Layer, ...]] = ('bronze', 'silver', 'gold', 'platinum')
```

### `WAREHOUSE_SCHEMAS`

```python
WAREHOUSE_SCHEMAS: Final[tuple[str, ...]] = ('bronze', 'silver', 'gold', 'platinum', 'meta')
```

### `FINGERPRINT_LENGTH`

```python
FINGERPRINT_LENGTH: Final[int] = 16
```

### `logger`

```python
logger = get_logger(__name__)
```

## Classes

### `DataQualityError`

Raised when a data-quality gate fails after a table is built.

*Bases:* `RuntimeError`

### `TableBuild`

What a builder declares when it records a table it has just written.

*Bases:* `BaseModel`

**Fields:**

- `table: QualifiedTableName`
- `layer: Layer`
- `sources: tuple[str, ...]` — Repository-relative source files, e.g. ``src/pitch_tunnel.py``.
- `depends_on: tuple[QualifiedTableName, ...] = ()`
- `builder: str` — Command that rebuilds the table, e.g. ``python -m src.pitch_tunnel``.

### `BuildStateRow`

One row of ``meta.build_state`` as read back from the warehouse.

*Bases:* `BaseModel`

**Fields:**

- `table: QualifiedTableName`
- `layer: str`
- `rows: int`
- `code_fingerprint: str | None`
- `built_at: datetime`
- `code_sources: tuple[str, ...] | None`
- `depends_on: tuple[QualifiedTableName, ...] | None`
- `builder: str | None`

### `TableFreshness`

Freshness verdict for one warehouse table.

*Bases:* `BaseModel`

**Fields:**

- `table: QualifiedTableName`
- `layer: str`
- `status: FreshnessStatus`
- `reason: str`
- `built_at: datetime | None`
- `builder: str | None`

### `QualityRule`

Outcome of one data-quality check.

*Bases:* `BaseModel`

**Fields:**

- `check_name: str`
- `passed: bool`
- `detail: str`

## Functions

### `ensure_meta_tables`

```python
def ensure_meta_tables(connection: duckdb.DuckDBPyConnection) -> None
```

Create the ``meta`` tables if absent and add provenance columns to old warehouses.

### `meta_table_exists`

```python
def meta_table_exists(connection: duckdb.DuckDBPyConnection, table: str) -> bool
```

Return whether ``meta.<table>`` exists (read-only safe).

### `source_fingerprint`

```python
def source_fingerprint(sources: Sequence[str]) -> str
```

Short content hash over the given repository-relative source files.

Raises:
    FileNotFoundError: If a source file does not exist.

### `record_build`

```python
def record_build(connection: duckdb.DuckDBPyConnection, build: TableBuild) -> int
```

Record that ``build.table`` was just (re)built and return its row count.

### `materialize_table`

```python
def materialize_table(connection: duckdb.DuckDBPyConnection, build: TableBuild, select_sql: SqlText) -> int
```

Create or replace ``build.table`` from ``select_sql``, record the build, log the size.

Returns:
    The number of rows written.

### `adopt_existing_table`

```python
def adopt_existing_table(connection: duckdb.DuckDBPyConnection, build: TableBuild) -> bool
```

Record provenance for a table that was loaded earlier, without re-stamping it.

Used for raw bronze tables whose landing files are gone: the data is current, and
moving its build time forward would wrongly make every downstream table stale.

Returns:
    ``True`` if a new record was written, ``False`` if one already existed.

### `record_layer_run`

```python
def record_layer_run(connection: duckdb.DuckDBPyConnection, run_id: int, layer: Layer, table: QualifiedTableName, started_at: float, date_column: str | None = 'game_date') -> int
```

Append a ``meta.pipeline_run`` history row for a table built by ``warehouse.py``.

Returns:
    The table's row count.

### `record_ingest`

```python
def record_ingest(connection: duckdb.DuckDBPyConnection, source: str, detail: str, rows: int) -> None
```

Append a ``meta.ingest_log`` row describing an external load.

### `read_build_state`

```python
def read_build_state(connection: duckdb.DuckDBPyConnection) -> dict[QualifiedTableName, BuildStateRow]
```

Return every ``meta.build_state`` row keyed by table name (empty if untracked).

### `list_warehouse_tables`

```python
def list_warehouse_tables(connection: duckdb.DuckDBPyConnection) -> list[QualifiedTableName]
```

Return every base table in the data layers (views and ``meta`` excluded).

### `freshness_report`

```python
def freshness_report(connection: duckdb.DuckDBPyConnection) -> list[TableFreshness]
```

Freshness of every recorded or present table, in layer order.

Tables present in the warehouse but absent from ``meta.build_state`` are reported
as ``untracked``.

### `table_freshness`

```python
def table_freshness(connection: duckdb.DuckDBPyConnection, table: QualifiedTableName) -> FreshnessStatus | None
```

``table``'s freshness verdict (as ``--check`` reports it), or ``None`` if unrecorded.

### `table_is_current`

```python
def table_is_current(connection: duckdb.DuckDBPyConnection, table: QualifiedTableName, sources: Sequence[str]) -> bool
```

Return whether ``table`` was recorded with the current fingerprint of ``sources``.

### `zero_rules`

```python
def zero_rules(report: BaseModel, check_names: Sequence[str]) -> list[QualityRule]
```

Rules requiring each named numeric field of ``report`` to equal zero.

### `range_rule`

```python
def range_rule(check_name: str, value: float | None, minimum: float, maximum: float) -> QualityRule
```

Rule requiring ``minimum <= value <= maximum``.

### `enforce_quality_rules`

```python
def enforce_quality_rules(connection: duckdb.DuckDBPyConnection, table: QualifiedTableName, rules: Sequence[QualityRule], *, persist: bool = True) -> None
```

Persist rule outcomes to ``meta.dq_results`` and fail loudly if any did not pass.

Args:
    connection: Warehouse connection (read-write when ``persist`` is true).
    table: Table the rules describe.
    rules: Evaluated rules.
    persist: Write the outcomes to ``meta.dq_results``.

Raises:
    DataQualityError: If any rule failed.
