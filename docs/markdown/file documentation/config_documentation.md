# `src.config`

## Purpose

Project-wide settings: filesystem locations, resource limits and logging.

Every path is derived from the repository root (the parent of ``src/``), never from
the current working directory, so the pipeline behaves identically whether it is run
from the repo root, a notebook, or an IDE.

Three environment variables tune a run without code changes:

``BASEBALL_N_JOBS``
    CPU parallelism for model search and grader training (default 4; ``-1`` = all
    cores). Kept low by default because the machine is shared with other work.
``BASEBALL_DUCKDB_THREADS``
    DuckDB worker threads (default: DuckDB's own choice). Set to ``1`` for bit-for-bit
    reproducible SQL builds — parallel float aggregation can otherwise round a handful
    of values differently from run to run.
``BASEBALL_WAREHOUSE``
    Alternative warehouse file, e.g. a scratch copy for experiments.

## Constants

### `PROJECT_ROOT`

```python
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
```

### `N_JOBS_VARIABLE`

```python
N_JOBS_VARIABLE: Final[str] = 'BASEBALL_N_JOBS'
```

### `DUCKDB_THREADS_VARIABLE`

```python
DUCKDB_THREADS_VARIABLE: Final[str] = 'BASEBALL_DUCKDB_THREADS'
```

### `WAREHOUSE_VARIABLE`

```python
WAREHOUSE_VARIABLE: Final[str] = 'BASEBALL_WAREHOUSE'
```

### `DEFAULT_N_JOBS`

```python
DEFAULT_N_JOBS: Final[int] = 4
```

## Classes

### `SettingsError`

Raised when an environment variable holds a value the pipeline cannot use.

*Bases:* `ValueError`

### `ProjectPaths`

Every filesystem location the pipeline reads from or writes to.

*Bases:* `BaseModel`

**Fields:**

- `project_root: Path`
- `data_dir: Path`
- `warehouse_path: Path`
- `statcast_landing_dir: Path`
- `retrosheet_raw_dir: Path`
- `retrosheet_processed_dir: Path`
- `odds_feed_path: Path`

#### `for_project_root`

```python
def for_project_root(cls, project_root: Path, warehouse_path: Path | None = None) -> ProjectPaths
```

Build the standard layout under ``project_root``.

Args:
    project_root: Repository root directory.
    warehouse_path: Optional replacement for ``data/warehouse.duckdb``.

Returns:
    The resolved project paths.

### `RuntimeSettings`

Resource limits applied to model training and DuckDB.

*Bases:* `BaseModel`

**Fields:**

- `n_jobs: int = DEFAULT_N_JOBS`
- `duckdb_threads: int | None = None`

### `ProjectSettings`

Paths plus runtime limits — the single configuration object for a run.

*Bases:* `BaseModel`

**Fields:**

- `paths: ProjectPaths`
- `runtime: RuntimeSettings`

#### `from_environment`

```python
def from_environment(cls, environment: Mapping[str, str] | None = None) -> ProjectSettings
```

Read settings from environment variables (see the module docstring).

Args:
    environment: Variables to read; defaults to ``os.environ``.

Returns:
    Validated project settings.

Raises:
    SettingsError: If a variable is set to an unusable value.

## Functions

### `get_settings`

```python
def get_settings() -> ProjectSettings
```

Return the process-wide settings, read from the environment on first use.

### `get_logger`

```python
def get_logger(name: str, *, timestamped: bool = False) -> logging.Logger
```

Return a logger that writes to the console.

Pipeline progress lines use a bare message format on stdout so they read like the
rest of the command output; the Retrosheet ETL keeps its timestamped format on
stderr because its runs are long and restartable.

Args:
    name: Logger name, conventionally the module name.
    timestamped: Use the ``time | level | name | message`` format on stderr.

Returns:
    A configured logger (handlers are attached only once per name).
