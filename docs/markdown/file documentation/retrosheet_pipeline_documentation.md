# `src.retrosheet.pipeline`

## Purpose

Orchestrator — run the Retrosheet game-log ETL and the MLB crosswalk.

Restartable and idempotent: downloads skip valid archives; parsing, validation and
matching are pure functions of the raw files; every run overwrites the derived
parquet, CSV and report deliverables. Load them with ``python -m src.warehouse``.

CLI:
    python -m src.retrosheet.pipeline               # all seasons
    python -m src.retrosheet.pipeline --seasons 2021 2024
    python -m src.retrosheet.pipeline --skip-download
    python -m src.retrosheet.pipeline --force
    python -m src.retrosheet.pipeline --from-warehouse  # crosswalk only, from bronze.retro_games

## Constants

### `logger`

```python
logger = get_logger('retrosheet.pipeline', timestamped=True)
```

### `EXIT_VALIDATION_FAILED`

```python
EXIT_VALIDATION_FAILED: Final[int] = 2
```

### `EXIT_ERROR`

```python
EXIT_ERROR: Final[int] = 1
```

## Classes

### `ValidationFailedError`

Raised to stop the pipeline when Phase-3 validation fails.

*Bases:* `RuntimeError`

### `PipelineSummary`

What a pipeline run produced.

*Bases:* `BaseModel`

**Fields:**

- `seasons: list[int]`
- `validation_passed: bool`
- `games: int`
- `matched: int`
- `exact: int`
- `manual_review: int`
- `no_mlb_data: int`
- `collisions: int`
- `elapsed_seconds: float`

## Functions

### `write_crosswalk`

```python
def write_crosswalk(crosswalk: pd.DataFrame) -> None
```

Write the crosswalk (parquet + CSV) and the manual-review queue.

### `games_from_warehouse`

```python
def games_from_warehouse(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

``bronze.retro_games`` with the column types :func:`parse.parse_all` produces.

DuckDB returns the dates as timestamps and the counts as plain integers; the matcher
joins on Python dates and nullable integers.

### `rebuild_crosswalk_from_warehouse`

```python
def rebuild_crosswalk_from_warehouse() -> pd.DataFrame
```

Re-match the stored Retrosheet games to ``silver.games`` and write the crosswalk.

For when the raw game logs are no longer on disk: ``bronze.retro_games`` holds every
parsed game. Load the result with ``python -m src.warehouse --layers silver``.

### `run_pipeline`

```python
def run_pipeline(seasons: tuple[int, ...] = SEASONS, *, force_download: bool = False, skip_download: bool = False, stop_on_validation_fail: bool = True) -> PipelineSummary
```

Download, parse, validate, match and report.

Raises:
    RuntimeError: If any season fails to download.
    ValidationFailedError: If validation fails and ``stop_on_validation_fail``.

### `resolve_seasons`

```python
def resolve_seasons(requested: list[int] | None) -> tuple[int, ...]
```

All seasons when none are given; ``START END`` expands to a range; otherwise as listed.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
