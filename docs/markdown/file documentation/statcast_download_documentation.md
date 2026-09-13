# `src.statcast_download`

## Purpose

Download raw Statcast pitch data from Baseball Savant into CSV landing files.

Savant limits query size, so each season is fetched in ``chunk_days`` windows and
written to ``data/raw/statcast/statcast_<start>_<end>.csv``. Existing chunk files are
skipped unless ``--force`` is given, so an interrupted download can simply be re-run.

The landing files are then appended to ``bronze.statcast_pitches`` by
``python -m src.warehouse --layers bronze`` (only games not already in bronze are
added). All per-game aggregation happens later, in SQL, inside the warehouse.

CLI
---
    python -m src.statcast_download --start-year 2025 --end-year 2025
    python -m src.statcast_download --start-year 2025 --end-year 2025 --force

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SECONDS_BETWEEN_REQUESTS`

```python
SECONDS_BETWEEN_REQUESTS: Final[float] = 1.0
```

## Classes

### `StatcastDownloadError`

Raised when a date range cannot be fetched after all retries.

*Bases:* `RuntimeError`

### `StatcastDownloadRequest`

Which seasons to fetch and how to pace the requests.

*Bases:* `BaseModel`

**Fields:**

- `start_year: int`
- `end_year: int`
- `chunk_days: int = 30`
- `max_retries: int = 5`
- `backoff_seconds: float = 5.0`
- `force_redownload: bool = False`

## Functions

### `date_chunks`

```python
def date_chunks(start: date, end: date, chunk_days: int) -> Iterator[tuple[date, date]]
```

Yield consecutive inclusive ``(first_day, last_day)`` windows covering start..end.

### `chunk_file_path`

```python
def chunk_file_path(landing_dir: Path, first_day: date, last_day: date) -> Path
```

Landing-file path for one download window.

### `fetch_statcast_window`

```python
def fetch_statcast_window(first_day: date, last_day: date, request: StatcastDownloadRequest) -> pd.DataFrame
```

Fetch one window from Baseball Savant, retrying with a linear backoff.

Raises:
    StatcastDownloadError: If every attempt fails.

### `download_statcast`

```python
def download_statcast(request: StatcastDownloadRequest, landing_dir: Path | None = None) -> list[Path]
```

Download every window in the requested seasons and return the landing files.

Args:
    request: Seasons and pacing.
    landing_dir: Output directory; defaults to ``data/raw/statcast``.

Returns:
    Paths of all chunk files for the seasons (newly written or already present).

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
