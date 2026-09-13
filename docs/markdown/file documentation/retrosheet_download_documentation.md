# `src.retrosheet.download`

## Purpose

Phase 1 — download Retrosheet game-log archives.

Idempotent and restartable: a season is skipped when its zip already exists, is a
valid archive and has been extracted. Corrupt or missing archives are (re)fetched with
retries and linear backoff. Every attempt is appended to ``download_log.csv``; failures
also go to ``error_log.csv``.

## Constants

### `logger`

```python
logger = get_logger('retrosheet.download', timestamped=True)
```

### `DOWNLOAD_LOG`

```python
DOWNLOAD_LOG: Final[Path] = PROCESSED_DIR / 'download_log.csv'
```

### `ERROR_LOG`

```python
ERROR_LOG: Final[Path] = PROCESSED_DIR / 'error_log.csv'
```

### `HASH_CHUNK_BYTES`

```python
HASH_CHUNK_BYTES: Final[int] = 1 << 20
```

### `STREAM_CHUNK_BYTES`

```python
STREAM_CHUNK_BYTES: Final[int] = 1 << 16
```

### `DownloadStatus`

```python
DownloadStatus = Literal['downloaded', 'skipped', 'failed']
```

### `DEFAULT_POLICY`

```python
DEFAULT_POLICY: Final[DownloadPolicy] = DownloadPolicy()
```

## Classes

### `DownloadError`

Raised when a downloaded archive is truncated or unusable.

*Bases:* `OSError`

### `DownloadResult`

One row of the download log.

*Bases:* `BaseModel`

**Fields:**

- `timestamp: str`
- `season: int`
- `url: str`
- `status: DownloadStatus`
- `bytes: int`
- `attempts: int`
- `sha256: str`
- `message: str`

### `DownloadPolicy`

Retry and timeout settings for archive downloads.

*Bases:* `BaseModel`

**Fields:**

- `max_attempts: int = 4`
- `backoff_seconds: float = 3.0` — Sleep ``backoff_seconds x attempt`` between attempts.
- `timeout_seconds: int = 60`

## Functions

### `is_valid_zip`

```python
def is_valid_zip(path: Path) -> bool
```

Whether ``path`` is a readable, non-empty zip whose CRCs check out.

### `season_paths`

```python
def season_paths(season: int) -> tuple[Path, Path]
```

Return ``(zip_path, extracted_text_path)`` for a season.

### `download_season`

```python
def download_season(season: int, *, force: bool = False, policy: DownloadPolicy = DEFAULT_POLICY, session: requests.Session | None = None) -> DownloadResult
```

Download and extract one season's game-log archive (skipped if already valid).

### `download_all`

```python
def download_all(seasons: tuple[int, ...] = SEASONS, *, force: bool = False) -> list[DownloadResult]
```

Download every requested season and return the per-season results.
