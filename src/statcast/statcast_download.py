"""Download raw Statcast pitch data from Baseball Savant into CSV landing files.

Savant limits query size, so each season is fetched in ``chunk_days`` windows and
written to ``data/raw/statcast/statcast_<start>_<end>.csv``. Existing chunk files are
skipped unless ``--force`` is given, so an interrupted download can simply be re-run.

The landing files are then appended to ``bronze.statcast_pitches`` by
``python -m src.warehouse.warehouse --layers bronze`` (only games not already in bronze are
added). All per-game aggregation happens later, in SQL, inside the warehouse.

CLI
---
    python -m src.statcast.statcast_download --start-year 2025 --end-year 2025
    python -m src.statcast.statcast_download --start-year 2025 --end-year 2025 --force
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Final

import pandas as pd
import requests
from pybaseball import statcast
from pydantic import BaseModel, ConfigDict, model_validator

from src.core.config import get_logger, get_settings
from src.core.http_client import RetryPolicy, with_retries

logger = get_logger(__name__)

SECONDS_BETWEEN_REQUESTS: Final[float] = 1.0


class StatcastDownloadError(RuntimeError):
    """Raised when a date range cannot be fetched after all retries."""


class StatcastDownloadRequest(BaseModel):
    """Which seasons to fetch and how to pace the requests."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    start_year: int
    end_year: int
    chunk_days: int = 30
    max_retries: int = 5
    backoff_seconds: float = 5.0
    force_redownload: bool = False

    @model_validator(mode="after")
    def _years_are_ordered_and_chunks_positive(self) -> StatcastDownloadRequest:
        if self.end_year < self.start_year:
            raise ValueError("end_year must not be before start_year")
        if self.chunk_days < 1 or self.max_retries < 1:
            raise ValueError("chunk_days and max_retries must be positive")
        return self


def date_chunks(start: date, end: date, chunk_days: int) -> Iterator[tuple[date, date]]:
    """Yield consecutive inclusive ``(first_day, last_day)`` windows covering start..end."""
    window_start = start
    while window_start <= end:
        window_end = min(window_start + timedelta(days=chunk_days - 1), end)
        yield window_start, window_end
        window_start = window_end + timedelta(days=1)


def chunk_file_path(landing_dir: Path, first_day: date, last_day: date) -> Path:
    """Landing-file path for one download window."""
    return landing_dir / f"statcast_{first_day:%Y%m%d}_{last_day:%Y%m%d}.csv"


def fetch_statcast_window(
    first_day: date, last_day: date, request: StatcastDownloadRequest
) -> pd.DataFrame:
    """Fetch one window from Baseball Savant, retrying with a linear backoff.

    Waits ``backoff_seconds`` times the attempt number between tries, and not after the last.

    Raises:
        StatcastDownloadError: If every attempt fails.
    """
    policy = RetryPolicy(
        attempts=request.max_retries, first_wait_seconds=request.backoff_seconds, growth="linear"
    )
    # pybaseball surfaces network failures as requests errors and malformed responses as
    # parsing (ValueError) errors; both are worth retrying.
    fetch_errors = (requests.RequestException, ValueError, OSError)

    def fetch(_attempt: int) -> pd.DataFrame:
        pitches: pd.DataFrame = statcast(f"{first_day:%Y-%m-%d}", f"{last_day:%Y-%m-%d}")
        return pitches

    def log_failure(attempt: int, error: Exception, wait_seconds: float) -> None:
        logger.warning(
            "statcast fetch failed for %s -> %s (attempt %d/%d): %s. Retrying in %.0fs.",
            first_day,
            last_day,
            attempt,
            request.max_retries,
            error,
            wait_seconds,
        )

    try:
        return with_retries(fetch, policy, fetch_errors, on_retry=log_failure)
    except fetch_errors as error:
        raise StatcastDownloadError(
            f"failed to fetch Statcast for {first_day} -> {last_day} "
            f"after {request.max_retries} attempts"
        ) from error


def download_statcast(
    request: StatcastDownloadRequest, landing_dir: Path | None = None
) -> list[Path]:
    """Download every window in the requested seasons and return the landing files.

    Args:
        request: Seasons and pacing.
        landing_dir: Output directory; defaults to ``data/raw/statcast``.

    Returns:
        Paths of all chunk files for the seasons (newly written or already present).
    """
    output_dir = landing_dir or get_settings().paths.statcast_landing_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[Path] = []
    for year in range(request.start_year, request.end_year + 1):
        for first_day, last_day in date_chunks(
            date(year, 1, 1), date(year, 12, 31), request.chunk_days
        ):
            chunk_path = chunk_file_path(output_dir, first_day, last_day)
            if chunk_path.exists() and not request.force_redownload:
                saved_files.append(chunk_path)
                continue
            if _download_window(first_day, last_day, chunk_path, request):
                saved_files.append(chunk_path)
            time.sleep(SECONDS_BETWEEN_REQUESTS)
    return saved_files


def _download_window(
    first_day: date, last_day: date, chunk_path: Path, request: StatcastDownloadRequest
) -> bool:
    """Fetch one window and write it to ``chunk_path``; return whether a file was written."""
    logger.info("Downloading statcast %s -> %s", first_day, last_day)
    pitches = fetch_statcast_window(first_day, last_day, request)
    if pitches.empty or pitches.shape[1] == 0:
        logger.info(
            "No pitches for %s -> %s (off-season window); nothing saved.", first_day, last_day
        )
        return False
    pitches["game_date"] = pd.to_datetime(pitches["game_date"]).dt.date
    pitches.to_csv(chunk_path, index=False)
    logger.info("Saved %s (%d pitches)", chunk_path.name, len(pitches))
    return True


def main(argv: list[str] | None = None) -> int:
    """Download Statcast pitches for the given years into landing CSVs.

    A ``--chunk-days`` window at a time, skipping windows already on disk unless
    ``--force``.
    """
    parser = argparse.ArgumentParser(
        description="Download Statcast landing CSVs from Baseball Savant"
    )
    parser.add_argument("--start-year", type=int, required=True)
    parser.add_argument("--end-year", type=int, required=True)
    parser.add_argument("--chunk-days", type=int, default=30)
    parser.add_argument("--force", action="store_true", help="re-download existing chunk files")
    arguments = parser.parse_args(argv)
    request = StatcastDownloadRequest(
        start_year=arguments.start_year,
        end_year=arguments.end_year,
        chunk_days=arguments.chunk_days,
        force_redownload=arguments.force,
    )
    files = download_statcast(request)
    logger.info(
        "%d landing files ready. Load them with: python -m src.warehouse.warehouse --layers bronze",
        len(files),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
