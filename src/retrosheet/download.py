"""Phase 1 — download Retrosheet game-log archives.

In plain words: downloads the historical game records from Retrosheet.

Idempotent and restartable: a season is skipped when its zip already exists, is a
valid archive and has been extracted. Corrupt or missing archives are (re)fetched with
retries and linear backoff. Every attempt is appended to ``download_log.csv``; failures
also go to ``error_log.csv``.
"""

from __future__ import annotations

import hashlib
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import pandas as pd
import requests
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.http_client import RetryPolicy, with_retries
from src.retrosheet.config import (
    GAMELOG_URL_TEMPLATE,
    PROCESSED_DIR,
    RAW_DIR,
    SEASONS,
    ensure_dirs,
)

logger = get_logger("retrosheet.download", timestamped=True)

DOWNLOAD_LOG: Final[Path] = PROCESSED_DIR / "download_log.csv"
ERROR_LOG: Final[Path] = PROCESSED_DIR / "error_log.csv"
HASH_CHUNK_BYTES: Final[int] = 1 << 20
STREAM_CHUNK_BYTES: Final[int] = 1 << 16

DownloadStatus = Literal["downloaded", "skipped", "failed"]


class DownloadError(OSError):
    """Raised when a downloaded archive is truncated or unusable."""


class DownloadResult(BaseModel):
    """One row of the download log."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    timestamp: str
    season: int
    url: str
    status: DownloadStatus
    bytes: int
    attempts: int
    sha256: str
    message: str


class DownloadPolicy(BaseModel):
    """Retry and timeout settings for archive downloads."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    max_attempts: int = 4
    backoff_seconds: float = 3.0
    """Sleep ``backoff_seconds x attempt`` between attempts."""
    timeout_seconds: int = 60

    def retry_policy(self) -> RetryPolicy:
        """These settings as the shared :class:`src.core.http_client.RetryPolicy` (linear waits)."""
        return RetryPolicy(
            attempts=self.max_attempts, first_wait_seconds=self.backoff_seconds, growth="linear"
        )


DEFAULT_POLICY: Final[DownloadPolicy] = DownloadPolicy()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_zip(path: Path) -> bool:
    """Whether ``path`` is a readable, non-empty zip whose CRCs check out."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except zipfile.BadZipFile:
        return False


def _extract_text_member(zip_path: Path, destination: Path) -> Path | None:
    """Extract the archive and return its first ``.TXT`` member (``None`` if there is none)."""
    with zipfile.ZipFile(zip_path) as archive:
        text_members = [name for name in archive.namelist() if name.upper().endswith(".TXT")]
        if not text_members:
            return None
        archive.extractall(destination)
        return destination / text_members[0]


def season_paths(season: int) -> tuple[Path, Path]:
    """Return ``(zip_path, extracted_text_path)`` for a season."""
    season_dir = RAW_DIR / str(season)
    return season_dir / f"gl{season}.zip", season_dir / f"GL{season}.TXT"


def _append_log(result: DownloadResult) -> None:
    pd.DataFrame([result.model_dump()]).to_csv(
        DOWNLOAD_LOG, mode="a", header=not DOWNLOAD_LOG.exists(), index=False
    )


def _append_error(context: str, message: str) -> None:
    row = {"timestamp": _now(), "phase": "download", "context": context, "error": message}
    pd.DataFrame([row]).to_csv(ERROR_LOG, mode="a", header=not ERROR_LOG.exists(), index=False)


def _fetch_archive(
    session: requests.Session, url: str, zip_path: Path, timeout_seconds: int
) -> Path:
    """Stream ``url`` to ``zip_path``, verify it and extract it; return the text member.

    Raises:
        requests.RequestException: On a transport or HTTP error.
        DownloadError: If the archive is truncated, corrupt or has no text member.
    """
    response = session.get(url, timeout=timeout_seconds, stream=True)
    response.raise_for_status()
    expected_bytes = int(response.headers.get("Content-Length", 0))
    partial_path = zip_path.with_suffix(".zip.part")
    with partial_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=STREAM_CHUNK_BYTES):
            handle.write(chunk)
    if expected_bytes and partial_path.stat().st_size != expected_bytes:
        raise DownloadError(
            f"size mismatch: got {partial_path.stat().st_size}, expected {expected_bytes}"
        )
    partial_path.replace(zip_path)
    if not is_valid_zip(zip_path):
        raise DownloadError("downloaded archive failed CRC check")
    extracted = _extract_text_member(zip_path, zip_path.parent)
    if extracted is None:
        raise DownloadError("no .TXT member found in archive")
    return extracted


def _describe(error: Exception) -> str:
    """An error as the download log records it: its type and its message."""
    return f"{type(error).__name__}: {error}"


def download_season(
    season: int,
    *,
    force: bool = False,
    policy: DownloadPolicy = DEFAULT_POLICY,
    session: requests.Session | None = None,
) -> DownloadResult:
    """Download and extract one season's game-log archive (skipped if already valid)."""
    ensure_dirs()
    zip_path, text_path = season_paths(season)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    url = GAMELOG_URL_TEMPLATE.format(season=season)

    if not force and is_valid_zip(zip_path) and text_path.exists():
        result = DownloadResult(
            timestamp=_now(), season=season, url=url, status="skipped",
            bytes=zip_path.stat().st_size, attempts=0, sha256=_sha256(zip_path),
            message="already present and valid",
        )  # fmt: skip
        logger.info("season %s: skipped (already present)", season)
        _append_log(result)
        return result

    http = session or requests.Session()
    download_errors = (requests.RequestException, OSError, zipfile.BadZipFile, ValueError)

    def fetch(attempt: int) -> tuple[Path, int]:
        logger.info(
            "season %s: downloading %s (attempt %d/%d)", season, url, attempt, policy.max_attempts
        )
        return _fetch_archive(http, url, zip_path, policy.timeout_seconds), attempt

    def log_failure(attempt: int, error: Exception, _wait: float) -> None:
        logger.warning("season %s attempt %d failed: %s", season, attempt, _describe(error))

    try:
        extracted, attempt = with_retries(
            fetch, policy.retry_policy(), download_errors, on_retry=log_failure
        )
    except download_errors as error:
        last_error = _describe(error)
        logger.warning("season %s attempt %d failed: %s", season, policy.max_attempts, last_error)
    else:
        result = DownloadResult(
            timestamp=_now(), season=season, url=url, status="downloaded",
            bytes=zip_path.stat().st_size, attempts=attempt, sha256=_sha256(zip_path),
            message=f"extracted {extracted.name}",
        )  # fmt: skip
        logger.info(
            "season %s: downloaded %d bytes, extracted %s", season, result.bytes, extracted.name
        )
        _append_log(result)
        return result

    result = DownloadResult(
        timestamp=_now(), season=season, url=url, status="failed", bytes=0,
        attempts=policy.max_attempts, sha256="", message=last_error,
    )  # fmt: skip
    _append_log(result)
    _append_error(f"season={season}", last_error)
    logger.error("season %s: FAILED after %d attempts: %s", season, policy.max_attempts, last_error)
    return result


def download_all(
    seasons: tuple[int, ...] = SEASONS, *, force: bool = False
) -> list[DownloadResult]:
    """Download every requested season and return the per-season results."""
    ensure_dirs()
    session = requests.Session()
    results = [download_season(season, force=force, session=session) for season in seasons]
    available = sum(result.status in ("downloaded", "skipped") for result in results)
    logger.info("download complete: %d/%d seasons available", available, len(results))
    return results
