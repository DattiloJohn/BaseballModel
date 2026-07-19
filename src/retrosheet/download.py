"""Phase 1 — download Retrosheet game-log archives.

Idempotent and restartable: a season is skipped when its zip already exists, is a
valid archive, and has been extracted. Corrupt or missing archives are (re)fetched
with retry + exponential backoff. Every attempt is appended to ``download_log.csv``
and failures also to ``error_log.csv``.
"""
from __future__ import annotations

import hashlib
import time
import zipfile
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from .config import (
    GAMELOG_URL_TEMPLATE, RAW_DIR, PROCESSED_DIR, SEASONS,
    ensure_dirs, get_logger,
)

logger = get_logger("retrosheet.download")

DOWNLOAD_LOG = PROCESSED_DIR / "download_log.csv"
ERROR_LOG = PROCESSED_DIR / "error_log.csv"


@dataclass
class DownloadResult:
    """One row of the download log."""
    timestamp: str
    season: int
    url: str
    status: str            # downloaded | skipped | failed
    bytes: int
    attempts: int
    sha256: str
    message: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_zip(path: Path) -> bool:
    """True if the file is a readable zip whose CRCs check out."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            return zf.testzip() is None
    except zipfile.BadZipFile:
        return False


def _extract_txt(zip_path: Path, dest_dir: Path) -> Path | None:
    """Extract the GL*.TXT member; return its path (or None)."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.upper().endswith(".TXT")]
        if not members:
            return None
        zf.extractall(dest_dir)
        return dest_dir / members[0]


def season_paths(season: int) -> tuple[Path, Path]:
    """Return (zip_path, extracted_txt_path) for a season."""
    season_dir = RAW_DIR / str(season)
    return season_dir / f"gl{season}.zip", season_dir / f"GL{season}.TXT"


def _append_log(result: DownloadResult) -> None:
    df = pd.DataFrame([asdict(result)])
    header = not DOWNLOAD_LOG.exists()
    df.to_csv(DOWNLOAD_LOG, mode="a", header=header, index=False)


def _append_error(context: str, message: str) -> None:
    row = pd.DataFrame([{"timestamp": _now(), "phase": "download",
                         "context": context, "error": message}])
    header = not ERROR_LOG.exists()
    row.to_csv(ERROR_LOG, mode="a", header=header, index=False)


def download_season(season: int, *, force: bool = False, max_retries: int = 4,
                    backoff: float = 3.0, timeout: int = 60,
                    session: requests.Session | None = None) -> DownloadResult:
    """Download and extract one season's game-log archive.

    Skips work when a valid zip is already extracted (unless ``force``).
    """
    ensure_dirs()
    zip_path, txt_path = season_paths(season)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    url = GAMELOG_URL_TEMPLATE.format(season=season)

    if not force and _is_valid_zip(zip_path) and txt_path.exists():
        result = DownloadResult(_now(), season, url, "skipped", zip_path.stat().st_size,
                                0, _sha256(zip_path), "already present and valid")
        logger.info("season %s: skipped (already present)", season)
        _append_log(result)
        return result

    sess = session or requests.Session()
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("season %s: downloading %s (attempt %d/%d)", season, url, attempt, max_retries)
            resp = sess.get(url, timeout=timeout, stream=True)
            resp.raise_for_status()
            expected = int(resp.headers.get("Content-Length", 0))
            tmp = zip_path.with_suffix(".zip.part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    fh.write(chunk)
            if expected and tmp.stat().st_size != expected:
                raise IOError(f"size mismatch: got {tmp.stat().st_size}, expected {expected}")
            tmp.replace(zip_path)

            if not _is_valid_zip(zip_path):
                raise zipfile.BadZipFile("downloaded archive failed CRC check")
            extracted = _extract_txt(zip_path, zip_path.parent)
            if extracted is None:
                raise IOError("no .TXT member found in archive")

            result = DownloadResult(_now(), season, url, "downloaded", zip_path.stat().st_size,
                                    attempt, _sha256(zip_path), f"extracted {extracted.name}")
            logger.info("season %s: downloaded %d bytes, extracted %s",
                        season, result.bytes, extracted.name)
            _append_log(result)
            return result
        except Exception as exc:  # noqa: BLE001 - retry on any transport/IO error
            last_err = f"{type(exc).__name__}: {exc}"
            logger.warning("season %s attempt %d failed: %s", season, attempt, last_err)
            if attempt < max_retries:
                time.sleep(backoff * attempt)

    result = DownloadResult(_now(), season, url, "failed", 0, max_retries, "", last_err)
    _append_log(result)
    _append_error(f"season={season}", last_err)
    logger.error("season %s: FAILED after %d attempts: %s", season, max_retries, last_err)
    return result


def download_all(seasons: tuple[int, ...] = SEASONS, *, force: bool = False
                 ) -> list[DownloadResult]:
    """Download every requested season; returns per-season results."""
    ensure_dirs()
    session = requests.Session()
    results = [download_season(s, force=force, session=session) for s in seasons]
    n_ok = sum(r.status in ("downloaded", "skipped") for r in results)
    logger.info("download complete: %d/%d seasons available", n_ok, len(results))
    return results
