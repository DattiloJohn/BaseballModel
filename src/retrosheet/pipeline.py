"""Orchestrator — run the full Retrosheet ETL + crosswalk pipeline.

Restartable and idempotent: downloads skip valid archives, parsing/validation/
matching are pure functions of the raw files, and every run overwrites the
derived parquet/csv/report deliverables deterministically.

CLI:
    python -m src.retrosheet.pipeline               # all seasons
    python -m src.retrosheet.pipeline --seasons 2021 2024
    python -m src.retrosheet.pipeline --skip-download
    python -m src.retrosheet.pipeline --force
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

import pandas as pd

from . import download, parse, validate, match, report
from .config import PROCESSED_DIR, SEASONS, ensure_dirs, get_logger

logger = get_logger("retrosheet.pipeline")


def _ensure_error_log() -> None:
    """Guarantee error_log.csv exists (empty with headers) as a Phase-7 deliverable."""
    path = PROCESSED_DIR / "error_log.csv"
    if not path.exists():
        pd.DataFrame(columns=["timestamp", "phase", "context", "error"]).to_csv(path, index=False)


class ValidationFailed(RuntimeError):
    """Raised to hard-stop the pipeline when Phase-3 validation fails."""


def run_pipeline(seasons: tuple[int, ...] = SEASONS, *, force_download: bool = False,
                 skip_download: bool = False, stop_on_validation_fail: bool = True) -> dict:
    """Execute Phases 1–7 and return a run summary dict."""
    ensure_dirs()
    started = datetime.now(timezone.utc)
    logger.info("pipeline start | seasons=%s", list(seasons))

    # Phase 1 — download
    if not skip_download:
        dl = download.download_all(seasons, force=force_download)
        failed = [r.season for r in dl if r.status == "failed"]
        if failed:
            raise RuntimeError(f"downloads failed for seasons {failed}; see error_log.csv")
    else:
        logger.info("skipping download (using existing raw files)")

    # Phase 2 — parse
    tables = parse.parse_all(seasons)
    parse.write_tables(tables)

    # Phase 3 — validate (hard-stop on failure)
    vresult = validate.validate_games(tables["games"])
    validate.render_validation_report(vresult)
    for w in vresult.warnings:
        logger.warning("validation: %s", w)
    if not vresult.passed:
        for e in vresult.errors:
            logger.error("validation: %s", e)
        if stop_on_validation_fail:
            raise ValidationFailed(
                f"{len(vresult.errors)} validation error(s); see validation_report.md")

    # Phase 4/5 — match + crosswalk
    mlb = match.load_mlb_games()
    crosswalk = match.build_crosswalk(tables["games"], mlb)
    _write_crosswalk(crosswalk)

    # Phase 6 — reports
    report.render_matching_report(crosswalk)
    mstats = report.matching_stats(crosswalk)
    _ensure_error_log()

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    summary = {
        "seasons": list(seasons),
        "validation_passed": vresult.passed,
        "games": vresult.stats.get("total_games", 0),
        "matched": mstats["matched_games"],
        "exact": mstats["exact_matches"],
        "manual_review": mstats["manual_review"],
        "no_mlb_data": mstats["no_mlb_data"],
        "collisions": mstats["potential_collisions"],
        "elapsed_seconds": round(elapsed, 1),
    }
    logger.info("pipeline done in %.1fs | %s", elapsed, summary)
    return summary


def _write_crosswalk(crosswalk: pd.DataFrame) -> None:
    """Write the Phase-5/7 crosswalk deliverables."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    crosswalk.to_parquet(PROCESSED_DIR / "game_crosswalk.parquet", index=False)
    crosswalk.to_csv(PROCESSED_DIR / "game_crosswalk.csv", index=False)
    # Manual-review queue: low-confidence matches AND in-MLB-era games that found
    # no counterpart (the actionable ones — 2015-2020/2025 have no MLB data).
    review = crosswalk[
        (crosswalk["validation_status"] == "manual_review")
        | (crosswalk["validation_status"] == "unmatched")
    ]
    review.to_csv(PROCESSED_DIR / "manual_review.csv", index=False)
    logger.info("wrote crosswalk (%d rows), manual_review (%d rows)",
                len(crosswalk), len(review))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Retrosheet ETL + MLB gamePk crosswalk")
    p.add_argument("--seasons", nargs="*", type=int, default=None,
                   help="explicit season list or a 2-value START END range")
    p.add_argument("--force", action="store_true", help="force re-download")
    p.add_argument("--skip-download", action="store_true", help="use existing raw files")
    p.add_argument("--no-stop", action="store_true",
                   help="continue even if validation fails")
    return p.parse_args(argv)


def _resolve_seasons(arg: list[int] | None) -> tuple[int, ...]:
    if not arg:
        return SEASONS
    if len(arg) == 2 and arg[0] <= arg[1]:
        return tuple(range(arg[0], arg[1] + 1))
    return tuple(arg)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    seasons = _resolve_seasons(args.seasons)
    try:
        summary = run_pipeline(
            seasons, force_download=args.force, skip_download=args.skip_download,
            stop_on_validation_fail=not args.no_stop,
        )
    except ValidationFailed as exc:
        logger.error("PIPELINE STOPPED: %s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001
        logger.error("PIPELINE ERROR: %s", exc)
        return 1
    print("\n=== PIPELINE SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
