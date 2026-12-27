"""Orchestrator — run the Retrosheet game-log ETL and the MLB crosswalk.

In plain words: runs every Retrosheet step in the right order.

Restartable and idempotent: downloads skip valid archives; parsing, validation and
matching are pure functions of the raw files; every run overwrites the derived
parquet, CSV and report deliverables, so it must cover every season ``bronze.retro_games``
holds (``--seasons`` is for a warehouse without them). Load them with ``python -m src.warehouse.warehouse``.

CLI:
    python -m src.retrosheet.pipeline               # all seasons
    python -m src.retrosheet.pipeline --skip-download
    python -m src.retrosheet.pipeline --force
    python -m src.retrosheet.pipeline --from-warehouse  # crosswalk only, from bronze.retro_games
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.retrosheet import download, match, parse, report, validate
from src.retrosheet.config import PROCESSED_DIR, SEASONS, ensure_dirs
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import require_stored_seasons

logger = get_logger("retrosheet.pipeline", timestamped=True)

EXIT_VALIDATION_FAILED: Final[int] = 2
EXIT_ERROR: Final[int] = 1


class ValidationFailedError(RuntimeError):
    """Raised to stop the pipeline when Phase-3 validation fails."""


class PipelineSummary(BaseModel):
    """What a pipeline run produced."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    seasons: list[int]
    validation_passed: bool
    games: int
    matched: int
    exact: int
    manual_review: int
    no_mlb_data: int
    collisions: int
    elapsed_seconds: float


def _ensure_error_log() -> None:
    """Guarantee ``error_log.csv`` exists (headers only) so the deliverable set is complete."""
    path = PROCESSED_DIR / "error_log.csv"
    if not path.exists():
        pd.DataFrame(columns=["timestamp", "phase", "context", "error"]).to_csv(path, index=False)


def _download(seasons: tuple[int, ...], force: bool) -> None:
    results = download.download_all(seasons, force=force)
    failed = [result.season for result in results if result.status == "failed"]
    if failed:
        raise RuntimeError(f"downloads failed for seasons {failed}; see error_log.csv")


def _validate(games: pd.DataFrame, stop_on_failure: bool) -> validate.ValidationResult:
    result = validate.validate_games(games)
    validate.render_validation_report(result)
    for warning in result.warnings:
        logger.warning("validation: %s", warning)
    if not result.passed:
        for error in result.errors:
            logger.error("validation: %s", error)
        if stop_on_failure:
            raise ValidationFailedError(
                f"{len(result.errors)} validation error(s); see validation_report.md"
            )
    return result


def write_crosswalk(crosswalk: pd.DataFrame) -> None:
    """Write the crosswalk (parquet + CSV) and the manual-review queue."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    crosswalk.to_parquet(PROCESSED_DIR / "game_crosswalk.parquet", index=False)
    crosswalk.to_csv(PROCESSED_DIR / "game_crosswalk.csv", index=False)
    # the actionable rows: low-confidence matches and MLB-era games with no counterpart
    review = crosswalk[crosswalk["validation_status"].isin(["manual_review", "unmatched"])]
    review.to_csv(PROCESSED_DIR / "manual_review.csv", index=False)
    logger.info("wrote crosswalk (%d rows), manual_review (%d rows)", len(crosswalk), len(review))


def games_from_warehouse(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """``bronze.retro_games`` with the column types :func:`parse.parse_all` produces.

    DuckDB returns the dates as timestamps and the counts as plain integers; the matcher
    joins on Python dates and nullable integers.
    """
    games = connection.execute("SELECT * FROM bronze.retro_games").df()
    games["game_date"] = pd.to_datetime(games["game_date"]).dt.date
    for column in ("doubleheader", "home_score", "away_score"):
        games[column] = games[column].astype("Int64")
    return games


def rebuild_crosswalk_from_warehouse() -> pd.DataFrame:
    """Re-match the stored Retrosheet games to ``silver.games`` and write the crosswalk.

    For when the raw game logs are no longer on disk: ``bronze.retro_games`` holds every
    parsed game. Load the result with ``python -m src.warehouse.warehouse --layers silver``.
    """
    with connect(read_only=True) as connection:
        retro_games = games_from_warehouse(connection)
        mlb_games = match.load_mlb_games(connection)
    crosswalk = match.build_crosswalk(retro_games, mlb_games)
    write_crosswalk(crosswalk)
    return crosswalk


def run_pipeline(
    seasons: tuple[int, ...] = SEASONS,
    *,
    force_download: bool = False,
    skip_download: bool = False,
    stop_on_validation_fail: bool = True,
) -> PipelineSummary:
    """Download, parse, validate, match and report.

    Raises:
        RuntimeError: If any season fails to download, or the warehouse holds a season that is
            not in ``seasons`` (:class:`~src.warehouse.warehouse_meta.SeasonsLostError`).
        ValidationFailedError: If validation fails and ``stop_on_validation_fail``.
    """
    ensure_dirs()
    started_at = datetime.now(UTC)
    logger.info("pipeline start | seasons=%s", list(seasons))
    with connect(read_only=True) as connection:
        require_stored_seasons(connection, "retro_games", seasons)
    if skip_download:
        logger.info("skipping download (using existing raw files)")
    else:
        _download(seasons, force_download)

    tables = parse.parse_all(seasons)
    validation = _validate(tables["games"], stop_on_validation_fail)
    parse.write_tables(tables)

    crosswalk = match.build_crosswalk(tables["games"], match.load_mlb_games())
    write_crosswalk(crosswalk)
    report.render_matching_report(crosswalk)
    stats = report.matching_stats(crosswalk)
    _ensure_error_log()

    elapsed = (datetime.now(UTC) - started_at).total_seconds()
    summary = PipelineSummary(
        seasons=list(seasons),
        validation_passed=validation.passed,
        games=validation.stats.total_games,
        matched=stats.matched_games,
        exact=stats.exact_matches,
        manual_review=stats.manual_review,
        no_mlb_data=stats.no_mlb_data,
        collisions=stats.potential_collisions,
        elapsed_seconds=round(elapsed, 1),
    )
    logger.info("pipeline done in %.1fs | %s", elapsed, summary.model_dump())
    return summary


def resolve_seasons(requested: list[int] | None) -> tuple[int, ...]:
    """All seasons when none are given; ``START END`` expands to a range; otherwise as listed."""
    if not requested:
        return SEASONS
    if len(requested) == 2 and requested[0] <= requested[1]:
        return tuple(range(requested[0], requested[1] + 1))
    return tuple(requested)


def main(argv: list[str] | None = None) -> int:
    """Run the Retrosheet game-log ETL and rebuild the MLB crosswalk."""
    parser = argparse.ArgumentParser(description="Retrosheet ETL + MLB gamePk crosswalk")
    parser.add_argument(
        "--seasons", nargs="*", type=int, default=None,
        help="explicit season list or a 2-value START END range",
    )  # fmt: skip
    parser.add_argument("--force", action="store_true", help="force re-download")
    parser.add_argument("--skip-download", action="store_true", help="use existing raw files")
    parser.add_argument("--no-stop", action="store_true", help="continue even if validation fails")
    parser.add_argument(
        "--from-warehouse",
        action="store_true",
        help="rebuild only the crosswalk, from bronze.retro_games (no raw files needed)",
    )
    arguments = parser.parse_args(argv)
    if arguments.from_warehouse:
        crosswalk = rebuild_crosswalk_from_warehouse()
        print(crosswalk["validation_status"].value_counts().to_string())
        return 0
    try:
        summary = run_pipeline(
            resolve_seasons(arguments.seasons),
            force_download=arguments.force,
            skip_download=arguments.skip_download,
            stop_on_validation_fail=not arguments.no_stop,
        )
    except ValidationFailedError as error:
        logger.error("PIPELINE STOPPED: %s", error)
        return EXIT_VALIDATION_FAILED
    except (RuntimeError, OSError) as error:
        logger.error("PIPELINE ERROR: %s", error)
        return EXIT_ERROR
    print("\n=== PIPELINE SUMMARY ===")
    for name, value in summary.model_dump().items():
        print(f"  {name}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
