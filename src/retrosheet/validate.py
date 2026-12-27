"""Phase 3 — validate parsed Retrosheet games before matching.

In plain words: checks the downloaded game records for mistakes, such as a missing score or the same
game twice.

Hard errors (missing or duplicate game ids, unparseable dates, unknown teams) stop the
pipeline. Soft issues (duplicate game keys, missing scores, implausible game lengths,
incomplete seasons) are warnings. Results are rendered to ``validation_report.md``.
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import UTC, datetime
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.core.config import get_logger
from src.core.sql_helpers import table_exists
from src.core.teams import RETRO_TO_FULLNAME
from src.retrosheet.config import EXPECTED_GAMES, INCOMPLETE_SEASON_TOLERANCE, REPORTS_DIR

logger = get_logger("retrosheet.validate", timestamped=True)

PLAUSIBLE_OUTS: Final[tuple[int, int]] = (30, 200)
"""A nine-inning game has ~51-54 outs; extra innings go higher, but outside this is suspect."""


class IncompleteSeason(BaseModel):
    """A season with noticeably fewer games than expected."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games: int
    expected: int


class GameValidationStats(BaseModel):
    """Counts behind each validation check."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    total_games: int
    games_by_season: dict[int, int]
    missing_game_ids: int
    duplicate_game_ids: int
    """Distinct ids that appear more than once."""
    duplicate_games: int
    """Rows sharing (date, home, away, doubleheader)."""
    missing_dates: int
    missing_scores: int
    unknown_teams: int
    corrupt_records: int
    incomplete_seasons: dict[int, IncompleteSeason]


class SeasonsLostError(RuntimeError):
    """A load would drop seasons the warehouse already holds."""


def require_stored_seasons(
    connection: duckdb.DuckDBPyConnection, table: str, seasons: Collection[int]
) -> None:
    """Refuse to replace ``bronze.<table>`` with ``seasons`` when it holds others too.

    Raises:
        SeasonsLostError: If a stored season is not among ``seasons``.
    """
    if not table_exists(connection, "bronze", table):
        return
    stored = connection.execute(f"SELECT DISTINCT season FROM bronze.{table}").fetchall()
    lost = sorted({int(season) for (season,) in stored} - set(seasons))
    if lost:
        raise SeasonsLostError(
            f"bronze.{table} also holds seasons {lost}, which this run would drop: run it for "
            "every season (files already on disk are not downloaded again)"
        )


class ValidationResult(BaseModel):
    """Outcome of validating the games table, with the offending rows for inspection."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    passed: bool
    stats: GameValidationStats
    errors: list[str]
    warnings: list[str]
    problem_rows: dict[str, pd.DataFrame] = Field(default_factory=dict)


def _incomplete_seasons(games_by_season: dict[int, int]) -> dict[int, IncompleteSeason]:
    incomplete: dict[int, IncompleteSeason] = {}
    for season, game_count in games_by_season.items():
        expected = EXPECTED_GAMES.get(season)
        if expected and game_count < expected * (1 - INCOMPLETE_SEASON_TOLERANCE):
            incomplete[season] = IncompleteSeason(games=game_count, expected=expected)
    return incomplete


def validate_games(games: pd.DataFrame) -> ValidationResult:
    """Run every structural check on the games table."""
    errors: list[str] = []
    warnings: list[str] = []
    problem_rows: dict[str, pd.DataFrame] = {}
    game_ids = games["retrosheet_game_id"]

    missing_ids = games[game_ids.isna() | (game_ids == "")]
    if len(missing_ids):
        errors.append(f"{len(missing_ids)} rows have a missing retrosheet_game_id")

    duplicate_id_rows = games[game_ids.duplicated(keep=False)]
    duplicate_id_count = int(duplicate_id_rows["retrosheet_game_id"].nunique())
    problem_rows["duplicate_game_ids"] = duplicate_id_rows.sort_values("retrosheet_game_id")
    if len(duplicate_id_rows):
        errors.append(f"{duplicate_id_count} duplicate retrosheet_game_id values")

    game_key = ["game_date", "home_team", "away_team", "doubleheader"]
    duplicate_games = games[games.duplicated(game_key, keep=False)]
    problem_rows["duplicate_games"] = duplicate_games.sort_values(game_key)
    if len(duplicate_games):
        warnings.append(f"{len(duplicate_games)} rows share (date, home, away, doubleheader)")

    missing_dates = games[games["game_date"].isna()]
    if len(missing_dates):
        errors.append(f"{len(missing_dates)} rows have an unparseable game_date")

    missing_scores = games[games["home_score"].isna() | games["away_score"].isna()]
    problem_rows["missing_scores"] = missing_scores
    if len(missing_scores):
        warnings.append(f"{len(missing_scores)} rows have a missing score")

    known_codes = set(RETRO_TO_FULLNAME)
    unknown_teams = games[
        ~games["home_team"].isin(known_codes) | ~games["away_team"].isin(known_codes)
    ]
    problem_rows["unknown_teams"] = unknown_teams
    if len(unknown_teams):
        codes = sorted(
            (set(unknown_teams["home_team"]) | set(unknown_teams["away_team"])) - known_codes
        )
        errors.append(f"{len(unknown_teams)} rows have unknown team codes: {codes}")

    outs = games["length_outs"]
    fewest_outs, most_outs = PLAUSIBLE_OUTS
    corrupt = games[outs.notna() & ((outs < fewest_outs) | (outs > most_outs))]
    problem_rows["corrupt_records"] = corrupt
    if len(corrupt):
        warnings.append(f"{len(corrupt)} rows have implausible length_outs")

    season_sizes = games.groupby("season").size()
    games_by_season: dict[int, int] = dict(
        zip(season_sizes.index.astype(int).tolist(), season_sizes.tolist(), strict=True)
    )
    incomplete = _incomplete_seasons(games_by_season)
    if incomplete:
        warnings.append(
            f"incomplete seasons (>{int(INCOMPLETE_SEASON_TOLERANCE * 100)}% short): {sorted(incomplete)}"
        )

    stats = GameValidationStats(
        total_games=len(games),
        games_by_season=games_by_season,
        missing_game_ids=len(missing_ids),
        duplicate_game_ids=duplicate_id_count,
        duplicate_games=len(duplicate_games),
        missing_dates=len(missing_dates),
        missing_scores=len(missing_scores),
        unknown_teams=len(unknown_teams),
        corrupt_records=len(corrupt),
        incomplete_seasons=incomplete,
    )
    passed = not errors
    logger.info(
        "validation %s: %d errors, %d warnings",
        "PASSED" if passed else "FAILED",
        len(errors),
        len(warnings),
    )
    return ValidationResult(
        passed=passed, stats=stats, errors=errors, warnings=warnings, problem_rows=problem_rows
    )


def validation_report_markdown(result: ValidationResult) -> str:
    """Render the validation result as markdown."""
    stats = result.stats
    lines = [
        "# Retrosheet Validation Report",
        "",
        f"_Generated: {datetime.now(UTC).isoformat()}_",
        "",
        f"**Status:** {'✅ PASSED' if result.passed else '❌ FAILED'}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total games | {stats.total_games} |",
        f"| Missing game IDs | {stats.missing_game_ids} |",
        f"| Duplicate game IDs | {stats.duplicate_game_ids} |",
        f"| Duplicate games (date/home/away/DH) | {stats.duplicate_games} |",
        f"| Missing dates | {stats.missing_dates} |",
        f"| Missing scores | {stats.missing_scores} |",
        f"| Unknown teams | {stats.unknown_teams} |",
        f"| Corrupt records | {stats.corrupt_records} |",
        "",
        "## Games per season",
        "",
        "| Season | Games | Expected |",
        "|---|---|---|",
    ]
    for season in sorted(stats.games_by_season):
        expected = EXPECTED_GAMES.get(season, "—")
        lines.append(f"| {season} | {stats.games_by_season[season]} | {expected} |")
    lines += ["", "## Errors (hard-stop)", ""]
    lines += [f"- ❌ {error}" for error in result.errors] or ["- none"]
    lines += ["", "## Warnings", ""]
    lines += [f"- ⚠️ {warning}" for warning in result.warnings] or ["- none"]
    if stats.incomplete_seasons:
        lines += ["", "## Incomplete seasons", ""]
        for season, shortfall in sorted(stats.incomplete_seasons.items()):
            lines.append(f"- {season}: {shortfall.games} games (expected ~{shortfall.expected})")
    return "\n".join(lines) + "\n"


def render_validation_report(result: ValidationResult) -> str:
    """Write ``validation_report.md`` and return its markdown."""
    report = validation_report_markdown(result)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "validation_report.md").write_text(report)
    return report
