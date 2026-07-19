"""Phase 3 — validate parsed Retrosheet data before matching.

Hard errors (duplicate/missing game ids, missing dates, unknown teams) stop the
pipeline. Soft issues (incomplete seasons, missing scores) are reported as
warnings. Results are rendered to ``validation_report.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from .config import (
    RETRO_TO_FULLNAME, EXPECTED_GAMES, INCOMPLETE_SEASON_TOLERANCE,
    REPORTS_DIR, get_logger,
)

logger = get_logger("retrosheet.validate")


@dataclass
class ValidationResult:
    """Outcome of validating the games table."""
    passed: bool
    stats: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)


def validate_games(games: pd.DataFrame) -> ValidationResult:
    """Run all structural checks on the games table."""
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict = {}
    tables: dict[str, pd.DataFrame] = {}

    stats["total_games"] = int(len(games))
    stats["by_season"] = games.groupby("season").size().to_dict()

    # Missing game ids
    missing_id = games[games["retrosheet_game_id"].isna() | (games["retrosheet_game_id"] == "")]
    stats["missing_game_ids"] = int(len(missing_id))
    if len(missing_id):
        errors.append(f"{len(missing_id)} rows have a missing retrosheet_game_id")

    # Duplicate game ids
    dup_id_mask = games["retrosheet_game_id"].duplicated(keep=False)
    dup_ids = games[dup_id_mask]
    stats["duplicate_game_ids"] = int(dup_ids["retrosheet_game_id"].nunique())
    tables["duplicate_game_ids"] = dup_ids.sort_values("retrosheet_game_id")
    if len(dup_ids):
        errors.append(f"{dup_ids['retrosheet_game_id'].nunique()} duplicate retrosheet_game_id values")

    # Duplicate games (same date/home/away/dh)
    key = ["game_date", "home_team", "away_team", "doubleheader"]
    dup_games = games[games.duplicated(key, keep=False)]
    stats["duplicate_games"] = int(len(dup_games))
    tables["duplicate_games"] = dup_games.sort_values(key)
    if len(dup_games):
        warnings.append(f"{len(dup_games)} rows share (date, home, away, doubleheader)")

    # Missing dates
    missing_date = games[games["game_date"].isna()]
    stats["missing_dates"] = int(len(missing_date))
    if len(missing_date):
        errors.append(f"{len(missing_date)} rows have an unparseable game_date")

    # Missing scores
    missing_score = games[games["home_score"].isna() | games["away_score"].isna()]
    stats["missing_scores"] = int(len(missing_score))
    tables["missing_scores"] = missing_score
    if len(missing_score):
        warnings.append(f"{len(missing_score)} rows have a missing score")

    # Missing / unknown teams
    known = set(RETRO_TO_FULLNAME)
    bad_team = games[~games["home_team"].isin(known) | ~games["away_team"].isin(known)]
    stats["unknown_teams"] = int(len(bad_team))
    tables["unknown_teams"] = bad_team
    if len(bad_team):
        codes = sorted((set(bad_team["home_team"]) | set(bad_team["away_team"])) - known)
        errors.append(f"{len(bad_team)} rows have unknown team codes: {codes}")

    # Corrupt records: implausible length_outs (a 9-inning game ~ 51-54 outs;
    # extras go higher, but < 30 or absurdly high is suspect).
    outs = games["length_outs"]
    corrupt = games[outs.notna() & ((outs < 30) | (outs > 200))]
    stats["corrupt_records"] = int(len(corrupt))
    tables["corrupt_records"] = corrupt
    if len(corrupt):
        warnings.append(f"{len(corrupt)} rows have implausible length_outs")

    # Incomplete seasons
    incomplete = {}
    for season, n in stats["by_season"].items():
        expected = EXPECTED_GAMES.get(int(season))
        if expected and n < expected * (1 - INCOMPLETE_SEASON_TOLERANCE):
            incomplete[int(season)] = {"games": int(n), "expected": expected}
    stats["incomplete_seasons"] = incomplete
    if incomplete:
        warnings.append(f"incomplete seasons (>{int(INCOMPLETE_SEASON_TOLERANCE*100)}% short): "
                        f"{sorted(incomplete)}")

    passed = not errors
    logger.info("validation %s: %d errors, %d warnings",
                "PASSED" if passed else "FAILED", len(errors), len(warnings))
    return ValidationResult(passed=passed, stats=stats, errors=errors,
                            warnings=warnings, tables=tables)


def render_validation_report(result: ValidationResult) -> str:
    """Render the validation result as markdown and write validation_report.md."""
    s = result.stats
    lines = [
        "# Retrosheet Validation Report",
        "",
        f"_Generated: {datetime.now(timezone.utc).isoformat()}_",
        "",
        f"**Status:** {'✅ PASSED' if result.passed else '❌ FAILED'}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total games | {s.get('total_games', 0)} |",
        f"| Missing game IDs | {s.get('missing_game_ids', 0)} |",
        f"| Duplicate game IDs | {s.get('duplicate_game_ids', 0)} |",
        f"| Duplicate games (date/home/away/DH) | {s.get('duplicate_games', 0)} |",
        f"| Missing dates | {s.get('missing_dates', 0)} |",
        f"| Missing scores | {s.get('missing_scores', 0)} |",
        f"| Unknown teams | {s.get('unknown_teams', 0)} |",
        f"| Corrupt records | {s.get('corrupt_records', 0)} |",
        "",
        "## Games per season",
        "",
        "| Season | Games | Expected |",
        "|---|---|---|",
    ]
    for season in sorted(s.get("by_season", {})):
        n = s["by_season"][season]
        exp = EXPECTED_GAMES.get(int(season), "—")
        lines.append(f"| {season} | {n} | {exp} |")

    lines += ["", "## Errors (hard-stop)", ""]
    lines += [f"- ❌ {e}" for e in result.errors] or ["- none"]
    lines += ["", "## Warnings", ""]
    lines += [f"- ⚠️ {w}" for w in result.warnings] or ["- none"]

    if s.get("incomplete_seasons"):
        lines += ["", "## Incomplete seasons", ""]
        for season, info in sorted(s["incomplete_seasons"].items()):
            lines.append(f"- {season}: {info['games']} games (expected ~{info['expected']})")

    report = "\n".join(lines) + "\n"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "validation_report.md").write_text(report)
    return report
