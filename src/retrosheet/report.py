"""Phase 6 — matching statistics and the matching report.

In plain words: reports how many games were matched between the two record keepers.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.retrosheet.config import REPORTS_DIR
from src.retrosheet.match import (
    CONFIDENCE_EXACT,
    MATCH_THRESHOLD,
    REVIEW_THRESHOLD,
    find_collisions,
)

logger = get_logger("retrosheet.report", timestamped=True)


class MatchingStats(BaseModel):
    """How the Retrosheet games resolved against the MLB games."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    total_retrosheet_games: int
    matched_games: int
    exact_matches: int
    high_confidence_matches: int
    manual_review: int
    unmatched_in_mlb_era: int
    no_mlb_data: int
    duplicate_matches: int
    potential_collisions: int
    games_by_status: dict[str, int]
    matched_games_by_season: dict[int, int]


def _count(mask: pd.Series[bool]) -> int:
    return int(mask.sum())


def matching_stats(crosswalk: pd.DataFrame) -> MatchingStats:
    """Compute :class:`MatchingStats` from the crosswalk."""
    confidence = crosswalk["confidence_score"]
    status = crosswalk["validation_status"]
    matched = crosswalk[crosswalk["mlb_gamepk"].notna()]
    status_counts = status.value_counts()
    season_counts = matched.groupby("season").size() if len(matched) else pd.Series(dtype="int64")
    return MatchingStats(
        total_retrosheet_games=len(crosswalk),
        matched_games=_count(confidence >= MATCH_THRESHOLD),
        exact_matches=_count(confidence == CONFIDENCE_EXACT),
        high_confidence_matches=_count(
            (confidence >= MATCH_THRESHOLD) & (confidence < CONFIDENCE_EXACT)
        ),
        manual_review=_count((confidence >= REVIEW_THRESHOLD) & (confidence < MATCH_THRESHOLD)),
        unmatched_in_mlb_era=_count(status == "unmatched"),
        no_mlb_data=_count(status == "no_mlb_data"),
        duplicate_matches=_count(matched["mlb_gamepk"].duplicated(keep=False)),
        potential_collisions=int(find_collisions(crosswalk)["mlb_gamepk"].nunique()),
        games_by_status=dict(
            zip(status_counts.index.astype(str).tolist(), status_counts.tolist(), strict=True)
        ),
        matched_games_by_season=dict(
            zip(season_counts.index.astype(int).tolist(), season_counts.tolist(), strict=True)
        ),
    )


def matching_report_markdown(stats: MatchingStats) -> str:
    """Render :class:`MatchingStats` as the matching report markdown."""
    lines = [
        "# Retrosheet ↔ MLB Matching Report",
        "",
        f"_Generated: {datetime.now(UTC).isoformat()}_",
        "",
        "## Totals",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Retrosheet games | {stats.total_retrosheet_games} |",
        f"| Matched (confidence ≥ {MATCH_THRESHOLD}) | {stats.matched_games} |",
        f"| Exact matches (100) | {stats.exact_matches} |",
        f"| High-confidence (90–99) | {stats.high_confidence_matches} |",
        f"| Manual review ({REVIEW_THRESHOLD}–{MATCH_THRESHOLD - 1}) | {stats.manual_review} |",
        f"| Unmatched (in MLB seasons) | {stats.unmatched_in_mlb_era} |",
        f"| No MLB data (season not in DB) | {stats.no_mlb_data} |",
        f"| Duplicate matches | {stats.duplicate_matches} |",
        f"| Potential collisions | {stats.potential_collisions} |",
        "",
        "## By validation status",
        "",
        "| Status | Games |",
        "|---|---|",
    ]
    for status, games in sorted(stats.games_by_status.items(), key=lambda item: -item[1]):
        lines.append(f"| {status} | {games} |")
    if stats.matched_games_by_season:
        lines += ["", "## Matched games per season", "", "| Season | Matched |", "|---|---|"]
        for season in sorted(stats.matched_games_by_season):
            lines.append(f"| {season} | {stats.matched_games_by_season[season]} |")
    lines += [
        "",
        "## Notes",
        "",
        "- Matching key: park-local date + home code + away code + doubleheader number, "
        "validated by final score and winning team.",
        "- MLB games come from silver.games; Retrosheet games in seasons without MLB games are "
        "labelled `no_mlb_data` (no counterpart to match, not a failure).",
        "- Start time / venue / innings are not present on the MLB side, so they are not "
        "used as validation fields.",
    ]
    return "\n".join(lines) + "\n"


def render_matching_report(crosswalk: pd.DataFrame) -> str:
    """Write ``matching_report.md`` and return its markdown."""
    stats = matching_stats(crosswalk)
    report = matching_report_markdown(stats)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "matching_report.md").write_text(report)
    logger.info(
        "matching report: %d matched / %d total", stats.matched_games, stats.total_retrosheet_games
    )
    return report
