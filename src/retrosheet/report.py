"""Phase 6 — matching report generation."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from .config import REPORTS_DIR, get_logger
from .match import MATCH_THRESHOLD, REVIEW_THRESHOLD, CONF_EXACT, find_collisions

logger = get_logger("retrosheet.report")


def matching_stats(crosswalk: pd.DataFrame) -> dict:
    """Compute Phase-6 matching statistics from the crosswalk."""
    conf = crosswalk["confidence_score"]
    matched = crosswalk[crosswalk["mlb_gamepk"].notna()]
    collisions = find_collisions(crosswalk)
    dup_matches = matched[matched["mlb_gamepk"].duplicated(keep=False)]
    return {
        "total_retrosheet_games": int(len(crosswalk)),
        "matched_games": int((conf >= MATCH_THRESHOLD).sum()),
        "exact_matches": int((conf == CONF_EXACT).sum()),
        "high_confidence_matches": int(((conf >= MATCH_THRESHOLD) & (conf < CONF_EXACT)).sum()),
        "manual_review": int(((conf >= REVIEW_THRESHOLD) & (conf < MATCH_THRESHOLD)).sum()),
        "unmatched_in_mlb_era": int((crosswalk["validation_status"] == "unmatched").sum()),
        "no_mlb_data": int((crosswalk["validation_status"] == "no_mlb_data").sum()),
        "duplicate_matches": int(len(dup_matches)),
        "potential_collisions": int(collisions["mlb_gamepk"].nunique()),
        "by_status": crosswalk["validation_status"].value_counts().to_dict(),
        "by_season_matched": (
            matched.groupby("season").size().to_dict() if len(matched) else {}
        ),
    }


def render_matching_report(crosswalk: pd.DataFrame) -> str:
    """Render matching_report.md from the crosswalk."""
    s = matching_stats(crosswalk)
    lines = [
        "# Retrosheet ↔ MLB Matching Report",
        "",
        f"_Generated: {datetime.now(timezone.utc).isoformat()}_",
        "",
        "## Totals",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Retrosheet games | {s['total_retrosheet_games']} |",
        f"| Matched (confidence ≥ {MATCH_THRESHOLD}) | {s['matched_games']} |",
        f"| Exact matches (100) | {s['exact_matches']} |",
        f"| High-confidence (90–99) | {s['high_confidence_matches']} |",
        f"| Manual review ({REVIEW_THRESHOLD}–{MATCH_THRESHOLD - 1}) | {s['manual_review']} |",
        f"| Unmatched (in MLB seasons) | {s['unmatched_in_mlb_era']} |",
        f"| No MLB data (season not in DB) | {s['no_mlb_data']} |",
        f"| Duplicate matches | {s['duplicate_matches']} |",
        f"| Potential collisions | {s['potential_collisions']} |",
        "",
        "## By validation status",
        "",
        "| Status | Games |",
        "|---|---|",
    ]
    for status, n in sorted(s["by_status"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {status} | {n} |")

    if s["by_season_matched"]:
        lines += ["", "## Matched games per season", "",
                  "| Season | Matched |", "|---|---|"]
        for season in sorted(s["by_season_matched"]):
            lines.append(f"| {season} | {s['by_season_matched'][season]} |")

    lines += [
        "", "## Notes", "",
        "- Matching key: park-local date + home code + away code + doubleheader number, "
        "validated by final score and winning team.",
        "- MLB database covers 2021–2024 only; Retrosheet 2015–2020 and 2025 games are "
        "labelled `no_mlb_data` (no counterpart to match, not a failure).",
        "- Start time / venue / innings are not present on the MLB side, so they are not "
        "used as validation fields.",
    ]
    report = "\n".join(lines) + "\n"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "matching_report.md").write_text(report)
    logger.info("matching report: %d matched / %d total",
                s["matched_games"], s["total_retrosheet_games"])
    return report
