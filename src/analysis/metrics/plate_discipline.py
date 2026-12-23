"""Plate-discipline metrics: swing decisions and contact, for any grouping.

In plain words: measures how well hitters choose which pitches to swing at.

Rates are per pitch or per swing exactly as in :mod:`src.analysis.stat_stability`. The same
function gives a hitter's chase rate, a pitcher's induced chase rate (group by ``pitcher``), a
split by count, pitch type, pitcher hand or zone, and the league row to compare against.
"""

from __future__ import annotations

from typing import Final

import pandas as pd

from src.analysis.analytics_schemas import MetricInfo, metric_table, require_columns
from src.analysis.metrics.pitch_flags import FLAG_COLUMNS, PITCHING_COUNT_COLUMNS, VALUE_COLUMNS
from src.core.functions import safe_ratio


def with_count(pitches: pd.DataFrame) -> pd.DataFrame:
    """Copy with a ``count`` column such as ``"1-2"`` (balls-strikes)."""
    require_columns(pitches, ["balls", "strikes"], "with_count")
    out = pitches.copy()
    out["count"] = (
        out["balls"].astype("Int64").astype(str) + "-" + out["strikes"].astype("Int64").astype(str)
    )
    return out


def discipline_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """Plate-discipline rates from summed ``counts`` (:func:`src.analysis.metrics.hitting.group_counts`).

    Columns: ``pitches``, ``swing_pct``, ``zone_swing_pct``, ``chase_pct``, ``whiff_pct`` (per
    swing), ``swstr_pct`` (per pitch), ``contact_pct``, ``zone_contact_pct``,
    ``out_zone_contact_pct``, ``csw_pct``, ``called_strike_pct`` (per take), ``zone_pct``,
    ``first_pitch_swing_pct``, ``first_pitch_strike_pct`` and ``two_strike_whiff_pct``.
    """
    require_columns(counts, ["pitch", "swing", "chase", "zone_swing"], "discipline_rates")
    c = counts
    keys = [
        column
        for column in c.columns
        if column not in {*FLAG_COLUMNS, *VALUE_COLUMNS, *PITCHING_COUNT_COLUMNS}
    ]
    out = c[keys].copy()
    out["pitches"] = c["pitch"]
    out["swing_pct"] = safe_ratio(c["swing"], c["pitch"])
    out["zone_swing_pct"] = safe_ratio(c["zone_swing"], c["in_zone"])
    out["chase_pct"] = safe_ratio(c["chase"], c["out_zone"])
    out["whiff_pct"] = safe_ratio(c["whiff"], c["swing"])
    out["swstr_pct"] = safe_ratio(c["whiff"], c["pitch"])
    out["contact_pct"] = safe_ratio(c["contact"], c["swing"])
    out["zone_contact_pct"] = safe_ratio(c["zone_contact"], c["zone_swing"])
    out["out_zone_contact_pct"] = safe_ratio(c["out_zone_contact"], c["chase"])
    out["csw_pct"] = safe_ratio(c["csw"], c["pitch"])
    out["called_strike_pct"] = safe_ratio(c["called_strike"], c["taken"])
    out["zone_pct"] = safe_ratio(c["in_zone"], c["zone_known"])
    out["first_pitch_swing_pct"] = safe_ratio(c["first_pitch_swing"], c["first_pitch"])
    out["first_pitch_strike_pct"] = safe_ratio(c["first_pitch_strike"], c["first_pitch"])
    out["two_strike_whiff_pct"] = safe_ratio(c["two_strike_whiff"], c["two_strike_pitch"])
    return out


DISCIPLINE_METRICS: Final[tuple[MetricInfo, ...]] = metric_table(
    [
        ("swing_pct", "Swing%", "official", "Swings per pitch (Savant swing set)."),
        ("zone_swing_pct", "Z-Swing%", "official", "Swings per pitch in the zone (zones 1-9)."),
        ("chase_pct", "Chase% (O-Swing%)", "official", "Swings per pitch outside the zone (11-14)."),
        ("whiff_pct", "Whiff%", "official", "Misses per swing."),
        ("swstr_pct", "SwStr%", "official", "Swinging strikes per pitch."),
        ("contact_pct", "Contact%", "official", "Contact per swing."),
        ("zone_contact_pct", "Z-Contact%", "official", "Contact per swing at a pitch in the zone."),
        ("out_zone_contact_pct", "O-Contact%", "official", "Contact per swing outside the zone."),
        ("csw_pct", "CSW%", "official", "(Called strikes + whiffs) per pitch."),
        ("called_strike_pct", "Called-strike%", "independent", "Called strikes per taken pitch."),
        ("zone_pct", "Zone%", "official", "Pitches in the zone per pitch with a zone."),
        ("first_pitch_swing_pct", "F-Swing%", "independent", "Swings on 0-0 pitches."),
        (
            "first_pitch_strike_pct", "F-Strike%", "official",
            "0-0 pitches that are strikes (called, swung at, fouled or in play).",
        ),
    ]
)  # fmt: skip
"""Labels for the discipline metrics."""
