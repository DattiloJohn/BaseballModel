"""Hitting metrics from pitch-level Statcast data, for any grouping.

In plain words: works out hitting statistics, such as batting average, from individual pitches.

Every function takes the flagged pitches of :func:`add_pitch_flags` and the columns to group by
(``["batter", "game_year"]``, ``["batter", "p_throws"]``, ``["home_team"]`` ...; empty for one
overall row). The same code therefore produces a hitter's season, his split against
left-handers, a team's month or the league. A pitcher's "allowed" version is the same call
grouped by ``pitcher``.

Counts first, rates second: :func:`group_counts` sums the flags, :func:`hitting_rates` turns
counts into rates, so rates of different groups can be recombined (a career is the sum of its
seasons' counts, never an average of their rates).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd

from src.analysis.analytics_schemas import Column, MetricInfo, metric_table, require_columns
from src.analysis.metrics.pitch_flags import (
    FLAG_COLUMNS,
    PITCHING_COUNT_COLUMNS,
    VALUE_COLUMNS,
    field_direction,
    spray_angle,
)
from src.core.functions import safe_ratio

_VALUE_AND_FLAGS: Final[frozenset[str]] = frozenset(
    {*FLAG_COLUMNS, *VALUE_COLUMNS, *PITCHING_COUNT_COLUMNS}
)


def key_columns(counts: pd.DataFrame) -> list[str]:
    """The columns a count table is grouped by: everything but its counts and values."""
    return [column for column in counts.columns if column not in _VALUE_AND_FLAGS]


def group_counts(flagged: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Sums of every flag and value column per group (one row when ``by`` is empty).

    Groups with a missing key (a pitch with no pitch type) are kept, not dropped.
    """
    extra = [column for column in PITCHING_COUNT_COLUMNS if column in flagged.columns]
    columns = [*FLAG_COLUMNS, *VALUE_COLUMNS, *extra]
    require_columns(flagged, [*by, *columns], "group_counts")
    if by:
        counts = flagged.groupby(list(by), dropna=False)[columns].sum().reset_index()
    else:
        counts = flagged[columns].sum().to_frame().T.reset_index(drop=True)
    # sums of narrow integer flags can keep the narrow type and wrap around (113 + 20 walks)
    counts[[*FLAG_COLUMNS, *extra]] = counts[[*FLAG_COLUMNS, *extra]].astype("int64")
    return counts


def hitting_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """Hitting rates from summed ``counts`` (:func:`group_counts`), keeping the key columns.

    Returns the key columns, the counts ``pa``, ``ab``, ``hits``, ``home_runs``, ``walks`` and
    ``strikeouts``, and the rates listed in ``HITTING_METRICS``. A rate with a zero denominator
    is NaN, never 0.
    """
    require_columns(counts, ["pa", "ab", "hit", "bip", "woba_pa", "woba_value"], "hitting_rates")
    c = counts
    walks = c["ubb"] + c["ibb"]
    on_base_den = c["ab"] + walks + c["hbp"] + c["sf"]
    out = c[key_columns(c)].copy()
    out["pa"], out["ab"], out["hits"], out["home_runs"] = c["pa"], c["ab"], c["hit"], c["home_run"]
    out["walks"], out["strikeouts"] = walks, c["strikeout"]
    out["avg"] = safe_ratio(c["hit"], c["ab"])
    out["obp"] = safe_ratio(c["hit"] + walks + c["hbp"], on_base_den)
    out["slg"] = safe_ratio(c["total_bases"], c["ab"])
    out["ops"] = out["obp"] + out["slg"]
    out["iso"] = out["slg"] - out["avg"]
    out["babip"] = safe_ratio(
        c["hit"] - c["home_run"], c["ab"] - c["strikeout"] - c["home_run"] + c["sf"]
    )
    out["woba"] = safe_ratio(c["woba_value"], c["woba_pa"])
    out["runs_created"] = safe_ratio((c["hit"] + walks) * c["total_bases"], c["ab"] + walks)
    out["k_pct"] = safe_ratio(c["strikeout"], c["pa"])
    out["bb_pct"] = safe_ratio(walks, c["pa"])
    out["k_bb_ratio"] = safe_ratio(c["strikeout"], walks)
    out["hr_pct"] = safe_ratio(c["home_run"], c["pa"])
    out["xbh_pct"] = safe_ratio(c["double"] + c["triple"] + c["home_run"], c["pa"])
    out["xba"] = safe_ratio(c["xba_value"], c["ab"])
    out["xslg"] = safe_ratio(c["xslg_value"], c["ab"])
    out["xwoba"] = safe_ratio(c["xwoba_value"], c["woba_pa"])
    out["woba_con"] = safe_ratio(c["woba_con_value"], c["bip"])
    out["xwoba_con"] = safe_ratio(c["xwoba_con_value"], c["has_expected"])
    out["xwoba_minus_woba"] = out["xwoba"] - out["woba"]
    return out


def contact_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """Batted-ball rates from summed ``counts``: hard-hit, barrel, sweet-spot and ball types.

    Hard-hit and sweet-spot are per ball in play, barrel per ball with a classification, and the
    ground-ball, line-drive, fly-ball and pop-up shares per ball with a known type, as in the stat
    registry. Pull, centre and opposite-field shares come from :func:`pull_center_oppo`.
    """
    require_columns(counts, ["bip", "hard_hit", "barrel", "gb", "ld", "fb", "pu"], "contact_rates")
    c = counts
    out = c[key_columns(c)].copy()
    out["bip"] = c["bip"]
    out["hard_hit_pct"] = safe_ratio(c["hard_hit"], c["bip"])
    out["barrel_pct"] = safe_ratio(c["barrel"], c["barrel_known"])
    out["sweet_spot_pct"] = safe_ratio(c["sweet_spot"], c["bip"])
    for share in ("gb", "ld", "fb", "pu"):
        out[f"{share}_pct"] = safe_ratio(c[share], c["bb_type_known"])
    return out


def exit_velocity_summary(flagged: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Average and maximum exit velocity, average launch angle and distance per group.

    Bunts are left out as on Baseball Savant; each average uses balls with that measurement.
    """
    needed = ["bip", "bunt", "launch_speed", "launch_angle", "hit_distance_sc"]
    require_columns(flagged, [*by, *needed], "exit_velocity_summary")
    balls = flagged[(flagged["bip"] == 1) & (flagged["bunt"] == 0)]
    keys: list[str] | Column = list(by) if by else pd.Series("all", index=balls.index)
    summary = balls.groupby(keys, dropna=False).agg(
        avg_ev=("launch_speed", "mean"),
        max_ev=("launch_speed", "max"),
        avg_la=("launch_angle", "mean"),
        avg_distance=("hit_distance_sc", "mean"),
        batted_balls=("launch_speed", "count"),
    )
    return summary.reset_index() if by else summary.reset_index(drop=True)


def pull_center_oppo(flagged: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Pull, centre and opposite-field shares of tracked batted balls per group."""
    require_columns(flagged, [*by, "tracked_bip", "hc_x", "hc_y", "stand"], "pull_center_oppo")
    balls = flagged[flagged["tracked_bip"] == 1].copy()
    balls["direction"] = field_direction(spray_angle(balls["hc_x"], balls["hc_y"]), balls["stand"])
    balls = balls[balls["direction"].notna()]
    group: list[str] | Column = list(by) if by else pd.Series("all", index=balls.index)
    counts = balls.groupby([*([group] if isinstance(group, pd.Series) else group), "direction"])
    table = counts.size().unstack("direction", fill_value=0)
    for direction in ("pull", "center", "oppo"):
        if direction not in table.columns:
            table[direction] = 0
    total = table[["pull", "center", "oppo"]].sum(axis=1).replace(0, np.nan)
    shares = pd.DataFrame(
        {f"{d}_pct": table[d] / total for d in ("pull", "center", "oppo")}, index=table.index
    )
    shares["tracked_balls"] = total.fillna(0)
    return shares.reset_index() if by else shares.reset_index(drop=True)


def compare_to_league(
    rates: pd.DataFrame, league: pd.DataFrame, columns: Sequence[str]
) -> pd.DataFrame:
    """Each of ``columns`` as ``<column>_vs_league``: the player's rate minus the league's.

    Args:
        rates: Rates of the players (any grouping).
        league: A one-row frame of league rates with the same rate columns.
        columns: The rate columns to compare.
    """
    require_columns(rates, columns, "compare_to_league")
    require_columns(league, columns, "compare_to_league (league)")
    if len(league) != 1:
        raise ValueError(f"league must have exactly one row, got {len(league)}")
    out = rates.copy()
    for column in columns:
        out[f"{column}_vs_league"] = out[column] - float(league[column].iloc[0])
    return out


HITTING_METRICS: Final[tuple[MetricInfo, ...]] = metric_table(
    [
        ("avg", "AVG", "official", "Hits per at-bat."),
        ("obp", "OBP", "official", "(H + BB + HBP) / (AB + BB + HBP + SF); BB includes intentional."),
        ("slg", "SLG", "official", "Total bases per at-bat."),
        ("ops", "OPS", "official", "OBP + SLG."),
        ("iso", "ISO", "official", "SLG - AVG."),
        ("babip", "BABIP", "official", "(H - HR) / (AB - K - HR + SF)."),
        (
            "woba", "wOBA", "official",
            "Season-weighted on-base value per wOBA plate appearance (AB + uBB + HBP + SF); "
            "weights recovered from Savant (WOBA_WEIGHTS).",
        ),
        ("runs_created", "Runs created", "independent", "Basic Bill James: (H + BB) x TB / (AB + BB)."),
        ("k_pct", "K%", "official", "Strikeouts per plate appearance."),
        ("bb_pct", "BB%", "official", "Walks (incl. intentional) per plate appearance."),
        (
            "xba", "xBA", "independent",
            "Savant's per-ball expected BA on balls in play, actual outcome otherwise, per at-bat.",
        ),
        (
            "xslg", "xSLG", "independent",
            "Savant's per-ball expected SLG on balls in play, actual bases otherwise, per at-bat.",
        ),
        (
            "xwoba", "xwOBA", "independent",
            "wOBA with the Savant estimate for balls in play (actual value when it is missing).",
        ),
        ("xwoba_con", "xwOBACON", "independent", "Mean expected wOBA over balls in play with an estimate."),
        ("hard_hit_pct", "Hard-hit%", "official", "Balls in play at 95 mph or harder, per ball in play."),
        ("barrel_pct", "Barrel%", "official", "Barrels (Statcast code 6) per ball with a classification."),
        ("sweet_spot_pct", "Sweet-spot%", "independent", "Share at 8-32 degrees; whole-degree edges count half."),
    ]
)  # fmt: skip
"""Labels for the metrics above (kind says how far to trust each as a published statistic)."""
