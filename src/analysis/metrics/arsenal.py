"""Pitch arsenals: what each pitch type does and how well it works.

In plain words: sums up each kind of pitch a pitcher throws: how often, how fast and how well it
works.

One row per group (default pitcher x pitch type) with usage, velocity, spin, movement and
approach angle, release, and results: whiff, chase, CSW, zone rate, xwOBA and wOBA allowed,
ground-ball and hard-hit rates, and runs saved per 100 pitches. Add ``stand`` to the grouping for
the arsenal against left- and right-handed hitters. Comparison tables put two or more pitchers
side by side.

``runs_saved_per_100`` is the pitcher's side of Statcast's run value per pitch
(``-delta_run_exp``): positive is good for the pitcher. It is Statcast's run expectancy, not a
Stuff+ style model; the project's own Stuff+/Location+ (custom, not FanGraphs') live in
``gold.pitcher_game_plus``.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from src.analysis.analytics_schemas import Qualification, require_columns
from src.analysis.metrics.hitting import contact_rates, group_counts, hitting_rates
from src.analysis.metrics.pitch_shape import circular_mean_degrees
from src.analysis.metrics.plate_discipline import discipline_rates

DEFAULT_ARSENAL_KEYS: tuple[str, ...] = ("pitcher", "pitch_type")
_MEANS: dict[str, str] = {
    "release_speed": "avg_velo",
    "release_spin_rate": "avg_spin",
    "ivb_in": "avg_ivb_in",
    "arm_side_break_in": "avg_arm_side_break_in",
    "drop_in": "avg_drop_in",
    "release_extension": "avg_extension",
    "release_pos_x": "avg_release_x",
    "release_pos_z": "avg_release_z",
    "vaa_deg": "avg_vaa_deg",
    "haa_deg": "avg_haa_deg",
}


def shape_means(shaped: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Averages of velocity, spin, movement, release and approach angle per group.

    Also the maximum velocity, the circular mean spin axis and the runs saved per 100 pitches.
    Each average uses the pitches that have that measurement.
    """
    require_columns(shaped, [*by, *_MEANS, "spin_axis", "delta_run_exp"], "shape_means")
    grouped = shaped.groupby(list(by), dropna=False)
    out = grouped[list(_MEANS)].mean().rename(columns=_MEANS)
    out["max_velo"] = grouped["release_speed"].max()
    out["avg_spin_axis_deg"] = grouped["spin_axis"].agg(circular_mean_degrees)
    out["runs_saved_per_100"] = -100 * grouped["delta_run_exp"].mean()
    return out.reset_index()


def arsenal_table(
    shaped: pd.DataFrame,
    by: Sequence[str] = DEFAULT_ARSENAL_KEYS,
    usage_within: Sequence[str] = ("pitcher",),
    minimum_pitches: int = 0,
) -> pd.DataFrame:
    """The arsenal table for ``by`` (pitches that went through ``add_pitch_flags`` and shape).

    Args:
        shaped: Flagged pitches with :func:`~src.analysis.metrics.pitch_shape.add_pitch_shape`.
        by: Groups, normally pitcher and pitch type (add ``stand`` or ``game_year`` to split).
        usage_within: The columns whose pitches make 100% of usage (a subset of ``by``): the
            pitcher, or the pitcher and batter side for usage against lefties and righties.
        minimum_pitches: Rows with fewer pitches are dropped; usage is computed before the cut.

    Raises:
        ValueError: ``usage_within`` is not a subset of ``by``.
    """
    if not set(usage_within) <= set(by):
        raise ValueError(f"usage_within {list(usage_within)} must be a subset of by {list(by)}")
    counts = group_counts(shaped, by)
    table = counts[[*by, "pitch"]].rename(columns={"pitch": "pitches"})
    total = table.groupby(list(usage_within), dropna=False)["pitches"].transform("sum")
    table["usage_pct"] = table["pitches"] / total
    discipline = discipline_rates(counts).drop(columns="pitches")
    hitting = hitting_rates(counts)[[*by, "pa", "avg", "woba", "xwoba", "xwoba_con", "slg"]]
    contact = contact_rates(counts)[
        [*by, "hard_hit_pct", "barrel_pct", "gb_pct", "fb_pct", "ld_pct"]
    ]
    for part in (shape_means(shaped, by), discipline, hitting, contact):
        table = table.merge(part, on=list(by), how="left")
    return (
        Qualification(column="pitches", minimum=minimum_pitches).apply(table).reset_index(drop=True)
    )


def compare_arsenals(
    arsenal: pd.DataFrame, pitchers: Sequence[int], metrics: Sequence[str]
) -> pd.DataFrame:
    """Pitch-type by pitch-type comparison of ``metrics`` for two or more pitchers.

    One row per pitch type either pitcher throws; columns ``<metric>_<pitcher id>``. For exactly
    two pitchers each metric also gets ``<metric>_diff`` (second minus first), NaN for a pitch
    only one of them throws.

    Raises:
        ValueError: Fewer than two pitchers, or a pitcher with no rows in ``arsenal``.
    """
    require_columns(arsenal, ["pitcher", "pitch_type", *metrics], "compare_arsenals")
    if len(set(pitchers)) < 2:
        raise ValueError("compare_arsenals needs at least two different pitchers")
    absent = [p for p in pitchers if p not in set(arsenal["pitcher"])]
    if absent:
        raise ValueError(f"no arsenal rows for pitchers {absent}")
    wide = (
        arsenal[arsenal["pitcher"].isin(pitchers)]
        .pivot(index="pitch_type", columns="pitcher", values=list(metrics))
        .reindex(columns=pd.MultiIndex.from_product([list(metrics), list(pitchers)]))
    )
    out = pd.DataFrame(index=wide.index)
    for metric in metrics:
        for pitcher in pitchers:
            out[f"{metric}_{pitcher}"] = wide[(metric, pitcher)]
        if len(pitchers) == 2:
            out[f"{metric}_diff"] = out[f"{metric}_{pitchers[1]}"] - out[f"{metric}_{pitchers[0]}"]
    return out.reset_index()
