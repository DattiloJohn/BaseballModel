"""The ten bundle suites: each suite's columns, its builder and its noise placebo.

In plain words: lists the ten groups of tested ideas, each with a random "fake idea" as a
comparison.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Final, Literal, TypeAlias, get_args

import duckdb
import numpy as np
import pandas as pd

from src.modeling.bundles import (
    bullpen_more,
    calendar_spots,
    hitter_talent,
    lineup_use,
    matchup,
    park,
    people,
    starter_change,
    starter_splits,
    starter_talent,
)

BundleSuite: TypeAlias = Literal[
    "starter_splits_compact",
    "starter_talent_compact",
    "starter_change_compact",
    "lineup_use_compact",
    "hitter_talent_compact",
    "matchup_compact",
    "bullpen_more_compact",
    "calendar_compact",
    "park_compact",
    "people_compact",
]
BUNDLE_SUITES: Final[tuple[BundleSuite, ...]] = get_args(BundleSuite)

BUNDLE_COLUMNS: Final[Mapping[BundleSuite, tuple[str, ...]]] = {
    "starter_splits_compact": (
        "volatility_x_elo",
        "batted_field_diff",
        "sp_site_diff",
        "sp_daynight_diff",
        "sp_cold_diff",
        "sp_last_bb_diff",
        "sp_park_diff",
    ),
    "starter_talent_compact": ("siera_diff", "kalman_diff"),
    "starter_change_compact": (
        "new_club_diff",
        "sp_former_diff",
        "hitters_former_diff",
        "mix_change_diff",
        "velo_diff",
        "release_diff",
        "spot_diff",
    ),
    "lineup_use_compact": (
        "order_moves_diff",
        "order_cost_diff",
        "exposure_diff",
        "instability_diff",
        "park_pa_diff",
        "lineup_vs_usual_diff",
        "lineup_var_x_elo",
    ),
    "hitter_talent_compact": (
        "kalman_hit_diff",
        "gas_hit_diff",
        "cold_diff",
        "changepoint_diff",
        "ev90_diff",
        "la_spread_diff",
        "park_neutral_diff",
        "opp_adj_diff",
        "ageing_diff",
    ),
    "matchup_compact": (
        "shape_diff",
        "gb_fb_diff",
        "log5_runs_diff",
        "tto_diff",
        "order_sim_diff",
    ),
    "bullpen_more_compact": (
        "callup_diff",
        "closer_velo_diff",
        "active_diff",
        "late_vs_bp_diff",
        "exp_outs_diff",
        "sp_bp_gap_diff",
        "leverage_bp_diff",
        "bp_xruns_diff",
    ),
    "calendar_compact": (
        "makeup",
        "post_break",
        "overseas_diff",
        "season_series",
        "opening_week",
        "prev_opp_diff",
    ),
    "park_compact": ("coors_home", "park_cp_x_elo", "bb_park_diff", "coors_hangover_diff"),
    "people_compact": ("ump_home_bias", "ibb_diff", "bunt_diff", "pinch_diff", "hook_diff"),
}

BUNDLE_TABLES: Final[
    Mapping[BundleSuite, Callable[[duckdb.DuckDBPyConnection, int], pd.DataFrame]]
] = {
    "starter_splits_compact": starter_splits.table,
    "starter_talent_compact": starter_talent.table,
    "starter_change_compact": starter_change.table,
    "lineup_use_compact": lineup_use.table,
    "hitter_talent_compact": hitter_talent.table,
    "matchup_compact": matchup.table,
    "bullpen_more_compact": bullpen_more.table,
    "calendar_compact": calendar_spots.table,
    "park_compact": park.table,
    "people_compact": people.table,
}


def noise_names(suite: BundleSuite) -> tuple[str, ...]:
    """As many noise column names as the bundle has columns."""
    return tuple(f"noise_{number}" for number in range(len(BUNDLE_COLUMNS[suite])))


def with_noise(table: pd.DataFrame, suite: BundleSuite, seed: int) -> pd.DataFrame:
    """``table`` with the suite's standard-normal noise columns, one draw per ``game_pk``."""
    ordered = table.sort_index()
    names = list(noise_names(suite))
    noise = np.random.default_rng(seed).standard_normal((len(ordered), len(names)))
    return ordered.join(pd.DataFrame(noise, index=ordered.index, columns=names))


def bundle_table(
    connection: duckdb.DuckDBPyConnection, suite: BundleSuite, last_season: int, seed: int
) -> pd.DataFrame:
    """The bundle's columns plus its placebo's noise columns.

    Raises:
        ValueError: If the builder's columns differ from the registered ones.
    """
    table = BUNDLE_TABLES[suite](connection, last_season)
    expected = BUNDLE_COLUMNS[suite]
    if set(table.columns) != set(expected):
        raise ValueError(f"{suite} built {sorted(table.columns)}, expected {sorted(expected)}")
    return with_noise(table[list(expected)], suite, seed)
