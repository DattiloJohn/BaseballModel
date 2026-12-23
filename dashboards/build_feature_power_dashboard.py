"""Predictive power of the win model's inputs: a dashboard separate from the stat-stability one.

In plain words: builds the page showing which facts about a game help the prediction most.

The inputs are the V2 feature set (``feature_sets.build_feature_set``), read from the same
model frame the notebooks train on. Each input is viewed two ways:

* **Game view** (all inputs): the input's value on each game against the home-win label.
  Pearson r with a Fisher-z 95% interval, AUC, and the same r season by season.
* **Team view** (the same inputs, one series per team-perspective quantity): each team's own
  side of every game. A home-minus-away difference is flipped for the away team, and a
  home input and its away partner become one "own side" series. Team-season means feed the
  reliability and next-games and next-season views. The next-games and next-season views follow
  the stat-stability explorer's prediction definitions. Block reliability (the first n games
  against the next n) and split-half (first half against second half, Spearman-Brown) are this
  dashboard's own: the explorer's split-half uses odd and even events. Season-to-season is also
  this dashboard's.

Also on the page: drift and missingness by season, redundant input pairs, the recorded
walk-forward calibration and per-season Brier, the saved model's permutation importance on
its holdout, the model card, and the experiment and run registries.

The model frame drops March to May (see ``feature_sets``), so it runs from June to the end of
the regular season; October games are about 1% of it. A "season" here is that frame's games, and
a team-season has about 107 of them.

    python -m dashboards.build_feature_power_dashboard            # compute and build
    python -m dashboards.build_feature_power_dashboard --reuse    # rebuild from the saved data
"""

# ruff: noqa: E501  (the definitions table holds one sentence per line)
from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping
from typing import Any, Final, Literal, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from dashboards.page_builder import (
    DashboardData,
    dashboard_files,
    json_safe,
    refresh_time,
    run_builder,
)
from src.analysis.stat_stability import correlation_with_interval
from src.core.sql_helpers import table_exists
from src.features import feature_sets
from src.features.data_pipeline import DEFAULT_FEATURE_WINDOWS, get_feature_artifacts
from src.modeling import model_store
from src.modeling.model_runs import ADOPTED_V2_RUN_ID
from src.modeling.run_models import SEED
from src.players import bullpen_availability
from src.warehouse.warehouse import connect

FILES = dashboard_files("feature_power")
DECIMALS = 6
"""Decimals every correlation, share and Brier on the page is rounded to."""

FEATURE_SET_VERSION: Final[Literal["v1", "v2"]] = "v2"
PLAYER_GROUPS: Final[tuple[feature_sets.PlayerGroup, ...]] = ("starter_recent", "starter_contact")
BULLPEN_GROUPS: Final[tuple[feature_sets.BullpenGroup, ...]] = ("rest", "roster", "available")
"""The opt-in groups the model notebook's V2 adds (its parameters cell), so the page describes
the inputs of the pinned model; :func:`permutation` stops if the two ever differ."""
TEAM_SEASON = ["team_id", "season"]
"""The keys of a team-season, the unit every team-view statistic is computed over."""
MIN_TEAM_GAMES = 100
"""A team-season needs at least this many games in the model frame to count."""
BLOCK_SIZES = (5, 10, 15, 20, 30, 40, 50)
"""Block reliability compares a team's first n games with its next n, for each n here."""
NEXT_GAME_WINDOWS = (10, 20, 30)
"""Next-games view: a team's first K games, for each K here, predict its next games."""
NEXT_GAME_HORIZON = 40
"""Next-games view: the number of following games whose win rate is predicted."""
MIN_BLOCK_SHARE = 0.8
"""A block mean needs this share of its games present (a feature can be missing early on)."""
REDUNDANCY_THRESHOLD = 0.8
"""Input pairs at or above this absolute correlation are listed as redundant."""
REDUNDANCY_SHOWN = 40
"""How many of the most correlated pairs the page lists."""
CALIBRATION_BINS = 10
"""Equal-width probability bins in the calibration chart."""
PERMUTATION_REPEATS = 10
"""Shuffles per input in the permutation importance."""
HOLDOUT_BRIER_TOLERANCE = 1e-9
"""The saved model's holdout Brier must reproduce the recorded one within this, or the build stops
(the inputs changed since the model was saved)."""
WILSON_Z = 1.959964
"""The normal quantile of a two-sided 95% interval."""
CARRIED_OVER = (
    "prior_rd_pg_diff",
    "strength_rd_pg_diff",
    "elo_pre_diff",
    "own:elo_prob_home",
    "sp_adj_diff",
)
"""Team series built from state that carries across seasons (the Marcel prior and Elo). Their
reliability reflects how the state is built, not how steadily a team reads within a season."""
TEST_SHARE = 0.4
"""The notebook's holdout: the last 40% of the games, in time order."""
# The model panels describe the model in use: the adopted V2 run and its saved model, pinned by
# id (src.modeling.model_runs.ADOPTED_V2_RUN_ID, src.modeling.model_store.ADOPTED_V2_ARTIFACT_ID). Runs and models
# saved from experiments are listed in the registries but never replace them.


class Input(NamedTuple):
    """One model input: its column name, its kind, and the team-view series it feeds."""

    name: str
    """The model frame's column."""
    kind: str
    """``home``, ``away``, ``diff`` (home minus away), ``net`` or ``elo``."""
    series: str
    """The team-view series: the input from one team's own side (``own:`` for a home/away pair)."""


def classify(name: str) -> Input:
    """The kind of a model input and the team-view series it becomes."""
    if name.startswith("home_"):
        return Input(name, "home", "own:" + name[len("home_") :])
    if name.startswith("away_"):
        return Input(name, "away", "own:" + name[len("away_") :])
    if name == "elo_prob_home":
        return Input(name, "elo", "own:elo_prob_home")
    if name == "net_matchup_woba":
        return Input(name, "net", name)
    if name.endswith("_diff"):
        return Input(name, "diff", name)
    raise ValueError(f"unclassified model input {name!r}")


TEAM = f"over the team's last {DEFAULT_FEATURE_WINDOWS.team_window} games"
START = f"over the starter's last {DEFAULT_FEATURE_WINDOWS.starter_window} starts"
SEASON_SP = "The starting pitcher's season-to-date"
STEM_DEFINITIONS: Final[dict[str, str]] = {
    "teamOBP": f"On-base percentage of the team's hitters {TEAM}.",
    "teamOPS": f"On-base plus slugging of the team's hitters {TEAM}.",
    "teamISO": f"Isolated power (slugging minus batting average) of the team's hitters {TEAM}.",
    "teamBBPct": f"Walk rate of the team's hitters {TEAM}.",
    "teamwOBA": f"Weighted on-base average of the team's hitters {TEAM}.",
    "teamxwOBA": f"Expected wOBA of the team's hitters, from exit velocity and launch angle, {TEAM}.",
    "teamxwOBACON": f"Expected wOBA on contact for the team's hitters {TEAM}.",
    "teamxwOBAminuswOBA": f"Expected wOBA minus actual wOBA for the team's hitters {TEAM}. Positive means results have lagged contact quality.",
    "teamxSLG": f"Expected slugging of the team's hitters {TEAM}.",
    "teamxBA": f"Expected batting average of the team's hitters {TEAM}.",
    "teamBatZonePct": f"Share of pitches in the strike zone seen by the team's hitters {TEAM}.",
    "teamBatZSwingPct": f"Swing rate of the team's hitters at pitches in the zone {TEAM}.",
    "teamBatChasePct": f"Swing rate of the team's hitters at pitches outside the zone {TEAM}.",
    "teamBatSwingPct": f"Swing rate of the team's hitters {TEAM}.",
    "teamBatWhiffPct": f"Misses per swing by the team's hitters {TEAM}.",
    "teamPitZonePct": f"Share of the team's pitches thrown in the strike zone {TEAM}.",
    "teamPitZSwingPct": f"Swing rate opponents show at the team's in-zone pitches {TEAM}.",
    "teamPitChasePct": f"Swing rate opponents show at the team's pitches outside the zone {TEAM}.",
    "teamPitSwingPct": f"Swing rate opponents show at the team's pitches {TEAM}.",
    "teamPitWhiffPct": f"Misses per swing against the team's pitchers {TEAM}.",
    "teamPitchAvgEV": f"Average exit velocity allowed by the team's pitchers {TEAM}.",
    "teamPitchHardHit": f"Hard-hit rate (95 mph or more) allowed by the team's pitchers {TEAM}.",
    "teamPitchBarrel": f"Barrel rate allowed by the team's pitchers {TEAM}.",
    "teamPullAirRate": f"Share of the team's batted balls that are pulled in the air {TEAM}.",
    "teamBattingSweetSpotRate": f"Share of the team's batted balls hit at a sweet-spot launch angle {TEAM}.",
    "teamBattingCSWRate": f"Called strikes plus whiffs per pitch against the team's hitters {TEAM}.",
    "teamBattingPitchesPerPA": f"Pitches seen per plate appearance by the team's hitters {TEAM}.",
    "teamPitchingWHIP": f"Walks plus hits per inning allowed by the team's pitchers {TEAM}.",
    "teamPitchingFIP": f"Fielding-independent pitching of the team's pitchers {TEAM}.",
    "teamPitchingKPct": f"Strikeout rate of the team's pitchers {TEAM}.",
    "teamPitchingKBB": f"Strikeout-to-walk ratio of the team's pitchers {TEAM}.",
    "teamPitchingHRPer9": f"Home runs allowed per nine innings by the team's pitchers {TEAM}.",
    "teamPitchingHitsPerNine": f"Hits allowed per nine innings by the team's pitchers {TEAM}.",
    "teamAvgEV": f"Average exit velocity of the team's hitters {TEAM}.",
    "teamHardHit": f"Hard-hit rate (95 mph or more) of the team's hitters {TEAM}.",
    "teamBarrel": f"Barrel rate of the team's hitters {TEAM}.",
    "teamGBRate": f"Ground-ball rate of the team's hitters {TEAM}.",
    "teamSP_WHIP": f"Walks plus hits per inning by the team's starting pitchers {TEAM}.",
    "teamSP_KPct": f"Strikeout rate of the team's starting pitchers {TEAM}.",
    "rest_days": "Days since the team's previous game this season.",
    "games_last_1d": "Games the team played in the last day.",
    "games_last_7d": "Games the team played in the last 7 days.",
    "games_last_10d": "Games the team played in the last 10 days.",
    "games_last_14d": "Games the team played in the last 14 days.",
    "games_last_21d": "Games the team played in the last 21 days.",
    "consecutive_games_streak": "Days in a row the team has played without a day off.",
    "day_after_night": "1 when the team plays a day game the day after a night game, otherwise 0.",
    "bullpen_ip_4g": "Innings the team's bullpen threw over its last 4 games.",
    "bullpen_ip_5g": "Innings the team's bullpen threw over its last 5 games.",
    "teamSP_sc_whiff_rate": f"Misses per swing against today's starter {START}.",
    "teamSP_sc_csw_rate": f"Called strikes plus whiffs per pitch for today's starter {START}.",
    "teamSP_sc_hard_hit": f"Hard-hit rate allowed by today's starter {START}.",
    "teamSP_sc_barrel": f"Barrel rate allowed by today's starter {START}.",
    "teamSP_sc_eff_speed_fb": f"Effective fastball velocity of today's starter {START}.",
    "teamSP_sc_induced_move_fb": f"Induced vertical movement of today's starter's fastball, in inches, {START}.",
    "teamSP_sc_xera": f"Expected ERA of today's starter, from the xwOBA he allowed {START}.",
    "sp_matchup_xwOBA": "Each starter's projected xwOBA allowed against the lineup he faces, weighting his splits by that lineup's share of left-handed hitters.",
    "pyth_winpct": "Pythagenpat expected win rate from the team's runs scored and allowed over its last 45 games.",
    "SP_stuff_plus_5": "Stuff+ of the starting pitcher over his last 5 starts (100 is average).",
    "SP_stuff_plus_10": "Stuff+ of the starting pitcher over his last 10 starts (100 is average).",
    "SP_location_plus_5": "Location+ of the starting pitcher over his last 5 starts (100 is average).",
    "SP_location_plus_10": "Location+ of the starting pitcher over his last 10 starts (100 is average).",
    "lineup_decision_quality_plus_45": "Swing Decision+ of the starting lineup on all pitches, over each hitter's last 45 games (100 is average).",
    "lineup_chase_decision_plus_45": "Swing Decision+ of the starting lineup on pitches outside the zone, over each hitter's last 45 games (100 is average).",
    "lineup_two_strike_decision_plus_45": "Swing Decision+ of the starting lineup with two strikes, over each hitter's last 45 games (100 is average).",
    "lineup_take_quality_plus_45": "Quality of the starting lineup's takes, over each hitter's last 45 games (100 is average).",
    "lineup_woba": "wOBA of the starting lineup, weighted by batting slot. Each hitter's season rate is shrunk toward his career.",
    "lineup_xwoba": "Expected wOBA of the starting lineup, weighted by batting slot. Each hitter's season rate is shrunk toward his career.",
    "lineup_woba_vs_sp": "wOBA of the starting lineup against the opposing starter's throwing hand, weighted by batting slot.",
    "lineup_top3_woba": "Average wOBA of the three best hitters in the starting lineup.",
    "lineup_bot3_woba": "Average wOBA of the three weakest hitters in the starting lineup.",
    "n_thin": "Number of hitters in the starting lineup with no plate appearances yet this season.",
    "SP_fip_std": f"{SEASON_SP} fielding-independent pitching.",
    "SP_xfip_std": f"{SEASON_SP} xFIP (FIP with a league-average home-run rate on fly balls).",
    "SP_k_pct_std": f"{SEASON_SP} strikeout rate.",
    "SP_bb_pct_std": f"{SEASON_SP} walk rate.",
    "SP_hr9_std": f"{SEASON_SP} home runs allowed per nine innings.",
    "SP_whip_std": f"{SEASON_SP} walks plus hits per inning.",
    "SP_csw_pct_std": f"{SEASON_SP} called strikes plus whiffs per pitch.",
    "SP_gb_pct_std": f"{SEASON_SP} ground-ball rate.",
    "SP_xwoba_allowed_eb": "The starting pitcher's xwOBA allowed this season, shrunk toward his career.",
    "SP_xwoba_allowed_vs_L": "The starting pitcher's xwOBA allowed to left-handed hitters, shrunk toward his career.",
    "SP_xwoba_allowed_vs_R": "The starting pitcher's xwOBA allowed to right-handed hitters, shrunk toward his career.",
    "SP_ip_std": "Innings the starting pitcher has thrown this season.",
    "SP_days_rest": "Days since the starting pitcher's previous start this season.",
    "bp_fip": "Season-to-date fielding-independent pitching of the team's bullpen.",
    "bp_kbb_pct": "Season-to-date strikeout rate minus walk rate of the team's bullpen.",
    "bp_hr9": "Season-to-date home runs allowed per nine innings by the team's bullpen.",
    "bp_whip": "Season-to-date walks plus hits per inning by the team's bullpen.",
    "bp_fip_r30": "Fielding-independent pitching of the team's bullpen over its last 30 games.",
    "SP_fip_r10": "Fielding-independent pitching of today's starter over his last 10 starts.",
    "SP_xwoba_allowed_r10": "Expected wOBA allowed by today's starter over his last 10 starts.",
    "SP_barrel_pct_allowed": "Barrels per batted ball allowed by today's starter this season.",
    "bp_rested_share": (
        "How rested the team's bullpen is: each reliever on hand weighted by the batters he has "
        "faced, his availability given yesterday's and recent pitches (1 = fully rested)."
    ),
    "bp_pitches_3d": "Pitches the team's relievers threw over the previous three days.",
    "bp_full_xwoba": (
        "Quality of every reliever on hand: career expected wOBA allowed, shrunk toward the "
        "league, weighted by the batters each has faced (lower is better)."
    ),
    "bp_avail_xwoba": (
        "The same bullpen quality, weighted again by each reliever's availability today "
        "(lower is better)."
    ),
    "bp_fatigue_xwoba": (
        "Available bullpen quality minus full bullpen quality: how much fatigue weakens the "
        "pen today (positive means the rested relievers are the weaker ones)."
    ),
    "prior_rd_pg": "Pre-season expectation of the team's run differential per game, from its previous three seasons (Marcel-style).",
    "strength_rd_pg": "The team's run differential per game: the pre-season prior blended with this season's results so far.",
    "elo_pre": "The team's Elo rating before the game.",
    "sp_adj": "Elo points for today's starter: his rolling Game Score minus his own team's.",
}
"""Plain-English meaning of each input's stem (the name without its side, ``_diff`` or ``_rolling_avg``)."""
SPECIAL_DEFINITIONS: Final[dict[str, str]] = {
    "elo_prob_home": "Elo's probability that the home team wins: team ratings, home advantage and both starters' adjustments.",
    "net_matchup_woba": "The home lineup's wOBA against the away starter's hand, minus the away lineup's against the home starter's.",
    "sp_matchup_xwOBA_diff": STEM_DEFINITIONS["sp_matchup_xwOBA"]
    + " Away starter's value minus the home starter's, so positive favours the home team.",
}


def input_definition(name: str) -> str:
    """A plain-English definition of a model input, with the side it describes."""
    if name in SPECIAL_DEFINITIONS:
        return SPECIAL_DEFINITIONS[name]
    model_input = classify(name)
    stem = name
    for prefix in ("home_", "away_"):
        stem = stem.removeprefix(prefix)
    stem = stem.removesuffix("_diff").removesuffix("_rolling_avg")
    if stem not in STEM_DEFINITIONS:
        raise ValueError(f"no definition for model input {name!r}")
    side = {
        "diff": "Home team's value minus the away team's.",
        "home": "The home team's value.",
        "away": "The away team's value.",
    }[model_input.kind]
    return f"{STEM_DEFINITIONS[stem]} {side}"


def series_definition(series: str) -> str:
    """A definition of a team-view series: the team's own side of the input."""
    if series == "own:elo_prob_home":
        return "Elo's probability that this team wins the game."
    if series == "net_matchup_woba":
        return "This team's lineup wOBA against the opposing starter's hand, minus the opponent's."
    if series == "sp_matchup_xwOBA_diff":
        return (
            STEM_DEFINITIONS["sp_matchup_xwOBA"]
            + " The opposing starter's value minus this team's."
        )
    if series.startswith("own:"):
        return f"{STEM_DEFINITIONS[series[4:]]} This team's own value."
    stem = series.removesuffix("_diff").removesuffix("_rolling_avg")
    return f"{STEM_DEFINITIONS[stem]} This team's value minus its opponent's."


def rounded(value: object) -> Any:
    """``value`` made JSON-safe and rounded to the page's :data:`DECIMALS`."""
    return json_safe(value, DECIMALS)


def pair_stats(first: pd.Series[float], second: pd.Series[float]) -> dict[str, Any]:
    """Pearson r of two series aligned by index (pairs with both values), its 95% interval and the pair count."""
    first, second = first.align(second, join="inner")
    both_present = first.notna() & second.notna()
    correlation, interval_low, interval_high = correlation_with_interval(
        first[both_present].to_numpy(float), second[both_present].to_numpy(float)
    )
    return {
        "r": rounded(correlation),
        "ci_low": rounded(interval_low),
        "ci_high": rounded(interval_high),
        "pairs": int(both_present.sum()),
    }


def wilson(successes: int, total: int) -> tuple[float | None, float | None]:
    """Wilson 95% interval for the proportion ``successes / total`` (``None`` for no trials)."""
    if total == 0:
        return None, None
    z_squared = WILSON_Z * WILSON_Z
    proportion = successes / total
    centre = (proportion + z_squared / (2 * total)) / (1 + z_squared / total)
    half_width = (
        WILSON_Z
        * math.sqrt(proportion * (1 - proportion) / total + z_squared / (4 * total * total))
        / (1 + z_squared / total)
    )
    return rounded(centre - half_width), rounded(centre + half_width)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def model_frame(
    connection: duckdb.DuckDBPyConnection, game_features: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """The V2 model frame with team ids and a season column, and the input column names."""
    lineup_features = connection.execute("SELECT * FROM platinum.lineup_features").df()
    allowed = feature_sets.load_allowed_feature_columns(connection)
    lineup_columns = feature_sets.lineup_feature_columns(lineup_features)
    frame = feature_sets.prepare_model_frame(
        game_features,
        lineup_features,
        bullpen_features=bullpen_availability.load_game_features(connection),
    )
    feature_set = feature_sets.build_feature_set(
        FEATURE_SET_VERSION,
        lineup_columns,
        include_team_strength=True,
        player_groups=PLAYER_GROUPS,
        bullpen_groups=BULLPEN_GROUPS,
    )
    # player and bullpen columns come from their own lag-1 tables, exempt like the lineup block
    exempt = [
        *lineup_columns,
        *(column for group in PLAYER_GROUPS for column in feature_sets.PLAYER_GROUP_COLUMNS[group]),
        *(
            column
            for group in BULLPEN_GROUPS
            for column in feature_sets.BULLPEN_GROUP_COLUMNS[group]
        ),
    ]
    feature_sets.require_pre_game_features(feature_set, allowed, exempt)
    columns = list(feature_set.columns)
    teams = connection.execute(
        "SELECT game_pk AS gamePk, home_team_id, away_team_id FROM silver.games"
    ).df()
    frame = frame.merge(teams, on="gamePk", how="left", validate="1:1")
    if frame[["home_team_id", "away_team_id"]].isna().any().any():
        raise ValueError("model games without team ids in silver.games")
    if frame[feature_sets.SEASON_COLUMN].isna().any():
        raise ValueError("model games without a season")
    if "season" in frame:  # the legacy box-score copy, dropped from game_features on 2026-10-18
        present = frame["season"].notna()
        same = frame.loc[present, "season"] == frame.loc[present, feature_sets.SEASON_COLUMN]
        if not same.all():
            raise ValueError("the frame's two season columns disagree")
    frame["season"] = frame[feature_sets.SEASON_COLUMN].astype(int)
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    frame["label"] = frame[feature_sets.LABEL_COLUMN].astype(float)
    return frame, columns


def team_games(frame: pd.DataFrame, inputs: list[Input]) -> pd.DataFrame:
    """One row per team-game: the team's own side of every team-view series, in game order."""
    sides_by_series: dict[str, tuple[pd.Series[float], pd.Series[float]]] = {}
    for model_input in inputs:
        name = model_input.name
        if model_input.kind == "away":
            continue
        if model_input.kind == "home":
            partner = "away_" + name[len("home_") :]
            if partner not in frame.columns:
                raise ValueError(f"{name} has no away partner")
            sides_by_series[model_input.series] = (frame[name], frame[partner])
        elif model_input.kind in ("diff", "net"):
            sides_by_series[model_input.series] = (frame[name], -frame[name])
        elif model_input.kind == "elo":
            sides_by_series[model_input.series] = (frame[name], 1 - frame[name])
    home = pd.DataFrame(
        {
            "game_pk": frame["gamePk"].to_numpy(),
            "season": frame["season"].to_numpy(),
            "game_date": frame["game_date"].to_numpy(),
            "team_id": frame["home_team_id"].to_numpy(),
            "is_home": 1,
            "win": frame["label"].to_numpy(),
        }
    )
    away = home.drop(columns=["team_id", "is_home", "win"]).copy()
    away["team_id"] = frame["away_team_id"].to_numpy()
    away["is_home"] = 0
    away["win"] = 1.0 - frame["label"].to_numpy()
    for series, (home_values, away_values) in sides_by_series.items():
        home[series] = home_values.to_numpy(float)
        away[series] = away_values.to_numpy(float)
    team_rows = pd.concat([home, away], ignore_index=True)
    team_rows = team_rows.sort_values(["team_id", "season", "game_date", "game_pk"], kind="stable")
    team_rows = team_rows.reset_index(drop=True)
    team_rows["game_index"] = team_rows.groupby(TEAM_SEASON).cumcount()
    team_rows["games"] = team_rows.groupby(TEAM_SEASON)["game_index"].transform("size")
    return team_rows[team_rows["games"] >= MIN_TEAM_GAMES].reset_index(drop=True)


def block_means(
    team_rows: pd.DataFrame,
    columns: list[str],
    in_block: pd.Series[bool],
    eligible: pd.Index[Any],
) -> pd.DataFrame:
    """Per team-season mean of ``columns`` over the team-game rows where ``in_block`` is true.

    A mean is kept only where the block holds at least :data:`MIN_BLOCK_SHARE` of its games
    with a value. ``eligible`` restricts the team-seasons (for blocks that need more games).
    """
    block_rows = team_rows.loc[in_block, TEAM_SEASON + columns]
    by_team_season = block_rows.groupby(TEAM_SEASON)[columns]
    means = by_team_season.mean()
    values_present = by_team_season.count()
    values_needed = np.ceil(MIN_BLOCK_SHARE * block_rows.groupby(TEAM_SEASON).size())
    means = means.where(values_present.ge(values_needed, axis=0))
    return means.loc[means.index.intersection(eligible)]


def games_per_team_season(team_rows: pd.DataFrame) -> pd.Series[int]:
    """Each team-season's number of games in the model frame."""
    games: pd.Series[int] = team_rows.groupby(TEAM_SEASON)["games"].first()
    return games


def reliability(team_rows: pd.DataFrame, series: list[str]) -> dict[str, dict[str, Any]]:
    """Block reliability: a team's first n games against its next n, per block size."""
    games = games_per_team_season(team_rows)
    game_index = team_rows["game_index"]
    curves: dict[str, dict[str, list[Any]]] = {
        name: {"n": [], "r": [], "ci_low": [], "ci_high": [], "pairs": []} for name in series
    }
    for block_size in BLOCK_SIZES:
        eligible = games[games >= 2 * block_size].index
        first_block = block_means(team_rows, series, game_index < block_size, eligible)
        second_block = block_means(
            team_rows,
            series,
            (game_index >= block_size) & (game_index < 2 * block_size),
            eligible,
        )
        for name in series:
            stats = pair_stats(first_block[name], second_block[name])
            curve = curves[name]
            curve["n"].append(block_size)
            for field in ("r", "ci_low", "ci_high", "pairs"):
                curve[field].append(stats[field])
    return curves


def split_half(team_rows: pd.DataFrame, series: list[str]) -> dict[str, dict[str, Any]]:
    """First half against second half of each team-season, stepped up by Spearman-Brown."""
    every_team_season = games_per_team_season(team_rows).index
    half = team_rows["games"] // 2
    game_index = team_rows["game_index"]
    first_half = block_means(team_rows, series, game_index < half, every_team_season)
    second_half = block_means(
        team_rows, series, game_index >= team_rows["games"] - half, every_team_season
    )
    results: dict[str, dict[str, Any]] = {}
    for name in series:
        stats = pair_stats(first_half[name], second_half[name])
        half_correlation = stats["r"]
        stepped_up = (
            None
            if half_correlation is None
            else rounded(2 * half_correlation / (1 + half_correlation))
        )
        results[name] = {**stats, "spearman_brown": stepped_up}
    return results


def season_pairs(team_rows: pd.DataFrame, series: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per team-season means, and the following season's means re-indexed to the season before.

    Row (team, s) of the second table holds the values of (team, s + 1), so aligning the two
    tables pairs each season with the next one for the same team.
    """
    every_team_season = team_rows.groupby(TEAM_SEASON).size().index
    all_games = team_rows["game_index"] >= 0
    means = block_means(team_rows, [*series, "win"], all_games, every_team_season)
    following = means.reset_index()
    following["season"] = following["season"] - 1
    return means, following.set_index(TEAM_SEASON)


def season_and_next(
    team_rows: pd.DataFrame, series: list[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], pd.DataFrame]:
    """Season-to-season reliability and next-season prediction, per series.

    Returns:
        Each series against itself next season, each series against next season's win rate,
        and the team-season table (each series, ``win`` and ``next_win``).
    """
    means, next_season_means = season_pairs(team_rows, series)
    stability: dict[str, dict[str, Any]] = {}
    prediction: dict[str, dict[str, Any]] = {}
    for name in series:
        stability[name] = pair_stats(means[name], next_season_means[name])
        prediction[name] = pair_stats(means[name], next_season_means["win"])
    team_seasons = means.join(next_season_means["win"].rename("next_win"), how="left")
    return stability, prediction, team_seasons


def next_games(team_rows: pd.DataFrame, series: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    """A team's first K games against its win rate over the next N, for each window K."""
    games = games_per_team_season(team_rows)
    game_index = team_rows["game_index"]
    results: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in series}
    for window in NEXT_GAME_WINDOWS:
        eligible = games[games >= window + NEXT_GAME_HORIZON].index
        window_means = block_means(team_rows, series, game_index < window, eligible)
        horizon_win_rate = block_means(
            team_rows,
            ["win"],
            (game_index >= window) & (game_index < window + NEXT_GAME_HORIZON),
            eligible,
        )
        for name in series:
            results[name][str(window)] = pair_stats(window_means[name], horizon_win_rate["win"])
    return results


def frame_seasons(frame: pd.DataFrame) -> list[int]:
    """The seasons in the model frame, in order."""
    return sorted(int(season) for season in frame["season"].unique())


def game_power(frame: pd.DataFrame, inputs: list[Input]) -> list[dict[str, Any]]:
    """Each input against the home-win label: r and AUC over all games, and r season by season."""
    seasons = frame_seasons(frame)
    label = frame["label"]
    records = []
    for model_input in inputs:
        values = frame[model_input.name]
        both_present = values.notna() & label.notna()
        overall = pair_stats(values, label)
        auc = None
        if both_present.sum() and label[both_present].nunique() == 2:
            auc = rounded(roc_auc_score(label[both_present], values[both_present]))
        by_season = []
        for season in seasons:
            in_season = frame["season"] == season
            by_season.append(pair_stats(values[in_season], label[in_season])["r"])
        records.append({"name": model_input.name, **overall, "auc": auc, "seasons": by_season})
    return records


def drift(frame: pd.DataFrame, names: list[str]) -> dict[str, Any]:
    """Standardised season means (z against all games) and missing share, per input and season."""
    seasons = frame_seasons(frame)
    overall_mean = frame[names].mean()
    overall_sd = frame[names].std()
    z_by_input: list[list[Any]] = []
    missing_by_input: list[list[Any]] = []
    for name in names:
        season_z, season_missing = [], []
        for season in seasons:
            season_values = frame.loc[frame["season"] == season, name]
            z_score = (
                (season_values.mean() - overall_mean[name]) / overall_sd[name]
                if overall_sd[name]
                else np.nan
            )
            season_z.append(rounded(z_score) if not pd.isna(z_score) else None)
            season_missing.append(rounded(season_values.isna().mean()))
        z_by_input.append(season_z)
        missing_by_input.append(season_missing)
    return {"seasons": seasons, "features": names, "z": z_by_input, "missing": missing_by_input}


def redundancy(frame: pd.DataFrame, names: list[str]) -> list[dict[str, Any]]:
    """Every pair of inputs at or above :data:`REDUNDANCY_THRESHOLD` absolute correlation, strongest first."""
    correlations = frame[names].corr(min_periods=1000).to_numpy(dtype=float)
    pairs: list[dict[str, Any]] = []
    for first_position, first in enumerate(names):
        for second_position in range(first_position + 1, len(names)):
            correlation = correlations[first_position, second_position]
            if not math.isnan(correlation) and abs(correlation) >= REDUNDANCY_THRESHOLD:
                pairs.append({"a": first, "b": names[second_position], "r": rounded(correlation)})
    pairs.sort(key=lambda pair: -abs(float(pair["r"])))
    return pairs


def production_run(connection: duckdb.DuckDBPyConnection) -> tuple[str, str] | None:
    """The run id and name of the adopted V2 walk-forward run, if it is recorded."""
    if not table_exists(connection, "meta", "model_runs"):
        return None
    found = connection.execute(
        "SELECT run_id, name FROM meta.model_runs WHERE run_id = ?", [ADOPTED_V2_RUN_ID]
    ).fetchone()
    return None if found is None else (str(found[0]), str(found[1]))


def production_model(connection: duckdb.DuckDBPyConnection) -> pd.Series[Any] | None:
    """The index row of the adopted V2 model's saved copy, if it is saved."""
    artifacts = model_store.load_artifacts(connection)
    if artifacts.empty:
        return None
    matching = artifacts[artifacts["artifact_id"] == model_store.ADOPTED_V2_ARTIFACT_ID]
    return None if matching.empty else matching.iloc[-1]


def calibration(connection: duckdb.DuckDBPyConnection) -> dict[str, Any] | None:
    """Calibration and Brier by season of the recorded walk-forward run of the model in use."""
    run = production_run(connection)
    if run is None:
        return None
    run_id, run_name = run
    predictions = connection.execute(
        "SELECT label, probability, season FROM meta.model_run_predictions WHERE run_id = ?",
        [run_id],
    ).df()
    edges = np.linspace(0.0, 1.0, CALIBRATION_BINS + 1)
    bin_of_game = np.clip(
        np.digitize(predictions["probability"], edges) - 1, 0, CALIBRATION_BINS - 1
    )
    bins = []
    for bin_number in range(CALIBRATION_BINS):
        in_bin = predictions[bin_of_game == bin_number]
        games_in_bin = len(in_bin)
        interval_low, interval_high = wilson(int(in_bin["label"].sum()), games_in_bin)
        bins.append(
            {
                "from": rounded(edges[bin_number]),
                "to": rounded(edges[bin_number + 1]),
                "n": games_in_bin,
                "predicted": rounded(in_bin["probability"].mean()) if games_in_bin else None,
                "observed": rounded(in_bin["label"].mean()) if games_in_bin else None,
                "ci_low": interval_low,
                "ci_high": interval_high,
            }
        )
    seasons = connection.execute(
        "SELECT season, brier, n_test FROM meta.model_run_seasons WHERE run_id = ? ORDER BY season",
        [run_id],
    ).df()
    return {
        "run": run_name,
        "games": len(predictions),
        "brier": rounded(brier_score_loss(predictions["label"], predictions["probability"])),
        "bins": bins,
        "seasons": [
            {
                "season": int(record["season"]),
                "brier": rounded(record["brier"]),
                "games": int(record["n_test"]),
            }
            for record in seasons.to_dict("records")
        ],
    }


def permutation(
    connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame, columns: list[str]
) -> dict[str, Any] | None:
    """Permutation importance of the saved model on its holdout: the Brier increase per input."""
    in_use = production_model(connection)
    if in_use is None:
        return None
    saved = model_store.load_model(connection, str(in_use["artifact_id"]))
    if set(saved.fitted.feature_columns) != set(columns):
        raise ValueError(
            "the pinned model's inputs differ from the page's V2 feature set: "
            f"model only {sorted(set(saved.fitted.feature_columns) - set(columns))}, "
            f"page only {sorted(set(columns) - set(saved.fitted.feature_columns))}"
        )
    model_inputs = frame[list(saved.fitted.feature_columns)]
    labels = frame["label"].astype(int)
    _, holdout_inputs, _, holdout_labels = train_test_split(
        model_inputs, labels, test_size=TEST_SHARE, random_state=SEED, shuffle=False
    )

    def holdout_brier(inputs: pd.DataFrame) -> float:
        probabilities = model_store.home_win_probabilities(saved.fitted, inputs)
        return float(brier_score_loss(holdout_labels, probabilities))

    base_brier = holdout_brier(holdout_inputs)
    recorded = in_use["test_brier"]
    if (
        recorded is not None
        and not pd.isna(recorded)
        and abs(base_brier - float(recorded)) > HOLDOUT_BRIER_TOLERANCE
    ):
        raise ValueError(f"holdout Brier {base_brier} does not reproduce the recorded {recorded}")
    random_generator = np.random.default_rng(SEED)
    importances = []
    for name in saved.fitted.feature_columns:
        brier_increases = []
        for _ in range(PERMUTATION_REPEATS):
            shuffled = holdout_inputs.copy()
            shuffled[name] = random_generator.permutation(holdout_inputs[name].to_numpy())
            brier_increases.append(holdout_brier(shuffled) - base_brier)
        importances.append(
            {
                "name": name,
                "delta_brier": rounded(np.mean(brier_increases)),
                "sd": rounded(np.std(brier_increases, ddof=1)),
            }
        )
    importances.sort(key=lambda importance: -float(importance["delta_brier"]))
    return {
        "artifact": str(in_use["name"]),
        "holdout_games": len(holdout_labels),
        "base_brier": rounded(base_brier),
        "repeats": PERMUTATION_REPEATS,
        "features": importances,
    }


def holdout_scores(artifact: Mapping[Any, Any] | pd.Series[Any]) -> dict[str, Any]:
    """A saved model's holdout scores: the metrics a recorded run stores."""
    games = artifact.get("test_games")
    return {
        "holdout_games": None if games is None or pd.isna(games) else int(games),
        "holdout_brier": rounded(artifact.get("test_brier")),
        "holdout_log_loss": rounded(artifact.get("test_log_loss")),
        "holdout_roc_auc": rounded(artifact.get("test_roc_auc")),
        "holdout_accuracy": rounded(artifact.get("test_accuracy")),
    }


def model_card(connection: duckdb.DuckDBPyConnection) -> dict[str, Any] | None:
    """The saved model in use: its training window, scores, versions and checksum."""
    artifact = production_model(connection)
    if artifact is None:
        return None
    return {
        "name": str(artifact["name"]),
        "saved_at": str(artifact["saved_at"]),
        "training_seasons": str(artifact["training_seasons"]),
        "training_rows": int(artifact["training_rows"]),
        "base_rate": rounded(artifact["base_rate"]),
        **holdout_scores(artifact),
        "features": len(json.loads(str(artifact["feature_columns"]))),
        "code_version": str(artifact["code_version"]),
        "dirty": bool(artifact["dirty"]),
        "data_versions": json.loads(str(artifact["data_versions"])),
        "environment": json.loads(str(artifact["environment"])),
        "sha256": str(artifact["sha256"])[:12],
    }


def experiments(connection: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Each pre-registered experiment: its selection and confirmation Brier differences."""
    if not table_exists(connection, "meta", "model_experiments"):
        return []
    period_rows = connection.execute(
        "SELECT experiment_id, suite, name, run_at, period, brier_difference, ci_low, ci_high, "
        "adopted FROM meta.model_experiments"
    ).df()

    def period_result(result: Any) -> dict[str, Any] | None:
        """One period's Brier difference and interval, or ``None`` when it was not scored."""
        if result is None:
            return None
        return {
            "delta": rounded(result.brier_difference),
            "ci_low": rounded(result.ci_low),
            "ci_high": rounded(result.ci_high),
        }

    records: list[dict[str, Any]] = []
    for _, experiment_rows in period_rows.groupby("experiment_id"):
        by_period = {result.period: result for result in experiment_rows.itertuples()}
        first = experiment_rows.iloc[0]
        records.append(
            {
                "suite": str(first["suite"]),
                "name": str(first["name"]),
                "run_at": str(first["run_at"]),
                "selection": period_result(by_period.get("selection")),
                "confirmation": period_result(by_period.get("confirmation")),
                "adopted": bool(first["adopted"]),
            }
        )
    records.sort(key=lambda record: record["run_at"], reverse=True)
    return records


def runs(connection: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Every recorded walk-forward run, newest first."""
    if not table_exists(connection, "meta", "model_runs"):
        return []
    recorded_runs = connection.execute(
        "SELECT run_at, name, code_version, dirty, games, brier, log_loss, roc_auc, accuracy "
        "FROM meta.model_runs ORDER BY run_at DESC"
    ).df()
    recorded_runs["run_at"] = recorded_runs["run_at"].astype(str)
    return [
        {str(field): rounded(value) for field, value in run.items()}
        for run in recorded_runs.to_dict("records")
    ]


def saved_models(connection: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Every saved model, newest first; ``in_use`` marks the one the model panels describe."""
    artifacts = model_store.load_artifacts(connection)
    in_use = production_model(connection)
    return [
        {
            "saved_at": str(artifact["saved_at"]),
            "name": str(artifact["name"]),
            "features": len(json.loads(str(artifact["feature_columns"]))),
            "training_rows": int(artifact["training_rows"]),
            **holdout_scores(artifact),
            "sha256": str(artifact["sha256"])[:12],
            "in_use": in_use is not None and artifact["artifact_id"] == in_use["artifact_id"],
        }
        for artifact in artifacts.to_dict("records")
    ]


TeamEra = tuple[int, str, int, int]
"""A row of ``silver.teams``: team id, name, first season and last season under that name."""


def team_name(team_eras: list[TeamEra], team_id: int, season: int) -> str:
    """The team's name in ``season`` (``silver.teams`` keeps one row per name and era)."""
    for era_team_id, name, first_season, last_season in team_eras:
        if era_team_id == team_id and first_season <= season <= last_season:
            return name
    return str(team_id)


def compute() -> DashboardData:
    """Compute every number the page shows, from the warehouse and the saved model."""
    warnings.filterwarnings("ignore")
    # Built before the read-only connection opens: the build holds its own read-write handle.
    game_features = get_feature_artifacts().game_features
    with connect(read_only=True) as connection:
        frame, columns = model_frame(connection, game_features)
        inputs = [classify(name) for name in columns]
        input_names = [model_input.name for model_input in inputs]
        team_rows = team_games(frame, inputs)
        series = sorted({model_input.series for model_input in inputs})
        team_eras: list[TeamEra] = [
            (int(team_id), str(name), int(first_season), int(last_season))
            for team_id, name, first_season, last_season in connection.execute(
                "SELECT team_id, team_name, first_season, last_season FROM silver.teams"
            ).fetchall()
        ]
        seasons = frame_seasons(frame)
        stability, prediction, team_seasons = season_and_next(team_rows, series)
        games = games_per_team_season(team_rows).to_dict()
        team_season_rows = []
        for record in team_seasons.reset_index().to_dict("records"):
            team_id, season = int(record["team_id"]), int(record["season"])
            team_season_rows.append(
                [
                    team_name(team_eras, team_id, season),
                    season,
                    int(games[(team_id, season)]),
                    rounded(record["win"]),
                    rounded(record["next_win"]),
                    *[rounded(record[name]) for name in series],
                ]
            )
        redundant = redundancy(frame, input_names)
        data: DashboardData = {
            "built": refresh_time(),
            "seasons": seasons,
            "kpi": {
                "games": len(frame),
                "team_seasons": len(team_seasons),
                "inputs": len(columns),
                "team_series": len(series),
                "base_rate": rounded(frame["label"].mean()),
                "min_team_games": MIN_TEAM_GAMES,
                "first_game": str(frame["game_date"].min().date()),
                "last_game": str(frame["game_date"].max().date()),
            },
            "inputs": [
                {
                    "name": model_input.name,
                    "kind": model_input.kind,
                    "series": model_input.series,
                    "definition": input_definition(model_input.name),
                }
                for model_input in inputs
            ],
            "series": {
                name: {
                    "kind": next(
                        model_input.kind
                        for model_input in inputs
                        if model_input.series == name and model_input.kind != "away"
                    ),
                    "carried_over": name in CARRIED_OVER,
                    "definition": series_definition(name),
                }
                for name in series
            },
            "game_power": game_power(frame, inputs),
            "reliability": reliability(team_rows, series),
            "split_half": split_half(team_rows, series),
            "season_stability": stability,
            "next_season": prediction,
            "next_games": next_games(team_rows, series),
            "next_games_settings": {
                "windows": list(NEXT_GAME_WINDOWS),
                "horizon": NEXT_GAME_HORIZON,
            },
            "team_seasons": {"columns": series, "rows": team_season_rows},
            "win_baseline": pair_stats(team_seasons["win"], team_seasons["next_win"]),
            "season_summary": [
                {
                    "season": season,
                    "games": len(frame[frame["season"] == season]),
                    "home_win_rate": rounded(frame.loc[frame["season"] == season, "label"].mean()),
                }
                for season in seasons
            ],
            "drift": drift(frame, input_names),
            "redundancy": redundant[:REDUNDANCY_SHOWN],
            "redundancy_total": len(redundant),
            "calibration": calibration(connection),
            "permutation": permutation(connection, frame, columns),
            "model_card": model_card(connection),
            "experiments": experiments(connection),
            "runs": runs(connection),
            "saved_models": saved_models(connection),
        }
    return data


def main() -> None:
    """Command-line entry point: compute (or reuse) the data and write the page."""
    run_builder(__doc__, FILES, compute)


if __name__ == "__main__":
    main()
