"""Predictive power of the win model's inputs: a dashboard separate from the stat-stability one.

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

import argparse
import datetime
import json
import math
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src import feature_sets, model_store
from src.data_pipeline import get_feature_artifacts
from src.run_models import SEED
from src.stat_stability import correlation_with_interval
from src.warehouse import connect

HERE = Path(__file__).parent
TEMPLATE = HERE / "feature_power_template.html"
OUTPUT = HERE / "feature_power_dashboard.html"
DATA_FILE = HERE / "feature_power_data.json"

FEATURE_SET_VERSION: Final[Literal["v1", "v2"]] = "v2"
KEYS = ["team_id", "season"]
MIN_TEAM_GAMES = 100
"""A team-season needs at least this many games in the model frame to count."""
BLOCK_SIZES = (5, 10, 15, 20, 30, 40, 50)
NEXT_GAME_WINDOWS = (10, 20, 30)
NEXT_GAME_HORIZON = 40
MIN_BLOCK_SHARE = 0.8
"""A block mean needs this share of its games present (a feature can be missing early on)."""
REDUNDANCY_THRESHOLD = 0.8
REDUNDANCY_SHOWN = 40
CALIBRATION_BINS = 10
PERMUTATION_REPEATS = 10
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
# The model panels describe the model in use. Runs and models saved from experiments that were
# not adopted are listed in the registries but never replace these two.
PRODUCTION_RUN = "v2 walk-forward"
PRODUCTION_MODEL = "v2 XGBoost (model search winner)"
"""The notebook's holdout: the last 40% of the games, in time order."""


class Input(NamedTuple):
    """One model input: its column name, its kind, and the team-view series it feeds."""

    name: str
    kind: str
    series: str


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


TEAM = "over the team's last 45 games"
START = "over the starter's last 45 starts"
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
    "consecutive_games_streak": "Days in a row the team has played without a day off.",
    "day_after_night": "1 when the team plays a day game the day after a night game, otherwise 0.",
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
    item = classify(name)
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
    }[item.kind]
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


def clean(value: object) -> Any:
    """JSON-safe scalar: NaN and infinity become None, numbers are rounded to 6 decimals."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) if math.isfinite(float(value)) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def pair_stats(x: pd.Series[float], y: pd.Series[float]) -> dict[str, Any]:
    """Pearson r of two series, aligned by index, with its 95% interval and pair count."""
    x, y = x.align(y, join="inner")
    ok = x.notna() & y.notna()
    r, low, high = correlation_with_interval(x[ok].to_numpy(float), y[ok].to_numpy(float))
    return {"r": clean(r), "ci_low": clean(low), "ci_high": clean(high), "pairs": int(ok.sum())}


def wilson(successes: int, total: int) -> tuple[float | None, float | None]:
    """Wilson 95% interval for a proportion."""
    if total == 0:
        return None, None
    z = 1.959964
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return clean(centre - half), clean(centre + half)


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
    frame = feature_sets.prepare_model_frame(game_features, lineup_features)
    feature_set = feature_sets.build_feature_set(
        FEATURE_SET_VERSION, lineup_columns, include_team_strength=True
    )
    feature_sets.require_pre_game_features(feature_set, allowed, lineup_columns)
    columns = list(feature_set.columns)
    teams = connection.execute(
        "SELECT game_pk AS gamePk, home_team_id, away_team_id FROM silver.games"
    ).df()
    frame = frame.merge(teams, on="gamePk", how="left", validate="1:1")
    if frame[["home_team_id", "away_team_id"]].isna().any().any():
        raise ValueError("model games without team ids in silver.games")
    if frame[feature_sets.SEASON_COLUMN].isna().any():
        raise ValueError("model games without a season")
    present = frame["season"].notna()
    if not (frame.loc[present, "season"] == frame.loc[present, feature_sets.SEASON_COLUMN]).all():
        raise ValueError("the frame's two season columns disagree")
    frame["season"] = frame[feature_sets.SEASON_COLUMN].astype(int)
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    frame["label"] = frame[feature_sets.LABEL_COLUMN].astype(float)
    return frame, columns


def team_games(frame: pd.DataFrame, inputs: list[Input]) -> pd.DataFrame:
    """One row per team-game: the team's own side of every team-view series, in game order."""
    views: dict[str, tuple[pd.Series[float], pd.Series[float]]] = {}
    for item in inputs:
        if item.kind == "away":
            continue
        if item.kind == "home":
            partner = "away_" + item.name[len("home_") :]
            if partner not in frame.columns:
                raise ValueError(f"{item.name} has no away partner")
            views[item.series] = (frame[item.name], frame[partner])
        elif item.kind in ("diff", "net"):
            views[item.series] = (frame[item.name], -frame[item.name])
        elif item.kind == "elo":
            views[item.series] = (frame[item.name], 1 - frame[item.name])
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
    for series, (home_values, away_values) in views.items():
        home[series] = home_values.to_numpy(float)
        away[series] = away_values.to_numpy(float)
    long = pd.concat([home, away], ignore_index=True)
    long = long.sort_values(["team_id", "season", "game_date", "game_pk"], kind="stable")
    long = long.reset_index(drop=True)
    long["k"] = long.groupby(KEYS).cumcount()
    long["games"] = long.groupby(KEYS)["k"].transform("size")
    return long[long["games"] >= MIN_TEAM_GAMES].reset_index(drop=True)


def block_means(
    long: pd.DataFrame, columns: list[str], mask: pd.Series[bool], eligible: pd.Index[Any]
) -> pd.DataFrame:
    """Per team-season mean of ``columns`` over the rows in ``mask``.

    A mean is kept only where the block holds at least :data:`MIN_BLOCK_SHARE` of its games
    with a value. ``eligible`` restricts the team-seasons (for blocks that need more games).
    """
    part = long.loc[mask, KEYS + columns]
    grouped = part.groupby(KEYS)[columns]
    means = grouped.mean()
    counts = grouped.count()
    needed = np.ceil(MIN_BLOCK_SHARE * part.groupby(KEYS).size())
    means = means.where(counts.ge(needed, axis=0))
    return means.loc[means.index.intersection(eligible)]


def season_index(long: pd.DataFrame) -> pd.DataFrame:
    """One row per team-season: its game count and the team's name."""
    return long.groupby(KEYS).agg(games=("games", "first")).reset_index()


def reliability(long: pd.DataFrame, series: list[str]) -> dict[str, dict[str, Any]]:
    """Block reliability: a team's first n games against its next n, per block size."""
    games = long.groupby(KEYS)["games"].first()
    curves: dict[str, dict[str, list[Any]]] = {
        s: {"n": [], "r": [], "ci_low": [], "ci_high": [], "pairs": []} for s in series
    }
    for n in BLOCK_SIZES:
        eligible = games[games >= 2 * n].index
        first = block_means(long, series, long["k"] < n, eligible)
        second = block_means(long, series, (long["k"] >= n) & (long["k"] < 2 * n), eligible)
        for s in series:
            stats = pair_stats(first[s], second[s])
            curve = curves[s]
            curve["n"].append(n)
            curve["r"].append(stats["r"])
            curve["ci_low"].append(stats["ci_low"])
            curve["ci_high"].append(stats["ci_high"])
            curve["pairs"].append(stats["pairs"])
    return curves


def split_half(long: pd.DataFrame, series: list[str]) -> dict[str, dict[str, Any]]:
    """First half against second half of each team-season, stepped up by Spearman-Brown."""
    games = long.groupby(KEYS)["games"].first()
    half = long["games"] // 2
    first = block_means(long, series, long["k"] < half, games.index)
    second = block_means(long, series, long["k"] >= long["games"] - half, games.index)
    results: dict[str, dict[str, Any]] = {}
    for s in series:
        stats = pair_stats(first[s], second[s])
        r = stats["r"]
        step_up = None if r is None else clean(2 * r / (1 + r))
        results[s] = {**stats, "spearman_brown": step_up}
    return results


def season_pairs(long: pd.DataFrame, series: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per team-season means, and the following season's means re-indexed to the season before.

    Row (team, s) of the second table holds the values of (team, s + 1), so aligning the two
    tables pairs each season with the next one for the same team.
    """
    everyone = long.groupby(KEYS).size().index
    means = block_means(long, [*series, "win"], long["k"] >= 0, everyone)
    following = means.reset_index()
    following["season"] = following["season"] - 1
    return means, following.set_index(KEYS)


def season_and_next(
    long: pd.DataFrame, series: list[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], pd.DataFrame]:
    """Season-to-season reliability and next-season prediction, per series."""
    means, next_values = season_pairs(long, series)
    stability: dict[str, dict[str, Any]] = {}
    prediction: dict[str, dict[str, Any]] = {}
    for s in series:
        stability[s] = pair_stats(means[s], next_values[s])
        prediction[s] = pair_stats(means[s], next_values["win"])
    table = means.join(next_values["win"].rename("next_win"), how="left")
    return stability, prediction, table


def next_games(long: pd.DataFrame, series: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    """A team's first K games against its win rate over the next N, for each window K."""
    games = long.groupby(KEYS)["games"].first()
    results: dict[str, dict[str, dict[str, Any]]] = {s: {} for s in series}
    for window in NEXT_GAME_WINDOWS:
        eligible = games[games >= window + NEXT_GAME_HORIZON].index
        first = block_means(long, series, long["k"] < window, eligible)
        target = block_means(
            long,
            ["win"],
            (long["k"] >= window) & (long["k"] < window + NEXT_GAME_HORIZON),
            eligible,
        )
        for s in series:
            results[s][str(window)] = pair_stats(first[s], target["win"])
    return results


def game_power(frame: pd.DataFrame, inputs: list[Input]) -> list[dict[str, Any]]:
    """Each input against the home-win label, overall and season by season."""
    seasons = sorted(int(s) for s in frame["season"].unique())
    label = frame["label"]
    rows = []
    for item in inputs:
        x = frame[item.name]
        ok = x.notna() & label.notna()
        overall = pair_stats(x, label)
        auc = None
        if ok.sum() and label[ok].nunique() == 2:
            auc = clean(roc_auc_score(label[ok], x[ok]))
        by_season = []
        for season in seasons:
            mask = frame["season"] == season
            by_season.append(pair_stats(x[mask], label[mask])["r"])
        rows.append({"name": item.name, **overall, "auc": auc, "seasons": by_season})
    return rows


def drift(frame: pd.DataFrame, names: list[str]) -> dict[str, Any]:
    """Standardised season means (z against all games) and missing share, per input and season."""
    seasons = sorted(int(s) for s in frame["season"].unique())
    overall_mean = frame[names].mean()
    overall_sd = frame[names].std()
    z_rows: list[list[Any]] = []
    missing_rows: list[list[Any]] = []
    for name in names:
        z_row, missing_row = [], []
        for season in seasons:
            part = frame.loc[frame["season"] == season, name]
            z = (
                (part.mean() - overall_mean[name]) / overall_sd[name]
                if overall_sd[name]
                else np.nan
            )
            z_row.append(clean(z) if not pd.isna(z) else None)
            missing_row.append(clean(part.isna().mean()))
        z_rows.append(z_row)
        missing_rows.append(missing_row)
    return {"seasons": seasons, "features": names, "z": z_rows, "missing": missing_rows}


def redundancy(frame: pd.DataFrame, names: list[str]) -> list[dict[str, Any]]:
    """The most correlated pairs of inputs, by absolute correlation."""
    matrix = frame[names].corr(min_periods=1000).to_numpy(dtype=float)
    pairs: list[dict[str, Any]] = []
    for i, first in enumerate(names):
        for j in range(i + 1, len(names)):
            value = matrix[i, j]
            if not math.isnan(value) and abs(value) >= REDUNDANCY_THRESHOLD:
                pairs.append({"a": first, "b": names[j], "r": clean(value)})
    pairs.sort(key=lambda pair: -abs(float(pair["r"])))
    return pairs


def table_exists(connection: duckdb.DuckDBPyConnection, schema: str, name: str) -> bool:
    """Whether ``schema.name`` exists in the warehouse."""
    row = connection.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_schema = ? AND table_name = ?",
        [schema, name],
    ).fetchone()
    return bool(row and row[0])


def production_run(connection: duckdb.DuckDBPyConnection) -> tuple[str, str] | None:
    """The run id and name of the newest recorded run of the model in use, if any."""
    if not table_exists(connection, "meta", "model_runs"):
        return None
    row = connection.execute(
        "SELECT run_id, name FROM meta.model_runs WHERE name = ? ORDER BY run_at DESC LIMIT 1",
        [PRODUCTION_RUN],
    ).fetchone()
    return None if row is None else (str(row[0]), str(row[1]))


def production_model(connection: duckdb.DuckDBPyConnection) -> pd.Series[Any] | None:
    """The index row of the newest saved copy of the model in use, if any."""
    artifacts = model_store.load_artifacts(connection)
    if artifacts.empty:
        return None
    matching = artifacts[artifacts["name"] == PRODUCTION_MODEL]
    return None if matching.empty else matching.sort_values("saved_at").iloc[-1]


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
    index = np.clip(np.digitize(predictions["probability"], edges) - 1, 0, CALIBRATION_BINS - 1)
    bins = []
    for b in range(CALIBRATION_BINS):
        part = predictions[index == b]
        n = len(part)
        low, high = wilson(int(part["label"].sum()), n)
        bins.append(
            {
                "from": clean(edges[b]),
                "to": clean(edges[b + 1]),
                "n": n,
                "predicted": clean(part["probability"].mean()) if n else None,
                "observed": clean(part["label"].mean()) if n else None,
                "ci_low": low,
                "ci_high": high,
            }
        )
    seasons = connection.execute(
        "SELECT season, brier, n_test FROM meta.model_run_seasons WHERE run_id = ? ORDER BY season",
        [run_id],
    ).df()
    return {
        "run": run_name,
        "games": len(predictions),
        "brier": clean(brier_score_loss(predictions["label"], predictions["probability"])),
        "bins": bins,
        "seasons": [
            {
                "season": int(record["season"]),
                "brier": clean(record["brier"]),
                "games": int(record["n_test"]),
            }
            for record in seasons.to_dict("records")
        ],
    }


def permutation(
    connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame, columns: list[str]
) -> dict[str, Any] | None:
    """Permutation importance of the saved model on its holdout: the Brier increase per input."""
    latest = production_model(connection)
    if latest is None:
        return None
    saved = model_store.load_model(connection, str(latest["artifact_id"]))
    x = frame[list(saved.fitted.feature_columns)]
    labels = frame["label"].astype(int)
    _, x_test, _, y_test = train_test_split(
        x, labels, test_size=TEST_SHARE, random_state=SEED, shuffle=False
    )
    base = brier_score_loss(y_test, model_store.home_win_probabilities(saved.fitted, x_test))
    recorded = latest["test_brier"]
    if recorded is not None and not pd.isna(recorded) and abs(base - float(recorded)) > 1e-9:
        raise ValueError(f"holdout Brier {base} does not reproduce the recorded {recorded}")
    rng = np.random.default_rng(SEED)
    rows = []
    for name in saved.fitted.feature_columns:
        deltas = []
        for _ in range(PERMUTATION_REPEATS):
            shuffled = x_test.copy()
            shuffled[name] = rng.permutation(x_test[name].to_numpy())
            deltas.append(
                brier_score_loss(y_test, model_store.home_win_probabilities(saved.fitted, shuffled))
                - base
            )
        rows.append(
            {
                "name": name,
                "delta_brier": clean(np.mean(deltas)),
                "sd": clean(np.std(deltas, ddof=1)),
            }
        )
    rows.sort(key=lambda row: -float(row["delta_brier"]))
    return {
        "artifact": str(latest["name"]),
        "holdout_games": len(y_test),
        "base_brier": clean(base),
        "repeats": PERMUTATION_REPEATS,
        "features": rows,
    }


def holdout_scores(row: Mapping[Any, Any] | pd.Series[Any]) -> dict[str, Any]:
    """A saved model's holdout scores: the metrics a recorded run stores."""
    games = row.get("test_games")
    return {
        "holdout_games": None if games is None or pd.isna(games) else int(games),
        "holdout_brier": clean(row.get("test_brier")),
        "holdout_log_loss": clean(row.get("test_log_loss")),
        "holdout_roc_auc": clean(row.get("test_roc_auc")),
        "holdout_accuracy": clean(row.get("test_accuracy")),
    }


def model_card(connection: duckdb.DuckDBPyConnection) -> dict[str, Any] | None:
    """The saved model in use: its training window, scores, versions and checksum."""
    row = production_model(connection)
    if row is None:
        return None
    return {
        "name": str(row["name"]),
        "saved_at": str(row["saved_at"]),
        "training_seasons": str(row["training_seasons"]),
        "training_rows": int(row["training_rows"]),
        "base_rate": clean(row["base_rate"]),
        **holdout_scores(row),
        "features": len(json.loads(str(row["feature_columns"]))),
        "code_version": str(row["code_version"]),
        "dirty": bool(row["dirty"]),
        "data_versions": json.loads(str(row["data_versions"])),
        "environment": json.loads(str(row["environment"])),
        "sha256": str(row["sha256"])[:12],
    }


def experiments(connection: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Each pre-registered experiment: its selection and confirmation Brier differences."""
    if not table_exists(connection, "meta", "model_experiments"):
        return []
    frame = connection.execute(
        "SELECT experiment_id, suite, name, run_at, period, brier_difference, ci_low, ci_high, "
        "adopted FROM meta.model_experiments"
    ).df()
    rows: list[dict[str, Any]] = []
    for _, group in frame.groupby("experiment_id"):
        by_period = {row.period: row for row in group.itertuples()}
        first = group.iloc[0]
        selection = by_period.get("selection")
        confirmation = by_period.get("confirmation")
        rows.append(
            {
                "suite": str(first["suite"]),
                "name": str(first["name"]),
                "run_at": str(first["run_at"]),
                "selection": None
                if selection is None
                else {
                    "delta": clean(selection.brier_difference),
                    "ci_low": clean(selection.ci_low),
                    "ci_high": clean(selection.ci_high),
                },
                "confirmation": None
                if confirmation is None
                else {
                    "delta": clean(confirmation.brier_difference),
                    "ci_low": clean(confirmation.ci_low),
                    "ci_high": clean(confirmation.ci_high),
                },
                "adopted": bool(first["adopted"]),
            }
        )
    rows.sort(key=lambda row: row["run_at"], reverse=True)
    return rows


def runs(connection: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Every recorded walk-forward run, newest first."""
    if not table_exists(connection, "meta", "model_runs"):
        return []
    frame = connection.execute(
        "SELECT run_at, name, code_version, dirty, games, brier, log_loss, roc_auc, accuracy "
        "FROM meta.model_runs ORDER BY run_at DESC"
    ).df()
    frame["run_at"] = frame["run_at"].astype(str)
    return [
        {str(key): clean(value) for key, value in row.items()} for row in frame.to_dict("records")
    ]


def saved_models(connection: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Every saved model, newest first; ``in_use`` marks the one the model panels describe."""
    artifacts = model_store.load_artifacts(connection)
    in_use = production_model(connection)
    return [
        {
            "saved_at": str(row["saved_at"]),
            "name": str(row["name"]),
            "features": len(json.loads(str(row["feature_columns"]))),
            "training_rows": int(row["training_rows"]),
            **holdout_scores(row),
            "sha256": str(row["sha256"])[:12],
            "in_use": in_use is not None and row["artifact_id"] == in_use["artifact_id"],
        }
        for row in artifacts.to_dict("records")
    ]


def team_name(names: list[tuple[int, str, int, int]], team_id: int, season: int) -> str:
    """The team's name in ``season``: silver.teams keeps one row per name and era."""
    for known_id, name, first, last in names:
        if known_id == team_id and first <= season <= last:
            return name
    return str(team_id)


def compute() -> dict[str, Any]:
    """Compute every number the page shows, from the warehouse and the saved model."""
    warnings.filterwarnings("ignore")
    # Built before the read-only connection opens: the build holds its own read-write handle.
    game_features = get_feature_artifacts().game_features
    with connect(read_only=True) as connection:
        frame, columns = model_frame(connection, game_features)
        inputs = [classify(name) for name in columns]
        long = team_games(frame, inputs)
        series = sorted({item.series for item in inputs})
        names = [
            (int(a), str(b), int(c), int(d))
            for a, b, c, d in connection.execute(
                "SELECT team_id, team_name, first_season, last_season FROM silver.teams"
            ).fetchall()
        ]
        seasons = sorted(int(s) for s in frame["season"].unique())
        stability, prediction, table = season_and_next(long, series)
        games = long.groupby(KEYS)["games"].first().to_dict()
        team_rows = []
        for record in table.reset_index().to_dict("records"):
            team_id, season = int(record["team_id"]), int(record["season"])
            team_rows.append(
                [
                    team_name(names, team_id, season),
                    season,
                    int(games[(team_id, season)]),
                    clean(record["win"]),
                    clean(record["next_win"]),
                    *[clean(record[s]) for s in series],
                ]
            )
        redundant = redundancy(frame, [item.name for item in inputs])
        data: dict[str, Any] = {
            "built": datetime.date.today().isoformat(),
            "seasons": seasons,
            "kpi": {
                "games": len(frame),
                "team_seasons": len(table),
                "inputs": len(columns),
                "team_series": len(series),
                "base_rate": clean(frame["label"].mean()),
                "min_team_games": MIN_TEAM_GAMES,
                "first_game": str(frame["game_date"].min().date()),
                "last_game": str(frame["game_date"].max().date()),
            },
            "inputs": [
                {
                    "name": item.name,
                    "kind": item.kind,
                    "series": item.series,
                    "definition": input_definition(item.name),
                }
                for item in inputs
            ],
            "series": {
                s: {
                    "kind": next(i.kind for i in inputs if i.series == s and i.kind != "away"),
                    "carried_over": s in CARRIED_OVER,
                    "definition": series_definition(s),
                }
                for s in series
            },
            "game_power": game_power(frame, inputs),
            "reliability": reliability(long, series),
            "split_half": split_half(long, series),
            "season_stability": stability,
            "next_season": prediction,
            "next_games": next_games(long, series),
            "next_games_settings": {
                "windows": list(NEXT_GAME_WINDOWS),
                "horizon": NEXT_GAME_HORIZON,
            },
            "team_seasons": {"columns": series, "rows": team_rows},
            "win_baseline": pair_stats(table["win"], table["next_win"]),
            "season_summary": [
                {
                    "season": season,
                    "games": len(frame[frame["season"] == season]),
                    "home_win_rate": clean(frame.loc[frame["season"] == season, "label"].mean()),
                }
                for season in seasons
            ],
            "drift": drift(frame, [item.name for item in inputs]),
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


def build(data: dict[str, Any]) -> None:
    """Write the page: the template with the data embedded."""
    page = TEMPLATE.read_text(encoding="utf-8").replace(
        "__DATA__", json.dumps(data, separators=(",", ":"))
    )
    OUTPUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(page) // 1024} KB)")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="rebuild the page from the saved data")
    arguments = parser.parse_args()
    if arguments.reuse:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    else:
        data = compute()
        DATA_FILE.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    build(data)


if __name__ == "__main__":
    main()
