"""Team-strength priors that carry across seasons: a Marcel-style prior and Elo.

Every other team feature is a rolling window that resets each season, so the model has
no view of a team before it has played, and March–May is left out of training. Two
priors fill that gap, both leakage-safe by construction:

1. **Marcel-style run-differential prior.** A team's run differential per game over the
   previous three seasons, weighted 5/4/3 (Tom Tango's Marcel weights) and regressed
   toward league average (0). In season it is blended with the season-to-date run
   differential, so a value exists from the first game and fades as games accumulate.
2. **Elo with a starting-pitcher adjustment** (after FiveThirtyEight's MLB model).
   Ratings update after every game, revert one-third toward 1500 between seasons, and
   give the home side 24 points at its own park (none at a neutral site, and the away side
   gets them when the game is played at the away team's park; :func:`venue_home_edges`).
   Seven-inning games shrink the rating gap by √(7/9). Each starter shifts his team's rating by
   ``pitcher_multiplier`` × (his rolling Game Score − his team's rolling starter Game
   Score), using Tango's Game Score v2 from the box-score starter line.

Results come from ``silver.games`` (2016 onward, with the box-score starters) plus
Retrosheet for the seasons the warehouse has no MLB games for (none at present), so the
priors see every season. Values are recorded *before* each game updates them.

``gold.team_strength``  one row per MLB game: each side's prior and blended run
differential per game, Elo before the game, starter adjustment, and the Elo home-win
probability.

CLI
---
    python -m src.features.team_strength          # build gold.team_strength
    python -m src.features.team_strength --check  # data-quality report, no writes
    python -m src.features.team_strength --tune   # parameter sweeps on seasons <= 2021, no writes
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import fetch_count, fetch_optional_float
from src.core.teams import fullname_to_retro
from src.warehouse.finished_later import TABLE as FINISHED_LATER_TABLE
from src.warehouse.finished_later import load_finished_later
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
    zero_rules,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/team_strength.py",
    "src/core/teams.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.team_strength"
TABLE: Final[str] = "gold.team_strength"

LAST_TUNING_SEASON: Final[int] = 2021
"""Parameters are tuned on seasons up to here; later seasons stay out of every choice."""


class MarcelPriorSettings(BaseModel):
    """The run-differential prior and its in-season blend."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    season_weights: tuple[float, ...] = (5.0, 4.0, 3.0)
    """Weights of the previous seasons, most recent first (Marcel)."""
    regression_games: float = 400.0
    """League-average (0 run differential) games added to the weighted games.

    In weighted-game units (a full prior season at weight 5 is 810). ``--tune`` on
    seasons <= 2021 (error predicting the next season's run differential per game):
    MSE 0.520 at 200, 0.514 at 400, 0.517 at 700, 0.545 at 1500.
    """
    blend_games: float = 60.0
    """Games of prior mixed with the season-to-date run differential.

    ``--tune`` on seasons <= 2021 (error predicting the rest of the season's run
    differential per game): MSE 0.607 at 30, 0.598 at 45 and 60, 0.607 at 90.
    """


class EloSettings(BaseModel):
    """Elo ratings with a starting-pitcher adjustment (FiveThirtyEight-style)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    mean_rating: float = 1500.0
    home_advantage: float = 24.0
    """Elo points for the home side (FiveThirtyEight)."""
    season_reversion: float = 1 / 3
    """Share of each rating's distance from the mean removed between seasons."""
    k_factor: float = 4.5
    """Rating points moved per unit of surprise, before the margin multiplier."""
    pitcher_multiplier: float = 2.5
    """Elo points per Game Score point of starter-vs-team difference (FiveThirtyEight: 4.7)."""
    game_score_decay: float = 0.05
    """Weight of the newest start in the rolling Game Scores."""
    league_game_score: float = 50.0
    """Starting value of a rolling Game Score (Game Score v2 is scaled to average ~50)."""
    margin_of_victory: bool = True
    """Scale each update by ``ln(|run margin| + 1)``, damped when the favourite wins
    (FiveThirtyEight's autocorrelation correction), so a blowout moves ratings more.

    Tuning (``--tune``, Elo Brier on 2017-2021 only; 2022-2024 held out):

    * margin of victory with K 4.5: 0.24050 vs 0.24092 without it at K 6 (held-out
      2022-2024: 0.24211 vs 0.24238). The K/multiplier/decay/home-advantage surface is
      flat (top settings within 0.00007), so the existing starter settings were kept.
    * no gain, not adopted: home advantage 16-32; a season-start blend with the Marcel
      prior (Elo already carries the previous seasons); rest (points per day of rest);
      shrinking a starter's rolling Game Score toward his staff's; and replacing or
      supplementing Game Score with pre-game xwOBA-allowed / K-BB% / Stuff+ z-scores (the
      best tuning-period setting was worse on 2022-2024).
    """


MARCEL: Final[MarcelPriorSettings] = MarcelPriorSettings()
ELO: Final[EloSettings] = EloSettings()

GAME_COLUMNS: Final[tuple[str, ...]] = (
    "game_pk", "season", "start_time", "home_team_id", "away_team_id", "home_score",
    "away_score", "home_sp_id", "away_sp_id", "home_sp_game_score", "away_sp_game_score",
    "counted",
)  # fmt: skip
"""Columns of the chronological game frame the priors are computed from. ``counted`` is False
for a game finished on a later day (:mod:`src.warehouse.finished_later`): it gets its pre-game
values but updates nothing."""

HOME_PARK_MIN_GAMES: Final[int] = 10
"""Scheduled home games a club must play at a venue in a season for it to count as a home park
(Dunedin and Buffalo in 2021, San Juan in 2003-04; not a one-off or an overseas series)."""
SCHEDULED_INNINGS: Final[int] = 9


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def game_score_v2(
    outs: pd.Series[float],
    strikeouts: pd.Series[float],
    walks: pd.Series[float],
    hits: pd.Series[float],
    runs: pd.Series[float],
    home_runs: pd.Series[float],
) -> pd.Series[float]:
    """Tom Tango's Game Score v2: ``40 + 2·outs + K − 2·BB − 2·H − 3·R − 6·HR``."""
    score: pd.Series[float] = (
        40 + 2 * outs + strikeouts - 2 * walks - 2 * hits - 3 * runs - 6 * home_runs
    )
    return score


def _mlb_games(
    connection: duckdb.DuckDBPyConnection, finished_later_games: AbstractSet[int] = frozenset()
) -> pd.DataFrame:
    games = connection.execute("""
        SELECT g.game_pk, CAST(g.season AS INTEGER) AS season, g.game_date AS start_time,
               g.home_team_id, g.away_team_id, g.home_score, g.away_score,
               b.homeSP_ID AS home_sp_id, b.awaySP_ID AS away_sp_id,
               b.homeSP_IP AS home_ip, b.homeSP_K AS home_k, b.homeSP_BB AS home_bb,
               b.homeSP_H AS home_h, b.homeSP_R AS home_r, b.homeSP_HR AS home_hr,
               b.awaySP_IP AS away_ip, b.awaySP_K AS away_k, b.awaySP_BB AS away_bb,
               b.awaySP_H AS away_h, b.awaySP_R AS away_r, b.awaySP_HR AS away_hr
        FROM silver.games g LEFT JOIN silver.game_boxscore b USING (game_pk)
    """).df()
    for side in ("home", "away"):
        games[f"{side}_sp_game_score"] = game_score_v2(
            (games[f"{side}_ip"] * 3).round(),
            games[f"{side}_k"],
            games[f"{side}_bb"],
            games[f"{side}_h"],
            games[f"{side}_r"],
            games[f"{side}_hr"],
        )
    games["counted"] = ~games["game_pk"].isin(finished_later_games)
    venues = venue_home_edges(connection)
    games = games.merge(venues, on="game_pk", how="left", validate="one_to_one")
    games["home_edge"] = games["home_edge"].fillna(1.0)
    games["innings_scale"] = np.sqrt(games["scheduled_innings"].fillna(SCHEDULED_INNINGS) / 9)
    return games[[*GAME_COLUMNS, "home_edge", "innings_scale"]]


def venue_home_edges_sql() -> str:
    """Per game: the share of the home advantage the listed home team gets, and its innings.

    A club's home parks in a season are the venues where it is scheduled for at least
    :data:`HOME_PARK_MIN_GAMES` home games. ``home_edge`` is 1 at a home park of the listed
    home team, -1 at one of the away team's (a game moved to the visitor's park), and 0
    elsewhere (neutral sites: overseas series, Field of Dreams, Rickwood Field, a game moved
    to a third club's park). Venues come from the published schedule, so they are known
    before the game; the counts use the whole season's schedule, which is set in advance
    apart from a few relocated games, and those never reach the threshold.
    """
    return f"""
        WITH schedule AS (
            SELECT game_pk, season, home_team_id, away_team_id, venue_id, scheduled_innings
            FROM bronze.mlb_schedule_info
        ),
        home_parks AS (
            SELECT season, home_team_id AS team_id, venue_id
            FROM schedule
            GROUP BY ALL
            HAVING count(*) >= {HOME_PARK_MIN_GAMES}
        )
        SELECT s.game_pk,
               CASE WHEN h.team_id IS NOT NULL THEN 1.0
                    WHEN a.team_id IS NOT NULL THEN -1.0
                    ELSE 0.0 END AS home_edge,
               s.scheduled_innings
        FROM schedule s
        LEFT JOIN home_parks h
          ON h.season = s.season AND h.team_id = s.home_team_id AND h.venue_id = s.venue_id
        LEFT JOIN home_parks a
          ON a.season = s.season AND a.team_id = s.away_team_id AND a.venue_id = s.venue_id
    """


def venue_home_edges(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """``game_pk``, ``home_edge`` and ``scheduled_innings`` (see :func:`venue_home_edges_sql`)."""
    return connection.execute(venue_home_edges_sql()).df()


def _retrosheet_games(
    connection: duckdb.DuckDBPyConnection, seasons: Sequence[int]
) -> pd.DataFrame:
    """Retrosheet results for ``seasons``, with team ids mapped through the MLB team names."""
    if not seasons:
        return pd.DataFrame(columns=[*GAME_COLUMNS, "home_edge", "innings_scale"])
    team_ids = {
        fullname_to_retro(name): int(team_id)
        for name, team_id in connection.execute(
            "SELECT DISTINCT home_team, home_team_id FROM silver.games"
        ).fetchall()
    }
    season_list = ", ".join(str(int(season)) for season in seasons)
    games = connection.execute(f"""
        SELECT CAST(season AS INTEGER) AS season,
               game_date + to_hours(13 + 4 * doubleheader) AS start_time,
               home_team, away_team, home_score, away_score,
               game_status IS DISTINCT FROM 'suspended' AS counted
        FROM bronze.retro_games
        WHERE season IN ({season_list}) AND home_score IS NOT NULL
    """).df()
    games["home_team_id"] = games.pop("home_team").map(team_ids)
    games["away_team_id"] = games.pop("away_team").map(team_ids)
    unmapped = int(games[["home_team_id", "away_team_id"]].isna().sum().sum())
    if unmapped:
        raise ValueError(f"{unmapped} Retrosheet team codes have no MLB team id")
    games["home_edge"] = 1.0
    games["innings_scale"] = 1.0
    for column in (
        "game_pk",
        "home_sp_id",
        "away_sp_id",
        "home_sp_game_score",
        "away_sp_game_score",
    ):
        games[column] = np.nan
    return games[[*GAME_COLUMNS, "home_edge", "innings_scale"]]


def load_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every completed regular-season game, oldest first.

    MLB games (with starters) come from the warehouse; seasons the warehouse lacks but
    Retrosheet has, up to the latest MLB season, are filled from Retrosheet (no starter
    lines, so no pitcher adjustment in those games). A game finished on a later day has
    ``counted`` False: :data:`silver.finished_later` for MLB games, Retrosheet's
    ``suspended`` status for the Retrosheet seasons.
    """
    mlb = _mlb_games(connection, load_finished_later(connection))
    mlb_seasons = set(mlb["season"].unique())
    retro_seasons = {
        int(season)
        for (season,) in connection.execute(
            "SELECT DISTINCT season FROM bronze.retro_games"
        ).fetchall()
    }
    missing = sorted(season for season in retro_seasons - mlb_seasons if season <= max(mlb_seasons))
    # concatenating an empty frame would turn every numeric column into ``object``
    games = (
        pd.concat([mlb, _retrosheet_games(connection, missing)], ignore_index=True)
        if missing
        else mlb
    )
    games["start_time"] = pd.to_datetime(games["start_time"])
    return games.sort_values(["start_time", "game_pk"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Marcel-style prior
# ---------------------------------------------------------------------------
def counted_games(frame: pd.DataFrame) -> pd.Series[bool]:
    """``frame``'s ``counted`` column as booleans (every game counts when it has none)."""
    if "counted" not in frame:
        return pd.Series(True, index=frame.index)
    counted: pd.Series[bool] = frame["counted"].astype(bool)
    return counted


def _optional_column(frame: pd.DataFrame, column: str) -> pd.Series[float]:
    """``frame[column]`` as floats, or 1.0 everywhere when the frame has no such column."""
    if column not in frame:
        return pd.Series(1.0, index=frame.index)
    values: pd.Series[float] = frame[column].astype(float)
    return values


def team_game_rows(games: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, team), in game order, with the team's runs scored and allowed."""
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(
            pd.DataFrame(
                {
                    "game_index": games.index,
                    "season": games["season"],
                    "is_home": side == "home",
                    "team_id": games[f"{side}_team_id"],
                    "runs_scored": games[f"{side}_score"],
                    "runs_allowed": games[f"{other}_score"],
                    "counted": counted_games(games),
                }
            )
        )
    rows = pd.concat(sides, ignore_index=True).sort_values(["game_index", "is_home"])
    rows["run_diff"] = rows["runs_scored"] - rows["runs_allowed"]
    return rows.reset_index(drop=True)


def season_totals(team_games: pd.DataFrame) -> pd.DataFrame:
    """Games and run differential per (season, team); games finished later count for nothing."""
    counted = team_games[counted_games(team_games)]
    return counted.groupby(["season", "team_id"], as_index=False).agg(
        games=("run_diff", "size"), run_diff=("run_diff", "sum")
    )


def marcel_prior(totals: pd.DataFrame, settings: MarcelPriorSettings = MARCEL) -> pd.DataFrame:
    """Each team's prior run differential per game for every season it played in.

    ``sum(w·RD) / (sum(w·G) + regression_games)`` over the previous seasons, so a season
    never informs its own prior. A team with no earlier seasons gets 0 (league average).
    """
    rows = []
    by_team = {team: frame.set_index("season") for team, frame in totals.groupby("team_id")}
    for season, team_id in totals[["season", "team_id"]].itertuples(index=False):
        history = by_team[team_id]
        weighted_diff = weighted_games = 0.0
        for lag, weight in enumerate(settings.season_weights, start=1):
            if season - lag in history.index:
                weighted_diff += weight * float(history.at[season - lag, "run_diff"])
                weighted_games += weight * float(history.at[season - lag, "games"])
        rows.append(
            {
                "season": season,
                "team_id": team_id,
                "prior_rd_pg": weighted_diff / (weighted_games + settings.regression_games),
            }
        )
    return pd.DataFrame(rows)


def blended_strength(
    team_games: pd.DataFrame, priors: pd.DataFrame, settings: MarcelPriorSettings = MARCEL
) -> pd.DataFrame:
    """Add ``prior_rd_pg`` and the lag-1 blend with the season-to-date run differential.

    ``strength_rd_pg = (prior · blend_games + RD so far) / (blend_games + games so far)``,
    where "so far" excludes the current game.
    """
    rows = team_games.merge(priors, on=["season", "team_id"], how="left")
    rows = rows.sort_values(["game_index", "is_home"]).reset_index(drop=True)
    counted = counted_games(rows)
    # a game finished on a later day adds nothing to the season so far
    rows["_counted_diff"] = rows["run_diff"].where(counted, 0.0)
    rows["_counted_games"] = counted.astype(int)
    grouped = rows.groupby(["team_id", "season"], sort=False)
    diff_so_far = grouped["_counted_diff"].cumsum() - rows["_counted_diff"]
    games_so_far = grouped["_counted_games"].cumsum() - rows["_counted_games"]
    rows = rows.drop(columns=["_counted_diff", "_counted_games"])
    rows["games_so_far"] = games_so_far
    rows["strength_rd_pg"] = (rows["prior_rd_pg"] * settings.blend_games + diff_so_far) / (
        settings.blend_games + games_so_far
    )
    return rows


# ---------------------------------------------------------------------------
# Elo with a starting-pitcher adjustment
# ---------------------------------------------------------------------------
def _margin_multiplier(margin: float, winner_gap: float) -> float:
    """FiveThirtyEight's margin-of-victory multiplier with its autocorrelation correction."""
    return float(np.log(margin + 1) * 2.2 / (winner_gap * 0.001 + 2.2))


def _reverted_to_mean(ratings: dict[int, float], settings: EloSettings) -> dict[int, float]:
    """Every team's rating moved ``season_reversion`` of the way back to the mean (new season)."""
    return {
        team: settings.mean_rating
        + (rating - settings.mean_rating) * (1 - settings.season_reversion)
        for team, rating in ratings.items()
    }


def _starter_adjustment(
    team: int,
    pitcher: float,
    pitcher_score: dict[int, float],
    team_score: dict[int, float],
    settings: EloSettings,
) -> float:
    """Rating points for the starter: his rolling Game Score above his team's (0 if unknown)."""
    if pd.isna(pitcher):
        return 0.0
    league = settings.league_game_score
    own = pitcher_score.get(int(pitcher), league)
    return settings.pitcher_multiplier * (own - team_score.get(team, league))


def _home_result(home_runs: float, away_runs: float) -> float:
    """1 for a home win, 0 for a home loss, 0.5 for a tie."""
    if home_runs > away_runs:
        return 1.0
    if home_runs < away_runs:
        return 0.0
    return 0.5


def _rating_shift(
    gap: float, home_probability: float, home_runs: float, away_runs: float, settings: EloSettings
) -> float:
    """Points the home team gains (the away team loses) from the game's result."""
    result = _home_result(home_runs, away_runs)
    multiplier = 1.0
    if settings.margin_of_victory and result != 0.5:
        winner_gap = gap if result == 1.0 else -gap
        multiplier = _margin_multiplier(abs(home_runs - away_runs), winner_gap)
    return settings.k_factor * multiplier * (result - home_probability)


def _update_game_scores(
    team: int,
    pitcher: float,
    game_score: float,
    pitcher_score: dict[int, float],
    team_score: dict[int, float],
    settings: EloSettings,
) -> None:
    """Fold a start's Game Score into the starter's and his team's rolling averages."""
    if pd.isna(pitcher) or pd.isna(game_score):
        return
    decay, league = settings.game_score_decay, settings.league_game_score
    key = int(pitcher)
    pitcher_score[key] = (1 - decay) * pitcher_score.get(key, league) + decay * game_score
    team_score[team] = (1 - decay) * team_score.get(team, league) + decay * game_score


def elo_ratings(games: pd.DataFrame, settings: EloSettings = ELO) -> pd.DataFrame:
    """Pre-game Elo, starter adjustments and home-win probability for every game.

    One pass in game order. Before each game the stored values are read; after it the
    team ratings and the rolling Game Scores are updated, so no game sees its own result.
    Team ratings are updated against the starter-adjusted expectation, so a team is not
    credited with a win its starter was expected to deliver. A game whose ``counted`` is False
    (finished on a later day) gets its pre-game values and updates nothing.

    Two optional columns default to 1: ``home_edge`` scales the home advantage (0 at a neutral
    site, -1 at the away team's park) and ``innings_scale`` (√(innings / 9)) shrinks the rating
    gap of a shortened scheduled game, since the better team's edge grows with innings played.
    """
    ratings: dict[int, float] = {}
    pitcher_score: dict[int, float] = {}
    team_score: dict[int, float] = {}
    season: int | None = None
    output = np.empty((len(games), 5))
    columns = zip(
        games["season"], games["home_team_id"], games["away_team_id"], games["home_score"],
        games["away_score"], games["home_sp_id"], games["away_sp_id"],
        games["home_sp_game_score"], games["away_sp_game_score"], counted_games(games),
        _optional_column(games, "home_edge"), _optional_column(games, "innings_scale"), strict=True,
    )  # fmt: skip
    for row, game in enumerate(columns):
        game_season, home, away, home_runs, away_runs, home_sp, away_sp, home_gs, away_gs = game[:9]
        counted, home_edge, innings_scale = bool(game[9]), float(game[10]), float(game[11])
        if game_season != season:
            season = game_season
            ratings = _reverted_to_mean(ratings, settings)
        home, away = int(home), int(away)

        # before the game: ratings, starter adjustments and the home-win probability
        home_adjustment = _starter_adjustment(home, home_sp, pitcher_score, team_score, settings)
        away_adjustment = _starter_adjustment(away, away_sp, pitcher_score, team_score, settings)
        home_rating = ratings.setdefault(home, settings.mean_rating)
        away_rating = ratings.setdefault(away, settings.mean_rating)
        gap = innings_scale * (
            home_rating
            + home_adjustment
            + home_edge * settings.home_advantage
            - away_rating
            - away_adjustment
        )
        home_probability = 1 / (1 + 10 ** (-gap / 400))
        output[row] = (home_rating, away_rating, home_adjustment, away_adjustment, home_probability)

        # after the game: ratings and the starters' rolling Game Scores
        if not counted:
            continue
        shift = _rating_shift(gap, home_probability, home_runs, away_runs, settings)
        ratings[home] = home_rating + shift
        ratings[away] = away_rating - shift
        _update_game_scores(home, home_sp, home_gs, pitcher_score, team_score, settings)
        _update_game_scores(away, away_sp, away_gs, pitcher_score, team_score, settings)
    return pd.DataFrame(
        output,
        columns=["home_elo_pre", "away_elo_pre", "home_sp_adj", "away_sp_adj", "elo_prob_home"],
        index=games.index,
    )


# ---------------------------------------------------------------------------
# The gold table
# ---------------------------------------------------------------------------
def team_strength_frame(
    games: pd.DataFrame,
    marcel: MarcelPriorSettings = MARCEL,
    elo: EloSettings = ELO,
) -> pd.DataFrame:
    """One row per game (every game in ``games``): both sides' priors, Elo and starter shift."""
    team_games = team_game_rows(games)
    strength = blended_strength(team_games, marcel_prior(season_totals(team_games), marcel), marcel)
    frame = games[["game_pk", "season", "start_time"]].copy()
    for side, is_home in (("home", True), ("away", False)):
        side_rows = strength[strength["is_home"] == is_home].set_index("game_index")
        for column in ("prior_rd_pg", "strength_rd_pg", "games_so_far"):
            frame[f"{side}_{column}"] = side_rows[column]
    return frame.join(elo_ratings(games, elo))


def build_team_strength(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``gold.team_strength`` (MLB games only) and return its row count."""
    frame = team_strength_frame(load_games(connection))
    frame = frame[frame["game_pk"].notna()].copy()
    frame["game_pk"] = frame["game_pk"].astype("int64")
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "silver.game_boxscore",
            "bronze.retro_games",
            "bronze.mlb_schedule_info",
            FINISHED_LATER_TABLE,
        ),
        builder=BUILDER_COMMAND,
    )
    connection.register("_team_strength", frame)
    try:
        return materialize_table(
            connection, build, "SELECT * FROM _team_strength ORDER BY start_time, game_pk"
        )
    finally:
        connection.unregister("_team_strength")


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class TeamStrengthQualityReport(BaseModel):
    """Coverage and sanity checks on ``gold.team_strength``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    mlb_games: int
    missing_games: int
    duplicate_games: int
    null_priors: int
    first_game_not_prior: int
    """A team's first game of a season must carry exactly its prior."""
    probability_out_of_range: int
    mean_elo: float | None
    """Elo is zero-sum, so its average stays at the mean rating."""
    mean_elo_prob_home: float | None


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "missing_games",
    "duplicate_games",
    "null_priors",
    "first_game_not_prior",
    "probability_out_of_range",
)


def quality_report(connection: duckdb.DuckDBPyConnection) -> TeamStrengthQualityReport:
    """Compute :class:`TeamStrengthQualityReport` (read-only)."""
    return TeamStrengthQualityReport(
        rows=fetch_count(connection, f"SELECT count(*) FROM {TABLE}"),
        mlb_games=fetch_count(connection, "SELECT count(*) FROM silver.games"),
        missing_games=fetch_count(
            connection,
            f"SELECT count(*) FROM silver.games g ANTI JOIN {TABLE} t USING (game_pk)",
        ),
        duplicate_games=fetch_count(
            connection,
            f"SELECT count(*) FROM (SELECT game_pk FROM {TABLE} GROUP BY 1 HAVING count(*) > 1)",
        ),
        null_priors=fetch_count(
            connection,
            f"SELECT count(*) FROM {TABLE} WHERE home_prior_rd_pg IS NULL OR away_prior_rd_pg IS NULL "
            "OR home_strength_rd_pg IS NULL OR away_strength_rd_pg IS NULL",
        ),
        first_game_not_prior=fetch_count(
            connection,
            f"""SELECT count(*) FROM {TABLE}
                WHERE (home_games_so_far = 0 AND abs(home_strength_rd_pg - home_prior_rd_pg) > 1e-9)
                   OR (away_games_so_far = 0 AND abs(away_strength_rd_pg - away_prior_rd_pg) > 1e-9)""",
        ),
        probability_out_of_range=fetch_count(
            connection,
            f"SELECT count(*) FROM {TABLE} WHERE NOT (elo_prob_home > 0 AND elo_prob_home < 1)",
        ),
        mean_elo=fetch_optional_float(
            connection, f"SELECT avg((home_elo_pre + away_elo_pre) / 2) FROM {TABLE}"
        ),
        mean_elo_prob_home=fetch_optional_float(
            connection, f"SELECT avg(elo_prob_home) FROM {TABLE}"
        ),
    )


def build() -> None:
    """Build ``gold.team_strength`` and enforce its data-quality gates."""
    with connect() as connection:
        logger.info("Team strength (Marcel prior + Elo)")
        rows = build_team_strength(connection)
        logger.info("  %s  %s rows", TABLE, f"{rows:,}")
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        rules = [
            *zero_rules(report, QUALITY_ZERO_CHECKS),
            range_rule("mean_elo", report.mean_elo, 1490, 1510),
            range_rule("mean_elo_prob_home", report.mean_elo_prob_home, 0.50, 0.56),
        ]
        enforce_quality_rules(connection, TABLE, rules)


# ---------------------------------------------------------------------------
# Tuning (seasons <= LAST_TUNING_SEASON only)
# ---------------------------------------------------------------------------
def _brier(probabilities: pd.Series[float], outcomes: pd.Series[float]) -> float:
    return float(((probabilities - outcomes) ** 2).mean())


def tune_prior(games: pd.DataFrame) -> pd.DataFrame:
    """Errors of the prior and the blend against what followed, per parameter value.

    ``prior_mse`` scores the prior against the season's run differential per game (seasons
    with three earlier seasons and a full schedule); ``blend_mse`` scores the in-season
    blend against the rest of that season's run differential per game.
    """
    team_games = team_game_rows(games[games["season"] <= LAST_TUNING_SEASON])
    totals = season_totals(team_games)
    first = int(totals["season"].min())
    rows = []
    for regression in (200.0, 400.0, 700.0, 1000.0, 1500.0, 2500.0):
        settings = MarcelPriorSettings(regression_games=regression)
        priors = marcel_prior(totals, settings).merge(totals, on=["season", "team_id"])
        scored = priors[(priors["season"] >= first + 3) & (priors["games"] >= 150)]
        rows.append(
            {
                "parameter": "regression_games",
                "value": regression,
                "mse": float(
                    ((scored["prior_rd_pg"] - scored["run_diff"] / scored["games"]) ** 2).mean()
                ),
            }
        )
    priors = marcel_prior(totals, MARCEL)
    for blend in (15.0, 30.0, 45.0, 60.0, 90.0, 135.0):
        settings = MarcelPriorSettings(regression_games=MARCEL.regression_games, blend_games=blend)
        strength = blended_strength(team_games, priors, settings)
        grouped = strength.groupby(["team_id", "season"], sort=False)
        rest_diff = (
            grouped["run_diff"].transform("sum")
            - grouped["run_diff"].cumsum()
            + strength["run_diff"]
        )
        rest_games = grouped["run_diff"].transform("size") - strength["games_so_far"]
        scored = strength[(strength["season"] >= first + 1) & (rest_games >= 20)]
        target = (rest_diff / rest_games)[scored.index]
        rows.append(
            {
                "parameter": "blend_games",
                "value": blend,
                "mse": float(((scored["strength_rd_pg"] - target) ** 2).mean()),
            }
        )
    return pd.DataFrame(rows)


def tune_elo(games: pd.DataFrame) -> pd.DataFrame:
    """Elo Brier score on seasons 2017..LAST_TUNING_SEASON for a grid of parameters."""
    history = games[games["season"] <= LAST_TUNING_SEASON]
    scored = (history["season"] >= 2017) & (history["home_score"] != history["away_score"])
    outcome = (history["home_score"] > history["away_score"]).astype(float)[scored]
    rows = []
    grid = itertools.product((False, True), (3.5, 4.5, 6.0), (1.5, 2.5, 4.7), (0.05, 0.1))
    for margin, k_factor, multiplier, decay in grid:
        settings = EloSettings(
            margin_of_victory=margin,
            k_factor=k_factor,
            pitcher_multiplier=multiplier,
            game_score_decay=decay,
        )
        probability = elo_ratings(history, settings)["elo_prob_home"][scored]
        rows.append(
            {
                "margin_of_victory": margin,
                "k_factor": k_factor,
                "pitcher_multiplier": multiplier,
                "game_score_decay": decay,
                "brier": _brier(probability, outcome),
            }
        )
    return pd.DataFrame(rows).sort_values("brier")


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_strength`` (the Marcel prior and Elo).

    ``--check`` prints its gates (read-only).
    """
    parser = argparse.ArgumentParser(description="Build team-strength priors (Marcel + Elo)")
    parser.add_argument("--check", action="store_true", help="data-quality report, no writes")
    parser.add_argument(
        "--tune", action="store_true", help=f"parameter sweeps on seasons <= {LAST_TUNING_SEASON}"
    )
    arguments = parser.parse_args(argv)
    if arguments.check or arguments.tune:
        with connect(read_only=True) as connection:
            if arguments.check:
                print("dq:", quality_report(connection).model_dump())
            if arguments.tune:
                games = load_games(connection)
                print(tune_prior(games).to_string(index=False))
                print(tune_elo(games).head(12).to_string(index=False))
        return 0
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
