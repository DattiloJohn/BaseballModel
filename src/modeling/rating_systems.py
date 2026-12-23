"""Team rating systems tried against Elo (testing plan Phase 2, 2026-12-12; experiments only).

In plain words: other tested ways of rating how strong each team is.

Each function takes the games in play order (:func:`src.modeling.rating_inputs.load_rating_games`)
and returns one pre-game number per game, positive for the home side. A rating is read before its
game and updated after it, and a game finished on a later day updates nothing. Anything one game
moves for other clubs (league-wide terms, the Kalman covariance) moves once a day, after the
day's games.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator
from typing import Any, Final, Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy import sparse
from scipy.special import ndtr

from src.features.team_strength import (
    ELO,
    EloSettings,
    _rating_shift,
    _reverted_to_mean,
    _starter_adjustment,
    _update_game_scores,
    elo_ratings,
)

Ratings = NDArray[np.float64]

RUNS_PER_TEAM: Final[float] = 4.8
RUNS_PER_BATTER: Final[float] = 0.12
MARGIN_SD: Final[float] = 4.3
LEAGUE_GAIN: Final[float] = 0.002
"""Gain of the league-wide terms (run level, home edge) of the score-driven filters."""
STARTER_DISPERSION: Final[float] = 4.0
PI_BASE_SCALE: Final[float] = 3.0
BT_HOME: Final[float] = 0.16
"""Home advantage in log-odds (a 54% home side), the Bradley-Terry filter's fixed term."""
TRUESKILL_HOME: Final[float] = 0.14
KALMAN_HOME: Final[float] = 0.1
"""Home advantage in margin standard deviations."""


class _Settings(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class PiSettings(_Settings):
    """Pi-ratings (Constantinou and Fenton, 2013), with a season reversion."""

    learning_rate: float
    catch_up: float
    reversion: float


class GasSettings(_Settings):
    """Score-driven run-scoring ratings; ``dispersion`` ``None`` is Poisson."""

    update: float
    reversion: float
    dispersion: float | None


class DixonColesSettings(_Settings):
    """Time-weighted Poisson attack and defence, refitted every ``refit_days``."""

    half_life_days: float
    ridge: float
    refit_days: int = 7


class StarterSettings(_Settings):
    """Score-driven starter ratings on runs per batter, in Elo points."""

    update: float
    reversion: float
    points: float


class KalmanSettings(_Settings):
    """Random-walk team strength observed through the run margin."""

    drift: float
    reversion: float
    prior_variance: float


class BradleyTerrySettings(_Settings):
    """Dynamic Bradley-Terry over teams and starting pitchers."""

    team_variance: float
    pitcher_variance: float
    drift: float
    reversion: float = 1 / 3


class TrueSkillSettings(_Settings):
    """Two-player TrueSkill with a performance standard deviation of 1."""

    prior_sd: float
    drift_sd: float
    reversion: float


def _rows(games: pd.DataFrame, *extra: str) -> Iterator[tuple[Any, ...]]:
    """``(season, day, home, away, home_score, away_score, counted, home_edge, *extra)``."""
    columns = (
        "season", "day", "home_team_id", "away_team_id", "home_score", "away_score",
        "counted", "home_edge", *extra,
    )  # fmt: skip
    return zip(*(games[column].to_numpy() for column in columns), strict=True)


def _expected_margin(rating: float) -> float:
    return math.copysign(10 ** (abs(rating) / PI_BASE_SCALE) - 1, rating)


def pi_ratings(games: pd.DataFrame, settings: PiSettings) -> Ratings:
    """Expected run margin from separate home and away ratings.

    A park that is only partly the listed home team's (``home_edge`` below 1) blends the
    two ratings, and updates them in the same proportions.
    """
    home_ratings: dict[int, float] = defaultdict(float)
    road_ratings: dict[int, float] = defaultdict(float)
    keep, season = 1 - settings.reversion, None
    output = np.empty(len(games))
    for row, (year, _, home, away, scored, allowed, counted, edge) in enumerate(_rows(games)):
        if year != season:
            season = year
            for table in (home_ratings, road_ratings):
                for team in table:
                    table[team] *= keep
        share = (1 + edge) / 2
        home_rating = share * home_ratings[home] + (1 - share) * road_ratings[home]
        away_rating = share * road_ratings[away] + (1 - share) * home_ratings[away]
        expected = _expected_margin(home_rating) - _expected_margin(away_rating)
        output[row] = expected
        if not counted:
            continue
        error = (scored - allowed) - expected
        step = settings.learning_rate * PI_BASE_SCALE * math.log10(1 + abs(error))
        step = math.copysign(step, error)
        main = share + settings.catch_up * (1 - share)
        other = (1 - share) + settings.catch_up * share
        home_ratings[home] += step * main
        road_ratings[home] += step * other
        road_ratings[away] -= step * main
        home_ratings[away] -= step * other
    return output


def gas_ratings(games: pd.DataFrame, settings: GasSettings) -> Ratings:
    """Log expected runs of the home side minus the away side's, updated by the count score."""
    attack: dict[int, float] = defaultdict(float)
    defence: dict[int, float] = defaultdict(float)
    level, home_term = math.log(RUNS_PER_TEAM), 0.02
    level_score = home_score_sum = 0.0
    inverse = 0.0 if settings.dispersion is None else 1 / settings.dispersion
    season = day = None
    output = np.empty(len(games))
    for row, game in enumerate(_rows(games, "innings_scale")):
        year, date, home, away, scored, allowed, counted, edge, scale = game
        if date != day:
            day = date
            level += LEAGUE_GAIN * level_score
            home_term += LEAGUE_GAIN * home_score_sum
            level_score = home_score_sum = 0.0
        if year != season:
            season = year
            for table in (attack, defence):
                for team in table:
                    table[team] *= 1 - settings.reversion
        home_log = level + attack[home] - defence[away] + home_term * edge
        away_log = level + attack[away] - defence[home]
        output[row] = home_log - away_log
        if not counted:
            continue
        exposure = scale**2  # scheduled innings over nine
        home_mean, away_mean = math.exp(home_log) * exposure, math.exp(away_log) * exposure
        home_score = (scored - home_mean) / (1 + inverse * home_mean)
        away_score = (allowed - away_mean) / (1 + inverse * away_mean)
        attack[home] += settings.update * home_score
        defence[away] -= settings.update * home_score
        attack[away] += settings.update * away_score
        defence[home] -= settings.update * away_score
        level_score += home_score + away_score
        home_score_sum += edge * home_score
    return output


def _poisson_design(games: pd.DataFrame, teams: NDArray[np.int64]) -> sparse.csr_matrix:
    """Two rows per game (home batting, then away): level, home term, attack, defence."""
    count, width = len(games), 2 + 2 * len(teams)
    home = np.searchsorted(teams, games["home_team_id"].to_numpy())
    away = np.searchsorted(teams, games["away_team_id"].to_numpy())
    edge = games["home_edge"].to_numpy(dtype=float)
    rows = np.repeat(np.arange(2 * count), 4)
    columns = np.empty((2 * count, 4), dtype=np.int64)
    values = np.ones((2 * count, 4))
    for offset, batting, fielding in ((0, home, away), (1, away, home)):
        half = slice(offset, None, 2)
        columns[half] = np.column_stack(
            [np.zeros(count), np.ones(count), 2 + batting, 2 + len(teams) + fielding]
        )
        values[half, 1] = edge if offset == 0 else 0.0
        values[half, 3] = -1.0
    return sparse.csr_matrix((values.ravel(), (rows, columns.ravel())), shape=(2 * count, width))


def _fit_poisson(
    design: sparse.csr_matrix,
    runs: Ratings,
    weights: Ratings,
    exposure: Ratings,
    penalty: Ratings,
    start: Ratings,
) -> Ratings:
    """Penalised weighted Poisson regression by Newton's method from ``start``."""
    coefficients = start.copy()
    for _ in range(25):
        mean = exposure * np.exp(design @ coefficients)
        gradient = design.T @ (weights * (runs - mean)) - penalty * coefficients
        curvature = (design.T @ design.multiply((weights * mean)[:, None])).toarray()
        step = np.linalg.solve(curvature + np.diag(penalty), gradient)
        coefficients += step
        if np.abs(step).max() < 1e-6:
            break
    return coefficients


def dixon_coles(games: pd.DataFrame, settings: DixonColesSettings) -> Ratings:
    """Log expected runs, home minus away, from the latest refit before the game's block.

    Each refit uses counted games dated before the block of ``refit_days`` days, weighted
    ``0.5 ** (age / half_life_days)``. Runs are independent Poisson (baseball has no
    low-score correlation term to correct).
    """
    teams = np.unique(games[["home_team_id", "away_team_id"]].to_numpy())
    design = _poisson_design(games, teams)
    runs = games[["home_score", "away_score"]].to_numpy(dtype=float).ravel()
    exposure = np.repeat(games["innings_scale"].to_numpy(dtype=float) ** 2, 2)
    days = games["day"].to_numpy().astype("datetime64[D]").astype(np.int64)
    counted = games["counted"].to_numpy(dtype=bool)
    penalty = np.r_[0.0, 0.0, np.full(2 * len(teams), settings.ridge)]
    coefficients = np.r_[math.log(RUNS_PER_TEAM), np.zeros(1 + 2 * len(teams))]
    blocks = (days - days.min()) // settings.refit_days
    output = np.zeros(len(games))
    for block in np.unique(blocks):
        now = blocks == block
        start = days.min() + block * settings.refit_days
        past = counted & (days < start) & (days >= start - 8 * settings.half_life_days)
        if past.any():
            rows = np.flatnonzero(np.repeat(past, 2))
            age = np.repeat(start - days[past], 2)
            coefficients = _fit_poisson(
                design[rows],
                runs[rows],
                0.5 ** (age / settings.half_life_days),
                exposure[rows],
                penalty,
                coefficients,
            )
        linear = design[np.flatnonzero(np.repeat(now, 2))] @ coefficients
        output[now] = linear[0::2] - linear[1::2]
    return output


class StarterModel(Protocol):
    """How an Elo pass values tonight's starters."""

    def new_day(self) -> None:
        """Move anything league-wide."""

    def new_season(self) -> None:
        """Reset between seasons."""

    def adjustment(self, team: int, pitcher: float) -> float:
        """Rating points this starter adds to ``team``."""

    def update(self, team: int, pitcher: float, game: Any) -> None:
        """Learn from the start: ``game`` is (Game Score, runs allowed, batters faced)."""


class GameScoreStarters:
    """Elo's own rolling Game Score adjustment (the reference the copy is checked against)."""

    def __init__(self, settings: EloSettings = ELO) -> None:
        """Start every pitcher and team at the league Game Score."""
        self.settings = settings
        self.pitchers: dict[int, float] = {}
        self.teams: dict[int, float] = {}

    def new_day(self) -> None:
        """Nothing league-wide to move."""

    def new_season(self) -> None:
        """Game Scores carry over."""

    def adjustment(self, team: int, pitcher: float) -> float:
        """Rating points for this starter."""
        return _starter_adjustment(team, pitcher, self.pitchers, self.teams, self.settings)

    def update(self, team: int, pitcher: float, game: Any) -> None:
        """Fold in the start's Game Score."""
        _update_game_scores(team, pitcher, game[0], self.pitchers, self.teams, self.settings)


class ScoreDrivenStarters:
    """Each pitcher's log runs-per-batter against the league (higher is worse)."""

    def __init__(self, settings: StarterSettings, team_decay: float = ELO.game_score_decay) -> None:
        """Start every pitcher and team at the league rate."""
        self.settings, self.team_decay = settings, team_decay
        self.pitchers: dict[int, float] = defaultdict(float)
        self.teams: dict[int, float] = defaultdict(float)
        self.level, self.level_score = math.log(RUNS_PER_BATTER), 0.0

    def new_day(self) -> None:
        """Move the league rate by the previous day's starts."""
        self.level += LEAGUE_GAIN * self.level_score / 10
        self.level_score = 0.0

    def new_season(self) -> None:
        """Pull every rating toward the league."""
        for table in (self.pitchers, self.teams):
            for key in table:
                table[key] *= 1 - self.settings.reversion

    def adjustment(self, team: int, pitcher: float) -> float:
        """Rating points for a starter better than his club's recent starters."""
        if math.isnan(pitcher):
            return 0.0
        return self.settings.points * (self.teams[team] - self.pitchers[int(pitcher)])

    def update(self, team: int, pitcher: float, game: Any) -> None:
        """Score the start: runs allowed against those expected of the batters faced."""
        runs, batters = game[1], game[2]
        if math.isnan(pitcher) or not batters > 0 or math.isnan(runs):
            return
        key = int(pitcher)
        expected = batters * math.exp(self.level + self.pitchers[key])
        score = (runs - expected) / (1 + expected / STARTER_DISPERSION)
        self.pitchers[key] += self.settings.update * score
        self.teams[team] += self.team_decay * (self.pitchers[key] - self.teams[team])
        self.level_score += score


def elo_with_starters(
    games: pd.DataFrame, starters: StarterModel, settings: EloSettings = ELO
) -> Ratings:
    """:func:`~src.features.team_strength.elo_ratings` with another starter adjustment.

    Returns the home side's pre-game log-odds. The team-rating arithmetic is the engine's own
    helpers; with :class:`GameScoreStarters` it reproduces Elo exactly (tested).
    """
    ratings: dict[int, float] = {}
    season = day = None
    output = np.empty(len(games))
    extra = (
        "innings_scale", "home_sp_id", "away_sp_id", "home_sp_game_score", "home_sp_r",
        "home_sp_bf", "away_sp_game_score", "away_sp_r", "away_sp_bf",
    )  # fmt: skip
    for row, game in enumerate(_rows(games, *extra)):
        year, date, home, away, scored, allowed, counted, edge, scale = game[:9]
        home_sp, away_sp = float(game[9]), float(game[10])
        home, away = int(home), int(away)
        if date != day:
            day = date
            starters.new_day()
        if year != season:
            season = year
            ratings = _reverted_to_mean(ratings, settings)
            starters.new_season()
        home_rating = ratings.setdefault(home, settings.mean_rating)
        away_rating = ratings.setdefault(away, settings.mean_rating)
        gap = float(scale) * (
            home_rating
            + starters.adjustment(home, home_sp)
            + float(edge) * settings.home_advantage
            - away_rating
            - starters.adjustment(away, away_sp)
        )
        probability = 1 / (1 + 10 ** (-gap / 400))
        output[row] = gap * math.log(10) / 400
        if not counted:
            continue
        shift = _rating_shift(gap, probability, scored, allowed, settings)
        ratings[home] = home_rating + shift
        ratings[away] = away_rating - shift
        starters.update(home, home_sp, game[11:14])
        starters.update(away, away_sp, game[14:17])
    return output


def segment_elo(games: pd.DataFrame, segment: str, settings: EloSettings) -> Ratings:
    """Elo of one part of the game (``early``: innings 1-5, ``late``: the rest), team only.

    A game with no such part (``late_played`` False), or without inning scores (the season Elo
    takes from Retrosheet), updates nothing.
    """
    played = games[f"home_{segment}"].notna() & (games["late_played"] | (segment == "early"))
    frame = games.assign(
        home_score=games[f"home_{segment}"],
        away_score=games[f"away_{segment}"],
        home_sp_id=np.nan,
        away_sp_id=np.nan,
        counted=games["counted"] & played,
    )
    probability = elo_ratings(frame, settings)["elo_prob_home"].to_numpy()
    log_odds: Ratings = np.log(probability / (1 - probability))
    return log_odds


def kalman_margin(games: pd.DataFrame, settings: KalmanSettings) -> Ratings:
    """Expected margin over its predictive spread, from a Kalman filter on team strengths.

    The covariance links every team, so one game moves clubs that did not play it: a day's
    results are therefore absorbed only after the whole day.
    """
    teams = np.unique(games[["home_team_id", "away_team_id"]].to_numpy())
    index = {team: position for position, team in enumerate(teams)}
    mean = np.zeros(len(teams))
    covariance = np.eye(len(teams)) * settings.prior_variance
    keep = 1 - settings.reversion
    refill = settings.reversion * (2 - settings.reversion) * settings.prior_variance
    pending: list[tuple[int, int, float, float]] = []
    season = day = None
    output = np.empty(len(games))
    for row, (year, date, home, away, scored, allowed, counted, edge) in enumerate(_rows(games)):
        if date != day:
            day = date
            for first, second, margin, home_term in pending:
                along = covariance[:, first] - covariance[:, second]
                gain = along / (along[first] - along[second] + 1.0)
                mean += gain * (margin - (mean[first] - mean[second] + home_term))
                covariance -= np.outer(gain, along)
                covariance[first, first] += settings.drift * settings.prior_variance
                covariance[second, second] += settings.drift * settings.prior_variance
            pending.clear()
        if year != season:
            season = year
            mean *= keep
            covariance = covariance * keep**2 + np.eye(len(teams)) * refill
        first, second = index[home], index[away]
        along = covariance[:, first] - covariance[:, second]
        spread = along[first] - along[second] + 1.0
        home_term = KALMAN_HOME * edge
        output[row] = (mean[first] - mean[second] + home_term) / math.sqrt(spread)
        if counted:
            pending.append((first, second, (scored - allowed) / MARGIN_SD, home_term))
    return output


class _States:
    """Independent Gaussian beliefs (mean, variance) over a set of entities."""

    def __init__(self, prior_variance: float, reversion: float) -> None:
        self.prior, self.reversion = prior_variance, reversion
        self.mean: dict[int, float] = defaultdict(float)
        self.variance: dict[int, float] = defaultdict(lambda: prior_variance)

    def new_season(self) -> None:
        keep = 1 - self.reversion
        refill = self.reversion * (2 - self.reversion) * self.prior
        for key in self.variance:
            self.mean[key] *= keep
            self.variance[key] = self.variance[key] * keep**2 + refill


def bradley_terry(games: pd.DataFrame, settings: BradleyTerrySettings) -> Ratings:
    """Win log-odds (shrunk for uncertainty) from team and starting-pitcher strengths."""
    teams = _States(settings.team_variance, settings.reversion)
    pitchers = _States(settings.pitcher_variance, settings.reversion)
    season = None
    output = np.empty(len(games))
    for row, game in enumerate(_rows(games, "home_sp_id", "away_sp_id")):
        year, _, home, away, scored, allowed, counted, edge, home_sp, away_sp = game
        if year != season:
            season = year
            teams.new_season()
            pitchers.new_season()
        parts = [(teams, int(home), 1.0), (teams, int(away), -1.0)]
        parts += [
            (pitchers, int(pitcher), sign)
            for pitcher, sign in ((home_sp, 1.0), (away_sp, -1.0))
            if not math.isnan(pitcher)
        ]
        logit_mean = BT_HOME * edge + sum(sign * s.mean[k] for s, k, sign in parts)
        logit_variance = sum(s.variance[k] for s, k, _ in parts)
        output[row] = logit_mean / math.sqrt(1 + math.pi * logit_variance / 8)
        if not counted or scored == allowed:
            continue
        probability = 1 / (1 + math.exp(-logit_mean))
        information = probability * (1 - probability)
        scale = 1 + logit_variance * information
        surprise = float(scored > allowed) - probability
        for states, key, sign in parts:
            variance = states.variance[key]
            states.mean[key] += sign * variance * surprise / scale
            states.variance[key] = (
                variance - variance**2 * information / scale + settings.drift * states.prior
            )
    return output


def trueskill(games: pd.DataFrame, settings: TrueSkillSettings) -> tuple[Ratings, Ratings]:
    """``(skill gap over its spread, spread)`` from two-player TrueSkill."""
    teams = _States(settings.prior_sd**2, settings.reversion)
    season = None
    output, spread = np.empty(len(games)), np.empty(len(games))
    for row, (year, _, home, away, scored, allowed, counted, edge) in enumerate(_rows(games)):
        if year != season:
            season = year
            teams.new_season()
        home, away = int(home), int(away)
        total = math.sqrt(2 + teams.variance[home] + teams.variance[away])
        gap = teams.mean[home] - teams.mean[away] + TRUESKILL_HOME * edge
        output[row], spread[row] = gap / total, total
        if not counted or scored == allowed:
            continue
        winner, loser = (home, away) if scored > allowed else (away, home)
        margin = (gap if scored > allowed else -gap) / total
        shift = math.exp(-0.5 * margin**2) / math.sqrt(2 * math.pi) / float(ndtr(margin))
        shrink = shift * (shift + margin)
        for team, sign in ((winner, 1.0), (loser, -1.0)):
            variance = teams.variance[team]
            teams.mean[team] += sign * variance / total * shift
            teams.variance[team] = variance * (1 - variance / total**2 * shrink)
            teams.variance[team] += settings.drift_sd**2
    return output, spread


def model_averaging(
    probabilities: Ratings, outcomes: Ratings, days: NDArray[np.datetime64], forgetting: float
) -> Ratings:
    """Dynamic model averaging (Raftery et al., 2010) of the columns of ``probabilities``.

    Each day is predicted with the weights of earlier days; then the log weights are
    multiplied by ``forgetting`` and each member adds its log likelihood of the day's games.
    ``outcomes`` is NaN for a game that must not move the weights. Unlike Raftery's method,
    the prediction does not apply one more forgetting step to the stored weights (kept as
    run; README §9 item 49).
    """
    log_weights = np.zeros(probabilities.shape[1])
    output = np.empty(len(outcomes))
    for day in np.unique(days):
        now = days == day
        weights = np.exp(log_weights - log_weights.max())
        output[now] = probabilities[now] @ (weights / weights.sum())
        known = now & ~np.isnan(outcomes)
        fit = np.where(outcomes[known, None] == 1, probabilities[known], 1 - probabilities[known])
        log_weights = forgetting * log_weights + np.log(fit).sum(axis=0)
    return output
