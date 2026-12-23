"""The Phase 2 ratings as model inputs: data, tuning on 2001-2015 and one table per game.

In plain words: prepares several tested team ratings so the model can try them.

Settings are chosen on 2001-2015 only (``--tune``), by the log loss of the rating alone after a
two-coefficient calibration on the same years, and then frozen in :data:`RATING_SETTINGS`.

Run with ``python -m src.modeling.rating_inputs --tune`` (reads the warehouse, writes nothing).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression

from src.features.team_strength import EloSettings, elo_ratings, load_games
from src.modeling.rating_systems import (
    BradleyTerrySettings,
    DixonColesSettings,
    GasSettings,
    KalmanSettings,
    PiSettings,
    Ratings,
    ScoreDrivenStarters,
    StarterSettings,
    TrueSkillSettings,
    bradley_terry,
    dixon_coles,
    elo_with_starters,
    gas_ratings,
    kalman_margin,
    model_averaging,
    pi_ratings,
    segment_elo,
    trueskill,
)
from src.warehouse.warehouse import connect

TUNING_SEASONS: Final[tuple[int, int]] = (2001, 2015)
LAST_SEASON: Final[int] = 2024
"""2025 and 2026 are sealed: ratings are not computed over them."""
EARLY_INNINGS: Final[int] = 5
SEGMENTS: Final[tuple[str, str]] = ("early", "late")
FORGETTING: Final[tuple[float, ...]] = (0.9, 0.97, 0.99, 0.997, 0.999)
DMA_MEMBERS: Final[tuple[str, ...]] = ("pi", "gas", "dixon_coles")

PLAYS_SQL: Final[str] = """
    SELECT game_pk,
           max(inning) AS innings,
           max(home_score) FILTER (WHERE inning <= ?) AS home_early,
           max(away_score) FILTER (WHERE inning <= ?) AS away_early
    FROM bronze.mlb_pbp_plays GROUP BY game_pk
"""
BATTERS_FACED_SQL: Final[str] = """
    SELECT game_pk, pitcher_id, count(*) AS batters
    FROM bronze.mlb_pbp_plays WHERE is_complete GROUP BY game_pk, pitcher_id
"""
STARTER_RUNS_SQL: Final[str] = """
    SELECT game_pk, homeSP_R AS home_sp_r, awaySP_R AS away_sp_r FROM silver.game_boxscore
"""


def load_rating_games(
    connection: duckdb.DuckDBPyConnection, last_season: int = LAST_SEASON
) -> pd.DataFrame:
    """Elo's games through ``last_season``, plus inning scores and each starter's runs and batters.

    Raises:
        ValueError: If a join fanned out.
    """
    games = load_games(connection)
    games = games[games["season"] <= last_season].reset_index(drop=True)
    count = len(games)
    games["day"] = games["start_time"].dt.normalize()
    plays = connection.execute(PLAYS_SQL, [EARLY_INNINGS, EARLY_INNINGS]).df()
    games = games.merge(plays, on="game_pk", how="left")
    batters = connection.execute(BATTERS_FACED_SQL).df()
    runs = connection.execute(STARTER_RUNS_SQL).df()
    games = games.merge(runs, on="game_pk", how="left")
    for side in ("home", "away"):
        faced = batters.rename(columns={"pitcher_id": f"{side}_sp_id", "batters": f"{side}_sp_bf"})
        games = games.merge(faced, on=["game_pk", f"{side}_sp_id"], how="left")
        games[f"{side}_late"] = games[f"{side}_score"] - games[f"{side}_early"]
    if len(games) != count:
        raise ValueError("rating games fanned out in a join")
    games["late_played"] = games["innings"] > EARLY_INNINGS
    for column in ("home_sp_id", "away_sp_id", "home_sp_bf", "away_sp_bf"):
        games[column] = games[column].astype("float64")
    return games


def scored_rows(games: pd.DataFrame, seasons: tuple[int, int]) -> NDArray[np.bool_]:
    """Decided, counted games of ``seasons``."""
    first, last = seasons
    rows: NDArray[np.bool_] = (
        games["season"].between(first, last)
        & games["counted"]
        & (games["home_score"] != games["away_score"])
    ).to_numpy()
    return rows


def calibrate(
    raw: Ratings, games: pd.DataFrame, seasons: tuple[int, int] = TUNING_SEASONS
) -> Ratings:
    """``slope * raw * sqrt(innings / 9) + home * home_edge``, fitted on ``seasons``."""
    design = np.column_stack([raw * games["innings_scale"], games["home_edge"]])
    rows = scored_rows(games, seasons)
    outcome = (games["home_score"] > games["away_score"]).to_numpy()[rows]
    model = LogisticRegression(C=np.inf, fit_intercept=False, tol=1e-10, max_iter=1000)
    model.fit(design[rows], outcome)
    log_odds: Ratings = design @ model.coef_[0]
    return log_odds


def log_loss_of(log_odds: Ratings, games: pd.DataFrame) -> float:
    """Mean log loss of ``log_odds`` over the tuning games."""
    rows = scored_rows(games, TUNING_SEASONS)
    outcome = (games["home_score"] > games["away_score"]).to_numpy()[rows]
    signed = np.where(outcome, log_odds[rows], -log_odds[rows])
    return float(np.logaddexp(0.0, -signed).mean())


# ---------------------------------------------------------------------------
# Frozen settings (chosen by --tune)
# ---------------------------------------------------------------------------
class RatingSettings(BaseModel):
    """The tuned settings of every system."""

    pi: PiSettings
    gas: GasSettings
    dixon_coles: DixonColesSettings
    early: EloSettings
    late: EloSettings
    starter_gas: StarterSettings
    kalman: KalmanSettings
    bradley_terry: BradleyTerrySettings
    trueskill: TrueSkillSettings
    forgetting: tuple[float, float]


RATING_SETTINGS: Final[RatingSettings] = RatingSettings(
    pi=PiSettings(learning_rate=0.02, catch_up=0.9, reversion=0.25),
    gas=GasSettings(update=0.0035, reversion=0.25, dispersion=4.0),
    dixon_coles=DixonColesSettings(half_life_days=240.0, ridge=80.0),
    early=EloSettings(k_factor=2.0, home_advantage=24.0),
    late=EloSettings(k_factor=2.0, home_advantage=48.0),
    starter_gas=StarterSettings(update=0.01, reversion=0.33, points=300.0),
    kalman=KalmanSettings(drift=0.003, reversion=0.25, prior_variance=0.01),
    bradley_terry=BradleyTerrySettings(team_variance=0.0025, pitcher_variance=0.01, drift=0.08),
    trueskill=TrueSkillSettings(prior_sd=0.1, drift_sd=0.015, reversion=0.4),
    forgetting=(0.97, 0.9),
)
"""Chosen by ``--tune`` on 2001-2015 (2026-12-12). Bradley-Terry's drift and team variance
trade off on a flat ridge (0.00004 of log loss), so their grid edge was not chased further."""

Raw = Callable[[pd.DataFrame, Any], Ratings]
SYSTEMS: Final[Mapping[str, Raw]] = {
    "pi": pi_ratings,
    "gas": gas_ratings,
    "dixon_coles": dixon_coles,
    "early": lambda games, settings: segment_elo(games, "early", settings),
    "late": lambda games, settings: segment_elo(games, "late", settings),
    "starter_gas": lambda games, settings: elo_with_starters(games, ScoreDrivenStarters(settings)),
    "kalman": kalman_margin,
    "bradley_terry": bradley_terry,
    "trueskill": lambda games, settings: trueskill(games, settings)[0],
}
Grid = tuple[type[BaseModel], Mapping[str, Sequence[float | None]]]
SEGMENT_GRID: Final[Mapping[str, Sequence[float]]] = {
    "k_factor": (0.5, 1.0, 2.0, 3.0, 4.5, 6.0),
    "home_advantage": (-24.0, 0.0, 24.0, 48.0, 72.0, 96.0),
}
GRIDS: Final[Mapping[str, Grid]] = {
    "pi": (PiSettings, {
        "learning_rate": (0.01, 0.02, 0.035, 0.06, 0.1),
        "catch_up": (0.3, 0.5, 0.7, 0.9, 1.0),
        "reversion": (0.0, 0.25, 0.5),
    }),
    "gas": (GasSettings, {
        "update": (0.001, 0.002, 0.0035, 0.005, 0.01, 0.02, 0.035, 0.06),
        "reversion": (0.0, 0.25, 0.5),
        "dispersion": (None, 4.0),
    }),
    "dixon_coles": (DixonColesSettings, {
        "half_life_days": (60.0, 120.0, 240.0, 480.0, 960.0),
        "ridge": (2.0, 10.0, 40.0, 80.0, 160.0),
    }),
    "early": (EloSettings, SEGMENT_GRID),
    "late": (EloSettings, SEGMENT_GRID),
    "starter_gas": (StarterSettings, {
        "update": (0.005, 0.01, 0.02, 0.05, 0.1),
        "reversion": (0.0, 0.33),
        "points": (25.0, 50.0, 100.0, 150.0, 200.0, 300.0, 450.0),
    }),
    "kalman": (KalmanSettings, {
        "drift": (0.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03),
        "reversion": (0.1, 0.25, 0.4, 0.55),
        "prior_variance": (0.005, 0.01, 0.02, 0.05),
    }),
    "bradley_terry": (BradleyTerrySettings, {
        "team_variance": (0.0025, 0.005, 0.01, 0.02, 0.05, 0.1),
        "pitcher_variance": (0.0025, 0.005, 0.01, 0.02, 0.05, 0.1),
        "drift": (0.0005, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08),
    }),
    "trueskill": (TrueSkillSettings, {
        "prior_sd": (0.02, 0.05, 0.1, 0.2, 0.4),
        "drift_sd": (0.005, 0.015, 0.04),
        "reversion": (0.25, 0.4, 0.55, 0.7),
    }),
}  # fmt: skip


def tune_system(name: str, games: pd.DataFrame) -> tuple[BaseModel, float]:
    """The grid point of ``name`` with the lowest calibrated log loss on the tuning games."""
    model, grid = GRIDS[name]
    best: tuple[BaseModel, float] | None = None
    for values in itertools.product(*grid.values()):
        settings = model(**dict(zip(grid, values, strict=True)))
        loss = log_loss_of(calibrate(SYSTEMS[name](games, settings), games), games)
        if best is None or loss < best[1]:
            best = (settings, loss)
    if best is None:
        raise ValueError(f"empty grid for {name}")
    return best


def elo_and_shift(games: pd.DataFrame) -> tuple[Ratings, Ratings]:
    """Elo's pre-game log-odds and the part of it due to the two starters."""
    elo = elo_ratings(games)
    probability = elo["elo_prob_home"].to_numpy()
    shift = (
        (elo["home_sp_adj"] - elo["away_sp_adj"]) * games["innings_scale"] * np.log(10) / 400
    ).to_numpy()
    return np.log(probability / (1 - probability)), shift


def averaged(table: Mapping[str, Ratings], games: pd.DataFrame, forgetting: float) -> Ratings:
    """Model averaging of Elo and the three score ratings, each with Elo's starter shift."""
    members = [table["elo"]] + [table[name] + table["starter_shift"] for name in DMA_MEMBERS]
    probabilities = 1 / (1 + np.exp(-np.column_stack(members)))
    outcomes = np.where(
        games["counted"] & (games["home_score"] != games["away_score"]),
        (games["home_score"] > games["away_score"]).astype(float),
        np.nan,
    )
    average = model_averaging(probabilities, outcomes, games["day"].to_numpy(), forgetting)
    log_odds: Ratings = np.log(average / (1 - average))
    return log_odds


def rating_table(
    connection: duckdb.DuckDBPyConnection,
    settings: RatingSettings,
    last_season: int = LAST_SEASON,
) -> pd.DataFrame:
    """One row per ``game_pk``: every rating's pre-game home log-odds.

    ``elo`` and ``starter_shift`` come from the Elo engine, ``trueskill_spread`` is TrueSkill's
    uncertainty, and ``dma_1`` / ``dma_2`` are the two forgetting factors of model averaging.
    """
    games = load_rating_games(connection, last_season)
    elo, shift = elo_and_shift(games)
    table: dict[str, Ratings] = {"elo": elo, "starter_shift": shift}
    for name, system in SYSTEMS.items():
        raw = system(games, getattr(settings, name))
        # the starter rating is already an Elo log-odds; the others are calibrated on 2001-2015
        table[name] = raw if name == "starter_gas" else calibrate(raw, games)
    table["trueskill_spread"] = trueskill(games, settings.trueskill)[1]
    for position, forgetting in enumerate(settings.forgetting, start=1):
        table[f"dma_{position}"] = averaged(table, games, forgetting)
    # games without an id (seasons Elo takes from Retrosheet) move the ratings but get no row
    known = games["game_pk"].notna().to_numpy()
    index = pd.Index(games["game_pk"].to_numpy()[known].astype("int64"), name="game_pk")
    return pd.DataFrame({name: values[known] for name, values in table.items()}, index=index)


def tune(games: pd.DataFrame) -> None:
    """Print every system's best grid point, then the two best forgetting factors."""
    games = games[games["season"] <= TUNING_SEASONS[1]].reset_index(drop=True)
    elo, shift = elo_and_shift(games)
    table: dict[str, Ratings] = {"elo": elo, "starter_shift": shift}
    print(f"Elo itself: {log_loss_of(elo, games):.6f}")
    for name in SYSTEMS:
        settings, loss = tune_system(name, games)
        print(f"{name}: {loss:.6f}  {settings.model_dump(exclude_unset=True)}", flush=True)
        if name in DMA_MEMBERS:
            table[name] = calibrate(SYSTEMS[name](games, settings), games)
    for forgetting in FORGETTING:
        loss = log_loss_of(averaged(table, games, forgetting), games)
        print(f"forgetting {forgetting}: {loss:.6f}")


def main(argv: list[str] | None = None) -> int:
    """Tune the ratings on 2001-2015."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="grid search on 2001-2015")
    arguments = parser.parse_args(argv)
    if not arguments.tune:
        parser.error("nothing to do: pass --tune")
    with connect(read_only=True) as connection:
        tune(load_rating_games(connection, TUNING_SEASONS[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
