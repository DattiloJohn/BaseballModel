"""Season out-of-sample predictions and a value-bet backtest against the closing line.

The protocol matches the matching fold of :func:`src.modeling.run_models.walk_forward_validation`:
train on every earlier season, calibrate on the tail of that data, predict every game of
the test season. Bets are then placed against the multi-book consensus closing line
(``platinum.game_odds``, written by ``src.odds.odds_api.close``): for each game, the side whose
model probability beats the book's vig-included implied probability by more than
``min_edge``, a flat stake, settled at the consensus decimal odds.

``platinum.game_odds`` holds the Odds API closing lines, which start in 2024. A season before
that has no closing line there; the SBR closes for 2021-2023 are in
``archive.platinum_game_odds``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final, Protocol

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.features.feature_sets import GAME_ID_COLUMN, LABEL_COLUMN, SEASON_COLUMN
from src.modeling.run_models import (
    CALIBRATION_FRACTION,
    EstimatorBuilder,
    build_calibrated_ensemble,
    fold_probabilities,
)
from src.odds.odds_join import MATCH_UNMATCHED

ODDS_COLUMNS: Final[list[str]] = [
    "gamePk", "home_score", "away_score", "close_home_dec", "close_away_dec",
    "close_home_prob_novig", "n_books", "odds_match_conf",
]  # fmt: skip


class BacktestSettings(BaseModel):
    """Stake, the calibrated probability band and the edge thresholds to report."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    test_season: int = 2024
    stake: float = 100.0
    band_low: float = 0.4
    band_high: float = 0.6
    """Home-win probability band where the model is calibrated."""
    min_edges: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1)


class BacktestResultRow(BaseModel):
    """Outcome of betting every qualifying game at one edge threshold."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    min_edge: float
    n_bets: int
    record: str
    """``wins-losses``."""
    win_pct: float
    profit: float
    roi_pct: float


def out_of_sample_predictions(
    model_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    test_season: int,
    estimator_builder: EstimatorBuilder = build_calibrated_ensemble,
) -> pd.DataFrame:
    """Home-win probability for every ``test_season`` game from a model trained on earlier seasons.

    Returns:
        Columns ``gamePk, p_home``.
    """
    features = model_frame[list(feature_columns)].reset_index(drop=True)
    labels = model_frame[LABEL_COLUMN].reset_index(drop=True)
    seasons = model_frame[SEASON_COLUMN].reset_index(drop=True)
    game_ids = model_frame[GAME_ID_COLUMN].reset_index(drop=True)
    earlier = seasons < test_season
    probabilities = fold_probabilities(
        (features[earlier], labels[earlier]),
        features[seasons == test_season],
        estimator_builder,
        CALIBRATION_FRACTION,
    )
    return pd.DataFrame(
        {"gamePk": game_ids[seasons == test_season].values, "p_home": probabilities}
    )


def load_game_odds(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """``platinum.game_odds`` as written by ``src.odds.odds_api.close``."""
    return connection.execute("SELECT * FROM platinum.game_odds").df()


def bettable_games(predictions: pd.DataFrame, game_odds: pd.DataFrame) -> pd.DataFrame:
    """Predictions joined to matched closing odds, with the home-win outcome.

    Raises:
        ValueError: If there are predictions but none of their games has a closing line. A
            backtest on no games would report NaN for every figure; the usual cause is a season
            before 2024, which ``platinum.game_odds`` does not cover.
    """
    games = predictions.merge(game_odds[ODDS_COLUMNS], on="gamePk", how="inner")
    games = games[
        (games["odds_match_conf"] != MATCH_UNMATCHED) & games["close_home_dec"].notna()
    ].copy()
    if games.empty and not predictions.empty:
        raise ValueError(
            f"none of the {len(predictions)} predicted games has a closing line in "
            "platinum.game_odds, which holds the Odds API closes from 2024 on; "
            "the SBR closes for 2021-2023 are in archive.platinum_game_odds"
        )
    games["home_win"] = (games["home_score"] > games["away_score"]).astype(int)
    return games


def in_probability_band(games: pd.DataFrame, settings: BacktestSettings) -> pd.Series[bool]:
    """Games whose predicted home-win probability lies in the calibrated band."""
    return (games["p_home"] >= settings.band_low) & (games["p_home"] <= settings.band_high)


def value_bets(
    games: pd.DataFrame, min_edge: float, stake: float, band: tuple[float, float] | None = None
) -> BacktestResultRow:
    """Bet the side with the larger positive edge over the implied probability, per game.

    Args:
        games: From :func:`bettable_games`.
        min_edge: Edge a side must exceed to be bet.
        stake: Flat stake per bet.
        band: Optional ``(low, high)`` home-probability band restricting the games.
    """
    if band is not None:
        low, high = band
        games = games[(games["p_home"] >= low) & (games["p_home"] <= high)]
    home_edge = games["p_home"] - 1 / games["close_home_dec"]
    away_edge = (1 - games["p_home"]) - 1 / games["close_away_dec"]
    bet_home = (home_edge >= away_edge) & (home_edge > min_edge)
    bet_away = (away_edge > home_edge) & (away_edge > min_edge)
    profit = pd.Series(0.0, index=games.index)
    profit[bet_home] = (games["close_home_dec"][bet_home] - 1) * stake
    profit[bet_home & (games["home_win"] == 0)] = -stake
    profit[bet_away] = (games["close_away_dec"][bet_away] - 1) * stake
    profit[bet_away & (games["home_win"] == 1)] = -stake
    wins = int(
        ((bet_home & (games["home_win"] == 1)) | (bet_away & (games["home_win"] == 0))).sum()
    )
    bets = int(bet_home.sum() + bet_away.sum())
    total_profit = profit.sum()
    return BacktestResultRow(
        min_edge=min_edge,
        n_bets=bets,
        record=f"{wins}-{bets - wins}",
        win_pct=round(wins / bets, 3) if bets else 0.0,
        profit=float(round(total_profit, 0)),
        roi_pct=float(round(total_profit / (bets * stake) * 100, 2)) if bets else 0.0,
    )


class BandedBetSettings(Protocol):
    """The settings a threshold table reads: stake, probability band and edge thresholds."""

    @property
    def stake(self) -> float: ...  # noqa: D102
    @property
    def band_low(self) -> float: ...  # noqa: D102
    @property
    def band_high(self) -> float: ...  # noqa: D102
    @property
    def min_edges(self) -> tuple[float, ...]: ...  # noqa: D102


BetsAtEdge = Callable[[pd.DataFrame, float, float, "tuple[float, float] | None"], BacktestResultRow]
"""A betting rule: ``(games, min_edge, stake, band) -> result``, e.g. :func:`value_bets`."""


def threshold_table(
    games: pd.DataFrame, settings: BandedBetSettings, bets_at_edge: BetsAtEdge, use_band: bool
) -> pd.DataFrame:
    """One row per edge threshold in ``settings.min_edges``: the betting rule's result there.

    With ``use_band`` the bets are limited to ``settings``' probability band.
    """
    band = (settings.band_low, settings.band_high) if use_band else None
    results = [bets_at_edge(games, edge, settings.stake, band) for edge in settings.min_edges]
    return pd.DataFrame([result.model_dump() for result in results])


def value_bet_table(
    games: pd.DataFrame, settings: BacktestSettings, use_band: bool = True
) -> pd.DataFrame:
    """:func:`value_bets` at every threshold in ``settings.min_edges``."""
    return threshold_table(games, settings, value_bets, use_band)


def bet_all_home_roi_pct(games: pd.DataFrame, stake: float) -> float:
    """ROI (%) of betting every home team — the naive baseline."""
    profits = np.where(games["home_win"] == 1, (games["close_home_dec"] - 1) * stake, -stake)
    return float(profits.sum() / (len(games) * stake) * 100)
