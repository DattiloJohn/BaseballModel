"""Season out-of-sample margins and a run-line backtest against the closing run line.

The protocol matches the totals backtest (:mod:`src.totals.total_backtest`): train on every
earlier season, recalibrate on the tail of that data, predict every game of the test season.
Bets are placed against the multi-book consensus closing run line (``platinum.game_spread_total``,
written by ``src.odds.odds_api.close``, 2024 on; almost always home -1.5 or +1.5): for each game,
the side whose model chance beats the book's vig-included implied probability by more than
``min_edge``, a flat stake, settled at the consensus decimal odds. A half-run line cannot push;
a whole-number line (none so far) would return the stake on a push, so the model's chance is
compared after setting the push aside.

Closing lines are benchmarks and backtest prices, never model inputs (README §4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal, NamedTuple, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.features.feature_sets import GAME_ID_COLUMN, SEASON_COLUMN
from src.modeling import backtest
from src.modeling.backtest import CHOICE_BANDS as CHOICE_BANDS
from src.modeling.backtest import CHOICE_EDGES as CHOICE_EDGES
from src.modeling.backtest import MIN_CHOICE_BETS as MIN_CHOICE_BETS
from src.modeling.backtest import BacktestResultRow, threshold_table
from src.modeling.backtest import BetSetting as BetSetting
from src.modeling.backtest import setting_grid as setting_grid
from src.modeling.run_models import CALIBRATION_FRACTION
from src.odds.odds_join import MATCH_UNMATCHED
from src.spreads.spread_features import MARGIN_COLUMN
from src.spreads.spread_models import (
    MarginDistribution,
    SpreadBuilder,
    build_spread_ensemble,
    fold_spreads,
    line_probabilities,
)

SPREAD_ODDS_COLUMNS: Final[list[str]] = [
    "gamePk", "spread_close_home_spread", "spread_close_home_dec", "spread_close_away_dec",
    "spread_close_home_cover_prob_novig", "spread_n_books", "spread_match_conf",
]  # fmt: skip
Side: TypeAlias = Literal["home", "away", "favorite", "underdog"]
"""A naive baseline's side: always the home or away team, or always the side laying (favorite)
or taking (underdog) the runs."""


class SpreadBacktestSettings(BaseModel):
    """Stake, the home-cover band where the model is trusted, and the edge thresholds."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    test_season: int = 2024
    stake: float = 100.0
    band_low: float = 0.35
    band_high: float = 0.65
    """Band of the model's home-cover chance (push set aside) inside which bets are reported."""
    min_edges: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1)


class SeasonSpreads(NamedTuple):
    """One season's out-of-sample margins and the distribution of the model behind them."""

    predictions: pd.DataFrame
    """``gamePk, mean``."""
    distribution: MarginDistribution


def out_of_sample_spreads(
    model_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    test_season: int,
    builder: SpreadBuilder = build_spread_ensemble,
) -> SeasonSpreads:
    """Expected margin for every ``test_season`` game, from a model trained on earlier seasons."""
    features = model_frame[list(feature_columns)].reset_index(drop=True)
    margins = model_frame[MARGIN_COLUMN].reset_index(drop=True)
    seasons = model_frame[SEASON_COLUMN].reset_index(drop=True)
    game_ids = model_frame[GAME_ID_COLUMN].reset_index(drop=True)
    earlier, current = seasons < test_season, seasons == test_season
    prediction = fold_spreads(
        (features[earlier].reset_index(drop=True), margins[earlier].reset_index(drop=True)),
        features[current].reset_index(drop=True),
        builder,
        CALIBRATION_FRACTION,
    )
    return SeasonSpreads(
        pd.DataFrame({"gamePk": game_ids[current].to_numpy(), "mean": prediction.means}),
        prediction.distribution,
    )


def load_game_spreads(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """``platinum.game_spread_total`` as written by ``src.odds.odds_api.close``."""
    return connection.execute("SELECT * FROM platinum.game_spread_total").df()


def spread_bettable_games(
    season: SeasonSpreads, game_spreads: pd.DataFrame, actual_margins: pd.DataFrame
) -> pd.DataFrame:
    """Predictions joined to matched closing run lines, with the outcome and the model's chances.

    Args:
        season: :func:`out_of_sample_spreads` (or any means with their distribution).
        game_spreads: :func:`load_game_spreads`.
        actual_margins: ``gamePk`` and the game's margin (:data:`MARGIN_COLUMN`).

    Raises:
        ValueError: If there are predictions but none of their games has a closing run line
            (a season before 2024, which ``platinum.game_spread_total`` does not cover).
    """
    predictions = season.predictions
    games = predictions.merge(game_spreads[SPREAD_ODDS_COLUMNS], on="gamePk", how="inner")
    games = games.merge(actual_margins[["gamePk", MARGIN_COLUMN]], on="gamePk", how="inner")
    games = games[
        (games["spread_match_conf"] != MATCH_UNMATCHED)
        & games["spread_close_home_spread"].notna()
        & games["spread_close_home_dec"].notna()
        & games["spread_close_away_dec"].notna()
    ].copy()
    if games.empty and not predictions.empty:
        raise ValueError(
            f"none of the {len(predictions)} predicted games has a closing run line in "
            "platinum.game_spread_total, which holds the Odds API closes from 2024 on"
        )
    chances = line_probabilities(
        season.distribution, games["mean"].to_numpy(), games["spread_close_home_spread"]
    )
    games["p_home"], games["p_away"], games["p_push"] = chances.home, chances.away, chances.push
    games["p_home_decided"] = chances.home_without_push()
    covered = games[MARGIN_COLUMN] + games["spread_close_home_spread"]
    games["result"] = np.select([covered > 0, covered < 0], ["home", "away"], default="push")
    return games


def in_home_band(games: pd.DataFrame, settings: SpreadBacktestSettings) -> pd.Series[bool]:
    """Games whose home-cover chance (push set aside) lies in the band."""
    return (games["p_home_decided"] >= settings.band_low) & (
        games["p_home_decided"] <= settings.band_high
    )


def settle(games: pd.DataFrame, side: pd.Series[str], stake: float) -> pd.Series[float]:
    """Profit of each bet: winnings at the side's decimal odds, minus the stake, or 0 on a push."""
    odds = np.where(side == "home", games["spread_close_home_dec"], games["spread_close_away_dec"])
    won = games["result"] == side
    profit = np.where(won, (odds - 1) * stake, -stake)
    return pd.Series(np.where(games["result"] == "push", 0.0, profit), index=games.index)


def spread_value_bets(
    games: pd.DataFrame, min_edge: float, stake: float, band: tuple[float, float] | None = None
) -> BacktestResultRow:
    """Bet the side with the larger positive edge over its implied probability, per game.

    The record is ``wins-losses`` (pushes are refunded and counted in neither).
    """
    if band is not None:
        low, high = band
        games = games[(games["p_home_decided"] >= low) & (games["p_home_decided"] <= high)]
    home_edge = games["p_home_decided"] - 1 / games["spread_close_home_dec"]
    away_edge = (1 - games["p_home_decided"]) - 1 / games["spread_close_away_dec"]
    bet_home = (home_edge >= away_edge) & (home_edge > min_edge)
    bet_away = (away_edge > home_edge) & (away_edge > min_edge)
    chosen = games[bet_home | bet_away]
    side = pd.Series(np.where(bet_home[bet_home | bet_away], "home", "away"), index=chosen.index)
    profit = settle(chosen, side, stake)
    pushes = int((chosen["result"] == "push").sum())
    wins = int((chosen["result"] == side).sum())
    losses = len(chosen) - wins - pushes
    total_profit = float(profit.sum())
    return BacktestResultRow(
        min_edge=min_edge,
        n_bets=len(chosen),
        record=f"{wins}-{losses}"
        + (f" ({pushes} push)" if pushes == 1 else f" ({pushes} pushes)" if pushes else ""),
        win_pct=round(wins / (wins + losses), 3) if wins + losses else 0.0,
        profit=float(round(total_profit, 0)),
        roi_pct=float(round(total_profit / (len(chosen) * stake) * 100, 2)) if len(chosen) else 0.0,
    )


def spread_value_bet_table(
    games: pd.DataFrame, settings: SpreadBacktestSettings, use_band: bool = True
) -> pd.DataFrame:
    """:func:`spread_value_bets` at every threshold in ``settings.min_edges``."""
    return threshold_table(games, settings, spread_value_bets, use_band)


def baseline_sides(games: pd.DataFrame, side: Side) -> pd.Series[str]:
    """The team (``home`` or ``away``) a naive baseline bets in each game."""
    if side in ("home", "away"):
        return pd.Series(side, index=games.index)
    home_lays = games["spread_close_home_spread"] < 0
    favorite = pd.Series(np.where(home_lays, "home", "away"), index=games.index)
    underdog = pd.Series(np.where(home_lays, "away", "home"), index=games.index)
    return favorite if side == "favorite" else underdog


def bet_every_side_roi_pct(games: pd.DataFrame, side: Side, stake: float) -> float:
    """ROI (%) of betting the same side of every game — the naive baselines."""
    if games.empty:
        return 0.0
    profit = settle(games, baseline_sides(games, side), stake)
    return float(profit.sum() / (len(games) * stake) * 100)


# ---------------------------------------------------------------------------
# Choose the betting setting on one season, bet the next
# ---------------------------------------------------------------------------
def grid_results(
    games: pd.DataFrame, grid: Sequence[BetSetting], stake: float = 100.0
) -> pd.DataFrame:
    """:func:`src.modeling.backtest.grid_results` with :func:`spread_value_bets`."""
    return backtest.grid_results(games, grid, spread_value_bets, stake)


def choose_setting(
    games: pd.DataFrame,
    grid: Sequence[BetSetting],
    stake: float = 100.0,
    min_bets: int = MIN_CHOICE_BETS,
) -> BetSetting | None:
    """:func:`src.modeling.backtest.choose_setting` with :func:`spread_value_bets`."""
    return backtest.choose_setting(games, grid, spread_value_bets, stake, min_bets)


def choose_then_bet(
    bettable: Mapping[int, pd.DataFrame],
    bet_seasons: Sequence[int],
    grid: Sequence[BetSetting] | None = None,
    stake: float = 100.0,
    min_bets: int = MIN_CHOICE_BETS,
) -> pd.DataFrame:
    """Choose the run-line setting on season N-1, bet season N with it.

    :func:`src.modeling.backtest.choose_then_bet` with :func:`spread_value_bets`; ``bettable``
    holds each season's :func:`spread_bettable_games` from :func:`out_of_sample_spreads`.
    """
    return backtest.choose_then_bet(bettable, bet_seasons, spread_value_bets, grid, stake, min_bets)
