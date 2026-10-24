"""Season out-of-sample totals and an over/under backtest against the closing total.

The protocol matches the home-win backtest (:mod:`src.modeling.backtest`): train on every earlier
season, recalibrate on the tail of that data, predict every game of the test season. Bets are
placed against the multi-book consensus closing total (``platinum.game_spread_total``, written
by ``src.odds.odds_api.close``, 2024 on): for each game, the side whose model chance beats the
book's vig-included implied probability by more than ``min_edge``, a flat stake, settled at
the consensus decimal odds. A push (the total lands exactly on a whole-number line) returns
the stake, so the model's chance is compared after setting the push aside.

Closing lines are benchmarks and backtest prices, never model inputs (README §4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal, TypeAlias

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
from src.totals.total_features import TOTAL_COLUMN
from src.totals.total_models import (
    TotalBuilder,
    build_total_ensemble,
    fold_totals,
    line_probabilities,
)

TOTAL_ODDS_COLUMNS: Final[list[str]] = [
    "gamePk", "total_close_total", "total_close_over_dec", "total_close_under_dec",
    "total_close_over_prob_novig", "total_n_books", "total_match_conf",
]  # fmt: skip
Side: TypeAlias = Literal["over", "under"]


class TotalBacktestSettings(BaseModel):
    """Stake, the over-probability band where the model is trusted, and the edge thresholds."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    test_season: int = 2024
    stake: float = 100.0
    band_low: float = 0.35
    band_high: float = 0.65
    """Band of the model's over chance (push set aside) inside which bets are reported."""
    min_edges: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1)


def out_of_sample_totals(
    model_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    test_season: int,
    builder: TotalBuilder = build_total_ensemble,
) -> pd.DataFrame:
    """Expected total and distribution size for every ``test_season`` game, trained on earlier ones.

    Returns:
        Columns ``gamePk, mean, size``.
    """
    features = model_frame[list(feature_columns)].reset_index(drop=True)
    totals = model_frame[TOTAL_COLUMN].reset_index(drop=True)
    seasons = model_frame[SEASON_COLUMN].reset_index(drop=True)
    game_ids = model_frame[GAME_ID_COLUMN].reset_index(drop=True)
    earlier, current = seasons < test_season, seasons == test_season
    prediction = fold_totals(
        (features[earlier].reset_index(drop=True), totals[earlier].reset_index(drop=True)),
        features[current].reset_index(drop=True),
        builder,
        CALIBRATION_FRACTION,
    )
    return pd.DataFrame(
        {"gamePk": game_ids[current].to_numpy(), "mean": prediction.means, "size": prediction.size}
    )


def load_game_totals(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """``platinum.game_spread_total`` as written by ``src.odds.odds_api.close``."""
    return connection.execute("SELECT * FROM platinum.game_spread_total").df()


def total_bettable_games(
    predictions: pd.DataFrame, game_totals: pd.DataFrame, actual_totals: pd.DataFrame
) -> pd.DataFrame:
    """Predictions joined to matched closing totals, with the outcome and the model's chances.

    Args:
        predictions: ``gamePk, mean, size`` (:func:`out_of_sample_totals`).
        game_totals: :func:`load_game_totals`.
        actual_totals: ``gamePk`` and the game's total (:data:`TOTAL_COLUMN`).

    Raises:
        ValueError: If there are predictions but none of their games has a closing total
            (a season before 2024, which ``platinum.game_spread_total`` does not cover).
    """
    games = predictions.merge(game_totals[TOTAL_ODDS_COLUMNS], on="gamePk", how="inner")
    games = games.merge(actual_totals[["gamePk", TOTAL_COLUMN]], on="gamePk", how="inner")
    games = games[
        (games["total_match_conf"] != MATCH_UNMATCHED)
        & games["total_close_total"].notna()
        & games["total_close_over_dec"].notna()
        & games["total_close_under_dec"].notna()
    ].copy()
    if games.empty and not predictions.empty:
        raise ValueError(
            f"none of the {len(predictions)} predicted games has a closing total in "
            "platinum.game_spread_total, which holds the Odds API closes from 2024 on"
        )
    chances = line_probabilities(
        games["mean"].to_numpy(), games["size"].to_numpy(), games["total_close_total"]
    )
    games["p_over"], games["p_under"], games["p_push"] = chances.over, chances.under, chances.push
    games["p_over_decided"] = chances.over_without_push()
    line, total = games["total_close_total"], games[TOTAL_COLUMN]
    games["result"] = np.select([total > line, total < line], ["over", "under"], default="push")
    return games


def in_over_band(games: pd.DataFrame, settings: TotalBacktestSettings) -> pd.Series[bool]:
    """Games whose over chance (push set aside) lies in the band."""
    return (games["p_over_decided"] >= settings.band_low) & (
        games["p_over_decided"] <= settings.band_high
    )


def settle(games: pd.DataFrame, side: pd.Series[str], stake: float) -> pd.Series[float]:
    """Profit of each bet: winnings at the side's decimal odds, minus the stake, or 0 on a push."""
    odds = np.where(side == "over", games["total_close_over_dec"], games["total_close_under_dec"])
    won = games["result"] == side
    profit = np.where(won, (odds - 1) * stake, -stake)
    return pd.Series(np.where(games["result"] == "push", 0.0, profit), index=games.index)


def total_value_bets(
    games: pd.DataFrame, min_edge: float, stake: float, band: tuple[float, float] | None = None
) -> BacktestResultRow:
    """Bet the side with the larger positive edge over its implied probability, per game.

    The record is ``wins-losses`` (pushes are refunded and counted in neither).
    """
    if band is not None:
        low, high = band
        games = games[(games["p_over_decided"] >= low) & (games["p_over_decided"] <= high)]
    over_edge = games["p_over_decided"] - 1 / games["total_close_over_dec"]
    under_edge = (1 - games["p_over_decided"]) - 1 / games["total_close_under_dec"]
    bet_over = (over_edge >= under_edge) & (over_edge > min_edge)
    bet_under = (under_edge > over_edge) & (under_edge > min_edge)
    chosen = games[bet_over | bet_under]
    side = pd.Series(np.where(bet_over[bet_over | bet_under], "over", "under"), index=chosen.index)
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


def total_value_bet_table(
    games: pd.DataFrame, settings: TotalBacktestSettings, use_band: bool = True
) -> pd.DataFrame:
    """:func:`total_value_bets` at every threshold in ``settings.min_edges``."""
    return threshold_table(games, settings, total_value_bets, use_band)


def bet_every_side_roi_pct(games: pd.DataFrame, side: Side, stake: float) -> float:
    """ROI (%) of betting the same side of every game — the naive baselines."""
    if games.empty:
        return 0.0
    profit = settle(games, pd.Series(side, index=games.index), stake)
    return float(profit.sum() / (len(games) * stake) * 100)


# ---------------------------------------------------------------------------
# Choose the betting setting on one season, bet the next
# ---------------------------------------------------------------------------
def grid_results(
    games: pd.DataFrame, grid: Sequence[BetSetting], stake: float = 100.0
) -> pd.DataFrame:
    """:func:`src.modeling.backtest.grid_results` with :func:`total_value_bets`."""
    return backtest.grid_results(games, grid, total_value_bets, stake)


def choose_setting(
    games: pd.DataFrame,
    grid: Sequence[BetSetting],
    stake: float = 100.0,
    min_bets: int = MIN_CHOICE_BETS,
) -> BetSetting | None:
    """:func:`src.modeling.backtest.choose_setting` with :func:`total_value_bets`."""
    return backtest.choose_setting(games, grid, total_value_bets, stake, min_bets)


def choose_then_bet(
    bettable: Mapping[int, pd.DataFrame],
    bet_seasons: Sequence[int],
    grid: Sequence[BetSetting] | None = None,
    stake: float = 100.0,
    min_bets: int = MIN_CHOICE_BETS,
) -> pd.DataFrame:
    """Choose the over/under setting on season N-1, bet season N with it.

    :func:`src.modeling.backtest.choose_then_bet` with :func:`total_value_bets` (the band is on
    the over chance, push set aside); ``bettable`` holds each season's
    :func:`total_bettable_games` from :func:`out_of_sample_totals`.
    """
    return backtest.choose_then_bet(bettable, bet_seasons, total_value_bets, grid, stake, min_bets)
