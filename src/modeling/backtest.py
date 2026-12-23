"""Season out-of-sample predictions and a value-bet backtest against the closing line.

In plain words: replays past seasons to see what betting on the model's predictions would have won
or lost.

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

from collections.abc import Callable, Mapping, Sequence
from typing import Final, NamedTuple, Protocol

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


class TwoSidedMarket(NamedTuple):
    """A market with two sides and a possible push: over/under a line, or a run line.

    Names the columns and side labels of a bettable frame, so the totals, spread and strikeout
    backtests settle and choose their bets with the same code.
    """

    probability: str
    """Column with the model's chance of the first side, pushes set aside."""
    first: str
    """The first side's label in the ``result`` column, e.g. ``"over"``."""
    second: str
    first_odds: str
    """Column with the first side's closing decimal odds."""
    second_odds: str


def in_market_band(
    games: pd.DataFrame, market: TwoSidedMarket, low: float, high: float
) -> pd.Series[bool]:
    """Rows whose first-side chance lies in ``low``..``high`` (both ends included)."""
    return (games[market.probability] >= low) & (games[market.probability] <= high)


def settle_two_sided(
    games: pd.DataFrame, side: pd.Series[str], stake: float, market: TwoSidedMarket
) -> pd.Series[float]:
    """Profit of each bet: winnings at the side's decimal odds, minus the stake, or 0 on a push.

    ``games`` needs a ``result`` column holding the winning side's label or ``"push"``.
    """
    odds = np.where(side == market.first, games[market.first_odds], games[market.second_odds])
    won = games["result"] == side
    profit = np.where(won, (odds - 1) * stake, -stake)
    return pd.Series(np.where(games["result"] == "push", 0.0, profit), index=games.index)


def two_sided_value_bets(
    games: pd.DataFrame,
    min_edge: float,
    stake: float,
    band: tuple[float, float] | None,
    market: TwoSidedMarket,
) -> BacktestResultRow:
    """Bet the side with the larger positive edge over its implied probability, per row.

    The record is ``wins-losses`` (pushes are refunded and counted in neither).

    Args:
        games: A bettable frame with the market's columns and ``result``.
        min_edge: Edge a side must exceed to be bet.
        stake: Flat stake per bet.
        band: Optional ``(low, high)`` band on the first side's chance restricting the rows.
        market: The columns and side labels.
    """
    if band is not None:
        games = games[in_market_band(games, market, *band)]
    first_edge = games[market.probability] - 1 / games[market.first_odds]
    second_edge = (1 - games[market.probability]) - 1 / games[market.second_odds]
    bet_first = (first_edge >= second_edge) & (first_edge > min_edge)
    bet_second = (second_edge > first_edge) & (second_edge > min_edge)
    chosen = games[bet_first | bet_second]
    side = pd.Series(
        np.where(bet_first[bet_first | bet_second], market.first, market.second),
        index=chosen.index,
    )
    profit = settle_two_sided(chosen, side, stake, market)
    pushes = int((chosen["result"] == "push").sum())
    wins = int((chosen["result"] == side).sum())
    losses = len(chosen) - wins - pushes
    total_profit = float(profit.sum())
    push_note = f" ({pushes} push)" if pushes == 1 else f" ({pushes} pushes)" if pushes else ""
    return BacktestResultRow(
        min_edge=min_edge,
        n_bets=len(chosen),
        record=f"{wins}-{losses}{push_note}",
        win_pct=round(wins / (wins + losses), 3) if wins + losses else 0.0,
        profit=float(round(total_profit, 0)),
        roi_pct=float(round(total_profit / (len(chosen) * stake) * 100, 2)) if len(chosen) else 0.0,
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


# ---------------------------------------------------------------------------
# Choose the betting setting on one season, bet the next
# ---------------------------------------------------------------------------
class BetSetting(BaseModel):
    """One betting setting: the band of the model's chance it is trusted in, and the minimum edge."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    band_low: float
    band_high: float
    min_edge: float

    def label(self) -> str:
        """``band 0.40-0.60, edge 0.03`` (``no band`` for the full range)."""
        band = (
            "no band"
            if (self.band_low, self.band_high) == (0.0, 1.0)
            else f"band {self.band_low:.2f}-{self.band_high:.2f}"
        )
        return f"{band}, edge {self.min_edge:.2f}"


CHOICE_BANDS: Final[tuple[tuple[float, float], ...]] = (
    (0.40, 0.60), (0.35, 0.65), (0.30, 0.70), (0.0, 1.0),
)  # fmt: skip
CHOICE_EDGES: Final[tuple[float, ...]] = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1)
MIN_CHOICE_BETS: Final[int] = 100
"""A setting needs this many bets on the choosing season to be chosen: fewer is mostly noise."""


def setting_grid(
    bands: Sequence[tuple[float, float]] = CHOICE_BANDS,
    edges: Sequence[float] = CHOICE_EDGES,
) -> list[BetSetting]:
    """Every band crossed with every minimum edge."""
    return [
        BetSetting(band_low=low, band_high=high, min_edge=edge)
        for low, high in bands
        for edge in edges
    ]


def bets_at(
    games: pd.DataFrame, setting: BetSetting, rule: BetsAtEdge, stake: float = 100.0
) -> BacktestResultRow:
    """The betting ``rule`` under one setting."""
    return rule(games, setting.min_edge, stake, (setting.band_low, setting.band_high))


def grid_results(
    games: pd.DataFrame, grid: Sequence[BetSetting], rule: BetsAtEdge, stake: float = 100.0
) -> pd.DataFrame:
    """Every setting's result on ``games``: ``setting`` plus the :class:`BacktestResultRow` fields."""
    return pd.DataFrame(
        [
            {"setting": setting.label(), **bets_at(games, setting, rule, stake).model_dump()}
            for setting in grid
        ]
    )


def choose_setting(
    games: pd.DataFrame,
    grid: Sequence[BetSetting],
    rule: BetsAtEdge,
    stake: float = 100.0,
    min_bets: int = MIN_CHOICE_BETS,
) -> BetSetting | None:
    """The setting with the best ROI on ``games`` among those with ``min_bets`` bets or more.

    Returns ``None`` (bet nothing) when no such setting made money: a rule that lost on the
    choosing season is not carried into the next one. Ties go to the earlier setting in ``grid``.
    """
    best: tuple[float, BetSetting] | None = None
    for setting in grid:
        result = bets_at(games, setting, rule, stake)
        if result.n_bets < min_bets:
            continue
        if best is None or result.roi_pct > best[0]:
            best = (result.roi_pct, setting)
    if best is None or best[0] <= 0:
        return None
    return best[1]


class ChosenBetResult(BaseModel):
    """A setting chosen on one season and its result on the next, untouched."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    choose_season: int
    bet_season: int
    setting: str
    """The chosen setting's label, or ``no bets`` when none made money on the choosing season."""
    choose_bets: int
    choose_roi_pct: float
    bet_bets: int
    bet_record: str
    bet_profit: float
    bet_roi_pct: float


def choose_then_bet(
    bettable: Mapping[int, pd.DataFrame],
    bet_seasons: Sequence[int],
    rule: BetsAtEdge,
    grid: Sequence[BetSetting] | None = None,
    stake: float = 100.0,
    min_bets: int = MIN_CHOICE_BETS,
) -> pd.DataFrame:
    """Choose the setting on season N-1, then bet season N with it; one row per bet season.

    ``bettable`` holds each season's bettable games with out-of-sample predictions (a season
    predicted by a model trained on the seasons before it), so season N-1 is predicted by a model
    trained on seasons up to N-2, and season N by one refitted on seasons up to N-1. The bet
    season's results never inform its setting. ``rule`` is the market's betting rule (e.g.
    :func:`src.spreads.spread_backtest.spread_value_bets`).

    Raises:
        ValueError: If a bet season or the season before it has no bettable games.
    """
    settings = grid if grid is not None else setting_grid()
    rows: list[ChosenBetResult] = []
    for season in bet_seasons:
        choose = season - 1
        if choose not in bettable or season not in bettable:
            raise ValueError(f"betting {season} needs bettable games for {choose} and {season}")
        chosen = choose_setting(bettable[choose], settings, rule, stake, min_bets)
        if chosen is None:
            rows.append(
                ChosenBetResult(
                    choose_season=choose,
                    bet_season=season,
                    setting="no bets",
                    choose_bets=0,
                    choose_roi_pct=0.0,
                    bet_bets=0,
                    bet_record="0-0",
                    bet_profit=0.0,
                    bet_roi_pct=0.0,
                )
            )
            continue
        on_choose = bets_at(bettable[choose], chosen, rule, stake)
        on_bet = bets_at(bettable[season], chosen, rule, stake)
        rows.append(
            ChosenBetResult(
                choose_season=choose,
                bet_season=season,
                setting=chosen.label(),
                choose_bets=on_choose.n_bets,
                choose_roi_pct=on_choose.roi_pct,
                bet_bets=on_bet.n_bets,
                bet_record=on_bet.record,
                bet_profit=on_bet.profit,
                bet_roi_pct=on_bet.roi_pct,
            )
        )
    return pd.DataFrame([row.model_dump() for row in rows])
