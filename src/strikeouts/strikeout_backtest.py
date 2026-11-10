"""Closing strikeout prop lines, season out-of-sample predictions and an over/under backtest.

The protocol matches the totals backtest (:mod:`src.totals.total_backtest`): train on every
earlier season, recalibrate on the tail of that data, predict every start of the test season,
then bet the side whose model chance beats the book's vig-included implied probability by more
than ``min_edge``, a flat stake, settled at the consensus closing decimal odds. A push (a
whole-number line hit exactly) returns the stake.

**The closing prop line** (:func:`load_strikeout_closes`) is built here from the pitcher prop
prices pulled from The Odds API (``silver.odds_api_pitcher_prop_prices``, 2024-2026, seven
books, snapshots 0-180 minutes before each game's first-pitch cutoff):

1. a book's quote is an Over and an Under at the same line, both real prices (at least 100 in
   American odds either way, the two implied chances summing to :data:`VALID_OVERROUND`),
   taken before the cutoff (snapshot and the market's last update), at most
   :data:`MAX_CLOSE_LEAD_MINUTES` before it, and not a repeated copy of a line;
2. each book's close is its latest snapshot with a quote for the pitcher;
3. a book that lists several lines for a pitcher (BetRivers lists alternates) closes on its
   *main* line, the one priced nearest even (no-vig over chance nearest 0.5; a tie goes to the
   lower line);
4. the consensus is the line most books close on (a tie goes to the line priced nearest even,
   then the lower), with the median over and under decimal odds and the median no-vig over
   chance of the books at that line.

The book's pitcher names are matched to MLBAM ids per game by
``silver.odds_api_pitcher_prop_players``; only the game's starters are joined to predictions.
Starts of games called early are not in the frame, so their props are void here (books void
pitcher props when the game is not completed, rules vary). Closing lines are benchmarks and
backtest prices, never model inputs (README §4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal, NamedTuple, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.functions import american_to_decimal, american_to_probability
from src.core.sql_helpers import SqlText
from src.modeling import backtest
from src.modeling.backtest import CHOICE_BANDS as CHOICE_BANDS
from src.modeling.backtest import CHOICE_EDGES as CHOICE_EDGES
from src.modeling.backtest import MIN_CHOICE_BETS as MIN_CHOICE_BETS
from src.modeling.backtest import BacktestResultRow, threshold_table
from src.modeling.backtest import BetSetting as BetSetting
from src.modeling.backtest import setting_grid as setting_grid
from src.odds.odds_join import MIN_AMERICAN_ODDS, VALID_OVERROUND
from src.strikeouts.strikeout_features import (
    GAME_ID_COLUMN,
    PITCHER_COLUMN,
    SEASON_COLUMN,
    STRIKEOUT_COLUMN,
)
from src.strikeouts.strikeout_models import build_strikeout_ensemble, fold_strikeouts
from src.totals.total_models import TotalBuilder, line_probabilities

MARKET_KEY: Final[str] = "pitcher_strikeouts"
PRICES_TABLE: Final[str] = "silver.odds_api_pitcher_prop_prices"
PLAYERS_TABLE: Final[str] = "silver.odds_api_pitcher_prop_players"
MAX_CLOSE_LEAD_MINUTES: Final[float] = 30.0
"""A book's quote older than this at the cutoff is not a close (as for the game markets)."""
OVERROUND_TOLERANCE: Final[float] = 1e-9
BALANCE_TOLERANCE: Final[float] = 1e-9
"""Two lines whose no-vig chances are this close to equally far from even are tied."""
CLOSE_COLUMNS: Final[tuple[str, ...]] = (
    GAME_ID_COLUMN, PITCHER_COLUMN, "k_close_line", "k_close_over_dec", "k_close_under_dec",
    "k_close_over_prob_novig", "k_n_books", "k_books_quoting", "k_line_tied",
    "k_close_lead_minutes",
)  # fmt: skip
Side: TypeAlias = Literal["over", "under"]


# ---------------------------------------------------------------------------
# Closing lines
# ---------------------------------------------------------------------------
def book_quotes_sql(market_key: str = MARKET_KEY, lead_minutes: int = 0) -> SqlText:
    """Every book's Over/Under pair per pitcher, line and snapshot, before the cutoff.

    One row per (game, pitcher name, book, offset, line) with both prices; rows updated at or
    after the cutoff, snapshots more than :data:`MAX_CLOSE_LEAD_MINUTES` before it, unpaired
    outcomes and repeated copies of a line are left out. A positive ``lead_minutes`` moves the
    cutoff that much earlier (the quotes a bettor could take that long before first pitch); 0 is
    the close. ``lead_minutes`` in the result stays measured from the real cutoff.
    """
    cutoff = f"cutoff_ts - INTERVAL {int(lead_minutes)} MINUTE"
    earliest = f"cutoff_ts - INTERVAL {int(lead_minutes) + int(MAX_CLOSE_LEAD_MINUTES)} MINUTE"
    return f"""
        SELECT game_pk, player_name, bookmaker_key, offset_minutes, point AS line,
               max(price) FILTER (WHERE outcome_name = 'Over') AS over_price,
               max(price) FILTER (WHERE outcome_name = 'Under') AS under_price,
               count(*) FILTER (WHERE outcome_name = 'Over') AS over_rows,
               count(*) FILTER (WHERE outcome_name = 'Under') AS under_rows,
               max(date_diff('second', snapshot_ts, cutoff_ts)) / 60.0 AS lead_minutes
        FROM {PRICES_TABLE}
        WHERE market_key = '{market_key}'
          AND outcome_name IN ('Over', 'Under')
          AND paired AND line_copy = 0
          AND point IS NOT NULL AND price IS NOT NULL
          AND snapshot_ts < {cutoff}
          AND snapshot_ts >= {earliest}
          AND (market_last_update IS NULL OR market_last_update < {cutoff})
        GROUP BY game_pk, player_name, bookmaker_key, offset_minutes, point
    """


def priced_quotes(quotes: pd.DataFrame) -> pd.DataFrame:
    """The book quotes with decimal odds and the no-vig over chance; invalid pairs dropped.

    A pair is invalid when a side is missing or listed twice, a price is under
    :data:`~src.odds.odds_join.MIN_AMERICAN_ODDS` in size (not a real American price), or the
    two implied chances do not sum to :data:`~src.odds.odds_join.VALID_OVERROUND` (placeholders
    such as BetRivers' -10000).
    """
    rows = quotes[(quotes["over_rows"] == 1) & (quotes["under_rows"] == 1)].copy()
    over = rows["over_price"].astype(float)
    under = rows["under_price"].astype(float)
    over_prob = over.map(american_to_probability).astype(float)
    under_prob = under.map(american_to_probability).astype(float)
    rows["overround"] = over_prob + under_prob
    rows["over_prob_novig"] = over_prob / rows["overround"]
    rows["over_dec"] = over.map(american_to_decimal).astype(float)
    rows["under_dec"] = under.map(american_to_decimal).astype(float)
    low, high = VALID_OVERROUND
    valid = (
        (over.abs() >= MIN_AMERICAN_ODDS)
        & (under.abs() >= MIN_AMERICAN_ODDS)
        & (rows["overround"] >= low - OVERROUND_TOLERANCE)
        & (rows["overround"] <= high + OVERROUND_TOLERANCE)
    )
    return rows[valid].reset_index(drop=True)


def book_closes(priced: pd.DataFrame) -> pd.DataFrame:
    """Each book's closing main line per pitcher (rules 2 and 3 of the module docstring)."""
    keys = [GAME_ID_COLUMN, "player_name", "bookmaker_key"]
    latest = priced.groupby(keys)["offset_minutes"].transform("min")
    closing = priced[priced["offset_minutes"] == latest].copy()
    closing["distance"] = (closing["over_prob_novig"] - 0.5).abs()
    # nearest even first, then the lower line: sort and keep the first row per book and pitcher
    closing["distance_rank"] = (closing["distance"] / BALANCE_TOLERANCE).round()
    closing = closing.sort_values([*keys, "distance_rank", "line"])
    return closing.drop_duplicates(keys).drop(columns=["distance_rank"]).reset_index(drop=True)


def _consensus_row(group: pd.DataFrame) -> dict[str, object]:
    """One pitcher's consensus: the most-quoted line, a tie going to the nearest even, then lower."""
    counts = group["line"].value_counts()
    top = sorted(float(line) for line in counts.index[counts == counts.max()])
    distance = {
        line: abs(float(group.loc[group["line"] == line, "over_prob_novig"].median()) - 0.5)
        for line in top
    }
    best = min(distance.values())
    line = min(value for value in top if distance[value] - best <= BALANCE_TOLERANCE)
    at_line = group[group["line"] == line]
    return {
        "k_close_line": line,
        "k_close_over_dec": float(at_line["over_dec"].median()),
        "k_close_under_dec": float(at_line["under_dec"].median()),
        "k_close_over_prob_novig": float(at_line["over_prob_novig"].median()),
        "k_n_books": len(at_line),
        "k_books_quoting": len(group),
        "k_line_tied": len(top) > 1,
        "k_close_lead_minutes": float(at_line["lead_minutes"].max()),
    }


def with_pitcher_ids(closes: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Book closes with the pitcher's MLBAM id in place of the book's name; unmatched names dropped.

    Raises:
        ValueError: If two book names of one game map to the same pitcher with different
            closes (the name match would be ambiguous).
    """
    named = closes.merge(
        players[[GAME_ID_COLUMN, "player_name", "mlbam_id"]],
        on=[GAME_ID_COLUMN, "player_name"],
        how="inner",
        validate="many_to_one",
    ).rename(columns={"mlbam_id": PITCHER_COLUMN})
    named = named[named[PITCHER_COLUMN].notna()]
    duplicated = named.duplicated([GAME_ID_COLUMN, PITCHER_COLUMN, "bookmaker_key"])
    if duplicated.any():
        raise ValueError(
            f"{int(duplicated.sum())} book closes name one pitcher twice in a game; "
            f"check {PLAYERS_TABLE}"
        )
    return named.reset_index(drop=True)


def consensus_closes(closes: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """The consensus close per (game, pitcher id) (rule 4); names without an id are dropped.

    Raises:
        ValueError: If two book names of one game map to the same pitcher (see
            :func:`with_pitcher_ids`).
    """
    named = with_pitcher_ids(closes, players)
    rows = [
        {GAME_ID_COLUMN: int(game), PITCHER_COLUMN: int(pitcher), **_consensus_row(group)}
        for (game, pitcher), group in named.groupby([GAME_ID_COLUMN, PITCHER_COLUMN], sort=True)
    ]
    return pd.DataFrame(rows, columns=list(CLOSE_COLUMNS))


def load_prop_players(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """``game_pk, player_name, mlbam_id``: the books' pitcher names matched to MLBAM ids."""
    players: pd.DataFrame = connection.execute(
        f"SELECT game_pk, player_name, mlbam_id FROM {PLAYERS_TABLE}"
    ).df()
    return players


def load_strikeout_closes(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The consensus closing strikeout line of every priced pitcher (module docstring)."""
    quotes = connection.execute(book_quotes_sql()).df()
    return consensus_closes(book_closes(priced_quotes(quotes)), load_prop_players(connection))


def load_book_lines(
    connection: duckdb.DuckDBPyConnection, lead_minutes: int, players: pd.DataFrame
) -> pd.DataFrame:
    """Each book's main strikeout line per (game, pitcher id) ``lead_minutes`` before the cutoff.

    Rules 1-3 of the module docstring with the cutoff moved earlier by the lead; ``players`` is
    :func:`load_prop_players`. One row per (game, pitcher, book) with ``line``, ``over_price``,
    ``under_price`` (American) and ``over_prob_novig``.
    """
    quotes = connection.execute(book_quotes_sql(lead_minutes=lead_minutes)).df()
    named = with_pitcher_ids(book_closes(priced_quotes(quotes)), players)
    columns = [GAME_ID_COLUMN, PITCHER_COLUMN, "bookmaker_key", "line", "over_price",
               "under_price", "over_prob_novig"]  # fmt: skip
    lines = named[columns].copy()
    lines[PITCHER_COLUMN] = lines[PITCHER_COLUMN].astype(int)
    return lines


# ---------------------------------------------------------------------------
# Out-of-sample predictions and the bettable starts
# ---------------------------------------------------------------------------
class StrikeoutBacktestSettings(BaseModel):
    """Stake, the over-probability band where the model is trusted, and the edge thresholds."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    test_season: int = 2024
    stake: float = 100.0
    band_low: float = 0.35
    band_high: float = 0.65
    """Band of the model's over chance (push set aside) inside which bets are reported."""
    min_edges: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1)


class SeasonStrikeouts(NamedTuple):
    """One season's out-of-sample expected strikeouts and the distribution size behind them."""

    predictions: pd.DataFrame
    """``game_pk, pitcher_id, mean, size``."""


def out_of_sample_strikeouts(
    model_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    test_season: int,
    builder: TotalBuilder = build_strikeout_ensemble,
) -> SeasonStrikeouts:
    """Expected strikeouts for every ``test_season`` start, from a model fit on earlier seasons."""
    features = model_frame[list(feature_columns)].reset_index(drop=True)
    strikeouts = model_frame[STRIKEOUT_COLUMN].reset_index(drop=True)
    seasons = model_frame[SEASON_COLUMN].reset_index(drop=True)
    earlier, current = seasons < test_season, seasons == test_season
    prediction = fold_strikeouts(
        (features[earlier].reset_index(drop=True), strikeouts[earlier].reset_index(drop=True)),
        features[current].reset_index(drop=True),
        builder,
    )
    keys = model_frame.loc[current.to_numpy(), [GAME_ID_COLUMN, PITCHER_COLUMN]]
    return SeasonStrikeouts(
        pd.DataFrame(
            {
                GAME_ID_COLUMN: keys[GAME_ID_COLUMN].to_numpy(),
                PITCHER_COLUMN: keys[PITCHER_COLUMN].to_numpy(),
                "mean": prediction.means,
                "size": prediction.size,
            }
        )
    )


def strikeout_bettable_starts(
    predictions: SeasonStrikeouts | pd.DataFrame,
    closes: pd.DataFrame,
    actual: pd.DataFrame,
) -> pd.DataFrame:
    """Predictions joined to closing lines, with the outcome and the model's chances.

    Args:
        predictions: :func:`out_of_sample_strikeouts` (or its ``predictions`` frame).
        closes: :func:`load_strikeout_closes`.
        actual: ``game_pk``, ``pitcher_id`` and :data:`STRIKEOUT_COLUMN` of the modeled starts.

    Raises:
        ValueError: If there are predictions but none of their starts has a closing line
            (a season before 2024: the prop pull starts in 2024).
    """
    frame = predictions.predictions if isinstance(predictions, SeasonStrikeouts) else predictions
    keys = [GAME_ID_COLUMN, PITCHER_COLUMN]
    starts = frame.merge(closes, on=keys, how="inner", validate="one_to_one")
    starts = starts.merge(
        actual[[*keys, STRIKEOUT_COLUMN]], on=keys, how="inner", validate="one_to_one"
    )
    if starts.empty and not frame.empty:
        raise ValueError(
            f"none of the {len(frame)} predicted starts has a closing strikeout line; "
            f"{PRICES_TABLE} holds the Odds API pitcher props from 2024 on"
        )
    chances = line_probabilities(
        starts["mean"].to_numpy(), starts["size"].to_numpy(), starts["k_close_line"]
    )
    starts["p_over"], starts["p_under"], starts["p_push"] = (
        chances.over,
        chances.under,
        chances.push,
    )
    starts["p_over_decided"] = chances.over_without_push()
    line, count = starts["k_close_line"], starts[STRIKEOUT_COLUMN]
    starts["result"] = np.select([count > line, count < line], ["over", "under"], default="push")
    return starts


# ---------------------------------------------------------------------------
# Betting
# ---------------------------------------------------------------------------
def in_over_band(starts: pd.DataFrame, settings: StrikeoutBacktestSettings) -> pd.Series[bool]:
    """Starts whose over chance (push set aside) lies in the band."""
    return (starts["p_over_decided"] >= settings.band_low) & (
        starts["p_over_decided"] <= settings.band_high
    )


def settle(starts: pd.DataFrame, side: pd.Series[str], stake: float) -> pd.Series[float]:
    """Profit of each bet: winnings at the side's decimal odds, minus the stake, 0 on a push."""
    odds = np.where(side == "over", starts["k_close_over_dec"], starts["k_close_under_dec"])
    won = starts["result"] == side
    profit = np.where(won, (odds - 1) * stake, -stake)
    return pd.Series(np.where(starts["result"] == "push", 0.0, profit), index=starts.index)


def strikeout_value_bets(
    starts: pd.DataFrame, min_edge: float, stake: float, band: tuple[float, float] | None = None
) -> BacktestResultRow:
    """Bet the side with the larger positive edge over its implied probability, per start.

    The record is ``wins-losses`` (pushes are refunded and counted in neither).
    """
    if band is not None:
        low, high = band
        starts = starts[(starts["p_over_decided"] >= low) & (starts["p_over_decided"] <= high)]
    over_edge = starts["p_over_decided"] - 1 / starts["k_close_over_dec"]
    under_edge = (1 - starts["p_over_decided"]) - 1 / starts["k_close_under_dec"]
    bet_over = (over_edge >= under_edge) & (over_edge > min_edge)
    bet_under = (under_edge > over_edge) & (under_edge > min_edge)
    chosen = starts[bet_over | bet_under]
    side = pd.Series(np.where(bet_over[bet_over | bet_under], "over", "under"), index=chosen.index)
    profit = settle(chosen, side, stake)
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


def strikeout_value_bet_table(
    starts: pd.DataFrame, settings: StrikeoutBacktestSettings, use_band: bool = True
) -> pd.DataFrame:
    """:func:`strikeout_value_bets` at every threshold in ``settings.min_edges``."""
    return threshold_table(starts, settings, strikeout_value_bets, use_band)


def bet_every_side_roi_pct(starts: pd.DataFrame, side: Side, stake: float) -> float:
    """ROI (%) of betting the same side of every start — the naive baselines."""
    if starts.empty:
        return 0.0
    profit = settle(starts, pd.Series(side, index=starts.index), stake)
    return float(profit.sum() / (len(starts) * stake) * 100)


# ---------------------------------------------------------------------------
# Choose the betting setting on one season, bet the next
# ---------------------------------------------------------------------------
def grid_results(
    starts: pd.DataFrame, grid: Sequence[BetSetting], stake: float = 100.0
) -> pd.DataFrame:
    """:func:`src.modeling.backtest.grid_results` with :func:`strikeout_value_bets`."""
    return backtest.grid_results(starts, grid, strikeout_value_bets, stake)


def choose_then_bet(
    bettable: Mapping[int, pd.DataFrame],
    bet_seasons: Sequence[int],
    grid: Sequence[BetSetting] | None = None,
    stake: float = 100.0,
    min_bets: int = MIN_CHOICE_BETS,
) -> pd.DataFrame:
    """Choose the over/under setting on season N-1, bet season N with it.

    :func:`src.modeling.backtest.choose_then_bet` with :func:`strikeout_value_bets`; ``bettable``
    holds each season's :func:`strikeout_bettable_starts` from :func:`out_of_sample_strikeouts`.
    """
    return backtest.choose_then_bet(
        bettable, bet_seasons, strikeout_value_bets, grid, stake, min_bets
    )
