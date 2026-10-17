"""Compute the models' betting returns at the best price by hour and build ``betting_roi_dashboard.html``.

For every game from 2024 on (the first season with per-book prices from The Odds API), the page
holds each book's moneyline and total at 6, 5, 4, 3, 2 and 1 hours before first pitch and at the
close, the out-of-sample predictions of each model, and the result. The page itself picks the bets:
for the books the viewer selects, it takes the best price on each side at the chosen hour, bets
the side whose model chance most exceeds that price's implied chance (the same edge rule as
``src.backtest.value_bets`` and ``src.total_backtest.total_value_bets``), and settles it.

Predictions, all out of sample (each season predicted by models fitted on earlier seasons):

* **V2 ensemble**: the recorded walk-forward run ``V2_RUN_ID`` (June–September).
* **Elo-anchored** and **Elo alone**: ``src.elo_model.walk_forward`` (all months).
* **Totals model** and **compact totals model**: ``src.total_backtest.out_of_sample_totals``
  with the totals notebook's inputs (June–October regulation games).

The functions below the data section re-implement the page's betting rule in Python. The build
prints their returns at the page's default settings so the two can be checked against each other.

**Calibrated expected return.** A model's own expected return (its chance times the price, minus
1) is far above what its bets return, because picking the games with the largest edge picks the
games where the model is most wrong. The page also scores each bet with a calibrated chance,
``sigmoid(L(market) + c * (L(model) - L(market)))`` on the log-odds scale, where the market chance
is the books' median no-vig price at that hour and ``c`` (the weight on the model's disagreement
with it, kept between 0 and 1) is fitted on the seasons before the bet's season only
(:func:`calibration_weights`).

    python -m dashboards.build_betting_roi_dashboard            # compute and build (~5 minutes)
    python -m dashboards.build_betting_roi_dashboard --reuse    # rebuild the page from the data
"""

from __future__ import annotations

import argparse
import datetime
import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from src import elo_model, feature_sets
from src import total_backtest as tb
from src import total_features as tf
from src import total_models as tm
from src.odds_api import close as odds_api_close
from src.odds_join import MATCH_UNMATCHED
from src.warehouse import connect

HERE = Path(__file__).parent
TEMPLATE = HERE / "betting_roi_template.html"
OUTPUT = HERE / "betting_roi_dashboard.html"
DATA_FILE = HERE / "betting_roi_data.json"

V2_RUN_ID: Final[str] = "cdbae570196a48fba78acc2a798d0cf9"
"""The recorded walk-forward run of the adopted V2 model, pinned by id."""
FIRST_SEASON: Final[int] = 2024
"""The Odds API per-book prices start in 2024."""
LEADS: Final[tuple[int, ...]] = (360, 300, 240, 180, 120, 60, 0)
"""Minutes before first pitch, earliest first. 0 is the close (at most 30 minutes before)."""
BOOK_NAMES: Final[dict[str, str]] = {
    "betmgm": "BetMGM",
    "betrivers": "BetRivers",
    "draftkings": "DraftKings",
    "fanatics": "Fanatics",
    "fanduel": "FanDuel",
    "hardrockbet": "Hard Rock",
    "williamhill_us": "Caesars",
}
NO_SKILL: Final[str] = "No skill: every side at the best price"
"""The page's baseline: one unit on both sides of every game."""
MIN_CONSENSUS_BOOKS: Final[int] = 3
"""Books needed for the market-consensus reference at an hour."""
PROBABILITY_SCALE: Final[int] = 10_000
"""Probabilities are stored as whole ten-thousandths; 0 means missing."""
TOTAL_SCALE: Final[int] = 1_000
"""Expected totals and distribution sizes are stored as whole thousandths; 0 means missing."""
BULLPEN_GROUPS: Final[tuple[feature_sets.BullpenGroup, ...]] = ("rest", "roster", "available")
"""The V2 notebook's bullpen groups, which the totals inputs are built from."""
DEFAULT_MONTHS: Final[tuple[int, ...]] = (6, 7, 8, 9)
"""The page's default months: the V2 run's months."""
MIN_CALIBRATION_GAMES: Final[int] = 500
"""Settled games with a market chance needed to fit a model's weight for a season."""


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def lead_prices(
    connection: duckdb.DuckDBPyConnection,
    market: odds_api_close.Market,
    cutoffs: pd.DataFrame,
    leads: Sequence[int] = LEADS,
) -> pd.DataFrame:
    """Each book's usable price for each game at each lead.

    A lead's price is the book's last snapshot before (first pitch minus the lead), taken within
    30 minutes of it, with the same validity and outlier rules as the warehouse's close
    (:func:`src.odds_api.close.market_closes` on cutoffs moved earlier by the lead).

    Raises:
        ValueError: If a (game, lead, book) has more than one usable price.
    """
    parts = []
    for lead in leads:
        shifted = cutoffs.copy()
        shifted["cutoff_ts"] = shifted["cutoff_ts"] - pd.Timedelta(minutes=lead)
        closes, _ = odds_api_close.market_closes(connection, market, shifted)
        parts.append(closes[closes["usable"]].assign(lead=lead))
    prices = pd.concat(parts, ignore_index=True)
    duplicated = prices.duplicated(["game_pk", "lead", "bookmaker_key"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} (game, lead, book) prices are duplicated")
    return prices


def load_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Regular-season games from ``FIRST_SEASON`` on, with the result and the warehouse's closes."""
    games: pd.DataFrame = connection.execute(
        f"""SELECT g.game_pk, CAST(g.season AS INTEGER) AS season,
                   strftime(g.local_date, '%Y-%m-%d') AS date,
                   coalesce(o.away_code, g.away_team) AS away, coalesce(o.home_code, g.home_team) AS home,
                   g.home_score, g.away_score, g.is_tie,
                   CASE WHEN o.odds_match_conf <> '{MATCH_UNMATCHED}'
                        THEN o.close_home_prob_novig END AS close_home_prob,
                   CASE WHEN t.total_match_conf <> '{MATCH_UNMATCHED}'
                        THEN t.total_close_total END AS close_total,
                   CASE WHEN t.total_match_conf <> '{MATCH_UNMATCHED}'
                        THEN t.total_close_over_prob_novig END AS close_over_prob
            FROM silver.games g
            LEFT JOIN platinum.game_odds o ON o.gamePk = g.game_pk
            LEFT JOIN platinum.game_spread_total t ON t.gamePk = g.game_pk
            WHERE g.season >= {FIRST_SEASON}
            ORDER BY g.game_date, g.game_pk"""
    ).df()
    return games


def moneyline_predictions(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """``game_pk, v2, elo_model, elo``: out-of-sample home-win chances."""
    v2 = connection.execute(
        "SELECT game_pk, probability AS v2 FROM meta.model_run_predictions WHERE run_id = ?",
        [V2_RUN_ID],
    ).df()
    if v2.empty:
        raise ValueError(f"run {V2_RUN_ID} has no predictions in meta.model_run_predictions")
    elo = elo_model.walk_forward(elo_model.load_compact_frame(connection))
    elo = elo.rename(columns={"probability": "elo_model", "elo_prob_home": "elo"})
    merged: pd.DataFrame = elo[["game_pk", "elo_model", "elo"]].merge(v2, on="game_pk", how="outer")
    return merged


def total_predictions(
    connection: duckdb.DuckDBPyConnection, inputs: tf.TotalInputs
) -> pd.DataFrame:
    """``game_pk, total_mean, total_size, compact_mean, compact_size``.

    The totals notebook's inputs and leak guard; every season from ``FIRST_SEASON`` on is
    predicted by models fitted on the earlier seasons only.
    """
    allowed = feature_sets.load_allowed_feature_columns(connection)
    frame = tf.prepare_total_frame(inputs)
    v2_columns = feature_sets.build_feature_set(
        "v2",
        feature_sets.lineup_feature_columns(inputs.lineup_features),
        include_team_strength=True,
        bullpen_groups=BULLPEN_GROUPS,
    ).columns
    feature_set = tf.build_total_feature_set(v2_columns, list(frame.columns), tf.TOTAL_GROUPS)
    tf.require_pre_game_total_features(feature_set, allowed, tf.exempt_columns(inputs))
    seasons = sorted(
        int(s) for s in frame[feature_sets.SEASON_COLUMN].unique() if s >= FIRST_SEASON
    )
    full = pd.concat(
        [tb.out_of_sample_totals(frame, list(feature_set.columns), season) for season in seasons]
    ).rename(columns={"mean": "total_mean", "size": "total_size"})
    compact = pd.concat(
        [
            tb.out_of_sample_totals(
                frame, list(tf.COMPACT_TOTAL_COLUMNS), season, builder=tm.build_compact_total_model
            )
            for season in seasons
        ]
    ).rename(columns={"mean": "compact_mean", "size": "compact_size"})
    predictions: pd.DataFrame = full.merge(compact, on="gamePk", how="outer").rename(
        columns={"gamePk": "game_pk"}
    )
    return predictions


def resumed_games(connection: duckdb.DuckDBPyConnection) -> set[int]:
    """Games finished on a later day than they started (suspended and resumed).

    ``bronze.mlb_first_pitch`` lists such a game once per day it was played. Retrosheet marks
    them too, but has no 2026 file yet, so this works for every season.
    """
    rows = connection.execute(
        f"""SELECT game_pk FROM {odds_api_close.FIRST_PITCH_TABLE}
            WHERE status IN ('Final', 'Completed Early')
            GROUP BY game_pk HAVING count(DISTINCT local_date) > 1"""
    ).fetchall()
    return {int(row[0]) for row in rows}


def settlement_flags(history: pd.DataFrame, resumed: set[int]) -> pd.DataFrame:
    """``game_pk, totals_action``: whether a totals bet on the game stands (1) or is void (0).

    A total stands on a regulation game (:func:`src.total_features.history_sql`: nine innings,
    no tie) that was not suspended and finished on another day.
    """
    flags = history[["game_pk", tf.REGULATION_COLUMN]].copy()
    regulation = flags[tf.REGULATION_COLUMN].astype("boolean").fillna(False).astype(bool)
    stands = regulation & ~flags["game_pk"].isin(resumed)
    return pd.DataFrame({"game_pk": flags["game_pk"], "totals_action": stands.astype(int)})


def lead_consensus(prices: pd.DataFrame, minimum_books: int = MIN_CONSENSUS_BOOKS) -> pd.DataFrame:
    """``game_pk, lead, home_prob``: the median no-vig home chance over all books at each lead."""
    grouped = prices.groupby(["game_pk", "lead"])[odds_api_close.MONEYLINE.prob]
    consensus = grouped.agg(["median", "size"]).reset_index()
    consensus = consensus[consensus["size"] >= minimum_books]
    return consensus.rename(columns={"median": "home_prob"})[["game_pk", "lead", "home_prob"]]


def scaled(values: ArrayLike, scale: int) -> list[int]:
    """Whole multiples of ``1 / scale``, with missing values as 0."""
    array = np.asarray(values, dtype=np.float64) * scale
    return [int(v) for v in np.where(np.isfinite(array), np.round(array), 0)]


def grid(
    prices: pd.DataFrame,
    order: pd.Series[int],
    books: Sequence[str],
    column: str,
    scale: int = 1,
    leads: Sequence[int] = LEADS,
) -> list[list[list[int]]]:
    """``[lead][book]`` arrays of ``column`` aligned to the games in ``order`` (0 where missing)."""
    position = pd.Series(np.arange(len(order)), index=order.to_numpy())
    rows = prices[prices["game_pk"].isin(position.index)]
    result: list[list[list[int]]] = []
    for lead in leads:
        at_lead = rows[rows["lead"] == lead]
        per_book: list[list[int]] = []
        for book in books:
            values = np.zeros(len(order))
            mine = at_lead[at_lead["bookmaker_key"] == book]
            values[position[mine["game_pk"]].to_numpy()] = mine[column].to_numpy(dtype=np.float64)
            per_book.append(scaled(values, scale) if scale != 1 else [int(v) for v in values])
        result.append(per_book)
    return result


def compute() -> dict[str, Any]:
    """Every number the page needs, from the warehouse (read-only)."""
    warnings.filterwarnings("ignore")
    with connect(read_only=True) as connection:
        cutoffs = odds_api_close.game_cutoffs(connection)
        moneyline = lead_prices(connection, odds_api_close.MONEYLINE, cutoffs)
        totals = lead_prices(connection, odds_api_close.TOTALS, cutoffs)
        games = load_games(connection)
        ml_models = moneyline_predictions(connection)
        inputs = tf.load_total_inputs(connection)
        total_models = total_predictions(connection, inputs)
        flags = settlement_flags(inputs.history, resumed_games(connection))
    priced = set(moneyline["game_pk"]) | set(totals["game_pk"])
    games = games[games["game_pk"].isin(priced)].reset_index(drop=True)
    games = (
        games.merge(ml_models, on="game_pk", how="left")
        .merge(total_models, on="game_pk", how="left")
        .merge(flags, on="game_pk", how="left")
    )
    books = sorted(set(moneyline["bookmaker_key"]) | set(totals["bookmaker_key"]))
    order = games["game_pk"]
    consensus = lead_consensus(moneyline)
    consensus_grid = []
    for lead in LEADS:
        at_lead = consensus[consensus["lead"] == lead].set_index("game_pk")["home_prob"]
        consensus_grid.append(scaled(order.map(at_lead), PROBABILITY_SCALE))
    regulation = games["totals_action"].fillna(0).astype(int)
    print(
        f"{len(games):,} games {games.groupby('season').size().to_dict()}; books {books}; "
        f"moneyline rows {len(moneyline):,}, totals rows {len(totals):,}",
        flush=True,
    )
    return {
        "built": datetime.date.today().isoformat(),
        "v2_run": V2_RUN_ID,
        "leads": list(LEADS),
        "books": [{"key": book, "name": BOOK_NAMES.get(book, book)} for book in books],
        "games": {
            "pk": [int(v) for v in games["game_pk"]],
            "date": games["date"].tolist(),
            "season": [int(v) for v in games["season"]],
            "away": games["away"].tolist(),
            "home": games["home"].tolist(),
            "away_score": [int(v) for v in games["away_score"]],
            "home_score": [int(v) for v in games["home_score"]],
            "tie": [int(bool(v)) for v in games["is_tie"].fillna(False)],
            "regulation": [int(v) for v in regulation],
        },
        "models": {
            "moneyline": [
                {"key": "v2", "name": "V2 ensemble", "p": scaled(games["v2"], PROBABILITY_SCALE)},
                {
                    "key": "elo_model",
                    "name": "Elo-anchored",
                    "p": scaled(games["elo_model"], PROBABILITY_SCALE),
                },
                {"key": "elo", "name": "Elo alone", "p": scaled(games["elo"], PROBABILITY_SCALE)},
            ],
            "totals": [
                {
                    "key": "total",
                    "name": "Totals model",
                    "mean": scaled(games["total_mean"], TOTAL_SCALE),
                    "size": scaled(games["total_size"], TOTAL_SCALE),
                },
                {
                    "key": "compact",
                    "name": "Compact totals model",
                    "mean": scaled(games["compact_mean"], TOTAL_SCALE),
                    "size": scaled(games["compact_size"], TOTAL_SCALE),
                },
            ],
        },
        "market": {
            "consensus": consensus_grid,
            "close_home": scaled(games["close_home_prob"], PROBABILITY_SCALE),
            "close_line": scaled(games["close_total"], 2),
            "close_over": scaled(games["close_over_prob"], PROBABILITY_SCALE),
        },
        "prices": {
            "moneyline": {
                "home": grid(moneyline, order, books, "home_price"),
                "away": grid(moneyline, order, books, "away_price"),
            },
            "totals": {
                "line": grid(totals, order, books, "total", scale=2),
                "over": grid(totals, order, books, "over_price"),
                "under": grid(totals, order, books, "under_price"),
            },
        },
    }


# ---------------------------------------------------------------------------
# The page's betting rule, in Python
# ---------------------------------------------------------------------------
class Filters(NamedTuple):
    """The page's settings that decide which bets are placed."""

    lead_index: int
    min_edge: float = 0.0
    books: tuple[int, ...] | None = None
    """Book positions in ``data["books"]``; ``None`` means every book."""
    seasons: tuple[int, ...] | None = None
    months: tuple[int, ...] | None = None


class Bet(NamedTuple):
    """One settled bet of one unit."""

    game: int
    side: str
    book: int
    decimal: float
    edge: float
    profit: float
    staked: float
    line: float = float("nan")
    """The total's line (NaN for a moneyline bet)."""


def american_to_decimal(price: ArrayLike) -> NDArray[np.float64]:
    """Decimal odds of American prices (0, meaning missing, becomes NaN)."""
    american = np.asarray(price, dtype=np.float64)
    with np.errstate(divide="ignore"):
        decimal = np.where(american > 0, 1 + american / 100, 1 + 100 / -american)
    result: NDArray[np.float64] = np.where(american == 0, np.nan, decimal)
    return result


def _eligible(data: dict[str, Any], filters: Filters) -> NDArray[np.bool_]:
    games = data["games"]
    season = np.asarray(games["season"])
    month = np.array([int(d[5:7]) for d in games["date"]])
    keep = np.ones(len(season), dtype=bool)
    if filters.seasons is not None:
        keep &= np.isin(season, filters.seasons)
    if filters.months is not None:
        keep &= np.isin(month, filters.months)
    return keep


def _books(data: dict[str, Any], filters: Filters) -> tuple[int, ...]:
    return tuple(range(len(data["books"]))) if filters.books is None else filters.books


def best_prices(
    prices: list[list[list[int]]], lead_index: int, books: Sequence[int]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Best decimal price per game over ``books`` at a lead, and the book it came from (-1 if none).

    A tie goes to the first book in ``books``.
    """
    if not books:
        count = len(prices[lead_index][0]) if prices[lead_index] else 0
        return np.full(count, np.nan), np.full(count, -1, dtype=np.int64)
    table = np.column_stack([american_to_decimal(prices[lead_index][b]) for b in books])
    filled = np.where(np.isnan(table), -np.inf, table)
    choice = np.argmax(filled, axis=1)
    best = filled[np.arange(len(filled)), choice]
    has = np.isfinite(best)
    book = np.where(has, np.asarray(books)[choice], -1)
    return np.where(has, best, np.nan), book


def _settle_moneyline(
    data: dict[str, Any], i: int, side: str, book: int, decimal: float, edge: float
) -> Bet:
    games = data["games"]
    if games["tie"][i]:
        return Bet(i, side, book, decimal, edge, 0.0, 0.0)
    home_won = games["home_score"][i] > games["away_score"][i]
    won = home_won if side == "home" else not home_won
    return Bet(i, side, book, decimal, edge, decimal - 1 if won else -1.0, 1.0)


def _settle_total(
    data: dict[str, Any], i: int, side: str, book: int, decimal: float, edge: float, line: float
) -> Bet:
    games = data["games"]
    if games["regulation"][i] != 1:
        return Bet(i, side, book, decimal, edge, 0.0, 0.0, line)
    total = games["home_score"][i] + games["away_score"][i]
    if total == line:
        return Bet(i, side, book, decimal, edge, 0.0, 1.0, line)
    won = total > line if side == "over" else total < line
    return Bet(i, side, book, decimal, edge, decimal - 1 if won else -1.0, 1.0, line)


def moneyline_bets(data: dict[str, Any], probability: Sequence[int], filters: Filters) -> list[Bet]:
    """Bets on the side whose chance most exceeds the best price's implied chance.

    ``probability`` is a model's home-win chance in ten-thousandths (0 = no prediction). A side
    is bet when its edge is above ``min_edge``; the home side wins a tie of edges.
    """
    books = _books(data, filters)
    home, home_book = best_prices(data["prices"]["moneyline"]["home"], filters.lead_index, books)
    away, away_book = best_prices(data["prices"]["moneyline"]["away"], filters.lead_index, books)
    p = np.asarray(probability, dtype=np.float64) / PROBABILITY_SCALE
    eligible = _eligible(data, filters) & (p > 0) & np.isfinite(home) & np.isfinite(away)
    bets: list[Bet] = []
    for i in np.flatnonzero(eligible):
        home_edge, away_edge = p[i] - 1 / home[i], (1 - p[i]) - 1 / away[i]
        side = "home" if home_edge >= away_edge else "away"
        edge = max(home_edge, away_edge)
        if not edge > filters.min_edge:
            continue
        decimal = float(home[i] if side == "home" else away[i])
        book = int(home_book[i] if side == "home" else away_book[i])
        bets.append(_settle_moneyline(data, int(i), side, book, decimal, float(edge)))
    return bets


def total_bets(
    data: dict[str, Any], mean: Sequence[int], size: Sequence[int], filters: Filters
) -> list[Bet]:
    """Bets on the (book, line, side) whose push-free chance most exceeds its implied chance.

    Chances come from the model's negative binomial (:func:`src.total_models.line_probabilities`)
    at each book's own line. Ties go to the first book, then the over. Games that were not
    regulation games are void (no stake); a total on the line is a push (stake returned).
    """
    prices = data["prices"]["totals"]
    lead = filters.lead_index
    books = _books(data, filters)
    if not books:
        return []
    means = np.asarray(mean, dtype=np.float64) / TOTAL_SCALE
    sizes = np.asarray(size, dtype=np.float64) / TOTAL_SCALE
    predicted = (means > 0) & (sizes > 0)
    lines = np.column_stack(
        [np.asarray(prices["line"][lead][b], dtype=np.float64) / 2 for b in books]
    )
    over = np.column_stack([american_to_decimal(prices["over"][lead][b]) for b in books])
    under = np.column_stack([american_to_decimal(prices["under"][lead][b]) for b in books])
    quoted = (lines > 0) & np.isfinite(over) & np.isfinite(under)
    count, width = lines.shape
    chances = tm.line_probabilities(
        np.repeat(np.where(predicted, means, 1.0), width),
        np.repeat(np.where(predicted, sizes, 1.0), width),
        np.where(quoted, lines, 0.5).ravel(),
    )
    decided = chances.over_without_push().reshape(count, width)
    with np.errstate(invalid="ignore"):
        over_edge = np.where(quoted, decided - 1 / over, -np.inf)
        under_edge = np.where(quoted, (1 - decided) - 1 / under, -np.inf)
    edges = np.stack([over_edge, under_edge], axis=2).reshape(count, 2 * width)
    choice = np.argmax(edges, axis=1)
    best = edges[np.arange(count), choice]
    eligible = _eligible(data, filters) & predicted & (best > filters.min_edge)
    bets: list[Bet] = []
    for i in np.flatnonzero(eligible):
        column, side_index = divmod(int(choice[i]), 2)
        side = "over" if side_index == 0 else "under"
        decimal = float((over if side == "over" else under)[i, column])
        line = float(lines[i, column])
        bets.append(_settle_total(data, int(i), side, books[column], decimal, float(best[i]), line))
    return bets


def no_skill_moneyline_bets(data: dict[str, Any], filters: Filters) -> list[Bet]:
    """One unit on both sides of every game at the best price: the page's no-skill baseline.

    It needs no model, so ``min_edge`` does not apply; its return is the cost of the margin left
    after picking the best price.
    """
    books = _books(data, filters)
    home, home_book = best_prices(data["prices"]["moneyline"]["home"], filters.lead_index, books)
    away, away_book = best_prices(data["prices"]["moneyline"]["away"], filters.lead_index, books)
    eligible = _eligible(data, filters) & np.isfinite(home) & np.isfinite(away)
    bets: list[Bet] = []
    for i in np.flatnonzero(eligible):
        bets.append(
            _settle_moneyline(data, int(i), "home", int(home_book[i]), float(home[i]), np.nan)
        )
        bets.append(
            _settle_moneyline(data, int(i), "away", int(away_book[i]), float(away[i]), np.nan)
        )
    return bets


def no_skill_total_bets(data: dict[str, Any], filters: Filters) -> list[Bet]:
    """One unit on the over and the under of every game at the best prices on the most-quoted line.

    The line is the one most of the selected books quote (ties: the lower line); the best price
    on each side is taken among the books quoting it (ties: the first book).
    """
    prices = data["prices"]["totals"]
    lead = filters.lead_index
    bets: list[Bet] = []
    for i in np.flatnonzero(_eligible(data, filters)):
        quotes = [
            (
                prices["line"][lead][b][i] / 2,
                b,
                prices["over"][lead][b][i],
                prices["under"][lead][b][i],
            )
            for b in _books(data, filters)
            if prices["line"][lead][b][i]
            and prices["over"][lead][b][i]
            and prices["under"][lead][b][i]
        ]
        if not quotes:
            continue
        counts: dict[float, int] = {}
        for quote in quotes:
            counts[quote[0]] = counts.get(quote[0], 0) + 1
        most = max(counts.values())
        line = min(value for value, count in counts.items() if count == most)
        at_line = [quote for quote in quotes if quote[0] == line]
        for side, column in (("over", 2), ("under", 3)):
            decimals = [float(american_to_decimal([quote[column]])[0]) for quote in at_line]
            best = int(np.argmax(decimals))
            bets.append(
                _settle_total(data, int(i), side, at_line[best][1], decimals[best], np.nan, line)
            )
    return bets


# ---------------------------------------------------------------------------
# Calibrated expected return
# ---------------------------------------------------------------------------
def _logit(probability: ArrayLike) -> NDArray[np.float64]:
    chance = np.asarray(probability, dtype=np.float64)
    result: NDArray[np.float64] = np.log(chance / (1 - chance))
    return result


def calibrated_chance(market: ArrayLike, model: ArrayLike, weight: float) -> NDArray[np.float64]:
    """``sigmoid(L(market) + weight * (L(model) - L(market)))``: the model pulled toward the market."""
    market_logit = _logit(market)
    shifted = market_logit + weight * (_logit(model) - market_logit)
    result: NDArray[np.float64] = 1 / (1 + np.exp(-shifted))
    return result


def fit_market_weight(market: ArrayLike, model: ArrayLike, outcome: ArrayLike) -> float:
    """Weight ``c`` in ``logit P(outcome) = L(market) + c * (L(model) - L(market))``, kept in [0, 1].

    One-parameter logistic regression with the market's log-odds as a fixed offset (Newton's
    method; statsmodels is broken in this environment). Below 0 the model's disagreement points
    the wrong way, which is not used as a signal here, so the weight stops at 0: the market.
    """
    offset = _logit(market)
    gap = _logit(model) - offset
    result = np.asarray(outcome, dtype=np.float64)
    weight = 0.0
    for _ in range(50):
        chance = 1 / (1 + np.exp(-(offset + weight * gap)))
        curvature = float(np.sum(gap * gap * chance * (1 - chance)))
        if curvature <= 0:
            break
        step = float(np.sum(gap * (result - chance))) / curvature
        weight += step
        if abs(step) < 1e-10:
            break
    return float(min(max(weight, 0.0), 1.0))


def _no_vig_over(over_price: int, under_price: int) -> float:
    over, under = american_to_decimal([over_price, under_price])
    return float((1 / over) / (1 / over + 1 / under))


def market_over_chance(data: dict[str, Any], lead_index: int, game: int, line: float) -> float:
    """The median no-vig over chance of every book quoting ``line`` at the lead.

    NaN with fewer than ``MIN_CONSENSUS_BOOKS`` such books. Every book counts, not only the ones
    the viewer picks, so the market chance does not move with the page's settings.
    """
    prices = data["prices"]["totals"]
    chances = [
        _no_vig_over(prices["over"][lead_index][b][game], prices["under"][lead_index][b][game])
        for b in range(len(data["books"]))
        if prices["line"][lead_index][b][game] / 2 == line
        and prices["over"][lead_index][b][game]
        and prices["under"][lead_index][b][game]
    ]
    return float(np.median(chances)) if len(chances) >= MIN_CONSENSUS_BOOKS else float("nan")


def modal_line(data: dict[str, Any], lead_index: int, game: int) -> float:
    """The line most books quote at the lead (ties: the lower line); NaN if none."""
    prices = data["prices"]["totals"]
    counts: dict[float, int] = {}
    for b in range(len(data["books"])):
        if (
            prices["line"][lead_index][b][game]
            and prices["over"][lead_index][b][game]
            and prices["under"][lead_index][b][game]
        ):
            line = prices["line"][lead_index][b][game] / 2
            counts[line] = counts.get(line, 0) + 1
    if not counts:
        return float("nan")
    most = max(counts.values())
    return min(line for line, count in counts.items() if count == most)


def _moneyline_training(
    data: dict[str, Any], probability: Sequence[int], lead_index: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``market, model, home_won`` for the settled games with both chances."""
    games = data["games"]
    market = np.asarray(data["market"]["consensus"][lead_index], dtype=np.float64)
    model = np.asarray(probability, dtype=np.float64)
    keep = (market > 0) & (model > 0) & ~np.asarray(games["tie"], dtype=bool)
    home_won = np.asarray(games["home_score"]) > np.asarray(games["away_score"])
    return (
        np.where(keep, market / PROBABILITY_SCALE, np.nan),
        np.where(keep, model / PROBABILITY_SCALE, np.nan),
        home_won.astype(np.float64),
    )


def _totals_training(
    data: dict[str, Any], mean: Sequence[int], size: Sequence[int], lead_index: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``market, model, went_over`` at each game's most-quoted line (regulation, no push)."""
    games = data["games"]
    count = len(games["pk"])
    means = np.asarray(mean, dtype=np.float64) / TOTAL_SCALE
    sizes = np.asarray(size, dtype=np.float64) / TOTAL_SCALE
    lines = np.array([modal_line(data, lead_index, i) for i in range(count)])
    market = np.array(
        [
            market_over_chance(data, lead_index, i, lines[i]) if np.isfinite(lines[i]) else np.nan
            for i in range(count)
        ]
    )
    total = np.asarray(games["home_score"]) + np.asarray(games["away_score"])
    keep = (
        (means > 0)
        & (sizes > 0)
        & np.isfinite(market)
        & (np.asarray(games["regulation"]) == 1)
        & (total != lines)
    )
    chances = tm.line_probabilities(
        np.where(keep, means, 1.0), np.where(keep, sizes, 1.0), np.where(keep, lines, 0.5)
    )
    return (
        np.where(keep, market, np.nan),
        np.where(keep, chances.over_without_push(), np.nan),
        (total > lines).astype(np.float64),
    )


def _season_weights(
    training: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    season: NDArray[np.int64],
    seasons: Sequence[int],
) -> list[float | None]:
    market, model, outcome = training
    usable = np.isfinite(market) & np.isfinite(model)
    weights: list[float | None] = []
    for target in seasons:
        rows = usable & (season < target)
        if rows.sum() < MIN_CALIBRATION_GAMES:
            weights.append(None)
            continue
        weights.append(round(fit_market_weight(market[rows], model[rows], outcome[rows]), 4))
    return weights


def calibration_weights(data: dict[str, Any]) -> dict[str, Any]:
    """Each model's walk-forward weight ``c`` by lead and season (None: too few earlier games).

    ``{"seasons": [...], "moneyline": {key: [[c per season] per lead]}, "totals": {...}}``. The
    weight for a season is fitted on every earlier season's settled games, all months.
    """
    season = np.asarray(data["games"]["season"])
    seasons = sorted({int(s) for s in season})
    result: dict[str, Any] = {"seasons": seasons, "moneyline": {}, "totals": {}}
    for model in data["models"]["moneyline"]:
        result["moneyline"][model["key"]] = [
            _season_weights(_moneyline_training(data, model["p"], li), season, seasons)
            for li in range(len(data["leads"]))
        ]
    for model in data["models"]["totals"]:
        result["totals"][model["key"]] = [
            _season_weights(
                _totals_training(data, model["mean"], model["size"], li), season, seasons
            )
            for li in range(len(data["leads"]))
        ]
    return result


def _weight(
    data: dict[str, Any], market: str, key: str | None, lead_index: int, game: int
) -> float | None:
    """The fitted weight for a bet's model, lead and season; 0 for the no-model references."""
    if key is None:
        return 0.0
    calibration = data["calibration"]
    position = calibration["seasons"].index(data["games"]["season"][game])
    weight: float | None = calibration[market][key][lead_index][position]
    return weight


def moneyline_calibrated(
    data: dict[str, Any],
    bets: Sequence[Bet],
    probability: Sequence[int] | None,
    key: str | None,
    lead_index: int,
) -> NDArray[np.float64]:
    """Calibrated expected return of each bet (NaN without a market chance or a fitted weight).

    ``key`` is the model's key in ``data["calibration"]``; ``None`` (with ``probability`` None
    for the no-skill baseline) scores the bet at the market chance itself.
    """
    market = (
        np.asarray(data["market"]["consensus"][lead_index], dtype=np.float64) / PROBABILITY_SCALE
    )
    result = np.full(len(bets), np.nan)
    for n, bet in enumerate(bets):
        weight = _weight(data, "moneyline", key, lead_index, bet.game)
        if weight is None or not market[bet.game] > 0:
            continue
        model = (
            market[bet.game] if probability is None else probability[bet.game] / PROBABILITY_SCALE
        )
        home = float(calibrated_chance(market[bet.game], model, weight))
        result[n] = (home if bet.side == "home" else 1 - home) * bet.decimal - 1
    return result


def total_calibrated(
    data: dict[str, Any],
    bets: Sequence[Bet],
    mean: Sequence[int] | None,
    size: Sequence[int] | None,
    key: str | None,
    lead_index: int,
) -> NDArray[np.float64]:
    """Calibrated expected return of each totals bet, at the market chance on the bet's own line.

    The push chance is the model's (the market's no-vig price has none); with no model (the
    no-skill baseline) it is 0.
    """
    result = np.full(len(bets), np.nan)
    for n, bet in enumerate(bets):
        weight = _weight(data, "totals", key, lead_index, bet.game)
        market = market_over_chance(data, lead_index, bet.game, bet.line)
        if weight is None or not np.isfinite(market):
            continue
        over, push = market, 0.0
        if mean is not None and size is not None:
            chances = tm.line_probabilities(
                [mean[bet.game] / TOTAL_SCALE], [size[bet.game] / TOTAL_SCALE], [bet.line]
            )
            over = float(calibrated_chance(market, chances.over_without_push()[0], weight))
            push = float(chances.push[0])
        win = (over if bet.side == "over" else 1 - over) * (1 - push)
        result[n] = win * bet.decimal + push - 1
    return result


class Summary(NamedTuple):
    """Totals over a set of bets (void bets are left out)."""

    bets: int
    wins: int
    losses: int
    pushes: int
    staked: float
    profit: float

    @property
    def roi(self) -> float:
        """Profit per unit staked (NaN with nothing staked)."""
        return self.profit / self.staked if self.staked else float("nan")


def summarize(bets: Sequence[Bet]) -> Summary:
    """Record, stake and profit of the placed (non-void) bets."""
    placed = [bet for bet in bets if bet.staked > 0]
    wins = sum(bet.profit > 0 for bet in placed)
    losses = sum(bet.profit < 0 for bet in placed)
    return Summary(
        bets=len(placed),
        wins=wins,
        losses=losses,
        pushes=len(placed) - wins - losses,
        staked=float(sum(bet.staked for bet in placed)),
        profit=float(sum(bet.profit for bet in placed)),
    )


def default_report(data: dict[str, Any]) -> pd.DataFrame:
    """Returns at the page's default settings: every book, every season, June–September, edge above 0."""
    rows = []
    for index, lead in enumerate(data["leads"]):
        filters = Filters(lead_index=index, months=DEFAULT_MONTHS)
        moneyline = [(m["name"], m["p"]) for m in data["models"]["moneyline"]]
        moneyline.append(("Market consensus (no model)", data["market"]["consensus"][index]))
        for name, probability in moneyline:
            result = summarize(moneyline_bets(data, probability, filters))
            rows.append({"market": "moneyline", "model": name, "lead": lead, **result._asdict()})
        result = summarize(no_skill_moneyline_bets(data, filters))
        rows.append({"market": "moneyline", "model": NO_SKILL, "lead": lead, **result._asdict()})
        for model in data["models"]["totals"]:
            result = summarize(total_bets(data, model["mean"], model["size"], filters))
            rows.append(
                {"market": "totals", "model": model["name"], "lead": lead, **result._asdict()}
            )
        result = summarize(no_skill_total_bets(data, filters))
        rows.append({"market": "totals", "model": NO_SKILL, "lead": lead, **result._asdict()})
    report = pd.DataFrame(rows)
    report["roi"] = report["profit"] / report["staked"]
    return report


def build(data: dict[str, Any]) -> None:
    """Write the page from the template and the computed data."""
    page = TEMPLATE.read_text(encoding="utf-8").replace(
        "__DATA__", json.dumps(data, separators=(",", ":"))
    )
    OUTPUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(page) // 1024} KB)")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="rebuild the page from the saved data")
    parser.add_argument(
        "--report", action="store_true", help="print the returns at the page's defaults"
    )
    arguments = parser.parse_args()
    if arguments.reuse:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    else:
        data = compute()
    data["calibration"] = calibration_weights(data)
    if not arguments.reuse:
        DATA_FILE.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    if arguments.report:
        report = default_report(data)
        print(report.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    build(data)


if __name__ == "__main__":
    main()
