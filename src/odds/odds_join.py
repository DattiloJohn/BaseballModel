"""Flatten the SBR odds feeds and join them to the MLB games.

Two scraper outputs feed this module, both in the scraper's JSON layout:

    mlb-odds-scraper/my_data.json                moneyline
    mlb-odds-scraper/my_data_spread_total.json   point spread (run line) and totals

The feeds carry no game id, so games are matched to ``game_pk`` the way the Retrosheet
crosswalk matches: both sides are reduced to franchise codes and the park-local date, joined
on ``(local_date, home_code, away_code)``, and a doubleheader's two games are told apart by
start time (then score).

A book's "closing" line is its latest price when the scraper ran, which for some games
was after first pitch. Lines that moved further from the book's own opening price than
any pre-game move does are flagged ``close_in_game`` and left out of the consensus.
Price pairs that are not a real two-sided price (placeholders such as -10000/-10000, a
side recorded as 0, implied probabilities summing outside 1.00-1.10) are flagged
``open_invalid`` / ``close_invalid``; a book whose open or close is invalid stays out of
the closing consensus, and so out of the backtest.

Run lines and totals follow the same price rules and add checks on the line itself. A priced
run line needs two mirrored spreads between 1.5 and 6.5 in size (-1.5 / +1.5). A priced
total needs 5 to 13.5 runs. A run line whose number changed between open and close is not
usable, because its cover probability is for a different side or size. A total that moved
more than 2 runs is not usable. Books quote different totals on the same game (8.5 and 9),
and a no-vig probability only means something at one line, so each market's consensus is
taken at the most common line among the books, not at a median line.

Writes these tables:

    silver.odds_book_lines        one row per (game, sportsbook) moneyline record
    gold.odds_by_game             one row per game, median consensus across books
    silver.odds_spread_lines      one row per (game, sportsbook) run-line record
    gold.odds_spread_by_game      one row per game, consensus run line
    silver.odds_total_lines       one row per (game, sportsbook) total record
    gold.odds_total_by_game       one row per game, consensus total

It no longer writes ``platinum.game_odds`` or ``platinum.game_spread_total``. Those two tables
now hold the Odds API closing lines and belong to ``src.odds_api_close``; the SBR versions, with
the opening lines, are frozen in ``archive.platinum_game_odds`` and
``archive.platinum_game_spread_total``. The join to the MLB games is still computed here, for
the match counts in the build log, but its result is not stored.

    python -m src.odds.odds_join [--feed PATH] [--market-feed PATH]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from pydantic.alias_generators import to_camel

from src.core.config import get_logger, get_settings
from src.core.functions import american_to_decimal, american_to_probability
from src.core.teams import fullname_to_retro
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__, timestamped=True)

SOURCES: Final[tuple[str, ...]] = (
    "src/odds/odds_join.py",
    "src/core/functions.py",
    "src/core/teams.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.odds.odds_join"

MatchConfidence: TypeAlias = Literal["high", "date_teams_only", "unmatched"]
MATCH_HIGH: Final[MatchConfidence] = "high"
"""Date, teams and the exact final score agree."""
MATCH_DATE_TEAMS: Final[MatchConfidence] = "date_teams_only"
"""Date and teams agree but the scores differ."""
MATCH_UNMATCHED: Final[MatchConfidence] = "unmatched"
"""No odds attached."""

MarketName: TypeAlias = Literal["moneyline", "pointspread", "totals"]
"""The feed's market keys: moneyline, run line (point spread) and total."""

MAX_PREGAME_LINE_MOVE: Final[float] = 0.15
"""Largest open-to-close move in a book's no-vig probability accepted as pre-game.

Measured on the 2021-2024 moneyline feed: the direction of moves up to 0.15 matches the
winner about half the time, as a pre-game move should; moves beyond 0.20 match it 79-91%
of the time (prices like -5500/+1700), because the game was already under way. Run lines
and totals use the same threshold; it has not been measured on them.
"""

VALID_OVERROUND: Final[tuple[float, float]] = (1.00, 1.10)
"""Range a book's two implied probabilities must sum to for the pair to be a real price.

Real moneylines sum to about 1.02-1.07. Everything outside was a data fault: placeholders
posted before a market opens (BetMGM opens of -10000/-10000, one FanDuel close of
-100000/-100000, summing far above 1), Caesars 2021 opens with one side recorded as 0
(summing below 1, which no single book can post) and three garbled pairs at 1.12-1.18.
"""

MIN_AMERICAN_ODDS: Final[int] = 100
"""American odds are at least 100 in absolute value; 0 marks a missing side."""

MIN_RUN_LINE: Final[float] = 1.5
"""Smallest absolute run line. MLB run lines are 1.5 or more.

Bet Rivers quoted +-1.0 from 2022 on, with prices unlike the other books' +-1.5 (for example
-104/-124 where the others have +140/-160 on the favourite). That is a different product, so
it is not a valid run line here.
"""

MAX_RUN_LINE: Final[float] = 6.5
"""Largest absolute run line. Larger lines are live (blowouts in 2021) or sentinels (+-999)."""

MIRROR_TOLERANCE: Final[float] = 1e-9
"""Two run lines mirror each other when they sum to zero, up to float noise."""

VALID_TOTAL: Final[tuple[float, float]] = (5.0, 13.5)
"""Range a priced total must fall in, in runs.

Opening totals below 5 or above 13.5 are data faults (0.5, 0.0 and a 999 sentinel, or 14-17
totals posted while other books had 9). Closing totals there are mostly live lines.
"""

MAX_PREGAME_TOTAL_MOVE: Final[float] = 2.0
"""Largest open-to-close move, in runs, of a book's total accepted as pre-game.

Moves past 2 runs were 1.1% of paired totals. Their direction matches the runs scored
about 63% of the time, against about 55% for the smallest moves, and 79% past 4 runs. The
test does not show a sharp break, so 2 runs is a judgment, not a measured boundary.
"""

PRICE_FIELDS: Final[dict[MarketName, tuple[str, ...]]] = {
    "moneyline": ("home_odds", "away_odds"),
    "pointspread": ("home_odds", "away_odds", "home_spread", "away_spread"),
    "totals": ("over_odds", "under_odds", "total"),
}
"""Fields carried for each market, opening and closing, in the order the tables use."""

SBR_TEAM_NAME_ALIASES: Final[dict[str, str]] = {"Athletics Athletics": "Athletics"}
"""SBR spellings that differ from MLB's (the 2025 Athletics), mapped before code lookup."""

PARK_TIME_ZONE: Final[str] = "America/New_York"
"""Zone used to turn the feed's UTC start time into the matching date."""

GAME_KEYS: Final[list[str]] = [
    "game_date", "start_utc", "away_code", "home_code", "away_team",
    "home_team", "home_score", "away_score", "game_type", "season",
]  # fmt: skip
"""Columns that identify one feed game; every per-book row of a game carries them."""

MONEYLINE_JOIN_COLUMNS: Final[tuple[str, ...]] = (
    "n_books", "open_home_prob", "open_home_prob_novig", "close_home_prob",
    "close_home_prob_novig", "close_home_dec", "close_away_dec",
)  # fmt: skip
"""Per-game consensus columns carried onto the MLB games for the moneyline."""

SPREAD_JOIN_COLUMNS: Final[tuple[str, ...]] = (
    "n_books", "open_home_spread", "n_open_books_at_line", "open_home_cover_prob_novig",
    "close_home_spread", "n_books_at_line", "close_home_cover_prob_novig",
    "close_home_dec", "close_away_dec",
)  # fmt: skip
"""Per-game consensus columns carried onto the MLB games for the run line."""

TOTAL_JOIN_COLUMNS: Final[tuple[str, ...]] = (
    "n_books", "open_total", "n_open_books_at_line", "open_over_prob_novig",
    "close_total", "n_books_at_line", "close_over_prob_novig",
    "close_over_dec", "close_under_dec",
)  # fmt: skip
"""Per-game consensus columns carried onto the MLB games for the total."""


# ---------------------------------------------------------------------------
# Feed models
# ---------------------------------------------------------------------------
class FeedModel(BaseModel):
    """Base for SBR feed payloads: camelCase JSON, strict types, unknown fields ignored."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="ignore", alias_generator=to_camel, populate_by_name=True
    )


class MoneylinePrices(FeedModel):
    """American moneyline prices for both sides at one moment."""

    home_odds: int | float | None = None
    away_odds: int | float | None = None


class PointSpreadPrices(FeedModel):
    """Run-line prices and lines for both sides at one moment; the away line mirrors the home."""

    home_odds: int | float | None = None
    away_odds: int | float | None = None
    home_spread: float | None = None
    away_spread: float | None = None


class TotalPrices(FeedModel):
    """Over and under prices and the total they are quoted on, at one moment."""

    over_odds: int | float | None = None
    under_odds: int | float | None = None
    total: float | None = None


class SportsbookMoneyline(FeedModel):
    """One sportsbook's opening and latest (closing) moneyline for a game."""

    sportsbook: str | None = None
    opening_line: MoneylinePrices | None = None
    current_line: MoneylinePrices | None = None


class SportsbookPointSpread(FeedModel):
    """One sportsbook's opening and latest (closing) run line for a game."""

    sportsbook: str | None = None
    opening_line: PointSpreadPrices | None = None
    current_line: PointSpreadPrices | None = None


class SportsbookTotal(FeedModel):
    """One sportsbook's opening and latest (closing) total for a game."""

    sportsbook: str | None = None
    opening_line: TotalPrices | None = None
    current_line: TotalPrices | None = None


class GameOdds(FeedModel):
    """Every market for a game; the moneyline, run line and total are used."""

    moneyline: list[SportsbookMoneyline] = Field(default_factory=list)
    pointspread: list[SportsbookPointSpread] = Field(default_factory=list)
    totals: list[SportsbookTotal] = Field(default_factory=list)


class FeedTeam(FeedModel):
    """A team as named by the feed."""

    full_name: str | None = None


class GameView(FeedModel):
    """Schedule and result facts for a game."""

    start_date: str | None = None
    game_type: str | None = None
    game_status_text: str | None = None
    away_team: FeedTeam = FeedTeam()
    home_team: FeedTeam = FeedTeam()
    away_team_score: int | None = None
    home_team_score: int | None = None


class FeedGame(FeedModel):
    """One game in the feed."""

    game_view: GameView = GameView()
    odds: GameOdds = GameOdds()


OddsFeed: TypeAlias = dict[str, list[FeedGame]]
"""Games keyed by the feed's date string (``YYYY-MM-DD``)."""
ODDS_FEED_ADAPTER: Final[TypeAdapter[OddsFeed]] = TypeAdapter(OddsFeed)


class OddsBuildSummary(BaseModel):
    """Row counts and match quality of an odds build."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    book_lines: int
    games_with_odds: int
    mlb_games: int
    matched_games: int
    match_confidence: dict[str, int]
    spread_matched_games: int
    total_matched_games: int

    @property
    def matched_pct(self) -> float:
        """Share of MLB games with attached moneyline odds, in percent."""
        return 100 * self.matched_games / self.mlb_games if self.mlb_games else 0.0


# ---------------------------------------------------------------------------
# Flatten: one row per (game, sportsbook) for each market
# ---------------------------------------------------------------------------
def load_feed(path: Path | None = None) -> OddsFeed:
    """Read and validate an odds feed (the moneyline feed unless ``path`` is given).

    Raises:
        FileNotFoundError: If the feed file does not exist.
        pydantic.ValidationError: If the feed has an unexpected shape.
    """
    feed_path = path or get_settings().paths.odds_feed_path
    return ODDS_FEED_ADAPTER.validate_json(feed_path.read_bytes())


def sbr_team_code(name: str | None) -> str | None:
    """Retrosheet franchise code for an SBR team name."""
    return fullname_to_retro(SBR_TEAM_NAME_ALIASES.get(name, name) if name else name)


def _book_rows(feed: OddsFeed, market: MarketName) -> list[dict[str, object]]:
    """One row per (game, sportsbook) for ``market``, opening and closing prices side by side."""
    rows: list[dict[str, object]] = []
    for game_date, games in feed.items():
        for game in games:
            view = game.game_view
            game_columns: dict[str, object] = {
                "game_date": game_date,
                "start_utc": view.start_date,
                "game_type": view.game_type,
                "status": view.game_status_text,
                "away_team": view.away_team.full_name,
                "home_team": view.home_team.full_name,
                "away_code": sbr_team_code(view.away_team.full_name),
                "home_code": sbr_team_code(view.home_team.full_name),
                "away_score": view.away_team_score,
                "home_score": view.home_team_score,
            }
            for book in getattr(game.odds, market):
                row: dict[str, object] = {**game_columns, "sportsbook": book.sportsbook}
                for side, prices in (("open", book.opening_line), ("close", book.current_line)):
                    for field in PRICE_FIELDS[market]:
                        row[f"{side}_{field}"] = None if prices is None else getattr(prices, field)
                rows.append(row)
    return rows


def _book_frame(feed: OddsFeed, market: MarketName) -> pd.DataFrame:
    """Book rows with dates typed and every price column numeric; no derived columns yet."""
    book_lines = pd.DataFrame(_book_rows(feed, market))
    book_lines["game_date"] = pd.to_datetime(book_lines["game_date"])
    book_lines["start_utc"] = pd.to_datetime(book_lines["start_utc"], utc=True)
    book_lines["season"] = book_lines["game_date"].dt.year
    for side in ("open", "close"):
        for field in PRICE_FIELDS[market]:
            column = f"{side}_{field}"
            book_lines[column] = pd.to_numeric(book_lines[column], errors="coerce")
    return book_lines


def _no_vig_probability(first: pd.Series[float], second: pd.Series[float]) -> pd.Series[float]:
    """Probability of the first side with the book's margin removed from both sides."""
    first_prob = first.map(american_to_probability)
    second_prob = second.map(american_to_probability)
    no_vig: pd.Series[float] = first_prob / (first_prob + second_prob)
    return no_vig


def _invalid_price_pair(first: pd.Series[float], second: pd.Series[float]) -> pd.Series[bool]:
    """Pairs that are present but not a real two-sided price (a missing pair is not flagged)."""
    present = first.notna() & second.notna()
    real_odds = (first.abs() >= MIN_AMERICAN_ODDS) & (second.abs() >= MIN_AMERICAN_ODDS)
    overround = first.map(american_to_probability) + second.map(american_to_probability)
    low, high = VALID_OVERROUND
    invalid: pd.Series[bool] = present & ~(real_odds & overround.between(low, high))
    return invalid


def _invalid_run_line(
    home_odds: pd.Series[float],
    away_odds: pd.Series[float],
    home_spread: pd.Series[float],
    away_spread: pd.Series[float],
) -> pd.Series[bool]:
    """A priced run line whose spreads are missing, do not mirror, or are outside the run-line sizes."""
    priced = home_odds.notna() & away_odds.notna()
    mirrored = (home_spread + away_spread).abs() < MIRROR_TOLERANCE
    real_line = home_spread.abs().between(MIN_RUN_LINE, MAX_RUN_LINE)
    invalid: pd.Series[bool] = priced & ~(mirrored & real_line)
    return invalid


def _invalid_total_line(
    over_odds: pd.Series[float], under_odds: pd.Series[float], total: pd.Series[float]
) -> pd.Series[bool]:
    """A priced total whose number of runs is missing or outside :data:`VALID_TOTAL`."""
    priced = over_odds.notna() & under_odds.notna()
    low, high = VALID_TOTAL
    invalid: pd.Series[bool] = priced & ~total.between(low, high)
    return invalid


def _close_usability(
    book_lines: pd.DataFrame, prob: str, line_moved: pd.Series[bool] | None = None
) -> None:
    """Set ``close_in_game`` and ``close_usable`` from the open-to-close move in ``prob``.

    ``prob`` is the no-vig column stub without the open/close prefix (``home_prob_novig``).
    A close is usable when its open is valid too and it did not move in game. ``line_moved``
    (run lines and totals) marks closes whose line differs from the open: their probability is
    for another line, so it cannot be compared with the open. Those closes are not usable, and
    the flag is stored as ``close_line_moved``.
    """
    line_move = (book_lines[f"close_{prob}"] - book_lines[f"open_{prob}"]).abs()
    book_lines["close_in_game"] = line_move > MAX_PREGAME_LINE_MOVE
    usable = (
        book_lines[f"close_{prob}"].notna()
        & book_lines[f"open_{prob}"].notna()
        & ~book_lines["close_in_game"]
    )
    if line_moved is not None:
        book_lines["close_line_moved"] = line_moved
        usable &= ~line_moved
    book_lines["close_usable"] = usable


def flatten_book_lines(feed: OddsFeed) -> pd.DataFrame:
    """One tidy row per (game, sportsbook) with implied probabilities and decimal payouts.

    An invalid price pair (see :data:`VALID_OVERROUND`) is flagged ``open_invalid`` /
    ``close_invalid`` and gets no derived values; ``close_usable`` marks the closes the
    consensus (and so the backtest) may use: a valid close, a valid open to check it
    against, and no in-game move.
    """
    book_lines = _book_frame(feed, "moneyline")
    for side in ("open", "close"):
        book_lines[f"{side}_invalid"] = _invalid_price_pair(
            book_lines[f"{side}_home_odds"], book_lines[f"{side}_away_odds"]
        )
    # derived columns read the odds with invalid pairs blanked; the raw odds stay as scraped
    open_home, open_away, close_home, close_away = (
        book_lines[f"{side}_{team}_odds"].mask(book_lines[f"{side}_invalid"])
        for side, team in (("open", "home"), ("open", "away"), ("close", "home"), ("close", "away"))
    )
    book_lines["open_home_prob"] = open_home.map(american_to_probability)
    book_lines["close_home_prob"] = close_home.map(american_to_probability)
    # the two implied probabilities sum to more than 1 by the book's margin
    book_lines["open_home_prob_novig"] = _no_vig_probability(open_home, open_away)
    book_lines["close_home_prob_novig"] = _no_vig_probability(close_home, close_away)
    _close_usability(book_lines, "home_prob_novig")
    # what a book actually pays, needed for backtests
    book_lines["close_home_dec"] = close_home.map(american_to_decimal)
    book_lines["close_away_dec"] = close_away.map(american_to_decimal)
    return book_lines


def flatten_spread_lines(feed: OddsFeed) -> pd.DataFrame:
    """One tidy row per (game, sportsbook) run line, with the home side's cover probability.

    ``home_cover_prob_novig`` is the no-vig probability of the home side at the book's own
    home line. A priced run line that is not valid (see :func:`_invalid_run_line`) is
    flagged like an invalid moneyline and gets no derived values. A close whose line differs
    from the open is not usable (``close_line_moved``).
    """
    run_lines = _book_frame(feed, "pointspread")
    for side in ("open", "close"):
        run_lines[f"{side}_invalid"] = _invalid_price_pair(
            run_lines[f"{side}_home_odds"], run_lines[f"{side}_away_odds"]
        ) | _invalid_run_line(
            run_lines[f"{side}_home_odds"],
            run_lines[f"{side}_away_odds"],
            run_lines[f"{side}_home_spread"],
            run_lines[f"{side}_away_spread"],
        )
    open_home, open_away, close_home, close_away = (
        run_lines[f"{side}_{team}_odds"].mask(run_lines[f"{side}_invalid"])
        for side, team in (("open", "home"), ("open", "away"), ("close", "home"), ("close", "away"))
    )
    run_lines["open_home_cover_prob_novig"] = _no_vig_probability(open_home, open_away)
    run_lines["close_home_cover_prob_novig"] = _no_vig_probability(close_home, close_away)
    # a flipped or resized line changes which side's cover is priced, so it is not comparable
    line_moved = (
        run_lines["open_home_spread"].notna()
        & run_lines["close_home_spread"].notna()
        & (run_lines["close_home_spread"] != run_lines["open_home_spread"])
    )
    _close_usability(run_lines, "home_cover_prob_novig", line_moved)
    run_lines["close_home_dec"] = close_home.map(american_to_decimal)
    run_lines["close_away_dec"] = close_away.map(american_to_decimal)
    return run_lines


def flatten_total_lines(feed: OddsFeed) -> pd.DataFrame:
    """One tidy row per (game, sportsbook) total, with the no-vig probability of the over.

    A priced total whose number of runs is not valid (see :func:`_invalid_total_line`) is
    flagged like an invalid moneyline and gets no derived values. A close that moved more
    than :data:`MAX_PREGAME_TOTAL_MOVE` runs from the open is not usable (``close_line_moved``).
    """
    totals = _book_frame(feed, "totals")
    for side in ("open", "close"):
        totals[f"{side}_invalid"] = _invalid_price_pair(
            totals[f"{side}_over_odds"], totals[f"{side}_under_odds"]
        ) | _invalid_total_line(
            totals[f"{side}_over_odds"], totals[f"{side}_under_odds"], totals[f"{side}_total"]
        )
    over_open, under_open, over_close, under_close = (
        totals[f"{side}_{team}_odds"].mask(totals[f"{side}_invalid"])
        for side, team in (
            ("open", "over"),
            ("open", "under"),
            ("close", "over"),
            ("close", "under"),
        )
    )
    totals["open_over_prob_novig"] = _no_vig_probability(over_open, under_open)
    totals["close_over_prob_novig"] = _no_vig_probability(over_close, under_close)
    line_moved = (totals["close_total"] - totals["open_total"]).abs() > MAX_PREGAME_TOTAL_MOVE
    _close_usability(totals, "over_prob_novig", line_moved)
    totals["close_over_dec"] = over_close.map(american_to_decimal)
    totals["close_under_dec"] = under_close.map(american_to_decimal)
    return totals


# ---------------------------------------------------------------------------
# Consensus: one row per game
# ---------------------------------------------------------------------------
def consensus_by_game(book_lines: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-book moneyline rows to one median-consensus row per game.

    The closing columns use only the books whose close is ``close_usable``; ``n_books``
    counts those books. A game without one keeps its opening consensus and has no
    closing line, so the backtest skips it. ``open_home_prob_novig`` is the median of
    every valid opening price with the margin removed — posted before the game, so it can
    serve as a pre-game input (unlike any closing column).
    """
    close_columns = ["close_home_prob", "close_home_prob_novig", "close_home_dec", "close_away_dec"]
    book_lines = book_lines.copy()
    book_lines.loc[~book_lines["close_usable"], close_columns] = np.nan
    book_lines["pregame_close_book"] = book_lines["sportsbook"].where(
        book_lines["close_home_prob_novig"].notna()
    )
    by_game = book_lines.groupby(GAME_KEYS, as_index=False, dropna=False).agg(
        n_books=("pregame_close_book", "nunique"),
        open_home_prob=("open_home_prob", "median"),
        open_home_prob_novig=("open_home_prob_novig", "median"),
        close_home_prob=("close_home_prob", "median"),
        close_home_prob_novig=("close_home_prob_novig", "median"),
        close_home_dec=("close_home_dec", "median"),
        close_away_dec=("close_away_dec", "median"),
    )
    by_game["local_date"] = by_game["start_utc"].dt.tz_convert(PARK_TIME_ZONE).dt.date
    return by_game


def _modal_line_frame(
    books: pd.DataFrame, line: str, values: Sequence[str], count_column: str
) -> pd.DataFrame:
    """One row per game: the most common ``line`` and the median of ``values`` at that line.

    ``count_column`` holds how many books quoted that line. Ties on the count go to the
    lower line, so the result does not depend on row order.
    """
    rows: list[dict[str, object]] = []
    for key, group in books.groupby(GAME_KEYS, dropna=False):
        row: dict[str, object] = dict(zip(GAME_KEYS, key, strict=True))
        lines = group[line].dropna()
        if lines.empty:
            row.update({line: np.nan, count_column: 0, **{value: np.nan for value in values}})
        else:
            counts = lines.value_counts().sort_index()
            modal = counts.idxmax()
            at_line = group[group[line] == modal]
            row.update(
                {
                    line: modal,
                    count_column: len(at_line),
                    **{value: at_line[value].median() for value in values},
                }
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=[*GAME_KEYS, line, count_column, *values])


def line_consensus_by_game(
    book_lines: pd.DataFrame, line: str, prob: str, decimal_columns: tuple[str, str]
) -> pd.DataFrame:
    """Collapse per-book run lines or totals to one row per game, at the most common line.

    ``line`` is the column without its open/close prefix (``home_spread``, ``total``) and
    ``prob`` the no-vig stub (``home_cover_prob_novig``, ``over_prob_novig``). Each side is
    taken at its own modal line: the opening one over every valid opening price, the
    closing one over the usable closes. The probability and payouts are medians over the
    books quoting that line. ``n_books`` counts the usable closes at any line.
    """
    usable_closes = book_lines[book_lines["close_usable"]]
    valid_opens = book_lines[book_lines[f"open_{prob}"].notna()]
    opened = _modal_line_frame(
        valid_opens, f"open_{line}", [f"open_{prob}"], "n_open_books_at_line"
    )
    closed = _modal_line_frame(
        usable_closes,
        f"close_{line}",
        [f"close_{prob}", *decimal_columns],
        "n_books_at_line",
    )
    counts = usable_closes.groupby(GAME_KEYS, dropna=False).size().rename("n_books").reset_index()
    by_game = (
        book_lines[GAME_KEYS]
        .drop_duplicates()
        .merge(opened, on=GAME_KEYS, how="left")
        .merge(closed, on=GAME_KEYS, how="left")
        .merge(counts, on=GAME_KEYS, how="left")
    )
    for count in ("n_books", "n_open_books_at_line", "n_books_at_line"):
        by_game[count] = by_game[count].fillna(0).astype(int)
    by_game["local_date"] = by_game["start_utc"].dt.tz_convert(PARK_TIME_ZONE).dt.date
    return by_game


# ---------------------------------------------------------------------------
# Join to MLB games
# ---------------------------------------------------------------------------
def load_mlb_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """MLB games reduced to matchable keys, read from ``silver.games``.

    ``local_date`` comes from the warehouse, so the odds join and the Retrosheet
    crosswalk share one definition of the park-local date.
    """
    games = connection.execute("""
        SELECT game_pk AS gamePk, game_date, local_date,
               home_team AS home_name, away_team AS away_name,
               home_score, away_score
        FROM silver.games
    """).df()
    games["local_date"] = pd.to_datetime(games["local_date"]).dt.date
    games["home_code"] = games["home_name"].map(fullname_to_retro)
    games["away_code"] = games["away_name"].map(fullname_to_retro)
    unmapped = int(games["home_code"].isna().sum() + games["away_code"].isna().sum())
    if unmapped:
        logger.warning("%d MLB rows have unmapped team names", unmapped)
    return games


def _one_feed_game_per_mlb_game(ranked: pd.DataFrame, value_columns: Sequence[str]) -> pd.DataFrame:
    """Each MLB game's best-ranked candidate whose feed game is not already taken.

    A game left with no free candidate keeps one row with its odds columns emptied.
    """
    taken: set[int] = set()
    picked: dict[int, int] = {}
    fallback: dict[int, int] = {}
    for row, game_pk, feed_row in zip(
        ranked.index, ranked["gamePk"], ranked["_feed_row"], strict=True
    ):
        fallback.setdefault(game_pk, row)
        if game_pk in picked or (pd.notna(feed_row) and int(feed_row) in taken):
            continue
        if pd.notna(feed_row):
            taken.add(int(feed_row))
        picked[game_pk] = row
    left_without = [game_pk for game_pk in fallback if game_pk not in picked]
    joined = ranked.loc[[*picked.values(), *(fallback[pk] for pk in left_without)]].copy()
    feed_columns = ["home_score_odds", "away_score_odds", "start_utc", "game_type", *value_columns]
    emptied = joined["gamePk"].isin(left_without)
    joined.loc[emptied, feed_columns] = np.nan
    joined.loc[emptied, ["score_eq", "has_odds"]] = False
    return joined.sort_values("gamePk")


def join_to_mlb(
    mlb_games: pd.DataFrame,
    odds_by_game: pd.DataFrame,
    value_columns: Sequence[str] = MONEYLINE_JOIN_COLUMNS,
    presence_column: str = "close_home_prob_novig",
) -> pd.DataFrame:
    """Left-join one market's consensus onto every MLB game, one feed game per MLB game.

    Candidates share the park-local date and both franchise codes. The nearest start
    time wins, then an agreeing final score: the feed's scores are sometimes a run off,
    while its start times separate a doubleheader's two games reliably. A game counts as
    having odds when ``presence_column`` (its closing no-vig probability) is present.
    """
    odds_columns = [
        "local_date", "home_code", "away_code", "start_utc", "game_type",
        *value_columns, "home_score", "away_score",
    ]  # fmt: skip
    feed_games = odds_by_game[odds_columns].assign(_feed_row=np.arange(len(odds_by_game)))
    candidates = mlb_games.merge(
        feed_games,
        on=["local_date", "home_code", "away_code"],
        how="left",
        suffixes=("", "_odds"),
    ).reset_index(drop=True)
    candidates["score_eq"] = (candidates["home_score"] == candidates["home_score_odds"]) & (
        candidates["away_score"] == candidates["away_score_odds"]
    )
    candidates["has_odds"] = candidates[presence_column].notna()
    # silver.games.game_date is the scheduled first pitch in park-agnostic Eastern time
    feed_start = candidates["start_utc"].dt.tz_convert(PARK_TIME_ZONE).dt.tz_localize(None)
    candidates["start_gap"] = (feed_start - pd.to_datetime(candidates["game_date"])).abs()
    ranked = candidates.sort_values(
        ["start_gap", "score_eq", "has_odds"], ascending=[True, False, False], na_position="last"
    )
    joined = _one_feed_game_per_mlb_game(ranked, value_columns)
    joined["odds_match_conf"] = np.where(
        ~joined["has_odds"].astype(bool),
        MATCH_UNMATCHED,
        np.where(joined["score_eq"].astype(bool), MATCH_HIGH, MATCH_DATE_TEAMS),
    )
    return joined.drop(
        columns=[
            "home_score_odds",
            "away_score_odds",
            "score_eq",
            "has_odds",
            "start_gap",
            "_feed_row",
        ],
        errors="ignore",
    ).reset_index(drop=True)


def _market_part(joined: pd.DataFrame, prefix: str, value_columns: Sequence[str]) -> pd.DataFrame:
    """One market's join keys and consensus columns, renamed with the market as a prefix."""
    part = joined[["gamePk", "odds_match_conf", *value_columns]]
    renames = {
        "odds_match_conf": f"{prefix}_match_conf",
        **{c: f"{prefix}_{c}" for c in value_columns},
    }
    return part.rename(columns=renames)


def join_spread_and_total(
    mlb_games: pd.DataFrame, spread_by_game: pd.DataFrame, total_by_game: pd.DataFrame
) -> pd.DataFrame:
    """One row per MLB game with the run-line and total consensus side by side.

    Each market is matched to the MLB games by the moneyline's rule, so a doubleheader's two
    games keep their own lines. The columns are prefixed ``spread_`` and ``total_``, each
    market carrying its own ``*_match_conf``.
    """
    spread = join_to_mlb(
        mlb_games, spread_by_game, SPREAD_JOIN_COLUMNS, "close_home_cover_prob_novig"
    )
    total = join_to_mlb(mlb_games, total_by_game, TOTAL_JOIN_COLUMNS, "close_over_prob_novig")
    games = spread[list(mlb_games.columns)]
    return games.merge(_market_part(spread, "spread", SPREAD_JOIN_COLUMNS), on="gamePk").merge(
        _market_part(total, "total", TOTAL_JOIN_COLUMNS), on="gamePk"
    )


# ---------------------------------------------------------------------------
# Warehouse
# ---------------------------------------------------------------------------
ODDS_TABLE_BUILDS: Final[dict[str, TableBuild]] = {
    "book_lines": TableBuild(
        table="silver.odds_book_lines", layer="silver", sources=SOURCES, builder=BUILDER_COMMAND
    ),
    "by_game": TableBuild(
        table="gold.odds_by_game",
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.odds_book_lines",),
        builder=BUILDER_COMMAND,
    ),
    "spread_lines": TableBuild(
        table="silver.odds_spread_lines", layer="silver", sources=SOURCES, builder=BUILDER_COMMAND
    ),
    "spread_by_game": TableBuild(
        table="gold.odds_spread_by_game",
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.odds_spread_lines",),
        builder=BUILDER_COMMAND,
    ),
    "total_lines": TableBuild(
        table="silver.odds_total_lines", layer="silver", sources=SOURCES, builder=BUILDER_COMMAND
    ),
    "total_by_game": TableBuild(
        table="gold.odds_total_by_game",
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.odds_total_lines",),
        builder=BUILDER_COMMAND,
    ),
}
"""The six tables this module writes. The platinum odds tables are not among them: they belong
to ``src.odds_api_close``, so nothing here can overwrite the Odds API closing lines."""


def write_odds_tables(
    connection: duckdb.DuckDBPyConnection, frames: Mapping[str, pd.DataFrame]
) -> None:
    """Materialise each named odds frame as its table and record the build.

    ``frames`` is keyed by the names in :data:`ODDS_TABLE_BUILDS`.
    """
    for name, frame in frames.items():
        connection.register("_odds_frame", frame)
        try:
            materialize_table(connection, ODDS_TABLE_BUILDS[name], "SELECT * FROM _odds_frame")
        finally:
            connection.unregister("_odds_frame")


def build(feed_path: Path | None = None, market_feed_path: Path | None = None) -> OddsBuildSummary:
    """Flatten the feeds, join them to the MLB games and write the odds tables.

    The moneyline comes from ``feed_path`` and the run line and total from
    ``market_feed_path``; each defaults to its configured location.
    """
    paths = get_settings().paths
    moneyline_feed = load_feed(feed_path or paths.odds_feed_path)
    market_feed = load_feed(market_feed_path or paths.odds_market_feed_path)

    book_lines = flatten_book_lines(moneyline_feed)
    odds_by_game = consensus_by_game(book_lines.dropna(subset=["home_code", "away_code"]))
    spread_lines = flatten_spread_lines(market_feed)
    spread_by_game = line_consensus_by_game(
        spread_lines.dropna(subset=["home_code", "away_code"]),
        "home_spread",
        "home_cover_prob_novig",
        ("close_home_dec", "close_away_dec"),
    )
    total_lines = flatten_total_lines(market_feed)
    total_by_game = line_consensus_by_game(
        total_lines.dropna(subset=["home_code", "away_code"]),
        "total",
        "over_prob_novig",
        ("close_over_dec", "close_under_dec"),
    )

    with connect() as connection:
        mlb_games = load_mlb_games(connection)
        # joined for the match counts below only; the platinum tables are not written here
        game_odds = join_to_mlb(mlb_games, odds_by_game)
        spread_total = join_spread_and_total(mlb_games, spread_by_game, total_by_game)
        write_odds_tables(
            connection,
            {
                "book_lines": book_lines,
                "by_game": odds_by_game,
                "spread_lines": spread_lines,
                "spread_by_game": spread_by_game,
                "total_lines": total_lines,
                "total_by_game": total_by_game,
            },
        )
    confidence_counts = game_odds["odds_match_conf"].value_counts()
    summary = OddsBuildSummary(
        book_lines=len(book_lines),
        games_with_odds=len(odds_by_game),
        mlb_games=len(game_odds),
        matched_games=int((game_odds["odds_match_conf"] != MATCH_UNMATCHED).sum()),
        match_confidence={str(label): int(count) for label, count in confidence_counts.items()},
        spread_matched_games=int((spread_total["spread_match_conf"] != MATCH_UNMATCHED).sum()),
        total_matched_games=int((spread_total["total_match_conf"] != MATCH_UNMATCHED).sum()),
    )
    logger.info(
        "odds_book_lines=%d | odds_by_game=%d | game_odds=%d (matched %d/%d = %.1f%%)",
        summary.book_lines,
        summary.games_with_odds,
        summary.mlb_games,
        summary.matched_games,
        summary.mlb_games,
        summary.matched_pct,
    )
    logger.info("match confidence: %s", summary.match_confidence)
    logger.info(
        "run lines: %d book lines, %d games with a consensus, %d MLB games matched | "
        "totals: %d book lines, %d games with a consensus, %d MLB games matched",
        len(spread_lines),
        len(spread_by_game),
        summary.spread_matched_games,
        len(total_lines),
        len(total_by_game),
        summary.total_matched_games,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Join the SBR odds feeds to MLB games")
    parser.add_argument(
        "--feed", type=Path, default=None, help="moneyline feed JSON (default: configured path)"
    )
    parser.add_argument(
        "--market-feed",
        type=Path,
        default=None,
        help="run line and total feed JSON (default: configured path)",
    )
    arguments = parser.parse_args(argv)
    build(arguments.feed, arguments.market_feed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
