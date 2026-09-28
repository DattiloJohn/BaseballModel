"""Flatten the SBR moneyline feed and join it to the MLB games.

The odds feed (``mlb-odds-scraper/my_data.json``) carries no game id, so games are
matched to ``game_pk`` the way the Retrosheet crosswalk matches: both sides are reduced
to franchise codes and the park-local date, joined on ``(local_date, home_code,
away_code)``, and a doubleheader's two games are told apart by start time (then score).

A book's "closing" line is its latest price when the scraper ran, which for some games
was after first pitch. Lines that moved further from the book's own opening price than
any pre-game move does are flagged ``close_in_game`` and left out of the consensus.
Price pairs that are not a real two-sided price (placeholders such as -10000/-10000, a
side recorded as 0, implied probabilities summing outside 1.00-1.10) are flagged
``open_invalid`` / ``close_invalid``; a book whose open or close is invalid stays out of
the closing consensus, and so out of the backtest.

Writes three warehouse tables:

    silver.odds_book_lines  one row per (game, sportsbook) moneyline record
    gold.odds_by_game       one row per game, median consensus across books
    platinum.game_odds      every MLB game with its attached market features

    python -m src.odds_join [--feed PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Final, Literal, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from pydantic.alias_generators import to_camel

from src.config import get_logger, get_settings
from src.functions import american_to_decimal, american_to_probability
from src.teams import fullname_to_retro
from src.warehouse import connect
from src.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__, timestamped=True)

SOURCES: Final[tuple[str, ...]] = ("src/odds_join.py", "src/functions.py", "src/teams.py")
BUILDER_COMMAND: Final[str] = "python -m src.odds_join"

MatchConfidence: TypeAlias = Literal["high", "date_teams_only", "unmatched"]
MATCH_HIGH: Final[MatchConfidence] = "high"
"""Date, teams and the exact final score agree."""
MATCH_DATE_TEAMS: Final[MatchConfidence] = "date_teams_only"
"""Date and teams agree but the scores differ."""
MATCH_UNMATCHED: Final[MatchConfidence] = "unmatched"
"""No odds attached."""

MAX_PREGAME_LINE_MOVE: Final[float] = 0.15
"""Largest open-to-close move in a book's no-vig home probability accepted as pre-game.

Measured on the 2021-2024 feed: the direction of moves up to 0.15 matches the winner about
half the time, as a pre-game move should; moves beyond 0.20 match it 79-91% of the time
(prices like -5500/+1700), because the game was already under way.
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

SBR_TEAM_NAME_ALIASES: Final[dict[str, str]] = {"Athletics Athletics": "Athletics"}
"""SBR spellings that differ from MLB's (the 2025 Athletics), mapped before code lookup."""

PARK_TIME_ZONE: Final[str] = "America/New_York"
"""Zone used to turn the feed's UTC start time into the matching date."""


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


class SportsbookMoneyline(FeedModel):
    """One sportsbook's opening and latest (closing) moneyline for a game."""

    sportsbook: str | None = None
    opening_line: MoneylinePrices | None = None
    current_line: MoneylinePrices | None = None


class GameOdds(FeedModel):
    """All markets for a game; only the moneyline is used."""

    moneyline: list[SportsbookMoneyline] = Field(default_factory=list)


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

NO_PRICES: Final[MoneylinePrices] = MoneylinePrices()


class OddsBuildSummary(BaseModel):
    """Row counts and match quality of an odds build."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    book_lines: int
    games_with_odds: int
    mlb_games: int
    matched_games: int
    match_confidence: dict[str, int]

    @property
    def matched_pct(self) -> float:
        """Share of MLB games with attached odds, in percent."""
        return 100 * self.matched_games / self.mlb_games if self.mlb_games else 0.0


# ---------------------------------------------------------------------------
# Flatten and consensus
# ---------------------------------------------------------------------------
def load_feed(path: Path | None = None) -> OddsFeed:
    """Read and validate the odds feed.

    Raises:
        FileNotFoundError: If the feed file does not exist.
        pydantic.ValidationError: If the feed has an unexpected shape.
    """
    feed_path = path or get_settings().paths.odds_feed_path
    return ODDS_FEED_ADAPTER.validate_json(feed_path.read_bytes())


def sbr_team_code(name: str | None) -> str | None:
    """Retrosheet franchise code for an SBR team name."""
    return fullname_to_retro(SBR_TEAM_NAME_ALIASES.get(name, name) if name else name)


def _book_line_rows(feed: OddsFeed) -> list[dict[str, object]]:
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
            for moneyline in game.odds.moneyline:
                opening = moneyline.opening_line or NO_PRICES
                closing = moneyline.current_line or NO_PRICES
                rows.append(
                    {
                        **game_columns,
                        "sportsbook": moneyline.sportsbook,
                        "open_home_odds": opening.home_odds,
                        "open_away_odds": opening.away_odds,
                        "close_home_odds": closing.home_odds,
                        "close_away_odds": closing.away_odds,
                    }
                )
    return rows


def _no_vig_home_probability(
    home_odds: pd.Series[float], away_odds: pd.Series[float]
) -> pd.Series[float]:
    home = home_odds.map(american_to_probability)
    away = away_odds.map(american_to_probability)
    no_vig: pd.Series[float] = home / (home + away)
    return no_vig


def _invalid_price_pair(
    home_odds: pd.Series[float], away_odds: pd.Series[float]
) -> pd.Series[bool]:
    """Pairs that are present but not a real two-sided price (a missing pair is not flagged)."""
    present = home_odds.notna() & away_odds.notna()
    real_odds = (home_odds.abs() >= MIN_AMERICAN_ODDS) & (away_odds.abs() >= MIN_AMERICAN_ODDS)
    overround = home_odds.map(american_to_probability) + away_odds.map(american_to_probability)
    low, high = VALID_OVERROUND
    invalid: pd.Series[bool] = present & ~(real_odds & overround.between(low, high))
    return invalid


def flatten_book_lines(feed: OddsFeed) -> pd.DataFrame:
    """One tidy row per (game, sportsbook) with implied probabilities and decimal payouts.

    An invalid price pair (see :data:`VALID_OVERROUND`) is flagged ``open_invalid`` /
    ``close_invalid`` and gets no derived values; ``close_usable`` marks the closes the
    consensus (and so the backtest) may use: a valid close, a valid open to check it
    against, and no in-game move.
    """
    book_lines = pd.DataFrame(_book_line_rows(feed))
    book_lines["game_date"] = pd.to_datetime(book_lines["game_date"])
    book_lines["start_utc"] = pd.to_datetime(book_lines["start_utc"], utc=True)
    book_lines["season"] = book_lines["game_date"].dt.year
    for column in ["open_home_odds", "open_away_odds", "close_home_odds", "close_away_odds"]:
        book_lines[column] = pd.to_numeric(book_lines[column], errors="coerce")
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
    book_lines["open_home_prob_novig"] = _no_vig_home_probability(open_home, open_away)
    book_lines["close_home_prob_novig"] = _no_vig_home_probability(close_home, close_away)
    line_move = (book_lines["close_home_prob_novig"] - book_lines["open_home_prob_novig"]).abs()
    book_lines["close_in_game"] = line_move > MAX_PREGAME_LINE_MOVE
    book_lines["close_usable"] = (
        book_lines["close_home_prob_novig"].notna()
        & book_lines["open_home_prob_novig"].notna()
        & ~book_lines["close_in_game"]
    )
    # what a book actually pays, needed for backtests
    book_lines["close_home_dec"] = close_home.map(american_to_decimal)
    book_lines["close_away_dec"] = close_away.map(american_to_decimal)
    return book_lines


def consensus_by_game(book_lines: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-book rows to one median-consensus row per game.

    The closing columns use only the books whose close is ``close_usable``; ``n_books``
    counts those books. A game without one keeps its opening consensus and has no
    closing line, so the backtest skips it. ``open_home_prob_novig`` is the median of
    every valid opening price with the margin removed — posted before the game, so it can
    serve as a pre-game input (unlike any closing column).
    """
    game_keys = [
        "game_date", "start_utc", "away_code", "home_code", "away_team",
        "home_team", "home_score", "away_score", "game_type", "season",
    ]  # fmt: skip
    close_columns = ["close_home_prob", "close_home_prob_novig", "close_home_dec", "close_away_dec"]
    book_lines = book_lines.copy()
    book_lines.loc[~book_lines["close_usable"], close_columns] = np.nan
    book_lines["pregame_close_book"] = book_lines["sportsbook"].where(
        book_lines["close_home_prob_novig"].notna()
    )
    by_game = book_lines.groupby(game_keys, as_index=False, dropna=False).agg(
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


def _one_feed_game_per_mlb_game(ranked: pd.DataFrame) -> pd.DataFrame:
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
    feed_columns = [
        "home_score_odds", "away_score_odds", "start_utc", "game_type", "n_books",
        "open_home_prob", "open_home_prob_novig", "close_home_prob", "close_home_prob_novig",
        "close_home_dec", "close_away_dec",
    ]  # fmt: skip
    emptied = joined["gamePk"].isin(left_without)
    joined.loc[emptied, feed_columns] = np.nan
    joined.loc[emptied, ["score_eq", "has_odds"]] = False
    return joined.sort_values("gamePk")


def join_to_mlb(mlb_games: pd.DataFrame, odds_by_game: pd.DataFrame) -> pd.DataFrame:
    """Left-join odds onto every MLB game, one feed game per MLB game.

    Candidates share the park-local date and both franchise codes. The nearest start
    time wins, then an agreeing final score: the feed's scores are sometimes a run off,
    while its start times separate a doubleheader's two games reliably.
    """
    odds_columns = [
        "local_date", "home_code", "away_code", "start_utc", "game_type",
        "n_books", "open_home_prob", "open_home_prob_novig", "close_home_prob",
        "close_home_prob_novig", "close_home_dec", "close_away_dec", "home_score", "away_score",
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
    candidates["has_odds"] = candidates["close_home_prob_novig"].notna()
    # silver.games.game_date is the scheduled first pitch in park-agnostic Eastern time
    feed_start = candidates["start_utc"].dt.tz_convert(PARK_TIME_ZONE).dt.tz_localize(None)
    candidates["start_gap"] = (feed_start - pd.to_datetime(candidates["game_date"])).abs()
    ranked = candidates.sort_values(
        ["start_gap", "score_eq", "has_odds"], ascending=[True, False, False], na_position="last"
    )
    joined = _one_feed_game_per_mlb_game(ranked)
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
    "joined": TableBuild(
        table="platinum.game_odds",
        layer="platinum",
        sources=SOURCES,
        depends_on=("gold.odds_by_game", "silver.games"),
        builder=BUILDER_COMMAND,
    ),
}


def write_odds_tables(
    connection: duckdb.DuckDBPyConnection,
    book_lines: pd.DataFrame,
    odds_by_game: pd.DataFrame,
    game_odds: pd.DataFrame,
) -> None:
    """Materialise the three odds tables and record their builds."""
    frames = {"book_lines": book_lines, "by_game": odds_by_game, "joined": game_odds}
    for name, frame in frames.items():
        connection.register("_odds_frame", frame)
        try:
            materialize_table(connection, ODDS_TABLE_BUILDS[name], "SELECT * FROM _odds_frame")
        finally:
            connection.unregister("_odds_frame")


def build(feed_path: Path | None = None) -> OddsBuildSummary:
    """Flatten the feed, join it to the MLB games and write the odds tables."""
    book_lines = flatten_book_lines(load_feed(feed_path))
    odds_by_game = consensus_by_game(book_lines.dropna(subset=["home_code", "away_code"]))
    with connect() as connection:
        game_odds = join_to_mlb(load_mlb_games(connection), odds_by_game)
        write_odds_tables(connection, book_lines, odds_by_game, game_odds)
    confidence_counts = game_odds["odds_match_conf"].value_counts()
    summary = OddsBuildSummary(
        book_lines=len(book_lines),
        games_with_odds=len(odds_by_game),
        mlb_games=len(game_odds),
        matched_games=int((game_odds["odds_match_conf"] != MATCH_UNMATCHED).sum()),
        match_confidence={str(label): int(count) for label, count in confidence_counts.items()},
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
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Join the SBR moneyline feed to MLB games")
    parser.add_argument(
        "--feed", type=Path, default=None, help="odds feed JSON (default: configured path)"
    )
    arguments = parser.parse_args(argv)
    build(arguments.feed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
