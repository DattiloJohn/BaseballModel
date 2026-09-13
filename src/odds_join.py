"""Flatten the SBR moneyline feed and join it to the MLB games.

The odds feed (``mlb-odds-scraper/my_data.json``) carries no game id, so games are
matched to ``game_pk`` the way the Retrosheet crosswalk matches: both sides are reduced
to franchise codes and the park-local date, joined on ``(local_date, home_code,
away_code)``, and doubleheaders are disambiguated by the final score the feed carries.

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
                "away_code": fullname_to_retro(view.away_team.full_name),
                "home_code": fullname_to_retro(view.home_team.full_name),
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


def flatten_book_lines(feed: OddsFeed) -> pd.DataFrame:
    """One tidy row per (game, sportsbook) with implied probabilities and decimal payouts."""
    book_lines = pd.DataFrame(_book_line_rows(feed))
    book_lines["game_date"] = pd.to_datetime(book_lines["game_date"])
    book_lines["start_utc"] = pd.to_datetime(book_lines["start_utc"], utc=True)
    book_lines["season"] = book_lines["game_date"].dt.year
    for column in ["open_home_odds", "open_away_odds", "close_home_odds", "close_away_odds"]:
        book_lines[column] = pd.to_numeric(book_lines[column], errors="coerce")
    book_lines["open_home_prob"] = book_lines["open_home_odds"].map(american_to_probability)
    book_lines["close_home_prob"] = book_lines["close_home_odds"].map(american_to_probability)
    close_home = book_lines["close_home_odds"].map(american_to_probability)
    close_away = book_lines["close_away_odds"].map(american_to_probability)
    # the two implied probabilities sum to more than 1 by the book's margin
    book_lines["close_home_prob_novig"] = close_home / (close_home + close_away)
    # what a book actually pays, needed for backtests
    book_lines["close_home_dec"] = book_lines["close_home_odds"].map(american_to_decimal)
    book_lines["close_away_dec"] = book_lines["close_away_odds"].map(american_to_decimal)
    return book_lines


def consensus_by_game(book_lines: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-book rows to one median-consensus row per game."""
    game_keys = [
        "game_date", "start_utc", "away_code", "home_code", "away_team",
        "home_team", "home_score", "away_score", "game_type", "season",
    ]  # fmt: skip
    by_game = book_lines.groupby(game_keys, as_index=False, dropna=False).agg(
        n_books=("sportsbook", "nunique"),
        open_home_prob=("open_home_prob", "median"),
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


def join_to_mlb(mlb_games: pd.DataFrame, odds_by_game: pd.DataFrame) -> pd.DataFrame:
    """Left-join odds onto every MLB game, preferring the candidate whose score agrees."""
    odds_columns = [
        "local_date", "home_code", "away_code", "start_utc", "game_type",
        "n_books", "open_home_prob", "close_home_prob", "close_home_prob_novig",
        "close_home_dec", "close_away_dec", "home_score", "away_score",
    ]  # fmt: skip
    candidates = mlb_games.merge(
        odds_by_game[odds_columns],
        on=["local_date", "home_code", "away_code"],
        how="left",
        suffixes=("", "_odds"),
    )
    candidates["score_eq"] = (candidates["home_score"] == candidates["home_score_odds"]) & (
        candidates["away_score"] == candidates["away_score_odds"]
    )
    candidates["has_odds"] = candidates["close_home_prob_novig"].notna()
    # best candidate per game: score agreement first, then any odds present
    candidates = candidates.sort_values(
        ["gamePk", "score_eq", "has_odds"], ascending=[True, False, False]
    )
    joined = candidates.drop_duplicates("gamePk", keep="first").copy()
    joined["odds_match_conf"] = np.where(
        ~joined["has_odds"],
        MATCH_UNMATCHED,
        np.where(joined["score_eq"], MATCH_HIGH, MATCH_DATE_TEAMS),
    )
    return joined.drop(
        columns=["home_score_odds", "away_score_odds", "score_eq", "has_odds"], errors="ignore"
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
