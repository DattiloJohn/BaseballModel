"""Flatten the SBR moneyline JSON and join it to the MLB game table.

The odds feed (``mlb-odds-scraper/my_data.json``) has no game id, so games are
matched to MLB ``gamePk`` the same way the Retrosheet pipeline matches: reduce
both sides to a franchise code + park-local date and join on
``(local_date, home_code, away_code)``, using the final scores the feed carries
to disambiguate doubleheaders.

Writes three parquet deliverables under ``data/processed/odds/`` (the source of
truth the DuckDB warehouse loads from):

    odds_long.parquet      one row per (game, sportsbook) moneyline record
    odds_by_game.parquet   one row per game, consensus (median) across books
    mlb_with_odds.parquet  every MLB gamePk + attached market features

    python -m src.odds_join
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .retrosheet.config import fullname_to_retro, get_logger

logger = get_logger("odds_join")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ODDS_JSON = PROJECT_ROOT / "mlb-odds-scraper" / "my_data.json"
MLB_CSV = PROJECT_ROOT / "data" / "MLB2021_2024New.csv"
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "odds"

# Confidence labels for the odds↔gamePk match.
CONF_HIGH = "high"              # date + teams + exact score agree
CONF_DATE_TEAMS = "date_teams_only"  # date + teams agree, scores differ
CONF_UNMATCHED = "unmatched"   # no odds attached


def american_to_prob(odds: float | None) -> float | None:
    """American moneyline price → implied win probability (vig included)."""
    if odds is None or pd.isna(odds):
        return None
    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)


def american_to_decimal(odds: float | None) -> float | None:
    """American moneyline price → decimal odds (total return per 1 unit staked)."""
    if odds is None or pd.isna(odds):
        return None
    return 1 + odds / 100 if odds > 0 else 1 + 100 / -odds


def _load_raw(path: Path = ODDS_JSON) -> dict:
    with path.open() as f:
        return json.load(f)


def flatten_long(raw: dict) -> pd.DataFrame:
    """One tidy row per (game, sportsbook) moneyline record."""
    rows = []
    for game_date, games in raw.items():
        for g in games:
            gv = g.get("gameView", {})
            away, home = gv.get("awayTeam", {}), gv.get("homeTeam", {})
            base = {
                "game_date": game_date,
                "start_utc": gv.get("startDate"),
                "game_type": gv.get("gameType"),
                "status": gv.get("gameStatusText"),
                "away_team": away.get("fullName"),
                "home_team": home.get("fullName"),
                "away_code": fullname_to_retro(away.get("fullName")),
                "home_code": fullname_to_retro(home.get("fullName")),
                "away_score": gv.get("awayTeamScore"),
                "home_score": gv.get("homeTeamScore"),
            }
            for ml in g.get("odds", {}).get("moneyline", []):
                opening = ml.get("openingLine") or {}
                closing = ml.get("currentLine") or {}
                rows.append({
                    **base,
                    "sportsbook": ml.get("sportsbook"),
                    "open_home_odds": opening.get("homeOdds"),
                    "open_away_odds": opening.get("awayOdds"),
                    "close_home_odds": closing.get("homeOdds"),
                    "close_away_odds": closing.get("awayOdds"),
                })
    df = pd.DataFrame(rows)
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["start_utc"] = pd.to_datetime(df["start_utc"], utc=True)
    df["season"] = df["game_date"].dt.year
    for col in ["open_home_odds", "open_away_odds", "close_home_odds", "close_away_odds"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["open_home_prob"] = df["open_home_odds"].map(american_to_prob)
    df["close_home_prob"] = df["close_home_odds"].map(american_to_prob)
    ch = df["close_home_odds"].map(american_to_prob)
    ca = df["close_away_odds"].map(american_to_prob)
    df["close_home_prob_novig"] = ch / (ch + ca)
    # Decimal payouts (with vig) — what a book actually pays, needed for backtests.
    df["close_home_dec"] = df["close_home_odds"].map(american_to_decimal)
    df["close_away_dec"] = df["close_away_odds"].map(american_to_decimal)
    return df


def consensus_by_game(long_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-book table to one median-consensus row per game."""
    keys = ["game_date", "start_utc", "away_code", "home_code", "away_team",
            "home_team", "home_score", "away_score", "game_type", "season"]
    g = (long_df.groupby(keys, as_index=False, dropna=False)
         .agg(n_books=("sportsbook", "nunique"),
              open_home_prob=("open_home_prob", "median"),
              close_home_prob=("close_home_prob", "median"),
              close_home_prob_novig=("close_home_prob_novig", "median"),
              close_home_dec=("close_home_dec", "median"),
              close_away_dec=("close_away_dec", "median")))
    g["local_date"] = g["start_utc"].dt.tz_convert("America/New_York").dt.date
    return g


def load_mlb(path: Path = MLB_CSV) -> pd.DataFrame:
    """MLB games reduced to matchable keys (franchise code + park-local date)."""
    mlb = pd.read_csv(path, low_memory=False,
                      usecols=["gamePk", "game_date", "home_name", "away_name",
                               "home_score", "away_score"]).drop_duplicates("gamePk")
    ts = pd.to_datetime(mlb["game_date"], utc=True, errors="coerce")
    # All MLB parks are behind UTC, so the US-Eastern date reproduces the local date.
    mlb["local_date"] = ts.dt.tz_convert("America/New_York").dt.date
    mlb["home_code"] = mlb["home_name"].map(fullname_to_retro)
    mlb["away_code"] = mlb["away_name"].map(fullname_to_retro)
    unmapped = int(mlb["home_code"].isna().sum() + mlb["away_code"].isna().sum())
    if unmapped:
        logger.warning("%d MLB rows have unmapped team names", unmapped)
    return mlb


def join_to_mlb(mlb: pd.DataFrame, odds_game: pd.DataFrame) -> pd.DataFrame:
    """Left-join odds onto every MLB gamePk; disambiguate doubleheaders by score."""
    odds_cols = ["local_date", "home_code", "away_code", "start_utc", "game_type",
                 "n_books", "open_home_prob", "close_home_prob", "close_home_prob_novig",
                 "close_home_dec", "close_away_dec", "home_score", "away_score"]
    cand = mlb.merge(odds_game[odds_cols], on=["local_date", "home_code", "away_code"],
                     how="left", suffixes=("", "_odds"))
    cand["score_eq"] = ((cand["home_score"] == cand["home_score_odds"]) &
                        (cand["away_score"] == cand["away_score_odds"]))
    cand["has_odds"] = cand["close_home_prob_novig"].notna()
    # Best candidate per gamePk: score agreement first, then any odds present.
    cand = cand.sort_values(["gamePk", "score_eq", "has_odds"],
                            ascending=[True, False, False])
    joined = cand.drop_duplicates("gamePk", keep="first").copy()
    joined["odds_match_conf"] = np.where(
        ~joined["has_odds"], CONF_UNMATCHED,
        np.where(joined["score_eq"], CONF_HIGH, CONF_DATE_TEAMS))
    return joined.drop(columns=["home_score_odds", "away_score_odds",
                                "score_eq", "has_odds"], errors="ignore")


def build() -> dict:
    """Run the full flatten + join and write the three parquet deliverables."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = _load_raw()
    long_df = flatten_long(raw)
    by_game = consensus_by_game(long_df.dropna(subset=["home_code", "away_code"]))
    mlb = load_mlb()
    joined = join_to_mlb(mlb, by_game)

    long_df.to_parquet(OUT_DIR / "odds_long.parquet", index=False)
    by_game.to_parquet(OUT_DIR / "odds_by_game.parquet", index=False)
    joined.to_parquet(OUT_DIR / "mlb_with_odds.parquet", index=False)

    conf = joined["odds_match_conf"].value_counts().to_dict()
    matched = int((joined["odds_match_conf"] != CONF_UNMATCHED).sum())
    logger.info("odds_long=%d rows | by_game=%d | mlb_with_odds=%d (matched %d/%d = %.1f%%)",
                len(long_df), len(by_game), len(joined), matched, len(joined),
                100 * matched / len(joined))
    logger.info("match confidence: %s", conf)
    logger.info("wrote parquet -> %s", OUT_DIR)
    return {"long": len(long_df), "by_game": len(by_game), "joined": len(joined),
            "matched": matched, "confidence": conf}


def main() -> int:
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
