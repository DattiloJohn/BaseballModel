"""Phase 4/5 — deterministically match Retrosheet games to MLB ``game_pk``.

Both sides are reduced to Retrosheet team codes and the park-local date, then matched
on a tiered key. The MLB side is ``silver.games``; no API calls are made.

Confidence tiers
----------------
100  exact     date + home + away + doubleheader + both scores agree
 95  very high date + home + away + both scores agree, doubleheader differs
 90  high      date + home + away + doubleheader agree, scores differ (or ±N days, scores agree)
 80  possible  date + home + away agree only
 70  review    anything weaker

A game listed with home and away exchanged, scores agreeing, is 90 (``sides_swapped``).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Final, Literal, NamedTuple

import duckdb
import numpy as np
import pandas as pd

from src.core.config import get_logger
from src.core.teams import fullname_to_retro, retro_franchise_code
from src.retrosheet.config import SIDES_SWAPPED_METHOD
from src.warehouse.warehouse import connect

logger = get_logger("retrosheet.match", timestamped=True)

CONFIDENCE_EXACT: Final[int] = 100
CONFIDENCE_VERY_HIGH: Final[int] = 95
CONFIDENCE_HIGH: Final[int] = 90
CONFIDENCE_POSSIBLE: Final[int] = 80
CONFIDENCE_REVIEW: Final[int] = 70
MATCH_THRESHOLD: Final[int] = 90
"""Confidence at or above which a match is accepted automatically."""
REVIEW_THRESHOLD: Final[int] = 70
"""Confidence in [REVIEW_THRESHOLD, MATCH_THRESHOLD) goes to manual review."""
SUSPENDED_GAME_MAX_GAP_DAYS: Final[int] = 3

MatchStatus = Literal["matched", "manual_review", "rejected", "unmatched", "no_mlb_data"]

CROSSWALK_COLUMNS: Final[list[str]] = [
    "retrosheet_game_id", "mlb_gamepk", "confidence_score", "matched_fields",
    "matching_method", "validation_status", "matching_timestamp",
    "season", "game_date", "home_team", "away_team",
]  # fmt: skip


class CandidateClassification(NamedTuple):
    """Confidence, agreeing fields and method for one Retrosheet/MLB candidate pair."""

    confidence: int
    matched_fields: list[str]
    method: str


# ---------------------------------------------------------------------------
# MLB side
# ---------------------------------------------------------------------------
def _read_silver_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return connection.execute("""
        SELECT game_pk AS gamePk, game_date, local_date,
               home_team AS home_name, away_team AS away_name,
               home_score, away_score, season AS season_x
        FROM silver.games
    """).df()


def load_mlb_games(connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """MLB games from ``silver.games`` with Retrosheet-style matching keys.

    The crosswalk and the odds join share this one spine and one park-local date.
    Opens a read-only warehouse connection when none is given.
    """
    if connection is None:
        with connect(read_only=True) as read_only_connection:
            games = _read_silver_games(read_only_connection)
    else:
        games = _read_silver_games(connection)
    games["local_date"] = pd.to_datetime(games["local_date"]).dt.date
    games["utc_start"] = pd.to_datetime(games["game_date"], utc=True, errors="coerce")
    games["home_code"] = games["home_name"].map(fullname_to_retro)
    games["away_code"] = games["away_name"].map(fullname_to_retro)
    games["home_score"] = pd.to_numeric(games["home_score"], errors="coerce").astype("Int64")
    games["away_score"] = pd.to_numeric(games["away_score"], errors="coerce").astype("Int64")
    games["season"] = games["season_x"].astype("Int64")
    no_winner = np.array(None, dtype=object)
    games["winning_code"] = np.where(
        (games["home_score"] > games["away_score"]).to_numpy(),
        games["home_code"].to_numpy(),
        np.where(
            (games["away_score"] > games["home_score"]).to_numpy(),
            games["away_code"].to_numpy(),
            no_winner,
        ),
    )
    games = derive_doubleheader(games)
    unmapped = games[games["home_code"].isna() | games["away_code"].isna()]
    if len(unmapped):
        logger.warning("%d MLB games have unmapped team names", len(unmapped))
    logger.info(
        "loaded %d MLB games (seasons %s)",
        len(games),
        sorted(games["season"].dropna().unique().tolist()),
    )
    return games


def derive_doubleheader(games: pd.DataFrame) -> pd.DataFrame:
    """Assign a Retrosheet-style doubleheader number to each MLB game.

    0 = single game; within a (date, home, away) pair with two games the one that started
    first becomes 1 and the other 2 (``gamePk`` breaks a tie). Not ``gamePk`` order: the
    second game of a doubleheader has the smaller id in about half of 2016-2025's 328
    doubleheaders, while start time matched Retrosheet's numbering in all of them.
    """
    games = games.assign(_start=pd.to_datetime(games["game_date"], utc=True, errors="coerce"))
    games = games.sort_values(["local_date", "home_code", "away_code", "_start", "gamePk"])
    pairing = games.groupby(["local_date", "home_code", "away_code"], dropna=False)
    games_in_pairing = pairing["gamePk"].transform("size")
    order_in_pairing = pairing["gamePk"].cumcount() + 1
    games["doubleheader"] = pd.Series(
        np.where(games_in_pairing == 1, 0, order_in_pairing), index=games.index
    ).astype("Int64")
    return games.drop(columns="_start")


# ---------------------------------------------------------------------------
# Candidate generation and scoring
# ---------------------------------------------------------------------------
def classify_candidate(
    doubleheader_agrees: bool, scores_agree: bool, winner_agrees: bool, same_date: bool
) -> CandidateClassification:
    """Score one candidate pair; date, home and away agree by construction of the join."""
    matched_fields = ["date", "home_team", "away_team"]
    if doubleheader_agrees:
        matched_fields.append("doubleheader")
    if scores_agree:
        matched_fields += ["home_score", "away_score"]
    if winner_agrees:
        matched_fields.append("winning_team")

    if same_date and doubleheader_agrees and scores_agree:
        return CandidateClassification(CONFIDENCE_EXACT, matched_fields, "exact_key")
    if same_date and scores_agree and not doubleheader_agrees:
        return CandidateClassification(CONFIDENCE_VERY_HIGH, matched_fields, "key_scores_dh_diff")
    if doubleheader_agrees and not scores_agree:
        return CandidateClassification(CONFIDENCE_HIGH, matched_fields, "key_score_mismatch")
    if not same_date and scores_agree:
        return CandidateClassification(CONFIDENCE_HIGH, matched_fields, "date_window_scores")
    if same_date and not doubleheader_agrees and not scores_agree:
        return CandidateClassification(CONFIDENCE_POSSIBLE, matched_fields, "teams_date_only")
    return CandidateClassification(CONFIDENCE_REVIEW, matched_fields, "weak")


def _scores_agree(candidates: pd.DataFrame) -> pd.Series[bool]:
    return (candidates["home_score_r"] == candidates["home_score_m"]) & (
        candidates["away_score_r"] == candidates["away_score_m"]
    )


def _winners_agree(candidates: pd.DataFrame) -> pd.Series[bool]:
    # winning_code is never a join key, so it is always suffixed
    return candidates["winning_code_r"].astype(str) == candidates["winning_code_m"].astype(str)


def keyed_candidates(
    retro: pd.DataFrame, mlb: pd.DataFrame, join_keys: list[str], same_date: bool
) -> pd.DataFrame:
    """Inner-join Retrosheet to MLB games on ``join_keys`` and score every candidate pair.

    Overlapping non-key columns carry ``_r``/``_m`` suffixes.
    """
    candidates = retro.merge(mlb, on=join_keys, how="inner", suffixes=("_r", "_m"))
    if candidates.empty:
        return candidates
    if "doubleheader" in candidates.columns:  # doubleheader was a join key
        doubleheader_agrees = pd.Series(True, index=candidates.index)
    else:
        doubleheader_agrees = candidates["doubleheader_r"] == candidates["doubleheader_m"]
    classifications = [
        classify_candidate(bool(doubleheader), bool(scores), bool(winner), same_date)
        for doubleheader, scores, winner in zip(
            doubleheader_agrees, _scores_agree(candidates), _winners_agree(candidates), strict=True
        )
    ]
    candidates["confidence"] = [classification.confidence for classification in classifications]
    candidates["matched_fields"] = ["|".join(item.matched_fields) for item in classifications]
    candidates["matching_method"] = [classification.method for classification in classifications]
    candidates["date_gap"] = 0
    return candidates


def date_window_candidates(
    retro: pd.DataFrame, mlb: pd.DataFrame, max_gap_days: int = SUSPENDED_GAME_MAX_GAP_DAYS
) -> pd.DataFrame:
    """Candidates for suspended games: same teams and exact score, dates a few days apart.

    Retrosheet dates a suspended game by its original date while MLB uses the completion
    date, so the dates differ but the final score is identical and disambiguates.
    """
    candidates = retro.merge(mlb, on=["home_code", "away_code"], how="inner", suffixes=("_r", "_m"))
    if candidates.empty:
        return candidates
    gap = (
        pd.to_datetime(candidates["local_date_m"]) - pd.to_datetime(candidates["local_date_r"])
    ).dt.days.abs()
    keep = _scores_agree(candidates) & (gap > 0) & (gap <= max_gap_days)
    candidates = candidates[keep].copy()
    if candidates.empty:
        return candidates
    candidates["date_gap"] = gap[keep].to_numpy()
    candidates["confidence"] = CONFIDENCE_HIGH
    candidates["matching_method"] = "date_window_scores"
    base_fields = ["home_team", "away_team", "home_score", "away_score"]
    candidates["matched_fields"] = "|".join(base_fields)
    candidates.loc[_winners_agree(candidates), "matched_fields"] = "|".join(
        [*base_fields, "winning_team"]
    )
    return candidates


def swapped_side_candidates(retro: pd.DataFrame, mlb: pd.DataFrame) -> pd.DataFrame:
    """Candidates whose home and away are exchanged between the sources (same date and scores)."""
    exchanged = mlb.rename(
        columns={
            "home_code": "away_code",
            "away_code": "home_code",
            "home_score": "away_score",
            "away_score": "home_score",
        }
    )
    keys = ["local_date", "home_code", "away_code", "home_score", "away_score"]
    candidates = retro.merge(exchanged, on=keys, how="inner", suffixes=("_r", "_m"))
    if candidates.empty:
        return candidates
    candidates["confidence"] = CONFIDENCE_HIGH
    candidates["matching_method"] = SIDES_SWAPPED_METHOD
    candidates["matched_fields"] = "date|home_score|away_score"
    candidates["date_gap"] = 0
    return candidates


def greedy_assign(candidates: pd.DataFrame) -> pd.DataFrame:
    """One-to-one assignment: no Retrosheet game or ``gamePk`` is used twice.

    Candidates are taken best-first (highest confidence, then smallest date gap), so each
    ``gamePk`` goes to its strongest claimant.
    """
    if candidates.empty:
        return candidates
    ordered = candidates.sort_values(
        ["confidence", "date_gap"], ascending=[False, True]
    ).reset_index(drop=True)
    used_retro_ids: set[str] = set()
    used_game_pks: set[int] = set()
    kept_rows: list[int] = []
    for row, retro_id, game_pk in zip(
        ordered.index, ordered["retrosheet_game_id"], ordered["gamePk"], strict=True
    ):
        if retro_id in used_retro_ids or game_pk in used_game_pks:
            continue
        used_retro_ids.add(retro_id)
        used_game_pks.add(int(game_pk))
        kept_rows.append(row)
    return ordered.loc[kept_rows].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Crosswalk
# ---------------------------------------------------------------------------
def _validation_status(confidence: float, season: int, mlb_seasons: set[int]) -> MatchStatus:
    if pd.isna(confidence):
        return "unmatched" if season in mlb_seasons else "no_mlb_data"
    if confidence >= MATCH_THRESHOLD:
        return "matched"
    if confidence >= REVIEW_THRESHOLD:
        return "manual_review"
    return "rejected"


def finalize_crosswalk(
    retro: pd.DataFrame, matched: pd.DataFrame, mlb_seasons: set[int], timestamp: str
) -> pd.DataFrame:
    """One crosswalk row per Retrosheet game with its match and status label."""
    match_columns = [
        "retrosheet_game_id",
        "gamePk",
        "confidence",
        "matched_fields",
        "matching_method",
    ]
    if len(matched):
        matches = matched[match_columns].rename(
            columns={"gamePk": "mlb_gamepk", "confidence": "confidence_score"}
        )
    else:
        matches = pd.DataFrame(
            columns=[
                "retrosheet_game_id",
                "mlb_gamepk",
                "confidence_score",
                "matched_fields",
                "matching_method",
            ]
        )
    crosswalk = (
        retro[["retrosheet_game_id", "season", "game_date", "home_code", "away_code"]]
        .rename(columns={"home_code": "home_team", "away_code": "away_team"})
        .merge(matches, on="retrosheet_game_id", how="left")
    )
    crosswalk["matching_timestamp"] = timestamp
    in_mlb_era = crosswalk["season"].isin(mlb_seasons)
    crosswalk["validation_status"] = [
        _validation_status(confidence, season, mlb_seasons)
        for confidence, season in zip(
            crosswalk["confidence_score"], crosswalk["season"], strict=True
        )
    ]
    crosswalk.loc[~in_mlb_era & crosswalk["mlb_gamepk"].isna(), "matching_method"] = "no_mlb_season"
    crosswalk["confidence_score"] = crosswalk["confidence_score"].astype("Int64")
    crosswalk["mlb_gamepk"] = crosswalk["mlb_gamepk"].astype("Int64")
    return crosswalk[CROSSWALK_COLUMNS]


def build_crosswalk(
    retro_games: pd.DataFrame, mlb_games: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Build the Retrosheet → MLB crosswalk for every Retrosheet game.

    Candidates come from four passes — the exact key, the same date ignoring the
    doubleheader number, a date window with an exact score for suspended games, and home and
    away exchanged — and
    are resolved by :func:`greedy_assign` so each ``gamePk`` maps to at most one game.
    """
    mlb = load_mlb_games() if mlb_games is None else mlb_games
    mlb_seasons = {int(season) for season in mlb["season"].dropna().unique()}

    retro = retro_games.copy()
    retro["local_date"] = retro["game_date"]
    retro = retro.rename(
        columns={"home_team": "home_code", "away_team": "away_code", "winning_team": "winning_code"}
    )
    # MLB names collapse to franchise keys (both Athletics spellings are OAK); so must ATH
    for column in ("home_code", "away_code", "winning_code"):
        retro[column] = retro[column].map(retro_franchise_code)
    retro_keyed = retro[
        [
            "retrosheet_game_id", "season", "game_date", "local_date",
            "home_code", "away_code", "doubleheader",
            "home_score", "away_score", "winning_code",
        ]
    ]  # fmt: skip
    mlb_keyed = mlb[
        [
            "gamePk", "local_date", "home_code", "away_code", "doubleheader",
            "home_score", "away_score", "winning_code",
        ]
    ]  # fmt: skip
    timestamp = datetime.now(UTC).isoformat()
    # seasons without MLB games cannot match; skip them rather than generate candidates
    retro_in_mlb_era = retro_keyed[retro_keyed["season"].isin(mlb_seasons)]
    candidate_pool = pd.concat(
        [
            keyed_candidates(
                retro_in_mlb_era, mlb_keyed,
                ["local_date", "home_code", "away_code", "doubleheader"], same_date=True,
            ),
            keyed_candidates(
                retro_in_mlb_era, mlb_keyed, ["local_date", "home_code", "away_code"], same_date=True
            ),
            date_window_candidates(retro_in_mlb_era, mlb_keyed),
            swapped_side_candidates(retro_in_mlb_era, mlb_keyed),
        ],
        ignore_index=True,
    )  # fmt: skip
    crosswalk = finalize_crosswalk(retro, greedy_assign(candidate_pool), mlb_seasons, timestamp)
    confidence = crosswalk["confidence_score"]
    logger.info(
        "crosswalk built: %d retro games, %d matched (>=%d), %d review",
        len(crosswalk),
        int((confidence >= MATCH_THRESHOLD).sum()),
        MATCH_THRESHOLD,
        int(((confidence >= REVIEW_THRESHOLD) & (confidence < MATCH_THRESHOLD)).sum()),
    )
    return crosswalk


def find_collisions(crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Rows where one MLB ``gamePk`` is claimed by more than one Retrosheet game."""
    matched = crosswalk[crosswalk["mlb_gamepk"].notna()]
    return matched[matched["mlb_gamepk"].duplicated(keep=False)].sort_values("mlb_gamepk")
