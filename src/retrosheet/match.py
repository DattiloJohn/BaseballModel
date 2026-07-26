"""Phase 4/5 — deterministically match Retrosheet games to MLB gamePk.

The MLB "database" is the discovered game-level CSV. Both sides are reduced to
Retrosheet team codes + the park-local date, then matched on a tiered key. No MLB
API calls are made.

Confidence tiers
----------------
100  exact   date + home + away + doubleheader + both scores agree
 95  v.high  date + home + away + both scores agree, doubleheader differs
 90  high    date + home + away + doubleheader agree, scores differ  (or ±1 day, all agree)
 80  possible date + home + away agree only
 70  review  teams + scores agree within a ±1 day window
 <70 reject
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import MLB_GAMES_CSV, SEASONS, fullname_to_retro, get_logger

logger = get_logger("retrosheet.match")

# Confidence thresholds
CONF_EXACT = 100
CONF_VERY_HIGH = 95
CONF_HIGH = 90
CONF_POSSIBLE = 80
CONF_REVIEW = 70
MATCH_THRESHOLD = 90     # >= this is an accepted automatic match
REVIEW_THRESHOLD = 70    # [REVIEW_THRESHOLD, MATCH_THRESHOLD) -> manual review


def load_mlb_games(path=MLB_GAMES_CSV) -> pd.DataFrame:
    """Load the MLB game-level table from ``silver.games`` and normalize keys.

    Reads the warehouse rather than the CSV so the crosswalk and the odds join
    share one canonical spine and one ``local_date`` definition.
    """
    from ..warehouse import connect
    con = connect(read_only=True)
    try:
        df = con.execute("""
            SELECT game_pk AS gamePk, game_date, local_date,
                   home_team AS home_name, away_team AS away_name,
                   home_score, away_score, season AS season_x
            FROM silver.games
        """).df()
    finally:
        con.close()
    ts = pd.to_datetime(df["game_date"], utc=True, errors="coerce")
    df["local_date"] = pd.to_datetime(df["local_date"]).dt.date
    df["utc_start"] = ts

    df["home_code"] = df["home_name"].map(fullname_to_retro)
    df["away_code"] = df["away_name"].map(fullname_to_retro)
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce").astype("Int64")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce").astype("Int64")
    df["season"] = df["season_x"].astype("Int64")
    df["winning_code"] = np.where(
        df["home_score"] > df["away_score"], df["home_code"],
        np.where(df["away_score"] > df["home_score"], df["away_code"], None),
    )
    df = _derive_doubleheader(df)

    unknown = df[df["home_code"].isna() | df["away_code"].isna()]
    if len(unknown):
        logger.warning("%d MLB games have unmapped team names", len(unknown))
    logger.info("loaded %d MLB games (seasons %s)", len(df),
                sorted(df["season"].dropna().unique().tolist()))
    return df


def _derive_doubleheader(df: pd.DataFrame) -> pd.DataFrame:
    """Assign a Retrosheet-style doubleheader number to each MLB game.

    0 = single game; within a (date, home, away) pair with two games the earlier
    gamePk becomes 1 and the later 2 (gamePk is chronological).
    """
    df = df.sort_values(["local_date", "home_code", "away_code", "gamePk"]).copy()
    grp = df.groupby(["local_date", "home_code", "away_code"], dropna=False)
    size = grp["gamePk"].transform("size")
    rank = grp["gamePk"].cumcount() + 1
    df["doubleheader"] = pd.Series(np.where(size == 1, 0, rank), index=df.index).astype("Int64")
    return df


def _classify(dh_eq: bool, score_eq: bool, winner_eq: bool,
              date_exact: bool) -> tuple[int, list[str], str]:
    """Return (confidence, matched_fields, method) for a candidate pair."""
    mf = ["date", "home_team", "away_team"]  # guaranteed by the join key
    if dh_eq:
        mf.append("doubleheader")
    if score_eq:
        mf += ["home_score", "away_score"]
    if winner_eq:
        mf.append("winning_team")

    if date_exact and dh_eq and score_eq:
        return CONF_EXACT, mf, "exact_key"
    if date_exact and score_eq and not dh_eq:
        return CONF_VERY_HIGH, mf, "key_scores_dh_diff"
    if dh_eq and not score_eq:
        return CONF_HIGH, mf, "key_score_mismatch"
    if not date_exact and score_eq:
        return CONF_HIGH, mf, "date_window_scores"
    if date_exact and not dh_eq and not score_eq:
        return CONF_POSSIBLE, mf, "teams_date_only"
    return CONF_REVIEW, mf, "weak"


def _candidate_frame(retro: pd.DataFrame, mlb: pd.DataFrame,
                     on: list[str], date_exact: bool) -> pd.DataFrame:
    """Inner-merge retro↔mlb on ``on`` and score every candidate pair.

    ``retro``/``mlb`` carry identically named key columns plus their own
    ``home_score``/``away_score``/``doubleheader``; merge suffixes ``_r``/``_m``
    disambiguate the non-key overlaps.
    """
    merged = retro.merge(mlb, on=on, how="inner", suffixes=("_r", "_m"))
    if merged.empty:
        return merged

    # Doubleheader may be a join key (single col) or a compared field (_r/_m).
    if "doubleheader" in merged.columns:
        dh_eq = pd.Series(True, index=merged.index)
    else:
        dh_eq = merged["doubleheader_r"] == merged["doubleheader_m"]
    score_eq = ((merged["home_score_r"] == merged["home_score_m"]) &
                (merged["away_score_r"] == merged["away_score_m"]))
    # winning_code exists in both frames (never a key) -> always suffixed.
    winner_eq = merged["winning_code_r"].astype(str) == merged["winning_code_m"].astype(str)

    conf, fields, method = [], [], []
    for d, s, w in zip(dh_eq, score_eq, winner_eq):
        c, mf, m = _classify(bool(d), bool(s), bool(w), date_exact)
        conf.append(c); fields.append("|".join(mf)); method.append(m)
    merged["confidence"] = conf
    merged["matched_fields"] = fields
    merged["matching_method"] = method
    merged["date_gap"] = 0
    return merged


def _date_window_candidates(retro: pd.DataFrame, mlb: pd.DataFrame,
                            max_gap_days: int = 3) -> pd.DataFrame:
    """Candidates for suspended/resumed games: same teams + exact score, date within a window.

    Retrosheet dates a suspended game by its *original* date while MLB uses the
    *completion* date, so these differ by a few days but the final score is
    identical — the score is the disambiguator here.
    """
    merged = retro.merge(mlb, on=["home_code", "away_code"], how="inner", suffixes=("_r", "_m"))
    if merged.empty:
        return merged
    gap = (pd.to_datetime(merged["local_date_m"]) - pd.to_datetime(merged["local_date_r"])).dt.days.abs()
    score_eq = ((merged["home_score_r"] == merged["home_score_m"]) &
                (merged["away_score_r"] == merged["away_score_m"]))
    keep = score_eq & (gap > 0) & (gap <= max_gap_days)
    merged = merged[keep].copy()
    if merged.empty:
        return merged
    merged["date_gap"] = gap[keep].to_numpy()
    winner_eq = merged["winning_code_r"].astype(str) == merged["winning_code_m"].astype(str)
    merged["confidence"] = CONF_HIGH
    merged["matching_method"] = "date_window_scores"
    mf = ["home_team", "away_team", "home_score", "away_score"]
    merged["matched_fields"] = "|".join(mf)
    merged.loc[winner_eq, "matched_fields"] = "|".join(mf + ["winning_team"])
    return merged


def _greedy_assign(candidates: pd.DataFrame) -> pd.DataFrame:
    """One-to-one assignment: no Retrosheet game or gamePk is used twice.

    Candidates are taken best-first (highest confidence, then closest date), so a
    gamePk goes to its strongest claimant and collisions are eliminated.
    """
    if candidates.empty:
        return candidates
    ordered = candidates.sort_values(
        ["confidence", "date_gap"], ascending=[False, True]
    ).reset_index(drop=True)
    used_retro: set[str] = set()
    used_pk: set[int] = set()
    keep_idx: list[int] = []
    for idx, rid, pk in zip(ordered.index, ordered["retrosheet_game_id"], ordered["gamePk"]):
        if rid in used_retro or pk in used_pk:
            continue
        used_retro.add(rid); used_pk.add(int(pk)); keep_idx.append(idx)
    return ordered.loc[keep_idx].reset_index(drop=True)


def build_crosswalk(retro_games: pd.DataFrame,
                    mlb_games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the Retrosheet→MLB crosswalk for all Retrosheet games.

    Candidate pairs are generated by three passes (exact key; same-date ignoring
    doubleheader; date-window + exact score for suspended games), pooled, and
    resolved by a greedy one-to-one assignment so each MLB gamePk maps to at most
    one Retrosheet game.
    """
    mlb = load_mlb_games() if mlb_games is None else mlb_games
    mlb_seasons = set(int(s) for s in mlb["season"].dropna().unique())

    # Reduce both sides to identically named match keys + comparison fields.
    retro = retro_games.copy()
    retro["local_date"] = retro["game_date"]
    retro = retro.rename(columns={"home_team": "home_code", "away_team": "away_code",
                                  "winning_team": "winning_code"})
    retro_keyed = retro[[
        "retrosheet_game_id", "season", "game_date", "local_date",
        "home_code", "away_code", "doubleheader",
        "home_score", "away_score", "winning_code",
    ]]
    mlb_keyed = mlb[[
        "gamePk", "local_date", "home_code", "away_code", "doubleheader",
        "home_score", "away_score", "winning_code",
    ]]

    timestamp = datetime.now(timezone.utc).isoformat()

    # Restrict to seasons the MLB DB actually covers (avoids pointless candidates).
    retro_era = retro_keyed[retro_keyed["season"].isin(mlb_seasons)]

    pool = pd.concat([
        _candidate_frame(retro_era, mlb_keyed,
                         on=["local_date", "home_code", "away_code", "doubleheader"], date_exact=True),
        _candidate_frame(retro_era, mlb_keyed,
                         on=["local_date", "home_code", "away_code"], date_exact=True),
        _date_window_candidates(retro_era, mlb_keyed, max_gap_days=3),
    ], ignore_index=True)

    matched = _greedy_assign(pool)
    crosswalk = _finalize(retro, matched, mlb_seasons, timestamp)
    logger.info("crosswalk built: %d retro games, %d matched (>=%d), %d review",
                len(crosswalk),
                int((crosswalk["confidence_score"] >= MATCH_THRESHOLD).sum()),
                MATCH_THRESHOLD,
                int(((crosswalk["confidence_score"] >= REVIEW_THRESHOLD) &
                     (crosswalk["confidence_score"] < MATCH_THRESHOLD)).sum()))
    return crosswalk


def _finalize(retro: pd.DataFrame, matched: pd.DataFrame,
              mlb_seasons: set[int], timestamp: str) -> pd.DataFrame:
    """Produce one crosswalk row per Retrosheet game with status labels."""
    cols = ["retrosheet_game_id", "gamePk", "confidence", "matched_fields", "matching_method"]
    if len(matched):
        m = matched[cols].rename(columns={"gamePk": "mlb_gamepk",
                                          "confidence": "confidence_score"})
    else:
        m = pd.DataFrame(columns=["retrosheet_game_id", "mlb_gamepk",
                                  "confidence_score", "matched_fields", "matching_method"])

    out = (retro[["retrosheet_game_id", "season", "game_date", "home_code", "away_code"]]
           .rename(columns={"home_code": "home_team", "away_code": "away_team"})
           .merge(m, on="retrosheet_game_id", how="left"))

    out["matching_timestamp"] = timestamp
    in_mlb_era = out["season"].isin(mlb_seasons)

    def _status(row) -> str:
        c = row["confidence_score"]
        if pd.isna(c):
            return "unmatched" if row["season"] in mlb_seasons else "no_mlb_data"
        if c >= MATCH_THRESHOLD:
            return "matched"
        if c >= REVIEW_THRESHOLD:
            return "manual_review"
        return "rejected"

    out["validation_status"] = out.apply(_status, axis=1)
    out.loc[~in_mlb_era & out["mlb_gamepk"].isna(), "matching_method"] = "no_mlb_season"
    out["confidence_score"] = out["confidence_score"].astype("Int64")
    out["mlb_gamepk"] = out["mlb_gamepk"].astype("Int64")

    return out[[
        "retrosheet_game_id", "mlb_gamepk", "confidence_score", "matched_fields",
        "matching_method", "validation_status", "matching_timestamp",
        "season", "game_date", "home_team", "away_team",
    ]]


def find_collisions(crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Rows where one MLB gamePk is claimed by more than one Retrosheet game."""
    matched = crosswalk[crosswalk["mlb_gamepk"].notna()]
    dup = matched[matched["mlb_gamepk"].duplicated(keep=False)]
    return dup.sort_values("mlb_gamepk")
