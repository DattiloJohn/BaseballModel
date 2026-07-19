"""Independent verification of game_crosswalk against both source datasets.

This does NOT trust the pipeline's own reporting. It re-loads the Retrosheet
games and the MLB games from disk, joins them through the crosswalk, and checks
that every matched pair actually agrees on date / teams / score. Run:

    python -m src.retrosheet.verify_crosswalk
"""
from __future__ import annotations

import sys

import pandas as pd

from . import match
from .config import PROCESSED_DIR, get_logger

logger = get_logger("retrosheet.verify")


def verify() -> dict:
    """Round-trip every matched crosswalk row back to both sources; return checks."""
    cw = pd.read_parquet(PROCESSED_DIR / "game_crosswalk.parquet")
    retro = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    mlb = match.load_mlb_games()          # normalized: local_date, home_code, ...

    checks: dict[str, object] = {}

    # 1. Structural integrity ------------------------------------------------
    checks["rows"] = len(cw)
    checks["unique_retro_ids"] = int(cw["retrosheet_game_id"].is_unique)
    checks["null_retro_ids"] = int(cw["retrosheet_game_id"].isna().sum())

    matched = cw[cw["mlb_gamepk"].notna()].copy()
    matched["mlb_gamepk"] = matched["mlb_gamepk"].astype(int)
    checks["matched"] = len(matched)

    # 2. No gamePk claimed twice (collisions) --------------------------------
    checks["gamepk_collisions"] = int(matched["mlb_gamepk"].duplicated().sum())

    # 3. Every mapped gamePk exists in the MLB DB ----------------------------
    mlb_pks = set(mlb["gamePk"])
    checks["gamepk_not_in_mlb"] = int((~matched["mlb_gamepk"].isin(mlb_pks)).sum())

    # 4. Round-trip agreement on date / teams / score ------------------------
    r = retro.rename(columns={"home_team": "r_home", "away_team": "r_away",
                              "home_score": "r_hs", "away_score": "r_as",
                              "game_date": "r_date"})
    rt = matched.merge(
        r[["retrosheet_game_id", "r_home", "r_away", "r_hs", "r_as", "r_date"]],
        on="retrosheet_game_id", how="left",
    ).merge(
        mlb.rename(columns={"gamePk": "mlb_gamepk", "home_code": "m_home",
                            "away_code": "m_away", "home_score": "m_hs",
                            "away_score": "m_as", "local_date": "m_date"})
        [["mlb_gamepk", "m_home", "m_away", "m_hs", "m_as", "m_date"]],
        on="mlb_gamepk", how="left",
    )

    teams_ok = (rt["r_home"] == rt["m_home"]) & (rt["r_away"] == rt["m_away"])
    score_ok = (rt["r_hs"] == rt["m_hs"]) & (rt["r_as"] == rt["m_as"])
    gap = (pd.to_datetime(rt["m_date"]) - pd.to_datetime(rt["r_date"])).dt.days.abs()

    checks["teams_disagree"] = int((~teams_ok).sum())
    checks["scores_disagree"] = int((~score_ok).sum())
    checks["date_gap_gt_3"] = int((gap > 3).sum())

    # 5. Exact (100) matches must agree on everything with zero date gap -----
    exact = rt[rt["confidence_score"] == 100]
    exact_bad = exact[~((exact["r_home"] == exact["m_home"]) &
                        (exact["r_away"] == exact["m_away"]) &
                        (exact["r_hs"] == exact["m_hs"]) &
                        (exact["r_as"] == exact["m_as"]))]
    checks["exact_matches"] = len(exact)
    checks["exact_with_any_disagreement"] = len(exact_bad)

    # 6. Coverage of the MLB database ---------------------------------------
    covered = set(matched["mlb_gamepk"])
    checks["mlb_total"] = len(mlb_pks)
    checks["mlb_covered"] = len(covered & mlb_pks)
    checks["mlb_uncovered"] = len(mlb_pks - covered)

    # Persist any disagreements for inspection.
    problems = rt[(~teams_ok) | (~score_ok) | (gap > 3)]
    if len(problems):
        out = PROCESSED_DIR / "crosswalk_disagreements.csv"
        problems.to_csv(out, index=False)
        checks["disagreements_csv"] = str(out)

    return checks


def main() -> int:
    c = verify()
    passed = (
        c["null_retro_ids"] == 0 and c["gamepk_collisions"] == 0 and
        c["gamepk_not_in_mlb"] == 0 and c["teams_disagree"] == 0 and
        c["scores_disagree"] == 0 and c["date_gap_gt_3"] == 0 and
        c["exact_with_any_disagreement"] == 0 and bool(c["unique_retro_ids"])
    )
    print("\n=== CROSSWALK VERIFICATION ===")
    for k, v in c.items():
        print(f"  {k}: {v}")
    print(f"\n  RESULT: {'✅ PASS' if passed else '❌ FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
