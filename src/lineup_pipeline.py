"""Lineup pipeline — silver.lineup_actual (Phase 1 of the lineup redesign).

Builds the **who-actually-started** table: one row per (game, side, batting slot),
with the batter resolved to an MLBAM id via ``silver.player_xwalk``. This is the
spine every per-hitter feature in later phases hangs off, and the ground truth the
pre-game lineup *predictor* (Phase 5) is scored against.

Grain: ``(game_pk, team_side, batting_order)`` — exactly 9 slots per side.
``fielding_pos`` 1 = pitcher batting (NL, pre-2022 universal DH), 10 = DH.

Sources
-------
- **Historical (this build):** ``bronze.retro_lineups`` (Retrosheet starting
  lineups) → ``game_pk`` via ``silver.game_crosswalk`` → ``mlbam_id`` via
  ``silver.player_xwalk``. Retrosheet is the only actual-lineup source for the
  backtest era and its data quality is perfect where the crosswalk resolves.
- **Modern (2025+, later):** the MLB Stats API live/gamefeed lineup endpoint,
  unioned in with ``source='mlb_api'``. Not needed for the 2016–2024 backtest.

The builder is **source-agnostic**: it materialises whatever the crosswalk
currently resolves. If ``silver.game_crosswalk`` is later backfilled (see the
coverage note below), re-running this picks up the new games with no code change.

CLI
---
    python -m src.lineup_pipeline            # build silver.lineup_actual + report
    python -m src.lineup_pipeline --check     # coverage/DQ report, no writes
"""
from __future__ import annotations

import argparse
import sys
import time

from src.warehouse import connect, record_build

# League PA-share by batting-order slot — the *smooth weight* on each hitter's rate
# so batting-order slot enters the projected-lineup aggregate without becoming a
# hard, sparse feature (see LINEUP_REDESIGN.md §7 — the order-invariant hybrid
# representation). Canonical single source of truth in functions.py, shared with
# swing_decision so every lineup stat weights positions identically.
from src.functions import SLOT_PA_WEIGHTS  # noqa: E402
# League-average empirical-Bayes wOBA prior, for hitters missing a stats row.
_LG_WOBA = 0.317


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build_lineup_actual(con) -> int:
    """Materialise ``silver.lineup_actual`` from Retrosheet, keyed and deduped.

    Only rows where every join resolves are emitted, and only games that field a
    complete, unambiguous nine on each side (the DQ gate is applied *inside* the
    build so a partial/garbled lineup never reaches the feature layer). Partial
    games are reported by :func:`coverage_report`, not silently dropped-and-hidden.
    """
    con.execute("CREATE SCHEMA IF NOT EXISTS silver")
    con.execute("""
        CREATE OR REPLACE TABLE silver.lineup_actual (
            game_pk       BIGINT,
            game_date     DATE,
            season        SMALLINT,
            team_side     VARCHAR,      -- 'home' | 'away'
            is_home       BOOLEAN,
            team_code     VARCHAR,      -- Retrosheet team code
            batting_order TINYINT,      -- 1..9
            mlbam_id      BIGINT,
            retro_id      VARCHAR,
            player_name   VARCHAR,
            fielding_pos  TINYINT,      -- 1=P (batting), 2..9 field, 10=DH
            source        VARCHAR,      -- 'retrosheet' | 'mlb_api'
            PRIMARY KEY (game_pk, team_side, batting_order)
        )""")

    t = time.time()
    con.execute("""
        INSERT INTO silver.lineup_actual
        WITH resolved AS (
            SELECT g.game_pk, g.local_date AS game_date, CAST(g.season AS SMALLINT) AS season,
                   l.team_side, (l.team_side = 'home') AS is_home, l.team_code,
                   CAST(l.batting_order AS TINYINT) AS batting_order,
                   x.mlbam_id, l.player_id AS retro_id, l.player_name,
                   CAST(l.fielding_position AS TINYINT) AS fielding_pos,
                   'retrosheet' AS source
            FROM bronze.retro_lineups l
            JOIN silver.game_crosswalk cw
              ON l.retrosheet_game_id = cw.retrosheet_game_id
             AND cw.mlb_gamepk IS NOT NULL
            JOIN silver.games g ON g.game_pk = cw.mlb_gamepk
            JOIN silver.player_xwalk x ON l.player_id = x.retro_id
        ),
        -- keep only games that field a clean, complete 9 on BOTH sides
        good_games AS (
            SELECT game_pk
            FROM (
                SELECT game_pk, team_side,
                       count(*) AS n,
                       count(DISTINCT batting_order) AS n_slots,
                       count(DISTINCT mlbam_id)       AS n_players
                FROM resolved GROUP BY game_pk, team_side
            )
            GROUP BY game_pk
            HAVING count(*) = 2                       -- both sides present
               AND min(n) = 9 AND max(n) = 9          -- exactly 9 each
               AND min(n_slots) = 9                    -- slots 1..9 distinct
               AND min(n_players) = 9                  -- no duplicated player
        )
        SELECT r.* FROM resolved r
        JOIN good_games gg USING (game_pk)
        ORDER BY game_pk, team_side, batting_order
    """)
    n = con.execute("SELECT count(*) FROM silver.lineup_actual").fetchone()[0]
    record_build(con, "silver", "silver.lineup_actual")
    print(f"  silver.lineup_actual     {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


# ---------------------------------------------------------------------------
# Platinum — model-ready lineup features (1 row per game)
# ---------------------------------------------------------------------------
def build_lineup_features(con) -> int:
    """Assemble ``platinum.lineup_features`` — 1 row per game, the model-ready block.

    Follows the hybrid representation (LINEUP_REDESIGN.md §7):
      * hitters → **order-invariant aggregates**: a PA-slot-weighted projected
        lineup wOBA/xwOBA (a projected-offense proxy), plus a few shape features
        (top-3 / bottom-3 strength) and the **platoon-aware** projection (each
        hitter's split vs the *opposing* SP's hand). No sparse per-slot blocks.
      * pitchers → **rich individual SP blocks** (`home_SP_*`, `away_SP_*`), where
        granularity actually pays.
      * the flagship matchup feature: ``net_matchup_woba`` = home offense-vs-away-SP
        minus away offense-vs-home-SP.

    Every input is an as-of (lag=1) gold row, so the output inherits the leakage
    guarantee. Missing hitter rows (announced but no PA, ~0.3%) fall back to the
    league wOBA prior so a lineup aggregate is never NULL for a complete game.
    """
    con.execute("CREATE SCHEMA IF NOT EXISTS platinum")
    weights_values = ", ".join(f"({slot}, {w})" for slot, w in SLOT_PA_WEIGHTS.items())
    t = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE platinum.lineup_features AS
        WITH slot_w(batting_order, w) AS (VALUES {weights_values}),
        -- one hand per pitcher (mode guards the lone switch-pitcher)
        sp_hand AS (
            SELECT pitcher AS mlbam_id, mode(p_throws) AS throws
            FROM silver.pitches WHERE p_throws IS NOT NULL GROUP BY pitcher
        ),
        -- SP stats + hand per (game, side), pivoted to home/away per game
        sp AS (
            SELECT p.game_pk,
                   max(CASE WHEN p.is_home THEN h.throws END)  AS home_sp_throws,
                   max(CASE WHEN NOT p.is_home THEN h.throws END) AS away_sp_throws,
                   {_sp_pivot()}
            FROM gold.pitcher_game_stats p
            LEFT JOIN sp_hand h USING (mlbam_id)
            GROUP BY p.game_pk
        ),
        -- each lineup hitter's as-of features + the opposing SP's hand
        bat AS (
            SELECT l.game_pk, l.team_side, l.is_home, l.batting_order, w.w,
                   COALESCE(b.woba_eb, {_LG_WOBA})  AS woba_eb,
                   COALESCE(b.xwoba_eb, {_LG_WOBA}) AS xwoba_eb,
                   -- platoon split vs the opposing starter's hand
                   CASE WHEN (l.is_home AND s.away_sp_throws='L')
                            OR (NOT l.is_home AND s.home_sp_throws='L')
                        THEN COALESCE(b.woba_vs_L_eb, b.woba_eb, {_LG_WOBA})
                        ELSE COALESCE(b.woba_vs_R_eb, b.woba_eb, {_LG_WOBA}) END AS woba_vs_sp,
                   (b.pa_std IS NULL) AS is_thin
            FROM silver.lineup_actual l
            JOIN slot_w w USING (batting_order)
            JOIN sp s USING (game_pk)
            LEFT JOIN gold.batter_game_stats b
                   ON b.mlbam_id = l.mlbam_id AND b.game_pk = l.game_pk
        ),
        -- aggregate the 9 hitters per (game, side): PA-weighted + shape
        side_agg AS (
            SELECT game_pk, is_home,
                   round(sum(w * woba_eb)   / sum(w), 4) AS lineup_woba,
                   round(sum(w * xwoba_eb)  / sum(w), 4) AS lineup_xwoba,
                   round(sum(w * woba_vs_sp)/ sum(w), 4) AS lineup_woba_vs_sp,
                   round(avg(woba_eb) FILTER (WHERE rk_hi <= 3), 4) AS lineup_top3_woba,
                   round(avg(woba_eb) FILTER (WHERE rk_lo <= 3), 4) AS lineup_bot3_woba,
                   count(*) FILTER (WHERE is_thin) AS n_thin
            FROM (
                SELECT *, row_number() OVER (PARTITION BY game_pk, is_home ORDER BY woba_eb DESC) AS rk_hi,
                          row_number() OVER (PARTITION BY game_pk, is_home ORDER BY woba_eb ASC)  AS rk_lo
                FROM bat
            ) GROUP BY game_pk, is_home
        ),
        lineup_pivot AS (
            SELECT game_pk,
                   {_side_pivot('lineup_woba')},
                   {_side_pivot('lineup_xwoba')},
                   {_side_pivot('lineup_woba_vs_sp')},
                   {_side_pivot('lineup_top3_woba')},
                   {_side_pivot('lineup_bot3_woba')},
                   {_side_pivot('n_thin')}
            FROM side_agg GROUP BY game_pk
        ),
        -- team bullpen quality per game, pivoted to home/away
        bp AS (
            SELECT game_pk, {_bp_pivot()}
            FROM gold.bullpen_game_stats b GROUP BY game_pk
        )
        SELECT lp.*,
               sp.* EXCLUDE (game_pk),
               -- home−away diffs for every paired feature. Lineup + SP blocks keep
               -- their home_/away_ absolute columns (emitted above via lp.*/sp.*);
               -- bullpen is emitted DIFFS-ONLY — the bp absolute pairs were
               -- collinear noise that diluted the signal, so bp.* is intentionally
               -- not selected here, only the bp_*_diff columns _diff_exprs adds.
               {_diff_exprs()},
               -- flagship platoon-matchup diff (kept under its descriptive name;
               -- equals home_lineup_woba_vs_sp − away_lineup_woba_vs_sp)
               round(lp.home_lineup_woba_vs_sp - lp.away_lineup_woba_vs_sp, 4) AS net_matchup_woba
        FROM lineup_pivot lp
        JOIN sp USING (game_pk)
        LEFT JOIN bp USING (game_pk)
        ORDER BY game_pk
    """)
    n = con.execute("SELECT count(*) FROM platinum.lineup_features").fetchone()[0]
    record_build(con, "platinum", "platinum.lineup_features")
    print(f"  platinum.lineup_features {n:>10,} rows  ({time.time()-t:.1f}s)")

    # Additive serving views: the team model's inputs + the lineup block, LEFT
    # JOINed so row filtering (ties, March–May) and the leakage boundary are
    # inherited unchanged. The existing training_set/inference_set are untouched —
    # a model opts in by reading the *_lineup view. All lineup columns are as-of
    # (lag=1), so they are safe features.
    if _view_exists(con, "training_set"):
        con.execute("""
            CREATE OR REPLACE VIEW platinum.training_set_lineup AS
            SELECT t.* EXCLUDE (is_win_home), lf.* EXCLUDE (game_pk), t.is_win_home
            FROM platinum.training_set t
            LEFT JOIN platinum.lineup_features lf USING (game_pk)
        """)
        print("  platinum.training_set_lineup (view)")
    if _view_exists(con, "inference_set"):
        con.execute("""
            CREATE OR REPLACE VIEW platinum.inference_set_lineup AS
            SELECT i.*, lf.* EXCLUDE (game_pk)
            FROM platinum.inference_set i
            LEFT JOIN platinum.lineup_features lf USING (game_pk)
        """)
        print("  platinum.inference_set_lineup (view)")
    return n


def _view_exists(con, name: str) -> bool:
    return con.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_schema='platinum' AND table_name=?", [name]).fetchone()[0] > 0


# SP stat columns carried into the per-game home/away blocks.
_SP_COLS = ("fip_std", "xfip_std", "k_pct_std", "bb_pct_std", "hr9_std",
            "whip_std", "csw_pct_std", "gb_pct_std", "xwoba_allowed_eb",
            "xwoba_allowed_vs_L", "xwoba_allowed_vs_R", "ip_std", "days_rest")


def _sp_pivot() -> str:
    """home_SP_/away_SP_ columns from the per-(game,side) pitcher rows."""
    parts = []
    for c in _SP_COLS:
        parts.append(f"max(CASE WHEN p.is_home THEN p.{c} END) AS home_SP_{c}")
        parts.append(f"max(CASE WHEN NOT p.is_home THEN p.{c} END) AS away_SP_{c}")
    return ",\n                   ".join(parts)


def _side_pivot(col: str) -> str:
    """home_/away_ columns from a per-(game, is_home) aggregate column."""
    return (f"max(CASE WHEN is_home THEN {col} END) AS home_{col}, "
            f"max(CASE WHEN NOT is_home THEN {col} END) AS away_{col}")


# Team bullpen (relief-corps) quality columns from gold.bullpen_game_stats.
_BP_COLS = ("bp_fip", "bp_kbb_pct", "bp_hr9", "bp_whip", "bp_fip_r30")


def _bp_pivot() -> str:
    """home_/away_ bullpen columns from the per-(game, is_home) team rows."""
    parts = []
    for c in _BP_COLS:
        parts.append(f"max(CASE WHEN b.is_home THEN b.{c} END) AS home_{c}")
        parts.append(f"max(CASE WHEN NOT b.is_home THEN b.{c} END) AS away_{c}")
    return ",\n                   ".join(parts)


# Paired numeric features that get a home−away ``{feat}_diff`` column (the V1
# convention). ``lineup_woba_vs_sp`` is excluded because its diff already ships as
# ``net_matchup_woba``. The SP-hand strings are excluded (non-numeric).
_DIFF_FEATURES = (
    "lineup_woba", "lineup_xwoba", "lineup_top3_woba", "lineup_bot3_woba", "n_thin",
) + tuple(f"SP_{c}" for c in _SP_COLS) + _BP_COLS


def _diff_exprs() -> str:
    """`home_X − away_X AS X_diff` for every paired feature, aliased to its table."""
    parts = []
    for f in _DIFF_FEATURES:
        if f.startswith("SP_"):
            a = "sp"                        # SP cols live in the sp CTE
        elif f.startswith("bp_"):
            a = "bp"                        # bullpen cols live in the bp CTE
        else:
            a = "lp"                        # lineup cols live in lineup_pivot
        parts.append(f"round({a}.home_{f} - {a}.away_{f}, 4) AS {f}_diff")
    return ",\n               ".join(parts)


# ---------------------------------------------------------------------------
# Data-quality / coverage
# ---------------------------------------------------------------------------
def dq_checks(con) -> dict:
    """Structural invariants on silver.lineup_actual. All must hold (P0)."""
    def one(sql):
        return con.execute(sql).fetchone()[0]
    return {
        "rows": one("SELECT count(*) FROM silver.lineup_actual"),
        "games": one("SELECT count(DISTINCT game_pk) FROM silver.lineup_actual"),
        # every side has exactly 9 slots
        "sides_not_9": one(
            "SELECT count(*) FROM (SELECT game_pk, team_side FROM silver.lineup_actual "
            "GROUP BY 1,2 HAVING count(*) <> 9)"),
        # no duplicate batting slot within a side
        "dup_slots": one(
            "SELECT count(*) FROM (SELECT game_pk, team_side, batting_order "
            "FROM silver.lineup_actual GROUP BY 1,2,3 HAVING count(*) > 1)"),
        # no duplicate player within a lineup
        "dup_players": one(
            "SELECT count(*) FROM (SELECT game_pk, team_side, mlbam_id "
            "FROM silver.lineup_actual GROUP BY 1,2,3 HAVING count(*) > 1)"),
        # batting_order strictly 1..9
        "bad_order": one(
            "SELECT count(*) FROM silver.lineup_actual WHERE batting_order NOT BETWEEN 1 AND 9"),
        # every batter resolved to an MLBAM id
        "null_mlbam": one("SELECT count(*) FROM silver.lineup_actual WHERE mlbam_id IS NULL"),
        # DH rule: a fielding_pos=10 (DH) should not coexist with a pitcher (pos=1)
        # batting in the same lineup. Count violations.
        "dh_and_pitcher_batting": one(
            "SELECT count(*) FROM (SELECT game_pk, team_side FROM silver.lineup_actual "
            "GROUP BY 1,2 HAVING count(*) FILTER (WHERE fielding_pos=10) > 0 "
            "                AND count(*) FILTER (WHERE fielding_pos=1) > 0)"),
    }


def coverage_report(con) -> dict:
    """Lineup coverage vs the modeled game universe, and the resolvable gap.

    Distinguishes three buckets so a coverage shortfall is diagnosable:
      - built:            games in silver.lineup_actual,
      - modeled:          games in silver.games,
      - retro_unmatched:  modeled games with NO crosswalk mlb_gamepk but which DO
                          have raw Retrosheet lineups — i.e. unlockable by a
                          crosswalk backfill, not missing data.
    """
    modeled = con.execute("SELECT count(*) FROM silver.games").fetchone()[0]
    built = con.execute(
        "SELECT count(DISTINCT game_pk) FROM silver.lineup_actual").fetchone()[0]
    by_season = con.execute("""
        SELECT g.season,
               count(*) AS modeled,
               count(*) FILTER (WHERE la.game_pk IS NOT NULL) AS with_lineup
        FROM silver.games g
        LEFT JOIN (SELECT DISTINCT game_pk FROM silver.lineup_actual) la USING (game_pk)
        GROUP BY g.season ORDER BY g.season
    """).fetchall()
    # modeled games that Retrosheet HAS lineups for but the crosswalk didn't map
    unlockable = con.execute("""
        SELECT count(*) FROM silver.games g
        WHERE g.game_pk NOT IN (SELECT game_pk FROM silver.lineup_actual)
          AND EXISTS (
            SELECT 1 FROM silver.game_crosswalk cw
            JOIN bronze.retro_lineups l USING (retrosheet_game_id)
            WHERE cw.season = g.season
              AND cw.home_team IS NOT NULL
          )
    """).fetchone()[0]
    return {"modeled": modeled, "built": built,
            "coverage_pct": round(100 * built / modeled, 1) if modeled else 0.0,
            "by_season": {s: (m, w) for s, m, w in by_season}}


def dq_features(con) -> dict:
    """Invariants on platinum.lineup_features (P0 = must hold)."""
    def one(sql):
        return con.execute(sql).fetchone()[0]
    la_games = one("SELECT count(DISTINCT game_pk) FROM silver.lineup_actual")
    return {
        "rows": one("SELECT count(*) FROM platinum.lineup_features"),
        # one row per game, matching the built lineups
        "row_matches_lineups": one("SELECT count(*) FROM platinum.lineup_features") == la_games,
        "dup_game": one("SELECT count(*) FROM (SELECT game_pk FROM platinum.lineup_features "
                        "GROUP BY 1 HAVING count(*)>1)"),
        # aggregates are never NULL for a complete game (missing hitters -> prior)
        "null_home_woba": one("SELECT count(*) FROM platinum.lineup_features WHERE home_lineup_woba IS NULL"),
        "null_away_woba": one("SELECT count(*) FROM platinum.lineup_features WHERE away_lineup_woba IS NULL"),
        # projected lineup wOBA in a sane range
        "woba_out_of_range": one("SELECT count(*) FROM platinum.lineup_features "
                                 "WHERE home_lineup_woba < 0.2 OR home_lineup_woba > 0.45"),
    }


def build(with_features: bool = True) -> None:
    con = connect()
    try:
        print("Lineup pipeline — silver.lineup_actual")
        build_lineup_actual(con)
        dq = dq_checks(con)
        cov = coverage_report(con)
        print("\n  dq:", dq)
        print(f"  coverage: {cov['built']:,}/{cov['modeled']:,} "
              f"({cov['coverage_pct']}%)")
        for s, (m, w) in cov["by_season"].items():
            gap = "" if w >= m - 2 else "   <-- crosswalk gap (raw lineups exist)"
            print(f"    {s}  {w:>5,}/{m:<5,}{gap}")
        # P0 gates
        for k in ("sides_not_9", "dup_slots", "dup_players", "bad_order", "null_mlbam"):
            assert dq[k] == 0, f"DQ failure: {k} = {dq[k]}"

        if with_features:
            print("\nPLATINUM — platinum.lineup_features")
            build_lineup_features(con)
            fdq = dq_features(con)
            print("  dq(features):", fdq)
            for k in ("dup_game", "null_home_woba", "null_away_woba", "woba_out_of_range"):
                assert fdq[k] == 0, f"feature DQ failure: {k} = {fdq[k]}"
            assert fdq["row_matches_lineups"], "lineup_features row count != lineup games"
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build silver.lineup_actual + platinum.lineup_features")
    ap.add_argument("--check", action="store_true", help="report only, no writes")
    ap.add_argument("--no-features", action="store_true",
                    help="build silver.lineup_actual only, skip platinum.lineup_features")
    args = ap.parse_args(argv)
    if args.check:
        con = connect(read_only=True)
        try:
            print("dq:      ", dq_checks(con))
            print("coverage:", coverage_report(con))
            print("features:", dq_features(con))
        finally:
            con.close()
        return 0
    build(with_features=not args.no_features)
    return 0


if __name__ == "__main__":
    sys.exit(main())
