"""Pitcher Stuff+ / Location+ — self-graded pitch quality, rolled per start.

Stuff+ and Location+ are **not** in Statcast; they are model-derived. This module
builds them from scratch, entirely inside the warehouse, in three steps:

  1. Grade every pitch.   Two LightGBM regressors predict a pitch's run value
     (``delta_run_exp``, from the batting team's perspective, so lower = better
     for the pitcher):
       * **Stuff+**   from *physical* characteristics only — velocity, spin,
         extension, movement (``pfx_x/z``), release point, and the pitch's
         velo/movement *difference from that pitcher's own fastball*. No location,
         no count, no outcome.
       * **Location+** from *where the pitch ends up* + the count only —
         plate x/z (normalised to the batter's strike zone) and balls/strikes.
         No velocity, no movement.
     Both are handedness-neutralised (movement/release mirrored by pitcher hand;
     plate-x mirrored by batter stand) so a lefty and a righty are on one scale,
     and both take ``pitch_type`` as a categorical. Each grade is scaled so
     **100 = league average, +10 = one standard deviation better** (higher is
     always better), the FanGraphs convention.

  2. gold.pitcher_game_plus            one row per (starter, game they STARTED):
     the mean Stuff+/Location+ over that start's pitches. Relief appearances are
     excluded by joining to the boxscore's ``homeSP_ID``/``awaySP_ID`` — the same
     authoritative starter identity every other SP feature uses.

  3. gold.pitcher_rolling_plus_metrics one row per (starter, game): the starter's
     Stuff+/Location+ form *entering* the game — rolling means over the last
     3 / 5 / 10 starts, season-to-date, and career-to-date.

Leakage discipline is identical to ``player_features.py``: every rolling column
uses ``ROWS BETWEEN … AND 1 PRECEDING`` (the current start is never in its own
feature), the 3/5/10/season windows reset each season (so the absent 2020 and
prior-year form never leak in), and career spans seasons on purpose. The pitch
*grader* is a physics→run-value descriptor (it never sees the game-winner label);
the win-prediction leakage boundary is this lag=1 rolling, asserted by
``tests/test_pitch_plus.py`` and ``tests/test_leakage.py``.

CLI
---
    python -m src.pitch_plus            # train graders + build both gold tables
    python -m src.pitch_plus --check    # DQ report only, no writes
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from src.warehouse import connect, record_build

# --- pitch grader configuration -------------------------------------------
TARGET = "delta_run_exp"          # run value, batting-team perspective (lower = better SP)
FASTBALLS = ("FF", "SI", "FC")    # pitch types averaged into the per-pitcher fastball reference
TRAIN_SAMPLE = 2_000_000          # cap training rows (RAM/CPU); grading still covers every pitch
N_THREADS = 4                     # cap parallelism (see working-style memory)
RANDOM_STATE = 17

# Feature sets — deliberately disjoint so Stuff+ and Location+ measure different
# things. Names refer to columns produced by _pitch_feature_sql().
STUFF_NUM = ["velo", "spin", "ext", "pfx_x_adj", "pfx_z", "rel_x_adj", "rel_z",
             "velo_diff_fb", "pfx_x_diff_fb", "pfx_z_diff_fb"]
LOC_NUM = ["plate_x_adj", "plate_z", "plate_z_norm", "balls", "strikes"]
CAT = ["pitch_type"]              # shared categorical (both models grade by pitch type)

LGB_PARAMS = dict(
    objective="regression", n_estimators=500, learning_rate=0.05, num_leaves=63,
    min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=1.0, n_jobs=N_THREADS, random_state=RANDOM_STATE, verbose=-1,
)

# Rolling windows (in starts). season/career are frame-based, not fixed-length.
ROLL_STARTS = (3, 5, 10)


# ---------------------------------------------------------------------------
# Step 1 — per-pitch feature frame
# ---------------------------------------------------------------------------
def _pitch_feature_sql() -> str:
    """SQL that emits one handedness-neutralised feature row per gradable pitch.

    The fastball reference (``fb_*``) is the pitcher's mean four-seam / sinker /
    cutter velocity and movement *that season*; each pitch's ``*_diff_fb`` columns
    are how far it deviates from it — the core of "stuff". A pitcher with no
    fastball that season gets a self-reference (diff = 0). Handedness is folded
    out so LHP and RHP share one scale: pitcher-hand mirrors movement/release,
    batter-stand mirrors plate-x (inside/outside becomes symmetric).
    """
    return f"""
        WITH fb AS (
            SELECT pitcher, game_year AS season,
                   avg(release_speed) FILTER (WHERE pitch_type IN {FASTBALLS}) AS fb_velo,
                   avg(pfx_x)         FILTER (WHERE pitch_type IN {FASTBALLS}) AS fb_pfx_x,
                   avg(pfx_z)         FILTER (WHERE pitch_type IN {FASTBALLS}) AS fb_pfx_z
            FROM silver.pitches
            GROUP BY pitcher, game_year
        )
        SELECT
            p.game_pk, p.pitcher, p.game_year AS season, {TARGET} AS target,
            COALESCE(p.pitch_type, 'UN') AS pitch_type,
            -- pitcher-hand sign: mirror so arm-side movement/release is positive for both hands
            (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS _sp,
            -- batter-stand sign: mirror plate_x so inside/outside is symmetric across stances
            (CASE WHEN p.stand   = 'L' THEN -1.0 ELSE 1.0 END) AS _sb,
            -- Stuff+ inputs (physical only)
            p.release_speed AS velo,
            p.release_spin_rate AS spin,
            p.release_extension AS ext,
            p.pfx_x * (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS pfx_x_adj,
            p.pfx_z AS pfx_z,
            p.release_pos_x * (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS rel_x_adj,
            p.release_pos_z AS rel_z,
            (p.release_speed - COALESCE(fb.fb_velo, p.release_speed)) AS velo_diff_fb,
            (p.pfx_x - COALESCE(fb.fb_pfx_x, p.pfx_x))
                * (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS pfx_x_diff_fb,
            (p.pfx_z - COALESCE(fb.fb_pfx_z, p.pfx_z)) AS pfx_z_diff_fb,
            -- Location+ inputs (location + count only)
            p.plate_x * (CASE WHEN p.stand = 'L' THEN -1.0 ELSE 1.0 END) AS plate_x_adj,
            p.plate_z AS plate_z,
            (p.plate_z - p.sz_bot) / NULLIF(p.sz_top - p.sz_bot, 0) AS plate_z_norm,
            p.balls AS balls, p.strikes AS strikes
        FROM silver.pitches p
        LEFT JOIN fb ON p.pitcher = fb.pitcher AND p.game_year = fb.season
        WHERE {TARGET} IS NOT NULL
    """


def _load_pitches(con) -> pd.DataFrame:
    """Load the per-pitch feature frame, downcast to hold ~5.7M rows lean."""
    df = con.execute(_pitch_feature_sql()).df()
    df["pitch_type"] = df["pitch_type"].astype("category")
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype("float32")
    return df


# ---------------------------------------------------------------------------
# Step 1 — train a grader and scale to the 100/10 plus scale
# ---------------------------------------------------------------------------
def _grade(df: pd.DataFrame, num_cols: list[str]) -> np.ndarray:
    """Train one LightGBM run-value model on ``num_cols`` + ``pitch_type`` and
    return each pitch's grade on the 100-centred plus scale (higher = better).

    Rows missing any feature in the model's domain are graded ``NaN`` (they drop
    out of a start's mean rather than distorting it). Training uses a capped
    random sample; grading covers every complete-feature row.
    """
    import lightgbm as lgb

    feat = num_cols + CAT
    complete = df[feat].notna().all(axis=1)
    Xall = df.loc[complete, feat]
    yall = df.loc[complete, "target"]

    # cap training rows for RAM/CPU; a physics→run-value surface is smooth and
    # over-sampling it buys nothing. Grade the full population regardless.
    if len(Xall) > TRAIN_SAMPLE:
        idx = Xall.sample(TRAIN_SAMPLE, random_state=RANDOM_STATE).index
        Xtr, ytr = Xall.loc[idx], yall.loc[idx]
    else:
        Xtr, ytr = Xall, yall

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(Xtr, ytr, categorical_feature=CAT)

    rv_hat = np.full(len(df), np.nan, dtype="float64")
    rv_hat[complete.to_numpy()] = model.predict(Xall)
    # higher plus = better pitcher = lower predicted run value allowed
    raw = -rv_hat
    mean, sd = np.nanmean(raw), np.nanstd(raw)
    return 100.0 + 10.0 * (raw - mean) / sd


def build_pitcher_game_plus(con) -> int:
    """Materialise ``gold.pitcher_game_plus`` — per-start mean Stuff+/Location+.

    Grades every pitch, averages to (pitcher, game), then keeps only games the
    pitcher STARTED (boxscore ``homeSP_ID``/``awaySP_ID``), attaching the game
    date, season, and home/away side from ``silver.games``.
    """
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    t = time.time()
    df = _load_pitches(con)
    df["stuff_plus"] = _grade(df, STUFF_NUM)
    df["location_plus"] = _grade(df, LOC_NUM)

    # pitch → (pitcher, game): equal-weight mean over the pitch grades
    game = (df.groupby(["pitcher", "game_pk"], observed=True)
              .agg(stuff_plus=("stuff_plus", "mean"),
                   location_plus=("location_plus", "mean"),
                   pitches=("target", "size"))
              .reset_index())
    con.register("_pg", game)
    con.execute("""
        CREATE OR REPLACE TABLE gold.pitcher_game_plus AS
        WITH starts AS (   -- authoritative starter identity (excludes relief)
            SELECT g.game_pk, g.local_date AS game_date,
                   CAST(g.season AS SMALLINT) AS season,
                   TRUE  AS is_home, b.homeSP_ID AS pitcher_id
            FROM silver.game_boxscore b JOIN silver.games g USING (game_pk)
            WHERE b.homeSP_ID IS NOT NULL
            UNION ALL
            SELECT g.game_pk, g.local_date, CAST(g.season AS SMALLINT),
                   FALSE, b.awaySP_ID
            FROM silver.game_boxscore b JOIN silver.games g USING (game_pk)
            WHERE b.awaySP_ID IS NOT NULL
        )
        SELECT s.pitcher_id, s.game_pk, CAST(s.game_date AS DATE) AS game_date,
               s.season, s.is_home,
               round(pg.stuff_plus, 2)    AS stuff_plus,
               round(pg.location_plus, 2) AS location_plus,
               pg.pitches
        FROM starts s
        JOIN _pg pg ON pg.pitcher = s.pitcher_id AND pg.game_pk = s.game_pk
        ORDER BY s.pitcher_id, s.season, s.game_date, s.game_pk
    """)
    con.unregister("_pg")
    n = con.execute("SELECT count(*) FROM gold.pitcher_game_plus").fetchone()[0]
    record_build(con, "gold", "gold.pitcher_game_plus")
    print(f"  gold.pitcher_game_plus          {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


# ---------------------------------------------------------------------------
# Step 3 — rolling table
# ---------------------------------------------------------------------------
def _rolling_cols() -> str:
    """The rolling AVG expressions for every window × metric (lag=1 throughout)."""
    parts = []
    for metric in ("stuff_plus", "location_plus"):
        short = "stuff" if metric == "stuff_plus" else "location"
        for w in ROLL_STARTS:
            parts.append(f"round(avg({metric}) OVER w_r{w}, 2) AS rolling_{short}_plus_{w}")
        parts.append(f"round(avg({metric}) OVER w_season, 2) AS rolling_{short}_plus_season")
        parts.append(f"round(avg({metric}) OVER w_career, 2) AS rolling_{short}_plus_career")
    return ",\n               ".join(parts)


def build_pitcher_rolling_plus_metrics(con) -> int:
    """Materialise ``gold.pitcher_rolling_plus_metrics`` — leakage-safe SP form.

    Rolling means of Stuff+/Location+ over the pitcher's PRIOR starts: last
    3/5/10 starts and season-to-date reset each season; career spans seasons.
    Every frame ends at ``1 PRECEDING`` so the current start never enters its own
    feature; a starter's first start of a season/career is NULL (honest "no
    prior data"), and short histories average only the starts that exist.
    """
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    t = time.time()
    win = ",\n            ".join(
        [f"w_r{w} AS (PARTITION BY pitcher_id, season ORDER BY game_date, game_pk "
         f"ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING)" for w in ROLL_STARTS]
        + ["w_season AS (PARTITION BY pitcher_id, season ORDER BY game_date, game_pk "
           "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)",
           "w_career AS (PARTITION BY pitcher_id ORDER BY season, game_date, game_pk "
           "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)"]
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE gold.pitcher_rolling_plus_metrics AS
        SELECT pitcher_id, game_pk, game_date, season, is_home,
               {_rolling_cols()}
        FROM gold.pitcher_game_plus
        WINDOW {win}
        ORDER BY pitcher_id, season, game_date, game_pk
    """)
    n = con.execute("SELECT count(*) FROM gold.pitcher_rolling_plus_metrics").fetchone()[0]
    record_build(con, "gold", "gold.pitcher_rolling_plus_metrics")
    print(f"  gold.pitcher_rolling_plus_metrics {n:>8,} rows  ({time.time()-t:.1f}s)")
    return n


# ---------------------------------------------------------------------------
# Data-quality
# ---------------------------------------------------------------------------
def dq(con) -> dict:
    """Leakage + sanity checks on the two gold tables."""
    def one(sql):
        return con.execute(sql).fetchone()[0]
    return {
        "game_rows": one("SELECT count(*) FROM gold.pitcher_game_plus"),
        "roll_rows": one("SELECT count(*) FROM gold.pitcher_rolling_plus_metrics"),
        "pitchers": one("SELECT count(DISTINCT pitcher_id) FROM gold.pitcher_game_plus"),
        # PK grain: one row per (starter, game) in both tables
        "dup_game": one("SELECT count(*) FROM (SELECT pitcher_id, game_pk "
                        "FROM gold.pitcher_game_plus GROUP BY 1,2 HAVING count(*)>1)"),
        "dup_roll": one("SELECT count(*) FROM (SELECT pitcher_id, game_pk "
                        "FROM gold.pitcher_rolling_plus_metrics GROUP BY 1,2 HAVING count(*)>1)"),
        # leakage: a pitcher's FIRST career start must have NULL rolling values
        "first_start_not_null": one("""
            SELECT count(*) FROM (
                SELECT rolling_stuff_plus_career, row_number() OVER (PARTITION BY pitcher_id
                       ORDER BY season, game_date, game_pk) AS rn
                FROM gold.pitcher_rolling_plus_metrics
            ) WHERE rn = 1 AND rolling_stuff_plus_career IS NOT NULL"""),
        # season boundary: first start of a NON-first season must have NULL
        # season-to-date but populated career (career spans, season resets)
        "season_reset_broken": one("""
            SELECT count(*) FROM (
                SELECT rolling_stuff_plus_season, rolling_stuff_plus_career,
                       row_number() OVER (PARTITION BY pitcher_id, season
                           ORDER BY game_date, game_pk) AS rn_s,
                       row_number() OVER (PARTITION BY pitcher_id
                           ORDER BY season, game_date, game_pk) AS rn_c
                FROM gold.pitcher_rolling_plus_metrics
            ) WHERE rn_s = 1 AND rn_c > 1
              AND (rolling_stuff_plus_season IS NOT NULL
                   OR rolling_stuff_plus_career IS NULL)"""),
        # scale sanity: league mean Stuff+ ~ 100 (weighted over all starts)
        "mean_stuff_plus": round(one(
            "SELECT avg(stuff_plus) FROM gold.pitcher_game_plus"), 1),
        "mean_location_plus": round(one(
            "SELECT avg(location_plus) FROM gold.pitcher_game_plus"), 1),
        # face validity: higher rolling Stuff+ should track lower xwOBA allowed.
        # Correlation with the independently-built pitcher_game_stats form.
        "corr_stuff_vs_xwoba": round(one("""
            SELECT corr(r.rolling_stuff_plus_season, p.xwoba_allowed_std)
            FROM gold.pitcher_rolling_plus_metrics r
            JOIN gold.pitcher_game_stats p
              ON r.pitcher_id = p.mlbam_id AND r.game_pk = p.game_pk
            WHERE r.rolling_stuff_plus_season IS NOT NULL
              AND p.xwoba_allowed_std IS NOT NULL"""), 3),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build() -> None:
    con = connect()
    try:
        print("Pitcher Stuff+ / Location+")
        build_pitcher_game_plus(con)
        build_pitcher_rolling_plus_metrics(con)
        report = dq(con)
        print("  dq:", report)
        for k in ("dup_game", "dup_roll", "first_start_not_null", "season_reset_broken"):
            assert report[k] == 0, f"pitch_plus DQ failure: {k} = {report[k]}"
        # graders should center near 100 (allow a little slack from start-weighting)
        assert 95 <= report["mean_stuff_plus"] <= 105, report["mean_stuff_plus"]
        assert 95 <= report["mean_location_plus"] <= 105, report["mean_location_plus"]
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build pitcher Stuff+/Location+ tables")
    ap.add_argument("--check", action="store_true", help="DQ report, no writes")
    args = ap.parse_args(argv)
    if args.check:
        con = connect(read_only=True)
        try:
            print("dq:", dq(con))
        finally:
            con.close()
        return 0
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
