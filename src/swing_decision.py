"""Swing Decision+ — did the hitter make the higher-value swing/take choice?

A SEAGER-style plate-discipline metric (cf. Robert Orr, Baseball Prospectus): for
every pitch we model the **expected run value of swinging vs taking**, then credit
the hitter for the *decision* — the EV of the choice they made minus the EV of the
counterfactual — using modelled expectations, not the pitch's actual outcome (so it
is outcome-bias-free). It is built entirely from ``silver.pitches`` in DuckDB.

Scope note (honest): the prompt's "commitment-timing" innovation is **not built** —
Statcast exposes no swing-commitment time, and bat tracking (bat speed / swing
length / contact point) only exists for ~2023-24 here, too sparse to roll across
2016-24. This module builds the part the data supports: **Decision Quality**, all
years. See ``docs``/ARCHITECTURE for the deferred components.

Pipeline
--------
  1. Two LightGBM regressors on ``delta_run_exp`` (batter's perspective):
       * RV_swing  — trained on pitches the batter SWUNG at
       * RV_take   — trained on pitches the batter TOOK
     Features are location (plate-x mirrored by stance, plate-z, zone-normalised
     height), count, movement, and pitch type — never the outcome. Both are then
     predicted for *every* pitch, giving each pitch a counterfactual (swing EV,
     take EV).
  2. decision_value = EV(chosen) - EV(alternative). Positive = the hitter picked
     the higher-value option. Aggregated per (batter, game) and z-scaled to
     **100 = league average, +10 = one SD** (>130 elite, <70 poor).
  3. gold.swing_decision_game     per (batter, game): Decision Quality+ and its
     splits (chase/zone/two-strike/fastball/breaking/offspeed/take-quality) + rates.
  4. gold.swing_decision_rolling  as-of (lag=1) rolling over the batter's prior
     GAMES: last 3/5/10/25, season-to-date, career.
  5. gold.swing_decision_lineup   per (game, side): the batting-order-PA-weighted
     lineup Decision Quality+ entering the game (from silver.lineup_actual joined to
     the rolling table) — the model-ready team feature.

Leakage discipline matches ``pitch_plus``/``player_features``: the RV models are
pitch-context descriptors (never see the win label); the win-prediction boundary is
the lag=1 rolling, asserted by ``tests/test_swing_decision.py``.

CLI
---
    python -m src.swing_decision              # build all three tables
    python -m src.swing_decision --check      # DQ report, no writes
    python -m src.swing_decision --benchmark  # correlations vs wOBA / chase / whiff
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from src.warehouse import connect, record_build

TARGET = "delta_run_exp"          # run value, batter's perspective (higher = better for hitter)
TRAIN_SAMPLE = 1_500_000          # cap training rows per model (RAM/CPU); grade all pitches
N_THREADS = 4
RANDOM_STATE = 17

# Strike zone (ft): half-plate + ball ~= 0.83 horizontally; sz_bot/sz_top vertically.
ZONE_HALF_X = 0.83

# Swing vs take, derived from Statcast ``description``. Bunts/pitchouts/automatic
# calls are excluded — not genuine swing decisions.
SWING_DESC = ("swinging_strike", "swinging_strike_blocked", "foul", "foul_tip",
              "hit_into_play")
TAKE_DESC = ("ball", "called_strike", "blocked_ball", "hit_by_pitch")

# Pitch classes for the split metrics.
FB = ("FF", "SI", "FC")
BB = ("SL", "CU", "ST", "SV", "KC")
OS = ("CH", "FS")

STUFF_NUM = ["plate_x_adj", "plate_z", "plate_z_norm", "balls", "strikes",
             "pfx_x_adj", "pfx_z"]
CAT = ["pitch_type", "p_throws"]

LGB_PARAMS = dict(
    objective="regression", n_estimators=500, learning_rate=0.05, num_leaves=63,
    min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=1.0, n_jobs=N_THREADS, random_state=RANDOM_STATE, verbose=-1,
)

# Scaled plus columns (raw per-game aggregate -> output name); higher = better.
SCORE_COLS = {
    "dv_all": "decision_quality_plus",
    "dv_ooz": "chase_decision_plus",
    "dv_iz": "zone_decision_plus",
    "dv_2k": "two_strike_decision_plus",
    "dv_fb": "fb_decision_plus",
    "dv_bb": "bb_decision_plus",
    "dv_os": "os_decision_plus",
    "dv_take": "take_quality_plus",
}
# Which scaled scores get rolled into per-game hitter form.
ROLL_METRICS = ["decision_quality_plus", "chase_decision_plus",
                "two_strike_decision_plus", "take_quality_plus"]
ROLL_GAMES = (3, 5, 10, 25, 45)

# PA-by-slot weighting for the lineup aggregate — the canonical vector shared with
# lineup_pipeline (functions.SLOT_PA_WEIGHTS) so every lineup stat in the model
# weights batting-order positions identically. Normalised per lineup at query time.
from src.functions import SLOT_PA_WEIGHTS


def _in(vals) -> str:
    return "(" + ", ".join(f"'{v}'" for v in vals) + ")"


# ---------------------------------------------------------------------------
# Step 1 — per-pitch feature frame with swing/take label + target
# ---------------------------------------------------------------------------
def _pitch_sql() -> str:
    return f"""
        SELECT batter AS batter_id, game_pk, game_date, game_year AS season,
               {TARGET} AS target,
               (description IN {_in(SWING_DESC)}) AS is_swing,
               COALESCE(pitch_type, 'UN') AS pitch_type,
               COALESCE(p_throws, 'U') AS p_throws,
               plate_x * (CASE WHEN stand='L' THEN -1.0 ELSE 1.0 END) AS plate_x_adj,
               plate_z,
               (plate_z - sz_bot) / NULLIF(sz_top - sz_bot, 0) AS plate_z_norm,
               balls, strikes,
               pfx_x * (CASE WHEN p_throws='L' THEN -1.0 ELSE 1.0 END) AS pfx_x_adj,
               pfx_z,
               -- in strike zone?
               (abs(plate_x) <= {ZONE_HALF_X} AND plate_z BETWEEN sz_bot AND sz_top) AS in_zone
        FROM silver.pitches
        WHERE {TARGET} IS NOT NULL AND plate_x IS NOT NULL AND sz_top IS NOT NULL
          AND batter IS NOT NULL
          AND description IN {_in(SWING_DESC + TAKE_DESC)}
    """


def _load(con) -> pd.DataFrame:
    df = con.execute(_pitch_sql()).df()
    for c in CAT:
        df[c] = df[c].astype("category")
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype("float32")
    return df


def _fit_rv(df: pd.DataFrame, mask: np.ndarray):
    """Fit a run-value model on the subset ``mask`` (swings or takes)."""
    import lightgbm as lgb
    feat = STUFF_NUM + CAT
    sub = df.loc[mask & df[feat].notna().all(axis=1)]
    if len(sub) > TRAIN_SAMPLE:
        sub = sub.sample(TRAIN_SAMPLE, random_state=RANDOM_STATE)
    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(sub[feat], sub["target"], categorical_feature=CAT)
    return model


def _scale(s: pd.Series) -> pd.Series:
    """z-scale to 100 = mean, +10 = 1 SD; clipped to a sane band."""
    m, sd = s.mean(), s.std()
    return (100 + 10 * (s - m) / (sd if sd else 1)).clip(40, 160).round(1)


def build_swing_decision_game(con) -> int:
    """Materialise ``gold.swing_decision_game`` — per (batter, game) Decision Quality+."""
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    t = time.time()
    df = _load(con)
    feat = STUFF_NUM + CAT
    complete = df[feat].notna().all(axis=1).to_numpy()

    rv_swing = _fit_rv(df, complete & df["is_swing"].to_numpy())
    rv_take = _fit_rv(df, complete & (~df["is_swing"]).to_numpy())
    ev_swing = np.full(len(df), np.nan)
    ev_take = np.full(len(df), np.nan)
    ev_swing[complete] = rv_swing.predict(df.loc[complete, feat])
    ev_take[complete] = rv_take.predict(df.loc[complete, feat])

    # decision value = EV(chosen) - EV(counterfactual); positive = better choice
    swung = df["is_swing"].to_numpy()
    dv = np.where(swung, ev_swing - ev_take, ev_take - ev_swing)
    df["dv"] = dv
    ooz = ~df["in_zone"].to_numpy()
    iz = df["in_zone"].to_numpy()
    cls = df["pitch_type"].astype(str)
    # masked decision-value columns (NaN where the split doesn't apply -> skipped in mean)
    df["dv_all"] = dv
    df["dv_ooz"] = np.where(ooz, dv, np.nan)
    df["dv_iz"] = np.where(iz, dv, np.nan)
    df["dv_2k"] = np.where(df["strikes"].to_numpy() == 2, dv, np.nan)
    df["dv_fb"] = np.where(cls.isin(FB).to_numpy(), dv, np.nan)
    df["dv_bb"] = np.where(cls.isin(BB).to_numpy(), dv, np.nan)
    df["dv_os"] = np.where(cls.isin(OS).to_numpy(), dv, np.nan)
    df["dv_take"] = np.where(~swung, dv, np.nan)
    # rate helpers
    df["_swing"] = swung.astype(float)
    df["_ooz_swing"] = (ooz & swung).astype(float)
    df["_iz_swing"] = (iz & swung).astype(float)
    df["_ooz"] = ooz.astype(float)
    df["_iz"] = iz.astype(float)

    g = df.groupby(["batter_id", "game_pk"], observed=True)
    agg = g.agg(
        game_date=("game_date", "first"), season=("season", "first"),
        n_decisions=("dv", "size"),
        **{r: (r, "mean") for r in SCORE_COLS},
        swings=("_swing", "sum"), ooz_swings=("_ooz_swing", "sum"),
        iz_swings=("_iz_swing", "sum"), ooz=("_ooz", "sum"), iz=("_iz", "sum"),
    ).reset_index()
    agg["swing_rate"] = (agg["swings"] / agg["n_decisions"]).round(4)
    agg["chase_rate"] = (agg["ooz_swings"] / agg["ooz"].replace(0, np.nan)).round(4)
    agg["zswing_rate"] = (agg["iz_swings"] / agg["iz"].replace(0, np.nan)).round(4)
    # scale each raw aggregate to the 100/10 plus scale
    for raw, out in SCORE_COLS.items():
        agg[out] = _scale(agg[raw])
    out_cols = (["batter_id", "game_pk", "game_date", "season"]
                + list(SCORE_COLS.values())
                + ["swing_rate", "chase_rate", "zswing_rate", "n_decisions"])
    con.register("_sd", agg[out_cols])
    con.execute("""
        CREATE OR REPLACE TABLE gold.swing_decision_game AS
        SELECT * REPLACE (CAST(game_date AS DATE) AS game_date,
                          CAST(season AS SMALLINT) AS season)
        FROM _sd ORDER BY batter_id, season, game_date, game_pk
    """)
    con.unregister("_sd")
    n = con.execute("SELECT count(*) FROM gold.swing_decision_game").fetchone()[0]
    record_build(con, "gold", "gold.swing_decision_game")
    print(f"  gold.swing_decision_game        {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


# ---------------------------------------------------------------------------
# Step 4 — rolling (lag=1) over the batter's prior games
# ---------------------------------------------------------------------------
def _rolling_cols() -> str:
    parts = []
    for m in ROLL_METRICS:
        for w in ROLL_GAMES:
            parts.append(f"round(avg({m}) OVER w_r{w}, 1) AS rolling_{m}_{w}")
        parts.append(f"round(avg({m}) OVER w_season, 1) AS rolling_{m}_season")
        parts.append(f"round(avg({m}) OVER w_career, 1) AS rolling_{m}_career")
    return ",\n               ".join(parts)


def build_swing_decision_rolling(con) -> int:
    """Materialise ``gold.swing_decision_rolling`` — leakage-safe per-game hitter form."""
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    t = time.time()
    win = ",\n            ".join(
        [f"w_r{w} AS (PARTITION BY batter_id, season ORDER BY game_date, game_pk "
         f"ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING)" for w in ROLL_GAMES]
        + ["w_season AS (PARTITION BY batter_id, season ORDER BY game_date, game_pk "
           "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)",
           "w_career AS (PARTITION BY batter_id ORDER BY season, game_date, game_pk "
           "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)"]
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE gold.swing_decision_rolling AS
        SELECT batter_id, game_pk, game_date, season,
               {_rolling_cols()}
        FROM gold.swing_decision_game
        WINDOW {win}
        ORDER BY batter_id, season, game_date, game_pk
    """)
    n = con.execute("SELECT count(*) FROM gold.swing_decision_rolling").fetchone()[0]
    record_build(con, "gold", "gold.swing_decision_rolling")
    print(f"  gold.swing_decision_rolling     {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


# ---------------------------------------------------------------------------
# Step 5 — lineup aggregate (batting-order PA-weighted), model-ready
# ---------------------------------------------------------------------------
# Windows surfaced at the lineup level (season + a short-form window).
LINEUP_METRICS = ["rolling_decision_quality_plus_season", "rolling_decision_quality_plus_10",
                  "rolling_decision_quality_plus_45",
                  "rolling_chase_decision_plus_season", "rolling_chase_decision_plus_45",
                  "rolling_two_strike_decision_plus_season", "rolling_two_strike_decision_plus_45",
                  "rolling_take_quality_plus_season", "rolling_take_quality_plus_45"]

# Minimum hitters that must actually carry a rolling value before a lineup
# aggregate is trustworthy. A PA-weighted mean over 4 of 9 hitters still returns a
# number, and without this guard it reaches the model looking exactly as reliable
# as a full lineup. Same discipline as ``player_features.MIN_BP_IP``: below the
# floor the value is NULL — an honest "not enough data" the model median-fills —
# rather than a confident average of a third of a lineup. 7 of 9 covers ~78% of a
# side's plate appearances; below that the order is too incomplete to weight.
MIN_LINEUP_HITTERS = 7


def build_swing_decision_lineup(con) -> int:
    """Materialise ``gold.swing_decision_lineup`` — PA-weighted lineup Decision Quality+.

    Joins each game's actual 9 hitters (``silver.lineup_actual``) to their as-of
    (lag=1) rolling Decision Quality+ and takes the batting-order-PA-weighted mean
    per side. Lineup identity is known pre-game (posted lineup cards); the hitters'
    stats are lag=1, so this is leakage-safe — the same contract as
    ``platinum.lineup_features``.

    Two robustness rules:

    * **LEFT JOIN from the lineup**, so every posted side produces a row even when
      no hitter has a rolling value (e.g. a game with no Statcast tracking). A
      missing *row* and a missing *value* are different events; only the latter is
      true here, and collapsing them silently dropped a side.
    * **Thin-lineup guard** (``MIN_LINEUP_HITTERS``): each metric is NULL unless at
      least that many hitters contributed to it, counted per metric since coverage
      differs between windows (a season-to-date value exists earlier than a 45-game
      one). ``n_hitters`` is retained so the thinness is inspectable.
    """
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    t = time.time()
    pa_case = "CASE la.batting_order " + " ".join(
        f"WHEN {slot} THEN {w}" for slot, w in SLOT_PA_WEIGHTS.items()) + " ELSE 4.0 END"
    metric_cols = ", ".join(f"r.{m}" for m in LINEUP_METRICS)
    wmean = ",\n               ".join(
        f"CASE WHEN count({m}) >= {MIN_LINEUP_HITTERS} THEN "
        f"round(sum({m}*w) FILTER (WHERE {m} IS NOT NULL) "
        f"/ NULLIF(sum(w) FILTER (WHERE {m} IS NOT NULL), 0), 1) END AS lineup_{m[len('rolling_'):]}"
        for m in LINEUP_METRICS)
    con.execute(f"""
        CREATE OR REPLACE TABLE gold.swing_decision_lineup AS
        WITH j AS (
            -- LEFT JOIN: a posted side always yields rows, even with no hitter stats.
            -- Only la.season is carried (r.* would shadow it with a NULL on misses).
            SELECT la.game_pk, la.is_home, la.season AS season, {pa_case} AS w,
                   r.batter_id, {metric_cols}
            FROM silver.lineup_actual la
            LEFT JOIN gold.swing_decision_rolling r
              ON r.batter_id = la.mlbam_id AND r.game_pk = la.game_pk
        )
        SELECT game_pk, is_home, CAST(any_value(season) AS SMALLINT) AS season,
               count(batter_id) AS n_hitters,   -- hitters that actually carried stats
               {wmean}
        FROM j GROUP BY game_pk, is_home
        ORDER BY game_pk, is_home
    """)
    n = con.execute("SELECT count(*) FROM gold.swing_decision_lineup").fetchone()[0]
    record_build(con, "gold", "gold.swing_decision_lineup")
    print(f"  gold.swing_decision_lineup      {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


# ---------------------------------------------------------------------------
# Data-quality + benchmark
# ---------------------------------------------------------------------------
def dq(con) -> dict:
    def one(sql):
        return con.execute(sql).fetchone()[0]
    return {
        "game_rows": one("SELECT count(*) FROM gold.swing_decision_game"),
        "roll_rows": one("SELECT count(*) FROM gold.swing_decision_rolling"),
        "lineup_rows": one("SELECT count(*) FROM gold.swing_decision_lineup"),
        "batters": one("SELECT count(DISTINCT batter_id) FROM gold.swing_decision_game"),
        "dup_game": one("SELECT count(*) FROM (SELECT batter_id, game_pk "
                        "FROM gold.swing_decision_game GROUP BY 1,2 HAVING count(*)>1)"),
        "dup_roll": one("SELECT count(*) FROM (SELECT batter_id, game_pk "
                        "FROM gold.swing_decision_rolling GROUP BY 1,2 HAVING count(*)>1)"),
        "first_game_not_null": one("""
            SELECT count(*) FROM (
                SELECT rolling_decision_quality_plus_career, row_number() OVER (
                    PARTITION BY batter_id ORDER BY season, game_date, game_pk) rn
                FROM gold.swing_decision_rolling
            ) WHERE rn=1 AND rolling_decision_quality_plus_career IS NOT NULL"""),
        "season_reset_broken": one("""
            SELECT count(*) FROM (
                SELECT rolling_decision_quality_plus_season s,
                       rolling_decision_quality_plus_career c,
                       row_number() OVER (PARTITION BY batter_id, season
                           ORDER BY game_date, game_pk) rn_s,
                       row_number() OVER (PARTITION BY batter_id
                           ORDER BY season, game_date, game_pk) rn_c
                FROM gold.swing_decision_rolling
            ) WHERE rn_s=1 AND rn_c>1 AND (s IS NOT NULL OR c IS NULL)"""),
        "mean_sd_plus": round(one(
            "SELECT avg(decision_quality_plus) FROM gold.swing_decision_game"), 1),
        "lineup_two_sided": one("SELECT count(*) FROM (SELECT game_pk FROM "
                                "gold.swing_decision_lineup GROUP BY 1 HAVING count(*)=2)"),
        # every game must have BOTH sides (LEFT JOIN guarantees it)
        "lineup_sides_not_2": one("SELECT count(*) FROM (SELECT game_pk FROM "
                                  "gold.swing_decision_lineup GROUP BY 1 HAVING count(*)<>2)"),
        # thin-lineup guard: no aggregate may survive below MIN_LINEUP_HITTERS
        "thin_lineup_unguarded": one(
            f"SELECT count(*) FROM gold.swing_decision_lineup "
            f"WHERE n_hitters < {MIN_LINEUP_HITTERS} "
            f"AND lineup_decision_quality_plus_season IS NOT NULL"),
        "lineups_below_floor": one(
            f"SELECT count(*) FROM gold.swing_decision_lineup "
            f"WHERE n_hitters < {MIN_LINEUP_HITTERS}"),
    }


def benchmark(con) -> dict:
    """Does Decision Quality+ track hitter quality, and is it new vs wOBA?"""
    def corr(a, tbl, col, key="mlbam_id"):
        return round(con.execute(f"""
            SELECT corr(r.{a}, p.{col}) FROM gold.swing_decision_rolling r
            JOIN {tbl} p ON r.batter_id=p.{key} AND r.game_pk=p.game_pk
            WHERE r.{a} IS NOT NULL AND p.{col} IS NOT NULL""").fetchone()[0], 3)
    m = "rolling_decision_quality_plus_season"
    return {
        # tracks hitter quality (validation)
        "sd_vs_woba":  corr(m, "gold.batter_game_stats", "woba_std"),
        "sd_vs_xwoba": corr(m, "gold.batter_game_stats", "xwoba_std"),
        "sd_vs_kpct":  corr(m, "gold.batter_game_stats", "k_pct_std"),
        "sd_vs_bbpct": corr(m, "gold.batter_game_stats", "bb_pct_std"),
        # redundancy check: how much is SD+ NOT already captured by wOBA?
        # (1 - r^2 with wOBA = share of SD+ variance orthogonal to wOBA)
        "sd_orthogonal_to_woba_pct": round(100 * (1 - corr(m, "gold.batter_game_stats", "woba_std")**2), 1),
        "chase_plus_vs_chaserate": round(con.execute("""
            SELECT corr(rolling_chase_decision_plus_season, chase_rate)
            FROM gold.swing_decision_rolling r JOIN gold.swing_decision_game g USING (batter_id, game_pk)
            WHERE rolling_chase_decision_plus_season IS NOT NULL""").fetchone()[0], 3),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build() -> None:
    con = connect()
    try:
        print("Swing Decision+ (decision quality)")
        build_swing_decision_game(con)
        build_swing_decision_rolling(con)
        build_swing_decision_lineup(con)
        report = dq(con)
        print("  dq:", report)
        for k in ("dup_game", "dup_roll", "first_game_not_null", "season_reset_broken",
                  "lineup_sides_not_2", "thin_lineup_unguarded"):
            assert report[k] == 0, f"swing_decision DQ failure: {k} = {report[k]}"
        assert 95 <= report["mean_sd_plus"] <= 105, report["mean_sd_plus"]
        print("  benchmark:", benchmark(con))
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Swing Decision+ tables")
    ap.add_argument("--check", action="store_true", help="DQ report, no writes")
    ap.add_argument("--benchmark", action="store_true", help="benchmark only, no writes")
    args = ap.parse_args(argv)
    if args.check or args.benchmark:
        con = connect(read_only=True)
        try:
            if args.check:
                print("dq:", dq(con))
            print("benchmark:", benchmark(con))
        finally:
            con.close()
        return 0
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
