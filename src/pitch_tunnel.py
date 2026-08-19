"""Pitch tunneling — how well a starter disguises pitch types until late in flight.

Tunneling rewards pitches that look identical out of the hand and at the hitter's
commit point, then diverge late. This module builds a pitcher-level tunneling
feature from the Statcast 9-parameter trajectory model — no external data, all in
DuckDB — in three steps:

  1. Reconstruct trajectories.   Statcast gives each pitch a constant-acceleration
     fit: release point + velocity (``vx0/vy0/vz0``) and acceleration (``ax/ay/az``)
     referenced at y = 50 ft. From those we solve, in closed form, the pitch's x/z
     position at any distance from the plate (the Alan Nathan / Baseball Prospectus
     method). We evaluate it at the **commit point** (23.8 ft from the plate — where
     the hitter must decide, ~170 ms of flight left) and read the **release** and
     **plate** positions from measured columns.

  2. Average pitch-shape pairs.   Per (pitcher, game, pitch_type) we average the
     trajectory, then pair the game's primary fastball (the most-thrown of FF/SI/FC)
     against every other pitch type with enough pitches. For each pair:
       * release_dist  — 3D-ish separation of release points (small = disguised)
       * commit_dist   — separation at the 23.8 ft commit point (small = tunneled)
       * late_break    — extra separation from commit point to the plate (large = late)
     The pair's raw tunnel quality is ``late_break / (release_dist + commit_dist)`` —
     big late break relative to how distinguishable the pitches were early. This is
     the *average-shape* formulation (stable, usage-robust), not BP's noisier
     consecutive-sequence version.

  3. Score & roll.   Raw quality is z-scaled to **0–100 (50 = league average,
     ~100 = elite)** per column, usage-weighted into an overall/weighted score, and
     split into the named fastball pairs (slider/change/curve/splitter). Then rolled
     as-of (lag=1) over the starter's last 3/5/10 starts, season-to-date, and career.

Two gold tables:
  gold.pitch_tunnel_game     one row per (starter, game STARTED): scaled scores,
                             components, best/worst pair, pitch counts.
  gold.pitch_tunnel_rolling  one row per (starter, game): the tunneling form the
                             starter brings *into* the game (leakage-safe, lag=1).

Leakage discipline matches ``pitch_plus`` / ``player_features``: the score is a
physics descriptor (it never sees the win label); the win-prediction boundary is
the lag=1 rolling, asserted by ``tests/test_pitch_tunnel.py``.

CLI
---
    python -m src.pitch_tunnel              # build both tables
    python -m src.pitch_tunnel --check      # DQ + benchmark report, no writes
    python -m src.pitch_tunnel --benchmark  # correlations vs Stuff+/CSW/xwOBA
"""
from __future__ import annotations

import argparse
import sys
import time

from src.warehouse import connect, record_build

# --- physics constants ----------------------------------------------------
REF_Y = 50.0            # y-plane (ft from plate) the 9-parameter fit is referenced to
COMMIT_Y = 23.8         # hitter commit / "tunnel" point (Baseball Prospectus)
PLATE_Y = 1.417         # front of home plate (17 in), where plate_x/plate_z are measured
MIN_PAIR_PITCHES = 3    # min pitches of a type in a game before it can form a pair
EPS = 0.10              # ft, stabilises the release+commit denominator

# Pitch-type roles. Anchor = the game's primary fastball; the rest are "secondaries"
# paired against it. Groups drive the named fb_* features (overlaps resolved: FS is a
# splitter, CH a change, ST/SV sliders, KC a curve).
ANCHORS = ("FF", "SI", "FC")
GROUPS = {  # secondary pitch_type -> named-feature group
    "SL": "slider", "ST": "slider", "SV": "slider",
    "CH": "change",
    "CU": "curve", "KC": "curve",
    "FS": "splitter",
}

# Scaled score columns (raw expr -> output name); all raws are oriented higher = better.
SCORE_COLS = {
    "overall_raw": "overall_tunnel_score",
    "weighted_raw": "weighted_tunnel_score",
    "slider_raw": "fb_slider_tunnel",
    "change_raw": "fb_change_tunnel",
    "curve_raw": "fb_curve_tunnel",
    "splitter_raw": "fb_splitter_tunnel",
    "relsim_raw": "release_similarity",
    "trajsim_raw": "trajectory_similarity",
    "latebreak_raw": "late_break_score",
    "best_raw": "best_tunnel_score",
    "worst_raw": "worst_tunnel_score",
}
# Which scaled scores get rolled into per-start form (subset feeding the model).
ROLL_METRICS = [
    "overall_tunnel_score", "weighted_tunnel_score",
    "fb_slider_tunnel", "fb_change_tunnel", "fb_curve_tunnel", "fb_splitter_tunnel",
    "release_similarity", "trajectory_similarity", "late_break_score",
]
ROLL_STARTS = (3, 5, 10)


def _in(vals) -> str:
    return "(" + ", ".join(f"'{v}'" for v in vals) + ")"


def _recon_xz(p: str) -> tuple[str, str]:
    """Return (x, z) SQL expressions at COMMIT_Y for an averaged shape aliased ``p``.

    Solves the constant-acceleration flight backward from the 9-parameter reference
    plane (y=50) to release to recover the position there, then forward to the
    commit point. ``GREATEST(...,0)`` guards the sqrt against fit noise.
    """
    ay, vy0 = f"{p}.ay", f"{p}.vy0"
    # time from y=50 to release point (small negative) and to the commit point
    t_rel = (f"(-{vy0} - sqrt(GREATEST({vy0}*{vy0} - 2*{ay}*({REF_Y}-{p}.ry), 0))) / {ay}")
    t_c = (f"(-{vy0} - sqrt(GREATEST({vy0}*{vy0} - 2*{ay}*({REF_Y}-{COMMIT_Y}), 0))) / {ay}")
    # position at y=50 recovered from the measured release point
    x0 = f"({p}.rx - ({p}.vx0*({t_rel}) + 0.5*{p}.ax*({t_rel})*({t_rel})))"
    z0 = f"({p}.rz - ({p}.vz0*({t_rel}) + 0.5*{p}.az*({t_rel})*({t_rel})))"
    xc = f"({x0} + {p}.vx0*({t_c}) + 0.5*{p}.ax*({t_c})*({t_c}))"
    zc = f"({z0} + {p}.vz0*({t_c}) + 0.5*{p}.az*({t_c})*({t_c}))"
    return xc, zc


def _shape_cte() -> str:
    """Per (pitcher, game, pitch_type) averaged trajectory + reconstructed commit x/z."""
    return f"""
        raw_shape AS (
            SELECT pitcher, game_pk, game_year AS season, pitch_type,
                   count(*) AS n,
                   avg(release_pos_x) AS rx, avg(release_pos_y) AS ry, avg(release_pos_z) AS rz,
                   avg(vx0) AS vx0, avg(vy0) AS vy0, avg(vz0) AS vz0,
                   avg(ax)  AS ax,  avg(ay)  AS ay,  avg(az)  AS az,
                   avg(plate_x) AS plate_x, avg(plate_z) AS plate_z
            FROM silver.pitches
            WHERE pitch_type IS NOT NULL AND vy0 IS NOT NULL AND ay IS NOT NULL
              AND release_pos_x IS NOT NULL AND plate_x IS NOT NULL
            GROUP BY pitcher, game_pk, game_year, pitch_type
        ),
        shape AS (
            SELECT s.*, {_recon_xz('s')[0]} AS xc, {_recon_xz('s')[1]} AS zc
            FROM raw_shape s
        )
    """


def build_pitch_tunnel_game(con) -> int:
    """Materialise ``gold.pitch_tunnel_game`` — per-start scaled tunneling scores."""
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    t = time.time()

    grp_case = " ".join(f"WHEN p.sec_type IN {_in([k for k,v in GROUPS.items() if v==g])} THEN '{g}'"
                        for g in ("slider", "change", "curve", "splitter"))
    # per-game raw metrics, then a stats CTE to z-scale each to 50/15
    scale_stats = ", ".join(
        f"avg({r}) AS {r}_m, stddev_samp({r}) AS {r}_s" for r in SCORE_COLS)
    scale_select = ",\n            ".join(
        f"round(LEAST(100, GREATEST(0, 50 + 15*({r} - st.{r}_m)/NULLIF(st.{r}_s,0))), 1) AS {out}"
        for r, out in SCORE_COLS.items())

    con.execute(f"""
        CREATE OR REPLACE TABLE gold.pitch_tunnel_game AS
        WITH {_shape_cte()},
        anchor AS (   -- the game's primary fastball (most-thrown of FF/SI/FC)
            SELECT pitcher, game_pk, pitch_type AS anchor_type FROM (
                SELECT pitcher, game_pk, pitch_type,
                       row_number() OVER (PARTITION BY pitcher, game_pk ORDER BY n DESC) rn
                FROM shape WHERE pitch_type IN {_in(ANCHORS)}
            ) WHERE rn = 1
        ),
        pairs AS (   -- primary fastball vs each other pitch type
            SELECT a.pitcher, a.game_pk, a.season,
                   b.pitch_type AS sec_type, (a.n + b.n) AS w,
                   sqrt((a.rx-b.rx)*(a.rx-b.rx) + (a.rz-b.rz)*(a.rz-b.rz)) AS release_dist,
                   sqrt((a.xc-b.xc)*(a.xc-b.xc) + (a.zc-b.zc)*(a.zc-b.zc)) AS commit_dist,
                   sqrt((a.plate_x-b.plate_x)*(a.plate_x-b.plate_x)
                        + (a.plate_z-b.plate_z)*(a.plate_z-b.plate_z)) AS plate_dist
            FROM shape a
            JOIN anchor an ON a.pitcher=an.pitcher AND a.game_pk=an.game_pk
                          AND a.pitch_type=an.anchor_type
            JOIN shape b  ON b.pitcher=a.pitcher AND b.game_pk=a.game_pk
                          AND b.pitch_type <> a.pitch_type
            WHERE a.n >= {MIN_PAIR_PITCHES} AND b.n >= {MIN_PAIR_PITCHES}
        ),
        pair_scored AS (
            SELECT p.*,
                   (plate_dist - commit_dist) AS late_break,
                   (plate_dist - commit_dist) / (release_dist + commit_dist + {EPS}) AS ratio,
                   CASE {grp_case} ELSE 'other' END AS grp
            FROM pairs p
        ),
        per_game AS (
            SELECT pitcher AS pitcher_id, game_pk,
                   avg(ratio)                          AS overall_raw,
                   sum(ratio*w) / NULLIF(sum(w),0)     AS weighted_raw,
                   avg(ratio) FILTER (WHERE grp='slider')   AS slider_raw,
                   avg(ratio) FILTER (WHERE grp='change')   AS change_raw,
                   avg(ratio) FILTER (WHERE grp='curve')    AS curve_raw,
                   avg(ratio) FILTER (WHERE grp='splitter') AS splitter_raw,
                   -avg(release_dist)                  AS relsim_raw,   -- higher = more similar
                   -avg(commit_dist)                   AS trajsim_raw,  -- higher = more tunneled
                   avg(late_break)                     AS latebreak_raw,
                   max(ratio)                          AS best_raw,
                   min(ratio)                          AS worst_raw,
                   arg_max(sec_type, ratio)            AS best_pair,
                   arg_min(sec_type, ratio)            AS worst_pair,
                   count(*)                            AS n_pairs
            FROM pair_scored GROUP BY pitcher, game_pk
        ),
        totals AS (SELECT pitcher, game_pk, sum(n) AS n_pitches FROM shape GROUP BY 1,2),
        starts AS (   -- authoritative starter identity (excludes relief)
            SELECT g.game_pk, g.local_date AS game_date, CAST(g.season AS SMALLINT) AS season,
                   TRUE AS is_home, b.homeSP_ID AS pitcher_id
            FROM silver.game_boxscore b JOIN silver.games g USING (game_pk)
            WHERE b.homeSP_ID IS NOT NULL
            UNION ALL
            SELECT g.game_pk, g.local_date, CAST(g.season AS SMALLINT), FALSE, b.awaySP_ID
            FROM silver.game_boxscore b JOIN silver.games g USING (game_pk)
            WHERE b.awaySP_ID IS NOT NULL
        ),
        joined AS (
            SELECT s.pitcher_id, s.game_pk, CAST(s.game_date AS DATE) AS game_date,
                   s.season, s.is_home, pg.*, t.n_pitches
            FROM starts s
            JOIN per_game pg ON pg.pitcher_id = s.pitcher_id AND pg.game_pk = s.game_pk
            JOIN totals t   ON t.pitcher = s.pitcher_id AND t.game_pk = s.game_pk
        ),
        st AS (SELECT {scale_stats} FROM joined)
        SELECT j.pitcher_id, j.game_pk, j.game_date, j.season, j.is_home,
            {scale_select},
            j.best_pair, j.worst_pair, j.n_pairs, j.n_pitches,
            round(100*percent_rank() OVER (ORDER BY j.overall_raw), 1)  AS overall_tunnel_pctl,
            round(100*percent_rank() OVER (ORDER BY j.weighted_raw), 1) AS weighted_tunnel_pctl
        FROM joined j CROSS JOIN st
        ORDER BY j.pitcher_id, j.season, j.game_date, j.game_pk
    """)
    n = con.execute("SELECT count(*) FROM gold.pitch_tunnel_game").fetchone()[0]
    record_build(con, "gold", "gold.pitch_tunnel_game")
    print(f"  gold.pitch_tunnel_game          {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


def _rolling_cols() -> str:
    parts = []
    for m in ROLL_METRICS:
        for w in ROLL_STARTS:
            parts.append(f"round(avg({m}) OVER w_r{w}, 1) AS rolling_{m}_{w}")
        parts.append(f"round(avg({m}) OVER w_season, 1) AS rolling_{m}_season")
        parts.append(f"round(avg({m}) OVER w_career, 1) AS rolling_{m}_career")
    return ",\n               ".join(parts)


def build_pitch_tunnel_rolling(con) -> int:
    """Materialise ``gold.pitch_tunnel_rolling`` — leakage-safe per-start form.

    Rolling means over the starter's PRIOR starts (last 3/5/10 + season-to-date,
    reset each season; career spans seasons). Every frame ends at ``1 PRECEDING``,
    so the current start never enters its own feature and a first start is NULL.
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
        CREATE OR REPLACE TABLE gold.pitch_tunnel_rolling AS
        SELECT pitcher_id, game_pk, game_date, season, is_home,
               {_rolling_cols()}
        FROM gold.pitch_tunnel_game
        WINDOW {win}
        ORDER BY pitcher_id, season, game_date, game_pk
    """)
    n = con.execute("SELECT count(*) FROM gold.pitch_tunnel_rolling").fetchone()[0]
    record_build(con, "gold", "gold.pitch_tunnel_rolling")
    print(f"  gold.pitch_tunnel_rolling       {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


# ---------------------------------------------------------------------------
# Data-quality + benchmark
# ---------------------------------------------------------------------------
def dq(con) -> dict:
    def one(sql):
        return con.execute(sql).fetchone()[0]
    return {
        "game_rows": one("SELECT count(*) FROM gold.pitch_tunnel_game"),
        "roll_rows": one("SELECT count(*) FROM gold.pitch_tunnel_rolling"),
        "pitchers": one("SELECT count(DISTINCT pitcher_id) FROM gold.pitch_tunnel_game"),
        "dup_game": one("SELECT count(*) FROM (SELECT pitcher_id, game_pk "
                        "FROM gold.pitch_tunnel_game GROUP BY 1,2 HAVING count(*)>1)"),
        "dup_roll": one("SELECT count(*) FROM (SELECT pitcher_id, game_pk "
                        "FROM gold.pitch_tunnel_rolling GROUP BY 1,2 HAVING count(*)>1)"),
        "first_start_not_null": one("""
            SELECT count(*) FROM (
                SELECT rolling_overall_tunnel_score_career, row_number() OVER (
                    PARTITION BY pitcher_id ORDER BY season, game_date, game_pk) rn
                FROM gold.pitch_tunnel_rolling
            ) WHERE rn=1 AND rolling_overall_tunnel_score_career IS NOT NULL"""),
        "season_reset_broken": one("""
            SELECT count(*) FROM (
                SELECT rolling_overall_tunnel_score_season AS s,
                       rolling_overall_tunnel_score_career  AS c,
                       row_number() OVER (PARTITION BY pitcher_id, season
                           ORDER BY game_date, game_pk) rn_s,
                       row_number() OVER (PARTITION BY pitcher_id
                           ORDER BY season, game_date, game_pk) rn_c
                FROM gold.pitch_tunnel_rolling
            ) WHERE rn_s=1 AND rn_c>1 AND (s IS NOT NULL OR c IS NULL)"""),
        "mean_overall": round(one("SELECT avg(overall_tunnel_score) FROM gold.pitch_tunnel_game"), 1),
        "score_out_of_range": one(
            "SELECT count(*) FROM gold.pitch_tunnel_game "
            "WHERE overall_tunnel_score < 0 OR overall_tunnel_score > 100"),
    }


def benchmark(con) -> dict:
    """Correlate rolling season tunneling with independently-built skill metrics."""
    def corr(expr_a, tbl_b, col_b, key_b="mlbam_id"):
        return round(con.execute(f"""
            SELECT corr(r.{expr_a}, p.{col_b})
            FROM gold.pitch_tunnel_rolling r JOIN {tbl_b} p
              ON r.pitcher_id = p.{key_b} AND r.game_pk = p.game_pk
            WHERE r.{expr_a} IS NOT NULL AND p.{col_b} IS NOT NULL""").fetchone()[0], 3)
    m = "rolling_overall_tunnel_score_season"
    w = "rolling_weighted_tunnel_score_season"
    return {
        "overall_vs_csw":      corr(m, "gold.pitcher_game_stats", "csw_pct_std"),
        "overall_vs_kpct":     corr(m, "gold.pitcher_game_stats", "k_pct_std"),
        "overall_vs_xwoba":    corr(m, "gold.pitcher_game_stats", "xwoba_allowed_std"),
        "weighted_vs_csw":     corr(w, "gold.pitcher_game_stats", "csw_pct_std"),
        "weighted_vs_xwoba":   corr(w, "gold.pitcher_game_stats", "xwoba_allowed_std"),
        "overall_vs_stuffplus": corr(m, "gold.pitcher_rolling_plus_metrics",
                                     "rolling_stuff_plus_season", key_b="pitcher_id"),
        "overall_vs_locplus":   corr(m, "gold.pitcher_rolling_plus_metrics",
                                     "rolling_location_plus_season", key_b="pitcher_id"),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build() -> None:
    con = connect()
    try:
        print("Pitch tunneling")
        build_pitch_tunnel_game(con)
        build_pitch_tunnel_rolling(con)
        report = dq(con)
        print("  dq:", report)
        for k in ("dup_game", "dup_roll", "first_start_not_null",
                  "season_reset_broken", "score_out_of_range"):
            assert report[k] == 0, f"pitch_tunnel DQ failure: {k} = {report[k]}"
        assert 45 <= report["mean_overall"] <= 55, report["mean_overall"]
        print("  benchmark (corr vs skill metrics):", benchmark(con))
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build pitch-tunneling tables")
    ap.add_argument("--check", action="store_true", help="DQ + benchmark, no writes")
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
