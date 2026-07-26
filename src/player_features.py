"""Player feature tables (Phase 2 of the lineup redesign).

Builds the leakage-safe **per-(player, game)** gold facts every lineup feature is
assembled from:

  gold.batter_game_stats    one row per (mlbam_id, game_pk): the hitter's form
                            entering that game — season-to-date, rolling 15/30,
                            career prior, platoon vs L/R, and empirical-Bayes
                            shrunk wOBA/xwOBA.
  gold.pitcher_game_stats   the same idea for pitchers (per appearance).

Leakage discipline (the whole point of the ``as-of`` grain): every rolling/
cumulative column uses a window frame ``ROWS BETWEEN … AND 1 PRECEDING`` — the
current game is **never** in its own feature. This is the player-grain analog of
``functions.add_team_rolling_average_with_lag`` (lag=1) and is asserted by
``tests/test_leakage.py``.

Small-sample robustness: raw rate columns (``woba_std`` …) are NULL until the
player has prior games — an honest "no data". The ``*_eb`` columns are the ones
the model should consume: a **hierarchical** empirical-Bayes shrinkage — the
season-to-date sample is shrunk toward the player's own CAREER rate, which is
itself shrunk toward that season's FanGraphs league wOBA (``LEAGUE_CONSTANTS``).
So a veteran's season opener falls back to his career true-talent (not league
average), a rookie's to league, and both are **always populated**. FIP/xFIP use
the season-correct cFIP constant. The paired ``*_pa`` sample-size columns let the
model discount thin splits itself.

CLI
---
    python -m src.player_features                 # build both tables
    python -m src.player_features --table batter  # just one
    python -m src.player_features --check          # DQ report, no writes
"""
from __future__ import annotations

import argparse
import sys
import time

from src.warehouse import connect, record_build

# Statcast constants (mirrors data_pipeline.py).
BARREL_CODE = 6          # launch_speed_angle code for a barrel
HARD_HIT_MPH = 95        # exit velocity threshold for a "hard-hit" ball

# League priors + stabilization points for empirical-Bayes shrinkage. League rates
# are deliberately fixed constants (not data-snooped per game) — wOBA/xwOBA sit at
# ~.315–.320 every season, so a constant prior is defensible and leakage-free.
LG_WOBA = 0.317
LG_XWOBA = 0.317
K_WOBA = 200             # PA to stabilize wOBA
K_XWOBA = 150            # xwOBA stabilizes faster than wOBA
K_PLATOON = 100          # PA to stabilize a platoon split (toward the player's own overall)

# Pitcher-side priors.
LG_XWOBA_ALLOWED = 0.317
LG_K_PCT = 0.22
LG_BB_PCT = 0.08
K_KPCT = 70              # batters faced to stabilize K%
K_BBPCT = 170            # batters faced to stabilize BB%
FIP_CONSTANT = 3.15      # fallback cFIP for seasons absent from LEAGUE_CONSTANTS
LG_HR_FB = 0.103         # league HR/FB for xFIP
MIN_BP_IP = 10           # min rolling bullpen innings before a rate is trustworthy

# Trials to shrink a player's CAREER rate toward the season's league mean before
# it becomes the prior for the season-to-date estimate (hierarchical EB).
K_CAREER = 200

# FanGraphs "guts" season constants: league wOBA (the empirical-Bayes shrinkage
# target) and cFIP (the FIP additive constant). The wOBA linear weights are NOT
# needed here — Statcast's per-PA woba_value is used directly — only the league
# mean (prior) and the season-correct cFIP. Extend as new seasons are added.
LEAGUE_CONSTANTS = {  # season: (league_wOBA, cFIP)
    2015: (0.313, 3.134), 2016: (0.318, 3.147), 2017: (0.321, 3.158),
    2018: (0.315, 3.160), 2019: (0.320, 3.214), 2020: (0.320, 3.191),
    2021: (0.314, 3.170), 2022: (0.310, 3.112), 2023: (0.318, 3.255),
    2024: (0.310, 3.166), 2025: (0.313, 3.135), 2026: (0.317, 3.105),
}


def _lg_cte() -> str:
    """A `lg(season, lg_woba, cfip)` VALUES CTE from LEAGUE_CONSTANTS."""
    vals = ", ".join(f"({s}, {w}, {c})" for s, (w, c) in sorted(LEAGUE_CONSTANTS.items()))
    return f"lg(season, lg_woba, cfip) AS (VALUES {vals})"


# ---------------------------------------------------------------------------
# Batters
# ---------------------------------------------------------------------------
def build_batter_game_stats(con) -> int:
    """Materialise ``gold.batter_game_stats`` from ``silver.pitches``.

    Grain: one row per (mlbam_id, game_pk) for every game a player recorded a
    plate appearance in. All features are computed as-of the day *before* the
    game (lag=1). Season-to-date/rolling windows reset each season (so the missing
    2020 season and prior-year form never leak in); the career window spans
    seasons on purpose — it is the shrinkage prior.
    """
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    t = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE gold.batter_game_stats AS
        WITH {_lg_cte()},
        game_agg AS (
            -- per (batter, game) counting stats over PA-ending events (woba_denom>0);
            -- balls in play (type='X') are a subset, so barrel/hard-hit come free here.
            SELECT batter AS mlbam_id, game_pk, game_date, game_year AS season,
                   count(*)                                                   AS pa,
                   count(*) FILTER (WHERE events NOT IN ('walk','hit_by_pitch','sac_fly',
                                    'sac_fly_double_play','catcher_interf'))  AS ab,
                   count(*) FILTER (WHERE events='single')                    AS singles,
                   count(*) FILTER (WHERE events='double')                    AS doubles,
                   count(*) FILTER (WHERE events='triple')                    AS triples,
                   count(*) FILTER (WHERE events='home_run')                  AS hr,
                   count(*) FILTER (WHERE events='walk')                      AS bb,
                   count(*) FILTER (WHERE events IN ('strikeout','strikeout_double_play')) AS k,
                   count(*) FILTER (WHERE events='hit_by_pitch')              AS hbp,
                   count(*) FILTER (WHERE events IN ('sac_fly','sac_fly_double_play')) AS sf,
                   sum(woba_value)                                            AS woba_num,
                   sum(woba_denom)                                            AS woba_den,
                   sum(CASE WHEN type='X' AND estimated_woba_using_speedangle IS NOT NULL
                            THEN estimated_woba_using_speedangle ELSE woba_value END) AS xwoba_num,
                   count(*) FILTER (WHERE type='X' AND launch_speed IS NOT NULL) AS batted,
                   count(*) FILTER (WHERE type='X' AND launch_speed_angle={BARREL_CODE}) AS barrels,
                   count(*) FILTER (WHERE type='X' AND launch_speed>={HARD_HIT_MPH}) AS hardhit,
                   -- platoon: split by the hand of the PITCHER faced
                   count(*) FILTER (WHERE p_throws='L')                       AS pa_vsL,
                   count(*) FILTER (WHERE p_throws='R')                       AS pa_vsR,
                   sum(woba_value) FILTER (WHERE p_throws='L')                AS woba_num_vsL,
                   sum(woba_denom) FILTER (WHERE p_throws='L')                AS woba_den_vsL,
                   sum(woba_value) FILTER (WHERE p_throws='R')                AS woba_num_vsR,
                   sum(woba_denom) FILTER (WHERE p_throws='R')                AS woba_den_vsR,
                   sum(CASE WHEN type='X' AND estimated_woba_using_speedangle IS NOT NULL
                            THEN estimated_woba_using_speedangle ELSE woba_value END)
                       FILTER (WHERE p_throws='L')                            AS xwoba_num_vsL,
                   sum(CASE WHEN type='X' AND estimated_woba_using_speedangle IS NOT NULL
                            THEN estimated_woba_using_speedangle ELSE woba_value END)
                       FILTER (WHERE p_throws='R')                            AS xwoba_num_vsR
            FROM silver.pitches
            WHERE woba_denom > 0 AND batter IS NOT NULL
            GROUP BY batter, game_pk, game_date, game_year
        ),
        rolled AS (
            SELECT g.*,
                   -- season-to-date sums (exclude current game)
                   sum(pa)       OVER w_season AS s_pa,
                   sum(ab)       OVER w_season AS s_ab,
                   sum(singles)  OVER w_season AS s_1b,
                   sum(doubles)  OVER w_season AS s_2b,
                   sum(triples)  OVER w_season AS s_3b,
                   sum(hr)       OVER w_season AS s_hr,
                   sum(bb)       OVER w_season AS s_bb,
                   sum(k)        OVER w_season AS s_k,
                   sum(hbp)      OVER w_season AS s_hbp,
                   sum(sf)       OVER w_season AS s_sf,
                   sum(batted)   OVER w_season AS s_batted,
                   sum(barrels)  OVER w_season AS s_barrels,
                   sum(hardhit)  OVER w_season AS s_hardhit,
                   sum(woba_num) OVER w_season AS s_woba_num,
                   sum(woba_den) OVER w_season AS s_woba_den,
                   sum(xwoba_num) OVER w_season AS s_xwoba_num,
                   -- rolling 15 / 30 games (form), reset by season
                   sum(woba_num) OVER w_r15 AS r15_woba_num,
                   sum(woba_den) OVER w_r15 AS r15_woba_den,
                   sum(xwoba_num) OVER w_r15 AS r15_xwoba_num,
                   sum(woba_num) OVER w_r30 AS r30_woba_num,
                   sum(woba_den) OVER w_r30 AS r30_woba_den,
                   sum(xwoba_num) OVER w_r30 AS r30_xwoba_num,
                   -- career-to-date (spans seasons — the shrinkage prior)
                   sum(pa)       OVER w_career AS c_pa,
                   sum(woba_num) OVER w_career AS c_woba_num,
                   sum(woba_den) OVER w_career AS c_woba_den,
                   sum(xwoba_num) OVER w_career AS c_xwoba_num,
                   -- platoon season-to-date
                   sum(pa_vsL)       OVER w_season AS s_pa_vsL,
                   sum(pa_vsR)       OVER w_season AS s_pa_vsR,
                   sum(woba_num_vsL) OVER w_season AS s_woba_num_vsL,
                   sum(woba_den_vsL) OVER w_season AS s_woba_den_vsL,
                   sum(woba_num_vsR) OVER w_season AS s_woba_num_vsR,
                   sum(woba_den_vsR) OVER w_season AS s_woba_den_vsR,
                   sum(xwoba_num_vsL) OVER w_season AS s_xwoba_num_vsL,
                   sum(xwoba_num_vsR) OVER w_season AS s_xwoba_num_vsR
            FROM game_agg g
            WINDOW
                w_season AS (PARTITION BY mlbam_id, season ORDER BY game_date, game_pk
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                w_r15    AS (PARTITION BY mlbam_id, season ORDER BY game_date, game_pk
                             ROWS BETWEEN 15 PRECEDING AND 1 PRECEDING),
                w_r30    AS (PARTITION BY mlbam_id, season ORDER BY game_date, game_pk
                             ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING),
                w_career AS (PARTITION BY mlbam_id ORDER BY season, game_date, game_pk
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ),
        -- attach the season's FanGraphs league wOBA, then form the hierarchical
        -- prior: the player's CAREER rate shrunk toward that season league mean.
        priored AS (
            SELECT r.*,
                   COALESCE(lg.lg_woba, {LG_WOBA}) AS lg_woba,
                   (COALESCE(c_woba_num,0)  + COALESCE(lg.lg_woba,{LG_WOBA})*{K_CAREER})
                       / (COALESCE(c_woba_den,0) + {K_CAREER}) AS prior_woba,
                   (COALESCE(c_xwoba_num,0) + COALESCE(lg.lg_woba,{LG_WOBA})*{K_CAREER})
                       / (COALESCE(c_woba_den,0) + {K_CAREER}) AS prior_xwoba
            FROM rolled r LEFT JOIN lg USING (season)
        ),
        -- season-to-date shrunk toward that career-informed prior
        eb AS (
            SELECT p.*,
                   (COALESCE(s_woba_num,0)  + prior_woba*{K_WOBA})   / (COALESCE(s_woba_den,0) + {K_WOBA})  AS woba_eb_raw,
                   (COALESCE(s_xwoba_num,0) + prior_xwoba*{K_XWOBA}) / (COALESCE(s_woba_den,0) + {K_XWOBA}) AS xwoba_eb_raw
            FROM priored p
        )
        SELECT
            mlbam_id, game_pk, CAST(game_date AS DATE) AS game_date, CAST(season AS SMALLINT) AS season,
            -- sample sizes
            s_pa AS pa_std, c_pa AS pa_career, s_pa_vsL AS pa_vs_L, s_pa_vsR AS pa_vs_R,
            -- season-to-date rates
            round(s_woba_num  / NULLIF(s_woba_den,0), 4) AS woba_std,
            round(s_xwoba_num / NULLIF(s_woba_den,0), 4) AS xwoba_std,
            round((s_1b+s_2b+s_3b+s_hr + s_bb + s_hbp) / NULLIF(s_ab+s_bb+s_hbp+s_sf,0), 4) AS obp_std,
            round((s_1b + 2*s_2b + 3*s_3b + 4*s_hr) / NULLIF(s_ab,0), 4) AS slg_std,
            round((s_2b + 2*s_3b + 3*s_hr) / NULLIF(s_ab,0), 4) AS iso_std,
            round(((s_1b+s_2b+s_3b+s_hr) - s_hr) / NULLIF(s_ab - s_k - s_hr + s_sf,0), 4) AS babip_std,
            round(s_k  / NULLIF(s_pa,0), 4) AS k_pct_std,
            round(s_bb / NULLIF(s_pa,0), 4) AS bb_pct_std,
            round(s_barrels / NULLIF(s_batted,0), 4) AS barrel_pct_std,
            round(s_hardhit / NULLIF(s_batted,0), 4) AS hardhit_pct_std,
            -- rolling form
            round(r15_woba_num  / NULLIF(r15_woba_den,0), 4) AS woba_r15,
            round(r15_xwoba_num / NULLIF(r15_woba_den,0), 4) AS xwoba_r15,
            round(r30_woba_num  / NULLIF(r30_woba_den,0), 4) AS woba_r30,
            round(r30_xwoba_num / NULLIF(r30_woba_den,0), 4) AS xwoba_r30,
            -- career prior rate
            round(c_woba_num / NULLIF(c_woba_den,0), 4) AS woba_career,
            -- platoon season-to-date rates
            round(s_woba_num_vsL  / NULLIF(s_woba_den_vsL,0), 4) AS woba_vs_L,
            round(s_woba_num_vsR  / NULLIF(s_woba_den_vsR,0), 4) AS woba_vs_R,
            round(s_xwoba_num_vsL / NULLIF(s_woba_den_vsL,0), 4) AS xwoba_vs_L,
            round(s_xwoba_num_vsR / NULLIF(s_woba_den_vsR,0), 4) AS xwoba_vs_R,
            -- empirical-Bayes shrunk (career→season-league prior; ALWAYS populated)
            round(woba_eb_raw, 4)  AS woba_eb,
            round(xwoba_eb_raw, 4) AS xwoba_eb,
            -- platoon EB shrinks toward the player's own (career-aware) overall wOBA
            round((COALESCE(s_woba_num_vsL,0) + woba_eb_raw*{K_PLATOON})
                  / (COALESCE(s_woba_den_vsL,0) + {K_PLATOON}), 4) AS woba_vs_L_eb,
            round((COALESCE(s_woba_num_vsR,0) + woba_eb_raw*{K_PLATOON})
                  / (COALESCE(s_woba_den_vsR,0) + {K_PLATOON}), 4) AS woba_vs_R_eb
        FROM eb
        ORDER BY mlbam_id, season, game_date, game_pk
    """)
    n = con.execute("SELECT count(*) FROM gold.batter_game_stats").fetchone()[0]
    record_build(con, "gold", "gold.batter_game_stats")
    print(f"  gold.batter_game_stats   {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


# ---------------------------------------------------------------------------
# Pitchers (starters)
# ---------------------------------------------------------------------------
def build_pitcher_game_stats(con) -> int:
    """Materialise ``gold.pitcher_game_stats`` for starting pitchers.

    Grain: one row per (starter mlbam_id, game_pk) — the two SPs per game. IP-based
    rates (FIP, xFIP, HR/9, WHIP, K%, BB%) come from the boxscore SP line (real
    innings, no approximation); Statcast supplies contact quality (CSW%, GB%,
    xwOBA-allowed, barrel%) and the platoon split. Rolling per *start*: season-to-
    date and last-10-starts reset by season; career spans seasons (the prior).
    Same lag=1 discipline — a start never enters its own features.
    """
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    t = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE gold.pitcher_game_stats AS
        WITH {_lg_cte()},
        sp AS (   -- unpivot the two starters per game from the boxscore
            SELECT g.game_pk, g.local_date AS game_date, CAST(g.season AS SMALLINT) AS season,
                   TRUE AS is_home, b.homeSP_ID AS mlbam_id,
                   b.homeSP_IP AS ip, b.homeSP_K AS k, b.homeSP_BB AS bb, b.homeSP_HR AS hr,
                   b.homeSP_H AS h, b.homeSP_ER AS er, b.homeSP_PC AS pc, b.homeSP_STR AS strk
            FROM silver.game_boxscore b JOIN silver.games g USING (game_pk)
            WHERE b.homeSP_ID IS NOT NULL
            UNION ALL
            SELECT g.game_pk, g.local_date, CAST(g.season AS SMALLINT), FALSE, b.awaySP_ID,
                   b.awaySP_IP, b.awaySP_K, b.awaySP_BB, b.awaySP_HR,
                   b.awaySP_H, b.awaySP_ER, b.awaySP_PC, b.awaySP_STR
            FROM silver.game_boxscore b JOIN silver.games g USING (game_pk)
            WHERE b.awaySP_ID IS NOT NULL
        ),
        sc AS (   -- Statcast contact quality per (pitcher, game), joined to starters below
            SELECT pitcher AS mlbam_id, game_pk,
                   -- days since this pitcher's previous game = days of rest for THIS
                   -- start; a pre-game scheduling fact (constant across the start's
                   -- pitches), so it is used as-is, not lagged.
                   max(pitcher_days_since_prev_game) AS days_rest,
                   count(*) FILTER (WHERE csw_flag) AS csw,
                   count(*)                          AS pitches,
                   count(*) FILTER (WHERE bb_type='ground_ball') AS gb,
                   count(*) FILTER (WHERE bb_type='fly_ball')    AS fb,
                   count(*) FILTER (WHERE type='X' AND launch_speed IS NOT NULL) AS batted,
                   count(*) FILTER (WHERE type='X' AND launch_speed_angle={BARREL_CODE}) AS barrels,
                   sum(woba_denom) FILTER (WHERE woba_denom>0) AS woba_den,
                   sum(CASE WHEN type='X' AND estimated_woba_using_speedangle IS NOT NULL
                            THEN estimated_woba_using_speedangle ELSE woba_value END)
                       FILTER (WHERE woba_denom>0) AS xwoba_num,
                   sum(woba_denom) FILTER (WHERE woba_denom>0 AND stand='L') AS woba_den_vsL,
                   sum(woba_denom) FILTER (WHERE woba_denom>0 AND stand='R') AS woba_den_vsR,
                   sum(CASE WHEN type='X' AND estimated_woba_using_speedangle IS NOT NULL
                            THEN estimated_woba_using_speedangle ELSE woba_value END)
                       FILTER (WHERE woba_denom>0 AND stand='L') AS xwoba_num_vsL,
                   sum(CASE WHEN type='X' AND estimated_woba_using_speedangle IS NOT NULL
                            THEN estimated_woba_using_speedangle ELSE woba_value END)
                       FILTER (WHERE woba_denom>0 AND stand='R') AS xwoba_num_vsR
            FROM (SELECT *, (description='called_strike' OR description IN
                             ('swinging_strike','swinging_strike_blocked','foul_tip',
                              'missed_bunt','bunt_foul_tip')) AS csw_flag
                  FROM silver.pitches) p
            GROUP BY pitcher, game_pk
        ),
        game_agg AS (
            SELECT sp.*, sc.days_rest, sc.csw, sc.pitches, sc.gb, sc.fb, sc.batted, sc.barrels,
                   sc.woba_den, sc.xwoba_num, sc.woba_den_vsL, sc.woba_den_vsR,
                   sc.xwoba_num_vsL, sc.xwoba_num_vsR
            FROM sp LEFT JOIN sc USING (mlbam_id, game_pk)
        ),
        rolled AS (
            SELECT g.*,
                   count(*)     OVER w_season AS s_starts,
                   sum(ip)      OVER w_season AS s_ip,
                   sum(k)       OVER w_season AS s_k,
                   sum(bb)      OVER w_season AS s_bb,
                   sum(hr)      OVER w_season AS s_hr,
                   sum(h)       OVER w_season AS s_h,
                   sum(pc)      OVER w_season AS s_pc,
                   sum(strk)    OVER w_season AS s_str,
                   sum(csw)     OVER w_season AS s_csw,
                   sum(pitches) OVER w_season AS s_pitches,
                   sum(gb)      OVER w_season AS s_gb,
                   sum(fb)      OVER w_season AS s_fb,
                   sum(batted)  OVER w_season AS s_batted,
                   sum(barrels) OVER w_season AS s_barrels,
                   sum(woba_den)  OVER w_season AS s_woba_den,
                   sum(xwoba_num) OVER w_season AS s_xwoba_num,
                   sum(woba_den_vsL)  OVER w_season AS s_woba_den_vsL,
                   sum(woba_den_vsR)  OVER w_season AS s_woba_den_vsR,
                   sum(xwoba_num_vsL) OVER w_season AS s_xwoba_num_vsL,
                   sum(xwoba_num_vsR) OVER w_season AS s_xwoba_num_vsR,
                   -- last-10-starts form
                   sum(ip)        OVER w_r10 AS r10_ip,
                   sum(k)         OVER w_r10 AS r10_k,
                   sum(bb)        OVER w_r10 AS r10_bb,
                   sum(hr)        OVER w_r10 AS r10_hr,
                   sum(woba_den)  OVER w_r10 AS r10_woba_den,
                   sum(xwoba_num) OVER w_r10 AS r10_xwoba_num,
                   -- career (spans seasons — prior)
                   sum(ip)        OVER w_career AS c_ip,
                   sum(k)         OVER w_career AS c_k,
                   sum(bb)        OVER w_career AS c_bb,
                   sum(hr)        OVER w_career AS c_hr,
                   sum(woba_den)  OVER w_career AS c_woba_den,
                   sum(xwoba_num) OVER w_career AS c_xwoba_num
            FROM game_agg g
            WINDOW
                w_season AS (PARTITION BY mlbam_id, season ORDER BY game_date, game_pk
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                w_r10    AS (PARTITION BY mlbam_id, season ORDER BY game_date, game_pk
                             ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING),
                w_career AS (PARTITION BY mlbam_id ORDER BY season, game_date, game_pk
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ),
        -- season cFIP + hierarchical career→league xwOBA-allowed prior
        priored AS (
            SELECT r.*,
                   COALESCE(lg.cfip, {FIP_CONSTANT}) AS cfip,
                   (COALESCE(c_xwoba_num,0) + COALESCE(lg.lg_woba,{LG_XWOBA_ALLOWED})*{K_CAREER})
                       / (COALESCE(c_woba_den,0) + {K_CAREER}) AS prior_xwoba
            FROM rolled r LEFT JOIN lg USING (season)
        )
        SELECT
            mlbam_id, game_pk, CAST(game_date AS DATE) AS game_date, season, is_home,
            days_rest,  -- days since this starter's previous start (pre-game fact)
            s_starts AS starts_std, round(s_ip,1) AS ip_std, c_ip AS ip_career,
            -- IP-based rates (real innings from the boxscore; season cFIP)
            round((13*s_hr + 3*s_bb - 2*s_k) / NULLIF(s_ip,0) + cfip, 3) AS fip_std,
            round((13*(s_fb*{LG_HR_FB}) + 3*s_bb - 2*s_k) / NULLIF(s_ip,0) + cfip, 3) AS xfip_std,
            round(9*s_hr / NULLIF(s_ip,0), 3) AS hr9_std,
            round((s_bb + s_h) / NULLIF(s_ip,0), 3) AS whip_std,
            round(s_k  / NULLIF(s_ip*3 + s_h + s_bb,0), 4) AS k_pct_std,
            round(s_bb / NULLIF(s_ip*3 + s_h + s_bb,0), 4) AS bb_pct_std,
            round(s_str / NULLIF(s_pc,0), 4) AS str_pct_std,
            -- Statcast contact quality
            round(s_csw / NULLIF(s_pitches,0), 4) AS csw_pct_std,
            round(s_gb  / NULLIF(s_gb+s_fb,0), 4) AS gb_pct_std,
            round(s_barrels / NULLIF(s_batted,0), 4) AS barrel_pct_allowed_std,
            round(s_xwoba_num / NULLIF(s_woba_den,0), 4) AS xwoba_allowed_std,
            -- form (last 10 starts)
            round((13*r10_hr + 3*r10_bb - 2*r10_k) / NULLIF(r10_ip,0) + cfip, 3) AS fip_r10,
            round(r10_xwoba_num / NULLIF(r10_woba_den,0), 4) AS xwoba_allowed_r10,
            -- career priors
            round((13*c_hr + 3*c_bb - 2*c_k) / NULLIF(c_ip,0) + cfip, 3) AS fip_career,
            round(c_xwoba_num / NULLIF(c_woba_den,0), 4) AS xwoba_allowed_career,
            -- platoon xwOBA allowed vs L/R
            round(s_xwoba_num_vsL / NULLIF(s_woba_den_vsL,0), 4) AS xwoba_allowed_vs_L,
            round(s_xwoba_num_vsR / NULLIF(s_woba_den_vsR,0), 4) AS xwoba_allowed_vs_R,
            -- empirical-Bayes shrunk (career→league prior; always populated)
            round((COALESCE(s_xwoba_num,0) + prior_xwoba*{K_XWOBA}) / (COALESCE(s_woba_den,0) + {K_XWOBA}), 4) AS xwoba_allowed_eb,
            round((COALESCE(s_k,0)  + {LG_K_PCT}*{K_KPCT})  / (COALESCE(s_ip*3 + s_h + s_bb,0) + {K_KPCT}), 4)  AS k_pct_eb,
            round((COALESCE(s_bb,0) + {LG_BB_PCT}*{K_BBPCT}) / (COALESCE(s_ip*3 + s_h + s_bb,0) + {K_BBPCT}), 4) AS bb_pct_eb
        FROM priored
        ORDER BY mlbam_id, season, game_date, game_pk
    """)
    n = con.execute("SELECT count(*) FROM gold.pitcher_game_stats").fetchone()[0]
    record_build(con, "gold", "gold.pitcher_game_stats")
    print(f"  gold.pitcher_game_stats  {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


# ---------------------------------------------------------------------------
# Bullpen (team relief corps — quality, not just usage)
# ---------------------------------------------------------------------------
def build_bullpen_game_stats(con) -> int:
    """Materialise ``gold.bullpen_game_stats`` — a team's rolling relief-corps skill.

    The model already has bullpen *usage* (``bullpen_ip_*``); this adds bullpen
    *quality*. The per-game bullpen line is the boxscore team-pitching total minus
    the starter (the same subtraction ``add_bullpen_usage`` uses for IP), so
    innings are real. Rolled as-of (lag=1) per (team, season): season-to-date +
    last-30-games, FIP using the season cFIP. Grain: (team_id, game_pk).
    """
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    t = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE gold.bullpen_game_stats AS
        WITH {_lg_cte()},
        bp AS (   -- per team-game bullpen line = team pitching − starter
            SELECT tg.team_id, tg.game_pk, tg.local_date AS game_date,
                   CAST(tg.season AS SMALLINT) AS season, tg.is_home,
                   CASE WHEN tg.is_home THEN b.homePitchingIP - b.homeSP_IP
                        ELSE b.awayPitchingIP - b.awaySP_IP END AS bp_ip,
                   CASE WHEN tg.is_home THEN b.homePitchingK - b.homeSP_K
                        ELSE b.awayPitchingK - b.awaySP_K END AS bp_k,
                   CASE WHEN tg.is_home THEN b.homePitchingBB - b.homeSP_BB
                        ELSE b.awayPitchingBB - b.awaySP_BB END AS bp_bb,
                   CASE WHEN tg.is_home THEN b.homePitchingHR - b.homeSP_HR
                        ELSE b.awayPitchingHR - b.awaySP_HR END AS bp_hr,
                   CASE WHEN tg.is_home THEN b.homePitchingH - b.homeSP_H
                        ELSE b.awayPitchingH - b.awaySP_H END AS bp_h
            FROM silver.team_game tg
            JOIN silver.game_boxscore b USING (game_pk)
        ),
        rolled AS (
            SELECT bp.*,
                   sum(bp_ip) OVER w_season AS s_ip, sum(bp_k) OVER w_season AS s_k,
                   sum(bp_bb) OVER w_season AS s_bb, sum(bp_hr) OVER w_season AS s_hr,
                   sum(bp_h)  OVER w_season AS s_h,
                   sum(bp_ip) OVER w_r30 AS r30_ip, sum(bp_k) OVER w_r30 AS r30_k,
                   sum(bp_bb) OVER w_r30 AS r30_bb, sum(bp_hr) OVER w_r30 AS r30_hr,
                   sum(bp_h)  OVER w_r30 AS r30_h
            FROM bp
            WINDOW
                w_season AS (PARTITION BY team_id, season ORDER BY game_date, game_pk
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                w_r30    AS (PARTITION BY team_id, season ORDER BY game_date, game_pk
                             ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING)
        ),
        priored AS (
            SELECT r.*, COALESCE(lg.cfip, {FIP_CONSTANT}) AS cfip
            FROM rolled r LEFT JOIN lg USING (season)
        )
        SELECT team_id, game_pk, CAST(game_date AS DATE) AS game_date, season, is_home,
               round(s_ip, 1) AS bp_ip_std,
               -- season-to-date rolling quality (real innings, season cFIP). Rates
               -- are NULL until the rolling bullpen sample reaches MIN_BP_IP innings
               -- (below that a couple of HR make FIP wildly noisy); the model
               -- median-fills, same as the team rolling features early in a season.
               CASE WHEN s_ip >= {MIN_BP_IP}
                    THEN round((13*s_hr + 3*s_bb - 2*s_k) / s_ip + cfip, 3) END AS bp_fip,
               CASE WHEN s_ip >= {MIN_BP_IP}
                    THEN round((s_k - s_bb) / NULLIF(s_ip*3 + s_h + s_bb,0), 4) END AS bp_kbb_pct,
               CASE WHEN s_ip >= {MIN_BP_IP} THEN round(9*s_hr / s_ip, 3) END AS bp_hr9,
               CASE WHEN s_ip >= {MIN_BP_IP} THEN round((s_bb + s_h) / s_ip, 3) END AS bp_whip,
               -- last-30-games form
               CASE WHEN r30_ip >= {MIN_BP_IP}
                    THEN round((13*r30_hr + 3*r30_bb - 2*r30_k) / r30_ip + cfip, 3) END AS bp_fip_r30
        FROM priored
        ORDER BY team_id, season, game_date, game_pk
    """)
    n = con.execute("SELECT count(*) FROM gold.bullpen_game_stats").fetchone()[0]
    record_build(con, "gold", "gold.bullpen_game_stats")
    print(f"  gold.bullpen_game_stats  {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


# ---------------------------------------------------------------------------
# Data-quality
# ---------------------------------------------------------------------------
def dq_batter(con) -> dict:
    """Leakage + sanity checks on gold.batter_game_stats."""
    def one(sql):
        return con.execute(sql).fetchone()[0]
    return {
        "rows": one("SELECT count(*) FROM gold.batter_game_stats"),
        "players": one("SELECT count(DISTINCT mlbam_id) FROM gold.batter_game_stats"),
        # PK grain: one row per (player, game)
        "dup_grain": one("SELECT count(*) FROM (SELECT mlbam_id, game_pk "
                         "FROM gold.batter_game_stats GROUP BY 1,2 HAVING count(*)>1)"),
        # EB columns must never be NULL (they fall back to the league prior)
        "null_woba_eb": one("SELECT count(*) FROM gold.batter_game_stats WHERE woba_eb IS NULL"),
        # a player's FIRST game must have NULL season-to-date (no prior data = no leak)
        "first_game_woba_not_null": one("""
            SELECT count(*) FROM (
                SELECT woba_std, row_number() OVER (PARTITION BY mlbam_id
                       ORDER BY season, game_date, game_pk) AS rn
                FROM gold.batter_game_stats
            ) WHERE rn = 1 AND woba_std IS NOT NULL"""),
        # EB rates must be in a plausible wOBA range
        "woba_eb_out_of_range": one(
            "SELECT count(*) FROM gold.batter_game_stats WHERE woba_eb < 0.1 OR woba_eb > 0.7"),
    }


def dq_pitcher(con) -> dict:
    """Leakage + sanity checks on gold.pitcher_game_stats."""
    def one(sql):
        return con.execute(sql).fetchone()[0]
    return {
        "rows": one("SELECT count(*) FROM gold.pitcher_game_stats"),
        "pitchers": one("SELECT count(DISTINCT mlbam_id) FROM gold.pitcher_game_stats"),
        "dup_grain": one("SELECT count(*) FROM (SELECT mlbam_id, game_pk "
                         "FROM gold.pitcher_game_stats GROUP BY 1,2 HAVING count(*)>1)"),
        "null_xwoba_eb": one("SELECT count(*) FROM gold.pitcher_game_stats WHERE xwoba_allowed_eb IS NULL"),
        "first_start_fip_not_null": one("""
            SELECT count(*) FROM (
                SELECT fip_std, row_number() OVER (PARTITION BY mlbam_id
                       ORDER BY season, game_date, game_pk) AS rn
                FROM gold.pitcher_game_stats
            ) WHERE rn = 1 AND fip_std IS NOT NULL"""),
        "xwoba_eb_out_of_range": one(
            "SELECT count(*) FROM gold.pitcher_game_stats WHERE xwoba_allowed_eb < 0.1 OR xwoba_allowed_eb > 0.7"),
    }


def dq_bullpen(con) -> dict:
    """Leakage + sanity checks on gold.bullpen_game_stats."""
    def one(sql):
        return con.execute(sql).fetchone()[0]
    return {
        "rows": one("SELECT count(*) FROM gold.bullpen_game_stats"),
        "teams": one("SELECT count(DISTINCT team_id) FROM gold.bullpen_game_stats"),
        "dup_grain": one("SELECT count(*) FROM (SELECT team_id, game_pk "
                         "FROM gold.bullpen_game_stats GROUP BY 1,2 HAVING count(*)>1)"),
        # a team's FIRST game of a season must have NULL season-to-date (no leak)
        "first_game_fip_not_null": one("""
            SELECT count(*) FROM (
                SELECT bp_fip, row_number() OVER (PARTITION BY team_id, season
                       ORDER BY game_date, game_pk) AS rn
                FROM gold.bullpen_game_stats
            ) WHERE rn = 1 AND bp_fip IS NOT NULL"""),
        # bullpen line must never be negative (team pitching >= starter)
        "negative_bp_ip": one("SELECT count(*) FROM gold.bullpen_game_stats WHERE bp_ip_std < 0"),
        # FIP in a sane range where populated (generous band: small 10-20 IP
        # samples legitimately swing; this catches only subtraction-bug outliers)
        "bp_fip_out_of_range": one(
            "SELECT count(*) FROM gold.bullpen_game_stats WHERE bp_fip < 0.0 OR bp_fip > 13.0"),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build(tables=("batter", "pitcher", "bullpen")) -> None:
    con = connect()
    try:
        print("Player feature tables")
        if "batter" in tables:
            build_batter_game_stats(con)
            dq = dq_batter(con)
            print("  dq(batter): ", dq)
            for k in ("dup_grain", "null_woba_eb", "first_game_woba_not_null", "woba_eb_out_of_range"):
                assert dq[k] == 0, f"batter DQ failure: {k} = {dq[k]}"
        if "pitcher" in tables:
            build_pitcher_game_stats(con)
            dq = dq_pitcher(con)
            print("  dq(pitcher):", dq)
            for k in ("dup_grain", "null_xwoba_eb", "first_start_fip_not_null", "xwoba_eb_out_of_range"):
                assert dq[k] == 0, f"pitcher DQ failure: {k} = {dq[k]}"
        if "bullpen" in tables:
            build_bullpen_game_stats(con)
            dq = dq_bullpen(con)
            print("  dq(bullpen):", dq)
            for k in ("dup_grain", "first_game_fip_not_null", "negative_bp_ip", "bp_fip_out_of_range"):
                assert dq[k] == 0, f"bullpen DQ failure: {k} = {dq[k]}"
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build player feature tables")
    ap.add_argument("--table", choices=["batter", "pitcher", "bullpen", "all"], default="all")
    ap.add_argument("--check", action="store_true", help="DQ report, no writes")
    args = ap.parse_args(argv)
    if args.check:
        con = connect(read_only=True)
        try:
            print("dq(batter): ", dq_batter(con))
            print("dq(pitcher):", dq_pitcher(con))
            print("dq(bullpen):", dq_bullpen(con))
        finally:
            con.close()
        return 0
    if args.table == "all":
        tables = ("batter", "pitcher", "bullpen")
    else:
        tables = (args.table,)
    build(tables)
    return 0


if __name__ == "__main__":
    sys.exit(main())
