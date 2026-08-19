"""
Feature pipeline for the MLB home-win-probability model.

The heavy lifting lives in small, testable ``build_*``/``add_*`` functions.  The
module still exposes the same top-level names the notebook imports
(``MLB``, ``MLB_raw``, ``team_df_base``, ``raw_columns``, ``rolling_avg_columns``) by running :func:`build_dataset` at import time, so existing notebooks
keep working unchanged.

Every merge that adds columns to the game-level frame is guarded by a row-count
assertion so that a duplicate-key fan-out fails loudly instead of silently
inflating the dataset.
"""
import glob
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.functions import *  # sabermetric formulas + rolling/merge helpers

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = Path.cwd() / "data"

ROLLING_WINDOW = 45          # team rolling-average window (games)
SP_WINDOW = 45               # starting-pitcher Statcast rolling window (starts)
BULLPEN_WINDOWS = (3, 5, 7)  # bullpen-usage rolling windows (games)
REST_WINDOWS = (1, 7, 10, 14)  # game-density windows (days)
HARD_HIT_MPH = 95.0          # Statcast hard-hit threshold
BARREL_CODE = 6              # Statcast launch_speed_angle code for a barrel

# Cache for the (game_pk, pitcher) starting-pitcher Statcast aggregate.
SP_CACHE_PATH = DATA_DIR / "processed" / "sp_statcast_game.parquet"
# Cache for the (game_pk, batting side) team-offense Statcast aggregate.
TEAM_BAT_CACHE_PATH = DATA_DIR / "processed" / "team_batting_statcast.parquet"
# Cache for the (game_pk, pitcher, batter-hand) SP platoon-splits aggregate.
SP_PLATOON_CACHE_PATH = DATA_DIR / "processed" / "sp_platoon_statcast.parquet"

# The warehouse path lives in src/warehouse.py (the single source of truth); it is
# imported where needed rather than duplicated here.


def _statcast_source(data_dir: Path = DATA_DIR, con=None):
    """Open a DuckDB connection and return ``(con, statcast_relation_sql)``.

    Statcast aggregation runs as SQL that DuckDB streams out-of-core, so the
    ~5M pitch rows are never materialised in pandas. Prefers the ``statcast``
    table in the warehouse; if the warehouse isn't built it falls back to
    scanning the raw CSVs directly (same result, slightly slower).

    The connection is in-memory (read/write, no file lock) with the warehouse
    ATTACHed read-only, so registering lookup frames works and concurrent
    readers (e.g. a notebook) are never blocked.
    """
    from .warehouse import WAREHOUSE_PATH as _WH
    # Reuse a caller's warehouse connection when present: DuckDB refuses to ATTACH
    # a file already attached in-process, and the caller may hold it open.
    if con is not None:
        return con, "silver.pitches", False
    con = duckdb.connect()  # in-memory, no lock on the warehouse file
    raw_files = glob.glob(str(data_dir / "raw/statcast/*.csv"))
    # Only trust the warehouse if it's at least as new as every landing file, so
    # a stale bronze can never silently feed outdated Statcast into the model.
    # Bronze is the source of truth. Landing files are only consulted to detect a
    # *stale* bronze; if they have been cleared away (they are disposable once
    # ingested) the warehouse is trusted rather than treated as unusable.
    warehouse_fresh = (
        _WH.exists()
        and all(os.path.getmtime(f) <= _WH.stat().st_mtime for f in raw_files)
    )
    if warehouse_fresh:
        con.execute(f"ATTACH '{_WH}' AS wh (READ_ONLY)")
        has_silver = con.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_catalog='wh' AND table_schema='silver' "
            "AND table_name='pitches'"
        ).fetchone()[0]
        if has_silver:
            # silver.pitches is bronze conformed to the game spine: regular-season
            # games only. Reading it makes the spring-training/postseason exclusion
            # an explicit layer boundary instead of an incidental side effect of the
            # downstream merges (which dropped those rows anyway, so features are
            # unchanged — only the intermediate aggregate row counts shrink).
            return con, "wh.silver.pitches", True
        con.execute("DETACH wh")
    # No CSV fallback: DuckDB is the source of truth. Landing files are ingested
    # once into bronze and are not read by the feature pipeline.
    raise RuntimeError(
        f"Statcast not available from the warehouse ({_WH}).\n"
        "silver.pitches is missing, or bronze is older than the landing files. Rebuild:\n"
        "    python -m src.warehouse --layers bronze silver gold")


def _sql_str_list(values) -> str:
    """Render a Python string set as a SQL ``IN`` list, e.g. ``('a', 'b')``."""
    return "(" + ", ".join("'" + str(v).replace("'", "''") + "'" for v in sorted(values)) + ")"

# ── Raw per-game columns that get 45-game lagged rolling averages ────────────
raw_columns = [
    # ── Batting (from fast_boxscore via MLB2021_2024.csv) ──────────────────
    'teamBattingH', 'teamBatting2B', 'teamBatting3B', 'teamBattingHR',
    'teamBattingBB', 'teamBattingAB', 'teamBattingK', 'teamBattingR',
    # ── Pitching (from fast_boxscore via MLB2021_2024.csv) ─────────────────
    'teamPitchingH', 'teamPitchingBB', 'teamPitchingK', 'teamPitchingHR', 'teamPitchingIP',
    # ── Starting Pitcher (from fast_boxscore via MLB2021_2024.csv) ──────────
    'teamSP_IP', 'teamSP_H', 'teamSP_R', 'teamSP_ER', 'teamSP_BB', 'teamSP_K',
    'teamSP_HR', 'teamSP_PC', 'teamSP_STR',
    # ── Statcast batted-ball sums (from agg_game_team.csv) ──────────────────
    'exit_velocity_sum', 'exit_velocity_nonnull_count', 'launch_angle_sum', 'launch_angle_nonnull_count',
    'hit_distance_sc_sum', 'hit_distance_sc_nonnull_count',
    'bat_speed_sum', 'bat_speed_nonnull_count', 'swing_length_sum', 'swing_length_nonnull_count',
    'hc_x_sum', 'hc_x_nonnull_count', 'hc_y_sum', 'hc_y_nonnull_count',
    'plate_x_sum', 'plate_x_nonnull_count', 'plate_z_sum', 'plate_z_nonnull_count',
    'release_speed_sum', 'release_speed_nonnull_count', 'is_hard_hit_sum', 'is_barrel_sum',
    'is_hr_sum', 'is_in_play_sum', 'is_ground_ball_sum', 'is_line_drive_sum',
    'is_fly_ball_sum', 'is_popup_sum', 'batted_events_count', 'pitch_count', 'swing_count',
    'whiff_count', 'csw_count', 'sweet_spot_count',
    # ── Team-offense wOBA/xwOBA/xSLG/xBA components (raw Statcast, batter side) ──
    'bat_woba_num', 'bat_woba_den', 'bat_xwoba_num', 'bat_xwobacon_sum',
    'bat_xslg_sum', 'bat_xba_sum', 'bat_bip',
    # ── Pull-air% components (pulled air-ball rate, batter side) ──
    'bat_bbe_n', 'bat_pull_air_n',
    # ── Lineup handedness composition (PAs from each side) ──
    'bat_lhb_pa', 'bat_rhb_pa',
    # ── Plate discipline, BATTER side (zone/zswing/chase/swing/whiff) ──
    'bat_pitches', 'bat_pitches_in_zone', 'bat_pitches_out_zone',
    'bat_z_swings', 'bat_o_swings', 'bat_swings', 'bat_whiffs',
    # ── Plate discipline, PITCHER side (mirror of the batter-side block) ──
    'pit_pitches', 'pit_pitches_in_zone', 'pit_pitches_out_zone',
    'pit_z_swings', 'pit_o_swings', 'pit_swings', 'pit_whiffs',
    # ── Pitching-side contact allowed (EV / hard-hit / barrel) ──
    'pit_ev_sum', 'pit_bip', 'pit_hard_sum', 'pit_barrel_sum',
]

# ── Opposing-pitcher-hand (vs LHP / vs RHP) splits of the Statcast batting
#    components. These are the raw component sums, split by ``p_throws`` in the
#    two SQL aggregates, that feed the platoon-matched batting features. Only the
#    Statcast-sourced offense metrics are split — the box-score rates (OBP/OPS/
#    ISO/BB%) carry no per-PA pitcher hand and stay team-vs-team. ─────────────
_BAT_SPLIT_COMPONENTS = [   # from build_team_batting_statcast (batter side)
    'bat_woba_num', 'bat_woba_den', 'bat_xwoba_num', 'bat_xwobacon_sum',
    'bat_xslg_sum', 'bat_xba_sum', 'bat_bip', 'bat_bbe_n', 'bat_pull_air_n',
    'bat_pitches', 'bat_pitches_in_zone', 'bat_pitches_out_zone',
    'bat_z_swings', 'bat_o_swings', 'bat_swings', 'bat_whiffs',
]
_TGS_SPLIT_COMPONENTS = [   # from build_team_game_statcast (batting team)
    'sweet_spot_count', 'csw_count', 'pitch_count',
    'exit_velocity_sum', 'exit_velocity_nonnull_count',
    'is_hard_hit_sum', 'is_barrel_sum', 'is_ground_ball_sum',
    'batted_events_count',
]
# The rolled split-component columns join the rolling machinery like any other.
raw_columns += [f"{c}_{s}" for c in (_BAT_SPLIT_COMPONENTS + _TGS_SPLIT_COMPONENTS)
                for s in ("vsL", "vsR")]

# Derived batting rate metrics that get a vs-LHP / vs-RHP split and, from those,
# one platoon-matched diff each (each team's offense vs the hand of the starter
# it actually faces that game). Order is documentation only.
PLATOON_SPLIT_METRICS = [
    'teamwOBA', 'teamxwOBA', 'teamxwOBACON', 'teamxwOBAminuswOBA',
    'teamxSLG', 'teamxBA',
    'teamBatZonePct', 'teamBatZSwingPct', 'teamBatChasePct',
    'teamBatSwingPct', 'teamBatWhiffPct',
    'teamPullAirRate',
    'teamBattingSweetSpotRate', 'teamBattingCSWRate',
    'teamAvgEV', 'teamHardHit', 'teamBarrel', 'teamGBRate',
]

# ── Derived rolling metrics that get pivoted to home/away/diff per game ──────
rolling_avg_columns = [
    # ── Batting ────────────────────────────────────────────
    'teamBattingR', 'teamOBP', 'teamSLG', 'teamAVG', 'teamOPS',
    'teamBABIP', 'teamISO', 'teamKPct', 'teamBBPct', 'teamHRRate',
    'teamRunsPerAB',
    # ── Team-offense expected metrics (Statcast, lineup-independent) ──
    'teamwOBA', 'teamxwOBA', 'teamxwOBACON', 'teamxwOBAminuswOBA',
    'teamxSLG', 'teamxBA',
    # ── Plate discipline, BATTER side (Statcast) ──
    # Supersedes teamChaseRate/teamZSwingRate (identical formulas) and
    # teamBattingSwingRate/teamBattingWhiffRate (same metrics, older agg source).
    'teamBatZonePct', 'teamBatZSwingPct', 'teamBatChasePct',
    'teamBatSwingPct', 'teamBatWhiffPct',
    # ── Plate discipline, PITCHER side (Statcast) ──
    'teamPitZonePct', 'teamPitZSwingPct', 'teamPitChasePct',
    'teamPitSwingPct', 'teamPitWhiffPct',
    # ── Pitching-side contact allowed (Statcast) ──
    'teamPitchAvgEV', 'teamPitchHardHit', 'teamPitchBarrel',
    # ── Lineup handedness composition (feeds the SP-vs-lineup matchup) ──
    'teamLHBfrac',
    # ── Hitter pull-air rate (pulled air-ball share of batted balls) ──
    'teamPullAirRate',
    # ── Batting (Statcast — batter perspective) ──
    'teamBattingSweetSpotRate', 'teamBattingCSWRate', 'teamBattingPitchesPerPA',
    # ── Pitching ───────────────────────────────────────────
    # teamPitchingxFIP removed: xFIP needs opponent fly balls allowed, but
    # is_fly_ball_sum is the team's own offensive fly balls — wrong source.
    'teamPitchingWHIP', 'teamPitchingFIP', 'teamPitchingKPct', 'teamPitchingBBPct',
    'teamPitchingKBB', 'teamPitchingHRPer9', 'teamPitchingHitsPerNine',
    # ── Statcast Batting ───────────────────────────────────
    'teamAvgEV', 'teamAvgLA', 'teamAvgDist', 'teamHardHit', 'teamBarrel',
    'teamGBRate', 'teamLDRate', 'teamFBRate', 'teamPopupRate',
    'teamInPlayRate',
    # ── Starting Pitcher ───────────────────────────────────
    'teamSP_WHIP', 'teamSP_FIP', 'teamSP_KPct', 'teamSP_BBPct',
    'teamSP_StrPct', 'teamSP_PPI',
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _safe_div(numerator: pd.Series, denominator: pd.Series, ndigits: int = 4) -> pd.Series:
    """Element-wise divide, treating a zero denominator as NaN, rounded."""
    return (numerator / denominator.replace(0, np.nan)).round(ndigits)


def _assert_no_fanout(df: pd.DataFrame, n_before: int, label: str) -> None:
    """Raise if a merge changed the row count (i.e. a key fanned out)."""
    assert len(df) == n_before, f"{label} merge changed row count: {len(df)} != {n_before}"


# ---------------------------------------------------------------------------
# Team-offense Statcast aggregate (expected metrics) — DuckDB, cached to parquet
# ---------------------------------------------------------------------------
def build_team_batting_statcast(data_dir: Path = DATA_DIR, con=None) -> pd.DataFrame:
    """Aggregate Statcast to per-(game_pk, batting side) offense + pitching-allowed.

    Runs as one DuckDB query streamed out-of-core (the ~5M pitch rows never enter
    pandas). The batting side is the *home* team in the bottom of the inning, so
    it keys on (game_pk, bat_is_home) and needs no team-name matching. Offense
    metrics are credited to the batting side; pitching-allowed contact quality to
    the pitching side. wOBA/xwOBA use the standard Baseball-Savant definitions.
    """
    con, src, _owned = _statcast_source(data_dir, con=con)
    swings, whiffs = _sql_str_list(SWING_DESCRIPTIONS), _sql_str_list(WHIFF_DESCRIPTIONS)
    # Opposing-pitcher-hand splits of the offense components. Built by rendering
    # the same aggregate once per hand with a ``p_throws`` filter, so the split
    # columns stay definitionally identical to their unsplit parents (SUMs
    # COALESCEd to 0 for the same rolling-population reason documented below).
    _hands = (("vsL", "L"), ("vsR", "R"))
    off_split = ",\n               ".join(
        f"""COALESCE(SUM(woba_value) FILTER (WHERE p_throws='{h}'), 0)                             AS bat_woba_num_{s},
               COALESCE(SUM(woba_denom) FILTER (WHERE p_throws='{h}'), 0)                             AS bat_woba_den_{s},
               COALESCE(SUM(CASE WHEN is_bip THEN ew ELSE woba_value END) FILTER (WHERE p_throws='{h}'), 0) AS bat_xwoba_num_{s},
               COALESCE(SUM(CASE WHEN is_bip THEN ew  END) FILTER (WHERE p_throws='{h}'), 0)           AS bat_xwobacon_sum_{s},
               COALESCE(SUM(CASE WHEN is_bip THEN esl END) FILTER (WHERE p_throws='{h}'), 0)           AS bat_xslg_sum_{s},
               COALESCE(SUM(CASE WHEN is_bip THEN eba END) FILTER (WHERE p_throws='{h}'), 0)           AS bat_xba_sum_{s},
               COUNT(*) FILTER (WHERE is_bip AND p_throws='{h}')                                       AS bat_bip_{s},
               COUNT(*) FILTER (WHERE type = 'X' AND hc_x IS NOT NULL AND hc_y IS NOT NULL
                                AND la IS NOT NULL AND p_throws='{h}')                                 AS bat_bbe_n_{s},
               COUNT(*) FILTER (WHERE type = 'X' AND hc_x IS NOT NULL AND hc_y IS NOT NULL
                                AND la IS NOT NULL AND la >= 10
                                AND ((stand = 'R' AND degrees(atan2(hc_x - 125.42, 198.27 - hc_y)) < -15)
                                  OR (stand = 'L' AND degrees(atan2(hc_x - 125.42, 198.27 - hc_y)) >  15))
                                AND p_throws='{h}')                                                    AS bat_pull_air_n_{s}"""
        for s, h in _hands)
    swing_split = ",\n               ".join(
        f"""COUNT(*) FILTER (WHERE p_throws='{h}')                                          AS bat_pitches_{s},
               COUNT(*) FILTER (WHERE zone BETWEEN 1 AND 9 AND p_throws='{h}')                  AS bat_pitches_in_zone_{s},
               COUNT(*) FILTER (WHERE zone BETWEEN 11 AND 14 AND p_throws='{h}')                AS bat_pitches_out_zone_{s},
               COUNT(*) FILTER (WHERE description IN {swings} AND zone BETWEEN 1 AND 9 AND p_throws='{h}')   AS bat_z_swings_{s},
               COUNT(*) FILTER (WHERE description IN {swings} AND zone BETWEEN 11 AND 14 AND p_throws='{h}') AS bat_o_swings_{s},
               COUNT(*) FILTER (WHERE description IN {swings} AND p_throws='{h}')               AS bat_swings_{s},
               COUNT(*) FILTER (WHERE description IN {whiffs} AND p_throws='{h}')               AS bat_whiffs_{s}"""
        for s, h in _hands)
    _off_cols  = ", ".join(f"o.{c}_{s}" for c in _BAT_SPLIT_COMPONENTS[:9] for s, _ in _hands)
    _swing_cols = ", ".join(f"s.{c}_{s}" for c in _BAT_SPLIT_COMPONENTS[9:] for s, _ in _hands)
    sql = f"""
    WITH base AS (
        SELECT game_pk,
               (inning_topbot = 'Bot')::INT       AS bat_is_home,
               1 - (inning_topbot = 'Bot')::INT   AS pitch_is_home,
               p_throws,
               type, stand, zone, description,
               woba_value, woba_denom,
               estimated_woba_using_speedangle    AS ew,
               estimated_slg_using_speedangle     AS esl,
               estimated_ba_using_speedangle      AS eba,
               launch_speed                       AS ls,
               launch_speed_angle                 AS lsa,
               hc_x, hc_y, launch_angle           AS la,
               (type = 'X' AND estimated_woba_using_speedangle IS NOT NULL) AS is_bip
        FROM {src}
    ),
    off AS (   -- PA-level offense (PA-ending events carry woba_denom > 0)
        SELECT game_pk, bat_is_home AS side,
               SUM(woba_value)                                     AS bat_woba_num,
               SUM(woba_denom)                                     AS bat_woba_den,
               SUM(CASE WHEN is_bip THEN ew ELSE woba_value END)   AS bat_xwoba_num,
               -- COALESCE for the same reason as build_team_game_statcast: these are
               -- paired with bat_bip, which counts 0 (not NULL) when a game has no
               -- tracked balls in play, and the mismatch inflates the rolling ratio.
               COALESCE(SUM(CASE WHEN is_bip THEN ew  END), 0)     AS bat_xwobacon_sum,
               COALESCE(SUM(CASE WHEN is_bip THEN esl END), 0)     AS bat_xslg_sum,
               COALESCE(SUM(CASE WHEN is_bip THEN eba END), 0)     AS bat_xba_sum,
               COUNT(*) FILTER (WHERE is_bip)                      AS bat_bip,
               COUNT(*) FILTER (WHERE stand = 'L')                 AS bat_lhb_pa,
               COUNT(*) FILTER (WHERE stand = 'R')                 AS bat_rhb_pa,
               -- Pull-air%: batted balls in the air (LA>=10) hit to the pull field
               -- (RHB -> LF spray < -15deg; LHB -> RF spray > +15deg) / all batted balls.
               COUNT(*) FILTER (WHERE type = 'X' AND hc_x IS NOT NULL AND hc_y IS NOT NULL
                                AND la IS NOT NULL)                 AS bat_bbe_n,
               COUNT(*) FILTER (WHERE type = 'X' AND hc_x IS NOT NULL AND hc_y IS NOT NULL
                                AND la IS NOT NULL AND la >= 10
                                AND ((stand = 'R' AND degrees(atan2(hc_x - 125.42, 198.27 - hc_y)) < -15)
                                  OR (stand = 'L' AND degrees(atan2(hc_x - 125.42, 198.27 - hc_y)) >  15))) AS bat_pull_air_n,
               {off_split}
        FROM base WHERE woba_denom > 0 GROUP BY 1, 2
    ),
    swing AS (   -- BATTER-side plate discipline over ALL pitches
        SELECT game_pk, bat_is_home AS side,
               COUNT(*)                                       AS bat_pitches,
               COUNT(*) FILTER (WHERE zone BETWEEN 1 AND 9)   AS bat_pitches_in_zone,
               COUNT(*) FILTER (WHERE zone BETWEEN 11 AND 14) AS bat_pitches_out_zone,
               COUNT(*) FILTER (WHERE description IN {swings} AND zone BETWEEN 1 AND 9)   AS bat_z_swings,
               COUNT(*) FILTER (WHERE description IN {swings} AND zone BETWEEN 11 AND 14) AS bat_o_swings,
               COUNT(*) FILTER (WHERE description IN {swings}) AS bat_swings,
               COUNT(*) FILTER (WHERE description IN {whiffs}) AS bat_whiffs,
               {swing_split}
        FROM base GROUP BY 1, 2
    ),
    pdisc AS (   -- PITCHER-side plate discipline over ALL pitches (mirror of `swing`)
        SELECT game_pk, pitch_is_home AS side,
               COUNT(*)                                       AS pit_pitches,
               COUNT(*) FILTER (WHERE zone BETWEEN 1 AND 9)   AS pit_pitches_in_zone,
               COUNT(*) FILTER (WHERE zone BETWEEN 11 AND 14) AS pit_pitches_out_zone,
               COUNT(*) FILTER (WHERE description IN {swings} AND zone BETWEEN 1 AND 9)   AS pit_z_swings,
               COUNT(*) FILTER (WHERE description IN {swings} AND zone BETWEEN 11 AND 14) AS pit_o_swings,
               COUNT(*) FILTER (WHERE description IN {swings}) AS pit_swings,
               COUNT(*) FILTER (WHERE description IN {whiffs}) AS pit_whiffs
        FROM base GROUP BY 1, 2
    ),
    deff AS (   -- pitching-allowed contact quality on balls in play
        SELECT game_pk, pitch_is_home AS side,
               SUM(ls)                                        AS pit_ev_sum,
               COUNT(ls)                                      AS pit_bip,
               COUNT(*) FILTER (WHERE ls >= {HARD_HIT_MPH})   AS pit_hard_sum,
               COUNT(*) FILTER (WHERE lsa = {BARREL_CODE})    AS pit_barrel_sum
        FROM base WHERE type = 'X' AND ls IS NOT NULL GROUP BY 1, 2
    )
    SELECT s.game_pk, s.side AS bat_is_home,
           o.bat_woba_num, o.bat_woba_den, o.bat_xwoba_num, o.bat_xwobacon_sum,
           o.bat_xslg_sum, o.bat_xba_sum, o.bat_bip, o.bat_lhb_pa, o.bat_rhb_pa,
           o.bat_bbe_n, o.bat_pull_air_n,
           s.bat_pitches, s.bat_pitches_in_zone, s.bat_pitches_out_zone,
           s.bat_z_swings, s.bat_o_swings, s.bat_swings, s.bat_whiffs,
           p.pit_pitches, p.pit_pitches_in_zone, p.pit_pitches_out_zone,
           p.pit_z_swings, p.pit_o_swings, p.pit_swings, p.pit_whiffs,
           d.pit_ev_sum, d.pit_bip, d.pit_hard_sum, d.pit_barrel_sum,
           {_off_cols}, {_swing_cols}
    FROM swing s
    LEFT JOIN off   o USING (game_pk, side)
    LEFT JOIN deff  d USING (game_pk, side)
    LEFT JOIN pdisc p USING (game_pk, side)
    """
    agg = con.execute(sql).df()
    if _owned:
        con.close()
    return agg


def load_team_batting_statcast(data_dir: Path = DATA_DIR, cache: bool = True,
                               con=None) -> pd.DataFrame:
    """Return the team-offense Statcast aggregate from ``gold`` (materialise if absent)."""
    return _load_gold(
        "team_batting_statcast", lambda c: build_team_batting_statcast(data_dir, con=c),
        cache=cache, con=con)


# ---------------------------------------------------------------------------
# Stage 1 — load & assemble the team-level long frame
# ---------------------------------------------------------------------------
def load_raw_data(data_dir: Path = DATA_DIR, con=None):
    """Load the three source CSVs and drop duplicate game_ids at the source.

    Some game_ids appear twice in the boxscore data (postponed/suspended games
    recorded under one id with two dates); deduplicating here keeps every
    downstream merge 1-to-1.
    """
    from .warehouse import WAREHOUSE_PATH, connect
    if not WAREHOUSE_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB warehouse not found at {WAREHOUSE_PATH}. "
            "It is the source of truth for this pipeline — build it with:\n"
            "    python -m src.warehouse --layers bronze silver gold")
    # Reuse an injected connection when the caller already holds one (DuckDB
    # refuses a second connection to the same file with a different config);
    # otherwise open our own read-only handle and close it.
    owned = con is None
    if owned:
        con = connect(read_only=True)
    try:
        mlb = con.execute("SELECT * FROM bronze.mlb_boxscore").df()
        agg = con.execute("SELECT * FROM gold.team_game_statcast").df()
    finally:
        if owned:
            con.close()
    agg = map_agg_team_columns(agg)

    # Innings pitched arrive in baseball notation (5.1 = 5 1/3, 5.2 = 5 2/3).
    # Convert once, here, so every downstream consumer — the IP-denominated
    # sabermetrics in add_team_rolling_features and the bullpen-workload
    # subtraction in add_bullpen_usage — divides by real innings. This reads
    # bronze, which stays as-received; silver.game_boxscore converts separately.
    for _c in IP_COLUMNS:
        if _c in mlb.columns:
            mlb[_c] = ip_to_decimal(mlb[_c])

    mlb = mlb.drop_duplicates(subset=["game_id"]).reset_index(drop=True)
    # Chronological order is load-bearing: the notebook's train/test split uses
    # shuffle=False, so row order *is* the time ordering. Sort defensively here so
    # appending a back-fill season to the CSV can never silently invert the split.
    mlb = (mlb.assign(_dt=pd.to_datetime(mlb["game_date"], utc=True, errors="coerce"))
              .sort_values(["_dt", "game_id"], kind="mergesort")
              .drop(columns="_dt")
              .reset_index(drop=True))
    return mlb, agg


def build_team_df(mlb: pd.DataFrame, agg_game_team: pd.DataFrame,
                  data_dir: Path = DATA_DIR, cache: bool = True, con=None) -> pd.DataFrame:
    """Reshape wide home/away game rows into a long one-row-per-team-game frame."""
    home_cols = mlb.filter(like="home").columns
    home_df = mlb[["game_id", "game_date"] + list(home_cols)].copy()
    home_df = home_df.rename(columns=lambda x: x.replace("home", "team"))
    home_df["is_home"] = 1

    away_cols = mlb.filter(like="away").columns
    away_df = mlb[["game_id", "game_date"] + list(away_cols)].copy()
    away_df = away_df.rename(columns=lambda x: x.replace("away", "team"))
    away_df["is_home"] = 0

    team_df = pd.concat([home_df, away_df]).sort_values(by=["team_name", "game_date"])
    team_df = team_df.merge(
        agg_game_team, how="left",
        left_on=["game_id", "team_name"], right_on=["game_pk", "team"],
    )
    team_df["game_date"] = pd.to_datetime(team_df.get("game_date_x", team_df.get("game_date_y")))
    team_df = team_df.drop(columns=[c for c in ("game_date_x", "game_date_y") if c in team_df.columns])
    # Same postponed-game root cause as load_raw_data — keep one row per team-game.
    team_df = team_df.drop_duplicates(subset=["game_id", "team_name"]).reset_index(drop=True)

    # Merge team-offense Statcast components on (game, batting side) — robust to
    # team-name/franchise-rename mismatches (no name join). The agg merge above
    # can suffix the home flag to is_home_x (team side) / is_home_y (agg side).
    home_flag = "is_home_x" if "is_home_x" in team_df.columns else "is_home"
    bat = load_team_batting_statcast(data_dir, cache=cache, con=con).rename(
        columns={"game_pk": "_bpk", "bat_is_home": "_bih"})
    n = len(team_df)
    team_df = team_df.merge(bat, left_on=["game_id", home_flag], right_on=["_bpk", "_bih"],
                            how="left").drop(columns=["_bpk", "_bih"])
    _assert_no_fanout(team_df, n, "team batting statcast")
    return team_df


def add_team_rolling_features(team_df: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """Add lagged rolling-average raw stats and every derived sabermetric rate.

    This is the single definition of the derived-metric block; the window-size
    sweep in the notebook calls this function instead of re-pasting it.
    """
    # Season key so rolling windows reset each year and can never span the
    # missing 2020 season (or carry prior-year form into the current one).
    team_df = team_df.copy()
    team_df["_season"] = pd.to_datetime(team_df["game_date"], utc=True, errors="coerce").dt.year
    team_df = add_team_rolling_average_with_lag(
        team_df, team_col="team_name", window_size=window,
        columns=raw_columns, lag=1, suffix="_rolling_avg", season_col="_season",
    )

    team_df = team_df.assign(
        # Batting
        teamOBP_rolling_avg      = lambda df: OBP(df['teamBattingH_rolling_avg'], df['teamBattingBB_rolling_avg'], 0, 0, df['teamBattingAB_rolling_avg']),
        teamSLG_rolling_avg      = lambda df: SLG(df['teamBattingH_rolling_avg'], df['teamBatting2B_rolling_avg'], df['teamBatting3B_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg']),
        teamAVG_rolling_avg      = lambda df: AVG(df['teamBattingH_rolling_avg'], df['teamBattingAB_rolling_avg']),
        teamOPS_rolling_avg      = lambda df: OPS(df['teamBattingH_rolling_avg'], df['teamBatting2B_rolling_avg'], df['teamBatting3B_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingBB_rolling_avg'], 0, 0, df['teamBattingAB_rolling_avg']),
        teamBABIP_rolling_avg    = lambda df: BABIP(df['teamBattingH_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg'], df['teamBattingK_rolling_avg'], 0),
        teamISO_rolling_avg      = lambda df: ISO(df['teamBatting2B_rolling_avg'], df['teamBatting3B_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg']),
        teamKPct_rolling_avg     = lambda df: KPercentageBatting(df['teamBattingK_rolling_avg'], df['teamBattingAB_rolling_avg'], df['teamBattingBB_rolling_avg']),
        teamBBPct_rolling_avg    = lambda df: BBRate(df['teamBattingBB_rolling_avg'], df['teamBattingAB_rolling_avg']),
        teamHRRate_rolling_avg   = lambda df: HRRate(df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg'], df['teamBattingBB_rolling_avg']),
        teamRunsPerAB_rolling_avg=lambda df: RunsPerAB(df['teamBattingR_rolling_avg'], df['teamBattingAB_rolling_avg']),
        # Team-offense expected metrics (lineup-independent): wOBA, xwOBA, xwOBACON,
        # and the xwOBA-minus-wOBA regression-to-the-mean signal.
        teamwOBA_rolling_avg          = lambda df: _safe_div(df['bat_woba_num_rolling_avg'], df['bat_woba_den_rolling_avg']),
        teamxwOBA_rolling_avg         = lambda df: _safe_div(df['bat_xwoba_num_rolling_avg'], df['bat_woba_den_rolling_avg']),
        teamxwOBACON_rolling_avg      = lambda df: _safe_div(df['bat_xwobacon_sum_rolling_avg'], df['bat_bip_rolling_avg']),
        teamxwOBAminuswOBA_rolling_avg= lambda df: _safe_div(df['bat_xwoba_num_rolling_avg'] - df['bat_woba_num_rolling_avg'], df['bat_woba_den_rolling_avg']),
        # Expected SLG / BA on contact.
        teamxSLG_rolling_avg          = lambda df: _safe_div(df['bat_xslg_sum_rolling_avg'], df['bat_bip_rolling_avg']),
        teamxBA_rolling_avg           = lambda df: _safe_div(df['bat_xba_sum_rolling_avg'], df['bat_bip_rolling_avg']),
        # Swing-decision quality: chase (out-of-zone swings) and in-zone swing rate.
        teamChaseRate_rolling_avg     = lambda df: _safe_div(df['bat_o_swings_rolling_avg'], df['bat_pitches_out_zone_rolling_avg']),
        teamZSwingRate_rolling_avg    = lambda df: _safe_div(df['bat_z_swings_rolling_avg'], df['bat_pitches_in_zone_rolling_avg']),
        # ── Plate discipline, BATTER side (what this lineup does at the plate) ──
        # Zone% uses in/(in+out) so the ~0.4% of pitches with a null zone can't skew it.
        teamBatZonePct_rolling_avg    = lambda df: _safe_div(df['bat_pitches_in_zone_rolling_avg'], df['bat_pitches_in_zone_rolling_avg'] + df['bat_pitches_out_zone_rolling_avg']),
        teamBatZSwingPct_rolling_avg  = lambda df: _safe_div(df['bat_z_swings_rolling_avg'], df['bat_pitches_in_zone_rolling_avg']),
        teamBatChasePct_rolling_avg   = lambda df: _safe_div(df['bat_o_swings_rolling_avg'], df['bat_pitches_out_zone_rolling_avg']),
        teamBatSwingPct_rolling_avg   = lambda df: _safe_div(df['bat_swings_rolling_avg'], df['bat_pitches_rolling_avg']),
        teamBatWhiffPct_rolling_avg   = lambda df: _safe_div(df['bat_whiffs_rolling_avg'], df['bat_swings_rolling_avg']),
        # ── Plate discipline, PITCHER side (what this staff induces) ──
        teamPitZonePct_rolling_avg    = lambda df: _safe_div(df['pit_pitches_in_zone_rolling_avg'], df['pit_pitches_in_zone_rolling_avg'] + df['pit_pitches_out_zone_rolling_avg']),
        teamPitZSwingPct_rolling_avg  = lambda df: _safe_div(df['pit_z_swings_rolling_avg'], df['pit_pitches_in_zone_rolling_avg']),
        teamPitChasePct_rolling_avg   = lambda df: _safe_div(df['pit_o_swings_rolling_avg'], df['pit_pitches_out_zone_rolling_avg']),
        teamPitSwingPct_rolling_avg   = lambda df: _safe_div(df['pit_swings_rolling_avg'], df['pit_pitches_rolling_avg']),
        teamPitWhiffPct_rolling_avg   = lambda df: _safe_div(df['pit_whiffs_rolling_avg'], df['pit_swings_rolling_avg']),
        # Pitching-side contact allowed (run-prevention quality).
        teamPitchAvgEV_rolling_avg    = lambda df: _safe_div(df['pit_ev_sum_rolling_avg'], df['pit_bip_rolling_avg']),
        teamPitchHardHit_rolling_avg  = lambda df: _safe_div(df['pit_hard_sum_rolling_avg'], df['pit_bip_rolling_avg']),
        teamPitchBarrel_rolling_avg   = lambda df: _safe_div(df['pit_barrel_sum_rolling_avg'], df['pit_bip_rolling_avg']),
        # Lineup left-handedness fraction (share of PAs from the left side).
        teamLHBfrac_rolling_avg       = lambda df: _safe_div(df['bat_lhb_pa_rolling_avg'], df['bat_lhb_pa_rolling_avg'] + df['bat_rhb_pa_rolling_avg']),
        # Hitter pull-air rate: pulled balls in the air / all batted balls.
        teamPullAirRate_rolling_avg   = lambda df: _safe_div(df['bat_pull_air_n_rolling_avg'], df['bat_bbe_n_rolling_avg']),
        teamBattingSweetSpotRate_rolling_avg=lambda df: SweetSpotRate(df['sweet_spot_count_rolling_avg'], df['batted_events_count_rolling_avg']),
        teamBattingWhiffRate_rolling_avg=lambda df: WhiffRate(df['whiff_count_rolling_avg'], df['swing_count_rolling_avg']),
        teamBattingCSWRate_rolling_avg=lambda df: CSWRate(df['csw_count_rolling_avg'], df['pitch_count_rolling_avg']),
        teamBattingSwingRate_rolling_avg=lambda df: SwingRate(df['swing_count_rolling_avg'], df['pitch_count_rolling_avg']),
        teamBattingPitchesPerPA_rolling_avg=lambda df: PitchesPerPA(df['pitch_count_rolling_avg'], df['teamBattingAB_rolling_avg'], df['teamBattingBB_rolling_avg']),

        # Pitching
        teamPitchingWHIP_rolling_avg        = lambda df: WHIP(df['teamPitchingBB_rolling_avg'], df['teamPitchingH_rolling_avg'], df['teamPitchingIP_rolling_avg']),
        teamPitchingFIP_rolling_avg         = lambda df: FIP(df['teamPitchingHR_rolling_avg'], df['teamPitchingBB_rolling_avg'], 0, df['teamPitchingK_rolling_avg'], df['teamPitchingIP_rolling_avg']),
        teamPitchingKPct_rolling_avg        = lambda df: KPercentage(df['teamPitchingK_rolling_avg'], df['teamPitchingIP_rolling_avg'], df['teamPitchingH_rolling_avg'], df['teamPitchingBB_rolling_avg']),
        teamPitchingBBPct_rolling_avg       = lambda df: BBPercentage(df['teamPitchingBB_rolling_avg'], df['teamPitchingIP_rolling_avg'], df['teamPitchingH_rolling_avg']),
        teamPitchingKBB_rolling_avg         = lambda df: KBBRatio(df['teamPitchingK_rolling_avg'], df['teamPitchingBB_rolling_avg']),
        teamPitchingHRPer9_rolling_avg      = lambda df: HRPerNine(df['teamPitchingHR_rolling_avg'], df['teamPitchingIP_rolling_avg']),
        teamPitchingHitsPerNine_rolling_avg = lambda df: HitsPerNine(df['teamPitchingH_rolling_avg'], df['teamPitchingIP_rolling_avg']),

        # Statcast batting
        teamAvgEV_rolling_avg    = lambda df: AvgExitVeloRolling(df['exit_velocity_sum_rolling_avg'], df['exit_velocity_nonnull_count_rolling_avg']),
        teamAvgLA_rolling_avg    = lambda df: AvgLaunchAngleRolling(df['launch_angle_sum_rolling_avg'], df['launch_angle_nonnull_count_rolling_avg']),
        teamAvgDist_rolling_avg  = lambda df: AvgDistanceRolling(df['hit_distance_sc_sum_rolling_avg'], df['hit_distance_sc_nonnull_count_rolling_avg']),
        teamHardHit_rolling_avg  = lambda df: HardHitRate(df['is_hard_hit_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
        teamBarrel_rolling_avg   = lambda df: BarrelRate(df['is_barrel_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
        teamGBRate_rolling_avg   = lambda df: GBRate(df['is_ground_ball_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
        teamLDRate_rolling_avg   = lambda df: LDRate(df['is_line_drive_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
        teamFBRate_rolling_avg   = lambda df: FBRate(df['is_fly_ball_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
        teamPopupRate_rolling_avg= lambda df: PopupRate(df['is_popup_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
        teamInPlayRate_rolling_avg   = lambda df: InPlayRate(df['is_in_play_sum_rolling_avg'], df['batted_events_count_rolling_avg']),

        # Starting pitcher
        teamSP_WHIP_rolling_avg  = lambda df: SP_WHIP(df['teamSP_BB_rolling_avg'], df['teamSP_H_rolling_avg'], df['teamSP_IP_rolling_avg']),
        teamSP_FIP_rolling_avg   = lambda df: SP_FIP(df['teamSP_HR_rolling_avg'], df['teamSP_BB_rolling_avg'], df['teamSP_K_rolling_avg'], df['teamSP_IP_rolling_avg']),
        teamSP_KPct_rolling_avg  = lambda df: SP_KPercentage(df['teamSP_K_rolling_avg'], df['teamSP_IP_rolling_avg'], df['teamSP_H_rolling_avg'], df['teamSP_BB_rolling_avg']),
        teamSP_BBPct_rolling_avg = lambda df: SP_BBPercentage(df['teamSP_BB_rolling_avg'], df['teamSP_IP_rolling_avg'], df['teamSP_H_rolling_avg']),
        teamSP_StrPct_rolling_avg= lambda df: SP_StrikePercentage(df['teamSP_STR_rolling_avg'], df['teamSP_PC_rolling_avg']),
        teamSP_PPI_rolling_avg=lambda df: SP_PitchesPerInning(df['teamSP_PC_rolling_avg'], df['teamSP_IP_rolling_avg']),
    )
    # Opposing-pitcher-hand splits of the Statcast batting rates: each is the same
    # formula as its unsplit parent, over the vs-LHP / vs-RHP rolled components.
    split_cols = {}
    for suf in ("vsL", "vsR"):
        split_cols.update(_batting_platoon_metrics(team_df, suf))
    return team_df.assign(**split_cols)


def _batting_platoon_metrics(team_df: pd.DataFrame, suf: str) -> dict:
    """Derive the vs-``suf`` (vsL/vsR) batting rates from the rolled split sums.

    Mirrors the unsplit derivations above; every input is a lagged, season-reset
    rolling mean of a ``p_throws``-filtered component, so the splits inherit the
    parents' leakage safety. Named ``teamX_{suf}_rolling_avg`` per PLATOON_SPLIT_METRICS.
    """
    def c(name: str) -> pd.Series:
        return team_df[f"{name}_{suf}_rolling_avg"]
    return {
        f"teamwOBA_{suf}_rolling_avg":           _safe_div(c('bat_woba_num'), c('bat_woba_den')),
        f"teamxwOBA_{suf}_rolling_avg":          _safe_div(c('bat_xwoba_num'), c('bat_woba_den')),
        f"teamxwOBACON_{suf}_rolling_avg":       _safe_div(c('bat_xwobacon_sum'), c('bat_bip')),
        f"teamxwOBAminuswOBA_{suf}_rolling_avg": _safe_div(c('bat_xwoba_num') - c('bat_woba_num'), c('bat_woba_den')),
        f"teamxSLG_{suf}_rolling_avg":           _safe_div(c('bat_xslg_sum'), c('bat_bip')),
        f"teamxBA_{suf}_rolling_avg":            _safe_div(c('bat_xba_sum'), c('bat_bip')),
        f"teamBatZonePct_{suf}_rolling_avg":     _safe_div(c('bat_pitches_in_zone'), c('bat_pitches_in_zone') + c('bat_pitches_out_zone')),
        f"teamBatZSwingPct_{suf}_rolling_avg":   _safe_div(c('bat_z_swings'), c('bat_pitches_in_zone')),
        f"teamBatChasePct_{suf}_rolling_avg":    _safe_div(c('bat_o_swings'), c('bat_pitches_out_zone')),
        f"teamBatSwingPct_{suf}_rolling_avg":    _safe_div(c('bat_swings'), c('bat_pitches')),
        f"teamBatWhiffPct_{suf}_rolling_avg":    _safe_div(c('bat_whiffs'), c('bat_swings')),
        f"teamPullAirRate_{suf}_rolling_avg":    _safe_div(c('bat_pull_air_n'), c('bat_bbe_n')),
        f"teamBattingSweetSpotRate_{suf}_rolling_avg": SweetSpotRate(c('sweet_spot_count'), c('batted_events_count')),
        f"teamBattingCSWRate_{suf}_rolling_avg": CSWRate(c('csw_count'), c('pitch_count')),
        f"teamAvgEV_{suf}_rolling_avg":          AvgExitVeloRolling(c('exit_velocity_sum'), c('exit_velocity_nonnull_count')),
        f"teamHardHit_{suf}_rolling_avg":        HardHitRate(c('is_hard_hit_sum'), c('batted_events_count')),
        f"teamBarrel_{suf}_rolling_avg":         BarrelRate(c('is_barrel_sum'), c('batted_events_count')),
        f"teamGBRate_{suf}_rolling_avg":         GBRate(c('is_ground_ball_sum'), c('batted_events_count')),
    }


# ---------------------------------------------------------------------------
# Stage 2 — game-level feature blocks (each returns MLB with new columns)
# ---------------------------------------------------------------------------
def add_rest_days(mlb: pd.DataFrame, team_df_base: pd.DataFrame,
                  windows=REST_WINDOWS) -> pd.DataFrame:
    """Add rest_days and game-density (games in last N days) home/away/diff features.

    ``games_last_Nd`` counts games each team played in the trailing N days
    (current game excluded via ``closed='left'`` — no leakage).  Higher means a
    denser recent schedule (more fatigue).
    """
    rest_base = (
        team_df_base[["game_id", "team_name", "game_date"]]
        .drop_duplicates().copy()
    )
    # Day/night from the (UTC) start time before we drop it: >= 5pm ET ~ night.
    _ts = pd.to_datetime(rest_base["game_date"], utc=True, errors="coerce")
    rest_base["is_night"] = (_ts.dt.tz_convert("America/New_York").dt.hour >= 17).astype(int)
    rest_base["game_date"] = _ts.dt.tz_localize(None).dt.normalize()
    rest_base = rest_base.sort_values(["team_name", "game_date"])
    rest_base["played"] = 1

    def _games_in_window(grp: pd.DataFrame, days: int) -> pd.Series:
        return (
            grp.set_index("game_date")["played"]
            .rolling(f"{days}D", closed="left")
            .sum().fillna(0).astype(int).reset_index(drop=True)
        )

    for days in windows:
        counts = (
            rest_base.groupby("team_name", group_keys=False)
            .apply(lambda g: _games_in_window(g[["game_date", "played"]], days))
        )
        rest_base[f"games_last_{days}d"] = counts.values

    # Rest is only meaningful within a season: differencing across the winter
    # yields ~180 days (and ~555 across the missing 2020), which is not "rest".
    # Grouping by season leaves each season opener as NaN rather than an outlier.
    rest_base["_season"] = rest_base["game_date"].dt.year
    rest_base["rest_days"] = (
        rest_base.groupby(["team_name", "_season"])["game_date"].diff().dt.days
    )

    # Consecutive-games streak: games played on back-to-back calendar days ending
    # today (1 = isolated game, grows for each consecutive daily game).
    def _streak(gaps: pd.Series) -> list[int]:
        out, run = [], 1
        for d in gaps:
            run = run + 1 if d == 1 else 1
            out.append(run)
        return out
    rest_base["consecutive_games_streak"] = (
        rest_base.groupby("team_name", group_keys=False)["rest_days"]
        .apply(lambda s: pd.Series(_streak(s), index=s.index))
    )

    # Day game the day after a night game (documented fatigue penalty).
    prev_night = rest_base.groupby(["team_name", "_season"])["is_night"].shift(1)
    rest_base["day_after_night"] = (
        (rest_base["rest_days"] == 1) & (rest_base["is_night"] == 0) & (prev_night == 1)
    ).astype(int)

    rest_cols = (["rest_days"] + [f"games_last_{d}d" for d in windows]
                 + ["consecutive_games_streak", "day_after_night"])
    home = rest_base[["game_id", "team_name"] + rest_cols].rename(
        columns={"team_name": "home_name", **{c: f"home_{c}" for c in rest_cols}})
    away = rest_base[["game_id", "team_name"] + rest_cols].rename(
        columns={"team_name": "away_name", **{c: f"away_{c}" for c in rest_cols}})

    n = len(mlb)
    mlb = mlb.merge(home, on=["game_id", "home_name"], how="left")
    mlb = mlb.merge(away, on=["game_id", "away_name"], how="left")
    _assert_no_fanout(mlb, n, "rest days")
    for c in rest_cols:
        mlb[f"{c}_diff"] = mlb[f"home_{c}"] - mlb[f"away_{c}"]
    return mlb


def add_sp_rest_days(mlb: pd.DataFrame, mlb_raw: pd.DataFrame) -> pd.DataFrame:
    """Add each starting pitcher's days of rest (home/away/diff).

    Rest = calendar days since that starter's *previous start*, built from the
    game-level ``homeSP_ID``/``awaySP_ID`` across both home and away outings so a
    pitcher's timeline is continuous regardless of which side he starts on. Like
    the team ``rest_days`` this is differenced within a season (grouping by
    ``_season`` leaves each season opener as NaN rather than an offseason-length
    outlier). It is a pre-game scheduling fact — the gap to the *previous* start
    is fully known before the first pitch — so no lag/shift is needed (the same
    as-of reasoning used for team ``rest_days``).
    """
    # One row per (starter, game): stack the two SPs, carrying the side for rejoin.
    home = mlb_raw[["game_id", "game_date", "homeSP_ID"]].rename(
        columns={"homeSP_ID": "pitcher"}).assign(side="home")
    away = mlb_raw[["game_id", "game_date", "awaySP_ID"]].rename(
        columns={"awaySP_ID": "pitcher"}).assign(side="away")
    starts = pd.concat([home, away], ignore_index=True)
    starts = starts.dropna(subset=["pitcher"])
    starts["pitcher"] = starts["pitcher"].astype("int64")

    _ts = pd.to_datetime(starts["game_date"], utc=True, errors="coerce")
    starts["game_date"] = _ts.dt.tz_localize(None).dt.normalize()
    starts["_season"] = starts["game_date"].dt.year
    starts = starts.sort_values(["pitcher", "game_date"])
    starts["sp_rest_days"] = (
        starts.groupby(["pitcher", "_season"])["game_date"].diff().dt.days
    )

    rest = starts[["game_id", "side", "sp_rest_days"]]
    home_rest = rest[rest["side"] == "home"].rename(
        columns={"sp_rest_days": "home_sp_rest_days"})[["game_id", "home_sp_rest_days"]]
    away_rest = rest[rest["side"] == "away"].rename(
        columns={"sp_rest_days": "away_sp_rest_days"})[["game_id", "away_sp_rest_days"]]

    n = len(mlb)
    mlb = mlb.merge(home_rest, on="game_id", how="left")
    mlb = mlb.merge(away_rest, on="game_id", how="left")
    _assert_no_fanout(mlb, n, "SP rest days")
    mlb["sp_rest_days_diff"] = mlb["home_sp_rest_days"] - mlb["away_sp_rest_days"]
    return mlb


def add_pythagorean(mlb: pd.DataFrame, mlb_raw: pd.DataFrame,
                    window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """Add each team's Pythagenpat expected win% (rolling, lagged) and the diff.

    Pythagorean win% regresses out won-lost record luck, giving a truer estimate
    of team quality from runs scored/allowed:

        exp   = ((RS + RA) / G) ** 0.287            (Pythagenpat)
        winp  = RS**exp / (RS**exp + RA**exp)

    RS/RA are summed over the trailing ``window`` games and shifted one game, so
    tonight's result never leaks in.
    """
    home = mlb_raw[["game_id", "game_date", "home_name", "home_score", "away_score"]].rename(
        columns={"home_name": "team", "home_score": "rs", "away_score": "ra"})
    away = mlb_raw[["game_id", "game_date", "away_name", "away_score", "home_score"]].rename(
        columns={"away_name": "team", "away_score": "rs", "home_score": "ra"})
    long = pd.concat([home, away], ignore_index=True)
    long["game_date"] = pd.to_datetime(long["game_date"], utc=True, errors="coerce")
    long["g"] = 1
    # Reset each season: a team's run differential must not carry across the
    # winter (or across the missing 2020 season, which would make an April 2021
    # feature depend on September 2019 games).
    long["_season"] = long["game_date"].dt.year
    long = long.sort_values(["team", "_season", "game_date"])

    rolled = (
        long.groupby(["team", "_season"])[["rs", "ra", "g"]]
        .transform(lambda s: s.rolling(window, min_periods=5).sum().shift(1))
    )
    rs, ra, g = rolled["rs"], rolled["ra"], rolled["g"]
    exp = ((rs + ra) / g.replace(0, np.nan)).pow(0.287)
    denom = rs.pow(exp) + ra.pow(exp)
    long["pyth_winpct"] = (rs.pow(exp) / denom.replace(0, np.nan)).round(4)

    home_p = long[["game_id", "team", "pyth_winpct"]].rename(
        columns={"team": "home_name", "pyth_winpct": "home_pyth_winpct"})
    away_p = long[["game_id", "team", "pyth_winpct"]].rename(
        columns={"team": "away_name", "pyth_winpct": "away_pyth_winpct"})

    n = len(mlb)
    mlb = mlb.merge(home_p, on=["game_id", "home_name"], how="left")
    mlb = mlb.merge(away_p, on=["game_id", "away_name"], how="left")
    _assert_no_fanout(mlb, n, "pythagorean")
    mlb["pyth_winpct_diff"] = mlb["home_pyth_winpct"] - mlb["away_pyth_winpct"]
    return mlb


def add_bullpen_usage(mlb: pd.DataFrame, team_df_base: pd.DataFrame,
                      windows=BULLPEN_WINDOWS) -> pd.DataFrame:
    """Add rolling bullpen-innings usage (total IP minus starter IP), lagged 1 game."""
    bp = team_df_base[["game_id", "team_name", "game_date", "teamPitchingIP", "teamSP_IP"]].copy()
    bp["bullpen_ip"] = bp["teamPitchingIP"].fillna(0) - bp["teamSP_IP"].fillna(0)
    # Reset each season so April usage never reflects the previous September.
    bp["_season"] = pd.to_datetime(bp["game_date"], utc=True, errors="coerce").dt.year
    bp = bp.drop_duplicates(subset=["game_id", "team_name"]).sort_values(
        ["team_name", "_season", "game_date"])

    for w in windows:
        bp[f"bullpen_ip_{w}g"] = (
            bp.groupby(["team_name", "_season"])["bullpen_ip"]
            .transform(lambda s: s.rolling(w, min_periods=1).sum().shift(1))
        )

    bp_cols = [f"bullpen_ip_{w}g" for w in windows]
    home = bp[["game_id", "team_name"] + bp_cols].rename(
        columns={"team_name": "home_name", **{c: f"home_{c}" for c in bp_cols}})
    away = bp[["game_id", "team_name"] + bp_cols].rename(
        columns={"team_name": "away_name", **{c: f"away_{c}" for c in bp_cols}})

    n = len(mlb)
    mlb = mlb.merge(home, on=["game_id", "home_name"], how="left")
    mlb = mlb.merge(away, on=["game_id", "away_name"], how="left")
    _assert_no_fanout(mlb, n, "bullpen")
    for c in bp_cols:
        mlb[f"{c}_diff"] = mlb[f"home_{c}"] - mlb[f"away_{c}"]
    return mlb


# ---------------------------------------------------------------------------
# Stage 3 — starting-pitcher Statcast (DuckDB, with on-disk cache)
# ---------------------------------------------------------------------------
def build_team_game_statcast(data_dir: Path = DATA_DIR, con=None) -> pd.DataFrame:
    """Aggregate Statcast to one row per (game, batting team) — pure SQL over bronze.

    Replaces the pandas ``StatcastData.aggregate_statcast_to_game_team`` and the
    ``agg_game_team.csv`` intermediate it wrote. The batting team is the home team
    in the bottom of the inning (Statcast exposes no explicit batting-team flag).

    Fixes a defect carried by the CSV version: ``sweet_spot_count`` was summed
    over *all* pitches (fouls included) while ``batted_events_count`` counted only
    batted balls, so the derived rate mixed populations and could exceed 1.0
    (221 rows did; league mean read 0.56 against a true ~0.33). Here both the
    numerator and denominator are restricted to the batted-ball population.
    """
    con_, src, owned = _statcast_source(data_dir, con=con)
    swings, whiffs = _sql_str_list(SWING_DESCRIPTIONS), _sql_str_list(WHIFF_DESCRIPTIONS)
    # Import explicitly: ``from src.functions import *`` also exports a
    # DEFAULT_TEAM_FULLNAME, and the two copies disagree (functions maps
    # ATH -> "Athletics", StatcastData -> "Oakland Athletics"). silver.games uses
    # "Oakland Athletics" for every modelled season, so the Statcast map is the
    # one that joins correctly; taking the shadowed copy would silently strand
    # ~5.4k Athletics team-games with no Statcast features.
    from .teams import STATCAST_ABBR_TO_FULLNAME as _TEAM_MAP
    teams = ", ".join(f"('{k}', '{v}')" for k, v in _TEAM_MAP.items())

    # (value column, output prefix) — mirrors the pandas `sum_candidates` list,
    # restricted to columns Statcast actually ships.
    sum_cols = ["exit_velocity", "launch_angle", "hit_distance_sc", "bat_speed",
                "swing_length", "hc_x", "hc_y", "plate_x", "plate_z", "release_speed"]
    # COALESCE the sums to 0: SQL's SUM over an empty filtered set is NULL, but the
    # paired COUNT is 0. That asymmetry breaks the downstream Σvalue/Σcount rolling
    # means — pandas skips a NaN numerator while still averaging the 0 denominator,
    # so the window's numerator covers fewer games than its denominator and the
    # ratio inflates. It produced 268 mph "average exit velocity" for teams whose
    # window included a game with no batted-ball tracking (Tokyo Dome, Field of
    # Dreams, Monterrey, Williamsport, plus a few in-park tracking outages).
    # The sum of nothing is zero; count stays the tracking indicator.
    sum_sql = ",\n           ".join(
        f"COALESCE(ROUND(SUM({c}) FILTER (WHERE is_batted), 3), 0) AS {c}_sum,\n"
        f"           COUNT({c}) FILTER (WHERE is_batted) AS {c}_nonnull_count"
        for c in sum_cols)

    # Opposing-pitcher-hand (vs LHP / vs RHP) splits of the batting-team
    # components that feed the platoon-matched features — same definitions as
    # their unsplit parents, gated on ``p_throws``. exit_velocity is the only
    # tracked-sum we split (only teamAvgEV needs it); the counts double as their
    # own tracking indicators (0, not NULL, when a hand went unfaced).
    _hands = (("vsL", "L"), ("vsR", "R"))
    tgs_split = ",\n           ".join(
        f"""COUNT(pitch_number) FILTER (WHERE p_throws='{h}')                                   AS pitch_count_{s},
           COUNT(*) FILTER (WHERE (description IN {whiffs} OR description='called_strike') AND p_throws='{h}') AS csw_count_{s},
           COUNT(*) FILTER (WHERE is_batted AND launch_angle BETWEEN 8 AND 32 AND p_throws='{h}') AS sweet_spot_count_{s},
           COALESCE(ROUND(SUM(exit_velocity) FILTER (WHERE is_batted AND p_throws='{h}'), 3), 0)   AS exit_velocity_sum_{s},
           COUNT(exit_velocity) FILTER (WHERE is_batted AND p_throws='{h}')                       AS exit_velocity_nonnull_count_{s},
           COUNT(*) FILTER (WHERE is_batted AND exit_velocity >= {HARD_HIT_MPH} AND p_throws='{h}')  AS is_hard_hit_sum_{s},
           COUNT(*) FILTER (WHERE is_batted AND launch_speed_angle = {BARREL_CODE} AND p_throws='{h}') AS is_barrel_sum_{s},
           COUNT(*) FILTER (WHERE is_batted AND bb_type = 'ground_ball' AND p_throws='{h}')        AS is_ground_ball_sum_{s},
           COUNT(exit_velocity) FILTER (WHERE is_batted AND p_throws='{h}')                       AS batted_events_count_{s}"""
        for s, h in _hands)

    sql = f"""
    WITH tmap(abbr, full_name) AS (VALUES {teams}),
    base AS (
        SELECT CAST(game_date AS DATE) AS game_date, game_pk, pitch_number, p_throws,
               (lower(inning_topbot) = 'bot')                    AS bat_is_home,
               CASE WHEN lower(inning_topbot)='bot' THEN home_team ELSE away_team END AS team_abbr,
               CASE WHEN lower(inning_topbot)='bot' THEN away_team ELSE home_team END AS opp_abbr,
               description, type, events, bb_type, launch_speed_angle,
               launch_speed AS exit_velocity, launch_angle, hit_distance_sc,
               bat_speed, swing_length, hc_x, hc_y, plate_x, plate_z, release_speed,
               -- batted-ball population: tracked exit velocity and not a foul
               (launch_speed IS NOT NULL AND coalesce(description,'') <> 'foul') AS is_batted
        FROM {src}
    )
    SELECT game_date, game_pk,
           coalesce(t.full_name, b.team_abbr) AS team,
           coalesce(o.full_name, b.opp_abbr)  AS opponent,
           CAST(bat_is_home AS INTEGER)       AS is_home,
           COUNT(pitch_number)                                        AS pitch_count,
           COUNT(*) FILTER (WHERE description IN {swings})            AS swing_count,
           COUNT(*) FILTER (WHERE description IN {whiffs})            AS whiff_count,
           COUNT(*) FILTER (WHERE description IN {whiffs}
                              OR description = 'called_strike')       AS csw_count,
           -- FIXED: restricted to batted balls so it shares the denominator's population
           COUNT(*) FILTER (WHERE is_batted
                              AND launch_angle BETWEEN 8 AND 32)      AS sweet_spot_count,
           {sum_sql},
           COUNT(*) FILTER (WHERE is_batted AND exit_velocity >= {HARD_HIT_MPH})     AS is_hard_hit_sum,
           COUNT(*) FILTER (WHERE is_batted AND launch_speed_angle = {BARREL_CODE})  AS is_barrel_sum,
           COUNT(*) FILTER (WHERE is_batted AND events ILIKE '%home_run%')           AS is_hr_sum,
           COUNT(*) FILTER (WHERE is_batted AND type LIKE '%X%')                     AS is_in_play_sum,
           COUNT(*) FILTER (WHERE is_batted AND bb_type = 'ground_ball')             AS is_ground_ball_sum,
           COUNT(*) FILTER (WHERE is_batted AND bb_type = 'line_drive')              AS is_line_drive_sum,
           COUNT(*) FILTER (WHERE is_batted AND bb_type = 'fly_ball')                AS is_fly_ball_sum,
           COUNT(*) FILTER (WHERE is_batted AND bb_type = 'popup')                   AS is_popup_sum,
           COUNT(exit_velocity) FILTER (WHERE is_batted)                             AS batted_events_count,
           {tgs_split}
    FROM base b
    LEFT JOIN tmap t ON t.abbr = b.team_abbr
    LEFT JOIN tmap o ON o.abbr = b.opp_abbr
    GROUP BY game_date, game_pk, team, opponent, is_home
    ORDER BY game_date, game_pk, is_home
    """
    out = con_.execute(sql).df()
    if owned:
        con_.close()
    return out


def _load_gold(table: str, builder, cache: bool = True, con=None) -> pd.DataFrame:
    """Read ``gold.<table>`` from the warehouse, materialising it if absent.

    Replaces the old parquet caches keyed on file mtime. DuckDB is the cache:
    presence of the table *is* the cache hit, so a stray ``touch`` on an input
    can no longer invalidate ten minutes of work, and two processes can't
    disagree about which copy is current.
    """
    from .warehouse import connect
    owned = con is None
    if owned:
        con = connect()  # read-write: may need to materialise
    try:
        exists = con.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema='gold' AND table_name=?", [table]).fetchone()[0]
        if cache and exists:
            return con.execute(f"SELECT * FROM gold.{table}").df()
        df = builder(con)
        if cache:
            con.execute("CREATE SCHEMA IF NOT EXISTS gold")
            con.register("_gold_tmp", df)
            con.execute(f"CREATE OR REPLACE TABLE gold.{table} AS SELECT * FROM _gold_tmp")
            con.unregister("_gold_tmp")
            # Record it, so on-demand materialisation is visible to the freshness
            # contract rather than leaving meta.build_state silently out of date.
            from .warehouse import record_build
            record_build(con, "gold", f"gold.{table}")
        return df
    finally:
        if owned:
            con.close()


def _sp_cache_is_fresh(cache_path: Path, data_dir: Path) -> bool:
    """True if the cache exists and is newer than all raw inputs it depends on."""
    if not cache_path.exists():
        return False
    cache_mtime = cache_path.stat().st_mtime
    raw_files = glob.glob(str(data_dir / "raw/statcast/*.csv"))
    mlb_csv = data_dir / "MLB2021_2024New.csv"
    inputs = raw_files + ([str(mlb_csv)] if mlb_csv.exists() else [])
    return bool(inputs) and all(os.path.getmtime(f) <= cache_mtime for f in inputs)


def build_sp_statcast_game_aggregate(mlb_raw: pd.DataFrame, data_dir: Path = DATA_DIR, con=None) -> pd.DataFrame:
    """Aggregate Statcast to per-(game_pk, game_date, pitcher) sums for the starters.

    Runs as one DuckDB query streamed out-of-core. Only pitches thrown by that
    game's two starting pitchers are kept (via homeSP_ID/awaySP_ID). ``*_sum``
    and non-null ``*_n`` counts let the rolling step form Σvalue/Σcount means.
    """
    con, src, _owned = _statcast_source(data_dir, con=con)
    sp_ids = mlb_raw[["game_pk", "homeSP_ID", "awaySP_ID"]].drop_duplicates()
    con.register("sp_ids", sp_ids)
    swings, whiffs = _sql_str_list(SWING_DESCRIPTIONS), _sql_str_list(WHIFF_DESCRIPTIONS)
    sql = f"""
    WITH sp AS (
        SELECT s.* FROM {src} s
        JOIN sp_ids i ON s.game_pk = i.game_pk
                     AND (s.pitcher = i.homeSP_ID OR s.pitcher = i.awaySP_ID)
    )
    SELECT game_pk, CAST(game_date AS DATE) AS game_date, pitcher,
           COUNT(type)                                  AS sp_pitch_n,
           SUM(release_speed)                           AS sp_velo_sum,
           COUNT(release_speed)                         AS sp_velo_n,
           SUM(effective_speed)                         AS sp_eff_sum,
           COUNT(effective_speed)                       AS sp_eff_n,
           -- Fastball-only perceived velo (Statcast effective_speed folds in extension)
           SUM(effective_speed)   FILTER (WHERE pitch_type IN ('FF','SI','FT','FA'))  AS sp_eff_fb_sum,
           COUNT(effective_speed) FILTER (WHERE pitch_type IN ('FF','SI','FT','FA'))  AS sp_eff_fb_n,
           -- Fastball induced movement magnitude (feet; pfx_* already exclude gravity)
           SUM(SQRT(pfx_x*pfx_x + pfx_z*pfx_z))
               FILTER (WHERE pitch_type IN ('FF','SI','FT','FA') AND pfx_x IS NOT NULL AND pfx_z IS NOT NULL) AS sp_ivm_fb_sum,
           COUNT(*)
               FILTER (WHERE pitch_type IN ('FF','SI','FT','FA') AND pfx_x IS NOT NULL AND pfx_z IS NOT NULL) AS sp_ivm_fb_n,
           SUM(release_spin_rate)                       AS sp_spin_sum,
           COUNT(release_spin_rate)                     AS sp_spin_n,
           SUM(release_extension)                       AS sp_ext_sum,
           COUNT(release_extension)                     AS sp_ext_n,
           SUM(pfx_z)                                   AS sp_pfxz_sum,
           COUNT(pfx_z)                                 AS sp_pfxz_n,
           SUM(pfx_x)                                   AS sp_pfxx_sum,
           COUNT(pfx_x)                                 AS sp_pfxx_n,
           SUM(api_break_z_with_gravity)                AS sp_breakz_sum,
           COUNT(api_break_z_with_gravity)              AS sp_breakz_n,
           SUM(api_break_x_arm)                         AS sp_breakx_sum,
           COUNT(api_break_x_arm)                       AS sp_breakx_n,
           SUM(arm_angle)                               AS sp_arm_sum,
           COUNT(arm_angle)                             AS sp_arm_n,
           COUNT(*) FILTER (WHERE description IN {swings})                       AS sp_swing_n,
           COUNT(*) FILTER (WHERE description IN {whiffs})                       AS sp_whiff_n,
           COUNT(*) FILTER (WHERE description IN {whiffs} OR description='called_strike') AS sp_csw_n,
           COUNT(*) FILTER (WHERE type = 'X')                                    AS sp_batted_n,
           COUNT(*) FILTER (WHERE type = 'X' AND launch_speed >= {HARD_HIT_MPH}) AS sp_hard_hit_n,
           COUNT(*) FILTER (WHERE type = 'X' AND launch_speed_angle = {BARREL_CODE}) AS sp_barrel_n,
           SUM(estimated_woba_using_speedangle)         AS sp_xwoba_sum,
           COUNT(estimated_woba_using_speedangle)       AS sp_xwoba_n,
           -- Full xwOBA-allowed components (incl. K/BB) for xERA: use xwOBACON on
           -- balls in play, actual woba_value otherwise, over all PA-ending events.
           SUM(CASE WHEN woba_denom > 0
                    THEN (CASE WHEN type = 'X' AND estimated_woba_using_speedangle IS NOT NULL
                               THEN estimated_woba_using_speedangle ELSE woba_value END)
                    ELSE 0 END)                          AS sp_xwobafull_num,
           SUM(woba_denom)                               AS sp_wobadenom_sum
    FROM sp
    GROUP BY 1, 2, 3
    """
    sp_game = con.execute(sql).df()
    if _owned:
        con.close()
    return sp_game


def load_sp_statcast_game_aggregate(mlb_raw: pd.DataFrame, data_dir: Path = DATA_DIR,
                                    cache: bool = True, con=None) -> pd.DataFrame:
    """Return the SP per-start aggregate from ``gold`` (materialise if absent)."""
    return _load_gold(
        "sp_game_statcast", lambda c: build_sp_statcast_game_aggregate(mlb_raw, data_dir, con=c),
        cache=cache, con=con)


def add_sp_statcast(mlb: pd.DataFrame, mlb_raw: pd.DataFrame,
                    data_dir: Path = DATA_DIR, window: int = SP_WINDOW,
                    cache: bool = True, con=None) -> pd.DataFrame:
    """Add rolling-``window``-start SP stuff-quality metrics (home/away/diff)."""
    sp_game = load_sp_statcast_game_aggregate(mlb_raw, data_dir, cache=cache, con=con)

    sum_cols = [c for c in sp_game.columns if c not in ("game_pk", "game_date", "pitcher")]
    # Reset each season so a starter's window never spans the missing 2020 year.
    sp_game = sp_game.copy()
    sp_game["_season"] = pd.to_datetime(sp_game["game_date"], errors="coerce").dt.year
    sp_game = sp_game.sort_values(["pitcher", "_season", "game_date"])
    rolled = (
        sp_game.groupby(["pitcher", "_season"], sort=False)[sum_cols]
        .transform(lambda s: s.rolling(window, min_periods=1).sum().shift(1))
    )
    rolled.columns = [f"{c}_r" for c in sum_cols]

    sp = pd.DataFrame({"game_pk": sp_game["game_pk"], "pitcher": sp_game["pitcher"]})
    sp["teamSP_sc_velo"]       = _safe_div(rolled["sp_velo_sum_r"],   rolled["sp_velo_n_r"])
    sp["teamSP_sc_eff_speed"]  = _safe_div(rolled["sp_eff_sum_r"],    rolled["sp_eff_n_r"])
    sp["teamSP_sc_spin"]       = _safe_div(rolled["sp_spin_sum_r"],   rolled["sp_spin_n_r"])
    sp["teamSP_sc_ext"]        = _safe_div(rolled["sp_ext_sum_r"],    rolled["sp_ext_n_r"])
    sp["teamSP_sc_pfx_z"]      = _safe_div(rolled["sp_pfxz_sum_r"],   rolled["sp_pfxz_n_r"])
    sp["teamSP_sc_pfx_x"]      = _safe_div(rolled["sp_pfxx_sum_r"],   rolled["sp_pfxx_n_r"])
    sp["teamSP_sc_break_z"]    = _safe_div(rolled["sp_breakz_sum_r"], rolled["sp_breakz_n_r"])
    sp["teamSP_sc_break_x"]    = _safe_div(rolled["sp_breakx_sum_r"], rolled["sp_breakx_n_r"])
    # teamSP_sc_arm_angle dropped: Statcast only publishes arm_angle from ~2020,
    # leaving it 57% null (all of 2016-2019) and mostly median-fill.
    sp["teamSP_sc_whiff_rate"] = _safe_div(rolled["sp_whiff_n_r"],    rolled["sp_swing_n_r"])
    sp["teamSP_sc_csw_rate"]   = _safe_div(rolled["sp_csw_n_r"],      rolled["sp_pitch_n_r"])
    sp["teamSP_sc_hard_hit"]   = _safe_div(rolled["sp_hard_hit_n_r"], rolled["sp_batted_n_r"])
    sp["teamSP_sc_barrel"]     = _safe_div(rolled["sp_barrel_n_r"],   rolled["sp_batted_n_r"])
    # teamSP_sc_xwoba dropped: it is xwOBA-on-contact allowed and correlated
    # r=0.999 with teamSP_sc_xera below. The pitcher side keeps xERA; the batter
    # side keeps its own xwOBA (teamxwOBA, from bat_xwoba_num / bat_woba_den).
    # Fastball-only perceived velocity (mph) and induced movement magnitude (inches).
    sp["teamSP_sc_eff_speed_fb"]    = _safe_div(rolled["sp_eff_fb_sum_r"], rolled["sp_eff_fb_n_r"])
    sp["teamSP_sc_induced_move_fb"] = (12.0 * _safe_div(rolled["sp_ivm_fb_sum_r"], rolled["sp_ivm_fb_n_r"])).round(3)
    # xERA: full xwOBA-allowed (incl. K/BB) rescaled to the ERA scale via league
    # anchors (lgwOBA .320 -> lgERA 4.30, ~30 ERA runs per wOBA point). The map is
    # monotonic, so the tree model uses its ordering; the ERA scale is cosmetic.
    _xwoba_full = _safe_div(rolled["sp_xwobafull_num_r"], rolled["sp_wobadenom_sum_r"])
    sp["teamSP_sc_xera"] = (4.30 + (_xwoba_full - 0.320) * 30.0).round(3)

    stat_cols = [c for c in sp.columns if c.startswith("teamSP_sc_")]

    # Join home & away SP metrics on game_id (dedup lookup so no fan-out).
    home = (
        mlb_raw[["game_id", "game_pk", "homeSP_ID"]].drop_duplicates(subset=["game_id"])
        .merge(sp, left_on=["game_pk", "homeSP_ID"], right_on=["game_pk", "pitcher"], how="left")
        .drop(columns=["game_pk", "homeSP_ID", "pitcher"])
        .rename(columns={c: f"home_{c}" for c in stat_cols})
    )
    away = (
        mlb_raw[["game_id", "game_pk", "awaySP_ID"]].drop_duplicates(subset=["game_id"])
        .merge(sp, left_on=["game_pk", "awaySP_ID"], right_on=["game_pk", "pitcher"], how="left")
        .drop(columns=["game_pk", "awaySP_ID", "pitcher"])
        .rename(columns={c: f"away_{c}" for c in stat_cols})
    )

    n = len(mlb)
    mlb = mlb.merge(home, on="game_id", how="left")
    mlb = mlb.merge(away, on="game_id", how="left")
    _assert_no_fanout(mlb, n, "SP Statcast")
    for c in stat_cols:
        mlb[f"{c}_diff"] = mlb[f"home_{c}"] - mlb[f"away_{c}"]
    # sp_arm_angle_missing dropped alongside teamSP_sc_arm_angle: with the feature
    # gone the flag has no referent, and it degenerates into a pre-2020 era
    # indicator that would let the model fit era-specific base rates.
    return mlb


# ---------------------------------------------------------------------------
# Stage 3b — starting-pitcher Stuff+ / Location+ (rolling, from src.pitch_plus)
# ---------------------------------------------------------------------------
# The rolling Stuff+/Location+ table is already lag=1 by construction (built in
# SQL by src.pitch_plus), so unlike add_sp_statcast this block does no rolling in
# pandas — it is a pure home/away lookup + diff, mirroring the join there.
SP_PLUS_METRICS = [
    "rolling_stuff_plus_3", "rolling_stuff_plus_5", "rolling_stuff_plus_10",
    "rolling_stuff_plus_season", "rolling_stuff_plus_career",
    "rolling_location_plus_3", "rolling_location_plus_5", "rolling_location_plus_10",
    "rolling_location_plus_season", "rolling_location_plus_career",
]


def _load_sp_plus_rolling(con=None) -> pd.DataFrame | None:
    """Return ``gold.pitcher_rolling_plus_metrics`` (per starter-game), or ``None``.

    ``None`` (with a warning) when the table has not been built — run
    ``python -m src.pitch_plus`` first. Reuses a caller's warehouse connection
    when present, else opens the warehouse read-only.
    """
    from .warehouse import connect as _wconnect
    owned = con is None
    if owned:
        con = _wconnect(read_only=True)
    try:
        exists = con.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema='gold' AND table_name='pitcher_rolling_plus_metrics'"
        ).fetchone()[0]
        if not exists:
            print("  [add_sp_plus] gold.pitcher_rolling_plus_metrics missing — "
                  "skipping SP Stuff+/Location+ (run: python -m src.pitch_plus)")
            return None
        cols = ", ".join(["game_pk", "pitcher_id"] + SP_PLUS_METRICS)
        return con.execute(f"SELECT {cols} FROM gold.pitcher_rolling_plus_metrics").df()
    finally:
        if owned:
            con.close()


def add_sp_plus(mlb: pd.DataFrame, mlb_raw: pd.DataFrame, con=None) -> pd.DataFrame:
    """Add each game's home/away starter rolling Stuff+/Location+ (and diffs).

    Home/away starters are resolved via ``homeSP_ID``/``awaySP_ID`` (the same
    authoritative identity ``add_sp_statcast`` uses), so relief appearances never
    enter. No-ops (returns ``mlb`` unchanged) if the gold table is absent.
    """
    roll = _load_sp_plus_rolling(con=con)
    if roll is None:
        return mlb

    # SP_stuff_plus_3, SP_location_plus_season, … (drop the "rolling_" prefix)
    base = {m: "SP_" + m[len("rolling_"):] for m in SP_PLUS_METRICS}
    sp = roll.rename(columns=base)
    stat_cols = list(base.values())

    home = (
        mlb_raw[["game_id", "game_pk", "homeSP_ID"]].drop_duplicates(subset=["game_id"])
        .merge(sp, left_on=["game_pk", "homeSP_ID"], right_on=["game_pk", "pitcher_id"], how="left")
        .drop(columns=["game_pk", "homeSP_ID", "pitcher_id"])
        .rename(columns={c: f"home_{c}" for c in stat_cols})
    )
    away = (
        mlb_raw[["game_id", "game_pk", "awaySP_ID"]].drop_duplicates(subset=["game_id"])
        .merge(sp, left_on=["game_pk", "awaySP_ID"], right_on=["game_pk", "pitcher_id"], how="left")
        .drop(columns=["game_pk", "awaySP_ID", "pitcher_id"])
        .rename(columns={c: f"away_{c}" for c in stat_cols})
    )

    n = len(mlb)
    mlb = mlb.merge(home, on="game_id", how="left")
    mlb = mlb.merge(away, on="game_id", how="left")
    _assert_no_fanout(mlb, n, "SP Stuff+/Location+")
    for c in stat_cols:
        mlb[f"{c}_diff"] = mlb[f"home_{c}"] - mlb[f"away_{c}"]
    return mlb


# ---------------------------------------------------------------------------
# Stage 3c — starting-pitcher tunneling (rolling, from src.pitch_tunnel)
# ---------------------------------------------------------------------------
# gold.pitch_tunnel_rolling is already lag=1 by construction, so like add_sp_plus
# this is a pure home/away lookup + diff. A curated subset of the 45 rolling
# columns is surfaced (overall/weighted at a few windows + the named pairs and
# components season-to-date); the rest stay in the gold table.
SP_TUNNEL_METRICS = [
    "rolling_overall_tunnel_score_5", "rolling_overall_tunnel_score_10",
    "rolling_overall_tunnel_score_season", "rolling_weighted_tunnel_score_season",
    "rolling_fb_slider_tunnel_season", "rolling_fb_change_tunnel_season",
    "rolling_fb_curve_tunnel_season", "rolling_fb_splitter_tunnel_season",
    "rolling_late_break_score_season", "rolling_trajectory_similarity_season",
]


def _load_sp_tunnel_rolling(con=None) -> pd.DataFrame | None:
    """Return curated ``gold.pitch_tunnel_rolling`` columns, or ``None`` if absent."""
    from .warehouse import connect as _wconnect
    owned = con is None
    if owned:
        con = _wconnect(read_only=True)
    try:
        exists = con.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema='gold' AND table_name='pitch_tunnel_rolling'"
        ).fetchone()[0]
        if not exists:
            print("  [add_sp_tunnel] gold.pitch_tunnel_rolling missing — skipping SP "
                  "tunneling (run: python -m src.pitch_tunnel)")
            return None
        cols = ", ".join(["game_pk", "pitcher_id"] + SP_TUNNEL_METRICS)
        return con.execute(f"SELECT {cols} FROM gold.pitch_tunnel_rolling").df()
    finally:
        if owned:
            con.close()


def add_sp_tunnel(mlb: pd.DataFrame, mlb_raw: pd.DataFrame, con=None) -> pd.DataFrame:
    """Add each game's home/away starter rolling tunneling scores (and diffs).

    Starters resolved via ``homeSP_ID``/``awaySP_ID`` (relief never enters).
    No-ops (returns ``mlb`` unchanged) if the gold table is absent.
    """
    roll = _load_sp_tunnel_rolling(con=con)
    if roll is None:
        return mlb

    base = {m: "SP_" + m[len("rolling_"):] for m in SP_TUNNEL_METRICS}
    sp = roll.rename(columns=base)
    stat_cols = list(base.values())

    home = (
        mlb_raw[["game_id", "game_pk", "homeSP_ID"]].drop_duplicates(subset=["game_id"])
        .merge(sp, left_on=["game_pk", "homeSP_ID"], right_on=["game_pk", "pitcher_id"], how="left")
        .drop(columns=["game_pk", "homeSP_ID", "pitcher_id"])
        .rename(columns={c: f"home_{c}" for c in stat_cols})
    )
    away = (
        mlb_raw[["game_id", "game_pk", "awaySP_ID"]].drop_duplicates(subset=["game_id"])
        .merge(sp, left_on=["game_pk", "awaySP_ID"], right_on=["game_pk", "pitcher_id"], how="left")
        .drop(columns=["game_pk", "awaySP_ID", "pitcher_id"])
        .rename(columns={c: f"away_{c}" for c in stat_cols})
    )

    n = len(mlb)
    mlb = mlb.merge(home, on="game_id", how="left")
    mlb = mlb.merge(away, on="game_id", how="left")
    _assert_no_fanout(mlb, n, "SP tunneling")
    for c in stat_cols:
        mlb[f"{c}_diff"] = mlb[f"home_{c}"] - mlb[f"away_{c}"]
    return mlb


# ---------------------------------------------------------------------------
# Stage 3d — lineup Swing Decision+ (hitter-side, from src.swing_decision)
# ---------------------------------------------------------------------------
# gold.swing_decision_lineup is already lag=1 (rolling hitter form) and PA-weighted
# over each side's actual 9 hitters, so this is a pure home/away lookup + diff.
LINEUP_SD_METRICS = [
    "lineup_decision_quality_plus_season", "lineup_decision_quality_plus_10",
    "lineup_decision_quality_plus_45",
    "lineup_chase_decision_plus_season", "lineup_chase_decision_plus_45",
    "lineup_two_strike_decision_plus_season", "lineup_two_strike_decision_plus_45",
    "lineup_take_quality_plus_season", "lineup_take_quality_plus_45",
]


def _load_lineup_sd(con=None) -> pd.DataFrame | None:
    """Return ``gold.swing_decision_lineup`` (per game/side), or ``None`` if absent."""
    from .warehouse import connect as _wconnect
    owned = con is None
    if owned:
        con = _wconnect(read_only=True)
    try:
        exists = con.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema='gold' AND table_name='swing_decision_lineup'"
        ).fetchone()[0]
        if not exists:
            print("  [add_lineup_swing_decision] gold.swing_decision_lineup missing — "
                  "skipping lineup Swing Decision+ (run: python -m src.swing_decision)")
            return None
        cols = ", ".join(["game_pk", "is_home"] + LINEUP_SD_METRICS)
        return con.execute(f"SELECT {cols} FROM gold.swing_decision_lineup").df()
    finally:
        if owned:
            con.close()


def add_lineup_swing_decision(mlb: pd.DataFrame, mlb_raw: pd.DataFrame, con=None) -> pd.DataFrame:
    """Add each game's home/away lineup Swing Decision+ (and diffs).

    No-ops (returns ``mlb`` unchanged) if the gold table is absent.
    """
    lin = _load_lineup_sd(con=con)
    if lin is None:
        return mlb
    home = (lin[lin["is_home"]][["game_pk"] + LINEUP_SD_METRICS]
            .rename(columns={m: f"home_{m}" for m in LINEUP_SD_METRICS}))
    away = (lin[~lin["is_home"]][["game_pk"] + LINEUP_SD_METRICS]
            .rename(columns={m: f"away_{m}" for m in LINEUP_SD_METRICS}))
    merged = home.merge(away, on="game_pk", how="outer")
    key = mlb_raw[["game_id", "game_pk"]].drop_duplicates(subset=["game_id"])
    merged = key.merge(merged, on="game_pk", how="left").drop(columns="game_pk")

    n = len(mlb)
    mlb = mlb.merge(merged, on="game_id", how="left")
    _assert_no_fanout(mlb, n, "lineup Swing Decision+")
    for m in LINEUP_SD_METRICS:
        mlb[f"{m}_diff"] = mlb[f"home_{m}"] - mlb[f"away_{m}"]
    return mlb


# ---------------------------------------------------------------------------
# Stage 4 — starting-pitcher × opposing-lineup matchup (platoon projection)
# ---------------------------------------------------------------------------
def build_sp_platoon_aggregate(mlb_raw: pd.DataFrame, data_dir: Path = DATA_DIR, con=None) -> pd.DataFrame:
    """Per-(game_pk, game_date, pitcher, batter-hand) wOBA/xwOBA allowed by each SP.

    DuckDB query streamed out-of-core. Only the two starting pitchers' PA-ending
    pitches are kept, split by batter handedness for platoon splits.
    """
    con, src, _owned = _statcast_source(data_dir, con=con)
    sp_ids = mlb_raw[["game_pk", "homeSP_ID", "awaySP_ID"]].drop_duplicates()
    con.register("sp_ids", sp_ids)
    sql = f"""
    WITH sp AS (
        SELECT s.* FROM {src} s
        JOIN sp_ids i ON s.game_pk = i.game_pk
                     AND (s.pitcher = i.homeSP_ID OR s.pitcher = i.awaySP_ID)
        WHERE s.woba_denom > 0
    )
    SELECT game_pk, CAST(game_date AS DATE) AS game_date, pitcher, stand,
           SUM(woba_value) AS sp_woba_num,
           SUM(woba_denom) AS sp_woba_den,
           SUM(CASE WHEN type = 'X' AND estimated_woba_using_speedangle IS NOT NULL
                    THEN estimated_woba_using_speedangle ELSE woba_value END) AS sp_xwoba_num
    FROM sp
    GROUP BY 1, 2, 3, 4
    """
    agg = con.execute(sql).df()
    if _owned:
        con.close()
    return agg


def load_sp_platoon_aggregate(mlb_raw: pd.DataFrame, data_dir: Path = DATA_DIR,
                              cache: bool = True, con=None) -> pd.DataFrame:
    """Return the SP platoon aggregate from ``gold`` (materialise if absent)."""
    return _load_gold(
        "sp_platoon", lambda c: build_sp_platoon_aggregate(mlb_raw, data_dir, con=c),
        cache=cache, con=con)


def add_sp_lineup_matchup(mlb: pd.DataFrame, mlb_raw: pd.DataFrame,
                          data_dir: Path = DATA_DIR, window: int = SP_WINDOW,
                          cache: bool = True, con=None) -> pd.DataFrame:
    """Add each starter's projected xwOBA-allowed against the *opposing lineup*.

    Combines the SP's rolling platoon splits (xwOBA vs LHB / vs RHB over prior
    starts, lag=1) with the opponent lineup's left-handed PA share
    (``*_teamLHBfrac_rolling_avg``, already on ``mlb``):

        SP_proj_xwOBA_vs_lineup = xwOBA_vsL · oppLHB% + xwOBA_vsR · (1 − oppLHB%)

    A higher projected xwOBA-allowed means that starter is expected to be hit
    harder by the specific lineup he faces tonight. Both inputs are lagged, so
    there is no lookahead.
    """
    agg = load_sp_platoon_aggregate(mlb_raw, data_dir, cache=cache, con=con)

    # Rolling xwOBA-allowed per (pitcher, batter-hand) over prior starts.
    agg = agg.sort_values(["pitcher", "stand", "game_date"])
    rolled = (
        agg.groupby(["pitcher", "stand"], sort=False, observed=True)[["sp_xwoba_num", "sp_woba_den"]]
        .transform(lambda s: s.rolling(window, min_periods=1).sum().shift(1))
    )
    agg["sp_xwoba_allowed"] = _safe_div(rolled["sp_xwoba_num"], rolled["sp_woba_den"])

    piv = (
        agg.pivot_table(index=["game_pk", "pitcher"], columns="stand", values="sp_xwoba_allowed", observed=True)
        .rename(columns={"L": "sp_xwoba_vsL", "R": "sp_xwoba_vsR"})
        .reset_index()
    )
    for col in ("sp_xwoba_vsL", "sp_xwoba_vsR"):
        if col not in piv.columns:
            piv[col] = np.nan
    piv = piv[["game_pk", "pitcher", "sp_xwoba_vsL", "sp_xwoba_vsR"]]

    def _side(id_col: str, prefix: str) -> pd.DataFrame:
        return (
            mlb_raw[["game_id", "game_pk", id_col]].drop_duplicates(subset=["game_id"])
            .merge(piv, left_on=["game_pk", id_col], right_on=["game_pk", "pitcher"], how="left")
            .drop(columns=["game_pk", id_col, "pitcher"])
            .rename(columns={"sp_xwoba_vsL": f"{prefix}_sp_xwoba_vsL",
                             "sp_xwoba_vsR": f"{prefix}_sp_xwoba_vsR"})
        )

    n = len(mlb)
    mlb = mlb.merge(_side("homeSP_ID", "home"), on="game_id", how="left")
    mlb = mlb.merge(_side("awaySP_ID", "away"), on="game_id", how="left")
    _assert_no_fanout(mlb, n, "SP platoon matchup")

    # Opponent lineup left-handed PA share (already pivoted onto mlb).
    home_L = mlb["home_teamLHBfrac_rolling_avg"]
    away_L = mlb["away_teamLHBfrac_rolling_avg"]

    # Home SP faces the AWAY lineup; away SP faces the HOME lineup.
    mlb["homeSP_proj_xwOBA_vs_lineup"] = (
        mlb["home_sp_xwoba_vsL"] * away_L + mlb["home_sp_xwoba_vsR"] * (1 - away_L)
    ).round(4)
    mlb["awaySP_proj_xwOBA_vs_lineup"] = (
        mlb["away_sp_xwoba_vsL"] * home_L + mlb["away_sp_xwoba_vsR"] * (1 - home_L)
    ).round(4)
    # Positive => away SP gets hit harder than home SP => favors the home team.
    mlb["sp_matchup_xwOBA_diff"] = (
        mlb["awaySP_proj_xwOBA_vs_lineup"] - mlb["homeSP_proj_xwOBA_vs_lineup"]
    ).round(4)
    return mlb


# ---------------------------------------------------------------------------
# Stage 5 — batting platoon matchup (offense vs the opposing starter's hand)
# ---------------------------------------------------------------------------
def _starter_hand_map(mlb_raw: pd.DataFrame, data_dir: Path = DATA_DIR, con=None) -> pd.DataFrame:
    """Per-game throwing hand of each starter, keyed by game_id.

    One hand per pitcher via ``mode(p_throws)`` over all their pitches (mirrors
    lineup_pipeline's ``sp_hand``; the mode guards the lone switch-pitcher), then
    mapped onto that game's ``homeSP_ID`` / ``awaySP_ID``. This is known before
    first pitch, so using it to pick a lagged rolling split introduces no leakage.
    """
    con_, src, owned = _statcast_source(data_dir, con=con)
    hand = con_.execute(
        f"SELECT pitcher, mode(p_throws) AS throws FROM {src} "
        "WHERE p_throws IS NOT NULL GROUP BY pitcher").df()
    if owned:
        con_.close()
    h = dict(zip(hand["pitcher"], hand["throws"]))
    out = mlb_raw[["game_id", "homeSP_ID", "awaySP_ID"]].drop_duplicates(subset=["game_id"]).copy()
    out["home_sp_throws"] = out["homeSP_ID"].map(h)
    out["away_sp_throws"] = out["awaySP_ID"].map(h)
    return out[["game_id", "home_sp_throws", "away_sp_throws"]]


def add_batting_platoon_matchup(mlb: pd.DataFrame, team_df: pd.DataFrame,
                                mlb_raw: pd.DataFrame, data_dir: Path = DATA_DIR,
                                con=None) -> pd.DataFrame:
    """Add each Statcast batting rate matched to the opposing starter's hand.

    For every metric in PLATOON_SPLIT_METRICS, each team's lagged rolling split
    (vs LHP / vs RHP) is selected by the hand of the starter it faces tonight —
    the home offense vs the *away* starter, the away offense vs the *home*
    starter — and differenced home-minus-away into ``teamX_vsSPhand_rolling_avg_diff``.
    A positive value means the home offense holds the bigger platoon-matched edge.

    The vs-L / vs-R columns are intermediates: they are pivoted on, consumed, and
    dropped, so only the single matched diff per metric survives as a feature.
    When a starter's hand is unknown the matched value is NaN (the tree models
    take NaN natively) rather than silently defaulting to one side.
    """
    hand_bases = [f"{m}_{s}" for m in PLATOON_SPLIT_METRICS for s in ("vsL", "vsR")]
    mlb = add_home_away_team_stat(mlb, team_df, stat_cols=hand_bases, add_diff=False)

    hands = _starter_hand_map(mlb_raw, data_dir, con=con)
    n = len(mlb)
    mlb = mlb.merge(hands, on="game_id", how="left")
    _assert_no_fanout(mlb, n, "starter hand")

    away_L, away_R = mlb["away_sp_throws"].eq("L"), mlb["away_sp_throws"].eq("R")
    home_L, home_R = mlb["home_sp_throws"].eq("L"), mlb["home_sp_throws"].eq("R")
    drop: list[str] = []
    for m in PLATOON_SPLIT_METRICS:
        hL, hR = f"home_{m}_vsL_rolling_avg", f"home_{m}_vsR_rolling_avg"
        aL, aR = f"away_{m}_vsL_rolling_avg", f"away_{m}_vsR_rolling_avg"
        # Home offense faces the away starter; away offense faces the home starter.
        home_matched = np.select([away_L, away_R], [mlb[hL], mlb[hR]], default=np.nan)
        away_matched = np.select([home_L, home_R], [mlb[aL], mlb[aR]], default=np.nan)
        mlb[f"{m}_vsSPhand_rolling_avg_diff"] = np.round(home_matched - away_matched, 4)
        drop += [hL, hR, aL, aR]
    return mlb.drop(columns=drop + ["home_sp_throws", "away_sp_throws"])


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def build_dataset(data_dir: Path = DATA_DIR, window: int = ROLLING_WINDOW,
                  sp_window: int = SP_WINDOW, bullpen_windows=BULLPEN_WINDOWS,
                  rest_windows=REST_WINDOWS, cache: bool = True, con=None):
    """Run the full feature pipeline and return the modelling artefacts.

    Returns a dict with keys: ``MLB``, ``MLB_raw``, ``team_df_base``.
    """
    mlb, agg = load_raw_data(data_dir, con=con)
    team_df = build_team_df(mlb, agg, data_dir=data_dir, cache=cache, con=con)
    team_df_base = team_df.copy()
    team_df = add_team_rolling_features(team_df, window=window)

    mlb_raw = mlb.copy()
    mlb = add_home_away_team_stat(mlb, team_df, stat_cols=rolling_avg_columns)
    mlb = add_rest_days(mlb, team_df_base, windows=rest_windows)
    mlb = add_sp_rest_days(mlb, mlb_raw)
    mlb = add_pythagorean(mlb, mlb_raw)
    mlb = add_bullpen_usage(mlb, team_df_base, windows=bullpen_windows)
    mlb = add_sp_statcast(mlb, mlb_raw, data_dir, window=sp_window, cache=cache, con=con)
    mlb = add_sp_plus(mlb, mlb_raw, con=con)
    mlb = add_sp_tunnel(mlb, mlb_raw, con=con)
    mlb = add_sp_lineup_matchup(mlb, mlb_raw, data_dir, window=sp_window, cache=cache, con=con)
    mlb = add_batting_platoon_matchup(mlb, team_df, mlb_raw, data_dir=data_dir, con=con)
    mlb = add_lineup_swing_decision(mlb, mlb_raw, con=con)

    return {"MLB": mlb, "MLB_raw": mlb_raw, "team_df_base": team_df_base}


# ---------------------------------------------------------------------------
# Lazy module attributes (PEP 562).
#
# ``MLB``/``MLB_raw``/``team_df_base`` are still importable exactly as
# before (``from src.data_pipeline import MLB``), but the pipeline no longer runs
# at *import* time — it runs on first attribute access and is cached thereafter.
# Importing the module for a single helper used to trigger the entire ETL.
# ---------------------------------------------------------------------------
_ARTIFACTS: dict = {}
_LAZY_NAMES = ("MLB", "MLB_raw", "team_df_base")


def get_artifacts(refresh: bool = False, **kwargs) -> dict:
    """Build (once) and return the modelling artefacts, cached in-process."""
    if refresh or not _ARTIFACTS:
        _ARTIFACTS.clear()
        _ARTIFACTS.update(build_dataset(**kwargs))
    return _ARTIFACTS


def __getattr__(name: str):
    if name in _LAZY_NAMES:
        return get_artifacts()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY_NAMES))
