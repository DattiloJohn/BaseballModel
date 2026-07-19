"""
Feature pipeline for the MLB home-win-probability model.

The heavy lifting lives in small, testable ``build_*``/``add_*`` functions.  The
module still exposes the same top-level names the notebook imports
(``MLB``, ``MLB_raw``, ``team_df_base``, ``raw_columns``, ``rolling_avg_columns``,
``odds``) by running :func:`build_dataset` at import time, so existing notebooks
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

ROLLING_WINDOW = 85          # team rolling-average window (games)
SP_WINDOW = 35               # starting-pitcher Statcast rolling window (starts)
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

# Path to the DuckDB warehouse (built by src/build_warehouse.py).
WAREHOUSE_PATH = DATA_DIR / "baseball.duckdb"


def _statcast_source(data_dir: Path = DATA_DIR):
    """Open a DuckDB connection and return ``(con, statcast_relation_sql)``.

    Statcast aggregation runs as SQL that DuckDB streams out-of-core, so the
    ~5M pitch rows are never materialised in pandas. Prefers the ``statcast``
    table in the warehouse; if the warehouse isn't built it falls back to
    scanning the raw CSVs directly (same result, slightly slower).

    The connection is in-memory (read/write, no file lock) with the warehouse
    ATTACHed read-only, so registering lookup frames works and concurrent
    readers (e.g. a notebook) are never blocked.
    """
    con = duckdb.connect()  # in-memory, no lock on the warehouse file
    db = data_dir / "baseball.duckdb"
    raw_files = glob.glob(str(data_dir / "raw/statcast/*.csv"))
    # Only trust the warehouse if it's at least as new as every raw file, so a
    # stale warehouse can never silently feed outdated Statcast into the model.
    warehouse_fresh = (
        db.exists() and bool(raw_files)
        and all(os.path.getmtime(f) <= db.stat().st_mtime for f in raw_files)
    )
    if warehouse_fresh:
        con.execute(f"ATTACH '{db}' AS wh (READ_ONLY)")
        has_statcast = con.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_catalog='wh' AND table_name='statcast'"
        ).fetchone()[0]
        if has_statcast:
            return con, "wh.statcast"
        con.execute("DETACH wh")
    glob_path = str(data_dir / "raw/statcast/*.csv").replace("'", "''")
    return con, f"read_csv_auto('{glob_path}', union_by_name=true, sample_size=-1)"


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
    # ── Lineup handedness composition (PAs from each side) ──
    'bat_lhb_pa', 'bat_rhb_pa',
    # ── Swing decisions (zone-based) ──
    'bat_pitches_in_zone', 'bat_pitches_out_zone', 'bat_z_swings', 'bat_o_swings',
    # ── Pitching-side contact allowed (EV / hard-hit / barrel) ──
    'pit_ev_sum', 'pit_bip', 'pit_hard_sum', 'pit_barrel_sum',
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
    # ── Swing decisions + pitching-side contact allowed (Statcast) ──
    'teamChaseRate', 'teamZSwingRate',
    'teamPitchAvgEV', 'teamPitchHardHit', 'teamPitchBarrel',
    # ── Lineup handedness composition (feeds the SP-vs-lineup matchup) ──
    'teamLHBfrac',
    # ── Batting (Statcast plate discipline — batter perspective) ──
    'teamBattingSweetSpotRate', 'teamBattingWhiffRate', 'teamBattingCSWRate',
    'teamBattingSwingRate', 'teamBattingPitchesPerInning',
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
def build_team_batting_statcast(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Aggregate Statcast to per-(game_pk, batting side) offense + pitching-allowed.

    Runs as one DuckDB query streamed out-of-core (the ~5M pitch rows never enter
    pandas). The batting side is the *home* team in the bottom of the inning, so
    it keys on (game_pk, bat_is_home) and needs no team-name matching. Offense
    metrics are credited to the batting side; pitching-allowed contact quality to
    the pitching side. wOBA/xwOBA use the standard Baseball-Savant definitions.
    """
    con, src = _statcast_source(data_dir)
    swings = _sql_str_list(SWING_DESCRIPTIONS)
    sql = f"""
    WITH base AS (
        SELECT game_pk,
               (inning_topbot = 'Bot')::INT       AS bat_is_home,
               1 - (inning_topbot = 'Bot')::INT   AS pitch_is_home,
               type, stand, zone, description,
               woba_value, woba_denom,
               estimated_woba_using_speedangle    AS ew,
               estimated_slg_using_speedangle     AS esl,
               estimated_ba_using_speedangle      AS eba,
               launch_speed                       AS ls,
               launch_speed_angle                 AS lsa,
               (type = 'X' AND estimated_woba_using_speedangle IS NOT NULL) AS is_bip
        FROM {src}
    ),
    off AS (   -- PA-level offense (PA-ending events carry woba_denom > 0)
        SELECT game_pk, bat_is_home AS side,
               SUM(woba_value)                                     AS bat_woba_num,
               SUM(woba_denom)                                     AS bat_woba_den,
               SUM(CASE WHEN is_bip THEN ew ELSE woba_value END)   AS bat_xwoba_num,
               SUM(CASE WHEN is_bip THEN ew  END)                  AS bat_xwobacon_sum,
               SUM(CASE WHEN is_bip THEN esl END)                  AS bat_xslg_sum,
               SUM(CASE WHEN is_bip THEN eba END)                  AS bat_xba_sum,
               COUNT(*) FILTER (WHERE is_bip)                      AS bat_bip,
               COUNT(*) FILTER (WHERE stand = 'L')                 AS bat_lhb_pa,
               COUNT(*) FILTER (WHERE stand = 'R')                 AS bat_rhb_pa
        FROM base WHERE woba_denom > 0 GROUP BY 1, 2
    ),
    swing AS (   -- swing decisions over ALL pitches
        SELECT game_pk, bat_is_home AS side,
               COUNT(*) FILTER (WHERE zone BETWEEN 1 AND 9)   AS bat_pitches_in_zone,
               COUNT(*) FILTER (WHERE zone BETWEEN 11 AND 14) AS bat_pitches_out_zone,
               COUNT(*) FILTER (WHERE description IN {swings} AND zone BETWEEN 1 AND 9)   AS bat_z_swings,
               COUNT(*) FILTER (WHERE description IN {swings} AND zone BETWEEN 11 AND 14) AS bat_o_swings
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
           s.bat_pitches_in_zone, s.bat_pitches_out_zone, s.bat_z_swings, s.bat_o_swings,
           d.pit_ev_sum, d.pit_bip, d.pit_hard_sum, d.pit_barrel_sum
    FROM swing s
    LEFT JOIN off  o USING (game_pk, side)
    LEFT JOIN deff d USING (game_pk, side)
    """
    agg = con.execute(sql).df()
    con.close()
    return agg


def load_team_batting_statcast(data_dir: Path = DATA_DIR, cache: bool = True) -> pd.DataFrame:
    """Return the team-offense Statcast aggregate, using the parquet cache when fresh."""
    if cache and _sp_cache_is_fresh(TEAM_BAT_CACHE_PATH, data_dir):
        return pd.read_parquet(TEAM_BAT_CACHE_PATH)
    agg = build_team_batting_statcast(data_dir)
    if cache:
        TEAM_BAT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        agg.to_parquet(TEAM_BAT_CACHE_PATH, index=False)
    return agg


# ---------------------------------------------------------------------------
# Stage 1 — load & assemble the team-level long frame
# ---------------------------------------------------------------------------
def load_raw_data(data_dir: Path = DATA_DIR):
    """Load the three source CSVs and drop duplicate game_ids at the source.

    Some game_ids appear twice in the boxscore data (postponed/suspended games
    recorded under one id with two dates); deduplicating here keeps every
    downstream merge 1-to-1.
    """
    odds = pd.read_csv(data_dir / "2024Test.csv")
    mlb = pd.read_csv(data_dir / "MLB2021_2024New.csv", low_memory=False)
    agg = pd.read_csv(data_dir / "agg_game_team.csv")
    agg = map_agg_team_columns(agg)

    mlb = mlb.drop_duplicates(subset=["game_id"]).reset_index(drop=True)
    return odds, mlb, agg


def build_team_df(mlb: pd.DataFrame, agg_game_team: pd.DataFrame,
                  data_dir: Path = DATA_DIR, cache: bool = True) -> pd.DataFrame:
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
    bat = load_team_batting_statcast(data_dir, cache=cache).rename(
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
    team_df = add_team_rolling_average_with_lag(
        team_df, team_col="team_name", window_size=window,
        columns=raw_columns, lag=1, suffix="_rolling_avg",
    )

    return team_df.assign(
        # Batting
        teamOBP_rolling_avg      = lambda df: OBP(df['teamBattingH_rolling_avg'], df['teamBattingBB_rolling_avg'], 0, 0, df['teamBattingAB_rolling_avg']),
        teamSLG_rolling_avg      = lambda df: SLG(df['teamBattingH_rolling_avg'], df['teamBatting2B_rolling_avg'], df['teamBatting3B_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg']),
        teamAVG_rolling_avg      = lambda df: AVG(df['teamBattingH_rolling_avg'], df['teamBattingAB_rolling_avg']),
        teamOPS_rolling_avg      = lambda df: OPS(df['teamBattingH_rolling_avg'], df['teamBatting2B_rolling_avg'], df['teamBatting3B_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingBB_rolling_avg'], 0, 0, df['teamBattingAB_rolling_avg']),
        teamBABIP_rolling_avg    = lambda df: BABIP(df['teamBattingH_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg'], df['teamBattingK_rolling_avg'], 0),
        teamISO_rolling_avg      = lambda df: ISO(df['teamBatting2B_rolling_avg'], df['teamBatting3B_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg']),
        teamKPct_rolling_avg     = lambda df: KPercentageBatting(df['teamBattingK_rolling_avg'], df['teamBattingAB_rolling_avg']),
        teamBBPct_rolling_avg    = lambda df: BBRate(df['teamBattingBB_rolling_avg'], df['teamBattingAB_rolling_avg']),
        teamHRRate_rolling_avg   = lambda df: HRRate(df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg']),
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
        # Pitching-side contact allowed (run-prevention quality).
        teamPitchAvgEV_rolling_avg    = lambda df: _safe_div(df['pit_ev_sum_rolling_avg'], df['pit_bip_rolling_avg']),
        teamPitchHardHit_rolling_avg  = lambda df: _safe_div(df['pit_hard_sum_rolling_avg'], df['pit_bip_rolling_avg']),
        teamPitchBarrel_rolling_avg   = lambda df: _safe_div(df['pit_barrel_sum_rolling_avg'], df['pit_bip_rolling_avg']),
        # Lineup left-handedness fraction (share of PAs from the left side).
        teamLHBfrac_rolling_avg       = lambda df: _safe_div(df['bat_lhb_pa_rolling_avg'], df['bat_lhb_pa_rolling_avg'] + df['bat_rhb_pa_rolling_avg']),
        teamBattingSweetSpotRate_rolling_avg=lambda df: SweetSpotRate(df['sweet_spot_count_rolling_avg'], df['batted_events_count_rolling_avg']),
        teamBattingWhiffRate_rolling_avg=lambda df: WhiffRate(df['whiff_count_rolling_avg'], df['swing_count_rolling_avg']),
        teamBattingCSWRate_rolling_avg=lambda df: CSWRate(df['csw_count_rolling_avg'], df['pitch_count_rolling_avg']),
        teamBattingSwingRate_rolling_avg=lambda df: SwingRate(df['swing_count_rolling_avg'], df['pitch_count_rolling_avg']),
        teamBattingPitchesPerInning_rolling_avg=lambda df: PitchesPerInning(df['pitch_count_rolling_avg'], df['teamPitchingIP_rolling_avg']),

        # Pitching
        teamPitchingWHIP_rolling_avg        = lambda df: WHIP(df['teamPitchingBB_rolling_avg'], df['teamPitchingH_rolling_avg'], df['teamPitchingIP_rolling_avg']),
        teamPitchingFIP_rolling_avg         = lambda df: FIP(df['teamPitchingHR_rolling_avg'], df['teamPitchingBB_rolling_avg'], 0, df['teamPitchingK_rolling_avg'], df['teamPitchingIP_rolling_avg']),
        teamPitchingKPct_rolling_avg        = lambda df: KPercentage(df['teamPitchingK_rolling_avg'], df['teamPitchingIP_rolling_avg']),
        teamPitchingBBPct_rolling_avg       = lambda df: BBPercentage(df['teamPitchingBB_rolling_avg'], df['teamPitchingIP_rolling_avg']),
        teamPitchingKBB_rolling_avg         = lambda df: KBBRatio(df['teamPitchingK_rolling_avg'], df['teamPitchingBB_rolling_avg']),
        teamPitchingHRPer9_rolling_avg      = lambda df: HRPerNine(df['teamPitchingHR_rolling_avg'], df['teamPitchingIP_rolling_avg']),
        teamPitchingxFIP_rolling_avg        = lambda df: xFIP(df['teamPitchingHR_rolling_avg'], df['is_fly_ball_sum_rolling_avg'], df['teamPitchingBB_rolling_avg'], 0, df['teamPitchingK_rolling_avg'], df['teamPitchingIP_rolling_avg']),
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
        teamSP_KPct_rolling_avg  = lambda df: SP_KPercentage(df['teamSP_K_rolling_avg'], df['teamSP_IP_rolling_avg']),
        teamSP_BBPct_rolling_avg = lambda df: SP_BBPercentage(df['teamSP_BB_rolling_avg'], df['teamSP_IP_rolling_avg']),
        teamSP_StrPct_rolling_avg= lambda df: SP_StrikePercentage(df['teamSP_STR_rolling_avg'], df['teamSP_PC_rolling_avg']),
        teamSP_PPI_rolling_avg=lambda df: SP_PitchesPerInning(df['teamSP_PC_rolling_avg'], df['teamSP_IP_rolling_avg']),
    )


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

    rest_base["rest_days"] = rest_base.groupby("team_name")["game_date"].diff().dt.days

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
    prev_night = rest_base.groupby("team_name")["is_night"].shift(1)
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
    long["game_date"] = pd.to_datetime(long["game_date"], errors="coerce")
    long["g"] = 1
    long = long.sort_values(["team", "game_date"])

    rolled = (
        long.groupby("team")[["rs", "ra", "g"]]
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


def add_park_factors(mlb: pd.DataFrame, mlb_raw: pd.DataFrame) -> pd.DataFrame:
    """Add a prior-season run-environment park factor for the home park.

    League normalisation is computed **per season** so no cross-season (future)
    information leaks into the constant.  Each game joins to its home park's
    factor from the *previous* season; 2021 (no prior season here) falls back to
    a neutral 100 rather than leaking its own-season runs.
    """
    runs = (
        mlb_raw[["home_name", "season_x", "home_score", "away_score"]]
        .assign(total_runs=lambda df: df["home_score"] + df["away_score"])
        .groupby(["home_name", "season_x"])["total_runs"].mean()
        .reset_index()
        .rename(columns={"season_x": "season", "total_runs": "park_avg_runs_raw"})
    )
    # Per-season league average → factor of 100 = league-average run environment.
    lg = runs.groupby("season")["park_avg_runs_raw"].transform("mean")
    runs["park_factor"] = (runs["park_avg_runs_raw"] / lg * 100).round(1)

    # Join season Y game to season Y-1 factor.
    lagged = runs[["home_name", "season", "park_factor"]].copy()
    lagged["season"] = lagged["season"] + 1

    n = len(mlb)
    mlb = mlb.merge(
        lagged.rename(columns={"season": "_pf_season"}),
        left_on=["home_name", "season_x"], right_on=["home_name", "_pf_season"],
        how="left",
    ).drop(columns=["_pf_season"])
    _assert_no_fanout(mlb, n, "park factors")
    # Seasons with no prior data (2021) get a neutral park factor.
    mlb["park_factor"] = mlb["park_factor"].fillna(100.0)
    return mlb


def add_bullpen_usage(mlb: pd.DataFrame, team_df_base: pd.DataFrame,
                      windows=BULLPEN_WINDOWS) -> pd.DataFrame:
    """Add rolling bullpen-innings usage (total IP minus starter IP), lagged 1 game."""
    bp = team_df_base[["game_id", "team_name", "game_date", "teamPitchingIP", "teamSP_IP"]].copy()
    bp["bullpen_ip"] = bp["teamPitchingIP"].fillna(0) - bp["teamSP_IP"].fillna(0)
    bp = bp.drop_duplicates(subset=["game_id", "team_name"]).sort_values(["team_name", "game_date"])

    for w in windows:
        bp[f"bullpen_ip_{w}g"] = (
            bp.groupby("team_name")["bullpen_ip"]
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
def _sp_cache_is_fresh(cache_path: Path, data_dir: Path) -> bool:
    """True if the cache exists and is newer than all raw inputs it depends on."""
    if not cache_path.exists():
        return False
    cache_mtime = cache_path.stat().st_mtime
    raw_files = glob.glob(str(data_dir / "raw/statcast/*.csv"))
    mlb_csv = data_dir / "MLB2021_2024New.csv"
    inputs = raw_files + ([str(mlb_csv)] if mlb_csv.exists() else [])
    return bool(inputs) and all(os.path.getmtime(f) <= cache_mtime for f in inputs)


def build_sp_statcast_game_aggregate(mlb_raw: pd.DataFrame, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Aggregate Statcast to per-(game_pk, game_date, pitcher) sums for the starters.

    Runs as one DuckDB query streamed out-of-core. Only pitches thrown by that
    game's two starting pitchers are kept (via homeSP_ID/awaySP_ID). ``*_sum``
    and non-null ``*_n`` counts let the rolling step form Σvalue/Σcount means.
    """
    con, src = _statcast_source(data_dir)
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
           COUNT(estimated_woba_using_speedangle)       AS sp_xwoba_n
    FROM sp
    GROUP BY 1, 2, 3
    """
    sp_game = con.execute(sql).df()
    con.close()
    return sp_game


def load_sp_statcast_game_aggregate(mlb_raw: pd.DataFrame, data_dir: Path = DATA_DIR,
                                    cache: bool = True) -> pd.DataFrame:
    """Return the SP per-start aggregate, using the parquet cache when fresh."""
    if cache and _sp_cache_is_fresh(SP_CACHE_PATH, data_dir):
        return pd.read_parquet(SP_CACHE_PATH)
    sp_game = build_sp_statcast_game_aggregate(mlb_raw, data_dir)
    if cache:
        SP_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        sp_game.to_parquet(SP_CACHE_PATH)
    return sp_game


def add_sp_statcast(mlb: pd.DataFrame, mlb_raw: pd.DataFrame,
                    data_dir: Path = DATA_DIR, window: int = SP_WINDOW,
                    cache: bool = True) -> pd.DataFrame:
    """Add rolling-``window``-start SP stuff-quality metrics (home/away/diff)."""
    sp_game = load_sp_statcast_game_aggregate(mlb_raw, data_dir, cache=cache)

    sum_cols = [c for c in sp_game.columns if c not in ("game_pk", "game_date", "pitcher")]
    sp_game = sp_game.sort_values(["pitcher", "game_date"])
    rolled = (
        sp_game.groupby("pitcher", sort=False)[sum_cols]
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
    sp["teamSP_sc_arm_angle"]  = _safe_div(rolled["sp_arm_sum_r"],    rolled["sp_arm_n_r"])
    sp["teamSP_sc_whiff_rate"] = _safe_div(rolled["sp_whiff_n_r"],    rolled["sp_swing_n_r"])
    sp["teamSP_sc_csw_rate"]   = _safe_div(rolled["sp_csw_n_r"],      rolled["sp_pitch_n_r"])
    sp["teamSP_sc_hard_hit"]   = _safe_div(rolled["sp_hard_hit_n_r"], rolled["sp_batted_n_r"])
    sp["teamSP_sc_barrel"]     = _safe_div(rolled["sp_barrel_n_r"],   rolled["sp_batted_n_r"])
    sp["teamSP_sc_xwoba"]      = _safe_div(rolled["sp_xwoba_sum_r"],  rolled["sp_xwoba_n_r"])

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
    return mlb


# ---------------------------------------------------------------------------
# Stage 4 — starting-pitcher × opposing-lineup matchup (platoon projection)
# ---------------------------------------------------------------------------
def build_sp_platoon_aggregate(mlb_raw: pd.DataFrame, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Per-(game_pk, game_date, pitcher, batter-hand) wOBA/xwOBA allowed by each SP.

    DuckDB query streamed out-of-core. Only the two starting pitchers' PA-ending
    pitches are kept, split by batter handedness for platoon splits.
    """
    con, src = _statcast_source(data_dir)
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
    con.close()
    return agg


def load_sp_platoon_aggregate(mlb_raw: pd.DataFrame, data_dir: Path = DATA_DIR,
                              cache: bool = True) -> pd.DataFrame:
    """Return the SP platoon aggregate, using the parquet cache when fresh."""
    if cache and _sp_cache_is_fresh(SP_PLATOON_CACHE_PATH, data_dir):
        return pd.read_parquet(SP_PLATOON_CACHE_PATH)
    agg = build_sp_platoon_aggregate(mlb_raw, data_dir)
    if cache:
        SP_PLATOON_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        agg.to_parquet(SP_PLATOON_CACHE_PATH, index=False)
    return agg


def add_sp_lineup_matchup(mlb: pd.DataFrame, mlb_raw: pd.DataFrame,
                          data_dir: Path = DATA_DIR, window: int = SP_WINDOW,
                          cache: bool = True) -> pd.DataFrame:
    """Add each starter's projected xwOBA-allowed against the *opposing lineup*.

    Combines the SP's rolling platoon splits (xwOBA vs LHB / vs RHB over prior
    starts, lag=1) with the opponent lineup's left-handed PA share
    (``*_teamLHBfrac_rolling_avg``, already on ``mlb``):

        SP_proj_xwOBA_vs_lineup = xwOBA_vsL · oppLHB% + xwOBA_vsR · (1 − oppLHB%)

    A higher projected xwOBA-allowed means that starter is expected to be hit
    harder by the specific lineup he faces tonight. Both inputs are lagged, so
    there is no lookahead.
    """
    agg = load_sp_platoon_aggregate(mlb_raw, data_dir, cache=cache)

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
# Orchestrator
# ---------------------------------------------------------------------------
def build_dataset(data_dir: Path = DATA_DIR, window: int = ROLLING_WINDOW,
                  sp_window: int = SP_WINDOW, bullpen_windows=BULLPEN_WINDOWS,
                  rest_windows=REST_WINDOWS, cache: bool = True):
    """Run the full feature pipeline and return the modelling artefacts.

    Returns a dict with keys: ``MLB``, ``MLB_raw``, ``team_df_base``, ``odds``.
    """
    odds, mlb, agg = load_raw_data(data_dir)
    team_df = build_team_df(mlb, agg, data_dir=data_dir, cache=cache)
    team_df_base = team_df.copy()
    team_df = add_team_rolling_features(team_df, window=window)

    mlb_raw = mlb.copy()
    mlb = add_home_away_team_stat(mlb, team_df, stat_cols=rolling_avg_columns)
    mlb = add_rest_days(mlb, team_df_base, windows=rest_windows)
    mlb = add_pythagorean(mlb, mlb_raw)
    mlb = add_park_factors(mlb, mlb_raw)
    mlb = add_bullpen_usage(mlb, team_df_base, windows=bullpen_windows)
    mlb = add_sp_statcast(mlb, mlb_raw, data_dir, window=sp_window, cache=cache)
    mlb = add_sp_lineup_matchup(mlb, mlb_raw, data_dir, window=sp_window, cache=cache)

    return {"MLB": mlb, "MLB_raw": mlb_raw, "team_df_base": team_df_base, "odds": odds}


# ---------------------------------------------------------------------------
# Module-level execution — preserves the names the notebook imports.
# ---------------------------------------------------------------------------
_artifacts = build_dataset()
MLB = _artifacts["MLB"]
MLB_raw = _artifacts["MLB_raw"]
team_df_base = _artifacts["team_df_base"]
odds = _artifacts["odds"]
