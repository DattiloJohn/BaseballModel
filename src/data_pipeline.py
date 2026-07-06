import os
from pathlib import Path
from src.functions import *

parent = Path.cwd()/"data"

odds = pd.read_csv(os.path.join(parent, "2024Test.csv"))
player_batted_ball2024 = pd.read_csv(os.path.join(parent, "player_batted_ball_stats_2024.csv"))
MLB = pd.read_csv(os.path.join(parent, "MLB2021_2024New.csv"), low_memory=False)
agg_game_team = pd.read_csv(os.path.join(parent, "agg_game_team.csv"))
agg_game_team = map_agg_team_columns(agg_game_team)
df = MLB
# Select all home columns
home_cols = df.filter(like='home').columns
home_df = df[['game_id', 'game_date'] + list(home_cols)].copy()

# Rename them to a common team-level naming
home_df = home_df.rename(columns=lambda x: x.replace('home', 'team'))
home_df['is_home'] = 1

# Select all away columns
away_cols = df.filter(like='away').columns
away_df = df[['game_id', 'game_date'] + list(away_cols)].copy()

# Rename them to a common team-level naming
away_df = away_df.rename(columns=lambda x: x.replace('away', 'team'))
away_df['is_home'] = 0

# Created Team Dataset
team_df = pd.concat([home_df, away_df]).sort_values(by=['team_name', 'game_date'])
team_df = team_df.merge(agg_game_team, how='left', left_on= ['game_id','team_name'], right_on=['game_pk','team'])
team_df['game_date'] = pd.to_datetime(team_df.get('game_date_x', team_df.get('game_date_y')))

# drop any leftover date_x/date_y to avoid suffixes later
team_df = team_df.drop(columns=[c for c in ('game_date_x','game_date_y') if c in team_df.columns])

raw_columns = [
    # ── Batting (from fast_boxscore via MLB2021_2024.csv) ──────────────────
    'teamBattingH','teamBatting2B','teamBatting3B','teamBattingHR',
    'teamBattingBB','teamBattingAB','teamBattingK','teamBattingR',
    # ── Pitching (from fast_boxscore via MLB2021_2024.csv) ─────────────────
    'teamPitchingH','teamPitchingBB','teamPitchingK','teamPitchingHR','teamPitchingIP',
    # ── Starting Pitcher (from fast_boxscore via MLB2021_2024.csv) ──────────
    'teamSP_IP','teamSP_H','teamSP_R','teamSP_ER','teamSP_BB','teamSP_K',
    'teamSP_HR','teamSP_PC','teamSP_STR',
    # ── Statcast batted-ball sums (from agg_game_team.csv) ──────────────────
    'exit_velocity_sum','exit_velocity_nonnull_count','launch_angle_sum','launch_angle_nonnull_count',
    'hit_distance_sc_sum','hit_distance_sc_nonnull_count',
    'bat_speed_sum','bat_speed_nonnull_count','swing_length_sum','swing_length_nonnull_count',
    'hc_x_sum','hc_x_nonnull_count','hc_y_sum','hc_y_nonnull_count',
    'plate_x_sum','plate_x_nonnull_count','plate_z_sum','plate_z_nonnull_count',
    'release_speed_sum','release_speed_nonnull_count','is_hard_hit_sum','is_barrel_sum',
    'is_hr_sum','is_in_play_sum','is_ground_ball_sum','is_line_drive_sum',
    'is_fly_ball_sum','is_popup_sum','batted_events_count','pitch_count','swing_count',
    'whiff_count','csw_count','sweet_spot_count',
]

team_df_base = team_df.copy()
team_df = add_team_rolling_average_with_lag(team_df,team_col='team_name',window_size=45,columns=raw_columns,lag=1,suffix='_rolling_avg')

team_df = team_df.assign(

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
    teamBattingSweetSpotRate_rolling_avg=lambda df: SweetSpotRate(df['sweet_spot_count_rolling_avg'],
                                                                  df['batted_events_count_rolling_avg']),
    teamBattingWhiffRate_rolling_avg=lambda df: WhiffRate(df['whiff_count_rolling_avg'], df['swing_count_rolling_avg']),
    teamBattingCSWRate_rolling_avg=lambda df: CSWRate(df['csw_count_rolling_avg'], df['pitch_count_rolling_avg']),
    teamBattingSwingRate_rolling_avg=lambda df: SwingRate(df['swing_count_rolling_avg'], df['pitch_count_rolling_avg']),
    teamBattingPitchesPerInning_rolling_avg=lambda df: PitchesPerInning(df['pitch_count_rolling_avg'],
                                                                        df['teamPitchingIP_rolling_avg']),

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


rolling_avg_columns = [
    # ── Batting ────────────────────────────────────────────
    'teamBattingR', 'teamOBP', 'teamSLG', 'teamAVG', 'teamOPS',
    'teamBABIP', 'teamISO', 'teamKPct', 'teamBBPct', 'teamHRRate',
    'teamRunsPerAB',

    # ── Batting (Statcast plate discipline — from agg_game_team, batter perspective) ──
    'teamBattingSweetSpotRate', 'teamBattingWhiffRate', 'teamBattingCSWRate',
    'teamBattingSwingRate', 'teamBattingPitchesPerInning',

    # ── Pitching ───────────────────────────────────────────
    # teamPitchingxFIP removed: xFIP needs opponent fly balls allowed, but is_fly_ball_sum
    # in agg_game_team is the team's own offensive fly balls — wrong data source.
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


MLB_raw = MLB.copy()
MLB = add_home_away_team_stat(MLB, team_df, stat_cols=rolling_avg_columns)

# ── Rest days ───────────────────────────────────────────────────────────────
rest_base = (
    team_df_base[['game_id', 'team_name', 'game_date']]
    .drop_duplicates()
    .copy()
)
rest_base['game_date'] = pd.to_datetime(rest_base['game_date']).dt.tz_localize(None).dt.normalize()
rest_base = rest_base.sort_values(['team_name', 'game_date'])
rest_base['played'] = 1

def _rolling_games(grp, days):
    # closed='left' excludes the current game day — no leakage
    return (
        grp.set_index('game_date')['played']
        .rolling(f'{days}D', closed='left')
        .sum()
        .fillna(0)
        .astype(int)
        .reset_index(drop=True)
    )

for _days in [1, 7, 14]:
    _counts = (
        rest_base.groupby('team_name', group_keys=False)
        .apply(lambda g: _rolling_games(g[['game_date', 'played']], _days))
    )
    rest_base[f'days_off_last_{_days}d'] = _days - _counts.values

# Days since last game (raw calendar gap)
rest_base['rest_days'] = (
    rest_base.groupby('team_name')['game_date'].diff().dt.days
)

_rest_cols = ['rest_days', 'days_off_last_1d', 'days_off_last_7d', 'days_off_last_14d']

home_rest = rest_base[['game_id', 'team_name'] + _rest_cols].rename(
    columns={'team_name': 'home_name', **{c: f'home_{c}' for c in _rest_cols}}
)
away_rest = rest_base[['game_id', 'team_name'] + _rest_cols].rename(
    columns={'team_name': 'away_name', **{c: f'away_{c}' for c in _rest_cols}}
)

MLB = MLB.merge(home_rest, on=['game_id', 'home_name'], how='left')
MLB = MLB.merge(away_rest, on=['game_id', 'away_name'], how='left')

for _c in _rest_cols:
    MLB[f'{_c}_diff'] = MLB[f'home_{_c}'] - MLB[f'away_{_c}']

# ── Park factors (computed from prior-season run environment) ────────────────
# For each home team × season, compute average total runs per game in the
# PRIOR season. Using prior-season data means zero leakage.
# For 2021 (no prior data in this dataset) we fall back to the 2021 average
# for that team — park characteristics are stable enough for a cold-start.
_runs = (
    MLB_raw[['home_name', 'season_x', 'home_score', 'away_score']]
    .assign(total_runs=lambda df: df['home_score'] + df['away_score'])
    .groupby(['home_name', 'season_x'])['total_runs']
    .mean()
    .reset_index()
    .rename(columns={'season_x': 'season', 'total_runs': 'park_avg_runs_raw'})
)

_lg_avg = _runs['park_avg_runs_raw'].mean()
_runs['park_factor'] = (_runs['park_avg_runs_raw'] / _lg_avg * 100).round(1)

# Shift: join season Y game to season Y-1 park factor
_runs_lagged = _runs.copy()
_runs_lagged['season'] = _runs_lagged['season'] + 1   # e.g. 2022 factor → label as 2023 join key

# For 2021 games (no prior season), use the 2021 factor itself
_runs_2021 = _runs[_runs['season'] == 2021].copy()

_park_factors = (
    pd.concat([_runs_lagged, _runs_2021], ignore_index=True)
    .drop_duplicates(subset=['home_name', 'season'], keep='first')
    [['home_name', 'season', 'park_factor']]
)

MLB = MLB.merge(
    _park_factors.rename(columns={'season': '_pf_season'}),
    left_on=['home_name', 'season_x'],
    right_on=['home_name', '_pf_season'],
    how='left'
).drop(columns=['_pf_season'])

# ── Bullpen usage (rolling 3-game IP sum) ────────────────────────────────────
# bullpen_ip = total team pitching IP minus starter IP per game.
# 3-game rolling sum shifted by 1 so today's game uses only prior games (no leakage).
_bp = (
    team_df_base[['game_id', 'team_name', 'game_date', 'teamPitchingIP', 'teamSP_IP']]
    .copy()
)
_bp['bullpen_ip'] = _bp['teamPitchingIP'].fillna(0) - _bp['teamSP_IP'].fillna(0)
_bp = _bp.drop_duplicates(subset=['game_id', 'team_name']).sort_values(['team_name', 'game_date'])

for _w in [3, 5, 7]:
    _bp[f'bullpen_ip_{_w}g'] = (
        _bp.groupby('team_name')['bullpen_ip']
        .transform(lambda s: s.rolling(_w, min_periods=1).sum().shift(1))
    )

_bp_cols = ['bullpen_ip_3g', 'bullpen_ip_5g', 'bullpen_ip_7g']

home_bp = _bp[['game_id', 'team_name'] + _bp_cols].rename(
    columns={'team_name': 'home_name', **{c: f'home_{c}' for c in _bp_cols}}
)
away_bp = _bp[['game_id', 'team_name'] + _bp_cols].rename(
    columns={'team_name': 'away_name', **{c: f'away_{c}' for c in _bp_cols}}
)

MLB = MLB.merge(home_bp, on=['game_id', 'home_name'], how='left')
MLB = MLB.merge(away_bp, on=['game_id', 'away_name'], how='left')
for _c in _bp_cols:
    MLB[f'{_c}_diff'] = MLB[f'home_{_c}'] - MLB[f'away_{_c}']
