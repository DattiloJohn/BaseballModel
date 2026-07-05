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
team_df = team_df.merge(agg_game_team, how='inner', left_on= ['game_id','team_name'], right_on=['game_pk','team'])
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

    # Pitching
    teamWHIP_rolling_avg     = lambda df: WHIP(df['teamPitchingBB_rolling_avg'], df['teamPitchingH_rolling_avg'], df['teamPitchingIP_rolling_avg']),
    teamFIP_rolling_avg      = lambda df: FIP(df['teamPitchingHR_rolling_avg'], df['teamPitchingBB_rolling_avg'], 0, df['teamPitchingK_rolling_avg'], df['teamPitchingIP_rolling_avg']),
    teamKPct_P_rolling_avg   = lambda df: KPercentage(df['teamPitchingK_rolling_avg'], df['teamPitchingIP_rolling_avg']),
    teamBBPct_P_rolling_avg  = lambda df: BBPercentage(df['teamPitchingBB_rolling_avg'], df['teamPitchingIP_rolling_avg']),
    teamKBB_rolling_avg      = lambda df: KBBRatio(df['teamPitchingK_rolling_avg'], df['teamPitchingBB_rolling_avg']),
    teamHRPer9_rolling_avg   = lambda df: HRPerNine(df['teamPitchingHR_rolling_avg'], df['teamPitchingIP_rolling_avg']),
    teamxFIP_rolling_avg         = lambda df: xFIP(df['teamPitchingHR_rolling_avg'], df['is_fly_ball_sum_rolling_avg'], df['teamPitchingBB_rolling_avg'], 0, df['teamPitchingK_rolling_avg'], df['teamPitchingIP_rolling_avg']),
    teamHitsPerNine_rolling_avg  = lambda df: HitsPerNine(df['teamPitchingH_rolling_avg'], df['teamPitchingIP_rolling_avg']),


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
    teamSweetSpotRate_rolling_avg = lambda df: SweetSpotRate(df['sweet_spot_count_rolling_avg'], df['batted_events_count_rolling_avg']),
    teamWhiffRate_rolling_avg     = lambda df: WhiffRate(df['whiff_count_rolling_avg'], df['swing_count_rolling_avg']),
    teamCSWRate_rolling_avg       = lambda df: CSWRate(df['csw_count_rolling_avg'], df['pitch_count_rolling_avg']),
    teamSwingRate_rolling_avg     = lambda df: SwingRate(df['swing_count_rolling_avg'], df['pitch_count_rolling_avg']),
    teamPitchesPerInning_rolling_avg = lambda df: PitchesPerInning(df['pitch_count_rolling_avg'], df['teamPitchingIP_rolling_avg']),
)


rolling_avg_columns = [
    # ── Batting ────────────────────────────────────────────
    'teamBattingR', 'teamOBP', 'teamSLG', 'teamAVG', 'teamOPS',
    'teamBABIP', 'teamISO', 'teamKPct', 'teamBBPct', 'teamHRRate',
    'teamRunsPerAB',

    # ── Pitching ───────────────────────────────────────────
    # teamxFIP removed: xFIP needs opponent fly balls allowed, but is_fly_ball_sum
    # in agg_game_team is the team's own offensive fly balls — wrong data source.
    'teamWHIP', 'teamFIP', 'teamKPct_P', 'teamBBPct_P',
    'teamKBB', 'teamHRPer9', 'teamHitsPerNine',

    # ── Statcast Batting ───────────────────────────────────
    'teamAvgEV', 'teamAvgLA', 'teamAvgDist', 'teamHardHit', 'teamBarrel',
    'teamGBRate', 'teamLDRate', 'teamFBRate', 'teamPopupRate',
    'teamInPlayRate',

    # ── Starting Pitcher ───────────────────────────────────
    'teamSP_WHIP', 'teamSP_FIP', 'teamSP_KPct', 'teamSP_BBPct',
    'teamSP_StrPct', 'teamSP_PPI',
]


MLB_raw = MLB.copy()
MLB = add_home_away_team_stat(MLB, team_df, stat_cols= rolling_avg_columns)
