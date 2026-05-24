import os
from pathlib import Path
from src.functions import *

parent = Path.cwd()/"data"

odds = pd.read_csv(os.path.join(parent, "2024Test.csv"))
player_batted_ball2024 = pd.read_csv(os.path.join(parent, "player_batted_ball_stats_2024.csv"))
MLB = pd.read_csv(os.path.join(parent, "MLB2021_2024.csv"), low_memory=False)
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
    'teamBattingH', 'teamBatting2B', 'teamBatting3B', 'teamBattingHR','teamBattingBB', 'teamBattingAB', 'teamBattingK', 'teamPitchingK',
    'teamPitchingBB', 'teamPitchingH', 'teamPitchingIP', 'teamBattingR','team_sum_launch_speed', 'team_count_launch_speed', 'teamPitchingHR',
    'exit_velocity_sum', 'exit_velocity_nonnull_count','launch_angle_sum', 'launch_angle_nonnull_count',
    'hit_distance_sc_sum', 'hit_distance_sc_nonnull_count','bat_speed_sum', 'bat_speed_nonnull_count',
    'swing_length_sum', 'swing_length_nonnull_count','hc_x_sum', 'hc_x_nonnull_count','hc_y_sum',
    'hc_y_nonnull_count','plate_x_sum', 'plate_x_nonnull_count','plate_z_sum', 'plate_z_nonnull_count',
    'release_speed_sum', 'release_speed_nonnull_count','is_hard_hit_sum', 'is_barrel_sum', 'is_hr_sum',
    'is_in_play_sum','is_ground_ball_sum', 'is_line_drive_sum', 'is_fly_ball_sum','is_popup_sum', 'batted_events_count'
]

team_df = add_team_rolling_average_with_lag(team_df,team_col='team_name',window_size=30,columns=raw_columns,lag=1,suffix='_rolling_avg')

team_df = team_df.assign(
    # existing derived stats
    teamOBP_rolling_avg = lambda df: OBP(df['teamBattingH_rolling_avg'], df['teamBattingBB_rolling_avg'], 0, 0, df['teamBattingAB_rolling_avg']),
    teamSLG_rolling_avg = lambda df: SLG(df['teamBattingH_rolling_avg'], df['teamBatting2B_rolling_avg'], df['teamBatting3B_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg']),
    teamBABIP_rolling_avg = lambda df: BABIP(df['teamBattingH_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg'], df['teamBattingK_rolling_avg'], 0),
    teamWHIP_rolling_avg = lambda df: WHIP(df['teamPitchingBB_rolling_avg'], df['teamPitchingH_rolling_avg'], df['teamPitchingIP_rolling_avg']),
    teamPitchingKPercentage_rolling_avg = lambda df: KPercentage(df['teamPitchingK_rolling_avg'], df['teamPitchingIP_rolling_avg']),
    teamISO_rolling_avg = lambda df: ISO(df['teamBatting2B_rolling_avg'], df['teamBatting3B_rolling_avg'], df['teamBattingHR_rolling_avg'], df['teamBattingAB_rolling_avg']),
    teamAVG_ExitVelo_rolling_avg = lambda df: AVG_Exit_Velo(df['team_sum_launch_speed_rolling_avg'], df['team_count_launch_speed_rolling_avg']),
    teamHittingKPercentage_rolling_avg = lambda df: KPercentageBatting(df['teamBattingK_rolling_avg'], df['teamBattingAB_rolling_avg']),
    teamOPS_rolling_avg = lambda df: df['teamOBP_rolling_avg'] + df['teamSLG_rolling_avg'],
    teamFIP_rolling_avg = lambda df: FIP(df['teamPitchingHR_rolling_avg'], df['teamPitchingBB_rolling_avg'], 0, df['teamPitchingK_rolling_avg'], df['teamPitchingIP_rolling_avg'], fip_constant=3.15),
    teamHardHitRate_rolling_avg = lambda df: HardHitRate(df['is_hard_hit_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
    teamBarrelRate_rolling_avg = lambda df: BarrelRate(df['is_barrel_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
    teamHRRate_rolling_avg = lambda df: HRRate(df['is_hr_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
    teamInPlayRate_rolling_avg = lambda df: InPlayRate(df['is_in_play_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
    teamGBRate_rolling_avg = lambda df: GBRate(df['is_ground_ball_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
    teamLDRate_rolling_avg = lambda df: LDRate(df['is_line_drive_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
    teamFBRate_rolling_avg = lambda df: FBRate(df['is_fly_ball_sum_rolling_avg'], df['batted_events_count_rolling_avg']),
    teamPopupRate_rolling_avg = lambda df: PopupRate(df['is_popup_sum_rolling_avg'], df['batted_events_count_rolling_avg']),

    teamAvgExitVelo_rolling_avg = lambda df: AvgExitVeloRolling(df['exit_velocity_sum_rolling_avg'], df['exit_velocity_nonnull_count_rolling_avg']),
    teamAvgLaunchAngle_rolling_avg = lambda df: AvgLaunchAngleRolling(df['launch_angle_sum_rolling_avg'], df['launch_angle_nonnull_count_rolling_avg']),
    teamAvgDistance_rolling_avg = lambda df: AvgDistanceRolling(df['hit_distance_sc_sum_rolling_avg'], df['hit_distance_sc_nonnull_count_rolling_avg'])
)


rolling_avg_columns = ['teamBattingR','teamOBP','teamSLG','teamBABIP','teamWHIP','teamPitchingKPercentage','teamISO',
                       'teamAVG_ExitVelo','teamHittingKPercentage','teamOPS','teamFIP',
                       'teamHardHitRate', 'teamBarrelRate', 'teamHRRate', 'teamInPlayRate',
                       'teamGBRate', 'teamLDRate', 'teamFBRate', 'teamPopupRate',
                       'teamAvgExitVelo', 'teamAvgLaunchAngle', 'teamAvgDistance'
                       ]


MLB = add_home_away_team_stat(MLB, team_df, stat_cols= rolling_avg_columns)
