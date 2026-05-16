import os
from pathlib import Path
from src.functions import *

parent = Path.cwd()/"data"

odds = pd.read_csv(os.path.join(parent, "2024Test.csv"))
player_batted_ball2024 = pd.read_csv(os.path.join(parent, "player_batted_ball_stats_2024.csv"))
MLB = pd.read_csv(os.path.join(parent, "MLB2021_2024.csv"), low_memory=False)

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


raw_columns = ['teamBattingH', 'teamBatting2B', 'teamBatting3B', 'teamBattingHR', 'teamBattingBB', 'teamBattingAB','teamBattingK',
               'teamPitchingK', 'teamPitchingBB', 'teamPitchingH', 'teamPitchingIP', 'teamBattingR','team_sum_launch_speed','team_count_launch_speed','teamPitchingHR']

team_df = add_team_rolling_average_with_lag(team_df,team_col='team_name',window_size=30,columns=raw_columns,lag=1,suffix='_rolling_avg')

team_df = team_df.assign(
    teamOBP_rolling_avg = lambda df: OBP(df['teamBattingH_rolling_avg'],df['teamBattingBB_rolling_avg'],0, 0,df['teamBattingAB_rolling_avg']),
    teamSLG_rolling_avg = lambda df: SLG(df['teamBattingH_rolling_avg'],df['teamBatting2B_rolling_avg'],df['teamBatting3B_rolling_avg'],df['teamBattingHR_rolling_avg'],df['teamBattingAB_rolling_avg']),
    teamBABIP_rolling_avg = lambda df: BABIP(df['teamBattingH_rolling_avg'],df['teamBattingHR_rolling_avg'],df['teamBattingAB_rolling_avg'],df['teamBattingK_rolling_avg'],0),
    teamWHIP_rolling_avg = lambda df: WHIP(df['teamPitchingBB_rolling_avg'],df['teamPitchingH_rolling_avg'],df['teamPitchingIP_rolling_avg']),
    teamPitchingKPercentage_rolling_avg = lambda df: KPercentage(df['teamPitchingK_rolling_avg'],df['teamPitchingIP_rolling_avg']),
    teamISO_rolling_avg = lambda df: ISO(df['teamBatting2B_rolling_avg'], df['teamBatting3B_rolling_avg'],df['teamBattingHR_rolling_avg'],df['teamBattingAB_rolling_avg']),
    teamAVG_ExitVelo_rolling_avg = lambda df: AVG_Exit_Velo(df['team_sum_launch_speed_rolling_avg'],df['team_count_launch_speed_rolling_avg']),
    teamHittingKPercentage_rolling_avg = lambda df: KPercentageBatting(df['teamBattingK_rolling_avg'],df['teamBattingAB_rolling_avg']),
    teamOPS_rolling_avg = lambda df: df['teamOBP_rolling_avg'] + df['teamSLG_rolling_avg'],
    teamFIP_rolling_avg=lambda df: FIP(df['teamPitchingHR_rolling_avg'],df['teamPitchingBB_rolling_avg'],0,df['teamPitchingK_rolling_avg'],df['teamPitchingIP_rolling_avg'],fip_constant= 3.15)
)

rolling_avg_columns = ['teamBattingR','teamOBP','teamSLG','teamBABIP','teamWHIP','teamPitchingKPercentage','teamISO','teamAVG_ExitVelo','teamHittingKPercentage','teamOPS','teamFIP']


MLB = add_home_away_team_stat(MLB, team_df, stat_cols= rolling_avg_columns)
