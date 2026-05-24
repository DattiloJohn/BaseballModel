import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

#(OBP) = (hits + walks + hit by pitch) ÷ (at-bats + walks + hit by pitch + sacrifice flies)
def OBP(hits,bb,hbp,sf,ab):
    return (hits+bb+hbp)/(ab+bb+hbp+sf)
#Slugging Percentage (SLG) = (1 base hits + (2 x 2 base hits) + (3 x 3 base hits) + (4 x home runs)) ÷ at bats.
def SLG(hits,doubles,triples,hr,ab):
    return (hits - doubles - triples - hr + 2*doubles + 3*triples + 4*hr)/ab
#BABIP = (Hits – Home Runs) ÷ (At Bats – Strikeouts – Home Runs + Sacrifice Flies)
def BABIP(hits,hr,ab,K,sf):
    return (hits - hr)/(ab - K - hr + sf)
#WHIP = (BB+H)/IP
def WHIP(BB,Hits,IP):
    return (BB + Hits)/IP
def KPercentage(K,IP):
    return K/(IP*3)
def KPercentageBatting(K,AB):
    return K/AB
#(2B + 2 * 3B + 3*HR)/AB
def ISO(doubles,triples,hr,ab):
    return (doubles + 2*triples + 3*hr)/ab
#Avg_Exit_Velo = Sum Launch Speed/Count Launch Speed
def AVG_Exit_Velo(Sum_Launch_Speed,Count_Launch_Speed):
    return Sum_Launch_Speed/Count_Launch_Speed
def FIP(HR, BB, HBP, K, IP, fip_constant):
    return ((13 * HR) + (3 * (BB + HBP)) - (2 * K))/ IP + fip_constant

def HardHitRate(hard_hit_sum, events):
    return hard_hit_sum / events.replace(0, np.nan)

def BarrelRate(barrel_sum, events):
    return barrel_sum / events.replace(0, np.nan)

def HRRate(hr_sum, events):
    return hr_sum / events.replace(0, np.nan)

def InPlayRate(in_play_sum, events):
    return in_play_sum / events.replace(0, np.nan)

def GBRate(gb_sum, events):
    return gb_sum / events.replace(0, np.nan)

def LDRate(ld_sum, events):
    return ld_sum / events.replace(0, np.nan)

def FBRate(fb_sum, events):
    return fb_sum / events.replace(0, np.nan)

def PopupRate(popup_sum, events):
    return popup_sum / events.replace(0, np.nan)

def AvgExitVeloRolling(exit_velo_sum, exit_velo_count):
    return exit_velo_sum / exit_velo_count.replace(0, np.nan)

def AvgLaunchAngleRolling(la_sum, la_count):
    return la_sum / la_count.replace(0, np.nan)

def AvgDistanceRolling(dist_sum, dist_count):
    return dist_sum / dist_count.replace(0, np.nan)


#Implied Probability Function
def implied_probability(ml):
    if ml < 0:
        return abs(ml) / (abs(ml) + 100)
    else:
        return 100 / (100 + ml)
#Americsn Odds to Decimal Odds
def american_to_decimal(ml):
    if ml < 0:
        return 1 - (100/ml)
    else:
        return (ml/100) + 1


def add_team_rolling_average_with_lag(df, team_col, window_size, columns, lag=1, suffix="_rolling_avg"):
    df_sorted = df.sort_values(by=[team_col, "game_date"]).reset_index(drop=True)
    # compute rolling means per team and shift by lag
    rolling = df_sorted.groupby(team_col)[columns].rolling(window=window_size, min_periods=1).mean().shift(lag)
    rolling = rolling.reset_index(level=0, drop=True)
    rolling.columns = [col + suffix for col in columns]
    # align by index and fill remaining NaNs with column means
    rolling = rolling.fillna(rolling.mean()).round(4)
    df_out = pd.concat([df_sorted.reset_index(drop=True), rolling.reset_index(drop=True)], axis=1)
    return df_out


def add_home_away_team_stat(games_df, team_df, stat_cols, game_id_col='game_id', home_id_col='home_id', away_id_col='away_id', team_id_col='team_id', add_diff=True):
    # stat_cols are base names like 'teamBattingR' (without suffix)
    stat_cols = [f"{stat}_rolling_avg" for stat in stat_cols]
    # pivot team_df so each team-game has columns prefixed by team id and stat
    # team_df already has team-level rows; ensure it has team_id and game_id
    # create a copy to avoid modifying original
    tdf = team_df[[game_id_col, team_id_col] + stat_cols].copy()
    # rename stat columns to include team prefix for merging
    tdf_home = tdf.rename(columns={c: f'home_{c}' for c in stat_cols})
    tdf_away = tdf.rename(columns={c: f'away_{c}' for c in stat_cols})
    # merge away stats
    games_df = games_df.merge(tdf_away, left_on=[game_id_col, away_id_col], right_on=[game_id_col, team_id_col], how='left').drop(columns=[team_id_col])
    # merge home stats
    games_df = games_df.merge(tdf_home, left_on=[game_id_col, home_id_col], right_on=[game_id_col, team_id_col], how='left').drop(columns=[team_id_col])
    # add diffs
    if add_diff:
        for c in stat_cols:
            games_df[f'{c}_diff'] = games_df[f'home_{c}'] - games_df[f'away_{c}']
    return games_df


def scatterplot(df, x='avg_launch_angle', y='avg_bat_speed', color='firebrick'):
    plt.style.use('fivethirtyeight')

    fig, ax = plt.subplots()
    fig.tight_layout()

    title = x + ' vs ' + y
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(False)
    ax.tick_params(axis='both', direction='in', length=6, width=2)
    ax.axhline(y=df[y].mean(), color='blue', linestyle='dotted', linewidth=2)
    ax.axvline(x=df[x].mean(), color='blue', linestyle='dotted', linewidth=2)


    scatter = ax.scatter(df[x], df[y], c=df['avg_exit_velocity'], cmap='hot', s=2, alpha=1)
    fig.colorbar(scatter, ax=ax, label='Exit Velocity')

    #highlight = df[df['avg_exit_velocity'] > 95]
    #ax.scatter(highlight[x], highlight[y], color='green', edgecolor='black', s=2, label='EV > 95')
    #ax.legend(loc='upper left', bbox_to_anchor=(1, 1.15))
    plt.show()



# mapping you provided
DEFAULT_TEAM_FULLNAME = {
    "TOR": "Toronto Blue Jays", "CLE": "Cleveland Guardians", "MIN": "Minnesota Twins",
    "PIT": "Pittsburgh Pirates", "ATL": "Atlanta Braves", "LAD": "Los Angeles Dodgers",
    "AZ": "Arizona Diamondbacks", "STL": "St. Louis Cardinals", "TEX": "Texas Rangers",
    "TB":  "Tampa Bay Rays", "CWS": "Chicago White Sox", "HOU": "Houston Astros",
    "SF":  "San Francisco Giants", "BAL": "Baltimore Orioles", "KC":  "Kansas City Royals",
    "NYM": "New York Mets", "MIL": "Milwaukee Brewers", "MIA": "Miami Marlins",
    "CHC": "Chicago Cubs", "BOS": "Boston Red Sox", "SEA": "Seattle Mariners",
    "LAA": "Los Angeles Angels", "ATH": "Athletics", "NYY": "New York Yankees",
    "WSH": "Washington Nationals", "COL": "Colorado Rockies", "DET": "Detroit Tigers",
    "PHI": "Philadelphia Phillies", "SD":  "San Diego Padres", "CIN": "Cincinnati Reds",
    "CLE_IND": "Cleveland Indians", "CLE_GUARD": "Cleveland Guardians", "OAK": "Oakland Athletics"
}

def _map_team_value(val, mapping=DEFAULT_TEAM_FULLNAME):
    if pd.isna(val):
        return val
    s = str(val).strip()
    # if it already looks like a full name (contains a space), keep it
    if " " in s and len(s) > 3:
        return s
    return mapping.get(s.upper(), s)

def map_agg_team_columns(agg_df, team_col='team', opp_col='opponent', mapping=DEFAULT_TEAM_FULLNAME):
    """
    Map abbreviations in agg_df[team_col] and agg_df[opp_col] to full names.
    Preserves values that already look like full names.
    Returns a copy with mapped columns.
    """
    df = agg_df.copy()
    if team_col in df.columns:
        df[team_col] = df[team_col].apply(lambda v: _map_team_value(v, mapping))
    if opp_col in df.columns:
        df[opp_col] = df[opp_col].apply(lambda v: _map_team_value(v, mapping))
    return df

