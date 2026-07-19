import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# CANONICAL STATCAST PITCH-DESCRIPTION EVENT SETS
# ============================================================
# Single source of truth for what counts as a swing / whiff / called strike,
# used by both the offline Statcast aggregation (StatcastData.py) and the
# starting-pitcher Statcast block (data_pipeline.py) so every whiff/CSW/swing
# rate in the project is computed on an identical basis.
#
# Convention (matches Baseball Savant "Whiffs"):
#   whiff  = clean swing-and-miss (swinging_strike, swinging_strike_blocked).
#            Foul tips are contact events and are NOT whiffs.
#   swing  = any pitch the batter offered at (misses, fouls, balls in play, bunts).
#   CSW    = called strikes + whiffs, over total pitches.
WHIFF_DESCRIPTIONS = frozenset({
    "swinging_strike",
    "swinging_strike_blocked",
})
SWING_DESCRIPTIONS = frozenset({
    "swinging_strike",
    "swinging_strike_blocked",
    "foul",
    "foul_tip",
    "hit_into_play",
    # deprecated Statcast variants kept for backward compatibility with old files
    "hit_into_play_no_out",
    "hit_into_play_score",
    "missed_bunt",
    "bunt_foul_tip",
})
CALLED_STRIKE_DESCRIPTION = "called_strike"


def swing_flag(description: pd.Series) -> pd.Series:
    """Boolean Series: True where the pitch description is a swing."""
    return description.isin(SWING_DESCRIPTIONS)


def whiff_flag(description: pd.Series) -> pd.Series:
    """Boolean Series: True where the pitch description is a swing-and-miss."""
    return description.isin(WHIFF_DESCRIPTIONS)


def csw_flag(description: pd.Series) -> pd.Series:
    """Boolean Series: True where the pitch is a called strike or a whiff."""
    return whiff_flag(description) | (description == CALLED_STRIKE_DESCRIPTION)


# ============================================================
# BATTING METRICS
# ============================================================

def OBP(hits, bb, hbp, sf, ab):
    """On Base Percentage = (H + BB + HBP) / (AB + BB + HBP + SF)"""
    denom = ab + bb + hbp + sf
    return (hits + bb + hbp) / denom.replace(0, np.nan)

def SLG(hits, doubles, triples, hr, ab):
    """Slugging Percentage = (1B + 2*2B + 3*3B + 4*HR) / AB"""
    return (hits - doubles - triples - hr + 2*doubles + 3*triples + 4*hr) / ab.replace(0, np.nan)

def OPS(hits, doubles, triples, hr, bb, hbp, sf, ab):
    """On Base Plus Slugging"""
    return OBP(hits, bb, hbp, sf, ab) + SLG(hits, doubles, triples, hr, ab)

def AVG(hits, ab):
    """Batting Average = H / AB"""
    return hits / ab.replace(0, np.nan)

def BABIP(hits, hr, ab, k, sf):
    """Batting Average on Balls in Play = (H - HR) / (AB - K - HR + SF)"""
    denom = ab - k - hr + sf
    return (hits - hr) / denom.replace(0, np.nan)

def ISO(doubles, triples, hr, ab):
    """Isolated Power = (2B + 2*3B + 3*HR) / AB"""
    return (doubles + 2*triples + 3*hr) / ab.replace(0, np.nan)

def wOBA(bb, hbp, singles, doubles, triples, hr, ab, sf,
         w_bb=0.690, w_hbp=0.722, w_1b=0.888,
         w_2b=1.271, w_3b=1.616, w_hr=2.101):
    """
    Weighted On Base Average (2024 weights by default).
    Update weights each season from Fangraphs guts page.
    """
    numerator = (w_bb * bb + w_hbp * hbp + w_1b * singles +
                 w_2b * doubles + w_3b * triples + w_hr * hr)
    denominator = ab + bb - (ab - singles - doubles - triples - hr) + sf + hbp
    return numerator / denominator.replace(0, np.nan)

def RunsPerAB(runs, ab):
    """Runs scored per at bat"""
    return runs / ab.replace(0, np.nan)

def HRRate(hr, ab):
    """Home Run Rate = HR / AB"""
    return hr / ab.replace(0, np.nan)

def BBRate(bb, ab):
    """Walk Rate = BB / AB"""
    return bb / ab.replace(0, np.nan)

def KPercentageBatting(k, ab):
    """Strikeout Rate (Batting) = K / AB"""
    return k / ab.replace(0, np.nan)

def SinglesCount(hits, doubles, triples, hr):
    """Derive singles from hit totals"""
    return hits - doubles - triples - hr


# ============================================================
# PITCHING METRICS
# ============================================================

def WHIP(bb, hits, ip):
    """Walks + Hits per Inning Pitched"""
    return (bb + hits) / ip.replace(0, np.nan)

def ERA(earned_runs, ip):
    """Earned Run Average = (ER / IP) * 9"""
    return (earned_runs / ip.replace(0, np.nan)) * 9

def FIP(hr, bb, hbp, k, ip, fip_constant=3.15):
    """
    Fielding Independent Pitching.
    fip_constant varies by season — check Fangraphs guts page.
    """
    return ((13*hr + 3*(bb + hbp) - 2*k) / ip.replace(0, np.nan)) + fip_constant

def xFIP(hr, fb, bb, hbp, k, ip, lg_hr_fb_rate=0.103, fip_constant=3.15):
    """
    Expected FIP — replaces actual HR with expected HR based on FB rate.
    lg_hr_fb_rate: league average HR/FB ratio (~10.3% in recent seasons).
    """
    expected_hr = fb * lg_hr_fb_rate
    return ((13*expected_hr + 3*(bb + hbp) - 2*k) / ip.replace(0, np.nan)) + fip_constant

def KPercentage(k, ip):
    """Strikeout Rate (Pitching) = K / (IP * 3) i.e. per batter faced approx"""
    return k / (ip * 3).replace(0, np.nan)

def BBPercentage(bb, ip):
    """Walk Rate (Pitching) = BB / (IP * 3)"""
    return bb / (ip * 3).replace(0, np.nan)

def KBBRatio(k, bb):
    """Strikeout to Walk Ratio"""
    return k / bb.replace(0, np.nan)

def HRPerNine(hr, ip):
    """Home Runs per 9 innings"""
    return (hr / ip.replace(0, np.nan)) * 9

def HitsPerNine(hits, ip):
    """Hits per 9 innings"""
    return (hits / ip.replace(0, np.nan)) * 9

def PitchesPerInning(pitch_count, ip):
    """Average pitches thrown per inning"""
    return pitch_count / ip.replace(0, np.nan)


# ============================================================
# STATCAST BATTING METRICS
# ============================================================

def AvgExitVeloRolling(exit_velo_sum, exit_velo_count):
    """Average Exit Velocity = sum / count"""
    return exit_velo_sum / exit_velo_count.replace(0, np.nan)

def AvgLaunchAngleRolling(la_sum, la_count):
    """Average Launch Angle = sum / count"""
    return la_sum / la_count.replace(0, np.nan)

def AvgDistanceRolling(dist_sum, dist_count):
    """Average Hit Distance = sum / count"""
    return dist_sum / dist_count.replace(0, np.nan)

def AVG_Exit_Velo(sum_launch_speed, count_launch_speed):
    """Alias kept for backwards compatibility"""
    return sum_launch_speed / count_launch_speed.replace(0, np.nan)

def HardHitRate(hard_hit_sum, batted_events):
    """Hard Hit Rate = balls hit 95+ mph / total batted events"""
    return hard_hit_sum / batted_events.replace(0, np.nan)

def BarrelRate(barrel_sum, batted_events):
    """Barrel Rate = barrels / total batted events"""
    return barrel_sum / batted_events.replace(0, np.nan)

def SweetSpotRate(sweet_spot_sum, batted_events):
    """Sweet Spot Rate = launch angle 8-32 degrees / total batted events"""
    return sweet_spot_sum / batted_events.replace(0, np.nan)

def InPlayRate(in_play_sum, batted_events):
    """In Play Rate = balls in play / total batted events"""
    return in_play_sum / batted_events.replace(0, np.nan)

def GBRate(gb_sum, batted_events):
    """Ground Ball Rate = ground balls / total batted events"""
    return gb_sum / batted_events.replace(0, np.nan)

def LDRate(ld_sum, batted_events):
    """Line Drive Rate = line drives / total batted events"""
    return ld_sum / batted_events.replace(0, np.nan)

def FBRate(fb_sum, batted_events):
    """Fly Ball Rate = fly balls / total batted events"""
    return fb_sum / batted_events.replace(0, np.nan)

def PopupRate(popup_sum, batted_events):
    """Popup Rate = popups / total batted events"""
    return popup_sum / batted_events.replace(0, np.nan)


# ============================================================
# STATCAST PITCHING / PLATE DISCIPLINE METRICS
# ============================================================

def WhiffRate(whiff_count, swing_count):
    """
    Whiff Rate = swinging strikes / total swings.
    Use swing_count as denominator NOT pitch_count.
    """
    return whiff_count / swing_count.replace(0, np.nan)

def CSWRate(csw_count, pitch_count):
    """
    Called Strike + Whiff Rate = (called strikes + whiffs) / total pitches.
    Strong indicator of pitcher dominance.
    """
    return csw_count / pitch_count.replace(0, np.nan)

def SwingRate(swing_count, pitch_count):
    """Swing Rate = total swings / total pitches seen"""
    return swing_count / pitch_count.replace(0, np.nan)

def AvgPitchVelo(total_pitch_velo, pitch_velo_count):
    """Average Pitch Velocity = sum / count"""
    return total_pitch_velo / pitch_velo_count.replace(0, np.nan)

def AvgSpinRate(total_spin_rate, spin_rate_count):
    """Average Spin Rate = sum / count"""
    return total_spin_rate / spin_rate_count.replace(0, np.nan)

def AvgExtension(total_extension, extension_count):
    """Average Release Extension = sum / count"""
    return total_extension / extension_count.replace(0, np.nan)


# ============================================================
# STARTING PITCHER METRICS
# ============================================================

def SP_ERA(sp_er, sp_ip):
    """Starting Pitcher ERA"""
    return ERA(sp_er, sp_ip)

def SP_WHIP(sp_bb, sp_h, sp_ip):
    """Starting Pitcher WHIP"""
    return WHIP(sp_bb, sp_h, sp_ip)

def SP_FIP(sp_hr, sp_bb, sp_k, sp_ip, fip_constant=3.15):
    """Starting Pitcher FIP (no HBP available from boxscore)"""
    return FIP(sp_hr, sp_bb, 0, sp_k, sp_ip, fip_constant)

def SP_KPercentage(sp_k, sp_ip):
    """Starting Pitcher Strikeout Rate"""
    return KPercentage(sp_k, sp_ip)

def SP_BBPercentage(sp_bb, sp_ip):
    """Starting Pitcher Walk Rate"""
    return BBPercentage(sp_bb, sp_ip)

def SP_PitchesPerInning(sp_pc, sp_ip):
    """Starting Pitcher Pitches per Inning"""
    return PitchesPerInning(sp_pc, sp_ip)

def SP_StrikePercentage(sp_str, sp_pc):
    """Starting Pitcher Strike Percentage = strikes / pitches"""
    return sp_str / sp_pc.replace(0, np.nan)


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
    rolling = df_sorted.groupby(team_col)[columns].rolling(window=window_size, min_periods=1).mean()
    rolling = rolling.groupby(level=0).shift(lag)  # shift within each team group
    rolling = rolling.reset_index(level=0, drop=True)
    rolling.columns = [col + suffix for col in columns]
    rolling = rolling.round(4)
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

