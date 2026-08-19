import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# CANONICAL LINEUP PA-BY-SLOT WEIGHTS
# ============================================================
# League-average plate appearances per game by batting-order slot. Every lineup
# aggregate (projected-lineup wOBA/xwOBA in lineup_pipeline, Swing Decision+ in
# swing_decision) weights each hitter's rate by this so a batting order enters as a
# smooth PA-share weight rather than a sparse per-slot feature — and, crucially,
# so leadoff hitters (who bat ~22% more often than the 9-hole) count proportionally
# more in the team aggregate. Single source of truth: both modules import this, so
# the weighting can never drift between lineup stats. Values track real MLB PA/game
# by slot (leadoff ~4.6 down to the 9-hole ~3.8; ~37.6 PA/team/game total). The
# weighted mean uses only the *relative* spread, so exact values are not critical.
SLOT_PA_WEIGHTS = {1: 4.62, 2: 4.51, 3: 4.41, 4: 4.30, 5: 4.20,
                   6: 4.09, 7: 3.99, 8: 3.88, 9: 3.78}

# ============================================================
# CANONICAL STATCAST PITCH-DESCRIPTION EVENT SETS
# ============================================================
# Single source of truth for what counts as a swing / whiff / called strike,
# used by both the offline Statcast aggregation (StatcastData.py) and the
# starting-pitcher Statcast block (data_pipeline.py) so every whiff/CSW/swing
# rate in the project is computed on an identical basis.
#
# Convention (matches Baseball Savant "Whiffs"):
#   whiff  = an offer that failed to put the ball in play: swinging_strike,
#            swinging_strike_blocked, foul_tip, missed_bunt, bunt_foul_tip.
#            A foul *tip* is caught by the catcher and is a strike (a strikeout on
#            strike 3), so Statcast counts it as a swing-and-miss — unlike a
#            regular foul, which is contact. Excluding it understated whiff% by
#            ~2 points (0.232 vs a league ~0.245).
#            The two bunt outcomes are included for internal consistency: they are
#            already counted as swings below, so leaving them out of the numerator
#            would silently classify a missed bunt as *contact*.
#   swing  = any pitch the batter offered at (misses, fouls, balls in play, bunts).
#   CSW    = called strikes + whiffs, over total pitches.
WHIFF_DESCRIPTIONS = frozenset({
    "swinging_strike",
    "swinging_strike_blocked",
    "foul_tip",
    "missed_bunt",
    "bunt_foul_tip",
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

def wOBA(bb, hbp, singles, doubles, triples, hr, ab, sf, ibb=0,
         w_bb=0.690, w_hbp=0.722, w_1b=0.888,
         w_2b=1.271, w_3b=1.616, w_hr=2.101):
    """Weighted On Base Average — **2013 weights** by default.

        wOBA = (0.690*uBB + 0.722*HBP + 0.888*1B + 1.271*2B + 1.616*3B
                + 2.101*HR) / (AB + BB - IBB + SF + HBP)

    ``uBB`` is *unintentional* walks (BB - IBB); intentional walks are excluded
    from both the numerator and the denominator because they reflect the
    defense's choice, not the hitter's performance.

    ``ibb`` defaults to 0 for sources that do not break out intentional walks
    (the MLB boxscore does not), in which case uBB collapses to BB and the
    denominator to AB + BB + SF + HBP — the standard approximation.

    Update the weights each season from the FanGraphs "guts" page; the defaults
    above are the 2013 constants, not the current ones.
    """
    ubb = bb - ibb
    numerator = (w_bb * ubb + w_hbp * hbp + w_1b * singles +
                 w_2b * doubles + w_3b * triples + w_hr * hr)
    denominator = ab + bb - ibb + sf + hbp
    return numerator / denominator.replace(0, np.nan)

def RunsPerAB(runs, ab):
    """Runs scored per at bat"""
    return runs / ab.replace(0, np.nan)

def _plate_appearances(ab, bb=0, hbp=0, sf=0):
    """PA = AB + BB + HBP + SF. Pass what the source has; omitted terms are 0."""
    return ab + bb + hbp + sf


def HRRate(hr, ab, bb=0, hbp=0, sf=0):
    """Home Run Rate = HR / PA (FanGraphs convention).

    ``bb``/``hbp``/``sf`` default to 0 so the legacy HR/AB call still works, but
    pass them to get the real rate.
    """
    return hr / _plate_appearances(ab, bb, hbp, sf).replace(0, np.nan)

def BBRate(bb, ab, hbp=0, sf=0):
    """Walk Rate = BB / PA.

    Note BB is *not* part of AB, so the old BB/AB form was not a proportion at
    all — it could not be read as "share of trips to the plate that walked".
    """
    return bb / _plate_appearances(ab, bb, hbp, sf).replace(0, np.nan)

def KPercentageBatting(k, ab, bb=0, hbp=0, sf=0):
    """Strikeout Rate (Batting) = K / PA (FanGraphs convention)."""
    return k / _plate_appearances(ab, bb, hbp, sf).replace(0, np.nan)

def SinglesCount(hits, doubles, triples, hr):
    """Derive singles from hit totals"""
    return hits - doubles - triples - hr


def empirical_bayes(num, den, prior_rate, k):
    """Regress an observed rate ``num/den`` toward ``prior_rate`` with ``k`` phantom trials.

        shrunk = (num + prior_rate * k) / (den + k)

    This is the make-or-break robustness step for player-level features: a hitter
    with 20 PA in April or a June call-up with 8 PA has a wildly noisy raw rate,
    and a tree model will overfit it. Shrinking toward a prior (league mean, or the
    player's own larger-sample rate) with ``k`` stabilization trials pulls thin
    samples toward the prior and leaves large samples essentially untouched.

    ``k`` is the stabilization point — the trial count at which the estimate is
    halfway between the prior and the observed rate. Approximate values: wOBA ~200
    PA, xwOBA ~150, OBP ~300, K% ~60, BB% ~120, Barrel%/HardHit% ~50 batted balls.

    With ``den = 0`` the result is exactly ``prior_rate`` (the prior, no data).
    Works elementwise on scalars or pandas Series. ``k > 0`` is required so the
    denominator is never zero.
    """
    if k <= 0:
        raise ValueError("k (stabilization trials) must be > 0")
    return (num + prior_rate * k) / (den + k)


# ============================================================
# PITCHING METRICS
# ============================================================

# Box-score columns recorded in baseball innings-pitched notation. Anything that
# divides by innings must run through ``ip_to_decimal`` first.
IP_COLUMNS = ("homeSP_IP", "awaySP_IP", "homePitchingIP", "awayPitchingIP")


def ip_to_decimal(ip, strict: bool = True):
    """Convert baseball innings-pitched notation to true decimal innings.

    MLB box scores record partial innings in *thirds*, using the decimal digit as
    a suffix rather than a fraction: ``5.1`` means 5⅓ innings and ``5.2`` means
    5⅔.  Only ``.0``/``.1``/``.2`` are valid.

        5.0 -> 5.0000    5.1 -> 5.3333    5.2 -> 5.6667

    Reading the raw float as a decimal understates every partial-inning outing by
    up to 0.467 IP.  That biases WHIP/FIP/K%/BB%/HR9/H9, and — because the error
    appears *precisely* when a starter is pulled mid-inning — it systematically
    overstates derived bullpen workload (``teamPitchingIP - teamSP_IP``) by ~0.36
    innings on the third of games where it occurs.  The bias is therefore
    correlated with start quality, not random noise.

    With ``strict`` (the default) a fractional part outside {.0, .1, .2} raises,
    so a source that silently switches to true decimals fails loudly instead of
    being mangled into plausible-looking nonsense.
    """
    s = ip if isinstance(ip, pd.Series) else pd.Series(ip)
    s = pd.to_numeric(s, errors="coerce")
    whole = np.floor(s)
    frac = (s - whole).round(1)
    if strict:
        bad = frac[frac.notna() & ~frac.isin([0.0, 0.1, 0.2])]
        if len(bad):
            raise ValueError(
                f"innings-pitched values are not in baseball .0/.1/.2 notation "
                f"({len(bad)} rows, e.g. {sorted(s[bad.index].unique())[:5]}). "
                "If the source now emits true decimals, call with strict=False.")
    return whole + frac * 10.0 / 3.0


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

def _batters_faced(ip, hits=0, bb=0, hbp=0):
    """BF ~= outs (IP*3) + baserunners allowed.

    Exact BF is not in the boxscore, but outs + H + BB + HBP recovers it to
    within the handful of reached-on-error/sacrifice cases per game.
    """
    return ip * 3 + hits + bb + hbp


def KPercentage(k, ip, hits=0, bb=0, hbp=0):
    """Strikeout Rate (Pitching) = K / batters faced (FanGraphs K%).

    IP*3 counts *outs*, not batters faced — using it alone yields K/9 rescaled by
    1/27, which is a different statistic. Pass ``hits``/``bb`` to get true K%.
    """
    return k / _batters_faced(ip, hits, bb, hbp).replace(0, np.nan)

def BBPercentage(bb, ip, hits=0, hbp=0):
    """Walk Rate (Pitching) = BB / batters faced (FanGraphs BB%)."""
    return bb / _batters_faced(ip, hits, bb, hbp).replace(0, np.nan)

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
    """Average pitches thrown per inning (pitcher-side: both from the same side)."""
    return pitch_count / ip.replace(0, np.nan)

def PitchesPerPA(pitch_count, ab, bb=0, hbp=0, sf=0):
    """Pitches seen per plate appearance (batter-side patience measure).

    Use this rather than dividing pitches *seen on offense* by innings *pitched
    on defense* — those are opposite halves of the game, and a home team that
    wins never bats in the 9th, which biases the ratio.
    """
    return pitch_count / _plate_appearances(ab, bb, hbp, sf).replace(0, np.nan)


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

def SP_KPercentage(sp_k, sp_ip, sp_h=0, sp_bb=0):
    """Starting Pitcher K% (per batter faced)."""
    return KPercentage(sp_k, sp_ip, sp_h, sp_bb)

def SP_BBPercentage(sp_bb, sp_ip, sp_h=0):
    """Starting Pitcher BB% (per batter faced)."""
    return BBPercentage(sp_bb, sp_ip, sp_h)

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


def add_team_rolling_average_with_lag(df, team_col, window_size, columns, lag=1,
                                      suffix="_rolling_avg", season_col=None):
    """Lagged rolling means per team, optionally reset at season boundaries.

    ``season_col=None`` keeps the original behaviour (windows span seasons).
    Passing a season column restarts every window each season, so a window can
    never reach across a gap in the data (e.g. the missing 2020 season) or mix
    a team's prior-year form into its current-year features.
    """
    keys = [team_col] if season_col is None else [team_col, season_col]
    df_sorted = df.sort_values(by=keys + ["game_date"]).reset_index(drop=True)
    # compute rolling means per group and shift by lag
    rolling = df_sorted.groupby(keys)[columns].rolling(window=window_size, min_periods=1).mean()
    levels = list(range(len(keys)))
    rolling = rolling.groupby(level=levels).shift(lag)  # shift within each group
    rolling = rolling.reset_index(level=levels, drop=True)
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
# DEFAULT_TEAM_FULLNAME moved to src/teams.py — this module previously held a
# 33-entry copy that disagreed with StatcastData's on ATH and, via
# ``from src.functions import *``, silently shadowed it.
# Works whether this file is imported as ``src.functions`` or as bare ``functions``
# (tests put src/ on sys.path), mirroring the pattern in StatcastData.py.
try:
    from src.teams import DEFAULT_TEAM_FULLNAME  # noqa: F401
except ImportError:  # pragma: no cover - direct-module import path
    from teams import DEFAULT_TEAM_FULLNAME  # noqa: F401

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

