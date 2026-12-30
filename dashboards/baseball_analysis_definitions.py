"""Plain-English definitions of the Baseball Analysis snapshot's columns, shown on hover.

In plain words: the explanations shown when the mouse rests on a column name.

Every definition was written from the code that builds its table. Columns are named by a
small grammar, so most definitions are composed from parts rather than listed one by one:

* a side: ``home_`` / ``away_`` (and the box score's ``homeSP_``, ``awayBatting``, ...);
* a home-minus-away difference: ``_diff``;
* a batting slot: ``home_batter_3_``;
* a stat with its window: ``_std`` (season to date), ``_r15`` / ``_r30`` (last 15 / 30 games),
  ``_career``, ``_eb`` (empirical Bayes), ``_vs_L`` / ``_vs_R`` (platoon splits), and the
  rolling tables' ``rolling_<metric>_<3|5|10|25|45|season|career>``.

The rate descriptions kept with the code are reused: ``src.players.batter_rates.BATTER_RATES``,
``src.pitch_metrics.swing_timing.SWING_RATES`` and ``src.players.player_slots``' slot and
starter features.

:func:`column_definition` looks in :data:`TABLE_COLUMNS` (meanings particular to one table),
then :data:`COMMON_COLUMNS`, then the grammar. It returns ``None`` for a column nothing
describes; the builder refuses to build the page then, so every exported column has a
definition.
"""

# ruff: noqa: E501  (one definition per line reads better than wrapped strings)
from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Final

from src.analysis.stat_stability import STAT_DEFINITIONS
from src.core.functions import HARD_HIT_MPH
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.features.data_pipeline import DEFAULT_FEATURE_WINDOWS
from src.pitch_metrics.swing_timing import SWING_RATES
from src.players.batter_rates import BATTER_RATES
from src.players.player_slots import SLOT_FEATURES, STARTER_FEATURES
from src.sequencing.pitch_types import PITCH_CLASSES

FROZEN = f"seasons up to {GRADER_LAST_TRAINING_SEASON}"
"""The seasons the frozen graders and scales were fitted on."""

# ---------------------------------------------------------------------------
# platinum.game_features: the windows it was built with
# ---------------------------------------------------------------------------
GAME_FEATURES_TEAM_WINDOW: Final[int] = DEFAULT_FEATURE_WINDOWS.team_window
"""Games in the team rolling averages of ``platinum.game_features``: the pipeline's setting."""
GAME_FEATURES_STARTER_WINDOW: Final[int] = DEFAULT_FEATURE_WINDOWS.starter_window
"""Starts in the starter Statcast and platoon windows of ``platinum.game_features``."""
GAME_FEATURES_WINDOW_COLUMNS: Final[frozenset[str]] = frozenset(
    {f"home_bullpen_ip_{games}g" for games in DEFAULT_FEATURE_WINDOWS.bullpen_windows}
    | {f"home_games_last_{days}d" for days in DEFAULT_FEATURE_WINDOWS.rest_windows}
)
"""Window-named columns the table has when it was built with the pipeline's current settings.

The team and starter windows leave no trace in the column names, so the bullpen and rest windows
stand in for the whole set: :func:`check_game_feature_windows` stops the build when the table was
built with other settings than ``DEFAULT_FEATURE_WINDOWS`` (rebuild the platinum layer first)."""

TEAM = f"over the team's last {GAME_FEATURES_TEAM_WINDOW} games this season, before this game"
START = f"over his last {GAME_FEATURES_STARTER_WINDOW} starts this season, before this game"


def check_game_feature_windows(columns: Sequence[str]) -> None:
    """Stop when ``platinum.game_features`` was built with other windows than the pipeline's settings."""
    missing = GAME_FEATURES_WINDOW_COLUMNS - set(columns)
    if missing:
        raise RuntimeError(
            f"platinum.game_features has no {sorted(missing)}: it was built with other rolling "
            f"windows than src.features.data_pipeline.DEFAULT_FEATURE_WINDOWS ({DEFAULT_FEATURE_WINDOWS}). "
            "Rebuild it (python -m src.warehouse.warehouse --layers platinum) so the definitions match."
        )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def sentence(text: str) -> str:
    """``text`` with a capital first letter and a full stop."""
    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "?")) else text + "."


SIDE_NOTE: Final[dict[str, str]] = {
    "home": "The home team's value.",
    "away": "The away team's value.",
}
DIFF_NOTE: Final[str] = "Home team's value minus the away team's."
ORDINALS: Final[dict[str, str]] = {
    "1": "leadoff (1st)", "2": "2nd", "3": "3rd", "4": "4th", "5": "5th",
    "6": "6th", "7": "7th", "8": "8th", "9": "9th",
}  # fmt: skip

# ---------------------------------------------------------------------------
# Columns that mean the same wherever they appear
# ---------------------------------------------------------------------------
COMMON_COLUMNS: Final[dict[str, str]] = {
    "game_pk": "MLB's game id (gamePk).",
    "gamePk": "MLB's game id (same as game_pk).",
    "game_id": "MLB's game id (same as game_pk).",
    "mlb_gamepk": "MLB's game id (game_pk).",
    "season": "Season (year).",
    "game_date": "Date and time of the game (first pitch as scheduled).",
    "local_date": "Calendar date of the game at the park.",
    "game_start": "Scheduled first-pitch time, used to order games (a doubleheader's in the order played).",
    "start_time": "Scheduled first-pitch time.",
    "start_utc": "Scheduled first-pitch time in UTC.",
    "is_home": "True (1) for the home team's row, false (0) for the away team's.",
    "home_team": "Home team.",
    "away_team": "Away team.",
    "home_team_id": "MLB team id of the home team.",
    "away_team_id": "MLB team id of the away team.",
    "home_id": "MLB team id of the home team.",
    "away_id": "MLB team id of the away team.",
    "homeID": "MLB team id of the home team.",
    "awayID": "MLB team id of the away team.",
    "home_name": "Home team name.",
    "away_name": "Away team name.",
    "home_code": "Home team's franchise code.",
    "away_code": "Away team's franchise code.",
    "home_score": "Runs the home team scored in this game (final).",
    "away_score": "Runs the away team scored in this game (final).",
    "team_id": "MLB team id.",
    "team_name": "Team name.",
    "team_code": "Team code.",
    "mlbam_id": "MLB (MLBAM) player id.",
    "pitcher_id": "MLB (MLBAM) id of the pitcher.",
    "pitcher": "MLB (MLBAM) id of the starting pitcher.",
    "batter_id": "MLB (MLBAM) id of the hitter.",
    "retro_id": "Retrosheet player id.",
    "retrosheet_game_id": "Retrosheet game id (home team, date, game number).",
    "player_id": "Retrosheet player id.",
    "player_name": "Player name.",
    "batting_order": "Batting-order slot, 1 (leadoff) to 9.",
    "fielding_pos": "Fielding position number (1 pitcher, 2 catcher, ... 9 right field, 10 designated hitter).",
    "team_side": "Which side the team was: home or away.",
    "game_type": "Game type: R regular season, F/D/L/W postseason rounds, S spring, E exhibition.",
    "status": "Game status (Final, Completed Early, Postponed, ...).",
    "game_status": "Game status.",
    "level": "Level of play recorded by Retrosheet.",
    "season_x": "Season (the model's season column; the name comes from the box score's original CSV).",
    "counted": "False for a game finished on a later day (suspended and resumed), which adds nothing to any history; it still gets its own pre-game values.",
    "_built_at": "When this row was written by the warehouse build.",
    "_ingested_at": "When this row was loaded into the warehouse.",
}

# ---------------------------------------------------------------------------
# Player rates: stems and windows
# ---------------------------------------------------------------------------
BATTER_STEMS: Final[dict[str, str]] = {
    **{rate.name: rate.description for rate in BATTER_RATES},
    **{rate.name: rate.description for rate in SWING_RATES},
    "pa": "plate appearances",
    "woba": "weighted on-base average (wOBA)",
    "xwoba": "expected wOBA (xwOBA): wOBA with each batted ball valued by its exit velocity and launch angle",
    "obp": "on-base percentage",
    "slg": "slugging percentage",
    "iso": "isolated power (slugging minus batting average)",
    "babip": "batting average on balls in play",
    "woba_vs_sp": "wOBA against the opposing starter's throwing hand",
}
"""Batter stats, by the name the batter tables give them before the window suffix."""

PITCHER_STEMS: Final[dict[str, str]] = {
    "starts": "starts",
    "ip": "innings pitched",
    "fip": "fielding-independent pitching (FIP), from home runs, walks and strikeouts per inning with the season's FIP constant",
    "xfip": "xFIP: FIP with a league-average home-run rate on fly balls",
    "hr9": "home runs allowed per nine innings",
    "whip": "walks plus hits per inning",
    "k_pct": "strikeout rate (strikeouts per batter faced)",
    "bb_pct": "walk rate (walks per batter faced)",
    "k_minus_bb": "strikeout rate minus walk rate",
    "str_pct": "share of pitches that were strikes (box score)",
    "csw_pct": "called strikes plus whiffs per pitch",
    "gb_pct": "ground balls per ground ball or fly ball",
    "barrel_pct_allowed": "barrels per batted ball allowed",
    "xwoba_allowed": "expected wOBA (xwOBA) allowed",
}
"""Starting-pitcher stats, by the name ``gold.pitcher_game_stats`` gives them before the window."""

BATTER_WINDOWS: Final[dict[str, str]] = {
    "std": "season to date, before this game",
    "r15": "over his previous 15 games this season",
    "r30": "over his previous 30 games this season",
    "career": "over his whole career before this game (spans seasons)",
    "eb": "empirical Bayes: his season-to-date rate shrunk toward his rate in earlier seasons, which is itself shrunk toward the league rate; always filled, before this game",
    "vs_L": "against left-handed pitchers, season to date, before this game",
    "vs_R": "against right-handed pitchers, season to date, before this game",
    "vs_L_eb": "against left-handed pitchers this season, shrunk toward his overall empirical-Bayes wOBA",
    "vs_R_eb": "against right-handed pitchers this season, shrunk toward his overall empirical-Bayes wOBA",
}
PITCHER_WINDOWS: Final[dict[str, str]] = {
    "std": "season to date, before this start",
    "r10": "over his previous 10 starts this season",
    "career": "over his whole career before this start (spans seasons)",
    "eb": "this season's value before the start, shrunk toward a prior (always filled)",
    "eb_stuff": "this season's value before the start, shrunk toward a prior moved by his career Stuff+ entering the start",
    "vs_L": "to left-handed hitters, season to date, before this start (not shrunk)",
    "vs_R": "to right-handed hitters, season to date, before this start (not shrunk)",
}
PITCHER_EB_PRIORS: Final[dict[str, str]] = {
    "xwoba_allowed": "his xwOBA allowed in earlier seasons, itself shrunk toward the league",
    "k_pct": "the league strikeout rate",
    "bb_pct": "the league walk rate",
}
WINDOW_PATTERN: Final[str] = r"(std|r10|r15|r30|career|eb_stuff|eb|vs_L_eb|vs_R_eb|vs_L|vs_R)"


def batter_stat(name: str) -> str | None:
    """A batter stat with its window, e.g. ``whiff_pct_fb_96p_eb`` or ``woba_vs_L``."""
    match = re.fullmatch(rf"(.+?)_{WINDOW_PATTERN}", name)
    if match is None:
        return None
    stem, window = match.groups()
    if stem not in BATTER_STEMS or window not in BATTER_WINDOWS:
        return None
    return sentence(f"{BATTER_STEMS[stem]}, {BATTER_WINDOWS[window]}")


def pitcher_stat(name: str) -> str | None:
    """A starter stat with its window, e.g. ``xwoba_allowed_eb`` or ``fip_r10``."""
    match = re.fullmatch(rf"(.+?)_{WINDOW_PATTERN}", name)
    if match is None:
        return None
    stem, window = match.groups()
    if stem not in PITCHER_STEMS or window not in PITCHER_WINDOWS:
        return None
    text = f"{PITCHER_STEMS[stem]}, {PITCHER_WINDOWS[window]}"
    if window == "eb" and stem in PITCHER_EB_PRIORS:
        text += f": the prior is {PITCHER_EB_PRIORS[stem]}"
    return sentence(text)


# ---------------------------------------------------------------------------
# Per-game graded metrics and their rolling windows
# ---------------------------------------------------------------------------
TUNNEL_SCALE = (
    f"Scaled 0-100: 50 is the average start of {FROZEN}, 15 points one standard deviation."
)
GAME_METRICS: Final[dict[str, str]] = {
    "stuff_plus": f"Stuff+: the start's mean pitch grade from physical traits only (velocity, spin, movement, extension, release), no location or count. 100 is that season's average pitch, 10 points one standard deviation; graded by models frozen on {FROZEN}.",
    "location_plus": f"Location+: the start's mean pitch grade from where pitches ended up and the count. 100 is that season's average pitch, 10 points one standard deviation; graded by models frozen on {FROZEN}.",
    "overall_tunnel_score": f"Overall tunneling: the mean, over the start's pairings of his primary fastball with each other pitch type, of late break divided by release-point plus commit-point separation (commit point 23.8 ft from the plate). {TUNNEL_SCALE}",
    "weighted_tunnel_score": f"Tunneling like the overall score, with each pairing weighted by how often the two pitches were thrown. {TUNNEL_SCALE}",
    "fb_slider_tunnel": f"Tunneling of his primary fastball with his sliders and sweepers. {TUNNEL_SCALE}",
    "fb_change_tunnel": f"Tunneling of his primary fastball with his changeup. {TUNNEL_SCALE}",
    "fb_curve_tunnel": f"Tunneling of his primary fastball with his curveballs. {TUNNEL_SCALE}",
    "fb_splitter_tunnel": f"Tunneling of his primary fastball with his splitter. {TUNNEL_SCALE}",
    "release_similarity": f"How alike his release points are across pitch types (higher = less separation, no early tell). {TUNNEL_SCALE}",
    "trajectory_similarity": f"How alike his pitches' positions are at the hitter's commit point (higher = better tunneled). {TUNNEL_SCALE}",
    "late_break_score": f"Extra separation his pitch pairs gain between the commit point and the plate. {TUNNEL_SCALE}",
    "best_tunnel_score": f"Tunneling of the start's best fastball pairing. {TUNNEL_SCALE}",
    "worst_tunnel_score": f"Tunneling of the start's worst fastball pairing. {TUNNEL_SCALE}",
    "decision_quality_plus": f"Swing Decision+: on every pitch, the expected run value of the choice he made (swing or take) minus that of the other choice, from models frozen on {FROZEN}. 100 is the average hitter-game of those seasons, 10 points one standard deviation.",
    "chase_decision_plus": "Swing Decision+ on pitches outside the strike zone (rewarding takes of bad balls).",
    "zone_decision_plus": "Swing Decision+ on pitches in the strike zone.",
    "two_strike_decision_plus": "Swing Decision+ with two strikes.",
    "fb_decision_plus": "Swing Decision+ on fastballs.",
    "bb_decision_plus": "Swing Decision+ on breaking balls.",
    "os_decision_plus": "Swing Decision+ on offspeed pitches.",
    "take_quality_plus": "Swing Decision+ on the pitches he took (quality of his takes).",
}
"""Per-game graded metrics, the base of the rolling columns."""


def rolling_window(window: str, unit: str) -> str:
    """How a rolling column averages: ``3`` -> 'averaged over his previous 3 starts this season'."""
    if window == "season":
        return f"averaged over his earlier {unit} this season, before this one"
    if window == "career":
        return f"averaged over all his earlier {unit} (spans seasons)"
    return f"averaged over his previous {window} {unit} this season"


def rolled_metric(metric: str, window: str, unit: str) -> str | None:
    """A per-game metric rolled over a window, e.g. ``stuff_plus`` over ``5`` starts."""
    if metric not in GAME_METRICS:
        return None
    return f"{GAME_METRICS[metric]} {sentence(rolling_window(window, unit))}"


# ---------------------------------------------------------------------------
# platinum.game_features: team rolling stems and other blocks
# ---------------------------------------------------------------------------
TEAM_STEMS: Final[dict[str, str]] = {
    "teamBattingR": "Runs scored per game",
    "teamOBP": "On-base percentage of the team's hitters ((H + BB) / (AB + BB))",
    "teamSLG": "Slugging percentage of the team's hitters",
    "teamAVG": "Batting average of the team's hitters",
    "teamOPS": "On-base plus slugging of the team's hitters",
    "teamBABIP": "Batting average on balls in play of the team's hitters",
    "teamISO": "Isolated power (slugging minus batting average) of the team's hitters",
    "teamKPct": "Strikeouts per plate appearance by the team's hitters",
    "teamBBPct": "Walks per plate appearance by the team's hitters",
    "teamHRRate": "Home runs per plate appearance by the team's hitters",
    "teamRunsPerAB": "Runs per at-bat",
    "teamwOBA": "Weighted on-base average (wOBA) of the team's hitters (Statcast)",
    "teamxwOBA": "Expected wOBA of the team's hitters, from exit velocity and launch angle",
    "teamxwOBACON": "Expected wOBA on contact (balls in play) of the team's hitters",
    "teamxwOBAminuswOBA": "Expected wOBA minus actual wOBA of the team's hitters (positive: results have lagged contact quality)",
    "teamxSLG": "Expected slugging on contact of the team's hitters",
    "teamxBA": "Expected batting average on contact of the team's hitters",
    "teamBatZonePct": "Share of pitches the team's hitters saw in the strike zone",
    "teamBatZSwingPct": "Swing rate of the team's hitters at pitches in the zone",
    "teamBatChasePct": "Swing rate of the team's hitters at pitches outside the zone",
    "teamBatSwingPct": "Swing rate of the team's hitters",
    "teamBatWhiffPct": "Misses per swing by the team's hitters",
    "teamPitZonePct": "Share of the team's pitches thrown in the strike zone",
    "teamPitZSwingPct": "Opponents' swing rate at the team's pitches in the zone",
    "teamPitChasePct": "Opponents' swing rate at the team's pitches outside the zone",
    "teamPitSwingPct": "Opponents' swing rate at the team's pitches",
    "teamPitWhiffPct": "Misses per swing against the team's pitchers",
    "teamPitchAvgEV": "Average exit velocity (mph) allowed by the team's pitchers",
    "teamPitchHardHit": "Share of batted balls allowed by the team's pitchers hit 95 mph or harder",
    "teamPitchBarrel": "Barrels per batted ball allowed by the team's pitchers",
    "teamLHBfrac": "Share of the team's plate appearances taken by left-handed hitters",
    "teamPullAirRate": "Share of the team's batted balls hit in the air (launch angle 10 degrees or more) to the pull side",
    "teamBattingSweetSpotRate": "Share of the team's batted balls at a sweet-spot launch angle (8-32 degrees)",
    "teamBattingCSWRate": "Called strikes plus whiffs per pitch against the team's hitters",
    "teamBattingPitchesPerPA": "Pitches seen per plate appearance by the team's hitters",
    "teamPitchingWHIP": "Walks plus hits per inning allowed by the team's pitchers",
    "teamPitchingFIP": "Fielding-independent pitching (FIP) of the team's pitchers",
    "teamPitchingKPct": "Strikeouts per batter faced by the team's pitchers (batters faced estimated as 3 x IP + H + BB)",
    "teamPitchingBBPct": "Walks per batter faced by the team's pitchers (batters faced estimated as 3 x IP + H + BB)",
    "teamPitchingKBB": "Strikeout-to-walk ratio of the team's pitchers",
    "teamPitchingHRPer9": "Home runs allowed per nine innings by the team's pitchers",
    "teamPitchingHitsPerNine": "Hits allowed per nine innings by the team's pitchers",
    "teamAvgEV": "Average exit velocity (mph) of the team's batted balls",
    "teamAvgLA": "Average launch angle (degrees) of the team's batted balls",
    "teamAvgDist": "Average projected distance (ft) of the team's batted balls",
    "teamHardHit": "Share of the team's batted balls hit 95 mph or harder",
    "teamBarrel": "Barrels per batted ball by the team's hitters",
    "teamGBRate": "Ground balls per batted ball by the team's hitters",
    "teamLDRate": "Line drives per batted ball by the team's hitters",
    "teamFBRate": "Fly balls per batted ball by the team's hitters",
    "teamPopupRate": "Pop-ups per batted ball by the team's hitters",
    "teamInPlayRate": "Balls in play per tracked batted ball by the team's hitters",
    "teamSP_WHIP": "Walks plus hits per inning by the team's starting pitchers",
    "teamSP_FIP": "Fielding-independent pitching (FIP) of the team's starting pitchers",
    "teamSP_KPct": "Strikeouts per batter faced by the team's starting pitchers",
    "teamSP_BBPct": "Walks per batter faced by the team's starting pitchers",
    "teamSP_StrPct": "Share of the team's starters' pitches that were strikes",
    "teamSP_PPI": "Pitches per inning by the team's starting pitchers",
}
"""Team rolling-average stems in ``platinum.game_features`` (the name before ``_rolling_avg``)."""

STARTER_STATCAST: Final[dict[str, str]] = {
    "velo": "Average release speed (mph) of today's starter",
    "eff_speed": "Average effective speed (mph, release speed adjusted for extension) of today's starter",
    "spin": "Average spin rate (rpm) of today's starter",
    "ext": "Average release extension (ft) of today's starter",
    "pfx_z": "Average vertical movement (ft, Statcast pfx_z) of today's starter's pitches",
    "pfx_x": "Average horizontal movement (ft, Statcast pfx_x) of today's starter's pitches",
    "break_z": "Average vertical break with gravity (Statcast) of today's starter's pitches",
    "break_x": "Average horizontal break toward his arm side (Statcast) of today's starter's pitches",
    "whiff_rate": "Misses per swing against today's starter",
    "csw_rate": "Called strikes plus whiffs per pitch for today's starter",
    "hard_hit": "Share of batted balls off today's starter hit 95 mph or harder",
    "barrel": "Barrels per batted ball allowed by today's starter",
    "eff_speed_fb": "Average effective speed (mph) of today's starter's fastballs",
    "induced_move_fb": "Total movement (inches, horizontal and vertical) of today's starter's fastballs",
    "xera": "Expected ERA of today's starter: his full xwOBA allowed mapped to the ERA scale (4.30 + 30 x (xwOBA - 0.320))",
}
"""``teamSP_sc_<stem>``: today's starter's Statcast stuff and contact."""

TEAM_STRENGTH: Final[dict[str, str]] = {
    "prior_rd_pg": "Pre-season expectation of the team's run differential per game: its previous three seasons weighted 5/4/3 and regressed toward 0 (Marcel-style).",
    "strength_rd_pg": "The team's run differential per game: the pre-season prior blended with this season's results before this game.",
    "games_so_far": "Games the team had played this season before this one.",
    "elo_pre": "The team's Elo rating before this game (1500 is average; reverts one-third toward 1500 between seasons).",
    "sp_adj": "Elo points for today's starter: a multiple of his rolling Game Score minus his team's rolling starter Game Score.",
}

SCHEDULE: Final[dict[str, str]] = {
    "rest_days": "Days since the team's previous game this season (empty for its first game).",
    "consecutive_games_streak": "Days in a row the team has played, this one included (a doubleheader is one day).",
    "day_after_night": "1 when the team plays a day game the day after a night game (start 5 pm Eastern or later), otherwise 0.",
    "sp_rest_days": "Days since today's starter's previous start this season (empty for his first start).",
    "pyth_winpct": f"Pythagenpat expected win rate from the team's runs scored and allowed over its last {DEFAULT_FEATURE_WINDOWS.pythagorean_window} games this season, before this game.",
}

BOX_STATS: Final[dict[str, str]] = {
    "IP": "innings pitched", "H": "hits", "R": "runs", "ER": "earned runs", "BB": "walks",
    "K": "strikeouts", "HR": "home runs", "PC": "pitches thrown", "STR": "strikes thrown",
    "AB": "at-bats", "2B": "doubles", "3B": "triples", "ID": "MLB id", "name": "name",
}  # fmt: skip

WEATHER_TEMPERATURE: Final[dict[str, str]] = {
    "dome": "a dome or closed roof",
    "cold": "below 55 F at first pitch",
    "cool": "55 to 69 F at first pitch",
    "mild": "70 to 79 F at first pitch",
    "warm": "80 to 89 F at first pitch",
    "hot": "90 F or more at first pitch",
}
WEATHER_WIND: Final[dict[str, str]] = {
    "unknown": "wind direction unknown, varying or calm, or speed missing",
    "out_light": "wind blowing out to the outfield at under 10 mph",
    "out_strong": "wind blowing out to the outfield at 10 mph or more",
    "in_light": "wind blowing in from the outfield at under 10 mph",
    "in_strong": "wind blowing in from the outfield at 10 mph or more",
    "across_light": "wind blowing across the field at under 10 mph",
    "across_strong": "wind blowing across the field at 10 mph or more",
}
POWER_GAP = "the matchup power gap (home minus away team barrel rate, minus home minus away barrel rate allowed)"
UMPIRE_CATEGORIES: Final[dict[str, str]] = {
    "most_pitcher_friendly": "+1.5 or more",
    "pitcher_friendly": "+0.5 to +1.5",
    "neutral": "-0.5 to +0.5",
    "hitter_friendly": "-1.5 to -0.5",
    "most_hitter_friendly": "below -1.5",
}
UMPIRE_SCORE = "the plate umpire's pre-game score: his extra called strikes per 100 taken pitches versus an expected-strike model and the league at the time, over his earlier plate games weighted by recency (half-life 365 days) and shrunk toward 0 by 1,200 pitches; positive = more strikes = pitcher-friendly"
EDGE_SHARE = "the starter's share of border ('shadow') pitches over all his earlier starts, shrunk toward the league share"

SWING_DECISION_LINEUP_WINDOWS: Final[dict[str, str]] = {
    "season": "each hitter's average over his earlier games this season",
    "10": "each hitter's average over his previous 10 games this season",
    "45": "each hitter's average over his previous 45 games this season",
}

LINEUP_BASE: Final[dict[str, str]] = {
    "lineup_woba": "wOBA of the starting lineup: each hitter's empirical-Bayes wOBA, weighted by his batting slot's expected plate appearances.",
    "lineup_xwoba": "Expected wOBA of the starting lineup: each hitter's empirical-Bayes xwOBA, weighted by batting slot.",
    "lineup_woba_vs_sp": "wOBA of the starting lineup against the opposing starter's throwing hand (each hitter's empirical-Bayes platoon split), weighted by batting slot.",
    "lineup_top3_woba": "Average empirical-Bayes wOBA of the three best hitters in the starting lineup.",
    "lineup_bot3_woba": "Average empirical-Bayes wOBA of the three weakest hitters in the starting lineup.",
    "n_thin": "Hitters in the starting lineup with no plate appearances yet this season.",
    "sp_throws": "Throwing hand of today's starting pitcher (L or R).",
    "lineup_matchup_whiff_family": "The lineup's expected whiff rate against the opposing starter's pitch-family mix: each hitter's empirical-Bayes whiff rate on each family, weighted by the starter's shares, then weighted by batting slot.",
    "lineup_matchup_whiff_velocity": "The lineup's expected whiff rate against the opposing starter's fastball-velocity mix, weighted by batting slot.",
    "matchup_whiff_family": "The hitter's expected whiff rate against the opposing starter's pitch-family mix (his empirical-Bayes whiff rate on each family, weighted by the starter's shares).",
    "matchup_whiff_velocity": "The hitter's expected whiff rate against the opposing starter's fastball-velocity bands.",
    "team_timing_pct": "Share of the team's tracked swings that were well timed over its last 15 games this season, shrunk toward the league by 98 swings (from 2023, when bat tracking began).",
    "team_timing_level": "The team's timing level by the previous season's percentiles: 1 poor (<10th), 2 below average, 3 average (30th-70th), 4 good, 5 great (90th+).",
}

TIMING_LEVEL_NAMES: Final[dict[str, str]] = {
    "poor": "poor (below the 10th percentile)",
    "below_average": "below average (10th-30th percentile)",
    "average": "average (30th-70th percentile)",
    "good": "good (70th-90th percentile)",
    "great": "great (90th percentile or better)",
}

SLOT_DESCRIPTIONS: Final[dict[str, str]] = {
    feature.name: feature.description for feature in SLOT_FEATURES
}
STARTER_DESCRIPTIONS: Final[dict[str, str]] = {
    feature.name: feature.description for feature in STARTER_FEATURES
}

BULLPEN: Final[dict[str, str]] = {
    "bp_ip_std": "Innings the team's bullpen has thrown this season, before this game.",
    "bp_fip": "Season-to-date FIP of the team's bullpen, before this game (empty until it has enough innings).",
    "bp_kbb_pct": "Season-to-date strikeout rate minus walk rate of the team's bullpen, before this game.",
    "bp_hr9": "Season-to-date home runs per nine innings by the team's bullpen, before this game.",
    "bp_whip": "Season-to-date walks plus hits per inning by the team's bullpen, before this game.",
    "bp_fip_r30": "FIP of the team's bullpen over its previous 30 games this season.",
}


# ---------------------------------------------------------------------------
# Table-specific definitions
# ---------------------------------------------------------------------------
TABLE_COLUMNS: Final[dict[str, dict[str, str]]] = {
    "platinum.game_features": {
        "elo_prob_home": "Elo's probability that the home team wins: both ratings, home advantage and both starters' adjustments, before this game.",
        "homeSP_proj_xwOBA_vs_lineup": f"The home starter's projected xwOBA allowed against the away lineup: his xwOBA allowed to left- and right-handed hitters over his last {GAME_FEATURES_STARTER_WINDOW} starts (not reset by season), weighted by the lineup's share of left-handed plate appearances.",
        "awaySP_proj_xwOBA_vs_lineup": f"The away starter's projected xwOBA allowed against the home lineup: his xwOBA allowed to left- and right-handed hitters over his last {GAME_FEATURES_STARTER_WINDOW} starts (not reset by season), weighted by the lineup's share of left-handed plate appearances.",
        "sp_matchup_xwOBA_diff": "Away starter's projected xwOBA against the home lineup minus the home starter's against the away lineup (positive favours the home team).",
        "weather_power_gap": f"Home minus away power in this matchup: {POWER_GAP}.",
        "umpire_score": sentence(UMPIRE_SCORE),
        "umpire_pitcher_friendly_flag": "1 when the plate umpire's pre-game score is +0.5 or more (pitcher-friendly), otherwise 0.",
        "sp_edge_share_diff": "Home starter's pre-game border-pitch share minus the away starter's.",
        "umpire_score_x_edge_gap": "The umpire score times the starters' border-share gap (home minus away): where a pitcher-friendly umpire should help the starter who works the edges.",
    },
    "platinum.lineup_features": {
        "net_matchup_woba": "The home lineup's wOBA against the away starter's hand, minus the away lineup's against the home starter's.",
    },
    "gold.pitcher_game_stats": {
        "days_rest": "Days since his previous game (any appearance), known before the start.",
    },
    "gold.bullpen_availability": {
        "relievers": "Relievers on hand: pitched in relief for the team in the previous 14 days, not today's starter, and not with another team since.",
        "bp_rested_share": "Availability of the bullpen: each reliever's availability (how likely he is to pitch given his recent work), weighted by his share of the bullpen's batters faced.",
        "bp_pitches_3d": "Relief pitches the team threw in the previous three days.",
        "bp_full_xwoba": "Quality of everyone on hand: each reliever's career xwOBA allowed (shrunk), weighted by his share of the bullpen's work.",
        "bp_avail_xwoba": "Quality of the relievers likely available: the same, weighted again by availability.",
        "bp_fatigue_xwoba": "Available minus full bullpen xwOBA: positive when the rested arms are the weaker ones.",
    },
    "gold.bullpen_game_stats": BULLPEN,
    "gold.reliever_availability": {
        "relief_games": "His relief appearances for the team in the previous 14 days.",
        "relief_batters": "Batters he faced in relief for the team in the previous 14 days (his weight in the bullpen).",
        "team_games": "The team's games in the previous 14 days.",
        "pitches_1d": "Pitches he threw yesterday or earlier today.",
        "pitches_2d": "Pitches he threw two days ago.",
        "last_game_start": "Start time of his most recent appearance before this game.",
        "yesterday_bucket": "His pitches yesterday or earlier today as a bucket: 0 none, 1 = 1-15, 2 = 16-25, 3 = 26-35, 4 = more.",
        "pitched_two_days_ago": "Whether he also pitched two days ago.",
        "availability": f"How likely a reliever in his rest state is to pitch, relative to how often he usually does, as a share of a rested reliever's figure (capped at 1); measured on {FROZEN}.",
        "career_pa": "Plate appearances he has faced over his career before this game.",
        "xwoba_eb": "His career xwOBA allowed before this game, shrunk toward the previous season's league wOBA.",
    },
    "gold.reliever_rest_effect": {
        "yesterday_bucket": "Pitches thrown yesterday or earlier today: 0 none, 1 = 1-15, 2 = 16-25, 3 = 26-35, 4 = more.",
        "pitched_two_days_ago": "Whether the reliever also pitched two days ago.",
        "reliever_games": f"Reliever-games in this rest state ({FROZEN}).",
        "appearance_rate": "Share of those reliever-games in which he pitched.",
        "usual_rate": "Average of how often those relievers usually pitch (their relief games over the team's games in the window).",
        "relative_use": "Appearance rate divided by usual rate.",
        "availability": "Relative use as a share of the rested state's, capped at 1.",
    },
    "gold.pitcher_appearance": {
        "is_starter": "Whether he started the game.",
        "pitches": "Pitches he threw in this game.",
        "batters": "Batters he faced in this game.",
        "woba_den": "Plate appearances counted for wOBA in this game.",
        "xwoba_num": "Summed expected wOBA of the plate appearances he allowed in this game.",
    },
    "gold.pitcher_game_plus": {
        "stuff_plus": GAME_METRICS["stuff_plus"],
        "location_plus": GAME_METRICS["location_plus"],
        "pitches": "Pitches he threw in this start.",
    },
    "gold.pitch_tunnel_game": {
        "best_pair": "Pitch type that tunneled best with his primary fastball in this start.",
        "worst_pair": "Pitch type that tunneled worst with his primary fastball in this start.",
        "n_pairs": "Fastball pairings scored in this start (pitch types thrown 3 or more times).",
        "n_pitches": "Pitches with trajectory data in this start.",
        "overall_tunnel_pctl": f"Percentile of this start's overall tunneling among the starts of {FROZEN}.",
        "weighted_tunnel_pctl": f"Percentile of this start's weighted tunneling among the starts of {FROZEN}.",
    },
    "gold.swing_decision_game": {
        "swing_rate": "Swings per pitch in this game.",
        "chase_rate": "Swings per pitch outside the zone in this game.",
        "zswing_rate": "Swings per pitch in the zone in this game.",
        "n_decisions": "Pitches with a swing-or-take decision in this game.",
    },
    "gold.swing_decision_lineup": {
        "n_hitters": "Starting hitters with a Swing Decision+ value (the lineup needs 7).",
    },
    "gold.starter_edge_share": {
        "pitches": "Pitches he threw in this start.",
        "edge_pitches": "Border ('shadow' region) pitches he threw in this start.",
        "prior_starts": "His starts before this one.",
        "prior_pitches": "His pitches before this start.",
        "edge_share": sentence(EDGE_SHARE) + " Known before the start.",
    },
    "gold.starter_pitch_mix": {
        "mix_prior_pitches": "His own pitches behind the mix (over his previous 10 starts).",
        "share_four_seam": "Share of his pitches that were four-seamers, over his previous 10 starts mixed with 100 league pitches.",
        "share_sinker": "Share of his pitches that were sinkers, over his previous 10 starts mixed with 100 league pitches.",
        "share_cutter": "Share of his pitches that were cutters, over his previous 10 starts mixed with 100 league pitches.",
        "share_slider": "Share of his pitches that were sliders or sweepers, over his previous 10 starts mixed with 100 league pitches.",
        "share_curveball": "Share of his pitches that were curveballs, over his previous 10 starts mixed with 100 league pitches.",
        "share_offspeed": "Share of his pitches that were changeups or splitters, over his previous 10 starts mixed with 100 league pitches.",
        "fb_share_lt93": "Share of his four-seamers and sinkers under 93 mph, over his previous 10 starts.",
        "fb_share_93_96": "Share of his four-seamers and sinkers at 93-96 mph, over his previous 10 starts.",
        "fb_share_96p": "Share of his four-seamers and sinkers at 96 mph or more, over his previous 10 starts.",
    },
    "gold.team_timing": {
        "timing_swings": "The team's tracked swings over its last 15 games this season.",
    },
    "gold.timing_windows": {
        "context": "Timing context: pitch class (hard, breaking, offspeed) and where it crossed the plate (in, mid, out relative to the batter).",
        "depth_low": "Front edge of the window: the 25th percentile contact depth (in) of well-hit balls in this context, 2023-2024.",
        "depth_high": "Back edge of the window: the 75th percentile contact depth (in) of well-hit balls in this context, 2023-2024.",
        "fit_balls": "Well-hit balls (95+ mph at 8-32 degrees) the window was fitted on.",
    },
    "gold.team_strength": {
        "elo_prob_home": "Elo's probability that the home team wins, before this game.",
    },
    "gold.umpire_game": {
        "umpire_id": "Retrosheet id of the plate umpire.",
        "umpire_name": "Plate umpire.",
        "taken_pitches": "Pitches taken in this game (called strikes, balls, blocked balls).",
        "called_strikes": "Called strikes in this game.",
        "expected_strikes": f"Called strikes the expected-strike model predicts for this game's taken pitches (location, hands, count; frozen on {FROZEN}).",
        "call_variance": "Summed binomial variance of the expected strikes.",
        "league_adjustment": "League mean residual (called minus expected strikes) per taken pitch on earlier dates this season, shrunk toward the previous season.",
        "adjusted_residual": "Called minus expected strikes in this game, minus the league adjustment.",
        "prior_games": "The umpire's plate games before this one.",
        "prior_taken_pitches": "Taken pitches in his earlier plate games.",
        "prior_weighted_pitches": "Taken pitches in his earlier plate games, weighted by recency.",
        "umpire_score": sentence(UMPIRE_SCORE),
        "umpire_category": "The umpire score's category: most pitcher friendly, pitcher friendly, neutral, hitter friendly or most hitter friendly.",
    },
    "gold.game_weather": {
        "temperature_f": "Temperature (F) at first pitch (Retrosheet).",
        "wind_speed_mph": "Wind speed (mph) at first pitch.",
        "wind_direction": "Wind direction relative to the field (tocf = out to center, fromlf = in from left, ltor = left to right, ...).",
        "sky": "Sky at first pitch (sunny, cloudy, overcast, night, dome).",
        "is_dome": "Whether the game was under a dome or closed roof.",
        "temperature_category": "dome, cold (<55 F), cool (55-69), mild (70-79), warm (80-89) or hot (90+).",
        "wind_category": "dome, unknown, or the direction (out, in, across) and speed (light <10 mph, strong 10+).",
    },
    "gold.sp_platoon": {
        "stand": "Batter side faced (L or R).",
        "sp_woba_num": "Summed wOBA value of plate appearances against this side.",
        "sp_woba_den": "Plate appearances against this side counted for wOBA.",
        "sp_xwoba_num": "Summed expected wOBA (actual value where there is no batted ball).",
    },
    "gold.team_game_statcast": {
        "team": "Batting team.",
        "opponent": "Pitching team.",
        "is_home": "1 when the batting team is the home team.",
    },
    "gold.team_batting_statcast": {
        "bat_is_home": "1 when the batting side is the home team.",
    },
    "silver.games": {
        "is_tie": "Whether the game ended tied.",
    },
    "page.team_games": {
        "game_date": "Calendar date of the game at the park.",
        "team": "The club, under its latest name in every season (Cleveland Guardians before 2022 too).",
        "opponent": "The opponent, under its latest name in every season.",
        "venue": "Home or Away.",
        "result": "Win, Loss or Tie.",
        "won": "1 for a win, 0 for a loss, blank for a tie: its mean is the win rate. Known only after the game.",
        "runs_scored": "Runs the team scored.",
        "runs_allowed": "Runs the team allowed.",
        "run_difference": "Runs scored minus runs allowed. Known only after the game.",
        "margin": "The size of the final margin: 1 run (ties too), 2 to 4 runs, or 5 or more.",
        "opponent_record": "Whether the opponent won at least half its games over the whole season, "
        "later games included: never a feature for a prediction.",
        "game_number": "Which game of the team's regular season it was, in order of first pitch.",
        "games_over_500": "Wins minus losses so far in the season, this game included.",
    },
    "page.batting_lines": {
        "game_date": "Calendar date of the game at the park.",
        "team": "The club the player batted for, under its latest name in every season.",
        "player": "The player's name.",
        "lineup_spot": "Place in the starting batting order, 1 to 9; blank for a substitute. A starter who never batted or ran has zeros.",
        "plate_appearances": "Times the player came to bat in this game. Known only after the game.",
        "at_bats": "Plate appearances without walks, hit batsmen, sacrifices and catcher interference.",
        "runs": "Runs the player scored in this game.",
        "hits": "Singles, doubles, triples and home runs in this game.",
        "doubles": "Doubles in this game.",
        "triples": "Triples in this game.",
        "home_runs": "Home runs in this game.",
        "rbi": "Runs batted in during this game.",
        "walks": "Walks in this game, intentional ones included.",
        "strikeouts": "Times the player struck out in this game.",
        "stolen_bases": "Bases stolen in this game.",
    },
    "page.pitching_lines": {
        "game_date": "Calendar date of the game at the park.",
        "team": "The club the player pitched for, under its latest name in every season.",
        "player": "The pitcher's name.",
        "role": "Starter for the box score's starting pitcher, even one replaced before facing anyone, otherwise Reliever.",
        "innings_pitched": "Innings as a box score writes them: 5.2 is five innings and two outs.",
        "hits_allowed": "Hits allowed in this game. Known only after the game.",
        "runs_allowed": "Runs charged to the pitcher in this game.",
        "earned_runs": "Earned runs charged to the pitcher in this game.",
        "walks_allowed": "Walks allowed in this game, intentional ones included.",
        "strikeouts": "Batters the pitcher struck out in this game.",
        "home_runs_allowed": "Home runs allowed in this game.",
    },
    "silver.team_game": {
        "opponent_id": "MLB team id of the opponent.",
        "opponent_name": "Opponent name.",
        "runs_scored": "Runs the team scored.",
        "runs_allowed": "Runs the team allowed.",
    },
    "silver.teams": {
        "first_season": "First season of the team in the data.",
        "last_season": "Last season of the team in the data.",
    },
    "silver.lineup_actual": {
        "source": "Where the lineup came from.",
        "team_code": "Team code.",
    },
    "silver.player_xwalk": {
        "fangraphs_id": "FanGraphs player id.",
        "bbref_id": "Baseball-Reference player id.",
        "name_first": "First name.",
        "name_last": "Last name.",
        "birth_year": "Birth year.",
        "mlb_first_year": "First MLB season.",
        "mlb_last_year": "Last MLB season.",
    },
    "silver.game_crosswalk": {
        "confidence_score": "Confidence of the Retrosheet-to-MLB game match.",
        "matched_fields": "Fields that matched.",
        "matching_method": "How the game was matched.",
        "validation_status": "Result of the match validation.",
        "matching_timestamp": "When the match was made.",
    },
    "bronze.mlb_lineups": {
        "position_code": "Position code from the MLB lineup.",
    },
    "bronze.mlb_first_pitch": {
        "scheduled_ts": "Scheduled start time.",
        "first_pitch_ts": "Actual first pitch (MLB gameInfo.firstPitch).",
        "delay_minutes": "Minutes between the scheduled start and the first pitch.",
    },
    "bronze.retro_parks": {
        "park_id": "Retrosheet park id.",
        "games": "Games played at the park in the data.",
        "first_date": "First game at the park.",
        "last_date": "Last game at the park.",
        "home_teams": "Teams that played home games there.",
    },
    "bronze.retro_umpires": {
        "position": "Umpire position: HP home plate, 1B, 2B, 3B, LF, RF.",
        "umpire_id": "Retrosheet umpire id.",
        "umpire_name": "Umpire name.",
    },
    "bronze.retro_event_starts": {
        "inning": "Inning of the event.",
        "team": "Batting team (0 away, 1 home).",
        "position": "Fielding position.",
    },
    "bronze.retro_substitutions": {
        "inning": "Inning of the substitution.",
        "team": "Team (0 away, 1 home).",
        "position": "Position the substitute took.",
        "sub_type": "Kind of substitution.",
    },
    "bronze.retro_lineups": {
        "fielding_position": "Fielding position number.",
    },
    "bronze.retro_weather": {
        "temperature_f": "Temperature (F) at first pitch.",
        "wind_speed_mph": "Wind speed (mph).",
        "wind_direction": "Wind direction relative to the field.",
        "sky": "Sky conditions.",
        "precipitation": "Precipitation.",
        "field_condition": "Field condition.",
    },
}


def merge_tables(*tables: str, extra: Mapping[str, str]) -> None:
    """Add ``extra`` to the table-specific definitions of each of ``tables``."""
    for table in tables:
        TABLE_COLUMNS.setdefault(table, {}).update(extra)


RETRO_GAME: Final[dict[str, str]] = {
    "date_raw": "Game date as Retrosheet writes it (YYYYMMDD).",
    "doubleheader": "Game number: 0 single game, 1 or 2 in a doubleheader.",
    "day_of_week": "Day of the week.",
    "away_league": "Away team's league.",
    "home_league": "Home team's league.",
    "length_outs": "Length of the game in outs.",
    "innings_played": "Innings played.",
    "day_night": "D day game, N night game.",
    "park_id": "Retrosheet park id.",
    "attendance": "Attendance.",
    "duration_minutes": "Length of the game in minutes.",
    "winning_pitcher_id": "Retrosheet id of the winning pitcher.",
    "winning_pitcher_name": "Winning pitcher.",
    "losing_pitcher_id": "Retrosheet id of the losing pitcher.",
    "losing_pitcher_name": "Losing pitcher.",
    "save_pitcher_id": "Retrosheet id of the pitcher credited with the save.",
    "save_pitcher_name": "Pitcher credited with the save.",
    "away_sp_id": "Retrosheet id of the away starter.",
    "home_sp_id": "Retrosheet id of the home starter.",
    "winning_team": "Team that won.",
    "home_team_name": "Home team name.",
    "away_team_name": "Away team name.",
}
merge_tables("bronze.retro_games", "bronze.retro_game_info", extra=RETRO_GAME)

RETRO_TEAM_STATS: Final[dict[str, str]] = {
    "AB": "At-bats.", "H": "Hits.", "2B": "Doubles.", "3B": "Triples.", "HR": "Home runs.",
    "RBI": "Runs batted in.", "SH": "Sacrifice hits (bunts).", "SF": "Sacrifice flies.",
    "HBP": "Hit by pitch.", "BB": "Walks.", "IBB": "Intentional walks.", "SO": "Strikeouts.",
    "SB": "Stolen bases.", "CS": "Caught stealing.", "GIDP": "Grounded into double plays.",
    "CI": "Reached on catcher's interference.", "LOB": "Runners left on base.",
    "PO": "Putouts.", "A": "Assists.", "E": "Errors.", "passed_balls": "Passed balls.",
    "DP": "Double plays turned.", "TP": "Triple plays turned.",
    "pitchers_used": "Pitchers used.", "individual_ER": "Earned runs charged to individual pitchers.",
    "team_ER": "Team earned runs.", "WP": "Wild pitches.", "balks": "Balks.",
}  # fmt: skip
merge_tables(
    "bronze.retro_batting", "bronze.retro_fielding", "bronze.retro_pitching",
    extra={name: f"The team's game total: {text[0].lower()}{text[1:]}" for name, text in RETRO_TEAM_STATS.items()},
)  # fmt: skip

CHADWICK: Final[dict[str, str]] = {
    "key_person": "Chadwick Bureau person id.",
    "key_uuid": "Chadwick Bureau person UUID.",
    "key_mlbam": "MLB (MLBAM) id.",
    "key_retro": "Retrosheet id.",
    "key_bbref": "Baseball-Reference id.",
    "key_bbref_minors": "Baseball-Reference minor-league id.",
    "key_fangraphs": "FanGraphs id.",
    "key_npb": "Nippon Professional Baseball id.",
    "key_sr_nfl": "Sports Reference NFL id.",
    "key_sr_nba": "Sports Reference NBA id.",
    "key_sr_nhl": "Sports Reference NHL id.",
    "key_wikidata": "Wikidata id.",
    "name_last": "Last name.",
    "name_first": "First name.",
    "name_given": "Given name.",
    "name_suffix": "Name suffix (Jr., III).",
    "name_matrilineal": "Matrilineal surname.",
    "name_nick": "Nickname.",
    "birth_year": "Birth year.", "birth_month": "Birth month.", "birth_day": "Birth day.",
    "death_year": "Death year.", "death_month": "Death month.", "death_day": "Death day.",
}  # fmt: skip
for _role, _verb in (("played", "Played"), ("managed", "Managed"), ("umpired", "Umpired")):
    for _level, _label in (("pro", "professional"), ("mlb", "MLB"), ("col", "college")):
        CHADWICK[f"{_level}_{_role}_first"] = f"{_verb}: first {_label} season."
        CHADWICK[f"{_level}_{_role}_last"] = f"{_verb}: last {_label} season."
merge_tables("bronze.chadwick_register", extra=CHADWICK)

# ---------------------------------------------------------------------------
# Odds
# ---------------------------------------------------------------------------
ODDS_API_SNAPSHOT: Final[dict[str, str]] = {
    "requested_ts": "When the Odds API snapshot was requested.",
    "snapshot_ts": "Time of the snapshot the Odds API returned.",
    "previous_ts": "Time of the previous available snapshot.",
    "next_ts": "Time of the next available snapshot.",
    "credits_remaining": "Odds API credits left after the request.",
    "n_events": "Events in the snapshot.",
}
merge_tables(
    "bronze.odds_api_snapshots", "bronze.odds_api_spread_total_snapshots", extra=ODDS_API_SNAPSHOT
)

ODDS_API_EVENTS: Final[dict[str, str]] = {
    "requested_ts": "When the snapshot listing the event was requested.",
    "event_id": "The Odds API event id.",
    "copy_no": "Which listing of the event within the snapshot (0 first, 1 second).",
    "copies_in_snapshot": "How many times the snapshot lists the event.",
    "sport_key": "The Odds API sport key.",
    "commence_ts": "Start time the feed listed for the event.",
    "home_team": "Home team as the feed names it.",
    "away_team": "Away team as the feed names it.",
    "n_bookmakers": "Books quoting the event in the snapshot.",
}
merge_tables("silver.odds_api_events", "silver.odds_api_spread_total_events", extra=ODDS_API_EVENTS)

merge_tables(
    "silver.odds_api_event_games",
    extra={
        "event_id": "The Odds API event id.",
        "n_candidates": "MLB games with these two teams the event could match.",
        "n_instants": "Snapshots in which the event appears.",
        "commence_ts": "Earliest start time the feed listed for the event.",
        "local_date": "Park-local (New York) date of the event's listed start.",
        "home_team": "Home team as the feed names it.",
        "away_team": "Away team as the feed names it.",
        "game_local_date": "Park-local date of the matched MLB game.",
        "match_tier": "How the event matched: on the same local date, or 'adjacent_day' (one day either side; the listed start is then unreliable).",
        "home_away_swapped": "Whether the feed listed home and away the other way round.",
        "start_gap_min": "Minutes between the event's listed start and the game's scheduled start.",
        "role": "primary (the event for a played game), secondary (another listing of it), unplayed (postponed or cancelled) or unmatched.",
        "reason": "Why an unmatched event did not match.",
    },
)

ODDS_API_CLOSE: Final[dict[str, str]] = {
    "event_id": "The Odds API event that supplied the close.",
    "event_role": "Role of that event (primary or secondary).",
    "bookmaker_key": "Sportsbook.",
    "close_ts": "Time of the snapshot this book's close was taken from.",
    "game_close_ts": "Time of the game's close snapshot (the latest before first pitch).",
    "requested_ts": "When that snapshot was requested.",
    "commence_ts": "Start time the feed listed.",
    "market_last_update": "When the book last updated this market.",
    "scheduled_ts": "Scheduled start.",
    "cutoff_ts": "Cutoff for a close: MLB's first pitch (the scheduled start when that is missing or suspect).",
    "lead_minutes": "Minutes between the close snapshot and the cutoff.",
    "after_scheduled": "Whether the close came after the scheduled start (a delayed game still trading).",
    "at_game_close": "Whether this book's close is from the game's close snapshot.",
    "fallback": "Whether the book's latest row was not a valid price, so its last valid row within 30 minutes was used.",
    "home_price": "Closing American odds on the home side.",
    "away_price": "Closing American odds on the away side.",
    "home_prob": "Implied home probability with the vig (1 / decimal odds).",
    "home_prob_novig": "No-vig home win probability (the two implied probabilities scaled to sum to 1).",
    "overround": "Sum of the two implied probabilities (the book's margin plus 1).",
    "home_dec": "Closing decimal odds on the home side.",
    "away_dec": "Closing decimal odds on the away side.",
    "home_spread": "The book's closing run line for the home team (-1.5 = home gives 1.5 runs).",
    "home_cover_prob_novig": "No-vig probability that the home team covers the run line.",
    "total": "The book's closing total (runs).",
    "over_price": "Closing American odds on the over.",
    "under_price": "Closing American odds on the under.",
    "over_prob_novig": "No-vig probability of the over at this line.",
    "over_dec": "Closing decimal odds on the over.",
    "under_dec": "Closing decimal odds on the under.",
    "line_disagrees": "Whether the over and under rows quoted different totals.",
    "invalid": "Whether the price pair is not a real two-sided price (overround outside 1.00-1.10, a missing side, or a line out of range).",
    "outlier": "Whether this book is far from the other books' median (5 points of probability, or 2 runs on a total).",
    "usable": "Valid, from the game's close snapshot, within 30 minutes of the cutoff and not an outlier: enters the consensus.",
}
merge_tables(
    "silver.odds_api_close_h2h", "silver.odds_api_close_spreads", "silver.odds_api_close_totals",
    extra=ODDS_API_CLOSE,
)  # fmt: skip

CONSENSUS: Final[dict[str, str]] = {
    "n_books": "Books whose close is usable.",
    "open_home_prob": "Opening implied home probability (median across books).",
    "open_home_prob_novig": "Opening no-vig home win probability (median across books).",
    "close_home_prob": "Closing implied home probability with the vig (median across usable books).",
    "close_home_prob_novig": "Closing no-vig home win probability (median across usable books).",
    "close_home_dec": "Closing decimal odds on the home team (median across usable books).",
    "close_away_dec": "Closing decimal odds on the away team (median across usable books).",
    "open_home_spread": "Opening run line for the home team (the line most books opened at).",
    "n_open_books_at_line": "Books opening at that run line or total.",
    "open_home_cover_prob_novig": "Opening no-vig probability that the home team covers.",
    "close_home_spread": "Closing run line for the home team (the line most books quoted).",
    "n_books_at_line": "Usable books quoting that closing line.",
    "close_home_cover_prob_novig": "Closing no-vig probability that the home team covers (median at the consensus line).",
    "open_total": "Opening total (the line most books opened at).",
    "open_over_prob_novig": "Opening no-vig probability of the over.",
    "close_total": "Closing total (the line most books quoted).",
    "close_over_prob_novig": "Closing no-vig probability of the over at the consensus total.",
    "close_over_dec": "Closing decimal odds on the over (median at the consensus total).",
    "close_under_dec": "Closing decimal odds on the under (median at the consensus total).",
    "line_tied": "Whether two lines were quoted by equally many books (the one priced closest to even was taken).",
    "close_ts": "Time of the closing snapshot.",
    "lead_minutes": "Minutes between the closing snapshot and first pitch.",
    "close_lead_minutes": "Minutes between the closing snapshot and first pitch.",
    "close_cutoff_utc": "Cutoff for the close: MLB's first pitch (the scheduled start when missing or suspect).",
    "first_pitch_utc": "MLB's actual first pitch.",
    "first_pitch_suspect": "Whether MLB's first-pitch time was missing or implausibly early, so the scheduled start was used.",
    "close_source": "Where the close came from (odds_api).",
    "match_conf": "How the odds were matched to the MLB game.",
    "odds_match_conf": "How the odds were matched to the MLB game.",
    "event_id": "The Odds API event that supplied the close.",
    "event_role": "Role of that event (primary or secondary).",
    "commence_ts": "Start time the feed listed.",
    "after_scheduled": "Whether the close came after the scheduled start.",
    "scheduled_ts": "Scheduled start.",
    "first_pitch_ts": "MLB's actual first pitch.",
    "cutoff_ts": "Cutoff for the close.",
}
"""Per-game consensus columns, named alone or with a ``h2h_`` / ``spread_`` / ``total_`` market prefix."""
MARKETS: Final[dict[str, str]] = {"h2h": "Moneyline", "spread": "Run line", "total": "Total"}

SBR_LINES: Final[dict[str, str]] = {
    "sportsbook": "Sportsbook.",
    "open_home_odds": "Opening American odds on the home team.",
    "open_away_odds": "Opening American odds on the away team.",
    "close_home_odds": "Closing American odds on the home team (the book's latest price when the scraper ran).",
    "close_away_odds": "Closing American odds on the away team.",
    "open_home_spread": "Opening run line for the home team.",
    "open_away_spread": "Opening run line for the away team.",
    "close_home_spread": "Closing run line for the home team.",
    "close_away_spread": "Closing run line for the away team.",
    "open_over_odds": "Opening American odds on the over.",
    "open_under_odds": "Opening American odds on the under.",
    "close_over_odds": "Closing American odds on the over.",
    "close_under_odds": "Closing American odds on the under.",
    "open_total": "Opening total.",
    "close_total": "Closing total.",
    "open_invalid": "Whether the opening price pair is not a real two-sided price.",
    "close_invalid": "Whether the closing price pair is not a real two-sided price.",
    "open_home_prob": "Opening implied home probability with the vig.",
    "close_home_prob": "Closing implied home probability with the vig.",
    "open_home_prob_novig": "Opening no-vig home win probability.",
    "close_home_prob_novig": "Closing no-vig home win probability.",
    "open_home_cover_prob_novig": "Opening no-vig probability that the home team covers.",
    "close_home_cover_prob_novig": "Closing no-vig probability that the home team covers.",
    "open_over_prob_novig": "Opening no-vig probability of the over.",
    "close_over_prob_novig": "Closing no-vig probability of the over.",
    "close_in_game": "Whether the close moved further from the open than any pre-game move does (taken after first pitch); left out of the consensus.",
    "close_line_moved": "Whether the line changed between open and close (run line) or moved more than 2 runs (total): not usable.",
    "close_usable": "Whether this close enters the consensus.",
    "close_home_dec": "Closing decimal odds on the home team.",
    "close_away_dec": "Closing decimal odds on the away team.",
    "close_over_dec": "Closing decimal odds on the over.",
    "close_under_dec": "Closing decimal odds on the under.",
}
"""Columns of the SBR scraper odds (one row per game and sportsbook)."""
merge_tables(
    "silver.odds_book_lines", "silver.odds_spread_lines", "silver.odds_total_lines", extra=SBR_LINES
)


def consensus(name: str) -> str | None:
    """A per-game odds consensus column, with or without a market prefix."""
    if name in CONSENSUS:
        return CONSENSUS[name]
    match = re.fullmatch(r"(h2h|spread|total)_(.+)", name)
    if match is None:
        return None
    market, rest = match.groups()
    base = CONSENSUS.get(rest)
    if base is None:
        return None
    return f"{MARKETS[market]}: {base[0].lower()}{base[1:]}"


ODDS_TABLES: Final[frozenset[str]] = frozenset(
    {
        "platinum.game_odds", "platinum.game_spread_total", "gold.odds_api_close_by_game",
        "gold.odds_by_game", "gold.odds_spread_by_game", "gold.odds_total_by_game",
    }
)  # fmt: skip


# ---------------------------------------------------------------------------
# Defence and framing (src.players.defense)
# ---------------------------------------------------------------------------
TAKEN_PITCH = "taken pitch with a location (called strike, ball or blocked ball)"
merge_tables(
    "gold.catcher_framing_game",
    extra={
        "catcher_id": "MLB (MLBAM) id of the catcher (Statcast fielder_2) who caught these taken pitches.",
        "taken_pitches": f"Each {TAKEN_PITCH} he caught in this game (the game's own fact).",
        "called_strikes": "Called strikes among those taken pitches (the game's own fact).",
        "expected_strikes": f"Called strikes the frozen expected-strike model predicts for those pitches (location, zone height, hands and count; fitted on {FROZEN}).",
        "league_adjustment": "League mean residual (called minus expected strikes) per taken pitch on earlier dates this season, shrunk toward the previous season's mean by 20,000 pitches; removes league-wide drift.",
        "adjusted_residual": "Extra strikes he got in this game: called minus expected strikes, minus the league adjustment per pitch (the game's own fact, never a model input).",
        "is_starter": "Whether he was the side's starting catcher in the posted lineup (a starter who caught no tracked taken pitch still has a row of zeros).",
        "prior_games": "His earlier games with a row here (caught or started), counted games only.",
        "prior_taken_pitches": "Taken pitches he caught in his earlier games (unweighted).",
        "framing_score": "His pre-game framing score: extra strikes per 100 taken pitches over his earlier games, weighted by recency (half-life 60 days) and shrunk toward 0 by 500 pitches. Positive = more strikes than expected. Pitcher and umpire are not separated out.",
    },
)
merge_tables(
    "gold.fielding_responsibility",
    extra={
        "bb_type": "Batted-ball type: ground_ball, line_drive, fly_ball or popup.",
        "angle_bin": "Lower edge (degrees) of the 5-degree spray-angle bin: -45 is the left-field line, 0 straight away centre, 40 the last bin up to the right-field line; angles beyond the lines fall in the end bins.",
        "position": "Fielding position that made the out (Statcast hit_location: 1 pitcher, 2 catcher, 3 first base, ... 9 right field).",
        "share": f"This position's share of the bin's outs ({FROZEN}, frozen); a ball in play's chance and outs above expected are split among positions 3-9 by these shares.",
        "bin_outs": f"Outs made on balls in play of this type and bin ({FROZEN}); the shares' sample size.",
        "bin_offset": f"The bin's mean outs above expected (converted minus 1 - xBA) minus its batted-ball type's mean, {FROZEN}: subtracted from every ball in the bin so xBA's misjudged spots are not charged to whoever plays there.",
    },
)
merge_tables(
    "gold.fielder_defense_game",
    extra={
        "fielder_id": "MLB (MLBAM) id of the fielder.",
        "fielding_pos": "His starting position from the posted lineup (3 first base ... 9 right field); empty when he did not start in the field.",
        "chances": "Chances he was responsible for in this game: each ball in play split among positions 3-9 by the frozen responsibility shares, summed (the game's own fact).",
        "outs_above_expected": "Outs above expected credited to him in this game: each ball in play's converted - (1 - xBA), less its bin offset, the league's earlier-date mean for its type and its park's mean, times his share (the game's own fact).",
        "is_starter": "Whether he started at positions 3-9 in the posted lineup (a starter credited with no ball in play still has a row of zeros).",
        "prior_games": "His earlier games with a row here, counted games only.",
        "prior_chances": "Chances he was credited with in his earlier games (unweighted).",
        "fielder_rating": "His pre-game rating: outs above expected per 100 chances over his earlier games at every position, weighted by recency (half-life 365 days) and shrunk toward 0 by 400 chances.",
    },
)
merge_tables(
    "gold.defense_game",
    extra={
        "team_id": "MLB team id of the fielding team (the side in the field when the other side bats).",
        "team_score": "The team's own pre-game defence: outs above expected per 100 balls in play over every ball in play it fielded in earlier games (whoever fielded it), weighted by recency (half-life 180 days) and shrunk toward 0 by 2,000 balls.",
        "prior_balls_in_play": "Balls in play the team fielded in its earlier games (unweighted).",
        "catcher_id": "MLB (MLBAM) id of the starting catcher in the posted lineup.",
        "framing_score": "The starting catcher's pre-game framing score (extra strikes per 100 taken pitches; see gold.catcher_framing_game).",
        "prior_taken_pitches": "Taken pitches the starting catcher caught in his earlier games.",
        "fielders": "Starting fielders at positions 3-9 in the posted lineup (normally 7).",
        "rated_fielders": "Of those, the ones with a pre-game rating.",
        "def_lineup_outs": f"Outs above expected per game from tonight's fielders: the sum over positions 3-9 of the starting fielder's rating / 100 times the league's chances per team-game at that position ({FROZEN}). Before this game.",
        "def_framing_strikes": f"Extra strikes per game from the starting catcher: his framing score / 100 times the league's taken pitches per team-game ({FROZEN}). Before this game.",
        "def_team_outs": f"Outs above expected per game from the team's own defence: its team score / 100 times the league's balls in play per team-game ({FROZEN}). Before this game.",
    },
)

# ---------------------------------------------------------------------------
# Platoon splits (src.players.platoon_splits and platoon_corrected)
# ---------------------------------------------------------------------------
SAME_OPP = "a switch hitter's 'same' is against left-handers and 'opposite' against right-handers"
SPLIT_EB = "split difference (opposite minus same) shrunk toward his hand group's league gap"
merge_tables(
    "gold.platoon_player_game",
    extra={
        "player_id": "MLB (MLBAM) id of the hitter or starter.",
        "role": "batter (a hitter in the posted lineup) or pitcher (a listed starting pitcher).",
        "is_home": "True when the player's team is the home team.",
        "batting_order": "Batting-order slot, 1 to 9 (empty for a pitcher).",
        "game_date": "Calendar date of the game at the park.",
        "game_seq": "The game's place in first-pitch order over all seasons (game_start, then game_pk).",
        "last_seq": "game_seq of his latest earlier game that counts toward histories (empty when he has none): always before this game.",
        "hand": "His hand as of this game, from earlier plate appearances: a hitter is S (switch) when he batted from each side in at least 10% and 20 of them, else his more common side; a pitcher's is the hand he threw with more often. Empty with no earlier plate appearance.",
        "hand_group": "Hand and role: RHB, LHB, SHB (hitters) or RHP, LHP (pitchers).",
        "pa_same": f"Career plate appearances before this game against opponents of his own hand ({SAME_OPP}).",
        "pa_opp": "Career plate appearances before this game against opponents of the other hand.",
        "xwoba_same_raw": "Career expected wOBA (allowed, for a pitcher) against same-handed opponents before this game, not shrunk.",
        "xwoba_opp_raw": "Career expected wOBA (allowed, for a pitcher) against opposite-handed opponents before this game, not shrunk.",
        "split_raw": "Raw split difference: xwOBA vs opposite minus vs same, career before this game; empty unless he has both.",
        "split_pa": "Harmonic mean of the two split plate-appearance counts: the weight of his own split (0 when either is 0).",
        "league_gap": f"His hand group's league split gap (expected wOBA vs opposite minus vs same), fitted on {FROZEN} and frozen.",
        "split_k": f"His hand group's stabilization constant: split plate appearances worth half the weight (fitted on {FROZEN}; 15,541 for RHB, so their splits barely move off the league gap).",
        "split_eb": f"His {SPLIT_EB}: (split_pa x split_raw + split_k x league_gap) / (split_pa + split_k). For a hitter positive is the usual platoon advantage; for a pitcher positive means better against same-handed hitters.",
        "level_eb": "His career expected wOBA (allowed, for a pitcher) before this game, shrunk toward the previous season's league wOBA by 150 plate appearances.",
        "xwoba_opp_eb": "His shrunk rate against opposite-handed opponents: level_eb + (share of his plate appearances vs same hand) x split_eb.",
        "xwoba_same_eb": "His shrunk rate against same-handed opponents: level_eb - (share vs opposite hand) x split_eb.",
        "league_woba": "The previous season's league wOBA (0.317 before the first season).",
        "platoon_group": "His group by split_eb (margin 0.015): hitters neutral, platoon (+0.015 or more) or reverse; starters neutral, standard (better against same-handed hitters) or reverse.",
        "better_vs": "A starter's better side: R or L, the hitters' side he is better against (empty for a hitter or a neutral starter).",
    },
)
PL_KNOWN = "among the hitters whose hand is known; empty when the starter's hand is unknown"
PL_WEIGHTED = "averaged over the lineup weighted by each slot's usual plate appearances (hitters with a known hand)"
merge_tables(
    "gold.platoon_game",
    extra={
        "game_date": "Calendar date of the game at the park.",
        "is_home": "True for the home team's lineup (batting side).",
        "game_seq": "The game's place in first-pitch order over all seasons (game_start, then game_pk).",
        "opposing_starter": "MLB (MLBAM) id of the starting pitcher this lineup faces.",
        "opposing_starter_hand": "His throwing hand as of this game (the hand he threw with more often before it); empty with no earlier pitch.",
        "hitters": "Hitters in the posted lineup (9).",
        "pl_unknown_hitters": "Hitters whose batting side is unknown (no earlier plate appearance).",
        "pl_adv_hitters": f"Hitters with the platoon advantage against the starter (the other hand, or a switch hitter), {PL_KNOWN}.",
        "pl_same_hitters": f"Hitters of the starter's own hand, {PL_KNOWN}.",
        "pl_adv_share": f"Share of hitters with the platoon advantage, {PL_KNOWN}.",
        "pl_hitter_xwoba_vs_sp": f"The lineup's projected expected wOBA against tonight's starter: each hitter's career shrunk split rate for the starter's hand ({SAME_OPP}), {PL_WEIGHTED}. Before this game.",
        "pl_sp_xwoba_vs_lineup": f"The starter's projected expected wOBA allowed to this lineup: his career shrunk split rate against each hitter's side, {PL_WEIGHTED}. Before this game.",
        "pl_matchup_xwoba": f"Projected expected wOBA of the matchup: hitter's rate + starter's rate - the previous season's league wOBA, {PL_WEIGHTED}. Before this game.",
        "pl_platoon_adv": f"Hitters in the platoon group (shrunk split +0.015 or more) who have the advantage tonight, {PL_KNOWN}.",
        "pl_platoon_no_adv": f"Hitters in the platoon group without the advantage tonight, {PL_KNOWN}.",
        "pl_neutral": "Hitters in the neutral group (shrunk split within 0.015 of 0), whatever the starter's hand.",
        "pl_reverse_adv": f"Hitters in the reverse group (shrunk split -0.015 or less) who have the usual advantage tonight, {PL_KNOWN}.",
        "pl_reverse_no_adv": f"Hitters in the reverse group facing a same-handed starter, {PL_KNOWN}.",
        "pl_sp_neutral": "1 when the opposing starter is in the neutral group, else 0 (empty when his group is unknown).",
        "pl_sp_standard": "1 when the opposing starter is in the standard group (better against same-handed hitters by 0.015 or more), else 0.",
        "pl_sp_reverse": "1 when the opposing starter is in the reverse group (better against opposite-handed hitters by 0.015 or more), else 0.",
        "pl_sp_standard_x_same": "pl_sp_standard times the lineup's share of hitters of the starter's own hand.",
        "pl_sp_reverse_x_same": "pl_sp_reverse times the lineup's share of hitters of the starter's own hand.",
    },
)
PLATOON_FIX_TARGETS: Final[dict[str, str]] = {
    "home_lineup_woba_vs_sp": "The home lineup against the away starter, averaged over the slots weighted by their usual plate appearances",
    "away_lineup_woba_vs_sp": "The away lineup against the home starter, averaged over the slots weighted by their usual plate appearances",
    "net_matchup_woba": "The home lineup's value against the away starter minus the away lineup's against the home starter",
    "home_SP_xwoba_allowed_vs_L": "The home starter's expected wOBA allowed to left-handed hitters",
    "away_SP_xwoba_allowed_vs_L": "The away starter's expected wOBA allowed to left-handed hitters",
    "SP_xwoba_allowed_vs_L_diff": "Home starter's expected wOBA allowed to left-handed hitters minus the away starter's",
    "home_SP_xwoba_allowed_vs_R": "The home starter's expected wOBA allowed to right-handed hitters",
    "away_SP_xwoba_allowed_vs_R": "The away starter's expected wOBA allowed to right-handed hitters",
    "SP_xwoba_allowed_vs_R_diff": "Home starter's expected wOBA allowed to right-handed hitters minus the away starter's",
}
"""What each corrected column measures (the V2 column of the same name, ``pfix_<group>__<name>``)."""
PLATOON_FIX_GROUPS: Final[dict[str, str]] = {
    "hand": "each hitter's season-to-date shrunk wOBA split against the starter's hand (woba_vs_L_eb / woba_vs_R_eb), as V2 has it, but with the starter's hand as of this game instead of his full-sample hand; unknown hand: the hitter's overall woba_eb",
    "offset_lineup": f"each hitter's season-to-date wOBA level (woba_eb; 0.317 without one) moved by his career {SPLIT_EB}: + p_same x split against an opposite-handed starter, - p_opp x split against a same-handed one ({SAME_OPP}); unknown hand: the level alone",
    "rates_lineup": "each hitter's career shrunk expected-wOBA split rate against the starter's side (gold.platoon_player_game xwoba_opp_eb / xwoba_same_eb); unknown hitter hand: 0.317, unknown starter hand: his career level_eb",
    "offset_starter": f"his xwoba_allowed_eb level (gold.pitcher_game_stats) moved by his career {SPLIT_EB}: + p_same x split against opposite-handed hitters, - p_opp x split against same-handed ones; unknown hand: the level",
    "rates_starter": "his career shrunk expected-wOBA-allowed split rate against hitters of that side (gold.platoon_player_game xwoba_same_eb / xwoba_opp_eb); empty when his hand is unknown",
}
"""How each correction group builds its values (``src.players.platoon_corrected``)."""


def platoon_fix_rule(match: re.Match[str], table: str) -> str | None:
    """``pfix_<group>__<V2 column>``: a corrected platoon input."""
    group, target = match.groups()
    if group not in PLATOON_FIX_GROUPS or target not in PLATOON_FIX_TARGETS:
        return None
    return (
        f"{PLATOON_FIX_TARGETS[target]}, corrected ({group}): {PLATOON_FIX_GROUPS[group]}. "
        f"Before this game (lag-1 inputs), rounded to 4 places; replaces the V2 column {target} "
        "in experiments only."
    )


# ---------------------------------------------------------------------------
# Strikeout model pitch inputs (src.strikeouts.strikeout_pitch_inputs)
# ---------------------------------------------------------------------------
K_START = "over his previous 10 starts (across seasons), before this start"
K_LINEUP = "tonight's opposing lineup, each hitter over his previous 120 games (across seasons) before this game, averaged weighted by the plate appearances each slot gets against a starter"
K_SHRUNK = "shrunk toward the previous season's league rate by"
merge_tables(
    "gold.strikeout_pitch_inputs",
    extra={
        "arm_angle_r10": f"His mean Statcast arm angle (degrees) {K_START}; 2021 on.",
        "arm_angle_change": "His mean arm angle over his previous 3 starts minus his career mean before this start (degrees; negative = dropping).",
        "lineup_whiff_vs_arm_slot": f"Whiffs per swing against pitchers of the starter's arm slot (low below 30 degrees, mid, high 45 and up, from arm_angle_r10), {K_SHRUNK} 50 swings; {K_LINEUP}.",
        "axis_deviation_r10": f"Seam-shifted wake: mean absolute gap (degrees) between his measured spin axis and the movement-implied axis on four-seamers, sinkers and changeups, {K_START}; 2020 on.",
        "release_x_sd_r10": f"Pooled within-start standard deviation (ft) of his four-seamer and sinker horizontal release point, {K_START}.",
        "release_z_sd_r10": f"Pooled within-start standard deviation (ft) of his four-seamer and sinker release height, {K_START}.",
        "ff_vaa_high_r10": f"Mean vertical approach angle (degrees at the front of the plate; negative = descending) of his four-seamers in the upper half of the zone, {K_START}.",
        "mix_entropy_r10": f"Shannon entropy (nats) of his pitch-type mix {K_START}: higher = a more even mix.",
        "usable_pitches_r10": f"Pitch types making up at least 10% of his pitches {K_START}.",
        "velo_fade_r10": f"Fastball (four-seamer, sinker) speed from his 61st pitch of a start on, minus over his first 30 (mph), pooled {K_START}.",
        "tto_k_drop_r30": f"Strikeouts per plate appearance the third time or later through the order minus the first time, each {K_SHRUNK} 50 plate appearances, over his previous 30 starts (negative = fewer strikeouts late).",
        "tto_xwoba_rise_r30": f"Expected wOBA allowed the third time or later through the order minus the first time, each {K_SHRUNK} 50 plate appearances, over his previous 30 starts.",
        "edge_called_strike_r10": f"Called strikes per taken pitch in the shadow zone (67-133% of the zone's half-size), {K_SHRUNK} 50 taken pitches, {K_START}.",
        "ahead_share_r10": f"Share of his pitches thrown ahead in the count (more strikes than balls), {K_START}.",
        "one_one_strike_r10": f"Share of his 1-1 pitches that were strikes (called, swinging, foul or in play), {K_START}.",
        "two_strike_top_share_r10": f"Share of his two-strike pitches from his best whiff family (hard, breaking or off-speed, by whiffs per swing with at least 30 swings), {K_START}.",
        "lineup_two_strike_foul": f"Fouls per two-strike swing, {K_SHRUNK} 50 swings; {K_LINEUP}.",
        "lineup_two_strike_contact": f"Contact (swings not missed) per two-strike swing, {K_SHRUNK} 50 swings; {K_LINEUP}.",
        "lineup_bat_speed": f"Mean tracked bat speed (mph; swings of 50 mph or more), shrunk toward the previous season's league mean by 25 swings; {K_LINEUP}. 2023 on.",
        "lineup_swing_length": f"Mean tracked swing length (ft), shrunk toward the previous season's league mean by 25 swings; {K_LINEUP}. 2023 on.",
        "lineup_attack_angle": f"Mean tracked attack angle (degrees; positive = swinging upward), shrunk toward the previous season's league mean by 25 swings; {K_LINEUP}. 2023 on.",
        "lineup_swing_tilt": f"Mean tracked swing-path tilt (degrees), shrunk toward the previous season's league mean by 25 swings; {K_LINEUP}. 2023 on.",
        "attack_vaa_gap": "The lineup's attack angle plus the starter's high four-seamer approach angle (ff_vaa_high_r10), in degrees: near 0 = the swing plane matches the pitch's descent.",
        "location_matchup_whiff": f"Hitters' whiffs per swing in each zone quadrant (up/down, inside/outside to the hitter; {K_SHRUNK} 50 swings), weighted by the starter's share of pitches there {K_START}; {K_LINEUP}.",
        "lineup_chase_breaking_low": f"Swings per breaking ball below the zone, {K_SHRUNK} 50 pitches; {K_LINEUP}.",
        "run_value_per100_r10": f"Statcast pitcher run value (delta_pitcher_run_exp; positive = runs saved) per 100 pitches, {K_START}.",
        "team_shift_rate_r20": "Share of pitches with a recorded infield alignment that were an infield shift, for the starter's team in the field over its previous 20 games, before this game.",
        "hard_hit_allowed_hard_r10": f"Balls in play hit 95 mph or harder per tracked ball in play on his hard pitches (four-seamer, sinker, cutter), {K_SHRUNK} 20 balls in play, {K_START}.",
        "hard_hit_allowed_breaking_r10": f"Balls in play hit 95 mph or harder per tracked ball in play on his breaking balls (sliders, sweepers, curves), {K_SHRUNK} 20 balls in play, {K_START}.",
        "hard_hit_allowed_offspeed_r10": f"Balls in play hit 95 mph or harder per tracked ball in play on his off-speed pitches (changeup, splitter, forkball, screwball), {K_SHRUNK} 20 balls in play, {K_START}.",
        "barrel_allowed_r10": f"Barrels per tracked ball in play allowed, {K_SHRUNK} 20 balls in play, {K_START}.",
        "xslg_allowed_r10": f"Mean expected slugging on balls in play allowed, {K_SHRUNK} 20 balls in play, {K_START}.",
    },
)

# ---------------------------------------------------------------------------
# Finished-later games and the Odds API pitcher props
# ---------------------------------------------------------------------------
merge_tables(
    "silver.finished_later",
    extra={
        "source": "What marks the game as finished on a later day: retrosheet (Retrosheet's game_status 'suspended'), first_pitch (bronze.mlb_first_pitch lists it played on more than one date, 2024 on) or both.",
    },
)
merge_tables(
    "bronze.odds_api_pitcher_prop_snapshots",
    extra={
        "event_id": "The Odds API event id (the one the game's closing moneyline came from, else its run line's or total's).",
        "offset_minutes": "Minutes before the cutoff the snapshot was asked for: 0 (the close, one second before the cutoff), 30, 60, ... 180.",
        "cutoff_ts": "The game's cutoff: its actual first pitch, or the scheduled start when the first pitch is missing or suspect.",
        "requested_ts": "The time the historical snapshot was asked for (the cutoff minus the offset).",
        "status": "HTTP status of the request: 200 (a snapshot) or 404 (none; its snapshot columns are empty).",
        "snapshot_ts": "Time of the snapshot the Odds API returned (at or before the requested time).",
        "previous_ts": "Time of the previous available snapshot.",
        "next_ts": "Time of the next available snapshot.",
        "credits_remaining": "Odds API credits left after the request.",
        "credits_billed": "Credits the request was billed (the x-requests-last header).",
        "n_bookmakers": "Books quoting pitcher props in the snapshot.",
    },
)
merge_tables(
    "silver.odds_api_pitcher_prop_players",
    extra={
        "player_name": "The pitcher's name as the book spelled it (the prop outcome's description).",
        "mlbam_id": "MLB (MLBAM) id the name was matched to in this game; empty when ambiguous or unmatched.",
        "match_method": "How the name matched: pitched_in_game, team_season, team_season_starts (two of that name, settled by starts), the _loose versions (same last name and first initial, or names swapped), league_season, ambiguous or unmatched.",
        "n_candidates": "Pitchers in the deciding pool the name fitted (1 for a clean match, 0 unmatched).",
        "team_id": "MLB team id he pitched for in this game (empty when he did not pitch or was not matched).",
        "started_game": "Whether the matched pitcher was one of the game's two box-score starters (empty when unmatched).",
    },
)


# ---------------------------------------------------------------------------
# MLB Stats API play-by-play (src/mlb/mlb_play_by_play.py)
# ---------------------------------------------------------------------------
PBP_PLAY_KEY: Final[dict[str, str]] = {
    "at_bat_index": "Plate appearance number in the game, counting from 0 (Statcast's at_bat_number is this plus 1).",
}
PBP_TIMES: Final[dict[str, str]] = {
    "start_time": "When it began, as an instant (the API's UTC time), shown in Eastern time.",
    "end_time": "When it ended, as an instant (the API's UTC time), shown in Eastern time.",
}
merge_tables(
    "bronze.mlb_pbp_plays",
    extra={
        **PBP_PLAY_KEY,
        **PBP_TIMES,
        "inning": "Inning.",
        "half_inning": "top (the away team bats) or bottom (the home team bats).",
        "is_top_inning": "True in the top of the inning (the away team bats).",
        "batter_id": "MLB (MLBAM) id of the batter at the plate when the plate appearance ended (a pinch hitter sent up mid-count, not the batter he replaced).",
        "batter_name": "The batter's name.",
        "bat_side": "Side the batter hit from: L or R.",
        "pitcher_id": "MLB (MLBAM) id of the pitcher who finished the plate appearance (not always the one who began it).",
        "pitcher_name": "The pitcher's name.",
        "pitch_hand": "The pitcher's throwing hand: L or R.",
        "men_on_base": "MLB's label for the runners on base when it began: Empty, Men_On, RISP, Loaded.",
        "result_type": "The API's kind of play (atBat).",
        "event": "Result as MLB names it (Single, Strikeout, Walk, Field Error, ...).",
        "event_type": "Result as a code (single, strikeout, walk, field_error, ...).",
        "description": "MLB's sentence describing the plate appearance.",
        "rbi": "Runs batted in on the plate appearance.",
        "away_score": "Away team's runs after the plate appearance.",
        "home_score": "Home team's runs after the plate appearance.",
        "is_out": "Whether the batter was out.",
        "balls": "Balls in the final count.",
        "strikes": "Strikes in the final count.",
        "outs": "Outs in the inning after the plate appearance.",
        "is_complete": "Whether the plate appearance was completed.",
        "is_scoring_play": "Whether a run scored during it.",
        "has_review": "Whether a replay review took place during it.",
        "has_out": "Whether any out was recorded during it (the batter's or a runner's).",
    },
)
merge_tables(
    "bronze.mlb_pbp_events",
    extra={
        **PBP_PLAY_KEY,
        **PBP_TIMES,
        "event_index": "Order of the event within the plate appearance, counting from 0.",
        "event_kind": "pitch, no_pitch (an automatic ball or strike, or code N), pickoff, stepoff, or action (substitutions, steals, mound visits, status changes, ...).",
        "is_pitch": "Whether the event is a pitch thrown.",
        "pitch_number": "Pitch number in the plate appearance (automatic balls and strikes have one; Statcast's pitch_number counts the same way).",
        "play_id": "MLB's id of the pitch or pickoff (the id in Savant's video links).",
        "action_play_id": "For an action that happened on a pitch (a steal, a wild pitch), the play_id of that pitch.",
        "code": "For a pitch, the call code (B ball, C called strike, S swinging strike, F foul, X in play, *B ball in the dirt, V/VB/VP automatic ball, ...); for a pickoff, the base (1, 2, 3); PSO a pitcher step-off.",
        "description": "MLB's description of the event (the call, or the action's sentence).",
        "event": "For an action, what happened as MLB names it (Stolen Base 2B, Pitching Substitution, Wild Pitch, ...).",
        "event_type": "For an action, what happened as a code (stolen_base_2b, pitching_substitution, wild_pitch, ...).",
        "pitch_type": "MLB's pitch type code (FF four-seam, SL slider, ...); Statcast's pitch_type is the source of truth.",
        "is_in_play": "Whether the pitch was put in play.",
        "is_strike": "Whether the pitch counted as a strike.",
        "is_ball": "Whether the pitch counted as a ball.",
        "is_out": "Whether the event put someone out.",
        "has_review": "Whether the event was reviewed on replay.",
        "is_scoring_play": "For an action, whether a run scored on it.",
        "away_score": "For an action, the away team's runs after it.",
        "home_score": "For an action, the home team's runs after it.",
        "runner_going": "Whether a runner was going on the pitch.",
        "from_catcher": "For a pickoff, whether the catcher threw it.",
        "disengagement_num": "The pitcher's disengagement count in the plate appearance (step-offs and pickoffs, 2023 on).",
        "violation_type": "Kind of rule violation (pitcher_pitch_timer, batter_timeout, ...), 2023 on.",
        "violation_player_id": "MLB (MLBAM) id of the player who committed the violation.",
        "balls": "Balls in the count after the event.",
        "strikes": "Strikes in the count after the event.",
        "outs": "Outs in the inning after the event.",
        "player_id": "For an action, MLB (MLBAM) id of the player it concerns (the substitute, the runner).",
        "position_code": "For a substitution, the position code of the player coming in (1 pitcher ... 10 designated hitter, 11 pinch hitter, 12 pinch runner).",
        "batting_order": "For a substitution, the API's batting-order code: slot times 100 plus the substitution number (301 replaces the starter in slot 3).",
        "replaced_player_id": "For a substitution, MLB (MLBAM) id of the player leaving.",
        "is_substitution": "Whether the event is a substitution.",
        "is_base_running_play": "Whether the action moved or put out a runner between pitches (steal, caught stealing, pickoff, wild pitch, passed ball, balk, defensive indifference).",
    },
)
merge_tables(
    "bronze.mlb_pbp_runners",
    extra={
        **PBP_PLAY_KEY,
        "runner_index": "Order of the movement within the plate appearance, counting from 0 (one runner can move more than once).",
        "runner_id": "MLB (MLBAM) id of the runner (the batter, when he is the one moving).",
        "runner_name": "The runner's name.",
        "origin_base": "Base the runner was on when the plate appearance began (empty for the batter).",
        "start_base": "Base the runner was on when this movement began (empty for the batter).",
        "end_base": "Base the runner reached: 1B, 2B, 3B or score (empty when he was put out).",
        "out_base": "Base at which the runner was put out.",
        "is_out": "Whether the runner was put out on this movement.",
        "out_number": "Which out of the inning it was (1, 2, 3).",
        "event": "The event that moved him, as MLB names it (Single, Wild Pitch, Stolen Base 2B, ...).",
        "event_type": "The event that moved him, as a code.",
        "movement_reason": "MLB's reason code for the move (r_adv_force, r_adv_play, r_stolen_base_2b, r_force_out, r_thrown_out, ...).",
        "responsible_pitcher_id": "MLB (MLBAM) id of the pitcher the run is charged to (set only when the runner scores).",
        "is_scoring_event": "Whether the runner scored.",
        "rbi": "Whether the run counts as a run batted in.",
        "earned": "Whether the run is earned.",
        "team_unearned": "Whether the run is unearned to the team (earned to a reliever, unearned to the team).",
        "play_index": "event_index of the event in the plate appearance that moved him.",
    },
)
merge_tables(
    "bronze.mlb_pbp_credits",
    extra={
        **PBP_PLAY_KEY,
        "runner_index": "The runner movement the credit belongs to (bronze.mlb_pbp_runners).",
        "credit_index": "Order of the credit within the movement, counting from 0.",
        "player_id": "MLB (MLBAM) id of the fielder credited.",
        "position_code": "The fielder's position code (1 pitcher, 2 catcher, ... 9 right field).",
        "credit": "Kind of credit: f_putout, f_assist, f_assist_of (outfield assist), f_fielded_ball, f_deflection, f_touch, f_throwing_error, f_fielding_error, f_error_dropped_ball, ...",
    },
)


# ---------------------------------------------------------------------------
# MLB schedule, airport weather and Savant's season leaderboards
# ---------------------------------------------------------------------------
AFTER_GAME = "Published after the game, so models use it only from earlier games."
merge_tables(
    "bronze.mlb_schedule_info",
    extra={
        "official_date": "MLB's official date of the game (a rescheduled game carries its new date).",
        "game_datetime_utc": "Scheduled start as an instant (MLB's gameDate), shown in Eastern time.",
        "day_night": "MLB's own day or night label.",
        "double_header": "MLB's doubleheader code: N none, Y traditional, S split.",
        "game_number": "Game number on the day: 2 for the second game of a doubleheader, else 1.",
        "series_game_number": "This game's place in its series, 1 for the opener.",
        "games_in_series": "Games in the series.",
        "scheduled_innings": "Innings the game was scheduled for.",
        "venue_id": "MLB id of the ballpark.",
        "venue_name": "Ballpark name.",
        "venue_latitude": "Ballpark latitude (degrees).",
        "venue_longitude": "Ballpark longitude (degrees, east positive).",
        "venue_azimuth": "Compass bearing from home plate to centre field (degrees clockwise from north).",
        "venue_elevation_ft": "Ballpark elevation (feet).",
        "venue_time_zone": "The ballpark's time zone.",
        "roof_type": "Roof type of the ballpark.",
        "turf_type": "Playing surface of the ballpark.",
        "capacity": "Seating capacity of the ballpark.",
        "left_line_ft": "Distance to the wall down the left-field line (feet).",
        "left_center_ft": "Distance to the left-centre wall (feet).",
        "center_ft": "Distance to the centre-field wall (feet).",
        "right_center_ft": "Distance to the right-centre wall (feet).",
        "right_line_ft": "Distance to the wall down the right-field line (feet).",
        "attendance": f"Attendance of this game. {AFTER_GAME}",
        "game_duration_minutes": f"How long this game took (minutes). {AFTER_GAME}",
        "first_pitch_utc": f"Actual first pitch as an instant, shown in Eastern time. {AFTER_GAME}",
    },
)
merge_tables(
    "gold.air_weather",
    extra={
        "air_temp_f_pre": "Air temperature (F) at the nearest airport station, from the latest complete report filed at least 60 minutes before the scheduled start (and at most 180 minutes before that cutoff).",
        "station_pressure_hpa": "Air pressure at the ballpark's elevation (hPa), from that report's altimeter setting by the standard atmosphere.",
        "air_density_kgm3": "Density of the moist air (kg per cubic metre) from that report's temperature, humidity and the ballpark's pressure.",
        "dew_point_f": "Dew point (F) in that report.",
        "humidity_pct": "Relative humidity (percent) from that report's temperature and dew point.",
        "vapor_pressure_hpa": "Water vapour pressure (hPa) from that report's dew point.",
        "station": "Airport weather station read for this ballpark (not a model input).",
        "obs_age_min": "Minutes between the report and the cutoff, 60 minutes before the scheduled start (not a model input).",
    },
)
SAVANT_BOARD = "Baseball Savant's season leaderboard; a game reads the previous completed season's"
merge_tables(
    "bronze.savant_sprint_speed",
    extra={
        "season": f"Season of the leaderboard row ({SAVANT_BOARD}).",
        "player_id": "MLB (MLBAM) id of the player.",
        "position": "The player's position as Savant lists it.",
        "age": "The player's age as Savant lists it.",
        "competitive_runs": "Savant's count of the player's competitive runs behind the sprint speed.",
        "bolts": "Savant's count of the player's bolts (runs of at least 30 ft/s).",
        "hp_to_1b": "Savant's home-plate-to-first-base time (seconds).",
        "sprint_speed": "Sprint speed (ft/s) in the player's fastest one-second window; players with at least 10 sprint opportunities.",
    },
)
merge_tables(
    "bronze.savant_pop_time",
    extra={
        "season": f"Season of the leaderboard row ({SAVANT_BOARD}).",
        "catcher_id": "MLB (MLBAM) id of the catcher.",
        "age": "The catcher's age as Savant lists it.",
        "maxeff_arm_2b_3b_sba": "Arm strength (mph, Savant's max-effort measure) on steal attempts of second and third.",
        "exchange_2b_3b_sba": "Glove-to-release time (seconds) on steal attempts of second and third.",
        "pop_2b_sba_count": "Steal attempts of second base measured.",
        "pop_2b_sba": "Pop time to second base (seconds, glove to the ball reaching the base) on all steal attempts.",
        "pop_2b_cs": "Pop time to second base (seconds) on runners caught stealing.",
        "pop_2b_sb": "Pop time to second base (seconds) on successful steals.",
        "pop_3b_sba_count": "Steal attempts of third base measured.",
        "pop_3b_sba": "Pop time to third base (seconds) on all steal attempts.",
        "pop_3b_cs": "Pop time to third base (seconds) on runners caught stealing.",
        "pop_3b_sb": "Pop time to third base (seconds) on successful steals.",
    },
)

CARD_BOARD = "Season of the leaderboard row. A whole-season total, for the dashboard only, never a model input."
MLB_PLAYER = "MLB (MLBAM) id of the player."
RANKED = "Savant's percentile rank (0-100, higher is better) of"
PERCENTILE_NAMES: Final[dict[str, str]] = {
    "xwoba": "expected wOBA",
    "xba": "expected batting average",
    "xslg": "expected slugging",
    "xiso": "expected isolated power",
    "xobp": "expected on-base percentage",
    "brl": "barrels",
    "brl_percent": "barrel rate",
    "exit_velocity": "average exit velocity",
    "max_ev": "maximum exit velocity",
    "hard_hit_percent": "hard-hit rate",
    "k_percent": "strikeout rate",
    "bb_percent": "walk rate",
    "whiff_percent": "whiff rate",
    "chase_percent": "chase rate",
    "arm_strength": "arm strength",
    "sprint_speed": "sprint speed",
    "oaa": "outs above average",
    "bat_speed": "bat speed",
    "squared_up_rate": "squared-up rate",
    "swing_length": "swing length",
}
merge_tables(
    "bronze.savant_batter_percentiles",
    extra={
        "season": CARD_BOARD,
        "player_id": MLB_PLAYER,
        "player_name": "Player name as Savant lists it (last, first).",
        **{
            column: f"{RANKED} the hitter's {name}; empty where Savant does not rank the player."
            for column, name in PERCENTILE_NAMES.items()
        },
    },
)
merge_tables(
    "bronze.savant_batting_run_value",
    extra={
        "season": CARD_BOARD,
        "player_id": MLB_PLAYER,
        "team_id": "MLB team id.",
        "pa": "Plate appearances on Savant's run-value board.",
        "pitches": "Pitches seen on Savant's run-value board.",
        "runs_all": "Batting run value: runs above average from every pitch the hitter saw (Savant's swing/take board, context neutral).",
        "runs_heart": "Batting run value on pitches in the heart of the zone.",
        "runs_shadow": "Batting run value on pitches in the shadow of the zone's edge.",
        "runs_chase": "Batting run value on pitches in the chase area.",
        "runs_waste": "Batting run value on pitches in the waste area, far from the zone.",
    },
)
merge_tables(
    "bronze.savant_baserunning_run_value",
    extra={
        "season": CARD_BOARD,
        "player_id": MLB_PLAYER,
        "runner_runs_tot": "Baserunning run value (runs above average), extra bases taken and steals together.",
        "runner_runs_xb": "Baserunning runs from taking extra bases.",
        "runner_runs_sbx": "Baserunning runs from stolen-base play.",
        "runner_moves": "Savant's count of the runner's advance opportunities moved on (N_runner_moved).",
    },
)
FIELD_RUNS = "Fielding runs above average from"
merge_tables(
    "bronze.savant_fielding_run_value",
    extra={
        "season": CARD_BOARD,
        "player_id": MLB_PLAYER,
        "total_runs": "Fielding run value: all of Savant's defensive metrics on one run scale.",
        "inf_of_runs": "Fielding run value from infield and outfield play.",
        "range_runs": f"{FIELD_RUNS} range (outs above average).",
        "arm_runs": f"{FIELD_RUNS} the fielder's throwing arm.",
        "dp_runs": f"{FIELD_RUNS} double plays.",
        "rec1b_runs": f"{FIELD_RUNS} receiving throws at first base.",
        "catching_runs": "Fielding run value from catching.",
        "framing_runs": f"{FIELD_RUNS} catcher framing.",
        "throwing_runs": f"{FIELD_RUNS} catcher throwing.",
        "blocking_runs": f"{FIELD_RUNS} catcher blocking.",
        "abs_runs": f"{FIELD_RUNS} the catcher's ball-strike (ABS) challenges.",
        "outs_total": "Outs the player was in the field for.",
        **{
            f"outs_{position}": f"Outs in the field at position {position} (2 catcher, 3 first base ... 9 right field)."
            for position in range(2, 10)
        },
    },
)
merge_tables(
    "bronze.savant_outs_above_average",
    extra={
        "season": CARD_BOARD,
        "player_id": MLB_PLAYER,
        "position": "The player's primary position as Savant lists it.",
        "fielding_runs_prevented": "Runs prevented by the player's range, as Savant's board rounds them.",
        "outs_above_average": "Outs above average (range): outs made beyond what an average fielder makes on the same chances; players with at least 10 attempts.",
    },
)
merge_tables(
    "bronze.savant_arm_strength",
    extra={
        "season": CARD_BOARD,
        "player_id": MLB_PLAYER,
        "total_throws": "Throws measured (players with at least 50).",
        "max_arm_strength": "Hardest throw (mph).",
        "arm_inf": "Arm strength (mph) on infield throws.",
        "arm_of": "Arm strength (mph) on outfield throws.",
        "arm_overall": "Arm strength (mph), Savant's overall measure of the player's harder throws.",
    },
)
merge_tables(
    "gold.batter_season_stats",
    extra={
        "season": "Season of the totals. A whole-season summary, never a model input.",
        "player_id": MLB_PLAYER,
        "runs_scored": "Runs the hitter scored (MLB play-by-play).",
        "rbi": "Runs batted in (MLB play-by-play).",
        "stolen_bases": "Bases stolen (MLB play-by-play).",
        "caught_stealing": "Times caught stealing, pickoffs on a steal attempt included.",
    },
)
merge_tables(
    "gold.pitcher_season_stats",
    extra={
        "season": "Season of the totals. A whole-season summary, never a model input.",
        "player_id": MLB_PLAYER,
        "wins": "Official pitching wins (Retrosheet game logs).",
        "losses": "Official pitching losses (Retrosheet game logs).",
        "saves": "Official saves (Retrosheet game logs).",
        "pitching_outs": "Outs recorded (MLB play-by-play).",
        "strikeout_total": "Batters struck out.",
        "hits_allowed": "Hits allowed.",
        "walks_allowed": "Walks allowed, intentional ones included, hit batters not.",
        "runs_allowed": "Runs charged to the pitcher, inherited runners going to whoever let them on.",
        "earned_runs": "Earned runs charged to the pitcher.",
        "innings_pitched": "Innings as baseball writes them: 180.2 is 180 innings and two outs.",
        "era": "Earned runs per nine innings, from pitching_outs; empty with no out recorded.",
        "whip": "Walks plus hits per inning, from pitching_outs; empty with no out recorded.",
    },
)
merge_tables(
    "gold.batter_card",
    extra={
        "season": "Season of the card. A whole-season summary, never a model input.",
        "player_id": MLB_PLAYER,
        "player_name": "The hitter's name (Chadwick register).",
        "pa": "The hitter's regular-season plate appearances.",
        "stat_order": "The statistic's place: 1 to 20 are the rows of Savant's card, higher numbers the statistics a viewer can add.",
        "section": "Section of the card: Value, Batting, Fielding or Running.",
        "stat": "The statistic.",
        "shown_by_default": "True for the twenty rows the card shows before anything is added.",
        "direction": "Which values are good: higher, lower, or neutral (neither).",
        "value": "The hitter's value: runs or a season count, mph, feet per second, a rate from 0 to 1 (xwOBA, xBA, xSLG), OPS or a percentage. Empty where the data is not held.",
        "display": "The value as the card prints it.",
        "percentile": "Percentile from 1 to 100. Higher is better, except for a neutral statistic, where it is higher for a higher value.",
        "qualified": "True when the player qualifies on this statistic (drawn solid with its number); an unqualified player's bar is faded.",
        "percentile_source": "savant: Savant's own rank. computed: ranked by this project against Savant's ranked players, or its own qualifying rule.",
    },
)
merge_tables(
    "gold.batter_card_splits",
    extra={
        **TABLE_COLUMNS["gold.batter_card"],
        "pitcher_hand": "The pitcher's throwing hand the row is split on: L or R.",
        "pa": "The hitter's regular-season plate appearances against that hand.",
        "qualifying_pa": "Plate appearances against that hand that qualify (the project's rule): 2.1 per team game times the league's share of plate appearances against the hand that season.",
        "stat_order": "The statistic's place, as on gold.batter_card (batting rows only).",
        "value": "The hitter's value against that hand, in the units of gold.batter_card.",
        "percentile": "Percentile from 1 to 100 against the hitters qualified against that hand that season. Higher is better, except for a neutral statistic, where it is higher for a higher value.",
        "qualified": "True when the hitter's plate appearances against the hand reach qualifying_pa.",
        "percentile_source": "computed: ranked by this project (Savant's ranks cover whole seasons only).",
    },
)
merge_tables(
    "bronze.savant_pitcher_percentiles",
    extra={
        "season": CARD_BOARD,
        "player_id": MLB_PLAYER,
        "player_name": "Player name as Savant lists it (last, first).",
        **{
            column: f"{RANKED} the pitcher's {name}; empty where Savant does not rank the player."
            for column, name in {
                **PERCENTILE_NAMES,
                "xera": "expected ERA (xERA)",
                "fb_velocity": "fastball velocity",
                "fb_spin": "fastball spin",
                "curve_spin": "curveball spin",
                "xwoba": "expected wOBA allowed",
            }.items()
        },
    },
)
TABLE_COLUMNS["bronze.savant_pitching_run_value"] = {
    **TABLE_COLUMNS["bronze.savant_batting_run_value"],
    "pa": "Batters faced on Savant's run-value board.",
    "pitches": "Pitches thrown on Savant's run-value board.",
    "runs_all": "Pitching run value: runs saved against average over every pitch thrown (positive is good; Savant's swing/take board, context neutral).",
    "runs_heart": "Pitching run value on pitches in the heart of the zone.",
    "runs_shadow": "Pitching run value on pitches in the shadow of the zone's edge.",
    "runs_chase": "Pitching run value on pitches in the chase area.",
    "runs_waste": "Pitching run value on pitches in the waste area, far from the zone.",
}
merge_tables(
    "bronze.savant_pitch_arsenal_run_value",
    extra={
        "season": CARD_BOARD,
        "player_id": MLB_PLAYER,
        "pitch_type": "Statcast pitch type code.",
        "pitch_name": "Pitch type name.",
        "run_value_per_100": "Run value per 100 pitches of this type (positive is good for the pitcher), as Savant rounds it.",
        "run_value": "Run value of this pitch type (positive is good for the pitcher), rounded to a whole run.",
        "pitches": "Pitches of this type thrown.",
        "pitch_usage": "This type's share of the pitcher's pitches (percent).",
        "pa": "Plate appearances ending on this pitch type.",
    },
)
merge_tables(
    "gold.pitcher_card",
    extra={
        **TABLE_COLUMNS["gold.batter_card"],
        "player_name": "The pitcher's name (Chadwick register).",
        "pa": "Batters the pitcher faced in the regular season.",
        "stat_order": "The statistic's place: 1 to 16 are the rows of Savant's card, higher numbers the statistics a viewer can add.",
        "section": "Section of the card: Value or Pitching.",
        "value": "The pitcher's value: runs or a season count, innings (180.2 is two outs past 180), ERA, xERA (this project's estimate), WHIP, mph, feet, a rate from 0 to 1 (xBA) or a percentage. Empty where not held or where no pitch of the kind was thrown.",
        "percentile": "Percentile from 1 to 100, higher always better for the pitcher.",
        "percentile_source": "savant: Savant's own rank. computed: ranked by this project. none thrown: no pitch of that run-value family, so no value.",
    },
)
merge_tables(
    "gold.pitcher_card_splits",
    extra={
        **TABLE_COLUMNS["gold.pitcher_card"],
        "batter_side": "The side the batters hit from: L or R.",
        "pa": "Batters of that side the pitcher faced in the regular season.",
        "qualifying_pa": "Batters of that side that qualify (the project's rule): 1.25 per team game times the league's share of batters faced of that side that season.",
        "percentile": "Percentile from 1 to 100 against the pitchers qualified against that side that season, higher better for the pitcher.",
        "qualified": "True when the batters faced of that side reach qualifying_pa.",
        "percentile_source": "computed: ranked by this project.",
    },
)

merge_tables(
    "gold.pitcher_pitch_usage",
    extra={
        "season": "Regular season the row covers.",
        "player_id": "The pitcher's MLB player id.",
        "pitch_type": "Statcast pitch type code; knuckle curves and slow curves are counted as curveballs (CU).",
        "pitch_name": "Short pitch name.",
        "pitch_order": "The pitch type's place in the pitcher's season by share of all the pitcher's pitches: 1 is the most thrown.",
        "listed": "True when the type is at least 0.5% of the pitcher's pitches; the card lists only these.",
        "season_pitches": "Pitches with a pitch type the pitcher threw in the season, pitchouts and unidentified pitches left out.",
        "type_pitches": "Pitches of this type the pitcher threw in the season.",
        "season_share": "This type's share of those pitches, in percent.",
        "batter_side": "The side the batters hit from: L or R.",
        "side_pitches": "Those pitches thrown to batters of that side.",
        "pitches": "Pitches of this type to batters of that side.",
        "usage": "This type's share of those pitches to that side, in percent. Empty when no pitch was thrown to that side.",
        "usage_display": "The usage as the card prints it: a whole percent, <1% when it rounds to nothing, 0% when none was thrown.",
        "run_value": "Runs saved on this type against that side: the sum of the pitches' run values (positive is good for the pitcher).",
        "run_value_display": "The run value as the card prints it: signed and rounded once.",
    },
)

# ---------------------------------------------------------------------------
# Game setting and the starters' hook (shared by the datapoint families and the strikeout inputs)
# ---------------------------------------------------------------------------
GAME_CLOCK: Final[dict[str, str]] = {
    "no_dh_game": "1 when pitchers bat for both sides (both posted lineups hold a pitcher), else 0.",
    "is_night": "1 when the scheduled start is at or after 17:00 on the ballpark's local clock.",
    "local_start_hour": "Scheduled start on the ballpark's local clock (hours since midnight).",
    "twilight_start": "1 when the local scheduled start is from 16:00 to 18:59.",
    "era_pitch_clock": "1 from 2023: pitch clock, shift ban and bigger bases.",
    "era_abs": "1 from 2026: the automated ball-strike (ABS) challenge system.",
}
HOOK_WINDOW = (
    "over the team's previous 20 games (across seasons), before this game; empty under 5 starts"
)
HOOK: Final[dict[str, str]] = {
    "team_starter_pitches_r20": f"Mean pitches thrown by the team's starters {HOOK_WINDOW}.",
    "team_starter_bf_r20": f"Mean batters faced by the team's starters {HOOK_WINDOW}.",
    "team_tto3_share_r20": f"Share of the team's starts that reached a third time through the order (19 or more batters) {HOOK_WINDOW}.",
}
merge_tables(
    "gold.game_setting",
    extra={
        **GAME_CLOCK,
        "pace_min_r20": "Mean length (minutes) of the team's previous 20 games this season, before this game; empty under 5 games.",
        "home_attendance_pct_r20": "The home team's mean attendance as a share of capacity over its previous 20 home games this season; empty under 5 games.",
    },
)
merge_tables(
    "gold.strikeout_context_inputs",
    extra={
        **GAME_CLOCK,
        **HOOK,
        "park_time_zone": "Time zone used for the local start time (not a model input).",
        "retro_night": "Retrosheet's day/night flag, 1 for night; empty for a season Retrosheet has not published (not a model input).",
    },
)

# ---------------------------------------------------------------------------
# Datapoint families: team columns by their side-free name (home_, away_ and _diff compose)
# ---------------------------------------------------------------------------
merge_tables(
    "gold.lineup_context",
    extra={
        "lineup_sprint_speed": "Mean sprint speed (ft/s) of today's starting hitters on the previous completed season's Savant leaderboard; empty under 5 hitters.",
        "team_sb_attempts_r30": "The team's steal attempts (stolen bases plus caught stealing) per game over its previous 30 games this season, from Retrosheet (to 2025); empty under 10 games.",
        "catcher_pop_2b": "Today's starting catcher's pop time to second base (seconds) on the previous completed season's Savant leaderboard.",
        "bench_xwoba": "Mean pre-game expected wOBA of up to 5 players who started most in the team's previous 20 games and are not starting today; needs 10 earlier games.",
        "regulars_missing": "Regulars (12 or more starts in the team's previous 20 games) not starting today; empty under 10 games.",
        "lineup_regular_share": "Share of today's non-pitcher starters who are regulars (12 or more starts in the previous 20 games).",
        "lineup_rookie_share": "Share of today's starting hitters whose first MLB season is this one.",
        "lineup_hot_cold": "Mean over today's starting hitters of their last-15-game expected wOBA minus their empirical-Bayes expected wOBA.",
        "lineup_lhb_share": "Mean share of today's starting hitters' earlier plate appearances taken left-handed (hitters with at least 50).",
        "bullpen_lhp_share_r20": "Share of the team's relief batters faced that left-handers pitched to over its previous 20 games this season.",
        "leadoff_obp": "The leadoff hitter's season-to-date on-base percentage, before this game.",
        "lineup_age_mean": "Mean age on game day of today's starting hitters.",
        "catcher_start_share_r20": "Share of the team's previous 20 games this season in which today's catcher started at catcher; empty under 10 games.",
        "backup_catcher": "1 when today's catcher started under 40% of those games (catcher_start_share_r20), else 0.",
    },
)
RECORD = (
    "over the team's previous 81 games (across seasons), before this game; empty under 20 games"
)
STANDINGS = "in the standings at the end of the previous day"
PREVIOUS = "the team's previous game of this season"
merge_tables(
    "gold.schedule_travel",
    extra={
        "one_run_pct_r81": f"Win rate in one-run games, mixed with 10 games of .500, {RECORD}.",
        "pyth_resid_r81": f"Win rate minus the Pythagorean rate (exponent 1.83) of the same games' runs, {RECORD}.",
        "trip_game_number": "This game's place in the team's current run of home games, or of road games (1 for the first).",
        "win_pct_before": f"Winning percentage {STANDINGS}.",
        "games_back_division": f"Games behind the division leader {STANDINGS}.",
        "playoff_margin": f"Games ahead of the first team out of the playoff field if in it, or behind the last team in (negative) if out, {STANDINGS}.",
        "games_left": "Games left of 162, counting those played through the previous day.",
        "deadline_seller": "1 from 1 August on if the team stood more than 7 games out of the playoff field when August began, else 0.",
        "deadline_buyer": "1 from 1 August on if the team stood in the playoff field or within 3 games of it when August began, else 0.",
        "tz_shift_hours": f"This ballpark's UTC offset minus that of {PREVIOUS} (hours, eastward positive, wrapped to -12 to 12).",
        "tz_shift_abs": f"Size of the time-zone change (hours) from {PREVIOUS}.",
        "travel_km": f"Great-circle distance (km) from the ballpark of {PREVIOUS}; 0 when it is the same one.",
        "getaway_day": "1 when the team's next game of the season is at another ballpark.",
        "prev_win": "1 if the team won its previous decided game this season, else 0.",
        "prev_margin": "Runs scored minus runs allowed in the team's previous decided game this season.",
        "series_game_number": "This game's place in its series, 1 for the opener (MLB's field).",
        "games_in_series": "Games in the series (MLB's field).",
        "series_opener": "1 for the first game of a series.",
        "series_finale": "1 for the last game of a series.",
        "dh_game_number": "1 or 2 for the first or second game of a doubleheader, else 0.",
        "interleague": "1 when the teams play in different leagues.",
        "division_game": "1 when the teams are in the same division.",
    },
)
WALL = "Distance to the wall (feet)"
CARRY = "feet by which fly balls travelled beyond what balls of the same exit speed and launch angle averaged in 2016-2021"
PARK_HR = "The ballpark's home runs per plate appearance for {hand}-handed batters over its previous 243 games, shrunk toward the league rate by 1,500 plate appearances, divided by the league rate over the same span; empty under 30 games."
merge_tables(
    "gold.park_ball",
    extra={
        "lineup_pull_air_x_porch": "The lineup's mean pull-air rate times how many feet the park's shorter foul line falls short of 330; empty under 7 hitters.",
        "wall_left_line_ft": f"{WALL} down the left-field line.",
        "wall_left_center_ft": f"{WALL} in left-centre.",
        "wall_center_ft": f"{WALL} in centre field.",
        "wall_right_center_ft": f"{WALL} in right-centre.",
        "wall_right_line_ft": f"{WALL} down the right-field line.",
        "wall_mean_ft": f"{WALL}, averaged over the five points from line to line.",
        "elevation_ft": "Ballpark elevation (feet).",
        "field_azimuth_deg": "Compass bearing from home plate to centre field (degrees clockwise from north).",
        "sun_elevation_deg": "The sun's height above the horizon (degrees) at the scheduled start.",
        "sun_relative_azimuth_deg": "The sun's compass bearing minus the field's bearing (degrees, -180 to 180) at the scheduled start.",
        "sun_in_fielders_eyes": "1 when the sun is 0-25 degrees up and within 45 degrees of the line behind home plate at the scheduled start, else 0.",
        "league_carry_30d": f"Mean {CARRY}, all parks, over the previous 30 days of the season; empty under 500 balls.",
        "park_carry_r60": f"Mean {CARRY}, at this ballpark over its previous 60 games; empty under 300 balls.",
        "park_hr_factor_lhb": PARK_HR.format(hand="left"),
        "park_hr_factor_rhb": PARK_HR.format(hand="right"),
    },
)
merge_tables(
    "gold.starter_extras",
    extra={
        "hvp_k_edge": "The team's starter against the opposing hitters: each hitter's strikeout rate against him (shrunk toward the hitter's pre-game rate by 50 plate appearances) minus that pre-game rate, averaged over the lineup; empty under 6 hitters.",
        "hvp_pa_total": "Earlier plate appearances the opposing hitters have had against the team's starter, in all.",
        "battery_k_edge": "The starter's earlier strikeout rate with today's catcher (shrunk toward his rate with everyone by 100 plate appearances) minus his rate with everyone; empty until he has faced 100 batters.",
        "battery_pa": "Earlier plate appearances the starter has pitched to today's catcher.",
        "spring_velo_delta": "The starter's mean fastball speed (mph) in this spring training minus that of the previous completed regular season; first 45 days of the season only, with at least 30 spring fastballs.",
        "spring_k_pct": "The starter's strikeouts per plate appearance in this spring training; same limits as spring_velo_delta.",
        "spring_pitches": "Spring-training fastballs behind spring_velo_delta; same limits.",
    },
)
RELIEF = "over the team's previous 20 games this season, before this game"
merge_tables(
    "gold.team_roles",
    extra={
        **HOOK,
        "bp_k_pct_r20": f"Strikeouts per plate appearance of the team's relievers {RELIEF}; empty under 100 plate appearances.",
        "bp_whiff_pct_r20": f"Misses per swing against the team's relievers {RELIEF}; empty under 200 swings.",
        "der_r30": "Defensive efficiency: share of balls in play (not home runs) turned into outs over the team's previous 30 games this season; empty under 200 balls.",
        "pp_pitched_share_r30": "Share of the team's previous 30 games this season in which a position player pitched; empty under 10 games.",
        "closer_days_rest": "Days since the closer last pitched, capped at 10. The closer has the most 9th-inning-or-later entries with a 1-3 run lead over the previous 20 games (at least 2).",
        "closer_pitches_2d": "Pitches the closer (see closer_days_rest) threw in the two calendar days before the game.",
    },
)

# ---------------------------------------------------------------------------
# Strikeout model matchup and umpire inputs
# ---------------------------------------------------------------------------
HITTERS = (
    "today's opposing hitters, each over his previous 120 games, averaged by batting-slot weight"
)
merge_tables(
    "gold.strikeout_matchup_inputs",
    extra={
        "starter_fastball_speed": "The starter's mean four-seam and sinker speed (mph) over his previous 5 games, before this start (not a model input).",
        "starter_velo_band": "Band of that speed: 0 under 92 mph, 1 from 92, 2 from 94, 3 from 96 (not a model input).",
        "starter_group": "The starter's arsenal group from his pitch mix and fastball speed this season and last, before this start: 0-5 left-handers, 6-11 right-handers, groups fitted on seasons up to 2021 (not a model input).",
        "lineup_k_vs_velo_band": f"Strikeout rate against pitchers in the starter's speed band of {HITTERS}; shrunk toward each hitter's overall rate by 60 plate appearances.",
        "lineup_velo_band_k_gap": "lineup_k_vs_velo_band minus the same hitters' overall strikeout rate.",
        "lineup_k_vs_similar": f"Strikeout rate against pitchers in the starter's arsenal group of {HITTERS}; shrunk toward each hitter's overall rate by 60 plate appearances.",
        "lineup_similar_k_gap": "lineup_k_vs_similar minus the same hitters' overall strikeout rate.",
    },
)
UMPIRE_WINDOW = "over the plate umpire's previous 100 games behind the plate, per plate appearance and shrunk toward 0 with 2,000 plate appearances; before this game"
merge_tables(
    "gold.strikeout_umpire_inputs",
    extra={
        "umpire_id": "Retrosheet id of the home-plate umpire (empty where Retrosheet has none, such as a season it has not published).",
        "game_pa": "Plate appearances in this game with a wOBA denominator (shows the calculation; not a model input).",
        "game_k": "Strikeouts in this game (not a model input).",
        "game_bb": "Unintentional walks in this game (not a model input).",
        "game_expected_k": "Strikeouts expected from the batters' pre-game rates (the previous season's league rate where a batter has none; not a model input).",
        "game_expected_bb": "Unintentional walks expected from the batters' pre-game rates (not a model input).",
        "umpire_prior_games": "Counted games in the umpire's window before this game (not a model input).",
        "umpire_k_above_exp": f"Strikeouts above expected {UMPIRE_WINDOW}.",
        "umpire_bb_above_exp": f"Walks above expected {UMPIRE_WINDOW}.",
    },
)

# ---------------------------------------------------------------------------
# Pitch sequencing history (src.sequencing.pitcher_history): trailing counts by pitch class
# ---------------------------------------------------------------------------
PITCH_CLASS_NAMES: Final[dict[str, str]] = {
    "FF": "four-seam fastballs",
    "SI": "sinkers",
    "FC": "cutters",
    "SL": "sliders",
    "ST": "sweepers",
    "CU": "curveballs",
    "CH": "changeups",
    "FS": "splitters",
    "OTHER": "pitches of other types",
}
COUNT_GROUP_NAMES: Final[dict[str, str]] = {
    "first": "on 0-0",
    "ahead": "with more strikes than balls (fewer than two strikes)",
    "even": "in other even counts (1-1)",
    "behind": "with more balls than strikes (fewer than two strikes)",
    "two_strikes": "with two strikes",
}
HAND_NAMES: Final[dict[str, str]] = {"l": "left", "r": "right"}


def pitcher_mix_columns() -> dict[str, str]:
    """The columns of ``gold.pitcher_pitch_mix_prior``."""
    window = "in the pitcher's previous 40 games (across seasons), before this game"
    columns = {
        "pitcher": "MLB (MLBAM) id of the pitcher.",
        "prior_games": "Counted games in the window: up to the pitcher's previous 40.",
    }
    for code, name in PITCH_CLASS_NAMES.items():
        last = code.lower()
        columns[f"n_all_{last}"] = sentence(f"{name} thrown {window}")
        for hand, side in HAND_NAMES.items():
            columns[f"n_{hand}_{last}"] = sentence(
                f"{name} thrown to {side}-handed batters {window}"
            )
        for group, situation in COUNT_GROUP_NAMES.items():
            columns[f"n_{group}_{last}"] = sentence(f"{name} thrown {situation} {window}")
        for previous, before in PITCH_CLASS_NAMES.items():
            columns[f"n_from_{previous.lower()}_to_{last}"] = sentence(
                f"{name} thrown right after one of the {before} in the same plate appearance, {window}"
            )
    return columns


def batter_seen_columns() -> dict[str, str]:
    """The columns of ``gold.batter_pitch_seen_prior``."""
    window = "in the batter's previous 100 games (across seasons), before this game"
    columns = {
        "batter": "MLB (MLBAM) id of the batter.",
        "prior_games": "Counted games in the window: up to the batter's previous 100.",
    }
    for code, name in PITCH_CLASS_NAMES.items():
        last = code.lower()
        columns[f"n_seen_{last}"] = sentence(f"{name} the batter saw {window}")
        columns[f"n_swing_{last}"] = sentence(f"swings at {name} {window}")
        columns[f"n_whiff_{last}"] = sentence(
            f"swings that missed {name} (foul tips included) {window}"
        )
        for hand, side in HAND_NAMES.items():
            columns[f"n_vs_{hand}_{last}"] = sentence(
                f"{name} the batter saw from {side}-handed pitchers {window}"
            )
    return columns


merge_tables("gold.pitcher_pitch_mix_prior", extra=pitcher_mix_columns())
merge_tables("gold.batter_pitch_seen_prior", extra=batter_seen_columns())

# ---------------------------------------------------------------------------
# Pitch-level tables (range-read by the page: hundreds of MB each)
# ---------------------------------------------------------------------------
PLATE_2026 = (
    "From 2026 Statcast measures it at the middle of the plate, not the front (README §9 item 19)."
)
PER_PITCH_STATCAST: Final[dict[str, str]] = {
    name: STAT_DEFINITIONS[name]
    for name in (
        "release_speed", "effective_speed", "release_spin_rate", "release_extension",
        "release_pos_x", "release_pos_y", "release_pos_z", "arm_angle", "spin_axis", "pfx_x",
        "pfx_z", "api_break_z_with_gravity", "api_break_x_arm", "api_break_x_batter_in", "vx0",
        "vy0", "vz0", "ax", "ay", "az", "delta_run_exp", "delta_pitcher_run_exp", "sz_top",
        "sz_bot", "launch_speed", "launch_angle", "hit_distance_sc",
        "estimated_ba_using_speedangle", "estimated_slg_using_speedangle", "hc_x", "hc_y",
        "attack_angle", "attack_direction", "swing_path_tilt",
        "intercept_ball_minus_batter_pos_x_inches", "intercept_ball_minus_batter_pos_y_inches",
    )
}  # fmt: skip
"""The per-pitch physics definitions kept with the stat-stability registry."""

FIELDERS: Final[tuple[tuple[int, str], ...]] = (
    (2, "catcher"), (3, "first baseman"), (4, "second baseman"), (5, "third baseman"),
    (6, "shortstop"), (7, "left fielder"), (8, "center fielder"), (9, "right fielder"),
)  # fmt: skip
"""Statcast's ``fielder_<n>`` columns: the position number and who plays it."""

STATCAST_PITCH: Final[dict[str, str]] = {
    **PER_PITCH_STATCAST,
    "game_pk": "MLB's game id (gamePk).",
    "game_date": "Date of the game (Savant's game date).",
    "_game_date": "The game date as a DATE, added by the warehouse when it loads the file (orders and filters the table).",
    "_ingested_at": "When this row was loaded into the warehouse.",
    "game_year": "Season (year).",
    "game_type": "Game type: R regular season, S spring training, F wild card, D division series, L league championship, W World Series.",
    "home_team": "Home team's abbreviation as Savant writes it.",
    "away_team": "Away team's abbreviation as Savant writes it.",
    "pitcher": "MLB (MLBAM) id of the pitcher who threw the pitch.",
    "batter": "MLB (MLBAM) id of the batter.",
    "player_name": "The pitcher's name, 'Last, First', as Savant sends it.",
    "at_bat_number": "Plate appearance number within the game (1 for the game's first).",
    "pitch_number": "Pitch number within the plate appearance (1 for the first).",
    "pitch_type": "Statcast pitch type code (FF four-seam, SI sinker, FC cutter, SL slider, ST sweeper, CU curve, KC knuckle curve, CH changeup, FS splitter, ...); empty when untracked.",
    "pitch_name": "The pitch type's name as Savant writes it (4-Seam Fastball, Sweeper, ...).",
    "stand": "Side the batter hit from: L or R.",
    "p_throws": "Hand the pitcher threw with: L or R.",
    "balls": "Balls in the count before this pitch.",
    "strikes": "Strikes in the count before this pitch.",
    "outs_when_up": "Outs before this pitch (a runner put out during the plate appearance changes it).",
    "inning": "Inning.",
    "inning_topbot": "Half of the inning: Top (away team batting) or Bot (home team batting).",
    "on_1b": "MLB id of the runner on first base before this pitch; empty when the base is empty.",
    "on_2b": "MLB id of the runner on second base before this pitch; empty when the base is empty.",
    "on_3b": "MLB id of the runner on third base before this pitch; empty when the base is empty.",
    "type": "Pitch result in one letter: B ball, S strike (fouls included), X ball in play.",
    "description": "What happened on the pitch (ball, called_strike, swinging_strike, foul, hit_into_play, ...).",
    "events": "How the plate appearance ended, on its last pitch only (single, strikeout, walk, field_out, ...); empty on other pitches.",
    "des": "Savant's text description of the plate appearance's result, on its last pitch.",
    "zone": "Statcast zone of the pitch: 1-9 the strike zone in a 3x3 grid (seen from the catcher), 11-14 the four regions outside it.",
    "plate_x": f"{STAT_DEFINITIONS['plate_x']} Negative is the catcher's left. {PLATE_2026}",
    "plate_z": f"{STAT_DEFINITIONS['plate_z']} {PLATE_2026}",
    "hit_location": "Position number of the first fielder to touch a ball in play (1 pitcher ... 9 right field).",
    "bb_type": "Batted-ball type on a ball in play: ground_ball, line_drive, fly_ball or popup.",
    "launch_speed_angle": "Savant's contact class from exit velocity and launch angle: 1 weak, 2 topped, 3 under, 4 flare or burner, 5 solid contact, 6 barrel.",
    "hyper_speed": "Adjusted exit velocity on a batted ball: the exit velocity, with anything slower than 88 mph raised to 88 (Savant's adjusted EV).",
    "estimated_woba_using_speedangle": "Expected wOBA of the batted ball from its exit velocity and launch angle (empty on other pitches).",
    "woba_value": "wOBA value of the plate appearance's result, on its last pitch (0 for an out).",
    "woba_denom": "1 when the plate appearance counts in wOBA's denominator, on its last pitch.",
    "babip_value": "1 when the plate appearance ended in a hit on a ball in play other than a home run, on its last pitch.",
    "iso_value": "Extra bases of the plate appearance's hit (1 double, 2 triple, 3 home run), on its last pitch.",
    "bat_speed": "Speed of the sweet spot of the bat at contact (or at the closest point to the ball on a miss), in mph, on a tracked swing (2023 on).",
    "swing_length": "Total distance the head of the bat travelled on a tracked swing, in feet (2023 on).",
    "miss_distance": "On a tracked swing and miss, how far the bat missed the ball (bat tracking, 2023 on; Savant does not state the unit).",
    "home_score": "Home team's runs before this pitch.",
    "away_score": "Away team's runs before this pitch.",
    "bat_score": "Batting team's runs before this pitch.",
    "fld_score": "Fielding team's runs before this pitch.",
    "post_home_score": "Home team's runs after this pitch.",
    "post_away_score": "Away team's runs after this pitch.",
    "post_bat_score": "Batting team's runs after this pitch.",
    "post_fld_score": "Fielding team's runs after this pitch.",
    "home_score_diff": "Home team's runs minus the away team's, before this pitch.",
    "bat_score_diff": "Batting team's runs minus the fielding team's, before this pitch.",
    "home_win_exp": "The home team's win expectancy before this pitch (Savant).",
    "bat_win_exp": "The batting team's win expectancy before this pitch (Savant).",
    "delta_home_win_exp": "Change in the home team's win expectancy over this pitch.",
    "if_fielding_alignment": "Infield alignment for the pitch: Standard, Infield shade, Infield shift or Strategic.",
    "of_fielding_alignment": "Outfield alignment for the pitch: Standard, Strategic, 4th outfielder or Extreme outfield shift.",
    **{
        f"fielder_{position}": f"MLB id of the {name} on this pitch." for position, name in FIELDERS
    },
    "age_pit": "Pitcher's age for the season as Savant sends it (one value for the whole season).",
    "age_bat": "Batter's age for the season as Savant sends it (one value for the whole season).",
    "age_pit_legacy": "Savant's older age column for the pitcher (one value for the season; on average about half a year below age_pit).",
    "age_bat_legacy": "Savant's older age column for the batter (one value for the season).",
    "n_thruorder_pitcher": "Which time through the batting order the pitcher is facing (1 the first time).",
    "n_priorpa_thisgame_player_at_bat": "The batter's earlier plate appearances in this game.",
    "pitcher_days_since_prev_game": "Days since the pitcher's previous game (Savant; empty for his first).",
    "batter_days_since_prev_game": "Days since the batter's previous game (Savant; empty for his first).",
    "pitcher_days_until_next_game": "Days until the pitcher's next game (Savant; looks ahead, never a model input).",
    "batter_days_until_next_game": "Days until the batter's next game (Savant; looks ahead, never a model input).",
    "sv_id": "The old PITCHf/x pitch id (date and time); sent for early seasons only.",
    "spin_dir": "Deprecated by Savant; always empty.",
    "spin_rate_deprecated": "Deprecated by Savant; always empty.",
    "break_angle_deprecated": "Deprecated by Savant; always empty.",
    "break_length_deprecated": "Deprecated by Savant; always empty.",
    "tfs_deprecated": "Deprecated by Savant; always empty.",
    "tfs_zulu_deprecated": "Deprecated by Savant; always empty.",
    "umpire": "Deprecated by Savant; always empty (plate umpires come from Retrosheet).",
}
"""Baseball Savant's pitch-by-pitch columns, as received (bronze) and in regular-season games of the game spine (silver)."""
merge_tables("bronze.statcast_pitches", "silver.pitches", extra=STATCAST_PITCH)

SEQUENCE_CLASSES = "FF four-seam, SI sinker, FC cutter, SL slider, ST sweeper, CU curve, CH changeup, FS splitter, OTHER"
SEQUENCE_RESULTS = "ball, called_strike, whiff, foul or in_play"
SEQUENCE_PREVIOUS: Final[dict[str, str]] = {
    "speed": "release speed (mph)",
    "plate_x": "horizontal plate location (ft, at the front of the plate)",
    "plate_z": "plate height (ft, at the front of the plate)",
    "zone": "Statcast zone",
    "pfx_x": "horizontal movement (ft)",
    "pfx_z": "vertical movement (ft)",
    "spin": "spin rate (rpm)",
}
SEQUENCE_AGO = {
    1: "the previous pitch",
    2: "two pitches back",
    3: "three pitches back",
    4: "four pitches back",
}


def pitch_sequence_columns() -> dict[str, str]:
    """``gold.pitch_sequence``: the pitch's situation, the pitches before it and its own result."""
    columns = {
        "game_pk": "MLB's game id (gamePk).",
        "game_start": "Scheduled first-pitch time, used to order games.",
        "season": "Season (year).",
        "at_bat_number": "Plate appearance number within the game.",
        "pitch_number": "Pitch number within the plate appearance (the game's own, so it carries over a mid-at-bat pitching change).",
        "pitcher": "MLB (MLBAM) id of the pitcher who threw the pitch.",
        "batter": "MLB (MLBAM) id of the batter.",
        "stand": "Side the batter hit from: L or R.",
        "p_throws": "Hand the pitcher threw with: L or R.",
        "balls": "Balls in the count before this pitch.",
        "strikes": "Strikes in the count before this pitch.",
        "count_group": "The count from the pitcher's side: first (0-0), ahead, even, behind or two_strikes (any two-strike count).",
        "outs": "Outs before this pitch (Statcast's outs_when_up).",
        "inning": "Inning.",
        "top_half": "1 in the top of the inning (away team batting), 0 in the bottom.",
        "bases": "Runners on base as a number: 1 for first, 2 for second and 4 for third, added (0 bases empty, 7 loaded).",
        "score_diff": "Fielding team's runs minus the batting team's, before the pitch (positive when the pitcher's team leads).",
        "times_through": "Which time through the order the pitcher is facing.",
        "pitch_in_seq": "Pitch number within the sequence: one pitcher's pitches to one batter in one plate appearance.",
        "seq_pitches": "Pitches earlier in the sequence.",
        "seq_fastball": "Fastballs (four-seam, sinker, cutter) earlier in the sequence.",
        "seq_breaking": "Breaking balls (slider, sweeper, curve) earlier in the sequence.",
        "seq_offspeed": "Offspeed pitches (changeup, splitter) earlier in the sequence.",
        "seq_distinct": "Different pitch classes earlier in the sequence.",
        "seq_so_far": "The classes of the earlier pitches of the sequence in order, joined by '-' (empty for the first pitch).",
        "game_pitches": "The pitcher's earlier pitches in this game.",
        "cur_class": f"Class of this pitch ({SEQUENCE_CLASSES}).",
        "cur_family": "Family of this pitch: fastball, breaking, offspeed or other.",
        "cur_speed": "Release speed of this pitch (mph).",
        "cur_plate_x": "Horizontal plate location of this pitch (ft, at the front of the plate in every season).",
        "cur_plate_z": "Plate height of this pitch (ft, at the front of the plate in every season).",
        "cur_zone": "Statcast zone of this pitch (1-9 in the strike zone, 11-14 outside).",
        "cur_pfx_x": "Horizontal movement of this pitch (ft).",
        "cur_pfx_z": "Vertical movement of this pitch (ft).",
        "cur_spin": "Spin rate of this pitch (rpm).",
        "cur_release_x": "Horizontal release point of this pitch (ft).",
        "cur_release_z": "Release height of this pitch (ft).",
        "cur_result": f"Result of this pitch: {SEQUENCE_RESULTS} (a foul tip is a whiff, as on Savant).",
        "cur_swing": "1 when the batter swung at this pitch (Savant's swing set).",
        "cur_whiff": "1 when this pitch was a whiff.",
        "cur_called_strike": "1 when this pitch was a called strike.",
        "cur_contact": "1 when the batter swung and made contact (a swing that was not a whiff).",
        "cur_csw": "1 for a called strike or a whiff.",
        "cur_in_zone": "1 when this pitch was in the strike zone (zones 1-9).",
        "cur_chase": "1 when the batter swung at a pitch outside the zone (zones 11-14).",
        "cur_hard_hit": f"1 when this pitch was put in play at {HARD_HIT_MPH:g} mph or more.",
        "cur_barrel": "1 when this pitch was barrelled (Savant's contact class 6).",
        "cur_d_speed": "This pitch's speed minus the previous pitch's in the sequence (mph).",
        "cur_description": "Savant's description of this pitch.",
        "cur_events": "How the plate appearance ended, on its last pitch only.",
        "cur_launch_speed": "Exit velocity of this pitch's batted ball (mph).",
        "cur_launch_speed_angle": "Savant's contact class of this pitch's batted ball (1 weak ... 6 barrel).",
        "cur_bb_type": "Batted-ball type of this pitch.",
        "cur_xwoba": "Expected wOBA of this pitch's batted ball (Statcast).",
        "cur_woba_value": "wOBA value of the plate appearance's result, on its last pitch.",
        "cur_woba_denom": "1 when the plate appearance counts in wOBA's denominator, on its last pitch.",
        "cur_delta_run_exp": "Run value of this pitch for the batter (Statcast delta_run_exp).",
        "out_pa_pitches": "Pitches in the whole sequence once finished (an outcome: never a feature).",
    }
    for lag, ago in SEQUENCE_AGO.items():
        columns[f"prev{lag}_class"] = f"Class of {ago} in the sequence (empty when there is none)."
        columns[f"prev{lag}_result"] = f"Result of {ago} in the sequence ({SEQUENCE_RESULTS})."
    for lag in (1, 2):
        for name, what in SEQUENCE_PREVIOUS.items():
            columns[f"prev{lag}_{name}"] = sentence(
                f"{what} of {SEQUENCE_AGO[lag]} in the sequence"
            )
    for name in PITCH_CLASSES:
        columns[f"game_{name.lower()}"] = f"The pitcher's earlier {name} pitches in this game."
    return columns


merge_tables("gold.pitch_sequence", extra=pitch_sequence_columns())

merge_tables(
    "gold.platoon_game_splits",
    extra={
        "player_id": "MLB (MLBAM) id of the hitter or pitcher.",
        "role": "batter or pitcher.",
        "own_side": "Side the hitter batted from, or hand the pitcher threw with: L or R.",
        "opponent_hand": "The opposing pitcher's throwing hand (for a hitter) or the hitter's batting side (for a pitcher): L or R.",
        "pa": "Plate appearances in this game with this side and opponent's hand.",
        "xwoba_num": "Sum of those plate appearances' expected wOBA (the Statcast estimate on a ball in play that has one, otherwise the wOBA value); divide by pa for xwOBA.",
    },
)

ODDS_API_PRICES: Final[dict[str, str]] = {
    **ODDS_API_EVENTS,
    "requested_ts": "When the Odds API snapshot was requested.",
    "snapshot_ts": "Time of the snapshot the Odds API returned.",
    "commence_ts": "Start time the feed listed for the event (in-play snapshots after it are kept).",
    "bookmaker_key": "Sportsbook.",
    "bookmaker_last_update": "When the book last updated anything for the event.",
    "market_last_update": "When the book last updated this market.",
    "outcome_name": "Outcome as the feed names it (a team, or Over / Under).",
    "price": "American odds of the outcome (e.g. -150, +130).",
}
merge_tables(
    "silver.odds_api_h2h_prices",
    extra={
        **ODDS_API_PRICES,
        "outcome_side": "Which team the moneyline price is for: home or away.",
    },
)
merge_tables(
    "silver.odds_api_spread_total_prices",
    extra={
        **ODDS_API_PRICES,
        "market_key": "spreads (run line) or totals.",
        "outcome_side": "home or away for a run line, over or under for a total.",
        "point": "The run line for that team (e.g. -1.5), or the total.",
        "totals_line_disagrees": "True on both rows of a total whose Over and Under list different lines (kept as listed).",
    },
)
merge_tables(
    "silver.odds_api_pitcher_prop_prices",
    extra={
        **TABLE_COLUMNS["bronze.odds_api_pitcher_prop_snapshots"],
        "commence_ts": "Start time the feed listed for the event.",
        "bookmaker_key": "Sportsbook.",
        "bookmaker_last_update": "When the book last updated anything for the event.",
        "market_key": "The prop: pitcher_strikeouts, pitcher_outs, pitcher_hits_allowed, pitcher_walks, pitcher_earned_runs or pitcher_record_a_win.",
        "market_last_update": "When the book last updated this market.",
        "player_name": "The pitcher's name as the book spelled it.",
        "outcome_name": "Over or Under (Yes or No for pitcher_record_a_win).",
        "point": "The line (e.g. 5.5 strikeouts); empty for the Yes/No win market.",
        "price": "American odds of the outcome.",
        "outcome_index": "The outcome's position in the book's market list.",
        "line_copy": "Repeat number of the same pitcher, side and line in a book's market (0 first listed, 1 second).",
        "paired": "True when the opposite side of the same pitcher, line and copy is also listed (Over-only ladders are false).",
    },
)

merge_tables(
    "bronze.asos_observations",
    extra={
        "station": "Airport weather station (ASOS) code.",
        "valid_utc": "Time of the report, in UTC.",
        "tmpf": "Air temperature (F).",
        "dwpf": "Dew point (F).",
        "relh": "Relative humidity (percent).",
        "alti_inhg": "Altimeter setting (inches of mercury).",
        "mslp_hpa": "Sea-level pressure (hPa); not in every report.",
        "latitude": "The station's latitude.",
        "longitude": "The station's longitude.",
    },
)

merge_tables(
    "bronze.retro_events",
    extra={
        "event_number": "Play number within the game, in Retrosheet's order.",
        "inning": "Inning.",
        "batting_team": "0 when the visitors batted, 1 the home team.",
        "batter_id": "Retrosheet id of the batter.",
        "pitcher_id": "Retrosheet id of the pitcher.",
        "count": "Balls and strikes when the play happened, as two digits (32 is a full count).",
        "pitch_sequence": "Retrosheet's pitch codes for the plate appearance (B ball, C called strike, S swinging strike, F foul, X in play, ...).",
        "event_type": "The play's leading code, before any '/' or '.' (K strikeout, W walk, S8 single to center, 63 groundout, NP no play, ...).",
        "description": "The full Retrosheet event text, modifiers and runner advances included.",
    },
)


# ---------------------------------------------------------------------------
# Grammar rules
# ---------------------------------------------------------------------------
PITCHER_TABLES: Final[frozenset[str]] = frozenset(
    {"gold.pitcher_game_stats", "gold.pitch_tunnel_rolling", "gold.pitcher_rolling_plus_metrics"}
)
STATCAST_SUM: Final[dict[str, str]] = {
    "pitch_count": "Pitches the team's hitters saw",
    "swing_count": "Swings by the team's hitters",
    "whiff_count": "Swings and misses by the team's hitters",
    "csw_count": "Called strikes plus whiffs against the team's hitters",
    "sweet_spot_count": "Batted balls at 8-32 degrees of launch angle",
    "is_hard_hit_sum": "Batted balls hit 95 mph or harder",
    "is_barrel_sum": "Barrels",
    "is_hr_sum": "Home runs",
    "is_in_play_sum": "Balls in play",
    "is_ground_ball_sum": "Ground balls",
    "is_line_drive_sum": "Line drives",
    "is_fly_ball_sum": "Fly balls",
    "is_popup_sum": "Pop-ups",
    "batted_events_count": "Batted balls with an exit velocity (fouls excluded)",
    "exit_velocity": "exit velocity (mph)",
    "launch_angle": "launch angle (degrees)",
    "hit_distance_sc": "projected distance (ft)",
    "bat_speed": "bat speed (mph)",
    "swing_length": "swing length (ft)",
    "hc_x": "hit coordinate x",
    "hc_y": "hit coordinate y",
    "plate_x": "plate location x (ft)",
    "plate_z": "plate location z (ft)",
    "release_speed": "release speed (mph) of pitches seen",
    "bat_woba_num": "Summed wOBA value of the team's plate appearances",
    "bat_woba_den": "The team's plate appearances counted for wOBA",
    "bat_xwoba_num": "Summed expected wOBA of the team's plate appearances (actual value where there is no ball in play)",
    "bat_xwobacon_sum": "Summed expected wOBA on the team's balls in play",
    "bat_xslg_sum": "Summed expected slugging on the team's balls in play",
    "bat_xba_sum": "Summed expected batting average on the team's balls in play",
    "bat_bip": "The team's balls in play",
    "bat_lhb_pa": "Plate appearances by the team's left-handed hitters",
    "bat_rhb_pa": "Plate appearances by the team's right-handed hitters",
    "bat_bbe_n": "The team's tracked batted balls",
    "bat_pull_air_n": "The team's batted balls in the air (10+ degrees) to the pull side",
    "bat_pitches": "Pitches the team's hitters saw",
    "bat_pitches_in_zone": "Pitches the team's hitters saw in the zone (zones 1-9)",
    "bat_pitches_out_zone": "Pitches the team's hitters saw outside the zone (zones 11-14)",
    "bat_z_swings": "The team's swings at pitches in the zone",
    "bat_o_swings": "The team's swings at pitches outside the zone",
    "bat_swings": "The team's swings",
    "bat_whiffs": "The team's swings and misses",
    "pit_pitches": "Pitches the team's pitchers threw",
    "pit_pitches_in_zone": "Pitches the team's pitchers threw in the zone",
    "pit_pitches_out_zone": "Pitches the team's pitchers threw outside the zone",
    "pit_z_swings": "Opponents' swings at the team's pitches in the zone",
    "pit_o_swings": "Opponents' swings at the team's pitches outside the zone",
    "pit_swings": "Opponents' swings at the team's pitches",
    "pit_whiffs": "Opponents' swings and misses against the team's pitchers",
    "pit_ev_sum": "Summed exit velocity allowed by the team's pitchers",
    "pit_bip": "Balls in play allowed with an exit velocity",
    "pit_hard_sum": "Batted balls allowed at 95 mph or more",
    "pit_barrel_sum": "Barrels allowed",
}
TRACKED_STATCAST: Final[frozenset[str]] = frozenset(
    {"exit_velocity", "launch_angle", "hit_distance_sc", "bat_speed", "swing_length",
     "hc_x", "hc_y", "plate_x", "plate_z", "release_speed"}
)  # fmt: skip
"""Measurements ``gold.team_game_statcast`` keeps as a ``_sum`` and ``_nonnull_count`` pair."""
SP_STATCAST_SUM: Final[dict[str, str]] = {
    "sp_pitch_n": "Pitches the starter threw in this game",
    "sp_velo": "release speed (mph)",
    "sp_eff": "effective speed (mph)",
    "sp_eff_fb": "effective speed (mph) of fastballs",
    "sp_ivm_fb": "total movement (ft, horizontal and vertical) of fastballs",
    "sp_spin": "spin rate (rpm)",
    "sp_ext": "release extension (ft)",
    "sp_pfxz": "vertical movement pfx_z (ft)",
    "sp_pfxx": "horizontal movement pfx_x (ft)",
    "sp_breakz": "vertical break with gravity",
    "sp_breakx": "horizontal break toward his arm side",
    "sp_arm": "arm angle (degrees)",
    "sp_xwoba": "expected wOBA on contact",
    "sp_swing_n": "Swings against the starter",
    "sp_whiff_n": "Swings and misses against the starter",
    "sp_csw_n": "Called strikes plus whiffs for the starter",
    "sp_batted_n": "Balls in play off the starter",
    "sp_hard_hit_n": "Balls in play off the starter at 95 mph or more",
    "sp_barrel_n": "Barrels off the starter",
    "sp_xwobafull_num": "Summed expected wOBA of plate appearances against the starter (actual value where there is no ball in play)",
    "sp_wobadenom_sum": "Plate appearances against the starter counted for wOBA",
}

Rule = Callable[[re.Match[str], str], "str | None"]


def side_rule(match: re.Match[str], table: str) -> str | None:
    """``home_<x>`` / ``away_<x>``: the definition of ``x`` and the side."""
    side, rest = match.groups()
    base = column_definition(table, rest)
    return None if base is None else f"{base} {SIDE_NOTE[side]}"


def diff_rule(match: re.Match[str], table: str) -> str | None:
    """``<x>_diff``: the definition of ``x``, home minus away."""
    (rest,) = match.groups()
    base = column_definition(table, rest)
    return None if base is None else f"{base} {DIFF_NOTE}"


def slot_rule(match: re.Match[str], table: str) -> str | None:
    """``home_batter_3_<feature>``: one hitter's pre-game value."""
    side, slot, feature = match.groups()
    if feature in SLOT_DESCRIPTIONS:
        text = SLOT_DESCRIPTIONS[feature].removeprefix("the hitter's ")
    elif feature in BASE_FEATURES:
        text = BASE_FEATURES[feature].rstrip(".")
    else:
        described = batter_stat(feature)
        if described is None:
            return None
        text = described.rstrip(".")
    return sentence(
        f"{text}, of the {ORDINALS[slot]} hitter in the {side} team's starting lineup, before this game"
    )


def team_rolling_rule(match: re.Match[str], table: str) -> str | None:
    """``teamOBP_rolling_avg`` (and its vs-starter-hand difference)."""
    stem, hand = match.group(1), match.group(2)
    if stem not in TEAM_STEMS:
        return None
    if hand:
        return sentence(
            f"{TEAM_STEMS[stem]} against pitchers who throw with the opposing starter's hand, {TEAM}"
        )
    return sentence(f"{TEAM_STEMS[stem]}, {TEAM}")


def starter_statcast_rule(match: re.Match[str], table: str) -> str | None:
    """``teamSP_sc_<stem>``: today's starter's Statcast over his recent starts."""
    (stem,) = match.groups()
    return None if stem not in STARTER_STATCAST else sentence(f"{STARTER_STATCAST[stem]}, {START}")


def sp_rule(match: re.Match[str], table: str) -> str | None:
    """``SP_<x>``: today's starting pitcher's value of ``x``."""
    (rest,) = match.groups()
    rolled = re.fullmatch(r"(.+)_(\d+|season|career)", rest)
    if rolled and rolled.group(1) in GAME_METRICS:
        return rolled_metric(rolled.group(1), rolled.group(2), "starts")
    if rest in STARTER_DESCRIPTIONS:
        text = sentence(STARTER_DESCRIPTIONS[rest])
    elif rest == "days_rest":
        text = TABLE_COLUMNS["gold.pitcher_game_stats"]["days_rest"]
    elif rest == "barrel_pct_allowed":
        text = "Barrels per batted ball allowed this season, before this start."
    else:
        described = pitcher_stat(rest)
        if described is None:
            return None
        text = described
    return f"Today's starting pitcher. {text}"


def rolling_rule(match: re.Match[str], table: str) -> str | None:
    """``rolling_<metric>_<window>`` in the rolling tables."""
    metric, window = match.groups()
    unit = "starts" if table in PITCHER_TABLES else "games"
    return rolled_metric(metric, window, unit)


def lineup_decision_rule(match: re.Match[str], table: str) -> str | None:
    """``lineup_<decision metric>_<season|10|45>``: the starting lineup's Swing Decision+."""
    metric, window = match.groups()
    if metric not in GAME_METRICS:
        return None
    return sentence(
        f"{GAME_METRICS[metric].split('.')[0]}, for the starting lineup: {SWING_DECISION_LINEUP_WINDOWS[window]}, "
        "weighted by batting slot (needs 7 hitters)"
    )


def lineup_swing_rule(match: re.Match[str], table: str) -> str | None:
    """``lineup_<batter swing stat>``: the starting lineup's batting-slot-weighted average."""
    (metric,) = match.groups()
    described = batter_stat(metric)
    if described is None:
        return None
    return sentence(
        f"{described.rstrip('.')}; averaged over the starting lineup, weighted by batting slot (needs 7 hitters)"
    )


def lineup_timing_rule(match: re.Match[str], table: str) -> str | None:
    """``lineup_timing_<level>_pct``: share of the lineup at a timing level."""
    (level,) = match.groups()
    return f"Share of the starting lineup whose swing timing is {TIMING_LEVEL_NAMES[level]} by the previous season's percentiles (from 2023)."


def team_timing_flag_rule(match: re.Match[str], table: str) -> str | None:
    """``team_timing_<level>``: 0/1 flag."""
    (level,) = match.groups()
    return f"1 when the team's timing level is {TIMING_LEVEL_NAMES[level]}, otherwise 0."


def games_last_rule(match: re.Match[str], table: str) -> str | None:
    """``games_last_<N>d``: games in the N days before this game."""
    days = match.group(1)
    return f"Games the team played in the {days} day{'s' if days != '1' else ''} before this game."


def bullpen_ip_rule(match: re.Match[str], table: str) -> str | None:
    """``bullpen_ip_<N>g``: bullpen innings over the previous N games."""
    games = match.group(1)
    return f"Innings the team's bullpen threw over its previous {games} games this season (team innings minus starter innings)."


def weather_rule(match: re.Match[str], table: str) -> str | None:
    """``weather_temp_*`` / ``weather_wind_*`` indicators and their ``_x_power`` / ``_x_elo`` interactions."""
    kind, category, interaction = match.groups()
    names = WEATHER_TEMPERATURE if kind == "temp" else WEATHER_WIND
    if category not in names:
        return None
    text = f"1 when the game had {names[category]}, otherwise 0"
    if interaction == "power":
        return sentence(f"Weather indicator ({names[category]}) times {POWER_GAP}")
    if interaction == "elo":
        return sentence(f"Weather indicator ({names[category]}) times the Elo home-win log-odds")
    return sentence(text)


def umpire_category_rule(match: re.Match[str], table: str) -> str | None:
    """``umpire_<category>``: 0/1 indicator of the umpire score's category."""
    (category,) = match.groups()
    if category not in UMPIRE_CATEGORIES:
        return None
    return f"1 when the plate umpire's pre-game score is {UMPIRE_CATEGORIES[category]} ({category.replace('_', ' ')}), otherwise 0."


def box_rule(match: re.Match[str], table: str) -> str | None:
    """Box-score lines: ``homeSP_IP``, ``awayBattingHR``, ``homePitchingK``, ..."""
    side, group, stat = match.groups()
    if stat not in BOX_STATS:
        return None
    who = {"SP_": "starting pitcher's", "Batting": "hitters'", "Pitching": "pitchers'"}[group]
    label = BOX_STATS[stat]
    if group == "Pitching" and stat in ("H", "BB", "K", "HR"):
        label = f"{label} allowed" if stat != "K" else "strikeouts"
    return sentence(f"The {side} team's {who} {label} in this game (box score, post-game)")


def statcast_sum_rule(match: re.Match[str], table: str) -> str | None:
    """Per-game Statcast sums and counts (``exit_velocity_sum``, ``bat_whiffs_vsL``, ...)."""
    base, split = match.group(1), match.group(2)
    hand = {
        "vsL": " against left-handed pitchers",
        "vsR": " against right-handed pitchers",
        None: "",
    }[split]
    for suffix, kind in (("_sum", "Summed"), ("_nonnull_count", "Batted balls with a")):
        stem = base.removesuffix(suffix)
        if stem != base and stem in TRACKED_STATCAST:
            return sentence(
                f"{kind} {STATCAST_SUM[stem]} over the team's batted balls in this game{hand}"
            )
    if base in STATCAST_SUM:
        return sentence(f"{STATCAST_SUM[base]} in this game{hand}")
    return None


def sp_statcast_sum_rule(match: re.Match[str], table: str) -> str | None:
    """``sp_<metric>_sum`` / ``_n`` in ``gold.sp_game_statcast``."""
    name = match.group(0)
    if name in SP_STATCAST_SUM:
        return sentence(f"{SP_STATCAST_SUM[name]}")
    for suffix, kind in (("_sum", "Summed"), ("_n", "Pitches with a measured")):
        stem = name.removesuffix(suffix)
        if stem != name and stem in SP_STATCAST_SUM:
            return sentence(f"{kind} {SP_STATCAST_SUM[stem]} for the starter in this game")
    return None


BASE_FEATURES: Final[dict[str, str]] = {
    **LINEUP_BASE,
    **TEAM_STRENGTH,
    **SCHEDULE,
    **BULLPEN,
    "sp_edge_share": sentence(EDGE_SHARE) + " Known before the game.",
    "sp_xwoba_vsL": f"Today's starter's xwOBA allowed to left-handed hitters over his last {GAME_FEATURES_STARTER_WINDOW} starts (not reset by season).",
    "sp_xwoba_vsR": f"Today's starter's xwOBA allowed to right-handed hitters over his last {GAME_FEATURES_STARTER_WINDOW} starts (not reset by season).",
}
"""Side-free names whose home and away versions are built by :func:`side_rule`."""


RULES: Final[tuple[tuple[re.Pattern[str], Rule], ...]] = (
    (re.compile(r"pfix_(\w+?)__(\w+)"), platoon_fix_rule),
    (re.compile(r"(home|away)_batter_(\d)_(.+)"), slot_rule),
    (re.compile(r"(home|away)(SP_|Batting|Pitching)(\w+)"), box_rule),
    (re.compile(r"(home|away)_(.+)"), side_rule),
    (re.compile(r"(team\w+?)(_vsSPhand)?_rolling_avg"), team_rolling_rule),
    (re.compile(r"(.+)_diff"), diff_rule),
    (re.compile(r"teamSP_sc_(.+)"), starter_statcast_rule),
    (re.compile(r"SP_(.+)"), sp_rule),
    (re.compile(r"rolling_(.+)_(\d+|season|career)"), rolling_rule),
    (re.compile(r"lineup_(.+?)_(season|10|45)"), lineup_decision_rule),
    (re.compile(r"lineup_timing_(\w+?)_pct"), lineup_timing_rule),
    (re.compile(r"team_timing_(poor|below_average|average|good|great)"), team_timing_flag_rule),
    (re.compile(r"lineup_(.+)"), lineup_swing_rule),
    (re.compile(r"games_last_(\d+)d"), games_last_rule),
    (re.compile(r"bullpen_ip_(\d+)g"), bullpen_ip_rule),
    (re.compile(r"weather_(temp|wind)_(\w+?)(?:_x_(power|elo))?"), weather_rule),
    (re.compile(r"umpire_(\w+)"), umpire_category_rule),
    (re.compile(r"(sp_\w+)"), sp_statcast_sum_rule),
    (re.compile(r"(\w+?)(?:_(vsL|vsR))?"), statcast_sum_rule),
)
"""Tried in order after the dictionaries; the first rule that returns a definition wins."""


def _dictionaries(table: str, column: str) -> str | None:
    """A definition listed for this table, for every table, or as a base feature or metric."""
    for source in (TABLE_COLUMNS.get(table, {}), COMMON_COLUMNS, BASE_FEATURES, GAME_METRICS):
        if column in source:
            return source[column]
    return None


def _table_families(table: str, column: str) -> str | None:
    """Families particular to some tables: odds consensus and starters."""
    if table in ODDS_TABLES:
        return consensus(column)
    if table in PITCHER_TABLES:
        return pitcher_stat(column)
    return None


def _grammar(table: str, column: str) -> str | None:
    """The first grammar rule that describes ``column``."""
    for pattern, rule in RULES:
        match = pattern.fullmatch(column)
        if match is not None and (described := rule(match, table)) is not None:
            return described
    return None


LOOKUPS: Final[tuple[Callable[[str, str], str | None], ...]] = (
    _dictionaries,
    _table_families,
    lambda table, column: batter_stat(column),
    lambda table, column: pitcher_stat(column),
    _grammar,
)
"""Where a definition is looked for, in order."""


def column_definition(table: str, column: str) -> str | None:
    """The plain-English definition of ``column`` of ``table``, or ``None`` when nothing describes it."""
    for lookup in LOOKUPS:
        if (described := lookup(table, column)) is not None:
            return described
    return None


def table_definitions(table: str, columns: Sequence[str]) -> dict[str, str]:
    """Every column's definition; raises when any column has none."""
    if table == "platinum.game_features":
        check_game_feature_windows(columns)
    definitions = {column: column_definition(table, column) for column in columns}
    missing = [column for column, text in definitions.items() if text is None]
    if missing:
        raise RuntimeError(f"{table}: no definition for {missing}")
    return {column: text for column, text in definitions.items() if text is not None}
