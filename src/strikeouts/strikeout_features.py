"""Starting-pitcher strikeouts: the target, the pre-game inputs and the frame the notebook models.

In plain words: gathers what is known before a game that may affect the starting pitcher's
strikeouts.

One row per starting pitcher per game (two per game). The target is the starter's strikeouts in
that game (``silver.game_boxscore``; Statcast's count agrees on every start of 2016-2026). A
starter's strikeouts are, roughly, *how often he strikes batters out* times *how many batters he
faces*, against *this* lineup, in *this* park, with *this* plate umpire, so the inputs come in
five groups (:func:`build_strikeout_feature_set`):

``pitcher_skill``
    What is already in the warehouse about the starter, lag-1: his season and empirical-Bayes K%,
    BB%, CSW% and strike% (``gold.pitcher_game_stats``), Stuff+ and Location+
    (``gold.pitcher_rolling_plus_metrics``), his pitch mix and fastball velocity bands from earlier
    starts (``gold.starter_pitch_mix``), his experience and his throwing hand.
``pitcher_form``
    Built here from his earlier starts (:func:`pitcher_history_features`): strikeouts per batter
    over his last 3, 5 and 10 starts and this season (raw, and shrunk toward the league), strikeouts
    per start, whiff, swinging-strike, called-strike-plus-whiff (CSW), chase, zone, first-pitch
    strike and two-strike put-away rates, his walk rate, and his fastball speed lately and against
    his career.
``workload``
    How deep he is likely to go, which caps his strikeouts: pitches per start over his last 3, 5
    and 10 starts and this season, his last start's pitches and the most in his last five, batters
    faced and outs per start, pitches per batter, the share of short (opener) starts, starts so far
    this season and in his career, days of rest, his role (the share of his last ten appearances
    that came in relief, whether he pitched within the last four days, days since his last
    start: openers and bulk-day starters strike out about two batters, not five), his team's
    usual starter pitch count (the manager's hook), the bullpen's rest (a tired bullpen leaves
    the starter in) and his team's Elo win chance.
``opponent``
    The lineup he faces tonight (``silver.lineup_actual``), each hitter weighted by how often his
    slot faces a starter (:data:`SLOT_WEIGHTS`): their empirical-Bayes and 30-game K%, whiff,
    chase, swing and in-zone swing rates and walk rate (``gold.batter_game_stats``), the share of
    hitters with the platoon edge on him, a log5 matchup (each hitter's expected strikeout chance
    against him, from his K% against that hitter's side and the hitter's K%, built here), the
    opposing team's strikeout rate this season against pitchers of his hand (built here) and its
    rolling whiff, chase and CSW rates (``platinum.game_features``).
``arsenal`` and ``lineup_discipline``
    The starter's spin, movement, velocity gap, extension, CSW% and contact allowed, his whiff,
    strikeout and put-away rates by pitch family, and the hitters' zone share, contact rates and
    whiff rates by pitch family with the mix matchup (:mod:`src.strikeouts.strikeout_arsenal`).
``pitch_detail``
    The 20 pitch-level items of the research list, lag-1, from ``gold.strikeout_pitch_inputs``
    (:mod:`src.strikeouts.strikeout_pitch_inputs`): arm angle, spin-axis deviation, release
    spread, approach angle, mix entropy, velocity fade, the times-through-order penalty, edge
    called strikes, count leverage, two-strike selection, run value, contact quality allowed,
    the team's shift rate, and the lineup's two-strike, bat-tracking, location and arm-slot rates.
``usage``
    Starter usage (:mod:`src.strikeouts.strikeout_usage`): the pitches he threw in every
    appearance of the last 7 and 14 days. The module builds 13 more usage columns (season workload
    against his high, a layoff proxy, leash, rest against his usual, age, last season's jump,
    opener and bulk-relief shares) that are left out of the model.
``tunneling``
    His overall tunneling score over his last 10 starts and his career (``gold.pitch_tunnel_rolling``,
    lag-1): how alike his fastball and its paired pitches look out of the hand and up to the
    batter's commit point, against how far they separate after it.
``matchup``
    Tonight's hitters' strikeout rate against pitchers in the starter's fastball-speed band and
    against pitchers of his arsenal group, and each against their overall rate
    (``gold.strikeout_matchup_inputs``, :mod:`src.strikeouts.strikeout_matchup_inputs`).
``umpire``
    The plate umpire's strikeout and walk rates per plate appearance above what the batters he
    saw would give, over his previous 100 plate games (``gold.strikeout_umpire_inputs``,
    :mod:`src.strikeouts.strikeout_umpire_inputs`). A season has none until Retrosheet publishes it.
``environment``
    The ballpark's strikeout effect and the league's strikeouts per game on earlier dates (built
    the way the totals build the park's run effect and the league's run level), the plate umpire's
    strike-zone score, his catcher's framing and his fielders' expected framed strikes
    (``gold.defense_game``, pre-game), temperature, roof, month, and whether he pitches at home.

Rows are the starts of regulation games (:func:`src.totals.total_features.history_sql`): a game
called early cuts the starter's line short and sportsbooks void props on such games, so it is
dropped as a row (its start still counts in later histories). All months are kept: strikeout
props are offered from opening day, and every rolling input falls back on the pitcher's career
and the league.

Leakage (README §4). Every built value comes from starts that began before this one
(``game_start``, then ``game_pk``); a game finished on a later day (``silver.finished_later``)
keeps its slot in every window and adds nothing. The lag-1 warehouse tables are lag-1 by
construction. ``platinum.game_features`` columns must be on the pre-first-pitch allowlist
(:func:`require_pre_game_strikeout_features`); every other input must be named here as built or
lag-1, and the start's own counts and every market column are refused outright. Two facts are
known before first pitch without being lag-1: the starting lineup (posted before the game, as the
home-win models use it) and the pitcher's throwing hand (the hand he threw with most, a fixed
attribute). Temperature and roof are recorded at first pitch, as for the totals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal, NamedTuple, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import ALL_COUNTED, SqlText, table_exists
from src.features import feature_sets
from src.odds.odds_api.close import FIRST_PITCH_TABLE
from src.statcast.coverage import PITCHES_FIRST_SEASON
from src.statcast.statcast_sql import IN_ZONE, OUT_OF_ZONE, SWING, WHIFF
from src.strikeouts import strikeout_arsenal, strikeout_usage
from src.strikeouts.strikeout_arsenal import ARSENAL_COLUMNS, DISCIPLINE_COLUMNS
from src.strikeouts.strikeout_context_inputs import CONTEXT_COLUMNS as GAME_CONTEXT_COLUMNS
from src.strikeouts.strikeout_context_inputs import HOOK_COLUMNS
from src.strikeouts.strikeout_context_inputs import METRIC_COLUMNS as CONTEXT_INPUT_COLUMNS
from src.strikeouts.strikeout_context_inputs import TABLE as CONTEXT_TABLE
from src.strikeouts.strikeout_matchup_inputs import METRIC_COLUMNS as MATCHUP_COLUMNS
from src.strikeouts.strikeout_matchup_inputs import TABLE as MATCHUP_TABLE
from src.strikeouts.strikeout_pitch_inputs import METRIC_COLUMNS as PITCH_DETAIL_COLUMNS
from src.strikeouts.strikeout_pitch_inputs import TABLE as PITCH_INPUTS_TABLE
from src.strikeouts.strikeout_umpire_inputs import METRIC_COLUMNS as UMPIRE_RATE_COLUMNS
from src.strikeouts.strikeout_umpire_inputs import TABLE as UMPIRE_RATES_TABLE
from src.strikeouts.strikeout_usage import REGISTER_TABLE, USAGE_COLUMNS, USAGE_MODEL_COLUMNS
from src.strikeouts.strikeout_windows import SLOT_WEIGHTS as SLOT_WEIGHTS
from src.strikeouts.strikeout_windows import lagged_window_sums
from src.totals import total_features
from src.totals.total_features import EnvironmentSettings
from src.warehouse import finished_later

StrikeoutGroup: TypeAlias = Literal[
    "pitcher_skill",
    "pitcher_form",
    "workload",
    "opponent",
    "environment",
    "arsenal",
    "lineup_discipline",
    "pitch_detail",
    "usage",
    "tunneling",
    "matchup",
    "umpire",
]
STRIKEOUT_GROUPS: Final[tuple[StrikeoutGroup, ...]] = (
    "pitcher_skill",
    "pitcher_form",
    "workload",
    "opponent",
    "environment",
    "arsenal",
    "lineup_discipline",
    "pitch_detail",
    "usage",
    "tunneling",
    "matchup",
    "umpire",
)
"""Every group, with the date each was added (all at the user's request).

``game_context`` and ``hook`` (``gold.strikeout_context_inputs``, research items 45/93, 47, 57, 64
and 92, built 2026-10-30) are *not* here: they passed on 2017-2021 together (-0.0069, 4 of 4
seasons) but not on 2022-2026 (+0.0010, 1 of 5), so they stay built, in the frame, for
experiments (:data:`EXPERIMENT_GROUPS`).

* ``umpire`` (``gold.strikeout_umpire_inputs``, research item 89): 2026-10-26.
* ``matchup`` (``gold.strikeout_matchup_inputs``, research items 33-34): 2026-10-25.
* ``tunneling`` (the starter's tunnel score from ``gold.pitch_tunnel_rolling``): 2026-10-25.
* ``usage`` (:mod:`src.strikeouts.strikeout_usage`, the starter usage, workload and health items
  of the research list): 2026-10-25, trimmed the same day to item 21, the recent pitch counts
  (:data:`~src.strikeouts.strikeout_usage.USAGE_MODEL_COLUMNS`).
* ``pitch_detail`` (``gold.strikeout_pitch_inputs``, the 20 pitch-level items of the research
  list): 2026-10-25, whatever its walk-forward result.
* ``arsenal`` and ``lineup_discipline`` (:mod:`src.strikeouts.strikeout_arsenal`): 2026-10-24,
  together: on the walk-forward preset they lowered squared error by 0.0137 on the 2017-2021
  folds (95% interval -0.0255 to -0.0016, 4 of 4 seasons) and by 0.0217 on 2022-2026 (5 of 5);
  neither group passed alone, and the pair without the pitch-type rates lost most of the
  2017-2021 gain (-0.0053)."""
STRIKEOUT_COLUMN: Final[str] = "strikeouts"
"""The target: the starter's strikeouts in the game."""
GAME_ID_COLUMN: Final[str] = "game_pk"
PITCHER_COLUMN: Final[str] = "pitcher_id"
SEASON_COLUMN: Final[str] = "season"
REGULATION_COLUMN: Final[str] = total_features.REGULATION_COLUMN

PA_END: Final[SqlText] = "events IS NOT NULL AND events NOT IN ('truncated_pa', 'game_advisory')"
"""A pitch that ended a plate appearance (``truncated_pa``: the inning ended mid-appearance)."""
STRIKEOUT_EVENT: Final[SqlText] = "events IN ('strikeout', 'strikeout_double_play')"
WALK_EVENT: Final[SqlText] = "events = 'walk'"
THROWN: Final[SqlText] = "description NOT IN ('automatic_ball', 'automatic_strike')"
"""A real pitch, as Baseball Savant counts pitches: an automatic ball or strike (a no-pitch
intentional walk's balls, or a pitch-clock violation, 0.3-0.5% of rows) has no pitch type or zone
and is left out of the pitch counts behind CSW%, swinging-strike% and first-pitch strike%."""
"""An unintentional walk (an intentional walk says little about the pitcher's control)."""
FASTBALL: Final[SqlText] = "pitch_type IN ('FF', 'SI')"
"""A four-seam fastball or a sinker: the pitches whose speed tracks a pitcher's velocity."""


# The start's own counts. They describe the game being predicted, so they are only ever used
# lagged (in the built windows) and never as inputs.
START_COUNT_COLUMNS: Final[tuple[str, ...]] = (
    "pitches", "outs", "batters", "statcast_strikeouts", "walks", "statcast_pitches", "swings",
    "whiffs", "called_strikes", "zone_pitches", "outside_pitches", "chases", "first_pitches",
    "first_pitch_strikes", "two_strike_batters", "fastball_speed_sum", "fastballs",
)  # fmt: skip


class StrikeoutSettings(BaseModel):
    """Windows and shrinkage of the built strikeout inputs (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    start_windows: tuple[int, ...] = (3, 5, 10)
    """Earlier starts in each rolling window; windows run across seasons (career-continuing)."""
    rate_prior_batters: float = 70.0
    """Batters of league-rate strikeouts mixed into a shrunk K% (K% stabilises near 70 batters)."""
    team_hand_prior_batters: float = 300.0
    """Batters of league-rate strikeouts mixed into a team's K% against one hand this season."""
    first_season_k_rate: float = 0.21
    """League strikeouts per batter assumed before the first season in the data (2016)."""
    short_start_pitches: int = 50
    """A start of fewer pitches than this is an opener's or a bulk-day start."""
    side_prior_batters: float = 150.0
    """Batters at his overall empirical-Bayes K% mixed into a pitcher's K% against one side
    (platoon splits in strikeouts are small and slow to show)."""
    team_leash_starts: int = 20
    """Earlier starts by the team's starters in its usual-pitch-count window."""
    environment: EnvironmentSettings = EnvironmentSettings(
        park_prior_games=80.0, first_season_league_runs=16.0
    )
    """The totals' park and league machinery applied to strikeouts per game: a park's strikeout
    effect is shrunk by 80 games of league level, and 2016's opening level is 16 a game."""


STRIKEOUT_SETTINGS: Final[StrikeoutSettings] = StrikeoutSettings()

# ---------------------------------------------------------------------------
# Input groups
# ---------------------------------------------------------------------------
PITCHER_STAT_COLUMNS: Final[tuple[str, ...]] = (
    "k_pct_std", "k_pct_eb", "k_pct_eb_stuff", "bb_pct_eb", "csw_pct_std", "str_pct_std",
    "xwoba_allowed_eb", "ip_career", "days_rest",
)  # fmt: skip
"""Read from ``gold.pitcher_game_stats`` (lag-1)."""
PLUS_COLUMNS: Final[tuple[str, ...]] = (
    "rolling_stuff_plus_5", "rolling_stuff_plus_season", "rolling_stuff_plus_career",
    "rolling_location_plus_season",
)  # fmt: skip
"""Read from ``gold.pitcher_rolling_plus_metrics`` (lag-1)."""
TUNNEL_COLUMNS: Final[tuple[str, ...]] = (
    "rolling_overall_tunnel_score_10", "rolling_overall_tunnel_score_career",
)  # fmt: skip
"""Read from ``gold.pitch_tunnel_rolling`` (lag-1): the starter's overall tunneling score (0-100,
the scale frozen on seasons up to 2021) over his last 10 starts and his career."""
PITCH_MIX_COLUMNS: Final[tuple[str, ...]] = (
    "share_four_seam", "share_sinker", "share_cutter", "share_slider", "share_curveball",
    "share_offspeed", "fb_share_lt93", "fb_share_96p",
)  # fmt: skip
"""Read from ``gold.starter_pitch_mix`` (earlier starts only)."""
SKILL_COLUMNS: Final[tuple[str, ...]] = (
    *(column for column in PITCHER_STAT_COLUMNS if column != "days_rest"),
    *PLUS_COLUMNS, *PITCH_MIX_COLUMNS, "pitcher_is_left",
)  # fmt: skip

FORM_COLUMNS: Final[tuple[str, ...]] = (
    "k_rate_r3", "k_rate_r5", "k_rate_r10", "k_rate_season",
    "k_rate_shrunk_r5", "k_rate_shrunk_r10", "k_rate_shrunk_season",
    "strikeouts_mean_r5", "strikeouts_mean_season",
    "whiff_rate_r5", "swstr_rate_r5", "csw_rate_r5", "chase_rate_r5",
    "zone_rate_r5", "first_strike_rate_r5", "putaway_rate_r10", "walk_rate_r10",
    "fastball_speed_r3", "fastball_speed_change",
)  # fmt: skip
WORKLOAD_COLUMNS: Final[tuple[str, ...]] = (
    "pitches_mean_r3", "pitches_mean_r5", "pitches_mean_r10", "pitches_mean_season",
    "pitches_last", "pitches_max_r5", "batters_mean_r5", "batters_mean_season", "outs_mean_r5",
    "pitches_per_batter_r5", "short_start_share_r10", "starts_season", "career_starts_log",
    "days_rest", "short_rest", "relief_share_r10", "days_since_last_start",
    "team_starter_pitches", "bp_rested_share", "bp_pitches_3d", "team_win_prob",
)  # fmt: skip
SHORT_REST_DAYS: Final[int] = 4
"""A starter who pitched this many days ago or fewer is an opener or a bulk-day arm (on 2016-2026
starts he averages 2.1 strikeouts in 40 pitches), not a regular starter on four days of rest."""
LINEUP_STATS: Final[tuple[str, ...]] = (
    "k_pct_eb", "k_pct_r30", "whiff_pct_eb", "chase_pct_eb", "swing_pct_eb", "zswing_pct_eb",
    "bb_pct_eb",
)  # fmt: skip
"""``gold.batter_game_stats`` columns averaged over tonight's lineup (lag-1)."""
LINEUP_COLUMNS: Final[tuple[str, ...]] = (
    *(f"lineup_{stat}" for stat in LINEUP_STATS), "lineup_platoon_share", "lineup_known_batters",
)  # fmt: skip
TEAM_BATTING_SOURCES: Final[dict[str, str]] = {
    "opp_bat_whiff_rolling": "teamBatWhiffPct_rolling_avg",
    "opp_bat_chase_rolling": "teamBatChasePct_rolling_avg",
    "opp_bat_csw_rolling": "teamBattingCSWRate_rolling_avg",
}
"""Opponent rolling batting rates from ``platinum.game_features`` (``home_``/``away_`` + name)."""
OPPONENT_COLUMNS: Final[tuple[str, ...]] = (
    *LINEUP_COLUMNS, "lineup_log5_k", "opp_k_rate_vs_hand", *TEAM_BATTING_SOURCES,
)  # fmt: skip
FRAMING_COLUMNS: Final[tuple[str, ...]] = ("framing_score", "def_framing_strikes")
"""Read from ``gold.defense_game`` for the pitcher's own (fielding) side: his starting catcher's
pre-game framing score and the expected framed strikes of the team's defence."""
ENVIRONMENT_COLUMNS: Final[tuple[str, ...]] = (
    "park_k_effect", "league_k_pg", "umpire_score", *FRAMING_COLUMNS, "temperature_f",
    "is_dome", "game_month", "is_home_start",
)  # fmt: skip

GAME_FEATURE_SOURCES: Final[dict[str, tuple[str, ...]]] = {
    "umpire_score": ("umpire_score",),
    **{
        column: (f"home_{source}", f"away_{source}")
        for column, source in TEAM_BATTING_SOURCES.items()
    },
}
"""Inputs read from ``platinum.game_features``, with the columns each is taken from: those
must be on the warehouse's pre-first-pitch allowlist."""
LAG1_TABLE_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        *PITCHER_STAT_COLUMNS, *PLUS_COLUMNS, *PITCH_MIX_COLUMNS, *TUNNEL_COLUMNS, *LINEUP_COLUMNS,
        *FRAMING_COLUMNS, *PITCH_DETAIL_COLUMNS, *MATCHUP_COLUMNS, *UMPIRE_RATE_COLUMNS,
        *CONTEXT_INPUT_COLUMNS,
        "bp_rested_share", "bp_pitches_3d",
        "team_win_prob",
    }
)  # fmt: skip
"""Inputs read from lag-1 tables other than ``platinum.game_features`` (``gold.pitcher_game_stats``,
``gold.pitcher_rolling_plus_metrics``, ``gold.starter_pitch_mix``, ``gold.batter_game_stats`` over
the posted lineup, ``gold.defense_game``, ``gold.bullpen_availability``, ``gold.team_strength``,
``gold.strikeout_pitch_inputs``, ``gold.strikeout_matchup_inputs``, ``gold.strikeout_umpire_inputs``,
``gold.strikeout_context_inputs``,
``gold.pitch_tunnel_rolling``)."""
BUILT_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        *FORM_COLUMNS, *(c for c in WORKLOAD_COLUMNS if c not in LAG1_TABLE_COLUMNS),
        *ARSENAL_COLUMNS, *DISCIPLINE_COLUMNS, *USAGE_COLUMNS,
        "lineup_log5_k", "opp_k_rate_vs_hand", "park_k_effect", "league_k_pg", "temperature_f",
        "is_dome",
        "game_month", "is_home_start", "pitcher_is_left",
    }
)  # fmt: skip
"""Inputs built here from earlier starts and games (or fixed facts: home, hand, month, weather)."""
FORBIDDEN_COLUMNS: Final[frozenset[str]] = frozenset(
    {STRIKEOUT_COLUMN, *START_COUNT_COLUMNS, "home_score", "away_score", "home_margin",
     "total_runs", "game_strikeouts"}
)  # fmt: skip
"""Columns that describe the game being predicted: never an input, whatever any list says."""
FORBIDDEN_PREFIXES: Final[tuple[str, ...]] = (
    *total_features.FORBIDDEN_PREFIXES, "k_close", "k_open", "prop_", "spread_close",
)  # fmt: skip
"""Market columns: benchmarks and backtest prices, never inputs (README §4)."""

COMPACT_STRIKEOUT_COLUMNS: Final[tuple[str, ...]] = (
    "k_pct_eb", "k_rate_shrunk_r10", "csw_rate_r5", "rolling_stuff_plus_season",
    "pitches_mean_r5", "batters_mean_r5", "team_starter_pitches", "lineup_k_pct_eb",
    "opp_k_rate_vs_hand", "park_k_effect", "league_k_pg", "umpire_score",
)  # fmt: skip
"""The compact model's twelve inputs: the pitcher's strikeout skill, form and stuff, how deep he
goes, the lineup and team he faces, and the park, league and umpire."""


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def start_lines_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per starting pitcher per game: his line in it and whether it counts in histories.

    The starter, his strikeouts, pitches and innings come from the box score (the authority on
    who started); the batters faced and the pitch-level counts from Statcast. ``counted`` (a
    condition on ``s.game_pk``) is False for a game finished on a later day.
    """
    statcast_counts = ", ".join(
        f"coalesce(p.{column}, 0) AS {column}"
        for column in START_COUNT_COLUMNS
        if column not in ("pitches", "outs")  # from the box score
    )
    return f"""
        WITH starters AS (
            SELECT game_pk, TRUE AS is_home, "homeSP_ID" AS pitcher_id,
                   "homeSP_K" AS strikeouts, "homeSP_PC" AS pitches, "homeSP_IP" AS innings
            FROM silver.game_boxscore WHERE "homeSP_ID" IS NOT NULL
            UNION ALL
            SELECT game_pk, FALSE, "awaySP_ID", "awaySP_K", "awaySP_PC", "awaySP_IP"
            FROM silver.game_boxscore WHERE "awaySP_ID" IS NOT NULL
        ),
        pitched AS (
            SELECT game_pk, pitcher AS pitcher_id, (inning_topbot = 'Top') AS is_home,
                   count(*) FILTER (WHERE {PA_END}) AS batters,
                   count(*) FILTER (WHERE {STRIKEOUT_EVENT}) AS statcast_strikeouts,
                   count(*) FILTER (WHERE {WALK_EVENT}) AS walks,
                   count(*) FILTER (WHERE {THROWN}) AS statcast_pitches,
                   count(*) FILTER (WHERE {SWING}) AS swings,
                   count(*) FILTER (WHERE {WHIFF}) AS whiffs,
                   count(*) FILTER (WHERE description = 'called_strike') AS called_strikes,
                   count(*) FILTER (WHERE {IN_ZONE}) AS zone_pitches,
                   count(*) FILTER (WHERE {OUT_OF_ZONE}) AS outside_pitches,
                   count(*) FILTER (WHERE {OUT_OF_ZONE} AND {SWING}) AS chases,
                   count(*) FILTER (WHERE pitch_number = 1 AND {THROWN}) AS first_pitches,
                   count(*) FILTER (WHERE pitch_number = 1 AND {THROWN} AND type IN ('S', 'X'))
                       AS first_pitch_strikes,
                   count(DISTINCT at_bat_number) FILTER (WHERE strikes = 2) AS two_strike_batters,
                   coalesce(sum(release_speed) FILTER (WHERE {FASTBALL}), 0) AS fastball_speed_sum,
                   count(release_speed) FILTER (WHERE {FASTBALL}) AS fastballs
            FROM silver.pitches
            GROUP BY game_pk, pitcher, (inning_topbot = 'Top')
        )
        SELECT s.game_pk, s.pitcher_id, s.is_home, CAST(g.season AS INTEGER) AS season,
               g.local_date, g.game_date AS game_start,
               CASE WHEN s.is_home THEN g.home_team_id ELSE g.away_team_id END AS team_id,
               CASE WHEN s.is_home THEN g.away_team_id ELSE g.home_team_id END
                   AS opponent_team_id,
               s.strikeouts, s.pitches,
               -- silver.game_boxscore stores true decimal innings (5.6667 for 5 2/3), not
               -- baseball notation (5.2)
               CAST(round(s.innings * 3) AS INTEGER) AS outs,
               {statcast_counts},
               {counted} AS counted
        FROM starters s
        JOIN silver.games g USING (game_pk)
        LEFT JOIN pitched p USING (game_pk, pitcher_id, is_home)
        ORDER BY g.game_date, s.game_pk, s.is_home
    """


def pitcher_hands_sql() -> SqlText:
    """Each pitcher's throwing hand: the one he threw with most (a tie goes to ``L``)."""
    return """
        SELECT pitcher AS pitcher_id, first(p_throws ORDER BY pitches DESC, p_throws)
                   AS pitcher_hand
        FROM (SELECT pitcher, p_throws, count(*) AS pitches FROM silver.pitches
              WHERE p_throws IS NOT NULL GROUP BY pitcher, p_throws)
        GROUP BY pitcher
    """


def team_hand_lines_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """Each team's batters and strikeouts per game against left- and right-handed pitchers.

    One row per (game, batting team, pitcher hand); ``counted`` is a condition on ``g.game_pk``.
    """
    return f"""
        SELECT p.game_pk, (p.inning_topbot = 'Bot') AS batting_is_home,
               CASE WHEN p.inning_topbot = 'Bot' THEN g.home_team_id ELSE g.away_team_id END
                   AS team_id,
               CAST(g.season AS INTEGER) AS season, g.game_date AS game_start,
               p.p_throws AS pitcher_hand,
               count(*) FILTER (WHERE {PA_END}) AS batters,
               count(*) FILTER (WHERE {STRIKEOUT_EVENT}) AS strikeouts,
               {counted} AS counted
        FROM silver.pitches p JOIN silver.games g ON g.game_pk = p.game_pk
        WHERE p.p_throws IS NOT NULL
        GROUP BY ALL
        ORDER BY g.game_date, p.game_pk, batting_is_home, pitcher_hand
    """


def appearances_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """Every pitcher's appearances (``gold.pitcher_appearance``), starts and relief alike.

    ``counted`` is a condition on ``a.game_pk``: False for a game finished on a later day.
    """
    return f"""
        SELECT a.game_pk, a.pitcher_id, a.game_start, a.is_starter, {counted} AS counted
        FROM gold.pitcher_appearance a
        ORDER BY a.game_start, a.game_pk, a.pitcher_id
    """


def pitcher_side_lines_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """Each pitcher's batters faced and strikeouts per game against left- and right-handed hitters.

    Every appearance counts (starts and relief). ``counted`` is a condition on ``g.game_pk``.
    """
    return f"""
        SELECT p.game_pk, p.pitcher AS pitcher_id, p.stand AS batter_side,
               g.game_date AS game_start,
               count(*) FILTER (WHERE {PA_END}) AS batters,
               count(*) FILTER (WHERE {STRIKEOUT_EVENT}) AS strikeouts,
               {counted} AS counted
        FROM silver.pitches p JOIN silver.games g ON g.game_pk = p.game_pk
        WHERE p.stand IN ('L', 'R')
        GROUP BY ALL
        ORDER BY g.game_date, p.game_pk, p.pitcher, batter_side
    """


def lineup_batters_sql() -> SqlText:
    """The nine hitters each starter faces: slot, pre-game K% and batting side (from earlier games)."""
    return """
        WITH starters AS (
            SELECT game_pk, TRUE AS is_home, "homeSP_ID" AS pitcher_id
            FROM silver.game_boxscore WHERE "homeSP_ID" IS NOT NULL
            UNION ALL
            SELECT game_pk, FALSE, "awaySP_ID" FROM silver.game_boxscore
            WHERE "awaySP_ID" IS NOT NULL
        )
        SELECT s.game_pk, s.pitcher_id, l.batting_order, l.mlbam_id AS batter_id,
               b.k_pct_eb AS batter_k_rate, h.hand AS batter_hand
        FROM starters s
        JOIN silver.lineup_actual l ON l.game_pk = s.game_pk AND l.is_home = NOT s.is_home
        LEFT JOIN gold.batter_game_stats b ON b.mlbam_id = l.mlbam_id AND b.game_pk = l.game_pk
        LEFT JOIN gold.platoon_player_game h
          ON h.game_pk = l.game_pk AND h.player_id = l.mlbam_id AND h.role = 'batter'
        ORDER BY s.game_pk, s.pitcher_id, l.batting_order
    """


def _slot_weight_sql(column: str) -> SqlText:
    branches = " ".join(
        f"WHEN {slot} THEN {weight}" for slot, weight in enumerate(SLOT_WEIGHTS, start=1)
    )
    return f"CASE {column} {branches} ELSE 0 END"


def lineup_sql() -> SqlText:
    """The lineup each starter faces: slot-weighted batter rates and the platoon share.

    One row per (game, starter). A hitter without a row in ``gold.batter_game_stats`` is left out
    of each average; ``lineup_known_batters`` counts the hitters with a K% estimate. A hitter has
    the platoon edge when he bats from the other side (a switch hitter always does); hitters
    without a known side are left out of that share. Hands are from earlier games only
    (``gold.platoon_player_game``), the pitcher's from :func:`pitcher_hands_sql`.
    """
    weight = _slot_weight_sql("l.batting_order")
    averages = ",\n               ".join(
        f"sum({weight} * b.{stat}) FILTER (WHERE b.{stat} IS NOT NULL) / "
        f"nullif(sum({weight}) FILTER (WHERE b.{stat} IS NOT NULL), 0) AS lineup_{stat}"
        for stat in LINEUP_STATS
    )
    platoon = "(h.hand = 'S' OR h.hand <> ph.pitcher_hand)"  # the hitter bats from the other side
    return f"""
        WITH starters AS (
            SELECT game_pk, TRUE AS is_home, "homeSP_ID" AS pitcher_id
            FROM silver.game_boxscore WHERE "homeSP_ID" IS NOT NULL
            UNION ALL
            SELECT game_pk, FALSE, "awaySP_ID" FROM silver.game_boxscore
            WHERE "awaySP_ID" IS NOT NULL
        ),
        hands AS ({pitcher_hands_sql()})
        SELECT s.game_pk, s.pitcher_id, s.is_home,
               {averages},
               sum({weight} * CAST({platoon} AS DOUBLE))
                   FILTER (WHERE h.hand IS NOT NULL AND ph.pitcher_hand IS NOT NULL)
                   / nullif(sum({weight}) FILTER (WHERE h.hand IS NOT NULL
                                                  AND ph.pitcher_hand IS NOT NULL), 0)
                   AS lineup_platoon_share,
               CAST(count(b.k_pct_eb) AS DOUBLE) AS lineup_known_batters
        FROM starters s
        JOIN silver.lineup_actual l ON l.game_pk = s.game_pk AND l.is_home = NOT s.is_home
        LEFT JOIN gold.batter_game_stats b ON b.mlbam_id = l.mlbam_id AND b.game_pk = l.game_pk
        LEFT JOIN gold.platoon_player_game h
          ON h.game_pk = l.game_pk AND h.player_id = l.mlbam_id AND h.role = 'batter'
        LEFT JOIN hands ph ON ph.pitcher_id = s.pitcher_id
        GROUP BY s.game_pk, s.pitcher_id, s.is_home
    """


def pitcher_tables_sql() -> SqlText:
    """The lag-1 pitcher tables joined per start: stats, Stuff+/Location+, pitch mix and tunneling."""
    stats = ", ".join(f"ps.{column}" for column in PITCHER_STAT_COLUMNS)
    plus = ", ".join(f"pr.{column}" for column in PLUS_COLUMNS)
    mix = ", ".join(f"mx.{column}" for column in PITCH_MIX_COLUMNS)
    tunnel = ", ".join(f"tu.{column}" for column in TUNNEL_COLUMNS)
    return f"""
        SELECT ps.game_pk, ps.mlbam_id AS pitcher_id, ps.is_home, {stats}, {plus}, {mix}, {tunnel}
        FROM gold.pitcher_game_stats ps
        LEFT JOIN gold.pitcher_rolling_plus_metrics pr
          ON pr.game_pk = ps.game_pk AND pr.pitcher_id = ps.mlbam_id AND pr.is_home = ps.is_home
        LEFT JOIN gold.starter_pitch_mix mx
          ON mx.game_pk = ps.game_pk AND mx.pitcher_id = ps.mlbam_id AND mx.is_home = ps.is_home
        LEFT JOIN gold.pitch_tunnel_rolling tu
          ON tu.game_pk = ps.game_pk AND tu.pitcher_id = ps.mlbam_id AND tu.is_home = ps.is_home
    """


def game_context_sql() -> SqlText:
    """Per game: Elo, each side's bullpen rest and framing, the umpire and team batting rates."""
    batting = ", ".join(
        f'gf."{side}_{source}" AS {side}_{column}'
        for column, source in TEAM_BATTING_SOURCES.items()
        for side in ("home", "away")
    )
    return f"""
        SELECT g.game_pk, ts.elo_prob_home, gf.umpire_score, {batting},
               bh.bp_rested_share AS home_bp_rested_share, bh.bp_pitches_3d AS home_bp_pitches_3d,
               ba.bp_rested_share AS away_bp_rested_share, ba.bp_pitches_3d AS away_bp_pitches_3d,
               dh.framing_score AS home_framing_score,
               dh.def_framing_strikes AS home_def_framing_strikes,
               da.framing_score AS away_framing_score,
               da.def_framing_strikes AS away_def_framing_strikes,
               b."homePitchingK" + b."awayPitchingK" AS game_strikeouts
        FROM silver.games g
        LEFT JOIN gold.team_strength ts USING (game_pk)
        LEFT JOIN platinum.game_features gf USING (game_pk)
        LEFT JOIN silver.game_boxscore b USING (game_pk)
        LEFT JOIN gold.bullpen_availability bh ON bh.game_pk = g.game_pk AND bh.is_home
        LEFT JOIN gold.bullpen_availability ba ON ba.game_pk = g.game_pk AND NOT ba.is_home
        LEFT JOIN gold.defense_game dh ON dh.game_pk = g.game_pk AND dh.is_home
        LEFT JOIN gold.defense_game da ON da.game_pk = g.game_pk AND NOT da.is_home
    """


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
class StrikeoutInputs(NamedTuple):
    """Everything the strikeout frame is built from, read once from the warehouse."""

    start_lines: pd.DataFrame
    """:func:`start_lines_sql`: every start's line (used lagged only) and the target."""
    pitcher_hands: pd.DataFrame
    team_hand_lines: pd.DataFrame
    lineups: pd.DataFrame
    pitcher_tables: pd.DataFrame
    appearances: pd.DataFrame
    """:func:`appearances_sql`: every appearance, for the relief share."""
    pitcher_side_lines: pd.DataFrame
    """:func:`pitcher_side_lines_sql`: per game, batters and strikeouts against each side."""
    lineup_batters: pd.DataFrame
    """:func:`lineup_batters_sql`: the hitters each starter faces, for the log5 matchup."""
    arsenal_lines: pd.DataFrame
    """:func:`~src.strikeouts.strikeout_arsenal.pitcher_arsenal_lines_sql` rows."""
    batter_lines: pd.DataFrame
    """:func:`~src.strikeouts.strikeout_arsenal.batter_discipline_lines_sql` rows."""
    pitch_inputs: pd.DataFrame
    """``gold.strikeout_pitch_inputs``: ``game_pk``, ``pitcher_id`` and the pitch-detail inputs."""
    game_context: pd.DataFrame
    history: pd.DataFrame
    """:func:`src.totals.total_features.history_sql`: result, regulation flag and park per game."""
    weather: pd.DataFrame
    usage_appearances: pd.DataFrame
    """:func:`~src.strikeouts.strikeout_usage.usage_appearances_sql`: every appearance's pitches."""
    births: pd.DataFrame
    """:func:`~src.strikeouts.strikeout_usage.birth_dates_sql`: each pitcher's birth date."""
    matchup_inputs: pd.DataFrame
    """``gold.strikeout_matchup_inputs``: ``game_pk``, ``pitcher_id`` and the matchup inputs."""
    umpire_rates: pd.DataFrame
    """``gold.strikeout_umpire_inputs``: ``game_pk`` and the plate umpire's rates above expected."""
    context_inputs: pd.DataFrame
    """``gold.strikeout_context_inputs``: ``game_pk``, ``pitcher_id``, the game's setting and the hook."""


REQUIRED_TABLES: Final[tuple[str, ...]] = (
    "silver.games", "silver.game_boxscore", "silver.pitches", "silver.lineup_actual",
    "gold.pitcher_game_stats", "gold.pitcher_rolling_plus_metrics", "gold.starter_pitch_mix",
    "gold.batter_game_stats", "gold.platoon_player_game", "gold.bullpen_availability",
    "gold.team_strength", "gold.game_weather", "gold.pitcher_appearance", "gold.defense_game",
    PITCH_INPUTS_TABLE, MATCHUP_TABLE, UMPIRE_RATES_TABLE, CONTEXT_TABLE, REGISTER_TABLE, "gold.pitch_tunnel_rolling",
    "platinum.game_features", FIRST_PITCH_TABLE,
)  # fmt: skip


def load_strikeout_inputs(connection: duckdb.DuckDBPyConnection) -> StrikeoutInputs:
    """Read the published tables the strikeout frame needs (a read-only connection is enough).

    The queries run on one DuckDB thread (the connection's setting is restored afterwards): a
    parallel float sum adds in a varying order, so the fastball-speed sums and the lineup
    averages moved by up to 4e-14 between builds, which changed the frame's input hash and kept a
    saved search from ever being reused. One thread makes every build bit-identical.

    Raises:
        ValueError: If a table the frame needs is not built.
    """
    missing = [
        table for table in REQUIRED_TABLES if not table_exists(connection, *table.split("."))
    ]
    if missing:
        raise ValueError(f"tables not built: {missing} (see README §1, the runbook)")
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        return _restrict_to_pitch_era(_read_inputs(connection), connection)
    finally:
        connection.execute(f"SET threads = {threads}")


def _restrict_to_pitch_era(
    inputs: StrikeoutInputs, connection: duckdb.DuckDBPyConnection
) -> StrikeoutInputs:
    """Drop every game before the pitch era from every input, so no history is built from it.

    The 2000-2015 starts have a box-score line but no pitches, and the start lines fill missing
    pitch counts with 0: a 2016 starter's rolling rates would then divide by zero batters faced.
    """
    pitch_era_games = connection.execute(
        f"SELECT game_pk FROM silver.games WHERE season >= {PITCHES_FIRST_SEASON}"
    ).df()["game_pk"]
    restricted = {
        name: frame[frame["game_pk"].isin(pitch_era_games)].reset_index(drop=True)
        if "game_pk" in frame.columns
        else frame
        for name, frame in inputs._asdict().items()
    }
    return StrikeoutInputs(**restricted)


def _read_inputs(connection: duckdb.DuckDBPyConnection) -> StrikeoutInputs:
    """Every query of :func:`load_strikeout_inputs`, on the connection as it is set."""
    start_counted = finished_later.counted_condition(connection, "s.game_pk")
    game_counted = finished_later.counted_condition(connection, "g.game_pk")
    appearance_counted = finished_later.counted_condition(connection, "a.game_pk")
    return StrikeoutInputs(
        start_lines=connection.execute(start_lines_sql(start_counted)).df(),
        pitcher_hands=connection.execute(pitcher_hands_sql()).df(),
        team_hand_lines=connection.execute(team_hand_lines_sql(game_counted)).df(),
        lineups=connection.execute(lineup_sql()).df(),
        pitcher_tables=connection.execute(pitcher_tables_sql()).df(),
        appearances=connection.execute(appearances_sql(appearance_counted)).df(),
        pitcher_side_lines=connection.execute(pitcher_side_lines_sql(game_counted)).df(),
        lineup_batters=connection.execute(lineup_batters_sql()).df(),
        arsenal_lines=connection.execute(
            strikeout_arsenal.pitcher_arsenal_lines_sql(game_counted)
        ).df(),
        batter_lines=connection.execute(
            strikeout_arsenal.batter_discipline_lines_sql(game_counted)
        ).df(),
        pitch_inputs=connection.execute(
            f"SELECT game_pk, pitcher_id, {', '.join(PITCH_DETAIL_COLUMNS)} FROM {PITCH_INPUTS_TABLE}"
        ).df(),
        game_context=connection.execute(game_context_sql()).df(),
        history=connection.execute(total_features.history_sql()).df(),
        weather=connection.execute(
            "SELECT game_pk, temperature_f, CAST(is_dome AS DOUBLE) AS is_dome FROM gold.game_weather"
        ).df(),
        usage_appearances=connection.execute(
            strikeout_usage.usage_appearances_sql(appearance_counted)
        ).df(),
        births=connection.execute(strikeout_usage.birth_dates_sql()).df(),
        matchup_inputs=connection.execute(
            f"SELECT game_pk, pitcher_id, {', '.join(MATCHUP_COLUMNS)} FROM {MATCHUP_TABLE}"
        ).df(),
        umpire_rates=connection.execute(
            f"SELECT game_pk, {', '.join(UMPIRE_RATE_COLUMNS)} FROM {UMPIRE_RATES_TABLE}"
        ).df(),
        context_inputs=connection.execute(
            f"SELECT game_pk, pitcher_id, {', '.join(CONTEXT_INPUT_COLUMNS)} FROM {CONTEXT_TABLE}"
        ).df(),
    )


# ---------------------------------------------------------------------------
# Built inputs: the pitcher's earlier starts
# ---------------------------------------------------------------------------
def order_starts(start_lines: pd.DataFrame) -> pd.DataFrame:
    """Starts in first-pitch order (``game_start``, then ``game_pk``, away starter first)."""
    lines = start_lines.copy()
    lines["game_start"] = pd.to_datetime(lines["game_start"], utc=True)
    lines["counted"] = lines["counted"].fillna(True).astype(bool)
    return lines.sort_values(["game_start", GAME_ID_COLUMN, "is_home"]).reset_index(drop=True)


def _counted_values(lines: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """The columns as floats, 0 for a start that does not count (it keeps its slot, adds nothing)."""
    values = lines[list(columns)].astype(float)
    values.loc[~lines["counted"].to_numpy()] = 0.0
    values["starts"] = lines["counted"].astype(float).to_numpy()
    return values


def _ratio(numerator: pd.Series[float], denominator: pd.Series[float]) -> pd.Series[float]:
    """``numerator / denominator``, NaN where the denominator is 0 or missing."""
    result: pd.Series[float] = numerator / denominator.where(denominator > 0)
    return result


def league_k_rates(
    lines: pd.DataFrame, settings: StrikeoutSettings = STRIKEOUT_SETTINGS
) -> pd.Series[float]:
    """The previous season's league strikeouts per batter faced by starters, per row.

    The previous season present in the data (2019 for 2021: 2020 is not here); the first season
    takes :attr:`StrikeoutSettings.first_season_k_rate`. Only completed seasons are used.
    """
    counted = lines[lines["counted"]]
    by_season = counted.groupby(SEASON_COLUMN)[["statcast_strikeouts", "batters"]].sum()
    rates = by_season["statcast_strikeouts"] / by_season["batters"]
    seasons = sorted(lines[SEASON_COLUMN].unique())
    prior = {
        season: (float(rates[seasons[index - 1]]) if index else settings.first_season_k_rate)
        for index, season in enumerate(seasons)
    }
    return lines[SEASON_COLUMN].map(prior).astype(float)


def _window_name(window: int | None) -> str:
    return "season" if window is None else f"r{window}"


def _rate_features(
    sums: Mapping[str, pd.DataFrame], prior_rate: pd.Series[float], settings: StrikeoutSettings
) -> pd.DataFrame:
    """Strikeout and plate-discipline rates over each window's summed counts."""
    built: dict[str, pd.Series[float]] = {}
    for name, window_sums in sums.items():
        built[f"k_rate_{name}"] = _ratio(window_sums["statcast_strikeouts"], window_sums["batters"])
        prior = settings.rate_prior_batters
        built[f"k_rate_shrunk_{name}"] = (
            window_sums["statcast_strikeouts"].fillna(0) + prior * prior_rate
        ) / (window_sums["batters"].fillna(0) + prior)
        built[f"strikeouts_mean_{name}"] = _ratio(window_sums["strikeouts"], window_sums["starts"])
        built[f"whiff_rate_{name}"] = _ratio(window_sums["whiffs"], window_sums["swings"])
        built[f"swstr_rate_{name}"] = _ratio(window_sums["whiffs"], window_sums["statcast_pitches"])
        built[f"csw_rate_{name}"] = _ratio(
            window_sums["whiffs"] + window_sums["called_strikes"], window_sums["statcast_pitches"]
        )
        built[f"chase_rate_{name}"] = _ratio(window_sums["chases"], window_sums["outside_pitches"])
        built[f"zone_rate_{name}"] = _ratio(
            window_sums["zone_pitches"],
            window_sums["zone_pitches"] + window_sums["outside_pitches"],
        )
        built[f"first_strike_rate_{name}"] = _ratio(
            window_sums["first_pitch_strikes"], window_sums["first_pitches"]
        )
        built[f"putaway_rate_{name}"] = _ratio(
            window_sums["statcast_strikeouts"], window_sums["two_strike_batters"]
        )
        built[f"walk_rate_{name}"] = _ratio(window_sums["walks"], window_sums["batters"])
        built[f"fastball_speed_{name}"] = _ratio(
            window_sums["fastball_speed_sum"], window_sums["fastballs"]
        )
    return pd.DataFrame(built)


def _workload_features(sums: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Pitches, batters and outs per start, and pitches per batter, over each window."""
    built: dict[str, pd.Series[float]] = {}
    for name, window_sums in sums.items():
        built[f"pitches_mean_{name}"] = _ratio(window_sums["pitches"], window_sums["starts"])
        built[f"batters_mean_{name}"] = _ratio(window_sums["batters"], window_sums["starts"])
        built[f"outs_mean_{name}"] = _ratio(window_sums["outs"], window_sums["starts"])
        built[f"pitches_per_batter_{name}"] = _ratio(window_sums["pitches"], window_sums["batters"])
        built[f"short_start_share_{name}"] = _ratio(window_sums["short"], window_sums["starts"])
    return pd.DataFrame(built)


def pitcher_history_features(
    start_lines: pd.DataFrame, settings: StrikeoutSettings = STRIKEOUT_SETTINGS
) -> pd.DataFrame:
    """The ``pitcher_form`` inputs and the built ``workload`` inputs of every start.

    Windows of the last N starts run across seasons (a starter's last starts of September still
    say how deep he goes in April); the season windows reset each season. A start that does not
    count (finished on a later day) keeps its slot and adds nothing.

    Args:
        start_lines: :func:`start_lines_sql` rows.
        settings: Windows and shrinkage.

    Returns:
        ``game_pk``, ``pitcher_id`` and the built columns, one row per start, in
        :func:`order_starts` order.
    """
    lines = order_starts(start_lines)
    counts = [column for column in START_COUNT_COLUMNS if column in lines.columns]
    lines["short"] = (lines["pitches"] < settings.short_start_pitches).astype(float)
    values = _counted_values(lines, [*counts, STRIKEOUT_COLUMN, "short"])
    pitcher = lines[PITCHER_COLUMN]
    sums: dict[str, pd.DataFrame] = {
        _window_name(window): lagged_window_sums(values, pitcher, window)
        for window in settings.start_windows
    }
    sums["season"] = lagged_window_sums(values, [pitcher, lines[SEASON_COLUMN]], None)
    career = lagged_window_sums(values, pitcher, None)
    prior_rate = league_k_rates(lines, settings)
    rates = _rate_features(sums, prior_rate, settings)
    workload = _workload_features(sums)
    pitches = lines["pitches"].astype(float).where(lines["counted"])
    shifted_pitches = pitches.groupby(pitcher, sort=False).shift(1)
    built = pd.concat([rates, workload], axis=1)
    built["fastball_speed_change"] = built["fastball_speed_r3"] - _ratio(
        career["fastball_speed_sum"], career["fastballs"]
    )
    built["pitches_last"] = shifted_pitches
    built["pitches_max_r5"] = (
        shifted_pitches.groupby(pitcher, sort=False)
        .rolling(5, min_periods=1)
        .max()
        .reset_index(level=0, drop=True)
        .reindex(lines.index)
    )
    built["days_since_last_start"] = days_since_last_start(lines)
    built["starts_season"] = sums["season"]["starts"]
    built["career_starts_log"] = np.log1p(career["starts"])
    built["team_starter_pitches"] = team_starter_pitches(lines, values, settings)
    columns = [
        column
        for column in (*FORM_COLUMNS, *WORKLOAD_COLUMNS)
        if column in built.columns and column not in ("starts",)
    ]
    return pd.concat(
        [lines[[GAME_ID_COLUMN, PITCHER_COLUMN]], built[list(dict.fromkeys(columns))]], axis=1
    )


def days_since_last_start(lines: pd.DataFrame) -> pd.Series[float]:
    """Days from the pitcher's previous counted start to this one (Eastern dates; NaN at debut)."""
    dates = pd.to_datetime(lines["local_date"])
    counted_dates = dates.where(lines["counted"])
    previous = counted_dates.groupby(lines[PITCHER_COLUMN], sort=False).transform(
        lambda values: values.shift(1).ffill()
    )
    days: pd.Series[float] = (dates - previous).dt.days.astype(float)
    return days


def relief_shares(appearances: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """The share of each pitcher's previous ``window`` appearances that came in relief.

    Every appearance counts (starts and relief), in first-pitch order; one in a game finished on
    a later day keeps its slot and adds nothing.

    Returns:
        ``game_pk``, ``pitcher_id`` and ``relief_share_r10``, one row per appearance.
    """
    rows = appearances.copy()
    rows["game_start"] = pd.to_datetime(rows["game_start"], utc=True)
    rows["counted"] = rows["counted"].fillna(True).astype(bool)
    rows = rows.sort_values(["game_start", GAME_ID_COLUMN, PITCHER_COLUMN]).reset_index(drop=True)
    values = pd.DataFrame(
        {
            "relief": (~rows["is_starter"].astype(bool)).astype(float),
            "appearances": 1.0,
        }
    )
    values.loc[~rows["counted"].to_numpy()] = 0.0
    sums = lagged_window_sums(values, rows[PITCHER_COLUMN], window)
    return rows[[GAME_ID_COLUMN, PITCHER_COLUMN]].assign(
        relief_share_r10=_ratio(sums["relief"], sums["appearances"])
    )


def team_starter_pitches(
    lines: pd.DataFrame, values: pd.DataFrame, settings: StrikeoutSettings = STRIKEOUT_SETTINGS
) -> pd.Series[float]:
    """Mean pitches of the team's starters in its previous starts: the manager's usual hook."""
    window = lagged_window_sums(
        values[["pitches", "starts"]], lines["team_id"], settings.team_leash_starts
    )
    return _ratio(window["pitches"], window["starts"])


# ---------------------------------------------------------------------------
# Built inputs: the opponent and the environment
# ---------------------------------------------------------------------------
def team_k_rates_by_hand(
    team_hand_lines: pd.DataFrame, settings: StrikeoutSettings = STRIKEOUT_SETTINGS
) -> pd.DataFrame:
    """Each team's strikeouts per batter this season against each hand, before each game.

    Only the team's earlier games of the season count, shrunk toward the previous season's league
    rate against that hand by :attr:`StrikeoutSettings.team_hand_prior_batters`.

    Returns:
        ``game_pk``, ``team_id``, ``pitcher_hand`` and ``opp_k_rate_vs_hand``: one row per game,
        team and hand (a hand the team did not face in the game has no row).
    """
    lines = team_hand_lines.copy()
    lines["game_start"] = pd.to_datetime(lines["game_start"], utc=True)
    lines["counted"] = lines["counted"].fillna(True).astype(bool)
    lines = lines.sort_values(["game_start", GAME_ID_COLUMN, "batting_is_home"]).reset_index(
        drop=True
    )
    counted = lines[lines["counted"]]
    league = counted.groupby([SEASON_COLUMN, "pitcher_hand"])[["strikeouts", "batters"]].sum()
    league_rate: dict[tuple[int, str], float] = {
        (int(season), str(hand)): float(strikeouts / batters)
        for (season, hand), strikeouts, batters in zip(
            league.index, league["strikeouts"], league["batters"], strict=True
        )
    }
    seasons = sorted(int(season) for season in lines[SEASON_COLUMN].unique())
    previous = dict(zip(seasons[1:], seasons[:-1], strict=True))  # 2019 precedes 2021
    # a season with no earlier one (or no game against that hand in it) takes the first-season rate
    prior = np.array(
        [
            league_rate.get(
                (previous.get(int(season), -1), str(hand)), settings.first_season_k_rate
            )
            for season, hand in zip(lines[SEASON_COLUMN], lines["pitcher_hand"], strict=True)
        ]
    )
    values = lines[["strikeouts", "batters"]].astype(float)
    values.loc[~lines["counted"].to_numpy()] = 0.0
    before = lagged_window_sums(
        values, [lines["team_id"], lines[SEASON_COLUMN], lines["pitcher_hand"]], None
    )
    weight = settings.team_hand_prior_batters
    rate = (before["strikeouts"] + weight * prior) / (before["batters"] + weight)
    return lines[[GAME_ID_COLUMN, "team_id", "pitcher_hand"]].assign(opp_k_rate_vs_hand=rate)


def opponent_k_rate_for_starts(
    starts: pd.DataFrame,
    team_hand_lines: pd.DataFrame,
    settings: StrikeoutSettings = STRIKEOUT_SETTINGS,
) -> pd.Series[float]:
    """The opposing team's K% against the starter's hand before this game, per start.

    ``starts`` needs ``pitcher_hand``. The opposing team faced the starter in this game, so its
    row for his hand exists whenever he threw a tracked pitch; the rate on it counts only the
    team's earlier games (:func:`team_k_rates_by_hand`).
    """
    rates = team_k_rates_by_hand(team_hand_lines, settings)
    keyed = starts[[GAME_ID_COLUMN, "opponent_team_id", "pitcher_hand"]].rename(
        columns={"opponent_team_id": "team_id"}
    )
    merged = keyed.merge(rates, on=[GAME_ID_COLUMN, "team_id", "pitcher_hand"], how="left")
    return pd.Series(merged["opp_k_rate_vs_hand"].to_numpy(), index=starts.index)


def pitcher_side_rates(
    side_lines: pd.DataFrame,
    starts: pd.DataFrame,
    settings: StrikeoutSettings = STRIKEOUT_SETTINGS,
) -> pd.DataFrame:
    """Each starter's K% against left- and right-handed hitters before each start.

    His career strikeouts and batters faced against each side in appearances that began before
    this start (every earlier appearance, starts and relief; one finished on a later day adds
    nothing), shrunk toward his overall empirical-Bayes K% (``k_pct_eb``) by
    :attr:`StrikeoutSettings.side_prior_batters`.

    Args:
        side_lines: :func:`pitcher_side_lines_sql` rows.
        starts: ``game_pk``, ``pitcher_id``, ``game_start`` and ``k_pct_eb`` of every start.
        settings: The shrinkage.

    Returns:
        ``k_rate_vs_L`` and ``k_rate_vs_R``, indexed like ``starts``.
    """
    lines = side_lines.copy()
    lines["game_start"] = pd.to_datetime(lines["game_start"], utc=True)
    lines["counted"] = lines["counted"].fillna(True).astype(bool)
    targets = starts[[GAME_ID_COLUMN, PITCHER_COLUMN, "game_start"]].copy()
    targets["game_start"] = pd.to_datetime(targets["game_start"], utc=True)
    targets["row"] = np.arange(len(targets))
    overall = starts["k_pct_eb"].astype(float).to_numpy()
    rates = pd.DataFrame(index=starts.index)
    for side in ("L", "R"):
        rows = lines[lines["batter_side"] == side].sort_values(["game_start", GAME_ID_COLUMN])
        values = rows[["strikeouts", "batters"]].astype(float).where(rows["counted"], 0.0)
        through = values.groupby(rows[PITCHER_COLUMN].to_numpy()).cumsum()  # including the row
        history = rows[[PITCHER_COLUMN, "game_start"]].assign(
            k_through=through["strikeouts"].to_numpy(), bf_through=through["batters"].to_numpy()
        )
        # the latest appearance strictly before this start, so the start itself never counts
        before = pd.merge_asof(
            targets.sort_values("game_start"),
            history.sort_values("game_start"),
            on="game_start",
            by=PITCHER_COLUMN,
            allow_exact_matches=False,
        ).sort_values("row")
        strikeouts = before["k_through"].fillna(0.0).to_numpy()
        batters = before["bf_through"].fillna(0.0).to_numpy()
        prior = settings.side_prior_batters
        rates[f"k_rate_vs_{side}"] = (strikeouts + prior * overall) / (batters + prior)
    return rates


def log5_strikeout_chance(
    pitcher_rate: NDArray[np.float64],
    batter_rate: NDArray[np.float64],
    league_rate: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Bill James' log5: the strikeout chance of this pitcher against this hitter.

    The odds ratio form: the pitcher's odds of a strikeout times the hitter's, over the league's.
    """
    odds = (pitcher_rate / (1 - pitcher_rate)) * (batter_rate / (1 - batter_rate))
    odds /= league_rate / (1 - league_rate)
    chance: NDArray[np.float64] = odds / (1 + odds)
    return chance


def lineup_log5(
    lineup_batters: pd.DataFrame, starts: pd.DataFrame, side_rates: pd.DataFrame
) -> pd.Series[float]:
    """The slot-weighted log5 strikeout chance of tonight's hitters against the starter.

    Each hitter uses the starter's K% against his side (a switch hitter bats from the side
    opposite the pitcher's hand; a hitter of unknown side takes the pitcher's overall
    ``k_pct_eb``) and his own ``k_pct_eb``; the league rate is the previous season's
    (:func:`league_k_rates`). Hitters without a K% are left out.

    Args:
        lineup_batters: :func:`lineup_batters_sql` rows.
        starts: ``game_pk``, ``pitcher_id``, ``pitcher_hand``, ``k_pct_eb`` and ``league_k_rate``.
        side_rates: :func:`pitcher_side_rates`, indexed like ``starts``.

    Returns:
        ``lineup_log5_k``, indexed like ``starts`` (NaN without a known hitter).
    """
    pitchers = pd.concat(
        [starts[[GAME_ID_COLUMN, PITCHER_COLUMN, "pitcher_hand", "k_pct_eb", "league_k_rate"]],
         side_rates], axis=1,
    ).assign(start_row=np.arange(len(starts)))  # fmt: skip
    hitters = lineup_batters.merge(
        pitchers, on=[GAME_ID_COLUMN, PITCHER_COLUMN], how="inner", validate="many_to_one"
    )
    hitters = hitters[hitters["batter_k_rate"].notna()]
    switch_side = np.where(hitters["pitcher_hand"] == "L", "R", "L")
    side = np.where(hitters["batter_hand"] == "S", switch_side, hitters["batter_hand"])
    pitcher_rate = np.select(
        [side == "L", side == "R"],
        [hitters["k_rate_vs_L"], hitters["k_rate_vs_R"]],
        default=hitters["k_pct_eb"],
    ).astype(np.float64)
    chance = log5_strikeout_chance(
        pitcher_rate,
        hitters["batter_k_rate"].to_numpy(dtype=np.float64),
        hitters["league_k_rate"].to_numpy(dtype=np.float64),
    )
    weight = hitters["batting_order"].map(dict(enumerate(SLOT_WEIGHTS, start=1))).fillna(0.0)
    summed = (
        pd.DataFrame({"row": hitters["start_row"], "weighted": chance * weight, "weight": weight})
        .groupby("row")[["weighted", "weight"]]
        .sum()
    )
    by_row = _ratio(summed["weighted"], summed["weight"]).reindex(range(len(starts)))
    return pd.Series(by_row.to_numpy(), index=starts.index)


def strikeout_environment(
    history: pd.DataFrame,
    game_strikeouts: pd.DataFrame,
    weather: pd.DataFrame,
    settings: StrikeoutSettings = STRIKEOUT_SETTINGS,
) -> pd.DataFrame:
    """Per game: the park's strikeout effect, the league's strikeouts per game, weather and month.

    The totals' run machinery (:func:`src.totals.total_features.league_runs_per_game` and
    :func:`~src.totals.total_features.park_run_effects`) applied to both teams' strikeouts per
    regulation game instead of runs: the league level from earlier dates only, the park effect
    from earlier games at the park only (three earlier seasons and this season so far).

    Returns:
        ``game_pk``, ``park_k_effect``, ``league_k_pg``, ``temperature_f``, ``is_dome`` and
        ``game_month``.
    """
    games = history.merge(game_strikeouts, on=GAME_ID_COLUMN, how="left", validate="one_to_one")
    games["game_start"] = pd.to_datetime(games["game_start"], utc=True)
    games["local_date"] = pd.to_datetime(games["local_date"])
    games["is_regulation"] = (
        games["is_regulation"].fillna(False).astype(bool) & games["game_strikeouts"].notna()
    )
    games["total"] = games["game_strikeouts"].astype(float).fillna(0.0)
    games = games.sort_values(["game_start", GAME_ID_COLUMN]).reset_index(drop=True)
    level = total_features.league_runs_per_game(games, settings.environment)
    effect = total_features.park_run_effects(games, level, settings.environment)
    runs = total_features.environment_features(history, weather, settings.environment)
    built = pd.DataFrame(
        {GAME_ID_COLUMN: games[GAME_ID_COLUMN].to_numpy(), "park_k_effect": effect.to_numpy(),
         "league_k_pg": level.to_numpy()}
    )  # fmt: skip
    return built.merge(
        runs[[GAME_ID_COLUMN, "temperature_f", "is_dome", "game_month"]],
        on=GAME_ID_COLUMN,
        how="left",
        validate="one_to_one",
    )


def _own_side(context: pd.DataFrame, is_home: pd.Series[bool], name: str) -> NDArray[np.float64]:
    """The ``home_`` value of ``name`` where ``is_home`` is True, else the ``away_`` value."""
    chosen: NDArray[np.float64] = np.where(
        is_home, context[f"home_{name}"], context[f"away_{name}"]
    ).astype(np.float64)
    return chosen


def side_context(starts: pd.DataFrame, game_context: pd.DataFrame) -> pd.DataFrame:
    """Per start, the game-level inputs taken from the right side (own team or opponent)."""
    context = starts[[GAME_ID_COLUMN, "is_home"]].merge(
        game_context, on=GAME_ID_COLUMN, how="left", validate="many_to_one"
    )
    is_home = context["is_home"].astype(bool)
    built = pd.DataFrame(index=starts.index)
    elo = context["elo_prob_home"].astype(float)
    built["team_win_prob"] = np.where(is_home, elo, 1 - elo)
    for name in ("bp_rested_share", "bp_pitches_3d", *FRAMING_COLUMNS):
        built[name] = _own_side(context, is_home, name)
    for column in TEAM_BATTING_SOURCES:
        built[column] = _own_side(context, ~is_home, column)  # the opponent bats
    built["umpire_score"] = context["umpire_score"].astype(float).to_numpy()
    return built


# ---------------------------------------------------------------------------
# The frame and the feature set
# ---------------------------------------------------------------------------
def prepare_strikeout_frame(
    inputs: StrikeoutInputs,
    exclude_months: Sequence[int] = (),
    settings: StrikeoutSettings = STRIKEOUT_SETTINGS,
) -> pd.DataFrame:
    """The modeled starts: every input, the target and the keys, in first-pitch order.

    Rows are the starts of regulation games (see the module docstring), months in
    ``exclude_months`` dropped; the index is a fresh range in time order.
    """
    starts = order_starts(inputs.start_lines)
    starts = starts.merge(
        inputs.pitcher_hands, on=PITCHER_COLUMN, how="left", validate="many_to_one"
    )
    keys = [GAME_ID_COLUMN, PITCHER_COLUMN]
    history_features = pitcher_history_features(inputs.start_lines, settings)
    starts = starts.merge(history_features, on=keys, how="left", validate="one_to_one")
    starts = starts.merge(
        inputs.pitcher_tables.drop(columns="is_home"), on=keys, how="left", validate="one_to_one"
    )
    starts = starts.merge(
        inputs.lineups.drop(columns="is_home"), on=keys, how="left", validate="one_to_one"
    )
    starts = starts.merge(
        relief_shares(inputs.appearances), on=keys, how="left", validate="one_to_one"
    )
    starts = starts.merge(inputs.pitch_inputs, on=keys, how="left", validate="one_to_one")
    starts = starts.merge(inputs.matchup_inputs, on=keys, how="left", validate="one_to_one")
    starts = starts.merge(inputs.context_inputs, on=keys, how="left", validate="one_to_one")
    starts = starts.merge(
        inputs.umpire_rates, on=GAME_ID_COLUMN, how="left", validate="many_to_one"
    )
    usage = strikeout_usage.usage_features(inputs.usage_appearances, inputs.births)
    starts = starts.merge(usage, on=keys, how="left", validate="one_to_one")
    rest = starts["days_rest"].astype(float)
    starts["short_rest"] = (rest <= SHORT_REST_DAYS).astype(float).where(rest.notna(), 0.0)
    starts = pd.concat(
        [
            starts,
            strikeout_arsenal.pitcher_arsenal_features(starts, inputs.arsenal_lines),
            strikeout_arsenal.lineup_discipline(
                inputs.lineup_batters,
                strikeout_arsenal.batter_discipline_rates(inputs.batter_lines),
                starts,
                SLOT_WEIGHTS,
            ),
        ],
        axis=1,
    )
    starts["league_k_rate"] = league_k_rates(starts, settings)
    side_rates = pitcher_side_rates(inputs.pitcher_side_lines, starts, settings)
    starts["lineup_log5_k"] = lineup_log5(inputs.lineup_batters, starts, side_rates)
    starts["opp_k_rate_vs_hand"] = opponent_k_rate_for_starts(
        starts, inputs.team_hand_lines, settings
    )
    starts = pd.concat([starts, side_context(starts, inputs.game_context)], axis=1)
    game_strikeouts = inputs.game_context[[GAME_ID_COLUMN, "game_strikeouts"]]
    environment = strikeout_environment(inputs.history, game_strikeouts, inputs.weather, settings)
    regulation = inputs.history[[GAME_ID_COLUMN, REGULATION_COLUMN]]
    for table in (environment, regulation):
        starts = starts.merge(table, on=GAME_ID_COLUMN, how="left", validate="many_to_one")
    starts["pitcher_is_left"] = (starts["pitcher_hand"] == "L").astype(float)
    starts.loc[starts["pitcher_hand"].isna(), "pitcher_is_left"] = np.nan
    starts["is_home_start"] = starts["is_home"].astype(float)
    starts["game_date"] = pd.to_datetime(starts["local_date"])
    keep = starts[REGULATION_COLUMN].fillna(False).astype(bool) & starts[STRIKEOUT_COLUMN].notna()
    keep &= ~starts["game_date"].dt.month.isin(list(exclude_months))
    frame = starts[keep].copy()
    frame[STRIKEOUT_COLUMN] = frame[STRIKEOUT_COLUMN].astype(int)
    return frame.reset_index(drop=True)


EXPERIMENT_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "game_context": GAME_CONTEXT_COLUMNS,
    "hook": HOOK_COLUMNS,
}
"""Built and verified but not model inputs (they did not hold on 2022-2026). Their columns are in
the strikeout frame; add them to a feature set by name to test them."""


def strikeout_group_columns() -> dict[StrikeoutGroup, tuple[str, ...]]:
    """Each group's columns (see the module docstring)."""
    return {
        "pitcher_skill": SKILL_COLUMNS,
        "pitcher_form": FORM_COLUMNS,
        "workload": WORKLOAD_COLUMNS,
        "opponent": OPPONENT_COLUMNS,
        "environment": ENVIRONMENT_COLUMNS,
        "arsenal": ARSENAL_COLUMNS,
        "lineup_discipline": DISCIPLINE_COLUMNS,
        "pitch_detail": PITCH_DETAIL_COLUMNS,
        "usage": USAGE_MODEL_COLUMNS,
        "tunneling": TUNNEL_COLUMNS,
        "matchup": MATCHUP_COLUMNS,
        "umpire": UMPIRE_RATE_COLUMNS,
    }


def build_strikeout_feature_set(
    groups: Sequence[StrikeoutGroup] = STRIKEOUT_GROUPS,
) -> feature_sets.FeatureSet:
    """The strikeout inputs of ``groups``, in group order (duplicates kept once)."""
    group_columns = strikeout_group_columns()
    columns = [column for group in groups for column in group_columns[group]]
    return feature_sets.FeatureSet(version="strikeout", columns=tuple(dict.fromkeys(columns)))


def require_pre_game_strikeout_features(
    feature_set: feature_sets.FeatureSet, allowed_columns: frozenset[str]
) -> None:
    """Fail unless every input is known before first pitch and none is a result or market column.

    An input is accepted when it is built here (:data:`BUILT_COLUMNS`), read from another lag-1
    table (:data:`LAG1_TABLE_COLUMNS`), or read from ``platinum.game_features`` with every source
    column on the warehouse's pre-first-pitch allowlist (:data:`GAME_FEATURE_SOURCES`). The
    start's own counts, the target and every market column are refused even if listed.

    Raises:
        FeatureLeakageError: Naming the offending columns.
    """
    forbidden = [
        column
        for column in feature_set.columns
        if column in FORBIDDEN_COLUMNS or column.startswith(FORBIDDEN_PREFIXES)
    ]
    if forbidden:
        raise feature_sets.FeatureLeakageError(f"result or market columns as inputs: {forbidden}")
    off_allowlist = [
        column
        for column in feature_set.columns
        if column in GAME_FEATURE_SOURCES
        and any(source not in allowed_columns for source in GAME_FEATURE_SOURCES[column])
    ]
    unknown = [
        column
        for column in feature_set.columns
        if column not in GAME_FEATURE_SOURCES
        and column not in LAG1_TABLE_COLUMNS
        and column not in BUILT_COLUMNS
    ]
    if off_allowlist or unknown:
        raise feature_sets.FeatureLeakageError(
            f"{feature_set.version} uses columns not known to be pre-game: "
            f"off the allowlist {off_allowlist}, unaccounted for {unknown}"
        )


def seasons_without_weather(frame: pd.DataFrame) -> list[int]:
    """Seasons of the frame in which no start has a temperature (no Retrosheet file yet)."""
    known = frame["temperature_f"].notna().groupby(frame[SEASON_COLUMN]).any()
    return [int(str(season)) for season in known.index[~known.to_numpy()]]
