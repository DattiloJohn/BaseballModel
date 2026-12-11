"""Player and bullpen form entering each game — the per-player gold facts.

``gold.batter_game_stats``   one row per (hitter, game): season-to-date, last 15/30 games,
                             career and platoon (vs LHP / vs RHP) rates, plus
                             empirical-Bayes shrunk wOBA/xwOBA.
``gold.pitcher_game_stats``  one row per (starting pitcher, game started): box-score
                             rates on real innings plus Statcast contact quality.
``gold.bullpen_game_stats``  one row per (team, game): the relief corps' rolling quality.

**Leakage discipline.** Every rolling or cumulative column uses a window frame ending at
``1 PRECEDING``, so a game never contributes to its own features — the player-grain
analog of the team features' lag of one game. The earlier-season sums behind the priors roll
over seasons instead, and end at the season before.

**Small samples.** Raw rates are NULL until a player has prior games (an honest "no
data"). The ``*_eb`` columns are what the model consumes: season-to-date is shrunk toward
the player's rate over EARLIER seasons (the prior), which is itself shrunk toward that season's
FanGraphs league wOBA. The current season enters only the season term, never the prior, so no
game is counted twice. A veteran's season opener therefore falls back to his earlier-season level
and a rookie's to league average, and ``*_eb`` is always populated. FIP/xFIP use the
season-correct FIP constant. The paired ``*_pa`` sample sizes let the model discount thin
splits.

**Stuff-informed starter priors.** ``xwoba_allowed_eb_stuff``, ``k_pct_eb_stuff`` and
``bb_pct_eb_stuff`` repeat the starter shrinkage with a prior mean moved by the starter's
career Stuff+ entering the start (``gold.pitcher_rolling_plus_metrics``, lag 1): league
rate + slope × (Stuff+ − average starter Stuff+). The slopes are weighted least squares
on starts from seasons up to ``GRADER_LAST_TRAINING_SEASON``, so a new season never moves
them. Stuff+ stabilises far faster than results, so the prior matters most where the
results are thin (a debut, a season opener). Without a Stuff+ history the prior is the
plain league rate.

CLI
---
    python -m src.players.player_features                   # build all three tables
    python -m src.players.player_features --table batter    # just one
    python -m src.players.player_features --check           # data-quality report, no writes
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.functions import (
    BARREL_CODE,
    CALLED_STRIKE_DESCRIPTION,
    HARD_HIT_MPH,
    WHIFF_DESCRIPTIONS,
)
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.core.sql_helpers import (
    ALL_COUNTED,
    COUNTED_FILTER,
    SqlText,
    fetch_count,
    game_start_source_sql,
    sql_in_list,
)
from src.players.batter_rates import (
    COUNTED_PA,
    batter_pitch_counts_sql,
    earlier_season_sums_sql,
    league_rates_cte,
    rate_eb_sql,
    rate_output_sql,
    rate_prior_sums,
    rate_priors_sql,
    rate_window_sums_sql,
    require_league_seasons,
)
from src.warehouse.finished_later import counted_condition
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    zero_rules,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/players/player_features.py",
    "src/players/batter_rates.py",  # the batter rate SQL, its stabilization points and league rates
    "src/statcast/statcast_aggregates.py",  # the pull-side definition the batter rates import
    "src/core/sql_helpers.py",
    "src/core/functions.py",
    "src/core/lightgbm_params.py",
    "src/statcast/statcast_sql.py",
    "src/warehouse/finished_later.py",
)
"""Source files whose contents determine these tables. A change to any marks the tables stale."""
BUILDER_COMMAND: Final[str] = "python -m src.players.player_features"

TableChoice = Literal["batter", "pitcher", "bullpen"]


class LeagueSeasonConstants(BaseModel):
    """FanGraphs "guts" constants for one season."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    league_woba: float
    """League wOBA — the shrinkage target for hitters and for xwOBA allowed."""
    fip_constant: float
    """Additive constant that puts FIP on the ERA scale."""


LEAGUE_SEASON_CONSTANTS: Final[dict[int, LeagueSeasonConstants]] = {
    season: LeagueSeasonConstants(league_woba=league_woba, fip_constant=fip_constant)
    for season, (league_woba, fip_constant) in {
        # 2000-2014 (added 2026-12-09): FIP constants derived from MLB's league pitching totals as
        # lgERA - (13 HR + 3 (BB + HBP) - 2 K) / IP, plus 0.008, the mean amount by which the same
        # derivation falls short of the stored 2015-2021 constants (all six within 0.003 of it).
        # The league wOBA is a placeholder equal to the fallback: no pitch exists before 2016, so
        # no wOBA is computed for these seasons.
        2000: (0.317, 3.135),
        2001: (0.317, 3.051),
        2002: (0.317, 2.963),
        2003: (0.317, 3.033),
        2004: (0.317, 3.048),
        2005: (0.317, 3.018),
        2006: (0.317, 3.147),
        2007: (0.317, 3.236),
        2008: (0.317, 3.132),
        2009: (0.317, 3.095),
        2010: (0.317, 3.080),
        2011: (0.317, 3.026),
        2012: (0.317, 3.094),
        2013: (0.317, 3.052),
        2014: (0.317, 3.136),
        2015: (0.313, 3.134),
        2016: (0.318, 3.147),
        2017: (0.321, 3.158),
        2018: (0.315, 3.160),
        2019: (0.320, 3.214),
        2020: (0.320, 3.191),
        2021: (0.314, 3.170),
        2022: (0.310, 3.112),
        2023: (0.318, 3.255),
        2024: (0.310, 3.166),
        2025: (0.313, 3.135),
        2026: (0.317, 3.105),
    }.items()
}
"""Season constants; extend when new seasons are ingested."""


class ShrinkagePriors(BaseModel):
    """Priors and stabilization points for the empirical-Bayes rates.

    A stabilization point is the sample size at which an estimate sits halfway between
    the prior and the observed rate. League rates are fixed constants rather than
    computed from the data, so the priors carry no information about the games they shrink.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    fallback_league_woba: float = 0.317
    """League wOBA for seasons missing from :data:`LEAGUE_SEASON_CONSTANTS`."""
    fallback_fip_constant: float = 3.15
    league_strikeout_rate: float = 0.22
    league_walk_rate: float = 0.08
    league_home_runs_per_fly_ball: float = 0.103
    woba_stabilization_pa: int = 200
    xwoba_stabilization_pa: int = 150
    platoon_stabilization_pa: int = 100
    career_stabilization_pa: int = 200
    strikeout_rate_stabilization_bf: int = 70
    walk_rate_stabilization_bf: int = 170
    minimum_bullpen_innings: int = 10
    """Rolling relief innings needed before a bullpen rate is published (else NULL)."""


PRIORS: Final[ShrinkagePriors] = ShrinkagePriors()


def league_constants_cte() -> SqlText:
    """A ``lg(season, lg_woba, cfip)`` VALUES CTE built from :data:`LEAGUE_SEASON_CONSTANTS`."""
    rows = ", ".join(
        f"({season}, {constants.league_woba}, {constants.fip_constant})"
        for season, constants in sorted(LEAGUE_SEASON_CONSTANTS.items())
    )
    return f"lg(season, lg_woba, cfip) AS (VALUES {rows})"


def _expected_woba_numerator(pa_filter: str = "") -> SqlText:
    """Numerator of xwOBA: expected wOBA on balls in play, actual wOBA value on other PAs."""
    expression = (
        "sum(CASE WHEN type='X' AND estimated_woba_using_speedangle IS NOT NULL "
        "THEN estimated_woba_using_speedangle ELSE woba_value END)"
    )
    return f"{expression} FILTER (WHERE {pa_filter})" if pa_filter else expression


# ---------------------------------------------------------------------------
# Batters
# ---------------------------------------------------------------------------
def batter_game_stats_sql(
    priors: ShrinkagePriors = PRIORS, counted: SqlText = ALL_COUNTED
) -> SqlText:
    """SELECT for ``gold.batter_game_stats`` (one row per hitter per game with a PA).

    Season-to-date and last-N windows reset each season (so the missing 2020 season and
    prior-year form never leak in); the career window and the earlier-season sums of the
    shrinkage prior span seasons.
    """
    non_at_bat_events = sql_in_list(
        ["walk", "hit_by_pitch", "sac_fly", "sac_fly_double_play", "catcher_interf"]
    )
    league_woba = f"COALESCE(lg.lg_woba, {priors.fallback_league_woba})"
    prior_sums = earlier_season_sums_sql(
        "counts",
        {"p_woba_num": "woba_num", "p_woba_den": "woba_den", "p_xwoba_num": "xwoba_num"}
        | rate_prior_sums(),
    )
    return f"""
        WITH {league_constants_cte()},
        {league_rates_cte()},
        starts AS (   -- first-pitch time of each game: orders a doubleheader's two games
            SELECT game_pk, game_date AS game_start, {counted} AS counted FROM silver.games
        ),
        game_agg AS (
            -- per (batter, game) counts over plate appearances (see COUNTED_PA); the wOBA
            -- sums take only those with a wOBA denominator
            SELECT batter AS mlbam_id, game_pk, game_date, game_year AS season, game_start, counted,
                   count(*)                                                    AS pa,
                   count(*) FILTER (WHERE events NOT IN {non_at_bat_events})  AS ab,
                   count(*) FILTER (WHERE events='single')                     AS singles,
                   count(*) FILTER (WHERE events='double')                     AS doubles,
                   count(*) FILTER (WHERE events='triple')                     AS triples,
                   count(*) FILTER (WHERE events='home_run')                   AS hr,
                   count(*) FILTER (WHERE events='walk')                       AS bb,
                   count(*) FILTER (WHERE events IN ('strikeout','strikeout_double_play')) AS k,
                   count(*) FILTER (WHERE events='hit_by_pitch')               AS hbp,
                   count(*) FILTER (WHERE events IN ('sac_fly','sac_fly_double_play')) AS sf,
                   coalesce(sum(woba_value) FILTER (WHERE woba_denom > 0), 0)  AS woba_num,
                   coalesce(sum(woba_denom) FILTER (WHERE woba_denom > 0), 0)  AS woba_den,
                   coalesce({_expected_woba_numerator("woba_denom > 0")}, 0)   AS xwoba_num,
                   count(*) FILTER (WHERE type='X' AND launch_speed IS NOT NULL) AS batted,
                   count(*) FILTER (WHERE type='X' AND launch_speed_angle={BARREL_CODE}) AS barrels,
                   count(*) FILTER (WHERE type='X' AND launch_speed>={HARD_HIT_MPH}) AS hardhit,
                   -- platoon: split by the hand of the pitcher faced
                   count(*) FILTER (WHERE p_throws='L')                        AS pa_vsL,
                   count(*) FILTER (WHERE p_throws='R')                        AS pa_vsR,
                   sum(woba_value) FILTER (WHERE woba_denom > 0 AND p_throws='L') AS woba_num_vsL,
                   sum(woba_denom) FILTER (WHERE woba_denom > 0 AND p_throws='L') AS woba_den_vsL,
                   sum(woba_value) FILTER (WHERE woba_denom > 0 AND p_throws='R') AS woba_num_vsR,
                   sum(woba_denom) FILTER (WHERE woba_denom > 0 AND p_throws='R') AS woba_den_vsR,
                   {_expected_woba_numerator("woba_denom > 0 AND p_throws='L'")} AS xwoba_num_vsL,
                   {_expected_woba_numerator("woba_denom > 0 AND p_throws='R'")} AS xwoba_num_vsR
            FROM silver.pitches JOIN starts USING (game_pk)
            WHERE {COUNTED_PA} AND batter IS NOT NULL
            GROUP BY batter, game_pk, game_date, game_year, game_start, counted
        ),
        pitch_counts AS ({batter_pitch_counts_sql()}),
        counts AS (   -- PA-level and pitch-level counts for each (batter, game)
            SELECT g.*, pc.* EXCLUDE (mlbam_id, game_pk)
            FROM game_agg g LEFT JOIN pitch_counts pc USING (mlbam_id, game_pk)
        ),
        prior_sums AS (   -- the counts over the hitter's earlier seasons, per (hitter, season)
            {prior_sums}
        ),
        rolled AS (
            SELECT g.*,
                   sum(pa) {COUNTED_FILTER}       OVER w_season AS s_pa,
                   sum(ab) {COUNTED_FILTER}       OVER w_season AS s_ab,
                   sum(singles) {COUNTED_FILTER}  OVER w_season AS s_1b,
                   sum(doubles) {COUNTED_FILTER}  OVER w_season AS s_2b,
                   sum(triples) {COUNTED_FILTER}  OVER w_season AS s_3b,
                   sum(hr) {COUNTED_FILTER}       OVER w_season AS s_hr,
                   sum(bb) {COUNTED_FILTER}       OVER w_season AS s_bb,
                   sum(k) {COUNTED_FILTER}        OVER w_season AS s_k,
                   sum(hbp) {COUNTED_FILTER}      OVER w_season AS s_hbp,
                   sum(sf) {COUNTED_FILTER}       OVER w_season AS s_sf,
                   sum(batted) {COUNTED_FILTER}   OVER w_season AS s_batted,
                   sum(barrels) {COUNTED_FILTER}  OVER w_season AS s_barrels,
                   sum(hardhit) {COUNTED_FILTER}  OVER w_season AS s_hardhit,
                   sum(woba_num) {COUNTED_FILTER} OVER w_season AS s_woba_num,
                   sum(woba_den) {COUNTED_FILTER} OVER w_season AS s_woba_den,
                   sum(xwoba_num) {COUNTED_FILTER} OVER w_season AS s_xwoba_num,
                   sum(woba_num) {COUNTED_FILTER} OVER w_r15 AS r15_woba_num,
                   sum(woba_den) {COUNTED_FILTER} OVER w_r15 AS r15_woba_den,
                   sum(xwoba_num) {COUNTED_FILTER} OVER w_r15 AS r15_xwoba_num,
                   sum(woba_num) {COUNTED_FILTER} OVER w_r30 AS r30_woba_num,
                   sum(woba_den) {COUNTED_FILTER} OVER w_r30 AS r30_woba_den,
                   sum(xwoba_num) {COUNTED_FILTER} OVER w_r30 AS r30_xwoba_num,
                   sum(pa) {COUNTED_FILTER}       OVER w_career AS c_pa,
                   sum(woba_num) {COUNTED_FILTER} OVER w_career AS c_woba_num,
                   sum(woba_den) {COUNTED_FILTER} OVER w_career AS c_woba_den,
                   sum(xwoba_num) {COUNTED_FILTER} OVER w_career AS c_xwoba_num,
                   sum(pa_vsL) {COUNTED_FILTER}       OVER w_season AS s_pa_vsL,
                   sum(pa_vsR) {COUNTED_FILTER}       OVER w_season AS s_pa_vsR,
                   sum(woba_num_vsL) {COUNTED_FILTER} OVER w_season AS s_woba_num_vsL,
                   sum(woba_den_vsL) {COUNTED_FILTER} OVER w_season AS s_woba_den_vsL,
                   sum(woba_num_vsR) {COUNTED_FILTER} OVER w_season AS s_woba_num_vsR,
                   sum(woba_den_vsR) {COUNTED_FILTER} OVER w_season AS s_woba_den_vsR,
                   sum(xwoba_num_vsL) {COUNTED_FILTER} OVER w_season AS s_xwoba_num_vsL,
                   sum(xwoba_num_vsR) {COUNTED_FILTER} OVER w_season AS s_xwoba_num_vsR,
                   {rate_window_sums_sql()}
            FROM counts g
            WINDOW
                w_season AS (PARTITION BY mlbam_id, season ORDER BY game_start, game_pk
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                w_r15    AS (PARTITION BY mlbam_id, season ORDER BY game_start, game_pk
                             ROWS BETWEEN 15 PRECEDING AND 1 PRECEDING),
                w_r30    AS (PARTITION BY mlbam_id, season ORDER BY game_start, game_pk
                             ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING),
                w_career AS (PARTITION BY mlbam_id ORDER BY season, game_start, game_pk
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ),
        -- the hierarchical prior: the player's rate over EARLIER seasons, shrunk toward the league
        -- mean. Earlier seasons only: a current-season game would otherwise enter both the prior and
        -- the season term that shrinks toward it. prior_sums has one row per (hitter, season), so
        -- the join neither drops nor repeats a game.
        priored AS (
            SELECT r.*,
                   {league_woba} AS lg_woba,
                   (COALESCE(p_woba_num,0)  + {league_woba}*{priors.career_stabilization_pa})
                       / (COALESCE(p_woba_den,0) + {priors.career_stabilization_pa}) AS prior_woba,
                   (COALESCE(p_xwoba_num,0) + {league_woba}*{priors.career_stabilization_pa})
                       / (COALESCE(p_woba_den,0) + {priors.career_stabilization_pa}) AS prior_xwoba,
                   {rate_priors_sql()}
            FROM rolled r LEFT JOIN prior_sums USING (mlbam_id, season)
            LEFT JOIN lg USING (season) LEFT JOIN lg_rates USING (season)
        ),
        -- season-to-date shrunk toward that career-informed prior
        eb AS (
            SELECT p.*,
                   (COALESCE(s_woba_num,0)  + prior_woba*{priors.woba_stabilization_pa})
                       / (COALESCE(s_woba_den,0) + {priors.woba_stabilization_pa}) AS woba_eb_raw,
                   (COALESCE(s_xwoba_num,0) + prior_xwoba*{priors.xwoba_stabilization_pa})
                       / (COALESCE(s_woba_den,0) + {priors.xwoba_stabilization_pa}) AS xwoba_eb_raw,
                   {rate_eb_sql()}
            FROM priored p
        )
        SELECT
            mlbam_id, game_pk, CAST(game_date AS DATE) AS game_date, CAST(season AS SMALLINT) AS season,
            s_pa AS pa_std, c_pa AS pa_career, s_pa_vsL AS pa_vs_L, s_pa_vsR AS pa_vs_R,
            round(s_woba_num  / NULLIF(s_woba_den,0), 4) AS woba_std,
            round(s_xwoba_num / NULLIF(s_woba_den,0), 4) AS xwoba_std,
            round((s_1b+s_2b+s_3b+s_hr + s_bb + s_hbp) / NULLIF(s_ab+s_bb+s_hbp+s_sf,0), 4) AS obp_std,
            round((s_1b + 2*s_2b + 3*s_3b + 4*s_hr) / NULLIF(s_ab,0), 4) AS slg_std,
            round((s_2b + 2*s_3b + 3*s_hr) / NULLIF(s_ab,0), 4) AS iso_std,
            round(((s_1b+s_2b+s_3b+s_hr) - s_hr) / NULLIF(s_ab - s_k - s_hr + s_sf,0), 4) AS babip_std,
            round(s_k  / NULLIF(s_pa,0), 4) AS k_pct_std,
            round(s_bb / NULLIF(s_pa,0), 4) AS bb_pct_std,
            round(s_barrels / NULLIF(s_batted,0), 4) AS barrel_pct_std,
            round(s_hardhit / NULLIF(s_batted,0), 4) AS hardhit_pct_std,
            round(r15_woba_num  / NULLIF(r15_woba_den,0), 4) AS woba_r15,
            round(r15_xwoba_num / NULLIF(r15_woba_den,0), 4) AS xwoba_r15,
            round(r30_woba_num  / NULLIF(r30_woba_den,0), 4) AS woba_r30,
            round(r30_xwoba_num / NULLIF(r30_woba_den,0), 4) AS xwoba_r30,
            round(c_woba_num / NULLIF(c_woba_den,0), 4) AS woba_career,
            round(s_woba_num_vsL  / NULLIF(s_woba_den_vsL,0), 4) AS woba_vs_L,
            round(s_woba_num_vsR  / NULLIF(s_woba_den_vsR,0), 4) AS woba_vs_R,
            round(s_xwoba_num_vsL / NULLIF(s_woba_den_vsL,0), 4) AS xwoba_vs_L,
            round(s_xwoba_num_vsR / NULLIF(s_woba_den_vsR,0), 4) AS xwoba_vs_R,
            round(woba_eb_raw, 4)  AS woba_eb,
            round(xwoba_eb_raw, 4) AS xwoba_eb,
            -- platoon EB shrinks toward the player's own (career-aware) overall wOBA
            round((COALESCE(s_woba_num_vsL,0) + woba_eb_raw*{priors.platoon_stabilization_pa})
                  / (COALESCE(s_woba_den_vsL,0) + {priors.platoon_stabilization_pa}), 4) AS woba_vs_L_eb,
            round((COALESCE(s_woba_num_vsR,0) + woba_eb_raw*{priors.platoon_stabilization_pa})
                  / (COALESCE(s_woba_den_vsR,0) + {priors.platoon_stabilization_pa}), 4) AS woba_vs_R_eb,
            {rate_output_sql()}
        FROM eb
        ORDER BY mlbam_id, season, game_start, game_pk
    """


def build_batter_game_stats(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``gold.batter_game_stats`` and return its row count.

    Fails before writing if a season with plate appearances in ``silver.pitches`` has no league
    batter rates.
    """
    seasons = [
        int(row[0])
        for row in connection.execute(
            "SELECT DISTINCT game_year FROM silver.pitches WHERE woba_denom > 0"
        ).fetchall()
    ]
    require_league_seasons(seasons)
    build = TableBuild(
        table="gold.batter_game_stats",
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.pitches", "silver.games"),
        builder=f"{BUILDER_COMMAND} --table batter",
    )
    return materialize_table(
        connection,
        build,
        batter_game_stats_sql(counted=counted_condition(connection)),
    )


# ---------------------------------------------------------------------------
# Starting pitchers
# ---------------------------------------------------------------------------
def weighted_slope_sql(x: str, weight: str, count: str, row_filter: str) -> SqlText:
    """Aggregate SQL for the weighted least-squares slope of ``count / weight`` on ``x``.

    Each row is a rate ``count / weight`` observed on ``weight`` trials, so the weighted
    sums need only ``count``: ``Σw·y = Σcount`` and ``Σw·x·y = Σx·count``.
    """
    filtered = f"FILTER (WHERE {row_filter})"
    return (
        f"(sum({weight}) {filtered} * sum({x}*{count}) {filtered}"
        f" - sum({weight}*{x}) {filtered} * sum({count}) {filtered})"
        f" / NULLIF(sum({weight}) {filtered} * sum({weight}*{x}*{x}) {filtered}"
        f" - sum({weight}*{x}) {filtered} * sum({weight}*{x}) {filtered}, 0)"
    )


def pitcher_game_stats_sql(
    priors: ShrinkagePriors = PRIORS, counted: SqlText = ALL_COUNTED
) -> SqlText:
    """SELECT for ``gold.pitcher_game_stats`` (one row per starter per game started).

    Innings-based rates (FIP, xFIP, HR/9, WHIP, K%, BB%) come from the box-score starter
    line — real innings, no approximation; Statcast supplies contact quality and the
    platoon split. Windows are per start: season-to-date and last 10 reset by season,
    career spans seasons. The ``*_eb_stuff`` columns shift the shrinkage prior by the
    starter's career Stuff+ (see the module docstring).
    """
    csw_descriptions = sql_in_list([CALLED_STRIKE_DESCRIPTION, *sorted(WHIFF_DESCRIPTIONS)])
    league_woba = f"COALESCE(lg.lg_woba,{priors.fallback_league_woba})"
    batters_faced = "s_ip*3 + s_h + s_bb"
    training = f"season <= {GRADER_LAST_TRAINING_SEASON} AND stuff_career IS NOT NULL"
    xwoba_fit = weighted_slope_sql(
        "stuff_career", "woba_den", "xwoba_num", f"{training} AND woba_den > 0"
    )
    strikeout_fit = weighted_slope_sql("stuff_career", "bf", "k", f"{training} AND bf > 0")
    walk_fit = weighted_slope_sql("stuff_career", "bf", "bb", f"{training} AND bf > 0")
    prior_sums = earlier_season_sums_sql(
        "game_agg", {"p_woba_den": "woba_den", "p_xwoba_num": "xwoba_num"}
    )
    return f"""
        WITH {league_constants_cte()},
        sp AS (   -- the two starters per game, from the box score
            SELECT g.game_pk, g.local_date AS game_date, CAST(g.season AS SMALLINT) AS season,
                   TRUE AS is_home, b.homeSP_ID AS mlbam_id,
                   b.homeSP_IP AS ip, b.homeSP_K AS k, b.homeSP_BB AS bb, b.homeSP_HR AS hr,
                   b.homeSP_H AS h, b.homeSP_ER AS er, b.homeSP_PC AS pc, b.homeSP_STR AS strk,
                   g.game_date AS game_start, {counted} AS counted
            FROM silver.game_boxscore b JOIN silver.games g USING (game_pk)
            WHERE b.homeSP_ID IS NOT NULL
            UNION ALL
            SELECT g.game_pk, g.local_date, CAST(g.season AS SMALLINT), FALSE, b.awaySP_ID,
                   b.awaySP_IP, b.awaySP_K, b.awaySP_BB, b.awaySP_HR,
                   b.awaySP_H, b.awaySP_ER, b.awaySP_PC, b.awaySP_STR, g.game_date, {counted}
            FROM silver.game_boxscore b JOIN silver.games g USING (game_pk)
            WHERE b.awaySP_ID IS NOT NULL
        ),
        sc AS (   -- Statcast contact quality per (pitcher, game)
            SELECT pitcher AS mlbam_id, game_pk,
                   -- days since the pitcher's previous game: a pre-game fact, so not lagged
                   max(pitcher_days_since_prev_game) AS days_rest,
                   count(*) FILTER (WHERE csw_flag) AS csw,
                   count(*)                          AS pitches,
                   count(*) FILTER (WHERE bb_type='ground_ball') AS gb,
                   count(*) FILTER (WHERE bb_type='fly_ball')    AS fb,
                   count(*) FILTER (WHERE type='X' AND launch_speed IS NOT NULL) AS batted,
                   count(*) FILTER (WHERE type='X' AND launch_speed_angle={BARREL_CODE}) AS barrels,
                   sum(woba_denom) FILTER (WHERE woba_denom>0) AS woba_den,
                   {_expected_woba_numerator("woba_denom>0")} AS xwoba_num,
                   sum(woba_denom) FILTER (WHERE woba_denom>0 AND stand='L') AS woba_den_vsL,
                   sum(woba_denom) FILTER (WHERE woba_denom>0 AND stand='R') AS woba_den_vsR,
                   {_expected_woba_numerator("woba_denom>0 AND stand='L'")} AS xwoba_num_vsL,
                   {_expected_woba_numerator("woba_denom>0 AND stand='R'")} AS xwoba_num_vsR
            FROM (SELECT *, description IN {csw_descriptions} AS csw_flag FROM silver.pitches) p
            GROUP BY pitcher, game_pk
        ),
        game_agg AS (
            SELECT sp.*, sc.days_rest, sc.csw, sc.pitches, sc.gb, sc.fb, sc.batted, sc.barrels,
                   sc.woba_den, sc.xwoba_num, sc.woba_den_vsL, sc.woba_den_vsR,
                   sc.xwoba_num_vsL, sc.xwoba_num_vsR,
                   st.rolling_stuff_plus_career AS stuff_career
            FROM sp LEFT JOIN sc USING (mlbam_id, game_pk)
            LEFT JOIN gold.pitcher_rolling_plus_metrics st
                   ON st.pitcher_id = sp.mlbam_id AND st.game_pk = sp.game_pk
        ),
        stuff_fit AS (   -- rate per career-Stuff+ point, fitted on training-season starts
            SELECT {xwoba_fit} AS xwoba_per_stuff,
                   {strikeout_fit} AS k_per_stuff,
                   {walk_fit} AS bb_per_stuff,
                   sum(bf*stuff_career) FILTER (WHERE {training} AND bf > 0)
                       / NULLIF(sum(bf) FILTER (WHERE {training} AND bf > 0), 0) AS stuff_center
            FROM (SELECT *, ip*3 + h + bb AS bf FROM game_agg)
        ),
        prior_sums AS (   -- xwOBA allowed over the starter's earlier seasons, per (starter, season)
            {prior_sums}
        ),
        rolled AS (
            SELECT g.*,
                   count(*) {COUNTED_FILTER}     OVER w_season AS s_starts,
                   sum(ip) {COUNTED_FILTER}      OVER w_season AS s_ip,
                   sum(k) {COUNTED_FILTER}       OVER w_season AS s_k,
                   sum(bb) {COUNTED_FILTER}      OVER w_season AS s_bb,
                   sum(hr) {COUNTED_FILTER}      OVER w_season AS s_hr,
                   sum(h) {COUNTED_FILTER}       OVER w_season AS s_h,
                   sum(pc) {COUNTED_FILTER}      OVER w_season AS s_pc,
                   sum(strk) {COUNTED_FILTER}    OVER w_season AS s_str,
                   sum(csw) {COUNTED_FILTER}     OVER w_season AS s_csw,
                   sum(pitches) {COUNTED_FILTER} OVER w_season AS s_pitches,
                   sum(gb) {COUNTED_FILTER}      OVER w_season AS s_gb,
                   sum(fb) {COUNTED_FILTER}      OVER w_season AS s_fb,
                   sum(batted) {COUNTED_FILTER}  OVER w_season AS s_batted,
                   sum(barrels) {COUNTED_FILTER} OVER w_season AS s_barrels,
                   sum(woba_den) {COUNTED_FILTER}  OVER w_season AS s_woba_den,
                   sum(xwoba_num) {COUNTED_FILTER} OVER w_season AS s_xwoba_num,
                   sum(woba_den_vsL) {COUNTED_FILTER}  OVER w_season AS s_woba_den_vsL,
                   sum(woba_den_vsR) {COUNTED_FILTER}  OVER w_season AS s_woba_den_vsR,
                   sum(xwoba_num_vsL) {COUNTED_FILTER} OVER w_season AS s_xwoba_num_vsL,
                   sum(xwoba_num_vsR) {COUNTED_FILTER} OVER w_season AS s_xwoba_num_vsR,
                   sum(ip) {COUNTED_FILTER}        OVER w_r10 AS r10_ip,
                   sum(k) {COUNTED_FILTER}         OVER w_r10 AS r10_k,
                   sum(bb) {COUNTED_FILTER}        OVER w_r10 AS r10_bb,
                   sum(hr) {COUNTED_FILTER}        OVER w_r10 AS r10_hr,
                   sum(woba_den) {COUNTED_FILTER}  OVER w_r10 AS r10_woba_den,
                   sum(xwoba_num) {COUNTED_FILTER} OVER w_r10 AS r10_xwoba_num,
                   sum(ip) {COUNTED_FILTER}        OVER w_career AS c_ip,
                   sum(k) {COUNTED_FILTER}         OVER w_career AS c_k,
                   sum(bb) {COUNTED_FILTER}        OVER w_career AS c_bb,
                   sum(hr) {COUNTED_FILTER}        OVER w_career AS c_hr,
                   sum(woba_den) {COUNTED_FILTER}  OVER w_career AS c_woba_den,
                   sum(xwoba_num) {COUNTED_FILTER} OVER w_career AS c_xwoba_num
            FROM game_agg g
            WINDOW
                w_season AS (PARTITION BY mlbam_id, season ORDER BY game_start, game_pk
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                w_r10    AS (PARTITION BY mlbam_id, season ORDER BY game_start, game_pk
                             ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING),
                w_career AS (PARTITION BY mlbam_id ORDER BY season, game_start, game_pk
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ),
        shifted AS (   -- Stuff+ distance from the average starter (0 without a history)
            SELECT r.*, COALESCE(r.stuff_career - f.stuff_center, 0) AS stuff_shift,
                   COALESCE(f.xwoba_per_stuff, 0) AS xwoba_per_stuff,
                   COALESCE(f.k_per_stuff, 0) AS k_per_stuff,
                   COALESCE(f.bb_per_stuff, 0) AS bb_per_stuff
            FROM rolled r CROSS JOIN stuff_fit f
        ),
        priored AS (   -- season FIP constant + hierarchical career->league xwOBA-allowed prior
            SELECT r.*,
                   COALESCE(lg.cfip, {priors.fallback_fip_constant}) AS cfip,
                   (COALESCE(p_xwoba_num,0) + {league_woba}*{priors.career_stabilization_pa})
                       / (COALESCE(p_woba_den,0) + {priors.career_stabilization_pa}) AS prior_xwoba,
                   (COALESCE(p_xwoba_num,0)
                    + ({league_woba} + xwoba_per_stuff*stuff_shift)*{priors.career_stabilization_pa})
                       / (COALESCE(p_woba_den,0) + {priors.career_stabilization_pa}) AS prior_xwoba_stuff,
                   {priors.league_strikeout_rate} + k_per_stuff*stuff_shift AS prior_k_stuff,
                   {priors.league_walk_rate} + bb_per_stuff*stuff_shift AS prior_bb_stuff
            FROM shifted r LEFT JOIN prior_sums USING (mlbam_id, season) LEFT JOIN lg USING (season)
        )
        SELECT
            mlbam_id, game_pk, CAST(game_date AS DATE) AS game_date, season, is_home,
            days_rest,
            s_starts AS starts_std, round(s_ip,1) AS ip_std, c_ip AS ip_career,
            round((13*s_hr + 3*s_bb - 2*s_k) / NULLIF(s_ip,0) + cfip, 3) AS fip_std,
            round((13*(s_fb*{priors.league_home_runs_per_fly_ball}) + 3*s_bb - 2*s_k) / NULLIF(s_ip,0) + cfip, 3)
                AS xfip_std,
            round(9*s_hr / NULLIF(s_ip,0), 3) AS hr9_std,
            round((s_bb + s_h) / NULLIF(s_ip,0), 3) AS whip_std,
            round(s_k  / NULLIF({batters_faced},0), 4) AS k_pct_std,
            round(s_bb / NULLIF({batters_faced},0), 4) AS bb_pct_std,
            round(s_str / NULLIF(s_pc,0), 4) AS str_pct_std,
            round(s_csw / NULLIF(s_pitches,0), 4) AS csw_pct_std,
            round(s_gb  / NULLIF(s_gb+s_fb,0), 4) AS gb_pct_std,
            round(s_barrels / NULLIF(s_batted,0), 4) AS barrel_pct_allowed_std,
            round(s_xwoba_num / NULLIF(s_woba_den,0), 4) AS xwoba_allowed_std,
            round((13*r10_hr + 3*r10_bb - 2*r10_k) / NULLIF(r10_ip,0) + cfip, 3) AS fip_r10,
            round(r10_xwoba_num / NULLIF(r10_woba_den,0), 4) AS xwoba_allowed_r10,
            round((13*c_hr + 3*c_bb - 2*c_k) / NULLIF(c_ip,0) + cfip, 3) AS fip_career,
            round(c_xwoba_num / NULLIF(c_woba_den,0), 4) AS xwoba_allowed_career,
            round(s_xwoba_num_vsL / NULLIF(s_woba_den_vsL,0), 4) AS xwoba_allowed_vs_L,
            round(s_xwoba_num_vsR / NULLIF(s_woba_den_vsR,0), 4) AS xwoba_allowed_vs_R,
            round((COALESCE(s_xwoba_num,0) + prior_xwoba*{priors.xwoba_stabilization_pa})
                  / (COALESCE(s_woba_den,0) + {priors.xwoba_stabilization_pa}), 4) AS xwoba_allowed_eb,
            round((COALESCE(s_k,0)  + {priors.league_strikeout_rate}*{priors.strikeout_rate_stabilization_bf})
                  / (COALESCE({batters_faced},0) + {priors.strikeout_rate_stabilization_bf}), 4) AS k_pct_eb,
            round((COALESCE(s_bb,0) + {priors.league_walk_rate}*{priors.walk_rate_stabilization_bf})
                  / (COALESCE({batters_faced},0) + {priors.walk_rate_stabilization_bf}), 4) AS bb_pct_eb,
            round((COALESCE(s_xwoba_num,0) + prior_xwoba_stuff*{priors.xwoba_stabilization_pa})
                  / (COALESCE(s_woba_den,0) + {priors.xwoba_stabilization_pa}), 4) AS xwoba_allowed_eb_stuff,
            round((COALESCE(s_k,0)  + prior_k_stuff*{priors.strikeout_rate_stabilization_bf})
                  / (COALESCE({batters_faced},0) + {priors.strikeout_rate_stabilization_bf}), 4) AS k_pct_eb_stuff,
            round((COALESCE(s_bb,0) + prior_bb_stuff*{priors.walk_rate_stabilization_bf})
                  / (COALESCE({batters_faced},0) + {priors.walk_rate_stabilization_bf}), 4) AS bb_pct_eb_stuff
        FROM priored
        ORDER BY mlbam_id, season, game_start, game_pk
    """


def build_pitcher_game_stats(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``gold.pitcher_game_stats`` and return its row count."""
    build = TableBuild(
        table="gold.pitcher_game_stats",
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.game_boxscore",
            "silver.games",
            "silver.pitches",
            "gold.pitcher_rolling_plus_metrics",
        ),
        builder=f"{BUILDER_COMMAND} --table pitcher",
    )
    return materialize_table(
        connection,
        build,
        pitcher_game_stats_sql(counted=counted_condition(connection)),
    )


# ---------------------------------------------------------------------------
# Bullpen
# ---------------------------------------------------------------------------
def _relief_line(column: str) -> SqlText:
    """Team pitching total minus the starter's line (the same subtraction as bullpen usage)."""
    return (
        f"CASE WHEN tg.is_home THEN b.homePitching{column} - b.homeSP_{column} "
        f"ELSE b.awayPitching{column} - b.awaySP_{column} END"
    )


def bullpen_game_stats_sql(
    priors: ShrinkagePriors = PRIORS, counted: SqlText = ALL_COUNTED
) -> SqlText:
    """SELECT for ``gold.bullpen_game_stats`` — a team's rolling relief-corps quality.

    Rates are NULL until the rolling relief sample reaches the minimum innings: below
    that, a couple of home runs swing FIP wildly, and the model median-fills a NULL the
    same way it treats early-season team features.
    """
    minimum_innings = priors.minimum_bullpen_innings
    return f"""
        WITH {league_constants_cte()},
        bp AS (   -- per team-game bullpen line = team pitching minus starter
            SELECT tg.team_id, tg.game_pk, tg.local_date AS game_date,
                   CAST(tg.season AS SMALLINT) AS season, tg.is_home,
                   {_relief_line("IP")} AS bp_ip,
                   {_relief_line("K")} AS bp_k,
                   {_relief_line("BB")} AS bp_bb,
                   {_relief_line("HR")} AS bp_hr,
                   {_relief_line("H")} AS bp_h,
                   spine.game_date AS game_start, {counted} AS counted
            FROM silver.team_game tg
            JOIN silver.game_boxscore b USING (game_pk)
            JOIN silver.games spine USING (game_pk)
        ),
        rolled AS (
            SELECT bp.*,
                   sum(bp_ip) {COUNTED_FILTER} OVER w_season AS s_ip, sum(bp_k) {COUNTED_FILTER} OVER w_season AS s_k,
                   sum(bp_bb) {COUNTED_FILTER} OVER w_season AS s_bb, sum(bp_hr) {COUNTED_FILTER} OVER w_season AS s_hr,
                   sum(bp_h) {COUNTED_FILTER}  OVER w_season AS s_h,
                   sum(bp_ip) {COUNTED_FILTER} OVER w_r30 AS r30_ip, sum(bp_k) {COUNTED_FILTER} OVER w_r30 AS r30_k,
                   sum(bp_bb) {COUNTED_FILTER} OVER w_r30 AS r30_bb, sum(bp_hr) {COUNTED_FILTER} OVER w_r30 AS r30_hr,
                   sum(bp_h) {COUNTED_FILTER}  OVER w_r30 AS r30_h
            FROM bp
            WINDOW
                w_season AS (PARTITION BY team_id, season ORDER BY game_start, game_pk
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                w_r30    AS (PARTITION BY team_id, season ORDER BY game_start, game_pk
                             ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING)
        ),
        priored AS (
            SELECT r.*, COALESCE(lg.cfip, {priors.fallback_fip_constant}) AS cfip
            FROM rolled r LEFT JOIN lg USING (season)
        )
        SELECT team_id, game_pk, CAST(game_date AS DATE) AS game_date, season, is_home,
               round(s_ip, 1) AS bp_ip_std,
               CASE WHEN s_ip >= {minimum_innings}
                    THEN round((13*s_hr + 3*s_bb - 2*s_k) / s_ip + cfip, 3) END AS bp_fip,
               CASE WHEN s_ip >= {minimum_innings}
                    THEN round((s_k - s_bb) / NULLIF(s_ip*3 + s_h + s_bb,0), 4) END AS bp_kbb_pct,
               CASE WHEN s_ip >= {minimum_innings} THEN round(9*s_hr / s_ip, 3) END AS bp_hr9,
               CASE WHEN s_ip >= {minimum_innings} THEN round((s_bb + s_h) / s_ip, 3) END AS bp_whip,
               CASE WHEN r30_ip >= {minimum_innings}
                    THEN round((13*r30_hr + 3*r30_bb - 2*r30_k) / r30_ip + cfip, 3) END AS bp_fip_r30
        FROM priored
        ORDER BY team_id, season, game_start, game_pk
    """


def build_bullpen_game_stats(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``gold.bullpen_game_stats`` and return its row count."""
    build = TableBuild(
        table="gold.bullpen_game_stats",
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.team_game", "silver.game_boxscore", "silver.games"),
        builder=f"{BUILDER_COMMAND} --table bullpen",
    )
    return materialize_table(
        connection,
        build,
        bullpen_game_stats_sql(counted=counted_condition(connection)),
    )


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class BatterQualityReport(BaseModel):
    """Leakage and sanity checks on ``gold.batter_game_stats``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    players: int
    duplicate_grain_rows: int
    null_woba_eb: int
    first_game_with_season_rate: int
    """A player's first game must have a NULL season-to-date rate (no prior data)."""
    woba_eb_out_of_range: int


class PitcherQualityReport(BaseModel):
    """Leakage and sanity checks on ``gold.pitcher_game_stats``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    pitchers: int
    duplicate_grain_rows: int
    null_xwoba_allowed_eb: int
    first_start_with_season_fip: int
    xwoba_allowed_eb_out_of_range: int


class BullpenQualityReport(BaseModel):
    """Leakage and sanity checks on ``gold.bullpen_game_stats``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    teams: int
    duplicate_grain_rows: int
    first_game_with_season_fip: int
    negative_bullpen_innings: int
    bullpen_fip_out_of_range: int
    """Counts only subtraction-bug outliers; small 10–20 IP samples legitimately swing."""


BATTER_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_grain_rows",
    "null_woba_eb",
    "first_game_with_season_rate",
    "woba_eb_out_of_range",
)
PITCHER_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_grain_rows",
    "null_xwoba_allowed_eb",
    "first_start_with_season_fip",
    "xwoba_allowed_eb_out_of_range",
)
BULLPEN_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_grain_rows",
    "first_game_with_season_fip",
    "negative_bullpen_innings",
    "bullpen_fip_out_of_range",
)


def _duplicate_grain_rows(connection: duckdb.DuckDBPyConnection, table: str, key: str) -> int:
    return fetch_count(
        connection,
        f"SELECT count(*) FROM (SELECT {key}, game_pk FROM {table} GROUP BY 1,2 HAVING count(*)>1)",
    )


def _first_row_with_value(
    connection: duckdb.DuckDBPyConnection, table: str, column: str, partition: str, ordering: str
) -> int:
    """Partitions whose first game (by start time, as the windows order them) carries a value.

    ``ordering`` may use ``game_start``, which is joined from ``silver.games`` here, so the check
    finds the same first game the windows start from, doubleheaders included.
    """
    return fetch_count(
        connection,
        f"""
        SELECT count(*) FROM (
            SELECT {column}, row_number() OVER (PARTITION BY {partition} ORDER BY {ordering}) AS rn
            FROM {game_start_source_sql(table)} AS games
        ) WHERE rn = 1 AND {column} IS NOT NULL""",
    )


def batter_quality_report(connection: duckdb.DuckDBPyConnection) -> BatterQualityReport:
    """Compute :class:`BatterQualityReport` (read-only)."""
    table = "gold.batter_game_stats"
    return BatterQualityReport(
        rows=fetch_count(connection, f"SELECT count(*) FROM {table}"),
        players=fetch_count(connection, f"SELECT count(DISTINCT mlbam_id) FROM {table}"),
        duplicate_grain_rows=_duplicate_grain_rows(connection, table, "mlbam_id"),
        null_woba_eb=fetch_count(connection, f"SELECT count(*) FROM {table} WHERE woba_eb IS NULL"),
        first_game_with_season_rate=_first_row_with_value(
            connection, table, "woba_std", "mlbam_id", "season, game_start, game_pk"
        ),
        woba_eb_out_of_range=fetch_count(
            connection, f"SELECT count(*) FROM {table} WHERE woba_eb < 0.1 OR woba_eb > 0.7"
        ),
    )


def pitcher_quality_report(connection: duckdb.DuckDBPyConnection) -> PitcherQualityReport:
    """Compute :class:`PitcherQualityReport` (read-only)."""
    table = "gold.pitcher_game_stats"
    return PitcherQualityReport(
        rows=fetch_count(connection, f"SELECT count(*) FROM {table}"),
        pitchers=fetch_count(connection, f"SELECT count(DISTINCT mlbam_id) FROM {table}"),
        duplicate_grain_rows=_duplicate_grain_rows(connection, table, "mlbam_id"),
        null_xwoba_allowed_eb=fetch_count(
            connection, f"SELECT count(*) FROM {table} WHERE xwoba_allowed_eb IS NULL"
        ),
        first_start_with_season_fip=_first_row_with_value(
            connection, table, "fip_std", "mlbam_id", "season, game_start, game_pk"
        ),
        xwoba_allowed_eb_out_of_range=fetch_count(
            connection,
            f"SELECT count(*) FROM {table} WHERE xwoba_allowed_eb < 0.1 OR xwoba_allowed_eb > 0.7",
        ),
    )


def bullpen_quality_report(connection: duckdb.DuckDBPyConnection) -> BullpenQualityReport:
    """Compute :class:`BullpenQualityReport` (read-only)."""
    table = "gold.bullpen_game_stats"
    return BullpenQualityReport(
        rows=fetch_count(connection, f"SELECT count(*) FROM {table}"),
        teams=fetch_count(connection, f"SELECT count(DISTINCT team_id) FROM {table}"),
        duplicate_grain_rows=_duplicate_grain_rows(connection, table, "team_id"),
        first_game_with_season_fip=_first_row_with_value(
            connection, table, "bp_fip", "team_id, season", "game_start, game_pk"
        ),
        negative_bullpen_innings=fetch_count(
            connection, f"SELECT count(*) FROM {table} WHERE bp_ip_std < 0"
        ),
        bullpen_fip_out_of_range=fetch_count(
            connection, f"SELECT count(*) FROM {table} WHERE bp_fip < 0.0 OR bp_fip > 13.0"
        ),
    )


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------
def build(tables: tuple[TableChoice, ...] = ("batter", "pitcher", "bullpen")) -> None:
    """Build the requested tables and enforce their data-quality gates."""
    with connect() as connection:
        logger.info("Player feature tables")
        if "batter" in tables:
            build_batter_game_stats(connection)
            _enforce(
                connection,
                "gold.batter_game_stats",
                batter_quality_report(connection),
                BATTER_ZERO_CHECKS,
            )
        if "pitcher" in tables:
            build_pitcher_game_stats(connection)
            _enforce(
                connection,
                "gold.pitcher_game_stats",
                pitcher_quality_report(connection),
                PITCHER_ZERO_CHECKS,
            )
        if "bullpen" in tables:
            build_bullpen_game_stats(connection)
            _enforce(
                connection,
                "gold.bullpen_game_stats",
                bullpen_quality_report(connection),
                BULLPEN_ZERO_CHECKS,
            )


def _enforce(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    report: BaseModel,
    zero_checks: tuple[str, ...],
) -> None:
    logger.info("  dq(%s): %s", table, report.model_dump())
    rules: list[QualityRule] = zero_rules(report, zero_checks)
    enforce_quality_rules(connection, table, rules)


def main(argv: list[str] | None = None) -> int:
    """Build the batter, pitcher and bullpen form tables.

    ``--table`` builds one of them; ``--check`` prints their gates (read-only).
    """
    parser = argparse.ArgumentParser(description="Build player and bullpen feature tables")
    parser.add_argument("--table", choices=["batter", "pitcher", "bullpen", "all"], default="all")
    parser.add_argument("--check", action="store_true", help="data-quality report, no writes")
    arguments = parser.parse_args(argv)
    if arguments.check:
        with connect(read_only=True) as connection:
            print("batter: ", batter_quality_report(connection).model_dump())
            print("pitcher:", pitcher_quality_report(connection).model_dump())
            print("bullpen:", bullpen_quality_report(connection).model_dump())
        return 0
    chosen: tuple[TableChoice, ...] = (
        ("batter", "pitcher", "bullpen") if arguments.table == "all" else (arguments.table,)
    )
    build(chosen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
