"""Same-hand and opposite-hand splits, and which players handedness matters to.

The existing platoon inputs key every split by the pitcher's hand only and shrink a hitter's
split toward his overall rate, as if there were no platoon gap. This module labels each plate
appearance *same hand* or *opposite hand*, shrinks each player's split difference toward his
hand group's league gap over his whole career, and sorts hitters and starters into groups:

==============================  ====================================================
Table                           Grain and content
==============================  ====================================================
``gold.platoon_game_splits``    one row per (game, player, role, own side, opponent's
                                hand): plate appearances and expected wOBA (the
                                game's own facts, never a model input)
``gold.platoon_player_game``    one row per (game, lineup hitter or listed starter):
                                his hand, splits and group, from earlier games only
``gold.platoon_game``           one row per (game, batting side): the lineup against
                                the opposing starter
==============================  ====================================================

Definitions
-----------
*Plate appearance.* A pitch with ``woba_denom > 0``. Its value is the expected wOBA:
the Statcast estimate on a ball in play that has one, otherwise ``woba_value``.

*Hand, as of a game* (earlier plate appearances only). A hitter is a switch hitter (``S``)
when he batted from each side in at least :attr:`PlatoonSettings.switch_min_share` of his
earlier plate appearances and :attr:`PlatoonSettings.switch_min_pa` times; otherwise his more
common side. A pitcher's hand is the one he threw with more often. No earlier plate appearance:
unknown (NULL).

*Same and opposite.* Against an opponent of the same hand, or of the other hand. A switch
hitter bats opposite to almost every pitcher, so for him "opposite" means against right-handers
and "same" against left-handers, the split he does have.

*Split difference.* ``D = xwOBA vs opposite - xwOBA vs same`` over the earlier plate
appearances. For a hitter, positive is the usual platoon advantage; for a pitcher (expected wOBA
*allowed*), positive means he is better against same-handed hitters.

*Shrinkage.* ``D_eb = (h * D + k * G) / (h + k)`` where ``h`` is the harmonic mean of the two
split plate-appearance counts, and ``G`` and ``k`` are the hand group's league gap and
stabilization constant (:data:`PLATOON_CONSTANTS`). ``k = 2 * var / cov``: the per-plate-
appearance variance of expected wOBA over the variance of true split skill, the latter the
covariance of players' split differences in consecutive seasons (both seasons ``h >= 100``).
Fitted on seasons up to :data:`~src.core.lightgbm_params.GRADER_LAST_TRAINING_SEASON` and
frozen, like the graders (``--fit`` recomputes them).

*Level and split rates.* The player's overall expected wOBA over his career, shrunk toward the
previous season's league wOBA with the usual stabilization point. With ``p_same`` and ``p_opp``
his career shares of same- and opposite-hand plate appearances, ``x_opp = level + p_same * D_eb``
and ``x_same = level - p_opp * D_eb`` (so the shares average back to the level).

*Groups* (margin :attr:`PlatoonSettings.group_margin`). A hitter is ``neutral`` when
``|D_eb| < margin``, ``platoon`` when ``D_eb >= margin`` and ``reverse`` when ``D_eb <= -margin``.
A starter is ``neutral``, ``standard`` (better against same-handed hitters) or ``reverse``,
also given by side (``better_vs`` is ``R`` or ``L``).

Leakage: every value for a game comes from games that started earlier (ordered by first pitch,
then ``game_pk``). Only :data:`PLATOON_CONSTANTS` are fitted, on the frozen seasons.

CLI
---
    python -m src.players.platoon_splits            # build the three tables and run the gates
    python -m src.players.platoon_splits --report   # print the gates (read-only)
    python -m src.players.platoon_splits --fit      # refit the frozen constants (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.functions import SLOT_PA_WEIGHTS
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.core.sql_helpers import (
    ALL_COUNTED,
    COUNTED_FILTER,
    SqlText,
    fetch_count,
    fetch_optional_float,
    table_exists,
)
from src.players.player_features import PRIORS, league_constants_cte
from src.statcast.coverage import PITCHES_FIRST_SEASON
from src.warehouse.finished_later import counted_condition
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
    zero_rules,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/players/platoon_splits.py",
    "src/players/player_features.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/core/lightgbm_params.py",
    "src/players/batter_rates.py",
    "src/core/functions.py",
    "src/statcast/statcast_sql.py",
    "src/statcast/coverage.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.players.platoon_splits"
SPLITS_TABLE: Final[str] = "gold.platoon_game_splits"
PLAYER_TABLE: Final[str] = "gold.platoon_player_game"
GAME_TABLE: Final[str] = "gold.platoon_game"

HandGroup = Literal["RHB", "LHB", "SHB", "RHP", "LHP"]


class HandConstants(BaseModel):
    """A hand group's league split gap and its stabilization constant."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    gap: float
    """League expected wOBA vs opposite minus vs same, plate-appearance weighted."""
    stabilization: float
    """``k``: harmonic-mean plate appearances of the player's own split worth half the weight."""


PLATOON_CONSTANTS: Final[dict[HandGroup, HandConstants]] = {
    "RHB": HandConstants(gap=0.0182, stabilization=15541.0),
    "LHB": HandConstants(gap=0.0343, stabilization=1760.0),
    "SHB": HandConstants(gap=0.0088, stabilization=491.0),
    "RHP": HandConstants(gap=0.0154, stabilization=763.0),
    "LHP": HandConstants(gap=0.0293, stabilization=440.0),
}
"""Fitted on 2016-2021 (2020 excluded) on 2026-10-19 and frozen (``--fit`` recomputes them).
Right-handed hitters' true split skill barely varies (year-to-year covariance near zero), so
their splits stay near the league gap: the known result that right-handed hitters' platoon
splits are mostly noise."""


class PlatoonSettings(BaseModel):
    """The switch-hitter rule, the group margin and the level prior."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    switch_min_share: float = 0.10
    """Share of earlier plate appearances needed from each side to be a switch hitter."""
    switch_min_pa: int = 20
    """Earlier plate appearances needed from each side to be a switch hitter."""
    group_margin: float = 0.015
    """Shrunk split difference (expected wOBA) separating neutral from platoon and reverse."""
    level_prior_pa: int = PRIORS.xwoba_stabilization_pa
    """Plate appearances of league-average results mixed into the overall level."""
    fit_last_season: int = GRADER_LAST_TRAINING_SEASON
    """:data:`PLATOON_CONSTANTS` are fitted on seasons up to this one."""
    fit_min_harmonic_pa: int = 100
    """Both seasons of a consecutive-season pair need this harmonic-mean split size in the fit."""


SETTINGS: Final[PlatoonSettings] = PlatoonSettings()

ADVANTAGE_COLUMNS: Final[tuple[str, ...]] = ("pl_adv_hitters", "pl_adv_share")
PROJECTION_COLUMNS: Final[tuple[str, ...]] = (
    "pl_hitter_xwoba_vs_sp",
    "pl_sp_xwoba_vs_lineup",
    "pl_matchup_xwoba",
)
GROUP_COLUMNS: Final[tuple[str, ...]] = (
    "pl_platoon_adv",
    "pl_platoon_no_adv",
    "pl_neutral",
    "pl_reverse_adv",
    "pl_reverse_no_adv",
    "pl_sp_neutral",
    "pl_sp_standard",
    "pl_sp_reverse",
    "pl_sp_standard_x_same",
    "pl_sp_reverse_x_same",
)
SIDE_COLUMNS: Final[tuple[str, ...]] = (*ADVANTAGE_COLUMNS, *PROJECTION_COLUMNS, *GROUP_COLUMNS)
"""The pre-game columns of :data:`GAME_TABLE`, one value per batting side per game: the side's
lineup against the opposing starter, so higher is better for the batting side throughout."""


def difference_columns(columns: tuple[str, ...]) -> tuple[str, ...]:
    """The home-minus-away names of side ``columns``: what a model reads."""
    return tuple(f"{column}_diff" for column in columns)


SHARE_BY_SIDE_COLUMNS: Final[tuple[str, ...]] = ("home_pl_adv_share", "away_pl_adv_share")
"""Each lineup's share of hitters with the platoon advantage, home and away, as two columns. Each
starter's share of same-handed hitters is one minus the share of the lineup facing him, so these
two also carry the starters' side of the matchup."""
MODEL_COLUMNS: Final[tuple[str, ...]] = (*difference_columns(SIDE_COLUMNS), *SHARE_BY_SIDE_COLUMNS)
"""Every column a model may read from :data:`GAME_TABLE` (see :func:`game_features_sql`)."""


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
EXPECTED_WOBA: Final[SqlText] = (
    "CAST(CASE WHEN type = 'X' AND estimated_woba_using_speedangle IS NOT NULL "
    "THEN estimated_woba_using_speedangle ELSE woba_value END AS DECIMAL(18, 9))"
)
"""A plate appearance's expected wOBA, as an exact decimal so sums never depend on thread order."""


def splits_sql() -> SqlText:
    """SELECT for :data:`SPLITS_TABLE`: plate appearances by own side and opponent's hand.

    ``own_side`` is the side the player batted on (hitters) or threw with (pitchers);
    ``opponent_hand`` is the pitcher's or the hitter's.
    """
    return f"""
        WITH pa AS (
            SELECT game_pk, batter, pitcher, stand, p_throws, {EXPECTED_WOBA} AS x
            FROM silver.pitches
            WHERE woba_denom > 0
        )
        SELECT game_pk, batter AS player_id, 'batter' AS role, stand AS own_side,
               p_throws AS opponent_hand, count(*) AS pa, sum(x) AS xwoba_num
        FROM pa GROUP BY game_pk, batter, stand, p_throws
        UNION ALL
        SELECT game_pk, pitcher, 'pitcher', p_throws, stand, count(*), sum(x)
        FROM pa GROUP BY game_pk, pitcher, p_throws, stand
        ORDER BY game_pk, player_id, role, own_side, opponent_hand
    """


def game_order_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """Every game with its place in first-pitch order (``game_start``, then ``game_pk``).

    ``counted`` (a condition on ``game_pk``) marks the games that count toward histories.
    """
    return f"""
        SELECT game_pk, CAST(season AS SMALLINT) AS season, local_date AS game_date,
               game_date AS game_start, {counted} AS counted,
               row_number() OVER (ORDER BY game_date, game_pk) AS game_seq
        FROM silver.games
    """


def targets_sql() -> SqlText:
    """The players a game needs: its two lineups' hitters and its two listed starters."""
    return """
        SELECT game_pk, mlbam_id AS player_id, 'batter' AS role, is_home, batting_order
        FROM silver.lineup_actual
        UNION ALL
        SELECT game_pk, "homeSP_ID", 'pitcher', TRUE, NULL FROM silver.game_boxscore
        WHERE "homeSP_ID" IS NOT NULL
        UNION ALL
        SELECT game_pk, "awaySP_ID", 'pitcher', FALSE, NULL FROM silver.game_boxscore
        WHERE "awaySP_ID" IS NOT NULL
    """


def _constant_case(role_hand: str, field: Literal["gap", "stabilization"]) -> SqlText:
    branches = " ".join(
        f"WHEN '{group}' THEN {getattr(constants, field)}"
        for group, constants in PLATOON_CONSTANTS.items()
    )
    return f"CASE {role_hand} {branches} END"


def player_sql(settings: PlatoonSettings = SETTINGS, counted: SqlText = ALL_COUNTED) -> SqlText:
    """SELECT for :data:`PLAYER_TABLE`: each target's career through his previous game.

    ``last_seq`` is the place of the latest game counted, always before the row's own game.
    """
    share, minimum = settings.switch_min_share, settings.switch_min_pa
    prior = settings.level_prior_pa
    league = f"coalesce(lg.lg_woba, {PRIORS.fallback_league_woba})"
    margin = settings.group_margin
    return f"""
        WITH {league_constants_cte()},
        games AS ({game_order_sql(counted)}),
        per_game AS (   -- one row per (game, player, role)
            SELECT s.player_id, s.role, g.game_seq, g.counted,
                   sum(s.pa) FILTER (WHERE s.own_side = 'L') AS own_l,
                   sum(s.pa) FILTER (WHERE s.own_side = 'R') AS own_r,
                   sum(s.pa) FILTER (WHERE s.opponent_hand = 'L') AS vs_l,
                   sum(s.pa) FILTER (WHERE s.opponent_hand = 'R') AS vs_r,
                   sum(s.xwoba_num) FILTER (WHERE s.opponent_hand = 'L') AS x_vs_l,
                   sum(s.xwoba_num) FILTER (WHERE s.opponent_hand = 'R') AS x_vs_r
            FROM {SPLITS_TABLE} s JOIN games g USING (game_pk)
            GROUP BY s.player_id, s.role, g.game_seq, g.counted
        ),
        career AS (   -- running totals through each of his games
            SELECT player_id, role, game_seq AS last_seq,
                   sum(coalesce(own_l, 0)) {COUNTED_FILTER} OVER w AS own_l,
                   sum(coalesce(own_r, 0)) {COUNTED_FILTER} OVER w AS own_r,
                   sum(coalesce(vs_l, 0)) {COUNTED_FILTER} OVER w AS vs_l,
                   sum(coalesce(vs_r, 0)) {COUNTED_FILTER} OVER w AS vs_r,
                   sum(coalesce(x_vs_l, 0)) {COUNTED_FILTER} OVER w AS x_vs_l,
                   sum(coalesce(x_vs_r, 0)) {COUNTED_FILTER} OVER w AS x_vs_r
            FROM per_game
            WINDOW w AS (
                PARTITION BY player_id, role ORDER BY game_seq
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            )
        ),
        targets AS (
            SELECT t.*, g.season, g.game_date, g.game_start, g.game_seq
            FROM ({targets_sql()}) t JOIN games g USING (game_pk)
        ),
        as_of AS (   -- the latest running total from a game that started earlier
            SELECT t.*, c.last_seq,
                   coalesce(c.own_l, 0) AS own_l, coalesce(c.own_r, 0) AS own_r,
                   coalesce(c.vs_l, 0) AS vs_l, coalesce(c.vs_r, 0) AS vs_r,
                   CAST(coalesce(c.x_vs_l, 0) AS DOUBLE) AS x_vs_l,
                   CAST(coalesce(c.x_vs_r, 0) AS DOUBLE) AS x_vs_r
            FROM targets t
            ASOF LEFT JOIN career c
              ON c.player_id = t.player_id AND c.role = t.role AND t.game_seq > c.last_seq
        ),
        handed AS (
            SELECT *,
                   CASE WHEN own_l + own_r = 0 THEN NULL
                        WHEN role = 'batter' AND least(own_l, own_r) >= {minimum}
                             AND least(own_l, own_r) >= {share} * (own_l + own_r) THEN 'S'
                        WHEN own_r >= own_l THEN 'R' ELSE 'L' END AS hand
            FROM as_of
        ),
        sided AS (   -- same and opposite; a switch hitter's "same" is against left-handers
            SELECT *,
                   CASE WHEN hand IN ('L', 'S') THEN vs_l ELSE vs_r END AS pa_same,
                   CASE WHEN hand IN ('L', 'S') THEN vs_r ELSE vs_l END AS pa_opp,
                   CASE WHEN hand IN ('L', 'S') THEN x_vs_l ELSE x_vs_r END AS x_same_num,
                   CASE WHEN hand IN ('L', 'S') THEN x_vs_r ELSE x_vs_l END AS x_opp_num,
                   CASE WHEN hand IS NULL THEN NULL
                        ELSE hand || CASE WHEN role = 'batter' THEN 'HB' ELSE 'HP' END
                   END AS hand_group
            FROM handed
        ),
        raw AS (
            SELECT *,
                   CASE WHEN pa_same > 0 AND pa_opp > 0
                        THEN x_opp_num / pa_opp - x_same_num / pa_same END AS split_raw,
                   CASE WHEN pa_same > 0 AND pa_opp > 0
                        THEN 2.0 / (1.0 / pa_same + 1.0 / pa_opp) ELSE 0.0 END AS split_pa,
                   {_constant_case("hand_group", "gap")} AS league_gap,
                   {_constant_case("hand_group", "stabilization")} AS split_k
            FROM sided
        ),
        shrunk AS (
            SELECT r.*,
                   (r.split_pa * coalesce(r.split_raw, 0) + r.split_k * r.league_gap)
                       / (r.split_pa + r.split_k) AS split_eb,
                   ((r.x_same_num + r.x_opp_num) + {prior} * {league})
                       / ((r.pa_same + r.pa_opp) + {prior}) AS level_eb,
                   {league} AS league_woba
            FROM raw r
            LEFT JOIN lg ON lg.season = r.season - 1   -- the last completed season
        )
        SELECT game_pk, player_id, role, is_home, batting_order, season, game_date,
               game_start, game_seq, last_seq, hand, hand_group, pa_same, pa_opp,
               CASE WHEN pa_same > 0 THEN x_same_num / pa_same END AS xwoba_same_raw,
               CASE WHEN pa_opp > 0 THEN x_opp_num / pa_opp END AS xwoba_opp_raw,
               split_raw, split_pa, league_gap, split_k,
               CASE WHEN hand IS NOT NULL THEN split_eb END AS split_eb,
               CASE WHEN hand IS NOT NULL THEN level_eb END AS level_eb,
               CASE WHEN hand IS NOT NULL
                    THEN level_eb + pa_same / (pa_same + pa_opp) * split_eb END AS xwoba_opp_eb,
               CASE WHEN hand IS NOT NULL
                    THEN level_eb - pa_opp / (pa_same + pa_opp) * split_eb END AS xwoba_same_eb,
               league_woba,
               CASE WHEN hand IS NULL THEN NULL
                    WHEN abs(split_eb) < {margin} THEN 'neutral'
                    WHEN split_eb > 0 THEN CASE WHEN role = 'batter' THEN 'platoon'
                                                ELSE 'standard' END
                    ELSE 'reverse' END AS platoon_group,
               CASE WHEN role <> 'pitcher' OR hand IS NULL OR abs(split_eb) < {margin}
                    THEN NULL
                    WHEN split_eb > 0 THEN hand
                    ELSE CASE hand WHEN 'R' THEN 'L' ELSE 'R' END END AS better_vs
        FROM shrunk
        ORDER BY game_seq, role, is_home, batting_order, player_id
    """


def side_sql() -> SqlText:
    """SELECT for :data:`GAME_TABLE`: each batting side's nine against the opposing starter.

    A hitter with the opposite hand to the starter, or a switch hitter, has the platoon
    advantage. Lineup averages weight slots by their usual plate appearances
    (:data:`~src.core.functions.SLOT_PA_WEIGHTS`) over the hitters whose hand is known.
    Everything that needs the starter's hand is NULL when it is unknown.
    """
    weights = ", ".join(f"({slot}, {weight})" for slot, weight in SLOT_PA_WEIGHTS.items())
    known = "h.hand IS NOT NULL AND sp.hand IS NOT NULL"

    def mean(value: str) -> str:
        return (
            f"sum(w.w * ({value}) ORDER BY h.batting_order) FILTER (WHERE {known}) "
            f"/ nullif(sum(w.w) FILTER (WHERE {known}), 0)"
        )

    def count(condition: str) -> str:
        return f"count(*) FILTER (WHERE {known} AND {condition})"

    # the hitter's split against tonight's starter, and the starter's against him
    hitter_x = (
        "CASE WHEN h.hand = 'S' THEN CASE sp.hand WHEN 'R' THEN h.xwoba_opp_eb "
        "ELSE h.xwoba_same_eb END "
        "WHEN h.hand <> sp.hand THEN h.xwoba_opp_eb ELSE h.xwoba_same_eb END"
    )
    sp_x = (
        "CASE WHEN h.hand = 'S' OR h.hand <> sp.hand THEN sp.xwoba_opp_eb ELSE sp.xwoba_same_eb END"
    )
    advantage = "(h.hand = 'S' OR h.hand <> sp.hand)"
    same_share = f"{count('NOT ' + advantage)}::DOUBLE / nullif({count('TRUE')}, 0)"
    sp_group = "max(sp.platoon_group)"
    return f"""
        WITH slot_w(batting_order, w) AS (VALUES {weights}),
        hitters AS (SELECT * FROM {PLAYER_TABLE} WHERE role = 'batter'),
        starters AS (SELECT * FROM {PLAYER_TABLE} WHERE role = 'pitcher'),
        sides AS (
            SELECT DISTINCT game_pk, is_home, season, game_date, game_start, game_seq
            FROM hitters
        )
        SELECT s.game_pk, s.is_home, s.season, s.game_date, s.game_start, s.game_seq,
               max(sp.player_id) AS opposing_starter, max(sp.hand) AS opposing_starter_hand,
               count(h.player_id) AS hitters,
               count(*) FILTER (WHERE h.hand IS NULL) AS pl_unknown_hitters,
               CASE WHEN max(sp.hand) IS NOT NULL THEN {count(advantage)} END AS pl_adv_hitters,
               CASE WHEN max(sp.hand) IS NOT NULL THEN {count("NOT " + advantage)} END
                   AS pl_same_hitters,
               {count(advantage)}::DOUBLE / nullif({count("TRUE")}, 0) AS pl_adv_share,
               {mean(hitter_x)} AS pl_hitter_xwoba_vs_sp,
               {mean(sp_x)} AS pl_sp_xwoba_vs_lineup,
               {mean(f"{hitter_x} + {sp_x} - h.league_woba")} AS pl_matchup_xwoba,
               CASE WHEN max(sp.hand) IS NOT NULL
                    THEN {count(f"h.platoon_group = 'platoon' AND {advantage}")} END
                   AS pl_platoon_adv,
               CASE WHEN max(sp.hand) IS NOT NULL
                    THEN {count(f"h.platoon_group = 'platoon' AND NOT {advantage}")} END
                   AS pl_platoon_no_adv,
               count(*) FILTER (WHERE h.platoon_group = 'neutral') AS pl_neutral,
               CASE WHEN max(sp.hand) IS NOT NULL
                    THEN {count(f"h.platoon_group = 'reverse' AND {advantage}")} END
                   AS pl_reverse_adv,
               CASE WHEN max(sp.hand) IS NOT NULL
                    THEN {count(f"h.platoon_group = 'reverse' AND NOT {advantage}")} END
                   AS pl_reverse_no_adv,
               CAST({sp_group} = 'neutral' AS INTEGER) AS pl_sp_neutral,
               CAST({sp_group} = 'standard' AS INTEGER) AS pl_sp_standard,
               CAST({sp_group} = 'reverse' AS INTEGER) AS pl_sp_reverse,
               CAST({sp_group} = 'standard' AS INTEGER) * ({same_share}) AS pl_sp_standard_x_same,
               CAST({sp_group} = 'reverse' AS INTEGER) * ({same_share}) AS pl_sp_reverse_x_same
        FROM sides s
        LEFT JOIN hitters h ON h.game_pk = s.game_pk AND h.is_home = s.is_home
        LEFT JOIN slot_w w ON w.batting_order = h.batting_order
        LEFT JOIN starters sp ON sp.game_pk = s.game_pk AND sp.is_home <> s.is_home
        GROUP BY s.game_pk, s.is_home, s.season, s.game_date, s.game_start, s.game_seq
        ORDER BY s.game_seq, s.is_home
    """


def game_features_sql() -> SqlText:
    """One row per game: each side column for both sides and home minus away."""
    sides = ", ".join(
        f"h.{column} AS home_{column}, a.{column} AS away_{column}, "
        f"h.{column} - a.{column} AS {column}_diff"
        for column in SIDE_COLUMNS
    )
    return f"""
        SELECT h.game_pk, {sides}
        FROM {GAME_TABLE} h
        JOIN {GAME_TABLE} a ON a.game_pk = h.game_pk AND NOT a.is_home
        WHERE h.is_home
        ORDER BY h.game_pk
    """


def load_game_features(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame | None:
    """The game-level columns, or ``None`` when :data:`GAME_TABLE` is not built."""
    if not table_exists(connection, "gold", GAME_TABLE.split(".")[1]):
        return None
    return connection.execute(game_features_sql()).df()


def fit_sql(settings: PlatoonSettings = SETTINGS) -> SqlText:
    """SELECT refitting :data:`PLATOON_CONSTANTS` on the frozen seasons (one row per group).

    A player's hand here is the one over all the fit seasons; the gap and the variance are
    pooled over plate appearances; the covariance pairs the same player's split differences in
    consecutive seasons (``season`` and ``season + 1``), each with harmonic-mean split size at
    least :attr:`PlatoonSettings.fit_min_harmonic_pa`.
    """
    share, minimum = settings.switch_min_share, settings.switch_min_pa
    return f"""
        WITH pa AS (
            SELECT p.batter, p.pitcher, p.stand, p.p_throws, g.season,
                   CAST({EXPECTED_WOBA} AS DOUBLE) AS x
            FROM silver.pitches p JOIN silver.games g USING (game_pk)
            WHERE p.woba_denom > 0 AND g.season <= {settings.fit_last_season}
        ),
        rows AS (
            SELECT batter AS player_id, 'batter' AS role, stand AS own_side,
                   p_throws AS opponent_hand, season, x FROM pa
            UNION ALL
            SELECT pitcher, 'pitcher', p_throws, stand, season, x FROM pa
        ),
        hands AS (
            SELECT player_id, role,
                   CASE WHEN role = 'batter'
                             AND least(count(*) FILTER (WHERE own_side = 'L'),
                                       count(*) FILTER (WHERE own_side = 'R')) >= {minimum}
                             AND least(count(*) FILTER (WHERE own_side = 'L'),
                                       count(*) FILTER (WHERE own_side = 'R'))
                                 >= {share} * count(*) THEN 'S'
                        WHEN count(*) FILTER (WHERE own_side = 'R')
                             >= count(*) FILTER (WHERE own_side = 'L') THEN 'R'
                        ELSE 'L' END
                   || CASE WHEN role = 'batter' THEN 'HB' ELSE 'HP' END AS hand_group
            FROM rows GROUP BY player_id, role
        ),
        labelled AS (
            SELECT r.*, h.hand_group,
                   CASE WHEN h.hand_group IN ('SHB') THEN r.opponent_hand = 'R'
                        ELSE r.opponent_hand <> left(h.hand_group, 1) END AS opposite
            FROM rows r JOIN hands h USING (player_id, role)
        ),
        league AS (
            SELECT hand_group,
                   avg(x) FILTER (WHERE opposite) - avg(x) FILTER (WHERE NOT opposite) AS gap,
                   (var_samp(x) FILTER (WHERE opposite)
                    + var_samp(x) FILTER (WHERE NOT opposite)) / 2 AS pa_variance
            FROM labelled GROUP BY hand_group
        ),
        seasons AS (
            SELECT player_id, role, hand_group, season,
                   avg(x) FILTER (WHERE opposite) - avg(x) FILTER (WHERE NOT opposite) AS split,
                   2.0 / (1.0 / count(*) FILTER (WHERE opposite)
                          + 1.0 / count(*) FILTER (WHERE NOT opposite)) AS split_pa
            FROM labelled GROUP BY player_id, role, hand_group, season
            HAVING count(*) FILTER (WHERE opposite) > 0 AND count(*) FILTER (WHERE NOT opposite) > 0
        ),
        pairs AS (
            SELECT a.hand_group, a.split AS first, b.split AS second
            FROM seasons a
            JOIN seasons b ON b.player_id = a.player_id AND b.role = a.role
             AND b.season = a.season + 1
            WHERE a.split_pa >= {settings.fit_min_harmonic_pa}
              AND b.split_pa >= {settings.fit_min_harmonic_pa}
        )
        SELECT l.hand_group, l.gap, l.pa_variance, count(*) AS pairs,
               avg((p.first - l.gap) * (p.second - l.gap)) AS skill_variance,
               2 * l.pa_variance / avg((p.first - l.gap) * (p.second - l.gap)) AS stabilization
        FROM league l JOIN pairs p USING (hand_group)
        GROUP BY l.hand_group, l.gap, l.pa_variance
        ORDER BY l.hand_group
    """


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def _build(table: str, depends_on: tuple[str, ...]) -> TableBuild:
    return TableBuild(
        table=table, layer="gold", sources=SOURCES, depends_on=depends_on, builder=BUILDER_COMMAND
    )


def build_tables(
    connection: duckdb.DuckDBPyConnection, settings: PlatoonSettings = SETTINGS
) -> None:
    """Materialise the three tables, in dependency order."""
    spine = ("silver.games", "silver.lineup_actual", "silver.game_boxscore")
    materialize_table(connection, _build(SPLITS_TABLE, ("silver.pitches",)), splits_sql())
    materialize_table(
        connection,
        _build(PLAYER_TABLE, (SPLITS_TABLE, *spine)),
        player_sql(settings, counted_condition(connection)),
    )
    materialize_table(connection, _build(GAME_TABLE, (PLAYER_TABLE, *spine)), side_sql())


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class PlatoonQualityReport(BaseModel):
    """Leakage and sanity checks on the three tables."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    duplicate_splits: int
    duplicate_players: int
    duplicate_sides: int
    sides_missing: int
    """Game sides of ``silver.games`` without a row in :data:`GAME_TABLE`."""
    rows_seen_in_their_own_game: int
    """Player rows whose latest counted game is not earlier than the row's own game."""
    rows_2020: int
    lineups_not_nine: int
    advantage_counts_wrong: int
    """Sides whose advantage, same-hand and unknown counts do not add up to nine."""
    group_counts_wrong: int
    """Sides whose five hitter group counts and unknown count do not add up to nine."""
    shares_out_of_range: int
    split_eb_out_of_range: int
    """Shrunk split differences outside [-0.2, 0.2]."""
    unknown_hitter_share: float | None
    unknown_starter_share: float | None
    mean_hitter_xwoba_vs_sp: float | None
    mean_sp_xwoba_vs_lineup: float | None
    neutral_hitter_share: float | None
    mean_adv_share: float | None


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_splits",
    "duplicate_players",
    "duplicate_sides",
    "sides_missing",
    "rows_seen_in_their_own_game",
    "rows_2020",
    "lineups_not_nine",
    "advantage_counts_wrong",
    "group_counts_wrong",
    "shares_out_of_range",
    "split_eb_out_of_range",
)


def quality_report(connection: duckdb.DuckDBPyConnection) -> PlatoonQualityReport:
    """Evaluate the gates on the built tables."""

    def duplicates(table: str, key: str) -> int:
        return fetch_count(connection, f"SELECT count(*) - count(DISTINCT ({key})) FROM {table}")

    def count(sql: str) -> int:
        return fetch_count(connection, sql)

    def value(sql: str) -> float | None:
        return fetch_optional_float(connection, sql)

    shares = " OR ".join(
        f"NOT ({column} BETWEEN 0 AND 1)"
        for column in ("pl_adv_share", "pl_sp_standard_x_same", "pl_sp_reverse_x_same")
    )
    groups = "pl_platoon_adv + pl_platoon_no_adv + pl_neutral + pl_reverse_adv + pl_reverse_no_adv"
    return PlatoonQualityReport(
        duplicate_splits=duplicates(
            SPLITS_TABLE, "game_pk, player_id, role, own_side, opponent_hand"
        ),
        duplicate_players=duplicates(PLAYER_TABLE, "game_pk, player_id, role, is_home"),
        duplicate_sides=duplicates(GAME_TABLE, "game_pk, is_home"),
        sides_missing=count(
            f"SELECT 2 * (SELECT count(*) FROM silver.games) - (SELECT count(*) FROM {GAME_TABLE})"
        ),
        rows_seen_in_their_own_game=count(
            f"SELECT count(*) FROM {PLAYER_TABLE} WHERE last_seq >= game_seq"
        ),
        rows_2020=count(
            f"SELECT (SELECT count(*) FROM {PLAYER_TABLE} WHERE season = 2020) "
            f"+ (SELECT count(*) FROM {GAME_TABLE} WHERE season = 2020)"
        ),
        lineups_not_nine=count(f"SELECT count(*) FROM {GAME_TABLE} WHERE hitters <> 9"),
        advantage_counts_wrong=count(
            f"SELECT count(*) FROM {GAME_TABLE} WHERE opposing_starter_hand IS NOT NULL AND "
            "pl_adv_hitters + pl_same_hitters + pl_unknown_hitters <> 9"
        ),
        group_counts_wrong=count(
            f"SELECT count(*) FROM {GAME_TABLE} WHERE opposing_starter_hand IS NOT NULL AND "
            f"{groups} + pl_unknown_hitters <> 9"
        ),
        shares_out_of_range=count(f"SELECT count(*) FROM {GAME_TABLE} WHERE {shares}"),
        split_eb_out_of_range=count(
            f"SELECT count(*) FROM {PLAYER_TABLE} WHERE NOT (split_eb BETWEEN -0.2 AND 0.2)"
        ),
        unknown_hitter_share=value(
            f"SELECT avg((hand IS NULL)::INTEGER) FROM {PLAYER_TABLE} "
            f"WHERE role = 'batter' AND season >= {PITCHES_FIRST_SEASON}"
        ),
        unknown_starter_share=value(
            f"SELECT avg((hand IS NULL)::INTEGER) FROM {PLAYER_TABLE} "
            f"WHERE role = 'pitcher' AND season >= {PITCHES_FIRST_SEASON}"
        ),
        mean_hitter_xwoba_vs_sp=value(f"SELECT avg(pl_hitter_xwoba_vs_sp) FROM {GAME_TABLE}"),
        mean_sp_xwoba_vs_lineup=value(f"SELECT avg(pl_sp_xwoba_vs_lineup) FROM {GAME_TABLE}"),
        neutral_hitter_share=value(
            f"SELECT avg((platoon_group = 'neutral')::INTEGER) FROM {PLAYER_TABLE} "
            "WHERE role = 'batter' AND hand IS NOT NULL"
        ),
        mean_adv_share=value(f"SELECT avg(pl_adv_share) FROM {GAME_TABLE}"),
    )


def enforce(
    connection: duckdb.DuckDBPyConnection, report: PlatoonQualityReport, persist: bool = True
) -> None:
    """Fail unless ``report`` passes every gate.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        *zero_rules(report, QUALITY_ZERO_CHECKS),
        range_rule("unknown_hitter_share", report.unknown_hitter_share, 0.0, 0.05),
        range_rule("unknown_starter_share", report.unknown_starter_share, 0.0, 0.08),
        range_rule("mean_hitter_xwoba_vs_sp", report.mean_hitter_xwoba_vs_sp, 0.28, 0.36),
        range_rule("mean_sp_xwoba_vs_lineup", report.mean_sp_xwoba_vs_lineup, 0.28, 0.36),
        range_rule("neutral_hitter_share", report.neutral_hitter_share, 0.0, 0.6),
        range_rule("mean_adv_share", report.mean_adv_share, 0.35, 0.75),
    ]
    enforce_quality_rules(connection, GAME_TABLE, rules, persist=persist)


def build() -> None:
    """Build the three tables and enforce their gates."""
    with connect() as connection:
        logger.info("Platoon splits")
        build_tables(connection)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the three platoon tables and enforce their gates.

    ``--report`` only prints the gates and ``--fit`` the refitted constants (both read-only).
    """
    parser = argparse.ArgumentParser(description="Same- and opposite-hand splits")
    parser.add_argument("--report", action="store_true", help="print the gates")
    parser.add_argument("--fit", action="store_true", help="refit the frozen constants")
    arguments = parser.parse_args(argv)
    if not (arguments.report or arguments.fit):
        build()
        return 0
    with connect(read_only=True) as connection:
        if arguments.fit:
            print(connection.execute(fit_sql()).df().to_string(index=False))
        if arguments.report:
            report = quality_report(connection)
            print(report.model_dump())
            enforce(connection, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
