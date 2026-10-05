"""Lineup pipeline — who actually started, and the model-ready lineup features.

``silver.lineup_actual``
    One row per (game, side, batting slot) with the batter resolved to an MLBAM id via
    ``silver.player_xwalk``: exactly 9 slots per side. ``fielding_pos`` 1 = pitcher
    batting (NL, pre-2022), 10 = DH. This is the spine every per-hitter feature hangs
    off and the ground truth a pre-game lineup predictor would be scored against.

``platinum.lineup_features``
    One row per game: slot-weighted lineup wOBA/xwOBA, lineup shape, the platoon-aware
    projection against the opposing starter's hand, starter and bullpen blocks, and
    home-minus-away differences. Views ``platinum.training_set_lineup`` and
    ``platinum.inference_set_lineup`` LEFT JOIN it onto the team model's inputs.

Sources: ``bronze.retro_lineups`` (Retrosheet starting lineups, the only actual-lineup
source for 2016-2024) → ``game_pk`` via ``silver.game_crosswalk`` → ``mlbam_id`` via
``silver.player_xwalk``. The builder materialises whatever the crosswalks currently
resolve, so a crosswalk backfill needs no code change. A modern (2025+) MLB Stats API
lineup source would be unioned in with ``source = 'mlb_api'``.

CLI
---
    python -m src.lineup_pipeline                  # silver.lineup_actual + platinum.lineup_features
    python -m src.lineup_pipeline --no-features    # silver.lineup_actual only
    python -m src.lineup_pipeline --features-only  # platinum.lineup_features only
    python -m src.lineup_pipeline --check          # DQ and coverage report, no writes
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict

from src.config import get_logger
from src.functions import LEAGUE_WOBA_PRIOR, SLOT_PA_WEIGHTS
from src.sql_helpers import SqlText, count_rows, fetch_count, table_exists
from src.warehouse import connect
from src.warehouse_meta import (
    QualityRule,
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    record_build,
    zero_rules,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = ("src/lineup_pipeline.py", "src/functions.py")
BUILDER_COMMAND: Final[str] = "python -m src.lineup_pipeline"

STARTER_STAT_COLUMNS: Final[tuple[str, ...]] = (
    "fip_std",
    "xfip_std",
    "k_pct_std",
    "bb_pct_std",
    "hr9_std",
    "whip_std",
    "csw_pct_std",
    "gb_pct_std",
    "xwoba_allowed_eb",
    "xwoba_allowed_vs_L",
    "xwoba_allowed_vs_R",
    "ip_std",
    "days_rest",
)
"""``gold.pitcher_game_stats`` columns carried into the ``home_SP_``/``away_SP_`` blocks."""

BULLPEN_STAT_COLUMNS: Final[tuple[str, ...]] = (
    "bp_fip",
    "bp_kbb_pct",
    "bp_hr9",
    "bp_whip",
    "bp_fip_r30",
)
"""``gold.bullpen_game_stats`` relief-corps columns (published as differences only)."""

LINEUP_DIFFERENCE_FEATURES: Final[tuple[str, ...]] = (
    "lineup_woba",
    "lineup_xwoba",
    "lineup_top3_woba",
    "lineup_bot3_woba",
    "n_thin",
)
"""Lineup aggregates that get a ``{feature}_diff`` column.

``lineup_woba_vs_sp`` is excluded because its difference ships as ``net_matchup_woba``.
"""

LINEUP_WOBA_RANGE: Final[tuple[float, float]] = (0.2, 0.45)
"""Plausible bounds for a projected lineup wOBA."""


# ---------------------------------------------------------------------------
# silver.lineup_actual
# ---------------------------------------------------------------------------
LINEUP_ACTUAL_DDL: Final[SqlText] = """
    CREATE OR REPLACE TABLE silver.lineup_actual (
        game_pk       BIGINT,
        game_date     DATE,
        season        SMALLINT,
        team_side     VARCHAR,      -- 'home' | 'away'
        is_home       BOOLEAN,
        team_code     VARCHAR,      -- Retrosheet team code
        batting_order TINYINT,      -- 1..9
        mlbam_id      BIGINT,
        retro_id      VARCHAR,
        player_name   VARCHAR,
        fielding_pos  TINYINT,      -- 1=P (batting), 2..9 field, 10=DH
        source        VARCHAR,      -- 'retrosheet' | 'mlb_api'
        PRIMARY KEY (game_pk, team_side, batting_order)
    )"""


def lineup_actual_sql() -> SqlText:
    """SELECT of every fully resolved starter, restricted to clean nine-versus-nine games.

    A game survives only if both sides have exactly nine resolved rows with distinct
    slots and players, so a partial or garbled lineup never reaches the feature layer.
    Dropped games show up in :func:`coverage_report`.
    """
    return """
        WITH resolved AS (
            SELECT g.game_pk, g.local_date AS game_date, CAST(g.season AS SMALLINT) AS season,
                   l.team_side, (l.team_side = 'home') AS is_home, l.team_code,
                   CAST(l.batting_order AS TINYINT) AS batting_order,
                   x.mlbam_id, l.player_id AS retro_id, l.player_name,
                   CAST(l.fielding_position AS TINYINT) AS fielding_pos,
                   'retrosheet' AS source
            FROM bronze.retro_lineups l
            JOIN silver.game_crosswalk cw
              ON l.retrosheet_game_id = cw.retrosheet_game_id
             AND cw.mlb_gamepk IS NOT NULL
            JOIN silver.games g ON g.game_pk = cw.mlb_gamepk
            JOIN silver.player_xwalk x ON l.player_id = x.retro_id
        ),
        complete_games AS (
            SELECT game_pk
            FROM (
                SELECT game_pk, team_side,
                       count(*) AS n,
                       count(DISTINCT batting_order) AS n_slots,
                       count(DISTINCT mlbam_id)       AS n_players
                FROM resolved GROUP BY game_pk, team_side
            )
            GROUP BY game_pk
            HAVING count(*) = 2
               AND min(n) = 9 AND max(n) = 9
               AND min(n_slots) = 9
               AND min(n_players) = 9
        )
        SELECT r.* FROM resolved r
        JOIN complete_games cg USING (game_pk)
        ORDER BY game_pk, team_side, batting_order
    """


def build_lineup_actual(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``silver.lineup_actual`` (with its primary key) and return its row count."""
    started_at = time.time()
    connection.execute("CREATE SCHEMA IF NOT EXISTS silver")
    connection.execute(LINEUP_ACTUAL_DDL)
    connection.execute(f"INSERT INTO silver.lineup_actual {lineup_actual_sql()}")
    build = TableBuild(
        table="silver.lineup_actual",
        layer="silver",
        sources=SOURCES,
        depends_on=(
            "bronze.retro_lineups",
            "silver.game_crosswalk",
            "silver.games",
            "silver.player_xwalk",
        ),
        builder=f"{BUILDER_COMMAND} --no-features",
    )
    row_count = record_build(connection, build)
    logger.info(
        "  silver.lineup_actual     %10s rows  (%.1fs)", f"{row_count:,}", time.time() - started_at
    )
    return row_count


# ---------------------------------------------------------------------------
# platinum.lineup_features
# ---------------------------------------------------------------------------
def _home_away_pivot_sql(source_expression: str, output_name: str, side_flag: str) -> SqlText:
    """``home_<name>``/``away_<name>`` columns pivoted from per-(game, side) rows."""
    return (
        f"max(CASE WHEN {side_flag} THEN {source_expression} END) AS home_{output_name}, "
        f"max(CASE WHEN NOT {side_flag} THEN {source_expression} END) AS away_{output_name}"
    )


def _starter_pivot_sql() -> SqlText:
    """``home_SP_*``/``away_SP_*`` columns from the per-(game, side) starter rows."""
    return ",\n                   ".join(
        _home_away_pivot_sql(f"p.{column}", f"SP_{column}", "p.is_home")
        for column in STARTER_STAT_COLUMNS
    )


def _bullpen_pivot_sql() -> SqlText:
    """``home_*``/``away_*`` bullpen columns from the per-(game, side) team rows."""
    return ",\n                   ".join(
        _home_away_pivot_sql(f"b.{column}", column, "b.is_home") for column in BULLPEN_STAT_COLUMNS
    )


def _difference_columns_sql() -> SqlText:
    """``home_X - away_X AS X_diff`` for every paired feature, qualified by its CTE."""
    paired_features = [
        *(("lp", feature) for feature in LINEUP_DIFFERENCE_FEATURES),
        *(("sp", f"SP_{column}") for column in STARTER_STAT_COLUMNS),
        *(("bp", column) for column in BULLPEN_STAT_COLUMNS),
    ]
    return ",\n               ".join(
        f"round({alias}.home_{feature} - {alias}.away_{feature}, 4) AS {feature}_diff"
        for alias, feature in paired_features
    )


def lineup_features_sql() -> SqlText:
    """SELECT for ``platinum.lineup_features``: one model-ready row per game.

    Hitters enter as order-invariant aggregates (slot-weighted lineup wOBA/xwOBA, top-3
    and bottom-3 strength, and each hitter's split against the opposing starter's hand);
    starters enter as rich individual blocks. ``net_matchup_woba`` is home offense vs the
    away starter minus away offense vs the home starter. Every input is a lag-1 gold row,
    so the output inherits the leakage guarantee. A hitter without a stats row (~0.3%)
    falls back to the league wOBA prior, so a complete game never has a NULL aggregate.
    The bullpen block is published as differences only: its absolute home/away pairs were
    collinear noise.
    """
    slot_weights = ", ".join(f"({slot}, {weight})" for slot, weight in SLOT_PA_WEIGHTS.items())
    prior = LEAGUE_WOBA_PRIOR
    side_pivots = ",\n                   ".join(
        _home_away_pivot_sql(column, column, "is_home")
        for column in (
            "lineup_woba",
            "lineup_xwoba",
            "lineup_woba_vs_sp",
            "lineup_top3_woba",
            "lineup_bot3_woba",
            "n_thin",
        )
    )
    return f"""
        WITH slot_w(batting_order, w) AS (VALUES {slot_weights}),
        -- one hand per pitcher (mode settles the lone switch-pitcher)
        sp_hand AS (
            SELECT pitcher AS mlbam_id, mode(p_throws) AS throws
            FROM silver.pitches WHERE p_throws IS NOT NULL GROUP BY pitcher
        ),
        sp AS (
            SELECT p.game_pk,
                   max(CASE WHEN p.is_home THEN h.throws END)  AS home_sp_throws,
                   max(CASE WHEN NOT p.is_home THEN h.throws END) AS away_sp_throws,
                   {_starter_pivot_sql()}
            FROM gold.pitcher_game_stats p
            LEFT JOIN sp_hand h USING (mlbam_id)
            GROUP BY p.game_pk
        ),
        bat AS (
            SELECT l.game_pk, l.team_side, l.is_home, l.batting_order, w.w,
                   COALESCE(b.woba_eb, {prior})  AS woba_eb,
                   COALESCE(b.xwoba_eb, {prior}) AS xwoba_eb,
                   CASE WHEN (l.is_home AND s.away_sp_throws='L')
                            OR (NOT l.is_home AND s.home_sp_throws='L')
                        THEN COALESCE(b.woba_vs_L_eb, b.woba_eb, {prior})
                        ELSE COALESCE(b.woba_vs_R_eb, b.woba_eb, {prior}) END AS woba_vs_sp,
                   (b.pa_std IS NULL) AS is_thin
            FROM silver.lineup_actual l
            JOIN slot_w w USING (batting_order)
            JOIN sp s USING (game_pk)
            LEFT JOIN gold.batter_game_stats b
                   ON b.mlbam_id = l.mlbam_id AND b.game_pk = l.game_pk
        ),
        side_agg AS (
            SELECT game_pk, is_home,
                   round(sum(w * woba_eb)   / sum(w), 4) AS lineup_woba,
                   round(sum(w * xwoba_eb)  / sum(w), 4) AS lineup_xwoba,
                   round(sum(w * woba_vs_sp)/ sum(w), 4) AS lineup_woba_vs_sp,
                   round(avg(woba_eb) FILTER (WHERE rk_hi <= 3), 4) AS lineup_top3_woba,
                   round(avg(woba_eb) FILTER (WHERE rk_lo <= 3), 4) AS lineup_bot3_woba,
                   count(*) FILTER (WHERE is_thin) AS n_thin
            FROM (
                SELECT *,
                       row_number() OVER (PARTITION BY game_pk, is_home ORDER BY woba_eb DESC) AS rk_hi,
                       row_number() OVER (PARTITION BY game_pk, is_home ORDER BY woba_eb ASC)  AS rk_lo
                FROM bat
            ) GROUP BY game_pk, is_home
        ),
        lineup_pivot AS (
            SELECT game_pk,
                   {side_pivots}
            FROM side_agg GROUP BY game_pk
        ),
        bp AS (
            SELECT game_pk, {_bullpen_pivot_sql()}
            FROM gold.bullpen_game_stats b GROUP BY game_pk
        )
        SELECT lp.*,
               sp.* EXCLUDE (game_pk),
               {_difference_columns_sql()},
               round(lp.home_lineup_woba_vs_sp - lp.away_lineup_woba_vs_sp, 4) AS net_matchup_woba
        FROM lineup_pivot lp
        JOIN sp USING (game_pk)
        LEFT JOIN bp USING (game_pk)
        ORDER BY game_pk
    """


SERVING_VIEWS: Final[dict[str, SqlText]] = {
    "training_set": """
        CREATE OR REPLACE VIEW platinum.training_set_lineup AS
        SELECT t.* EXCLUDE (is_win_home), lf.* EXCLUDE (game_pk), t.is_win_home
        FROM platinum.training_set t
        LEFT JOIN platinum.lineup_features lf USING (game_pk)
    """,
    "inference_set": """
        CREATE OR REPLACE VIEW platinum.inference_set_lineup AS
        SELECT i.*, lf.* EXCLUDE (game_pk)
        FROM platinum.inference_set i
        LEFT JOIN platinum.lineup_features lf USING (game_pk)
    """,
}
"""Team-model view -> its ``*_lineup`` counterpart.

A LEFT JOIN, so row filtering (ties, March-May) and the leakage boundary are inherited
unchanged; a model opts in by reading the ``*_lineup`` view.
"""


def build_lineup_serving_views(connection: duckdb.DuckDBPyConnection) -> list[str]:
    """Create each ``*_lineup`` view whose team-model view exists; return the views created."""
    created: list[str] = []
    for base_view, create_sql in SERVING_VIEWS.items():
        if table_exists(connection, "platinum", base_view):
            connection.execute(create_sql)
            created.append(f"platinum.{base_view}_lineup")
            logger.info("  platinum.%s_lineup (view)", base_view)
    return created


def build_lineup_features(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``platinum.lineup_features`` plus its serving views; return the row count."""
    build = TableBuild(
        table="platinum.lineup_features",
        layer="platinum",
        sources=SOURCES,
        depends_on=(
            "silver.lineup_actual",
            "silver.pitches",
            "gold.pitcher_game_stats",
            "gold.batter_game_stats",
            "gold.bullpen_game_stats",
        ),
        builder=f"{BUILDER_COMMAND} --features-only",
    )
    row_count = materialize_table(connection, build, lineup_features_sql())
    build_lineup_serving_views(connection)
    return row_count


# ---------------------------------------------------------------------------
# Data quality and coverage
# ---------------------------------------------------------------------------
class LineupActualQualityReport(BaseModel):
    """Structural invariants on ``silver.lineup_actual``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    games: int
    sides_without_nine: int
    duplicate_slots: int
    duplicate_players: int
    invalid_batting_order: int
    unresolved_mlbam_ids: int
    dh_and_pitcher_batting: int
    """Sides with both a DH and a batting pitcher (reported, not gated)."""


LINEUP_ACTUAL_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "sides_without_nine",
    "duplicate_slots",
    "duplicate_players",
    "invalid_batting_order",
    "unresolved_mlbam_ids",
)


class StatcastAgreementReport(BaseModel):
    """Lineups and starters checked against Statcast, which never passes through the crosswalk.

    Checking ``silver.lineup_actual`` against Retrosheet cannot catch a game linked to the
    wrong Retrosheet game: both read the same link. Statcast's pitch-by-pitch record names
    who actually batted first and pitched first in every MLB game.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    team_games: int
    """Team-games with both a stored lineup and Statcast pitches."""
    away_leadoff_mismatches: int
    """Stored away leadoff hitter is not the side's first batter in Statcast. The away side
    bats before it takes the field, so its leadoff cannot be replaced first."""
    home_leadoff_mismatches: int
    """The same for the home side (reported, not gated): a home starter hurt fielding the
    top of the 1st is replaced before he bats (Jung Hoo Lee, 2024-05-12)."""
    crosswalk_starter_mismatches: int
    """Retrosheet's starter, read through ``silver.game_crosswalk``, is not the side's first
    pitcher in Statcast: the game is linked to the wrong Retrosheet game."""
    boxscore_starter_mismatches: int
    """MLB's box-score starter is not the side's first pitcher in Statcast."""


STATCAST_AGREEMENT_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "away_leadoff_mismatches",
    "crosswalk_starter_mismatches",
    "boxscore_starter_mismatches",
)


def _statcast_agreement_sql() -> SqlText:
    """One row per team-game: stored leadoff and starters next to Statcast's first batter/pitcher."""
    return """
        WITH firsts AS (
            SELECT game_pk, inning_topbot = 'Bot' AS is_home,
                   arg_min(batter, at_bat_number * 1000 + pitch_number) AS first_batter
            FROM silver.pitches GROUP BY 1, 2
        ),
        first_pitchers AS (
            -- the home side pitches the top of the innings
            SELECT game_pk, inning_topbot = 'Top' AS is_home,
                   arg_min(pitcher, at_bat_number * 1000 + pitch_number) AS first_pitcher
            FROM silver.pitches GROUP BY 1, 2
        ),
        leadoffs AS (
            SELECT game_pk, is_home, mlbam_id AS leadoff FROM silver.lineup_actual
            WHERE batting_order = 1
        ),
        box AS (
            SELECT game_pk, TRUE AS is_home, homeSP_ID AS box_starter FROM silver.game_boxscore
            UNION ALL
            SELECT game_pk, FALSE, awaySP_ID FROM silver.game_boxscore
        ),
        retro AS (
            SELECT x.mlb_gamepk AS game_pk, s.is_home, p.mlbam_id AS retro_starter
            FROM silver.game_crosswalk x
            JOIN bronze.retro_games r USING (retrosheet_game_id)
            CROSS JOIN (VALUES (TRUE), (FALSE)) s(is_home)
            JOIN silver.player_xwalk p
              ON p.retro_id = CASE WHEN s.is_home THEN r.home_sp_id ELSE r.away_sp_id END
            WHERE x.mlb_gamepk IS NOT NULL
        )
        SELECT l.game_pk, l.is_home, l.leadoff, f.first_batter, fp.first_pitcher,
               b.box_starter, r.retro_starter
        FROM leadoffs l
        JOIN firsts f USING (game_pk, is_home)
        JOIN first_pitchers fp USING (game_pk, is_home)
        LEFT JOIN box b USING (game_pk, is_home)
        LEFT JOIN retro r USING (game_pk, is_home)
    """


def statcast_agreement_report(connection: duckdb.DuckDBPyConnection) -> StatcastAgreementReport:
    """Compute :class:`StatcastAgreementReport` (read-only)."""
    query = _statcast_agreement_sql()
    return StatcastAgreementReport(
        team_games=fetch_count(connection, f"SELECT count(*) FROM ({query})"),
        away_leadoff_mismatches=fetch_count(
            connection,
            f"SELECT count(*) FROM ({query}) WHERE NOT is_home AND leadoff <> first_batter",
        ),
        home_leadoff_mismatches=fetch_count(
            connection, f"SELECT count(*) FROM ({query}) WHERE is_home AND leadoff <> first_batter"
        ),
        crosswalk_starter_mismatches=fetch_count(
            connection, f"SELECT count(*) FROM ({query}) WHERE retro_starter <> first_pitcher"
        ),
        boxscore_starter_mismatches=fetch_count(
            connection, f"SELECT count(*) FROM ({query}) WHERE box_starter <> first_pitcher"
        ),
    )


class SeasonLineupCoverage(BaseModel):
    """Modeled games and games with a built lineup in one season."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    season: int
    modeled_games: int
    games_with_lineup: int


class LineupCoverageReport(BaseModel):
    """Lineup coverage of the modeled game universe (``silver.games``)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    modeled_games: int
    built_games: int
    coverage_pct: float
    by_season: list[SeasonLineupCoverage]


class LineupFeaturesQualityReport(BaseModel):
    """Invariants on ``platinum.lineup_features``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    rows_match_lineup_games: bool
    duplicate_games: int
    null_home_lineup_woba: int
    null_away_lineup_woba: int
    home_lineup_woba_out_of_range: int


LINEUP_FEATURES_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_games",
    "null_home_lineup_woba",
    "null_away_lineup_woba",
    "home_lineup_woba_out_of_range",
)


def lineup_actual_quality_report(
    connection: duckdb.DuckDBPyConnection,
) -> LineupActualQualityReport:
    """Compute :class:`LineupActualQualityReport` (read-only)."""
    return LineupActualQualityReport(
        rows=count_rows(connection, "silver.lineup_actual"),
        games=fetch_count(connection, "SELECT count(DISTINCT game_pk) FROM silver.lineup_actual"),
        sides_without_nine=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT game_pk, team_side FROM silver.lineup_actual "
            "GROUP BY 1,2 HAVING count(*) <> 9)",
        ),
        duplicate_slots=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT game_pk, team_side, batting_order "
            "FROM silver.lineup_actual GROUP BY 1,2,3 HAVING count(*) > 1)",
        ),
        duplicate_players=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT game_pk, team_side, mlbam_id "
            "FROM silver.lineup_actual GROUP BY 1,2,3 HAVING count(*) > 1)",
        ),
        invalid_batting_order=fetch_count(
            connection,
            "SELECT count(*) FROM silver.lineup_actual WHERE batting_order NOT BETWEEN 1 AND 9",
        ),
        unresolved_mlbam_ids=fetch_count(
            connection, "SELECT count(*) FROM silver.lineup_actual WHERE mlbam_id IS NULL"
        ),
        dh_and_pitcher_batting=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT game_pk, team_side FROM silver.lineup_actual "
            "GROUP BY 1,2 HAVING count(*) FILTER (WHERE fielding_pos=10) > 0 "
            "AND count(*) FILTER (WHERE fielding_pos=1) > 0)",
        ),
    )


def coverage_report(connection: duckdb.DuckDBPyConnection) -> LineupCoverageReport:
    """Compute :class:`LineupCoverageReport` (read-only)."""
    modeled = count_rows(connection, "silver.games")
    built = fetch_count(connection, "SELECT count(DISTINCT game_pk) FROM silver.lineup_actual")
    season_rows = connection.execute("""
        SELECT g.season,
               count(*) AS modeled,
               count(*) FILTER (WHERE la.game_pk IS NOT NULL) AS with_lineup
        FROM silver.games g
        LEFT JOIN (SELECT DISTINCT game_pk FROM silver.lineup_actual) la USING (game_pk)
        GROUP BY g.season ORDER BY g.season
    """).fetchall()
    return LineupCoverageReport(
        modeled_games=modeled,
        built_games=built,
        coverage_pct=round(100 * built / modeled, 1) if modeled else 0.0,
        by_season=[
            SeasonLineupCoverage(
                season=int(season),
                modeled_games=int(modeled_games),
                games_with_lineup=int(with_lineup),
            )
            for season, modeled_games, with_lineup in season_rows
        ],
    )


def lineup_features_quality_report(
    connection: duckdb.DuckDBPyConnection,
) -> LineupFeaturesQualityReport:
    """Compute :class:`LineupFeaturesQualityReport` (read-only)."""
    rows = count_rows(connection, "platinum.lineup_features")
    lineup_games = fetch_count(
        connection, "SELECT count(DISTINCT game_pk) FROM silver.lineup_actual"
    )
    minimum_woba, maximum_woba = LINEUP_WOBA_RANGE
    return LineupFeaturesQualityReport(
        rows=rows,
        rows_match_lineup_games=rows == lineup_games,
        duplicate_games=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT game_pk FROM platinum.lineup_features "
            "GROUP BY 1 HAVING count(*)>1)",
        ),
        null_home_lineup_woba=fetch_count(
            connection,
            "SELECT count(*) FROM platinum.lineup_features WHERE home_lineup_woba IS NULL",
        ),
        null_away_lineup_woba=fetch_count(
            connection,
            "SELECT count(*) FROM platinum.lineup_features WHERE away_lineup_woba IS NULL",
        ),
        home_lineup_woba_out_of_range=fetch_count(
            connection,
            "SELECT count(*) FROM platinum.lineup_features "
            f"WHERE home_lineup_woba < {minimum_woba} OR home_lineup_woba > {maximum_woba}",
        ),
    )


def lineup_features_quality_rules(report: LineupFeaturesQualityReport) -> list[QualityRule]:
    """The gates a fresh ``platinum.lineup_features`` build must pass."""
    return [
        *zero_rules(report, LINEUP_FEATURES_ZERO_CHECKS),
        QualityRule(
            check_name="rows_match_lineup_games",
            passed=report.rows_match_lineup_games,
            detail=f"lineup_features rows = {report.rows} (must equal the lineup games)",
        ),
    ]


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------
def _log_coverage(coverage: LineupCoverageReport) -> None:
    logger.info(
        "  coverage: %s/%s (%s%%)",
        f"{coverage.built_games:,}",
        f"{coverage.modeled_games:,}",
        coverage.coverage_pct,
    )
    for season in coverage.by_season:
        gap = "" if season.games_with_lineup >= season.modeled_games - 2 else "   <-- coverage gap"
        logger.info(
            "    %s  %5s/%-5s%s",
            season.season,
            f"{season.games_with_lineup:,}",
            f"{season.modeled_games:,}",
            gap,
        )


def build(build_actual: bool = True, build_features: bool = True) -> None:
    """Build the requested lineup tables and enforce their data-quality gates."""
    with connect() as connection:
        if build_actual:
            logger.info("Lineup pipeline — silver.lineup_actual")
            build_lineup_actual(connection)
            report = lineup_actual_quality_report(connection)
            logger.info("\n  dq: %s", report.model_dump())
            agreement = statcast_agreement_report(connection)
            logger.info("  vs Statcast: %s", agreement.model_dump())
            _log_coverage(coverage_report(connection))
            enforce_quality_rules(
                connection,
                "silver.lineup_actual",
                [
                    *zero_rules(report, LINEUP_ACTUAL_ZERO_CHECKS),
                    *zero_rules(agreement, STATCAST_AGREEMENT_ZERO_CHECKS),
                ],
            )
        if build_features:
            logger.info("\nPLATINUM — platinum.lineup_features")
            build_lineup_features(connection)
            features_report = lineup_features_quality_report(connection)
            logger.info("  dq(features): %s", features_report.model_dump())
            enforce_quality_rules(
                connection,
                "platinum.lineup_features",
                lineup_features_quality_rules(features_report),
            )


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Build silver.lineup_actual and platinum.lineup_features"
    )
    parser.add_argument("--check", action="store_true", help="report only, no writes")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument(
        "--no-features", action="store_true", help="build silver.lineup_actual only"
    )
    stages.add_argument(
        "--features-only", action="store_true", help="build platinum.lineup_features only"
    )
    arguments = parser.parse_args(argv)
    if arguments.check:
        with connect(read_only=True) as connection:
            print("dq:      ", lineup_actual_quality_report(connection).model_dump())
            print("statcast:", statcast_agreement_report(connection).model_dump())
            print("coverage:", coverage_report(connection).model_dump())
            print("features:", lineup_features_quality_report(connection).model_dump())
        return 0
    build(build_actual=not arguments.features_only, build_features=not arguments.no_features)
    return 0


if __name__ == "__main__":
    sys.exit(main())
