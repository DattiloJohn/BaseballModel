"""Who is in the bullpen tonight, and who is rested: pre-game bullpen availability.

The existing bullpen inputs are team averages (``gold.bullpen_game_stats``). They say how good
a relief corps has been, not which relievers are on hand or how much they have just pitched.
This module rebuilds the bullpen reliever by reliever from the pitch data.

==============================  ====================================================
Table                           Grain and content
==============================  ====================================================
``gold.pitcher_appearance``     one row per (game, pitcher): his team, whether he
                                started, pitches, batters, xwOBA allowed (the game's
                                own facts, never a model input)
``gold.reliever_rest_effect``   one row per rest state: how much less a reliever is
                                used after pitching, measured on the frozen seasons
``gold.reliever_availability``  one row per (team, game, reliever on hand): his recent
                                work, rest state, availability and quality, all from
                                earlier games
``gold.bullpen_availability``   one row per (team, game): the model's five columns
==============================  ====================================================

Definitions
-----------
*On hand.* A reliever is in a team's bullpen for a game if he pitched in relief for it in the
previous :attr:`AvailabilitySettings.roster_days` calendar days (Eastern dates, and earlier the
same day in a doubleheader), is not the game's starter, and has not pitched for another team
since.

*Rest state.* Pitches he threw yesterday or earlier today (none, 1-15, 16-25, 26-35, more),
and whether he also pitched two days ago: ten states.

*Availability.* How often relievers in that state pitch, relative to how often they usually
do (their relief games over the team's games in the window), as a share of the rested state's
figure and capped at 1. Measured once on seasons up to
:data:`~src.core.lightgbm_params.GRADER_LAST_TRAINING_SEASON`, like the graders: later seasons are
out-of-sample and ingesting a season never changes it.

*Quality.* His expected wOBA allowed over every earlier plate appearance of his career,
shrunk toward the previous season's league wOBA (the current season's is not known until it
ends) with the starters' stabilization point.

*Weight.* The batters he faced in relief in the window, i.e. his share of the bullpen's work.

The five team columns: ``bp_rested_share`` (weighted availability), ``bp_pitches_3d`` (relief
pitches in the previous three days), ``bp_full_xwoba`` (weighted quality of everyone on
hand), ``bp_avail_xwoba`` (the same, weighted again by availability) and ``bp_fatigue_xwoba``
(available minus full: positive when the rested arms are the weaker ones).

Leakage: every value for a game comes from games that started earlier. Only the ten
availability numbers are fitted, on the frozen seasons.

CLI
---
    python -m src.players.bullpen_availability            # build the four tables and run the gates
    python -m src.players.bullpen_availability --report   # print the rest effect and the gates
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.core.sql_helpers import (
    ALL_COUNTED,
    COUNTED_FILTER,
    SqlText,
    fetch_count,
    fetch_optional_float,
    starting_pitchers_sql,
    table_exists,
)
from src.players.player_features import PRIORS, league_constants_cte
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
    "src/players/bullpen_availability.py",
    "src/players/player_features.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/core/lightgbm_params.py",
    "src/players/batter_rates.py",
    "src/core/functions.py",
    "src/statcast/statcast_sql.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.players.bullpen_availability"
APPEARANCE_TABLE: Final[str] = "gold.pitcher_appearance"
REST_EFFECT_TABLE: Final[str] = "gold.reliever_rest_effect"
RELIEVER_TABLE: Final[str] = "gold.reliever_availability"
BULLPEN_TABLE: Final[str] = "gold.bullpen_availability"
CANDIDATES: Final[str] = "_bullpen_candidates"
"""Temporary table of the build: every reliever on hand, with whether he then pitched."""

REST_COLUMNS: Final[tuple[str, ...]] = ("bp_rested_share", "bp_pitches_3d")
ROSTER_COLUMNS: Final[tuple[str, ...]] = ("bp_full_xwoba",)
AVAILABLE_COLUMNS: Final[tuple[str, ...]] = ("bp_avail_xwoba", "bp_fatigue_xwoba")
TEAM_COLUMNS: Final[tuple[str, ...]] = (*REST_COLUMNS, *ROSTER_COLUMNS, *AVAILABLE_COLUMNS)
"""The pre-game columns of :data:`BULLPEN_TABLE`, one value per team per game."""


def difference_columns(columns: tuple[str, ...]) -> tuple[str, ...]:
    """The home-minus-away names of team ``columns``: what a model reads."""
    return tuple(f"{column}_diff" for column in columns)


MODEL_COLUMNS: Final[tuple[str, ...]] = difference_columns(TEAM_COLUMNS)
"""Every column a model may read from :data:`BULLPEN_TABLE` (see :func:`game_features_sql`)."""


class AvailabilitySettings(BaseModel):
    """What counts as being on hand, the rest states, and the quality prior."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    roster_days: int = 14
    """Calendar days back a relief appearance keeps a pitcher in the bullpen."""
    pitch_buckets: tuple[int, ...] = (15, 25, 35)
    """Upper edges of the pitched-yesterday buckets; none and more-than-the-last are implied."""
    workload_days: int = 3
    """Calendar days of relief pitches summed into ``bp_pitches_3d``."""
    quality_prior_pa: int = PRIORS.xwoba_stabilization_pa
    """Plate appearances of league-average results mixed into a reliever's expected wOBA."""
    fit_last_season: int = GRADER_LAST_TRAINING_SEASON
    """The rest effect is measured on seasons up to this one and then frozen."""
    round_digits: int = 4


SETTINGS: Final[AvailabilitySettings] = AvailabilitySettings()


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def appearance_sql() -> SqlText:
    """SELECT for :data:`APPEARANCE_TABLE`: every pitcher's line in every game he pitched.

    Expected wOBA follows the starters' definition (``player_features``): the Statcast
    estimate on a ball in play that has one, the actual wOBA value on every other plate
    appearance.
    """
    return f"""
        WITH starters AS ({starting_pitchers_sql()}),
        pitched AS (
            SELECT game_pk, pitcher AS pitcher_id, (inning_topbot = 'Top') AS is_home,
                   count(*) AS pitches,
                   count(DISTINCT at_bat_number) AS batters,
                   coalesce(sum(woba_denom) FILTER (WHERE woba_denom > 0), 0) AS woba_den,
                   coalesce(sum(CASE WHEN type = 'X' AND estimated_woba_using_speedangle IS NOT NULL
                                     THEN estimated_woba_using_speedangle ELSE woba_value END)
                            FILTER (WHERE woba_denom > 0), 0) AS xwoba_num
            FROM silver.pitches
            GROUP BY game_pk, pitcher, (inning_topbot = 'Top')
        )
        SELECT p.game_pk, p.pitcher_id,
               CASE WHEN p.is_home THEN g.home_team_id ELSE g.away_team_id END AS team_id,
               p.is_home, CAST(g.season AS SMALLINT) AS season, g.local_date AS game_date,
               g.game_date AS game_start, (s.pitcher_id IS NOT NULL) AS is_starter,
               p.pitches, p.batters, p.woba_den, p.xwoba_num
        FROM pitched p
        JOIN silver.games g USING (game_pk)
        LEFT JOIN starters s
          ON s.game_pk = p.game_pk AND s.is_home = p.is_home AND s.pitcher_id = p.pitcher_id
        ORDER BY g.game_date, p.game_pk, p.pitcher_id
    """


def team_game_sql() -> SqlText:
    """One row per (team, game): its start, its Eastern date and the team's own starter.

    Every game of ``silver.games`` is here; the starter is NULL when the box score has none.
    """
    return """
        SELECT g.game_pk, g.home_team_id AS team_id, TRUE AS is_home,
               CAST(g.season AS SMALLINT) AS season, g.local_date AS game_date,
               g.game_date AS game_start, b."homeSP_ID" AS starter_id
        FROM silver.games g LEFT JOIN silver.game_boxscore b USING (game_pk)
        UNION ALL
        SELECT g.game_pk, g.away_team_id, FALSE, CAST(g.season AS SMALLINT), g.local_date,
               g.game_date, b."awaySP_ID"
        FROM silver.games g LEFT JOIN silver.game_boxscore b USING (game_pk)
    """


def yesterday_bucket_sql(settings: AvailabilitySettings = SETTINGS) -> SqlText:
    """CASE giving the bucket (0 = none) of ``pitches_1d``."""
    branches = " ".join(
        f"WHEN pitches_1d <= {edge} THEN {position}"
        for position, edge in enumerate(settings.pitch_buckets, start=1)
    )
    return f"CASE WHEN pitches_1d = 0 THEN 0 {branches} ELSE {len(settings.pitch_buckets) + 1} END"


def candidates_sql(
    settings: AvailabilitySettings = SETTINGS, counted: SqlText = ALL_COUNTED
) -> SqlText:
    """SELECT for :data:`CANDIDATES`: each reliever on hand for each team-game.

    Everything but ``appeared`` comes from appearances that started before the game.
    ``appeared`` says whether he then pitched in relief in it; it is used only to measure the
    rest effect and is never stored.
    """
    league_woba = f"coalesce(lg.lg_woba, {PRIORS.fallback_league_woba})"
    prior = settings.quality_prior_pa
    return f"""
        WITH {league_constants_cte()},
        team_game AS ({team_game_sql()}),
        history AS (   -- each appearance with his career totals through it, and his next one
            SELECT *,
                   sum(xwoba_num) {COUNTED_FILTER} OVER career AS career_xwoba_num,
                   sum(woba_den) {COUNTED_FILTER} OVER career AS career_woba_den,
                   lead(game_start) OVER (
                       PARTITION BY pitcher_id ORDER BY game_start, game_pk
                   ) AS next_start
            FROM (SELECT a.*, {counted} AS counted FROM {APPEARANCE_TABLE} a)
            WINDOW career AS (
                PARTITION BY pitcher_id ORDER BY game_start, game_pk
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            )
        ),
        window_games AS (   -- the team's earlier games inside the roster window
            SELECT t.game_pk, t.team_id, count(*) AS team_games
            FROM team_game t
            JOIN team_game e
              ON e.team_id = t.team_id AND e.game_start < t.game_start
             AND e.game_date >= t.game_date - {settings.roster_days}
            GROUP BY t.game_pk, t.team_id
        ),
        recent AS (   -- his work for this team inside the window, before this game
            SELECT t.game_pk, t.team_id, t.is_home, t.season, t.game_date, t.game_start,
                   h.pitcher_id,
                   count(*) FILTER (WHERE NOT h.is_starter) AS relief_games,
                   coalesce(sum(h.batters) FILTER (WHERE NOT h.is_starter), 0) AS relief_batters,
                   coalesce(sum(h.pitches) FILTER (WHERE h.game_date >= t.game_date - 1), 0)
                       AS pitches_1d,
                   coalesce(sum(h.pitches) FILTER (WHERE h.game_date = t.game_date - 2), 0)
                       AS pitches_2d,
                   max(h.game_start) AS last_game_start,
                   max(h.next_start) AS latest_next_start,
                   arg_max(h.career_xwoba_num, h.game_start) AS career_xwoba_num,
                   arg_max(h.career_woba_den, h.game_start) AS career_woba_den
            FROM team_game t
            JOIN history h
              ON h.team_id = t.team_id AND h.game_start < t.game_start
             AND h.game_date >= t.game_date - {settings.roster_days}
            WHERE h.pitcher_id IS DISTINCT FROM t.starter_id
            GROUP BY t.game_pk, t.team_id, t.is_home, t.season, t.game_date, t.game_start,
                     h.pitcher_id
            HAVING count(*) FILTER (WHERE NOT h.is_starter) > 0
        )
        SELECT r.game_pk, r.team_id, r.is_home, r.season, r.game_date, r.game_start,
               r.pitcher_id, r.relief_games, r.relief_batters, w.team_games,
               r.pitches_1d, r.pitches_2d, r.last_game_start,
               {yesterday_bucket_sql(settings)} AS yesterday_bucket,
               (r.pitches_2d > 0) AS pitched_two_days_ago,
               r.career_woba_den AS career_pa,
               (r.career_xwoba_num + {prior} * {league_woba}) / (r.career_woba_den + {prior})
                   AS xwoba_eb,
               EXISTS (   -- the game's starter is never on hand, so this is a relief outing
                   SELECT 1 FROM {APPEARANCE_TABLE} today
                   WHERE today.game_pk = r.game_pk AND today.team_id = r.team_id
                     AND today.pitcher_id = r.pitcher_id
               ) AS appeared
        FROM recent r
        JOIN window_games w USING (game_pk, team_id)
        LEFT JOIN lg ON lg.season = r.season - 1   -- the last completed season: known before the game
        -- He has pitched since his last game for this team and before this one, so for another
        -- club (a game for this team would be in the window): no longer on hand. A NULL next
        -- start means he never pitched again, which nobody knows before the game: he stays.
        WHERE NOT coalesce(
            r.latest_next_start > r.last_game_start AND r.latest_next_start < r.game_start, FALSE
        )
    """


def rest_effect_sql(settings: AvailabilitySettings = SETTINGS) -> SqlText:
    """SELECT for :data:`REST_EFFECT_TABLE`, from :data:`CANDIDATES` of the frozen seasons.

    ``relative_use`` is the state's appearance rate over the usual rate of the relievers in
    it, which removes the fact that heavily used relievers are the ones found short of rest.
    ``availability`` is that as a share of the rested state's, capped at 1.
    """
    return f"""
        WITH states AS (
            -- summed in key order, so the same fitted rows always give the same bits
            SELECT yesterday_bucket, pitched_two_days_ago, count(*) AS reliever_games,
                   count(*) FILTER (WHERE appeared)::DOUBLE / count(*) AS appearance_rate,
                   avg(relief_games::DOUBLE / team_games ORDER BY game_pk, team_id, pitcher_id)
                       AS usual_rate
            FROM {CANDIDATES}
            WHERE season <= {settings.fit_last_season}
            GROUP BY yesterday_bucket, pitched_two_days_ago
        ),
        relative AS (SELECT *, appearance_rate / usual_rate AS relative_use FROM states)
        SELECT r.yesterday_bucket, r.pitched_two_days_ago, r.reliever_games,
               r.appearance_rate, r.usual_rate, r.relative_use,
               least(1.0, r.relative_use / rested.relative_use) AS availability
        FROM relative r
        CROSS JOIN (
            SELECT relative_use FROM relative
            WHERE yesterday_bucket = 0 AND NOT pitched_two_days_ago
        ) rested
        ORDER BY r.yesterday_bucket, r.pitched_two_days_ago
    """


def reliever_sql() -> SqlText:
    """SELECT for :data:`RELIEVER_TABLE`: :data:`CANDIDATES` with each one's availability."""
    return f"""
        SELECT c.game_pk, c.team_id, c.is_home, c.season, c.game_date, c.game_start,
               c.pitcher_id, c.relief_games, c.relief_batters, c.team_games, c.pitches_1d,
               c.pitches_2d, c.last_game_start, c.yesterday_bucket, c.pitched_two_days_ago,
               e.availability, c.career_pa, c.xwoba_eb
        FROM {CANDIDATES} c
        JOIN {REST_EFFECT_TABLE} e USING (yesterday_bucket, pitched_two_days_ago)
        ORDER BY c.game_start, c.game_pk, c.team_id, c.pitcher_id
    """


def bullpen_sql(settings: AvailabilitySettings = SETTINGS) -> SqlText:
    """SELECT for :data:`BULLPEN_TABLE`: one row per (team, game), every team-game present.

    A team with no reliever on hand (a season's first games) has NULL shares and qualities.
    """
    digits = settings.round_digits
    full = "sum(relief_batters * xwoba_eb) / nullif(sum(relief_batters), 0)"
    available = (
        "sum(relief_batters * availability * xwoba_eb) "
        "/ nullif(sum(relief_batters * availability), 0)"
    )
    return f"""
        WITH team_game AS ({team_game_sql()}),
        relievers AS (
            SELECT game_pk, team_id, count(*) AS relievers,
                   sum(relief_batters * availability) / nullif(sum(relief_batters), 0)
                       AS rested_share,
                   {full} AS full_xwoba,
                   {available} AS avail_xwoba
            FROM {RELIEVER_TABLE}
            GROUP BY game_pk, team_id
        ),
        workload AS (   -- relief pitches in the previous days, earlier today included
            SELECT t.game_pk, t.team_id, sum(a.pitches) AS pitches
            FROM team_game t
            JOIN {APPEARANCE_TABLE} a
              ON a.team_id = t.team_id AND NOT a.is_starter AND a.game_start < t.game_start
             AND a.game_date >= t.game_date - {settings.workload_days}
            GROUP BY t.game_pk, t.team_id
        )
        SELECT t.team_id, t.game_pk, t.game_date, t.season, t.is_home,
               coalesce(r.relievers, 0) AS relievers,
               round(r.rested_share, {digits}) AS bp_rested_share,
               CAST(coalesce(w.pitches, 0) AS INTEGER) AS bp_pitches_3d,
               round(r.full_xwoba, {digits}) AS bp_full_xwoba,
               round(r.avail_xwoba, {digits}) AS bp_avail_xwoba,
               round(r.avail_xwoba - r.full_xwoba, {digits}) AS bp_fatigue_xwoba
        FROM team_game t
        LEFT JOIN relievers r USING (game_pk, team_id)
        LEFT JOIN workload w USING (game_pk, team_id)
        ORDER BY t.game_start, t.game_pk, t.team_id
    """


def game_features_sql() -> SqlText:
    """One row per game: each team column for both sides and home minus away."""
    sides = ", ".join(
        f"h.{column} AS home_{column}, a.{column} AS away_{column}, "
        f"h.{column} - a.{column} AS {column}_diff"
        for column in TEAM_COLUMNS
    )
    return f"""
        SELECT h.game_pk, {sides}
        FROM {BULLPEN_TABLE} h
        JOIN {BULLPEN_TABLE} a ON a.game_pk = h.game_pk AND NOT a.is_home
        WHERE h.is_home
        ORDER BY h.game_pk
    """


def load_game_features(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame | None:
    """The game-level columns, or ``None`` when :data:`BULLPEN_TABLE` is not built."""
    if not table_exists(connection, "gold", BULLPEN_TABLE.split(".")[1]):
        return None
    return connection.execute(game_features_sql()).df()


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def _build(table: str, depends_on: tuple[str, ...]) -> TableBuild:
    return TableBuild(
        table=table, layer="gold", sources=SOURCES, depends_on=depends_on, builder=BUILDER_COMMAND
    )


def build_tables(
    connection: duckdb.DuckDBPyConnection, settings: AvailabilitySettings = SETTINGS
) -> None:
    """Materialise the four tables, in dependency order."""
    spine = ("silver.games", "silver.game_boxscore")
    materialize_table(
        connection, _build(APPEARANCE_TABLE, ("silver.pitches", *spine)), appearance_sql()
    )
    counted = counted_condition(connection)
    connection.execute(
        f"CREATE OR REPLACE TEMP TABLE {CANDIDATES} AS {candidates_sql(settings, counted)}"
    )
    try:
        materialize_table(
            connection,
            _build(REST_EFFECT_TABLE, (APPEARANCE_TABLE, *spine)),
            rest_effect_sql(settings),
        )
        materialize_table(
            connection,
            _build(RELIEVER_TABLE, (APPEARANCE_TABLE, REST_EFFECT_TABLE, *spine)),
            reliever_sql(),
        )
    finally:
        connection.execute(f"DROP TABLE IF EXISTS {CANDIDATES}")
    materialize_table(
        connection,
        _build(BULLPEN_TABLE, (RELIEVER_TABLE, APPEARANCE_TABLE, *spine)),
        bullpen_sql(settings),
    )


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class AvailabilityQualityReport(BaseModel):
    """Leakage and sanity checks on the four tables."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    duplicate_appearances: int
    duplicate_relievers: int
    duplicate_team_games: int
    team_games_missing: int
    """Team-games of ``silver.games`` without a row in :data:`BULLPEN_TABLE`."""
    relievers_seen_in_their_own_game: int
    """Relievers whose latest counted appearance did not start before the game."""
    starters_listed_as_relievers: int
    """Relievers on hand who are that game's starter."""
    availability_out_of_range: int
    rest_states: int
    rested_availability: float | None
    """Availability of the rested state: 1 by construction."""
    worst_availability: float | None
    relief_appearances_on_hand: float | None
    """Share of relief appearances made by a reliever the tables had on hand."""
    mean_relievers: float | None
    mean_rested_share: float | None
    mean_full_xwoba: float | None


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_appearances",
    "duplicate_relievers",
    "duplicate_team_games",
    "team_games_missing",
    "relievers_seen_in_their_own_game",
    "starters_listed_as_relievers",
    "availability_out_of_range",
)


def quality_report(
    connection: duckdb.DuckDBPyConnection, settings: AvailabilitySettings = SETTINGS
) -> AvailabilityQualityReport:
    """Evaluate the gates on the built tables."""

    def duplicates(table: str, key: str) -> int:
        return fetch_count(connection, f"SELECT count(*) - count(DISTINCT ({key})) FROM {table}")

    on_hand = f"""
        SELECT avg((r.pitcher_id IS NOT NULL)::INTEGER)
        FROM {APPEARANCE_TABLE} a
        LEFT JOIN {RELIEVER_TABLE} r USING (game_pk, team_id, pitcher_id)
        WHERE NOT a.is_starter
    """
    return AvailabilityQualityReport(
        duplicate_appearances=duplicates(APPEARANCE_TABLE, "game_pk, pitcher_id"),
        duplicate_relievers=duplicates(RELIEVER_TABLE, "game_pk, team_id, pitcher_id"),
        duplicate_team_games=duplicates(BULLPEN_TABLE, "game_pk, team_id"),
        team_games_missing=fetch_count(
            connection,
            f"SELECT count(*) FROM ({team_game_sql()}) t "
            f"LEFT JOIN {BULLPEN_TABLE} b USING (game_pk, team_id) WHERE b.game_pk IS NULL",
        ),
        relievers_seen_in_their_own_game=fetch_count(
            connection, f"SELECT count(*) FROM {RELIEVER_TABLE} WHERE last_game_start >= game_start"
        ),
        starters_listed_as_relievers=fetch_count(
            connection,
            f"SELECT count(*) FROM {RELIEVER_TABLE} r JOIN ({team_game_sql()}) t "
            "USING (game_pk, team_id) WHERE r.pitcher_id = t.starter_id",
        ),
        availability_out_of_range=fetch_count(
            connection,
            f"SELECT count(*) FROM {RELIEVER_TABLE} WHERE NOT (availability BETWEEN 0 AND 1)",
        ),
        rest_states=fetch_count(connection, f"SELECT count(*) FROM {REST_EFFECT_TABLE}"),
        rested_availability=fetch_optional_float(
            connection,
            f"SELECT availability FROM {REST_EFFECT_TABLE} "
            "WHERE yesterday_bucket = 0 AND NOT pitched_two_days_ago",
        ),
        worst_availability=fetch_optional_float(
            connection, f"SELECT min(availability) FROM {REST_EFFECT_TABLE}"
        ),
        relief_appearances_on_hand=fetch_optional_float(connection, on_hand),
        mean_relievers=fetch_optional_float(
            connection, f"SELECT avg(relievers) FROM {BULLPEN_TABLE} WHERE relievers > 0"
        ),
        mean_rested_share=fetch_optional_float(
            connection, f"SELECT avg(bp_rested_share) FROM {BULLPEN_TABLE}"
        ),
        mean_full_xwoba=fetch_optional_float(
            connection, f"SELECT avg(bp_full_xwoba) FROM {BULLPEN_TABLE}"
        ),
    )


def enforce(
    connection: duckdb.DuckDBPyConnection,
    report: AvailabilityQualityReport,
    settings: AvailabilitySettings = SETTINGS,
    persist: bool = True,
) -> None:
    """Fail unless ``report`` passes every gate.

    Raises:
        DataQualityError: If a gate fails.
    """
    states = 2 * (len(settings.pitch_buckets) + 2)
    rules = [
        *zero_rules(report, QUALITY_ZERO_CHECKS),
        range_rule("rest_states", report.rest_states, states, states),
        range_rule("rested_availability", report.rested_availability, 1.0, 1.0),
        range_rule("worst_availability", report.worst_availability, 0.0, 0.2),
        range_rule("relief_appearances_on_hand", report.relief_appearances_on_hand, 0.85, 1.0),
        range_rule("mean_relievers", report.mean_relievers, 6.0, 14.0),
        range_rule("mean_rested_share", report.mean_rested_share, 0.5, 0.95),
        range_rule("mean_full_xwoba", report.mean_full_xwoba, 0.28, 0.35),
    ]
    enforce_quality_rules(connection, BULLPEN_TABLE, rules, persist=persist)


def build() -> None:
    """Build the four tables and enforce their gates."""
    with connect() as connection:
        logger.info("Bullpen availability")
        build_tables(connection)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the four bullpen-availability tables and enforce their gates.

    ``--report`` only prints the gates (read-only).
    """
    parser = argparse.ArgumentParser(description="Pre-game bullpen availability")
    parser.add_argument("--report", action="store_true", help="print the rest effect and gates")
    arguments = parser.parse_args(argv)
    if not arguments.report:
        build()
        return 0
    with connect(read_only=True) as connection:
        print(connection.execute(f"SELECT * FROM {REST_EFFECT_TABLE}").df().to_string(index=False))
        report = quality_report(connection)
        print(report.model_dump())
        enforce(connection, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
