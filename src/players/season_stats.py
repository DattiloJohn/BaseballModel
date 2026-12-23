"""``gold.batter_season_stats`` and ``gold.pitcher_season_stats``: the traditional season totals.

One row per (season, player) for every hitter, and for every pitcher, in ``silver.pitches``; the
percentile cards (:mod:`src.players.batter_card`, :mod:`src.players.pitcher_card`) add them as
statistics. Regular season only.

**Sources.** Runs, RBI, stolen bases, caught stealing and the pitching lines are counted from the
MLB play-by-play (``bronze.mlb_pbp_*``); wins, losses and saves are the official decisions in
Retrosheet's game logs (``bronze.retro_games``). A season without play-by-play has decisions only,
and every other count is empty there; one that Retrosheet has not
published yet (the season in play) has empty wins, losses and saves.

**Definitions.** A run goes to the runner who scored. A stolen base or a caught stealing is read
from the runner's ``movement_reason``; a pickoff without a steal attempt is neither. A pitcher is
charged the runs of the runners they were responsible for (inherited runners stay with the
pitcher who let them on), and the hits, walks (intentional ones included, hit batters not) and
strikeouts of the plate appearances filed under them, except that a walk finished by a reliever
who came in at 2-0, 2-1, 3-0, 3-1 or 3-2 stays with the pitcher who left. Outs belong to the
pitcher of the plate appearance they happened in, so an out made on the bases before a
mid-appearance pitching change goes to the reliever. ``innings_pitched`` is written as baseball
writes it (``180.2`` is 180 innings and two outs); ``era`` and ``whip`` are computed from
``pitching_outs``.

**Not a model input.** A row describes the whole season it is filed under.

CLI
---
    python -m src.players.season_stats           # build and enforce the gates
    python -m src.players.season_stats --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import SqlText
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)

logger = get_logger(__name__)

BATTER_TABLE: Final[str] = "gold.batter_season_stats"
PITCHER_TABLE: Final[str] = "gold.pitcher_season_stats"
BUILDER_COMMAND: Final[str] = "python -m src.players.season_stats"
SOURCES: Final[tuple[str, ...]] = ("src/players/season_stats.py", "src/core/sql_helpers.py")
DEPENDS_ON: Final[tuple[str, ...]] = (
    "bronze.mlb_pbp_events",
    "bronze.mlb_pbp_plays",
    "bronze.mlb_pbp_runners",
    "bronze.retro_games",
    "silver.games",
    "silver.pitches",
    "silver.player_xwalk",
)

_STEAL: Final[str] = "movement_reason LIKE 'r_stolen_base%'"
_CAUGHT: Final[str] = (
    "(movement_reason LIKE 'r_caught_stealing%' "
    "OR movement_reason LIKE 'r_pickoff_caught_stealing%')"
)
_ATTEMPT: Final[str] = "(game_pk, at_bat_index, play_index, runner_id)"
"""One runner's part in one event: a runner who moves twice on it still counts once."""
_COVERED: Final[str] = "SELECT DISTINCT season FROM bronze.mlb_pbp_plays"
_DECIDED: Final[str] = "SELECT DISTINCT CAST(season AS INTEGER) FROM bronze.retro_games"
"""The seasons with official decisions: Retrosheet publishes a season after it ends."""
_DECISIONS: Final[dict[str, str]] = {
    "wins": "winning_pitcher_id",
    "losses": "losing_pitcher_id",
    "saves": "save_pitcher_id",
}


def batter_stats_sql() -> SqlText:
    """One row per (season, hitter): runs, RBI, stolen bases and caught stealing."""
    return f"""
        WITH covered AS ({_COVERED}),
        hitters AS (
            SELECT DISTINCT CAST(game_year AS INTEGER) AS season, batter AS player_id
            FROM silver.pitches
        ),
        scored AS (
            SELECT season, runner_id AS player_id, count(*) AS runs_scored
            FROM bronze.mlb_pbp_runners WHERE is_scoring_event GROUP BY ALL
        ),
        driven AS (
            SELECT season, batter_id AS player_id, sum(rbi) AS rbi
            FROM bronze.mlb_pbp_plays GROUP BY ALL
        ),
        running AS (
            SELECT season, runner_id AS player_id,
                   count(DISTINCT {_ATTEMPT}) FILTER (WHERE {_STEAL}) AS stolen_bases,
                   count(DISTINCT {_ATTEMPT}) FILTER (WHERE {_CAUGHT}) AS caught_stealing
            FROM bronze.mlb_pbp_runners GROUP BY ALL
        )
        SELECT season, player_id,
               CAST(CASE WHEN season IN (FROM covered) THEN coalesce(runs_scored, 0) END
                    AS INTEGER) AS runs_scored,
               CAST(CASE WHEN season IN (FROM covered) THEN coalesce(rbi, 0) END
                    AS INTEGER) AS rbi,
               CAST(CASE WHEN season IN (FROM covered) THEN coalesce(stolen_bases, 0) END
                    AS INTEGER) AS stolen_bases,
               CAST(CASE WHEN season IN (FROM covered) THEN coalesce(caught_stealing, 0) END
                    AS INTEGER) AS caught_stealing
        FROM hitters
        LEFT JOIN scored USING (season, player_id)
        LEFT JOIN driven USING (season, player_id)
        LEFT JOIN running USING (season, player_id)
        ORDER BY season, player_id
    """


def pitching_lines_sql() -> SqlText:
    """One row per (season, game, pitcher): outs, hits, walks, strikeouts, runs, earned runs."""
    return """
        WITH handed_over AS (
            -- left with the count in the batter's favour: a walk stays with who left (rule 9.16(h))
            SELECT game_pk, at_bat_index, min(entered_before) AS entered_before
            FROM (
                SELECT game_pk, at_bat_index, balls, strikes,
                       -- a reliever who came in during this appearance and left again
                       lag(player_id) OVER (
                           PARTITION BY game_pk, at_bat_index ORDER BY event_index
                       ) AS entered_before
                FROM bronze.mlb_pbp_events WHERE event_type = 'pitching_substitution'
            )
            WHERE (balls, strikes) IN ((2, 0), (2, 1), (3, 0), (3, 1), (3, 2))
            GROUP BY game_pk, at_bat_index
        ),
        plays AS (
            SELECT season, game_pk, at_bat_index, pitcher_id, event_type,
                   lag(pitcher_id) OVER (
                       PARTITION BY game_pk, is_top_inning ORDER BY at_bat_index
                   ) AS previous_pitcher_id
            FROM bronze.mlb_pbp_plays
        ),
        faced AS (
            SELECT season, game_pk,
                   CASE WHEN event_type IN ('walk', 'intent_walk') AND h.game_pk IS NOT NULL
                        THEN coalesce(entered_before, previous_pitcher_id, pitcher_id)
                        ELSE pitcher_id
                   END AS player_id,
                   count(*) FILTER (
                       WHERE event_type IN ('single', 'double', 'triple', 'home_run')
                   ) AS hits_allowed,
                   count(*) FILTER (WHERE event_type IN ('walk', 'intent_walk')) AS walks_allowed,
                   count(*) FILTER (
                       WHERE event_type IN ('strikeout', 'strikeout_double_play')
                   ) AS strikeouts
            FROM plays p LEFT JOIN handed_over h USING (game_pk, at_bat_index)
            GROUP BY ALL
        ),
        retired AS (
            SELECT p.season, p.game_pk, p.pitcher_id AS player_id,
                   count(DISTINCT (r.at_bat_index, r.runner_id)) AS pitching_outs
            FROM bronze.mlb_pbp_runners r
            JOIN bronze.mlb_pbp_plays p USING (game_pk, at_bat_index)
            WHERE r.is_out GROUP BY ALL
        ),
        charged AS (
            SELECT season, game_pk, responsible_pitcher_id AS player_id,
                   count(*) AS runs_allowed, count(*) FILTER (WHERE earned) AS earned_runs
            FROM bronze.mlb_pbp_runners WHERE is_scoring_event GROUP BY ALL
        )
        SELECT season, game_pk, player_id,
               coalesce(pitching_outs, 0) AS pitching_outs,
               coalesce(hits_allowed, 0) AS hits_allowed,
               coalesce(walks_allowed, 0) AS walks_allowed,
               coalesce(strikeouts, 0) AS strikeout_total,
               coalesce(runs_allowed, 0) AS runs_allowed,
               coalesce(earned_runs, 0) AS earned_runs
        FROM faced
        FULL JOIN retired USING (season, game_pk, player_id)
        FULL JOIN charged USING (season, game_pk, player_id)
    """


def decisions_sql() -> SqlText:
    """One row per official win, loss or save: (season, Retrosheet id, decision)."""
    return " UNION ALL ".join(
        f"SELECT CAST(season AS INTEGER) AS season, {column} AS retro_id, '{name}' AS decision "
        f"FROM bronze.retro_games WHERE coalesce({column}, '') <> ''"
        for name, column in _DECISIONS.items()
    )


def pitcher_stats_sql() -> SqlText:
    """One row per (season, pitcher): decisions, innings, the counts allowed, ERA and WHIP."""
    decisions = ", ".join(
        f"count(*) FILTER (WHERE decision = '{name}') AS {name}" for name in _DECISIONS
    )
    counts = (
        "pitching_outs", "strikeout_total", "hits_allowed", "walks_allowed", "runs_allowed",
        "earned_runs",
    )  # fmt: skip
    sums = ", ".join(f"sum({name}) AS {name}" for name in counts)
    totals = ", ".join(
        f"CAST(CASE WHEN season IN (FROM covered) THEN coalesce({name}, 0) END AS INTEGER) "
        f"AS {name}"
        for name in counts
    )
    decided = ", ".join(
        f"CAST(CASE WHEN season IN (FROM published) THEN coalesce({name}, 0) END AS INTEGER) "
        f"AS {name}"
        for name in _DECISIONS
    )
    return f"""
        WITH covered AS ({_COVERED}),
        published AS ({_DECIDED}),
        pitchers AS (
            SELECT DISTINCT CAST(game_year AS INTEGER) AS season, pitcher AS player_id
            FROM silver.pitches
        ),
        lines AS (
            SELECT season, player_id, {sums}
            FROM ({pitching_lines_sql()}) GROUP BY ALL
        ),
        decided AS (
            SELECT season, mlbam_id AS player_id, {decisions}
            FROM ({decisions_sql()}) JOIN silver.player_xwalk USING (retro_id)
            GROUP BY ALL
        ),
        season_lines AS (
            SELECT season, player_id, {decided}, {totals}
            FROM pitchers
            LEFT JOIN lines USING (season, player_id)
            LEFT JOIN decided USING (season, player_id)
        )
        SELECT *,
               CAST(pitching_outs // 3 + (pitching_outs % 3) / 10 AS DOUBLE) AS innings_pitched,
               27 * earned_runs / nullif(pitching_outs, 0) AS era,
               3 * (hits_allowed + walks_allowed) / nullif(pitching_outs, 0) AS whip
        FROM season_lines
        ORDER BY season, player_id
    """


class SeasonStatsReport(BaseModel):
    """Grain, coverage and agreement with Retrosheet's totals, for the seasons with plays.

    Each ``*_gap`` is the largest share by which a season's league total differs from
    Retrosheet's.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    batter_rows: int
    pitcher_rows: int
    duplicate_grain: int
    games_without_plays: int
    decisions_without_a_row: int
    run_gap: float
    rbi_gap: float
    stolen_base_gap: float
    caught_stealing_gap: float
    earned_run_gap: float
    out_gap: float


def league_totals_sql() -> SqlText:
    """Each covered season's league totals: play-by-play beside Retrosheet."""
    return f"""
        WITH covered AS ({_COVERED}),
        runners AS (
            SELECT season,
                   count(*) FILTER (WHERE is_scoring_event) AS runs,
                   count(*) FILTER (WHERE is_scoring_event AND earned) AS earned_runs,
                   count(DISTINCT {_ATTEMPT}) FILTER (WHERE {_STEAL}) AS stolen_bases,
                   count(DISTINCT {_ATTEMPT}) FILTER (WHERE {_CAUGHT}) AS caught_stealing,
                   count(DISTINCT (game_pk, at_bat_index, runner_id)) FILTER (WHERE is_out) AS outs
            FROM bronze.mlb_pbp_runners GROUP BY season
        ),
        plays AS (SELECT season, sum(rbi) AS rbi FROM bronze.mlb_pbp_plays GROUP BY season),
        games AS (
            SELECT CAST(season AS INTEGER) AS season,
                   sum(away_score + home_score) AS runs, sum(length_outs) AS outs
            FROM bronze.retro_games GROUP BY 1
        ),
        batting AS (
            SELECT CAST(g.season AS INTEGER) AS season, sum(CAST(b.RBI AS INTEGER)) AS rbi,
                   sum(CAST(b.SB AS INTEGER)) AS stolen_bases,
                   sum(CAST(b.CS AS INTEGER)) AS caught_stealing
            FROM bronze.retro_batting b JOIN bronze.retro_games g USING (retrosheet_game_id)
            GROUP BY 1
        ),
        pitching AS (
            SELECT CAST(g.season AS INTEGER) AS season,
                   sum(CAST(p.individual_ER AS INTEGER)) AS earned_runs
            FROM bronze.retro_pitching p JOIN bronze.retro_games g USING (retrosheet_game_id)
            GROUP BY 1
        )
        SELECT max(abs(r.runs - g.runs) / g.runs) AS run_gap,
               max(abs(p.rbi - b.rbi) / b.rbi) AS rbi_gap,
               max(abs(r.stolen_bases - b.stolen_bases) / b.stolen_bases) AS stolen_base_gap,
               max(abs(r.caught_stealing - b.caught_stealing) / b.caught_stealing)
                   AS caught_stealing_gap,
               max(abs(r.earned_runs - q.earned_runs) / q.earned_runs) AS earned_run_gap,
               max(abs(r.outs - g.outs) / g.outs) AS out_gap
        FROM covered c
        LEFT JOIN runners r USING (season)
        LEFT JOIN plays p USING (season)
        LEFT JOIN games g USING (season)
        LEFT JOIN batting b USING (season)
        LEFT JOIN pitching q USING (season)
    """


def quality_report(connection: duckdb.DuckDBPyConnection) -> SeasonStatsReport:
    """The gates' inputs, read from the built tables and their sources."""
    row = connection.execute(
        f"""
        SELECT (SELECT count(*) FROM {BATTER_TABLE}), (SELECT count(*) FROM {PITCHER_TABLE}),
               (SELECT count(*) - count(DISTINCT (season, player_id)) FROM {BATTER_TABLE})
               + (SELECT count(*) - count(DISTINCT (season, player_id)) FROM {PITCHER_TABLE}),
               (SELECT count(*) FROM silver.games
                WHERE season IN ({_COVERED})
                  AND game_pk NOT IN (SELECT game_pk FROM bronze.mlb_pbp_plays)),
               (SELECT count(*) FROM ({decisions_sql()}) d
                LEFT JOIN silver.player_xwalk x USING (retro_id)
                WHERE d.season IN (SELECT season FROM {PITCHER_TABLE})
                  AND NOT EXISTS (SELECT 1 FROM {PITCHER_TABLE} t
                                  WHERE t.season = d.season AND t.player_id = x.mlbam_id))
        """
    ).fetchone()
    totals = connection.execute(league_totals_sql()).fetchone()
    assert row is not None and totals is not None
    names = [name for name in SeasonStatsReport.model_fields if name.endswith("_gap")]
    return SeasonStatsReport(
        batter_rows=int(row[0]), pitcher_rows=int(row[1]), duplicate_grain=int(row[2]),
        games_without_plays=int(row[3]), decisions_without_a_row=int(row[4]),
        **{name: float(value) for name, value in zip(names, totals, strict=True)},
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: SeasonStatsReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    batting = [
        range_rule("batter_rows", report.batter_rows, 8_000, 30_000),
        range_rule("duplicate_grain", report.duplicate_grain, 0, 0),
        range_rule("games_without_plays", report.games_without_plays, 0, 0),
        range_rule("run_gap", report.run_gap, 0.0, 0.001),
        range_rule("rbi_gap", report.rbi_gap, 0.0, 0.001),
        range_rule("stolen_base_gap", report.stolen_base_gap, 0.0, 0.005),
        range_rule("caught_stealing_gap", report.caught_stealing_gap, 0.0, 0.01),
    ]
    pitching = [
        range_rule("pitcher_rows", report.pitcher_rows, 8_000, 30_000),
        range_rule("decisions_without_a_row", report.decisions_without_a_row, 0, 0),
        range_rule("earned_run_gap", report.earned_run_gap, 0.0, 0.005),
        range_rule("out_gap", report.out_gap, 0.0, 0.001),
    ]
    enforce_quality_rules(connection, BATTER_TABLE, batting, persist=persist)
    enforce_quality_rules(connection, PITCHER_TABLE, pitching, persist=persist)


def build() -> None:
    """Build both tables in the warehouse and enforce their gates."""
    with connect() as connection:
        logger.info("Season totals")
        for table, sql in (
            (BATTER_TABLE, batter_stats_sql()),
            (PITCHER_TABLE, pitcher_stats_sql()),
        ):
            materialize_table(
                connection,
                TableBuild(
                    table=table,
                    layer="gold",
                    sources=SOURCES,
                    depends_on=DEPENDS_ON,
                    builder=BUILDER_COMMAND,
                ),
                sql,
            )
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the tables and enforce their gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Traditional season totals for the cards")
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    arguments = parser.parse_args(argv)
    if not arguments.report:
        build()
        return 0
    with connect(read_only=True) as connection:
        report = quality_report(connection)
        print(report.model_dump())
        enforce(connection, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
