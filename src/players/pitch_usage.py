"""``gold.pitcher_pitch_usage``: how often a pitcher throws each pitch to each side, and its runs.

The table behind the "Pitch usage" panel of the pitcher card on the Baseball Analysis page, laid
out like the one on Baseball Savant's player page: one row per (season, pitcher, pitch type,
batter side) from the regular-season pitches of ``silver.pitches`` that carry a pitch type, other
than pitchouts and unidentified pitches.

**Not a model input.** A row describes the whole season it is filed under.

**Rules**, read off Savant for 2026 (six player pages and the pitch-type file, 2026-11-29):

* knuckle curves (``KC``) and slow curves (``CS``) count as curveballs (``CU``);
* pitchouts and unidentified pitches count nowhere (with them left out, the usage shares match all
  3,738 rows of the 2026 pitch-type file);
* a pitch type is ``listed`` when it is at least :data:`LISTED_SHARE` percent of the pitcher's
  pitches (types at 0.35% and 0.45% were absent from the pages, one at 0.52% was shown, so the cut
  is inferred);
* types are ordered by their share of all pitches;
* ``usage`` is the type's share of the pitches thrown to that side, unlisted types included; it
  prints as a whole percent, ``<1%`` when that rounds to nothing and ``0%`` when none was thrown;
* ``run_value`` is the unrounded sum of ``delta_pitcher_run_exp`` (positive is good for the
  pitcher), printed signed and rounded once; a side with none of the type prints ``0``.

Savant's pages were checked for 2026 only; earlier seasons follow the same rules unchecked.

CLI
---
    python -m src.players.pitch_usage            # build and enforce the gates
    python -m src.players.pitch_usage --report   # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, sql_in_list
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.pitcher_pitch_usage"
BUILDER_COMMAND: Final[str] = "python -m src.players.pitch_usage"
SOURCES: Final[tuple[str, ...]] = (
    "src/players/pitch_usage.py",
    "src/core/sql_helpers.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = ("silver.pitches",)
LISTED_SHARE: Final[float] = 0.5
"""The least percent of a pitcher's typed pitches a pitch type needs to be listed."""
CURVEBALL_TYPES: Final[tuple[str, ...]] = ("KC", "CS")
"""Counted with the curveball, as Savant's player page does."""
EXCLUDED_TYPES: Final[tuple[str, ...]] = ("PO", "UN")
"""Pitchouts and unidentified pitches: not counted, as in Savant's pitch-type file."""
PITCH_NAMES: Final[dict[str, str]] = {
    "FF": "4-Seam", "SI": "Sinker", "FC": "Cutter", "CH": "Change", "FS": "Split",
    "FO": "Forkball", "SC": "Screwball", "CU": "Curve", "SL": "Slider", "ST": "Sweeper",
    "SV": "Slurve", "KN": "Knuckle", "EP": "Eephus", "FA": "Fastball",
}  # fmt: skip
"""Short pitch names as Savant prints them; a code without one is shown as it is."""


def pitch_usage_sql() -> SqlText:
    """SELECT for :data:`TABLE`, from ``silver.pitches`` (one thread gives bit-identical sums)."""
    names = " ".join(f"WHEN '{code}' THEN '{name}'" for code, name in PITCH_NAMES.items())
    return f"""
        WITH typed AS (
            SELECT CAST(year(game_date) AS INTEGER) AS season,
                   CAST(pitcher AS BIGINT) AS player_id,
                   CASE WHEN pitch_type IN {sql_in_list(CURVEBALL_TYPES)} THEN 'CU'
                        ELSE pitch_type END AS pitch_type,
                   stand AS batter_side, delta_pitcher_run_exp AS runs
            FROM silver.pitches
            WHERE pitch_type IS NOT NULL AND pitch_type NOT IN {sql_in_list(EXCLUDED_TYPES)}
        ), types AS (
            SELECT season, player_id, pitch_type, count(*) AS type_pitches
            FROM typed GROUP BY season, player_id, pitch_type
        ), ordered AS (
            SELECT *, sum(type_pitches) OVER (PARTITION BY season, player_id) AS season_pitches,
                   row_number() OVER (PARTITION BY season, player_id
                                      ORDER BY type_pitches DESC, pitch_type) AS pitch_order
            FROM types
        ), sides AS (
            SELECT season, player_id, batter_side, count(*) AS side_pitches
            FROM typed GROUP BY season, player_id, batter_side
        ), cells AS (
            SELECT season, player_id, pitch_type, batter_side, count(*) AS pitches,
                   fsum(runs) AS runs
            FROM typed GROUP BY season, player_id, pitch_type, batter_side
        ), grid AS (
            SELECT o.*, h.batter_side, coalesce(s.side_pitches, 0) AS side_pitches,
                   coalesce(c.pitches, 0) AS pitches, coalesce(c.runs, 0.0) AS run_value
            FROM ordered AS o
            CROSS JOIN (VALUES ('L'), ('R')) AS h(batter_side)
            LEFT JOIN sides AS s USING (season, player_id, batter_side)
            LEFT JOIN cells AS c USING (season, player_id, pitch_type, batter_side)
        ), measured AS (
            SELECT *, 100.0 * type_pitches / season_pitches AS season_share,
                   100.0 * pitches / nullif(side_pitches, 0) AS usage,
                   CAST(round(run_value) AS INTEGER) AS whole_runs
            FROM grid
        )
        SELECT season, player_id, pitch_type,
               CASE pitch_type {names} ELSE pitch_type END AS pitch_name,
               CAST(pitch_order AS INTEGER) AS pitch_order,
               season_share >= {LISTED_SHARE} AS listed,
               CAST(season_pitches AS INTEGER) AS season_pitches,
               CAST(type_pitches AS INTEGER) AS type_pitches, season_share, batter_side,
               CAST(side_pitches AS INTEGER) AS side_pitches,
               CAST(pitches AS INTEGER) AS pitches, usage,
               CASE WHEN pitches = 0 THEN '0%'
                    WHEN round(usage) = 0 THEN '<1%'
                    ELSE CAST(CAST(round(usage) AS INTEGER) AS VARCHAR) || '%'
               END AS usage_display,
               run_value,
               CASE WHEN whole_runs > 0 THEN '+' || CAST(whole_runs AS VARCHAR)
                    ELSE CAST(whole_runs AS VARCHAR) END AS run_value_display
        FROM measured
        ORDER BY season, player_id, pitch_order, batter_side
    """


class UsageReport(BaseModel):
    """Grain and consistency checks on the table."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    duplicate_grain: int
    one_sided: int
    """Pitcher-season pitch types without a row for each side."""
    side_share_off: int
    """Faced sides whose usage over every pitch type is not 100 percent."""
    pitch_count_off: int
    """Pitcher-seasons whose cells do not add up to the typed pitches."""
    listed_share: float
    """The share of pitches thrown that belong to a listed type, in percent."""


def quality_report(connection: duckdb.DuckDBPyConnection) -> UsageReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT (SELECT count(*) FROM {TABLE}),
               (SELECT count(*) - count(DISTINCT (season, player_id, pitch_type, batter_side))
                FROM {TABLE}),
               (SELECT count(*) FROM (SELECT 1 FROM {TABLE}
                    GROUP BY season, player_id, pitch_type HAVING count(*) <> 2)),
               (SELECT count(*) FROM (SELECT 1 FROM {TABLE} WHERE side_pitches > 0
                    GROUP BY season, player_id, batter_side
                    HAVING abs(sum(usage) - 100) > 1e-6)),
               (SELECT count(*) FROM (SELECT 1 FROM {TABLE} GROUP BY season, player_id
                    HAVING sum(pitches) <> max(season_pitches))),
               (SELECT 100.0 * sum(pitches) FILTER (WHERE listed) / sum(pitches) FROM {TABLE})
        """
    ).fetchone()
    assert row is not None
    return UsageReport(
        rows=int(row[0]), duplicate_grain=int(row[1]), one_sided=int(row[2]),
        side_share_off=int(row[3]), pitch_count_off=int(row[4]), listed_share=float(row[5]),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: UsageReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows", report.rows, 50_000, 200_000),
        range_rule("duplicate_grain", report.duplicate_grain, 0, 0),
        range_rule("one_sided", report.one_sided, 0, 0),
        range_rule("side_share_off", report.side_share_off, 0, 0),
        range_rule("pitch_count_off", report.pitch_count_off, 0, 0),
        range_rule("listed_share", report.listed_share, 99.0, 100.0),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def materialize(connection: duckdb.DuckDBPyConnection) -> int:
    """Write :data:`TABLE` on one DuckDB thread and record its build."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        build = TableBuild(
            table=TABLE,
            layer="gold",
            sources=SOURCES,
            depends_on=DEPENDS_ON,
            builder=BUILDER_COMMAND,
        )
        return materialize_table(connection, build, pitch_usage_sql())
    finally:
        connection.execute(f"SET threads = {threads}")


def build() -> None:
    """Build the table in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Pitch usage")
        materialize(connection)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Pitch usage by batter side")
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
