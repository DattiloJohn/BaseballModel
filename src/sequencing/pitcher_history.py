"""Cross-game history for sequencing: what a pitcher has thrown and what a batter has seen.

Two tables, both trailing counts that end **before** the game (``1 PRECEDING``), taken over a
fixed number of the entity's previous games, a game finished on a later day adding nothing
(``FILTER (WHERE counted)``, README §4):

* ``gold.pitcher_pitch_mix_prior``, grain ``(pitcher, game_pk)``: the pitcher's previous
  :attr:`HistorySettings.pitcher_games` games' pitch counts by class (``n_all_<class>``), by
  batter side (``n_<L|R>_<class>``), by count group (``n_<group>_<class>``) and by the previous
  pitch of the plate appearance (``n_from_<prev>_to_<class>``, the first-order transitions).
* ``gold.batter_pitch_seen_prior``, grain ``(batter, game_pk)``: the batter's previous
  :attr:`HistorySettings.batter_games` games' pitches seen, swings and whiffs by class
  (``n_seen_``, ``n_swing_``, ``n_whiff_``) and the pitches seen from each pitcher hand.

Counts, not rates, are stored: shrinking a count toward its parent (a count group toward the
pitcher's whole mix, the pitcher toward the league) is a modelling choice that
:mod:`src.sequencing.priors` makes and tests, and a table of counts can serve any of them. The
window is a number of games (``ROWS``, not a date range: DuckDB's date-range sums misbehave at
several threads, README §9) and crosses seasons, so a pitcher's April rests on last year.

CLI
---
    python -m src.sequencing.pitcher_history           # build both tables and enforce the gates
    python -m src.sequencing.pitcher_history --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import SqlText
from src.sequencing.pitch_types import COUNT_GROUPS, PITCH_CLASSES
from src.sequencing.sequence_table import TABLE as SEQUENCE_TABLE
from src.warehouse.finished_later import TABLE as FINISHED_LATER_TABLE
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

PITCHER_TABLE: Final[str] = "gold.pitcher_pitch_mix_prior"
BATTER_TABLE: Final[str] = "gold.batter_pitch_seen_prior"
BUILDER_COMMAND: Final[str] = "python -m src.sequencing.pitcher_history"
SOURCES: Final[tuple[str, ...]] = (
    "src/sequencing/pitcher_history.py",
    "src/sequencing/sequence_table.py",
    "src/sequencing/pitch_types.py",
    "src/analysis/analytics_schemas.py",
    "src/analysis/stat_stability.py",
    "src/pitch_metrics/swing_timing.py",
    "src/players/batter_card.py",
    "src/players/batter_rates.py",
    "src/players/player_slots.py",
    "src/statcast/pitch_trajectory.py",
    "src/statcast/statcast_sql.py",
    "src/warehouse/finished_later.py",
    "src/core/functions.py",
    "src/core/sql_helpers.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (SEQUENCE_TABLE, FINISHED_LATER_TABLE)
SIDES: Final[tuple[str, ...]] = ("L", "R")


class HistorySettings(BaseModel):
    """Window lengths in games (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    pitcher_games: int = 40
    """A pitcher's previous games: about 1.3 seasons of starts, 0.7 of relief work."""
    batter_games: int = 100
    """A batter's previous games: about two thirds of a season."""


SETTINGS: Final[HistorySettings] = HistorySettings()


def pitcher_count_columns() -> dict[str, SqlText]:
    """Pitcher-game count columns: name to the SQL condition that makes a pitch count."""
    columns: dict[str, SqlText] = {}
    for name in PITCH_CLASSES:
        columns[f"n_all_{name.lower()}"] = f"cur_class = '{name}'"
        for side in SIDES:
            columns[f"n_{side.lower()}_{name.lower()}"] = (
                f"cur_class = '{name}' AND stand = '{side}'"
            )
        for group in COUNT_GROUPS:
            columns[f"n_{group}_{name.lower()}"] = (
                f"cur_class = '{name}' AND count_group = '{group}'"
            )
        for previous in PITCH_CLASSES:
            columns[f"n_from_{previous.lower()}_to_{name.lower()}"] = (
                f"cur_class = '{name}' AND prev1_class = '{previous}'"
            )
    return columns


def batter_count_columns() -> dict[str, SqlText]:
    """Batter-game count columns: pitches seen, swings and whiffs by class, seen by hand."""
    columns: dict[str, SqlText] = {}
    for name in PITCH_CLASSES:
        columns[f"n_seen_{name.lower()}"] = f"cur_class = '{name}'"
        columns[f"n_swing_{name.lower()}"] = f"cur_class = '{name}' AND cur_swing = 1"
        columns[f"n_whiff_{name.lower()}"] = f"cur_class = '{name}' AND cur_whiff = 1"
        for side in SIDES:
            columns[f"n_vs_{side.lower()}_{name.lower()}"] = (
                f"cur_class = '{name}' AND p_throws = '{side}'"
            )
    return columns


def history_sql(entity: str, columns: dict[str, SqlText], games: int, counted: SqlText) -> SqlText:
    """SQL: each ``entity``-game's counts over the previous ``games`` counted games.

    Args:
        entity: ``pitcher`` or ``batter``.
        columns: count column name to the condition a pitch must meet.
        games: Window length in the entity's own games.
        counted: Condition on ``game_pk`` true for games that count toward histories.
    """
    line_sums = ",\n               ".join(
        f"sum(CAST({condition} AS INTEGER)) AS {name}" for name, condition in columns.items()
    )
    window_sums = ",\n               ".join(
        f"coalesce(sum({name}) FILTER (WHERE counted) OVER w, 0) AS {name}" for name in columns
    )
    return f"""
        WITH lines AS (
            SELECT {entity}, game_pk, min(game_start) AS game_start, min(season) AS season,
                   CAST({counted} AS BOOLEAN) AS counted,
                   {line_sums}
            FROM {SEQUENCE_TABLE}
            GROUP BY {entity}, game_pk
        )
        SELECT {entity}, game_pk, game_start, season,
               coalesce(count(*) FILTER (WHERE counted) OVER w, 0) AS prior_games,
               {window_sums}
        FROM lines
        WINDOW w AS (PARTITION BY {entity} ORDER BY game_start, game_pk
                     ROWS BETWEEN {games} PRECEDING AND 1 PRECEDING)
        ORDER BY game_start, game_pk, {entity}
    """


class HistoryReport(BaseModel):
    """What the build gates read from one history table."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    duplicate_grain: int
    first_game_with_history: int
    """Rows with no prior games that still carry counts (must be 0)."""
    window_too_long: int
    """Rows with more prior games than the window allows (must be 0)."""
    context_mismatch: int
    """Rows whose count groups or sides do not add up to the whole mix (pitcher table; 0)."""


def quality_report(
    connection: duckdb.DuckDBPyConnection, table: str, entity: str, games: int
) -> HistoryReport:
    """Measure the gates on one built history table."""
    first = "n_all_" if entity == "pitcher" else "n_seen_"
    total = " + ".join(f"{first}{name.lower()}" for name in PITCH_CLASSES)
    if entity == "pitcher":
        by_group = " + ".join(
            f"n_{group}_{name.lower()}" for group in COUNT_GROUPS for name in PITCH_CLASSES
        )
        by_side = " + ".join(
            f"n_{side.lower()}_{name.lower()}" for side in SIDES for name in PITCH_CLASSES
        )
        mismatch = f"sum(CAST(({total}) <> ({by_group}) OR ({total}) <> ({by_side}) AS INTEGER))"
    else:
        by_hand = " + ".join(
            f"n_vs_{side.lower()}_{name.lower()}" for side in SIDES for name in PITCH_CLASSES
        )
        mismatch = f"sum(CAST(({total}) <> ({by_hand}) AS INTEGER))"
    row = connection.execute(
        f"""SELECT count(*), count(*) - (SELECT count(*) FROM
                      (SELECT DISTINCT {entity}, game_pk FROM {table})),
                   sum(CAST(prior_games = 0 AND ({total}) > 0 AS INTEGER)),
                   sum(CAST(prior_games > {games} AS INTEGER)), {mismatch}
            FROM {table}"""
    ).fetchone()
    assert row is not None
    return HistoryReport(
        rows=int(row[0]), duplicate_grain=int(row[1]), first_game_with_history=int(row[2]),
        window_too_long=int(row[3]), context_mismatch=int(row[4]),
    )  # fmt: skip


def gate_rules(report: HistoryReport) -> list[QualityRule]:
    """The gates: grain, no look-ahead into the game itself, window length, consistency."""
    return zero_rules(
        report,
        ("duplicate_grain", "first_game_with_history", "window_too_long", "context_mismatch"),
    )


def build(settings: HistorySettings = SETTINGS) -> None:
    """Materialise both tables, then enforce their gates."""
    specs = (
        (PITCHER_TABLE, "pitcher", pitcher_count_columns(), settings.pitcher_games),
        (BATTER_TABLE, "batter", batter_count_columns(), settings.batter_games),
    )
    with connect() as connection:
        counted = counted_condition(connection)
        for table, entity, columns, games in specs:
            materialize_table(
                connection,
                TableBuild(
                    table=table, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON,
                    builder=BUILDER_COMMAND,
                ),
                history_sql(entity, columns, games, counted),
            )  # fmt: skip
            report = quality_report(connection, table, entity, games)
            enforce_quality_rules(connection, table, gate_rules(report), persist=True)


def main(argv: list[str] | None = None) -> int:
    """Build the tables and enforce their gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Pitcher and batter pitch history")
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    arguments = parser.parse_args(argv)
    if not arguments.report:
        build()
        return 0
    with connect(read_only=True) as connection:
        for table, entity, games in (
            (PITCHER_TABLE, "pitcher", SETTINGS.pitcher_games),
            (BATTER_TABLE, "batter", SETTINGS.batter_games),
        ):
            report = quality_report(connection, table, entity, games)
            print(table, report.model_dump())
            enforce_quality_rules(connection, table, gate_rules(report), persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
