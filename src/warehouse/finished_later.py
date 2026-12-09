"""Games finished on a later day, which no history may count.

A game suspended and resumed on a later day has every pitch, the resumed innings included,
filed under the day and time it started (Statcast's ``game_date``, ``silver.games.game_date``).
A history ordered by first pitch would let every game played between the start and the
resumption see innings, and a result, that had not happened yet. Fifty-six games are affected
(2000–2026); six of the thirty from 2016 on sat unfinished for 15 to 142 days (README §9 item 28).

The rule: such a game adds nothing to any history (rolling, cumulative, career, earlier-season,
league, park or rating), and it still gets its own pre-game values. Entering it at its finish
time instead would need each game to sit at two places in one ordered window.

``silver.finished_later`` lists them, one row per game, with the source that marks it:

* ``retrosheet``: Retrosheet's ``game_status = 'suspended'``, through ``silver.game_crosswalk``;
* ``first_pitch``: games ``bronze.mlb_first_pitch`` lists as played (``Final`` or
  ``Completed Early``) on more than one date (2000 on; it covers seasons Retrosheet has not
  published or the warehouse does not load). A second start time on the same date counts too:
  before 2016 MLB stamps some resumptions with a placeholder time that lands on the start date.

The SQL builders read it through :func:`counted_condition` and filter their window aggregates
with :data:`src.core.sql_helpers.COUNTED_FILTER`; the pandas builders use :func:`load_finished_later`. When the table
does not exist (a synthetic test warehouse) every game counts.

CLI
---
    python -m src.warehouse.finished_later   # build silver.finished_later
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb

from src.core.config import get_logger
from src.core.sql_helpers import ALL_COUNTED, SqlText, fetch_count, table_exists
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = ("src/warehouse/finished_later.py", "src/core/sql_helpers.py")
BUILDER_COMMAND: Final[str] = "python -m src.warehouse.finished_later"
TABLE: Final[str] = "silver.finished_later"
PLAYED_STATUSES_SQL: Final[SqlText] = "'Completed Early', 'Final'"
"""``bronze.mlb_first_pitch`` statuses of a played game; equal to
:data:`src.odds.odds_api.close.PLAYED_SQL` (tested), not imported so this table does not depend
on the odds modules."""


def finished_later_sql() -> SqlText:
    """``game_pk`` and ``source`` of every game finished on a later day (see the module docstring)."""
    return f"""
        WITH retrosheet AS (
            SELECT x.mlb_gamepk AS game_pk
            FROM bronze.retro_games r
            JOIN silver.game_crosswalk x USING (retrosheet_game_id)
            WHERE r.game_status = 'suspended' AND x.mlb_gamepk IS NOT NULL
        ),
        first_pitch AS (
            SELECT game_pk FROM bronze.mlb_first_pitch
            WHERE status IN ({PLAYED_STATUSES_SQL})
            GROUP BY game_pk
            HAVING count(DISTINCT local_date) > 1 OR count(DISTINCT scheduled_ts) > 1
        )
        SELECT CAST(game_pk AS BIGINT) AS game_pk,
               CASE WHEN game_pk IN (SELECT game_pk FROM retrosheet)
                         AND game_pk IN (SELECT game_pk FROM first_pitch) THEN 'both'
                    WHEN game_pk IN (SELECT game_pk FROM retrosheet) THEN 'retrosheet'
                    ELSE 'first_pitch' END AS source
        FROM (SELECT game_pk FROM retrosheet UNION SELECT game_pk FROM first_pitch)
        WHERE game_pk IN (SELECT game_pk FROM silver.games)
        ORDER BY game_pk
    """


def counted_sql(game_pk_column: str = "game_pk") -> SqlText:
    """SQL boolean: the game in ``game_pk_column`` counts toward histories."""
    return f"({game_pk_column} NOT IN (SELECT game_pk FROM {TABLE}))"


def counted_condition(
    connection: duckdb.DuckDBPyConnection, game_pk_column: str = "game_pk"
) -> SqlText:
    """:func:`counted_sql`, or :data:`ALL_COUNTED` when :data:`TABLE` is not built."""
    if table_exists(connection, *TABLE.split(".")):
        return counted_sql(game_pk_column)
    logger.warning("%s is not built: every game counts (%s)", TABLE, BUILDER_COMMAND)
    return ALL_COUNTED


def load_finished_later(connection: duckdb.DuckDBPyConnection) -> frozenset[int]:
    """The ``game_pk`` of every game in :data:`TABLE` (empty when it is not built)."""
    if not table_exists(connection, *TABLE.split(".")):
        logger.warning("%s is not built: every game counts (%s)", TABLE, BUILDER_COMMAND)
        return frozenset()
    return frozenset(
        int(game) for (game,) in connection.execute(f"SELECT game_pk FROM {TABLE}").fetchall()
    )


EXPECTED_GAMES: Final[tuple[int, int]] = (56, 66)
"""Games the gate accepts: the 56 of 2000–2026, plus room for a few each new season."""


def build() -> int:
    """Materialise :data:`TABLE` and check its size."""
    with connect() as connection:
        rows = materialize_table(
            connection,
            TableBuild(
                table=TABLE,
                layer="silver",
                sources=SOURCES,
                depends_on=(
                    "bronze.retro_games",
                    "silver.game_crosswalk",
                    "bronze.mlb_first_pitch",
                    "silver.games",
                ),
                builder=BUILDER_COMMAND,
            ),
            finished_later_sql(),
        )
        duplicates = fetch_count(
            connection, f"SELECT count(*) - count(DISTINCT game_pk) FROM {TABLE}"
        )
    if duplicates or not EXPECTED_GAMES[0] <= rows <= EXPECTED_GAMES[1]:
        raise ValueError(
            f"{TABLE}: {rows} games, {duplicates} duplicates (expected {EXPECTED_GAMES})"
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    """Build :data:`TABLE`."""
    argparse.ArgumentParser(description="Games finished on a later day").parse_args(argv)
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
