"""Corrected versions of the platoon inputs the V2 model already reads (experiments only).

``platinum.lineup_features`` builds its platoon columns from season-to-date splits: a hitter's
``woba_vs_L_eb`` / ``woba_vs_R_eb`` shrink toward his own overall wOBA (as if there were no
platoon gap), the starters' ``xwoba_allowed_vs_L/R`` are raw, and the starter's hand is a
full-sample ``mode(p_throws)``. This module rebuilds the same columns, with the same meaning,
from :mod:`src.players.platoon_splits` (as-of hands, career splits shrunk toward the frozen
league gaps), so an experiment can swap them in place of the current ones.

=====================================  ==============================================
Table                                  Grain and content
=====================================  ==============================================
``gold.platoon_corrected_inputs``      one row per game of ``gold.pitcher_game_stats``:
                                       each corrected column under a ``pfix_<group>__``
                                       prefix
=====================================  ==============================================

Groups (each column replaces the V2 column named after the prefix)
------------------------------------------------------------------
``hand``
    ``lineup_woba_vs_sp`` and ``net_matchup_woba`` from the current ``woba_vs_L_eb`` /
    ``woba_vs_R_eb``, with the starter's hand as of the game (earlier pitches only). Unknown
    hand: the hitter's overall ``woba_eb``.
``offset_lineup``
    The same two columns from the hitter's current level ``woba_eb`` plus his shrunk career
    split: ``+ p_same * split_eb`` against an opposite-handed starter, ``- p_opp * split_eb``
    against a same-handed one, so his two split rates average back to the level. A switch
    hitter's opposite-hand split is the one against right-handers (as in
    :mod:`~src.players.platoon_splits`), so against a left-hander he takes his "same" rate.
    Unknown hitter or starter hand: the level alone.
``offset_starter``
    ``SP_xwoba_allowed_vs_L/R`` (home, away, difference) from the starter's level
    ``xwoba_allowed_eb`` plus his shrunk career split offset by the same rule (his
    opposite-hand hitters ``+ p_same * split_eb``). Unknown hand: the level for both.
``rates_lineup`` / ``rates_starter``
    The same columns from :data:`~src.players.platoon_splits.PLAYER_TABLE`'s split rates
    ``xwoba_opp_eb`` / ``xwoba_same_eb`` directly (career level, expected wOBA). Unknown
    hitter hand: the league prior; unknown starter hand: the hitter's ``level_eb``, and NULL
    for the starter's own columns.

A hitter without a ``gold.batter_game_stats`` row takes the league prior as his level, as in
``lineup_pipeline``. Lineup averages weight slots by
:data:`~src.core.functions.SLOT_PA_WEIGHTS`; every value is rounded to 4 places, like the columns
it replaces.

Leakage: every input is a lag-1 row (``batter_game_stats``, ``pitcher_game_stats``,
``platoon_player_game``) or the posted lineup.

CLI
---
    python -m src.players.platoon_corrected            # build the table and run the gates
    python -m src.players.platoon_corrected --report   # print the gates (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.functions import LEAGUE_WOBA_PRIOR, SLOT_PA_WEIGHTS
from src.core.sql_helpers import SqlText, fetch_count, fetch_optional_float, table_exists
from src.players.platoon_splits import PLAYER_TABLE
from src.statcast.coverage import PITCHES_FIRST_SEASON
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
    "src/players/platoon_corrected.py",
    "src/players/platoon_splits.py",
    "src/players/player_features.py",
    "src/players/batter_rates.py",
    "src/core/functions.py",
    "src/core/sql_helpers.py",
    "src/core/lightgbm_params.py",
    "src/statcast/statcast_sql.py",
    "src/warehouse/finished_later.py",
    "src/statcast/coverage.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.players.platoon_corrected"
TABLE: Final[str] = "gold.platoon_corrected_inputs"

CorrectionGroup = Literal[
    "hand", "offset_lineup", "offset_starter", "rates_lineup", "rates_starter"
]
LINEUP_TARGETS: Final[tuple[str, ...]] = (
    "home_lineup_woba_vs_sp",
    "away_lineup_woba_vs_sp",
    "net_matchup_woba",
)
STARTER_TARGETS: Final[tuple[str, ...]] = (
    "home_SP_xwoba_allowed_vs_L",
    "away_SP_xwoba_allowed_vs_L",
    "home_SP_xwoba_allowed_vs_R",
    "away_SP_xwoba_allowed_vs_R",
    "SP_xwoba_allowed_vs_L_diff",
    "SP_xwoba_allowed_vs_R_diff",
)
GROUP_TARGETS: Final[dict[CorrectionGroup, tuple[str, ...]]] = {
    "hand": LINEUP_TARGETS,
    "offset_lineup": LINEUP_TARGETS,
    "offset_starter": STARTER_TARGETS,
    "rates_lineup": LINEUP_TARGETS,
    "rates_starter": STARTER_TARGETS,
}
"""The current model columns each group replaces."""


def corrected_column(group: CorrectionGroup, target: str) -> str:
    """The name of ``group``'s replacement for the model column ``target``."""
    return f"pfix_{group}__{target}"


GROUP_REPLACEMENTS: Final[dict[CorrectionGroup, dict[str, str]]] = {
    group: {corrected_column(group, target): target for target in targets}
    for group, targets in GROUP_TARGETS.items()
}
"""Per group: replacement column -> the model column it replaces."""

MODEL_COLUMNS: Final[tuple[str, ...]] = tuple(
    column for replacements in GROUP_REPLACEMENTS.values() for column in replacements
)
"""Every column a model may read from :data:`TABLE`."""


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def _offset(level: str, opposite: str, row: str) -> SqlText:
    """``level`` moved by ``row``'s shrunk split toward his opposite- or same-hand rate."""
    total = f"({row}.pa_same + {row}.pa_opp)"
    return (
        f"CASE WHEN {opposite} THEN {level} + {row}.pa_same / {total} * {row}.split_eb "
        f"ELSE {level} - {row}.pa_opp / {total} * {row}.split_eb END"
    )


def hitter_values_sql() -> SqlText:
    """One row per lineup slot: its weight and each group's value against the opposing starter."""
    weights = ", ".join(f"({slot}, {weight})" for slot, weight in SLOT_PA_WEIGHTS.items())
    prior = LEAGUE_WOBA_PRIOR
    level = f"coalesce(b.woba_eb, {prior})"
    # his opposite-hand split: a switch hitter's is the one against right-handers
    opposite = "(CASE WHEN h.hand = 'S' THEN sp.hand = 'R' ELSE h.hand <> sp.hand END)"
    known = "h.hand IS NOT NULL AND sp.hand IS NOT NULL"
    return f"""
        WITH slot_w(batting_order, w) AS (VALUES {weights}),
        starters AS (
            SELECT p.game_pk, p.is_home, s.hand
            FROM gold.pitcher_game_stats p
            LEFT JOIN {PLAYER_TABLE} s
                   ON s.game_pk = p.game_pk AND s.player_id = p.mlbam_id
                  AND s.role = 'pitcher' AND s.is_home = p.is_home
        )
        SELECT l.game_pk, l.is_home, l.batting_order, w.w,
               CASE WHEN sp.hand = 'L' THEN coalesce(b.woba_vs_L_eb, b.woba_eb, {prior})
                    WHEN sp.hand = 'R' THEN coalesce(b.woba_vs_R_eb, b.woba_eb, {prior})
                    ELSE {level} END AS v_hand,
               CASE WHEN {known} THEN {_offset(level, opposite, "h")}
                    ELSE {level} END AS v_offset,
               CASE WHEN h.hand IS NULL THEN {prior}
                    WHEN sp.hand IS NULL THEN h.level_eb
                    WHEN {opposite} THEN h.xwoba_opp_eb
                    ELSE h.xwoba_same_eb END AS v_rates
        FROM silver.lineup_actual l
        JOIN slot_w w USING (batting_order)
        JOIN starters sp ON sp.game_pk = l.game_pk AND sp.is_home <> l.is_home
        LEFT JOIN gold.batter_game_stats b ON b.mlbam_id = l.mlbam_id AND b.game_pk = l.game_pk
        LEFT JOIN {PLAYER_TABLE} h
               ON h.game_pk = l.game_pk AND h.player_id = l.mlbam_id
              AND h.role = 'batter' AND h.is_home = l.is_home
    """


def starter_values_sql() -> SqlText:
    """One row per starter: his corrected expected wOBA allowed vs left- and right-handed hitters."""

    def versus(side: Literal["L", "R"]) -> tuple[str, str]:
        # against hitters of his own hand he is "same"; against the other hand, "opposite"
        offset = _offset("p.xwoba_allowed_eb", f"s.hand <> '{side}'", "s")
        rate = f"CASE WHEN s.hand = '{side}' THEN s.xwoba_same_eb ELSE s.xwoba_opp_eb END"
        return (
            f"CASE WHEN s.hand IS NULL THEN p.xwoba_allowed_eb ELSE {offset} END",
            f"CASE WHEN s.hand IS NOT NULL THEN {rate} END",
        )

    offset_l, rate_l = versus("L")
    offset_r, rate_r = versus("R")
    return f"""
        SELECT p.game_pk, p.is_home,
               {offset_l} AS offset_vs_L, {offset_r} AS offset_vs_R,
               {rate_l} AS rates_vs_L, {rate_r} AS rates_vs_R
        FROM gold.pitcher_game_stats p
        LEFT JOIN {PLAYER_TABLE} s
               ON s.game_pk = p.game_pk AND s.player_id = p.mlbam_id
              AND s.role = 'pitcher' AND s.is_home = p.is_home
    """


def _home_away_sql(value: str, home: str, away: str, difference: str) -> SqlText:
    """Home and away ``value`` of a per-(game, side) row set, and home minus away."""
    home_value = f"max(CASE WHEN is_home THEN {value} END)"
    away_value = f"max(CASE WHEN NOT is_home THEN {value} END)"
    return (
        f"{home_value} AS {home}, {away_value} AS {away}, "
        f"round({home_value} - {away_value}, 4) AS {difference}"
    )


LINEUP_VALUES: Final[dict[CorrectionGroup, str]] = {
    "hand": "v_hand",
    "offset_lineup": "v_offset",
    "rates_lineup": "v_rates",
}
"""Each lineup group's per-hitter value in :func:`hitter_values_sql`."""
STARTER_VALUES: Final[dict[CorrectionGroup, str]] = {
    "offset_starter": "offset",
    "rates_starter": "rates",
}
"""Each starter group's value prefix in :func:`starter_values_sql`."""


def table_sql() -> SqlText:
    """SELECT for :data:`TABLE`: one row per game, every group's replacement columns."""
    means = ", ".join(
        f"round(sum(w * {value} ORDER BY batting_order) / sum(w), 4) AS {group}_value"
        for group, value in LINEUP_VALUES.items()
    )
    lineup_pivots = ", ".join(
        _home_away_sql(f"{group}_value", *(corrected_column(group, t) for t in LINEUP_TARGETS))
        for group in LINEUP_VALUES
    )
    starter_pivots = ", ".join(
        _home_away_sql(
            f"round({prefix}_vs_{side}, 4)",
            corrected_column(group, f"home_SP_xwoba_allowed_vs_{side}"),
            corrected_column(group, f"away_SP_xwoba_allowed_vs_{side}"),
            corrected_column(group, f"SP_xwoba_allowed_vs_{side}_diff"),
        )
        for group, prefix in STARTER_VALUES.items()
        for side in ("L", "R")
    )
    return f"""
        WITH sides AS (
            SELECT game_pk, is_home, {means}
            FROM ({hitter_values_sql()}) GROUP BY game_pk, is_home
        ),
        lineup AS (SELECT game_pk, {lineup_pivots} FROM sides GROUP BY game_pk),
        starter AS (
            SELECT game_pk, {starter_pivots}
            FROM ({starter_values_sql()}) GROUP BY game_pk
        )
        SELECT g.game_pk, CAST(g.season AS SMALLINT) AS season,
               lineup.* EXCLUDE (game_pk), starter.* EXCLUDE (game_pk)
        FROM (SELECT DISTINCT game_pk, season FROM gold.pitcher_game_stats) g
        JOIN lineup USING (game_pk)
        JOIN starter USING (game_pk)
        ORDER BY g.game_pk
    """


def load_game_features(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame | None:
    """The model columns by ``game_pk``, or ``None`` when :data:`TABLE` is not built."""
    if not table_exists(connection, "gold", TABLE.split(".")[1]):
        return None
    return connection.execute(f"SELECT game_pk, {', '.join(MODEL_COLUMNS)} FROM {TABLE}").df()


# ---------------------------------------------------------------------------
# Build and data quality
# ---------------------------------------------------------------------------
def build_table(connection: duckdb.DuckDBPyConnection) -> None:
    """Materialise :data:`TABLE`."""
    materialize_table(
        connection,
        TableBuild(
            table=TABLE,
            layer="gold",
            sources=SOURCES,
            depends_on=(
                "gold.batter_game_stats",
                "gold.pitcher_game_stats",
                PLAYER_TABLE,
                "silver.lineup_actual",
            ),
            builder=BUILDER_COMMAND,
        ),
        table_sql(),
    )


class CorrectedQualityReport(BaseModel):
    """Coverage and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    duplicate_games: int
    games_missing: int
    """Games of ``gold.pitcher_game_stats`` without a row."""
    rows_2020: int
    null_lineup_values: int
    """Rows with a NULL lineup column (every hitter always has a value)."""
    null_offset_starter_values: int
    lineup_out_of_range: int
    """Lineup values outside [0.2, 0.45]."""
    starter_out_of_range: int
    """Non-NULL starter values outside [0.15, 0.5]."""
    null_rates_starter_share: float | None
    mean_offset_lineup: float | None
    mean_rates_lineup: float | None


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_games",
    "games_missing",
    "rows_2020",
    "null_lineup_values",
    "null_offset_starter_values",
    "lineup_out_of_range",
    "starter_out_of_range",
)


def _columns(groups: tuple[CorrectionGroup, ...], sided: bool) -> list[str]:
    """The groups' columns; with ``sided`` the home and away values only (no differences)."""
    return [
        corrected_column(group, target)
        for group in groups
        for target in GROUP_TARGETS[group]
        if not sided or target.startswith(("home_", "away_"))
    ]


def quality_report(connection: duckdb.DuckDBPyConnection) -> CorrectedQualityReport:
    """Evaluate the gates on the built table."""
    lineup = _columns(("hand", "offset_lineup", "rates_lineup"), sided=False)
    lineup_sided = _columns(("hand", "offset_lineup", "rates_lineup"), sided=True)
    offset_starter = _columns(("offset_starter",), sided=False)
    starter_sided = _columns(("offset_starter", "rates_starter"), sided=True)
    rates_sided = _columns(("rates_starter",), sided=True)

    def count(where: str) -> int:
        return fetch_count(connection, f"SELECT count(*) FROM {TABLE} WHERE {where}")

    return CorrectedQualityReport(
        duplicate_games=fetch_count(
            connection, f"SELECT count(*) - count(DISTINCT game_pk) FROM {TABLE}"
        ),
        games_missing=fetch_count(
            connection,
            "SELECT count(DISTINCT game_pk) FROM gold.pitcher_game_stats "
            f"WHERE game_pk NOT IN (SELECT game_pk FROM {TABLE})",
        ),
        rows_2020=count("season = 2020"),
        null_lineup_values=count(" OR ".join(f"{c} IS NULL" for c in lineup)),
        null_offset_starter_values=count(" OR ".join(f"{c} IS NULL" for c in offset_starter)),
        lineup_out_of_range=count(
            " OR ".join(f"NOT ({c} BETWEEN 0.2 AND 0.45)" for c in lineup_sided)
        ),
        starter_out_of_range=count(
            " OR ".join(f"NOT ({c} BETWEEN 0.15 AND 0.5)" for c in starter_sided)
        ),
        null_rates_starter_share=fetch_optional_float(
            connection,
            f"SELECT avg(({' OR '.join(f'{c} IS NULL' for c in rates_sided)})::INTEGER) "
            f"FROM {TABLE} WHERE season >= {PITCHES_FIRST_SEASON}",
        ),
        mean_offset_lineup=fetch_optional_float(
            connection, f"SELECT avg({lineup_sided[2]}) FROM {TABLE}"
        ),
        mean_rates_lineup=fetch_optional_float(
            connection, f"SELECT avg({lineup_sided[4]}) FROM {TABLE}"
        ),
    )


def enforce(
    connection: duckdb.DuckDBPyConnection, report: CorrectedQualityReport, persist: bool = True
) -> None:
    """Fail unless ``report`` passes every gate.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        *zero_rules(report, QUALITY_ZERO_CHECKS),
        range_rule("null_rates_starter_share", report.null_rates_starter_share, 0.0, 0.05),
        range_rule("mean_offset_lineup", report.mean_offset_lineup, 0.29, 0.35),
        range_rule("mean_rates_lineup", report.mean_rates_lineup, 0.29, 0.35),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build the table and enforce its gates."""
    with connect() as connection:
        logger.info("Corrected platoon inputs")
        build_table(connection)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates; ``--report`` only prints the gates."""
    parser = argparse.ArgumentParser(description="Corrected platoon inputs")
    parser.add_argument("--report", action="store_true", help="print the gates")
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
