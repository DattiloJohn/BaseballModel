"""``gold.pitch_sequence``: one row per pitch thrown, with the pitches before it laid out.

Grain ``(game_pk, at_bat_number, pitch_number)``, 2016-2026 (``silver.pitches``),
pitch-clock automatic balls and strikes removed (they are not pitches).

**Sequence.** A sequence is the run of pitches one pitcher throws to one batter in one plate
appearance, ``(game_pk, at_bat_number, pitcher, batter)``. A relief change in the middle of an
at-bat (556 of 1.84M) starts a new sequence, so a pitcher's "previous pitch" is always his own.
The count columns are the game's own and carry over.

**Column rule (leakage, README §4).** Every column that does not start with ``cur_`` or
``out_`` is known before the pitch is thrown: the count, the situation, the pitches earlier in
the sequence (``prev1_`` to ``prev4_``, ``seq_*``) and the pitcher's earlier pitches of the game
(``game_*``). Columns starting ``cur_`` describe the pitch itself (its class, speed, location
and result) and are the targets or inputs of the pitch-outcome model, never of the next-pitch
model. ``out_pa_pitches`` is the length of the finished sequence and is never a feature.

**Not here.** Cross-game history (a pitcher's usage over his last games, what a batter has
seen) is in :mod:`src.sequencing.pitcher_history`, which applies the finished-later rule.

CLI
---
    python -m src.sequencing.sequence_table           # build and enforce the gates
    python -m src.sequencing.sequence_table --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.functions import BARREL_CODE, HARD_HIT_MPH
from src.core.sql_helpers import SqlText, sql_in_list
from src.sequencing.pitch_types import (
    NOT_PITCHES,
    PITCH_CLASSES,
    count_group_sql,
    pitch_class_sql,
    pitch_family_sql,
    pitch_result_sql,
    swing_sql,
)
from src.statcast.pitch_trajectory import plate_at_front_sql
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
    zero_rules,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.pitch_sequence"
BUILDER_COMMAND: Final[str] = "python -m src.sequencing.sequence_table"
SOURCES: Final[tuple[str, ...]] = (
    "src/sequencing/sequence_table.py",
    "src/core/single_thread.py",
    "src/sequencing/pitch_types.py",
    "src/statcast/pitch_trajectory.py",
    "src/analysis/stat_stability.py",
    "src/analysis/analytics_schemas.py",
    "src/pitch_metrics/swing_timing.py",
    "src/players/batter_card.py",
    "src/players/batter_rates.py",
    "src/players/player_slots.py",
    "src/statcast/statcast_sql.py",
    "src/warehouse/finished_later.py",
    "src/core/functions.py",
    "src/core/sql_helpers.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = ("silver.pitches", "silver.games")
LAGS: Final[tuple[int, ...]] = (1, 2, 3, 4)
"""How many pitches back the class and result are kept."""
FAMILY_COUNT_NAMES: Final[tuple[str, ...]] = ("fastball", "breaking", "offspeed")

_SEQUENCE: Final[SqlText] = "PARTITION BY game_pk, at_bat_number, pitcher, batter"
_BEFORE: Final[SqlText] = "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING"
_SEQ_BEFORE: Final[SqlText] = f"({_SEQUENCE} ORDER BY pitch_number {_BEFORE})"
_GAME_BEFORE: Final[SqlText] = (
    f"(PARTITION BY game_pk, pitcher ORDER BY at_bat_number, pitch_number {_BEFORE})"
)
_SEQ_ORDER: Final[SqlText] = f"({_SEQUENCE} ORDER BY pitch_number)"


def _lag_columns() -> SqlText:
    """Lagged class, result and, for the last two pitches, speed, location and shape."""
    parts: list[str] = []
    for n in LAGS:
        parts.append(f"lag(cur_class, {n}) OVER {_SEQ_ORDER} AS prev{n}_class")
        parts.append(f"lag(cur_result, {n}) OVER {_SEQ_ORDER} AS prev{n}_result")
    for n in (1, 2):
        for name in ("speed", "plate_x", "plate_z", "zone", "pfx_x", "pfx_z", "spin"):
            parts.append(f"lag(cur_{name}, {n}) OVER {_SEQ_ORDER} AS prev{n}_{name}")
    return ",\n               ".join(parts)


def _running_columns() -> SqlText:
    """Counts of what the sequence and the pitcher's game have shown before this pitch."""
    parts = [f"coalesce(count(*) OVER {_SEQ_BEFORE}, 0) AS seq_pitches"]
    for family in FAMILY_COUNT_NAMES:
        parts.append(
            f"coalesce(sum(CAST(cur_family = '{family}' AS INTEGER)) OVER {_SEQ_BEFORE}, 0) "
            f"AS seq_{family}"
        )
    parts.append(
        f"coalesce(len(list_distinct(list(cur_class) OVER {_SEQ_BEFORE})), 0) AS seq_distinct"
    )
    parts.append(f"coalesce(string_agg(cur_class, '-') OVER {_SEQ_BEFORE}, '') AS seq_so_far")
    parts.append(f"coalesce(count(*) OVER {_GAME_BEFORE}, 0) AS game_pitches")
    for name in PITCH_CLASSES:
        parts.append(
            f"coalesce(sum(CAST(cur_class = '{name}' AS INTEGER)) OVER {_GAME_BEFORE}, 0) "
            f"AS game_{name.lower()}"
        )
    return ",\n               ".join(parts)


def pitch_sequence_sql() -> SqlText:
    """SQL: every pitch of ``silver.pitches`` with its sequence features (pure; no data read)."""
    plate_x = plate_at_front_sql("p", "x")
    plate_z = plate_at_front_sql("p", "z")
    return f"""
        WITH pitches AS (
            SELECT p.game_pk, g.game_date AS game_start, CAST(p.game_year AS INTEGER) AS season,
                   p.at_bat_number, p.pitch_number, p.pitcher, p.batter,
                   p.stand, p.p_throws, p.balls, p.strikes,
                   {count_group_sql("p.balls", "p.strikes")} AS count_group,
                   p.outs_when_up AS outs, p.inning,
                   CAST(p.inning_topbot = 'Top' AS INTEGER) AS top_half,
                   CAST(p.on_1b IS NOT NULL AS INTEGER) + 2 * CAST(p.on_2b IS NOT NULL AS INTEGER)
                       + 4 * CAST(p.on_3b IS NOT NULL AS INTEGER) AS bases,
                   p.fld_score - p.bat_score AS score_diff,
                   p.n_thruorder_pitcher AS times_through,
                   {pitch_class_sql("p.pitch_type")} AS cur_class,
                   p.release_speed AS cur_speed, {plate_x} AS cur_plate_x,
                   {plate_z} AS cur_plate_z, p.zone AS cur_zone, p.pfx_x AS cur_pfx_x,
                   p.pfx_z AS cur_pfx_z, p.release_spin_rate AS cur_spin,
                   p.release_pos_x AS cur_release_x, p.release_pos_z AS cur_release_z,
                   {pitch_result_sql("p.description")} AS cur_result,
                   CAST({swing_sql("p.description")} AS INTEGER) AS cur_swing,
                   p.description AS cur_description, p.events AS cur_events,
                   p.launch_speed AS cur_launch_speed,
                   p.launch_speed_angle AS cur_launch_speed_angle, p.bb_type AS cur_bb_type,
                   p.estimated_woba_using_speedangle AS cur_xwoba,
                   p.woba_value AS cur_woba_value, p.woba_denom AS cur_woba_denom,
                   p.delta_run_exp AS cur_delta_run_exp
            FROM silver.pitches p
            JOIN silver.games g ON g.game_pk = p.game_pk
            WHERE p.description NOT IN {sql_in_list(NOT_PITCHES)}
        ), typed AS (
            SELECT *, {pitch_family_sql("cur_class")} AS cur_family FROM pitches
        )
        SELECT game_pk, game_start, season, at_bat_number, pitch_number, pitcher, batter,
               stand, p_throws, balls, strikes, count_group, outs, inning, top_half, bases,
               score_diff, times_through,
               row_number() OVER {_SEQ_ORDER} AS pitch_in_seq,
               {_lag_columns()},
               {_running_columns()},
               cur_class, cur_family, cur_speed, cur_plate_x, cur_plate_z, cur_zone, cur_pfx_x,
               cur_pfx_z, cur_spin, cur_release_x, cur_release_z, cur_result, cur_swing,
               CAST(cur_result = 'whiff' AS INTEGER) AS cur_whiff,
               CAST(cur_result = 'called_strike' AS INTEGER) AS cur_called_strike,
               CAST(cur_swing = 1 AND cur_result <> 'whiff' AS INTEGER) AS cur_contact,
               CAST(cur_result IN ('whiff', 'called_strike') AS INTEGER) AS cur_csw,
               CAST(cur_zone BETWEEN 1 AND 9 AS INTEGER) AS cur_in_zone,
               CAST(cur_swing = 1 AND cur_zone BETWEEN 11 AND 14 AS INTEGER) AS cur_chase,
               CAST(cur_result = 'in_play' AND cur_launch_speed >= {HARD_HIT_MPH} AS INTEGER)
                   AS cur_hard_hit,
               CAST(cur_launch_speed_angle = {BARREL_CODE} AS INTEGER) AS cur_barrel,
               cur_speed - lag(cur_speed) OVER {_SEQ_ORDER} AS cur_d_speed,
               cur_description, cur_events, cur_launch_speed, cur_launch_speed_angle, cur_bb_type, cur_xwoba,
               cur_woba_value, cur_woba_denom, cur_delta_run_exp,
               count(*) OVER (PARTITION BY game_pk, at_bat_number, pitcher, batter)
                   AS out_pa_pitches
        FROM typed
        ORDER BY game_start, game_pk, at_bat_number, pitch_number
    """


class SequenceReport(BaseModel):
    """What the build gates read from the finished table."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    source_rows: int
    """Rows of ``silver.pitches``."""
    duplicate_grain: int
    first_pitch_with_history: int
    """Rows at ``pitch_in_seq = 1`` that have a previous class (must be 0)."""
    later_pitch_without_count: int
    """Rows after the first whose ``seq_pitches`` is not ``pitch_in_seq - 1`` (must be 0)."""
    unmapped_results: int
    """Rows whose description maps to no result class (must be 0)."""
    swing_rate: float | None
    whiff_per_swing: float | None
    chase_rate: float | None
    four_seam_share: float | None


def quality_report(connection: duckdb.DuckDBPyConnection) -> SequenceReport:
    """Measure the gates on the built table."""
    one = connection.execute(
        f"""SELECT count(*), (SELECT count(*) FROM silver.pitches),
                   count(*) - (SELECT count(*) FROM (SELECT DISTINCT game_pk, at_bat_number,
                                                     pitch_number FROM {TABLE})),
                   sum(CAST(pitch_in_seq = 1 AND prev1_result IS NOT NULL AS INTEGER)),
                   sum(CAST(seq_pitches <> pitch_in_seq - 1 AS INTEGER)),
                   sum(CAST(cur_result IS NULL AS INTEGER)),
                   avg(cur_swing), sum(cur_whiff) / nullif(sum(cur_swing), 0),
                   sum(cur_chase) / nullif(sum(CAST(cur_zone BETWEEN 11 AND 14 AS INTEGER)), 0),
                   avg(CAST(cur_class = 'FF' AS INTEGER))
            FROM {TABLE}"""
    ).fetchone()
    assert one is not None
    return SequenceReport(
        rows=int(one[0]),
        source_rows=int(one[1]),
        duplicate_grain=int(one[2]),
        first_pitch_with_history=int(one[3]),
        later_pitch_without_count=int(one[4]),
        unmapped_results=int(one[5]),
        swing_rate=None if one[6] is None else float(one[6]),
        whiff_per_swing=None if one[7] is None else float(one[7]),
        chase_rate=None if one[8] is None else float(one[8]),
        four_seam_share=None if one[9] is None else float(one[9]),
    )


def gate_rules(report: SequenceReport) -> list[QualityRule]:
    """The gates: grain, lag logic, vocabulary and league-level rates."""
    return [
        *zero_rules(
            report,
            (
                "duplicate_grain",
                "first_pitch_with_history",
                "later_pitch_without_count",
                "unmapped_results",
            ),
        ),
        # a share, not a count: the table grows by about 700,000 rows a season
        range_rule("share_of_source", report.rows / max(report.source_rows, 1), 0.99, 1.0),
        range_rule("swing_rate", report.swing_rate, 0.44, 0.50),
        range_rule("whiff_per_swing", report.whiff_per_swing, 0.20, 0.30),
        range_rule("chase_rate", report.chase_rate, 0.25, 0.33),
        range_rule("four_seam_share", report.four_seam_share, 0.28, 0.38),
    ]


def enforce(
    connection: duckdb.DuckDBPyConnection, report: SequenceReport, *, persist: bool
) -> None:
    """Persist and enforce the gates."""
    enforce_quality_rules(connection, TABLE, gate_rules(report), persist=persist)


def build() -> int:
    """Materialise :data:`TABLE`, then enforce the gates."""
    with connect() as connection:
        rows = materialize_table(
            connection,
            TableBuild(
                table=TABLE,
                layer="gold",
                sources=SOURCES,
                depends_on=DEPENDS_ON,
                builder=BUILDER_COMMAND,
            ),
            pitch_sequence_sql(),
        )
        enforce(connection, quality_report(connection), persist=True)
        logger.info("%s: %d rows", TABLE, rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Pitch sequence table")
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
