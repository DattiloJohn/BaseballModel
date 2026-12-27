"""Shared contract of the datapoint families (research list items 24-100).

Every family is one gold table with one row per game (``game_pk``). A column that belongs to a
team side is stored three ways, ``home_<c>``, ``away_<c>`` and ``<c>_diff`` (home minus away):
the home-win and spread models read the differences, the totals model needs the levels. A column
that describes the game as a whole (a park attribute, a flag) is stored once. The strikeout model
turns the sides into ``own_<c>`` (the starter's team) and ``opp_<c>`` (the team he faces) with
:func:`orient_for_start`.

A family module defines one :class:`FamilySpec` named ``SPEC``. The registry
(:mod:`src.features.datapoint_registry`) lists them, the independent validators read them, and
the model wiring builds its feature families from them, so a family is described once.

Leakage is the family module's job (README §4: lag-1 windows ordered by ``game_start`` then
``game_pk``, ``silver.finished_later`` adding nothing, fits on seasons up to 2021). This module
only moves values between grains and never looks at a game's own outcome.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import table_exists
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__)

KEY_COLUMN: Final[str] = "game_pk"
HOME: Final[str] = "home"
AWAY: Final[str] = "away"


def side_names(column: str) -> tuple[str, str, str]:
    """``(home_<c>, away_<c>, <c>_diff)`` for a team-side column ``c``."""
    return f"{HOME}_{column}", f"{AWAY}_{column}", f"{column}_diff"


class FamilySpec(BaseModel):
    """One datapoint family: its table, its items and the columns each item stores."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    """Short family name (``game_setting``, ``lineup_context``...)."""
    table: str
    """The gold table, ``gold.<name>``."""
    builder_command: str
    items: dict[int, tuple[str, ...]]
    """Research-list item number -> the base columns it adds (side columns by their base name)."""
    side_columns: tuple[str, ...]
    """Base names of the team-side columns; the table holds home_/away_/_diff of each."""
    game_columns: tuple[str, ...] = ()
    """Columns stored once per game."""
    caps: dict[str, float] = {}
    """Upper limits applied when a model reads the table (the table itself keeps the raw value).

    For counts that keep growing as the history lengthens (plate appearances together since
    2016), a model trained on early seasons meets values it has never seen and extrapolates
    wildly. A cap on a side column limits both sides, and the difference is recomputed.
    """

    def item_columns(self, item: int) -> tuple[str, ...]:
        """Every table column of ``item``: sides expanded, game columns as they are."""
        columns: list[str] = []
        for base in self.items[item]:
            if base in self.side_columns:
                columns.extend(side_names(base))
            elif base in self.game_columns:
                columns.append(base)
            else:
                raise KeyError(f"{self.name}: item {item} names unknown column {base!r}")
        return tuple(columns)

    @property
    def model_columns(self) -> tuple[str, ...]:
        """All columns a model may read from the table (levels, differences and game columns)."""
        columns = [name for base in self.side_columns for name in side_names(base)]
        return (*columns, *self.game_columns)

    @property
    def group_columns(self) -> dict[int, tuple[str, ...]]:
        """The table columns of each item (what an item-level experiment adds)."""
        return {item: self.item_columns(item) for item in self.items}


def ordered(rows: pd.DataFrame) -> pd.DataFrame:
    """Team-games sorted by team, season, ``game_start``, ``game_pk`` (a fresh index)."""
    out = rows.copy()
    out["game_start"] = pd.to_datetime(out["game_start"])
    return out.sort_values(
        ["team_id", "season", "game_start", "game_pk"], kind="stable"
    ).reset_index(drop=True)


def pivot_sides(rows: pd.DataFrame, value_columns: Sequence[str]) -> pd.DataFrame:
    """Team-game rows (one per game and side) -> one row per game with sides and differences.

    ``rows`` holds ``game_pk``, a boolean ``is_home`` and ``value_columns``. A game with only
    one side present gets NaN for the other side and for the difference.
    """
    is_home = rows["is_home"].astype(bool)
    home = rows[is_home].set_index(KEY_COLUMN)[list(value_columns)].add_prefix(f"{HOME}_")
    away = rows[~is_home].set_index(KEY_COLUMN)[list(value_columns)].add_prefix(f"{AWAY}_")
    for label, frame in (("home", home), ("away", away)):
        if frame.index.has_duplicates:
            raise ValueError(f"more than one {label} row for a {KEY_COLUMN}")
    out = home.join(away, how="outer")
    for column in value_columns:
        out[f"{column}_diff"] = out[f"{HOME}_{column}"] - out[f"{AWAY}_{column}"]
    ordered = [name for column in value_columns for name in side_names(column)]
    return out[ordered].reset_index()


def load_family_columns(
    connection: duckdb.DuckDBPyConnection,
    spec: FamilySpec,
) -> pd.DataFrame | None:
    """``game_pk`` and every model column of the family table, capped (``None`` if not built).

    A table's bookkeeping columns are never read, so a model cannot see them.
    """
    schema, name = spec.table.split(".")
    if not table_exists(connection, schema, name):
        return None
    columns = ", ".join([KEY_COLUMN, *spec.model_columns])
    return apply_caps(connection.execute(f"SELECT {columns} FROM {spec.table}").df(), spec)


def apply_caps(frame: pd.DataFrame, spec: FamilySpec) -> pd.DataFrame:
    """``frame`` with each capped column limited to its cap (differences recomputed)."""
    out = frame.copy()
    for base, cap in spec.caps.items():
        if base in spec.side_columns:
            home, away, diff = side_names(base)
            out[home] = out[home].clip(upper=cap)
            out[away] = out[away].clip(upper=cap)
            out[diff] = out[home] - out[away]
        else:
            out[base] = out[base].clip(upper=cap)
    return out


def orient_for_start(
    frame: pd.DataFrame, is_home: pd.Series[bool], spec: FamilySpec
) -> pd.DataFrame:
    """Per-start view of a game frame: ``own_<c>`` and ``opp_<c>`` for every side column.

    ``frame`` holds the family's home_/away_ columns, one row per start; ``is_home`` says whether
    that start's pitcher is on the home team. Game columns are passed through unchanged. The
    differences are re-signed so ``<c>_diff`` is own minus opponent.
    """
    out = pd.DataFrame(index=frame.index)
    home = is_home.astype(bool)
    for base in spec.side_columns:
        own = frame[f"{HOME}_{base}"].where(home, frame[f"{AWAY}_{base}"])
        opp = frame[f"{AWAY}_{base}"].where(home, frame[f"{HOME}_{base}"])
        out[f"own_{base}"] = own
        out[f"opp_{base}"] = opp
        out[f"own_{base}_diff"] = own - opp
    for column in spec.game_columns:
        out[column] = frame[column]
    return out


def materialize_frame(
    connection: duckdb.DuckDBPyConnection, build: TableBuild, frame: pd.DataFrame
) -> None:
    """Write ``frame`` as ``build.table`` in game order and record its build."""
    connection.register("_family_frame", frame)
    try:
        materialize_table(
            connection,
            build,
            "SELECT f.* FROM _family_frame f JOIN silver.games g USING (game_pk) "
            "ORDER BY g.game_date, f.game_pk",
        )
    finally:
        connection.unregister("_family_frame")


def run_family[Report: BaseModel](
    label: str,
    argv: list[str] | None,
    build: Callable[[duckdb.DuckDBPyConnection], None],
    quality_report: Callable[[duckdb.DuckDBPyConnection], Report],
    enforce: Callable[[duckdb.DuckDBPyConnection, Report, bool], None],
) -> int:
    """A family's command line: build the table and enforce its gates (``--report``: gates only)."""
    parser = argparse.ArgumentParser(description=label)
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    report_only = parser.parse_args(argv).report
    with connect(read_only=report_only) as connection:
        if not report_only:
            logger.info(label)
            build(connection)
        report = quality_report(connection)
        if report_only:
            print(report.model_dump())
        else:
            logger.info("  dq: %s", report.model_dump())
        enforce(connection, report, not report_only)
    return 0
