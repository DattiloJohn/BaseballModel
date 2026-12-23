"""Data access of the sequencing library: the one module that reads ``gold.pitch_sequence``.

In plain words: fetches the pitch-by-pitch order of games from the database.

Every analysis takes an :class:`AnalysisFilter` (the filters the request lists: season, pitcher,
hitter, pitch class, count, hands, game, sequence length, result) and gets a DataFrame back;
the metric modules do no I/O. Filtering runs inside DuckDB, so a pitcher's career loads
thousands of rows and not 7 million.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.core.sql_helpers import SqlText, sql_in_list
from src.sequencing.sequence_table import TABLE
from src.warehouse.warehouse import connect

SEQUENCE_KEY: Final[tuple[str, ...]] = ("game_pk", "at_bat_number", "pitch_number")


def _ids(values: Sequence[int]) -> SqlText:
    """A parenthesised SQL list of integer ids."""
    return "(" + ", ".join(str(int(value)) for value in values) + ")"


class AnalysisFilter(BaseModel):
    """Which pitches to analyse. An empty field means no filter on it."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    seasons: tuple[int, ...] = ()
    pitchers: tuple[int, ...] = ()
    batters: tuple[int, ...] = ()
    games: tuple[int, ...] = ()
    pitch_classes: tuple[str, ...] = ()
    """Filter on the pitch itself (``cur_class``)."""
    results: tuple[str, ...] = ()
    """Filter on the pitch's result (``cur_result``)."""
    batter_sides: tuple[str, ...] = ()
    pitcher_hands: tuple[str, ...] = ()
    balls: tuple[int, ...] = ()
    strikes: tuple[int, ...] = ()
    min_pitch_in_sequence: int | None = Field(default=None, ge=1)
    max_pitch_in_sequence: int | None = Field(default=None, ge=1)

    def where_sql(self) -> SqlText:
        """The ``WHERE`` condition (``TRUE`` when nothing is filtered)."""
        conditions: list[str] = ["TRUE"]
        integers = {
            "season": self.seasons, "pitcher": self.pitchers, "batter": self.batters,
            "game_pk": self.games, "balls": self.balls, "strikes": self.strikes,
        }  # fmt: skip
        for column, values in integers.items():
            if values:
                conditions.append(f"{column} IN {_ids(values)}")
        strings = {
            "cur_class": self.pitch_classes, "cur_result": self.results,
            "stand": self.batter_sides, "p_throws": self.pitcher_hands,
        }  # fmt: skip
        for column, names in strings.items():
            if names:
                conditions.append(f"{column} IN {sql_in_list(names)}")
        if self.min_pitch_in_sequence is not None:
            conditions.append(f"pitch_in_seq >= {int(self.min_pitch_in_sequence)}")
        if self.max_pitch_in_sequence is not None:
            conditions.append(f"pitch_in_seq <= {int(self.max_pitch_in_sequence)}")
        return " AND ".join(conditions)


def pitch_sequence_query(
    pitch_filter: AnalysisFilter, columns: Sequence[str] | None = None
) -> SqlText:
    """SQL for the filtered pitches, in game order, with ``columns`` (default all)."""
    selected = ", ".join(columns) if columns else "*"
    return (
        f"SELECT {selected} FROM {TABLE} WHERE {pitch_filter.where_sql()} "
        "ORDER BY game_start, game_pk, at_bat_number, pitch_number"
    )


def load_pitch_sequences(
    pitch_filter: AnalysisFilter | None = None,
    columns: Sequence[str] | None = None,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """The filtered rows of ``gold.pitch_sequence`` (game order), read-only.

    Args:
        pitch_filter: Which pitches; ``None`` means all of them (7 million rows: filter).
        columns: Columns to read; ``None`` reads them all.
        connection: An open connection; by default one is opened read-only and closed.
    """
    sql = pitch_sequence_query(pitch_filter or AnalysisFilter(), columns)
    if connection is not None:
        return connection.execute(sql).df()
    with connect(read_only=True) as owned:
        return owned.execute(sql).df()
