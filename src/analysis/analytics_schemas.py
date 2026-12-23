"""Typed contracts of the analytics library: metric labels, column checks and errors.

In plain words: lists the names the charts and tables use, and stops with a clear message when a
needed column is missing.

Every metric the library returns is described by a :class:`MetricInfo`, whose ``kind`` says how
much to trust the number as a published statistic:

* ``official``: computed with a published definition and checked against the publisher's
  numbers (for example Baseball Savant's leaderboards).
* ``independent``: our own calculation of a standard statistic from the warehouse, following the
  public definition but not checked bit for bit against a publisher.
* ``custom``: a model of this project (Stuff+, outs above expected). Never an official metric.
* ``estimated``: an approximation where the data needed is not public.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal, TypeAlias

import pandas as pd
from pydantic import BaseModel, ConfigDict

MetricKind: TypeAlias = Literal["official", "independent", "custom", "estimated"]


class MetricInfo(BaseModel):
    """What a metric is, how it is computed and how far to trust it."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    label: str
    definition: str
    kind: MetricKind
    requires: tuple[str, ...] = ()


class MissingColumnsError(ValueError):
    """A DataFrame lacks columns a calculation reads."""


class DataUnavailableError(RuntimeError):
    """A metric needs data the warehouse does not hold (player tracking, official OAA ...)."""


class Qualification(BaseModel):
    """A minimum sample for a player to be ranked or compared."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    column: str
    minimum: float

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Rows whose ``column`` is at least ``minimum``."""
        require_columns(frame, [self.column], "Qualification")
        return frame[frame[self.column] >= self.minimum]


def require_columns(frame: pd.DataFrame, columns: Iterable[str], context: str) -> None:
    """Raise :class:`MissingColumnsError` naming every column ``frame`` lacks.

    Args:
        frame: The DataFrame to check.
        columns: The columns the calculation reads.
        context: The calculation's name, for the message.
    """
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise MissingColumnsError(f"{context} needs columns {missing}; got {sorted(frame.columns)}")


Column: TypeAlias = "pd.Series[Any]"
"""A pandas column of any dtype (the stubs want a type argument for ``pd.Series``)."""


def metric_table(rows: Iterable[tuple[str, str, MetricKind, str]]) -> tuple[MetricInfo, ...]:
    """Build :class:`MetricInfo` rows from ``(name, label, kind, definition)`` tuples."""
    return tuple(
        MetricInfo(name=name, label=label, kind=kind, definition=definition)
        for name, label, kind, definition in rows
    )
