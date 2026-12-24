"""What the build writes down about the exported tables.

In plain words: the list of tables, their columns and their files. The page reads it to know what it can show.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["numeric", "date", "category"]


class _Entry(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", validate_by_name=True, serialize_by_alias=True
    )


class ColumnEntry(_Entry):
    """One column. ``definition`` is its line in column_descriptions.csv."""

    name: str
    type: str
    role: Role
    definition: str = ""


class TableEntry(_Entry):
    """One table and its file. ``range_read``: the page reads the file piece by piece."""

    table: str
    schema_name: str = Field(validation_alias="schema", serialization_alias="schema")
    rows: int
    bytes: int
    range_read: bool
    files: list[str]
    columns: list[ColumnEntry]


class LeftOut(_Entry):
    """A table or view that is not on the page, and why. A view's rows are not counted."""

    table: str
    rows: int | None
    reason: str


class Latest(_Entry):
    """The date shown under the title."""

    label: str
    date: str


class Snapshot(_Entry):
    """Everything the page is told about the exported data. ``made_with``: the settings it was made with."""

    built: str
    folder: str
    data_file: str
    latest: Latest | None
    tables: list[TableEntry]
    left_out: list[LeftOut]
    made_with: dict[str, Any]
