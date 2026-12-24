"""Keeps column_descriptions.csv: one line of plain words for each column.

In plain words: the build adds a line for every new column and never changes what you wrote. The page shows
your description when the mouse is over the column's name.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Final

from .settings import DASHBOARD_FOLDER
from .snapshot import Snapshot

DESCRIPTIONS_FILE: Final[Path] = DASHBOARD_FOLDER / "column_descriptions.csv"
HEADER: Final[list[str]] = ["table", "column", "description"]


def parse_descriptions(text: str) -> dict[tuple[str, str], str]:
    """What ``text`` says about each ``(table, column)``, in its order.

    Raises:
        SystemExit: If a line could be misunderstood, so that nothing written there is ever lost.
    """
    rows = csv.reader(io.StringIO(text, newline=""), strict=True)
    descriptions: dict[tuple[str, str], str] = {}
    line = 1
    try:
        if next(rows, None) != HEADER:
            raise SystemExit(f"{DESCRIPTIONS_FILE.name} must start with: {','.join(HEADER)}")
        line = rows.line_num + 1
        for row in rows:
            table, column, description, *more = [*row, "", "", ""]
            if any(more):
                raise ValueError("put quotation marks around a description with a comma.")
            if (table, column) in descriptions:
                raise ValueError(f"{table}, {column} is there twice. Remove one of the lines.")
            if any(row) and not (table and column):
                raise ValueError("the table or the column is missing.")
            if any(row):
                descriptions[table, column] = description.strip()
            line = rows.line_num + 1
    except csv.Error as error:
        raise SystemExit(
            f"{DESCRIPTIONS_FILE.name}, line {line}: a description starts with a quotation mark "
            "and does not end with one."
        ) from error
    except ValueError as error:
        raise SystemExit(f"{DESCRIPTIONS_FILE.name}, line {line}: {error}") from error
    return descriptions


def read_descriptions() -> dict[tuple[str, str], str]:
    """What the file says about each ``(table, column)``."""
    if not DESCRIPTIONS_FILE.exists():
        return {}
    try:  # "utf-8-sig" also reads the file as Excel saves it
        return parse_descriptions(DESCRIPTIONS_FILE.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError as error:
        raise SystemExit(
            f"{DESCRIPTIONS_FILE.name} cannot be read. In Excel, save it as “CSV UTF-8”."
        ) from error


def write_descriptions(descriptions: dict[tuple[str, str], str]) -> None:
    """Save the whole file."""
    with DESCRIPTIONS_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows([*names, text] for names, text in descriptions.items())


def add_descriptions(snapshot: Snapshot, descriptions: dict[tuple[str, str], str]) -> Snapshot:
    """The snapshot with each column's description, after adding a line for every new column."""
    columns = [(table.table, column.name) for table in snapshot.tables for column in table.columns]
    if new := [names for names in columns if names not in descriptions]:
        descriptions = descriptions | dict.fromkeys(new, "")
        write_descriptions(descriptions)
    tables = [
        table.model_copy(
            update={
                "columns": [
                    column.model_copy(update={"definition": descriptions[table.table, column.name]})
                    for column in table.columns
                ]
            }
        )
        for table in snapshot.tables
    ]
    return snapshot.model_copy(update={"tables": tables})
