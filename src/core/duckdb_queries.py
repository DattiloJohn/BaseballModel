"""Database questions with clear answers (shared code, kept in ``sports_core.database``)."""

from __future__ import annotations

from sports_core.database import (
    qualified_table_exists,
    query_row,
)

__all__ = [
    "qualified_table_exists",
    "query_row",
]
