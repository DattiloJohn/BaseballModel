"""Fixed facts about the MLB Stats API, shared by every module that reads it."""

from __future__ import annotations

from typing import Final

SCHEDULE_URL: Final[str] = "https://statsapi.mlb.com/api/v1/schedule"
"""The schedule endpoint: games by date range, with optional hydrations (``gameInfo``...)."""
OFFICIAL_GAME_STATES: Final[frozenset[str]] = frozenset({"Final", "Completed Early"})
"""The ``detailedState`` values of a game that was played to an official result."""
