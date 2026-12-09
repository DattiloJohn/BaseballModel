"""Which seasons the warehouse holds pitch tracking for."""

from __future__ import annotations

from typing import Final

PITCHES_FIRST_SEASON: Final[int] = 2016
"""First season in ``silver.pitches``. Games before it have results but no pitches, so quality
gates that require pitch data check this season onward."""
VENUE_COORDINATES_FIRST_SEASON: Final[int] = 2016
"""First season nearly every ballpark has coordinates in the MLB schedule. Many closed parks have
none, so travel distance is empty for up to a fifth of games before 2010."""
