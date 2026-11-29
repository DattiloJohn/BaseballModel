"""Which ballpark each game was played in, as one key per park.

Retrosheet's park id is used where a game has one. Retrosheet publishes a season after it ends, so
the games it does not cover take the park of their MLB venue (``bronze.mlb_schedule_info``, known
before first pitch): the venue's Retrosheet park, read from the games that have both, or a key of
its own for a venue no covered game was played at. The home team never decides the park, so
neutral-site games and a club's temporary home are placed where they were played.
"""

from __future__ import annotations

from typing import Final

import pandas as pd

SCHEDULE_TABLE: Final[str] = "bronze.mlb_schedule_info"
"""One row per game with its MLB venue (:mod:`src.mlb.fetch_schedule_info`)."""
UNSEEN_VENUE_PREFIX: Final[str] = "venue-"
"""Prefix of the key of a venue that has no Retrosheet park yet."""


def park_keys(games: pd.DataFrame) -> pd.Series[str]:
    """Each game's park key.

    Args:
        games: One row per game with ``season``, ``park_id`` (Retrosheet's, null where it has
            none) and ``venue_id`` (MLB's).

    Returns:
        Retrosheet's park, else the venue's park in the latest season that has one, else
        ``venue-<id>``; indexed as ``games``.

    Raises:
        ValueError: If a game has neither a Retrosheet park nor an MLB venue.
    """
    unplaced = games["park_id"].isna() & games["venue_id"].isna()
    if unplaced.any():
        raise ValueError(
            f"{int(unplaced.sum())} games have neither a Retrosheet park nor an MLB venue"
        )
    covered = games[games["park_id"].notna() & games["venue_id"].notna()]
    venue_park = covered.sort_values("season", kind="stable").groupby("venue_id")["park_id"].last()
    keys = games["park_id"].astype("object")
    keys = keys.where(keys.notna(), games["venue_id"].map(venue_park))
    unseen = UNSEEN_VENUE_PREFIX + games["venue_id"].astype("Int64").astype("string")
    return keys.where(keys.notna(), unseen).astype(str)
