"""Canonical team identity maps — the single source of truth for team naming.

Three vocabularies have to be reconciled across this project:

===============  ==========================  ==========================
vocabulary       example                     used by
===============  ==========================  ==========================
Statcast abbr.   ``ATH``, ``LAD``, ``CWS``   Baseball Savant pitch data
Retrosheet code  ``OAK``, ``LAN``, ``CHA``   Retrosheet game logs/events
MLB full name    ``Oakland Athletics``       MLB Stats API (the game spine)
===============  ==========================  ==========================

These maps once existed in two modules that silently disagreed on ``ATH``; keeping a
single copy here is what prevents ~5,400 Athletics team-games from losing their
Statcast features again.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------------------
# Statcast abbreviation -> MLB full name
# ---------------------------------------------------------------------------
# Statcast uses ATH for the Athletics in every season, while the MLB spine names them
# "Oakland Athletics" for 2016-2024 and plain "Athletics" (Sacramento) from
# ATHLETICS_RENAME_SEASON. ATH maps to "Oakland Athletics" here; code that names a
# Statcast team for a specific game applies the rename season on top (see
# statcast_aggregates.team_game_statcast_sql). Retrosheet uses OAK through 2024 and ATH
# from 2025; matching keys use RETRO_FRANCHISE_CODES.
ATHLETICS_RENAME_SEASON: Final[int] = 2025
"""First season the franchise is "Athletics" (MLB) and ATH (Retrosheet)."""
ATHLETICS_RENAMED: Final[str] = "Athletics"

STATCAST_ABBR_TO_FULLNAME: Final[dict[str, str]] = {
    "ARI": "Arizona Diamondbacks",
    "ATH": "Oakland Athletics",
    "ATL": "Atlanta Braves",
    "AZ": "Arizona Diamondbacks",
    "BAL": "Baltimore Orioles",
    "BOS": "Boston Red Sox",
    "CHC": "Chicago Cubs",
    "CHW": "Chicago White Sox",
    "CIN": "Cincinnati Reds",
    "CLE": "Cleveland Guardians",
    "CLE_GUARD": "Cleveland Guardians",
    "CLE_IND": "Cleveland Indians",
    "COL": "Colorado Rockies",
    "CWS": "Chicago White Sox",
    "DET": "Detroit Tigers",
    "HOU": "Houston Astros",
    "KC": "Kansas City Royals",
    "KCR": "Kansas City Royals",
    "LAA": "Los Angeles Angels",
    "LAD": "Los Angeles Dodgers",
    "MIA": "Miami Marlins",
    "MIL": "Milwaukee Brewers",
    "MIN": "Minnesota Twins",
    "NY": "New York Yankees",
    "NYM": "New York Mets",
    "NYY": "New York Yankees",
    "OAK": "Oakland Athletics",
    "PHI": "Philadelphia Phillies",
    "PIT": "Pittsburgh Pirates",
    "SD": "San Diego Padres",
    "SDP": "San Diego Padres",
    "SEA": "Seattle Mariners",
    "SF": "San Francisco Giants",
    "SFG": "San Francisco Giants",
    "STL": "St. Louis Cardinals",
    "TB": "Tampa Bay Rays",
    "TBR": "Tampa Bay Rays",
    "TEX": "Texas Rangers",
    "TOR": "Toronto Blue Jays",
    "WAS": "Washington Nationals",
    "WSH": "Washington Nationals",
}

# ---------------------------------------------------------------------------
# Retrosheet code <-> MLB full name
# ---------------------------------------------------------------------------
# The franchise key used for matching is the Retrosheet code, so the Cleveland rename
# (Indians <= 2021, Guardians 2022+) is handled by mapping both names to CLE below.
RETRO_TO_FULLNAME: Final[dict[str, str]] = {
    "ANA": "Los Angeles Angels",
    "ARI": "Arizona Diamondbacks",
    "ATL": "Atlanta Braves",
    "BAL": "Baltimore Orioles",
    "BOS": "Boston Red Sox",
    "CHA": "Chicago White Sox",
    "CHN": "Chicago Cubs",
    "CIN": "Cincinnati Reds",
    "CLE": "Cleveland Guardians",
    "COL": "Colorado Rockies",
    "DET": "Detroit Tigers",
    "HOU": "Houston Astros",
    "KCA": "Kansas City Royals",
    "LAN": "Los Angeles Dodgers",
    "MIA": "Miami Marlins",
    "MIL": "Milwaukee Brewers",
    "MIN": "Minnesota Twins",
    "NYA": "New York Yankees",
    "NYN": "New York Mets",
    "OAK": "Oakland Athletics",
    "PHI": "Philadelphia Phillies",
    "PIT": "Pittsburgh Pirates",
    "SDN": "San Diego Padres",
    "SEA": "Seattle Mariners",
    "SFN": "San Francisco Giants",
    "SLN": "St. Louis Cardinals",
    "TBA": "Tampa Bay Rays",
    "TEX": "Texas Rangers",
    "TOR": "Toronto Blue Jays",
    "WAS": "Washington Nationals",
    "ATH": "Athletics",  # 2025 Retrosheet code for the (Sacramento) Athletics
}


def _build_fullname_to_retro() -> dict[str, str]:
    """Invert RETRO_TO_FULLNAME and add historical / alternate franchise names."""
    mapping = {name: code for code, name in RETRO_TO_FULLNAME.items()}
    mapping.update(
        {
            "Cleveland Indians": "CLE",
            "Cleveland Guardians": "CLE",
            "Oakland Athletics": "OAK",
            "Los Angeles Angels of Anaheim": "ANA",
            # Names used before 2016, collapsed to the franchise's current key.
            "Anaheim Angels": "ANA",  # to 2004
            "Montreal Expos": "WAS",  # to 2004
            "Tampa Bay Devil Rays": "TBA",  # to 2007
            "Florida Marlins": "MIA",  # to 2011
            # Both Athletics spellings collapse to OAK so the franchise key is stable
            # across the 2025 rename.
            "Athletics": "OAK",
        }
    )
    return mapping


FULLNAME_TO_RETRO: Final[dict[str, str]] = _build_fullname_to_retro()

RETRO_FRANCHISE_CODES: Final[dict[str, str]] = {"ATH": "OAK"}
"""Retrosheet codes that are a renamed existing franchise, mapped to its matching key."""


def retro_franchise_code(code: object) -> object:
    """The franchise key for a Retrosheet team code (``ATH`` -> ``OAK``); others unchanged."""
    return RETRO_FRANCHISE_CODES.get(code, code) if isinstance(code, str) else code


def fullname_to_retro(name: object) -> str | None:
    """Map an MLB full team name to its Retrosheet franchise code.

    Args:
        name: Team name as published by the MLB Stats API. Non-strings (e.g. a pandas
            ``NaN`` passed through ``Series.map``) are accepted and yield ``None``.

    Returns:
        The Retrosheet code, or ``None`` if the name is unknown.
    """
    if not isinstance(name, str):
        return None
    return FULLNAME_TO_RETRO.get(name.strip())
