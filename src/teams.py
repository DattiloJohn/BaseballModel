"""Canonical team identity maps — the single source of truth for team naming.

Three vocabularies have to be reconciled across this project:

===============  ==========================  ==========================
vocabulary       example                     used by
===============  ==========================  ==========================
Statcast abbr.   ``ATH``, ``LAD``, ``CWS``   Baseball Savant pitch data
Retrosheet code  ``OAK``, ``LAN``, ``CHA``   Retrosheet game logs/events
MLB full name    ``Oakland Athletics``       MLB Stats API (the spine)
===============  ==========================  ==========================

Previously ``DEFAULT_TEAM_FULLNAME`` existed in **two** modules that had drifted
apart: ``functions.py`` (33 entries, ``ATH`` -> "Athletics") and
``StatcastData.py`` (41 entries, ``ATH`` -> "Oakland Athletics"). Because
``data_pipeline`` does ``from src.functions import *``, the smaller/divergent copy
silently shadowed the other, which would have stranded ~5,400 Athletics
team-games with no Statcast features (their team name would not have matched
``silver.games``). The maps live here now so that cannot recur.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Statcast abbreviation -> MLB full name
# ---------------------------------------------------------------------------
# Superset of the two former copies (the 33-entry one was a strict subset).
#
# ATH: Statcast uses ATH for the Athletics in *every* season, while the MLB spine
# says "Oakland Athletics" for 2016-2024. Mapping to "Oakland Athletics" is what
# makes the team-name join succeed for the modelled era. If/when 2025+ MLB data is
# ingested (franchise renamed to plain "Athletics" in Sacramento), this needs an
# era-aware rule rather than one constant — see ATHLETICS_NOTE below.
STATCAST_ABBR_TO_FULLNAME: dict[str, str] = {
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

ATHLETICS_NOTE = (
    "Athletics: Statcast ATH all seasons; Retrosheet OAK (<=2024) / ATH (2025+); "
    "MLB full name 'Oakland Athletics' (<=2024) / 'Athletics' (2025+)."
)

# Backwards-compatible alias — several modules imported this name.
DEFAULT_TEAM_FULLNAME = STATCAST_ABBR_TO_FULLNAME


# ---------------------------------------------------------------------------
# Retrosheet code <-> MLB full name
# ---------------------------------------------------------------------------
# The franchise key we match on is the Retrosheet code, so the Cleveland rename
# (Indians <=2021 -> Guardians 2022+) is handled by mapping BOTH names to CLE.
RETRO_TO_FULLNAME: dict[str, str] = {
    "ANA": "Los Angeles Angels",
    "ARI": "Arizona Diamondbacks",
    "ATL": "Atlanta Braves",
    "BAL": "Baltimore Orioles",
    "BOS": "Boston Red Sox",
    "CHA": "Chicago White Sox",
    "CHN": "Chicago Cubs",
    "CIN": "Cincinnati Reds",
    "CLE": "Cleveland Guardians",   # current name; Indians also maps to CLE below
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
    "ATH": "Athletics",   # 2025 Retrosheet code for the (Sacramento) Athletics
}

# Full name -> Retrosheet code, including historical / alternate names so the MLB
# side (which uses full names) can be reduced to the stable franchise code.
FULLNAME_TO_RETRO: dict[str, str] = {name: code for code, name in RETRO_TO_FULLNAME.items()}
FULLNAME_TO_RETRO.update({
    "Cleveland Indians": "CLE",
    "Cleveland Guardians": "CLE",
    "Oakland Athletics": "OAK",
    "Los Angeles Angels of Anaheim": "ANA",
})
# The Athletics use OAK (2015-2024) and ATH (2025) in Retrosheet. Both full-name
# spellings collapse to OAK so the franchise key is stable across the rename.
FULLNAME_TO_RETRO["Athletics"] = "OAK"


def fullname_to_retro(name: str) -> str | None:
    """Map an MLB full team name to its Retrosheet code (None if unknown)."""
    if not isinstance(name, str):
        return None
    return FULLNAME_TO_RETRO.get(name.strip())


def statcast_abbr_to_fullname(value, mapping: dict[str, str] | None = None):
    """Map a Statcast team abbreviation to its MLB full name.

    Unknown/blank values pass through unchanged so a new abbreviation surfaces as
    itself rather than silently becoming NULL.
    """
    mapping = STATCAST_ABBR_TO_FULLNAME if mapping is None else mapping
    if not isinstance(value, str):
        return value
    return mapping.get(value.strip().upper(), value)
