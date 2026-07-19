"""Configuration, paths, team maps, and the Retrosheet game-log field layout.

Everything that another module might need to "know" about Retrosheet lives here
so the rest of the pipeline contains no magic indices or hard-coded team strings.
"""
from __future__ import annotations

import logging
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "retrosheet"
PROCESSED_DIR = DATA_DIR / "processed" / "retrosheet"
REPORTS_DIR = PROCESSED_DIR / "reports"

# The existing MLB Stats API "database" (discovered: a game-level CSV, not a DB).
MLB_GAMES_CSV = DATA_DIR / "MLB2021_2024New.csv"

# --------------------------------------------------------------------------
# Seasons & source
# --------------------------------------------------------------------------
FIRST_SEASON = 2015
LAST_SEASON = 2025
SEASONS = tuple(range(FIRST_SEASON, LAST_SEASON + 1))

GAMELOG_URL_TEMPLATE = "https://www.retrosheet.org/gamelogs/gl{season}.zip"

# Approximate full-season game count (2 teams x 162 / 2). 2020 was COVID-short.
EXPECTED_GAMES = {season: 2430 for season in SEASONS}
EXPECTED_GAMES[2020] = 900  # 60-game season
INCOMPLETE_SEASON_TOLERANCE = 0.10  # flag if games are >10% below expected

# --------------------------------------------------------------------------
# Retrosheet game-log field layout (161 comma-separated fields, no header).
# Verified against a real gl2021.txt row. Only the fields the pipeline uses are
# named; the full record is preserved on disk as the untouched raw file.
# Reference: https://www.retrosheet.org/gamelogs/glfields.txt
# --------------------------------------------------------------------------
GAMELOG_FIELDS: dict[str, int] = {
    "date": 0,                # YYYYMMDD, local park date
    "doubleheader": 1,        # 0 = single game, 1 = first, 2 = second
    "day_of_week": 2,
    "away_team": 3,           # Retrosheet 3-letter code
    "away_league": 4,
    "away_game_number": 5,
    "home_team": 6,
    "home_league": 7,
    "home_game_number": 8,
    "away_score": 9,
    "home_score": 10,
    "length_outs": 11,        # total outs in the game (both teams)
    "day_night": 12,          # D / N
    "completion_info": 13,    # non-empty => completed on a later date (suspended)
    "forfeit_info": 14,
    "protest_info": 15,
    "park_id": 16,
    "attendance": 17,
    "duration_minutes": 18,
    "away_line_score": 19,
    "home_line_score": 20,
    # Umpires: id + name per position
    "ump_hp_id": 77, "ump_hp_name": 78,
    "ump_1b_id": 79, "ump_1b_name": 80,
    "ump_2b_id": 81, "ump_2b_name": 82,
    "ump_3b_id": 83, "ump_3b_name": 84,
    "ump_lf_id": 85, "ump_lf_name": 86,
    "ump_rf_id": 87, "ump_rf_name": 88,
    # Managers
    "away_manager_id": 89, "away_manager_name": 90,
    "home_manager_id": 91, "home_manager_name": 92,
    # Decisions
    "winning_pitcher_id": 93, "winning_pitcher_name": 94,
    "losing_pitcher_id": 95, "losing_pitcher_name": 96,
    "save_pitcher_id": 97, "save_pitcher_name": 98,
    "gw_rbi_id": 99, "gw_rbi_name": 100,
    "away_sp_id": 101, "away_sp_name": 102,
    "home_sp_id": 103, "home_sp_name": 104,
    "additional_info": 159,
    "acquisition_info": 160,
}

# Team offensive stat blocks (away starts at 21, home at 49). 17 fields each,
# in this order per the Retrosheet spec.
_OFFENSE_KEYS = [
    "AB", "H", "2B", "3B", "HR", "RBI", "SH", "SF", "HBP", "BB",
    "IBB", "SO", "SB", "CS", "GIDP", "CI", "LOB",
]
_PITCH_KEYS = ["pitchers_used", "individual_ER", "team_ER", "WP", "balks"]
_DEFENSE_KEYS = ["PO", "A", "E", "passed_balls", "DP", "TP"]

AWAY_OFFENSE_START = 21
HOME_OFFENSE_START = 49
_BLOCK_LEN = len(_OFFENSE_KEYS) + len(_PITCH_KEYS) + len(_DEFENSE_KEYS)  # 28


def _team_stat_fields(start: int) -> dict[str, int]:
    """Map offense/pitching/defense stat names to their absolute field index."""
    out: dict[str, int] = {}
    idx = start
    for key in _OFFENSE_KEYS:
        out[f"bat_{key}"] = idx; idx += 1
    for key in _PITCH_KEYS:
        out[f"pit_{key}"] = idx; idx += 1
    for key in _DEFENSE_KEYS:
        out[f"fld_{key}"] = idx; idx += 1
    return out


AWAY_STAT_FIELDS = _team_stat_fields(AWAY_OFFENSE_START)   # indices 21..48
HOME_STAT_FIELDS = _team_stat_fields(HOME_OFFENSE_START)   # indices 49..76

# Starting lineup blocks: 9 players x (id, name, position) triples.
AWAY_LINEUP_START = 105   # 105..131
HOME_LINEUP_START = 132   # 132..158
LINEUP_SLOTS = 9

UMPIRE_POSITIONS = ("hp", "1b", "2b", "3b", "lf", "rf")

# --------------------------------------------------------------------------
# Team maps: Retrosheet 3-letter code <-> MLB Stats API full name.
# The franchise key we match on is the Retrosheet code, so the Cleveland rename
# (Indians <=2021 -> Guardians 2022+) is handled by mapping BOTH names to CLE.
# --------------------------------------------------------------------------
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
# The Athletics use OAK (2015-2024) and ATH (2025) in Retrosheet. The MLB DB only
# covers 2021-2024, so map the "Athletics" full name to OAK to align with that era.
FULLNAME_TO_RETRO["Athletics"] = "OAK"


def fullname_to_retro(name: str) -> str | None:
    """Map an MLB full team name to its Retrosheet code (None if unknown)."""
    if not isinstance(name, str):
        return None
    return FULLNAME_TO_RETRO.get(name.strip())


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def get_logger(name: str = "retrosheet") -> logging.Logger:
    """Return a module logger with a single structured stream handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def ensure_dirs() -> None:
    """Create all output directories (idempotent)."""
    for d in (RAW_DIR, PROCESSED_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
