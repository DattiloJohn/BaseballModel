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
# Team maps now live in src/teams.py (single source of truth) and are re-exported
# here so existing imports (``from .config import fullname_to_retro``) keep working.
# --------------------------------------------------------------------------
from ..teams import (  # noqa: E402,F401
    RETRO_TO_FULLNAME, FULLNAME_TO_RETRO, fullname_to_retro,
)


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
