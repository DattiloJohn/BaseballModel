"""Phase 2 — parse Retrosheet game logs into normalized parquet tables.

Game logs are game-level, so the tables that require play-by-play event files
(``events``, ``substitutions``, ``weather``) are emitted with a defined schema
but no rows; ``batting``/``pitching``/``fielding`` are produced at **team** level
(the granularity game logs provide). Everything else is fully populated.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    GAMELOG_FIELDS, AWAY_STAT_FIELDS, HOME_STAT_FIELDS,
    AWAY_LINEUP_START, HOME_LINEUP_START, LINEUP_SLOTS, UMPIRE_POSITIONS,
    RETRO_TO_FULLNAME, PROCESSED_DIR, get_logger,
)
from .download import season_paths

logger = get_logger("retrosheet.parse")

# Tables that need play-by-play event files; emitted empty-with-schema.
EMPTY_TABLE_SCHEMAS: dict[str, list[str]] = {
    "events": [
        "retrosheet_game_id", "event_number", "inning", "batting_team",
        "batter_id", "pitcher_id", "event_type", "description",
    ],
    "substitutions": [
        "retrosheet_game_id", "inning", "team", "player_id", "player_name",
        "position", "batting_order", "sub_type",
    ],
    "weather": [
        "retrosheet_game_id", "temperature_f", "wind_speed_mph",
        "wind_direction", "sky", "precipitation", "field_condition",
    ],
}


def _to_int(series: pd.Series) -> pd.Series:
    """Coerce a string column to nullable Int64 ('' -> <NA>)."""
    cleaned = series.astype("string")
    cleaned = cleaned.where(cleaned.str.len() > 0)   # empty string -> <NA>
    return pd.to_numeric(cleaned, errors="coerce").astype("Int64")


def load_gamelog(season: int) -> pd.DataFrame:
    """Load a season's raw GL{season}.TXT as a 161-column string frame."""
    _, txt_path = season_paths(season)
    if not txt_path.exists():
        raise FileNotFoundError(f"game log not found for {season}: {txt_path}")
    raw = pd.read_csv(txt_path, header=None, dtype=str, keep_default_na=False,
                      quotechar='"', na_filter=False)
    logger.info("season %s: loaded %d game-log rows (%d cols)", season, len(raw), raw.shape[1])
    return raw


def _col(raw: pd.DataFrame, field: str) -> pd.Series:
    """Return a named game-log field as a (stripped) string Series."""
    return raw[GAMELOG_FIELDS[field]].astype(str).str.strip()


def build_games(raw: pd.DataFrame, season: int) -> pd.DataFrame:
    """Build the primary game-level table with every available game-log field."""
    g = pd.DataFrame()
    g["date_raw"] = _col(raw, "date")          # first real column establishes the row index
    g["season"] = season                        # scalar now broadcasts across all rows
    g["game_date"] = pd.to_datetime(g["date_raw"], format="%Y%m%d", errors="coerce").dt.date
    g["doubleheader"] = _to_int(_col(raw, "doubleheader"))
    g["day_of_week"] = _col(raw, "day_of_week")
    g["away_team"] = _col(raw, "away_team")
    g["home_team"] = _col(raw, "home_team")
    g["away_league"] = _col(raw, "away_league")
    g["home_league"] = _col(raw, "home_league")
    g["away_score"] = _to_int(_col(raw, "away_score"))
    g["home_score"] = _to_int(_col(raw, "home_score"))
    g["length_outs"] = _to_int(_col(raw, "length_outs"))
    g["innings_played"] = (g["length_outs"] / 6.0).round(1)
    g["day_night"] = _col(raw, "day_night")
    g["park_id"] = _col(raw, "park_id")
    g["attendance"] = _to_int(_col(raw, "attendance"))
    g["duration_minutes"] = _to_int(_col(raw, "duration_minutes"))
    g["winning_pitcher_id"] = _col(raw, "winning_pitcher_id")
    g["winning_pitcher_name"] = _col(raw, "winning_pitcher_name")
    g["losing_pitcher_id"] = _col(raw, "losing_pitcher_id")
    g["losing_pitcher_name"] = _col(raw, "losing_pitcher_name")
    g["save_pitcher_id"] = _col(raw, "save_pitcher_id")
    g["save_pitcher_name"] = _col(raw, "save_pitcher_name")
    g["away_sp_id"] = _col(raw, "away_sp_id")
    g["home_sp_id"] = _col(raw, "home_sp_id")

    # Retrosheet canonical game id: HOME + YYYYMMDD + doubleheader number.
    g["retrosheet_game_id"] = (
        g["home_team"] + g["date_raw"] + g["doubleheader"].astype("Int64").astype(str)
    )

    # Winning team code (None on a tie / suspended-without-decision).
    g["winning_team"] = np.where(
        g["home_score"] > g["away_score"], g["home_team"],
        np.where(g["away_score"] > g["home_score"], g["away_team"], None),
    )

    forfeit = _col(raw, "forfeit_info")
    completion = _col(raw, "completion_info")
    status = np.where(forfeit != "", "forfeit",
                      np.where(completion != "", "suspended", "completed"))
    g["game_status"] = status
    g["home_team_name"] = g["home_team"].map(RETRO_TO_FULLNAME)
    g["away_team_name"] = g["away_team"].map(RETRO_TO_FULLNAME)
    return g


def build_game_info(raw: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Park / attendance / duration / day-night context (one row per game)."""
    info = games[[
        "retrosheet_game_id", "game_date", "park_id", "attendance",
        "duration_minutes", "day_night", "day_of_week", "home_league", "away_league",
    ]].copy()
    return info


def build_umpires(raw: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, umpire position); empty assignments dropped."""
    rows = []
    gid = games["retrosheet_game_id"].to_numpy()
    for pos in UMPIRE_POSITIONS:
        ids = _col(raw, f"ump_{pos}_id").to_numpy()
        names = _col(raw, f"ump_{pos}_name").to_numpy()
        block = pd.DataFrame({
            "retrosheet_game_id": gid, "position": pos.upper(),
            "umpire_id": ids, "umpire_name": names,
        })
        rows.append(block)
    ump = pd.concat(rows, ignore_index=True)
    ump = ump[(ump["umpire_id"] != "") | (ump["umpire_name"] != "")].reset_index(drop=True)
    return ump


def build_lineups(raw: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Starting lineups: one row per (game, team side, batting slot)."""
    gid = games["retrosheet_game_id"].to_numpy()
    rows = []
    for side, start, team_col in (("away", AWAY_LINEUP_START, "away_team"),
                                  ("home", HOME_LINEUP_START, "home_team")):
        team_code = games[team_col].to_numpy()
        for slot in range(LINEUP_SLOTS):
            base = start + slot * 3
            block = pd.DataFrame({
                "retrosheet_game_id": gid,
                "team_side": side,
                "team_code": team_code,
                "batting_order": slot + 1,
                "player_id": raw[base].astype(str).str.strip().to_numpy(),
                "player_name": raw[base + 1].astype(str).str.strip().to_numpy(),
                "fielding_position": _to_int(raw[base + 2].astype(str).str.strip()).to_numpy(),
            })
            rows.append(block)
    line = pd.concat(rows, ignore_index=True)
    line = line[line["player_id"] != ""].reset_index(drop=True)
    return line.sort_values(["retrosheet_game_id", "team_side", "batting_order"]).reset_index(drop=True)


def build_parks(games: pd.DataFrame) -> pd.DataFrame:
    """Aggregate park usage from the games table."""
    parks = (
        games.groupby("park_id")
        .agg(games=("retrosheet_game_id", "count"),
             first_date=("game_date", "min"),
             last_date=("game_date", "max"),
             home_teams=("home_team", lambda s: ",".join(sorted(set(s)))))
        .reset_index()
    )
    return parks


def _team_box(raw: pd.DataFrame, games: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Long team-level box for a stat family (prefix in {'bat','pit','fld'})."""
    gid = games["retrosheet_game_id"].to_numpy()
    frames = []
    for side, fields, team_col in (("away", AWAY_STAT_FIELDS, "away_team"),
                                   ("home", HOME_STAT_FIELDS, "home_team")):
        cols = {name[len(prefix) + 1:]: _to_int(raw[idx].astype(str).str.strip())
                for name, idx in fields.items() if name.startswith(prefix + "_")}
        block = pd.DataFrame(cols)
        block.insert(0, "team_code", games[team_col].to_numpy())
        block.insert(0, "team_side", side)
        block.insert(0, "retrosheet_game_id", gid)
        block["level"] = "team"
        frames.append(block)
    return pd.concat(frames, ignore_index=True)


def build_batting(raw, games):   # noqa: ANN001
    """Team-level batting box (game logs do not carry player-level box scores)."""
    return _team_box(raw, games, "bat")


def build_pitching(raw, games):  # noqa: ANN001
    """Team-level pitching box."""
    return _team_box(raw, games, "pit")


def build_fielding(raw, games):  # noqa: ANN001
    """Team-level fielding box."""
    return _team_box(raw, games, "fld")


def parse_season(season: int) -> dict[str, pd.DataFrame]:
    """Parse one season into all normalized tables."""
    raw = load_gamelog(season)
    games = build_games(raw, season)
    tables = {
        "games": games,
        "game_info": build_game_info(raw, games),
        "umpires": build_umpires(raw, games),
        "lineups": build_lineups(raw, games),
        "batting": build_batting(raw, games),
        "pitching": build_pitching(raw, games),
        "fielding": build_fielding(raw, games),
        "parks": build_parks(games),
    }
    for name, cols in EMPTY_TABLE_SCHEMAS.items():
        tables[name] = pd.DataFrame(columns=cols)
    return tables


def parse_all(seasons: tuple[int, ...]) -> dict[str, pd.DataFrame]:
    """Parse every season and concatenate each table across seasons."""
    per_season = [parse_season(s) for s in seasons]
    combined: dict[str, pd.DataFrame] = {}
    for name in per_season[0]:
        combined[name] = pd.concat([ps[name] for ps in per_season], ignore_index=True)
    # parks is season-agnostic; re-aggregate across the combined games table.
    combined["parks"] = build_parks(combined["games"])
    logger.info("parsed %d seasons: %d games total", len(seasons), len(combined["games"]))
    return combined


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path = PROCESSED_DIR) -> None:
    """Write every table to ``{name}.parquet`` (and games/events aliases)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    # Phase-7 deliverable aliases.
    tables["games"].to_parquet(out_dir / "retrosheet_games.parquet", index=False)
    tables["events"].to_parquet(out_dir / "retrosheet_events.parquet", index=False)
    logger.info("wrote %d parquet tables to %s", len(tables), out_dir)
