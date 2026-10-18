"""Phase 2 — parse Retrosheet game logs into normalized tables.

Game logs are game-level, so the tables that need play-by-play event files
(``events``, ``substitutions``, ``weather``) are emitted with a defined schema but no
rows here (:mod:`src.retrosheet.events` fills them from event files).
``batting``/``pitching``/``fielding`` are team-level, the granularity game logs carry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final, Literal, TypeAlias

import numpy as np
import pandas as pd

from src.core.config import get_logger
from src.core.teams import RETRO_TO_FULLNAME
from src.retrosheet.config import (
    AWAY_LINEUP_START,
    AWAY_STAT_FIELDS,
    GAMELOG_FIELDS,
    HOME_LINEUP_START,
    HOME_STAT_FIELDS,
    LINEUP_SLOTS,
    PROCESSED_DIR,
    UMPIRE_POSITIONS,
)
from src.retrosheet.download import season_paths

logger = get_logger("retrosheet.parse", timestamped=True)

RetrosheetTables: TypeAlias = dict[str, pd.DataFrame]
"""Parsed tables keyed by name (``games``, ``lineups``, …)."""
StatFamily = Literal["bat", "pit", "fld"]

EMPTY_TABLE_SCHEMAS: Final[dict[str, list[str]]] = {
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
}  # fmt: skip
"""Tables that need play-by-play event files; emitted empty with this schema."""


def _to_int(values: pd.Series[str]) -> pd.Series[int]:
    """Coerce a text column to nullable ``Int64`` (empty string -> ``<NA>``)."""
    text = values.astype("string")
    text = text.where(text.str.len() > 0)
    return pd.to_numeric(text, errors="coerce").astype("Int64")


def load_gamelog(season: int, text_path: Path | None = None) -> pd.DataFrame:
    """Load a season's raw game log as a 161-column frame of strings.

    Raises:
        FileNotFoundError: If the game log has not been downloaded.
    """
    path = text_path or season_paths(season)[1]
    if not path.exists():
        raise FileNotFoundError(f"game log not found for {season}: {path}")
    raw = pd.read_csv(
        path, header=None, dtype=str, keep_default_na=False, quotechar='"', na_filter=False
    )
    logger.info("season %s: loaded %d game-log rows (%d cols)", season, len(raw), raw.shape[1])
    return raw


def _field(raw: pd.DataFrame, field: str) -> pd.Series[str]:
    """A named game-log field as stripped text."""
    return raw[GAMELOG_FIELDS[field]].astype(str).str.strip()


def _stripped(raw: pd.DataFrame, index: int) -> pd.Series[str]:
    return raw[index].astype(str).str.strip()


def build_games(raw: pd.DataFrame, season: int) -> pd.DataFrame:
    """The primary game-level table with every game-log field the pipeline uses."""
    games = pd.DataFrame()
    games["date_raw"] = _field(raw, "date")  # the first real column establishes the row index
    games["season"] = season  # so this scalar broadcasts to every row
    games["game_date"] = pd.to_datetime(games["date_raw"], format="%Y%m%d", errors="coerce").dt.date
    games["doubleheader"] = _to_int(_field(raw, "doubleheader"))
    for text_field in (
        "day_of_week", "away_team", "home_team", "away_league", "home_league",
    ):  # fmt: skip
        games[text_field] = _field(raw, text_field)
    games["away_score"] = _to_int(_field(raw, "away_score"))
    games["home_score"] = _to_int(_field(raw, "home_score"))
    games["length_outs"] = _to_int(_field(raw, "length_outs"))
    games["innings_played"] = (games["length_outs"] / 6.0).round(1)
    games["day_night"] = _field(raw, "day_night")
    games["park_id"] = _field(raw, "park_id")
    games["attendance"] = _to_int(_field(raw, "attendance"))
    games["duration_minutes"] = _to_int(_field(raw, "duration_minutes"))
    for text_field in (
        "winning_pitcher_id", "winning_pitcher_name", "losing_pitcher_id",
        "losing_pitcher_name", "save_pitcher_id", "save_pitcher_name",
        "away_sp_id", "home_sp_id",
    ):  # fmt: skip
        games[text_field] = _field(raw, text_field)

    # Retrosheet's canonical game id: HOME + YYYYMMDD + doubleheader number
    games["retrosheet_game_id"] = (
        games["home_team"] + games["date_raw"] + games["doubleheader"].astype("Int64").astype(str)
    )
    # NULL on a tie or a suspended game without a decision
    home_score, away_score = games["home_score"], games["away_score"]
    no_winner = np.array(None, dtype=object)
    games["winning_team"] = np.where(
        (home_score > away_score).to_numpy(),
        games["home_team"].to_numpy(),
        np.where((away_score > home_score).to_numpy(), games["away_team"].to_numpy(), no_winner),
    )
    forfeit = _field(raw, "forfeit_info")
    completion = _field(raw, "completion_info")
    games["game_status"] = np.where(
        forfeit != "", "forfeit", np.where(completion != "", "suspended", "completed")
    )
    games["home_team_name"] = games["home_team"].map(RETRO_TO_FULLNAME)
    games["away_team_name"] = games["away_team"].map(RETRO_TO_FULLNAME)
    return games


def build_game_info(games: pd.DataFrame) -> pd.DataFrame:
    """Park, attendance, duration and day/night context (one row per game)."""
    return games[
        [
            "retrosheet_game_id", "game_date", "park_id", "attendance",
            "duration_minutes", "day_night", "day_of_week", "home_league", "away_league",
        ]
    ].copy()  # fmt: skip


def build_umpires(raw: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, umpire position); empty assignments dropped."""
    game_ids = games["retrosheet_game_id"].to_numpy()
    blocks = [
        pd.DataFrame(
            {
                "retrosheet_game_id": game_ids,
                "position": position.upper(),
                "umpire_id": _field(raw, f"ump_{position}_id").to_numpy(),
                "umpire_name": _field(raw, f"ump_{position}_name").to_numpy(),
            }
        )
        for position in UMPIRE_POSITIONS
    ]
    umpires = pd.concat(blocks, ignore_index=True)
    assigned = (umpires["umpire_id"] != "") | (umpires["umpire_name"] != "")
    return umpires[assigned].reset_index(drop=True)


def build_lineups(raw: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Starting lineups: one row per (game, team side, batting slot)."""
    game_ids = games["retrosheet_game_id"].to_numpy()
    blocks: list[pd.DataFrame] = []
    for side, block_start, team_column in (
        ("away", AWAY_LINEUP_START, "away_team"),
        ("home", HOME_LINEUP_START, "home_team"),
    ):
        team_codes = games[team_column].to_numpy()
        for slot in range(LINEUP_SLOTS):
            first_field = block_start + slot * 3  # (player id, name, position) triples
            blocks.append(
                pd.DataFrame(
                    {
                        "retrosheet_game_id": game_ids,
                        "team_side": side,
                        "team_code": team_codes,
                        "batting_order": slot + 1,
                        "player_id": _stripped(raw, first_field).to_numpy(),
                        "player_name": _stripped(raw, first_field + 1).to_numpy(),
                        "fielding_position": _to_int(_stripped(raw, first_field + 2)).to_numpy(),
                    }
                )
            )
    lineups = pd.concat(blocks, ignore_index=True)
    lineups = lineups[lineups["player_id"] != ""].reset_index(drop=True)
    return lineups.sort_values(["retrosheet_game_id", "team_side", "batting_order"]).reset_index(
        drop=True
    )


def _joined_home_teams(home_teams: pd.Series[str]) -> str:
    return ",".join(sorted(set(home_teams)))


def build_parks(games: pd.DataFrame) -> pd.DataFrame:
    """Park usage aggregated from the games table."""
    return (
        games.groupby("park_id")
        .agg(
            games=("retrosheet_game_id", "count"),
            first_date=("game_date", "min"),
            last_date=("game_date", "max"),
            home_teams=("home_team", _joined_home_teams),
        )
        .reset_index()
    )


def build_team_box(raw: pd.DataFrame, games: pd.DataFrame, family: StatFamily) -> pd.DataFrame:
    """Long team-level box score for one stat family (batting, pitching or fielding)."""
    game_ids = games["retrosheet_game_id"].to_numpy()
    prefix = f"{family}_"
    blocks: list[pd.DataFrame] = []
    for side, stat_fields, team_column in (
        ("away", AWAY_STAT_FIELDS, "away_team"),
        ("home", HOME_STAT_FIELDS, "home_team"),
    ):
        stats = {
            name.removeprefix(prefix): _to_int(_stripped(raw, index))
            for name, index in stat_fields.items()
            if name.startswith(prefix)
        }
        block = pd.DataFrame(stats)
        block.insert(0, "team_code", games[team_column].to_numpy())
        block.insert(0, "team_side", side)
        block.insert(0, "retrosheet_game_id", game_ids)
        block["level"] = "team"
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def parse_season(season: int, text_path: Path | None = None) -> RetrosheetTables:
    """Parse one season's game log into every normalized table."""
    raw = load_gamelog(season, text_path)
    games = build_games(raw, season)
    tables: RetrosheetTables = {
        "games": games,
        "game_info": build_game_info(games),
        "umpires": build_umpires(raw, games),
        "lineups": build_lineups(raw, games),
        "batting": build_team_box(raw, games, "bat"),
        "pitching": build_team_box(raw, games, "pit"),
        "fielding": build_team_box(raw, games, "fld"),
        "parks": build_parks(games),
    }
    for name, columns in EMPTY_TABLE_SCHEMAS.items():
        tables[name] = pd.DataFrame(columns=columns)
    return tables


def parse_all(seasons: tuple[int, ...]) -> RetrosheetTables:
    """Parse every season and concatenate each table across seasons."""
    per_season = [parse_season(season) for season in seasons]
    combined: RetrosheetTables = {
        name: pd.concat([season_tables[name] for season_tables in per_season], ignore_index=True)
        for name in per_season[0]
    }
    # parks span seasons: re-aggregate over the combined games
    combined["parks"] = build_parks(combined["games"])
    logger.info("parsed %d seasons: %d games total", len(seasons), len(combined["games"]))
    return combined


def write_tables(tables: RetrosheetTables, out_dir: Path = PROCESSED_DIR) -> None:
    """Write every table to ``{name}.parquet`` for ``warehouse --layers bronze`` to load."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    logger.info("wrote %d parquet tables to %s", len(tables), out_dir)
