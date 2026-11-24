"""Synthetic ``silver.pitches`` rows and the sequence table built from them (no warehouse)."""

from __future__ import annotations

import duckdb
import pandas as pd

from src.sequencing.sequence_table import pitch_sequence_sql
from tests.support import create_table


def pitch(game: int, at_bat: int, number: int, **fields: object) -> dict[str, object]:
    """A right-hander's four-seam to a right-handed batter, overridable field by field."""
    return {
        "game_pk": game, "game_year": 2024, "at_bat_number": at_bat, "pitch_number": number,
        "pitcher": 10, "batter": 20, "stand": "R", "p_throws": "R", "balls": 0, "strikes": 0,
        "outs_when_up": 0, "inning": 1, "inning_topbot": "Top", "on_1b": None, "on_2b": None,
        "on_3b": None, "fld_score": 0, "bat_score": 0, "n_thruorder_pitcher": 1,
        "pitch_type": "FF", "release_speed": 95.0, "release_spin_rate": 2300.0, "plate_x": 0.1,
        "plate_z": 2.5, "zone": 5, "pfx_x": -0.6, "pfx_z": 1.4, "release_pos_x": -2.0,
        "release_pos_z": 6.0, "vx0": 6.0, "vy0": -138.0, "vz0": -6.0, "ax": -10.0, "ay": 30.0,
        "az": -14.0, "description": "called_strike", "events": None, "launch_speed": None,
        "launch_speed_angle": None, "bb_type": None, "estimated_woba_using_speedangle": None,
        "woba_value": None, "woba_denom": None, "delta_run_exp": 0.05, **fields,
    }  # fmt: skip


def connection_with(
    pitches: list[dict[str, object]], games: dict[int, str] | None = None
) -> duckdb.DuckDBPyConnection:
    """An in-memory warehouse with ``silver.pitches`` and ``silver.games`` for the pitches."""
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    connection.execute("CREATE SCHEMA gold")
    frame = pd.DataFrame(pitches)
    create_table(connection, "silver.pitches", frame)
    spine = games or {
        int(game): f"2024-04-{int(game):02d} 19:05:00" for game in frame["game_pk"].unique()
    }
    create_table(
        connection,
        "silver.games",
        pd.DataFrame({"game_pk": list(spine), "game_date": pd.to_datetime(list(spine.values()))}),
    )
    return connection


def sequence_frame(
    pitches: list[dict[str, object]], games: dict[int, str] | None = None
) -> pd.DataFrame:
    """The sequence table's rows for ``pitches`` in game order."""
    connection = connection_with(pitches, games)
    try:
        return connection.execute(pitch_sequence_sql()).df()
    finally:
        connection.close()
