"""Data access of the analytics library: the only module that reads the warehouse.

In plain words: fetches pitches and players from the database so the charts and tables have
something to show.

Queries are built by pure functions (:func:`pitch_query_sql`) and filtered inside DuckDB, so a
player's career loads thousands of rows and never the 7 million pitches. The metric modules take
the resulting DataFrames and do no I/O.

``plate_x`` and ``plate_z`` come back at the **front** of the plate in every season
(:func:`src.statcast.pitch_trajectory.plate_at_front_sql`): from 2026 Statcast measures them at
the middle of the plate. ``vx0/vy0/vz0`` come back referenced at 50 ft in every season
(:func:`src.statcast.fit_reference.pitches_at_reference_sql`): 2016 stores them at release.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator

from src.core.sql_helpers import SqlText
from src.statcast.fit_reference import pitches_at_reference_sql
from src.statcast.pitch_trajectory import plate_at_front_sql
from src.warehouse.warehouse import connect

PITCH_COLUMNS: Final[tuple[str, ...]] = (
    "game_pk", "game_year", "game_date", "at_bat_number", "pitch_number",
    "batter", "pitcher", "stand", "p_throws", "home_team", "away_team", "inning_topbot",
    "inning", "balls", "strikes", "outs_when_up", "on_1b", "on_2b", "on_3b",
    "pitch_type", "description", "events", "des", "type", "zone", "bb_type",
    "release_speed", "plate_x", "plate_z", "sz_top", "sz_bot",
    "launch_speed", "launch_angle", "launch_speed_angle", "hit_distance_sc", "hc_x", "hc_y",
    "estimated_ba_using_speedangle", "estimated_woba_using_speedangle",
    "estimated_slg_using_speedangle", "delta_run_exp",
)  # fmt: skip
"""The ``silver.pitches`` columns every hitting and discipline metric reads."""

PITCHING_COLUMNS: Final[tuple[str, ...]] = (
    *PITCH_COLUMNS,
    "bat_score", "post_bat_score", "fld_score", "post_fld_score", "post_home_score", "post_away_score",
    "n_thruorder_pitcher",
    "pfx_x", "pfx_z", "api_break_x_arm",
    "api_break_z_with_gravity", "release_pos_x", "release_pos_y", "release_pos_z",
    "release_spin_rate", "spin_axis", "release_extension", "effective_speed", "arm_angle",
    "vx0", "vy0", "vz0", "ax", "ay", "az",
)  # fmt: skip
"""``PITCH_COLUMNS`` plus the scores, movement, release and trajectory columns that the pitching,
pitch-shape and arsenal metrics read."""

_NAME: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")
_FRONT_PLATE_AXES: Final[dict[str, str]] = {"plate_x": "x", "plate_z": "z"}
_FIT_VELOCITIES: Final[frozenset[str]] = frozenset({"vx0", "vy0", "vz0"})


class PitchQuery(BaseModel):
    """Which pitches to load. An empty filter means no filter on that field."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    batters: tuple[int, ...] = ()
    pitchers: tuple[int, ...] = ()
    seasons: tuple[int, ...] = ()
    whole_games: bool = False
    """Return every pitch of the games the other filters match, not only the matching pitches.

    Needed for outs, runs and times through the order (:mod:`src.analysis.metrics.pitching`);
    filter to the pitchers or batters afterwards."""
    columns: tuple[str, ...] = PITCH_COLUMNS

    @field_validator("columns")
    @classmethod
    def _plain_names(cls, columns: tuple[str, ...]) -> tuple[str, ...]:
        bad = [column for column in columns if not _NAME.match(column)]
        if bad:
            raise ValueError(f"not plain column names: {bad}")
        return columns


def _id_list(values: Sequence[int]) -> SqlText:
    return ", ".join(str(int(value)) for value in values)


def pitch_query_sql(query: PitchQuery) -> SqlText:
    """SQL for the pitches ``query`` selects, in game and pitch order.

    Games are ordered by first-pitch time (``silver.games.game_date``), then ``game_pk``, then
    the pitch's place in the game, never by calendar date alone.
    """
    pitches, games = "silver.pitches", "silver.games"
    selected = [
        f"{plate_at_front_sql('p', _FRONT_PLATE_AXES[column])} AS {column}"  # type: ignore[arg-type]
        if column in _FRONT_PLATE_AXES
        else f"p.{column}"
        for column in query.columns
    ]
    selected.append("g.game_date AS game_start")
    filters = ["TRUE"]
    if query.batters:
        filters.append(f"p.batter IN ({_id_list(query.batters)})")
    if query.pitchers:
        filters.append(f"p.pitcher IN ({_id_list(query.pitchers)})")
    if query.seasons:
        filters.append(f"p.game_year IN ({_id_list(query.seasons)})")
    where = " AND ".join(filters)
    if query.whole_games:
        where = (
            f"p.game_pk IN (SELECT p.game_pk FROM {pitches} p WHERE {where})"
            if len(filters) > 1
            else "TRUE"
        )
    # only a query that reads the fit needs its columns
    source = pitches_at_reference_sql(pitches) if _FIT_VELOCITIES & set(query.columns) else pitches
    return f"""
        SELECT {", ".join(selected)}
        FROM {source} p
        JOIN {games} g ON g.game_pk = p.game_pk
        WHERE {where}
        ORDER BY g.game_date, p.game_pk, p.at_bat_number, p.pitch_number
    """


def load_pitches(
    query: PitchQuery, connection: duckdb.DuckDBPyConnection | None = None
) -> pd.DataFrame:
    """Load the pitches ``query`` selects (read-only unless a connection is passed).

    Args:
        query: The filters and columns.
        connection: An open warehouse connection; one is opened read-only when omitted.
    """
    sql = pitch_query_sql(query)
    if connection is not None:
        return connection.execute(sql).df()
    with connect(read_only=True) as owned:
        return owned.execute(sql).df()


def player_names_sql(player_ids: Sequence[int]) -> SqlText:
    """SQL for the names of MLBAM ``player_ids`` from the player crosswalk."""
    return f"""
        SELECT mlbam_id AS player_id, name_first || ' ' || name_last AS player_name
        FROM silver.player_xwalk
        WHERE mlbam_id IN ({_id_list(player_ids)})
    """


def load_player_names(
    player_ids: Sequence[int], connection: duckdb.DuckDBPyConnection | None = None
) -> pd.DataFrame:
    """Names for MLBAM ids (``player_id``, ``player_name``); ids the crosswalk lacks are absent."""
    if not player_ids:
        return pd.DataFrame(
            {"player_id": pd.Series(dtype="int64"), "player_name": pd.Series(dtype="str")}
        )
    sql = player_names_sql(player_ids)
    if connection is not None:
        return connection.execute(sql).df()
    with connect(read_only=True) as owned:
        return owned.execute(sql).df()
