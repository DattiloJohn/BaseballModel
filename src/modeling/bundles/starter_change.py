"""B3: something changed for the starter (new club, old club, mix, speed, release, spot start).

In plain words: tested ideas about a starting pitcher whose situation just changed. None made the
predictions better.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.bundles import base

SPOT_DAYS: Final[int] = 30
SPOT_TEAM_GAMES: Final[int] = 15
RECENT_STARTS: Final[int] = 2
PITCH_TYPES: Final[tuple[str, ...]] = (
    "FF", "SI", "FC", "SL", "ST", "SV", "CU", "KC", "CS", "CH", "FS", "FO", "SC", "KN", "EP", "FA",
)  # fmt: skip


def pitch_shape_sql() -> str:
    """Per game and pitcher: fastball speed, release point sums and pitch-type counts."""
    counts = ", ".join(
        f"count(*) FILTER (WHERE pitch_type = '{kind}') AS type_{kind}" for kind in PITCH_TYPES
    )
    released = (
        "release_pos_x IS NOT NULL AND release_pos_z IS NOT NULL AND release_extension IS NOT NULL"
    )
    return f"""
        SELECT game_pk, pitcher AS player_id,
               coalesce(sum(release_speed) FILTER (WHERE pitch_type IN ('FF', 'SI')), 0) AS speed,
               count(release_speed) FILTER (WHERE pitch_type IN ('FF', 'SI')) AS fastballs,
               coalesce(sum(release_pos_x) FILTER (WHERE {released}), 0) AS rel_x,
               coalesce(sum(release_pos_z) FILTER (WHERE {released}), 0) AS rel_z,
               coalesce(sum(release_extension) FILTER (WHERE {released}), 0) AS rel_ext,
               count(*) FILTER (WHERE {released}) AS releases,
               {counts}
        FROM silver.pitches
        GROUP BY game_pk, pitcher
    """


def former_club(
    history: pd.DataFrame, queries: pd.DataFrame, club_column: str
) -> NDArray[np.bool_]:
    """Whether each query's player appeared for ``club_column``'s club in the window."""
    keyed = history.assign(club=history["team_id"], one=1)
    wanted = queries.assign(club=queries[club_column])
    seen = base.prior_sums(keyed, wanted, ["player_id", "club"], ["one"], base.HISTORY_DAYS)
    former: NDArray[np.bool_] = np.asarray(seen[:, 0] > 0, dtype=bool)
    return former


def new_club(appearances: pd.DataFrame, starts: pd.DataFrame) -> NDArray[np.float64]:
    """1 where the starter's last earlier appearance was for another club."""
    last = base.latest_before(
        appearances, starts, "player_id", ["team_id"], within_days=base.HISTORY_DAYS
    )["team_id"].to_numpy(dtype=float)
    changed = np.isfinite(last) & (last != starts["team_id"].to_numpy())
    flags: NDArray[np.float64] = changed.astype(np.float64)
    return flags


def recent_and_base(
    starts: pd.DataFrame, values: list[str]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per start: sums of ``values`` over the last two earlier starts and 1095 days before them."""
    held = starts[starts["counted"]].sort_values(
        ["player_id", "day", "start_time"], kind="mergesort"
    )
    recent = np.full((len(starts), len(values)), np.nan)
    before = np.full((len(starts), len(values)), np.nan)
    days = base.day_number(starts["day"])
    wanted = starts["player_id"].to_numpy()
    history = {
        player: (base.day_number(rows["day"]), rows[values].to_numpy(dtype=float))
        for player, rows in held.groupby("player_id", sort=False)
    }
    for row, player in enumerate(wanted):
        if player not in history:
            continue
        past_days, matrix = history[player]
        end = int(np.searchsorted(past_days, days[row], side="left"))
        if end < RECENT_STARTS:
            continue
        first_recent = end - RECENT_STARTS
        start = int(np.searchsorted(past_days, past_days[first_recent] - base.HISTORY_DAYS))
        recent[row] = matrix[first_recent:end].sum(axis=0)
        before[row] = matrix[start:first_recent].sum(axis=0)
    return recent, before


def mix_change(starts: pd.DataFrame) -> NDArray[np.float64]:
    """Distance between the recent and earlier pitch mixes times the change in K minus BB (N178)."""
    types = [f"type_{kind}" for kind in PITCH_TYPES]
    frame = starts.assign(margin=starts["k"] - starts["bb"])
    recent, before = recent_and_base(frame, [*types, "margin", "pa"])
    count = len(types)
    with np.errstate(invalid="ignore", divide="ignore"):
        now = recent[:, :count] / recent[:, :count].sum(axis=1, keepdims=True)
        then = before[:, :count] / before[:, :count].sum(axis=1, keepdims=True)
        distance = 0.5 * np.abs(now - then).sum(axis=1)
        form = recent[:, count] / recent[:, count + 1] - before[:, count] / before[:, count + 1]
        value = distance * form
    result: NDArray[np.float64] = np.nan_to_num(value)
    return result


def velocity_change(starts: pd.DataFrame) -> NDArray[np.float64]:
    """Fastball speed in the last start minus the 365 days before that start (N179).

    The last start may be of any age; NaN, and so 0, when it has no recorded four-seam or sinker.
    """
    held = starts[starts["counted"]].copy()
    prior = base.prior_sums(held, held, ["player_id"], ["speed", "fastballs"], 365)
    with np.errstate(invalid="ignore", divide="ignore"):
        held["change"] = held["speed"] / held["fastballs"] - prior[:, 0] / prior[:, 1]
    change = base.latest_before(held, starts, "player_id", ["change"])["change"]
    result: NDArray[np.float64] = np.nan_to_num(change.to_numpy())
    return result


def release_drift(starts: pd.DataFrame) -> NDArray[np.float64]:
    """Distance of the mean release point over the last two starts from the year before (N180)."""
    values = ["rel_x", "rel_z", "rel_ext", "releases"]
    frame = starts.fillna(dict.fromkeys(values, 0))
    held = frame[frame["counted"]].sort_values(["player_id", "day"], kind="mergesort")
    days = base.day_number(frame["day"])
    history = {
        player: (base.day_number(rows["day"]), rows[values].to_numpy(dtype=float))
        for player, rows in held.groupby("player_id", sort=False)
    }
    result = np.zeros(len(starts))
    for row, player in enumerate(frame["player_id"].to_numpy()):
        if player not in history:
            continue
        past_days, matrix = history[player]
        end = int(np.searchsorted(past_days, days[row], side="left"))
        if end < RECENT_STARTS:
            continue
        first_recent = end - RECENT_STARTS
        start = int(np.searchsorted(past_days, past_days[first_recent] - 365))
        recent = matrix[first_recent:end].sum(axis=0)
        before = matrix[start:first_recent].sum(axis=0)
        if recent[3] > 0 and before[3] > 0:
            result[row] = np.linalg.norm(recent[:3] / recent[3] - before[:3] / before[3])
    return result


def spot_start(context: base.Context, starts: pd.DataFrame) -> NDArray[np.float64]:
    """1 where the starter made no start in 30 days although his team played 15 games then (N193)."""
    made = starts.assign(one=1)
    own = base.prior_sums(made, starts, ["player_id"], ["one"], SPOT_DAYS)[:, 0]
    played = context.sides.assign(one=1)
    team = base.prior_sums(played, starts, ["team_id", "season"], ["one"], SPOT_DAYS)[:, 0]
    spot: NDArray[np.float64] = ((own == 0) & (team >= SPOT_TEAM_GAMES)).astype(np.float64)
    return spot


def table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """The seven B3 columns."""
    context = base.load_context(connection, last_season)
    pitchers = base.load_lines(connection, "pitcher", last_season)
    batters = base.load_lines(connection, "batter", last_season)
    starts = base.starter_lines(context, pitchers)
    shapes = connection.execute(pitch_shape_sql()).df()
    starts = starts.merge(shapes, on=["game_pk", "player_id"], how="left", validate="many_to_one")
    starts = starts.fillna(
        {f"type_{kind}": 0 for kind in PITCH_TYPES} | {"fastballs": 0, "speed": 0}
    )
    values = {
        "new_club_diff": new_club(pitchers, starts),
        "sp_former_diff": former_club(pitchers, starts, "opp_id").astype(float),
        "mix_change_diff": mix_change(starts),
        "velo_diff": velocity_change(starts),
        "release_diff": release_drift(starts),
        "spot_diff": spot_start(context, starts),
    }
    columns = {name: base.home_minus_away(starts, value) for name, value in values.items()}
    hitters = former_club(batters, context.lineups, "opp_id").astype(float)
    per_side = base.per_side(context.sides, context.lineups, hitters) * 9
    columns["hitters_former_diff"] = base.home_minus_away(context.sides, per_side)
    return base.finish(context, columns)
