"""Per-player, per-game pitching and batting lines from the play-by-play, 2000 on.

In plain words: works out each player's batting or pitching line for every game since 2000.

The data behind the Phase 3 player experiments (README §9 item 51): read-only, builds no table.
Runs are those scored while the pitcher was on the mound, so an inherited runner is charged to
the reliever, unlike the box score's charged runs.
"""

from collections.abc import Sequence
from typing import Final, Literal

import duckdb
import numpy as np
import pandas as pd

from src.warehouse.finished_later import load_finished_later

Role = Literal["pitcher", "batter"]

RUNNER_EVENTS: Final[tuple[str, ...]] = (
    "wild_pitch",
    "passed_ball",
    "balk",
    "other_out",
    "other_advance",
    "defensive_indiff",
    "runner_double_play",
)
"""Completed plays that are not plate appearances, besides steals, caught stealing and pickoffs."""


def player_lines_sql(role: Role) -> str:
    """One row per game and player: plate appearances, outs, outcomes and runs on the mound.

    ``is_home`` is the player's own side (the home team pitches the top of an inning).
    """
    runners = ", ".join(f"'{event}'" for event in RUNNER_EVENTS)
    own_side = "is_top_inning" if role == "pitcher" else "NOT is_top_inning"
    return f"""
        WITH plays AS (
            SELECT game_pk, {role}_id AS player_id, {own_side} AS is_home,
                   event_type,
                   is_complete
                   AND event_type NOT IN ({runners})
                   AND NOT regexp_matches(event_type, '^(stolen_base|caught_stealing|pickoff)')
                       AS is_pa,
                   outs - coalesce(lag(outs) OVER half_inning, 0) AS outs_made,
                   home_score + away_score
                   - coalesce(lag(home_score + away_score) OVER game, 0) AS runs
            FROM bronze.mlb_pbp_plays
            WINDOW half_inning AS (PARTITION BY game_pk, inning, half_inning ORDER BY at_bat_index),
                   game AS (PARTITION BY game_pk ORDER BY at_bat_index)
        )
        SELECT game_pk, player_id, is_home,
               count(*) FILTER (WHERE is_pa) AS pa,
               sum(outs_made) AS outs,
               sum(runs) AS runs,
               count(*) FILTER (WHERE is_pa AND event_type LIKE 'strikeout%') AS k,
               count(*) FILTER (WHERE is_pa AND event_type = 'walk') AS bb,
               count(*) FILTER (WHERE is_pa AND event_type = 'intent_walk') AS ibb,
               count(*) FILTER (WHERE is_pa AND event_type = 'hit_by_pitch') AS hbp,
               count(*) FILTER (WHERE is_pa AND event_type = 'single') AS singles,
               count(*) FILTER (WHERE is_pa AND event_type = 'double') AS doubles,
               count(*) FILTER (WHERE is_pa AND event_type = 'triple') AS triples,
               count(*) FILTER (WHERE is_pa AND event_type = 'home_run') AS hr,
               count(*) FILTER (
                   WHERE is_pa AND (event_type LIKE 'sac_bunt%' OR event_type = 'catcher_interf')
               ) AS no_woba
        FROM plays
        GROUP BY game_pk, player_id, is_home
    """


def games_sql() -> str:
    """Every MLB game with its start, Eastern day, teams, score and listed starters."""
    return """
        SELECT g.game_pk, CAST(g.season AS INTEGER) AS season, g.game_date AS start_time,
               g.local_date AS day, g.home_team_id, g.away_team_id, g.home_score, g.away_score,
               b.homeSP_ID AS home_sp_id, b.awaySP_ID AS away_sp_id
        FROM silver.games g LEFT JOIN silver.game_boxscore b USING (game_pk)
        ORDER BY g.game_date, g.game_pk
    """


def load_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """:func:`games_sql` with ``counted`` False for a game finished on a later day."""
    games = connection.execute(games_sql()).df()
    games["day"] = pd.to_datetime(games["day"])
    games["counted"] = ~games["game_pk"].isin(load_finished_later(connection))
    return games


def load_lines(
    connection: duckdb.DuckDBPyConnection, role: Role, games: pd.DataFrame
) -> pd.DataFrame:
    """Player lines joined to ``games`` (day, season, start, team), oldest first.

    Raises:
        ValueError: If a line's game is missing from ``games`` or a join fanned out.
    """
    lines = connection.execute(player_lines_sql(role)).df()
    columns = ["game_pk", "season", "start_time", "day", "counted", "home_team_id", "away_team_id"]
    joined = lines.merge(games[columns], on="game_pk", how="left", validate="many_to_one")
    if joined["day"].isna().any():
        raise ValueError(f"{role} lines without a game in silver.games")
    joined["team_id"] = joined["home_team_id"].where(joined["is_home"], joined["away_team_id"])
    joined = joined.drop(columns=["home_team_id", "away_team_id"])
    order = ["start_time", "game_pk", "player_id"]
    return joined.sort_values(order, kind="mergesort").reset_index(drop=True)


def sums_before(
    history: pd.DataFrame,
    queries: pd.DataFrame,
    values: Sequence[str],
    window_days: int | None = None,
) -> pd.DataFrame:
    """Each query's totals of ``values`` over its key's earlier days.

    ``history`` and ``queries`` have ``key`` and ``day``. A query sums the history rows of its
    key with a day strictly before its own, and no more than ``window_days`` back when given.
    Rows come back in ``queries``' order and index, zero where there is no history.
    """
    ordered = history.sort_values(["key", "day"], kind="mergesort")
    groups = {
        key: (group["day"].to_numpy(), group[list(values)].to_numpy(dtype=float))
        for key, group in ordered.groupby("key", sort=False)
    }
    totals = {
        key: (days, np.vstack([np.zeros(len(values)), np.cumsum(rows, axis=0)]))
        for key, (days, rows) in groups.items()
    }
    output = np.zeros((len(queries), len(values)))
    window = None if window_days is None else np.timedelta64(window_days, "D")
    pairs = zip(queries["key"].to_numpy(), queries["day"].to_numpy(), strict=True)
    for row, (key, day) in enumerate(pairs):
        if key not in totals:
            continue
        days, running = totals[key]
        end = np.searchsorted(days, day, side="left")
        start = 0 if window is None else np.searchsorted(days, day - window, side="left")
        output[row] = running[end] - running[start]
    return pd.DataFrame(output, columns=list(values), index=queries.index)
