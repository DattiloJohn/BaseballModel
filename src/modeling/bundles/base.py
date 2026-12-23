"""Shared games, histories and as-of sums behind the Phase 5 bundles. Read-only.

In plain words: loads the past games that the group of tested ideas in this folder all need.

Every history here is used with days strictly before the game's day, and a game finished on a
later day (``counted`` False) adds to none. 2020 is not in the main schema, so the "previous
season" of 2021 is 2019.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling import player_lines

COLD_BELOW_F: Final[float] = 55.0
HISTORY_DAYS: Final[int] = 1095
WOBA_WEIGHTS: Final[dict[str, float]] = {
    "bb": 0.69,
    "hbp": 0.72,
    "singles": 0.89,
    "doubles": 1.27,
    "triples": 1.62,
    "hr": 2.10,
}
EVENTS: Final[tuple[str, ...]] = ("free", "singles", "doubles", "triples", "hr")
"""Reach-base events of the run model; ``free`` is walks and hit batters."""
_DAY_SPAN: Final[int] = 1_000_000


class Context(NamedTuple):
    """Games through ``last_season``, their two sides and their starting nines."""

    games: pd.DataFrame
    sides: pd.DataFrame
    lineups: pd.DataFrame
    all_games: pd.DataFrame
    last_season: int


def games_extra_sql() -> str:
    """Venue, day or night, pre-game temperature and Elo for every game."""
    return """
        SELECT g.game_pk, i.venue_id, i.venue_name, i.day_night = 'night' AS night,
               w.air_temp_f_pre AS temperature, t.home_elo_pre, t.away_elo_pre,
               ln(t.elo_prob_home / (1 - t.elo_prob_home)) AS elo_logit,
               i.left_line_ft, i.left_center_ft, i.center_ft, i.right_center_ft, i.right_line_ft
        FROM silver.games g
        LEFT JOIN bronze.mlb_schedule_info i USING (game_pk)
        LEFT JOIN gold.air_weather w USING (game_pk)
        LEFT JOIN gold.team_strength t USING (game_pk)
    """


def lineups_sql() -> str:
    """The starting nine of each game side, in batting order."""
    return """
        SELECT game_pk, is_home, CAST(batting_order AS INTEGER) AS slot,
               mlbam_id AS player_id
        FROM silver.lineup_actual
    """


def build_sides(games: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game, home side first: team, opponent, starters and the setting."""
    shared = ["game_pk", "season", "day", "start_time", "venue_id", "night", "cold", "counted"]
    rows = []
    for own, other, is_home in (("home", "away", True), ("away", "home", False)):
        side = games[shared].copy()
        side["is_home"] = is_home
        side["team_id"] = games[f"{own}_team_id"]
        side["opp_id"] = games[f"{other}_team_id"]
        side["sp_id"] = games[f"{own}_sp_id"]
        side["opp_sp_id"] = games[f"{other}_sp_id"]
        side["score"] = games[f"{own}_score"]
        side["opp_score"] = games[f"{other}_score"]
        rows.append(side)
    return pd.concat(rows, ignore_index=True)


@lru_cache(maxsize=2)
def load_context(connection: duckdb.DuckDBPyConnection, last_season: int) -> Context:
    """Games, sides and lineups through ``last_season``.

    Raises:
        ValueError: If a join fanned out or a game has no nine on each side.
    """
    all_games = player_lines.load_games(connection)
    games = all_games.merge(
        connection.execute(games_extra_sql()).df(), on="game_pk", how="left", validate="one_to_one"
    )
    games = games[games["season"] <= last_season].reset_index(drop=True)
    games["night"] = games["night"].fillna(value=True).astype(bool)
    games["cold"] = games["temperature"] < COLD_BELOW_F
    sides = build_sides(games)
    lineups = connection.execute(lineups_sql()).df()
    lineups = lineups.merge(sides, on=["game_pk", "is_home"], validate="many_to_one")
    lineups = lineups.sort_values(["start_time", "game_pk", "is_home", "slot"], kind="mergesort")
    if len(lineups) != 9 * len(sides):
        raise ValueError("a game side has no full starting nine")
    return Context(games, sides, lineups.reset_index(drop=True), all_games, last_season)


@lru_cache(maxsize=4)
def load_lines(
    connection: duckdb.DuckDBPyConnection, role: player_lines.Role, last_season: int
) -> pd.DataFrame:
    """:func:`player_lines.load_lines` through ``last_season`` with wOBA parts and batters faced."""
    context = load_context(connection, last_season)
    lines = player_lines.load_lines(connection, role, context.all_games)
    lines = lines[lines["season"] <= last_season].reset_index(drop=True)
    return with_woba(lines)


def with_woba(lines: pd.DataFrame) -> pd.DataFrame:
    """``lines`` with ``woba_num``, ``woba_den`` and ``free`` (walks and hit batters)."""
    numerator = sum(lines[column] * weight for column, weight in WOBA_WEIGHTS.items())
    return lines.assign(
        woba_num=numerator,
        woba_den=lines["pa"] - lines["ibb"] - lines["no_woba"],
        free=lines["bb"] + lines["hbp"],
    )


# ---------------------------------------------------------------------------
# As-of sums
# ---------------------------------------------------------------------------
def day_number(days: pd.Series[pd.Timestamp]) -> NDArray[np.int64]:
    """Days since 1970 as integers."""
    numbers: NDArray[np.int64] = days.to_numpy().astype("datetime64[D]").astype(np.int64)
    return numbers


def prior_sums(
    history: pd.DataFrame,
    queries: pd.DataFrame,
    keys: Sequence[str],
    values: Sequence[str],
    window_days: int | None = None,
) -> NDArray[np.float64]:
    """Each query's totals of ``values`` over its key's history rows on earlier days.

    ``history`` and ``queries`` have ``keys`` and ``day``. A query sums the counted history rows
    of its key with a day strictly before its own, and no more than ``window_days`` back when
    given. Returns one row per query in ``queries``' order, zero where there is no history.
    """
    if "counted" in history:
        history = history[history["counted"]]
    both = pd.concat([history[list(keys)], queries[list(keys)]], ignore_index=True)
    codes = both.groupby(list(keys), sort=False, dropna=False).ngroup().to_numpy(dtype=np.int64)
    history_position = codes[: len(history)] * _DAY_SPAN + day_number(history["day"])
    order = np.argsort(history_position, kind="stable")
    positions = history_position[order]
    matrix = history[list(values)].to_numpy(dtype=float)[order]
    running = np.vstack([np.zeros(len(values)), np.cumsum(np.nan_to_num(matrix), axis=0)])
    query_keys = codes[len(history) :] * _DAY_SPAN
    query_days = day_number(queries["day"])
    start_day = 0 if window_days is None else query_days - window_days
    end = np.searchsorted(positions, query_keys + query_days, side="left")
    start = np.searchsorted(positions, query_keys + start_day, side="left")
    totals: NDArray[np.float64] = running[end] - running[start]
    return totals


def latest_before(
    history: pd.DataFrame,
    queries: pd.DataFrame,
    key: str,
    columns: Sequence[str],
    within_days: int | None = None,
) -> pd.DataFrame:
    """``columns`` of the last history row of each query's ``key`` on an earlier day.

    ``history`` rows carry state *including* themselves. NaN where the key has no earlier row (or
    none within ``within_days``). Rows come back in ``queries``' order and index.
    """
    if "counted" in history:
        history = history[history["counted"]]
    order = ["day", "start_time", "game_pk"] if "start_time" in history else ["day"]
    states = history.sort_values(order, kind="mergesort")[[key, "day", *columns]]
    wanted = queries[[key, "day"]].assign(_row=np.arange(len(queries)))
    wanted = wanted.sort_values("day", kind="mergesort")
    tolerance = None if within_days is None else pd.Timedelta(days=within_days)
    matched = pd.merge_asof(
        wanted.astype({key: "float64"}),
        states.astype({key: "float64"}),
        on="day",
        by=key,
        allow_exact_matches=False,
        tolerance=tolerance,
    )
    matched = matched.sort_values("_row", kind="mergesort")
    return matched[list(columns)].set_index(queries.index)


def league_previous(history: pd.DataFrame, values: Sequence[str]) -> pd.DataFrame:
    """Per season, the league totals of ``values`` in the previous held season (NaN for the first)."""
    counted = history[history["counted"]] if "counted" in history else history
    totals = counted.groupby("season")[list(values)].sum().sort_index()
    return totals.shift(1)


def league_rate(
    history: pd.DataFrame, numerator: str, denominator: str, seasons: pd.Series[int]
) -> NDArray[np.float64]:
    """The previous held season's league ``numerator / denominator`` for each of ``seasons``."""
    totals = league_previous(history, [numerator, denominator])
    rate = totals[numerator] / totals[denominator]
    matched: NDArray[np.float64] = rate.reindex(seasons.to_numpy()).to_numpy()
    return matched


def shrunk(
    numerator: NDArray[np.float64],
    denominator: NDArray[np.float64],
    base: NDArray[np.float64] | float,
    k: float,
) -> NDArray[np.float64]:
    """``(numerator + k * base) / (denominator + k)``."""
    value: NDArray[np.float64] = (numerator + k * np.asarray(base)) / (denominator + k)
    return value


def split_deviation(
    split: NDArray[np.float64], overall: NDArray[np.float64], k: float
) -> NDArray[np.float64]:
    """``n / (n + k) * (split rate - overall rate)`` from (numerator, denominator) columns."""
    split_num, split_den = split[:, 0], split[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = split_num / split_den - overall[:, 0] / overall[:, 1]
        value = split_den / (split_den + k) * gap
    result: NDArray[np.float64] = np.nan_to_num(value)
    return result


def home_minus_away(sides: pd.DataFrame, values: NDArray[np.float64]) -> pd.Series[float]:
    """One value per game from two-sided ``values`` (NaN counts as 0), indexed by ``game_pk``."""
    frame = pd.DataFrame(
        {
            "game_pk": sides["game_pk"].to_numpy(),
            "value": np.where(sides["is_home"], 1.0, -1.0) * np.nan_to_num(values),
        }
    )
    total: pd.Series[float] = frame.groupby("game_pk", sort=False)["value"].sum()
    return total


def lineup_mean(lineups: pd.DataFrame, values: NDArray[np.float64]) -> pd.Series[float]:
    """Mean over each side's nine of ``values`` (lineup order), aligned with the sides."""
    frame = lineups[["game_pk", "is_home"]].assign(value=np.nan_to_num(values))
    means: pd.Series[float] = frame.groupby(["game_pk", "is_home"], sort=False)["value"].mean()
    return means


def per_side(
    sides: pd.DataFrame, lineups: pd.DataFrame, values: NDArray[np.float64]
) -> NDArray[np.float64]:
    """:func:`lineup_mean` in the order of ``sides``."""
    means = lineup_mean(lineups, values)
    wanted = pd.MultiIndex.from_frame(sides[["game_pk", "is_home"]])
    ordered: NDArray[np.float64] = means.reindex(wanted).to_numpy()
    return ordered


def finish(context: Context, columns: dict[str, pd.Series[float]]) -> pd.DataFrame:
    """The bundle table: one row per game of ``context``, missing filled with 0.

    Raises:
        ValueError: If a column is infinite.
    """
    index = pd.Index(context.games["game_pk"], name="game_pk")
    table = pd.DataFrame(
        {name: series.reindex(index) for name, series in columns.items()}, index=index
    ).fillna(0.0)
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("a bundle column is not finite")
    return table


def game_column(context: Context, values: NDArray[np.float64]) -> pd.Series[float]:
    """A game-level column from ``values`` aligned with ``context.games``."""
    return pd.Series(np.nan_to_num(values), index=context.games["game_pk"].to_numpy())


def starter_lines(context: Context, pitchers: pd.DataFrame) -> pd.DataFrame:
    """One row per game side: the side and its listed starter's pitching line (NaN if none).

    A listed start in which he finished no plate appearance has no line. It is still a row to
    predict, but ``counted`` is False so that it adds nothing to any history.
    """
    lines = pitchers.drop(columns=["season", "start_time", "day", "counted", "team_id"])
    merged = context.sides.merge(
        lines.rename(columns={"player_id": "sp_id"}),
        on=["game_pk", "sp_id", "is_home"],
        how="left",
        validate="one_to_one",
    )
    return merged.assign(
        player_id=merged["sp_id"], counted=merged["counted"] & merged["pa"].notna()
    )
