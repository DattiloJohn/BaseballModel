"""B9: Coors, park run factors that restart on wall changes, and lineups moved into the park.

In plain words: tested ideas about how the ballpark changes scoring. None helped enough to
be used.
"""

from __future__ import annotations

from typing import Final, cast

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.bundles import base, hitter_talent, plays

COORS_VENUE: Final[int] = 19
ROCKIES: Final[int] = 115
PARK_SEASONS: Final[int] = 3
PARK_PRIOR_GAMES: Final[int] = 81
BALL_PRIOR: Final[int] = 200
HANGOVER_GAMES: Final[int] = 3
HOME_PLATE: Final[tuple[float, float]] = (125.42, 198.27)
"""Hit-coordinate position of home plate on Statcast's spray chart."""
SPRAY_EDGE_DEGREES: Final[float] = 15.0
WALLS: Final[tuple[str, ...]] = (
    "left_line_ft", "left_center_ft", "center_ft", "right_center_ft", "right_line_ft",
)  # fmt: skip


def run_factors(games: pd.DataFrame) -> pd.DataFrame:
    """Per venue and season: runs there over runs in its home club's road games, shrunk.

    Uses the previous three held seasons, and only those since the venue's wall distances last
    changed.
    """
    runs = games.assign(runs=games["home_score"] + games["away_score"])
    walls = runs.groupby(["venue_id", "season"])[list(WALLS)].median().astype(float)
    held = runs[runs["counted"]]
    seasons = np.sort(runs["season"].unique())
    rows = []
    for key, tonight in walls.iterrows():
        venue, season = cast("tuple[int, int]", key)
        position = int(np.searchsorted(seasons, season))
        usable: list[int] = []
        for earlier in seasons[max(0, position - PARK_SEASONS) : position][::-1]:
            if (venue, earlier) not in walls.index:
                continue
            before = walls.loc[(venue, earlier)]
            changed = (before.notna() & tonight.notna() & (before != tonight)).any()
            if changed:
                break
            usable.append(earlier)
        recent = held[held["season"].isin(usable)]
        there = recent[recent["venue_id"] == venue]
        if not len(there):
            continue
        club = there["home_team_id"].mode().iat[0]
        there = there[there["home_team_id"] == club]
        road = recent[recent["away_team_id"] == club]
        if not len(road):
            continue
        ratio = there["runs"].mean() / road["runs"].mean()
        factor = 1 + len(there) / (len(there) + PARK_PRIOR_GAMES) * (ratio - 1)
        rows.append((venue, season, factor))
    return pd.DataFrame(rows, columns=["venue_id", "season", "factor"])


def ball_bins(balls: pd.DataFrame) -> NDArray[np.int64]:
    """Exit speed (5 mph), launch angle (10 degrees) and spray third of each batted ball."""
    speed = (balls["launch_speed"].to_numpy(dtype=float) // 5).astype(np.int64)
    angle = ((balls["launch_angle"].to_numpy(dtype=float) + 90) // 10).astype(np.int64)
    across = balls["hc_x"].to_numpy(dtype=float) - HOME_PLATE[0]
    deep = HOME_PLATE[1] - balls["hc_y"].to_numpy(dtype=float)
    spray = np.degrees(np.arctan2(across, deep))
    third = np.where(spray < -SPRAY_EDGE_DEGREES, 0, np.where(spray > SPRAY_EDGE_DEGREES, 2, 1))
    third = np.where(np.isfinite(spray), third, 1)
    bins: NDArray[np.int64] = speed * 1000 + angle * 10 + third
    return bins


def ball_values(balls: pd.DataFrame) -> dict[int, tuple[pd.Series[float], pd.DataFrame]]:
    """Per season: league value by bin and venue totals by bin over the three seasons before."""
    seasons = np.sort(balls["season"].unique())
    held = balls[balls["counted"]]
    tables: dict[int, tuple[pd.Series[float], pd.DataFrame]] = {}
    for position, season in enumerate(seasons):
        recent = held[held["season"].isin(seasons[max(0, position - PARK_SEASONS) : position])]
        if not len(recent):
            continue
        league = recent.groupby("bin")["woba_value"].mean()
        venues = recent.groupby(["venue_id", "bin"])["woba_value"].agg(["sum", "count"])
        tables[int(season)] = (league, venues)
    return tables


def park_translation(
    connection: duckdb.DuckDBPyConnection, context: base.Context
) -> NDArray[np.float64]:
    """The lineup's recent batted balls in tonight's park against the average park (N198)."""
    balls = plays.with_games(connection, hitter_talent.batted_balls_sql(), context)
    balls = balls.merge(
        context.games[["game_pk", "venue_id"]], on="game_pk", validate="many_to_one"
    )
    balls = balls[balls["woba_value"].notna()].reset_index(drop=True)
    balls["bin"] = ball_bins(balls)
    tables = ball_values(balls)
    lineups = context.lineups
    rows = hitter_talent.windows(balls, lineups, 365)
    numbers, bins = np.unique(balls["bin"].to_numpy(), return_inverse=True)
    sides = lineups[["season", "venue_id"]].to_numpy()
    result = np.zeros(len(context.sides))
    positions = {
        key: index
        for index, key in enumerate(zip(context.sides["game_pk"], context.sides["is_home"], strict=True))
    }  # fmt: skip
    lookup: dict[tuple[int, int], tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    keys = list(zip(lineups["game_pk"], lineups["is_home"], strict=True))
    for first in range(0, len(lineups), 9):
        season, venue = int(sides[first][0]), int(sides[first][1])
        if season not in tables:
            continue
        if (season, venue) not in lookup:
            league, venues = tables[season]
            neutral = league.reindex(numbers, fill_value=0.0).to_numpy()
            there = neutral.copy()
            if venue in venues.index.get_level_values(0):
                local = venues.loc[venue]
                at = np.searchsorted(numbers, local.index)
                there[at] = (local["sum"] + BALL_PRIOR * neutral[at]) / (
                    local["count"] + BALL_PRIOR
                )
            lookup[(season, venue)] = (neutral, there)
        neutral, there = lookup[(season, venue)]
        chosen = bins[np.concatenate(rows[first : first + 9])]
        base_total, park_total = neutral[chosen].sum(), there[chosen].sum()
        if base_total > 0:
            result[positions[keys[first]]] = park_total / base_total - 1
    return result


def coors_hangover(context: base.Context) -> NDArray[np.float64]:
    """1 in a team's first three games after a series at Coors Field (N199)."""
    sides = context.sides
    held = sides[sides["counted"]].sort_values(["team_id", "start_time", "game_pk"])
    history = {
        team: (base.day_number(rows["day"]), rows["venue_id"].to_numpy(), rows["season"].to_numpy())
        for team, rows in held.groupby("team_id", sort=False)
    }
    days = base.day_number(sides["day"])
    result = np.zeros(len(sides))
    for row, (team, venue, season) in enumerate(
        zip(sides["team_id"], sides["venue_id"], sides["season"], strict=True)
    ):
        if venue == COORS_VENUE:
            continue
        past_days, venues, seasons = history[team]
        end = int(np.searchsorted(past_days, days[row], side="left"))
        recent = slice(max(0, end - HANGOVER_GAMES), end)
        if ((venues[recent] == COORS_VENUE) & (seasons[recent] == season)).any():
            result[row] = 1.0
    return result


def table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """The four B9 columns."""
    context = base.load_context(connection, last_season)
    games = context.games
    coors = (games["home_team_id"] == ROCKIES) & (games["venue_id"] == COORS_VENUE)
    factors = run_factors(games)
    factor = games[["venue_id", "season"]].merge(factors, how="left")["factor"].fillna(1.0)
    columns = {
        "coors_home": base.game_column(context, coors.to_numpy(dtype=float)),
        "park_cp_x_elo": base.game_column(
            context, games["elo_logit"].to_numpy() * (factor.to_numpy() - 1)
        ),
        "bb_park_diff": base.home_minus_away(context.sides, park_translation(connection, context)),
        "coors_hangover_diff": base.home_minus_away(context.sides, coors_hangover(context)),
    }
    return base.finish(context, columns)
