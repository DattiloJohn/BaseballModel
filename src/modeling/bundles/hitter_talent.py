"""B5: other estimates of the nine hitters (filters, cold, breaks, contact, context, age).

In plain words: tested ideas for judging how good tonight's nine hitters are. None made the
predictions better.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.bundles import base, filters, plays, rates

COLD_PRIOR_PA: Final[int] = 100
RECENT_GAMES: Final[int] = 30
EARLIER_GAMES: Final[int] = 300
BREAK_STANDARD_ERRORS: Final[float] = 2.0
MIN_BATTED_BALLS: Final[int] = 30
PITCHER_PRIOR_PA: Final[int] = 300
AGE_MIN_PA: Final[int] = 200
AGES: Final[tuple[int, int]] = (17, 48)
PARK_SEASONS: Final[int] = 3
PARK_PRIOR_PA: Final[int] = 6000


def rating_history(batters: pd.DataFrame) -> pd.DataFrame:
    """Batter games with wOBA minus the previous season's league and its plate appearances."""
    held = batters[batters["woba_den"] > 0].copy()
    league = base.league_rate(held, "woba_num", "woba_den", held["season"])
    held["observed"] = held["woba_num"] / held["woba_den"] - league
    held["size"] = held["woba_den"]
    return held


def filtered_states(batters: pd.DataFrame, lineups: pd.DataFrame) -> dict[str, NDArray[np.float64]]:
    """Each hitter's Kalman (N92) and score-driven (N98) state before tonight."""
    history = rating_history(batters)
    kalman, _ = filters.kalman_states(history)
    driven, _ = filters.score_driven_states(history)
    values = {}
    for name, states in (("kalman_hit_diff", kalman), ("gas_hit_diff", driven)):
        state = base.latest_before(states, lineups, "player_id", ["state"])["state"]
        values[name] = np.nan_to_num(state.to_numpy())
    return values


def cold_split(batters: pd.DataFrame, context: base.Context) -> NDArray[np.float64]:
    """On a cold night, wOBA in cold games against all games, 2016 on (N99)."""
    cold = context.games[["game_pk", "cold"]]
    history = batters[batters["season"] >= 2016].merge(cold, on="game_pk", validate="many_to_one")
    history = history.assign(setting=history["cold"].astype(int))
    lineups = context.lineups
    wanted = lineups.assign(setting=1)
    parts = ["woba_num", "woba_den"]
    split = base.prior_sums(history, wanted, ["player_id", "setting"], parts)
    overall = base.prior_sums(history, wanted, ["player_id"], parts)
    value = base.split_deviation(split, overall, COLD_PRIOR_PA)
    result: NDArray[np.float64] = np.where(lineups["cold"], value, 0.0)
    return result


def woba_variance(batters: pd.DataFrame, seasons: pd.Series[int]) -> NDArray[np.float64]:
    """The previous season's league variance of one plate appearance's wOBA value."""
    squares = sum(batters[name] * weight**2 for name, weight in base.WOBA_WEIGHTS.items())
    history = batters.assign(square=squares)
    mean = base.league_rate(history, "woba_num", "woba_den", seasons)
    second = base.league_rate(history, "square", "woba_den", seasons)
    variance: NDArray[np.float64] = second - mean**2
    return variance


def change_points(batters: pd.DataFrame, lineups: pd.DataFrame) -> NDArray[np.float64]:
    """The last 30 games' shrunk wOBA replaces the long one where they differ clearly (N177)."""
    parts = ["woba_num", "woba_den"]
    held = batters[batters["counted"]].sort_values(
        ["player_id", "day", "start_time", "game_pk"], kind="mergesort"
    )
    running = held.groupby("player_id", sort=False)[parts].cumsum()
    by_player = running.groupby(held["player_id"], sort=False)
    last = running - by_player.shift(RECENT_GAMES).fillna(0)
    earlier = running - by_player.shift(RECENT_GAMES + EARLIER_GAMES).fillna(0) - last
    games = held.groupby("player_id", sort=False).cumcount() + 1
    held = held.assign(
        num_new=last["woba_num"],
        den_new=last["woba_den"],
        num_old=earlier["woba_num"],
        den_old=earlier["woba_den"],
        enough=games >= 2 * RECENT_GAMES,
    )
    columns = ["num_new", "den_new", "num_old", "den_old", "enough"]
    state = base.latest_before(held, lineups, "player_id", columns)
    num_new, den_new, num_old, den_old = (state[name].to_numpy(dtype=float) for name in columns[:4])
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = num_new / den_new - num_old / den_old
        error = np.sqrt(woba_variance(batters, lineups["season"]) * (1 / den_new + 1 / den_old))
        broken = (np.abs(gap) > BREAK_STANDARD_ERRORS * error) & (state["enough"] == 1).to_numpy()
    long_run, league = rates.projected_woba(batters, lineups)
    recent = base.shrunk(num_new, den_new, league, rates.HITTER_PRIOR_PA)
    value: NDArray[np.float64] = np.where(broken, np.nan_to_num(recent - long_run), 0.0)
    return value


def batted_balls_sql() -> str:
    """Every batted ball with exit speed, launch angle, hit coordinates and its wOBA value."""
    return """
        SELECT game_pk, batter AS player_id, launch_speed, launch_angle, hc_x, hc_y, woba_value
        FROM silver.pitches
        WHERE launch_speed IS NOT NULL AND launch_angle IS NOT NULL AND description LIKE 'hit_into%'
    """


def windows(balls: pd.DataFrame, queries: pd.DataFrame, days: int) -> list[NDArray[np.int64]]:
    """For each query, the rows of ``balls`` by its player in the ``days`` before its day."""
    held = balls[balls["counted"]]
    held = held.sort_values(["player_id", "day"], kind="mergesort")
    index = held.index.to_numpy()
    ball_days = base.day_number(held["day"])
    players = held["player_id"].to_numpy()
    starts = {player: int(np.searchsorted(players, player)) for player in np.unique(players)}
    ends = {player: int(np.searchsorted(players, player, side="right")) for player in starts}
    query_days = base.day_number(queries["day"])
    result = []
    for player, day in zip(queries["player_id"].to_numpy(), query_days, strict=True):
        first, last = starts.get(player, 0), ends.get(player, 0)
        low = first + int(np.searchsorted(ball_days[first:last], day - days))
        high = first + int(np.searchsorted(ball_days[first:last], day))
        result.append(index[low:high])
    return result


def contact_quality(balls: pd.DataFrame, lineups: pd.DataFrame) -> dict[str, NDArray[np.float64]]:
    """90th percentile exit speed and launch-angle spread over 365 days against the league (N181)."""
    speed = balls["launch_speed"].to_numpy()
    angle = balls["launch_angle"].to_numpy()
    held = balls[balls["counted"]]
    by_season = held.groupby("season").agg(
        ev90=("launch_speed", lambda values: np.percentile(values, 90)),
        spread=("launch_angle", "std"),
    )
    league = by_season.sort_index().shift(1).reindex(lineups["season"].to_numpy())
    ev90 = np.zeros(len(lineups))
    spread = np.zeros(len(lineups))
    for row, rows in enumerate(windows(balls, lineups, 365)):
        if len(rows) >= MIN_BATTED_BALLS:
            ev90[row] = np.percentile(speed[rows], 90) - league["ev90"].iat[row]
            spread[row] = np.std(angle[rows], ddof=1) - league["spread"].iat[row]
    return {"ev90_diff": np.nan_to_num(ev90), "la_spread_diff": np.nan_to_num(spread)}


def venue_woba_factors(batters: pd.DataFrame, context: base.Context) -> pd.DataFrame:
    """Per venue and season: wOBA there over wOBA in its home club's road games, 3 seasons back."""
    games = context.games[["game_pk", "venue_id", "home_team_id", "away_team_id", "season"]]
    totals = batters[batters["counted"]].groupby("game_pk")[["woba_num", "woba_den"]].sum()
    games = games.join(totals, on="game_pk", how="inner")
    seasons = np.sort(games["season"].unique())
    rows = []
    for position, season in enumerate(seasons):
        recent = games[games["season"].isin(seasons[max(0, position - PARK_SEASONS) : position])]
        home_club = recent.groupby("venue_id")["home_team_id"].agg(lambda ids: ids.mode().iat[0])
        for venue, club in home_club.items():
            there = recent[(recent["venue_id"] == venue) & (recent["home_team_id"] == club)]
            road = recent[recent["away_team_id"] == club]
            if not len(there) or not len(road):
                continue
            ratio = (there["woba_num"].sum() / there["woba_den"].sum()) / (
                road["woba_num"].sum() / road["woba_den"].sum()
            )
            size = there["woba_den"].sum()
            factor = 1 + size / (size + PARK_PRIOR_PA) * (ratio - 1)
            rows.append((venue, season, factor))
    return pd.DataFrame(rows, columns=["venue_id", "season", "factor"])


def park_neutral(batters: pd.DataFrame, context: base.Context) -> NDArray[np.float64]:
    """Park-neutral wOBA moved into tonight's park, minus the raw projection (N182)."""
    factors = venue_woba_factors(batters, context)
    venues = context.games[["game_pk", "venue_id"]]
    history = batters.merge(venues, on="game_pk", validate="many_to_one")
    history = history.merge(factors, on=["venue_id", "season"], how="left").fillna({"factor": 1.0})
    history["neutral"] = history["woba_num"] / history["factor"]
    lineups = context.lineups
    sums = base.prior_sums(
        history, lineups, ["player_id"], ["neutral", "woba_den"], base.HISTORY_DAYS
    )
    league = base.league_rate(history, "neutral", "woba_den", lineups["season"])
    neutral = base.shrunk(sums[:, 0], sums[:, 1], league, rates.HITTER_PRIOR_PA)
    tonight = lineups.merge(factors, on=["venue_id", "season"], how="left")["factor"].fillna(1.0)
    raw, _ = rates.projected_woba(batters, lineups)
    value: NDArray[np.float64] = np.nan_to_num(neutral * tonight.to_numpy() - raw)
    return value


def opponent_adjusted(
    batters: pd.DataFrame, matchups: pd.DataFrame, lineups: pd.DataFrame
) -> NDArray[np.float64]:
    """The wOBA net of how good the opposing pitchers were last season, minus the raw one (N183)."""
    parts = ["woba_num", "woba_den"]
    held = base.with_woba(matchups)
    seasons = held[held["counted"]].groupby(["pitcher_id", "season"])[parts].sum()
    league = seasons.groupby("season").sum()
    held_seasons = np.sort(league.index.to_numpy())
    following = dict(pairwise(held_seasons))
    rate = league["woba_num"] / league["woba_den"]
    quality = seasons.reset_index()
    quality["gap"] = (
        base.shrunk(
            quality["woba_num"].to_numpy(),
            quality["woba_den"].to_numpy(),
            rate.reindex(quality["season"].to_numpy()).to_numpy(),
            PITCHER_PRIOR_PA,
        )
        - rate.reindex(quality["season"].to_numpy()).to_numpy()
    )
    quality["season"] = quality["season"].map(following)
    held = held.merge(
        quality[["pitcher_id", "season", "gap"]].dropna(), on=["pitcher_id", "season"], how="left"
    )
    held["adjusted"] = held["woba_num"] - held["woba_den"] * held["gap"].fillna(0.0)
    sums = base.prior_sums(
        held, lineups, ["player_id"], ["adjusted", "woba_den"], base.HISTORY_DAYS
    )
    raw, baseline = rates.projected_woba(batters, lineups)
    # the raw term's own baseline: a hitter with no history gets exactly 0
    adjusted = base.shrunk(sums[:, 0], sums[:, 1], baseline, rates.HITTER_PRIOR_PA)
    value: NDArray[np.float64] = np.nan_to_num(adjusted - raw)
    return value


def age_curve(seasons: pd.DataFrame) -> pd.Series[float]:
    """Cumulative mean wOBA change by age from consecutive seasons of 200 PA or more (N200)."""
    held = seasons[seasons["woba_den"] >= AGE_MIN_PA]
    later = held.assign(season=held["season"] - 1)
    pairs = held.merge(later, on=["player_id", "season"], suffixes=("", "_next"))
    change = pairs["woba_num_next"] / pairs["woba_den_next"] - pairs["woba_num"] / pairs["woba_den"]
    weight = np.minimum(pairs["woba_den"], pairs["woba_den_next"])
    frame = pd.DataFrame({"age": pairs["age"], "sum": change * weight, "weight": weight})
    totals = frame.groupby("age")[["sum", "weight"]].sum()
    ages = np.arange(AGES[0], AGES[1] + 1)
    steps = (totals["sum"] / totals["weight"]).reindex(ages).fillna(0.0)
    cumulative = np.concatenate([[0.0], np.cumsum(steps.to_numpy())])
    return pd.Series(cumulative, index=np.arange(AGES[0], AGES[1] + 2))


def ageing(
    batters: pd.DataFrame, lineups: pd.DataFrame, birth_years: pd.Series[float]
) -> NDArray[np.float64]:
    """Expected wOBA change from the age of the hitter's history to tonight's (N200)."""
    birth = birth_years.reindex(batters["player_id"].to_numpy()).to_numpy()
    history = batters.assign(
        age=batters["season"] - birth, weighted=batters["woba_den"] * batters["season"]
    )
    parts = ["woba_num", "woba_den"]
    seasons = (
        history[history["counted"]]
        .groupby(["player_id", "season"], as_index=False)[[*parts, "age"]]
        .agg({"woba_num": "sum", "woba_den": "sum", "age": "first"})
    )
    sums = base.prior_sums(
        history, lineups, ["player_id"], ["weighted", "woba_den"], base.HISTORY_DAYS
    )
    own_birth = birth_years.reindex(lineups["player_id"].to_numpy()).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        history_age = sums[:, 0] / sums[:, 1] - own_birth
    tonight = lineups["season"].to_numpy() - own_birth
    result = np.zeros(len(lineups))
    for season in np.unique(lineups["season"].to_numpy()):
        curve = age_curve(seasons[seasons["season"] < season])
        rows = np.nonzero(lineups["season"].to_numpy() == season)[0]
        now = np.interp(tonight[rows], curve.index, curve.to_numpy())
        then = np.interp(history_age[rows], curve.index, curve.to_numpy())
        result[rows] = now - then
    value: NDArray[np.float64] = np.nan_to_num(result)
    return value


def table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """The nine B5 columns."""
    context = base.load_context(connection, last_season)
    batters = base.load_lines(connection, "batter", last_season)
    lineups, sides = context.lineups, context.sides
    matchups = plays.with_games(connection, plays.matchup_lines_sql(), context)
    balls = plays.with_games(connection, batted_balls_sql(), context)
    births = connection.execute(
        "SELECT mlbam_id, birth_year FROM silver.player_xwalk WHERE mlbam_id IS NOT NULL"
    ).df()
    birth_years = births.drop_duplicates("mlbam_id").set_index("mlbam_id")["birth_year"]

    values = filtered_states(batters, lineups)
    values["cold_diff"] = cold_split(batters, context)
    values["changepoint_diff"] = change_points(batters, lineups)
    values.update(contact_quality(balls, lineups))
    values["park_neutral_diff"] = park_neutral(batters, context)
    values["opp_adj_diff"] = opponent_adjusted(batters, matchups, lineups)
    values["ageing_diff"] = ageing(batters, lineups, birth_years.astype(float))
    columns = {
        name: base.home_minus_away(sides, base.per_side(sides, lineups, value))
        for name, value in values.items()
    }
    return base.finish(context, columns)
