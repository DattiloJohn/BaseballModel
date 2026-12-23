"""B7: call-ups, closer speed, staff size, late scoring, expected outs and weighted bullpens.

In plain words: tested ideas about relief pitchers. None made the predictions better.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.bundles import base, plays

QUALITY_PRIOR_BF: Final[int] = 300
RECENT_DAYS: Final[int] = 14
RELIEF_DAYS: Final[int] = 30
CLOSERS: Final[int] = 3
CLOSER_APPEARANCES: Final[int] = 3
LATE_INNING: Final[int] = 8
LEVERAGE_INNING: Final[int] = 7
LEVERAGE_MARGIN: Final[int] = 3
LATE_PRIOR_GAMES: Final[int] = 20
STARTS_AVERAGED: Final[int] = 10
OUTS_PRIOR_STARTS: Final[int] = 3


def pitcher_history(connection: duckdb.DuckDBPyConnection, context: base.Context) -> pd.DataFrame:
    """Pitching appearances with role and entry inning and margin."""
    lines = base.load_lines(connection, "pitcher", context.last_season)
    starters = context.sides[["game_pk", "sp_id", "is_home"]].rename(columns={"sp_id": "player_id"})
    lines = lines.merge(
        starters.assign(started=True), on=["game_pk", "player_id", "is_home"], how="left"
    )
    lines["started"] = lines["started"].eq(True)
    entries = connection.execute(plays.entries_sql()).df()
    lines = lines.merge(entries, on=["game_pk", "player_id"], how="left", validate="many_to_one")
    return lines


def quality_gap(history: pd.DataFrame, queries: pd.DataFrame) -> NDArray[np.float64]:
    """Each query pitcher's shrunk runs per batter minus the previous season's league."""
    sums = base.prior_sums(history, queries, ["player_id"], ["runs", "pa"], base.HISTORY_DAYS)
    league = base.league_rate(history, "runs", "pa", queries["season"])
    gap = base.shrunk(sums[:, 0], sums[:, 1], league, QUALITY_PRIOR_BF) - league
    result: NDArray[np.float64] = np.nan_to_num(gap)
    return result


def team_histories(frame: pd.DataFrame) -> dict[int, tuple[NDArray[np.int64], pd.DataFrame]]:
    """Counted rows per ``team_id``, oldest first, with their day numbers."""
    held = frame[frame["counted"]].sort_values(["team_id", "day", "start_time"], kind="mergesort")
    return {
        int(rows["team_id"].iat[0]): (base.day_number(rows["day"]), rows)
        for _, rows in held.groupby("team_id")
    }


def relief_pool(context: base.Context, history: pd.DataFrame) -> pd.DataFrame:
    """One row per side and reliever used in the previous 30 days, with his usage in them."""
    relief = history[~history["started"]]
    teams = team_histories(relief)
    games = team_histories(context.sides)
    days = base.day_number(context.sides["day"])
    rows = []
    for side, team in enumerate(context.sides["team_id"].to_numpy()):
        if int(team) not in teams:
            continue
        past_days, past = teams[int(team)]
        today = days[side]
        low, high = np.searchsorted(past_days, [today - RELIEF_DAYS, today], side="left")
        if low == high:
            continue
        game_days = games[int(team)][0]
        played = np.searchsorted(game_days, today) - np.searchsorted(game_days, today - RELIEF_DAYS)
        players = past["player_id"].to_numpy()[low:high]
        when = past_days[low:high]
        inning = past["entry_inning"].to_numpy()[low:high]
        margin = past["entry_margin"].to_numpy()[low:high]
        for player in np.unique(players):
            own = players == player
            yesterday, before = today - 1 in when[own], today - 2 in when[own]
            rows.append(
                (
                    side,
                    int(player),
                    int(own.sum()),
                    int((own & (inning >= LATE_INNING)).sum()),
                    int((own & (inning >= LEVERAGE_INNING) & (margin <= LEVERAGE_MARGIN)).sum()),
                    own.sum()
                    / max(played, 1)
                    * (0.0 if yesterday and before else 0.5 if yesterday else 1.0),
                )
            )
    pool = pd.DataFrame(
        rows, columns=["side", "player_id", "used", "late", "leverage", "available"]
    )
    pool["day"] = context.sides["day"].to_numpy()[pool["side"]]
    pool["season"] = context.sides["season"].to_numpy()[pool["side"]]
    return pool


def weighted_quality(pool: pd.DataFrame, weight: str, sides: int) -> NDArray[np.float64]:
    """Per side: the ``weight``-weighted mean quality gap of its relievers (0 without weight)."""
    totals = (
        pool.assign(value=pool[weight] * pool["quality"]).groupby("side")[[weight, "value"]].sum()
    )
    mean = totals["value"] / totals[weight].where(totals[weight] > 0)
    result: NDArray[np.float64] = mean.reindex(range(sides)).fillna(0.0).to_numpy()
    return result


def closer_speed(speeds: pd.DataFrame, pool: pd.DataFrame, sides: int) -> NDArray[np.float64]:
    """The three latest-inning relievers' last three outings' speed against their year (N117)."""
    thrown = speeds[speeds["counted"] & (speeds["fastballs"] > 0)]
    thrown = thrown.sort_values(["player_id", "day", "start_time"], kind="mergesort")
    recent = (
        thrown.groupby("player_id", sort=False)[["speed", "fastballs"]]
        .rolling(CLOSER_APPEARANCES, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    thrown = thrown.assign(recent_speed=recent["speed"], recent_count=recent["fastballs"])
    closers = pool[pool["late"] > 0].sort_values(
        ["side", "late", "used", "player_id"], ascending=[True, False, False, True]
    )
    closers = closers.groupby("side").head(CLOSERS).reset_index(drop=True)
    last = base.latest_before(thrown, closers, "player_id", ["recent_speed", "recent_count"])
    year = base.prior_sums(thrown, closers, ["player_id"], ["speed", "fastballs"], 365)
    with np.errstate(invalid="ignore", divide="ignore"):
        latest = last["recent_speed"].to_numpy() / last["recent_count"].to_numpy()
        change = latest - year[:, 0] / year[:, 1]
    mean = closers.assign(change=change).groupby("side")["change"].mean()
    result: NDArray[np.float64] = mean.reindex(range(sides)).fillna(0.0).to_numpy()
    return result


def call_ups(
    context: base.Context, history: pd.DataFrame, batters: pd.DataFrame, entries: pd.DataFrame
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per side: players new to the club in 14 days (N116) and pitchers used then (N118).

    A game entered only as a substitute (``entries``) counts as playing for the club. A call-up is
    only counted once the club's own season is more than 14 days old, so that winter arrivals are
    not.
    """
    columns = ["player_id", "team_id", "day", "counted", "start_time"]
    relief = history.loc[~history["started"], columns]
    hitting = batters[columns]
    joined = entries.merge(context.sides, on=["game_pk", "is_home"], validate="many_to_one")
    used = pd.concat([relief, hitting, joined[columns]], ignore_index=True)
    lineups = context.lineups
    everyone = pd.concat([used, lineups[columns], history[columns]], ignore_index=True)
    first = everyone[everyone["counted"]].groupby(["team_id", "player_id"])["day"].min()
    first_day = {key: day for key, day in zip(first.index, base.day_number(first), strict=True)}
    used_teams = team_histories(used)
    pitched = team_histories(history)
    sides = context.sides
    days = base.day_number(sides["day"])
    opening = base.day_number(sides.groupby(["team_id", "season"])["day"].transform("min"))
    listed = lineups.groupby(["game_pk", "is_home"], sort=False)["player_id"].agg(list)
    nines = listed.reindex(pd.MultiIndex.from_frame(sides[["game_pk", "is_home"]])).to_numpy()
    new = np.zeros(len(sides))
    staff = np.zeros(len(sides))
    for side, team in enumerate(sides["team_id"].to_numpy()):
        today = days[side]
        players = set(nines[side])
        for store, ids in ((used_teams, players), (pitched, set())):
            if int(team) not in store:
                continue
            past_days, past = store[int(team)]
            low, high = np.searchsorted(past_days, [today - RECENT_DAYS, today], side="left")
            recent = set(past["player_id"].to_numpy()[low:high].tolist())
            ids.update(recent)
            if store is pitched:
                staff[side] = len(recent)
        if today - opening[side] > RECENT_DAYS:
            new[side] = sum(
                first_day.get((team, player), today) >= today - RECENT_DAYS for player in players
            )
    return new, staff


def late_record(
    context: base.Context, totals: pd.DataFrame, pen: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Late runs per game against bullpens in tonight's third, minus overall, shrunk (N119)."""
    sides = context.sides
    opponent = pd.DataFrame({"game_pk": sides["game_pk"], "is_home": ~sides["is_home"], "pen": pen})
    frame = sides[["game_pk", "is_home", "team_id", "season", "day", "counted"]].merge(
        opponent, on=["game_pk", "is_home"], validate="one_to_one"
    )
    frame = frame.merge(
        totals[["game_pk", "is_home", "late_runs"]], on=["game_pk", "is_home"], how="left"
    )
    cuts = (
        frame[frame["counted"]]
        .groupby("season")["pen"]
        .quantile(np.array([1 / 3, 2 / 3]))
        .unstack()
    )
    cuts = cuts.sort_index().shift(1).reindex(frame["season"].to_numpy())
    low, high = cuts.iloc[:, 0].to_numpy(), cuts.iloc[:, 1].to_numpy()
    frame["third"] = np.where(frame["pen"] <= low, 0, np.where(frame["pen"] <= high, 1, 2))
    record = frame[frame["late_runs"].notna()].assign(one=1)
    values = ["late_runs", "one"]
    result = np.zeros(len(frame))
    overall = base.prior_sums(record, frame, ["team_id"], values, 365)
    for third in range(3):
        # past games are placed in thirds by tonight's season's cut points
        for season in frame["season"].unique():
            wanted = np.nonzero(
                ((frame["season"] == season) & (frame["third"] == third)).to_numpy()
            )[0]
            if not len(wanted) or not np.isfinite(low[wanted[0]]):
                continue
            edges = (low[wanted[0]], high[wanted[0]])
            placed = np.where(
                record["pen"] <= edges[0], 0, np.where(record["pen"] <= edges[1], 1, 2)
            )
            split = base.prior_sums(
                record[placed == third], frame.iloc[wanted], ["team_id"], values, 365
            )
            result[wanted] = base.split_deviation(split, overall[wanted], LATE_PRIOR_GAMES)
    return result


def expected_outs(context: base.Context, history: pd.DataFrame) -> NDArray[np.float64]:
    """Mean outs of the starter's last 10 starts shrunk to the league, minus the league (N188)."""
    starts = history[history["started"] & history["counted"]]
    starts = starts.sort_values(["player_id", "start_time", "game_pk"], kind="mergesort")
    rolled = starts.groupby("player_id", sort=False)["outs"].rolling(STARTS_AVERAGED, min_periods=1)
    starts = starts.assign(
        total=rolled.sum().reset_index(level=0, drop=True),
        count=rolled.count().reset_index(level=0, drop=True),
    )
    wanted = context.sides.assign(player_id=context.sides["sp_id"])
    own = base.latest_before(starts, wanted, "player_id", ["total", "count"]).fillna(0.0)
    league = starts.groupby("season")["outs"].mean().sort_index().shift(1)
    base_outs = league.reindex(wanted["season"].to_numpy()).to_numpy()
    expected = base.shrunk(
        own["total"].to_numpy(), own["count"].to_numpy(), base_outs, OUTS_PRIOR_STARTS
    )
    result: NDArray[np.float64] = np.nan_to_num(expected - base_outs)
    return result


def league_outs(context: base.Context, history: pd.DataFrame) -> NDArray[np.float64]:
    """The previous season's mean starter outs for each side (15 before any season)."""
    starts = history[history["started"] & history["counted"]]
    league = starts.groupby("season")["outs"].mean().sort_index().shift(1)
    values = league.reindex(context.sides["season"].to_numpy()).to_numpy()
    result: NDArray[np.float64] = np.nan_to_num(values, nan=15.0)
    return result


def table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """The eight B7 columns."""
    context = base.load_context(connection, last_season)
    history = pitcher_history(connection, context)
    batters = base.load_lines(connection, "batter", last_season)
    sides = context.sides
    count = len(sides)

    pool = relief_pool(context, history)
    pool["quality"] = quality_gap(history, pool)
    pen = weighted_quality(pool, "used", count)
    starters = sides.assign(player_id=sides["sp_id"])
    starter_quality = quality_gap(history, starters)
    extra_outs = expected_outs(context, history)
    share = (extra_outs + league_outs(context, history)) / 27
    entries = connection.execute(plays.substitute_entries_sql()).df()
    new, staff = call_ups(context, history, batters, entries)
    totals = connection.execute(plays.team_game_sql()).df()

    values = {
        "callup_diff": new,
        "closer_velo_diff": closer_speed(plays.fastball_history(connection, context), pool, count),
        "active_diff": staff,
        "late_vs_bp_diff": late_record(context, totals, pen),
        "exp_outs_diff": extra_outs,
        "sp_bp_gap_diff": share * (starter_quality - pen),
        "leverage_bp_diff": weighted_quality(pool, "leverage", count),
        "bp_xruns_diff": weighted_quality(pool, "available", count),
    }
    return base.finish(
        context, {name: base.home_minus_away(sides, value) for name, value in values.items()}
    )
