"""B4: how tonight's lineup is used (order moves and cost, exposure, stability, park, variance).

In plain words: tested ideas about how a manager arranges the batting order. None made the
predictions better.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.bundles import base, plays, rates, run_model

USUAL_SLOT_DAYS: Final[int] = 30
USUAL_SLOT_STARTS: Final[int] = 5
EXPOSURE_DAYS: Final[int] = 3
SPEED_BANDS: Final[tuple[float, float]] = (92.0, 95.0)
RECENT_LINEUPS: Final[int] = 20
INSTABILITY_GAMES: Final[int] = 10
BOOK_SLOTS: Final[tuple[int, ...]] = (2, 4, 1, 3, 5, 6, 7, 8, 9)
"""Where the best to worst projected hitters bat in the book order."""


def order_moves(lineups: pd.DataFrame) -> NDArray[np.float64]:
    """Each hitter's usual slot over 30 days (5 or more starts) minus tonight's, else 0 (N93)."""
    onehot = [f"slot_{slot}" for slot in range(1, 10)]
    history = lineups.assign(
        **{name: (lineups["slot"] == slot).astype(int) for slot, name in enumerate(onehot, 1)}
    )
    counts = base.prior_sums(history, lineups, ["player_id"], onehot, USUAL_SLOT_DAYS)
    usual = counts.argmax(axis=1) + 1
    enough = counts.sum(axis=1) >= USUAL_SLOT_STARTS
    moved: NDArray[np.float64] = np.where(enough, usual - lineups["slot"].to_numpy(), 0.0)
    return moved


def book_order(events: NDArray[np.float64], projected: NDArray[np.float64]) -> NDArray[np.float64]:
    """Each side's nine event rows rearranged into the book order by projected wOBA."""
    ranking = np.argsort(-projected, axis=1, kind="stable")
    places = np.array(BOOK_SLOTS) - 1
    order = np.empty_like(ranking)
    order[:, places] = ranking
    return np.take_along_axis(events, order[:, :, None], axis=1)


def pitcher_bands(queries: pd.DataFrame, speeds: pd.DataFrame) -> NDArray[np.int64]:
    """Each query pitcher's fastball-speed band over 365 earlier days (-1 unknown).

    The average is rounded: one sitting exactly on a band edge must not change band with the
    floating-point error of the sum behind it.
    """
    sums = base.prior_sums(speeds, queries, ["player_id"], ["speed", "fastballs"], 365)
    with np.errstate(invalid="ignore", divide="ignore"):
        speed = np.round(sums[:, 0] / sums[:, 1], 6)
    bands: NDArray[np.int64] = np.where(
        np.isfinite(speed), np.digitize(speed, SPEED_BANDS), -1
    ).astype(np.int64)
    return bands


def exposure(connection: duckdb.DuckDBPyConnection, context: base.Context) -> pd.Series[float]:
    """Share of the lineup's recent PA against pitchers like tonight's starter, per side (N95)."""
    matchups = plays.with_games(connection, plays.matchup_lines_sql(), context)
    speeds = plays.fastball_history(connection, context)
    faced = matchups.drop(columns=["player_id"]).rename(columns={"pitcher_id": "player_id"})
    matchups["band"] = pitcher_bands(faced, speeds)
    matchups["hand"] = matchups["pitch_hand"].fillna("?")
    opposing = context.lineups.assign(pitcher_id=context.lineups["opp_sp_id"])
    last = base.latest_before(matchups, opposing, "pitcher_id", ["hand"])["hand"]
    opposing = opposing.assign(player_id=opposing["pitcher_id"])
    wanted = context.lineups.assign(band=pitcher_bands(opposing, speeds), hand=last.fillna("?"))
    similar = base.prior_sums(
        matchups, wanted, ["player_id", "hand", "band"], ["pa"], EXPOSURE_DAYS
    )[:, 0]
    similar = np.where(wanted["band"] >= 0, similar, 0.0)
    total = base.prior_sums(matchups, wanted, ["player_id"], ["pa"], EXPOSURE_DAYS)[:, 0]
    counts = wanted[["game_pk", "is_home"]].assign(similar=similar, total=total)
    sums = counts.groupby(["game_pk", "is_home"])[["similar", "total"]].sum()
    share = sums["similar"] / sums["total"].where(sums["total"] > 0)
    return share.fillna(0.0)


def instability(lineups: pd.DataFrame, sides: pd.DataFrame) -> NDArray[np.float64]:
    """Distinct sets of nine among the team's last ten games (N96)."""
    nines = (
        lineups.sort_values("player_id")
        .groupby(["game_pk", "is_home"], sort=False)["player_id"]
        .agg(lambda players: hash(tuple(players)))
    )
    wanted = pd.MultiIndex.from_frame(sides[["game_pk", "is_home"]])
    frame = sides.assign(nine=nines.reindex(wanted).to_numpy())
    held = frame[frame["counted"]].sort_values(["team_id", "start_time"], kind="mergesort")
    history = {
        team: (base.day_number(rows["day"]), rows["nine"].to_numpy())
        for team, rows in held.groupby("team_id", sort=False)
    }
    days = base.day_number(frame["day"])
    result = np.zeros(len(frame))
    for row, team in enumerate(frame["team_id"].to_numpy()):
        past_days, past_nines = history[team]
        end = int(np.searchsorted(past_days, days[row], side="left"))
        recent = past_nines[max(0, end - INSTABILITY_GAMES) : end]
        result[row] = len(set(recent.tolist()))
    return result


def lineup_vs_usual(
    context: base.Context, batters: pd.DataFrame, tonight: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Tonight's mean projected wOBA minus that of the last 20 lineups, all as of tonight (N194)."""
    lineups, sides = context.lineups, context.sides
    positions = rates.side_order(lineups, sides)
    nines = rates.by_order(lineups["player_id"].to_numpy())[positions]
    counted = sides["counted"].to_numpy()
    days = base.day_number(sides["day"])
    order = np.lexsort((sides["start_time"].to_numpy(), sides["team_id"].to_numpy()))
    past = np.full((len(sides), RECENT_LINEUPS), -1)
    history: dict[int, tuple[NDArray[np.int64], NDArray[np.int64]]] = {}
    teams = sides["team_id"].to_numpy()
    for team in np.unique(teams):
        rows = order[(teams[order] == team) & counted[order]]
        history[int(team)] = (days[rows], rows)
    for row, team in enumerate(teams):
        past_days, rows = history[int(team)]
        end = int(np.searchsorted(past_days, days[row], side="left"))
        recent = rows[max(0, end - RECENT_LINEUPS) : end]
        past[row, : len(recent)] = recent
    result = np.zeros(len(sides))
    mean_tonight = rates.by_order(tonight)[positions].mean(axis=1)
    for first in range(0, len(sides), 5000):
        block = np.arange(first, min(first + 5000, len(sides)))
        games, slots = np.nonzero(past[block] >= 0)
        if not len(games):
            continue
        players = nines[past[block][games, slots]].ravel()
        queries = pd.DataFrame(
            {
                "player_id": players,
                "day": np.repeat(sides["day"].to_numpy()[block[games]], 9),
                "season": np.repeat(sides["season"].to_numpy()[block[games]], 9),
            }
        )
        values, _ = rates.projected_woba(batters, queries)
        totals = np.bincount(
            np.repeat(games, 9), weights=np.nan_to_num(values), minlength=len(block)
        )
        counts = np.bincount(np.repeat(games, 9), minlength=len(block))
        with np.errstate(invalid="ignore", divide="ignore"):
            usual = totals / counts
        result[block] = np.nan_to_num(mean_tonight[block] - usual)
    return result


def variance_index(context: base.Context, batters: pd.DataFrame) -> NDArray[np.float64]:
    """Per hitter: shrunk strikeout rate plus isolated power, each minus the league (N196).

    ``batters`` carries ``sac_fly``. Isolated power is extra bases per at-bat.
    """
    not_at_bats = ["bb", "ibb", "hbp", "no_woba", "sac_fly"]
    history = batters.assign(
        extra=batters["doubles"] + 2 * batters["triples"] + 3 * batters["hr"],
        ab=batters["pa"] - batters[not_at_bats].sum(axis=1),
    )
    lineups = context.lineups
    names = ["k", "extra", "pa", "ab"]
    sums = base.prior_sums(history, lineups, ["player_id"], names, base.HISTORY_DAYS)
    value = np.zeros(len(lineups))
    for name, chances in (("k", "pa"), ("extra", "ab")):
        total, size = sums[:, names.index(name)], sums[:, names.index(chances)]
        league = base.league_rate(history, name, chances, lineups["season"])
        value += base.shrunk(total, size, league, rates.HITTER_PRIOR_PA) - league
    result: NDArray[np.float64] = np.nan_to_num(value)
    return result


def table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """The seven B4 columns."""
    context = base.load_context(connection, last_season)
    batters = base.load_lines(connection, "batter", last_season)
    lineups, sides = context.lineups, context.sides
    positions = rates.side_order(lineups, sides)

    projected, _ = rates.projected_woba(batters, lineups)
    projected = np.nan_to_num(projected)
    events, _ = rates.event_rates(batters, lineups, rates.HITTER_PRIOR_PA)
    events = rates.by_order(np.nan_to_num(events))[positions]
    by_side = rates.by_order(projected)[positions]
    cost = run_model.expected_runs(book_order(events, by_side)) - run_model.expected_runs(events)

    venues = context.games[["game_pk", "venue_id"]]
    career = batters.merge(venues, on="game_pk", how="left", validate="many_to_one")
    park = base.prior_sums(career, lineups, ["player_id", "venue_id"], ["pa"])[:, 0]
    moved = base.per_side(sides, lineups, order_moves(lineups))
    usual_gap = lineup_vs_usual(context, batters, projected)
    park_pa = base.per_side(sides, lineups, np.log1p(park))
    share = exposure(connection, context)
    wanted = pd.MultiIndex.from_frame(sides[["game_pk", "is_home"]])

    values = {
        "order_moves_diff": moved,
        "order_cost_diff": cost,
        "exposure_diff": share.reindex(wanted).fillna(0.0).to_numpy(),
        "instability_diff": instability(lineups, sides),
        "park_pa_diff": park_pa,
        "lineup_vs_usual_diff": usual_gap,
    }
    columns = {name: base.home_minus_away(sides, value) for name, value in values.items()}
    flies = connection.execute(plays.sacrifice_flies_sql()).df()
    flagged = batters.merge(
        flies, on=["game_pk", "player_id"], how="left", validate="many_to_one"
    ).fillna({"sac_fly": 0})
    index = base.per_side(sides, lineups, variance_index(context, flagged))
    both = pd.Series(index).groupby(sides["game_pk"].to_numpy()).mean()
    logit = context.games.set_index("game_pk")["elo_logit"]
    columns["lineup_var_x_elo"] = both.reindex(logit.index).fillna(0.0) * logit
    return base.finish(context, columns)
