"""B6: how tonight's nine meets tonight's starter (pitch shapes, fly balls, log5, order).

In plain words: tested ideas about how these hitters suit this starting pitcher. None made the
predictions better.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.bundles import base, plays, rates, run_model

GROUPS: Final[dict[str, tuple[tuple[str, ...], tuple[float, float]]]] = {
    "fourseam": (("FF",), (92.0, 95.0)),
    "sinker": (("SI", "FT"), (91.0, 94.0)),
    "cutter": (("FC",), (87.0, 90.0)),
    "slider": (("SL", "ST", "SV"), (83.0, 86.0)),
    "curve": (("CU", "KC", "CS"), (77.0, 80.0)),
    "offspeed": (("CH", "FS", "FO", "SC"), (83.0, 86.0)),
}
"""Pitch types and speed-band edges (mph) of each group, fixed before any score."""
BINS: Final[int] = len(GROUPS) * 3 * 2
SHAPE_BIN_PRIOR_PA: Final[int] = 50
SHAPE_OVERALL_PRIOR_PA: Final[int] = 100
GROUND_PRIOR: Final[int] = 100
TTO_PRIOR_PA: Final[int] = 300
DEPTH_STARTS: Final[int] = 20
THIRD_TIME_BATTERS: Final[int] = 18
SLOT_PA: Final[tuple[float, ...]] = (4.65, 4.55, 4.43, 4.33, 4.24, 4.13, 4.01, 3.90, 3.77)
"""Plate appearances per game by batting slot, used by the linear estimate."""


def pitches_sql() -> str:
    """Every pitch with its group, speed, break and, when it ends a PA, its expected wOBA."""
    return """
        SELECT game_pk, batter, pitcher, pitch_type, release_speed, pfx_x, p_throws,
               CASE WHEN woba_denom = 1
                    THEN coalesce(estimated_woba_using_speedangle, woba_value) END AS value
        FROM silver.pitches
        WHERE pitch_type IS NOT NULL AND release_speed IS NOT NULL AND pfx_x IS NOT NULL
    """


def shape_bin(pitches: pd.DataFrame) -> NDArray[np.int64]:
    """The bin of each pitch (-1 for other types): group, speed band, arm or glove side."""
    result: NDArray[np.int64] = np.full(len(pitches), -1, dtype=np.int64)
    speed = pitches["release_speed"].to_numpy(dtype=float)
    toward = pitches["pfx_x"].to_numpy(dtype=float)
    arm_side = np.where(pitches["p_throws"].to_numpy() == "R", toward < 0, toward > 0)
    for number, (types, edges) in enumerate(GROUPS.values()):
        chosen = pitches["pitch_type"].isin(types).to_numpy()
        band = np.digitize(speed, edges)
        result = np.where(chosen, number * 6 + band * 2 + arm_side, result)
    return result.astype(np.int64)


def wide_counts(
    pitches: pd.DataFrame, player: str, weight: NDArray[np.float64], prefix: str
) -> pd.DataFrame:
    """One row per game and ``player`` with the sum of ``weight`` in each bin."""
    frame = pd.DataFrame(
        {
            "game_pk": pitches["game_pk"].to_numpy(),
            "player_id": pitches[player].to_numpy(),
            "bin": pitches["bin"].to_numpy(),
            "weight": weight,
        }
    )
    wide = frame.pivot_table(
        index=["game_pk", "player_id"], columns="bin", values="weight", aggfunc="sum", fill_value=0
    )
    wide = wide.reindex(columns=range(BINS), fill_value=0)
    wide.columns = [f"{prefix}{number}" for number in range(BINS)]
    return wide.reset_index()


def shape_matchup(connection: duckdb.DuckDBPyConnection, context: base.Context) -> pd.Series[float]:
    """The lineup's value on the starter's pitch bins against its own overall (N184), per side."""
    pitches = connection.execute(pitches_sql()).df()
    pitches["bin"] = shape_bin(pitches)
    pitches = pitches[pitches["bin"] >= 0]
    ends = pitches[pitches["value"].notna()]
    values = wide_counts(ends, "batter", ends["value"].to_numpy(dtype=float), "num")
    counts = wide_counts(ends, "batter", np.ones(len(ends)), "den")
    hitters = values.merge(counts, on=["game_pk", "player_id"])
    usage = wide_counts(pitches, "pitcher", np.ones(len(pitches)), "use")
    games = context.games[["game_pk", "season", "day", "counted"]]
    hitters = hitters.merge(games, on="game_pk", validate="many_to_one")
    usage = usage.merge(games, on="game_pk", validate="many_to_one")
    numbers = [f"num{number}" for number in range(BINS)]
    sizes = [f"den{number}" for number in range(BINS)]
    uses = [f"use{number}" for number in range(BINS)]
    hitters["num"] = hitters[numbers].sum(axis=1)
    hitters["den"] = hitters[sizes].sum(axis=1)

    lineups = context.lineups
    sums = base.prior_sums(
        hitters, lineups, ["player_id"], [*numbers, *sizes, "num", "den"], base.HISTORY_DAYS
    )
    league = base.league_rate(hitters, "num", "den", lineups["season"])
    overall = base.shrunk(sums[:, -2], sums[:, -1], league, SHAPE_OVERALL_PRIOR_PA)
    gaps = (sums[:, :BINS] - sums[:, BINS : 2 * BINS] * overall[:, None]) / (
        sums[:, BINS : 2 * BINS] + SHAPE_BIN_PRIOR_PA
    )
    starters = lineups.assign(player_id=lineups["opp_sp_id"])
    thrown = base.prior_sums(usage, starters, ["player_id"], uses, 365)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = thrown / thrown.sum(axis=1, keepdims=True)
    value = np.nansum(share * gaps, axis=1)
    sides_value: pd.Series[float] = pd.Series(
        base.per_side(context.sides, lineups, np.nan_to_num(value))
    )
    return sides_value


def ground_share(history: pd.DataFrame, queries: pd.DataFrame) -> NDArray[np.float64]:
    """Each query player's shrunk ground-out share minus the previous season's league share."""
    frame = history.assign(batted=history["ground"] + history["air"])
    sums = base.prior_sums(frame, queries, ["player_id"], ["ground", "batted"], base.HISTORY_DAYS)
    league = base.league_rate(frame, "ground", "batted", queries["season"])
    share = base.shrunk(sums[:, 0], sums[:, 1], league, GROUND_PRIOR)
    deviation: NDArray[np.float64] = np.nan_to_num(share - league)
    return deviation


def ground_fly_clash(
    connection: duckdb.DuckDBPyConnection, context: base.Context
) -> pd.Series[float]:
    """Starter's ground-ball lean times the lineup's fly-ball lean (N185), per side."""
    batting = plays.with_games(connection, plays.batted_outs_sql("batter"), context)
    pitching = plays.with_games(connection, plays.batted_outs_sql("pitcher"), context)
    fly = -ground_share(batting, context.lineups)
    lineup_fly = base.per_side(context.sides, context.lineups, fly)
    starters = context.sides.assign(player_id=context.sides["opp_sp_id"])
    return pd.Series(ground_share(pitching, starters) * lineup_fly)


def log5(
    hitter: NDArray[np.float64], pitcher: NDArray[np.float64], league: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Odds-ratio combination of a hitter's and a pitcher's event rates, at most 0.95 in all."""
    odds = (hitter / (1 - hitter)) * (pitcher / (1 - pitcher)) / (league / (1 - league))
    chance = odds / (1 + odds)
    total = chance.sum(axis=-1, keepdims=True)
    result: NDArray[np.float64] = chance * np.minimum(1.0, 0.95 / total)
    return result


def top_order_penalty(
    connection: duckdb.DuckDBPyConnection,
    context: base.Context,
    batters: pd.DataFrame,
    pitchers: pd.DataFrame,
) -> pd.Series[float]:
    """Top-of-order quality times the starter's third-time penalty times his depth (N187)."""
    times = plays.with_games(connection, plays.pitcher_order_sql(), context)
    for name, time in (("first", 1), ("third", 3)):
        chosen = times["time_through"] == time
        times[f"{name}_num"] = np.where(chosen, times["woba_num"], 0.0)
        times[f"{name}_den"] = np.where(chosen, times["woba_den"], 0.0)
    parts = ["first_num", "first_den", "third_num", "third_den"]
    sides = context.sides
    starters = sides.assign(player_id=sides["opp_sp_id"])
    sums = base.prior_sums(times, starters, ["player_id"], parts, base.HISTORY_DAYS)
    league = base.league_previous(times, parts).reindex(sides["season"].to_numpy())
    usual = (
        league["third_num"] / league["third_den"] - league["first_num"] / league["first_den"]
    ).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        own = sums[:, 2] / sums[:, 3] - sums[:, 0] / sums[:, 1]
    weight = sums[:, 3] / (sums[:, 3] + TTO_PRIOR_PA)
    penalty = usual + np.where(np.isfinite(own), weight * (own - usual), 0.0)

    starts = base.starter_lines(context, pitchers)
    held = starts[starts["counted"] & starts["pa"].notna()]
    held = held.sort_values(["player_id", "start_time", "game_pk"], kind="mergesort")
    deep = (held["pa"] > THIRD_TIME_BATTERS).astype(float)
    share = deep.groupby(held["player_id"], sort=False).rolling(DEPTH_STARTS, min_periods=1).mean()
    held = held.assign(depth=share.reset_index(level=0, drop=True))
    wanted = sides.assign(player_id=sides["opp_sp_id"])
    depth = base.latest_before(held, wanted, "player_id", ["depth"])["depth"].fillna(0.0)

    projected, league_woba = rates.projected_woba(batters, context.lineups)
    above = np.where(context.lineups["slot"] <= 4, np.nan_to_num(projected - league_woba), np.nan)
    top = (
        context.lineups[["game_pk", "is_home"]]
        .assign(above=above)
        .groupby(["game_pk", "is_home"])["above"]
        .mean()
    )
    quality = top.reindex(pd.MultiIndex.from_frame(sides[["game_pk", "is_home"]])).to_numpy()
    values: pd.Series[float] = pd.Series(np.nan_to_num(quality * penalty * depth.to_numpy()))
    return values


def table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """The five B6 columns."""
    context = base.load_context(connection, last_season)
    batters = base.load_lines(connection, "batter", last_season)
    pitchers = base.load_lines(connection, "pitcher", last_season)
    lineups, sides = context.lineups, context.sides
    positions = rates.side_order(lineups, sides)

    hitter, league = rates.event_rates(batters, lineups, rates.HITTER_PRIOR_PA)
    starters = lineups.assign(player_id=lineups["opp_sp_id"])
    pitcher, _ = rates.event_rates(pitchers, starters, rates.PITCHER_PRIOR_PA)
    hitter = rates.by_order(np.nan_to_num(hitter))[positions]
    pitcher = rates.by_order(np.nan_to_num(pitcher))[positions]
    league = np.nan_to_num(rates.by_order(league)[positions])

    known = league[:, 0, 0] > 0
    clipped = [np.clip(part[known], 1e-6, 0.9) for part in (hitter, pitcher, league)]
    log5_runs = np.zeros(len(sides))
    log5_runs[known] = run_model.expected_runs(log5(*clipped)) - run_model.expected_runs(clipped[2])

    own_runs = np.zeros(len(sides))
    league_runs = np.zeros(len(sides))
    own_runs[known] = run_model.expected_runs(hitter[known])
    league_runs[known] = run_model.expected_runs(league[known])
    projected, league_woba = rates.projected_woba(batters, lineups)
    by_slot = rates.by_order(np.nan_to_num(projected))[positions]
    weights = np.array(SLOT_PA)
    slot_weighted = by_slot @ weights / weights.sum()
    league_side = rates.by_order(np.nan_to_num(league_woba))[positions][:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        linear = league_runs * slot_weighted / league_side
    order_sim = np.where(known, np.nan_to_num(own_runs - linear), 0.0)

    values = {
        "shape_diff": shape_matchup(connection, context).to_numpy(),
        "gb_fb_diff": ground_fly_clash(connection, context).to_numpy(),
        "log5_runs_diff": log5_runs,
        "tto_diff": top_order_penalty(connection, context, batters, pitchers).to_numpy(),
        "order_sim_diff": order_sim,
    }
    return base.finish(
        context, {name: base.home_minus_away(sides, value) for name, value in values.items()}
    )
