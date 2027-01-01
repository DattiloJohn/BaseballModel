"""Check the run engine against the simulator and against real innings.

In plain words: confirms the exact calculation matches simulated games, and that it scores about
as many runs as real teams did in seasons it was not built from.

Rules: ``data/research/run_engine_2026-12-31/PREREGISTRATION.md``.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import chi2

from src.lineup_optimizer import engine, simulator
from src.lineup_optimizer.hitter_model import StepFit
from src.lineup_optimizer.inputs import outcome_probabilities
from src.lineup_optimizer.transitions import (
    MAX_FACED,
    ORDER_GROUPS,
    STATES,
    Transitions,
    fit_shifts,
    league_rates,
    measure,
    movement_counts,
    order_group,
)

Floats = NDArray[np.float64]
MEASURE_YEARS: Final[int] = 3
ALLOWED_ERROR: Final[float] = 0.03
ALLOWED_Z: Final[float] = 3.0
SIMULATED_GAMES: Final[int] = 200_000
BASE_NAMES: Final[tuple[str, ...]] = ("---", "1--", "-2-", "12-", "--3", "1-3", "-23", "123")
LEFT_RELIEVERS: Final[float] = 0.28
"""Share of bullpen plate appearances against left-handers."""
NOBODY: Final[int] = -1
"""A pitcher or park the model has never seen: the league average."""


class Shifts(NamedTuple):
    """Log-odds shifts of the hitter model's steps by base-out state and time through the order."""

    state: Floats
    order: Floats


def learn_shifts(scored: pd.DataFrame, steps: dict[str, Floats], plays: pd.DataFrame) -> Shifts:
    """Shifts from the hitter model's errors on ``scored``, matched to ``plays`` of innings 1-8."""
    where = plays[["game_pk", "at_bat", "state"]].assign(group=order_group(plays))
    joined = scored[["game_pk", "at_bat", "outcome"]].merge(
        where, on=["game_pk", "at_bat"], how="left", validate="one_to_one"
    )
    known = joined["state"].notna().to_numpy()
    chances = {step: values[known] for step, values in steps.items()}
    outcome = joined.loc[known, "outcome"].to_numpy(np.int64)
    return Shifts(
        state=fit_shifts(chances, outcome, joined.loc[known, "state"].to_numpy(np.int64), STATES),
        order=fit_shifts(
            chances, outcome, joined.loc[known, "group"].to_numpy(np.int64), len(ORDER_GROUPS)
        ),
    )


def season_rules(plays: pd.DataFrame, season: int, shifts: Shifts) -> Transitions:
    """The transitions of ``season``, measured on the :data:`MEASURE_YEARS` before it."""
    before = plays[plays["season"].between(season - MEASURE_YEARS, season - 1)]
    return measure(before, shifts.state, shifts.order)


def usual_sides(rows: pd.DataFrame, batters: list[int]) -> pd.DataFrame:
    """The side each of ``batters`` mostly bats from against each hand (one hand seen: the same)."""
    hands = ["batter_id", "throws_left"]
    usual = rows[rows["batter_id"].isin(batters)].groupby(hands)["bats_left"].mean().unstack()
    usual = usual.reindex(index=batters, columns=[False, True]).round()
    sides = usual.bfill(axis=1).ffill(axis=1).to_numpy(bool)
    return pd.DataFrame({"bats_left_vs_right": sides[:, 0], "bats_left_vs_left": sides[:, 1]})


def matchup_rows(hitters: pd.DataFrame, pitcher_left: bool) -> tuple[pd.DataFrame, Floats]:
    """The plate appearances behind a lineup's chances, and how they are averaged.

    ``hitters`` is nine rows in batting order with ``batter_id``, ``season``, ``age``,
    ``venue_id``, ``batter_home``, ``bats_left_vs_left``, ``bats_left_vs_right`` and the starter's
    ``pitcher_id``. The rows are the nine against the starter, then against an average
    left-handed and right-handed reliever. The weights are (starter or bullpen, those three).
    """

    def against(pitcher: pd.Series[int] | int, left: bool) -> pd.DataFrame:
        side = hitters["bats_left_vs_left" if left else "bats_left_vs_right"]
        return hitters.assign(pitcher_id=pitcher, throws_left=left, bats_left=side)

    rows = [
        against(hitters["pitcher_id"], pitcher_left),
        against(NOBODY, True),
        against(NOBODY, False),
    ]
    weights = np.array([[1, 0, 0], [0, LEFT_RELIEVERS, 1 - LEFT_RELIEVERS]])
    return pd.concat(rows, ignore_index=True), weights


def combine_matchups(outcomes: Floats, weights: Floats) -> Floats:
    """(..., starter or bullpen, 9, 7) from outcome chances in :func:`matchup_rows` order."""
    by_pitcher = outcomes.reshape((*outcomes.shape[:-2], weights.shape[1], 9, outcomes.shape[-1]))
    chances: Floats = np.einsum("pk,...kso->...pso", weights, by_pitcher)
    return chances


def lineup_chances(
    fits: dict[str, StepFit], hitters: pd.DataFrame, pitcher_left: bool, triple_share: float
) -> Floats:
    """(starter or bullpen, 9, 7) outcome chances of nine hitters (see :func:`matchup_rows`)."""
    rows, weights = matchup_rows(hitters, pitcher_left)
    steps = {step: fit.probability(rows) for step, fit in fits.items()}
    return combine_matchups(outcome_probabilities(steps, triple_share), weights)


def simulation_check(hitters: Floats, rules: Transitions, plays: pd.DataFrame) -> pd.DataFrame:
    """Exact and simulated mean runs of each lineup, with the gap in standard errors."""
    counts = movement_counts(plays)
    exact = engine.expected_runs(hitters, rules)
    rows = []
    for number, lineup in enumerate(hitters):
        runs = simulator.simulate(lineup, rules, counts, SIMULATED_GAMES, seed=number)
        error = runs.std() / np.sqrt(len(runs))
        rows.append((exact[number], runs.mean(), (runs.mean() - exact[number]) / error))
    return pd.DataFrame(rows, columns=["exact", "simulated", "z"])


def chi_square_chance(z: pd.Series[float]) -> float:
    """Chance of gaps at least this large if engine and simulator agree."""
    return float(chi2.sf((z**2).sum(), len(z)))


def average_lineup(rates: Floats) -> Floats:
    """One lineup of nine hitters with the same outcome chances against every pitcher."""
    return np.broadcast_to(rates, (1, 2, engine.SLOTS, len(rates))).copy()


def without_order(rules: Transitions) -> Transitions:
    """``rules`` with one pitcher all game, for single innings that open anywhere in a game."""
    return rules._replace(
        order_shift=np.zeros_like(rules.order_shift), starter_exit=np.zeros((MAX_FACED + 1, 2))
    )


def run_expectancy(plays: pd.DataFrame, seasons: range, shifts: Shifts) -> pd.DataFrame:
    """Runs to the end of the inning by state: actual against the engine's, over ``seasons``.

    The engine's hitters have that season's league rates; its rules come from earlier seasons.
    """
    tested = plays[plays["season"].isin(seasons)]
    half = ["game_pk", "inning", "is_top_inning"]
    later = tested[::-1].groupby(half, sort=False)["runs"].cumsum()[::-1]
    actual = tested.assign(later=later)
    exact = {}
    for season in seasons:
        rules = without_order(season_rules(plays, season, shifts))
        hitters = average_lineup(league_rates(plays[plays["season"] == season]))
        for state in range(STATES):
            exact[season, state] = engine.expected_runs(hitters, rules, 1, state)[0]
    keys = pd.MultiIndex.from_frame(actual[["season", "state"]])
    actual["exact"] = pd.Series(exact).reindex(keys).to_numpy()
    table = actual.groupby("state").agg(
        plays=("later", "size"),
        actual=("later", "mean"),
        sd=("later", "std"),
        exact=("exact", "mean"),
    )
    table["gap"] = table["exact"] - table["actual"]
    table["z"] = table["gap"] / (table["sd"] / np.sqrt(table["plays"]))
    table.insert(0, "situation", [f"{s // 8} out {BASE_NAMES[s % 8]}" for s in table.index])
    return table.drop(columns="sd")


def expectancy_passes(table: pd.DataFrame) -> tuple[float, bool]:
    """The weighted mean absolute gap, and whether both pre-registered limits hold."""
    weighted = float(np.average(table["gap"].abs(), weights=table["plays"]))
    each = (table["gap"].abs() <= ALLOWED_ERROR) | (table["z"].abs() <= ALLOWED_Z)
    return weighted, bool(weighted <= ALLOWED_ERROR and each.all())


def visitor_runs_sql() -> str:
    """The visitors' runs through nine innings in every game that went nine."""
    return """
        SELECT CAST(season AS INTEGER) AS season, game_pk,
               max(away_score) FILTER (WHERE inning <= 9 AND is_top_inning) AS runs
        FROM bronze.mlb_pbp_plays WHERE season BETWEEN ? AND ?
        GROUP BY ALL HAVING max(inning) >= 9
    """


def game_runs(
    plays: pd.DataFrame, visitors: pd.DataFrame, seasons: range, shifts: Shifts
) -> pd.DataFrame:
    """Share of games with each run total: the visitors' actual nine innings against the engine's."""
    totals = np.zeros(engine.MAX_TOTAL + 1)
    for season in seasons:
        batting = plays[(plays["season"] == season) & plays["is_top_inning"]]
        rules = season_rules(plays, season, shifts)
        chances = engine.run_distribution(average_lineup(league_rates(batting)), rules)[0]
        totals += chances * (visitors["season"] == season).sum()
    seen = np.bincount(visitors["runs"].astype(int), minlength=len(totals))
    return pd.DataFrame({"actual": seen / seen.sum(), "exact": totals / totals.sum()})
