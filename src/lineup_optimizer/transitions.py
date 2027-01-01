"""What each outcome does to the runners, the outs and the score, measured from play-by-play.

In plain words: for every situation (who is on base, how many out) and every result of a plate
appearance, counts what actually happened next, so steals, double plays, errors and extra bases
are all included.

A state is ``outs * 8 + bases`` with bases a bit mask (1 first, 2 second, 4 third); state 24 is
the end of the inning. Innings 1-8 only: the ninth is cut short when the home team leads.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit, logit

from src.lineup_optimizer.inputs import (
    OUT,
    OUTCOMES,
    STEPS,
    outcome_case_sql,
    pitchers_sql,
    plate_appearance_filter_sql,
    step_results,
)

Floats = NDArray[np.float64]
STATES: Final[int] = 24
END: Final[int] = STATES
MAX_RUNS: Final[int] = 4
MANAGED: Final[int] = len(OUTCOMES)
"""Code of a plate appearance the manager or umpire decides: intentional walk, sacrifice bunt."""
STRANDED: Final[int] = MANAGED + 1
"""Code of a play that ends the inning with the batter still up (caught stealing, pickoff)."""
ORDER_GROUPS: Final[tuple[str, ...]] = ("first", "second", "third", "bullpen")
"""Time through the order against the starter (third or later together), or any reliever."""
LAST_INNING: Final[int] = 8
MAX_FACED: Final[int] = 36
SHIFT_SD: Final[float] = 0.2
"""Prior spread of a state's shift, so that a rarely seen state moves little."""


class Transitions(NamedTuple):
    """Everything the engine needs besides the hitters."""

    move: Floats
    """Chance of (new state, runs) by outcome (7 and managed) and state: (8, 24, 25, 5)."""
    managed: Floats
    """Chance that a plate appearance is managed, by state."""
    stranded: Floats
    """Chance that the inning ends before the batter finishes, by state."""
    state_shift: Floats
    """Log-odds shift of each step's chance, by step and state."""
    order_shift: Floats
    """The same by step and :data:`ORDER_GROUPS`."""
    starter_exit: Floats
    """Chance that the starter leaves before the next batter: (batters faced, new inning or not)."""


def plays_sql() -> str:
    """Each play of innings 1-8 with its state before and after and the runs it scored.

    Bases are running totals of arrivals minus departures in the half-inning.
    """
    bases = ("1B", "2B", "3B")
    moved = ", ".join(
        f"count(*) FILTER (WHERE end_base = '{base}')"
        f" - count(*) FILTER (WHERE start_base = '{base}') AS d{number}"
        for number, base in enumerate(bases)
    )
    after = ", ".join(
        f"CAST(sum(coalesce(d{number}, 0)) OVER half AS INTEGER) AS b{number}"
        for number in range(len(bases))
    )
    return f"""
        WITH moves AS (
            SELECT game_pk, at_bat_index, {moved} FROM bronze.mlb_pbp_runners
            WHERE season BETWEEN $first AND $last GROUP BY ALL
        ),
        pitchers AS ({pitchers_sql()}),
        plays AS (
            SELECT p.*, {after},
                   coalesce(lag(outs) OVER half, 0) AS outs_before,
                   away_score + home_score
                   - coalesce(lag(away_score + home_score) OVER game, 0) AS runs,
                   last_value(outs) OVER (half ROWS BETWEEN UNBOUNDED PRECEDING
                                          AND UNBOUNDED FOLLOWING) AS last_outs,
                   first_value(pitcher_id) OVER (PARTITION BY p.game_pk, is_top_inning
                                                 ORDER BY p.at_bat_index) AS starter_id
            FROM bronze.mlb_pbp_plays p LEFT JOIN moves USING (game_pk, at_bat_index)
            WHERE season BETWEEN $first AND $last
            WINDOW half AS (PARTITION BY p.game_pk, inning, is_top_inning ORDER BY p.at_bat_index),
                   game AS (PARTITION BY p.game_pk ORDER BY p.at_bat_index)
        )
        SELECT game_pk, CAST(season AS INTEGER) AS season, CAST(at_bat_index AS INTEGER) AS at_bat,
               CAST(inning AS INTEGER) AS inning, is_top_inning, pitcher_id, starter_id,
               CAST(outs_before AS INTEGER) AS outs_before, CAST(outs AS INTEGER) AS outs,
               coalesce(lag(b0 + 2 * b1 + 4 * b2) OVER half, 0) AS bases_before,
               b0 + 2 * b1 + 4 * b2 AS bases, CAST(runs AS INTEGER) AS runs,
               b0 NOT IN (0, 1) OR b1 NOT IN (0, 1) OR b2 NOT IN (0, 1) AS broken,
               batter_id IN (SELECT id FROM pitchers) AS pitcher_bats,
               CASE WHEN {plate_appearance_filter_sql()} THEN {outcome_case_sql()}
                    WHEN event_type IN ('intent_walk', 'catcher_interf', 'sac_bunt',
                                        'sac_bunt_double_play') THEN {MANAGED}
                    ELSE {STRANDED} END AS code
        FROM plays WHERE inning <= {LAST_INNING} AND last_outs = 3
        WINDOW half AS (PARTITION BY game_pk, inning, is_top_inning ORDER BY at_bat_index)
        ORDER BY game_pk, at_bat_index
    """


def load_plays(connection: duckdb.DuckDBPyConnection, first: int, last: int) -> pd.DataFrame:
    """:func:`plays_sql` with ``state`` and ``next_state``; half-innings that do not add up left out.

    Raises:
        ValueError: If more than one half-inning in a thousand does not add up.
    """
    plays = connection.execute(plays_sql(), {"first": first, "last": last}).df()
    plays["state"] = plays["outs_before"] * 8 + plays["bases_before"]
    plays["next_state"] = np.where(plays["outs"] >= 3, END, plays["outs"] * 8 + plays["bases"])
    half = ["game_pk", "inning", "is_top_inning"]
    wrong = plays["broken"] & (plays["outs"] < 3) | ~plays["runs"].between(0, MAX_RUNS)
    bad = wrong.groupby([plays[key] for key in half]).transform("any")
    if bad.mean() > 0.001:
        raise ValueError(f"{bad.mean():.2%} of plays are in half-innings that do not add up")
    return plays[~bad].reset_index(drop=True)


def movement_counts(plays: pd.DataFrame) -> pd.DataFrame:
    """Times each (outcome, state) led to each (next state, runs). Pitchers batting left out."""
    used = plays[(plays["code"] <= MANAGED) & ~plays["pitcher_bats"]]
    keys = ["code", "state", "next_state", "runs"]
    return used.groupby(keys, as_index=False).size().rename(columns={"size": "count"})


def movement_chances(counts: pd.DataFrame) -> Floats:
    """``Transitions.move`` from :func:`movement_counts`.

    A pair never seen (a managed play with nobody on, say) is treated as a plain out.
    """
    move = np.zeros((MANAGED + 1, STATES, STATES + 1, MAX_RUNS + 1))
    move[counts["code"], counts["state"], counts["next_state"], counts["runs"]] = counts["count"]
    total = move.sum(axis=(2, 3))
    for code, state in np.argwhere(total == 0):
        move[code, state, min(state + 8, END), 0] = 1
    chances: Floats = move / move.sum(axis=(2, 3), keepdims=True)
    return chances


def state_chances(plays: pd.DataFrame) -> tuple[Floats, Floats]:
    """``Transitions.managed`` and ``Transitions.stranded``."""
    used = plays[~plays["pitcher_bats"]]
    state = used["state"].to_numpy(np.int64)
    ended = ((used["code"] == STRANDED) & (used["next_state"] == END)).to_numpy()
    finished = (used["code"] != STRANDED).to_numpy()
    done = np.bincount(state[finished], minlength=STATES)
    lost = np.bincount(state[ended], minlength=STATES)
    managed = np.bincount(state[(used["code"] == MANAGED).to_numpy()], minlength=STATES)
    return managed / np.maximum(done, 1), lost / np.maximum(done + lost, 1)


def starter_exit(plays: pd.DataFrame) -> Floats:
    """``Transitions.starter_exit``: the starter's chance of being replaced after each batter count.

    The second axis is 1 where the next batter would open an inning.
    """
    batters = plays[plays["code"] != STRANDED]
    side = [batters["game_pk"], batters["is_top_inning"]]
    faced = batters.groupby(side).cumcount().to_numpy()
    pitching = (batters["pitcher_id"] == batters["starter_id"]).to_numpy()
    still = pd.Series(pitching).groupby([key.to_numpy() for key in side]).cummin().to_numpy()
    before = pd.Series(still).groupby([key.to_numpy() for key in side]).shift(fill_value=False)
    opens = (batters["state"] == 0).to_numpy(np.int64)
    at_risk = before.to_numpy(bool)
    number = np.minimum(faced, MAX_FACED)
    shape = (MAX_FACED + 1, 2)
    chances, left = np.zeros(shape), np.zeros(shape)
    np.add.at(chances, (number[at_risk], opens[at_risk]), 1)
    gone = at_risk & ~still
    np.add.at(left, (number[gone], opens[gone]), 1)
    # One pseudo-count at the overall rate keeps the rare late batters finite.
    result: Floats = (left + left.sum() / chances.sum()) / (chances + 1)
    result[0] = 0
    return result


def order_group(plays: pd.DataFrame) -> NDArray[np.int64]:
    """Index into :data:`ORDER_GROUPS` of each play's plate appearance."""
    finished = (plays["code"] != STRANDED).astype(int)
    faced = finished.groupby([plays["game_pk"], plays["is_top_inning"]]).cumsum() - finished
    starter = (plays["pitcher_id"] == plays["starter_id"]).to_numpy()
    group: NDArray[np.int64] = np.where(starter, np.minimum(faced // 9, 2), 3).astype(np.int64)
    return group


def fit_shifts(
    steps: dict[str, Floats], outcome: NDArray[np.int64], group: NDArray[np.int64], groups: int
) -> Floats:
    """Per step and group, the log-odds shift that makes predicted and actual totals agree.

    Centred so that the average plate appearance does not move.
    """
    shifts = np.zeros((len(STEPS), groups))
    for number, (step, (reached, yes)) in enumerate(step_results(outcome).items()):
        where, odds, seen = group[reached], logit(steps[step][reached]), yes[reached]
        for _ in range(20):
            chance = expit(odds + shifts[number][where])
            slope = np.bincount(where, seen - chance, groups) - shifts[number] / SHIFT_SD**2
            curve = np.bincount(where, chance * (1 - chance), groups) + 1 / SHIFT_SD**2
            shifts[number] += slope / curve
        weight = np.bincount(where, minlength=groups)
        shifts[number] -= (shifts[number] * weight).sum() / max(weight.sum(), 1)
    return shifts


def measure(plays: pd.DataFrame, state_shift: Floats, order_shift: Floats) -> Transitions:
    """:class:`Transitions` from ``plays`` and the two tables of shifts."""
    managed, stranded = state_chances(plays)
    return Transitions(
        move=movement_chances(movement_counts(plays)),
        managed=managed,
        stranded=stranded,
        state_shift=state_shift,
        order_shift=order_shift,
        starter_exit=starter_exit(plays),
    )


def league_rates(plays: pd.DataFrame) -> Floats:
    """Share of each of the seven outcomes, pitchers batting left out."""
    used = plays[(plays["code"] < MANAGED) & ~plays["pitcher_bats"]]
    shares: Floats = np.bincount(used["code"], minlength=len(OUTCOMES)) / len(used)
    return shares


def simple_transitions(advance: Floats) -> Transitions:
    """Textbook base running for tests: ``advance[outcome, bases, (new bases, runs)]``; outs move nobody."""
    move = np.zeros((MANAGED + 1, STATES, STATES + 1, MAX_RUNS + 1))
    for state in range(STATES):
        outs, bases = divmod(state, 8)
        for code in range(MANAGED + 1):
            if code in (OUT, 1, MANAGED):
                move[code, state, min(state + 8, END), 0] = 1
            else:
                new, runs = advance[code, bases].astype(int)
                move[code, state, outs * 8 + new, runs] = 1
    nothing = np.zeros(STATES)
    return Transitions(
        move=move,
        managed=nothing,
        stranded=nothing,
        state_shift=np.zeros((len(STEPS), STATES)),
        order_shift=np.zeros((len(STEPS), len(ORDER_GROUPS))),
        starter_exit=np.zeros((MAX_FACED + 1, 2)),
    )
