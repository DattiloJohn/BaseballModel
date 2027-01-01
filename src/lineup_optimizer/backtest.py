"""Orders picked before real games against the orders teams used, judged by later games.

In plain words: each month, picks batting orders for real lineups from earlier games only, then
asks how many runs the tool's order and the team's order would score given how the same hitters
did afterwards: in the year after, and on the remaining days of the same month.

Rules: ``PREREGISTRATION.md`` in ``data/research/lineup_backtest_2026-12-31`` and, for the judge by
the rest of the month, ``data/research/overclaiming_2026-12-31``.
"""

from __future__ import annotations

from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.special import expit

from src.lineup_optimizer import recommend, recovery, solvers
from src.lineup_optimizer.engine import SLOTS
from src.lineup_optimizer.engine_checks import lineup_chances
from src.lineup_optimizer.evaluation import WINDOW_YEARS
from src.lineup_optimizer.hitter_model import Spreads, StepFit, fit_all, group_cells, window
from src.lineup_optimizer.inputs import OUTCOMES, STEPS, outcome_probabilities
from src.lineup_optimizer.shrinkage import toward_lineup
from src.lineup_optimizer.transitions import Transitions
from src.modeling.run_models import N_JOBS, SEED

Floats = NDArray[np.float64]
LAST_MONTH: Final[pd.Timestamp] = pd.Timestamp("2026-07-01")
LINEUPS_A_MONTH: Final[int] = 40
ORDERS: Final[tuple[str, ...]] = ("best", "sort", "thumb", "used")
PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("best", "used"),
    ("best", "sort"),
    ("sort", "used"),
    ("thumb", "used"),
)
JUDGES: Final[dict[str, str]] = {
    "model": "model on later games",
    "raw": "raw later results",
    "month": "rest of the month",
}
ENOUGH_PA: Final[dict[str, tuple[str, int]]] = {
    "model": ("least_later_pa", 100),
    "raw": ("least_later_pa", 100),
    "month": ("least_month_pa", 20),
}
"""A lineup counts for a judge if its hitter with the fewest plate appearances has this many."""


def lineups_sql() -> str:
    """One row per team-game with nine different starters: their ids in batting order.

    The Athletics are one team under both of their codes.
    """
    return f"""
        SELECT game_pk, is_home, any_value(if(team_code = 'ATH', 'OAK', team_code)) AS team,
               list(mlbam_id ORDER BY batting_order) AS hitters
        FROM silver.lineup_actual WHERE season BETWEEN ? AND ?
        GROUP BY game_pk, is_home
        HAVING count(*) = {SLOTS} AND count(DISTINCT mlbam_id) = {SLOTS}
           AND count(DISTINCT batting_order) = {SLOTS}
        ORDER BY game_pk, is_home
    """


def load_lineups(
    connection: duckdb.DuckDBPyConnection, rows: pd.DataFrame, first: int, last: int
) -> pd.DataFrame:
    """The lineups with the first pitcher they faced, the park, season and ``cutoff`` of ``rows``."""
    lineups = connection.execute(lineups_sql(), [first, last]).df()
    started = rows.drop_duplicates(["game_pk", "batter_home"])
    columns = ["game_pk", "batter_home", "pitcher_id", "venue_id", "season", "cutoff", "day"]
    return lineups.rename(columns={"is_home": "batter_home"}).merge(
        started[columns], on=["game_pk", "batter_home"], validate="one_to_one"
    )


def next_month(cutoff: pd.Timestamp) -> pd.Timestamp:
    """The first day after the games of ``cutoff`` (March counts as April, October as September)."""
    month = min(max(cutoff.month, 4), 9)
    return pd.Timestamp(cutoff.year, 11 if month == 9 else month + 1, 1)


def later_games(rows: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """The counted plate appearances of the year that starts after the month of ``cutoff``."""
    return window(rows, next_month(cutoff) + pd.DateOffset(years=1), 1)


def raw_chances(later: pd.DataFrame, hitters: list[int]) -> Floats:
    """(starter or bullpen, 9, 7): each hitter's outcome shares; the league's if he never batted."""
    league = later["outcome"].value_counts(normalize=True)
    shares = pd.crosstab(later["batter_id"], later["outcome"], normalize="index")
    shares = shares.reindex(index=hitters, columns=range(len(OUTCOMES)))
    shares = shares.fillna(league.reindex(range(len(OUTCOMES)), fill_value=0.0))
    return np.stack([shares.to_numpy(np.float64)] * 2)


def pick_orders(estimate: Floats, rules: Transitions) -> NDArray[np.int64]:
    """A row of :data:`ORDERS` each, from chances listed in the team's order."""
    best = solvers.find_order(estimate, rules, SEED).orders[0]
    sort, thumb = solvers.sorted_order(estimate), solvers.thumb_order(estimate)
    return np.stack([best, sort, thumb, np.arange(SLOTS)])


def later_surprise(
    fits: dict[str, StepFit], draws: dict[str, Floats], later: pd.DataFrame, hitters: list[int]
) -> Floats:
    """(9, 7): each hitter's later outcome shares minus what the pre-game model gives them.

    The model sees the same pitchers, parks and hands, so only the hitter is judged. Zero for a
    hitter without later plate appearances.
    """
    later = later[later["batter_id"].isin(hitters)]
    steps = {
        step: expit(fit.center + fit.layout.design(later) @ draws[step]).mean(axis=1)
        for step, fit in fits.items()
    }
    expected = outcome_probabilities(steps, recovery.TRIPLE_SHARE)
    seen = np.eye(len(OUTCOMES))[later["outcome"].to_numpy(np.int64)]
    gaps = pd.DataFrame(seen - expected).groupby(later["batter_id"].to_numpy()).mean()
    surprise: Floats = gaps.reindex(hitters).fillna(0.0).to_numpy(np.float64)
    return surprise


def possible(chances: Floats) -> Floats:
    """``chances`` with negative ones set to zero, rescaled to add up to one."""
    kept = chances.clip(min=0.0)
    result: Floats = kept / kept.sum(axis=-1, keepdims=True)
    return result


def run_month(
    rows: pd.DataFrame,
    lineups: pd.DataFrame,
    spreads: dict[str, dict[str, Spreads]],
    rules: Transitions,
) -> pd.DataFrame:
    """Runs of each order by each judge, for ``lineups`` that share one ``cutoff``."""
    cutoff = pd.Timestamp(lineups["cutoff"].iloc[0])
    past, later = window(rows, cutoff, WINDOW_YEARS["drift"]), later_games(rows, cutoff)
    fits = fit_all(group_cells(past), spreads["drift"], True, STEPS)
    random = np.random.default_rng([SEED, cutoff.year, cutoff.month])
    draws = recovery.draw_steps(fits, recovery.POSTERIOR_DRAWS, random)
    later_fits = fit_all(group_cells(later), spreads["static"], False, STEPS)
    month = rows[(rows["cutoff"] == cutoff) & rows["counted"]]
    results = []
    for game in lineups.to_dict("records"):
        players = recommend.Players(
            hitters=tuple(int(hitter) for hitter in game["hitters"]),
            starter=int(game["pitcher_id"]),
            venue=int(game["venue_id"]),
        )
        try:
            nine = recommend.lineup_rows(
                past, players, bool(game["batter_home"]), int(game["season"])
            )
        except ValueError:  # Someone new: the command refuses this lineup too.
            continue
        uncorrected = recovery.coefficient_chances(fits, nine, draws).mean(axis=0)
        estimate = toward_lineup(uncorrected)
        orders = pick_orders(estimate, rules)
        theirs = list(players.hitters)
        # The team knew the days of this month up to the game, so only the days after it count.
        rest = month[month["day"] > game["day"]]
        surprise = later_surprise(fits, draws, rest, theirs)
        left = bool(nine["throws_left"].iloc[0])
        after = nine.assign(season=int(later["season"].max()))
        chances = {
            "claimed": estimate,
            "uncorrected": uncorrected,
            "model": lineup_chances(later_fits, after, left, recovery.TRIPLE_SHARE),
            "raw": raw_chances(later, theirs),
            "month": possible(uncorrected + surprise),
        }
        row: dict[str, object] = {
            f"{judge}_{name}": runs
            for judge, hitters in chances.items()
            for name, runs in zip(
                ORDERS, solvers.OrderScorer(hitters, rules).score(orders), strict=True
            )
        }
        least = {
            name: int(games["batter_id"].value_counts().reindex(theirs, fill_value=0).min())
            for name, games in (("least_later_pa", later), ("least_month_pa", rest))
        }
        results.append(
            row
            | {"game_pk": game["game_pk"], "batter_home": game["batter_home"], "team": game["team"]}
            | {"season": game["season"], "cutoff": cutoff}
            | least
            | {"order_best": orders[0].tolist(), "hitters": theirs}
            | {"pitcher_id": players.starter}
        )
    return pd.DataFrame(results)


def run_backtest(
    rows: pd.DataFrame,
    lineups: pd.DataFrame,
    spreads: dict[str, dict[str, Spreads]],
    rules: dict[int, Transitions],
    count: int = LINEUPS_A_MONTH,
) -> pd.DataFrame:
    """:func:`run_month` for ``count`` random lineups of every month."""

    def one_month(month: pd.DataFrame) -> Any:
        season = int(month["season"].iloc[0])
        near = rows[rows["season"].between(season - WINDOW_YEARS["drift"], season + 1)]
        picked = month.sample(min(count, len(month)), random_state=SEED)
        return delayed(run_month)(near, picked, spreads, rules[season])

    months = lineups[lineups["cutoff"] <= LAST_MONTH].groupby("cutoff")
    parts = Parallel(n_jobs=N_JOBS)(one_month(month) for _, month in months)
    results: pd.DataFrame = pd.concat(parts, ignore_index=True)
    return results


def scored(results: pd.DataFrame, judge: str) -> pd.DataFrame:
    """The lineups that count for ``judge``: see :data:`ENOUGH_PA`."""
    column, least = ENOUGH_PA[judge]
    return results[results[column] >= least]


def summary(results: pd.DataFrame, every: bool = False) -> pd.DataFrame:
    """Mean gain of every pair by every judge, with its 95% interval over teams.

    Each judge uses the lineups of :func:`scored`, or all with ``every``. ``uncorrected`` is
    what the tool would claim for the same orders without :mod:`shrinkage`.
    """
    table = []
    for judge, label in JUDGES.items():
        counted = results if every else scored(results, judge)
        for order, against in PAIRS:
            gain, claimed, uncorrected = (
                counted[f"{by}_{order}"] - counted[f"{by}_{against}"]
                for by in (judge, "claimed", "uncorrected")
            )
            low, high = recovery.block_interval(gain, counted["team"])
            table.append(
                {
                    "judged by": label, "lineups": len(counted), "order": order,
                    "against": against, "runs a game": gain.mean(), "low": low, "high": high,
                    "per 162 games": 162 * gain.mean(), "claimed": claimed.mean(),
                    "uncorrected": uncorrected.mean(), "better": (gain > 0).mean(),
                }
            )  # fmt: skip
    return pd.DataFrame(table)


def by_group(results: pd.DataFrame, group: str) -> pd.DataFrame:
    """The gain of ``best`` over ``used`` by every judge, and its lineups, for each ``group``."""
    parts = {}
    for judge, label in JUDGES.items():
        counted = scored(results, judge)
        gain = (counted[f"{judge}_best"] - counted[f"{judge}_used"]).groupby(counted[group])
        parts[label] = gain.agg(["size", "mean"]).set_axis(["lineups", "gain"], axis=1)
    return pd.concat(parts, axis=1)


def side_by_side(game: pd.Series[Any], names: pd.DataFrame) -> pd.DataFrame:
    """The team's order and the tool's for one row of the results, by name."""
    hitters = names[names["role"] == "hitter"].drop_duplicates("id", keep="last")
    used = pd.Series(list(game["hitters"])).map(hitters.set_index("id")["name"])
    best = used.iloc[list(game["order_best"])].to_list()
    return pd.DataFrame({"slot": range(1, SLOTS + 1), "team's order": used, "tool's order": best})


def headline(game: pd.Series[Any], names: pd.DataFrame) -> str:
    """Who, when, against whom, and the gain by every judge."""
    pitchers = names[names["role"] == "pitcher"].drop_duplicates("id", keep="last")
    starter = pitchers.set_index("id")["name"][game["pitcher_id"]]
    gains = ", ".join(
        f"{game[f'{judge}_best'] - game[f'{judge}_used']:+.3f} by the {label}"
        for judge, label in JUDGES.items()
    )
    return f"{game['team']}, {game['cutoff']:%B %Y}, against {starter}: {gains}"
