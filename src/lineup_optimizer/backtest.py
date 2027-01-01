"""Orders picked before real games against the orders teams used, judged by later games.

In plain words: each month, picks batting orders for real lineups from earlier games only, then
asks how many runs the tool's order and the team's order would score given how the same hitters
did afterwards.

Rules: ``data/research/lineup_backtest_2026-12-31/PREREGISTRATION.md``.
"""

from __future__ import annotations

from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray

from src.lineup_optimizer import recommend, recovery, solvers
from src.lineup_optimizer.engine import SLOTS
from src.lineup_optimizer.engine_checks import lineup_chances
from src.lineup_optimizer.evaluation import WINDOW_YEARS
from src.lineup_optimizer.hitter_model import Spreads, fit_all, group_cells, window
from src.lineup_optimizer.inputs import OUTCOMES, STEPS
from src.lineup_optimizer.transitions import Transitions
from src.modeling.run_models import N_JOBS, SEED

Floats = NDArray[np.float64]
LAST_MONTH: Final[pd.Timestamp] = pd.Timestamp("2026-07-01")
LINEUPS_A_MONTH: Final[int] = 40
MIN_LATER_PA: Final[int] = 100
ORDERS: Final[tuple[str, ...]] = ("best", "sort", "thumb", "used")
PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("best", "used"),
    ("best", "sort"),
    ("sort", "used"),
    ("thumb", "used"),
)
JUDGES: Final[dict[str, str]] = {"model": "model on later games", "raw": "raw later results"}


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
    columns = ["game_pk", "batter_home", "pitcher_id", "venue_id", "season", "cutoff"]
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
    seen_later = later["batter_id"].value_counts()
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
        estimate = recovery.coefficient_chances(fits, nine, draws).mean(axis=0)
        orders = pick_orders(estimate, rules)
        left = bool(nine["throws_left"].iloc[0])
        after = nine.assign(season=int(later["season"].max()))
        chances = {
            "claimed": estimate,
            "model": lineup_chances(later_fits, after, left, recovery.TRIPLE_SHARE),
            "raw": raw_chances(later, list(players.hitters)),
        }
        row: dict[str, object] = {
            f"{judge}_{name}": runs
            for judge, hitters in chances.items()
            for name, runs in zip(
                ORDERS, solvers.OrderScorer(hitters, rules).score(orders), strict=True
            )
        }
        least = int(seen_later.reindex(list(players.hitters), fill_value=0).min())
        results.append(
            row
            | {"game_pk": game["game_pk"], "batter_home": game["batter_home"], "team": game["team"]}
            | {"season": game["season"], "cutoff": cutoff, "least_later_pa": least}
            | {"order_best": orders[0].tolist(), "hitters": list(players.hitters)}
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


def scored(results: pd.DataFrame) -> pd.DataFrame:
    """The lineups that count: every hitter has :data:`MIN_LATER_PA` later plate appearances."""
    return results[results["least_later_pa"] >= MIN_LATER_PA]


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """Mean gain of every pair by every judge, with its 95% interval over teams."""
    table = []
    for judge, label in JUDGES.items():
        for order, against in PAIRS:
            gain = results[f"{judge}_{order}"] - results[f"{judge}_{against}"]
            low, high = recovery.block_interval(gain, results["team"])
            claimed = (results[f"claimed_{order}"] - results[f"claimed_{against}"]).mean()
            table.append(
                {
                    "judged by": label, "order": order, "against": against,
                    "runs a game": gain.mean(), "low": low, "high": high,
                    "per 162 games": 162 * gain.mean(), "claimed": claimed,
                    "better": (gain > 0).mean(),
                }
            )  # fmt: skip
    return pd.DataFrame(table)


def by_group(results: pd.DataFrame, group: str) -> pd.DataFrame:
    """Lineups, and the gain of ``best`` over ``used`` by both judges, for each ``group``."""
    gains = {
        label: results[f"{judge}_best"] - results[f"{judge}_used"]
        for judge, label in JUDGES.items()
    }
    table = pd.DataFrame(gains).groupby(results[group]).mean()
    table.insert(0, "lineups", results[group].value_counts())
    return table


def side_by_side(game: pd.Series[Any], names: pd.DataFrame) -> pd.DataFrame:
    """The team's order and the tool's for one row of the results, by name."""
    hitters = names[names["role"] == "hitter"].drop_duplicates("id", keep="last")
    used = pd.Series(list(game["hitters"])).map(hitters.set_index("id")["name"])
    best = used.iloc[list(game["order_best"])].to_list()
    return pd.DataFrame({"slot": range(1, SLOTS + 1), "team's order": used, "tool's order": best})


def headline(game: pd.Series[Any], names: pd.DataFrame) -> str:
    """Who, when, against whom, and the gain by both judges."""
    pitchers = names[names["role"] == "pitcher"].drop_duplicates("id", keep="last")
    starter = pitchers.set_index("id")["name"][game["pitcher_id"]]
    gains = ", ".join(
        f"{game[f'{judge}_best'] - game[f'{judge}_used']:+.3f} by the {label}"
        for judge, label in JUDGES.items()
    )
    return f"{game['team']}, {game['cutoff']:%B %Y}, against {starter}: {gains}"
