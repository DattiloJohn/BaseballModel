"""The best batting order for nine chosen hitters against one starter.

In plain words: looks up the players by name, estimates how each does against this starter and an
average bullpen from the last five years, and prints the order expected to score the most.

The estimate is the mean over posterior draws and the search is ``solvers.find_order``, the
version the recovery study tested (README §9 item 60). Only games before the date are used.
"""

from __future__ import annotations

import unicodedata
from datetime import date
from difflib import get_close_matches
from typing import Final, NamedTuple, Self

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import expit

from src.lineup_optimizer import solvers
from src.lineup_optimizer.engine import SLOTS, STARTER
from src.lineup_optimizer.engine_checks import (
    NOBODY,
    combine_matchups,
    matchup_rows,
    usual_sides,
)
from src.lineup_optimizer.hitter_model import Spreads, build_layout, fit_step
from src.lineup_optimizer.inputs import OUT, STEPS, STRIKEOUT, outcome_probabilities
from src.lineup_optimizer.recovery import TRIPLE_SHARE
from src.lineup_optimizer.transitions import Transitions
from src.modeling.run_models import N_JOBS, SEED

Floats = NDArray[np.float64]

DRAWS: Final[int] = 4000
"""Posterior draws behind the average estimate. Fifty move a team's runs by about 0.1."""
SCORED_DRAWS: Final[int] = 200
"""How many of them score the orders, for the chance that one beats another."""
FEW_PA: Final[int] = 200
"""Below this many recent plate appearances an estimate leans mostly on the league average."""


class Matchup(BaseModel):
    """What the user enters: names or MLB ids, hitters in any order."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    hitters: tuple[str, ...] = Field(min_length=SLOTS, max_length=SLOTS)
    starter: str
    at_home: bool
    park: str | None = None
    day: date


class Players(BaseModel):
    """The ids behind a :class:`Matchup`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    hitters: tuple[int, ...] = Field(min_length=SLOTS, max_length=SLOTS)
    starter: int
    venue: int

    @model_validator(mode="after")
    def _nine_different(self) -> Self:
        if len(set(self.hitters)) < SLOTS:
            raise ValueError("the same hitter is entered twice")
        return self


class Recommendation(NamedTuple):
    """The best order as a table, and expected runs of it and of two other orders."""

    order: pd.DataFrame
    runs: pd.Series[float]
    chance_better: pd.Series[float]
    through: pd.Timestamp | None = None
    """The last day of results used."""


def names_sql() -> str:
    """``role``, ``id``, ``name``, last season and last team, oldest first, in the seasons given.

    A park that changed its name has a row for each.
    """
    return """
        SELECT role, id, name, CAST(max(season) AS INTEGER) AS last_season,
               max_by(team, game_date) AS team
        FROM (SELECT 'hitter' AS role, batter_id AS id, batter_name AS name, game_pk,
                     if(is_top_inning, away_team, home_team) AS team
              FROM bronze.mlb_pbp_plays JOIN silver.games USING (game_pk)
              UNION ALL
              SELECT 'pitcher', pitcher_id, pitcher_name, game_pk,
                     if(is_top_inning, home_team, away_team)
              FROM bronze.mlb_pbp_plays JOIN silver.games USING (game_pk)
              UNION ALL
              SELECT 'park', venue_id, venue_name, game_pk, NULL FROM bronze.mlb_schedule_info)
        JOIN silver.games USING (game_pk)
        WHERE season BETWEEN ? AND ? AND name IS NOT NULL
        GROUP BY role, id, name ORDER BY role, id, max(game_date)
    """


def load_names(connection: duckdb.DuckDBPyConnection, first: int, last: int) -> pd.DataFrame:
    """The result of :func:`names_sql`."""
    return connection.execute(names_sql(), [first, last]).df()


def plain(name: str) -> str:
    """``name`` in lower case without accents, periods or extra spaces."""
    letters = unicodedata.normalize("NFKD", name.replace(".", ""))
    return " ".join("".join(c for c in letters if not unicodedata.combining(c)).lower().split())


def find_id(names: pd.DataFrame, role: str, wanted: str) -> int:
    """The id of a name or id.

    Raises:
        ValueError: If nobody or more than one matches, with the choices.
    """
    known = names[names["role"] == role]
    keys = known["name"].map(plain)
    found = known[(keys == plain(wanted)) | (known["id"].astype(str) == wanted.strip())]
    if found["id"].nunique() == 1:
        return int(found["id"].iloc[0])
    if found.empty:
        near = known.loc[keys.isin(get_close_matches(plain(wanted), keys.tolist(), 5, 0.7)), "name"]
        hint = f"; did you mean {', '.join(near)}?" if len(near) else ""
        raise ValueError(f"no {role} called {wanted!r} in the last five years{hint}")
    choices = ", ".join(f"{row.id} ({row.team}, {row.last_season})" for row in found.itertuples())
    raise ValueError(f"more than one {role} is called {wanted!r}; enter an id: {choices}")


def find_players(matchup: Matchup, names: pd.DataFrame) -> Players:
    """Look up everyone in ``matchup``; no park means an average one.

    Raises:
        ValueError: Naming every entry that could not be matched.
    """
    wanted = [("hitter", name) for name in matchup.hitters] + [("pitcher", matchup.starter)]
    wanted += [("park", matchup.park)] if matchup.park else []
    ids, problems = [], []
    for role, name in wanted:
        try:
            ids.append(find_id(names, role, name))
        except ValueError as problem:
            problems.append(str(problem))
    if problems:
        raise ValueError("\n  ".join(["check these names:", *problems]))
    venue = ids[SLOTS + 1] if matchup.park else NOBODY
    return Players(hitters=tuple(ids[:SLOTS]), starter=ids[SLOTS], venue=venue)


def lineup_rows(past: pd.DataFrame, players: Players, at_home: bool, season: int) -> pd.DataFrame:
    """Nine rows for the model, in the order entered.

    Raises:
        ValueError: If a hitter or the starter has no plate appearance in ``past``.
    """
    latest = past.drop_duplicates("batter_id", keep="last").set_index("batter_id")
    hitters = list(players.hitters)
    missing = [str(hitter) for hitter in hitters if hitter not in latest.index]
    faced = past.loc[past["pitcher_id"] == players.starter, "throws_left"]
    if missing or faced.empty:
        who = ", ".join(missing or [str(players.starter)])
        raise ValueError(f"no plate appearances before the date for id {who}")
    return pd.DataFrame(
        {
            "batter_id": hitters,
            "pitcher_id": players.starter,
            "venue_id": players.venue,
            "season": season,
            "age": (latest["age"] + season - latest["season"]).loc[hitters].to_numpy(),
            "batter_home": at_home,
            "throws_left": bool(faced.iloc[-1]),
        }
    ).join(usual_sides(past, hitters))


def chance_draws(cells: pd.DataFrame, nine: pd.DataFrame, spreads: dict[str, Spreads]) -> Floats:
    """(draws, starter or bullpen, 9, 7) outcome chances of ``nine`` from a fit to ``cells``."""
    layout = build_layout(cells, drift=True)
    rows, weights = matchup_rows(nine, bool(nine["throws_left"].iloc[0]))

    def one_step(step: str, random: np.random.Generator) -> Floats:
        odds = fit_step(cells, step, layout, spreads[step]).draw_odds(rows, DRAWS, random)
        chances: Floats = expit(odds)
        return chances

    streams = np.random.default_rng(SEED).spawn(len(STEPS))
    found = Parallel(n_jobs=N_JOBS)(
        delayed(one_step)(step, random) for step, random in zip(STEPS, streams, strict=True)
    )
    steps = dict(zip(STEPS, found, strict=True))
    return combine_matchups(outcome_probabilities(steps, TRIPLE_SHARE), weights)


def recommend(draws: Floats, nine: pd.DataFrame, rules: Transitions) -> Recommendation:
    """The best order of ``nine``, against the order entered and best to worst by wOBA.

    ``draws`` is the result of :func:`chance_draws`.
    """
    estimate = draws.mean(axis=0)
    best = solvers.find_order(estimate, rules, SEED).orders[0]
    orders = np.stack([best, solvers.sorted_order(estimate), np.arange(SLOTS)])
    labels = ["best", "wOBA sort", "as entered"]
    runs = solvers.OrderScorer(estimate, rules).score(orders)
    drawn = np.stack(
        [solvers.OrderScorer(draw, rules).score(orders) for draw in draws[:SCORED_DRAWS]]
    )
    against = estimate[STARTER]
    left = np.where(nine["throws_left"], nine["bats_left_vs_left"], nine["bats_left_vs_right"])
    table = pd.DataFrame(
        {
            "batter_id": nine["batter_id"],
            "bats": np.where(left, "L", "R"),
            "OBP": 1 - against[:, OUT] - against[:, STRIKEOUT],
            "wOBA": against @ solvers.WOBA,
            "wOBA overall": solvers.quality(estimate),
        }
    ).iloc[best]
    table.insert(0, "slot", range(1, SLOTS + 1))
    return Recommendation(
        order=table.reset_index(drop=True),
        runs=pd.Series(runs, index=labels),
        chance_better=pd.Series((drawn[:, [0]] > drawn).mean(axis=0), index=labels),
    )


def add_players(found: Recommendation, names: pd.DataFrame, past: pd.DataFrame) -> Recommendation:
    """``found`` with each hitter's name and his plate appearances in ``past``."""
    hitters = names[names["role"] == "hitter"].drop_duplicates("id", keep="last")
    ids = found.order["batter_id"]
    order = found.order.assign(PA=ids.map(past["batter_id"].value_counts()))
    order.insert(1, "player", ids.map(hitters.set_index("id")["name"]))
    return found._replace(order=order, through=past["day"].max())


def describe(found: Recommendation, matchup: Matchup) -> str:
    """The result of :func:`add_players` as text."""
    table = found.order
    lines = [
        f"Best order against {matchup.starter}, {'home' if matchup.at_home else 'away'}, "
        f"{matchup.park or 'average park'}, {matchup.day}",
        table.drop(columns="batter_id").round(3).to_string(index=False),
        "OBP and wOBA are estimates against this starter; 'overall' adds an average bullpen.",
        f"\nExpected runs in nine innings: {found.runs['best']:.2f}",
    ]
    for label in found.runs.index[1:]:
        gain = found.runs["best"] - found.runs[label]
        if gain < 1e-9:
            lines.append(f"  the same runs as {label}")
            continue
        lines.append(
            f"  {gain:+.3f} a game over {label} ({162 * gain:+.1f} in 162 games), "
            f"{min(found.chance_better[label], 0.99):.0%} chance of being better by the model"
        )
    lines.append(
        "These gains are too high: on real games about 60% of the gain over the team's order "
        "showed up (anywhere from 25% to 100% fits; README §9 item 62)."
    )
    lines.append(f"Uses games through {found.through:%Y-%m-%d}.")
    thin = table.loc[table["PA"] < FEW_PA, "player"]
    if len(thin):
        lines.append(f"Few plate appearances, so close to the league average: {', '.join(thin)}.")
    return "\n".join(lines)
