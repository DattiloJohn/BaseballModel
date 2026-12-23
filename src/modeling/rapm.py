"""Player effects from game results: ridge on tonight's nine and starter (README §9 item 51).

In plain words: a tested way to credit each player with a share of the team's results.

Experiments only, builds no table. Every game's input comes from a fit on games finished before
its week, so no game sees its own result. ``python -m src.modeling.rapm --tune`` chooses the
penalty and half-life on 2002-2015.
"""

from __future__ import annotations

import argparse
import logging
from typing import Final, Literal

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.modeling import player_lines, rating_inputs

logger = logging.getLogger(__name__)

Target = Literal["margin", "effects"]
WINDOW_DAYS: Final[int] = 1095
BLOCK_DAYS: Final[int] = 7
HALF_LIVES: Final[tuple[int, ...]] = (365, 730, 1460)
PENALTIES: Final[tuple[int, ...]] = (100, 300, 1000, 3000, 10000)
TUNING_SEASONS: Final[tuple[int, int]] = (2002, 2015)
SIDES: Final[tuple[str, str]] = ("home", "away")


class RapmSettings(BaseModel):
    """One ridge: how fast old games fade and how hard player effects are pulled to zero."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    half_life: int
    penalty: int


MARGIN_SETTINGS: Final[RapmSettings] = RapmSettings(half_life=730, penalty=300)
"""Chosen on 2002-2015 (``--tune``)."""
EFFECT_SETTINGS: Final[RapmSettings] = RapmSettings(half_life=1460, penalty=1000)
"""Lowest 2002-2015 loss on the grid, at its longest half-life, where the loss was still falling."""


class Games(BaseModel):
    """The games of the ridge, oldest first, with one row of player indicators each."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, extra="forbid")

    players: sparse.csr_matrix
    """+1 for the home nine and starter, -1 for the away ones; batting and pitching apart."""
    game_ids: NDArray[np.int64]
    days: NDArray[np.datetime64]
    seasons: NDArray[np.int64]
    margin: NDArray[np.float64]
    edge: NDArray[np.float64]
    offset: NDArray[np.float64]
    """The Elo log-odds."""
    fitted: NDArray[np.bool_]
    """Counted games with a winner: the only ones a ridge learns from."""


def indicator_matrix(games: pd.DataFrame, lineups: pd.DataFrame) -> sparse.csr_matrix:
    """``(games, players)`` indicators from ``lineups`` (game_pk, is_home, mlbam_id) and starters."""
    row_of = pd.Series(np.arange(len(games)), index=games["game_pk"].to_numpy())
    hitters = lineups[lineups["game_pk"].isin(row_of.index)]
    columns, names = pd.factorize(hitters["mlbam_id"])
    rows = [row_of.reindex(hitters["game_pk"]).to_numpy()]
    signs = [np.where(hitters["is_home"], 1.0, -1.0)]
    positions = [columns]
    starters = pd.concat([games[f"{side}_sp_id"] for side in SIDES])
    pitcher_columns, pitchers = pd.factorize(starters)
    known = pitcher_columns >= 0
    rows.append(np.tile(np.arange(len(games)), 2)[known])
    signs.append(np.repeat([1.0, -1.0], len(games))[known])
    positions.append(pitcher_columns[known] + len(names))
    shape = (len(games), len(names) + len(pitchers))
    triplets = (np.concatenate(signs), (np.concatenate(rows), np.concatenate(positions)))
    return sparse.csr_matrix(triplets, shape=shape)


def _solve(
    design: sparse.csr_matrix,
    weights: NDArray[np.float64],
    ridge: NDArray[np.float64],
    target: NDArray[np.float64],
    start: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``(X'WX + ridge) theta = target`` by preconditioned conjugate gradients."""
    transposed = design.T.tocsr()
    size = design.shape[1]
    diagonal = transposed.multiply(transposed) @ weights + ridge
    operator = LinearOperator(
        (size, size), matvec=lambda v: transposed @ (weights * (design @ v)) + ridge * v
    )
    preconditioner = LinearOperator((size, size), matvec=lambda v: v / np.maximum(diagonal, 1e-12))
    solution, info = cg(
        operator, target, x0=start, M=preconditioner, rtol=1e-8, atol=1e-10, maxiter=2000
    )
    if info != 0:
        raise RuntimeError(f"conjugate gradients did not converge ({info})")
    return np.asarray(solution, dtype=float)


def _fit_block(
    data: Games,
    design: sparse.csr_matrix,
    rows: NDArray[np.intp],
    weights: NDArray[np.float64],
    ridge: NDArray[np.float64],
    start: NDArray[np.float64],
    target: Target,
) -> NDArray[np.float64]:
    """Home edge and player effects fitted on ``rows``, warm-started at ``start``."""
    block = design[rows]
    if target == "margin":
        right = block.T @ (weights * data.margin[rows])
        return _solve(block, weights, ridge, right, start)
    won = (data.margin[rows] > 0).astype(float)
    theta = start.copy()
    for _ in range(25):
        probability = expit(data.offset[rows] + block @ theta)
        gradient = block.T @ (weights * (won - probability)) - ridge * theta
        curvature = weights * probability * (1 - probability)
        step = _solve(block, curvature, ridge, gradient, np.zeros_like(theta))
        theta += step
        if np.abs(step).max() < 1e-5:
            return theta
    raise RuntimeError("player effects did not converge")


def ratings(data: Games, settings: RapmSettings, target: Target) -> NDArray[np.float64]:
    """Home players' effects minus the away players', from games before each week.

    Weeks start at each season's first game. A game with no earlier game in the window gets 0.
    """
    design = sparse.hstack([sparse.csr_matrix(data.edge[:, None]), data.players]).tocsr()
    ridge = np.concatenate([[0.0], np.full(data.players.shape[1], float(settings.penalty))])
    theta = np.zeros(design.shape[1])
    output = np.zeros(len(data.days))
    day = data.days.astype("datetime64[D]")
    for season in np.unique(data.seasons):
        in_season = data.seasons == season
        week = (day - day[in_season].min()).astype(int) // BLOCK_DAYS
        for number in np.unique(week[in_season]):
            now = in_season & (week == number)
            cutoff = day[in_season].min() + np.timedelta64(int(number) * BLOCK_DAYS, "D")
            age = (cutoff - day).astype(int)
            past = np.flatnonzero((age > 0) & (age <= WINDOW_DAYS) & data.fitted)
            if len(past) == 0:
                continue
            weights = 0.5 ** (age[past] / settings.half_life)
            theta = _fit_block(data, design, past, weights, ridge, theta, target)
            output[now] = data.players[np.flatnonzero(now)] @ theta[1:]
    return output


def load_games(connection: duckdb.DuckDBPyConnection, last_season: int) -> Games:
    """Games through ``last_season`` with lineups, starters and the Elo log-odds."""
    games = player_lines.load_games(connection)
    games = games[games["season"] <= last_season].reset_index(drop=True)
    lineups = connection.execute(
        "SELECT game_pk, is_home, mlbam_id FROM silver.lineup_actual "
        "WHERE batting_order BETWEEN 1 AND 9 ORDER BY game_pk, is_home, batting_order"
    ).df()
    elo_games = rating_inputs.load_rating_games(connection, last_season)
    elo = pd.Series(rating_inputs.elo_and_shift(elo_games)[0], index=elo_games["game_pk"])
    with_id = elo_games["game_pk"].notna().to_numpy()
    offset = elo[with_id].reindex(games["game_pk"])
    if offset.isna().any():
        raise ValueError("some games have no Elo log-odds")
    margin = (games["home_score"] - games["away_score"]).to_numpy(dtype=float)
    edge = elo_games.dropna(subset=["game_pk"]).set_index("game_pk")["home_edge"]
    return Games(
        players=indicator_matrix(games, lineups),
        game_ids=games["game_pk"].to_numpy(dtype=np.int64),
        days=games["day"].to_numpy(),
        seasons=games["season"].to_numpy(dtype=np.int64),
        margin=margin,
        edge=edge.reindex(games["game_pk"]).to_numpy(dtype=float),
        offset=offset.to_numpy(dtype=float),
        fitted=games["counted"].to_numpy(dtype=bool) & (margin != 0),
    )


def rapm_table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """One row per ``game_pk``: the ``margin`` and ``effects`` inputs at the frozen settings."""
    data = load_games(connection, last_season)
    table = {
        "margin": ratings(data, MARGIN_SETTINGS, "margin"),
        "effects": ratings(data, EFFECT_SETTINGS, "effects"),
    }
    return pd.DataFrame(table, index=pd.Index(data.game_ids, name="game_pk"))


def tuning_loss(data: Games, values: NDArray[np.float64], target: Target) -> float:
    """Log loss on :data:`TUNING_SEASONS`.

    A logistic without intercept on the home edge and either the margin rating or the Elo
    log-odds plus the player effects, so the slope on that sum is fitted too.
    """
    first, last = TUNING_SEASONS
    rows = (data.seasons >= first) & (data.seasons <= last) & data.fitted
    won = (data.margin[rows] > 0).astype(float)
    if target == "margin":
        design = np.column_stack([values[rows], data.edge[rows]])
    else:
        design = np.column_stack([data.offset[rows] + values[rows], data.edge[rows]])
    model = LogisticRegression(C=np.inf, fit_intercept=False, tol=1e-10, max_iter=1000)
    probability = model.fit(design, won).predict_proba(design)[:, 1]
    return float(-np.mean(won * np.log(probability) + (1 - won) * np.log(1 - probability)))


def tune(data: Games) -> None:
    """Print the 2002-2015 log loss of every grid point."""
    for target in ("margin", "effects"):
        for half_life in HALF_LIVES:
            for penalty in PENALTIES:
                settings = RapmSettings(half_life=half_life, penalty=penalty)
                loss = tuning_loss(data, ratings(data, settings, target), target)
                print(f"{target:8s} half_life {half_life:4d} penalty {penalty:5d}: {loss:.6f}",
                      flush=True)  # fmt: skip


def main() -> None:
    """Tune on 2002-2015."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", required=True)
    parser.parse_args()
    from src.warehouse.warehouse import connect

    with connect(read_only=True) as connection:
        data = load_games(connection, TUNING_SEASONS[1])
    tune(data)


if __name__ == "__main__":
    main()
