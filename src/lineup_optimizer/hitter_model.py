"""The Bayesian hitter model: one hierarchical logistic regression per outcome step.

In plain words: estimates how likely each hitter is to walk, strike out, homer or get a hit
against a given pitcher, trusting players with little history less, and says how sure it is.

For each of :data:`~src.lineup_optimizer.inputs.STEPS`::

    log-odds = season + hand matchup + home + age + hitter + pitcher
               + hitter's own hand gap + pitcher's own hand gap + park

A hitter's hand gap is his difference between left- and right-handed pitchers; a pitcher's, between
left and right batters' boxes. Players, gaps and parks are drawn around zero with a spread per
group (:class:`Spreads`), learned by :func:`learn_spreads`. With ``drift`` a player has a level per season that walks
from the last one; without it, one level for the window.

Given the spreads the posterior is close to Gaussian. :func:`fit_step` finds its mode by Newton's
method and :meth:`StepFit.draw` samples the Gaussian around it (Laplace approximation). Every
prior is a row of a sparse matrix ``R`` with ``R @ beta ~ Normal(0, 1)``, so the precision is
``X'WX + R'R`` and one solve with random right-hand sides is one exact draw.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy import linalg, sparse
from scipy.special import expit, logit

from src.lineup_optimizer.inputs import step_results

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
CELL_KEYS: Final[tuple[str, ...]] = (
    "batter_id", "pitcher_id", "season", "venue_id", "bats_left", "throws_left", "batter_home", "age"
)  # fmt: skip
"""Plate appearances equal on these are one binomial count."""
SWITCH_MIN_SHARE: Final[float] = 0.10
"""Share of plate appearances from each side that makes a switch hitter."""
SEASON_WALK_SD: Final[float] = 0.1
FIXED_SD: Final[float] = 0.5
MEAN_AGE: Final[float] = 28.0
NEWTON_STEPS: Final[int] = 25
NEWTON_TOLERANCE: Final[float] = 1e-5
SOLVE_TOLERANCE: Final[float] = 1e-6
SCALE_SD: Final[float] = 0.5
"""Half-normal prior scale of every spread, on the log-odds scale."""
SPREAD_START: Final[float] = 0.12
SPREAD_UPDATES: Final[int] = 100
SPREAD_TOLERANCE: Final[float] = 5e-4
SPREAD_BOUNDS: Final[tuple[float, float]] = (0.003, 2.0)
HAND_GROUPS: Final[tuple[str, ...]] = ("left", "right", "switch")


class Spreads(BaseModel):
    """Standard deviations, on the log-odds scale, of one step's player and park effects."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    hitter: float
    pitcher: float
    hitter_gap: tuple[float, float, float]
    """The hitter's own hand gap, per :data:`HAND_GROUPS`."""
    pitcher_gap: float
    park: float
    hitter_drift: float = 0.0
    pitcher_drift: float = 0.0
    """Season-to-season change; zero gives one level for the whole window."""


def spreads_from(values: Floats) -> Spreads:
    """:class:`Spreads` from numbers in :meth:`Layout.spread_rows` order."""
    hitter, pitcher, left, right, switch, pitcher_gap, park, *drifts = map(float, values)
    hitter_drift, pitcher_drift = drifts or (0.0, 0.0)
    return Spreads(
        hitter=hitter,
        pitcher=pitcher,
        hitter_gap=(left, right, switch),
        pitcher_gap=pitcher_gap,
        park=park,
        hitter_drift=hitter_drift,
        pitcher_drift=pitcher_drift,
    )


class Levels(NamedTuple):
    """The levels of a player group: one per player, or one per player and season."""

    player: Ints
    season: Ints
    drift: bool

    def starts(self) -> NDArray[np.bool_]:
        """Which levels are a player's first."""
        first: NDArray[np.bool_] = np.r_[True, self.player[1:] != self.player[:-1]]
        return first

    def rows(self, players: Ints, seasons: Ints) -> Ints:
        """Each player's level at the latest fitted season up to ``seasons``; -1 if none."""
        span = 10_000
        keys = self.player * span + (self.season if self.drift else 0)
        wanted = players * span + (seasons if self.drift else 0)
        position = np.searchsorted(keys, wanted, side="right") - 1
        found = (position >= 0) & (self.player[position] == players)
        rows: Ints = np.where(found, position, -1)
        return rows

    def prior(self, first_sd: float, drift_sd: float) -> sparse.csr_matrix:
        """Rows of ``R``: a first level over its spread, later ones as steps from the last."""
        number = np.arange(len(self.player))
        starts = self.starts()
        gap = np.r_[1, np.diff(self.season)]
        scale = 1 / np.where(starts, first_sd, drift_sd * np.sqrt(np.where(starts, 1, gap)))
        later = number[~starts]
        return sparse.csr_matrix(
            (
                np.r_[scale, -scale[later]],
                (np.r_[number, later], np.r_[number, later - 1]),
            ),
            shape=(len(number), len(number)),
        )


def build_levels(players: Ints, seasons: Ints, drift: bool) -> Levels:
    """The sorted distinct players, or player-seasons with ``drift``."""
    pairs = np.unique(np.column_stack([players, seasons if drift else 0 * seasons]), axis=0)
    return Levels(pairs[:, 0], pairs[:, 1], drift)


class Layout(NamedTuple):
    """Which column of the design each season, player and park has."""

    seasons: Ints
    hitters: Levels
    pitchers: Levels
    hitter_gaps: Levels
    pitcher_gaps: Levels
    parks: Levels
    hand_group: Ints
    """Index into :data:`HAND_GROUPS` of each hitter in ``hitter_gaps``."""

    def sizes(self) -> list[int]:
        """Columns per block: seasons, five shared effects, then the five groups."""
        groups = (self.hitters, self.pitchers, self.hitter_gaps, self.pitcher_gaps, self.parks)
        return [len(self.seasons), 5, *(len(group.player) for group in groups)]

    def spread_rows(self) -> list[Ints]:
        """The rows of :meth:`prior` each spread scales, in :func:`spreads_from` order."""
        edges = np.cumsum([0, *self.sizes()])
        hitters, pitchers, gaps, pitcher_gaps, parks = (
            np.arange(edges[block], edges[block + 1]) for block in range(2, 7)
        )
        first, pitcher_first = self.hitters.starts(), self.pitchers.starts()
        if not self.hitters.drift:
            first, pitcher_first = np.ones_like(first), np.ones_like(pitcher_first)
        rows = [hitters[first], pitchers[pitcher_first]]
        rows += [gaps[self.hand_group == group] for group in range(3)] + [pitcher_gaps, parks]
        return [*rows, hitters[~first], pitchers[~pitcher_first]] if self.hitters.drift else rows

    def prior(self, spreads: Spreads) -> sparse.csr_matrix:
        """The prior matrix ``R`` (see the module docstring)."""
        seasons = Levels(np.zeros(len(self.seasons), dtype=np.int64), self.seasons, True)
        gap_sd = np.array(spreads.hitter_gap)[self.hand_group]
        return sparse.block_diag(
            [
                seasons.prior(FIXED_SD, SEASON_WALK_SD),
                sparse.eye(5) / FIXED_SD,
                self.hitters.prior(spreads.hitter, spreads.hitter_drift),
                self.pitchers.prior(spreads.pitcher, spreads.pitcher_drift),
                sparse.diags(1 / gap_sd),
                self.pitcher_gaps.prior(spreads.pitcher_gap, 0.0),
                self.parks.prior(spreads.park, 0.0),
            ],
            format="csr",
        )

    def design(self, cells: pd.DataFrame) -> sparse.csr_matrix:
        """The design matrix of ``cells``. A player or park never fitted gets no column (zero)."""
        batter, pitcher = _ints(cells, "batter_id"), _ints(cells, "pitcher_id")
        season = _ints(cells, "season")
        left, throws_left = cells["bats_left"].to_numpy(bool), cells["throws_left"].to_numpy(bool)
        age = (cells["age"].to_numpy(float) - MEAN_AGE) / 5
        shared = np.column_stack(
            [
                left & throws_left,
                left & ~throws_left,
                ~left & throws_left,
                cells["batter_home"].to_numpy(bool) - 0.5,
                age,
            ]
        ).astype(float)
        latest = np.searchsorted(self.seasons, season, side="right") - 1
        ones = np.ones(len(cells))
        return sparse.hstack(
            [
                _indicator(latest, ones, len(self.seasons)),
                sparse.csr_matrix(shared),
                _indicator(self.hitters.rows(batter, season), ones, len(self.hitters.player)),
                _indicator(self.pitchers.rows(pitcher, season), ones, len(self.pitchers.player)),
                _indicator(
                    self.hitter_gaps.rows(batter, season), throws_left - 0.5, len(self.hand_group)
                ),
                _indicator(
                    self.pitcher_gaps.rows(pitcher, season),
                    left - 0.5,
                    len(self.pitcher_gaps.player),
                ),
                _indicator(
                    self.parks.rows(_ints(cells, "venue_id"), season), ones, len(self.parks.player)
                ),
            ],
            format="csr",
        )


def _ints(frame: pd.DataFrame, column: str) -> Ints:
    values: Ints = frame[column].to_numpy(np.int64)
    return values


def _indicator(columns: Ints, values: Floats, width: int) -> sparse.csr_matrix:
    """One value per row in the given column; nothing where the column is -1."""
    known = np.flatnonzero(columns >= 0)
    return sparse.csr_matrix((values[known], (known, columns[known])), shape=(len(columns), width))


def group_cells(rows: pd.DataFrame) -> pd.DataFrame:
    """Plate appearances counted by :data:`CELL_KEYS`: ``<step>_n`` tries and ``<step>_y`` yeses."""
    counts = {}
    for step, (reached, yes) in step_results(rows["outcome"].to_numpy(np.int64)).items():
        counts[f"{step}_n"] = reached.astype(float)
        counts[f"{step}_y"] = yes.astype(float)
    frame = rows[list(CELL_KEYS)].assign(**counts)
    return frame.groupby(list(CELL_KEYS), sort=True, as_index=False).sum()


def build_layout(cells: pd.DataFrame, drift: bool) -> Layout:
    """The columns needed for ``cells``; hand gaps and parks never drift."""
    season = _ints(cells, "season")
    batter, pitcher = _ints(cells, "batter_id"), _ints(cells, "pitcher_id")
    hitter_gaps = build_levels(batter, season, drift=False)
    tries = cells["free_n"].to_numpy(float)
    codes = np.searchsorted(hitter_gaps.player, batter)
    share = np.bincount(codes, weights=tries * cells["bats_left"]) / np.bincount(codes, tries)
    both = (share >= SWITCH_MIN_SHARE) & (share <= 1 - SWITCH_MIN_SHARE)
    return Layout(
        seasons=np.unique(season),
        hitters=build_levels(batter, season, drift),
        pitchers=build_levels(pitcher, season, drift),
        hitter_gaps=hitter_gaps,
        pitcher_gaps=build_levels(pitcher, season, drift=False),
        parks=build_levels(_ints(cells, "venue_id"), season, drift=False),
        hand_group=np.where(both, 2, np.where(share > 0.5, 0, 1)).astype(np.int64),
    )


def solve(
    design: sparse.csr_matrix, weights: Floats, prior: sparse.csr_matrix, target: Floats
) -> Floats:
    """Solve ``(X'WX + R'R) x = target`` by preconditioned conjugate gradients.

    ``target`` may hold several right-hand sides as columns.
    """
    turned, prior_turned = design.T.tocsr(), prior.T.tocsr()
    diagonal = precision_diagonal(design, weights, prior)[:, None]
    wide = target.reshape(len(target), -1)
    x = np.zeros_like(wide)
    residual = wide.copy()
    scaled = residual / diagonal
    direction = scaled.copy()
    energy = (residual * scaled).sum(axis=0)
    goal = SOLVE_TOLERANCE**2 * np.maximum(energy, 1e-300)
    for _ in range(2000):
        image = turned @ (weights[:, None] * (design @ direction))
        image += prior_turned @ (prior @ direction)
        step = energy / np.maximum((direction * image).sum(axis=0), 1e-300)
        x += step * direction
        residual -= step * image
        scaled = residual / diagonal
        fresh = (residual * scaled).sum(axis=0)
        if (fresh <= goal).all():
            return x.reshape(target.shape)
        direction = scaled + fresh / np.maximum(energy, 1e-300) * direction
        energy = fresh
    raise RuntimeError("the conjugate-gradient solve did not converge")


def precision_diagonal(
    design: sparse.csr_matrix, weights: Floats, prior: sparse.csr_matrix
) -> Floats:
    """The diagonal of ``X'WX + R'R``."""
    diagonal: Floats = np.asarray(design.power(2).T @ weights).ravel()
    total: Floats = diagonal + np.asarray(prior.power(2).sum(axis=0)).ravel()
    return total


class StepFit(NamedTuple):
    """One step's posterior: its mode and what is needed to draw around it."""

    layout: Layout
    spreads: Spreads
    center: float
    mode: Floats
    design: sparse.csr_matrix
    weights: Floats
    prior: sparse.csr_matrix

    def probability(self, cells: pd.DataFrame) -> Floats:
        """The chance of a yes for each of ``cells``, averaged over the coefficients' uncertainty.

        The variance uses only the precision's diagonal (second-order correction of the mode).
        A player without a column contributes his group's average, not its spread.
        """
        design = self.layout.design(cells)
        chance = expit(self.center + design @ self.mode)
        variance = design.power(2) @ (1 / precision_diagonal(self.design, self.weights, self.prior))
        result: Floats = chance + 0.5 * variance * chance * (1 - chance) * (1 - 2 * chance)
        return result

    def draw(self, draws: int, random: np.random.Generator) -> Floats:
        """``draws`` coefficient vectors (columns) from the Gaussian around the mode.

        Pass one generator on from step to step: a fresh one each time would repeat its noise.
        """
        noise = self.design.T @ (
            np.sqrt(self.weights)[:, None] * random.standard_normal((len(self.weights), draws))
        )
        noise += self.prior.T @ random.standard_normal((self.prior.shape[0], draws))
        result: Floats = self.mode[:, None] + solve(self.design, self.weights, self.prior, noise)
        return result

    def draw_odds(self, rows: pd.DataFrame, draws: int, random: np.random.Generator) -> Floats:
        """(draws, rows) log-odds of a few ``rows``, as :meth:`draw` would give but much faster."""
        wanted = self.layout.design(rows)
        spread = wanted @ solve(self.design, self.weights, self.prior, wanted.T.toarray())
        odds: Floats = random.multivariate_normal(
            self.center + wanted @ self.mode, (spread + spread.T) / 2, draws, method="eigh"
        )
        return odds


def fit_step(
    cells: pd.DataFrame, step: str, layout: Layout, spreads: Spreads, start: Floats | None = None
) -> StepFit:
    """The posterior of one step given its spreads.

    Raises:
        RuntimeError: If Newton's method does not settle.
    """
    used = cells[cells[f"{step}_n"] > 0]
    tries, yes = used[f"{step}_n"].to_numpy(float), used[f"{step}_y"].to_numpy(float)
    center = float(logit(yes.sum() / tries.sum()))
    design, prior = layout.design(used), layout.prior(spreads)
    beta = np.zeros(design.shape[1]) if start is None else start.copy()
    for _ in range(NEWTON_STEPS):
        chance = expit(center + design @ beta)
        weights = tries * chance * (1 - chance)
        slope = design.T @ (yes - tries * chance) - prior.T @ (prior @ beta)
        change = solve(design, weights, prior, slope)
        beta += change
        if np.abs(change).max() < NEWTON_TOLERANCE:
            chance = expit(center + design @ beta)
            return StepFit(
                layout, spreads, center, beta, design, tries * chance * (1 - chance), prior
            )
    raise RuntimeError(f"Newton's method did not settle for {step}")


def window(rows: pd.DataFrame, cutoff: pd.Timestamp, years: int) -> pd.DataFrame:
    """The counted plate appearances of the ``years`` before ``cutoff``, its own day excluded."""
    first = cutoff - pd.DateOffset(years=years)
    return rows[(rows["day"] < cutoff) & (rows["day"] >= first) & rows["counted"]]


def fit_all(
    cells: pd.DataFrame, spreads: dict[str, Spreads], drift: bool, steps: Sequence[str]
) -> dict[str, StepFit]:
    """Every step fitted to the same cells."""
    layout = build_layout(cells, drift)
    return {step: fit_step(cells, step, layout, spreads[step]) for step in steps}


def updated_spreads(fit: StepFit, spreads: Floats) -> Floats:
    """One fixed-point step toward the spreads' highest Laplace marginal posterior.

    For a spread ``s`` over ``n`` prior rows ``R`` the slope is zero where
    ``|R mode|^2 = n - trace(R C R') + s^2 / scale^2``, with ``C`` the Laplace covariance; the
    step scales ``s^2`` by the ratio of the two sides (MacKay's update). How the likelihood's
    curvature moves with ``s`` is ignored, as in penalised quasi-likelihood.
    """
    precision = (
        fit.design.T @ fit.design.multiply(fit.weights[:, None]) + fit.prior.T @ fit.prior
    ).toarray()
    factor = linalg.cholesky(precision, lower=True, overwrite_a=True, check_finite=False)
    half = linalg.solve_triangular(
        factor, fit.prior.T.toarray(), lower=True, overwrite_b=True, check_finite=False
    )
    uncertain = (half**2).sum(axis=0)
    size = np.asarray(fit.prior @ fit.mode) ** 2
    rows = fit.layout.spread_rows()
    learned = np.array([len(row) - uncertain[row].sum() for row in rows])
    ratio = np.array([size[row].sum() for row in rows]) / (learned + (spreads / SCALE_SD) ** 2)
    result: Floats = np.clip(spreads * np.sqrt(ratio), *SPREAD_BOUNDS)
    return result


def learn_spreads(cells: pd.DataFrame, step: str, drift: bool) -> Spreads:
    """The spreads with the highest Laplace marginal posterior (see :func:`updated_spreads`).

    Raises:
        RuntimeError: If the updates do not settle.
    """
    layout = build_layout(cells, drift)
    spreads: Floats = np.full(len(layout.spread_rows()), SPREAD_START)
    mode: Floats | None = None
    for _ in range(SPREAD_UPDATES):
        fit = fit_step(cells, step, layout, spreads_from(spreads), mode)
        mode, fresh = fit.mode, updated_spreads(fit, spreads)
        settled = np.abs(fresh - spreads).max() < SPREAD_TOLERANCE
        spreads = fresh
        if settled:
            return spreads_from(spreads)
    raise RuntimeError(f"the spreads of {step} did not settle")
