"""Tunnel+ inputs: what a hitter could have confused each pitch with.

In plain words: compares how a pitch looks early with the pitcher's other pitches.

Each pitch is compared with the pitcher's other pitch types to the same batter side, using only
games before its own. Its **early look** is position and velocity
:data:`EARLY_LOOK_SECONDS` after release, with every pitch re-aimed at one target so that where
the pitcher aimed does not enter.

* ``release_gap``: release-point distance to the other types, usage-weighted (ft).
* ``early_gap_nearest`` / ``early_gap_mean``: early-look position distance to the nearest other
  type and usage-weighted over all of them (ft).
* ``confusability``: chance the early look belongs to another type (one Gaussian per type:
  the pitcher's centroid with the league's within-pitcher covariance).
* ``surprise``: how far the pitch ends from where it would have with each other type's
  acceleration, weighted by the chance of that type (ft).

Three history counts go to the screen's **baseline**, not to the tunnel layer:
``type_usage``, ``qualifying_types`` and ``log_history``.

History is the season to date before the game, plus the previous season while a type has fewer
than :data:`HISTORY_FULL_PITCHES` pitches to that side. Games finished on a later day add
nothing. 2016 is left out: its trajectory fit starts at the release point, not at the 50 ft this
module assumes.

Read-only; nothing is written to the warehouse.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.sql_helpers import SqlText
from src.pitch_metrics.candidates.context import FeatureContext, FloatArray, IntArray
from src.pitch_metrics.candidates.quantities import aimed_pitch, plate_time, release_time
from src.pitch_metrics.pitch_plus import ARSENAL_MIN_PITCHES, ARSENAL_MIN_SHARE
from src.warehouse.finished_later import counted_condition

FIRST_SEASON: Final[int] = 2017
LAST_SEASON: Final[int] = 2021
EARLY_LOOK_SECONDS: Final[float] = 0.20
HISTORY_FULL_PITCHES: Final[int] = 30
"""Below this many pitches of a type to a side this season, the previous season is added."""
OFFSET_PRIOR_PITCHES: Final[int] = 20
"""Weight of the league's offset when shrinking a type's offset from the pitcher's centre."""
FOLDS: Final[int] = 5
"""Pitcher folds: a pitcher's fold is ``pitcher id % FOLDS``."""
MIN_COVARIANCE_PITCHES: Final[int] = 500
"""A type with fewer league pitches than this borrows the covariance of all types."""
UNTYPED: Final[tuple[str, ...]] = ("UN", "PO")
CHUNK_ROWS: Final[int] = 500_000

KEY_COLUMNS: Final[tuple[str, ...]] = ("game_pk", "at_bat_number", "pitch_number")
TUNNEL_INPUTS: Final[tuple[str, ...]] = (
    "release_gap",
    "early_gap_nearest",
    "early_gap_mean",
    "confusability",
    "surprise",
)
HISTORY_INPUTS: Final[tuple[str, ...]] = ("type_usage", "qualifying_types", "log_history")
SEQUENCE_INPUTS: Final[tuple[str, ...]] = (
    "same_type",
    "velo_change",
    "pfx_x_change",
    "pfx_z_change",
    "plate_x_change",
    "plate_z_change",
)
"""Numeric differences from the previous pitch; ``prev_pitch_type`` is the categorical one."""

# columns of the per-pitch value matrix that history averages
EARLY: Final[slice] = slice(0, 3)
STATE: Final[slice] = slice(0, 6)
RELEASE: Final[slice] = slice(6, 8)
ACCELERATION: Final[slice] = slice(8, 10)
VALUES: Final[int] = 10


def tunnel_pitch_sql(counted: SqlText) -> SqlText:
    """Every screened season's pitches with the previous pitch's differences, in first-pitch order.

    The previous pitch is the one before it in the same plate appearance from the same
    pitcher, read from the unfiltered pitches. Horizontal movement is mirrored by pitcher hand
    and plate location by batter side, as in the graders.

    Args:
        counted: SQL boolean over ``p.game_pk``: the game may enter a history.
    """
    arm = "(CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END)"
    side = "(CASE WHEN p.stand = 'L' THEN -1.0 ELSE 1.0 END)"
    height = "({0}.plate_z - {0}.sz_bot) / NULLIF({0}.sz_top - {0}.sz_bot, 0)"
    return f"""
        SELECT p.game_pk, p.at_bat_number, p.pitch_number, p.game_year AS season,
               g.game_date AS game_start, {counted} AS counted, p.pitcher, p.pitch_type,
               p.stand, p.p_throws, p.release_speed,
               p.release_pos_x, p.release_pos_y, p.release_pos_z,
               p.vx0, p.vy0, p.vz0, p.ax, p.ay, p.az,
               q.pitch_type AS prev_pitch_type,
               CAST(p.pitch_type = q.pitch_type AS INTEGER) AS same_type,
               p.release_speed - q.release_speed AS velo_change,
               (p.pfx_x - q.pfx_x) * {arm} AS pfx_x_change,
               p.pfx_z - q.pfx_z AS pfx_z_change,
               (p.plate_x - q.plate_x) * {side} AS plate_x_change,
               {height.format("p")} - {height.format("q")} AS plate_z_change
        FROM silver.pitches p
        JOIN silver.games g ON g.game_pk = p.game_pk
        LEFT JOIN silver.pitches q
               ON q.game_pk = p.game_pk AND q.at_bat_number = p.at_bat_number
              AND q.pitch_number = p.pitch_number - 1 AND q.pitcher = p.pitcher
        WHERE p.game_year BETWEEN {FIRST_SEASON} AND {LAST_SEASON}
        ORDER BY g.game_date, p.game_pk, p.at_bat_number, p.pitch_number
    """


def load_tunnel_pitches(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Run :func:`tunnel_pitch_sql` (read-only)."""
    counted = counted_condition(connection, "p.game_pk")
    return connection.execute(tunnel_pitch_sql(counted)).df()


def pitch_values(pitches: pd.DataFrame) -> tuple[FloatArray, FloatArray]:
    """``(values, time_left)``: each pitch's ``(n, VALUES)`` matrix and time from look to plate.

    Columns are the re-aimed early position and velocity, the release point and the
    horizontal and vertical acceleration; ``x`` is mirrored for left-handers.
    """
    context = FeatureContext(pitches)
    aimed = aimed_pitch(context)
    mirror = context.arm_mirror
    release = np.column_stack([context.column(f"release_pos_{axis}") for axis in "xyz"])
    velocity = np.column_stack([aimed[f"v0{axis}"] for axis in "xyz"])
    acceleration = np.column_stack([context.column(f"a{axis}") for axis in "xyz"])
    look = EARLY_LOOK_SECONDS
    values = np.column_stack(
        [
            release + velocity * look + 0.5 * acceleration * look**2,
            velocity + acceleration * look,
            release[:, [0, 2]],
            acceleration[:, [0, 2]],
        ]
    )
    values[:, [0, 3, 6, 8]] *= mirror[:, None]
    time_left = plate_time(context) - release_time(context) - look
    return values, time_left


def _side_type_history(typed: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    """Per (pitcher, side, game, type): the pitch count and value sums before that game.

    A type appears for a game when the pitcher has thrown it to that side this season or the
    last. ``typed`` holds one row per usable pitch in first-pitch order.
    """
    owner = ["pitcher", "stand", "season"]
    sums = ["n", *value_columns]
    counted = typed[sums].mul(typed["counted"].astype(float), axis=0)
    per_game = (
        pd.concat([typed[[*owner, "code", "game_order"]], counted], axis=1)
        .groupby([*owner, "code", "game_order"], sort=False)[sums]
        .sum()
        .reset_index()
    )
    season_totals = per_game.groupby([*owner, "code"], sort=False)[sums].sum().reset_index()
    previous = season_totals.assign(season=season_totals["season"] + 1)
    types = pd.concat([season_totals[[*owner, "code"]], previous[[*owner, "code"]]])
    games = typed[[*owner, "game_order"]].drop_duplicates()
    spine = games.merge(types.drop_duplicates(), on=owner)
    spine = spine.merge(per_game, on=[*owner, "code", "game_order"], how="left")
    spine = spine.sort_values([*owner, "code", "game_order"], ignore_index=True)
    spine[sums] = spine[sums].fillna(0.0)
    running = spine.groupby([*owner, "code"], sort=False)[sums].cumsum() - spine[sums]
    carried = spine[[*owner, "code"]].merge(previous, on=[*owner, "code"], how="left")
    short = (running["n"] < HISTORY_FULL_PITCHES).to_numpy()[:, None]
    running[sums] += np.where(short, carried[sums].fillna(0.0).to_numpy(), 0.0)
    history = pd.concat([spine[[*owner, "code", "game_order"]], running], axis=1)
    return history[history["n"] > 0].reset_index(drop=True)


class LeaguePriors:
    """League offsets and within-pitcher covariances per (fold left out, type, same hand).

    Built from every other fold's pitcher-season-side cells; no outcome enters.
    """

    def __init__(self, typed: pd.DataFrame, values: FloatArray, types: int) -> None:
        """Pool the cells of ``typed`` (one row per pitch) by type and matchup."""
        cell_keys = ["pitcher", "stand", "season", "code"]
        cell = typed.groupby(cell_keys, sort=False).ngroup().to_numpy()
        cells = typed.loc[~pd.Series(cell).duplicated().to_numpy(), [*cell_keys, "same", "fold"]]
        counts = np.bincount(cell).astype("float64")
        means = _group_sums(cell, values, len(counts)) / counts[:, None]
        owner = cells.groupby(["pitcher", "stand", "season"], sort=False).ngroup().to_numpy()
        centres = _group_sums(owner, means * counts[:, None], owner.max() + 1)
        centres /= np.bincount(owner, weights=counts)[:, None]
        residual = values[:, STATE] - means[cell, STATE]
        outer = (residual[:, :, None] * residual[:, None, :]).reshape(len(residual), 36)
        scatter = _group_sums(cell, outer, len(counts))
        shape = (FOLDS, types, 2)
        slot = cells["code"].to_numpy() * 2 + cells["same"].to_numpy()
        offsets = np.zeros((*shape, VALUES))
        covariances = np.zeros((*shape, 6, 6))
        for fold in range(FOLDS):
            keep = cells["fold"].to_numpy() != fold
            weight = np.bincount(slot[keep], weights=counts[keep], minlength=types * 2)
            offset = (means - centres[owner]) * counts[:, None]
            offsets[fold] = (
                _group_sums(slot[keep], offset[keep], types * 2) / np.maximum(weight, 1)[:, None]
            ).reshape(types, 2, VALUES)
            freedom = np.bincount(slot[keep], weights=counts[keep] - 1, minlength=types * 2)
            pooled = _group_sums(slot[keep], scatter[keep], types * 2)
            every = (pooled.reshape(types, 2, 36).sum(axis=0)) / np.maximum(
                freedom.reshape(types, 2).sum(axis=0), 1
            )[:, None]
            covariance = np.where(
                (freedom >= MIN_COVARIANCE_PITCHES)[:, None],
                pooled / np.maximum(freedom, 1)[:, None],
                np.tile(every, (types, 1)),
            )
            covariances[fold] = covariance.reshape(types, 2, 6, 6)
        ridge = np.eye(6) * 1e-3
        self.offsets: FloatArray = offsets
        self.precisions: FloatArray = np.linalg.inv(covariances + ridge).astype("float64")
        self.log_determinants: FloatArray = np.linalg.slogdet(covariances + ridge)[1]


def _group_sums(group: IntArray, values: FloatArray, groups: int) -> FloatArray:
    """``(groups, columns)`` sums of ``values`` rows by ``group``."""
    return np.column_stack(
        [np.bincount(group, weights=column, minlength=groups) for column in values.T]
    )


class TypeCentroids:
    """Every (game group, type) history row's usage, qualification and shrunk centroid."""

    def __init__(
        self, history: pd.DataFrame, value_columns: list[str], priors: LeaguePriors
    ) -> None:
        """Shrink each type's offset from the pitcher's own centre toward the league's."""
        group = history["group"].to_numpy()
        count = history["n"].to_numpy(dtype="float64")
        sums = history[value_columns].to_numpy()
        totals = np.bincount(group, weights=count)
        centre = _group_sums(group, sums, len(totals))[group] / totals[group, None]
        league = priors.offsets[
            tuple(history[name].to_numpy() for name in ("fold", "code", "same"))
        ]
        offset = sums / count[:, None] - centre
        weight = count[:, None]
        shrunk = (weight * offset + OFFSET_PRIOR_PITCHES * league) / (weight + OFFSET_PRIOR_PITCHES)
        self.count: FloatArray = count
        self.share: FloatArray = count / totals[group]
        self.mean: FloatArray = centre + shrunk
        self.qualifies: NDArray[np.bool_] = (count >= ARSENAL_MIN_PITCHES) & (
            self.share >= ARSENAL_MIN_SHARE
        )
        self.qualifying_types: FloatArray = np.bincount(
            group, weights=self.qualifies.astype(float)
        ).astype("float64")
        self.log_history: FloatArray = np.log1p(totals)
        types = priors.offsets.shape[1]
        self.row_of: IntArray = np.full((len(totals), types), -1, dtype="int64")
        self.row_of[group, history["code"].to_numpy()] = np.arange(len(history))


def _compare_with_types(
    centroids: TypeCentroids,
    priors: LeaguePriors,
    pitch: pd.DataFrame,
    values: FloatArray,
    time_left: FloatArray,
) -> pd.DataFrame:
    """The five tunnel inputs and three history counts for a chunk of pitches."""
    group, own = pitch["group"].to_numpy(), pitch["code"].to_numpy()
    fold, same = pitch["fold"].to_numpy(), pitch["same"].to_numpy()
    known = group >= 0
    rows, types = len(pitch), priors.offsets.shape[1]
    history = np.full((rows, types), -1, dtype="int64")
    history[known] = centroids.row_of[group[known]]
    log_density = np.full((rows, types), -np.inf)
    release, early, surprise = (np.full((rows, types), np.nan) for _ in range(3))
    usage = np.full((rows, types), 0.0)
    for code in range(types):
        row = history[:, code]
        here = np.flatnonzero(row >= 0)
        here = here[centroids.qualifies[row[here]]]
        if not len(here):
            continue
        found = row[here]
        mean = centroids.mean[found]
        gap = values[here, :] - mean
        state = np.nan_to_num(gap[:, STATE])
        precision = priors.precisions[fold[here], code, same[here]]
        distance = np.einsum("ni,nij,nj->n", state, precision, state)
        determinant = priors.log_determinants[fold[here], code, same[here]]
        log_density[here, code] = (
            np.log(centroids.count[found]) - 0.5 * determinant - 0.5 * distance
        )
        release[here, code] = np.linalg.norm(gap[:, RELEASE], axis=1)
        early[here, code] = np.linalg.norm(gap[:, EARLY], axis=1)
        surprise[here, code] = (
            0.5 * time_left[here] ** 2 * np.linalg.norm(gap[:, ACCELERATION], axis=1)
        )
        usage[here, code] = centroids.count[found]
    return _summarise(
        centroids, group, own, history, log_density, release, early, surprise, usage,
        np.isfinite(values).all(axis=1) & np.isfinite(time_left),
    )  # fmt: skip


def _summarise(
    centroids: TypeCentroids,
    group: IntArray,
    own: IntArray,
    history: IntArray,
    log_density: FloatArray,
    release: FloatArray,
    early: FloatArray,
    surprise: FloatArray,
    usage: FloatArray,
    tracked: NDArray[np.bool_],
) -> pd.DataFrame:
    """Reduce the per-type arrays to one row per pitch; own type and another must count."""
    rows = np.arange(len(own))
    own_counts = np.isfinite(log_density[rows, own])
    others = usage.copy()
    others[rows, own] = 0.0
    complete = own_counts & (others.sum(axis=1) > 0) & tracked
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = others / others.sum(axis=1, keepdims=True)
        peak = log_density.max(axis=1, keepdims=True)
        density = np.exp(log_density - np.where(np.isfinite(peak), peak, 0.0))
        posterior = density / density.sum(axis=1, keepdims=True)
    other_type = others > 0
    nearest = np.where(other_type, early, np.inf).min(axis=1)
    posterior_others = np.where(other_type, posterior, 0.0)
    inputs = {
        "release_gap": np.where(other_type, weights * release, 0.0).sum(axis=1),
        "early_gap_nearest": nearest,
        "early_gap_mean": np.where(other_type, weights * early, 0.0).sum(axis=1),
        "confusability": posterior_others.sum(axis=1),
        "surprise": np.where(other_type, posterior_others * surprise, 0.0).sum(axis=1),
    }
    frame = pd.DataFrame(
        {name: np.where(complete, value, np.nan) for name, value in inputs.items()}
    )
    known = group >= 0
    own_row = history[rows, own]
    usage_share = np.zeros(len(own))
    usage_share[own_row >= 0] = centroids.share[own_row[own_row >= 0]]
    frame["type_usage"] = usage_share
    for name, per_group in (
        ("qualifying_types", centroids.qualifying_types),
        ("log_history", centroids.log_history),
    ):
        column = np.zeros(len(own))
        column[known] = per_group[group[known]]
        frame[name] = column
    return frame.astype("float32")


def build_tunnel_inputs(pitches: pd.DataFrame) -> pd.DataFrame:
    """Keys, :data:`TUNNEL_INPUTS` and :data:`HISTORY_INPUTS` for every typed pitch.

    Args:
        pitches: Rows shaped like :func:`tunnel_pitch_sql`, in that order.
    """
    values, time_left = pitch_values(pitches)
    typed_mask = (pitches["pitch_type"].notna() & ~pitches["pitch_type"].isin(UNTYPED)).to_numpy()
    typed = pitches.loc[typed_mask, [*KEY_COLUMNS, "season", "pitcher", "stand", "counted"]].copy()
    values, time_left = values[typed_mask], time_left[typed_mask]
    typed["code"], names = pd.factorize(pitches.loc[typed_mask, "pitch_type"], sort=True)
    typed["same"] = (
        pitches.loc[typed_mask, "stand"] == pitches.loc[typed_mask, "p_throws"]
    ).astype("int64")
    typed["fold"] = typed["pitcher"] % FOLDS
    typed["game_order"] = pd.factorize(typed["game_pk"])[0]
    usable = np.isfinite(values).all(axis=1)
    value_columns = [f"v{index}" for index in range(VALUES)]
    measured = typed.loc[usable].assign(n=1.0)
    measured[value_columns] = values[usable]
    priors = LeaguePriors(typed.loc[usable], values[usable], len(names))
    history = _side_type_history(measured, value_columns)
    group_keys = ["pitcher", "stand", "game_order"]
    groups = history[group_keys].drop_duplicates().assign(group=lambda g: np.arange(len(g)))
    history = history.merge(groups, on=group_keys, how="left")
    history["fold"] = history["pitcher"] % FOLDS
    hands = typed[["pitcher", "stand", "same"]].drop_duplicates(["pitcher", "stand"])
    history = history.merge(hands, on=["pitcher", "stand"], how="left")
    centroids = TypeCentroids(history, value_columns, priors)
    group = typed[group_keys].merge(groups, on=group_keys, how="left")["group"]
    typed["group"] = group.fillna(-1).astype("int64").to_numpy()
    chunks = [
        _compare_with_types(
            centroids,
            priors,
            typed.iloc[start : start + CHUNK_ROWS],
            values[start : start + CHUNK_ROWS],
            time_left[start : start + CHUNK_ROWS],
        )
        for start in range(0, len(typed), CHUNK_ROWS)
    ]
    inputs = pd.concat(chunks, ignore_index=True)
    return pd.concat([typed[list(KEY_COLUMNS)].reset_index(drop=True), inputs], axis=1)
