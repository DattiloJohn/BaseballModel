"""Raw pitch rows and the shared quantities the candidate features are built from.

In plain words: loads the pitches and the basic facts the 100 tested measurements share.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import Final, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.core.sql_helpers import SqlText
from src.pitch_metrics.pitch_plus import (
    DESCRIPTIONS_BY_OUTCOME,
    EXCLUDED_DESCRIPTIONS,
    FASTBALL_TYPES,
    OutcomeClass,
)
from src.statcast.fit_reference import pitches_at_reference_sql
from src.warehouse.finished_later import counted_condition

FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]
IntArray: TypeAlias = NDArray[np.int64]

FOLDS: Final[int] = 5
"""Pitcher folds for cross-fitting: a pitcher's fold is ``pitcher id % FOLDS``."""

NUMERIC_COLUMNS: Final[tuple[str, ...]] = (
    "release_speed",
    "release_spin_rate",
    "release_extension",
    "release_pos_x",
    "release_pos_y",
    "release_pos_z",
    "pfx_x",
    "pfx_z",
    "vx0",
    "vy0",
    "vz0",
    "ax",
    "ay",
    "az",
    "effective_speed",
    "spin_axis",
    "plate_x",
    "plate_z",
    "sz_top",
    "sz_bot",
    "zone",
    "delta_run_exp",
    "estimated_woba_using_speedangle",
    "air_temp_f_pre",
    "air_density_kgm3",
    "elevation_ft",
)
KEY_COLUMNS: Final[tuple[str, ...]] = ("game_pk", "at_bat_number", "pitch_number")


def raw_pitch_sql(counted: SqlText) -> SqlText:
    """Every pitch of ``silver.pitches`` with its start time and game conditions.

    ``vx0/vy0/vz0`` are referenced at 50 ft in every season, as :mod:`.kinematics` assumes.

    Rows come in first-pitch order (``game_start``, ``game_pk``, at-bat, pitch), the order
    the within-pitcher histories rely on.

    Args:
        counted: SQL boolean, true when the game may enter a history.
    """
    return f"""
        SELECT p.game_pk, p.at_bat_number, p.pitch_number, p.game_year AS season,
               g.game_date AS game_start, {counted} AS counted,
               p.pitcher, p.pitch_type, p.description, p.stand, p.p_throws,
               p.balls, p.strikes,
               p.release_speed, p.release_spin_rate, p.release_extension,
               p.release_pos_x, p.release_pos_y, p.release_pos_z, p.pfx_x, p.pfx_z,
               p.vx0, p.vy0, p.vz0, p.ax, p.ay, p.az, p.effective_speed, p.spin_axis,
               p.plate_x, p.plate_z, p.sz_top, p.sz_bot, p.zone,
               p.delta_run_exp, p.estimated_woba_using_speedangle,
               w.air_temp_f_pre, w.air_density_kgm3, b.elevation_ft
        FROM {pitches_at_reference_sql()} p
        JOIN silver.games g ON g.game_pk = p.game_pk
        LEFT JOIN gold.air_weather w ON w.game_pk = p.game_pk
        LEFT JOIN gold.park_ball b ON b.game_pk = p.game_pk
        ORDER BY g.game_date, p.game_pk, p.at_bat_number, p.pitch_number
    """


def load_raw_pitches(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Run :func:`raw_pitch_sql` (read-only)."""
    counted = counted_condition(connection, "p.game_pk")
    return connection.execute(raw_pitch_sql(counted)).df()


class FeatureContext:
    """The raw pitch frame plus cached columns shared between features.

    Args:
        pitches: Rows shaped like :func:`raw_pitch_sql`, in that order.
        n_jobs: Threads for the model-based features.

    Raises:
        ValueError: If a pitch key repeats or the rows are out of first-pitch order.
    """

    def __init__(self, pitches: pd.DataFrame, n_jobs: int = 4) -> None:
        """Validate the frame's keys and order."""
        if pitches.duplicated(list(KEY_COLUMNS)).any():
            raise ValueError("pitch keys must be unique")
        order = ["game_start", *KEY_COLUMNS]
        sorted_index = pitches.sort_values(order, kind="stable").index
        if not sorted_index.equals(pitches.index):
            raise ValueError(f"pitches must be sorted by {order}")
        self.pitches = pitches
        self.n_jobs = n_jobs
        self._cache: dict[str, FloatArray] = {}

    def __len__(self) -> int:
        """Number of pitches."""
        return len(self.pitches)

    def column(self, name: str) -> FloatArray:
        """A raw numeric column as floats, missing values as ``NaN``."""
        if name not in self._cache:
            self._cache[name] = self.pitches[name].to_numpy(dtype="float64", na_value=np.nan)
        return self._cache[name]

    def cached(self, name: str, compute: Callable[[], FloatArray]) -> FloatArray:
        """``compute()`` once per ``name``."""
        if name not in self._cache:
            self._cache[name] = compute()
        return self._cache[name]

    @cached_property
    def season(self) -> NDArray[np.int64]:
        """Each pitch's season."""
        return self.pitches["season"].to_numpy(dtype="int64")

    @cached_property
    def pitcher(self) -> NDArray[np.int64]:
        """Each pitch's pitcher id."""
        return self.pitches["pitcher"].to_numpy(dtype="int64")

    @cached_property
    def pitch_type(self) -> pd.Series[str]:
        """Pitch type (missing where Statcast has none)."""
        return self.pitches["pitch_type"].astype("object")

    @cached_property
    def description(self) -> pd.Series[str]:
        """Statcast pitch description."""
        return self.pitches["description"].astype("object")

    @cached_property
    def throws(self) -> pd.Series[str]:
        """Pitcher hand, ``L`` or ``R``."""
        return self.pitches["p_throws"].astype("object")

    @cached_property
    def stand(self) -> pd.Series[str]:
        """Batter side, ``L`` or ``R``."""
        return self.pitches["stand"].astype("object")

    @cached_property
    def arm_mirror(self) -> FloatArray:
        """-1 for left-handed pitchers, else 1: mirrors horizontal pitch physics."""
        return np.where(self.throws.to_numpy() == "L", -1.0, 1.0)

    @cached_property
    def batter_mirror(self) -> FloatArray:
        """-1 for left-handed batters, else 1: after mirroring, negative x is inside."""
        return np.where(self.stand.to_numpy() == "L", -1.0, 1.0)

    @cached_property
    def same_hand(self) -> FloatArray:
        """1 when batter and pitcher are on the same side."""
        same: FloatArray = (self.stand.to_numpy() == self.throws.to_numpy()).astype("float64")
        return same

    @cached_property
    def competitive(self) -> BoolArray:
        """Typed pitches that are not bunts or pitchouts (the graders' population)."""
        excluded = self.description.isin(EXCLUDED_DESCRIPTIONS)
        keep: BoolArray = (~excluded & self.pitch_type.notna()).to_numpy(dtype=bool)
        return keep

    @cached_property
    def fastball(self) -> BoolArray:
        """Competitive four-seamers, sinkers and cutters."""
        typed: BoolArray = self.pitch_type.isin(FASTBALL_TYPES).to_numpy(dtype=bool)
        keep: BoolArray = np.logical_and(self.competitive, typed)
        return keep

    @cached_property
    def training(self) -> BoolArray:
        """Competitive pitches of the seasons league references may learn from."""
        keep: BoolArray = np.logical_and(
            self.competitive, self.season <= GRADER_LAST_TRAINING_SEASON
        )
        return keep

    @cached_property
    def fold(self) -> NDArray[np.int64]:
        """Each pitch's cross-fitting fold."""
        return self.pitcher % FOLDS

    def outcome(self, name: OutcomeClass) -> BoolArray:
        """Pitches whose description belongs to a grader outcome class."""
        member: BoolArray = self.description.isin(DESCRIPTIONS_BY_OUTCOME[name]).to_numpy(
            dtype=bool
        )
        return member
