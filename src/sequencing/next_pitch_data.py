"""The next-pitch dataset: one row per pitch, only what is known before it is thrown.

In plain words: builds the table the next-pitch model learns from.

Columns are grouped into **blocks** so a feature family can be switched off and tested
(:data:`FEATURE_BLOCKS`). Every column is available at the moment of prediction:

* ``situation``: count, outs, inning, bases, score, batter side, pitcher hand, times through;
* ``sequence``: the earlier pitches of the plate appearance (classes, results, speed, location,
  shape, the change between the last two) and counts of fastballs, breaking balls and offspeed
  pitches so far;
* ``game``: the pitcher's mix so far today (shares of the earlier pitches of the game);
* ``pitcher_prior``: his empirical-Bayes mix over his previous 40 games, by batter side, count
  group and previous pitch (:mod:`src.sequencing.priors`);
* ``batter_prior``: what the batter has been thrown and how he handled it, over his previous
  100 games;
* ``tunnel``: the previous pitch's separation from the one before it (release, commit point,
  plate, late break, ratio). Offered as a candidate; the earlier gate found no gain (README).

``cur_*``, ``out_*`` and ``target_*`` columns are never features: :func:`require_pre_pitch`
refuses them. The target is ``y``, the class code of the pitch (rows with an unknown pitch type
are dropped).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import duckdb
import numpy as np
import pandas as pd

from src.sequencing.features import create_pitch_transition_features
from src.sequencing.pitch_types import PITCH_CLASSES
from src.sequencing.priors import (
    LeagueRates,
    PriorSettings,
    batter_seen_features,
    league_rates_sql,
    pitcher_mix_features,
    previous_season_rates,
)
from src.sequencing.sequence_table import TABLE as SEQUENCE_TABLE
from src.sequencing.tunneling import GEOMETRY_COLUMNS, attach_pair_geometry, load_pair_geometry

LOWER: Final[tuple[str, ...]] = tuple(name.lower() for name in PITCH_CLASSES)
KEY_COLUMNS: Final[tuple[str, ...]] = (
    "game_pk", "at_bat_number", "pitch_number", "pitcher", "batter", "season", "game_start",
)  # fmt: skip
FORBIDDEN_PREFIXES: Final[tuple[str, ...]] = ("cur_", "out_", "target_")
SEQUENCE_SQL_COLUMNS: Final[tuple[str, ...]] = (
    *KEY_COLUMNS, "stand", "p_throws", "balls", "strikes", "count_group", "outs", "inning",
    "top_half", "bases", "score_diff", "times_through", "pitch_in_seq",
    "prev1_class", "prev2_class", "prev3_class", "prev4_class",
    "prev1_result", "prev2_result", "prev3_result", "prev4_result",
    "prev1_speed", "prev2_speed", "prev1_plate_x", "prev2_plate_x", "prev1_plate_z",
    "prev2_plate_z", "prev1_zone", "prev1_pfx_x", "prev1_pfx_z", "prev1_spin",
    "seq_pitches", "seq_fastball", "seq_breaking", "seq_offspeed", "seq_distinct",
    "game_pitches", *[f"game_{name}" for name in LOWER], "cur_class",
)  # fmt: skip
RESULT_CODES: Final[dict[str, int]] = {
    "ball": 0, "called_strike": 1, "whiff": 2, "foul": 3, "in_play": 4,
}  # fmt: skip
SIDE_CODES: Final[dict[str, int]] = {"L": 0, "R": 1}

FEATURE_BLOCKS: Final[dict[str, tuple[str, ...]]] = {
    "situation": (
        "balls", "strikes", "count_code", "outs", "inning", "top_half", "bases", "score_diff",
        "times_through", "stand_code", "hand_code", "same_hand",
    ),
    "sequence": (
        "pitch_in_seq", "prev1_code", "prev2_code", "prev3_code", "prev4_code",
        "prev1_result_code", "prev2_result_code", "prev3_result_code", "prev4_result_code",
        "prev1_speed", "prev2_speed", "change_speed", "prev1_plate_x", "prev1_plate_z",
        "prev2_plate_x", "prev2_plate_z", "change_plate_x", "change_plate_z", "prev1_zone",
        "prev1_pfx_x", "prev1_pfx_z", "prev1_spin", "repeat_prev", "seq_fastball",
        "seq_breaking", "seq_offspeed", "seq_distinct",
    ),
    "game": ("game_pitches", *[f"game_share_{name}" for name in LOWER]),
    "pitcher_prior": (
        *[f"pm_{label}_{name}" for label in ("all", "side", "group", "trans") for name in LOWER],
        *[f"pm_n_{name}" for name in LOWER], "pm_prior_pitches", "pm_prior_games",
    ),
    "batter_prior": (
        *[f"bs_{label}_{name}" for label in ("seen", "whiff") for name in LOWER],
        "bs_prior_pitches",
    ),
    "tunnel": tuple(f"prev1_{column}" for column in GEOMETRY_COLUMNS),
}  # fmt: skip
CATEGORICAL: Final[tuple[str, ...]] = (
    "prev1_code", "prev2_code", "prev3_code", "prev4_code", "prev1_result_code",
    "prev2_result_code", "prev3_result_code", "prev4_result_code",
)  # fmt: skip
DEFAULT_BLOCKS: Final[tuple[str, ...]] = (
    "situation", "sequence", "game", "pitcher_prior", "batter_prior",
)  # fmt: skip


def feature_columns(blocks: Sequence[str] = DEFAULT_BLOCKS) -> list[str]:
    """The columns of the named blocks, in block order."""
    columns = [column for block in blocks for column in FEATURE_BLOCKS[block]]
    require_pre_pitch(columns)
    return columns


def require_pre_pitch(columns: Sequence[str]) -> None:
    """Raise if any column describes the pitch itself or the finished plate appearance."""
    bad = [name for name in columns if name.startswith(FORBIDDEN_PREFIXES) or name == "y"]
    if bad:
        raise ValueError(f"not known before the pitch: {bad}")


def load_league_rates(connection: duckdb.DuckDBPyConnection) -> dict[int, LeagueRates]:
    """Each season's prior league rates (the season before's; the first season uses its own)."""
    return previous_season_rates(connection.execute(league_rates_sql()).df())


def _season_frame(season: int, connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    columns = ", ".join(SEQUENCE_SQL_COLUMNS)
    return connection.execute(
        f"SELECT {columns} FROM {SEQUENCE_TABLE} WHERE season = {int(season)} "
        "ORDER BY game_start, game_pk, at_bat_number, pitch_number"
    ).df()


def _prior_frame(table: str, season: int, connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return connection.execute(
        f"SELECT * EXCLUDE (game_start, season) FROM {table} WHERE season = {int(season)}"
    ).df()


def _add_codes(frame: pd.DataFrame) -> pd.DataFrame:
    """Integer codes for sides, hands and results, and the lagged-pair geometry."""
    out = create_pitch_transition_features(frame)
    out["stand_code"] = out["stand"].map(SIDE_CODES).astype("float32")
    out["hand_code"] = out["p_throws"].map(SIDE_CODES).astype("float32")
    out["same_hand"] = (out["stand"] == out["p_throws"]).astype("int8")
    for lag in (1, 2, 3, 4):
        out[f"prev{lag}_result_code"] = (
            out[f"prev{lag}_result"].map(RESULT_CODES).fillna(-1).astype("int8")
        )
    for name in LOWER:
        out[f"game_share_{name}"] = np.where(
            out["game_pitches"] > 0, out[f"game_{name}"] / out["game_pitches"].clip(lower=1), np.nan
        ).astype("float32")
    out["y"] = out["cur_code"].astype("int8")
    return out


def _add_tunnel(
    frame: pd.DataFrame, season: int, connection: duckdb.DuckDBPyConnection
) -> pd.DataFrame:
    """The previous pitch's geometry against the one before it (known before this pitch)."""
    geometry = load_pair_geometry((season,), connection)
    joined = attach_pair_geometry(frame[list(KEY_COLUMNS[:5])], geometry)
    keys = ["game_pk", "at_bat_number", "pitcher", "batter"]
    for column in GEOMETRY_COLUMNS:
        frame[f"prev1_{column}"] = joined.groupby(keys)[column].shift(1).to_numpy("float32")
    return frame


def load_season_matrix(
    season: int,
    connection: duckdb.DuckDBPyConnection,
    league: dict[int, LeagueRates],
    blocks: Sequence[str] = DEFAULT_BLOCKS,
    sample_rows: int | None = None,
    seed: int = 0,
    settings: PriorSettings | None = None,
) -> pd.DataFrame:
    """One season's feature matrix with keys, ``y``, and the columns of ``blocks``.

    Args:
        season: The season.
        connection: Open warehouse connection.
        league: :func:`load_league_rates`.
        blocks: Feature blocks to build (``tunnel`` is built only when asked for).
        sample_rows: Keep a random sample of this many rows (``None``: every row).
        seed: Sampling seed.
        settings: Prior strengths.
    """
    frame = _add_codes(_season_frame(season, connection))
    if "tunnel" in blocks:
        # Before the filters: the shift needs the whole sequence in order.
        frame = _add_tunnel(frame, season, connection)
    frame = frame[frame["cur_class"].notna()].reset_index(drop=True)
    if sample_rows is not None and sample_rows < len(frame):
        frame = frame.sample(sample_rows, random_state=seed).sort_index().reset_index(drop=True)
    parts = [frame]
    if "pitcher_prior" in blocks:
        prior = _prior_frame("gold.pitcher_pitch_mix_prior", season, connection)
        parts.append(pitcher_mix_features(frame, prior, league, settings))
    if "batter_prior" in blocks:
        prior = _prior_frame("gold.batter_pitch_seen_prior", season, connection)
        parts.append(batter_seen_features(frame, prior, league, settings))
    out = pd.concat(parts, axis=1)
    wanted = [
        *KEY_COLUMNS,
        "y",
        "count_group",
        "prev1_class",
        "cur_class",
        *feature_columns(blocks),
    ]
    present = [column for column in dict.fromkeys(wanted) if column in out.columns]
    return out[present]
