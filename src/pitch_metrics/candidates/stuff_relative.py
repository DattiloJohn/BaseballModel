"""Features 40-52 and 64-66: a pitch against the pitcher's own pitches in the same start.

In plain words: compares a pitch with the pitcher's other pitches that day.

References use the whole start, which is complete history once the lag-1 rolling tables
read the grade. They never use another game.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from src.pitch_metrics.candidates import quantities as q
from src.pitch_metrics.candidates import stuff_shape as shape
from src.pitch_metrics.candidates.context import BoolArray, FeatureContext, FloatArray
from src.pitch_metrics.candidates.kinematics import norm, wrap_degrees
from src.pitch_metrics.pitch_plus import FASTBALL_TYPES

GAME_KEYS: Final[list[str]] = ["game_pk", "pitcher"]


def _game_frame(context: FeatureContext, values: FloatArray) -> pd.DataFrame:
    frame = pd.DataFrame(values.reshape(len(context), -1))
    frame["game_pk"] = context.pitches["game_pk"].to_numpy()
    frame["pitcher"] = context.pitcher
    return frame


def fastball_mean(context: FeatureContext, values: FloatArray) -> FloatArray:
    """Mean of ``values`` over this pitcher's fastballs in this game, one per pitch."""
    frame = _game_frame(context, values)
    means = frame[context.fastball].groupby(GAME_KEYS).mean()
    joined = frame[GAME_KEYS].join(means, on=GAME_KEYS)
    out: FloatArray = joined.drop(columns=GAME_KEYS).to_numpy(dtype="float64")
    return out[:, 0] if values.ndim == 1 else out


def _minus_fastball(context: FeatureContext, values: FloatArray) -> FloatArray:
    return values - fastball_mean(context, values)


def ax_diff_fb(context: FeatureContext) -> FloatArray:
    """40. Mirrored horizontal acceleration minus the start's fastball mean (ft/s²)."""
    return _minus_fastball(context, shape.ax_adj(context))


def az_diff_fb(context: FeatureContext) -> FloatArray:
    """41. Vertical acceleration minus the start's fastball mean (ft/s²)."""
    return _minus_fastball(context, context.column("az"))


def spin_diff_fb(context: FeatureContext) -> FloatArray:
    """42. Spin rate minus the start's fastball mean (rpm)."""
    return _minus_fastball(context, context.column("release_spin_rate"))


def axis_diff_fb(context: FeatureContext) -> FloatArray:
    """43. Movement-implied axis minus the fastballs' circular mean axis (±180 degrees)."""
    axis = q.movement_axis_degrees(context)
    radians = np.radians(axis)
    sine = fastball_mean(context, np.sin(radians))
    cosine = fastball_mean(context, np.cos(radians))
    return wrap_degrees(axis - np.degrees(np.arctan2(sine, cosine)))


def _movement_distance(moves: FloatArray, reference: FloatArray) -> FloatArray:
    delta = moves - reference
    return norm(delta[:, 0], delta[:, 1])


def move_dist_fb(context: FeatureContext) -> FloatArray:
    """44. Movement distance (ft) from the start's mean fastball movement."""
    moves = q.movement(context)
    return _movement_distance(moves, fastball_mean(context, moves))


def velo_ratio_fb(context: FeatureContext) -> FloatArray:
    """45. Release speed over the start's mean fastball speed."""
    velo = context.column("release_speed")
    ratio: FloatArray = velo / fastball_mean(context, velo)
    return ratio


def time_diff_fb(context: FeatureContext) -> FloatArray:
    """46. Flight time minus the start's mean fastball flight time (s)."""
    return _minus_fastball(context, shape.flight_time(context))


def vaa_diff_fb(context: FeatureContext) -> FloatArray:
    """47. Standard-target approach angle minus the start's fastball mean (degrees)."""
    return _minus_fastball(context, shape.vaa_std(context))


def rel_x_diff_fb(context: FeatureContext) -> FloatArray:
    """48. Mirrored release side minus the start's fastball mean (ft)."""
    return _minus_fastball(context, q.release_point(context)[:, 0])


def rel_z_diff_fb(context: FeatureContext) -> FloatArray:
    """49. Release height minus the start's fastball mean (ft)."""
    return _minus_fastball(context, q.release_point(context)[:, 1])


def ext_diff_fb(context: FeatureContext) -> FloatArray:
    """50. Extension minus the start's fastball mean (ft)."""
    return _minus_fastball(context, q.release_point(context)[:, 2])


def primary_fastball_mean(context: FeatureContext, values: FloatArray) -> FloatArray:
    """Mean of ``values`` over the start's most-thrown fastball type.

    Ties go to the earlier of ``FASTBALL_TYPES`` (four-seam, sinker, cutter).
    """
    frame = _game_frame(context, values)
    frame["type"] = context.pitch_type.to_numpy()
    fastballs = frame[context.fastball]
    counts = fastballs.groupby([*GAME_KEYS, "type"]).size().rename("n").reset_index()
    rank = {name: position for position, name in enumerate(FASTBALL_TYPES)}
    counts["rank"] = counts["type"].map(rank)
    ordered = counts.sort_values([*GAME_KEYS, "n", "rank"], ascending=[True, True, False, True])
    primary = ordered.drop_duplicates(GAME_KEYS)[[*GAME_KEYS, "type"]]
    chosen = fastballs.merge(primary, on=[*GAME_KEYS, "type"])
    means = chosen.drop(columns="type").groupby(GAME_KEYS).mean()
    joined = frame[GAME_KEYS].join(means, on=GAME_KEYS)
    out: FloatArray = joined.drop(columns=GAME_KEYS).to_numpy(dtype="float64")
    return out[:, 0] if values.ndim == 1 else out


def velo_diff_primary(context: FeatureContext) -> FloatArray:
    """51. Release speed minus the primary fastball's mean in the start (mph)."""
    velo = context.column("release_speed")
    return velo - primary_fastball_mean(context, velo)


def move_diff_primary(context: FeatureContext) -> FloatArray:
    """52. Movement distance (ft) from the primary fastball's mean movement."""
    moves = q.movement(context)
    return _movement_distance(moves, primary_fastball_mean(context, moves))


def _type_centroids(context: FeatureContext) -> pd.DataFrame:
    """Per (game, pitcher, type): competitive pitch count and mean movement and speed."""
    moves = q.movement(context)
    frame = pd.DataFrame(
        {
            "game_pk": context.pitches["game_pk"].to_numpy(),
            "pitcher": context.pitcher,
            "type": context.pitch_type.to_numpy(),
            "x": moves[:, 0],
            "z": moves[:, 1],
            "velo": context.column("release_speed"),
        }
    )
    usable: BoolArray = context.competitive & np.isfinite(moves).all(axis=1)
    grouped = frame[usable].groupby([*GAME_KEYS, "type"])
    centroids = grouped[["x", "z", "velo"]].mean()
    centroids["n"] = grouped.size()
    return centroids.reset_index()


def _type_pairs(context: FeatureContext) -> pd.DataFrame:
    """Every (own type, other type) pair of a start, with their movement distance."""
    centroids = _type_centroids(context)
    pairs = centroids.merge(centroids, on=GAME_KEYS, suffixes=("", "_other"))
    pairs = pairs[pairs["type"] != pairs["type_other"]].copy()
    pairs["gap"] = np.hypot(pairs["x"] - pairs["x_other"], pairs["z"] - pairs["z_other"])
    return pairs


def _per_pitch(context: FeatureContext, by_type: pd.Series[float]) -> FloatArray:
    keys = pd.DataFrame(
        {
            "game_pk": context.pitches["game_pk"].to_numpy(),
            "pitcher": context.pitcher,
            "type": context.pitch_type.to_numpy(),
        }
    )
    joined = keys.join(by_type.rename("value"), on=[*GAME_KEYS, "type"])
    out: FloatArray = joined["value"].to_numpy(dtype="float64")
    return out


def shape_surprise(context: FeatureContext) -> FloatArray:
    """64. This pitch's usage-weighted movement distance (ft) to his *other* types today."""
    moves = q.movement(context)
    keys = pd.DataFrame(
        {
            "row": np.arange(len(context)),
            "game_pk": context.pitches["game_pk"].to_numpy(),
            "pitcher": context.pitcher,
            "type": context.pitch_type.to_numpy(),
            "px": moves[:, 0],
            "pz": moves[:, 1],
        }
    ).dropna(subset=["type", "px", "pz"])
    others = keys.merge(_type_centroids(context), on=GAME_KEYS, suffixes=("", "_other"))
    others = others[others["type"] != others["type_other"]].copy()
    others["weighted"] = others["n"] * np.hypot(
        others["px"] - others["x"], others["pz"] - others["z"]
    )
    totals = others.groupby("row")[["weighted", "n"]].sum()
    out = np.full(len(context), np.nan)
    out[totals.index.to_numpy()] = (totals["weighted"] / totals["n"]).to_numpy()
    return out


def velo_gap_nearest(context: FeatureContext) -> FloatArray:
    """65. His type's mean speed minus that of the movement-nearest other type today (mph).

    Ties in movement distance go to the alphabetically first type.
    """
    pairs = _type_pairs(context).sort_values([*GAME_KEYS, "type", "gap", "type_other"])
    nearest = pairs.drop_duplicates([*GAME_KEYS, "type"]).set_index([*GAME_KEYS, "type"])
    return _per_pitch(context, nearest["velo"] - nearest["velo_other"])


def commit_gap_fb(context: FeatureContext) -> FloatArray:
    """66. Distance (ft) at the commit point from his mean fastball, both re-aimed.

    Every pitch and every fastball of the start is aimed at the standard target; the
    fastball position is the mean of the re-aimed fastball positions.
    """
    x, z = q.aimed_commit_position(context)
    positions = np.column_stack([x, z])
    delta = positions - fastball_mean(context, positions)
    return norm(delta[:, 0], delta[:, 1])
