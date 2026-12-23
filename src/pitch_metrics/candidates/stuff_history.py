"""Features 53-63: air and park, and change from the pitcher's own norm.

In plain words: compares a pitch with the pitcher's own usual pitch and with the weather and park.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from src.pitch_metrics.candidates import quantities as q
from src.pitch_metrics.candidates.context import FeatureContext, FloatArray
from src.pitch_metrics.candidates.kinematics import norm

STANDARD_AIR_DENSITY_KG_M3: Final[float] = 1.225
"""Sea-level standard air (ISA, 15 °C): the density movement is normalised to."""
FADE_REFERENCE_PITCHES: Final[int] = 5
"""``velo_fade`` compares with the first this many pitches of the type in the game."""


def air_density(context: FeatureContext) -> FloatArray:
    """53. Pre-game air density at the park (kg/m³). Score at a standard value in a grader."""
    return context.column("air_density_kgm3").copy()


def _standard_air_factor(context: FeatureContext) -> FloatArray:
    factor: FloatArray = STANDARD_AIR_DENSITY_KG_M3 / context.column("air_density_kgm3")
    return factor


def ivb_std_air(context: FeatureContext) -> FloatArray:
    """54. Vertical movement scaled to standard air density (ft)."""
    return context.column("pfx_z") * _standard_air_factor(context)


def hb_std_air(context: FeatureContext) -> FloatArray:
    """55. Mirrored horizontal movement scaled to standard air density (ft)."""
    return q.movement(context)[:, 0] * _standard_air_factor(context)


def air_temp(context: FeatureContext) -> FloatArray:
    """56. Pre-game air temperature (°F). Score at a standard value in a grader."""
    return context.column("air_temp_f_pre").copy()


def elevation(context: FeatureContext) -> FloatArray:
    """57. Park elevation (ft). Score at a standard value in a grader."""
    return context.column("elevation_ft").copy()


def prior_games_mean(context: FeatureContext, values: FloatArray) -> FloatArray:
    """Mean of ``(n, k)`` ``values`` over the pitcher's earlier games, per pitch type.

    Competitive pitches with every value present count. Games run in first-pitch order;
    a game finished on a later day adds nothing (it keeps its own earlier history).
    """
    width = values.shape[1]
    usable = context.competitive & np.isfinite(values).all(axis=1)
    counted = usable & context.pitches["counted"].to_numpy(dtype=bool)
    frame = pd.DataFrame(np.where(counted[:, None], values, 0.0))
    frame["n"] = counted.astype("float64")
    frame["pitcher"] = context.pitcher
    frame["type"] = context.pitch_type.to_numpy()
    frame["game_start"] = context.pitches["game_start"].to_numpy()
    frame["game_pk"] = context.pitches["game_pk"].to_numpy()
    keys = ["pitcher", "type", "game_start", "game_pk"]
    games = frame.groupby(keys, sort=True).sum()
    prior = games.groupby(level=["pitcher", "type"]).cumsum() - games
    means = prior[list(range(width))].div(prior["n"].where(prior["n"] > 0), axis=0)
    joined = frame[keys].join(means, on=keys)
    out: FloatArray = joined[list(range(width))].to_numpy(dtype="float64")
    return out


def _change(context: FeatureContext, values: FloatArray) -> FloatArray:
    return values - prior_games_mean(context, values)


def velo_vs_prior(context: FeatureContext) -> FloatArray:
    """58. Release speed minus his earlier-game mean for the type (mph)."""
    return _change(context, context.column("release_speed")[:, None])[:, 0]


def move_vs_prior(context: FeatureContext) -> FloatArray:
    """59. Movement distance (ft) from his earlier-game mean for the type."""
    delta = _change(context, q.movement(context))
    return norm(delta[:, 0], delta[:, 1])


def spin_vs_prior(context: FeatureContext) -> FloatArray:
    """60. Spin rate minus his earlier-game mean for the type (rpm)."""
    return _change(context, context.column("release_spin_rate")[:, None])[:, 0]


def release_vs_prior(context: FeatureContext) -> FloatArray:
    """61. Release-point distance (ft; side, height, extension) from earlier games, per type."""
    delta = _change(context, q.release_point(context))
    return norm(*delta.T)


def earlier_pitches_mean(
    context: FeatureContext, values: FloatArray, keys: list[str], first: int | None = None
) -> FloatArray:
    """Mean of ``(n, k)`` ``values`` over earlier pitches of the same group in this game.

    Args:
        context: The pitches (already in pitch order).
        values: Quantities to average; competitive rows with every value present count.
        keys: Grouping columns out of ``game_pk``, ``pitcher`` and ``type``.
        first: Only the first this many counted pitches of a group form the reference.
    """
    width = values.shape[1]
    usable = context.competitive & np.isfinite(values).all(axis=1)
    frame = pd.DataFrame(
        {
            "game_pk": context.pitches["game_pk"].to_numpy(),
            "pitcher": context.pitcher,
            "type": context.pitch_type.to_numpy(),
        }
    )[keys]
    number = (
        pd.Series(usable.astype("int64"))
        .groupby([frame[key] for key in keys], dropna=False)
        .cumsum()
    )
    if first is not None:
        usable = usable & (number.to_numpy() <= first)
    counted = pd.DataFrame(np.where(usable[:, None], values, 0.0))
    counted["n"] = usable.astype("float64")
    groups = [frame[key] for key in keys]
    before = counted.groupby(groups, dropna=False).cumsum() - counted
    means = before[list(range(width))].div(before["n"].where(before["n"] > 0), axis=0)
    out: FloatArray = means.to_numpy(dtype="float64")
    return out


def velo_fade(context: FeatureContext) -> FloatArray:
    """62. Speed minus the mean of his first five pitches of the type thrown earlier today."""
    velo = context.column("release_speed")[:, None]
    keys = ["game_pk", "pitcher", "type"]
    reference = earlier_pitches_mean(context, velo, keys, FADE_REFERENCE_PITCHES)
    fade: FloatArray = (velo - reference)[:, 0]
    return np.where(context.pitch_type.notna().to_numpy(), fade, np.nan)


def release_drift(context: FeatureContext) -> FloatArray:
    """63. Release-point distance (ft) from the mean of all his earlier pitches today."""
    release = q.release_point(context)
    delta = release - earlier_pitches_mean(context, release, ["game_pk", "pitcher"])
    return norm(*delta.T)
