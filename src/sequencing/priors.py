"""Empirical-Bayes pitch-mix priors from the trailing counts of ``pitcher_history``.

In plain words: gives a sensible starting guess for pitchers we have seen little of.

The history tables hold counts over a pitcher's previous games. This module turns them into the
probabilities a model (and the *rolling* baselines) read, shrinking each narrow count toward the
wider one above it, exactly as :mod:`src.sequencing.estimators` does for fitted counts:

    pitcher mix        league mix of the previous season  --(k pseudo-pitches)-->  all
    batter-side mix    the pitcher's whole mix                                  -->  vs L / vs R
    count-group mix    the pitcher's mix against that batter side               -->  by count group
    transition mix     the count-group mix                                      -->  after the last pitch

so a pitcher without history gets the league mix and one with 3,000 pitches nearly his own.
The league mix is the **previous season's** (the first season uses its own; 2016 is history, never
a test season), so a season's prior never uses that season's league.

Batter priors work the same way: the share of each class the batter has been thrown, and his
whiff-per-swing against each class, both shrunk toward the league.

Everything is vectorised over rows and processed in chunks: the count blocks are
``rows x contexts x classes``.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.analysis.analytics_schemas import Column
from src.sequencing.estimators import Probabilities
from src.sequencing.pitch_types import COUNT_GROUPS, PITCH_CLASSES

N_CLASSES: Final[int] = len(PITCH_CLASSES)
LOWER: Final[tuple[str, ...]] = tuple(name.lower() for name in PITCH_CLASSES)
SIDES: Final[tuple[str, ...]] = ("L", "R")
CHUNK_ROWS: Final[int] = 200_000


class PriorSettings(BaseModel):
    """Pseudo-pitches each level lends its group (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    pitcher_strength: float = 100.0
    """A pitcher's whole mix against the league's: 100 pitches weigh as much as the league."""
    context_strength: float = 50.0
    """A side, count group or transition against its parent."""
    batter_strength: float = 150.0
    """A batter's pitches seen against the league's."""
    batter_swing_strength: float = 50.0
    """A batter's swings against a class, for his whiff rate against the league's."""


class LeagueRates(NamedTuple):
    """One season's league class shares and whiff-per-swing by class (arrays over the classes)."""

    share: Probabilities
    whiff_per_swing: Probabilities


def league_rates_sql() -> str:
    """SQL: per season and class, pitches, swings and whiffs (read from the sequence table)."""
    return """SELECT season, cur_class AS pitch_class, count(*) AS pitches,
                     sum(cur_swing) AS swings, sum(cur_whiff) AS whiffs
              FROM gold.pitch_sequence WHERE cur_class IS NOT NULL
              GROUP BY season, cur_class"""


def previous_season_rates(table: pd.DataFrame) -> dict[int, LeagueRates]:
    """Each season's *prior*: the league rates of the season before (the first uses itself)."""
    seasons = sorted(int(season) for season in table["season"].unique())
    own: dict[int, LeagueRates] = {}
    for season in seasons:
        frame = table[table["season"] == season].set_index("pitch_class")
        frame = frame.reindex(list(PITCH_CLASSES)).fillna(0.0)
        pitches = frame["pitches"].to_numpy(dtype=np.float64)
        swings = frame["swings"].to_numpy(dtype=np.float64)
        whiffs = frame["whiffs"].to_numpy(dtype=np.float64)
        own[season] = LeagueRates(
            share=(pitches + 1.0) / (pitches.sum() + N_CLASSES),
            whiff_per_swing=(whiffs + 1.0) / (swings + 4.0),
        )
    return {season: own[seasons[max(index - 1, 0)]] for index, season in enumerate(seasons)}


def _shrink(counts: NDArray[np.float32], parent: Probabilities, strength: float) -> Probabilities:
    """``(counts + strength * parent) / (sum + strength)`` along the class axis."""
    size = counts.sum(axis=-1, keepdims=True)
    shrunk: Probabilities = (counts + strength * parent) / (size + strength)
    return shrunk


def _block(frame: pd.DataFrame, template: str, keys: tuple[str, ...]) -> NDArray[np.float32]:
    """The counts of every key and class as ``rows x keys x classes`` (``template`` formats)."""
    names = [template.format(key=key, name=name) for key in keys for name in LOWER]
    values = frame[names].to_numpy(dtype=np.float32)
    return values.reshape(len(frame), len(keys), N_CLASSES)


def _pick(block: NDArray[np.float32], position: NDArray[np.int64]) -> NDArray[np.float32]:
    """Row ``i``'s counts at context ``position[i]``; a negative position gives zeros."""
    rows = np.arange(len(block))
    chosen: NDArray[np.float32] = block[rows, np.maximum(position, 0)]
    chosen[position < 0] = 0.0
    return chosen


def _positions(values: Column, keys: tuple[str, ...]) -> NDArray[np.int64]:
    """Index of each value in ``keys`` (-1 when absent)."""
    lookup = {key: index for index, key in enumerate(keys)}
    return values.map(lookup).fillna(-1).to_numpy(dtype=np.int64)


def pitcher_mix_features(
    rows: pd.DataFrame,
    pitcher_prior: pd.DataFrame,
    league: dict[int, LeagueRates],
    settings: PriorSettings | None = None,
) -> pd.DataFrame:
    """The four shrunk pitch-mix distributions and the history size for each row.

    Args:
        rows: Pitches with ``pitcher``, ``game_pk``, ``season``, ``count_group``, ``stand``
            and ``prev1_code`` (see :func:`src.sequencing.features.create_pitch_transition_features`).
        pitcher_prior: Rows of ``gold.pitcher_pitch_mix_prior`` for the same games.
        league: :func:`previous_season_rates` output.
        settings: Shrinkage strengths.

    Returns:
        Columns ``pm_all_*``, ``pm_side_*``, ``pm_group_*`` and ``pm_trans_*`` (one per class),
        ``pm_n_*`` (his raw pitch counts by class), ``pm_prior_pitches`` and ``pm_prior_games``, aligned with ``rows``.
    """
    use = settings or PriorSettings()
    parts = [
        _pitcher_chunk(rows.iloc[start : start + CHUNK_ROWS], pitcher_prior, league, use)
        for start in range(0, len(rows), CHUNK_ROWS)
    ]
    return pd.concat(parts) if parts else pd.DataFrame(index=rows.index)


def _pitcher_chunk(
    rows: pd.DataFrame,
    pitcher_prior: pd.DataFrame,
    league: dict[int, LeagueRates],
    settings: PriorSettings,
) -> pd.DataFrame:
    keys = rows[["pitcher", "game_pk"]]
    joined = keys.merge(pitcher_prior, on=["pitcher", "game_pk"], how="left").fillna(0.0)
    base = np.vstack([league[int(season)].share for season in rows["season"].to_numpy()])
    overall = _block(joined, "n_{key}_{name}", ("all",))[:, 0]
    p_all = _shrink(overall, base, settings.pitcher_strength)
    sides = _pick(
        _block(joined, "n_{key}_{name}", tuple(side.lower() for side in SIDES)),
        _positions(rows["stand"].str.lower(), tuple(side.lower() for side in SIDES)),
    )
    p_side = _shrink(sides, p_all, settings.context_strength)
    groups = _pick(
        _block(joined, "n_{key}_{name}", COUNT_GROUPS),
        _positions(rows["count_group"], COUNT_GROUPS),
    )
    p_group = _shrink(groups, p_side, settings.context_strength)
    transition_names = [f"n_from_{previous}_to_{name}" for previous in LOWER for name in LOWER]
    block = joined[transition_names].to_numpy(dtype=np.float32).reshape(len(rows), N_CLASSES, -1)
    transitions = _pick(block, rows["prev1_code"].to_numpy(dtype=np.int64))
    p_trans = _shrink(transitions, p_group, settings.context_strength)
    out = pd.DataFrame(index=rows.index)
    for label, values in (("all", p_all), ("side", p_side), ("group", p_group), ("trans", p_trans)):
        for position, name in enumerate(LOWER):
            out[f"pm_{label}_{name}"] = values[:, position].astype(np.float32)
    for position, name in enumerate(LOWER):
        out[f"pm_n_{name}"] = overall[:, position]
    out["pm_prior_pitches"] = overall.sum(axis=1)
    out["pm_prior_games"] = joined["prior_games"].to_numpy(dtype=np.float32)
    return out


def batter_seen_features(
    rows: pd.DataFrame,
    batter_prior: pd.DataFrame,
    league: dict[int, LeagueRates],
    settings: PriorSettings | None = None,
) -> pd.DataFrame:
    """What each row's batter has been thrown and how he handled it, shrunk to the league.

    Columns ``bs_seen_*`` (his share of pitches by class) and ``bs_whiff_*`` (whiff per swing by
    class), plus ``bs_prior_pitches``. A batter with no history gets the league's previous
    season. ``rows`` needs ``batter``, ``game_pk`` and ``season``.
    """
    use = settings or PriorSettings()
    parts = []
    for start in range(0, len(rows), CHUNK_ROWS):
        chunk = rows.iloc[start : start + CHUNK_ROWS]
        joined = (
            chunk[["batter", "game_pk"]]
            .merge(batter_prior, on=["batter", "game_pk"], how="left")
            .fillna(0.0)
        )
        share = np.vstack([league[int(season)].share for season in chunk["season"].to_numpy()])
        whiff = np.vstack(
            [league[int(season)].whiff_per_swing for season in chunk["season"].to_numpy()]
        )
        seen = _block(joined, "n_{key}_{name}", ("seen",))[:, 0]
        swings = _block(joined, "n_{key}_{name}", ("swing",))[:, 0]
        whiffs = _block(joined, "n_{key}_{name}", ("whiff",))[:, 0]
        out = pd.DataFrame(index=chunk.index)
        p_seen = _shrink(seen, share, use.batter_strength)
        p_whiff = (whiffs + use.batter_swing_strength * whiff) / (
            swings + use.batter_swing_strength
        )
        for position, name in enumerate(LOWER):
            out[f"bs_seen_{name}"] = p_seen[:, position].astype(np.float32)
            out[f"bs_whiff_{name}"] = p_whiff[:, position].astype(np.float32)
        out["bs_prior_pitches"] = seen.sum(axis=1)
        parts.append(out)
    return pd.concat(parts) if parts else pd.DataFrame(index=rows.index)
