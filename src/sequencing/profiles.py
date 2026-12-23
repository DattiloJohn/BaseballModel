"""Pitcher sequencing profiles and hitter vulnerability analysis, with the reports that carry them.

In plain words: sums up how a pitcher mixes pitches and which orders trouble a hitter.

A **pitcher profile** answers: what does he throw, in which situations, after what, how
predictable is he, and which of his sequences work. A **hitter profile** answers: which pitches,
places, speeds and setups does he miss or chase, relative to the league. Both rest on the
outcome tools of :mod:`src.sequencing.outcomes`, so every figure has a sample size, an interval
or a shrunk value, and a ``low_sample`` flag; nothing is ranked on a raw rate of a few pitches.

Situations: ``leverage`` has no index in Statcast, so ``late_close`` (inning 7+, within two runs)
stands in for it, and the report says so. Hitter "profiles" for the pitcher's usage split come
from an optional table of batter tiers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.analysis.analytics_data import load_player_names
from src.sequencing.data import AnalysisFilter, load_pitch_sequences
from src.sequencing.features import class_entropy, create_pitch_transition_features
from src.sequencing.outcomes import (
    RATE_DEFINITIONS,
    calculate_sequence_outcome_metrics,
    evaluate_pitch_sequences,
)
from src.sequencing.pitch_types import PITCH_CLASSES
from src.sequencing.stats import MIN_PITCHES
from src.sequencing.transitions import analyze_pitch_sequence_frequency, usage_after

PITCHER_RATES: Final[tuple[str, ...]] = (
    "swing_rate", "whiff_per_swing", "chase_rate", "csw_rate", "hard_hit_per_bip",
)  # fmt: skip
HITTER_RATES: Final[tuple[str, ...]] = (
    "swing_rate", "whiff_per_swing", "chase_rate", "csw_rate", "hard_hit_per_bip", "weak_per_bip",
)  # fmt: skip
MIN_CONTEXT_PITCHES: Final[int] = 30
SPEED_EDGES: Final[tuple[float, ...]] = (0.0, 80.0, 85.0, 90.0, 95.0, 120.0)
SPEED_LABELS: Final[tuple[str, ...]] = ("<80", "80-85", "85-90", "90-95", "95+")
BREAK_EDGES: Final[tuple[float, ...]] = (-5.0, 0.5, 1.2, 5.0)
BREAK_LABELS: Final[tuple[str, ...]] = ("drop (<0.5 ft)", "mid (0.5-1.2 ft)", "rise (>1.2 ft)")
INNING_LABELS: Final[dict[int, str]] = {}
"""Innings are used as they are (1-9, 10+ merged)."""


class ProfileConfig(BaseModel):
    """Thresholds of the profile tables (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    min_pitches: int = MIN_CONTEXT_PITCHES
    """A context with fewer pitches is not ranked as predictable or unusual."""
    top: int = 10


CONFIG: Final[ProfileConfig] = ProfileConfig()
FRAME_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
)


class PitcherSequenceReport(BaseModel):
    """A pitcher's sequencing profile: every table is a DataFrame, small and ready to plot."""

    model_config = FRAME_CONFIG

    pitcher: int
    name: str
    seasons: tuple[int, ...]
    pitches: int
    arsenal: pd.DataFrame
    usage_by_count: pd.DataFrame
    usage_by_batter_side: pd.DataFrame
    usage_by_previous_pitch: pd.DataFrame
    usage_by_sequence_position: pd.DataFrame
    usage_by_inning: pd.DataFrame
    usage_by_situation: pd.DataFrame
    common_sequences: pd.DataFrame
    effective_sequences: pd.DataFrame
    ineffective_sequences: pd.DataFrame
    predictable_contexts: pd.DataFrame
    unusual_transitions: pd.DataFrame
    predictability_bits: float
    """Mean entropy of his next-pitch mix inside a count and previous-pitch context, in bits."""
    marginal_bits: float
    """Entropy of his overall mix: ``marginal_bits - predictability_bits`` is what context tells."""


class HitterSequenceReport(BaseModel):
    """A hitter's vulnerabilities, each table against the league's rates for the same group."""

    model_config = FRAME_CONFIG

    batter: int
    name: str
    seasons: tuple[int, ...]
    pitches: int
    by_pitch_class: pd.DataFrame
    by_pitcher_hand: pd.DataFrame
    by_count: pd.DataFrame
    by_location: pd.DataFrame
    by_velocity: pd.DataFrame
    by_movement: pd.DataFrame
    by_previous_pitch: pd.DataFrame
    by_previous_location: pd.DataFrame
    by_sequence_position: pd.DataFrame
    two_pitch_combinations: pd.DataFrame
    three_pitch_combinations: pd.DataFrame
    setup_effects: pd.DataFrame
    """Sequences after which his rates differ from his own rate on the same pitch class."""


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------
def usage_table(pitches: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Class shares within each group: one row per group, a column per class, plus ``pitches``."""
    known = pitches[pitches["cur_class"].notna()]
    counts = known.groupby([*by, "cur_class"], observed=True).size().unstack(fill_value=0)
    counts = counts.reindex(columns=list(PITCH_CLASSES), fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares.insert(0, "pitches", counts.sum(axis=1))
    shares["low_sample"] = shares["pitches"] < MIN_PITCHES
    return shares.reset_index()


def add_situation_columns(pitches: pd.DataFrame) -> pd.DataFrame:
    """Add ``runners_on``, ``late_close``, ``zone_label``, ``speed_band``, ``break_band``."""
    out = pitches.copy()
    out["runners_on"] = out["bases"] > 0
    out["late_close"] = (out["inning"] >= 7) & (out["score_diff"].abs() <= 2)
    zone = out["cur_zone"].astype("Int64")
    in_zone = zone.between(1, 9).fillna(False).to_numpy(dtype=bool)
    out_zone = zone.between(11, 14).fillna(False).to_numpy(dtype=bool)
    out["zone_label"] = np.select(
        [in_zone, out_zone], ["zone " + zone.astype(str), "out " + zone.astype(str)], "unknown"
    )
    out["speed_band"] = pd.cut(
        out["cur_speed"], list(SPEED_EDGES), labels=list(SPEED_LABELS), right=False
    )
    out["break_band"] = pd.cut(
        out["cur_pfx_z"], list(BREAK_EDGES), labels=list(BREAK_LABELS), right=False
    )
    previous = out["prev1_zone"].astype("Int64")
    out["prev_zone_label"] = np.select(
        [
            previous.between(1, 9).fillna(False).to_numpy(dtype=bool),
            previous.between(11, 14).fillna(False).to_numpy(dtype=bool),
        ],
        ["in zone", "out of zone"],
        "unknown",
    )
    out["inning_group"] = out["inning"].clip(upper=10)
    return out


def _context_entropy(pitches: pd.DataFrame, keys: Sequence[str], min_pitches: int) -> pd.DataFrame:
    """Entropy, top class and top share of the next pitch in each context."""
    known = pitches[pitches["cur_class"].notna()]
    counts = known.groupby([*keys, "cur_class"], observed=True).size().unstack(fill_value=0)
    counts = counts.reindex(columns=list(PITCH_CLASSES), fill_value=0)
    size = counts.sum(axis=1)
    counts = counts[size >= min_pitches]
    shares = counts.div(counts.sum(axis=1), axis=0)
    table = shares.index.to_frame(index=False)
    table["pitches"] = counts.sum(axis=1).to_numpy()
    table["top_class"] = shares.idxmax(axis=1).to_numpy()
    table["top_share"] = shares.max(axis=1).to_numpy()
    table["entropy_bits"] = class_entropy(shares.to_numpy())
    return table


def _unusual(
    pitcher: pd.DataFrame, league: pd.DataFrame | None, config: ProfileConfig
) -> pd.DataFrame:
    """Transitions where his follow-up share differs most from the league's (z-score)."""
    if league is None:
        return pd.DataFrame()
    mine = usage_after(pitcher)
    theirs = usage_after(league).rename(columns={"share_of_previous": "league_share"})
    table = mine.merge(theirs[["prev1_class", "cur_class", "league_share"]], how="left")
    previous = table.groupby("prev1_class")["n"].transform("sum")
    table["n_previous"] = previous
    p0 = table["league_share"].clip(1e-6, 1 - 1e-6)
    table["z"] = (table["share_of_previous"] - p0) / np.sqrt(p0 * (1 - p0) / previous)
    table = table[table["n_previous"] >= config.min_pitches]
    order = table["z"].abs().sort_values(ascending=False).index
    return table.loc[order].head(config.top).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pitcher
# ---------------------------------------------------------------------------
def analyze_pitcher_sequence_tendencies(
    pitches: pd.DataFrame,
    league_pitches: pd.DataFrame | None = None,
    config: ProfileConfig = CONFIG,
) -> dict[str, pd.DataFrame]:
    """Usage tables, sequences and predictability for one pitcher's pitches.

    Args:
        pitches: One pitcher's rows of ``gold.pitch_sequence``.
        league_pitches: Everyone's rows for the same seasons, for the "unusual" table.
        config: Thresholds.

    Returns:
        Tables by name; see :class:`PitcherSequenceReport` for what each holds.
    """
    frame = add_situation_columns(create_pitch_transition_features(pitches))
    frame["situation"] = np.select(
        [frame["late_close"], frame["runners_on"]], ["late and close", "runners on"], "other"
    )
    two_strike = frame.assign(situation=lambda f: f["count_group"])
    arsenal = calculate_sequence_outcome_metrics(frame, ["cur_class"], PITCHER_RATES)
    speed = frame.groupby("cur_class", observed=True)["cur_speed"].mean().rename("mean_speed")
    arsenal = arsenal.merge(speed, on="cur_class")
    arsenal.insert(2, "share", arsenal["pitches"] / arsenal["pitches"].sum())
    effects = evaluate_pitch_sequences(frame, 2, min_pitches=config.min_pitches)
    ranked = effects.sort_values("csw_rate_shrunk_diff", ascending=False)
    contexts = _context_entropy(frame, ["count_label", "prev1_class"], config.min_pitches)
    return {
        "arsenal": arsenal,
        "usage_by_count": usage_table(frame, ["count_label"]),
        "usage_by_batter_side": usage_table(frame, ["stand"]),
        "usage_by_previous_pitch": usage_table(frame, ["prev1_class"]),
        "usage_by_sequence_position": usage_table(frame, ["pitch_in_seq"]),
        "usage_by_inning": usage_table(frame, ["inning_group"]),
        "usage_by_situation": pd.concat(
            [usage_table(frame, ["situation"]), usage_table(two_strike, ["situation"])]
        ).drop_duplicates("situation"),
        "common_sequences": analyze_pitch_sequence_frequency(frame, 3, config.min_pitches).head(
            config.top
        ),
        "effective_sequences": ranked.head(config.top),
        "ineffective_sequences": ranked.tail(config.top).iloc[::-1],
        "predictable_contexts": contexts.sort_values("entropy_bits").head(config.top),
        "unusual_transitions": _unusual(frame, league_pitches, config),
        "context_entropy": contexts,
    }


def _entropy_summary(tables: dict[str, pd.DataFrame], pitches: pd.DataFrame) -> tuple[float, float]:
    """Weighted mean context entropy and the entropy of the overall mix, in bits."""
    contexts = tables["context_entropy"]
    mix = pitches["cur_class"].value_counts(normalize=True).reindex(list(PITCH_CLASSES)).fillna(0)
    marginal = float(class_entropy(mix.to_numpy()[None, :])[0])
    if contexts.empty:
        return float("nan"), marginal
    weights = contexts["pitches"].to_numpy(dtype=np.float64)
    return float(np.average(contexts["entropy_bits"], weights=weights)), marginal


def generate_pitcher_sequence_report(
    pitcher: int,
    seasons: Sequence[int],
    connection: duckdb.DuckDBPyConnection | None = None,
    config: ProfileConfig = CONFIG,
) -> PitcherSequenceReport:
    """Load a pitcher's seasons (and the league's) and build his :class:`PitcherSequenceReport`."""
    mine = load_pitch_sequences(
        AnalysisFilter(pitchers=(pitcher,), seasons=tuple(seasons)), connection=connection
    )
    league = load_pitch_sequences(AnalysisFilter(seasons=tuple(seasons)), connection=connection)
    tables = analyze_pitcher_sequence_tendencies(mine, league, config)
    within, marginal = _entropy_summary(tables, mine)
    names = load_player_names([pitcher], connection)
    name = str(names["player_name"].iloc[0]) if len(names) else str(pitcher)
    fields = {key: value for key, value in tables.items() if key != "context_entropy"}
    return PitcherSequenceReport(
        pitcher=pitcher, name=name, seasons=tuple(seasons), pitches=len(mine),
        predictability_bits=within, marginal_bits=marginal, **fields,
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Hitter
# ---------------------------------------------------------------------------
def _against_league(
    batter: pd.DataFrame, league: pd.DataFrame | None, by: Sequence[str], rates: Sequence[str]
) -> pd.DataFrame:
    """The hitter's rates by group, with the league's rate in the same group beside each."""
    mine = calculate_sequence_outcome_metrics(batter, by, rates)
    if league is None:
        return mine
    theirs = calculate_sequence_outcome_metrics(league, by, rates)
    columns = [*by, *rates]
    renamed = {rate: f"{rate}_league" for rate in rates}
    merged = mine.merge(theirs[columns].rename(columns=renamed), on=list(by), how="left")
    for rate in rates:
        merged[f"{rate}_vs_league"] = merged[f"{rate}_shrunk"] - merged[f"{rate}_league"]
    return merged


def analyze_hitter_sequence_vulnerabilities(
    pitches: pd.DataFrame,
    league_pitches: pd.DataFrame | None = None,
    config: ProfileConfig = CONFIG,
) -> dict[str, pd.DataFrame]:
    """How one hitter handles pitch class, place, speed, movement and setup, against the league.

    Every table carries ``pitches`` and ``low_sample``; the ``_shrunk`` rates are pulled toward
    the hitter's own mean across the groups of that table, and ``_vs_league`` is that shrunk rate
    minus the league's raw rate for the same group (positive whiff or chase is a weakness).
    """

    def prepared(frame: pd.DataFrame | None) -> pd.DataFrame | None:
        if frame is None:
            return None
        return add_situation_columns(create_pitch_transition_features(frame))

    mine = prepared(pitches)
    league = prepared(league_pitches)
    assert mine is not None
    tables = {
        "by_pitch_class": ["cur_class"],
        "by_pitcher_hand": ["p_throws"],
        "by_count": ["count_label"],
        "by_location": ["zone_label"],
        "by_velocity": ["speed_band"],
        "by_movement": ["break_band"],
        "by_previous_pitch": ["prev1_class"],
        "by_previous_location": ["prev_zone_label"],
        "by_sequence_position": ["pitch_in_seq"],
    }
    out = {name: _against_league(mine, league, keys, HITTER_RATES) for name, keys in tables.items()}
    for name, depth in (("two_pitch_combinations", 2), ("three_pitch_combinations", 3)):
        known = mine.dropna(subset=[f"prev{lag}_class" for lag in range(1, depth)])
        known = known[known["cur_class"].notna()].copy()
        label = known["cur_class"]
        for lag in range(1, depth):
            label = known[f"prev{lag}_class"] + ">" + label
        known["combination"] = label
        table = calculate_sequence_outcome_metrics(known, ["combination"], HITTER_RATES)
        out[name] = table[table["pitches"] >= config.min_pitches].sort_values(
            "whiff_per_swing_shrunk", ascending=False
        )
    out["setup_effects"] = evaluate_pitch_sequences(mine, 2, min_pitches=config.min_pitches)
    return out


def generate_hitter_sequence_report(
    batter: int,
    seasons: Sequence[int],
    connection: duckdb.DuckDBPyConnection | None = None,
    config: ProfileConfig = CONFIG,
) -> HitterSequenceReport:
    """Load a hitter's seasons (and the league's) and build his :class:`HitterSequenceReport`."""
    mine = load_pitch_sequences(
        AnalysisFilter(batters=(batter,), seasons=tuple(seasons)), connection=connection
    )
    league = load_pitch_sequences(AnalysisFilter(seasons=tuple(seasons)), connection=connection)
    tables = analyze_hitter_sequence_vulnerabilities(mine, league, config)
    names = load_player_names([batter], connection)
    name = str(names["player_name"].iloc[0]) if len(names) else str(batter)
    return HitterSequenceReport(
        batter=batter, name=name, seasons=tuple(seasons), pitches=len(mine), **tables
    )


_ = RATE_DEFINITIONS  # the rate names the reports accept
