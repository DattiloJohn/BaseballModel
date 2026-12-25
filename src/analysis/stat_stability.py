"""How fast stats stabilize, and how well they predict the next games or the next season.

Every stat here is **the mean of a per-event value over a set of events**: exit velocity is
the mean ``launch_speed`` over batted balls, K% the mean of a 0/1 strikeout flag over plate
appearances, Stuff+ the mean of a pitcher's per-game grade over his games. That one shape
gives the reliability measures their "items" (events) and lets rates and averages share
the same machinery. :data:`STATS` registers every stat the warehouse holds:

* **Statcast measurements** (``silver.pitches``): release, movement, location, spin and
  run-value columns per pitch; exit velocity, launch angle, distance, spray and the
  speed-angle estimates per batted ball; bat tracking per swing.
* **Derived rates** (``silver.pitches``): K%, BB%, HBP%, HR%, AVG, OBP, SLG, ISO, wOBA,
  xwOBA per plate appearance; wOBAcon, xwOBAcon, BABIP, barrel%, hard-hit%, sweet-spot%
  and batted-ball types per batted ball; swing, whiff, contact, CSW, called-strike, zone,
  chase, in-zone swing and first-pitch-strike rates per pitch.
* **Game grades**: Stuff+/Location+ and the tunnel scores per start, and the Swing
  Decision+ family per batter-game.

Every stat works for batters and pitchers where it makes sense (a batter's "launch speed"
is his own; a pitcher's is what he allowed). The unit of analysis is a **player-season**.

**Stabilization** (:func:`stabilization`): for each sample size *n*, the player-seasons with
at least *n* events and their first *n* events (in game order) form a players × *n* matrix.

* Cronbach's alpha: ``n/(n−1) · (1 − Σ var(item) / var(total))``, the reliability
  measure in FanGraphs' charts.
* Split-half: the correlation of the means of the odd- and even-numbered events, stepped
  up to the full sample by Spearman–Brown, ``2r / (1 + r)``.

A stat has "stabilized" at the *n* where the curve first reaches a chosen level
(:func:`stabilization_point`, conventionally 0.5 or 0.7).

**Prediction** (:func:`predictive_power`): Pearson *r* across player-seasons, with a
Fisher-z 95% interval, between a stat measured over a window and a target stat over a
horizon. The window is the player's first *K* games of a season and the horizon the next
*N* games of the same season (windows and horizons never share a game), or the window is a
whole season and the horizon the next one (``"next_season"``; consecutive seasons only, so
2020 is a 60-game season). :class:`TopPercent` replaces the mean by the
mean of a player's top *p*% of events ("best speed"); :func:`threshold_curve` sweeps *p*.

The plotting functions return matplotlib figures in the style of FanGraphs' charts. Nothing
here writes to the warehouse.

CLI
---
    python -m src.analysis.stat_stability --list [--entity batter]
    python -m src.analysis.stat_stability --stabilize launch_speed launch_angle --entity pitcher
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from statistics import NormalDist
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from src.core.functions import BARREL_CODE, HARD_HIT_MPH, SWING_DESCRIPTIONS, WHIFF_DESCRIPTIONS
from src.core.sql_helpers import sql_in_list
from src.pitch_metrics.swing_timing import (
    CONTACT_DEPTH,
    timing_context_sql,
    timing_windows_sql,
    tracked_swing_sql,
)
from src.pitch_metrics.swing_timing import SETTINGS as TIMING_SETTINGS
from src.players.batter_card import SETTINGS as CARD_SETTINGS
from src.players.batter_card import plate_speed_sql
from src.statcast.statcast_sql import PULL_SIDE_DEGREES, SPRAY_ANGLE
from src.warehouse.warehouse import connect

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

Entity: TypeAlias = Literal["batter", "pitcher"]
Unit: TypeAlias = Literal[
    "pitch", "pa", "ab", "bip", "swing", "taken", "in_zone", "out_zone", "first_pitch", "game"
]
ReliabilityMethod: TypeAlias = Literal["alpha", "split_half", "both"]
Horizon: TypeAlias = int | Literal["next_season"]

PITCHES_SOURCE: Final[str] = "silver.pitches"
BOTH: Final[tuple[Entity, ...]] = ("batter", "pitcher")

UNIT_LABELS: Final[dict[Unit, str]] = {
    "pitch": "Pitches",
    "pa": "PA",
    "ab": "AB",
    "bip": "BIP/StatCast",
    "swing": "Swings",
    "taken": "Taken pitches",
    "in_zone": "Pitches in the zone",
    "out_zone": "Pitches out of the zone",
    "first_pitch": "First pitches",
    "game": "Games",
}
UNIT_SHORT_LABELS: Final[dict[Unit, str]] = {
    "pitch": "pitches",
    "pa": "PA",
    "ab": "AB",
    "bip": "BIP",
    "swing": "swings",
    "taken": "takes",
    "in_zone": "zone pitches",
    "out_zone": "chase pitches",
    "first_pitch": "first pitches",
    "game": "games",
}
"""Units as written inside a line label when one chart mixes units."""
DEFAULT_MAX_SAMPLE: Final[dict[Unit, int]] = {
    "pitch": 2000,
    "pa": 700,
    "ab": 600,
    "bip": 500,
    "swing": 1000,
    "taken": 1000,
    "in_zone": 900,
    "out_zone": 900,
    "first_pitch": 180,
    "game": 35,  # a pitcher's starts: the game-level pitcher grades cover starts only
}
"""Largest sample size in the default grid of each unit (about a full season's worth)."""
BATTER_MAX_GAMES: Final[int] = 160
"""A batter's game grid runs to a full season; ``DEFAULT_MAX_SAMPLE["game"]`` is a starter's."""
MIN_PLAYERS: Final[int] = 50
"""Fewest player-seasons a reliability point or a correlation is reported for."""
SEASON_MINIMUM_EVENTS: Final[dict[Unit, int]] = {
    "pitch": 1500,
    "pa": 300,
    "ab": 270,
    "bip": 200,
    "swing": 700,
    "taken": 750,
    "in_zone": 700,
    "out_zone": 700,
    "first_pitch": 300,
    "game": 20,  # a pitcher's starts
}
"""Events of each unit that make about a full season, for season-to-season comparisons:
300 plate appearances and what a pitcher or hitter with that many typically piles up in the
other units (1,500 pitches, 200 batted balls, 20 starts)."""
BATTER_SEASON_MINIMUM_GAMES: Final[int] = 80
"""A batter's full season in games; ``SEASON_MINIMUM_EVENTS["game"]`` is a starter's."""


# ---------------------------------------------------------------------------
# Event sets (SQL over silver.pitches, alias p)
# ---------------------------------------------------------------------------
SAVANT_SWING_DESCRIPTIONS: Final[frozenset[str]] = SWING_DESCRIPTIONS | {
    "foul_bunt",
    "swinging_pitchout",
    "foul_pitchout",
}
"""Swings as Baseball Savant counts them: the project's set plus foul bunts and swings at
pitchouts (``src.core.functions.SWING_DESCRIPTIONS`` leaves those out, and the model's features
keep that convention). With it, swing%, chase%, Z-swing% and whiff% match Savant's 2024
leaderboards for every checked player."""
SAVANT_WHIFF_DESCRIPTIONS: Final[frozenset[str]] = WHIFF_DESCRIPTIONS | {"swinging_pitchout"}
_SWINGS: Final[str] = f"p.description IN {sql_in_list(sorted(SAVANT_SWING_DESCRIPTIONS))}"
_WHIFFS: Final[str] = f"p.description IN {sql_in_list(sorted(SAVANT_WHIFF_DESCRIPTIONS))}"
_TAKEN: Final[str] = "p.description IN ('called_strike', 'ball', 'blocked_ball')"
_PITCHES: Final[str] = "p.description NOT IN ('automatic_ball', 'automatic_strike')"
_PA: Final[str] = "p.events IS NOT NULL AND p.events NOT IN ('truncated_pa', 'game_advisory')"
_NOT_AB: Final[str] = sql_in_list(
    [
        "walk",
        "intent_walk",
        "hit_by_pitch",
        "sac_fly",
        "sac_bunt",
        "sac_fly_double_play",
        "sac_bunt_double_play",
        "catcher_interf",
    ]
)
_AB: Final[str] = f"{_PA} AND p.events NOT IN {_NOT_AB}"
_BIP: Final[str] = "p.description = 'hit_into_play' AND p.type = 'X'"
"""Balls in play. Catcher interference is logged as ``hit_into_play`` (often with a tracked
exit velocity) but Statcast types it ``S``, not in play: 87 plays in 2016-2025."""
_NOT_BUNT: Final[str] = "NOT regexp_matches(coalesce(p.des, ''), '\\b(bunts?|bunted)\\b', 'i')"
"""Savant leaves bunts out of average exit velocity and launch angle (verified on 2024)."""
_HITS: Final[str] = "p.events IN ('single', 'double', 'triple', 'home_run')"
_IN_ZONE: Final[str] = "p.zone BETWEEN 1 AND 9"
_OUT_ZONE: Final[str] = "p.zone BETWEEN 11 AND 14"


class WobaWeights(BaseModel):
    """One season's wOBA linear weights."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    walk: float
    hit_by_pitch: float
    single: float
    double: float
    triple: float
    home_run: float


WOBA_WEIGHTS: Final[dict[int, WobaWeights]] = {
    2016: WobaWeights(walk=0.687, hit_by_pitch=0.690, single=0.886, double=1.240, triple=1.687, home_run=2.016),
    2017: WobaWeights(walk=0.692, hit_by_pitch=0.748, single=0.878, double=1.235, triple=1.540, home_run=1.977),
    2018: WobaWeights(walk=0.693, hit_by_pitch=0.704, single=0.885, double=1.245, triple=1.618, home_run=2.019),
    2019: WobaWeights(walk=0.695, hit_by_pitch=0.740, single=0.865, double=1.235, triple=1.546, home_run=1.935),
    2020: WobaWeights(walk=0.698, hit_by_pitch=0.737, single=0.883, double=1.231, triple=1.580, home_run=1.957),
    2021: WobaWeights(walk=0.688, hit_by_pitch=0.724, single=0.880, double=1.238, triple=1.571, home_run=2.011),
    2022: WobaWeights(walk=0.688, hit_by_pitch=0.712, single=0.884, double=1.262, triple=1.623, home_run=2.066),
    2023: WobaWeights(walk=0.693, hit_by_pitch=0.729, single=0.885, double=1.232, triple=1.579, home_run=2.008),
    2024: WobaWeights(walk=0.687, hit_by_pitch=0.713, single=0.882, double=1.255, triple=1.588, home_run=2.050),
    2025: WobaWeights(walk=0.689, hit_by_pitch=0.724, single=0.878, double=1.260, triple=1.582, home_run=2.036),
    2026: WobaWeights(walk=0.695, hit_by_pitch=0.725, single=0.882, double=1.275, triple=1.583, home_run=2.048),
}  # fmt: skip
"""Season wOBA weights, recovered on 2026-10-01 from Baseball Savant's batter leaderboards.

Each season: least squares of every hitter's published wOBA on his rates of unintentional
walks, hit-by-pitches, singles, doubles, triples and home runs per wOBA plate appearance
(AB + BB − IBB + SF + HBP, catcher's interference excluded), over hitters with 100+ PA whose
games are all in the warehouse (309–410 a season), rounded to three decimals. The 2021–2025
weights reproduce FanGraphs' published values (2024: .687 / .713 / .882 / 1.255 / 1.588 /
2.050); FanGraphs' own page refuses automated reads, so it was not read directly.

Median gap to Savant's published wOBA: 0.0004–0.0006 in 2021–2025 (within its three-decimal
rounding) and 0.0011–0.0020 in 2016–2019, against 0.007–0.017 for Statcast's per-pitch
``woba_value``, whose weights never change. Add a row when a season is ingested; the
wOBA-family stats refuse a season without one.

2020 was added on 2026-12-16 the same way, from 310 hitters (median gap 0.0010).

2026 was added on 2026-10-09 the same way, from all 465 hitters (median gap 0.0008). Savant
rounds wOBA to three decimals, so the fit is only so precise: refitting 2023-2025 on the
warehouse after the rain-shortened games were added (more hitters with complete games)
moves walk, HBP, single and home-run weights by up to 0.010, the double by 0.011 and the
rare triple by up to 0.029. The earlier rows were kept as recovered.
"""


def woba_weight_sql(season: str = "p.game_year", event: str = "p.events") -> str:
    """SQL for each event's wOBA weight in its season (0 for an out; NULL for an unknown season)."""
    branches = []
    for year, weights in sorted(WOBA_WEIGHTS.items()):
        by_event = " ".join(
            f"WHEN '{name}' THEN {value}" for name, value in weights.model_dump().items()
        )
        branches.append(f"WHEN {year} THEN CASE {event} {by_event} ELSE 0.0 END")
    return f"CASE {season} {' '.join(branches)} END"


_WOBA_PA: Final[str] = "p.woba_denom = 1 AND p.events <> 'catcher_interf'"
"""wOBA's plate appearances: AB + BB − IBB + SF + HBP."""


class StatDefinition(BaseModel):
    """One stat: the mean of ``value_sql`` over the events matching ``event_filter_sql``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    label: str
    unit: Unit
    value_sql: str
    """SQL for the per-event value (alias ``p`` for ``silver.pitches``, ``t`` for a game table)."""
    event_filter_sql: str = "TRUE"
    entities: tuple[Entity, ...] = BOTH
    source: str = PITCHES_SOURCE
    player_columns: dict[str, str] = Field(default_factory=dict)
    """For a game table: its player column per entity (``silver.pitches`` uses the entity name)."""
    join_sql: str = ""
    """Joins a pitch stat reads besides ``silver.pitches p`` and ``silver.games g`` (the timing windows)."""


def _flag(condition: str) -> str:
    return f"CAST({condition} AS DOUBLE)"


def _measure(
    column: str, label: str, unit: Unit, filter_sql: str, entities: tuple[Entity, ...] = BOTH
) -> StatDefinition:
    return StatDefinition(
        name=column,
        label=label,
        unit=unit,
        value_sql=f"CAST(p.{column} AS DOUBLE)",
        event_filter_sql=filter_sql,
        entities=entities,
    )


def _rate(
    name: str, label: str, unit: Unit, events: str, value: str, entities: tuple[Entity, ...] = BOTH
) -> StatDefinition:
    return StatDefinition(
        name=name,
        label=label,
        unit=unit,
        value_sql=value,
        event_filter_sql=events,
        entities=entities,
    )


PITCHER_ONLY: Final[tuple[Entity, ...]] = ("pitcher",)
BATTER_ONLY: Final[tuple[Entity, ...]] = ("batter",)

_MEASUREMENTS: Final[tuple[StatDefinition, ...]] = (
    # pitch release, flight and location (the pitcher's own)
    *(
        _measure(column, label, "pitch", _PITCHES, PITCHER_ONLY)
        for column, label in (
            ("release_speed", "Velocity (mph)"),
            ("effective_speed", "Perceived velocity (mph)"),
            ("release_spin_rate", "Spin rate (rpm)"),
            ("release_extension", "Extension (ft)"),
            ("release_pos_x", "Release side (ft)"),
            ("release_pos_y", "Release distance (ft)"),
            ("release_pos_z", "Release height (ft)"),
            ("arm_angle", "Arm angle (deg)"),
            ("spin_axis", "Spin axis (deg)"),
            ("pfx_x", "Horizontal movement (ft)"),
            ("pfx_z", "Induced vertical movement (ft)"),
            ("api_break_z_with_gravity", "Vertical break with gravity"),
            ("api_break_x_arm", "Arm-side break"),
            ("api_break_x_batter_in", "Break toward the batter"),
            ("vx0", "Initial velocity x"),
            ("vy0", "Initial velocity y"),
            ("vz0", "Initial velocity z"),
            ("ax", "Acceleration x"),
            ("ay", "Acceleration y"),
            ("az", "Acceleration z"),
        )
    ),
    # where pitches cross the plate (thrown, or seen by a batter)
    _measure("plate_x", "Plate location side (ft)", "pitch", _PITCHES),
    _measure("plate_z", "Plate location height (ft)", "pitch", _PITCHES),
    _measure("delta_run_exp", "Run value per pitch (batting side)", "pitch", _PITCHES),
    _measure("delta_pitcher_run_exp", "Run value per pitch (pitching side)", "pitch", _PITCHES),
    # the batter's strike zone
    _measure("sz_top", "Strike zone top (ft)", "pitch", _PITCHES, BATTER_ONLY),
    _measure("sz_bot", "Strike zone bottom (ft)", "pitch", _PITCHES, BATTER_ONLY),
    # batted-ball quality (hit, or allowed), bunts excluded as on Savant
    *(
        _measure(column, label, "bip", f"{_BIP} AND {_NOT_BUNT} AND p.{column} IS NOT NULL")
        for column, label in (
            ("launch_speed", "Exit velocity (mph)"),
            ("launch_angle", "Launch angle (deg)"),
            ("hit_distance_sc", "Hit distance (ft)"),
            ("hyper_speed", "Adjusted exit velocity (mph)"),
        )
    ),
    # every batted ball, bunts included
    *(
        _measure(column, label, "bip", f"{_BIP} AND p.{column} IS NOT NULL")
        for column, label in (
            ("estimated_ba_using_speedangle", "xBA on contact"),
            ("estimated_slg_using_speedangle", "xSLG on contact"),
            ("hc_x", "Spray coordinate x"),
            ("hc_y", "Spray coordinate y"),
        )
    ),
    # bat tracking (2023 on; swings with tracking)
    *(
        _measure(column, label, "swing", f"{_SWINGS} AND p.{column} IS NOT NULL")
        for column, label in (
            # every tracked swing; Savant's averages use "competitive" swings only
            ("bat_speed", "Bat speed (mph), all tracked swings"),
            ("swing_length", "Swing length (ft), all tracked swings"),
            ("attack_angle", "Attack angle (deg)"),
            ("attack_direction", "Attack direction (deg)"),
            ("swing_path_tilt", "Swing path tilt (deg)"),
            ("intercept_ball_minus_batter_pos_x_inches", "Intercept point x (in)"),
            ("intercept_ball_minus_batter_pos_y_inches", "Intercept point y (in)"),
        )
    ),
)

_PULL_ANGLE: Final[str] = f"CASE WHEN p.stand = 'R' THEN -1 ELSE 1 END * {SPRAY_ANGLE}"
_SPRAYED: Final[str] = f"{_BIP} AND {_NOT_BUNT} AND p.hc_x IS NOT NULL AND p.hc_y IS NOT NULL"
_UNBUNTED_TRACKED_SWINGS: Final[str] = (
    f"{_SWINGS} AND p.bat_speed IS NOT NULL "
    "AND p.description NOT IN ('foul_bunt', 'missed_bunt', 'bunt_foul_tip') "
    f"AND (NOT ({_BIP}) OR {_NOT_BUNT})"
)
_SQUARED_UP: Final[str] = (
    f"coalesce({_BIP} AND p.launch_speed >= {CARD_SETTINGS.squared_up_fraction} * "
    f"({CARD_SETTINGS.bat_weight} * p.bat_speed "
    f"+ {CARD_SETTINGS.pitch_weight} * ({plate_speed_sql()})), FALSE)"
)
"""The percentile card's squared-up test, here over every tracked swing: the card also drops each
hitter's slowest tenth, ranked over the season, which would let later games pick the early swings."""


def _expected(estimate: str) -> str:
    """An estimate on a ball in play, zero otherwise; NULL (no estimate) leaves the event out."""
    return f"CASE WHEN {_BIP} THEN {estimate} ELSE 0.0 END"


_RATES: Final[tuple[StatDefinition, ...]] = (
    # per plate appearance
    _rate("k_pct", "K%", "pa", _PA, _flag("p.events IN ('strikeout', 'strikeout_double_play')")),
    _rate("bb_pct", "BB%", "pa", _PA, _flag("p.events IN ('walk', 'intent_walk')")),
    _rate("hbp_pct", "HBP%", "pa", _PA, _flag("p.events = 'hit_by_pitch'")),
    _rate("hr_pct", "HR%", "pa", _PA, _flag("p.events = 'home_run'")),
    _rate(
        "k_minus_bb_pct",
        "K-BB%",
        "pa",
        _PA,
        "CASE WHEN p.events IN ('strikeout', 'strikeout_double_play') THEN 1.0 "
        "WHEN p.events IN ('walk', 'intent_walk') THEN -1.0 ELSE 0.0 END",
        PITCHER_ONLY,
    ),
    _rate(
        "xobp",
        "xOBP",
        "pa",
        f"({_AB}) OR p.events IN ('walk', 'hit_by_pitch')",
        "CASE WHEN p.events IN ('walk', 'hit_by_pitch') THEN 1.0 "
        f"WHEN {_BIP} THEN coalesce(p.estimated_ba_using_speedangle, {_flag(_HITS)}) "
        "ELSE 0.0 END",
    ),
    _rate(
        "obp",
        "OBP",
        "pa",
        f"{_PA} AND p.events NOT IN ('sac_bunt', 'sac_bunt_double_play', 'catcher_interf')",
        _flag(f"{_HITS} OR p.events IN ('walk', 'intent_walk', 'hit_by_pitch')"),
    ),
    # wOBA family: each season's weights (WOBA_WEIGHTS), as on Savant's leaderboards
    _rate("woba", "wOBA", "pa", _WOBA_PA, woba_weight_sql()),
    _rate(
        "xwoba",
        "xwOBA",
        "pa",
        _WOBA_PA,
        f"CASE WHEN {_BIP} AND p.estimated_woba_using_speedangle IS NOT NULL "
        f"THEN p.estimated_woba_using_speedangle ELSE {woba_weight_sql()} END",
    ),
    # per at bat
    _rate("avg", "AVG", "ab", _AB, _flag(_HITS)),
    _rate(
        "slg",
        "SLG",
        "ab",
        _AB,
        "CASE p.events WHEN 'single' THEN 1.0 WHEN 'double' THEN 2.0 WHEN 'triple' THEN 3.0 "
        "WHEN 'home_run' THEN 4.0 ELSE 0.0 END",
    ),
    _rate("iso", "ISO", "ab", f"{_AB} AND p.iso_value IS NOT NULL", "CAST(p.iso_value AS DOUBLE)"),
    _rate("xba", "xBA", "ab", _AB, _expected("p.estimated_ba_using_speedangle")),
    _rate("xslg", "xSLG", "ab", _AB, _expected("p.estimated_slg_using_speedangle")),
    _rate(
        "xiso",
        "xISO",
        "ab",
        _AB,
        _expected("p.estimated_slg_using_speedangle - p.estimated_ba_using_speedangle"),
    ),
    # per batted ball
    _rate(
        "wobacon",
        "wOBAcon",
        "bip",
        f"{_BIP} AND p.woba_denom = 1",
        woba_weight_sql(),
    ),
    _rate(
        "xwobacon",
        "xwOBAcon",
        "bip",
        f"{_BIP} AND p.estimated_woba_using_speedangle IS NOT NULL",
        "p.estimated_woba_using_speedangle",
    ),
    _rate(
        "babip",
        "BABIP",
        "bip",
        f"{_BIP} AND p.events NOT IN ('home_run', 'sac_bunt', 'sac_bunt_double_play')",
        _flag("p.events IN ('single', 'double', 'triple')"),
    ),
    _rate(
        "barrel_pct",
        "Barrel%",
        "bip",
        f"{_BIP} AND p.launch_speed_angle IS NOT NULL",
        _flag(f"p.launch_speed_angle = {BARREL_CODE}"),
    ),
    _rate(
        "hard_hit_pct",
        "Hard-hit%",
        "bip",
        _BIP,  # every batted ball; one without a measured speed is not hard-hit (Savant)
        _flag(f"coalesce(p.launch_speed >= {HARD_HIT_MPH}, FALSE)"),
    ),
    _rate(
        "sweet_spot_pct",
        "Sweet-spot%",
        "bip",
        _BIP,
        # 8-32 degrees; launch angle is stored rounded to a whole degree, so a stored 8 or 32
        # is inside the range half the time (unbiased vs Savant, ~0.25 pt per-player noise)
        "CASE WHEN p.launch_angle BETWEEN 9 AND 31 THEN 1.0 "
        "WHEN p.launch_angle IN (8, 32) THEN 0.5 ELSE 0.0 END",
    ),
    *(
        _rate(
            f"{short}_pct",
            label,
            "bip",
            f"{_BIP} AND p.bb_type IS NOT NULL",
            _flag(f"p.bb_type = '{bb_type}'"),
        )
        for short, label, bb_type in (
            ("gb", "GB%", "ground_ball"),
            ("ld", "LD%", "line_drive"),
            ("fb", "FB%", "fly_ball"),
            ("pu", "PU%", "popup"),
        )
    ),
    _rate("pull_pct", "Pull%", "bip", _SPRAYED, _flag(f"{_PULL_ANGLE} > {PULL_SIDE_DEGREES}")),
    _rate(
        "oppo_pct",
        "Opposite-field%",
        "bip",
        _SPRAYED,
        _flag(f"{_PULL_ANGLE} < -{PULL_SIDE_DEGREES}"),
    ),
    _rate(
        "squared_up_pct",
        "Squared-up%, all tracked swings",
        "swing",
        _UNBUNTED_TRACKED_SWINGS,
        _flag(_SQUARED_UP),
    ),
    # per pitch
    _rate("swing_pct", "Swing%", "pitch", _PITCHES, _flag(_SWINGS)),
    _rate("whiff_pct", "Whiff% (per swing)", "swing", _SWINGS, _flag(_WHIFFS)),
    _rate("contact_pct", "Contact% (per swing)", "swing", _SWINGS, _flag(f"NOT ({_WHIFFS})")),
    _rate("swstr_pct", "Swinging-strike%", "pitch", _PITCHES, _flag(_WHIFFS)),
    _rate(
        "csw_pct", "CSW%", "pitch", _PITCHES, _flag(f"p.description = 'called_strike' OR {_WHIFFS}")
    ),
    _rate(
        "called_strike_pct",
        "Called-strike% (per take)",
        "taken",
        _TAKEN,
        _flag("p.description = 'called_strike'"),
    ),
    _rate("zone_pct", "Zone%", "pitch", f"{_PITCHES} AND p.zone IS NOT NULL", _flag(_IN_ZONE)),
    _rate(
        "chase_pct", "Chase% (O-Swing%)", "out_zone", f"{_PITCHES} AND {_OUT_ZONE}", _flag(_SWINGS)
    ),
    _rate("z_swing_pct", "Z-Swing%", "in_zone", f"{_PITCHES} AND {_IN_ZONE}", _flag(_SWINGS)),
    _rate(
        "z_contact_pct",
        "Z-Contact%",
        "swing",
        f"{_SWINGS} AND {_IN_ZONE}",
        _flag(f"NOT ({_WHIFFS})"),
    ),
    _rate(
        "o_contact_pct",
        "O-Contact%",
        "swing",
        f"{_SWINGS} AND {_OUT_ZONE}",
        _flag(f"NOT ({_WHIFFS})"),
    ),
    _rate(
        "first_pitch_strike_pct",
        "First-pitch strike%",
        "first_pitch",
        f"{_PITCHES} AND p.balls = 0 AND p.strikes = 0",
        _flag("p.type IN ('S', 'X')"),
    ),
    _rate(
        "run_value_per_100",
        "Run value per 100 pitches (batting side)",
        "pitch",
        _PITCHES,
        "100 * p.delta_run_exp",
    ),
)


_TIMING_WINDOWS: Final[str] = (
    f"LEFT JOIN ({timing_windows_sql(TIMING_SETTINGS)}) tw "
    f"ON tw.context = {timing_context_sql(TIMING_SETTINGS)}"
)
"""Each pitch's timing window, from :mod:`src.pitch_metrics.swing_timing` (fitted on 2023-24, then frozen)."""
_TIMED_SWINGS: Final[str] = (
    f"{tracked_swing_sql(TIMING_SETTINGS)} AND p.{CONTACT_DEPTH} IS NOT NULL "
    "AND tw.depth_low IS NOT NULL"
)
"""A tracked swing with a contact point, on a pitch that has a timing window.

The same swings as ``good_timing_pct`` in :mod:`src.pitch_metrics.swing_timing` (its SQL is unqualified;
the columns it reads are only in ``silver.pitches``).
"""


def _timing_rate(name: str, label: str, value: str) -> StatDefinition:
    return StatDefinition(
        name=name,
        label=label,
        unit="swing",
        value_sql=_flag(value),
        event_filter_sql=_TIMED_SWINGS,
        join_sql=_TIMING_WINDOWS,
    )


# met inside the window is on time, further out in front is early, deeper is late
_TIMING: Final[tuple[StatDefinition, ...]] = (
    _timing_rate(
        "good_timing_pct",
        "Well-timed swing share",
        f"p.{CONTACT_DEPTH} BETWEEN tw.depth_low AND tw.depth_high",
    ),
    _timing_rate("early_timing_pct", "Early swing share", f"p.{CONTACT_DEPTH} > tw.depth_high"),
    _timing_rate("late_timing_pct", "Late swing share", f"p.{CONTACT_DEPTH} < tw.depth_low"),
)


def _game_grade(
    table: str, column: str, label: str, entity: Entity, player_column: str, filter_sql: str
) -> StatDefinition:
    return StatDefinition(
        name=column,
        label=label,
        unit="game",
        value_sql=f"CAST(t.{column} AS DOUBLE)",
        event_filter_sql=f"t.{column} IS NOT NULL AND {filter_sql}",
        entities=(entity,),
        source=table,
        player_columns={entity: player_column},
    )


_GAME_GRADES: Final[tuple[StatDefinition, ...]] = (
    *(
        _game_grade(
            "gold.pitcher_game_plus", column, label, "pitcher", "pitcher_id", "t.pitches > 0"
        )
        for column, label in (
            ("stuff_plus", "Stuff+ (per start)"),
            ("location_plus", "Location+ (per start)"),
        )
    ),
    *(
        _game_grade(
            "gold.pitch_tunnel_game", column, label, "pitcher", "pitcher_id", "t.n_pitches > 0"
        )
        for column, label in (
            ("overall_tunnel_score", "Tunnel score"),
            ("weighted_tunnel_score", "Weighted tunnel score"),
            ("best_tunnel_score", "Best pair tunnel score"),
            ("worst_tunnel_score", "Worst pair tunnel score"),
            ("release_similarity", "Release similarity"),
            ("trajectory_similarity", "Trajectory similarity"),
            ("late_break_score", "Late break score"),
            ("fb_slider_tunnel", "Fastball-slider tunnel"),
            ("fb_change_tunnel", "Fastball-changeup tunnel"),
            ("fb_curve_tunnel", "Fastball-curve tunnel"),
            ("fb_splitter_tunnel", "Fastball-splitter tunnel"),
        )
    ),
    *(
        _game_grade(
            "gold.swing_decision_game", column, label, "batter", "batter_id", "t.n_decisions > 0"
        )
        for column, label in (
            ("decision_quality_plus", "Swing Decision+"),
            ("chase_decision_plus", "Chase decision+"),
            ("zone_decision_plus", "Zone decision+"),
            ("two_strike_decision_plus", "Two-strike decision+"),
            ("fb_decision_plus", "Fastball decision+"),
            ("bb_decision_plus", "Breaking-ball decision+"),
            ("os_decision_plus", "Offspeed decision+"),
            ("take_quality_plus", "Take quality+"),
        )
    ),
)

STATS: Final[dict[str, StatDefinition]] = {
    stat.name: stat for stat in (*_MEASUREMENTS, *_RATES, *_TIMING, *_GAME_GRADES)
}
"""Every registered stat by name (see :func:`available_stats`)."""

EXCLUDED_PITCH_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        # identifiers and bookkeeping
        "batter",
        "pitcher",
        "game_pk",
        "at_bat_number",
        "pitch_number",
        "game_year",
        "fielder_2",
        "fielder_3",
        "fielder_4",
        "fielder_5",
        "fielder_6",
        "fielder_7",
        "fielder_8",
        "fielder_9",
        "hit_location",
        # game state and context
        "balls",
        "strikes",
        "outs_when_up",
        "inning",
        "on_1b",
        "on_2b",
        "on_3b",
        "zone",
        "home_score",
        "away_score",
        "bat_score",
        "fld_score",
        "post_home_score",
        "post_away_score",
        "post_bat_score",
        "post_fld_score",
        "home_score_diff",
        "bat_score_diff",
        "home_win_exp",
        "bat_win_exp",
        "delta_home_win_exp",
        "n_thruorder_pitcher",
        "n_priorpa_thisgame_player_at_bat",
        "pitcher_days_since_prev_game",
        "batter_days_since_prev_game",
        "pitcher_days_until_next_game",
        "batter_days_until_next_game",
        "age_pit",
        "age_bat",
        "age_pit_legacy",
        "age_bat_legacy",
        # already inside registered stats (event sets or derived values)
        "woba_value",
        "woba_denom",
        "babip_value",
        "iso_value",
        "launch_speed_angle",
        "estimated_woba_using_speedangle",
    }
)
"""Numeric ``silver.pitches`` columns deliberately not registered as their own stat."""


class UnknownStatError(KeyError):
    """A stat name that is not in :data:`STATS`, or not defined for the entity."""


def stat_definition(name: str, entity: Entity | None = None) -> StatDefinition:
    """The registered stat ``name`` (for ``entity`` when given).

    Raises:
        UnknownStatError: If the stat is unknown or not defined for ``entity``.
    """
    if name not in STATS:
        raise UnknownStatError(f"unknown stat {name!r}; see available_stats()")
    stat = STATS[name]
    if entity is not None and entity not in stat.entities:
        raise UnknownStatError(f"{name!r} is defined for {stat.entities}, not {entity!r}")
    return stat


STAT_DEFINITIONS: Final[dict[str, str]] = {
    "release_speed": "How fast the pitch leaves the pitcher's hand, in miles per hour.",
    "effective_speed": (
        "How fast the pitch seems to the batter, allowing for the pitcher's extension toward the "
        "plate, in mph."
    ),
    "release_spin_rate": "Revolutions per minute the pitch leaves the hand with.",
    "release_extension": "How far in front of the pitching rubber the pitcher releases the ball, in feet.",
    "release_pos_x": "Where the ball is released side to side, in feet from the middle of the mound.",
    "release_pos_y": "Distance from home plate at the point of release, in feet.",
    "release_pos_z": "Height of the release point above the ground, in feet.",
    "arm_angle": "The angle of the pitcher's arm at release, in degrees.",
    "spin_axis": "The tilt of the spin axis, in degrees; it sets the direction the pitch breaks.",
    "pfx_x": "Sideways movement from the spin alone, compared with a pitch that doesn't spin, in feet.",
    "pfx_z": "Vertical movement from the spin alone, compared with a pitch that doesn't spin, in feet.",
    "api_break_z_with_gravity": (
        "Vertical break of the pitch with gravity included, in feet. A typical four-seam "
        "fastball is about 1.3 feet (roughly 15 inches)."
    ),
    "api_break_x_arm": "Sideways break toward the pitcher's throwing-arm side, in feet.",
    "api_break_x_batter_in": "Sideways break toward the batter's side of the plate, in feet.",
    "vx0": "The ball's speed along the x axis (across the plate) when it is 50 feet from home, in feet per second.",
    "vy0": "The ball's speed along the y axis (toward home plate) when it is 50 feet from home, in feet per second.",
    "vz0": "The ball's speed along the z axis (vertical) when it is 50 feet from home, in feet per second.",
    "ax": "The ball's acceleration along the x axis over its flight, in feet per second squared.",
    "ay": "The ball's acceleration along the y axis over its flight, in feet per second squared.",
    "az": "The ball's acceleration along the z axis over its flight, in feet per second squared.",
    "plate_x": "Where the pitch crosses the plate side to side, in feet from the middle.",
    "plate_z": "Where the pitch crosses the plate, in feet above the ground.",
    "delta_run_exp": (
        "Expected runs gained or lost on the pitch by the batter, from the count and what happened "
        "(positive is good for the batter)."
    ),
    "delta_pitcher_run_exp": (
        "The same expected run value, from the pitcher's side (positive is good for the pitcher)."
    ),
    "sz_top": "The top of the batter's strike zone for that pitch, in feet.",
    "sz_bot": "The bottom of the batter's strike zone for that pitch, in feet.",
    "launch_speed": "Exit velocity: how fast the ball leaves the bat on balls put in play, in mph.",
    "launch_angle": "The vertical angle the ball leaves the bat at on balls put in play, in degrees.",
    "hit_distance_sc": "Projected distance the ball travels on balls put in play, in feet.",
    "hyper_speed": "A Statcast exit-velocity measure on balls in play, in mph.",
    "estimated_ba_using_speedangle": "Expected batting average on contact, from exit velocity and launch angle alone.",
    "estimated_slg_using_speedangle": "Expected slugging on contact, from exit velocity and launch angle alone.",
    "hc_x": "Horizontal spray-chart coordinate of where a batted ball went, in Statcast's own units.",
    "hc_y": "Vertical spray-chart coordinate of where a batted ball went, in Statcast's own units.",
    "bat_speed": "How fast the bat is moving at contact, in mph, averaged over every tracked swing (fouls included).",
    "swing_length": "Length of the swing's path, in feet, averaged over every tracked swing.",
    "attack_angle": "The angle the bat moves through the zone, in degrees; positive is an upward swing.",
    "attack_direction": "The horizontal angle of the bat's path at contact, in degrees.",
    "swing_path_tilt": "The tilt of the swing plane, in degrees.",
    "intercept_ball_minus_batter_pos_x_inches": (
        "One of Statcast's two measures of where the bat met the ball, in "
        "inches from the batter's position."
    ),
    "intercept_ball_minus_batter_pos_y_inches": (
        "The other of Statcast's two measures of where the bat met the ball, "
        "in inches from the batter's position."
    ),
    "good_timing_pct": (
        "Share of tracked swings met inside the timing window: the middle half of the contact "
        "points of well-hit balls on that pitch type and location (fitted on 2023-24)."
    ),
    "early_timing_pct": (
        "Share of tracked swings met further out in front than the timing window for that pitch "
        "type and location."
    ),
    "late_timing_pct": (
        "Share of tracked swings met deeper (closer to the catcher) than the timing window for "
        "that pitch type and location."
    ),
    "k_pct": "Share of plate appearances that end in a strikeout.",
    "bb_pct": "Share of plate appearances that end in a walk, intentional walks included.",
    "k_minus_bb_pct": "Strikeout share of plate appearances minus walk share, intentional walks included.",
    "xobp": (
        "Expected on-base percentage: each ball in play's hit chance (without an estimate, its result), "
        "plus walks and hit batters, over at-bats, unintentional walks and hit batters."
    ),
    "xba": (
        "Expected batting average: each ball in play counts its hit chance from exit speed and angle; "
        "one without an estimate is left out."
    ),
    "xslg": (
        "Expected slugging: each ball in play counts its expected total bases from exit speed and angle; "
        "one without an estimate is left out."
    ),
    "xiso": (
        "Expected extra bases per at-bat (expected slugging minus expected average); a ball in play "
        "without an estimate is left out."
    ),
    "pull_pct": "Share of balls in play (bunts left out) hit more than 15 degrees to the batter's own side.",
    "oppo_pct": "Share of balls in play (bunts left out) hit more than 15 degrees to the opposite field.",
    "squared_up_pct": (
        "Share of tracked swings (bunts left out) reaching 80% of the exit speed possible from the bat and "
        "pitch speed. Usually lower than the percentile card, which drops each hitter's slowest tenth."
    ),
    "hbp_pct": "Share of plate appearances that end with the batter hit by a pitch.",
    "hr_pct": "Share of plate appearances that end in a home run.",
    "obp": (
        "How often a plate appearance ends with the batter on base: hits, walks and hit-by-pitches, over plate "
        "appearances excluding sacrifice bunts and catcher's interference (sacrifice flies stay in, as in the "
        "standard formula)."
    ),
    "woba": (
        "Weighted on-base average: each outcome gets its run value (a walk, a single, a home run and so on), "
        "scaled to look like on-base percentage."
    ),
    "xwoba": (
        "wOBA with balls in play valued by their expected outcome from exit velocity and launch angle, so it "
        "credits quality of contact rather than luck."
    ),
    "avg": "Hits per at-bat. Walks, hit-by-pitches, sacrifices and catcher's interference are not at-bats.",
    "slg": "Total bases per at-bat: a single counts 1, a double 2, a triple 3 and a home run 4.",
    "iso": "Extra bases per at-bat (slugging minus average): a double adds 1, a triple 2 and a home run 3.",
    "wobacon": "wOBA on balls in play only: the run value of each batted ball's outcome, per batted ball.",
    "xwobacon": "Expected wOBA on balls in play, from exit velocity and launch angle, per batted ball.",
    "babip": (
        "Batting average on balls in play: hits per batted ball in play, excluding home runs and sacrifice "
        "bunts."
    ),
    "barrel_pct": (
        "Share of batted balls that are barrels: the exit velocity and launch angle combination that tends "
        "to produce extra-base hits."
    ),
    "hard_hit_pct": "Share of batted balls hit at 95 mph or harder.",
    "sweet_spot_pct": (
        "Share of batted balls hit at a launch angle of roughly 8 to 32 degrees, the range that tends "
        "to produce line drives and well-hit fly balls."
    ),
    "gb_pct": "Share of batted balls that are ground balls.",
    "ld_pct": "Share of batted balls that are line drives.",
    "fb_pct": "Share of batted balls that are fly balls.",
    "pu_pct": "Share of batted balls that are pop-ups.",
    "swing_pct": "Share of pitches the batter swings at, fouls and swings at pitchouts included.",
    "whiff_pct": "Share of swings that miss the ball completely.",
    "contact_pct": "Share of swings that make contact with the ball.",
    "swstr_pct": "Share of pitches that are swinging strikes.",
    "csw_pct": (
        "Share of pitches that are called strikes or swinging strikes: how often the pitcher gets a good "
        "result without a ball in play."
    ),
    "called_strike_pct": "Share of taken pitches that are called strikes.",
    "zone_pct": "Share of pitches thrown inside the strike zone.",
    "chase_pct": "Share of pitches outside the strike zone that the batter swings at.",
    "z_swing_pct": "Share of pitches inside the strike zone that the batter swings at.",
    "z_contact_pct": "Share of swings at pitches inside the strike zone that make contact.",
    "o_contact_pct": "Share of swings at pitches outside the strike zone that make contact.",
    "first_pitch_strike_pct": "Share of first pitches (on a 0-0 count) that are strikes or balls in play.",
    "run_value_per_100": "Expected runs gained by the batter per 100 pitches (positive is good for the batter).",
    "stuff_plus": (
        "Pitch quality from each pitch's physical traits, averaged over the start. 100 is an average pitch; "
        "most starts fall between 92 and 107."
    ),
    "location_plus": (
        "Quality of pitch location and count, averaged over the start. 100 is average; most starts fall "
        "between 98 and 102."
    ),
    "overall_tunnel_score": (
        "How alike the pitcher's pitches look early in their flight, per start, on a 0 to 100 "
        "scale where 50 is average. Higher means harder to tell apart."
    ),
    "weighted_tunnel_score": (
        "The tunnel score, weighted by how often each pitch is thrown, per start (0 to 100; 50 "
        "is average)."
    ),
    "best_tunnel_score": (
        "The tunnel score of the pitcher's most deceptive pair of pitches in the game (0 to 100; 50 "
        "is average)."
    ),
    "worst_tunnel_score": (
        "The tunnel score of the pitcher's least deceptive pair of pitches in the game (0 to 100; "
        "50 is average)."
    ),
    "release_similarity": "How alike the pitcher's release points are, per start (0 to 100; 50 is average).",
    "trajectory_similarity": (
        "How alike the early paths of the pitcher's pitches are, per start (0 to 100; 50 is "
        "average)."
    ),
    "late_break_score": "How much the pitches break late, near the plate, per start (0 to 100; 50 is average).",
    "fb_slider_tunnel": "How alike the fastball and slider look early in flight, per start (0 to 100; 50 is average).",
    "fb_change_tunnel": (
        "How alike the fastball and changeup look early in flight, per start (0 to 100; 50 is "
        "average)."
    ),
    "fb_curve_tunnel": (
        "How alike the fastball and curveball look early in flight, per start (0 to 100; 50 is "
        "average)."
    ),
    "fb_splitter_tunnel": (
        "How alike the fastball and splitter look early in flight, per start (0 to 100; 50 is "
        "average)."
    ),
    "decision_quality_plus": (
        "Whether the hitter made the higher-value swing or take on each pitch, per game. 100 is "
        "average; +10 is one standard deviation better."
    ),
    "chase_decision_plus": "Swing and take decisions on pitches outside the strike zone, per game. 100 is average.",
    "zone_decision_plus": "Swing and take decisions on pitches inside the strike zone, per game. 100 is average.",
    "two_strike_decision_plus": "Swing and take decisions with two strikes, per game. 100 is average.",
    "fb_decision_plus": (
        "Swing and take decisions on fastballs (four-seam, sinker and cutter), per game. 100 is "
        "average."
    ),
    "bb_decision_plus": (
        "Swing and take decisions on breaking balls (slider, curveball, sweeper, slurve and knuckle "
        "curve), per game. 100 is average."
    ),
    "os_decision_plus": (
        "Swing and take decisions on offspeed pitches (changeup and splitter), per game. 100 is "
        "average."
    ),
    "take_quality_plus": "Quality of the decisions to take a pitch rather than swing, per game. 100 is average.",
}
"""Plain-English meaning of every registered stat, shown on hover in the dashboard."""


def season_minimum_events(name: str, entity: Entity) -> int:
    """Events of ``name``'s own unit that make about a full season for ``entity``.

    The ``min_window_events`` to pass to :func:`predictive_power` when a whole season is
    compared with the next one, so every stat asks for the same amount of playing time.
    """
    unit = stat_definition(name, entity).unit
    if unit == "game" and entity == "batter":
        return BATTER_SEASON_MINIMUM_GAMES
    return SEASON_MINIMUM_EVENTS[unit]


def available_stats(entity: Entity | None = None) -> pd.DataFrame:
    """Every registered stat: name, label, unit, source and the entities it is defined for."""
    rows = [
        {
            "name": stat.name,
            "label": stat.label,
            "unit": stat.unit,
            "source": stat.source,
            "entities": ", ".join(stat.entities),
        }
        for stat in STATS.values()
        if entity is None or entity in stat.entities
    ]
    return pd.DataFrame(rows)


def unregistered_pitch_columns(connection: duckdb.DuckDBPyConnection) -> list[str]:
    """Numeric ``silver.pitches`` columns neither registered nor in :data:`EXCLUDED_PITCH_COLUMNS`."""
    numeric = connection.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'silver' AND table_name = 'pitches'
          AND data_type IN ('DOUBLE', 'BIGINT', 'INTEGER', 'FLOAT', 'DECIMAL', 'SMALLINT', 'HUGEINT')
        ORDER BY ordinal_position""").fetchall()
    measured = {stat.name for stat in STATS.values() if stat.source == PITCHES_SOURCE}
    return [name for (name,) in numeric if name not in measured | EXCLUDED_PITCH_COLUMNS]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@contextmanager
def _warehouse(connection: duckdb.DuckDBPyConnection | None) -> Iterator[duckdb.DuckDBPyConnection]:
    if connection is not None:
        yield connection
        return
    with connect(read_only=True) as owned:
        yield owned


KEPT_LOADS: Final[int] = 6
"""Frames :func:`reuse_loads` keeps: a stat's and a target's events and game totals, and the games."""
_kept_loads: dict[Hashable, pd.DataFrame] | None = None


@contextmanager
def reuse_loads() -> Iterator[None]:
    """Inside the block, a repeated load returns the frame already read (the last few are kept).

    For callers that ask several questions about one stat before moving to the next. Every load in
    the block must read the same warehouse.
    """
    global _kept_loads
    _kept_loads = {}
    try:
        yield
    finally:
        _kept_loads = None


def _reused(key: Hashable, load: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """``load()``, or inside :func:`reuse_loads` the frame it gave last time for ``key``."""
    if _kept_loads is None:
        return load()
    frame = _kept_loads.pop(key) if key in _kept_loads else load()
    _kept_loads[key] = frame  # last in the dictionary: the most recently used
    while len(_kept_loads) > KEPT_LOADS:
        del _kept_loads[next(iter(_kept_loads))]
    return frame


def _season_filter(column: str, seasons: Sequence[int] | None) -> str:
    if seasons is None:
        return "TRUE"
    return f"{column} IN ({', '.join(str(int(season)) for season in seasons)})"


def events_sql(
    stat: StatDefinition,
    entity: Entity,
    seasons: Sequence[int] | None = None,
    pitch_types: Sequence[str] | None = None,
) -> str:
    """SQL for ``stat``'s events of ``entity``: player, season, game, date and value, in order.

    Games are ordered by their start time (``silver.games.game_date``), not by ``game_pk``:
    the second game of a doubleheader often has the smaller id.
    """
    if stat.source == PITCHES_SOURCE:
        pitch_filter = f"p.pitch_type IN {sql_in_list(pitch_types)}" if pitch_types else "TRUE"
        return f"""
            SELECT p.{entity} AS player_id, p.game_year AS season, p.game_pk,
                   p.game_date, {stat.value_sql} AS value
            FROM silver.pitches p
            JOIN silver.games g ON g.game_pk = p.game_pk
            {stat.join_sql}
            WHERE ({stat.event_filter_sql}) AND ({stat.value_sql}) IS NOT NULL
              AND {pitch_filter} AND {_season_filter("p.game_year", seasons)}
            ORDER BY player_id, season, g.game_date, p.game_pk, p.at_bat_number, p.pitch_number
        """
    if pitch_types:
        raise ValueError(f"{stat.name!r} is a per-game grade; pitch_types do not apply")
    return f"""
        SELECT t.{stat.player_columns[entity]} AS player_id, t.season, t.game_pk,
               t.game_date, {stat.value_sql} AS value
        FROM {stat.source} t
        JOIN silver.games g ON g.game_pk = t.game_pk
        WHERE ({stat.event_filter_sql}) AND {_season_filter("t.season", seasons)}
        ORDER BY player_id, t.season, g.game_date, t.game_pk
    """


def load_events(
    name: str,
    entity: Entity,
    seasons: Sequence[int] | None = None,
    pitch_types: Sequence[str] | None = None,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """The events of stat ``name`` for ``entity``, in game and pitch order.

    Columns ``player_id``, ``season``, ``game_pk``, ``game_date`` and ``value``.
    """
    stat = stat_definition(name, entity)
    with _warehouse(connection) as warehouse:
        if woba_weight_sql() in stat.value_sql:
            missing = seasons_without_woba_weights(warehouse, seasons)
            if missing:
                raise ValueError(f"{name!r} needs WOBA_WEIGHTS for seasons {missing}")
        sql = events_sql(stat, entity, seasons, pitch_types)
        return _reused(sql, lambda: warehouse.execute(sql).df())


def load_game_totals(
    name: str,
    entity: Entity,
    seasons: Sequence[int] | None = None,
    pitch_types: Sequence[str] | None = None,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """:func:`load_events` with one row per player and game, for means over any set of games.

    Columns ``player_id``, ``season``, ``game_pk``, ``total`` (the sum of the values), ``valued``
    (the events with a value) and ``events``.
    """

    def load() -> pd.DataFrame:
        events = load_events(name, entity, seasons, pitch_types, connection)
        by_game = events.groupby(["player_id", "season", "game_pk"], sort=False)["value"]
        return by_game.agg(total="sum", valued="count", events="size").reset_index()

    sql = events_sql(stat_definition(name, entity), entity, seasons, pitch_types)
    return _reused(("game totals", sql), load)


def seasons_without_woba_weights(
    connection: duckdb.DuckDBPyConnection, seasons: Sequence[int] | None = None
) -> list[int]:
    """Seasons in ``silver.pitches`` (among ``seasons``) with no row in :data:`WOBA_WEIGHTS`."""
    rows = connection.execute(
        f"SELECT DISTINCT game_year FROM silver.pitches WHERE {_season_filter('game_year', seasons)}"
    ).fetchall()
    return sorted(
        int(year) for (year,) in rows if year is not None and int(year) not in WOBA_WEIGHTS
    )


def player_games_sql(entity: Entity, seasons: Sequence[int] | None = None) -> str:
    """SQL numbering each player's games of a season by start time (1 = his first)."""
    return f"""
        WITH games AS (
            SELECT DISTINCT p.{entity} AS player_id, p.game_year AS season, p.game_pk
            FROM silver.pitches p WHERE {_season_filter("p.game_year", seasons)}
        )
        SELECT games.player_id, games.season, games.game_pk,
               row_number() OVER (
                   PARTITION BY games.player_id, games.season ORDER BY g.game_date, games.game_pk
               ) AS game_number
        FROM games JOIN silver.games g ON g.game_pk = games.game_pk
    """


def load_player_games(
    entity: Entity,
    seasons: Sequence[int] | None = None,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Each player-season's games in the role (``game_number`` 1, 2, … in date order)."""
    sql = player_games_sql(entity, seasons)
    with _warehouse(connection) as warehouse:
        return _reused(sql, lambda: warehouse.execute(sql).df())


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------
def _event_matrix(
    events: pd.DataFrame, width: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Player-seasons × their first ``width`` events (NaN-padded), and each one's event count."""
    groups = events.groupby(["player_id", "season"], sort=False).ngroup().to_numpy()
    position = events.groupby(["player_id", "season"], sort=False).cumcount().to_numpy()
    counts = np.bincount(groups)
    matrix = np.full((counts.size, width), np.nan)
    kept = position < width
    matrix[groups[kept], position[kept]] = events["value"].to_numpy(dtype=float)[kept]
    return matrix, counts


def cronbach_alpha(items: NDArray[np.float64]) -> float:
    """Cronbach's alpha of a players × items matrix (no missing values)."""
    item_count = items.shape[1]
    total_variance = float(items.sum(axis=1).var(ddof=1))
    if item_count < 2 or total_variance == 0:
        return float("nan")
    item_variance = float(items.var(axis=0, ddof=1).sum())
    return item_count / (item_count - 1) * (1 - item_variance / total_variance)


def split_half_reliability(items: NDArray[np.float64]) -> float:
    """Odd- vs even-numbered item means, correlated and stepped up by Spearman–Brown."""
    if items.shape[1] < 2:
        return float("nan")
    odd, even = items[:, 0::2].mean(axis=1), items[:, 1::2].mean(axis=1)
    if odd.std() == 0 or even.std() == 0:
        return float("nan")
    half_correlation = float(np.corrcoef(odd, even)[0, 1])
    return 2 * half_correlation / (1 + half_correlation)


def default_sample_sizes(unit: Unit, points: int = 60, entity: Entity = "pitcher") -> list[int]:
    """An evenly spaced grid from 2 up to a season's worth of ``unit`` events.

    A season's worth of games depends on the player: at most 35 starts for a pitcher (the
    game-level pitcher grades cover starts only), up to 162 games for a batter. Sizes with
    fewer than ``min_players`` player-seasons are dropped later, so curves end where data does.
    """
    largest = (
        BATTER_MAX_GAMES if unit == "game" and entity == "batter" else DEFAULT_MAX_SAMPLE[unit]
    )
    grid = np.unique(np.round(np.linspace(2, largest, points)).astype(int))
    return [int(size) for size in grid]


def reliability_curve(
    events: pd.DataFrame,
    sample_sizes: Sequence[int],
    method: ReliabilityMethod = "both",
    min_players: int = MIN_PLAYERS,
) -> pd.DataFrame:
    """Reliability at each sample size from ``events`` (as returned by :func:`load_events`).

    At size *n*, the player-seasons with at least *n* events contribute their first *n*.
    Returns ``n``, ``players``, ``alpha`` and ``split_half`` (the method not asked for is
    ``NaN``); sizes with fewer than ``min_players`` player-seasons are dropped.
    """
    sizes = sorted({int(size) for size in sample_sizes if size >= 2})
    if not sizes or events.empty:
        return pd.DataFrame(columns=["n", "players", "alpha", "split_half"])
    matrix, counts = _event_matrix(events, sizes[-1])
    rows = []
    for size in sizes:
        eligible = counts >= size
        players = int(eligible.sum())
        if players < min_players:
            continue
        items = matrix[eligible, :size]
        rows.append(
            {
                "n": size,
                "players": players,
                "alpha": cronbach_alpha(items) if method in ("alpha", "both") else float("nan"),
                "split_half": (
                    split_half_reliability(items)
                    if method in ("split_half", "both")
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows, columns=["n", "players", "alpha", "split_half"])


def stabilization(
    stats: Sequence[str],
    entity: Entity,
    sample_sizes: Sequence[int] | None = None,
    method: ReliabilityMethod = "both",
    seasons: Sequence[int] | None = None,
    pitch_types: Sequence[str] | None = None,
    min_players: int = MIN_PLAYERS,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Reliability curves of ``stats`` for ``entity``.

    Columns ``stat``, ``unit``, ``n``, ``players``, ``alpha`` and ``split_half``. Without
    ``sample_sizes`` each stat uses its unit's default grid (:func:`default_sample_sizes`).
    """
    curves = []
    with _warehouse(connection) as warehouse:
        for name in stats:
            stat = stat_definition(name, entity)
            events = load_events(name, entity, seasons, pitch_types, warehouse)
            sizes = (
                sample_sizes
                if sample_sizes is not None
                else default_sample_sizes(stat.unit, entity=entity)
            )
            curve = reliability_curve(events, sizes, method, min_players)
            curves.append(curve.assign(stat=name, unit=stat.unit))
    columns = ["stat", "unit", "n", "players", "alpha", "split_half"]
    return (
        pd.concat(curves, ignore_index=True)[columns] if curves else pd.DataFrame(columns=columns)
    )


def stabilization_point(
    curves: pd.DataFrame, threshold: float = 0.5, method: Literal["alpha", "split_half"] = "alpha"
) -> pd.Series[float]:
    """Per stat, the smallest sample size whose ``method`` reliability reaches ``threshold``.

    ``NaN`` when the curve never reaches it.
    """
    points: dict[str, float] = {}
    for name, curve in curves.groupby("stat", sort=False):
        reached = curve.loc[curve[method] >= threshold, "n"]
        points[str(name)] = float(reached.min()) if not reached.empty else float("nan")
    return pd.Series(points, name=f"n_at_{method}_{threshold:g}")


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
class TopPercent(BaseModel):
    """Aggregate a player's events by the mean of his top ``percent``% (e.g. "best speed")."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    percent: float = Field(gt=0, le=100)


Aggregate: TypeAlias = Literal["mean"] | TopPercent


class SampleBin(BaseModel):
    """A group of player-seasons by window sample size, e.g. ``SampleBin(label="100+ BBE", low=100)``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    label: str
    low: int = Field(ge=0)
    high: int | None = None
    """Inclusive upper bound; ``None`` = no upper bound."""


ALL_SAMPLES: Final[SampleBin] = SampleBin(label="all", low=0)


def top_percent_mean(values: NDArray[np.float64], percent: float) -> float:
    """The mean of the largest ``percent``% of ``values`` (at least one value)."""
    keep = max(1, math.ceil(values.size * percent / 100))
    return float(np.sort(values)[::-1][:keep].mean())


Z_95: Final[float] = NormalDist().inv_cdf(0.975)
"""Two-sided 95% normal critical value."""


def correlation_with_interval(
    first: NDArray[np.float64], second: NDArray[np.float64]
) -> tuple[float, float, float]:
    """Pearson r of two paired arrays with a Fisher-z 95% interval (``NaN`` below four pairs).

    Returns:
        ``(r, interval_low, interval_high)``.
    """
    if first.size < 4 or first.std() == 0 or second.std() == 0:
        return float("nan"), float("nan"), float("nan")
    correlation = float(np.corrcoef(first, second)[0, 1])
    fisher_z = math.atanh(max(min(correlation, 0.999999), -0.999999))
    half_width = Z_95 / math.sqrt(first.size - 3)
    return correlation, math.tanh(fisher_z - half_width), math.tanh(fisher_z + half_width)


def summarize(events: pd.DataFrame, aggregate: Aggregate, keys: Sequence[str]) -> pd.DataFrame:
    """Per group of ``keys``: the aggregated ``value`` and the number of ``events``.

    ``events`` has one row per event (:func:`load_events`) or, for a mean, one row per game
    (:func:`load_game_totals`).
    """
    keys = list(keys)
    if "valued" in events:
        if aggregate != "mean":
            raise ValueError("game totals give means only: pass the events")
        sums = events.groupby(keys)[["total", "valued", "events"]].sum()
        return pd.DataFrame({"value": sums["total"] / sums["valued"], "events": sums["events"]})
    counts = events.groupby(keys)["value"].size()
    if aggregate == "mean":
        values = events.groupby(keys)["value"].mean()
    else:
        # the top p% of each group: rank values high to low and keep ceil(n * p / 100) of them
        ordered = events.sort_values([*keys, "value"], ascending=[*([True] * len(keys)), False])
        rank = ordered.groupby(keys).cumcount().to_numpy() + 1
        size = ordered.groupby(keys)["value"].transform("size").to_numpy()
        keep = rank <= np.maximum(1, np.ceil(size * aggregate.percent / 100))
        values = ordered[keep].groupby(keys)["value"].mean()
    return pd.DataFrame({"value": values, "events": counts})


def _with_game_numbers(events: pd.DataFrame, player_games: pd.DataFrame) -> pd.DataFrame:
    """``events`` with each game's number in the player's season and the season's last number."""
    if "game_number" in events:
        return events
    last = player_games.groupby(["player_id", "season"])["game_number"].transform("max")
    numbered = player_games[["player_id", "season", "game_pk", "game_number"]]
    return events.merge(numbered.assign(season_games=last), on=["player_id", "season", "game_pk"])


def paired_samples(
    stat_events: pd.DataFrame,
    target_events: pd.DataFrame,
    horizon: Horizon,
    window_games: int | None = None,
    player_games: pd.DataFrame | None = None,
    aggregate: Aggregate = "mean",
) -> pd.DataFrame:
    """One row per player-season: the stat over the window and the target over the horizon.

    ``horizon="next_season"``: the stat over season *s* and the target over season *s* + 1.
    An integer horizon *N*: the stat over the player's games 1…``window_games`` and the
    target over the next *N* games, in season; only player-seasons with at least
    ``window_games`` + *N* games count, so every horizon is complete. Columns:
    ``player_id``, ``season``, ``x``, ``x_events``, ``y``, ``y_events``.
    """
    keys = ["player_id", "season"]
    if horizon == "next_season":
        window = summarize(stat_events, aggregate, keys)
        following = summarize(target_events, "mean", keys).reset_index()
        following["season"] -= 1
        following = following.set_index(keys)
    else:
        if window_games is None or player_games is None:
            raise ValueError("an in-season horizon needs window_games and player_games")
        stat_rows = _with_game_numbers(stat_events, player_games)
        target_rows = _with_game_numbers(target_events, player_games)
        complete = stat_rows["season_games"] >= window_games + horizon
        in_window = stat_rows[complete & (stat_rows["game_number"] <= window_games)]
        in_horizon = target_rows[
            target_rows["game_number"].between(window_games + 1, window_games + horizon)
        ]
        window = summarize(in_window, aggregate, keys)
        following = summarize(in_horizon, "mean", keys)
    paired = window.join(following, lsuffix="_x", rsuffix="_y", how="inner").reset_index()
    return paired.rename(
        columns={"value_x": "x", "events_x": "x_events", "value_y": "y", "events_y": "y_events"}
    )


def _correlate(
    paired: pd.DataFrame, bin_: SampleBin, min_horizon_events: int, min_players: int
) -> dict[str, float | int | str]:
    in_bin = paired["x_events"] >= bin_.low
    if bin_.high is not None:
        in_bin &= paired["x_events"] <= bin_.high
    qualifying = paired[in_bin & (paired["y_events"] >= min_horizon_events)]
    correlation, low, high = correlation_with_interval(
        qualifying["x"].to_numpy(float), qualifying["y"].to_numpy(float)
    )
    if len(qualifying) < min_players:
        correlation = low = high = float("nan")
    return {
        "bin": bin_.label,
        "players": len(qualifying),
        "r": correlation,
        "ci_low": low,
        "ci_high": high,
    }


def predictive_power(
    stats: Sequence[str],
    entity: Entity,
    horizon: Horizon,
    target: str | None = None,
    window_games: Sequence[int] = (10, 20, 40, 60, 81),
    aggregate: Aggregate = "mean",
    min_window_events: int = 1,
    min_horizon_events: int = 1,
    sample_bins: Sequence[SampleBin] | None = None,
    seasons: Sequence[int] | None = None,
    pitch_types: Sequence[str] | None = None,
    min_players: int = MIN_PLAYERS,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """How well each stat predicts ``target`` (default: itself) over ``horizon``.

    ``horizon`` is ``"next_season"`` or a number of games *N*; with *N*, one row per window
    length in ``window_games`` (the player's first *K* games, then the next *N*). Player-
    seasons need ``min_window_events`` stat events in the window (or the ``sample_bins``
    range) and ``min_horizon_events`` target events in the horizon. Returns ``stat``,
    ``target``, ``window``, ``horizon``, ``bin``, ``players``, ``r``, ``ci_low``, ``ci_high``.
    """
    bins = list(sample_bins) if sample_bins else [SampleBin(label="all", low=min_window_events)]
    load_stat = load_game_totals if aggregate == "mean" else load_events
    rows: list[dict[str, float | int | str]] = []
    with _warehouse(connection) as warehouse:
        games = None if horizon == "next_season" else load_player_games(entity, seasons, warehouse)
        for name in stats:
            target_name = target or name
            stat_events = load_stat(name, entity, seasons, pitch_types, warehouse)
            target_events = (
                stat_events
                if target_name == name
                else load_game_totals(target_name, entity, seasons, pitch_types, warehouse)
            )
            if games is not None:  # once for every window
                stat_events = _with_game_numbers(stat_events, games)
                target_events = _with_game_numbers(target_events, games)
            windows: Sequence[int | None] = [None] if horizon == "next_season" else window_games
            for window in windows:
                paired = paired_samples(
                    stat_events, target_events, horizon, window, games, aggregate
                )
                for bin_ in bins:
                    result = _correlate(paired, bin_, min_horizon_events, min_players)
                    rows.append(
                        {
                            "stat": name,
                            "target": target_name,
                            "window": "season" if window is None else window,
                            "horizon": horizon,
                            **result,
                        }
                    )
    return pd.DataFrame(rows)


def season_to_season(
    stats: Sequence[str],
    entity: Entity,
    target: str | None = None,
    min_target_events: int = SEASON_MINIMUM_EVENTS["pa"],
    seasons: Sequence[int] | None = None,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """A full season of each stat against the next season (:func:`predictive_power` rows).

    Each stat needs a full season in its own unit (:func:`season_minimum_events`), so a mix
    of stats counted in plate appearances, pitches, batted balls or games is compared on the
    same playing time. With ``target=None`` each stat is compared with itself and needs the
    same minimum next season; otherwise ``target`` needs ``min_target_events`` of its own
    unit next season. Rows come back in the order of ``stats``.
    """
    by_minimum: dict[int, list[str]] = {}
    for name in stats:
        by_minimum.setdefault(season_minimum_events(name, entity), []).append(name)
    frames = [
        predictive_power(
            names,
            entity,
            horizon="next_season",
            target=target,
            min_window_events=minimum,
            min_horizon_events=minimum if target is None else min_target_events,
            seasons=seasons,
            connection=connection,
        )
        for minimum, names in by_minimum.items()
    ]
    results = pd.concat(frames, ignore_index=True)
    order = {name: position for position, name in enumerate(stats)}
    return results.sort_values("stat", key=lambda column: column.map(order)).reset_index(drop=True)


def threshold_curve(
    stat: str,
    target: str,
    entity: Entity = "batter",
    percentiles: Sequence[float] = tuple(range(1, 101)),
    horizon: Horizon = "next_season",
    window_games: int | None = None,
    sample_bins: Sequence[SampleBin] = (
        SampleBin(label="100+ BBE", low=100),
        SampleBin(label="30-110 BBE", low=30, high=110),
    ),
    min_horizon_events: int = 50,
    seasons: Sequence[int] | None = None,
    min_players: int = MIN_PLAYERS,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """The "exit velo" sweep: ``stat`` as the mean of each player's top *p*% events.

    For each *p* in ``percentiles``, correlated with ``target`` over ``horizon``. Returns
    ``percentile``, ``bin``, ``players``, ``r``, ``ci_low`` and ``ci_high``.
    """
    rows = []
    with _warehouse(connection) as warehouse:
        stat_events = load_events(stat, entity, seasons, None, warehouse)
        target_events = load_events(target, entity, seasons, None, warehouse)
        games = None if horizon == "next_season" else load_player_games(entity, seasons, warehouse)
    for percent in percentiles:
        paired = paired_samples(
            stat_events,
            target_events,
            horizon,
            window_games,
            games,
            TopPercent(percent=float(percent)),
        )
        for bin_ in sample_bins:
            rows.append(
                {"percentile": percent, **_correlate(paired, bin_, min_horizon_events, min_players)}
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots (FanGraphs style)
# ---------------------------------------------------------------------------
BACKGROUND_COLOR: Final[str] = "#ffffff"
TEXT_COLOR: Final[str] = "#444444"
TITLE_COLOR: Final[str] = "#222222"
GRID_COLOR: Final[str] = "#ececec"
REFERENCE_LINE_COLOR: Final[str] = "#d62728"
"""Red, for the dashed reliability reference lines (alpha = 0.5 and 0.7 by default)."""
SERIES_COLORS: Final[tuple[str, ...]] = (
    "#2a9fd6", "#3b5998", "#8c564b", "#5cb85c", "#f0ad4e", "#8e44ad", "#16a085", "#7f8c8d",
)  # fmt: skip
"""Series colours, none of them red so no line is mistaken for a reference line."""
SERIES_LINE_STYLES: Final[tuple[str, ...]] = ("-", ":", "-.")
"""Solid for the first round of colours, then dotted, then dash-dot, so up to 24 series stay
distinct. Never ``"--"``, which marks the reference lines."""


def series_style(index: int) -> tuple[str, str]:
    """Colour and line style of the ``index``-th series (0-based)."""
    colors = len(SERIES_COLORS)
    return SERIES_COLORS[index % colors], SERIES_LINE_STYLES[
        (index // colors) % len(SERIES_LINE_STYLES)
    ]


INTERVAL_ALPHA: Final[float] = 0.15
"""Opacity of the confidence bands."""
NEGATIVE_MARGIN: Final[float] = 0.02
"""Room left under the lowest reliability when a curve dips below 0."""


def _style(
    axis: Axes,
    title: str | None,
    subtitle: str | None,
    x_label: str,
    y_label: str,
    title_loc: Literal["left", "center"] = "left",
) -> None:
    """The minimal theme: no frame or tick marks, a faint grid behind the data, quiet labels."""
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(color=GRID_COLOR, linewidth=0.6)
    axis.tick_params(length=0, labelsize=9, labelcolor=TEXT_COLOR)
    axis.set_xlabel(x_label, color=TEXT_COLOR)
    axis.set_ylabel(y_label, color=TEXT_COLOR)
    if title:
        axis.set_title(
            f"{title}\n{subtitle}" if subtitle else title,
            loc=title_loc,
            fontsize=13,
            fontweight="bold",
            color=TITLE_COLOR,
        )


class LineEnd(BaseModel):
    """Where a line ends, and the label to write there."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    x: float
    y: float
    label: str
    color: str


LABEL_GAP: Final[float] = 0.035
"""Smallest vertical gap between two end labels, as a fraction of the y-axis range."""


def _label_line_ends(
    axis: Axes, ends: Sequence[LineEnd], low: float = 0.0, high: float = 1.0
) -> None:
    """Write each label just right of its line's end, spread so no two overlap inside [low, high]."""
    gap = LABEL_GAP * (high - low)
    ordered = sorted(ends, key=lambda end: end.y)
    positions = [end.y for end in ordered]
    for index in range(1, len(positions)):  # push up past the label below
        positions[index] = max(positions[index], positions[index - 1] + gap)
    positions[-1:] = [min(positions[-1], high - gap / 2)] if positions else []
    for index in range(len(positions) - 2, -1, -1):  # then back down under the label above
        positions[index] = min(positions[index], positions[index + 1] - gap)
    for end, label_y in zip(ordered, positions, strict=True):
        axis.annotate(
            end.label, (end.x, label_y), xytext=(6, 0), textcoords="offset points",
            fontsize=9, va="center", color=end.color,
        )  # fmt: skip


def _use_end_labels(ends: Sequence[LineEnd], labels: Literal["auto", "end", "legend"]) -> bool:
    """End labels for a few lines finishing together (FanGraphs style); otherwise a legend."""
    if labels != "auto":
        return labels == "end"
    if not ends or len(ends) > 4:
        return False
    finish = [end.x for end in ends]
    return min(finish) >= 0.9 * max(finish)


def _finish(figure: Figure, save_path: str | Path | None) -> Figure:
    figure.tight_layout()
    if save_path is not None:
        figure.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BACKGROUND_COLOR)
    return figure


CROSSING_LABEL_FLIP: Final[float] = 0.85
"""Past this fraction of the x-axis a crossing's label goes left of its dot, inside the panel."""


def _mark_crossings(
    axis: Axes,
    curve: pd.DataFrame,
    measure: str,
    levels: Sequence[float],
    color: str,
    above: bool = False,
) -> None:
    """Dot where ``curve`` first reaches each level, labelled with that sample size.

    Call it after the x-axis limits are set: a label near the right edge goes left of its
    dot so it stays in the panel. ``above`` puts the labels above the dots instead of below,
    so two measures crossing at the same sample size don't print over each other.
    """
    low, high = axis.get_xlim()
    log = axis.get_xscale() == "log"
    marked: set[float] = set()
    for level in levels:
        reached = curve.loc[curve[measure] >= level]
        if reached.empty:
            continue
        sample_size, value = float(reached["n"].iloc[0]), float(reached[measure].iloc[0])
        if sample_size in marked:  # already past both levels at this sample: one dot, one label
            continue
        marked.add(sample_size)
        axis.plot([sample_size], [value], marker="o", markersize=6, color=color, markeredgecolor="white",
                  linestyle="none", zorder=3, label="_nolegend_")  # fmt: skip
        position = (
            (math.log(sample_size) - math.log(low)) / (math.log(high) - math.log(low))
            if log
            else (sample_size - low) / (high - low)
        )
        left = position > CROSSING_LABEL_FLIP
        axis.annotate(f"{sample_size:g}", (sample_size, value), xytext=(-5 if left else 5, 5 if above else -11),
                      textcoords="offset points", ha="right" if left else "left",
                      fontsize=8, color=color)  # fmt: skip


def _draw_references_and_labels(
    axis: Axes,
    ends: Sequence[LineEnd],
    labels: Literal["auto", "end", "legend"],
    reference_levels: Sequence[float],
    reference_legend: bool,
    y_low: float,
) -> None:
    """Red dashed reference lines, then end labels or a legend (references listed if asked)."""
    for level in reference_levels:
        axis.axhline(
            level,
            color=REFERENCE_LINE_COLOR,
            linestyle="--",
            linewidth=1.2,
            label=f"α = {level:g}" if reference_legend else "_nolegend_",
        )
    end_labels = _use_end_labels(ends, labels)
    if end_labels:
        _label_line_ends(axis, ends, low=y_low)
    if end_labels and not (reference_legend and reference_levels):
        return
    # with end labels the legend lists only the reference lines
    handles = [
        line
        for line in axis.get_lines()
        if not str(line.get_label()).startswith("_")
        and (not end_labels or line.get_linestyle() == "--")
    ]
    axis.legend(
        handles=handles, loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT_COLOR
    )


def _check_x_max(x_max: float | None) -> None:
    """Refuse an ``x_max`` that is not a positive, finite number (``None`` means no cut)."""
    if x_max is not None and not (math.isfinite(x_max) and x_max > 0):
        raise ValueError(f"x_max must be a positive, finite number, not {x_max}")


def _set_sample_axis(
    axis: Axes, x_scale: Literal["linear", "log"], x_max: float | None, smallest: float
) -> None:
    """Linear from 0, or logarithmic from the smallest sample; cut at ``x_max`` if given."""
    if x_scale == "log":
        axis.set_xscale("log")
        axis.set_xlim(left=smallest)
    else:
        axis.set_xlim(left=0)
    if x_max is not None:
        axis.set_xlim(right=x_max)


def plot_stabilization(
    curves: pd.DataFrame,
    method: ReliabilityMethod = "alpha",
    title: str | None = "Reliability",
    subtitle: str | None = None,
    reference_levels: Sequence[float] = (0.5, 0.7),
    labels: Literal["auto", "end", "legend"] = "auto",
    title_loc: Literal["left", "center"] = "left",
    reference_legend: bool = False,
    mark_crossings: bool = False,
    x_scale: Literal["linear", "log"] = "linear",
    x_max: float | None = None,
    line_width: float = 2.2,
    save_path: str | Path | None = None,
) -> Figure:
    """Reliability vs sample size, one labelled line per stat (two panels for ``"both"``).

    ``labels="auto"`` writes each stat's name at the end of its line when there are at most
    four lines finishing at about the same sample size (FanGraphs style), and uses a legend
    otherwise.

    When the stats count different units (PA, batted balls, swings…), each label names its unit.
    ``reference_levels`` (default alpha = 0.5 and 0.7) are drawn as red dashed lines. The
    y-axis runs from 0 to 1, extended below 0 when a curve dips negative so no point is hidden.

    Layout options: ``title_loc`` places the title; ``reference_legend`` lists the reference
    lines ("α = 0.5", …) in a legend; ``mark_crossings`` dots the first sample size at which
    each curve reaches each reference level and labels it; ``x_scale="log"`` spreads the small
    samples; ``x_max`` shows only samples up to that size; ``line_width`` sets the curves'.

    Raises:
        ValueError: If the curves have no values for a requested method (e.g. a split-half
            chart of curves computed with ``method="alpha"``), ``x_max`` is below every sample
            size, or ``line_width`` is not positive.
    """
    import matplotlib.pyplot as plt

    methods: list[Literal["alpha", "split_half"]] = (
        ["alpha", "split_half"] if method == "both" else [method]
    )
    _require_measures(curves, methods)
    if line_width <= 0:
        raise ValueError(f"line_width must be positive, not {line_width}")
    _check_x_max(x_max)
    shown = curves if x_max is None else curves.loc[curves["n"] <= x_max]
    if shown.empty:
        raise ValueError(
            f"x_max={x_max} is below the smallest sample size ({curves['n'].min()}); nothing to plot"
        )
    # the y-axis runs 0 to 1, and below 0 when a reliability is negative (noise at tiny n)
    lowest = float(np.nanmin(shown[methods].to_numpy(dtype=float)))
    y_low = 0.0 if lowest >= 0 else lowest - NEGATIVE_MARGIN
    figure, axes = plt.subplots(1, len(methods), figsize=(7 * len(methods), 6), squeeze=False)
    figure.set_facecolor(BACKGROUND_COLOR)
    units: list[Unit] = list(curves["unit"].unique()) if "unit" in curves else []
    mixed_units = len(units) > 1
    x_label = (
        "Events (each stat's own unit)"
        if mixed_units
        else UNIT_LABELS[units[0]]
        if units
        else "Events"
    )
    for axis, measure in zip(axes[0], methods, strict=True):
        ends: list[LineEnd] = []
        for index, (name, curve) in enumerate(shown.groupby("stat", sort=False)):
            color, style = series_style(index)
            label = (
                f"{name} ({UNIT_SHORT_LABELS[curve['unit'].iloc[0]]})" if mixed_units else str(name)
            )
            axis.plot(
                curve["n"], curve[measure], color=color, linestyle=style, linewidth=line_width,
                label=label,
            )  # fmt: skip
            last = curve.dropna(subset=[measure]).tail(1)
            if not last.empty:
                ends.append(
                    LineEnd(
                        x=float(last["n"].iloc[0]),
                        y=float(last[measure].iloc[0]),
                        label=label,
                        color=color,
                    )
                )
        _draw_references_and_labels(axis, ends, labels, reference_levels, reference_legend, y_low)
        axis.set_ylim(y_low, 1)
        _set_sample_axis(axis, x_scale, x_max, float(shown["n"].min()))
        if mark_crossings:
            for index, (_, curve) in enumerate(shown.groupby("stat", sort=False)):
                _mark_crossings(axis, curve, measure, reference_levels, series_style(index)[0])
        label = "Alpha" if measure == "alpha" else "Split-half reliability (Spearman-Brown)"
        _style(axis, title if axis is axes[0][0] else None, subtitle, x_label, label, title_loc)
    return _finish(figure, save_path)


def _require_measures(curves: pd.DataFrame, methods: Sequence[str]) -> None:
    """Refuse a chart of a reliability measure the curves have no values for."""
    for measure in methods:
        if measure not in curves or curves[measure].isna().all():
            raise ValueError(
                f"the curves have no {measure} values; compute them with "
                f"stabilization(..., method={measure!r}) or method='both'"
            )


GRID_HEADER_INCHES: Final[float] = 1.05
"""Space above the panels of :func:`plot_stabilization_grid`: title, subtitle and legend."""
MEASURE_STYLES: Final[dict[str, tuple[str, str, str]]] = {
    "alpha": ("Alpha", "-", SERIES_COLORS[0]),
    "split_half": ("Split-half", ":", SERIES_COLORS[2]),
}
"""Legend label, line style and colour of each measure in :func:`plot_stabilization_grid`."""


class GridLayout(NamedTuple):
    """A grid figure, its visible panels in reading order, and its height and header (inches)."""

    figure: Figure
    panels: list[Axes]
    header: float
    height: float


def _grid_layout(
    count: int, columns: int, panel_size: tuple[float, float], has_title: bool
) -> GridLayout:
    """``count`` panels, ``columns`` per row, sharing the y-axis; unused slots hidden."""
    import matplotlib.pyplot as plt

    if columns < 1:
        raise ValueError(f"columns must be at least 1, not {columns}")
    columns = min(columns, count)  # a short grid is only as wide as its panels
    rows = math.ceil(count / columns)
    header = GRID_HEADER_INCHES if has_title else GRID_HEADER_INCHES / 2  # title, then legend
    height = panel_size[1] * rows + header
    figure, axes = plt.subplots(
        rows, columns, figsize=(panel_size[0] * columns, height), squeeze=False, sharey=True
    )
    figure.set_facecolor(BACKGROUND_COLOR)
    flat = list(axes.ravel())
    for axis in flat[count:]:
        axis.set_visible(False)
    return GridLayout(figure, flat[:count], header, height)


def _finish_grid(
    layout: GridLayout,
    handles: Sequence[Artist],
    title: str | None,
    subtitle: str | None,
    save_path: str | Path | None,
) -> Figure:
    """Title, then the shared legend, then the panels, at fixed inches from the top."""
    figure, header, height = layout.figure, layout.header, layout.height
    if title:
        figure.suptitle(
            f"{title}\n{subtitle}" if subtitle else title,
            y=1 - 0.1 / height,
            va="top",
            fontsize=14,
            fontweight="bold",
            color=TITLE_COLOR,
        )
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        fontsize=12,
        labelcolor=TEXT_COLOR,
        bbox_to_anchor=(0.5, 1 - (header - 0.37) / height),
    )
    figure.tight_layout(h_pad=0.8, w_pad=0.6)
    # tight_layout spreads spare height into the top margin; pin the panels just under the
    # legend instead (0.25 in leaves room for the first row's panel titles)
    figure.subplots_adjust(top=1 - (header + 0.25) / height)
    if save_path is not None:
        figure.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BACKGROUND_COLOR)
    return figure


def _style_panel(axis: Axes, name: str, x_label: str, y_label: str = "") -> None:
    """The minimal theme for one grid panel, titled ``name``."""
    _style(axis, None, None, x_label, y_label)
    axis.xaxis.label.set_fontsize(8)
    axis.set_title(name, fontsize=10, color=TITLE_COLOR)


def _cut_samples(
    curves: pd.DataFrame, x_max: float | Mapping[Unit, float] | None
) -> tuple[pd.DataFrame, dict[str, float | None]]:
    """The curves up to each stat's ``x_max`` (one number, or a limit per unit), and the limits.

    Raises:
        ValueError: If a limit is not a positive, finite number, names an unknown unit, or
            leaves a stat with no sample sizes.
    """
    if isinstance(x_max, Mapping):
        unknown = set(x_max) - set(UNIT_LABELS)
        if unknown:
            raise ValueError(
                f"unknown units in x_max: {sorted(unknown)}; use {sorted(UNIT_LABELS)}"
            )
    limits: dict[str, float | None] = {}
    kept = []
    for name, curve in curves.groupby("stat", sort=False):
        unit = curve["unit"].iloc[0] if "unit" in curve else None
        if isinstance(x_max, Mapping):
            limit = x_max.get(unit) if unit is not None else None
        else:
            limit = x_max
        _check_x_max(limit)
        part = curve if limit is None else curve.loc[curve["n"] <= limit]
        if part.empty:
            raise ValueError(
                f"x_max={limit} is below {name}'s smallest sample size ({curve['n'].min()})"
            )
        limits[str(name)] = limit
        kept.append(part)
    return pd.concat(kept), limits


def plot_stabilization_grid(
    curves: pd.DataFrame,
    method: ReliabilityMethod = "alpha",
    columns: int = 5,
    title: str | None = "Reliability",
    subtitle: str | None = None,
    reference_levels: Sequence[float] = (0.5, 0.7),
    mark_crossings: bool = False,
    x_scale: Literal["linear", "log"] = "linear",
    x_max: float | Mapping[Unit, float] | None = None,
    panel_size: tuple[float, float] = (3.2, 2.5),
    save_path: str | Path | None = None,
) -> Figure:
    """One small panel per stat, ``columns`` panels per row, tightly laid out.

    Each panel shows that stat's alpha (solid) and/or split-half (dotted) against its own
    unit's sample size, with the red dashed ``reference_levels``; one legend at the top
    names them. All panels share the y-axis (0 to 1, lower if a curve dips negative).
    ``mark_crossings`` dots the first sample reaching each reference level.

    The x-axis: ``x_scale="log"`` spreads out the small samples; ``x_max`` shows only
    samples up to that size, either one number for every panel or a limit per unit (e.g.
    ``{"pa": 200, "pitch": 500}``; units left out are not cut).

    Raises:
        ValueError: If ``columns`` is below 1, the curves are empty, a requested measure
            has no values, or ``x_max`` is not a positive finite number, names an unknown
            unit, or is below a panel's smallest sample size.
    """
    from matplotlib.lines import Line2D

    if curves.empty:
        raise ValueError("no curves to plot")
    methods: list[Literal["alpha", "split_half"]] = (
        ["alpha", "split_half"] if method == "both" else [method]
    )
    _require_measures(curves, methods)
    shown, limits = _cut_samples(curves, x_max)
    lowest = float(np.nanmin(shown[methods].to_numpy(dtype=float)))
    y_low = 0.0 if lowest >= 0 else lowest - NEGATIVE_MARGIN
    layout = _grid_layout(shown["stat"].nunique(), columns, panel_size, bool(title))
    for axis, (name, curve) in zip(layout.panels, shown.groupby("stat", sort=False), strict=True):
        for measure in methods:
            _, style, color = MEASURE_STYLES[measure]
            axis.plot(curve["n"], curve[measure], color=color, linestyle=style, linewidth=1.6)
        for level in reference_levels:
            axis.axhline(level, color=REFERENCE_LINE_COLOR, linestyle="--", linewidth=1.0)
        axis.set_ylim(y_low, 1)
        _set_sample_axis(axis, x_scale, limits[str(name)], float(curve["n"].min()))
        if mark_crossings:  # split-half labels above its dots, alpha's below
            for measure in methods:
                color = MEASURE_STYLES[measure][2]
                _mark_crossings(
                    axis, curve, measure, reference_levels, color, measure == "split_half"
                )
        unit = curve["unit"].iloc[0] if "unit" in curve else None
        _style_panel(axis, str(name), UNIT_LABELS[unit] if unit else "Events")
    handles = [
        Line2D(
            [],
            [],
            color=MEASURE_STYLES[method][2],
            linestyle=MEASURE_STYLES[method][1],
            label=MEASURE_STYLES[method][0],
        )
        for method in methods
    ] + [
        Line2D([], [], color=REFERENCE_LINE_COLOR, linestyle="--", label=f"α = {level:g}")
        for level in reference_levels
    ]  # fmt: skip
    return _finish_grid(layout, handles, title, subtitle, save_path)


PREDICTION_X_LABELS: Final[dict[str, str]] = {
    "window": "Window (first K games)",
    "percentile": "Threshold (percentile)",
    "horizon": "Horizon (games)",
}


def plot_prediction_grid(
    results: pd.DataFrame,
    x: Literal["window", "percentile", "horizon"] = "window",
    panel: Literal["stat", "bin", "target"] = "stat",
    series: Literal["stat", "bin", "target"] | None = None,
    columns: int = 5,
    title: str | None = "Predictive power",
    subtitle: str | None = None,
    x_label: str | None = None,
    y_label: str = "Correlation",
    show_interval: bool = True,
    panel_size: tuple[float, float] = (3.2, 2.5),
    save_path: str | Path | None = None,
) -> Figure:
    """One small panel per ``panel`` value (default: per stat), ``columns`` per row.

    Each panel plots the correlation ``r`` against ``x`` with its 95% interval shaded, one
    line per ``series`` value if given (e.g. ``series="bin"`` for sample-size groups). A
    panel for a stat predicting a different target is titled ``stat → target``. All panels
    share the y-axis, with a grey line at 0 when any correlation is negative; one legend at
    the top names the series.

    Raises:
        ValueError: If ``results`` is empty or ``columns`` is below 1.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    if results.empty:
        raise ValueError("no results to plot")
    series_values = list(results[series].unique()) if series else [None]
    layout = _grid_layout(results[panel].nunique(), columns, panel_size, bool(title))
    negative = bool((results[["r", "ci_low"]].min() < 0).any())
    for column_index, (axis, (name, rows)) in enumerate(
        zip(layout.panels, results.groupby(panel, sort=False), strict=True)
    ):
        for index, value in enumerate(series_values):
            line_rows = rows if value is None else rows[rows[series] == value]
            line_rows = line_rows.sort_values(x)
            color, style = series_style(index)
            axis.plot(line_rows[x], line_rows["r"], color=color, linestyle=style, linewidth=1.6)
            if show_interval:
                axis.fill_between(
                    line_rows[x], line_rows["ci_low"], line_rows["ci_high"], color=color,
                    alpha=INTERVAL_ALPHA, linewidth=0,
                )  # fmt: skip
        if negative:
            axis.axhline(0, color=TEXT_COLOR, linewidth=0.8)
        targets: list[str] = (
            [str(target) for target in rows["target"].unique()]
            if panel == "stat" and "target" in rows
            else []
        )
        label = f"{name} → {targets[0]}" if len(targets) == 1 and targets[0] != name else str(name)
        first_column = column_index % columns == 0
        _style_panel(
            axis, label, x_label or PREDICTION_X_LABELS[x], y_label if first_column else ""
        )
    handles: list[Artist] = [
        Line2D([], [], color=series_style(index)[0], linestyle=series_style(index)[1],
               label="Correlation" if value is None else str(value))
        for index, value in enumerate(series_values)
    ]  # fmt: skip
    if show_interval:
        handles.append(Patch(color=series_style(0)[0], alpha=INTERVAL_ALPHA, label="95% interval"))
    return _finish_grid(layout, handles, title, subtitle, save_path)


class StabilizationPlotOption(BaseModel):
    """One alpha chart layout for :func:`plot_stabilization_options`.

    ``name`` is appended to the subtitle; the other fields are passed to
    :func:`plot_stabilization`.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    labels: Literal["auto", "end", "legend"] = "auto"
    reference_levels: tuple[float, ...] = (0.5, 0.7)
    mark_crossings: bool = False
    x_scale: Literal["linear", "log"] = "linear"
    x_max: float | None = Field(default=None, gt=0)
    line_width: float = Field(default=2.2, gt=0)


STABILIZATION_PLOT_OPTIONS: Final[tuple[StabilizationPlotOption, ...]] = (
    StabilizationPlotOption(name="labels at line ends", labels="end"),
    StabilizationPlotOption(name="legend", labels="legend"),
    StabilizationPlotOption(name="stabilization points marked", mark_crossings=True),
    StabilizationPlotOption(name="log sample size", x_scale="log", mark_crossings=True),
    StabilizationPlotOption(name="first 150 events", x_max=150, mark_crossings=True),
    StabilizationPlotOption(
        name="references at 0.6 and 0.8", reference_levels=(0.6, 0.8), mark_crossings=True
    ),
    StabilizationPlotOption(name="thin lines", line_width=1.2, mark_crossings=True),
)
"""The alpha layouts :func:`plot_stabilization_options` draws by default."""


def plot_stabilization_options(
    curves: pd.DataFrame,
    options: Sequence[StabilizationPlotOption] = STABILIZATION_PLOT_OPTIONS,
    title: str | None = "Reliability",
    subtitle: str | None = None,
) -> list[Figure]:
    """Draw the alpha curves of ``curves`` once per option, to compare layouts.

    Every chart is alpha only, in the minimal theme, with a centred title and a legend for
    the red reference lines. Each figure's subtitle is ``subtitle`` followed by the option's
    name. Returns the figures in the order of ``options``; a notebook cell shows them all.
    """
    figures = []
    for option in options:
        label = f"{subtitle} · {option.name}" if subtitle else option.name
        figures.append(
            plot_stabilization(
                curves,
                method="alpha",
                title=title,
                subtitle=label,
                reference_levels=option.reference_levels,
                labels=option.labels,
                title_loc="center",
                reference_legend=True,
                mark_crossings=option.mark_crossings,
                x_scale=option.x_scale,
                x_max=option.x_max,
                line_width=option.line_width,
            )
        )
    return figures


def plot_prediction(
    results: pd.DataFrame,
    x: Literal["window", "percentile", "horizon"] = "window",
    series: Literal["stat", "bin", "target"] = "stat",
    title: str | None = "Predictive power",
    subtitle: str | None = None,
    x_label: str | None = None,
    y_label: str = "Correlation",
    show_interval: bool = False,
    save_path: str | Path | None = None,
) -> Figure:
    """Correlation vs ``x`` with one line per ``series`` and a legend on top."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 6))
    figure.set_facecolor(BACKGROUND_COLOR)
    for index, (name, rows) in enumerate(results.groupby(series, sort=False)):
        color, style = series_style(index)
        rows = rows.sort_values(x)
        axis.plot(rows[x], rows["r"], color=color, linestyle=style, linewidth=2.2, label=str(name))
        if show_interval:
            axis.fill_between(
                rows[x], rows["ci_low"], rows["ci_high"], color=color, alpha=INTERVAL_ALPHA
            )
    axis.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, labelcolor=TEXT_COLOR
    )
    default_labels = {
        "window": "Window (first K games)",
        "percentile": "Threshold (percentile)",
        "horizon": "Horizon (games)",
    }
    _style(axis, None, None, x_label or default_labels[x], y_label)
    if title:
        figure.suptitle(
            f"{title}\n{subtitle}" if subtitle else title,
            x=0.02,
            ha="left",
            fontsize=13,
            fontweight="bold",
            color=TITLE_COLOR,
        )
    return _finish(figure, save_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """List the registered stats or print stabilization points.

    ``--list`` lists them; ``--stabilize`` prints where each named stat reaches the
    ``--threshold`` reliability.
    """
    parser = argparse.ArgumentParser(description="Stat stabilization and predictive power")
    parser.add_argument("--list", action="store_true", help="list the registered stats")
    parser.add_argument("--stabilize", nargs="+", metavar="STAT", help="print stabilization points")
    parser.add_argument("--entity", choices=["batter", "pitcher"], default=None)
    parser.add_argument("--threshold", type=float, nargs="+", default=[0.5, 0.7])
    arguments = parser.parse_args(argv)
    if arguments.list:
        print(available_stats(arguments.entity).to_string(index=False))
    if arguments.stabilize:
        entity: Entity = "pitcher" if arguments.entity == "pitcher" else "batter"
        curves = stabilization(arguments.stabilize, entity)
        table = pd.concat(
            [
                stabilization_point(curves, level, method)
                for level in arguments.threshold
                for method in ("alpha", "split_half")
            ],
            axis=1,
        )
        print(table.to_string())
    if not (arguments.list or arguments.stabilize):
        parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
