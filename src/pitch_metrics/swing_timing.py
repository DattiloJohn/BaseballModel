"""Swing-timing and contact features: batters, the starter's pitch mix, and lineup matchups.

Three gold tables, read only by the ``swing_*`` experiment suites until a variant is adopted:

==============================  ====================================================
``gold.batter_swing_game``      one row per (batter, game): lag-1 rolled rates of every
                                :data:`SWING_RATES` entry (season, last 15 / 30 games,
                                career, empirical Bayes)
``gold.starter_pitch_mix``      one row per (game, side): the starter's pitch-family and
                                fastball-velocity-band shares over his previous starts
``gold.lineup_swing_matchup``   one row per game: lineup aggregates, the starter matchup,
                                a few per-slot columns and the timing levels, home, away
                                and home minus away
``gold.timing_windows``         one row per timing context (pitch class x location): the
                                contact-depth window where well-hit balls are met
``gold.team_timing``            one row per (game, side): the team's share of well-timed
                                swings over its last games and its timing level
==============================  ====================================================

**Timing levels.** A swing is well timed when bat tracking's contact point falls in the window
where well-hit balls of that pitch class and location are met, fitted on 2023-2024 and frozen
(:func:`timing_windows_sql`). Inside pitches are best met out front and outside pitches deeper,
which the windows reproduce. A hitter's and a team's share of well-timed swings is then placed
in one of five levels (:data:`TIMING_LEVELS`) by the previous season's percentiles: below the
10th poor, then below average, average (30th-70th), good, and from the 90th great. The game
table carries each team's level as five 0/1 flags and the share of each lineup at each level.
Bat tracking starts in 2023, so these are NULL before it.

**What is measured and what is inferred.** Statcast does not say whether a swing was early, on
time or late. Each rate carries its :data:`RateKind`:

* ``outcome``: a directly recorded pitch outcome (swing, whiff, foul, exit velocity) counted
  within a slice (velocity band, pitch family, count, zone). Measured, but not timing itself.
* ``proxy``: spray direction. A pulled ball is met further in front of the body on average:
  on 2024-2026 batted balls Statcast's contact point is 34.5 in in front of the batter when
  pulled, 28.8 to center and 23.4 the other way, and the spray angle correlates 0.63 with it
  ball by ball. That validates direction as a noisy proxy for timing in aggregate. It does not
  make any single pulled ball "early": pitch location and intent confound it.
* ``direct``: Statcast bat tracking (bat speed, swing length, attack angle and direction, swing
  path tilt, the contact point). Measured on the swing itself, from mid-2023 only (42% of 2023
  swings, 93% in 2024, 97% from 2025). Nothing is filled in before tracking began: a direct
  rate is NULL for every game before its first measured game.

**No look-ahead.** Every window ends at the batter's previous game, ordered by first-pitch time
(so a doubleheader's games roll in the order played). Season windows reset each season; the
career window spans seasons; the empirical-Bayes prior uses earlier seasons only. The league
rate a batter is shrunk toward is the latest EARLIER season's (the first season of a rate uses
its own), so no part of a feature reads the season being predicted. The starter's mix uses
only his previous starts.

**Definitions.** Swings and whiffs are :data:`src.core.functions.SWING_DESCRIPTIONS` and
``WHIFF_DESCRIPTIONS`` (a foul tip is a whiff, as on Savant), so these rates agree with
:mod:`src.players.batter_rates`. Batted-ball rates use plate-appearance-ending pitches (a sacrifice
bunt is not a batted ball), as the batter table does. Zones are Statcast's (1-9 in, 11-14
out); from 2026 they compare the middle of the plate with the batter's ABS zone, a change of
regime documented in the README, which the zone-based rates inherit.

    python -m src.pitch_metrics.swing_timing             # build the three tables and enforce their gates
    python -m src.pitch_metrics.swing_timing --report    # print the gates (read-only)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from itertools import pairwise
from typing import Final, Literal, get_args

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator

from src.core.config import get_logger
from src.core.functions import HARD_HIT_MPH, SLOT_PA_WEIGHTS
from src.core.sql_helpers import (
    ALL_COUNTED,
    COUNTED_FILTER,
    SqlText,
    fetch_count,
    fetch_optional_float,
    sql_in_list,
    starting_pitchers_sql,
    table_exists,
)
from src.players.batter_rates import (
    BatterRate,
    career_prior_sql,
    earlier_season_sums_sql,
    prior_sums,
    rate_output_columns,
    season_eb_sql,
    window_sum_columns,
)
from src.players.player_slots import BATTING_SLOTS, SIDES, Side
from src.statcast.statcast_sql import IN_ZONE, OUT_OF_ZONE, SPRAY_ANGLE, SWING, WHIFF
from src.warehouse.finished_later import counted_condition
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
    zero_rules,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/pitch_metrics/swing_timing.py",
    "src/players/batter_rates.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/statcast/statcast_aggregates.py",
    "src/core/functions.py",
    "src/players/player_slots.py",
    "src/statcast/statcast_sql.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.pitch_metrics.swing_timing"
BATTER_TABLE: Final[str] = "gold.batter_swing_game"
MIX_TABLE: Final[str] = "gold.starter_pitch_mix"
LINEUP_TABLE: Final[str] = "gold.lineup_swing_matchup"
TIMING_WINDOW_TABLE: Final[str] = "gold.timing_windows"
TEAM_TIMING_TABLE: Final[str] = "gold.team_timing"

RateGroup = Literal[
    "velocity", "pitch_family", "direction", "count_location", "bat_tracking", "timing"
]
RateKind = Literal["outcome", "proxy", "direct"]
Statistic = Literal["share", "mean"]
RATE_KINDS: Final[tuple[RateKind, ...]] = get_args(RateKind)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
class VelocityBand(BaseModel):
    """A release-speed band: ``low`` inclusive, ``high`` exclusive (mph); ``None`` is open."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    low: float | None
    high: float | None

    def predicate(self) -> SqlText:
        """The band as a condition on ``release_speed`` (a missing speed is in no band)."""
        terms = ["release_speed IS NOT NULL"]
        if self.low is not None:
            terms.append(f"release_speed >= {self.low}")
        if self.high is not None:
            terms.append(f"release_speed < {self.high}")
        return " AND ".join(terms)


class PitchFamily(BaseModel):
    """Statcast pitch-type codes grouped into one family.

    Families absorb Statcast's relabelling: the sweeper (``ST``) grew from 0.2% of pitches in
    2016 to 8.3% in 2026 as ``SL`` shrank, so the slider family holds both.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    codes: tuple[str, ...]

    def predicate(self) -> SqlText:
        """The family as a condition on ``pitch_type``."""
        return f"pitch_type IN {sql_in_list(self.codes)}"


class TimingClass(BaseModel):
    """Pitch-type codes whose well-timed contact depth is fitted together."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    codes: tuple[str, ...]


TIMING_LEVELS: Final[tuple[str, ...]] = ("poor", "below_average", "average", "good", "great")
"""Timing levels, worst to best; level ``n`` (1-5) is ``TIMING_LEVELS[n - 1]``."""


class SwingTimingSettings(BaseModel):
    """Every threshold and grouping the three tables use, in one place."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    fastball_types: tuple[str, ...] = ("FF", "SI")
    """Fastballs for the velocity bands: four-seamers and sinkers (cutters are their own family)."""
    velocity_bands: tuple[VelocityBand, ...] = (
        VelocityBand(name="lt93", low=None, high=93.0),
        VelocityBand(name="93_96", low=93.0, high=96.0),
        VelocityBand(name="96p", low=96.0, high=None),
    )
    pitch_families: tuple[PitchFamily, ...] = (
        PitchFamily(name="four_seam", codes=("FF",)),
        PitchFamily(name="sinker", codes=("SI",)),
        PitchFamily(name="cutter", codes=("FC",)),
        PitchFamily(name="slider", codes=("SL", "ST", "SV")),
        PitchFamily(name="curveball", codes=("CU", "KC", "CS")),
        PitchFamily(name="offspeed", codes=("CH", "FS", "FO", "SC")),
    )
    """Knuckleballs, eephus, unlabelled and other rare codes belong to no family."""
    breaking_families: tuple[str, ...] = ("slider", "curveball")
    high_zones: tuple[int, ...] = (1, 2, 3, 11, 12)
    """Statcast zones of the upper third of the strike zone and above it."""
    spray_degrees: float = 15.0
    """A batted ball more than this many degrees to the pull (opposite) side is pulled (oppo)."""
    hard_hit_mph: float = HARD_HIT_MPH
    fast_swing_mph: float = 75.0
    """Savant's fast-swing threshold."""
    min_tracked_bat_speed_mph: float = 50.0
    """Tracked swings slower than this (check-swing-like) are left out of the bat-tracking means."""
    squared_up_fraction: float = 0.8
    squared_up_bat_weight: float = 1.23
    squared_up_pitch_weight: float = 0.23
    """Squared up: exit velocity at least ``fraction`` of ``bat x bat speed + pitch x pitch speed``,
    the published bat-tracking formula (release speed stands in for the pitch speed)."""
    starter_mix_starts: int = 10
    """The starter's previous starts that make up his pitch mix (they may span seasons)."""
    starter_mix_prior_pitches: float = 100.0
    """League pitches mixed into a starter's mix: a debut start reads the league mix."""
    min_lineup_hitters: int = 7
    """Hitters with a value needed for a lineup aggregate (as Swing Decision+'s lineup)."""
    timing_classes: tuple[TimingClass, ...] = (
        TimingClass(name="hard", codes=("FF", "SI", "FC")),
        TimingClass(name="breaking", codes=("SL", "ST", "SV", "CU", "KC", "CS")),
        TimingClass(name="offspeed", codes=("CH", "FS", "FO", "SC")),
    )
    timing_side_ft: float = 0.28
    """A pitch more than this far (ft) toward the batter is inside; as far away, outside."""
    timing_fit_seasons: tuple[int, ...] = (2023, 2024)
    """Seasons the timing windows are fitted on, then frozen (the evaluation seasons are later)."""
    timing_window_quantiles: tuple[float, float] = (0.25, 0.75)
    """A context's window: these quantiles of the contact depth of its well-hit balls."""
    well_hit_launch_angles: tuple[int, int] = (8, 32)
    """A well-hit ball: hard hit (``hard_hit_mph``) at a sweet-spot launch angle."""
    timing_level_percentiles: tuple[float, float, float, float] = (0.10, 0.30, 0.70, 0.90)
    """Level cut points: below the first is poor, then below average, average, good, great."""
    team_timing_games: int = 15
    """The team's previous games its timing share is taken over (within the season)."""
    team_timing_prior_swings: float = 98.0
    """League swings mixed into a team's share: the share's measured alpha = 0.5 point."""

    @field_validator("velocity_bands")
    @classmethod
    def _bands_are_ordered(cls, bands: tuple[VelocityBand, ...]) -> tuple[VelocityBand, ...]:
        for lower, upper in pairwise(bands):
            if lower.high is None or upper.low is None or lower.high != upper.low:
                raise ValueError("velocity bands must be contiguous and in increasing order")
        return bands

    def fastball(self) -> SqlText:
        """A fastball of the velocity bands."""
        return f"pitch_type IN {sql_in_list(self.fastball_types)}"

    def family(self, name: str) -> PitchFamily:
        """The pitch family called ``name``."""
        for family in self.pitch_families:
            if family.name == name:
                return family
        raise KeyError(f"no pitch family {name!r}")

    def band(self, name: str) -> VelocityBand:
        """The velocity band called ``name``."""
        for band in self.velocity_bands:
            if band.name == name:
                return band
        raise KeyError(f"no velocity band {name!r}")


SETTINGS: Final[SwingTimingSettings] = SwingTimingSettings()


# ---------------------------------------------------------------------------
# Pitch-level conditions
# ---------------------------------------------------------------------------
BUNT_SWING: Final[SqlText] = "description IN ('missed_bunt', 'bunt_foul_tip')"
TWO_STRIKES: Final[SqlText] = "strikes = 2"
NOT_BUNTED: Final[SqlText] = "COALESCE(bb_type, '') <> 'bunt'"
BATTED_WITH_EV: Final[SqlText] = "woba_denom > 0 AND type = 'X' AND launch_speed IS NOT NULL"
"""A batted ball that ended the plate appearance and has an exit velocity."""
TRACKED_DIRECTION: Final[SqlText] = (
    f"woba_denom > 0 AND type = 'X' AND hc_x IS NOT NULL AND hc_y IS NOT NULL AND {NOT_BUNTED}"
)
"""A batted ball (not a bunt) with spray coordinates."""
PULL_ANGLE: Final[SqlText] = f"(CASE WHEN stand = 'R' THEN -1 ELSE 1 END) * {SPRAY_ANGLE}"
"""Spray angle in degrees toward the batter's pull side (negative: the opposite field)."""
CONTACT_SWING: Final[SqlText] = f"{SWING} AND NOT ({WHIFF}) AND {NOT_BUNTED}"
"""A swing that made contact (a foul or a ball in play), bunts excluded."""
CONTACT_DEPTH: Final[str] = "intercept_ball_minus_batter_pos_y_inches"
"""Statcast's contact point: inches from the batter's center of mass toward the mound."""


def tracked_swing_sql(settings: SwingTimingSettings) -> SqlText:
    """A swing (not a bunt) that bat tracking measured at ``min_tracked_bat_speed_mph`` or more."""
    return f"{SWING} AND NOT ({BUNT_SWING}) AND bat_speed >= {settings.min_tracked_bat_speed_mph}"


def timing_context_sql(settings: SwingTimingSettings) -> SqlText:
    """A pitch's timing context, e.g. ``hard_in``: its class and where it crossed the plate.

    Inside means toward the batter, so the side flips with his hand. NULL for a pitch in no
    class, without a location or without the batter's side (a missing location must not read as
    the middle).
    """
    toward = "(CASE WHEN stand = 'R' THEN -plate_x ELSE plate_x END)"
    side = settings.timing_side_ft
    classes = " ".join(
        f"WHEN pitch_type IN {sql_in_list(timing_class.codes)} THEN '{timing_class.name}'"
        for timing_class in settings.timing_classes
    )
    location = (
        f"CASE WHEN plate_x IS NULL OR stand IS NULL OR stand NOT IN ('L', 'R') THEN NULL "
        f"WHEN {toward} > {side} THEN 'in' WHEN {toward} < -{side} THEN 'out' ELSE 'mid' END"
    )
    return f"(CASE {classes} END) || '_' || ({location})"


def timing_windows_sql(settings: SwingTimingSettings) -> SqlText:
    """One row per context: the contact-depth window of well-hit balls in the fit seasons.

    Well hit: a batted ball (not a bunt) at ``hard_hit_mph`` or more and a sweet-spot launch
    angle. The window is the middle of where such balls are met, so a swing met there is on time
    for that pitch type and location; deeper is late and further out is early.
    """
    low, high = settings.timing_window_quantiles
    angle_low, angle_high = settings.well_hit_launch_angles
    seasons = ", ".join(str(season) for season in settings.timing_fit_seasons)
    context = timing_context_sql(settings)
    return f"""
        SELECT {context} AS context,
               round(quantile_cont({CONTACT_DEPTH}, {low}), 2) AS depth_low,
               round(quantile_cont({CONTACT_DEPTH}, {high}), 2) AS depth_high,
               count(*) AS fit_balls
        FROM silver.pitches
        WHERE game_year IN ({seasons}) AND {BATTED_WITH_EV} AND {NOT_BUNTED}
          AND launch_speed >= {settings.hard_hit_mph}
          AND launch_angle BETWEEN {angle_low} AND {angle_high}
          AND {CONTACT_DEPTH} IS NOT NULL AND ({context}) IS NOT NULL
        GROUP BY ALL
        ORDER BY context
    """


TIMED_SWING_ALIAS: Final[str] = "tw"
"""Alias of the timing-window row joined to each pitch (:func:`batter_counts_sql`)."""


# ---------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------
class SwingRate(BaseModel):
    """A batter rate: ``sum(value) / count(*)`` over the pitches of ``sample``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    group: RateGroup
    kind: RateKind
    statistic: Statistic
    """``share``: ``value`` is 0/1 and the rate is a proportion; ``mean``: a measurement."""
    sample: SqlText
    """Which pitches the rate is over (its denominator)."""
    value: SqlText
    """Each sampled pitch's value."""
    unit: str
    description: str
    first_season: int = 2016
    round_digits: int = 4

    @field_validator("name")
    @classmethod
    def _name_is_snake_case(cls, name: str) -> str:
        if not name or not name.replace("_", "").isalnum() or name != name.lower():
            raise ValueError(f"rate name must be lower snake_case: {name!r}")
        return name

    def count_columns(self) -> tuple[SqlText, SqlText]:
        """The per-(batter, game) numerator and denominator, as select items."""
        return (
            f"COALESCE(sum({self.value}) FILTER (WHERE {self.sample}), 0) AS {self.name}_num",
            f"count(*) FILTER (WHERE {self.sample}) AS {self.name}_den",
        )

    def windowed(self, stabilization: float) -> BatterRate:
        """The rate in :mod:`src.players.batter_rates`' form, whose window and shrinkage SQL it reuses."""
        return BatterRate(
            name=self.name,
            numerator=f"{self.name}_num",
            denominator=f"{self.name}_den",
            stabilization=stabilization,
            stabilization_unit=self.unit,
            description=self.description,
            round_digits=self.round_digits,
        )


def _share_rate(
    name: str,
    group: RateGroup,
    kind: RateKind,
    sample: SqlText,
    counted: SqlText,
    unit: str,
    description: str,
    first_season: int = 2016,
) -> SwingRate:
    """A proportion: the sampled pitches meeting ``counted``."""
    return SwingRate(
        name=name, group=group, kind=kind, statistic="share", sample=sample,
        value=f"CASE WHEN {counted} THEN 1.0 ELSE 0.0 END", unit=unit, description=description,
        first_season=first_season,
    )  # fmt: skip


def _tracked_mean(
    name: str, sample: SqlText, value: SqlText, unit: str, description: str
) -> SwingRate:
    """A bat-tracking mean (direct measurement, from 2023)."""
    return SwingRate(
        name=name, group="bat_tracking", kind="direct", statistic="mean",
        sample=f"{sample} AND {value} IS NOT NULL", value=value, unit=unit,
        description=description, first_season=2023, round_digits=2,
    )  # fmt: skip


def _velocity_rates(settings: SwingTimingSettings) -> list[SwingRate]:
    rates: list[SwingRate] = []
    hard = f"launch_speed >= {settings.hard_hit_mph}"
    for band in settings.velocity_bands:
        pitches = f"{settings.fastball()} AND {band.predicate()}"
        label = f"fastballs in the {band.name} mph band"
        rates += [
            _share_rate(f"swing_pct_fb_{band.name}", "velocity", "outcome", pitches, SWING,
                        "pitch", f"swings per pitch, {label}"),
            _share_rate(f"whiff_pct_fb_{band.name}", "velocity", "outcome",
                        f"{pitches} AND {SWING}", WHIFF, "swing",
                        f"whiffs per swing (1 - contact rate), {label}"),
            _share_rate(f"hardhit_pct_fb_{band.name}", "velocity", "outcome",
                        f"{pitches} AND {BATTED_WITH_EV}", hard, "batted ball",
                        f"batted balls at {settings.hard_hit_mph:g}+ mph, {label}"),
        ]  # fmt: skip
    return rates


def _family_rates(settings: SwingTimingSettings) -> list[SwingRate]:
    rates: list[SwingRate] = []
    hard = f"launch_speed >= {settings.hard_hit_mph}"
    for family in settings.pitch_families:
        pitches = family.predicate()
        rates += [
            _share_rate(f"whiff_pct_{family.name}", "pitch_family", "outcome",
                        f"{pitches} AND {SWING}", WHIFF, "swing",
                        f"whiffs per swing at {family.name} pitches"),
            _share_rate(f"hardhit_pct_{family.name}", "pitch_family", "outcome",
                        f"{pitches} AND {BATTED_WITH_EV}", hard, "batted ball",
                        f"batted balls at {settings.hard_hit_mph:g}+ mph off {family.name} pitches"),
        ]  # fmt: skip
    return rates


def _fastest_band(settings: SwingTimingSettings) -> tuple[str, SqlText]:
    """The fastest band's name and its fastball condition."""
    band = settings.velocity_bands[-1]
    return band.name, f"{settings.fastball()} AND {band.predicate()}"


def _direction_rates(settings: SwingTimingSettings) -> list[SwingRate]:
    degrees = settings.spray_degrees
    pulled, opposite = f"{PULL_ANGLE} > {degrees}", f"{PULL_ANGLE} < -{degrees}"
    fastest, hard_fastball = _fastest_band(settings)
    breaking = " OR ".join(settings.family(name).predicate() for name in settings.breaking_families)
    return [
        _share_rate("pull_pct", "direction", "proxy", TRACKED_DIRECTION, pulled, "batted ball",
                    f"batted balls more than {degrees:g} degrees to the pull side"),
        _share_rate("oppo_pct", "direction", "proxy", TRACKED_DIRECTION, opposite, "batted ball",
                    f"batted balls more than {degrees:g} degrees to the opposite field"),
        _share_rate(f"oppo_pct_fb_{fastest}", "direction", "proxy",
                    f"{TRACKED_DIRECTION} AND {hard_fastball}", opposite, "batted ball",
                    "opposite-field share off the fastest band (late on velocity, as a proxy)"),
        _share_rate("pull_pct_breaking", "direction", "proxy",
                    f"{TRACKED_DIRECTION} AND ({breaking})", pulled, "batted ball",
                    "pull share off sliders and curveballs (out in front, as a proxy)"),
    ]  # fmt: skip


def _count_location_rates(settings: SwingTimingSettings) -> list[SwingRate]:
    fastest, hard_fastball = _fastest_band(settings)
    zones = ", ".join(str(zone) for zone in settings.high_zones)
    high_fastball = f"{settings.fastball()} AND zone IN ({zones})"
    return [
        _share_rate("two_strike_whiff_pct", "count_location", "outcome",
                    f"{TWO_STRIKES} AND {SWING}", WHIFF, "swing", "whiffs per swing with two strikes"),
        _share_rate("z_contact_pct", "count_location", "outcome", f"{IN_ZONE} AND {SWING}",
                    f"NOT ({WHIFF})", "swing", "contact per swing at pitches in the zone (zones 1-9)"),
        _share_rate("high_fb_whiff_pct", "count_location", "outcome",
                    f"{high_fastball} AND {SWING}", WHIFF, "swing",
                    "whiffs per swing at fastballs in the top third of the zone or above it"),
        _share_rate(f"chase_pct_fb_{fastest}", "count_location", "outcome",
                    f"{hard_fastball} AND {OUT_OF_ZONE}", SWING, "pitch",
                    "swings at fastest-band fastballs out of the zone"),
    ]  # fmt: skip


def _bat_tracking_rates(settings: SwingTimingSettings) -> list[SwingRate]:
    tracked_swing = tracked_swing_sql(settings)
    fastest, hard_fastball = _fastest_band(settings)
    depth = CONTACT_DEPTH
    best_exit = (
        f"{settings.squared_up_bat_weight} * bat_speed "
        f"+ {settings.squared_up_pitch_weight} * release_speed"
    )
    squared_sample = (
        f"{BATTED_WITH_EV} AND {NOT_BUNTED} AND bat_speed IS NOT NULL AND release_speed IS NOT NULL"
    )
    pull_sign = "(CASE WHEN stand = 'R' THEN -1 ELSE 1 END)"
    return [
        _tracked_mean("bat_speed", tracked_swing, "bat_speed", "swing",
                      "mean bat speed (mph) of tracked swings at 50+ mph"),
        _share_rate("fast_swing_pct", "bat_tracking", "direct", tracked_swing,
                    f"bat_speed >= {settings.fast_swing_mph}", "swing",
                    f"tracked swings at {settings.fast_swing_mph:g}+ mph", first_season=2023),
        _tracked_mean("swing_length", tracked_swing, "swing_length", "swing",
                      "mean swing length (ft) of tracked swings"),
        _tracked_mean("attack_angle", tracked_swing, "attack_angle", "swing",
                      "mean attack angle (degrees) of tracked swings"),
        _tracked_mean("swing_path_tilt", tracked_swing, "swing_path_tilt", "swing",
                      "mean swing path tilt (degrees) of tracked swings"),
        _tracked_mean("attack_direction_pull", tracked_swing, f"{pull_sign} * attack_direction",
                      "swing", "mean attack direction (degrees), positive toward the pull side"),
        _tracked_mean("contact_depth", CONTACT_SWING, depth, "contact swing",
                      "mean contact point (in) in front of the batter: further out is earlier"),
        _tracked_mean(f"contact_depth_fb_{fastest}", f"{CONTACT_SWING} AND {hard_fastball}", depth,
                      "contact swing", "mean contact point (in) on the fastest fastball band"),
        _share_rate("squared_up_pct", "bat_tracking", "direct", squared_sample,
                    f"launch_speed >= {settings.squared_up_fraction} * ({best_exit})", "batted ball",
                    "batted balls at 80%+ of the best exit velocity for the swing and pitch",
                    first_season=2023),
    ]  # fmt: skip


def _timing_rates(settings: SwingTimingSettings) -> list[SwingRate]:
    window = TIMED_SWING_ALIAS
    sample = (
        f"{tracked_swing_sql(settings)} AND {CONTACT_DEPTH} IS NOT NULL "
        f"AND {window}.depth_low IS NOT NULL"
    )
    on_time = f"{CONTACT_DEPTH} BETWEEN {window}.depth_low AND {window}.depth_high"
    return [
        _share_rate("good_timing_pct", "timing", "direct", sample, on_time, "swing",
                    "tracked swings whose contact point is in the window where well-hit balls of "
                    "that pitch type and location are met (whiffs included)", first_season=2023),
    ]  # fmt: skip


def swing_rates(settings: SwingTimingSettings = SETTINGS) -> tuple[SwingRate, ...]:
    """Every rate, in output-column order."""
    rates = (
        *_velocity_rates(settings),
        *_family_rates(settings),
        *_direction_rates(settings),
        *_count_location_rates(settings),
        *_bat_tracking_rates(settings),
        *_timing_rates(settings),
    )
    names = [rate.name for rate in rates]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate swing rate names: {sorted(names)}")
    return rates


SWING_RATES: Final[tuple[SwingRate, ...]] = swing_rates()

STABILIZATION_POINTS: Final[dict[str, float]] = {
    "swing_pct_fb_lt93": 115,
    "whiff_pct_fb_lt93": 27,
    "hardhit_pct_fb_lt93": 40,
    "swing_pct_fb_93_96": 115,
    "whiff_pct_fb_93_96": 25,
    "hardhit_pct_fb_93_96": 37,
    "swing_pct_fb_96p": 115,
    "whiff_pct_fb_96p": 25,
    "hardhit_pct_fb_96p": 37,
    "whiff_pct_four_seam": 18,
    "hardhit_pct_four_seam": 29,
    "whiff_pct_sinker": 51,
    "hardhit_pct_sinker": 47,
    "whiff_pct_cutter": 65,
    "hardhit_pct_cutter": 37,
    "whiff_pct_slider": 47,
    "hardhit_pct_slider": 37,
    "whiff_pct_curveball": 34,
    "hardhit_pct_curveball": 27,
    "whiff_pct_offspeed": 34,
    "hardhit_pct_offspeed": 40,
    "pull_pct": 98,
    "oppo_pct": 124,
    "oppo_pct_fb_96p": 40,
    "pull_pct_breaking": 83,
    "two_strike_whiff_pct": 31,
    "z_contact_pct": 34,
    "high_fb_whiff_pct": 13,
    "chase_pct_fb_96p": 51,
    "bat_speed": 2,
    "fast_swing_pct": 4,
    "swing_length": 3,
    "attack_angle": 7,
    "swing_path_tilt": 2,
    "attack_direction_pull": 15,
    "contact_depth": 7,
    "contact_depth_fb_96p": 5,
    "squared_up_pct": 76,
    "good_timing_pct": 98,
}
"""Each rate's empirical-Bayes weight in its own unit: its measured alpha = 0.5 point.

Measured with :func:`src.analysis.stat_stability.reliability_curve` (Cronbach's alpha of each batter's
first n events in a season) on the selection seasons 2016-2021 only, and on 2023-2024 for bat
tracking (it starts in 2023), on a geometric grid of 80 sizes from 2 to 1,200, so each value
is the first grid point at which alpha reaches 0.5. Fouls per swing (in any velocity band and
with two strikes) never reached 0.5 within a season (at most 0.38-0.47) and are not rates here.
Bat-tracking means stabilize within a handful of swings: they are measured on the swing itself.
"""


def _validate_stabilization() -> None:
    """Every rate has a measured stabilization point, and no point is left over."""
    names = {rate.name for rate in SWING_RATES}
    if names != set(STABILIZATION_POINTS):
        missing = sorted(names - set(STABILIZATION_POINTS))
        extra = sorted(set(STABILIZATION_POINTS) - names)
        raise ValueError(f"stabilization points: missing {missing}, extra {extra}")


_validate_stabilization()


def stabilization(rate: SwingRate) -> float:
    """The empirical-Bayes weight of ``rate``.

    Raises:
        KeyError: If the rate has no measured stabilization point.
    """
    return STABILIZATION_POINTS[rate.name]


# ---------------------------------------------------------------------------
# SQL: the batter table
# ---------------------------------------------------------------------------
_WINDOWS: Final[SqlText] = """
    w_season AS (PARTITION BY mlbam_id, season ORDER BY game_start, game_pk
                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
    w_r15    AS (PARTITION BY mlbam_id, season ORDER BY game_start, game_pk
                 ROWS BETWEEN 15 PRECEDING AND 1 PRECEDING),
    w_r30    AS (PARTITION BY mlbam_id, season ORDER BY game_start, game_pk
                 ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING),
    w_career AS (PARTITION BY mlbam_id ORDER BY season, game_start, game_pk
                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
"""
"""The batter table's windows (:mod:`src.players.player_features`): every one ends at the game before."""


def batter_counts_sql(
    rates: Sequence[SwingRate] = SWING_RATES, counted: SqlText = ALL_COUNTED
) -> SqlText:
    """Per-(batter, game) numerators and denominators, with the game's season and first pitch.

    ``counted`` (a condition on ``game_pk``) marks whether the game counts toward histories.
    """
    counts = ",\n               ".join(column for rate in rates for column in rate.count_columns())
    return f"""
        SELECT p.batter AS mlbam_id, p.game_pk, CAST(g.season AS INTEGER) AS season,
               g.game_date AS game_start, {counted} AS counted,
               {counts}
        FROM silver.pitches p JOIN silver.games g USING (game_pk)
        LEFT JOIN {TIMING_WINDOW_TABLE} {TIMED_SWING_ALIAS}
               ON {TIMED_SWING_ALIAS}.context = {timing_context_sql(SETTINGS)}
        WHERE p.batter IS NOT NULL
        GROUP BY p.batter, p.game_pk, g.season, g.game_date, counted
    """


def league_targets_sql(rates: Sequence[SwingRate] = SWING_RATES) -> SqlText:
    """Each season's shrinkage target: the rate of the latest earlier season measured.

    A season with no earlier measured season (2016, or a rate's first season) uses its own.
    The ``counts`` CTE must be in scope.
    """
    sums = ", ".join(
        f"sum({rate.name}_num) {COUNTED_FILTER} AS {rate.name}_num, "
        f"sum({rate.name}_den) {COUNTED_FILTER} AS {rate.name}_den"
        for rate in rates
    )
    own = ", ".join(
        f"{rate.name}_num / NULLIF({rate.name}_den, 0) AS own_{rate.name}" for rate in rates
    )
    targets = ", ".join(
        f"COALESCE(last_value(own_{rate.name} IGNORE NULLS) OVER earlier, own_{rate.name}) AS lg_{rate.name}"
        for rate in rates
    )
    return f"""
        SELECT season, {targets}
        FROM (SELECT season, {own} FROM (SELECT season, {sums} FROM counts GROUP BY season))
        WINDOW earlier AS (ORDER BY season ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    """  # fmt: skip


def batter_table_sql(
    rates: Sequence[SwingRate] = SWING_RATES, counted: SqlText = ALL_COUNTED
) -> SqlText:
    """One row per (batter, game) with every rate rolled over the batter table's windows.

    A rate's empirical-Bayes value is NULL for every game up to its first measured game, so
    bat tracking is never filled in for seasons before it existed.
    """
    windowed = [rate.windowed(stabilization(rate)) for rate in rates]
    sums = ",\n                   ".join(
        column for rate in windowed for column in window_sum_columns(rate)
    )
    earlier = earlier_season_sums_sql(
        "counts", {column: count for rate in windowed for column, count in prior_sums(rate).items()}
    )
    priors = ",\n                   ".join(
        career_prior_sql(rate, f"lt.lg_{rate.name}") for rate in windowed
    )
    shrunk = ",\n                   ".join(season_eb_sql(rate) for rate in windowed)
    first = ", ".join(
        f"min(game_start) FILTER (WHERE {rate.name}_den > 0) AS first_{rate.name}" for rate in rates
    )
    gated = ",\n                   ".join(
        f"CASE WHEN game_start > fm.first_{rate.name} THEN eb_{rate.name} END AS eb_{rate.name}"
        for rate in rates
    )
    outputs = ",\n               ".join(
        column for rate in windowed for column in rate_output_columns(rate)
    )
    return f"""
        WITH counts AS ({batter_counts_sql(rates, counted)}),
        league_targets AS ({league_targets_sql(rates)}),
        first_measured AS (SELECT {first} FROM counts),
        prior_sums AS ({earlier}),
        rolled AS (
            SELECT c.*,
                   {sums}
            FROM counts c
            WINDOW {_WINDOWS}
        ),
        priored AS (
            SELECT r.*,
                   {priors}
            FROM rolled r LEFT JOIN prior_sums USING (mlbam_id, season)
            JOIN league_targets lt USING (season)
        ),
        eb AS (
            SELECT p.*,
                   {shrunk}
            FROM priored p
        ),
        gated AS (
            SELECT * REPLACE (
                   {gated})
            FROM eb CROSS JOIN first_measured fm
        )
        SELECT mlbam_id, game_pk, CAST(season AS SMALLINT) AS season, game_start,
               {outputs}
        FROM gated
        ORDER BY mlbam_id, game_start, game_pk
    """  # fmt: skip


# ---------------------------------------------------------------------------
# SQL: the starter's pitch mix
# ---------------------------------------------------------------------------
def family_share_column(family: PitchFamily) -> str:
    """The starter-mix column of ``family``'s share of his pitches."""
    return f"share_{family.name}"


def band_share_column(band: VelocityBand) -> str:
    """The starter-mix column of ``band``'s share of his fastballs."""
    return f"fb_share_{band.name}"


def mix_table_sql(
    settings: SwingTimingSettings = SETTINGS, counted: SqlText = ALL_COUNTED
) -> SqlText:
    """One row per (game, side): the starter's mix over his previous ``starter_mix_starts`` starts.

    Each share is shrunk toward the latest earlier season's league share by
    ``starter_mix_prior_pitches`` pitches, so a debut reads the league mix and a starter with a
    long record reads his own. ``mix_prior_pitches`` is the number of his own pitches behind it.
    """
    families, bands = settings.pitch_families, settings.velocity_bands
    any_family = " OR ".join(f"({family.predicate()})" for family in families)
    thrown = ",\n                   ".join(
        [f"count(*) FILTER (WHERE {family.predicate()}) AS n_{family.name}" for family in families]
        + [f"count(*) FILTER (WHERE {any_family}) AS n_family_total"]
        + [
            f"count(*) FILTER (WHERE {settings.fastball()} AND {band.predicate()}) AS n_fb_{band.name}"
            for band in bands
        ]
        + [
            f"count(*) FILTER (WHERE {settings.fastball()} AND release_speed IS NOT NULL) AS n_fb_total"
        ]
    )
    count_names = (
        [f"n_{family.name}" for family in families]
        + ["n_family_total"]
        + [f"n_fb_{band.name}" for band in bands]
        + ["n_fb_total"]
    )
    filled = ", ".join(f"COALESCE(t.{name}, 0) AS {name}" for name in count_names)
    league = ", ".join(
        [
            f"sum(n_{family.name}) {COUNTED_FILTER} "
            f"/ NULLIF(sum(n_family_total) {COUNTED_FILTER}, 0) AS own_{family.name}"
            for family in families
        ]
        + [
            f"sum(n_fb_{band.name}) {COUNTED_FILTER} "
            f"/ NULLIF(sum(n_fb_total) {COUNTED_FILTER}, 0) AS own_fb_{band.name}"
            for band in bands
        ]
    )
    shares = [family.name for family in families] + [f"fb_{band.name}" for band in bands]
    targets = ", ".join(
        f"COALESCE(last_value(own_{share} IGNORE NULLS) OVER earlier, own_{share}) AS lg_{share}"
        for share in shares
    )
    rolled = ",\n                   ".join(
        f"sum({name}) {COUNTED_FILTER} OVER w AS r_{name}" for name in count_names
    )
    prior_pitches = settings.starter_mix_prior_pitches
    family_shares = ",\n               ".join(
        f"round((COALESCE(r_n_{family.name}, 0) + {prior_pitches} * lg_{family.name})"
        f" / (COALESCE(r_n_family_total, 0) + {prior_pitches}), 4) "
        f"AS {family_share_column(family)}"
        for family in families
    )
    band_shares = ",\n               ".join(
        f"round((COALESCE(r_n_fb_{band.name}, 0) + {prior_pitches} * lg_fb_{band.name})"
        f" / (COALESCE(r_n_fb_total, 0) + {prior_pitches}), 4) "
        f"AS {band_share_column(band)}"
        for band in bands
    )
    return f"""
        WITH starters AS ({starting_pitchers_sql()}),
        spine AS (
            SELECT s.game_pk, s.is_home, s.pitcher_id, CAST(s.season AS INTEGER) AS season,
                   g.game_date AS game_start, {counted} AS counted
            FROM starters s JOIN silver.games g USING (game_pk)
        ),
        thrown AS (
            SELECT game_pk, pitcher AS pitcher_id,
                   {thrown}
            FROM silver.pitches GROUP BY game_pk, pitcher
        ),
        per_start AS (
            SELECT sp.*, {filled}
            FROM spine sp LEFT JOIN thrown t USING (game_pk, pitcher_id)
        ),
        league_targets AS (
            SELECT season, {targets}
            FROM (SELECT season, {league} FROM per_start GROUP BY season)
            WINDOW earlier AS (ORDER BY season ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ),
        rolled AS (
            SELECT ps.*,
                   {rolled}
            FROM per_start ps
            WINDOW w AS (PARTITION BY pitcher_id ORDER BY game_start, game_pk
                         ROWS BETWEEN {settings.starter_mix_starts} PRECEDING AND 1 PRECEDING)
        )
        SELECT game_pk, is_home, pitcher_id, CAST(season AS SMALLINT) AS season, game_start,
               COALESCE(r_n_family_total, 0) AS mix_prior_pitches,
               {family_shares},
               {band_shares}
        FROM rolled JOIN league_targets USING (season)
        ORDER BY game_pk, is_home
    """  # fmt: skip


# ---------------------------------------------------------------------------
# SQL: lineups, matchups and the game table
# ---------------------------------------------------------------------------
TIMING_VALUE: Final[str] = "good_timing_pct_eb"
"""A hitter's timing value: his empirical-Bayes share of well-timed swings, as of the game."""


def previous_season_cutoffs_sql(
    source: SqlText, value: str, settings: SwingTimingSettings = SETTINGS
) -> SqlText:
    """Per season, the level cut points of ``value``: percentiles of the latest earlier season.

    ``source`` yields ``season`` and ``value``. Comparing with the previous season keeps the
    levels free of the season being predicted; the first season with values uses its own.
    """
    own = ", ".join(
        f"quantile_cont({value}, {quantile}) AS own_p{index}"
        for index, quantile in enumerate(settings.timing_level_percentiles, start=1)
    )
    cut_points = ", ".join(
        f"COALESCE(last_value(own_p{index} IGNORE NULLS) OVER earlier, own_p{index}) AS p{index}"
        for index in range(1, len(settings.timing_level_percentiles) + 1)
    )
    return f"""
        SELECT season, {cut_points}
        FROM (SELECT season, {own} FROM ({source}) WHERE {value} IS NOT NULL GROUP BY season)
        WINDOW earlier AS (ORDER BY season ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    """


def level_sql(value: SqlText, cutoffs: str) -> SqlText:
    """The timing level (1 poor to 5 great) of ``value`` against the ``p1``-``p4`` of ``cutoffs``."""
    return (
        f"CASE WHEN {value} IS NULL OR {cutoffs}.p1 IS NULL THEN NULL "
        f"WHEN {value} < {cutoffs}.p1 THEN 1 WHEN {value} < {cutoffs}.p2 THEN 2 "
        f"WHEN {value} < {cutoffs}.p3 THEN 3 WHEN {value} < {cutoffs}.p4 THEN 4 ELSE 5 END"
    )


def timing_rate(settings: SwingTimingSettings = SETTINGS) -> SwingRate:
    """The well-timed-swing rate (its sample and value need the ``tw`` window join)."""
    return _timing_rates(settings)[0]


def team_timing_sql(
    settings: SwingTimingSettings = SETTINGS, counted: SqlText = ALL_COUNTED
) -> SqlText:
    """One row per (game, side): the batting team's share of well-timed swings and its level.

    The share is over the team's previous ``team_timing_games`` games of the season (every
    batter's tracked swings), shrunk toward the latest earlier season's league share by
    ``team_timing_prior_swings``; the level compares it with the previous season's team values.
    NULL up to the first game bat tracking measured.
    """
    rate = timing_rate(settings)
    window, prior = settings.team_timing_games, settings.team_timing_prior_swings
    team_cutoffs = previous_season_cutoffs_sql(
        "SELECT season, team_timing_pct FROM valued", "team_timing_pct", settings
    )
    return f"""
        WITH swings AS (
            SELECT p.game_pk, p.inning_topbot = 'Bot' AS is_home,
                   COALESCE(sum({rate.value}) FILTER (WHERE {rate.sample}), 0) AS timing_num,
                   count(*) FILTER (WHERE {rate.sample}) AS timing_den
            FROM silver.pitches p
            LEFT JOIN {TIMING_WINDOW_TABLE} {TIMED_SWING_ALIAS}
                   ON {TIMED_SWING_ALIAS}.context = {timing_context_sql(settings)}
            WHERE p.inning_topbot IN ('Top', 'Bot')
            GROUP BY p.game_pk, p.inning_topbot
        ),
        spine AS (
            SELECT g.game_pk, side.is_home,
                   CASE WHEN side.is_home THEN g.home_team_id ELSE g.away_team_id END AS team_id,
                   CAST(g.season AS INTEGER) AS season, g.game_date AS game_start,
                   {counted} AS counted
            FROM silver.games g CROSS JOIN (VALUES (TRUE), (FALSE)) side(is_home)
        ),
        team_games AS (
            SELECT sp.*, COALESCE(w.timing_num, 0) AS timing_num,
                   COALESCE(w.timing_den, 0) AS timing_den
            FROM spine sp LEFT JOIN swings w USING (game_pk, is_home)
        ),
        league_targets AS (
            SELECT season, COALESCE(last_value(own IGNORE NULLS) OVER earlier, own) AS league
            FROM (SELECT season, sum(timing_num) {COUNTED_FILTER}
                                 / NULLIF(sum(timing_den) {COUNTED_FILTER}, 0) AS own
                  FROM team_games GROUP BY season)
            WINDOW earlier AS (ORDER BY season ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ),
        first_measured AS (
            SELECT min(game_start) FILTER (WHERE timing_den > 0) AS first_game FROM team_games
        ),
        rolled AS (
            SELECT t.*, sum(timing_num) {COUNTED_FILTER} OVER w AS recent_num,
                   sum(timing_den) {COUNTED_FILTER} OVER w AS recent_den
            FROM team_games t
            WINDOW w AS (PARTITION BY team_id, season ORDER BY game_start, game_pk
                         ROWS BETWEEN {window} PRECEDING AND 1 PRECEDING)
        ),
        valued AS (
            SELECT r.game_pk, r.is_home, r.team_id, r.season, r.game_start,
                   COALESCE(r.recent_den, 0) AS timing_swings,
                   CASE WHEN r.game_start > fm.first_game THEN
                        (COALESCE(r.recent_num, 0) + {prior} * lt.league)
                        / (COALESCE(r.recent_den, 0) + {prior}) END AS team_timing_pct
            FROM rolled r JOIN league_targets lt USING (season) CROSS JOIN first_measured fm
        ),
        cutoffs AS ({team_cutoffs})
        SELECT v.game_pk, v.is_home, v.team_id, CAST(v.season AS SMALLINT) AS season, v.game_start,
               v.timing_swings, round(v.team_timing_pct, 4) AS team_timing_pct,
               {level_sql("v.team_timing_pct", "c")} AS team_timing_level
        FROM valued v LEFT JOIN cutoffs c USING (season)
        ORDER BY v.game_pk, v.is_home
    """  # fmt: skip


def team_timing_flag(side: Side, level: str) -> str:
    """0/1: the side's team is at timing ``level``, e.g. ``home_team_timing_great``."""
    return f"{side}_team_timing_{level}"


def lineup_timing_share(side: Side, level: str) -> str:
    """Share of the side's lineup at timing ``level``, e.g. ``home_lineup_timing_great_pct``."""
    return f"{side}_lineup_timing_{level}_pct"


def timing_difference(column: str) -> str:
    """Home minus away of a timing column named without its side."""
    return f"{column}_diff"


MATCHUP_FAMILY: Final[str] = "matchup_whiff_family"
MATCHUP_VELOCITY: Final[str] = "matchup_whiff_velocity"


def matchup_family_sql(settings: SwingTimingSettings = SETTINGS) -> SqlText:
    """A hitter's expected whiff rate against the starter's pitch-family mix."""
    return " + ".join(
        f"{family_share_column(family)} * whiff_pct_{family.name}_eb"
        for family in settings.pitch_families
    )


def matchup_velocity_sql(settings: SwingTimingSettings = SETTINGS) -> SqlText:
    """A hitter's expected whiff rate against the starter's fastball-band mix."""
    return " + ".join(
        f"{band_share_column(band)} * whiff_pct_fb_{band.name}_eb"
        for band in settings.velocity_bands
    )


LINEUP_METRICS: Final[tuple[str, ...]] = (
    "whiff_pct_fb_lt93_eb",
    "whiff_pct_fb_93_96_eb",
    "whiff_pct_fb_96p_eb",
    "hardhit_pct_fb_96p_eb",
    "z_contact_pct_eb",
    "two_strike_whiff_pct_eb",
    "high_fb_whiff_pct_eb",
    "pull_pct_eb",
    "oppo_pct_fb_96p_eb",
    "bat_speed_eb",
    "fast_swing_pct_eb",
    "squared_up_pct_eb",
    "contact_depth_fb_96p_eb",
    MATCHUP_FAMILY,
    MATCHUP_VELOCITY,
)
"""Hitter values averaged over each lineup (batting-order weighted)."""
SLOT_METRICS: Final[tuple[str, ...]] = ("whiff_pct_fb_96p_eb", "z_contact_pct_eb", MATCHUP_FAMILY)
"""Hitter values also published per batting slot (few on purpose: see the README)."""


def lineup_column(side: Side, metric: str) -> str:
    """A lineup aggregate of one side, e.g. ``home_lineup_whiff_pct_fb_96p_eb``."""
    return f"{side}_lineup_{metric}"


def difference_column(metric: str) -> str:
    """Home minus away of a lineup aggregate, e.g. ``lineup_whiff_pct_fb_96p_eb_diff``."""
    return f"lineup_{metric}_diff"


def slot_column(side: Side, slot: int, metric: str) -> str:
    """One hitter's value, named as :mod:`src.players.player_slots` names slot columns."""
    return f"{side}_batter_{slot}_{metric}"


def hitter_columns() -> tuple[str, ...]:
    """Batter-table columns the lineup table reads."""
    matchups = {MATCHUP_FAMILY, MATCHUP_VELOCITY}
    needed = {metric for metric in (*LINEUP_METRICS, *SLOT_METRICS) if metric not in matchups}
    needed |= {f"whiff_pct_{family.name}_eb" for family in SETTINGS.pitch_families}
    needed |= {f"whiff_pct_fb_{band.name}_eb" for band in SETTINGS.velocity_bands}
    needed.add(TIMING_VALUE)
    return tuple(sorted(needed))


def lineup_table_sql(settings: SwingTimingSettings = SETTINGS) -> SqlText:
    """One row per game: each side's lineup aggregates and matchups, their difference, slots."""
    hitter = ", ".join(f"b.{column}" for column in hitter_columns())
    shares = ", ".join(
        [family_share_column(family) for family in settings.pitch_families]
        + [band_share_column(band) for band in settings.velocity_bands]
    )
    weights = ", ".join(f"({slot}, {weight})" for slot, weight in sorted(SLOT_PA_WEIGHTS.items()))
    minimum = settings.min_lineup_hitters
    aggregates = ",\n                   ".join(
        f"CASE WHEN count({metric}) >= {minimum} THEN "
        f"round(sum({metric} * weight) / sum(weight) FILTER (WHERE {metric} IS NOT NULL), 4) END AS {metric}"
        for metric in LINEUP_METRICS
    )
    sides = ",\n               ".join(
        f"h.{metric} AS {lineup_column('home', metric)}, a.{metric} AS {lineup_column('away', metric)}, "
        f"round(h.{metric} - a.{metric}, 4) AS {difference_column(metric)}"
        for metric in LINEUP_METRICS
    )
    pivots = ",\n                   ".join(
        f"max({metric}) FILTER (WHERE is_home = {side == 'home'} AND slot = {slot}) "
        f"AS {slot_column(side, slot, metric)}"
        for side in SIDES
        for slot in BATTING_SLOTS
        for metric in SLOT_METRICS
    )
    slot_names = ", ".join(
        f"s.{slot_column(side, slot, metric)}"
        for side in SIDES
        for slot in BATTING_SLOTS
        for metric in SLOT_METRICS
    )
    team_aliases: tuple[tuple[Side, str], ...] = (("home", "th"), ("away", "ta"))
    level_shares = ",\n                   ".join(
        f"CASE WHEN count(timing_level) >= {minimum} THEN "
        f"round(count(*) FILTER (WHERE timing_level = {number}) / count(timing_level), 4) END "
        f"AS timing_{label}_pct"
        for number, label in enumerate(TIMING_LEVELS, start=1)
    )
    timing_sides = ",\n               ".join(
        [
            f"h.timing_{label}_pct AS {lineup_timing_share('home', label)}, "
            f"a.timing_{label}_pct AS {lineup_timing_share('away', label)}, "
            f"round(h.timing_{label}_pct - a.timing_{label}_pct, 4) "
            f"AS {timing_difference(f'lineup_timing_{label}_pct')}"
            for label in TIMING_LEVELS
        ]
        + [
            f"{alias}.team_timing_pct AS {side}_team_timing_pct, "
            f"{alias}.team_timing_level AS {side}_team_timing_level"
            for side, alias in team_aliases
        ]
        + [
            "round(th.team_timing_pct - ta.team_timing_pct, 4) AS team_timing_pct_diff",
            "th.team_timing_level - ta.team_timing_level AS team_timing_level_diff",
        ]
        + [
            f"CASE WHEN {alias}.team_timing_level IS NOT NULL "
            f"THEN CAST({alias}.team_timing_level = {number} AS INTEGER) END "
            f"AS {team_timing_flag(side, label)}"
            for side, alias in team_aliases
            for number, label in enumerate(TIMING_LEVELS, start=1)
        ]
    )
    player_cutoffs = previous_season_cutoffs_sql(
        f"SELECT season, {TIMING_VALUE} FROM {BATTER_TABLE}", TIMING_VALUE, settings
    )
    return f"""
        WITH lineup AS (
            SELECT game_pk, is_home, CAST(batting_order AS INTEGER) AS slot, mlbam_id,
                   CAST(season AS INTEGER) AS season
            FROM silver.lineup_actual WHERE batting_order BETWEEN 1 AND 9
        ),
        player_cutoffs AS ({player_cutoffs}),
        hitters AS (
            SELECT l.*, {hitter}
            FROM lineup l LEFT JOIN {BATTER_TABLE} b USING (mlbam_id, game_pk)
        ),
        opposing AS (   -- the other side's starter: home hitters face the away starter
            SELECT game_pk, NOT is_home AS batting_home, {shares} FROM {MIX_TABLE}
        ),
        slotted AS (
            SELECT h.*,
                   round({matchup_family_sql(settings)}, 4) AS {MATCHUP_FAMILY},
                   round({matchup_velocity_sql(settings)}, 4) AS {MATCHUP_VELOCITY},
                   {level_sql(f"h.{TIMING_VALUE}", "pc")} AS timing_level
            FROM hitters h
            LEFT JOIN opposing o ON o.game_pk = h.game_pk AND o.batting_home = h.is_home
            LEFT JOIN player_cutoffs pc ON pc.season = h.season
        ),
        weights(slot, weight) AS (VALUES {weights}),
        per_side AS (
            SELECT game_pk, is_home,
                   {aggregates},
                   {level_shares}
            FROM slotted JOIN weights USING (slot)
            GROUP BY game_pk, is_home
        ),
        slots AS (
            SELECT game_pk,
                   {pivots}
            FROM slotted GROUP BY game_pk
        ),
        games AS (SELECT DISTINCT game_pk FROM lineup)
        SELECT g.game_pk,
               {sides},
               {slot_names},
               {timing_sides}
        FROM games g
        LEFT JOIN per_side h ON h.game_pk = g.game_pk AND h.is_home
        LEFT JOIN per_side a ON a.game_pk = g.game_pk AND NOT a.is_home
        LEFT JOIN slots s ON s.game_pk = g.game_pk
        LEFT JOIN {TEAM_TIMING_TABLE} th ON th.game_pk = g.game_pk AND th.is_home
        LEFT JOIN {TEAM_TIMING_TABLE} ta ON ta.game_pk = g.game_pk AND NOT ta.is_home
        ORDER BY g.game_pk
    """  # fmt: skip


# ---------------------------------------------------------------------------
# Model columns and loading
# ---------------------------------------------------------------------------
SwingGroup = Literal[
    "velocity",
    "contact_direction",
    "matchup",
    "slots",
    "bat_tracking",
    "timing_flags",
    "timing_shares",
]
RECENT_ONLY_GROUPS: Final[frozenset[str]] = frozenset(
    {"bat_tracking", "timing_flags", "timing_shares"}
)
"""Groups with no values before bat tracking (2023): kept out of the standard 2017-2026 suites."""

GROUP_METRICS: Final[dict[SwingGroup, tuple[str, ...]]] = {
    "velocity": (
        "whiff_pct_fb_lt93_eb",
        "whiff_pct_fb_93_96_eb",
        "whiff_pct_fb_96p_eb",
        "hardhit_pct_fb_96p_eb",
    ),
    "contact_direction": (
        "z_contact_pct_eb",
        "two_strike_whiff_pct_eb",
        "high_fb_whiff_pct_eb",
        "pull_pct_eb",
        "oppo_pct_fb_96p_eb",
    ),
    "matchup": (MATCHUP_FAMILY, MATCHUP_VELOCITY),
    "bat_tracking": (
        "bat_speed_eb",
        "fast_swing_pct_eb",
        "squared_up_pct_eb",
        "contact_depth_fb_96p_eb",
    ),
}
"""The lineup aggregates each experiment group reads, as home-minus-away differences."""


def group_columns(group: SwingGroup) -> tuple[str, ...]:
    """The model columns of ``group``."""
    if group == "timing_flags":
        return tuple(team_timing_flag(side, level) for side in SIDES for level in TIMING_LEVELS)
    if group == "timing_shares":
        return tuple(lineup_timing_share(side, level) for side in SIDES for level in TIMING_LEVELS)
    if group == "slots":
        return tuple(
            slot_column(side, slot, metric)
            for side in SIDES
            for slot in BATTING_SLOTS
            for metric in SLOT_METRICS
        )
    return tuple(difference_column(metric) for metric in GROUP_METRICS[group])


MODEL_COLUMNS: Final[tuple[str, ...]] = tuple(
    column for group in get_args(SwingGroup) for column in group_columns(group)
)
"""Every column a model may read from :data:`LINEUP_TABLE`."""


def load_game_features(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame | None:
    """The game table's model columns, or ``None`` when it is not built."""
    if not table_exists(connection, "gold", LINEUP_TABLE.split(".")[1]):
        return None
    return connection.execute(
        f"SELECT game_pk, {', '.join(MODEL_COLUMNS)} FROM {LINEUP_TABLE} ORDER BY game_pk"
    ).df()


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def _build(table: str, depends_on: tuple[str, ...]) -> TableBuild:
    return TableBuild(
        table=table, layer="gold", sources=SOURCES, depends_on=depends_on, builder=BUILDER_COMMAND
    )


def build_tables(
    connection: duckdb.DuckDBPyConnection, settings: SwingTimingSettings = SETTINGS
) -> None:
    """Materialise the five tables, in dependency order."""
    pitches = ("silver.pitches", "silver.games")
    counted = counted_condition(connection)
    materialize_table(
        connection, _build(TIMING_WINDOW_TABLE, ("silver.pitches",)), timing_windows_sql(settings)
    )
    materialize_table(
        connection,
        _build(BATTER_TABLE, (*pitches, TIMING_WINDOW_TABLE)),
        batter_table_sql(counted=counted),
    )
    materialize_table(
        connection,
        _build(MIX_TABLE, (*pitches, "silver.game_boxscore")),
        mix_table_sql(settings, counted),
    )
    materialize_table(
        connection,
        _build(TEAM_TIMING_TABLE, (*pitches, TIMING_WINDOW_TABLE)),
        team_timing_sql(settings, counted),
    )
    materialize_table(
        connection,
        _build(LINEUP_TABLE, (BATTER_TABLE, MIX_TABLE, TEAM_TIMING_TABLE, "silver.lineup_actual")),
        lineup_table_sql(settings),
    )


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class SwingQualityReport(BaseModel):
    """Grain, look-ahead and range checks on the five tables."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    batter_rows: int
    duplicate_batter_games: int
    season_value_on_first_game: int
    """Rows that are a batter's first game of a season yet carry a season-to-date value."""
    career_value_on_debut: int
    """Rows that are a batter's first game ever yet carry a career value."""
    shares_out_of_range: int
    """Share rates (empirical Bayes) outside 0-1."""
    tracking_before_measured: int
    """Values on games of a season before the rate's first season (bat tracking before 2023)."""
    duplicate_starts: int
    mix_not_summing_to_one: int
    """Starter mixes whose family or band shares do not add to 1."""
    duplicate_games: int
    lineup_slot_conflicts: int
    """Games where a side has two hitters in one slot."""
    timing_contexts: int
    inverted_timing_windows: int
    """Windows whose low edge is not below their high edge."""
    duplicate_team_games: int
    team_levels_out_of_range: int
    team_timing_before_tracking: int
    """Team timing values on games of a season before bat tracking (2023)."""
    flags_not_one_hot: int
    """Sides with a team timing level whose five flags do not hold exactly one 1."""
    level_shares_not_summing: int
    """Sides whose lineup timing-level shares do not add to 1."""
    mean_whiff_96p: float | None
    mean_bat_speed: float | None
    mean_good_timing: float | None


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_batter_games",
    "season_value_on_first_game",
    "career_value_on_debut",
    "shares_out_of_range",
    "tracking_before_measured",
    "duplicate_starts",
    "mix_not_summing_to_one",
    "duplicate_games",
    "lineup_slot_conflicts",
    "inverted_timing_windows",
    "duplicate_team_games",
    "team_levels_out_of_range",
    "team_timing_before_tracking",
    "flags_not_one_hot",
    "level_shares_not_summing",
)


def _flag_fault(side: Side) -> SqlText:
    """A side with a team timing level whose flags are not exactly one 1.

    A missing flag counts as -1, so a row with one is caught rather than skipped.
    """
    flags = " + ".join(f"COALESCE({team_timing_flag(side, level)}, -1)" for level in TIMING_LEVELS)
    return f"({side}_team_timing_level IS NOT NULL AND {flags} <> 1)"


def _share_fault(side: Side) -> SqlText:
    """A side with lineup level shares that do not add to 1 (a missing share counts as -1)."""
    columns = [lineup_timing_share(side, level) for level in TIMING_LEVELS]
    present = " OR ".join(f"{column} IS NOT NULL" for column in columns)
    total = " + ".join(f"COALESCE({column}, -1)" for column in columns)
    return f"(({present}) AND abs({total} - 1) > 0.001)"


def quality_report(connection: duckdb.DuckDBPyConnection) -> SwingQualityReport:
    """Measure the gates on the built tables."""
    shares = [rate for rate in SWING_RATES if rate.statistic == "share"]
    out_of_range = " OR ".join(f"{rate.name}_eb NOT BETWEEN 0 AND 1" for rate in shares)
    early_tracking = " OR ".join(
        f"(season < {rate.first_season} AND {rate.name}_eb IS NOT NULL)" for rate in SWING_RATES
    )
    season_cols = " OR ".join(f"{rate.name}_std IS NOT NULL" for rate in SWING_RATES)
    career_cols = " OR ".join(f"{rate.name}_career IS NOT NULL" for rate in SWING_RATES)
    family_sum = " + ".join(family_share_column(family) for family in SETTINGS.pitch_families)
    band_sum = " + ".join(band_share_column(band) for band in SETTINGS.velocity_bands)
    flag_checks = " OR ".join(_flag_fault(side) for side in SIDES)
    share_checks = " OR ".join(_share_fault(side) for side in SIDES)
    return SwingQualityReport(
        batter_rows=fetch_count(connection, f"SELECT count(*) FROM {BATTER_TABLE}"),
        duplicate_batter_games=fetch_count(
            connection,
            f"SELECT count(*) - count(DISTINCT (mlbam_id, game_pk)) FROM {BATTER_TABLE}",
        ),
        season_value_on_first_game=fetch_count(
            connection,
            f"""SELECT count(*) FROM (
                    SELECT *, row_number() OVER (PARTITION BY mlbam_id, season
                                                 ORDER BY game_start, game_pk) AS n
                    FROM {BATTER_TABLE}) WHERE n = 1 AND ({season_cols})""",
        ),
        career_value_on_debut=fetch_count(
            connection,
            f"""SELECT count(*) FROM (
                    SELECT *, row_number() OVER (PARTITION BY mlbam_id
                                                 ORDER BY game_start, game_pk) AS n
                    FROM {BATTER_TABLE}) WHERE n = 1 AND ({career_cols})""",
        ),
        shares_out_of_range=fetch_count(connection, f"SELECT count(*) FROM {BATTER_TABLE} WHERE {out_of_range}"),
        tracking_before_measured=fetch_count(
            connection, f"SELECT count(*) FROM {BATTER_TABLE} WHERE {early_tracking}"
        ),
        duplicate_starts=fetch_count(
            connection, f"SELECT count(*) - count(DISTINCT (game_pk, is_home)) FROM {MIX_TABLE}"
        ),
        mix_not_summing_to_one=fetch_count(
            connection,
            f"SELECT count(*) FROM {MIX_TABLE} WHERE abs({family_sum} - 1) > 0.001 OR abs({band_sum} - 1) > 0.001",
        ),
        duplicate_games=fetch_count(
            connection, f"SELECT count(*) - count(DISTINCT game_pk) FROM {LINEUP_TABLE}"
        ),
        lineup_slot_conflicts=fetch_count(
            connection,
            """SELECT count(*) FROM (SELECT game_pk, is_home, batting_order FROM silver.lineup_actual
                                     GROUP BY ALL HAVING count(*) > 1)""",
        ),
        timing_contexts=fetch_count(connection, f"SELECT count(*) FROM {TIMING_WINDOW_TABLE}"),
        inverted_timing_windows=fetch_count(
            connection, f"SELECT count(*) FROM {TIMING_WINDOW_TABLE} WHERE depth_low >= depth_high"
        ),
        duplicate_team_games=fetch_count(
            connection, f"SELECT count(*) - count(DISTINCT (game_pk, is_home)) FROM {TEAM_TIMING_TABLE}"
        ),
        team_levels_out_of_range=fetch_count(
            connection, f"SELECT count(*) FROM {TEAM_TIMING_TABLE} WHERE team_timing_level NOT BETWEEN 1 AND 5"
        ),
        team_timing_before_tracking=fetch_count(
            connection,
            f"SELECT count(*) FROM {TEAM_TIMING_TABLE} WHERE season < 2023 AND team_timing_pct IS NOT NULL",
        ),
        flags_not_one_hot=fetch_count(connection, f"SELECT count(*) FROM {LINEUP_TABLE} WHERE {flag_checks}"),
        level_shares_not_summing=fetch_count(connection, f"SELECT count(*) FROM {LINEUP_TABLE} WHERE {share_checks}"),
        mean_whiff_96p=fetch_optional_float(connection, f"SELECT avg(whiff_pct_fb_96p_eb) FROM {BATTER_TABLE}"),
        mean_bat_speed=fetch_optional_float(connection, f"SELECT avg(bat_speed_eb) FROM {BATTER_TABLE}"),
        mean_good_timing=fetch_optional_float(connection, f"SELECT avg({TIMING_VALUE}) FROM {BATTER_TABLE}"),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: SwingQualityReport, persist: bool = True
) -> None:
    """Fail unless ``report`` passes every gate.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        *zero_rules(report, QUALITY_ZERO_CHECKS),
        range_rule("batter_rows", report.batter_rows, 400_000, 700_000),
        range_rule("mean_whiff_96p", report.mean_whiff_96p, 0.15, 0.35),
        range_rule("mean_bat_speed", report.mean_bat_speed, 65.0, 75.0),
        range_rule("mean_good_timing", report.mean_good_timing, 0.2, 0.4),
        range_rule("timing_contexts", report.timing_contexts, 1, 3 * len(SETTINGS.timing_classes)),
    ]
    enforce_quality_rules(connection, LINEUP_TABLE, rules, persist=persist)


def build() -> None:
    """Build the five tables and enforce their gates."""
    with connect() as connection:
        logger.info("Swing timing")
        build_tables(connection)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the five swing-timing tables and enforce their gates.

    ``--report`` only prints the gates (read-only).
    """
    parser = argparse.ArgumentParser(description="Swing-timing and contact features")
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    arguments = parser.parse_args(argv)
    if not arguments.report:
        build()
        return 0
    with connect(read_only=True) as connection:
        report = quality_report(connection)
        print(report.model_dump())
        enforce(connection, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
