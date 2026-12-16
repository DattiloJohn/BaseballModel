"""Batter-level Statcast rates for ``gold.batter_game_stats`` (see :mod:`src.players.player_features`).

Each rate is a per-game numerator and denominator (:class:`BatterRate`), rolled over the same
windows as the existing batter rates:

``{name}_std``     season to date, raw (omitted where the table already has it, e.g. K%)
``{name}_r15``     the last 15 games
``{name}_r30``     the last 30 games
``{name}_career``  the career, spanning seasons
``{name}_eb``      empirical Bayes: the season rate shrunk toward the rate over EARLIER seasons,
                   which is shrunk toward that season's league rate, as ``woba_eb`` is

Every window ends at the game before the target, so a game never contributes to its own
features. The prior ends at the previous season, so no game enters both the prior and the
season term. Definitions follow :mod:`src.statcast.statcast_aggregates` (Savant zones 1-9 and 11-14, the
swing and whiff sets, a pulled fly ball or line drive, a sweet spot of 8-32 degrees), so a
batter's values agree with the team values and with :mod:`src.analysis.stat_stability`.

The shrinkage constants are each rate's stabilization point (alpha = 0.5) in its own denominator unit,
measured with :func:`src.analysis.stat_stability.stabilization` on the selection seasons 2016-2021 only. The
confirmation seasons do not inform them. Measured on all seasons 2016-2026 they were 37 (K%), 36
(hard-hit), 44 (exit velocity), 314 (sweet spot), 78 (fly-ball proxy for pull-air), 78 (Z-swing), 53
(whiff) and 145 (xBA on contact); the selection values in ``BATTER_RATES`` replaced those. Each
value is the first point of the measurement grid at which reliability reaches 0.5, so the true
point lies within one grid step below it: about 8 batted balls, 12 plate appearances, 15 zone
pitches, 17 swings or 34 pitches. The league rates are per season, the convention of
:data:`src.players.player_features.LEAGUE_SEASON_CONSTANTS`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, field_validator

from src.core.sql_helpers import COUNTED_FILTER, SqlText, sql_in_list
from src.statcast.statcast_sql import (
    IN_ZONE,
    OUT_OF_ZONE,
    PULLED_TO_PULL_FIELD,
    SWING_IN_LIST,
    WHIFF_IN_LIST,
    tracked_batted_ball,
)

NON_AT_BAT_EVENTS: Final[tuple[str, ...]] = (
    "walk",
    "hit_by_pitch",
    "sac_fly",
    "sac_fly_double_play",
    "catcher_interf",
)
"""Plate-appearance events that are not at-bats (the same list as the batter table)."""

TRACKED_BATTED_BALL_SQL: Final[SqlText] = tracked_batted_ball()
"""A batted ball whose spray and launch angle were both tracked (the pull-air denominator)."""

PULLED_AIR_SQL: Final[SqlText] = (
    f"{TRACKED_BATTED_BALL_SQL} AND launch_angle >= 10 AND {PULLED_TO_PULL_FIELD}"
)
"""A tracked batted ball in the air (launch angle 10 degrees or more) hit to the pull side."""


class BatterRate(BaseModel):
    """One batter rate: what it counts and how it is shrunk."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    """Stem of the output columns, e.g. ``chase_pct`` gives ``chase_pct_eb``."""
    numerator: str
    """Per-game count in :data:`BATTER_COUNT_COLUMNS`."""
    denominator: str
    """Per-game count in :data:`BATTER_COUNT_COLUMNS`."""
    stabilization: float
    """Empirical-Bayes weight, in the denominator's unit: the measured alpha = 0.5 point."""
    stabilization_unit: str
    description: str
    emit_season_rate: bool = True
    """False where ``gold.batter_game_stats`` already publishes the season rate as ``{name}_std``."""
    round_digits: int = 4

    @field_validator("name")
    @classmethod
    def _name_is_snake_case(cls, name: str) -> str:
        if not name or not name.replace("_", "").isalnum() or name != name.lower():
            raise ValueError(f"rate name must be lower snake_case: {name!r}")
        return name


PA_ENDING: Final[SqlText] = "woba_denom > 0"
"""The pitch that ends a plate appearance. Batted-ball counts use only these, as the batter table's
barrel and hard-hit counts do, so a sacrifice bunt (in play, but not a plate appearance) is not a
batted ball here, matching the team-level pull-air."""

COUNTED_PA: Final[SqlText] = (
    f"({PA_ENDING} OR events IN ('strikeout', 'strikeout_double_play', 'walk', 'hit_by_pitch'))"
)
"""A plate appearance for counting: one with a wOBA denominator, or any strikeout, walk or hit
batter. Savant sends some of those three without a denominator; they still happened, so counts take
them (as Savant's strikeout and walk rates do) while wOBA sums stay on the denominator."""

BATTER_PITCH_COUNTS: Final[dict[str, SqlText]] = {
    "pitches": "count(*)",
    "swings": f"count(*) FILTER (WHERE description IN {SWING_IN_LIST})",
    "whiffs": f"count(*) FILTER (WHERE description IN {WHIFF_IN_LIST})",
    "in_zone_pitches": f"count(*) FILTER (WHERE {IN_ZONE})",
    "in_zone_swings": f"count(*) FILTER (WHERE {IN_ZONE} AND description IN {SWING_IN_LIST})",
    "out_zone_pitches": f"count(*) FILTER (WHERE {OUT_OF_ZONE})",
    "out_zone_swings": f"count(*) FILTER (WHERE {OUT_OF_ZONE} AND description IN {SWING_IN_LIST})",
    "batted_ev": f"count(*) FILTER (WHERE {PA_ENDING} AND type='X' AND launch_speed IS NOT NULL)",
    "exit_velocity_sum": (
        f"COALESCE(sum(launch_speed) FILTER (WHERE {PA_ENDING} AND type='X' "
        "AND launch_speed IS NOT NULL), 0)"
    ),
    "batted_with_angle": (
        f"count(*) FILTER (WHERE {PA_ENDING} AND type='X' AND launch_angle IS NOT NULL)"
    ),
    "sweet_spot": (
        f"count(*) FILTER (WHERE {PA_ENDING} AND type='X' AND launch_angle BETWEEN 8 AND 32)"
    ),
    "tracked_batted": f"count(*) FILTER (WHERE {PA_ENDING} AND {TRACKED_BATTED_BALL_SQL})",
    "pulled_air": f"count(*) FILTER (WHERE {PA_ENDING} AND {PULLED_AIR_SQL})",
    # A game with no batted ball has an expected numerator of 0, not NULL: its at-bats were all
    # strikeouts, and a window holding only such games must read 0 rather than no value.
    "xba_numerator": (
        "COALESCE(sum(estimated_ba_using_speedangle) FILTER (WHERE woba_denom > 0 AND type='X' "
        f"AND events NOT IN {sql_in_list(NON_AT_BAT_EVENTS)}), 0)"
    ),
    "xba_denominator": (
        f"count(*) FILTER (WHERE {COUNTED_PA} AND events NOT IN {sql_in_list(NON_AT_BAT_EVENTS)} "
        "AND (type <> 'X' OR estimated_ba_using_speedangle IS NOT NULL))"
    ),
}
"""Pitch-level counts per (batter, game), before any window. Names are the count columns."""

BATTER_PA_COUNTS: Final[tuple[str, ...]] = ("pa", "k", "bb", "barrels", "batted", "hardhit")
"""Counts the batter table already computes per (batter, game) from plate appearances."""

BATTER_COUNT_COLUMNS: Final[frozenset[str]] = frozenset({*BATTER_PITCH_COUNTS, *BATTER_PA_COUNTS})
"""Every per-game count a rate may use."""

BATTER_RATES: Final[tuple[BatterRate, ...]] = (
    BatterRate(
        name="k_pct",
        numerator="k",
        denominator="pa",
        stabilization=26,
        stabilization_unit="PA",
        description="strikeouts per plate appearance",
        emit_season_rate=False,
    ),
    BatterRate(
        name="bb_pct",
        numerator="bb",
        denominator="pa",
        stabilization=97,
        stabilization_unit="PA",
        description="walks per plate appearance",
        emit_season_rate=False,
    ),
    BatterRate(
        name="barrel_pct",
        numerator="barrels",
        denominator="batted",
        stabilization=44,
        stabilization_unit="batted ball",
        description="barrels per batted ball with exit velocity",
        emit_season_rate=False,
    ),
    BatterRate(
        name="hardhit_pct",
        numerator="hardhit",
        denominator="batted",
        stabilization=27,
        stabilization_unit="batted ball",
        description="batted balls at 95 mph or more",
        emit_season_rate=False,
    ),
    BatterRate(
        name="exit_velocity",
        numerator="exit_velocity_sum",
        denominator="batted_ev",
        stabilization=36,
        stabilization_unit="batted ball",
        description="mean exit velocity (mph) over batted balls",
        round_digits=2,
    ),
    BatterRate(
        name="sweet_spot_pct",
        numerator="sweet_spot",
        denominator="batted_with_angle",
        stabilization=255,
        stabilization_unit="batted ball",
        description="batted balls at 8-32 degrees of launch angle",
    ),
    BatterRate(
        name="pull_air_pct",
        numerator="pulled_air",
        denominator="tracked_batted",
        stabilization=86,
        stabilization_unit="batted ball (fly-ball proxy)",
        description="tracked batted balls in the air (10+ degrees) hit to the pull side",
    ),
    BatterRate(
        name="chase_pct",
        numerator="out_zone_swings",
        denominator="out_zone_pitches",
        stabilization=48,
        stabilization_unit="out-of-zone pitch",
        description="swings at pitches out of the zone (zones 11-14)",
    ),
    BatterRate(
        name="zswing_pct",
        numerator="in_zone_swings",
        denominator="in_zone_pitches",
        stabilization=63,
        stabilization_unit="in-zone pitch",
        description="swings at pitches in the zone (zones 1-9)",
    ),
    BatterRate(
        name="whiff_pct",
        numerator="whiffs",
        denominator="swings",
        stabilization=36,
        stabilization_unit="swing",
        description="swings and misses per swing",
    ),
    BatterRate(
        name="swing_pct",
        numerator="swings",
        denominator="pitches",
        stabilization=104,
        stabilization_unit="pitch",
        description="swings per pitch seen",
    ),
    BatterRate(
        name="xba",
        numerator="xba_numerator",
        denominator="xba_denominator",
        stabilization=137,
        stabilization_unit="batted ball (xBA on contact, proxy)",
        description="expected batting average over at-bats (xBA on contact, strikeouts at 0)",
    ),
)
"""The batter rates, in output-column order. Every name is a window-rolled column family."""


def _validate_rate_inputs(rates: Sequence[BatterRate]) -> None:
    """Every numerator and denominator must be a per-game count, and names must be unique."""
    names = [rate.name for rate in rates]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate batter rate names: {sorted(names)}")
    for rate in rates:
        for count in (rate.numerator, rate.denominator):
            if count not in BATTER_COUNT_COLUMNS:
                raise ValueError(f"{rate.name} uses an unknown count: {count}")


_validate_rate_inputs(BATTER_RATES)


def batter_pitch_counts_sql() -> SqlText:
    """Per-(batter, game) pitch-level counts for :data:`BATTER_PITCH_COUNTS`.

    Pitch-level, so a pitch that does not end a plate appearance still counts (chase and
    swing rates need every pitch). Rows are one per batter-game with at least one pitch.
    """
    expressions = ",\n               ".join(
        f"{expression} AS {name}" for name, expression in BATTER_PITCH_COUNTS.items()
    )
    return f"""
        SELECT batter AS mlbam_id, game_pk,
               {expressions}
        FROM silver.pitches
        WHERE batter IS NOT NULL
        GROUP BY batter, game_pk
    """


def window_sum_columns(rate: BatterRate) -> list[str]:
    """The windowed sums of ``rate``'s numerator and denominator, as SQL select items.

    The window names are the batter table's (``w_season``, ``w_r15``, ``w_r30``, ``w_career``).
    Each sum is named ``<prefix>_<rate>_num`` or ``_den``, with prefix ``s`` (season), ``r15``,
    ``r30`` or ``c`` (career). The earlier-season sums (prefix ``p``) are not game windows: see
    :func:`prior_sums`.
    """
    prefixes = {"w_season": "s", "w_r15": "r15", "w_r30": "r30", "w_career": "c"}
    items = []
    for window, prefix in prefixes.items():
        items.append(
            f"sum({rate.numerator}) {COUNTED_FILTER} OVER {window} AS {prefix}_{rate.name}_num"
        )
        items.append(
            f"sum({rate.denominator}) {COUNTED_FILTER} OVER {window} AS {prefix}_{rate.name}_den"
        )
    return items


def prior_sums(rate: BatterRate) -> dict[str, str]:
    """``rate``'s earlier-season sums for :func:`earlier_season_sums_sql`: column -> count summed.

    The columns are ``p_<rate>_num`` and ``p_<rate>_den``, which :func:`career_prior_sql` reads.
    """
    return {f"p_{rate.name}_num": rate.numerator, f"p_{rate.name}_den": rate.denominator}


def earlier_season_sums_sql(source: str, sums: Mapping[str, str]) -> SqlText:
    """Each count of ``source`` summed over the player's EARLIER seasons, per (player, season).

    ``source`` holds one row per (player, game) with ``mlbam_id``, ``season``, the
    :data:`~src.core.sql_helpers.COUNTED_COLUMN` and the per-game counts (a game finished on a
    later day adds nothing); ``sums`` maps each output column to the count it sums. A season with no earlier season
    reads NULL, as does a count that is NULL in every earlier game, so callers COALESCE to 0.

    The counts are summed per season first, then rolled over the season rows with a ROWS frame
    ending one season back. That is the frame a RANGE window ``ORDER BY season RANGE BETWEEN
    UNBOUNDED PRECEDING AND 1 PRECEDING`` over the game rows gives, but DuckDB 1.5.4 computed that
    RANGE frame wrongly at times when it shared a sort with the career ROWS window and ran on
    several threads (found 2026-10-17), so it is not used.
    """
    season_totals = ",\n                       ".join(
        f"sum({count}) {COUNTED_FILTER} AS {count}" for count in dict.fromkeys(sums.values())
    )
    rolled = ",\n                   ".join(
        f"sum({count}) OVER w_earlier AS {column}" for column, count in sums.items()
    )
    return f"""
            SELECT mlbam_id, season,
                   {rolled}
            FROM (
                SELECT mlbam_id, season,
                       {season_totals}
                FROM {source}
                GROUP BY mlbam_id, season
            )
            WINDOW w_earlier AS (PARTITION BY mlbam_id ORDER BY season
                                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    """


def rate_output_columns(rate: BatterRate) -> list[str]:
    """The published columns of ``rate``, as select items over the ``rolled`` and ``eb`` CTEs."""
    name = rate.name
    digits = rate.round_digits
    columns = []
    if rate.emit_season_rate:
        columns.append(f"round(s_{name}_num / NULLIF(s_{name}_den, 0), {digits}) AS {name}_std")
    columns.extend(
        [
            f"round(r15_{name}_num / NULLIF(r15_{name}_den, 0), {digits}) AS {name}_r15",
            f"round(r30_{name}_num / NULLIF(r30_{name}_den, 0), {digits}) AS {name}_r30",
            f"round(c_{name}_num / NULLIF(c_{name}_den, 0), {digits}) AS {name}_career",
            f"round(eb_{name}, {digits}) AS {name}_eb",
        ]
    )
    return columns


def career_prior_sql(rate: BatterRate, league_column: str) -> SqlText:
    """The rate over earlier seasons shrunk toward the season's league rate (the ``priored`` CTE).

    The sums are the ``p_`` (earlier-season) ones, not the career: a game of the current season
    enters only the season term.
    """
    k = rate.stabilization
    return (
        f"(COALESCE(p_{rate.name}_num, 0) + {league_column} * {k}) "
        f"/ (COALESCE(p_{rate.name}_den, 0) + {k}) AS prior_{rate.name}"
    )


def season_eb_sql(rate: BatterRate) -> SqlText:
    """The season rate shrunk toward the earlier-season prior, in the ``eb`` CTE."""
    k = rate.stabilization
    return (
        f"(COALESCE(s_{rate.name}_num, 0) + prior_{rate.name} * {k}) "
        f"/ (COALESCE(s_{rate.name}_den, 0) + {k}) AS eb_{rate.name}"
    )


class LeagueBatterRates(BaseModel):
    """One season's league rate for every batter rate (the shrinkage target)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    k_pct: float
    bb_pct: float
    barrel_pct: float
    hardhit_pct: float
    exit_velocity: float
    sweet_spot_pct: float
    pull_air_pct: float
    chase_pct: float
    zswing_pct: float
    whiff_pct: float
    swing_pct: float
    xba: float


_LEAGUE_RATE_VALUES: Final[dict[int, tuple[float, ...]]] = {
    2016: (
        0.2167,
        0.0787,
        0.063,
        0.3555,
        88.387,
        0.3444,
        0.158,
        0.2867,
        0.6522,
        0.2375,
        0.4636,
        0.2479,
    ),
    2017: (
        0.2203,
        0.0816,
        0.063,
        0.3403,
        87.236,
        0.3491,
        0.1613,
        0.2739,
        0.6662,
        0.2444,
        0.463,
        0.2486,
    ),
    2018: (
        0.2262,
        0.081,
        0.0679,
        0.3605,
        88.289,
        0.3523,
        0.164,
        0.2768,
        0.6653,
        0.2503,
        0.4641,
        0.2418,
    ),
    2019: (
        0.2331,
        0.0824,
        0.0747,
        0.3715,
        88.569,
        0.3542,
        0.1664,
        0.2887,
        0.6715,
        0.2579,
        0.469,
        0.2463,
    ),
    2020: (
        0.2366,
        0.0894,
        0.077,
        0.3795,
        88.128,
        0.3506,
        0.1709,
        0.2737,
        0.665,
        0.2681,
        0.4586,
        0.2442,
    ),
    2021: (
        0.2342,
        0.0839,
        0.0799,
        0.3906,
        88.409,
        0.3512,
        0.1693,
        0.2761,
        0.6783,
        0.2612,
        0.4707,
        0.2382,
    ),
    2022: (
        0.2259,
        0.0796,
        0.0756,
        0.3862,
        88.273,
        0.3507,
        0.1716,
        0.291,
        0.6744,
        0.2564,
        0.4762,
        0.2387,
    ),
    2023: (
        0.2288,
        0.0839,
        0.0813,
        0.3964,
        88.714,
        0.3543,
        0.1753,
        0.2855,
        0.6704,
        0.2589,
        0.4721,
        0.244,
    ),
    2024: (
        0.2275,
        0.0796,
        0.0787,
        0.3913,
        88.514,
        0.3528,
        0.1773,
        0.2844,
        0.6754,
        0.2544,
        0.4765,
        0.2402,
    ),
    2025: (
        0.2241,
        0.0817,
        0.0867,
        0.4124,
        89.052,
        0.3568,
        0.1815,
        0.2809,
        0.6664,
        0.2535,
        0.4743,
        0.2427,
    ),
    2026: (
        0.2234,
        0.0866,
        0.0774,
        0.3893,
        88.335,
        0.3534,
        0.1858,
        0.3033,
        0.6642,
        0.2519,
        0.4732,
        0.2428,
    ),
}
"""Season values in the order of :class:`LeagueBatterRates`'s fields."""
LEAGUE_BATTER_RATES: Final[dict[int, LeagueBatterRates]] = {
    season: LeagueBatterRates(**dict(zip(LeagueBatterRates.model_fields, values, strict=True)))
    for season, values in _LEAGUE_RATE_VALUES.items()
}
"""Per-season league rates, measured on ``silver.pitches`` with the definitions above.

As with :data:`src.players.player_features.LEAGUE_SEASON_CONSTANTS`, a season's constant is its
full-season value. Extend this table when a season is ingested; a season without a row fails
the build rather than shrinking toward a made-up league rate.
"""


def league_rates_cte() -> SqlText:
    """A ``lg_rates(season, <rate>, ...)`` VALUES CTE from :data:`LEAGUE_BATTER_RATES`."""
    columns = ", ".join(LeagueBatterRates.model_fields)
    rows = ", ".join(
        "("
        + ", ".join(
            [str(season), *(repr(getattr(rates, name)) for name in LeagueBatterRates.model_fields)]
        )
        + ")"
        for season, rates in sorted(LEAGUE_BATTER_RATES.items())
    )
    return f"lg_rates(season, {columns}) AS (VALUES {rows})"


def require_league_seasons(seasons: Sequence[int]) -> None:
    """Fail unless every season has a league rate row."""
    missing = sorted(set(seasons) - set(LEAGUE_BATTER_RATES))
    if missing:
        raise ValueError(
            f"no league batter rates for seasons {missing}; add them to LEAGUE_BATTER_RATES"
        )


def league_rate_names() -> tuple[str, ...]:
    """Names of the league-rate columns, which must match the batter rates."""
    return tuple(LeagueBatterRates.model_fields)


def _validate_league_columns() -> None:
    """Every batter rate has a league column of the same name, and no league column is extra."""
    rate_names = {rate.name for rate in BATTER_RATES}
    if rate_names != set(LeagueBatterRates.model_fields):
        raise ValueError("LeagueBatterRates fields must match the batter rate names")


_validate_league_columns()


def rate_window_sums_sql() -> SqlText:
    """Windowed sums for every batter rate, as one comma-separated select list."""
    return ",\n                   ".join(
        item for rate in BATTER_RATES for item in window_sum_columns(rate)
    )


def rate_prior_sums() -> dict[str, str]:
    """Earlier-season sums for every batter rate, for :func:`earlier_season_sums_sql`."""
    return {column: count for rate in BATTER_RATES for column, count in prior_sums(rate).items()}


def rate_priors_sql() -> SqlText:
    """Earlier-season priors for every batter rate, for the ``priored`` CTE."""
    return ",\n                   ".join(
        career_prior_sql(rate, f"lg_rates.{rate.name}") for rate in BATTER_RATES
    )


def rate_eb_sql() -> SqlText:
    """Empirical-Bayes season estimates for every batter rate, for the ``eb`` CTE."""
    return ",\n                   ".join(season_eb_sql(rate) for rate in BATTER_RATES)


def rate_output_sql() -> SqlText:
    """Published columns for every batter rate, for the final select."""
    return ",\n            ".join(
        column for rate in BATTER_RATES for column in rate_output_columns(rate)
    )
