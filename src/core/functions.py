"""Pure baseball formulas and the canonical definitions shared across the pipeline.

Nothing here performs I/O. Every formula operates element-wise on pandas Series (with
plain numbers accepted where a component is a constant, e.g. hit-by-pitch = 0 for a
box score that does not report it) and returns ``NaN`` rather than dividing by zero.

The arithmetic in each formula is written in a fixed order on purpose: the model's
feature values were produced with exactly these expressions, and floating-point
addition is not associative, so reordering terms could shift features in the last
decimal place.
"""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Final, TypeAlias

import numpy as np
import pandas as pd

FloatSeries: TypeAlias = "pd.Series[float]"
SeriesOrNumber: TypeAlias = "pd.Series[float] | float"

# ---------------------------------------------------------------------------
# Canonical definitions
# ---------------------------------------------------------------------------
SLOT_PA_WEIGHTS: Final[dict[int, float]] = {
    1: 4.62,
    2: 4.51,
    3: 4.41,
    4: 4.30,
    5: 4.20,
    6: 4.09,
    7: 3.99,
    8: 3.88,
    9: 3.78,
}
"""League-average plate appearances per game by batting-order slot.

Lineup aggregates weight each hitter's rate by these so a batting order enters as a
smooth PA-share weight rather than a sparse per-slot feature, and so leadoff hitters
(who bat ~22% more often than the 9-hole) count proportionally more. Only the
relative spread matters, so exact values are not critical.
"""

LEAGUE_WOBA_PRIOR: Final[float] = 0.317
"""Constant league wOBA used as a prior when a hitter has no stats row."""

HARD_HIT_MPH: Final[float] = 95.0
"""Statcast hard-hit threshold (exit velocity, mph)."""

BARREL_CODE: Final[int] = 6
"""Statcast ``launch_speed_angle`` classification code for a barrel."""

CALLED_STRIKE_DESCRIPTION: Final[str] = "called_strike"

WHIFF_DESCRIPTIONS: Final[frozenset[str]] = frozenset(
    {
        "swinging_strike",
        "swinging_strike_blocked",
        # A foul tip is caught for a strike (a strikeout on strike 3), so Statcast counts it
        # as a swing-and-miss; leaving it out understated whiff% by ~2 points.
        "foul_tip",
        # Bunt misses are already swings, so excluding them would classify them as contact.
        "missed_bunt",
        "bunt_foul_tip",
    }
)
"""Pitch descriptions counted as a whiff (Baseball Savant convention)."""

SWING_DESCRIPTIONS: Final[frozenset[str]] = frozenset(
    {
        "swinging_strike",
        "swinging_strike_blocked",
        "foul",
        "foul_tip",
        "hit_into_play",
        # Deprecated Statcast variants, kept so older files are counted identically.
        "hit_into_play_no_out",
        "hit_into_play_score",
        "missed_bunt",
        "bunt_foul_tip",
    }
)
"""Pitch descriptions counted as a swing (misses, fouls, balls in play, bunts)."""

INNINGS_PITCHED_COLUMNS: Final[tuple[str, ...]] = (
    "homeSP_IP",
    "awaySP_IP",
    "homePitchingIP",
    "awayPitchingIP",
)
"""Box-score columns recorded in baseball innings notation (5.1 = 5⅓ innings)."""


# ---------------------------------------------------------------------------
# Generic ratios
# ---------------------------------------------------------------------------
def safe_ratio(numerator: SeriesOrNumber, denominator: FloatSeries) -> FloatSeries:
    """Element-wise ``numerator / denominator`` with ``NaN`` wherever the denominator is 0."""
    return numerator / denominator.replace(0, np.nan)


def rounded_ratio(
    numerator: SeriesOrNumber, denominator: FloatSeries, digits: int = 4
) -> FloatSeries:
    """:func:`safe_ratio` rounded to ``digits`` decimal places."""
    return safe_ratio(numerator, denominator).round(digits)


# ---------------------------------------------------------------------------
# Batting
# ---------------------------------------------------------------------------
def plate_appearances(
    at_bats: SeriesOrNumber,
    walks: SeriesOrNumber = 0,
    hit_by_pitch: SeriesOrNumber = 0,
    sacrifice_flies: SeriesOrNumber = 0,
) -> FloatSeries:
    """PA = AB + BB + HBP + SF. Components a source does not report default to 0."""
    return at_bats + walks + hit_by_pitch + sacrifice_flies  # type: ignore[return-value]  # at least one Series in practice


def batting_average(hits: FloatSeries, at_bats: FloatSeries) -> FloatSeries:
    """AVG = H / AB."""
    return safe_ratio(hits, at_bats)


def on_base_percentage(
    hits: FloatSeries,
    walks: FloatSeries,
    hit_by_pitch: SeriesOrNumber,
    sacrifice_flies: SeriesOrNumber,
    at_bats: FloatSeries,
) -> FloatSeries:
    """OBP = (H + BB + HBP) / (AB + BB + HBP + SF)."""
    denominator = at_bats + walks + hit_by_pitch + sacrifice_flies
    return safe_ratio(hits + walks + hit_by_pitch, denominator)


def slugging_percentage(
    hits: FloatSeries,
    doubles: FloatSeries,
    triples: FloatSeries,
    home_runs: FloatSeries,
    at_bats: FloatSeries,
) -> FloatSeries:
    """SLG = (1B + 2·2B + 3·3B + 4·HR) / AB, with singles derived from total hits."""
    total_bases = hits - doubles - triples - home_runs + 2 * doubles + 3 * triples + 4 * home_runs
    return safe_ratio(total_bases, at_bats)


def on_base_plus_slugging(
    hits: FloatSeries,
    doubles: FloatSeries,
    triples: FloatSeries,
    home_runs: FloatSeries,
    walks: FloatSeries,
    hit_by_pitch: SeriesOrNumber,
    sacrifice_flies: SeriesOrNumber,
    at_bats: FloatSeries,
) -> FloatSeries:
    """OPS = OBP + SLG."""
    on_base = on_base_percentage(hits, walks, hit_by_pitch, sacrifice_flies, at_bats)
    slugging = slugging_percentage(hits, doubles, triples, home_runs, at_bats)
    return on_base + slugging


def batting_average_on_balls_in_play(
    hits: FloatSeries,
    home_runs: FloatSeries,
    at_bats: FloatSeries,
    strikeouts: FloatSeries,
    sacrifice_flies: SeriesOrNumber,
) -> FloatSeries:
    """BABIP = (H − HR) / (AB − K − HR + SF)."""
    denominator = at_bats - strikeouts - home_runs + sacrifice_flies
    return safe_ratio(hits - home_runs, denominator)


def isolated_power(
    doubles: FloatSeries, triples: FloatSeries, home_runs: FloatSeries, at_bats: FloatSeries
) -> FloatSeries:
    """ISO = (2B + 2·3B + 3·HR) / AB."""
    return safe_ratio(doubles + 2 * triples + 3 * home_runs, at_bats)


def runs_per_at_bat(runs: FloatSeries, at_bats: FloatSeries) -> FloatSeries:
    """Runs scored per at-bat."""
    return safe_ratio(runs, at_bats)


def home_run_rate(
    home_runs: FloatSeries,
    at_bats: FloatSeries,
    walks: SeriesOrNumber = 0,
    hit_by_pitch: SeriesOrNumber = 0,
    sacrifice_flies: SeriesOrNumber = 0,
) -> FloatSeries:
    """HR / PA (FanGraphs convention)."""
    return safe_ratio(home_runs, plate_appearances(at_bats, walks, hit_by_pitch, sacrifice_flies))


def batter_walk_rate(
    walks: FloatSeries,
    at_bats: FloatSeries,
    hit_by_pitch: SeriesOrNumber = 0,
    sacrifice_flies: SeriesOrNumber = 0,
) -> FloatSeries:
    """BB / PA. Walks are not part of AB, so BB/AB would not be a proportion."""
    return safe_ratio(walks, plate_appearances(at_bats, walks, hit_by_pitch, sacrifice_flies))


def batter_strikeout_rate(
    strikeouts: FloatSeries,
    at_bats: FloatSeries,
    walks: SeriesOrNumber = 0,
    hit_by_pitch: SeriesOrNumber = 0,
    sacrifice_flies: SeriesOrNumber = 0,
) -> FloatSeries:
    """K / PA (FanGraphs convention)."""
    return safe_ratio(strikeouts, plate_appearances(at_bats, walks, hit_by_pitch, sacrifice_flies))


def pitches_per_plate_appearance(
    pitches: FloatSeries,
    at_bats: FloatSeries,
    walks: SeriesOrNumber = 0,
    hit_by_pitch: SeriesOrNumber = 0,
    sacrifice_flies: SeriesOrNumber = 0,
) -> FloatSeries:
    """Pitches seen per PA — a batter-side patience measure.

    Dividing offensive pitches by *defensive* innings would mix opposite halves of the
    game (and a winning home team never bats in the 9th), so PA is the denominator.
    """
    return safe_ratio(pitches, plate_appearances(at_bats, walks, hit_by_pitch, sacrifice_flies))


# ---------------------------------------------------------------------------
# Pitching
# ---------------------------------------------------------------------------
def ip_to_decimal(
    innings_pitched: SeriesOrNumber | Sequence[float], strict: bool = True
) -> FloatSeries:
    """Convert baseball innings notation to true decimal innings.

    Box scores record partial innings in thirds using the decimal digit as a suffix:
    ``5.1`` is 5⅓ and ``5.2`` is 5⅔ innings. Reading the raw float as a decimal
    understates every partial-inning outing by up to 0.467 IP — precisely when a
    starter is pulled mid-inning, so the error correlates with start quality.

    Args:
        innings_pitched: Values in baseball notation.
        strict: Raise if a fractional part is not .0/.1/.2, so a source that switches
            to true decimals fails loudly instead of being silently mangled.

    Returns:
        Innings as true decimals (``NaN`` preserved).

    Raises:
        ValueError: If ``strict`` and a value is not in baseball notation.
    """
    values = (
        innings_pitched if isinstance(innings_pitched, pd.Series) else pd.Series(innings_pitched)
    )
    numeric = pd.to_numeric(values, errors="coerce")
    whole_innings: FloatSeries = np.floor(numeric)
    fraction = (numeric - whole_innings).round(1)
    if strict:
        invalid = fraction[fraction.notna() & ~fraction.isin([0.0, 0.1, 0.2])]
        if len(invalid):
            examples = sorted(numeric[invalid.index].unique())[:5]
            raise ValueError(
                f"innings-pitched values are not in baseball .0/.1/.2 notation ({len(invalid)} rows, "
                f"e.g. {examples}). If the source now emits true decimals, call with strict=False."
            )
    return whole_innings + fraction * 10.0 / 3.0


def batters_faced(
    innings: FloatSeries,
    hits: SeriesOrNumber = 0,
    walks: SeriesOrNumber = 0,
    hit_by_pitch: SeriesOrNumber = 0,
) -> FloatSeries:
    """Approximate batters faced: outs (IP·3) plus baserunners allowed.

    Exact BF is not in the box score; outs + H + BB + HBP recovers it to within the
    handful of reached-on-error and sacrifice cases per game.
    """
    return innings * 3 + hits + walks + hit_by_pitch


def walks_plus_hits_per_inning(
    walks: FloatSeries, hits: FloatSeries, innings: FloatSeries
) -> FloatSeries:
    """WHIP = (BB + H) / IP."""
    return safe_ratio(walks + hits, innings)


def fielding_independent_pitching(
    home_runs: FloatSeries,
    walks: FloatSeries,
    hit_by_pitch: SeriesOrNumber,
    strikeouts: FloatSeries,
    innings: FloatSeries,
    fip_constant: float = 3.15,
) -> FloatSeries:
    """FIP = (13·HR + 3·(BB + HBP) − 2·K) / IP + constant.

    The constant varies by season (FanGraphs "guts"); team rolling features use the
    flat default, while player features use the season-correct value in SQL.
    """
    return (
        safe_ratio(13 * home_runs + 3 * (walks + hit_by_pitch) - 2 * strikeouts, innings)
        + fip_constant
    )


def pitcher_strikeout_rate(
    strikeouts: FloatSeries,
    innings: FloatSeries,
    hits: SeriesOrNumber = 0,
    walks: SeriesOrNumber = 0,
    hit_by_pitch: SeriesOrNumber = 0,
) -> FloatSeries:
    """K / batters faced (FanGraphs K%). IP·3 alone counts outs, not batters."""
    return safe_ratio(strikeouts, batters_faced(innings, hits, walks, hit_by_pitch))


def pitcher_walk_rate(
    walks: FloatSeries,
    innings: FloatSeries,
    hits: SeriesOrNumber = 0,
    hit_by_pitch: SeriesOrNumber = 0,
) -> FloatSeries:
    """BB / batters faced (FanGraphs BB%)."""
    return safe_ratio(walks, batters_faced(innings, hits, walks, hit_by_pitch))


def strikeout_to_walk_ratio(strikeouts: FloatSeries, walks: FloatSeries) -> FloatSeries:
    """K / BB."""
    return safe_ratio(strikeouts, walks)


def per_nine_innings(count: FloatSeries, innings: FloatSeries) -> FloatSeries:
    """Events per nine innings, e.g. HR/9 or H/9."""
    return safe_ratio(count, innings) * 9


def pitches_per_inning(pitches: FloatSeries, innings: FloatSeries) -> FloatSeries:
    """Pitches thrown per inning pitched."""
    return safe_ratio(pitches, innings)


# ---------------------------------------------------------------------------
# Betting odds
# ---------------------------------------------------------------------------
def american_to_probability(odds: float | None) -> float | None:
    """Convert an American moneyline price to its implied win probability (vig included).

    Returns:
        The implied probability, or ``None`` for a missing price.
    """
    if odds is None or pd.isna(odds):
        return None
    if odds > 0:
        return 100 / (odds + 100)
    return -odds / (-odds + 100)


def american_to_decimal(odds: float | None) -> float | None:
    """Convert an American moneyline price to decimal odds (total return per unit staked).

    Returns:
        The decimal odds, or ``None`` for a missing price.
    """
    if odds is None or pd.isna(odds):
        return None
    if odds > 0:
        return 1 + odds / 100
    return 1 + 100 / -odds


# ---------------------------------------------------------------------------
# Leakage-safe rolling averages
# ---------------------------------------------------------------------------
def add_lagged_rolling_means(
    frame: pd.DataFrame,
    team_column: str,
    window_size: int,
    columns: Sequence[str],
    lag: int = 1,
    suffix: str = "_rolling_avg",
    season_column: str | None = None,
    excluded_games: AbstractSet[int] = frozenset(),
    game_column: str = "game_id",
) -> pd.DataFrame:
    """Append per-team rolling means of ``columns``, shifted so no row sees itself.

    With ``lag=1`` a team's value for game N averages only games before N — the
    project's core no-lookahead rule. Passing ``season_column`` restarts every window
    each season, so a window can never reach across a gap in the data (such as the
    missing 2020 season) or mix prior-year form into current-year features.

    Args:
        frame: One row per team-game, with a ``game_date`` column.
        team_column: Column identifying the team.
        window_size: Number of prior games averaged.
        columns: Columns to average.
        lag: Games to shift the window back (1 = exclude the current game).
        suffix: Appended to each averaged column's name.
        season_column: Optional column that resets windows when it changes.
        excluded_games: Games (in ``game_column``) that keep their slot in the window and add
            nothing: games finished on a later day (:mod:`src.warehouse.finished_later`).
        game_column: Column holding each row's game id.

    Returns:
        ``frame`` sorted by team (and season) and date, with the rolling columns appended,
        rounded to 4 decimal places.
    """
    group_keys = [team_column] if season_column is None else [team_column, season_column]
    sorted_frame = frame.sort_values(by=[*group_keys, "game_date"]).reset_index(drop=True)
    counted_values = sorted_frame[list(columns)]
    if excluded_games:
        counted_values = counted_values.mask(sorted_frame[game_column].isin(excluded_games))
    rolling_means = (
        counted_values.groupby([sorted_frame[key] for key in group_keys])
        .rolling(window=window_size, min_periods=1)
        .mean()
    )
    group_levels = list(range(len(group_keys)))
    lagged_means = rolling_means.groupby(level=group_levels).shift(lag)
    lagged_means = lagged_means.reset_index(level=group_levels, drop=True)
    lagged_means.columns = [f"{column}{suffix}" for column in columns]
    lagged_means = lagged_means.round(4)
    return pd.concat(
        [sorted_frame.reset_index(drop=True), lagged_means.reset_index(drop=True)], axis=1
    )
