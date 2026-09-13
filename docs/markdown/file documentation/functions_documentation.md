# `src.functions`

## Purpose

Pure baseball formulas and the canonical definitions shared across the pipeline.

Nothing here performs I/O. Every formula operates element-wise on pandas Series (with
plain numbers accepted where a component is a constant, e.g. hit-by-pitch = 0 for a
box score that does not report it) and returns ``NaN`` rather than dividing by zero.

The arithmetic in each formula is written in a fixed order on purpose: the model's
feature values were produced with exactly these expressions, and floating-point
addition is not associative, so reordering terms could shift features in the last
decimal place.

## Constants

### `FloatSeries`

```python
FloatSeries: TypeAlias = 'pd.Series[float]'
```

### `SeriesOrNumber`

```python
SeriesOrNumber: TypeAlias = 'pd.Series[float] | float'
```

### `SLOT_PA_WEIGHTS`

```python
SLOT_PA_WEIGHTS: Final[dict[int, float]] = {1: 4.62, 2: 4.51, 3: 4.41, 4: 4.3, 5: 4.2, 6: 4.09, 7: 3.99, 8: 3.88, 9: 3.78}
```

League-average plate appearances per game by batting-order slot.

Lineup aggregates weight each hitter's rate by these so a batting order enters as a
smooth PA-share weight rather than a sparse per-slot feature, and so leadoff hitters
(who bat ~22% more often than the 9-hole) count proportionally more. Only the
relative spread matters, so exact values are not critical.

### `LEAGUE_WOBA_PRIOR`

```python
LEAGUE_WOBA_PRIOR: Final[float] = 0.317
```

Constant league wOBA used as a prior when a hitter has no stats row.

### `HARD_HIT_MPH`

```python
HARD_HIT_MPH: Final[float] = 95.0
```

Statcast hard-hit threshold (exit velocity, mph).

### `BARREL_CODE`

```python
BARREL_CODE: Final[int] = 6
```

Statcast ``launch_speed_angle`` classification code for a barrel.

### `CALLED_STRIKE_DESCRIPTION`

```python
CALLED_STRIKE_DESCRIPTION: Final[str] = 'called_strike'
```

### `WHIFF_DESCRIPTIONS`

```python
WHIFF_DESCRIPTIONS: Final[frozenset[str]] = frozenset({'swinging_strike', 'swinging_strike_blocked', 'foul_tip', 'missed_bunt', 'bunt_foul_tip'})
```

Pitch descriptions counted as a whiff (Baseball Savant convention).

### `SWING_DESCRIPTIONS`

```python
SWING_DESCRIPTIONS: Final[frozenset[str]] = frozenset({'swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip', 'hit_into_play', 'hit_into_play_no_out', 'hit_into_play_score', 'missed_bunt', 'bunt_foul_tip'})
```

Pitch descriptions counted as a swing (misses, fouls, balls in play, bunts).

### `INNINGS_PITCHED_COLUMNS`

```python
INNINGS_PITCHED_COLUMNS: Final[tuple[str, ...]] = ('homeSP_IP', 'awaySP_IP', 'homePitchingIP', 'awayPitchingIP')
```

Box-score columns recorded in baseball innings notation (5.1 = 5⅓ innings).

## Classes

*(none)*

## Functions

### `safe_ratio`

```python
def safe_ratio(numerator: SeriesOrNumber, denominator: FloatSeries) -> FloatSeries
```

Element-wise ``numerator / denominator`` with ``NaN`` wherever the denominator is 0.

### `rounded_ratio`

```python
def rounded_ratio(numerator: SeriesOrNumber, denominator: FloatSeries, digits: int = 4) -> FloatSeries
```

:func:`safe_ratio` rounded to ``digits`` decimal places.

### `plate_appearances`

```python
def plate_appearances(at_bats: SeriesOrNumber, walks: SeriesOrNumber = 0, hit_by_pitch: SeriesOrNumber = 0, sacrifice_flies: SeriesOrNumber = 0) -> FloatSeries
```

PA = AB + BB + HBP + SF. Components a source does not report default to 0.

### `batting_average`

```python
def batting_average(hits: FloatSeries, at_bats: FloatSeries) -> FloatSeries
```

AVG = H / AB.

### `on_base_percentage`

```python
def on_base_percentage(hits: FloatSeries, walks: FloatSeries, hit_by_pitch: SeriesOrNumber, sacrifice_flies: SeriesOrNumber, at_bats: FloatSeries) -> FloatSeries
```

OBP = (H + BB + HBP) / (AB + BB + HBP + SF).

### `slugging_percentage`

```python
def slugging_percentage(hits: FloatSeries, doubles: FloatSeries, triples: FloatSeries, home_runs: FloatSeries, at_bats: FloatSeries) -> FloatSeries
```

SLG = (1B + 2·2B + 3·3B + 4·HR) / AB, with singles derived from total hits.

### `on_base_plus_slugging`

```python
def on_base_plus_slugging(hits: FloatSeries, doubles: FloatSeries, triples: FloatSeries, home_runs: FloatSeries, walks: FloatSeries, hit_by_pitch: SeriesOrNumber, sacrifice_flies: SeriesOrNumber, at_bats: FloatSeries) -> FloatSeries
```

OPS = OBP + SLG.

### `batting_average_on_balls_in_play`

```python
def batting_average_on_balls_in_play(hits: FloatSeries, home_runs: FloatSeries, at_bats: FloatSeries, strikeouts: FloatSeries, sacrifice_flies: SeriesOrNumber) -> FloatSeries
```

BABIP = (H − HR) / (AB − K − HR + SF).

### `isolated_power`

```python
def isolated_power(doubles: FloatSeries, triples: FloatSeries, home_runs: FloatSeries, at_bats: FloatSeries) -> FloatSeries
```

ISO = (2B + 2·3B + 3·HR) / AB.

### `runs_per_at_bat`

```python
def runs_per_at_bat(runs: FloatSeries, at_bats: FloatSeries) -> FloatSeries
```

Runs scored per at-bat.

### `home_run_rate`

```python
def home_run_rate(home_runs: FloatSeries, at_bats: FloatSeries, walks: SeriesOrNumber = 0, hit_by_pitch: SeriesOrNumber = 0, sacrifice_flies: SeriesOrNumber = 0) -> FloatSeries
```

HR / PA (FanGraphs convention).

### `batter_walk_rate`

```python
def batter_walk_rate(walks: FloatSeries, at_bats: FloatSeries, hit_by_pitch: SeriesOrNumber = 0, sacrifice_flies: SeriesOrNumber = 0) -> FloatSeries
```

BB / PA. Walks are not part of AB, so BB/AB would not be a proportion.

### `batter_strikeout_rate`

```python
def batter_strikeout_rate(strikeouts: FloatSeries, at_bats: FloatSeries, walks: SeriesOrNumber = 0, hit_by_pitch: SeriesOrNumber = 0, sacrifice_flies: SeriesOrNumber = 0) -> FloatSeries
```

K / PA (FanGraphs convention).

### `pitches_per_plate_appearance`

```python
def pitches_per_plate_appearance(pitches: FloatSeries, at_bats: FloatSeries, walks: SeriesOrNumber = 0, hit_by_pitch: SeriesOrNumber = 0, sacrifice_flies: SeriesOrNumber = 0) -> FloatSeries
```

Pitches seen per PA — a batter-side patience measure.

Dividing offensive pitches by *defensive* innings would mix opposite halves of the
game (and a winning home team never bats in the 9th), so PA is the denominator.

### `ip_to_decimal`

```python
def ip_to_decimal(innings_pitched: SeriesOrNumber | Sequence[float], strict: bool = True) -> FloatSeries
```

Convert baseball innings notation to true decimal innings.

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

### `batters_faced`

```python
def batters_faced(innings: FloatSeries, hits: SeriesOrNumber = 0, walks: SeriesOrNumber = 0, hit_by_pitch: SeriesOrNumber = 0) -> FloatSeries
```

Approximate batters faced: outs (IP·3) plus baserunners allowed.

Exact BF is not in the box score; outs + H + BB + HBP recovers it to within the
handful of reached-on-error and sacrifice cases per game.

### `walks_plus_hits_per_inning`

```python
def walks_plus_hits_per_inning(walks: FloatSeries, hits: FloatSeries, innings: FloatSeries) -> FloatSeries
```

WHIP = (BB + H) / IP.

### `fielding_independent_pitching`

```python
def fielding_independent_pitching(home_runs: FloatSeries, walks: FloatSeries, hit_by_pitch: SeriesOrNumber, strikeouts: FloatSeries, innings: FloatSeries, fip_constant: float = 3.15) -> FloatSeries
```

FIP = (13·HR + 3·(BB + HBP) − 2·K) / IP + constant.

The constant varies by season (FanGraphs "guts"); team rolling features use the
flat default, while player features use the season-correct value in SQL.

### `pitcher_strikeout_rate`

```python
def pitcher_strikeout_rate(strikeouts: FloatSeries, innings: FloatSeries, hits: SeriesOrNumber = 0, walks: SeriesOrNumber = 0, hit_by_pitch: SeriesOrNumber = 0) -> FloatSeries
```

K / batters faced (FanGraphs K%). IP·3 alone counts outs, not batters.

### `pitcher_walk_rate`

```python
def pitcher_walk_rate(walks: FloatSeries, innings: FloatSeries, hits: SeriesOrNumber = 0, hit_by_pitch: SeriesOrNumber = 0) -> FloatSeries
```

BB / batters faced (FanGraphs BB%).

### `strikeout_to_walk_ratio`

```python
def strikeout_to_walk_ratio(strikeouts: FloatSeries, walks: FloatSeries) -> FloatSeries
```

K / BB.

### `per_nine_innings`

```python
def per_nine_innings(count: FloatSeries, innings: FloatSeries) -> FloatSeries
```

Events per nine innings, e.g. HR/9 or H/9.

### `pitches_per_inning`

```python
def pitches_per_inning(pitches: FloatSeries, innings: FloatSeries) -> FloatSeries
```

Pitches thrown per inning pitched.

### `american_to_probability`

```python
def american_to_probability(odds: float | None) -> float | None
```

Convert an American moneyline price to its implied win probability (vig included).

Returns:
    The implied probability, or ``None`` for a missing price.

### `american_to_decimal`

```python
def american_to_decimal(odds: float | None) -> float | None
```

Convert an American moneyline price to decimal odds (total return per unit staked).

Returns:
    The decimal odds, or ``None`` for a missing price.

### `add_lagged_rolling_means`

```python
def add_lagged_rolling_means(frame: pd.DataFrame, team_column: str, window_size: int, columns: Sequence[str], lag: int = 1, suffix: str = '_rolling_avg', season_column: str | None = None) -> pd.DataFrame
```

Append per-team rolling means of ``columns``, shifted so no row sees itself.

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

Returns:
    ``frame`` sorted by team (and season) and date, with the rolling columns appended,
    rounded to 4 decimal places.
