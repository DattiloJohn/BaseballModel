# `src.stat_stability`

## Purpose

How fast stats stabilize, and how well they predict the next games or the next season.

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
2019 has no partner while 2020 is absent). :class:`TopPercent` replaces the mean by the
mean of a player's top *p*% of events ("best speed"); :func:`threshold_curve` sweeps *p*.

The plotting functions return matplotlib figures in the style of FanGraphs' charts. Nothing
here writes to the warehouse.

CLI
---
    python -m src.stat_stability --list [--entity batter]
    python -m src.stat_stability --stabilize launch_speed launch_angle --entity pitcher

## Constants

### `Entity`

```python
Entity: TypeAlias = Literal['batter', 'pitcher']
```

### `Unit`

```python
Unit: TypeAlias = Literal['pitch', 'pa', 'ab', 'bip', 'swing', 'taken', 'in_zone', 'out_zone', 'first_pitch', 'game']
```

### `ReliabilityMethod`

```python
ReliabilityMethod: TypeAlias = Literal['alpha', 'split_half', 'both']
```

### `Horizon`

```python
Horizon: TypeAlias = int | Literal['next_season']
```

### `PITCHES_SOURCE`

```python
PITCHES_SOURCE: Final[str] = 'silver.pitches'
```

### `BOTH`

```python
BOTH: Final[tuple[Entity, ...]] = ('batter', 'pitcher')
```

### `UNIT_LABELS`

```python
UNIT_LABELS: Final[dict[Unit, str]] = {'pitch': 'Pitches', 'pa': 'PA', 'ab': 'AB', 'bip': 'BIP/StatCast', 'swing': 'Swings', 'taken': 'Taken pitches', 'in_zone': 'Pitches in the zone', 'out_zone': 'Pitches out of the zone', 'first_pitch': 'First pitches', 'game': 'Games'}
```

### `UNIT_SHORT_LABELS`

```python
UNIT_SHORT_LABELS: Final[dict[Unit, str]] = {'pitch': 'pitches', 'pa': 'PA', 'ab': 'AB', 'bip': 'BIP', 'swing': 'swings', 'taken': 'takes', 'in_zone': 'zone pitches', 'out_zone': 'chase pitches', 'first_pitch': 'first pitches', 'game': 'games'}
```

Units as written inside a line label when one chart mixes units.

### `DEFAULT_MAX_SAMPLE`

```python
DEFAULT_MAX_SAMPLE: Final[dict[Unit, int]] = {'pitch': 2000, 'pa': 700, 'ab': 600, 'bip': 500, 'swing': 1000, 'taken': 1000, 'in_zone': 900, 'out_zone': 900, 'first_pitch': 180, 'game': 35}
```

Largest sample size in the default grid of each unit (about a full season's worth).

### `BATTER_MAX_GAMES`

```python
BATTER_MAX_GAMES: Final[int] = 160
```

A batter's game grid runs to a full season; ``DEFAULT_MAX_SAMPLE["game"]`` is a starter's.

### `MIN_PLAYERS`

```python
MIN_PLAYERS: Final[int] = 50
```

Fewest player-seasons a reliability point or a correlation is reported for.

### `SAVANT_SWING_DESCRIPTIONS`

```python
SAVANT_SWING_DESCRIPTIONS: Final[frozenset[str]] = SWING_DESCRIPTIONS | {'foul_bunt', 'swinging_pitchout', 'foul_pitchout'}
```

Swings as Baseball Savant counts them: the project's set plus foul bunts and swings at
pitchouts (``src.functions.SWING_DESCRIPTIONS`` leaves those out, and the model's features
keep that convention). With it, swing%, chase%, Z-swing% and whiff% match Savant's 2024
leaderboards for every checked player.

### `SAVANT_WHIFF_DESCRIPTIONS`

```python
SAVANT_WHIFF_DESCRIPTIONS: Final[frozenset[str]] = WHIFF_DESCRIPTIONS | {'swinging_pitchout'}
```

### `WOBA_WEIGHTS`

```python
WOBA_WEIGHTS: Final[dict[int, WobaWeights]] = {2016: WobaWeights(walk=0.687, hit_by_pitch=0.69, single=0.886, double=1.24, triple=1.687, home_run=2.016), 2017: WobaWeights(walk=0.692, hit_by_pitch=0.748, single=0.878, double=1.235, triple=1.54, home_run=1.977), 2018: WobaWeights(walk=0.693, hit_by_pitch=0.704, single=0.885, double=1.245, triple=1.618, home_run=2.019), 2019: WobaWeights(walk=0.695, hit_by_pitch=0.74, single=0.865, double=1.235, triple=1.546, home_run=1.935), 2021: WobaWeights(walk=0.688, hit_by_pitch=0.724, single=0.88, double=1.238, triple=1.571, home_run=2.011), 2022: WobaWeights(walk=0.688, hit_by_pitch=0.712, single=0.884, double=1.262, triple=1.623, home_run=2.066), 2023: WobaWeights(walk=0.693, hit_by_pitch=0.729, single=0.885, double=1.232, triple=1.579, home_run=2.008), 2024: WobaWeights(walk=0.687, hit_by_pitch=0.713, single=0.882, double=1.255, triple=1.588, home_run=2.05), 2025: WobaWeights(walk=0.689, hit_by_pitch=0.724, single=0.878, double=1.26, triple=1.582, home_run=2.036), 2026: WobaWeights(walk=0.695, hit_by_pitch=0.725, single=0.882, double=1.275, triple=1.583, home_run=2.048)}
```

Season wOBA weights, recovered on 2026-10-01 from Baseball Savant's batter leaderboards.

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

2026 was added on 2026-10-09 the same way, from all 465 hitters (median gap 0.0008). Savant
rounds wOBA to three decimals, so the fit is only so precise: refitting 2023-2025 on the
warehouse after the rain-shortened games were added (more hitters with complete games)
moves walk, HBP, single and home-run weights by up to 0.010, the double by 0.011 and the
rare triple by up to 0.029. The earlier rows were kept as recovered.

### `PITCHER_ONLY`

```python
PITCHER_ONLY: Final[tuple[Entity, ...]] = ('pitcher',)
```

### `BATTER_ONLY`

```python
BATTER_ONLY: Final[tuple[Entity, ...]] = ('batter',)
```

### `STATS`

```python
STATS: Final[dict[str, StatDefinition]] = {stat.name: stat for stat in (*_MEASUREMENTS, *_RATES, *_GAME_GRADES)}
```

Every registered stat by name (see :func:`available_stats`).

### `EXCLUDED_PITCH_COLUMNS`

```python
EXCLUDED_PITCH_COLUMNS: Final[frozenset[str]] = frozenset({'batter', 'pitcher', 'game_pk', 'at_bat_number', 'pitch_number', 'game_year', 'fielder_2', 'fielder_3', 'fielder_4', 'fielder_5', 'fielder_6', 'fielder_7', 'fielder_8', 'fielder_9', 'hit_location', 'balls', 'strikes', 'outs_when_up', 'inning', 'on_1b', 'on_2b', 'on_3b', 'zone', 'home_score', 'away_score', 'bat_score', 'fld_score', 'post_home_score', 'post_away_score', 'post_bat_score', 'post_fld_score', 'home_score_diff', 'bat_score_diff', 'home_win_exp', 'bat_win_exp', 'delta_home_win_exp', 'n_thruorder_pitcher', 'n_priorpa_thisgame_player_at_bat', 'pitcher_days_since_prev_game', 'batter_days_since_prev_game', 'pitcher_days_until_next_game', 'batter_days_until_next_game', 'age_pit', 'age_bat', 'age_pit_legacy', 'age_bat_legacy', 'woba_value', 'woba_denom', 'babip_value', 'iso_value', 'launch_speed_angle', 'estimated_woba_using_speedangle'})
```

Numeric ``silver.pitches`` columns deliberately not registered as their own stat.

### `Aggregate`

```python
Aggregate: TypeAlias = Literal['mean'] | TopPercent
```

### `ALL_SAMPLES`

```python
ALL_SAMPLES: Final[SampleBin] = SampleBin(label='all', low=0)
```

### `Z_95`

```python
Z_95: Final[float] = NormalDist().inv_cdf(0.975)
```

Two-sided 95% normal critical value.

### `BACKGROUND_COLOR`

```python
BACKGROUND_COLOR: Final[str] = '#ffffff'
```

### `TEXT_COLOR`

```python
TEXT_COLOR: Final[str] = '#444444'
```

### `TITLE_COLOR`

```python
TITLE_COLOR: Final[str] = '#222222'
```

### `GRID_COLOR`

```python
GRID_COLOR: Final[str] = '#ececec'
```

### `REFERENCE_LINE_COLOR`

```python
REFERENCE_LINE_COLOR: Final[str] = '#d62728'
```

Red, for the dashed reliability reference lines (alpha = 0.5 and 0.7 by default).

### `SERIES_COLORS`

```python
SERIES_COLORS: Final[tuple[str, ...]] = ('#2a9fd6', '#3b5998', '#8c564b', '#5cb85c', '#f0ad4e', '#8e44ad', '#16a085', '#7f8c8d')
```

Series colours, none of them red so no line is mistaken for a reference line.

### `SERIES_LINE_STYLES`

```python
SERIES_LINE_STYLES: Final[tuple[str, ...]] = ('-', ':', '-.')
```

Solid for the first round of colours, then dotted, then dash-dot, so up to 24 series stay
distinct. Never ``"--"``, which marks the reference lines.

### `INTERVAL_ALPHA`

```python
INTERVAL_ALPHA: Final[float] = 0.15
```

Opacity of the confidence bands.

### `NEGATIVE_MARGIN`

```python
NEGATIVE_MARGIN: Final[float] = 0.02
```

Room left under the lowest reliability when a curve dips below 0.

### `LABEL_GAP`

```python
LABEL_GAP: Final[float] = 0.035
```

Smallest vertical gap between two end labels, as a fraction of the y-axis range.

### `CROSSING_LABEL_FLIP`

```python
CROSSING_LABEL_FLIP: Final[float] = 0.85
```

Past this fraction of the x-axis a crossing's label goes left of its dot, inside the panel.

### `GRID_HEADER_INCHES`

```python
GRID_HEADER_INCHES: Final[float] = 1.05
```

Space above the panels of :func:`plot_stabilization_grid`: title, subtitle and legend.

### `MEASURE_STYLES`

```python
MEASURE_STYLES: Final[dict[str, tuple[str, str, str]]] = {'alpha': ('Alpha', '-', SERIES_COLORS[0]), 'split_half': ('Split-half', ':', SERIES_COLORS[2])}
```

Legend label, line style and colour of each measure in :func:`plot_stabilization_grid`.

### `PREDICTION_X_LABELS`

```python
PREDICTION_X_LABELS: Final[dict[str, str]] = {'window': 'Window (first K games)', 'percentile': 'Threshold (percentile)', 'horizon': 'Horizon (games)'}
```

### `STABILIZATION_PLOT_OPTIONS`

```python
STABILIZATION_PLOT_OPTIONS: Final[tuple[StabilizationPlotOption, ...]] = (StabilizationPlotOption(name='labels at line ends', labels='end'), StabilizationPlotOption(name='legend', labels='legend'), StabilizationPlotOption(name='stabilization points marked', mark_crossings=True), StabilizationPlotOption(name='log sample size', x_scale='log', mark_crossings=True), StabilizationPlotOption(name='first 150 events', x_max=150, mark_crossings=True), StabilizationPlotOption(name='references at 0.6 and 0.8', reference_levels=(0.6, 0.8), mark_crossings=True), StabilizationPlotOption(name='thin lines', line_width=1.2, mark_crossings=True))
```

The alpha layouts :func:`plot_stabilization_options` draws by default.

## Classes

### `WobaWeights`

One season's wOBA linear weights.

*Bases:* `BaseModel`

**Fields:**

- `walk: float`
- `hit_by_pitch: float`
- `single: float`
- `double: float`
- `triple: float`
- `home_run: float`

### `StatDefinition`

One stat: the mean of ``value_sql`` over the events matching ``event_filter_sql``.

*Bases:* `BaseModel`

**Fields:**

- `name: str`
- `label: str`
- `unit: Unit`
- `value_sql: str` — SQL for the per-event value (alias ``p`` for ``silver.pitches``, ``t`` for a game table).
- `event_filter_sql: str = 'TRUE'`
- `entities: tuple[Entity, ...] = BOTH`
- `source: str = PITCHES_SOURCE`
- `player_columns: dict[str, str] = Field(default_factory=dict)` — For a game table: its player column per entity (``silver.pitches`` uses the entity name).

### `UnknownStatError`

A stat name that is not in :data:`STATS`, or not defined for the entity.

*Bases:* `KeyError`

### `TopPercent`

Aggregate a player's events by the mean of his top ``percent``% (e.g. "best speed").

*Bases:* `BaseModel`

**Fields:**

- `percent: float = Field(gt=0, le=100)`

### `SampleBin`

A group of player-seasons by window sample size, e.g. ``SampleBin(label="100+ BBE", low=100)``.

*Bases:* `BaseModel`

**Fields:**

- `label: str`
- `low: int = Field(ge=0)`
- `high: int | None = None` — Inclusive upper bound; ``None`` = no upper bound.

### `LineEnd`

Where a line ends, and the label to write there.

*Bases:* `BaseModel`

**Fields:**

- `x: float`
- `y: float`
- `label: str`
- `color: str`

### `GridLayout`

A grid figure, its visible panels in reading order, and its height and header (inches).

*Bases:* `NamedTuple`

**Fields:**

- `figure: Figure`
- `panels: list[Axes]`
- `header: float`
- `height: float`

### `StabilizationPlotOption`

One alpha chart layout for :func:`plot_stabilization_options`.

``name`` is appended to the subtitle; the other fields are passed to
:func:`plot_stabilization`.

*Bases:* `BaseModel`

**Fields:**

- `name: str`
- `labels: Literal['auto', 'end', 'legend'] = 'auto'`
- `reference_levels: tuple[float, ...] = (0.5, 0.7)`
- `mark_crossings: bool = False`
- `x_scale: Literal['linear', 'log'] = 'linear'`
- `x_max: float | None = Field(default=None, gt=0)`
- `line_width: float = Field(default=2.2, gt=0)`

## Functions

### `woba_weight_sql`

```python
def woba_weight_sql(season: str = 'p.game_year', event: str = 'p.events') -> str
```

SQL for each event's wOBA weight in its season (0 for an out; NULL for an unknown season).

### `stat_definition`

```python
def stat_definition(name: str, entity: Entity | None = None) -> StatDefinition
```

The registered stat ``name`` (for ``entity`` when given).

Raises:
    UnknownStatError: If the stat is unknown or not defined for ``entity``.

### `available_stats`

```python
def available_stats(entity: Entity | None = None) -> pd.DataFrame
```

Every registered stat: name, label, unit, source and the entities it is defined for.

### `unregistered_pitch_columns`

```python
def unregistered_pitch_columns(connection: duckdb.DuckDBPyConnection) -> list[str]
```

Numeric ``silver.pitches`` columns neither registered nor in :data:`EXCLUDED_PITCH_COLUMNS`.

### `events_sql`

```python
def events_sql(stat: StatDefinition, entity: Entity, seasons: Sequence[int] | None = None, pitch_types: Sequence[str] | None = None) -> str
```

SQL for ``stat``'s events of ``entity``: player, season, game, date and value, in order.

Games are ordered by their start time (``silver.games.game_date``), not by ``game_pk``:
the second game of a doubleheader often has the smaller id.

### `load_events`

```python
def load_events(name: str, entity: Entity, seasons: Sequence[int] | None = None, pitch_types: Sequence[str] | None = None, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

The events of stat ``name`` for ``entity``, in game and pitch order.

Columns ``player_id``, ``season``, ``game_pk``, ``game_date`` and ``value``.

### `seasons_without_woba_weights`

```python
def seasons_without_woba_weights(connection: duckdb.DuckDBPyConnection, seasons: Sequence[int] | None = None) -> list[int]
```

Seasons in ``silver.pitches`` (among ``seasons``) with no row in :data:`WOBA_WEIGHTS`.

### `player_games_sql`

```python
def player_games_sql(entity: Entity, seasons: Sequence[int] | None = None) -> str
```

SQL numbering each player's games of a season by start time (1 = his first).

### `load_player_games`

```python
def load_player_games(entity: Entity, seasons: Sequence[int] | None = None, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Each player-season's games in the role (``game_number`` 1, 2, … in date order).

### `cronbach_alpha`

```python
def cronbach_alpha(items: NDArray[np.float64]) -> float
```

Cronbach's alpha of a players × items matrix (no missing values).

### `split_half_reliability`

```python
def split_half_reliability(items: NDArray[np.float64]) -> float
```

Odd- vs even-numbered item means, correlated and stepped up by Spearman–Brown.

### `default_sample_sizes`

```python
def default_sample_sizes(unit: Unit, points: int = 60, entity: Entity = 'pitcher') -> list[int]
```

An evenly spaced grid from 2 up to a season's worth of ``unit`` events.

A season's worth of games depends on the player: at most 35 starts for a pitcher (the
game-level pitcher grades cover starts only), up to 162 games for a batter. Sizes with
fewer than ``min_players`` player-seasons are dropped later, so curves end where data does.

### `reliability_curve`

```python
def reliability_curve(events: pd.DataFrame, sample_sizes: Sequence[int], method: ReliabilityMethod = 'both', min_players: int = MIN_PLAYERS) -> pd.DataFrame
```

Reliability at each sample size from ``events`` (as returned by :func:`load_events`).

At size *n*, the player-seasons with at least *n* events contribute their first *n*.
Returns ``n``, ``players``, ``alpha`` and ``split_half`` (the method not asked for is
``NaN``); sizes with fewer than ``min_players`` player-seasons are dropped.

### `stabilization`

```python
def stabilization(stats: Sequence[str], entity: Entity, sample_sizes: Sequence[int] | None = None, method: ReliabilityMethod = 'both', seasons: Sequence[int] | None = None, pitch_types: Sequence[str] | None = None, min_players: int = MIN_PLAYERS, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Reliability curves of ``stats`` for ``entity``.

Columns ``stat``, ``unit``, ``n``, ``players``, ``alpha`` and ``split_half``. Without
``sample_sizes`` each stat uses its unit's default grid (:func:`default_sample_sizes`).

### `stabilization_point`

```python
def stabilization_point(curves: pd.DataFrame, threshold: float = 0.5, method: Literal['alpha', 'split_half'] = 'alpha') -> pd.Series[float]
```

Per stat, the smallest sample size whose ``method`` reliability reaches ``threshold``.

``NaN`` when the curve never reaches it.

### `top_percent_mean`

```python
def top_percent_mean(values: NDArray[np.float64], percent: float) -> float
```

The mean of the largest ``percent``% of ``values`` (at least one value).

### `correlation_with_interval`

```python
def correlation_with_interval(x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[float, float, float]
```

Pearson r with a Fisher-z 95% interval (``NaN`` below four pairs).

### `summarize`

```python
def summarize(events: pd.DataFrame, aggregate: Aggregate, keys: Sequence[str]) -> pd.DataFrame
```

Per group of ``keys``: the aggregated ``value`` and the number of ``events``.

### `paired_samples`

```python
def paired_samples(stat_events: pd.DataFrame, target_events: pd.DataFrame, horizon: Horizon, window_games: int | None = None, player_games: pd.DataFrame | None = None, aggregate: Aggregate = 'mean') -> pd.DataFrame
```

One row per player-season: the stat over the window and the target over the horizon.

``horizon="next_season"``: the stat over season *s* and the target over season *s* + 1.
An integer horizon *N*: the stat over the player's games 1…``window_games`` and the
target over the next *N* games, in season; only player-seasons with at least
``window_games`` + *N* games count, so every horizon is complete. Columns:
``player_id``, ``season``, ``x``, ``x_events``, ``y``, ``y_events``.

### `predictive_power`

```python
def predictive_power(stats: Sequence[str], entity: Entity, horizon: Horizon, target: str | None = None, window_games: Sequence[int] = (10, 20, 40, 60, 81), aggregate: Aggregate = 'mean', min_window_events: int = 1, min_horizon_events: int = 1, sample_bins: Sequence[SampleBin] | None = None, seasons: Sequence[int] | None = None, pitch_types: Sequence[str] | None = None, min_players: int = MIN_PLAYERS, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

How well each stat predicts ``target`` (default: itself) over ``horizon``.

``horizon`` is ``"next_season"`` or a number of games *N*; with *N*, one row per window
length in ``window_games`` (the player's first *K* games, then the next *N*). Player-
seasons need ``min_window_events`` stat events in the window (or the ``sample_bins``
range) and ``min_horizon_events`` target events in the horizon. Returns ``stat``,
``target``, ``window``, ``horizon``, ``bin``, ``players``, ``r``, ``ci_low``, ``ci_high``.

### `threshold_curve`

```python
def threshold_curve(stat: str, target: str, entity: Entity = 'batter', percentiles: Sequence[float] = tuple(range(1, 101)), horizon: Horizon = 'next_season', window_games: int | None = None, sample_bins: Sequence[SampleBin] = (SampleBin(label='100+ BBE', low=100), SampleBin(label='30-110 BBE', low=30, high=110)), min_horizon_events: int = 50, seasons: Sequence[int] | None = None, min_players: int = MIN_PLAYERS, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

The "exit velo" sweep: ``stat`` as the mean of each player's top *p*% events.

For each *p* in ``percentiles``, correlated with ``target`` over ``horizon``. Returns
``percentile``, ``bin``, ``players``, ``r``, ``ci_low`` and ``ci_high``.

### `series_style`

```python
def series_style(index: int) -> tuple[str, str]
```

Colour and line style of the ``index``-th series (0-based).

### `plot_stabilization`

```python
def plot_stabilization(curves: pd.DataFrame, method: ReliabilityMethod = 'alpha', title: str | None = 'Reliability', subtitle: str | None = None, reference_levels: Sequence[float] = (0.5, 0.7), labels: Literal['auto', 'end', 'legend'] = 'auto', title_loc: Literal['left', 'center'] = 'left', reference_legend: bool = False, mark_crossings: bool = False, x_scale: Literal['linear', 'log'] = 'linear', x_max: float | None = None, line_width: float = 2.2, save_path: str | Path | None = None) -> Figure
```

Reliability vs sample size, one labelled line per stat (two panels for ``"both"``).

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

### `plot_stabilization_grid`

```python
def plot_stabilization_grid(curves: pd.DataFrame, method: ReliabilityMethod = 'alpha', columns: int = 5, title: str | None = 'Reliability', subtitle: str | None = None, reference_levels: Sequence[float] = (0.5, 0.7), mark_crossings: bool = False, x_scale: Literal['linear', 'log'] = 'linear', x_max: float | Mapping[Unit, float] | None = None, panel_size: tuple[float, float] = (3.2, 2.5), save_path: str | Path | None = None) -> Figure
```

One small panel per stat, ``columns`` panels per row, tightly laid out.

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

### `plot_prediction_grid`

```python
def plot_prediction_grid(results: pd.DataFrame, x: Literal['window', 'percentile', 'horizon'] = 'window', panel: Literal['stat', 'bin', 'target'] = 'stat', series: Literal['stat', 'bin', 'target'] | None = None, columns: int = 5, title: str | None = 'Predictive power', subtitle: str | None = None, x_label: str | None = None, y_label: str = 'Correlation', show_interval: bool = True, panel_size: tuple[float, float] = (3.2, 2.5), save_path: str | Path | None = None) -> Figure
```

One small panel per ``panel`` value (default: per stat), ``columns`` per row.

Each panel plots the correlation ``r`` against ``x`` with its 95% interval shaded, one
line per ``series`` value if given (e.g. ``series="bin"`` for sample-size groups). A
panel for a stat predicting a different target is titled ``stat → target``. All panels
share the y-axis, with a grey line at 0 when any correlation is negative; one legend at
the top names the series.

Raises:
    ValueError: If ``results`` is empty or ``columns`` is below 1.

### `plot_stabilization_options`

```python
def plot_stabilization_options(curves: pd.DataFrame, options: Sequence[StabilizationPlotOption] = STABILIZATION_PLOT_OPTIONS, title: str | None = 'Reliability', subtitle: str | None = None) -> list[Figure]
```

Draw the alpha curves of ``curves`` once per option, to compare layouts.

Every chart is alpha only, in the minimal theme, with a centred title and a legend for
the red reference lines. Each figure's subtitle is ``subtitle`` followed by the option's
name. Returns the figures in the order of ``options``; a notebook cell shows them all.

### `plot_prediction`

```python
def plot_prediction(results: pd.DataFrame, x: Literal['window', 'percentile', 'horizon'] = 'window', series: Literal['stat', 'bin', 'target'] = 'stat', title: str | None = 'Predictive power', subtitle: str | None = None, x_label: str | None = None, y_label: str = 'Correlation', show_interval: bool = False, save_path: str | Path | None = None) -> Figure
```

Correlation vs ``x`` with one line per ``series`` and a legend on top.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
