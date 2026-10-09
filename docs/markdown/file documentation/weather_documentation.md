# `src.weather`

## Purpose

Game-time weather grouped into temperature and wind categories.

Retrosheet records the conditions at first pitch for every game: temperature, wind speed,
wind direction *relative to the field* (``tocf`` = blowing out to center, ``fromlf`` =
blowing in from left, ``ltor`` = left to right, ...) and sky, where ``dome`` marks a
dome or a closed roof. Because the direction is already field-relative, "blowing out"
and "blowing in" need no ballpark orientation.

Every game gets one temperature category and one wind category:

* **Temperature** — ``dome`` (roof closed, conditions controlled), otherwise
  ``cold`` < 55 °F ≤ ``cool`` < 70 ≤ ``mild`` < 80 ≤ ``warm`` < 90 ≤ ``hot``.
* **Wind** — ``dome``; ``unknown`` (Retrosheet's ``unknown`` direction, which MLB's own
  game record shows as a wind that "Varies" or is "Calm"; also a missing speed);
  otherwise the direction group (``out``: to left/center/right, ``in``: from
  left/center/right, ``across``: left-to-right or right-to-left) and the speed
  (``light`` < 10 mph ≤ ``strong``), e.g. ``out_strong``.

The record is taken at first pitch, so the categories are pre-game for a model that
predicts at first pitch (as this project's models do, with posted lineups). They are not
leak-free for a prediction made hours earlier, at the opening line: that needs a weather
*forecast*.

``gold.game_weather``  one row per MLB game (``silver.games``): the raw conditions and
both categories. The five games the Retrosheet crosswalk does not match keep ``NULL``
categories.

Model features (added to ``platinum.game_features`` by ``data_pipeline.add_weather``):
a 0/1 indicator per category (:data:`INDICATOR_COLUMNS`); the matchup power gap
(:data:`POWER_GAP_COLUMN`) and each indicator × it; and each indicator × the Elo home-win
log-odds. Weather affects both teams, so on its own an indicator can only move every
game's home-win odds alike; the interactions are where a home-versus-away effect can
show (heat helping the more powerful side, a high-scoring environment helping or hurting
the favourite). ``feature_sets.WEATHER_GROUP_COLUMNS`` groups them for the experiments.

CLI
---
    python -m src.weather          # build gold.game_weather
    python -m src.weather --check  # data-quality report, no writes

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/weather.py', 'src/retrosheet/config.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.weather'
```

### `TABLE`

```python
TABLE: Final[str] = 'gold.game_weather'
```

### `TemperatureCategory`

```python
TemperatureCategory: TypeAlias = Literal['dome', 'cold', 'cool', 'mild', 'warm', 'hot']
```

### `WindCategory`

```python
WindCategory: TypeAlias = Literal['dome', 'unknown', 'out_light', 'out_strong', 'in_light', 'in_strong', 'across_light', 'across_strong']
```

### `TEMPERATURE_CATEGORIES`

```python
TEMPERATURE_CATEGORIES: Final[tuple[TemperatureCategory, ...]] = ('dome', 'cold', 'cool', 'mild', 'warm', 'hot')
```

### `WIND_CATEGORIES`

```python
WIND_CATEGORIES: Final[tuple[WindCategory, ...]] = ('dome', 'unknown', 'out_light', 'out_strong', 'in_light', 'in_strong', 'across_light', 'across_strong')
```

### `WIND_DIRECTION_GROUPS`

```python
WIND_DIRECTION_GROUPS: Final[dict[str, str]] = {'tolf': 'out', 'tocf': 'out', 'torf': 'out', 'fromlf': 'in', 'fromcf': 'in', 'fromrf': 'in', 'ltor': 'across', 'rtol': 'across'}
```

Retrosheet ``winddir`` codes (field-relative) and their group; anything else is ``unknown``.

### `BINS`

```python
BINS: Final[WeatherBins] = WeatherBins()
```

### `TEMPERATURE_COLUMNS`

```python
TEMPERATURE_COLUMNS: Final[tuple[str, ...]] = tuple((temperature_column(category) for category in TEMPERATURE_CATEGORIES))
```

### `WIND_FEATURE_CATEGORIES`

```python
WIND_FEATURE_CATEGORIES: Final[tuple[WindCategory, ...]] = tuple((category for category in WIND_CATEGORIES if category != 'dome'))
```

Wind categories with their own indicator. ``dome`` is left out: it would duplicate
``weather_temp_dome`` exactly, so under a dome every wind indicator is 0.

### `WIND_COLUMNS`

```python
WIND_COLUMNS: Final[tuple[str, ...]] = tuple((wind_column(category) for category in WIND_FEATURE_CATEGORIES))
```

### `INDICATOR_COLUMNS`

```python
INDICATOR_COLUMNS: Final[tuple[str, ...]] = (*TEMPERATURE_COLUMNS, *WIND_COLUMNS)
```

One 0/1 column per category; every column is 0 for a game without weather.

### `BATTING_POWER_DIFF`

```python
BATTING_POWER_DIFF: Final[str] = 'teamBarrel_rolling_avg_diff'
```

### `PITCHING_POWER_DIFF`

```python
PITCHING_POWER_DIFF: Final[str] = 'teamPitchBarrel_rolling_avg_diff'
```

### `FAVORITE_PROBABILITY`

```python
FAVORITE_PROBABILITY: Final[str] = 'elo_prob_home'
```

### `POWER_GAP_COLUMN`

```python
POWER_GAP_COLUMN: Final[str] = 'weather_power_gap'
```

Home minus away power in this matchup: (home barrel rate − away barrel rate) −
(home pitchers' barrel rate allowed − away pitchers'), both rolling and pre-game. Heat or
wind blowing out should help the side with the larger value.

### `POWER_INTERACTION_COLUMNS`

```python
POWER_INTERACTION_COLUMNS: Final[tuple[str, ...]] = tuple((f'{column}_x_power' for column in INDICATOR_COLUMNS))
```

### `FAVORITE_INTERACTION_COLUMNS`

```python
FAVORITE_INTERACTION_COLUMNS: Final[tuple[str, ...]] = tuple((f'{column}_x_elo' for column in INDICATOR_COLUMNS))
```

Each indicator × the Elo home-win log-odds: does the favourite gain or lose ground in
this weather?

### `QUALITY_ZERO_CHECKS`

```python
QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = ('missing_games', 'duplicate_games', 'invalid_temperature_category', 'invalid_wind_category', 'dome_mismatch', 'temperature_out_of_range', 'wind_out_of_range')
```

### `MAX_GAMES_WITHOUT_CATEGORIES`

```python
MAX_GAMES_WITHOUT_CATEGORIES: Final[int] = 25
```

Five unmatched games and two missing temperatures exist today; this allows a little slack.

## Classes

### `WeatherBins`

Category boundaries: each lower edge belongs to the warmer or stronger category.

*Bases:* `BaseModel`

**Fields:**

- `cool_from_f: float = 55.0`
- `mild_from_f: float = 70.0`
- `warm_from_f: float = 80.0`
- `hot_from_f: float = 90.0`
- `strong_wind_from_mph: float = 10.0`

### `WeatherQualityReport`

Coverage and validity checks on ``gold.game_weather``.

*Bases:* `BaseModel`

**Fields:**

- `rows: int`
- `mlb_games: int`
- `missing_games: int`
- `duplicate_games: int`
- `invalid_temperature_category: int`
- `invalid_wind_category: int`
- `dome_mismatch: int` — Exactly the dome games must be ``dome`` in both categories.
- `games_without_categories: int` — Unmatched games plus open-air games without a temperature, in seasons Retrosheet has
    published (through ``retrosheet.config.LAST_SEASON``).
- `games_awaiting_retrosheet: int` — Games in later seasons, which have no weather until Retrosheet publishes them.
- `temperature_out_of_range: int` — Recorded temperatures outside 25–115 °F.
- `wind_out_of_range: int` — Recorded wind speeds outside 0–60 mph.
- `dome_share: float | None`

## Functions

### `temperature_column`

```python
def temperature_column(category: TemperatureCategory) -> str
```

Indicator column of a temperature category, e.g. ``weather_temp_hot``.

### `wind_column`

```python
def wind_column(category: WindCategory) -> str
```

Indicator column of a wind category, e.g. ``weather_wind_out_strong``.

### `weather_indicators`

```python
def weather_indicators(categories: pd.DataFrame) -> pd.DataFrame
```

0/1 :data:`INDICATOR_COLUMNS` from ``temperature_category`` and ``wind_category``.

A ``NULL`` category (no weather record) sets every indicator of that kind to 0, and a
dome sets ``weather_temp_dome`` only (see :data:`WIND_FEATURE_CATEGORIES`).

### `weather_interactions`

```python
def weather_interactions(game_features: pd.DataFrame) -> pd.DataFrame
```

:data:`POWER_GAP_COLUMN` and the power and favourite interactions.

Needs :data:`INDICATOR_COLUMNS`, the two rolling barrel differences and
:data:`FAVORITE_PROBABILITY`. An interaction is ``NaN`` where its input is (early in a
season, before a rolling window has games), and the model's median fill handles it.

### `game_weather_sql`

```python
def game_weather_sql(bins: WeatherBins = BINS) -> str
```

One row per ``silver.games`` game: raw conditions plus both categories.

### `build_game_weather`

```python
def build_game_weather(connection: duckdb.DuckDBPyConnection, bins: WeatherBins = BINS) -> int
```

Materialise ``gold.game_weather`` and return its row count.

### `quality_report`

```python
def quality_report(connection: duckdb.DuckDBPyConnection) -> WeatherQualityReport
```

Compute :class:`WeatherQualityReport` (read-only).

### `build`

```python
def build() -> None
```

Build ``gold.game_weather`` and enforce its data-quality gates.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
