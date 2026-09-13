# `src.retrosheet.events`

## Purpose

Retrosheet event files — play-by-play, substitutions, starting lineups and weather.

The game-log pipeline (:mod:`src.retrosheet.parse`) is game-level, so it emits
``events``/``substitutions``/``weather`` empty. Those need Retrosheet's event files
(``{season}eve.zip`` → per-team ``.EVA``/``.EVN``), which this module downloads, parses
and loads straight into ``bronze.retro_*``.

Event-file record types used here::

    id,ANA201904040                                  new game
    info,temp,61                                     game metadata (weather)
    start,pid,"Name",team,batting_order,position     starting lineup
    sub,pid,"Name",team,batting_order,position       substitution
    play,inning,team,batter,count,pitches,event      one plate appearance

``team`` is 0 for the visitors and 1 for the home side; ``position`` 1 is the pitcher,
which is how the pitcher of record is tracked for each play.

CLI::

    python -m src.retrosheet.events --seasons 2016 2017 2018 2019
    python -m src.retrosheet.events --seasons all

## Constants

### `logger`

```python
logger = get_logger('retrosheet.events', timestamped=True)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/retrosheet/events.py',)
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.retrosheet.events --seasons all'
```

### `EVENT_FILE_GLOB`

```python
EVENT_FILE_GLOB: Final[str] = '*.EV*'
```

### `MAX_DOWNLOAD_ATTEMPTS`

```python
MAX_DOWNLOAD_ATTEMPTS: Final[int] = 4
```

### `DOWNLOAD_TIMEOUT_SECONDS`

```python
DOWNLOAD_TIMEOUT_SECONDS: Final[int] = 60
```

### `PITCHER_POSITION`

```python
PITCHER_POSITION: Final[int] = 1
```

### `OFFENSIVE_SUBSTITUTION_POSITIONS`

```python
OFFENSIVE_SUBSTITUTION_POSITIONS: Final[frozenset[int]] = frozenset({11, 12})
```

Pinch hitter (11) and pinch runner (12).

### `WEATHER_INFO_KEYS`

```python
WEATHER_INFO_KEYS: Final[dict[str, str]] = {'temp': 'temperature_f', 'windspeed': 'wind_speed_mph', 'winddir': 'wind_direction', 'sky': 'sky', 'precip': 'precipitation', 'fieldcond': 'field_condition'}
```

``info`` record key -> weather column (schema mirrors ``parse.EMPTY_TABLE_SCHEMAS``).

### `EventRecord`

```python
EventRecord: TypeAlias = dict[str, object]
```

One parsed record destined for a ``bronze.retro_*`` row.

### `EVENT_TABLES`

```python
EVENT_TABLES: Final[tuple[str, ...]] = ('events', 'substitutions', 'weather', 'event_starts')
```

## Classes

*(none)*

## Functions

### `download_season_events`

```python
def download_season_events(season: int) -> Path | None
```

Download and extract one season's event files; ``None`` if every attempt fails.

### `download_events`

```python
def download_events(seasons: tuple[int, ...] = SEASONS, force: bool = False) -> list[Path]
```

Download event files for each season that lacks them (idempotent).

### `parse_event_file`

```python
def parse_event_file(path: Path, season: int) -> dict[str, list[EventRecord]]
```

Parse one ``.EVA``/``.EVN`` file into per-table record lists.

### `parse_events`

```python
def parse_events(seasons: tuple[int, ...] = SEASONS) -> dict[str, pd.DataFrame]
```

Parse every downloaded event file for ``seasons`` into one frame per table.

### `load_into`

```python
def load_into(connection: duckdb.DuckDBPyConnection, tables: dict[str, pd.DataFrame]) -> None
```

Materialise each non-empty parsed table as ``bronze.retro_<name>`` and record it.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
