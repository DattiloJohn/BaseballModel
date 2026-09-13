# `src.retrosheet.parse`

## Purpose

Phase 2 — parse Retrosheet game logs into normalized tables.

Game logs are game-level, so the tables that need play-by-play event files
(``events``, ``substitutions``, ``weather``) are emitted with a defined schema but no
rows here (:mod:`src.retrosheet.events` fills them from event files).
``batting``/``pitching``/``fielding`` are team-level, the granularity game logs carry.

## Constants

### `logger`

```python
logger = get_logger('retrosheet.parse', timestamped=True)
```

### `RetrosheetTables`

```python
RetrosheetTables: TypeAlias = dict[str, pd.DataFrame]
```

Parsed tables keyed by name (``games``, ``lineups``, …).

### `StatFamily`

```python
StatFamily = Literal['bat', 'pit', 'fld']
```

### `EMPTY_TABLE_SCHEMAS`

```python
EMPTY_TABLE_SCHEMAS: Final[dict[str, list[str]]] = {'events': ['retrosheet_game_id', 'event_number', 'inning', 'batting_team', 'batter_id', 'pitcher_id', 'event_type', 'description'], 'substitutions': ['retrosheet_game_id', 'inning', 'team', 'player_id', 'player_name', 'position', 'batting_order', 'sub_type'], 'weather': ['retrosheet_game_id', 'temperature_f', 'wind_speed_mph', 'wind_direction', 'sky', 'precipitation', 'field_condition']}
```

Tables that need play-by-play event files; emitted empty with this schema.

## Classes

*(none)*

## Functions

### `load_gamelog`

```python
def load_gamelog(season: int, text_path: Path | None = None) -> pd.DataFrame
```

Load a season's raw game log as a 161-column frame of strings.

Raises:
    FileNotFoundError: If the game log has not been downloaded.

### `build_games`

```python
def build_games(raw: pd.DataFrame, season: int) -> pd.DataFrame
```

The primary game-level table with every game-log field the pipeline uses.

### `build_game_info`

```python
def build_game_info(games: pd.DataFrame) -> pd.DataFrame
```

Park, attendance, duration and day/night context (one row per game).

### `build_umpires`

```python
def build_umpires(raw: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame
```

One row per (game, umpire position); empty assignments dropped.

### `build_lineups`

```python
def build_lineups(raw: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame
```

Starting lineups: one row per (game, team side, batting slot).

### `build_parks`

```python
def build_parks(games: pd.DataFrame) -> pd.DataFrame
```

Park usage aggregated from the games table.

### `build_team_box`

```python
def build_team_box(raw: pd.DataFrame, games: pd.DataFrame, family: StatFamily) -> pd.DataFrame
```

Long team-level box score for one stat family (batting, pitching or fielding).

### `parse_season`

```python
def parse_season(season: int, text_path: Path | None = None) -> RetrosheetTables
```

Parse one season's game log into every normalized table.

### `parse_all`

```python
def parse_all(seasons: tuple[int, ...]) -> RetrosheetTables
```

Parse every season and concatenate each table across seasons.

### `write_tables`

```python
def write_tables(tables: RetrosheetTables, out_dir: Path = PROCESSED_DIR) -> None
```

Write every table to ``{name}.parquet`` for ``warehouse --layers bronze`` to load.
