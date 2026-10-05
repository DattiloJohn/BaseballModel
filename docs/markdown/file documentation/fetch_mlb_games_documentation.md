# `src.fetch_mlb_games`

## Purpose

Fetch MLB Stats API schedule and boxscore rows into ``bronze.mlb_boxscore``.

For every official regular-season game (``Final`` or ``Completed Early``) in the requested
seasons this pulls the team batting and pitching lines, the final score and both starting
pitchers' lines — the box-score facts the feature pipeline consumes. Loading is idempotent: games already in
the warehouse are skipped.

    python -m src.fetch_mlb_games --seasons 2016 2017 2018 2019

API payloads are validated by the Pydantic models below (unknown fields ignored, types
strict), so a changed or truncated response surfaces as a skipped game with a logged
reason instead of a silently wrong row.

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SCHEDULE_URL`

```python
SCHEDULE_URL: Final[str] = 'https://statsapi.mlb.com/api/v1/schedule'
```

### `GAME_URL`

```python
GAME_URL: Final[str] = 'https://statsapi.mlb.com/api/v1/game/{game_pk}/{endpoint}'
```

### `MAX_ATTEMPTS`

```python
MAX_ATTEMPTS: Final[int] = 3
```

### `REQUEST_TIMEOUT_SECONDS`

```python
REQUEST_TIMEOUT_SECONDS: Final[int] = 15
```

### `DEFAULT_WORKERS`

```python
DEFAULT_WORKERS: Final[int] = 24
```

### `PROGRESS_EVERY_GAMES`

```python
PROGRESS_EVERY_GAMES: Final[int] = 500
```

### `OFFICIAL_GAME_STATES`

```python
OFFICIAL_GAME_STATES: Final[frozenset[str]] = frozenset({'Final', 'Completed Early'})
```

Schedule ``detailedState`` values of a finished, official game.

### `BronzeValue`

```python
BronzeValue: TypeAlias = str | int | None
```

A raw box-score value as received from the API (text, integer or missing).

### `BoxscoreRecord`

```python
BoxscoreRecord: TypeAlias = dict[str, BronzeValue]
```

One flat ``bronze.mlb_boxscore`` row keyed by column name (``homeSP_IP``, …).

### `BOXSCORE_BUILD`

```python
BOXSCORE_BUILD: Final[TableBuild] = TableBuild(table='bronze.mlb_boxscore', layer='bronze', sources=('src/fetch_mlb_games.py',), builder='python -m src.fetch_mlb_games --seasons <seasons>')
```

### `NO_STARTER`

```python
NO_STARTER: Final[StartingPitcher] = StartingPitcher(player_id=None, name=None, pitching=PitchingLine())
```

### `STARTER_LINE_FIELDS`

```python
STARTER_LINE_FIELDS: Final[dict[str, str]] = {'IP': 'innings_pitched', 'H': 'hits', 'R': 'runs', 'ER': 'earned_runs', 'BB': 'base_on_balls', 'K': 'strike_outs', 'HR': 'home_runs', 'PC': 'number_of_pitches', 'STR': 'strikes'}
```

### `TEAM_BATTING_FIELDS`

```python
TEAM_BATTING_FIELDS: Final[dict[str, str]] = {'AB': 'at_bats', 'R': 'runs', 'H': 'hits', 'K': 'strike_outs', 'BB': 'base_on_balls', '2B': 'doubles', '3B': 'triples', 'HR': 'home_runs'}
```

### `TEAM_PITCHING_FIELDS`

```python
TEAM_PITCHING_FIELDS: Final[dict[str, str]] = {'H': 'hits', 'BB': 'base_on_balls', 'K': 'strike_outs', 'HR': 'home_runs', 'IP': 'innings_pitched'}
```

Bronze column suffix -> payload field, for each block of a side's box-score columns.

## Classes

### `StatsApiModel`

Base for MLB Stats API payloads: camelCase JSON, strict types, unknown fields ignored.

*Bases:* `BaseModel`

### `TeamReference`

A team as referenced inside schedule and boxscore payloads.

*Bases:* `StatsApiModel`

**Fields:**

- `id: int`
- `name: str | None = None`

### `ScheduleSide`

One side of a scheduled game.

*Bases:* `StatsApiModel`

**Fields:**

- `team: TeamReference`

### `ScheduleTeams`

Both sides of a scheduled game.

*Bases:* `StatsApiModel`

**Fields:**

- `away: ScheduleSide`
- `home: ScheduleSide`

### `ScheduleStatus`

A scheduled game's status.

*Bases:* `StatsApiModel`

**Fields:**

- `detailed_state: str`

### `ScheduleGame`

One game in the schedule.

*Bases:* `StatsApiModel`

**Fields:**

- `game_pk: int`
- `game_date: str`
- `game_type: str`
- `status: ScheduleStatus`
- `teams: ScheduleTeams`

#### `is_final_regular_season`

```python
def is_final_regular_season(self) -> bool
```

Whether the game is a completed regular-season game.

``"Completed Early"`` games (stopped by rain or wet grounds after they became
official) count: their results stand and their pitches are in Statcast. Dropping
them lost 51 games in 2016-2025.

### `ScheduleDate`

The games scheduled on one date.

*Bases:* `StatsApiModel`

**Fields:**

- `games: list[ScheduleGame] = Field(default_factory=list)`

### `ScheduleResponse`

``/api/v1/schedule`` response.

*Bases:* `StatsApiModel`

**Fields:**

- `dates: list[ScheduleDate] = Field(default_factory=list)`

### `PitchingLine`

A pitcher's or a team's pitching line (only the fields the pipeline stores).

*Bases:* `StatsApiModel`

**Fields:**

- `innings_pitched: str | None = None` — Thirds-in-the-decimal notation as text, e.g. ``"5.1"`` = 5 1/3 innings.
- `hits: int | None = None`
- `runs: int | None = None`
- `earned_runs: int | None = None`
- `base_on_balls: int | None = None`
- `strike_outs: int | None = None`
- `home_runs: int | None = None`
- `number_of_pitches: int | None = None`
- `strikes: int | None = None`
- `games_started: int | None = None` — 1 for the pitcher credited with the game start (only on player lines).

### `BattingLine`

A team's batting line (only the fields the pipeline stores).

*Bases:* `StatsApiModel`

**Fields:**

- `at_bats: int | None = None`
- `runs: int | None = None`
- `hits: int | None = None`
- `strike_outs: int | None = None`
- `base_on_balls: int | None = None`
- `doubles: int | None = None`
- `triples: int | None = None`
- `home_runs: int | None = None`

### `PlayerStats`

A player's game stats.

*Bases:* `StatsApiModel`

**Fields:**

- `pitching: PitchingLine | None = None` — ``None`` when the player did not pitch (the API sends an empty object).

### `PlayerPerson`

A player's identity.

*Bases:* `StatsApiModel`

**Fields:**

- `full_name: str | None = None`

### `BoxscorePlayer`

A player entry in a team's boxscore.

*Bases:* `StatsApiModel`

**Fields:**

- `person: PlayerPerson = PlayerPerson()`
- `stats: PlayerStats = PlayerStats()`

### `TeamStats`

A team's game batting and pitching lines.

*Bases:* `StatsApiModel`

**Fields:**

- `batting: BattingLine`
- `pitching: PitchingLine`

### `BoxscoreTeam`

One side of a boxscore.

*Bases:* `StatsApiModel`

**Fields:**

- `team: TeamReference`
- `team_stats: TeamStats`
- `players: dict[str, BoxscorePlayer] = Field(default_factory=dict)` — Keyed ``ID<mlbam id>``, in the API's order.
- `pitchers: list[int] = Field(default_factory=list)` — Pitchers in order of appearance.

### `BoxscoreTeams`

Both sides of a boxscore.

*Bases:* `StatsApiModel`

**Fields:**

- `away: BoxscoreTeam`
- `home: BoxscoreTeam`

### `BoxscoreResponse`

``/api/v1/game/{game_pk}/boxscore`` response.

*Bases:* `StatsApiModel`

**Fields:**

- `teams: BoxscoreTeams`

### `LinescoreSide`

One side's linescore totals.

*Bases:* `StatsApiModel`

**Fields:**

- `runs: int | None = None`

### `LinescoreTeams`

Both sides' linescore totals.

*Bases:* `StatsApiModel`

**Fields:**

- `away: LinescoreSide`
- `home: LinescoreSide`

### `LinescoreResponse`

``/api/v1/game/{game_pk}/linescore`` response.

*Bases:* `StatsApiModel`

**Fields:**

- `teams: LinescoreTeams`

### `StartingPitcher`

The pitcher identified as a side's starter, with his pitching line.

*Bases:* `BaseModel`

**Fields:**

- `player_id: str | None`
- `name: str | None`
- `pitching: PitchingLine`

## Functions

### `fetch_json`

```python
def fetch_json(url: str) -> object | None
```

GET ``url`` with retries and exponential backoff; ``None`` if every attempt fails.

### `schedule_url`

```python
def schedule_url(season: int) -> str
```

Schedule request for every MLB game in ``season``.

### `schedule_frame`

```python
def schedule_frame(schedule: ScheduleResponse, season: int) -> pd.DataFrame
```

One row per Final regular-season game.

A game suspended and resumed on a later day is listed under both dates; it is kept
once, under the date it started (the dates arrive in order).

### `fetch_schedule`

```python
def fetch_schedule(season: int) -> pd.DataFrame
```

Return one row per Final regular-season game in ``season``.

Raises:
    RuntimeError: If the schedule cannot be fetched.
    pydantic.ValidationError: If the schedule payload has an unexpected shape.

### `identify_starter`

```python
def identify_starter(team: BoxscoreTeam) -> StartingPitcher
```

A side's starting pitcher: the one credited with the game start.

The pitcher whose line has ``gamesStarted == 1`` (first in appearance order if more
than one), else the first pitcher to appear. Never the longest outing: that swaps in
the reliever whenever a starter is knocked out early, which ties the starter's
identity to the game's outcome. The API does not send ``isStarter`` for pitchers.

### `boxscore_record`

```python
def boxscore_record(game_pk: int, boxscore: BoxscoreResponse, linescore: LinescoreResponse) -> BoxscoreRecord
```

Flatten one game's boxscore and linescore into a ``bronze.mlb_boxscore`` row.

### `fetch_boxscore`

```python
def fetch_boxscore(game_pk: int) -> BoxscoreRecord | None
```

The flat boxscore row for one game, or ``None`` if it cannot be fetched or parsed.

### `fetch_seasons`

```python
def fetch_seasons(seasons: list[int], max_workers: int = DEFAULT_WORKERS, known_game_pks: frozenset[int] = frozenset()) -> pd.DataFrame
```

Schedule plus boxscore for every official regular-season game in ``seasons``.

Games in ``known_game_pks`` (already stored) are left out before any boxscore is
requested, so topping up a season costs one schedule call plus its new games.

### `load_into`

```python
def load_into(connection: duckdb.DuckDBPyConnection, new_games: pd.DataFrame, replace: bool = False) -> int
```

Upsert fetched games into ``bronze.mlb_boxscore`` and return the rows inserted.

Idempotent: games whose ``game_pk`` is already stored are skipped. The build is
recorded only when rows were written, so a no-op run leaves downstream tables fresh.

### `stored_game_pks`

```python
def stored_game_pks() -> frozenset[int]
```

``game_pk`` of every game already in ``bronze.mlb_boxscore`` (empty when absent).

### `load_to_warehouse`

```python
def load_to_warehouse(new_games: pd.DataFrame, replace: bool = False) -> int
```

Open the warehouse and :func:`load_into` it.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
