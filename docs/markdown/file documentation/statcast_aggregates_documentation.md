# `src.statcast_aggregates`

## Purpose

Per-game Statcast aggregates computed in DuckDB — the data-access layer of the features.

Pitch-level Statcast (~5.7 M regular-season pitches in ``silver.pitches``) is reduced to
per-game sums and counts entirely inside DuckDB, so the pitches never enter pandas:

``gold.team_game_statcast``     per (game, batting team): batted-ball quality, swings,
                                whiffs, CSW, plus vs-LHP/vs-RHP splits.
``gold.team_batting_statcast``  per (game, batting side): wOBA/xwOBA components, pull-air,
                                plate discipline for both batter and pitcher side.
``gold.sp_game_statcast``       per (game, starting pitcher): stuff and contact allowed.
``gold.sp_platoon``             per (game, starter, batter hand): wOBA/xwOBA allowed.

Aggregates keep ``*_sum`` and paired non-null counts rather than ratios, so the rolling
step can form Σvalue / Σcount means over any window. Sums over an empty filtered set are
COALESCEd to 0 where they pair with a count: SQL's SUM of nothing is NULL while COUNT is 0,
and pandas would then average the 0 denominator but skip the NULL numerator, inflating
the ratio (it once produced a 268 mph "average exit velocity" for games with no batted-ball
tracking such as the Tokyo Dome and Field of Dreams).

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `PITCHER_HANDS`

```python
PITCHER_HANDS: Final[tuple[tuple[str, str], ...]] = (('vsL', 'L'), ('vsR', 'R'))
```

(column suffix, ``p_throws`` value) pairs for the opposing-pitcher-hand splits.

### `FASTBALL_TYPES_FOR_STARTER_STUFF`

```python
FASTBALL_TYPES_FOR_STARTER_STUFF: Final[tuple[str, ...]] = ('FF', 'SI', 'FT', 'FA')
```

Fastball pitch types for the starter Statcast block (includes legacy FT/FA codes).

### `AGGREGATE_SOURCES`

```python
AGGREGATE_SOURCES: Final[tuple[str, ...]] = ('src/statcast_aggregates.py', 'src/functions.py', 'src/sql_helpers.py', 'src/teams.py')
```

Source files whose contents determine the lazily materialised gold aggregates.

### `BATTING_OFFENSE_SPLIT_COMPONENTS`

```python
BATTING_OFFENSE_SPLIT_COMPONENTS: Final[tuple[str, ...]] = ('bat_woba_num', 'bat_woba_den', 'bat_xwoba_num', 'bat_xwobacon_sum', 'bat_xslg_sum', 'bat_xba_sum', 'bat_bip', 'bat_bbe_n', 'bat_pull_air_n')
```

### `BATTING_DISCIPLINE_SPLIT_COMPONENTS`

```python
BATTING_DISCIPLINE_SPLIT_COMPONENTS: Final[tuple[str, ...]] = ('bat_pitches', 'bat_pitches_in_zone', 'bat_pitches_out_zone', 'bat_z_swings', 'bat_o_swings', 'bat_swings', 'bat_whiffs')
```

### `TEAM_GAME_SPLIT_COMPONENTS`

```python
TEAM_GAME_SPLIT_COMPONENTS: Final[tuple[str, ...]] = ('sweet_spot_count', 'csw_count', 'pitch_count', 'exit_velocity_sum', 'exit_velocity_nonnull_count', 'is_hard_hit_sum', 'is_barrel_sum', 'is_ground_ball_sum', 'batted_events_count')
```

## Classes

### `StatcastUnavailableError`

Raised when ``silver.pitches`` cannot be read from an up-to-date warehouse.

*Bases:* `RuntimeError`

### `PitchesSource`

A connection plus the relation name to read Statcast pitches from.

*Bases:* `NamedTuple`

**Fields:**

- `connection: duckdb.DuckDBPyConnection`
- `relation: str`

## Functions

### `open_pitches_source`

```python
def open_pitches_source(connection: duckdb.DuckDBPyConnection | None = None) -> Iterator[PitchesSource]
```

Yield where to read ``silver.pitches`` from, closing any connection opened here.

A caller's warehouse connection is reused as-is: DuckDB refuses a second handle to
a file that is already open with a different configuration. Otherwise an in-memory
connection attaches the warehouse read-only, so concurrent readers (a notebook) are
never blocked and registering lookup frames still works.

Raises:
    StatcastUnavailableError: If the warehouse is missing, older than the Statcast
        landing files, or has no ``silver.pitches``.

### `team_batting_statcast_sql`

```python
def team_batting_statcast_sql(pitches_relation: str) -> SqlText
```

SQL for ``gold.team_batting_statcast`` (one row per game and batting side).

The batting side is the home team in the bottom of the inning, so rows key on
``(game_pk, bat_is_home)`` and need no team-name matching. Offense is credited to
the batting side and contact allowed to the pitching side; wOBA/xwOBA follow the
Baseball Savant definitions.

### `team_game_statcast_sql`

```python
def team_game_statcast_sql(pitches_relation: str) -> SqlText
```

SQL for ``gold.team_game_statcast`` (one row per game and batting team).

Teams are named as the MLB spine names them that season (the Athletics' Statcast code
ATH is "Athletics" from 2025). The batted-ball population is tracked exit velocity
excluding fouls, and both the sweet-spot numerator and its denominator are restricted
to it (mixing all pitches into the numerator once produced sweet-spot rates above 1.0).

### `starter_statcast_sql`

```python
def starter_statcast_sql(pitches_relation: str, starter_ids_relation: str) -> SqlText
```

SQL for ``gold.sp_game_statcast`` (one row per game and starting pitcher).

Only pitches thrown by the game's two starters are kept; ``*_sum`` / ``*_n`` pairs
let the rolling step form Σvalue/Σcount means.

### `starter_platoon_sql`

```python
def starter_platoon_sql(pitches_relation: str, starter_ids_relation: str) -> SqlText
```

SQL for ``gold.sp_platoon``: wOBA/xwOBA allowed per (game, starter, batter hand).

### `pitcher_hand_sql`

```python
def pitcher_hand_sql(pitches_relation: str) -> SqlText
```

One throwing hand per pitcher: the mode of ``p_throws`` (guards the switch-pitcher).

### `build_team_batting_statcast`

```python
def build_team_batting_statcast(connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Compute ``gold.team_batting_statcast`` rows from ``silver.pitches``.

### `build_team_game_statcast`

```python
def build_team_game_statcast(connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Compute ``gold.team_game_statcast`` rows from ``silver.pitches``.

### `build_starter_statcast`

```python
def build_starter_statcast(raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Compute ``gold.sp_game_statcast`` rows for the starters listed in ``raw_games``.

### `build_starter_platoon`

```python
def build_starter_platoon(raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Compute ``gold.sp_platoon`` rows for the starters listed in ``raw_games``.

### `load_starter_hands`

```python
def load_starter_hands(raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Throwing hand of each game's home and away starter, keyed by ``game_id``.

The hand is known before first pitch, so using it to pick a lagged rolling split
introduces no leakage.

Returns:
    Columns ``game_id, home_sp_throws, away_sp_throws``.

### `connection_is_read_only`

```python
def connection_is_read_only(connection: duckdb.DuckDBPyConnection) -> bool
```

Return whether ``connection`` was opened read-only.

### `load_or_build_gold_table`

```python
def load_or_build_gold_table(connection: duckdb.DuckDBPyConnection, table_name: str, build: Callable[[duckdb.DuckDBPyConnection], pd.DataFrame], depends_on: Sequence[str], use_cache: bool = True) -> pd.DataFrame
```

Read ``gold.<table_name>``, rebuilding (and persisting) it when absent or stale.

DuckDB is the cache: a present table whose recorded source fingerprint still matches
is a cache hit. On a miss the aggregate is recomputed; it is written back only when
the connection is writable, so read-only callers still get correct data.

### `load_optional_gold_table`

```python
def load_optional_gold_table(connection: duckdb.DuckDBPyConnection | None, table_name: str, columns: Sequence[str], build_hint: str) -> pd.DataFrame | None
```

Read selected columns of an optional ``gold`` table, or ``None`` if it is not built.

Args:
    connection: Warehouse connection; ``None`` opens the warehouse read-only.
    table_name: Table in the ``gold`` schema.
    columns: Columns to select.
    build_hint: Command that builds the table, shown when it is missing.
