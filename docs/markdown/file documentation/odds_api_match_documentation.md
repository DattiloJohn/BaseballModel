# `src.odds_api.match`

## Purpose

Match the Odds API events to MLB game_pk, using the MLB schedule as the reference.

An Odds API event carries no game id, so it is matched on its teams and start time. The
reference is the MLB Stats API schedule, which lists every game with its status and game type,
including postponed and postseason games. silver.games holds only played regular-season games,
so it cannot be the reference: a postponed game would be matched to the other half of its
doubleheader, and postseason games would have nowhere to go.

The unit of matching is a scheduled instance: one game_pk on one date. A game_pk can be listed
twice, for a postponed game and its makeup, or a suspended game finished on a later date.

Each event gets one role:

    primary     the event for a played game (status Final or Completed Early), one per instance
    secondary   a further event for an instance already taken by a primary: a time change or a
                duplicate listing; it keeps the game_pk
    unplayed    the event's nearest instance was postponed, cancelled or not yet played; it keeps
                that game_pk, so its prices are not a close
    unmatched   no game with these teams within a day; the reason says why

Teams are compared as an unordered pair, because a feed sometimes lists home and away the other
way round. Such a match is flagged home_away_swapped. Matching uses the events' park-local (New
York) date first. If an event has no game on that date, it may match an unclaimed game with the
same teams one day either side; that match is labelled match_tier = 'adjacent_day', because the
event's commence_time is then unreliable.

    python -m src.odds_api.match              fetch the schedule, then match
    python -m src.odds_api.match --no-fetch   match against the schedule already in bronze

## Constants

### `logger`

```python
logger = get_logger(__name__, timestamped=True)
```

### `SCHEDULE_URL`

```python
SCHEDULE_URL: Final[str] = 'https://statsapi.mlb.com/api/v1/schedule'
```

### `SCHEDULE_FIRST_YEAR`

```python
SCHEDULE_FIRST_YEAR: Final[int] = 2024
```

### `SCHEDULE_LAST_YEAR`

```python
SCHEDULE_LAST_YEAR: Final[int] = 2026
```

### `SCHEDULE_GAME_TYPES`

```python
SCHEDULE_GAME_TYPES: Final[frozenset[str]] = frozenset({'R', 'F', 'D', 'L', 'W', 'A'})
```

Regular season, postseason and the All-Star game. Spring training (S) is left out.

### `REQUEST_TIMEOUT_SECONDS`

```python
REQUEST_TIMEOUT_SECONDS: Final[int] = 60
```

### `PARK_TIME_ZONE`

```python
PARK_TIME_ZONE: Final[str] = 'America/New_York'
```

### `PLAYED_STATUSES`

```python
PLAYED_STATUSES: Final[frozenset[str]] = frozenset({'Final', 'Completed Early'})
```

Game statuses that mean the game was played. A shortened game is still played.

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/odds_api/match.py', 'src/teams.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.odds_api.match'
```

### `SCHEDULE_BUILD`

```python
SCHEDULE_BUILD: Final[TableBuild] = TableBuild(table='bronze.mlb_schedule_games', layer='bronze', sources=SOURCES, builder=BUILDER_COMMAND)
```

### `MATCH_BUILD`

```python
MATCH_BUILD: Final[TableBuild] = TableBuild(table='silver.odds_api_event_games', layer='silver', sources=SOURCES, depends_on=('silver.odds_api_events', 'bronze.mlb_schedule_games'), builder=BUILDER_COMMAND)
```

### `ROLE_PRIMARY`

```python
ROLE_PRIMARY: Final[str] = 'primary'
```

### `ROLE_SECONDARY`

```python
ROLE_SECONDARY: Final[str] = 'secondary'
```

### `ROLE_UNPLAYED`

```python
ROLE_UNPLAYED: Final[str] = 'unplayed'
```

### `ROLE_UNMATCHED`

```python
ROLE_UNMATCHED: Final[str] = 'unmatched'
```

### `TIER_SAME_DAY`

```python
TIER_SAME_DAY: Final[str] = 'same_day'
```

### `TIER_ADJACENT_DAY`

```python
TIER_ADJACENT_DAY: Final[str] = 'adjacent_day'
```

### `REASON_LEAGUE_NAME`

```python
REASON_LEAGUE_NAME: Final[str] = 'league name, not a club (All-Star game)'
```

### `REASON_UNMAPPED`

```python
REASON_UNMAPPED: Final[str] = 'team name not in src/teams.py'
```

### `REASON_NO_GAME`

```python
REASON_NO_GAME: Final[str] = 'no MLB game with these teams within one day'
```

### `EVENT_QUERY`

```python
EVENT_QUERY: Final[str] = '\n    SELECT event_id,\n           min(commence_ts) AS commence_ts,\n           any_value(home_team) AS home_team,\n           any_value(away_team) AS away_team,\n           count(DISTINCT requested_ts) AS n_instants\n    FROM silver.odds_api_events\n    GROUP BY event_id\n'
```

### `SCHEDULE_QUERY`

```python
SCHEDULE_QUERY: Final[str] = '\n    SELECT game_pk, game_date, local_date, home_team, away_team, game_type, status\n    FROM bronze.mlb_schedule_games\n'
```

### `Getter`

```python
Getter = Callable[..., requests.Response]
```

### `ALL_STAR_NAMES`

```python
ALL_STAR_NAMES: Final[dict[str, str]] = {'National League': 'National League All-Stars', 'American League': 'American League All-Stars'}
```

The feed names the All-Star teams by league; the schedule names them with 'All-Stars'.

## Functions

### `parse_schedule`

```python
def parse_schedule(payload: dict[str, Any]) -> list[dict[str, object]]
```

The games of the wanted types in one schedule response, as schedule rows.

### `fetch_schedule`

```python
def fetch_schedule(get: Getter=requests.get) -> pd.DataFrame
```

The MLB schedule for the seasons this project covers, one request per year.

### `match_events`

```python
def match_events(events: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame
```

One row per event with its game, role, match tier and start-time gap.

Args:
    events: event_id, commence_ts (UTC), home_team, away_team, n_instants.
    games: game_pk, game_date (park-local, naive), local_date, home_team, away_team,
        game_type, status.

Returns:
    One row per event: event_id, game_pk, game_local_date, game_type, status, role,
    match_tier, home_away_swapped, start_gap_min, n_candidates, n_instants, commence_ts,
    local_date, home_team, away_team, reason.

### `write_schedule`

```python
def write_schedule(connection: duckdb.DuckDBPyConnection, schedule: pd.DataFrame) -> None
```

Store the schedule reference in bronze.

### `run`

```python
def run(connection: duckdb.DuckDBPyConnection, schedule: pd.DataFrame | None=None) -> pd.DataFrame
```

Match the warehouse events to the schedule and write silver.odds_api_event_games.

With ``schedule`` None, the schedule already in bronze is used.

### `summary`

```python
def summary(matched: pd.DataFrame) -> dict[str, object]
```

Counts a reviewer needs: roles, tiers, reasons and the start-gap spread of primaries.

### `main`

```python
def main(argv: Sequence[str] | None=None) -> int
```

Command-line entry point.
