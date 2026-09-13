# `src.odds_join`

## Purpose

Flatten the SBR moneyline feed and join it to the MLB games.

The odds feed (``mlb-odds-scraper/my_data.json``) carries no game id, so games are
matched to ``game_pk`` the way the Retrosheet crosswalk matches: both sides are reduced
to franchise codes and the park-local date, joined on ``(local_date, home_code,
away_code)``, and doubleheaders are disambiguated by the final score the feed carries.

Writes three warehouse tables:

    silver.odds_book_lines  one row per (game, sportsbook) moneyline record
    gold.odds_by_game       one row per game, median consensus across books
    platinum.game_odds      every MLB game with its attached market features

    python -m src.odds_join [--feed PATH]

## Constants

### `logger`

```python
logger = get_logger(__name__, timestamped=True)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/odds_join.py', 'src/functions.py', 'src/teams.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.odds_join'
```

### `MatchConfidence`

```python
MatchConfidence: TypeAlias = Literal['high', 'date_teams_only', 'unmatched']
```

### `MATCH_HIGH`

```python
MATCH_HIGH: Final[MatchConfidence] = 'high'
```

Date, teams and the exact final score agree.

### `MATCH_DATE_TEAMS`

```python
MATCH_DATE_TEAMS: Final[MatchConfidence] = 'date_teams_only'
```

Date and teams agree but the scores differ.

### `MATCH_UNMATCHED`

```python
MATCH_UNMATCHED: Final[MatchConfidence] = 'unmatched'
```

No odds attached.

### `PARK_TIME_ZONE`

```python
PARK_TIME_ZONE: Final[str] = 'America/New_York'
```

Zone used to turn the feed's UTC start time into the matching date.

### `OddsFeed`

```python
OddsFeed: TypeAlias = dict[str, list[FeedGame]]
```

Games keyed by the feed's date string (``YYYY-MM-DD``).

### `ODDS_FEED_ADAPTER`

```python
ODDS_FEED_ADAPTER: Final[TypeAdapter[OddsFeed]] = TypeAdapter(OddsFeed)
```

### `NO_PRICES`

```python
NO_PRICES: Final[MoneylinePrices] = MoneylinePrices()
```

### `ODDS_TABLE_BUILDS`

```python
ODDS_TABLE_BUILDS: Final[dict[str, TableBuild]] = {'book_lines': TableBuild(table='silver.odds_book_lines', layer='silver', sources=SOURCES, builder=BUILDER_COMMAND), 'by_game': TableBuild(table='gold.odds_by_game', layer='gold', sources=SOURCES, depends_on=('silver.odds_book_lines',), builder=BUILDER_COMMAND), 'joined': TableBuild(table='platinum.game_odds', layer='platinum', sources=SOURCES, depends_on=('gold.odds_by_game', 'silver.games'), builder=BUILDER_COMMAND)}
```

## Classes

### `FeedModel`

Base for SBR feed payloads: camelCase JSON, strict types, unknown fields ignored.

*Bases:* `BaseModel`

### `MoneylinePrices`

American moneyline prices for both sides at one moment.

*Bases:* `FeedModel`

**Fields:**

- `home_odds: int | float | None = None`
- `away_odds: int | float | None = None`

### `SportsbookMoneyline`

One sportsbook's opening and latest (closing) moneyline for a game.

*Bases:* `FeedModel`

**Fields:**

- `sportsbook: str | None = None`
- `opening_line: MoneylinePrices | None = None`
- `current_line: MoneylinePrices | None = None`

### `GameOdds`

All markets for a game; only the moneyline is used.

*Bases:* `FeedModel`

**Fields:**

- `moneyline: list[SportsbookMoneyline] = Field(default_factory=list)`

### `FeedTeam`

A team as named by the feed.

*Bases:* `FeedModel`

**Fields:**

- `full_name: str | None = None`

### `GameView`

Schedule and result facts for a game.

*Bases:* `FeedModel`

**Fields:**

- `start_date: str | None = None`
- `game_type: str | None = None`
- `game_status_text: str | None = None`
- `away_team: FeedTeam = FeedTeam()`
- `home_team: FeedTeam = FeedTeam()`
- `away_team_score: int | None = None`
- `home_team_score: int | None = None`

### `FeedGame`

One game in the feed.

*Bases:* `FeedModel`

**Fields:**

- `game_view: GameView = GameView()`
- `odds: GameOdds = GameOdds()`

### `OddsBuildSummary`

Row counts and match quality of an odds build.

*Bases:* `BaseModel`

**Fields:**

- `book_lines: int`
- `games_with_odds: int`
- `mlb_games: int`
- `matched_games: int`
- `match_confidence: dict[str, int]`

#### `matched_pct`

```python
def matched_pct(self) -> float
```

Share of MLB games with attached odds, in percent.

## Functions

### `load_feed`

```python
def load_feed(path: Path | None = None) -> OddsFeed
```

Read and validate the odds feed.

Raises:
    FileNotFoundError: If the feed file does not exist.
    pydantic.ValidationError: If the feed has an unexpected shape.

### `flatten_book_lines`

```python
def flatten_book_lines(feed: OddsFeed) -> pd.DataFrame
```

One tidy row per (game, sportsbook) with implied probabilities and decimal payouts.

### `consensus_by_game`

```python
def consensus_by_game(book_lines: pd.DataFrame) -> pd.DataFrame
```

Collapse the per-book rows to one median-consensus row per game.

### `load_mlb_games`

```python
def load_mlb_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

MLB games reduced to matchable keys, read from ``silver.games``.

``local_date`` comes from the warehouse, so the odds join and the Retrosheet
crosswalk share one definition of the park-local date.

### `join_to_mlb`

```python
def join_to_mlb(mlb_games: pd.DataFrame, odds_by_game: pd.DataFrame) -> pd.DataFrame
```

Left-join odds onto every MLB game, preferring the candidate whose score agrees.

### `write_odds_tables`

```python
def write_odds_tables(connection: duckdb.DuckDBPyConnection, book_lines: pd.DataFrame, odds_by_game: pd.DataFrame, game_odds: pd.DataFrame) -> None
```

Materialise the three odds tables and record their builds.

### `build`

```python
def build(feed_path: Path | None = None) -> OddsBuildSummary
```

Flatten the feed, join it to the MLB games and write the odds tables.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
