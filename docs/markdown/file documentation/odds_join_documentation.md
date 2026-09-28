# `src.odds_join`

## Purpose

Flatten the SBR moneyline feed and join it to the MLB games.

The odds feed (``mlb-odds-scraper/my_data.json``) carries no game id, so games are
matched to ``game_pk`` the way the Retrosheet crosswalk matches: both sides are reduced
to franchise codes and the park-local date, joined on ``(local_date, home_code,
away_code)``, and a doubleheader's two games are told apart by start time (then score).

A book's "closing" line is its latest price when the scraper ran, which for some games
was after first pitch. Lines that moved further from the book's own opening price than
any pre-game move does are flagged ``close_in_game`` and left out of the consensus.
Price pairs that are not a real two-sided price (placeholders such as -10000/-10000, a
side recorded as 0, implied probabilities summing outside 1.00-1.10) are flagged
``open_invalid`` / ``close_invalid``; a book whose open or close is invalid stays out of
the closing consensus, and so out of the backtest.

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

### `MAX_PREGAME_LINE_MOVE`

```python
MAX_PREGAME_LINE_MOVE: Final[float] = 0.15
```

Largest open-to-close move in a book's no-vig home probability accepted as pre-game.

Measured on the 2021-2024 feed: the direction of moves up to 0.15 matches the winner about
half the time, as a pre-game move should; moves beyond 0.20 match it 79-91% of the time
(prices like -5500/+1700), because the game was already under way.

### `VALID_OVERROUND`

```python
VALID_OVERROUND: Final[tuple[float, float]] = (1.0, 1.1)
```

Range a book's two implied probabilities must sum to for the pair to be a real price.

Real moneylines sum to about 1.02-1.07. Everything outside was a data fault: placeholders
posted before a market opens (BetMGM opens of -10000/-10000, one FanDuel close of
-100000/-100000, summing far above 1), Caesars 2021 opens with one side recorded as 0
(summing below 1, which no single book can post) and three garbled pairs at 1.12-1.18.

### `MIN_AMERICAN_ODDS`

```python
MIN_AMERICAN_ODDS: Final[int] = 100
```

American odds are at least 100 in absolute value; 0 marks a missing side.

### `SBR_TEAM_NAME_ALIASES`

```python
SBR_TEAM_NAME_ALIASES: Final[dict[str, str]] = {'Athletics Athletics': 'Athletics'}
```

SBR spellings that differ from MLB's (the 2025 Athletics), mapped before code lookup.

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

### `sbr_team_code`

```python
def sbr_team_code(name: str | None) -> str | None
```

Retrosheet franchise code for an SBR team name.

### `flatten_book_lines`

```python
def flatten_book_lines(feed: OddsFeed) -> pd.DataFrame
```

One tidy row per (game, sportsbook) with implied probabilities and decimal payouts.

An invalid price pair (see :data:`VALID_OVERROUND`) is flagged ``open_invalid`` /
``close_invalid`` and gets no derived values; ``close_usable`` marks the closes the
consensus (and so the backtest) may use: a valid close, a valid open to check it
against, and no in-game move.

### `consensus_by_game`

```python
def consensus_by_game(book_lines: pd.DataFrame) -> pd.DataFrame
```

Collapse the per-book rows to one median-consensus row per game.

The closing columns use only the books whose close is ``close_usable``; ``n_books``
counts those books. A game without one keeps its opening consensus and has no
closing line, so the backtest skips it. ``open_home_prob_novig`` is the median of
every valid opening price with the margin removed — posted before the game, so it can
serve as a pre-game input (unlike any closing column).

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

Left-join odds onto every MLB game, one feed game per MLB game.

Candidates share the park-local date and both franchise codes. The nearest start
time wins, then an agreeing final score: the feed's scores are sometimes a run off,
while its start times separate a doubleheader's two games reliably.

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
