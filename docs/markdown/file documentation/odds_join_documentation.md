# `src.odds_join`

## Purpose

Flatten the SBR odds feeds and join them to the MLB games.

Two scraper outputs feed this module, both in the scraper's JSON layout:

    mlb-odds-scraper/my_data.json                moneyline
    mlb-odds-scraper/my_data_spread_total.json   point spread (run line) and totals

The feeds carry no game id, so games are matched to ``game_pk`` the way the Retrosheet
crosswalk matches: both sides are reduced to franchise codes and the park-local date, joined
on ``(local_date, home_code, away_code)``, and a doubleheader's two games are told apart by
start time (then score).

A book's "closing" line is its latest price when the scraper ran, which for some games
was after first pitch. Lines that moved further from the book's own opening price than
any pre-game move does are flagged ``close_in_game`` and left out of the consensus.
Price pairs that are not a real two-sided price (placeholders such as -10000/-10000, a
side recorded as 0, implied probabilities summing outside 1.00-1.10) are flagged
``open_invalid`` / ``close_invalid``; a book whose open or close is invalid stays out of
the closing consensus, and so out of the backtest.

Run lines and totals follow the same price rules and add checks on the line itself. A priced
run line needs two mirrored spreads between 1.5 and 6.5 in size (-1.5 / +1.5). A priced
total needs 5 to 13.5 runs. A run line whose number changed between open and close is not
usable, because its cover probability is for a different side or size. A total that moved
more than 2 runs is not usable. Books quote different totals on the same game (8.5 and 9),
and a no-vig probability only means something at one line, so each market's consensus is
taken at the most common line among the books, not at a median line.

Writes these tables:

    silver.odds_book_lines        one row per (game, sportsbook) moneyline record
    gold.odds_by_game             one row per game, median consensus across books
    silver.odds_spread_lines      one row per (game, sportsbook) run-line record
    gold.odds_spread_by_game      one row per game, consensus run line
    silver.odds_total_lines       one row per (game, sportsbook) total record
    gold.odds_total_by_game       one row per game, consensus total

It no longer writes ``platinum.game_odds`` or ``platinum.game_spread_total``. Those two tables
now hold the Odds API closing lines and belong to ``src.odds_api.close``; the SBR versions, with
the opening lines, are frozen in ``archive.platinum_game_odds`` and
``archive.platinum_game_spread_total``. The join to the MLB games is still computed here, for
the match counts in the build log, but its result is not stored.

    python -m src.odds_join [--feed PATH] [--market-feed PATH]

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

### `MarketName`

```python
MarketName: TypeAlias = Literal['moneyline', 'pointspread', 'totals']
```

The feed's market keys: moneyline, run line (point spread) and total.

### `MAX_PREGAME_LINE_MOVE`

```python
MAX_PREGAME_LINE_MOVE: Final[float] = 0.15
```

Largest open-to-close move in a book's no-vig probability accepted as pre-game.

Measured on the 2021-2024 moneyline feed: the direction of moves up to 0.15 matches the
winner about half the time, as a pre-game move should; moves beyond 0.20 match it 79-91%
of the time (prices like -5500/+1700), because the game was already under way. Run lines
and totals use the same threshold; it has not been measured on them.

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

### `MIN_RUN_LINE`

```python
MIN_RUN_LINE: Final[float] = 1.5
```

Smallest absolute run line. MLB run lines are 1.5 or more.

Bet Rivers quoted +-1.0 from 2022 on, with prices unlike the other books' +-1.5 (for example
-104/-124 where the others have +140/-160 on the favourite). That is a different product, so
it is not a valid run line here.

### `MAX_RUN_LINE`

```python
MAX_RUN_LINE: Final[float] = 6.5
```

Largest absolute run line. Larger lines are live (blowouts in 2021) or sentinels (+-999).

### `MIRROR_TOLERANCE`

```python
MIRROR_TOLERANCE: Final[float] = 1e-09
```

Two run lines mirror each other when they sum to zero, up to float noise.

### `VALID_TOTAL`

```python
VALID_TOTAL: Final[tuple[float, float]] = (5.0, 13.5)
```

Range a priced total must fall in, in runs.

Opening totals below 5 or above 13.5 are data faults (0.5, 0.0 and a 999 sentinel, or 14-17
totals posted while other books had 9). Closing totals there are mostly live lines.

### `MAX_PREGAME_TOTAL_MOVE`

```python
MAX_PREGAME_TOTAL_MOVE: Final[float] = 2.0
```

Largest open-to-close move, in runs, of a book's total accepted as pre-game.

Moves past 2 runs were 1.1% of paired totals. Their direction matches the runs scored
about 63% of the time, against about 55% for the smallest moves, and 79% past 4 runs. The
test does not show a sharp break, so 2 runs is a judgment, not a measured boundary.

### `PRICE_FIELDS`

```python
PRICE_FIELDS: Final[dict[MarketName, tuple[str, ...]]] = {'moneyline': ('home_odds', 'away_odds'), 'pointspread': ('home_odds', 'away_odds', 'home_spread', 'away_spread'), 'totals': ('over_odds', 'under_odds', 'total')}
```

Fields carried for each market, opening and closing, in the order the tables use.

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

### `GAME_KEYS`

```python
GAME_KEYS: Final[list[str]] = ['game_date', 'start_utc', 'away_code', 'home_code', 'away_team', 'home_team', 'home_score', 'away_score', 'game_type', 'season']
```

Columns that identify one feed game; every per-book row of a game carries them.

### `MONEYLINE_JOIN_COLUMNS`

```python
MONEYLINE_JOIN_COLUMNS: Final[tuple[str, ...]] = ('n_books', 'open_home_prob', 'open_home_prob_novig', 'close_home_prob', 'close_home_prob_novig', 'close_home_dec', 'close_away_dec')
```

Per-game consensus columns carried onto the MLB games for the moneyline.

### `SPREAD_JOIN_COLUMNS`

```python
SPREAD_JOIN_COLUMNS: Final[tuple[str, ...]] = ('n_books', 'open_home_spread', 'n_open_books_at_line', 'open_home_cover_prob_novig', 'close_home_spread', 'n_books_at_line', 'close_home_cover_prob_novig', 'close_home_dec', 'close_away_dec')
```

Per-game consensus columns carried onto the MLB games for the run line.

### `TOTAL_JOIN_COLUMNS`

```python
TOTAL_JOIN_COLUMNS: Final[tuple[str, ...]] = ('n_books', 'open_total', 'n_open_books_at_line', 'open_over_prob_novig', 'close_total', 'n_books_at_line', 'close_over_prob_novig', 'close_over_dec', 'close_under_dec')
```

Per-game consensus columns carried onto the MLB games for the total.

### `OddsFeed`

```python
OddsFeed: TypeAlias = dict[str, list[FeedGame]]
```

Games keyed by the feed's date string (``YYYY-MM-DD``).

### `ODDS_FEED_ADAPTER`

```python
ODDS_FEED_ADAPTER: Final[TypeAdapter[OddsFeed]] = TypeAdapter(OddsFeed)
```

### `ODDS_TABLE_BUILDS`

```python
ODDS_TABLE_BUILDS: Final[dict[str, TableBuild]] = {'book_lines': TableBuild(table='silver.odds_book_lines', layer='silver', sources=SOURCES, builder=BUILDER_COMMAND), 'by_game': TableBuild(table='gold.odds_by_game', layer='gold', sources=SOURCES, depends_on=('silver.odds_book_lines',), builder=BUILDER_COMMAND), 'spread_lines': TableBuild(table='silver.odds_spread_lines', layer='silver', sources=SOURCES, builder=BUILDER_COMMAND), 'spread_by_game': TableBuild(table='gold.odds_spread_by_game', layer='gold', sources=SOURCES, depends_on=('silver.odds_spread_lines',), builder=BUILDER_COMMAND), 'total_lines': TableBuild(table='silver.odds_total_lines', layer='silver', sources=SOURCES, builder=BUILDER_COMMAND), 'total_by_game': TableBuild(table='gold.odds_total_by_game', layer='gold', sources=SOURCES, depends_on=('silver.odds_total_lines',), builder=BUILDER_COMMAND)}
```

The six tables this module writes. The platinum odds tables are not among them: they belong
to ``src.odds_api.close``, so nothing here can overwrite the Odds API closing lines.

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

### `PointSpreadPrices`

Run-line prices and lines for both sides at one moment; the away line mirrors the home.

*Bases:* `FeedModel`

**Fields:**

- `home_odds: int | float | None = None`
- `away_odds: int | float | None = None`
- `home_spread: float | None = None`
- `away_spread: float | None = None`

### `TotalPrices`

Over and under prices and the total they are quoted on, at one moment.

*Bases:* `FeedModel`

**Fields:**

- `over_odds: int | float | None = None`
- `under_odds: int | float | None = None`
- `total: float | None = None`

### `SportsbookMoneyline`

One sportsbook's opening and latest (closing) moneyline for a game.

*Bases:* `FeedModel`

**Fields:**

- `sportsbook: str | None = None`
- `opening_line: MoneylinePrices | None = None`
- `current_line: MoneylinePrices | None = None`

### `SportsbookPointSpread`

One sportsbook's opening and latest (closing) run line for a game.

*Bases:* `FeedModel`

**Fields:**

- `sportsbook: str | None = None`
- `opening_line: PointSpreadPrices | None = None`
- `current_line: PointSpreadPrices | None = None`

### `SportsbookTotal`

One sportsbook's opening and latest (closing) total for a game.

*Bases:* `FeedModel`

**Fields:**

- `sportsbook: str | None = None`
- `opening_line: TotalPrices | None = None`
- `current_line: TotalPrices | None = None`

### `GameOdds`

Every market for a game; the moneyline, run line and total are used.

*Bases:* `FeedModel`

**Fields:**

- `moneyline: list[SportsbookMoneyline] = Field(default_factory=list)`
- `pointspread: list[SportsbookPointSpread] = Field(default_factory=list)`
- `totals: list[SportsbookTotal] = Field(default_factory=list)`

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
- `spread_matched_games: int`
- `total_matched_games: int`

#### `matched_pct`

```python
def matched_pct(self) -> float
```

Share of MLB games with attached moneyline odds, in percent.

## Functions

### `load_feed`

```python
def load_feed(path: Path | None=None) -> OddsFeed
```

Read and validate an odds feed (the moneyline feed unless ``path`` is given).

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

### `flatten_spread_lines`

```python
def flatten_spread_lines(feed: OddsFeed) -> pd.DataFrame
```

One tidy row per (game, sportsbook) run line, with the home side's cover probability.

``home_cover_prob_novig`` is the no-vig probability of the home side at the book's own
home line. A priced run line that is not valid (see :func:`_invalid_run_line`) is
flagged like an invalid moneyline and gets no derived values. A close whose line differs
from the open is not usable (``close_line_moved``).

### `flatten_total_lines`

```python
def flatten_total_lines(feed: OddsFeed) -> pd.DataFrame
```

One tidy row per (game, sportsbook) total, with the no-vig probability of the over.

A priced total whose number of runs is not valid (see :func:`_invalid_total_line`) is
flagged like an invalid moneyline and gets no derived values. A close that moved more
than :data:`MAX_PREGAME_TOTAL_MOVE` runs from the open is not usable (``close_line_moved``).

### `consensus_by_game`

```python
def consensus_by_game(book_lines: pd.DataFrame) -> pd.DataFrame
```

Collapse the per-book moneyline rows to one median-consensus row per game.

The closing columns use only the books whose close is ``close_usable``; ``n_books``
counts those books. A game without one keeps its opening consensus and has no
closing line, so the backtest skips it. ``open_home_prob_novig`` is the median of
every valid opening price with the margin removed — posted before the game, so it can
serve as a pre-game input (unlike any closing column).

### `line_consensus_by_game`

```python
def line_consensus_by_game(book_lines: pd.DataFrame, line: str, prob: str, decimal_columns: tuple[str, str]) -> pd.DataFrame
```

Collapse per-book run lines or totals to one row per game, at the most common line.

``line`` is the column without its open/close prefix (``home_spread``, ``total``) and
``prob`` the no-vig stub (``home_cover_prob_novig``, ``over_prob_novig``). Each side is
taken at its own modal line: the opening one over every valid opening price, the
closing one over the usable closes. The probability and payouts are medians over the
books quoting that line. ``n_books`` counts the usable closes at any line.

### `load_mlb_games`

```python
def load_mlb_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

MLB games reduced to matchable keys, read from ``silver.games``.

``local_date`` comes from the warehouse, so the odds join and the Retrosheet
crosswalk share one definition of the park-local date.

### `join_to_mlb`

```python
def join_to_mlb(mlb_games: pd.DataFrame, odds_by_game: pd.DataFrame, value_columns: Sequence[str]=MONEYLINE_JOIN_COLUMNS, presence_column: str='close_home_prob_novig') -> pd.DataFrame
```

Left-join one market's consensus onto every MLB game, one feed game per MLB game.

Candidates share the park-local date and both franchise codes. The nearest start
time wins, then an agreeing final score: the feed's scores are sometimes a run off,
while its start times separate a doubleheader's two games reliably. A game counts as
having odds when ``presence_column`` (its closing no-vig probability) is present.

### `join_spread_and_total`

```python
def join_spread_and_total(mlb_games: pd.DataFrame, spread_by_game: pd.DataFrame, total_by_game: pd.DataFrame) -> pd.DataFrame
```

One row per MLB game with the run-line and total consensus side by side.

Each market is matched to the MLB games by the moneyline's rule, so a doubleheader's two
games keep their own lines. The columns are prefixed ``spread_`` and ``total_``, each
market carrying its own ``*_match_conf``.

### `write_odds_tables`

```python
def write_odds_tables(connection: duckdb.DuckDBPyConnection, frames: Mapping[str, pd.DataFrame]) -> None
```

Materialise each named odds frame as its table and record the build.

``frames`` is keyed by the names in :data:`ODDS_TABLE_BUILDS`.

### `build`

```python
def build(feed_path: Path | None=None, market_feed_path: Path | None=None) -> OddsBuildSummary
```

Flatten the feeds, join them to the MLB games and write the odds tables.

The moneyline comes from ``feed_path`` and the run line and total from
``market_feed_path``; each defaults to its configured location.

### `main`

```python
def main(argv: list[str] | None=None) -> int
```

Command-line entry point.
