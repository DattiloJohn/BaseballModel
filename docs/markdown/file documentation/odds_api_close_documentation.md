# `src.odds_api_close`

## Purpose

Closing lines from The Odds API, matched to MLB games, in the current odds tables.

A closing line is the last price a book showed before the game started. The start is MLB's
actual first pitch (``gameInfo.firstPitch`` on the Stats API schedule), not the listed start:
the feed's listed start moves, and a delayed game keeps trading until it begins.

Rule, per game and market (moneyline ``h2h``, run line ``spreads``, ``totals``):

1. Cutoff. The game's first pitch. If MLB's value is missing, or more than
   :data:`FIRST_PITCH_EARLY_MINUTES` before the scheduled time (one game has a first pitch three
   hours early), the scheduled time is used and ``first_pitch_suspect`` is set.
2. Candidates. Every price row of the game's events taken strictly before the cutoff. One
   snapshot can come back from several requests and can list an event twice, so rows are reduced
   to one per (event, snapshot, book, outcome).
3. Event. The primary event with the latest snapshot. If that is more than
   :data:`MAX_CLOSE_LEAD_MINUTES` before the cutoff, any other event of the game with a later
   snapshot is used (one postseason game has its prices under a secondary event).
4. Book close. A book's latest row, if it is a valid price. Books switch to their live product
   around the scheduled time, sometimes a few minutes before it (Bet Rivers then shows a +-1.0
   run line), so when the latest row is not valid the
   book's last valid row within the lead limit is used and flagged ``fallback``.
5. Usable. Valid, taken at the game's close snapshot, within the lead limit, and not an outlier
   against the other books. Only usable rows enter the consensus, so it is priced at one moment.

Home and away are assigned by team identity, not by the feed's own home/away label.

Validity follows ``src.odds_join``, with two changes that timestamps make possible. A total has no
upper bound: 14 to 16.5 are real totals at altitude, and the old cap existed to catch in-game
lines. A run line must be a half-run, because whole-number lines are a different product.

The consensus is the median across usable books for the moneyline. For run lines and totals it is
taken at the line most books quote; a tie goes to the line priced closest to even, then the lower.
Two lines equally far from even to within :data:`BALANCE_TOLERANCE` count as equally far.

Tables written:

    bronze.mlb_first_pitch           scheduled time and first pitch of every scheduled instance
    silver.odds_api_close_h2h        one row per (game, book): closing moneyline
    silver.odds_api_close_spreads    one row per (game, book): closing run line
    silver.odds_api_close_totals     one row per (game, book): closing total
    gold.odds_api_close_by_game      one row per game: the consensus of all three markets
    platinum.game_odds               every MLB game with its closing moneyline consensus
    platinum.game_spread_total       every MLB game with its closing run line and total

The two platinum tables used to be built from the SBR feed by ``src.odds_join``. They keep their
old columns and types, with every opening-line column empty: this source has no opening line.
Before the first replacement the eight SBR odds tables are copied unchanged into the ``archive``
schema (see :func:`archive_sbr_odds`).

    python -m src.odds_api_close              fetch first-pitch times, then build
    python -m src.odds_api_close --no-fetch   build from the first-pitch times already in bronze

## Constants

### `logger`

```python
logger = get_logger(__name__, timestamped=True)
```

### `MAX_CLOSE_LEAD_MINUTES`

```python
MAX_CLOSE_LEAD_MINUTES: Final[float] = 30.0
```

Longest gap between a snapshot and the cutoff for the snapshot to count as a close.

The pull samples every 15 minutes, so a real close is at most about 15 minutes early. Games the
pull did not cover (the All-Star game, late postseason) have a last snapshot a day or more early.

### `FIRST_PITCH_EARLY_MINUTES`

```python
FIRST_PITCH_EARLY_MINUTES: Final[float] = 5.0
```

A first pitch this much before the scheduled time is not believed; the scheduled time is used.

### `MONEYLINE_OUTLIER`

```python
MONEYLINE_OUTLIER: Final[float] = 0.05
```

A book's no-vig home probability this far from the other books' median is not a real price.

### `TOTAL_OUTLIER_RUNS`

```python
TOTAL_OUTLIER_RUNS: Final[float] = 2.0
```

A book's total this far from the other books' median total is not a real line.

### `MIN_TOTAL`

```python
MIN_TOTAL: Final[float] = 5.0
```

Smallest total accepted. There is no largest: see the module docstring.

### `OVERROUND_TOLERANCE`

```python
OVERROUND_TOLERANCE: Final[float] = 1e-09
```

Float slack on the overround bounds, so a pair summing to exactly 1.00 is inside them.

### `BALANCE_TOLERANCE`

```python
BALANCE_TOLERANCE: Final[float] = 1e-09
```

Two tied lines whose prices are this close to equally far from even are equally far.

Medians such as 41/77 and 36/77 are the same distance from 0.5, but not as floats; without the
slack, rounding noise would choose between them instead of the lower line.

### `MATCH_SCHEDULE`

```python
MATCH_SCHEDULE: Final[str] = 'schedule'
```

``odds_match_conf`` of a game whose close came from an event matched to the MLB schedule.

### `CLOSE_SOURCE`

```python
CLOSE_SOURCE: Final[str] = 'odds_api'
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/odds_api_close.py', 'src/odds_api_match.py', 'src/odds_join.py', 'src/functions.py', 'src/teams.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.odds_api_close --no-fetch'
```

### `SBR_BUILDER`

```python
SBR_BUILDER: Final[str] = 'python -m src.odds_join'
```

### `FIRST_PITCH_TABLE`

```python
FIRST_PITCH_TABLE: Final[str] = 'bronze.mlb_first_pitch'
```

### `EVENT_GAMES_TABLE`

```python
EVENT_GAMES_TABLE: Final[str] = 'silver.odds_api_event_games'
```

### `GOLD_TABLE`

```python
GOLD_TABLE: Final[str] = 'gold.odds_api_close_by_game'
```

### `GAME_ODDS_TABLE`

```python
GAME_ODDS_TABLE: Final[str] = 'platinum.game_odds'
```

### `GAME_SPREAD_TOTAL_TABLE`

```python
GAME_SPREAD_TOTAL_TABLE: Final[str] = 'platinum.game_spread_total'
```

### `PLAYED_SQL`

```python
PLAYED_SQL: Final[str] = ', '.join((f"'{status}'" for status in sorted(PLAYED_STATUSES)))
```

The played statuses as a SQL list.

### `ROW_KEYS`

```python
ROW_KEYS: Final[list[str]] = ['game_pk', 'event_id', 'snapshot_ts', 'bookmaker_key']
```

One book row: a book's two-sided price for an event in one snapshot.

### `BOOK_KEYS`

```python
BOOK_KEYS: Final[list[str]] = ['game_pk', 'bookmaker_key']
```

### `Getter`

```python
Getter = Callable[..., requests.Response]
```

### `MONEYLINE`

```python
MONEYLINE: Final[Market] = Market(key='h2h', prices_table='silver.odds_api_h2h_prices', market_filter='TRUE', sides=('home', 'away'), line=None, prob='home_prob_novig', close_table='silver.odds_api_close_h2h')
```

### `SPREADS`

```python
SPREADS: Final[Market] = Market(key='spreads', prices_table='silver.odds_api_spread_total_prices', market_filter="p.market_key = 'spreads'", sides=('home', 'away'), line='home_spread', prob='home_cover_prob_novig', close_table='silver.odds_api_close_spreads')
```

### `TOTALS`

```python
TOTALS: Final[Market] = Market(key='totals', prices_table='silver.odds_api_spread_total_prices', market_filter="p.market_key = 'totals'", sides=('over', 'under'), line='total', prob='over_prob_novig', close_table='silver.odds_api_close_totals')
```

### `MARKETS`

```python
MARKETS: Final[tuple[Market, ...]] = (MONEYLINE, SPREADS, TOTALS)
```

### `FIRST_PITCH_BUILD`

```python
FIRST_PITCH_BUILD: Final[TableBuild] = TableBuild(table=FIRST_PITCH_TABLE, layer='bronze', sources=SOURCES, builder='python -m src.odds_api_close')
```

### `GOLD_BUILD`

```python
GOLD_BUILD: Final[TableBuild] = TableBuild(table=GOLD_TABLE, layer='gold', sources=SOURCES, depends_on=tuple((market.close_table for market in MARKETS)), builder=BUILDER_COMMAND)
```

### `GAME_ODDS_BUILD`

```python
GAME_ODDS_BUILD: Final[TableBuild] = TableBuild(table=GAME_ODDS_TABLE, layer='platinum', sources=SOURCES, depends_on=(GOLD_TABLE, 'silver.games'), builder=BUILDER_COMMAND)
```

### `GAME_SPREAD_TOTAL_BUILD`

```python
GAME_SPREAD_TOTAL_BUILD: Final[TableBuild] = TableBuild(table=GAME_SPREAD_TOTAL_TABLE, layer='platinum', sources=SOURCES, depends_on=(GOLD_TABLE, 'silver.games'), builder=BUILDER_COMMAND)
```

### `SPREAD_NAMES`

```python
SPREAD_NAMES: Final[dict[str, str]] = {'n_books': 'spread_n_books', 'line': 'spread_close_home_spread', 'n_books_at_line': 'spread_n_books_at_line', 'line_tied': 'spread_line_tied', 'prob': 'spread_close_home_cover_prob_novig', 'first_dec': 'spread_close_home_dec', 'second_dec': 'spread_close_away_dec'}
```

### `TOTAL_NAMES`

```python
TOTAL_NAMES: Final[dict[str, str]] = {'n_books': 'total_n_books', 'line': 'total_close_total', 'n_books_at_line': 'total_n_books_at_line', 'line_tied': 'total_line_tied', 'prob': 'total_close_over_prob_novig', 'first_dec': 'total_close_over_dec', 'second_dec': 'total_close_under_dec'}
```

### `MARKET_PREFIX`

```python
MARKET_PREFIX: Final[dict[str, str]] = {'h2h': 'h2h', 'spreads': 'spread', 'totals': 'total'}
```

### `GAME_COLUMNS_SQL`

```python
GAME_COLUMNS_SQL: Final[str] = '\n    CAST(g.gamePk AS INTEGER) AS gamePk, CAST(g.game_date AS TIMESTAMP) AS game_date,\n    CAST(g.local_date AS DATE) AS local_date, CAST(g.home_name AS VARCHAR) AS home_name,\n    CAST(g.away_name AS VARCHAR) AS away_name, CAST(g.home_score AS SMALLINT) AS home_score,\n    CAST(g.away_score AS SMALLINT) AS away_score, CAST(g.home_code AS VARCHAR) AS home_code,\n    CAST(g.away_code AS VARCHAR) AS away_code'
```

### `PLATINUM_FROM_SQL`

```python
PLATINUM_FROM_SQL: Final[str] = '\n    FROM mlb_games_frame g\n    LEFT JOIN close_by_game_frame c ON c.game_pk = g.gamePk\n    ORDER BY g.gamePk'
```

### `HAS_MONEYLINE`

```python
HAS_MONEYLINE: Final[str] = 'c.h2h_n_books > 0'
```

### `HAS_SPREAD`

```python
HAS_SPREAD: Final[str] = 'c.spread_n_books > 0'
```

### `HAS_TOTAL`

```python
HAS_TOTAL: Final[str] = 'c.total_n_books > 0'
```

### `GAME_ODDS_COLUMNS`

```python
GAME_ODDS_COLUMNS: Final[tuple[str, ...]] = (_when(HAS_MONEYLINE, 'c.h2h_commence_ts', 'TIMESTAMPTZ', 'start_utc'), _when(HAS_MONEYLINE, 'c.game_type', 'VARCHAR', 'game_type'), _when(HAS_MONEYLINE, 'c.h2h_n_books', 'DOUBLE', 'n_books'), _empty('open_home_prob'), _empty('open_home_prob_novig'), _when(HAS_MONEYLINE, 'c.close_home_prob', 'DOUBLE', 'close_home_prob'), _when(HAS_MONEYLINE, 'c.close_home_prob_novig', 'DOUBLE', 'close_home_prob_novig'), _when(HAS_MONEYLINE, 'c.close_home_dec', 'DOUBLE', 'close_home_dec'), _when(HAS_MONEYLINE, 'c.close_away_dec', 'DOUBLE', 'close_away_dec'), _label(HAS_MONEYLINE, 'odds_match_conf'), _when(HAS_MONEYLINE, 'c.h2h_close_ts', 'TIMESTAMPTZ', 'close_ts'), _when(HAS_MONEYLINE, 'c.first_pitch_ts', 'TIMESTAMPTZ', 'first_pitch_utc'), _when(HAS_MONEYLINE, 'c.cutoff_ts', 'TIMESTAMPTZ', 'close_cutoff_utc'), _when(HAS_MONEYLINE, 'c.h2h_lead_minutes', 'DOUBLE', 'close_lead_minutes'), _when(HAS_MONEYLINE, f"'{CLOSE_SOURCE}'", 'VARCHAR', 'close_source'), _when(HAS_MONEYLINE, 'c.first_pitch_suspect', 'BOOLEAN', 'first_pitch_suspect'))
```

The old 10 odds columns of ``platinum.game_odds`` in their old order, then the new ones.

### `HAS_EITHER`

```python
HAS_EITHER: Final[str] = f'({HAS_SPREAD} OR {HAS_TOTAL})'
```

### `GAME_SPREAD_TOTAL_COLUMNS`

```python
GAME_SPREAD_TOTAL_COLUMNS: Final[tuple[str, ...]] = (*_line_market_columns(HAS_SPREAD, 'spread', 'home_spread', 'home_cover_prob_novig', ('home_dec', 'away_dec')), *_line_market_columns(HAS_TOTAL, 'total', 'total', 'over_prob_novig', ('over_dec', 'under_dec')), _when(HAS_SPREAD, 'c.spread_line_tied', 'BOOLEAN', 'spread_line_tied'), _when(HAS_TOTAL, 'c.total_line_tied', 'BOOLEAN', 'total_line_tied'), _when(HAS_SPREAD, 'c.spread_close_ts', 'TIMESTAMPTZ', 'spread_close_ts'), _when(HAS_TOTAL, 'c.total_close_ts', 'TIMESTAMPTZ', 'total_close_ts'), _when(HAS_EITHER, 'c.first_pitch_ts', 'TIMESTAMPTZ', 'first_pitch_utc'), _when(HAS_EITHER, 'c.cutoff_ts', 'TIMESTAMPTZ', 'close_cutoff_utc'), _when(HAS_SPREAD, 'c.spread_lead_minutes', 'DOUBLE', 'spread_close_lead_minutes'), _when(HAS_TOTAL, 'c.total_lead_minutes', 'DOUBLE', 'total_close_lead_minutes'), _when(HAS_EITHER, f"'{CLOSE_SOURCE}'", 'VARCHAR', 'close_source'), _when(HAS_EITHER, 'c.first_pitch_suspect', 'BOOLEAN', 'first_pitch_suspect'))
```

The old 20 market columns of ``platinum.game_spread_total`` in their old order, then new ones.

### `GAME_ODDS_SQL`

```python
GAME_ODDS_SQL: Final[str] = _platinum_sql(GAME_ODDS_COLUMNS)
```

### `GAME_SPREAD_TOTAL_SQL`

```python
GAME_SPREAD_TOTAL_SQL: Final[str] = _platinum_sql(GAME_SPREAD_TOTAL_COLUMNS)
```

### `MIN_CLOSE_COVERAGE`

```python
MIN_CLOSE_COVERAGE: Final[float] = 0.99
```

Share of the MLB games with a matched event that must end with a close, for each market.

Every such game has one today. A build that lost a season (an incomplete schedule fetch, a price
table loaded from part of a file) falls far below this, and then nothing is replaced.

### `CLOSE_HEAD`

```python
CLOSE_HEAD: Final[tuple[str, ...]] = ('game_pk', 'event_id', 'event_role', 'bookmaker_key', 'close_ts', 'game_close_ts', 'requested_ts', 'commence_ts', 'market_last_update', 'scheduled_ts', 'cutoff_ts', 'lead_minutes', 'after_scheduled', 'at_game_close', 'fallback')
```

Columns every per-book close table starts with.

### `CLOSE_MARKET_COLUMNS`

```python
CLOSE_MARKET_COLUMNS: Final[dict[str, tuple[str, ...]]] = {'h2h': ('home_price', 'away_price', 'home_prob', 'home_prob_novig', 'overround', 'home_dec', 'away_dec'), 'spreads': ('home_spread', 'home_price', 'away_price', 'home_cover_prob_novig', 'overround', 'home_dec', 'away_dec'), 'totals': ('total', 'over_price', 'under_price', 'over_prob_novig', 'overround', 'over_dec', 'under_dec', 'line_disagrees')}
```

### `CLOSE_TAIL`

```python
CLOSE_TAIL: Final[tuple[str, ...]] = ('invalid', 'outlier', 'usable')
```

### `ARCHIVE_SCHEMA`

```python
ARCHIVE_SCHEMA: Final[str] = 'archive'
```

### `ARCHIVE_MANIFEST`

```python
ARCHIVE_MANIFEST: Final[str] = 'archive.manifest'
```

### `ARCHIVE_TABLES`

```python
ARCHIVE_TABLES: Final[dict[str, str]] = {'silver.odds_book_lines': 'archive.silver_odds_book_lines', 'gold.odds_by_game': 'archive.gold_odds_by_game', 'platinum.game_odds': 'archive.platinum_game_odds', 'silver.odds_spread_lines': 'archive.silver_odds_spread_lines', 'gold.odds_spread_by_game': 'archive.gold_odds_spread_by_game', 'silver.odds_total_lines': 'archive.silver_odds_total_lines', 'gold.odds_total_by_game': 'archive.gold_odds_total_by_game', 'platinum.game_spread_total': 'archive.platinum_game_spread_total'}
```

Each SBR odds table and the frozen copy of it. The copies are never rebuilt.

### `SBR_ONLY_COLUMN`

```python
SBR_ONLY_COLUMN: Final[dict[str, str]] = {'platinum.game_odds': 'open_home_prob_novig', 'platinum.game_spread_total': 'total_open_total'}
```

A column only SBR data fills (an opening line), checked before a platinum table is archived.

### `MANIFEST_COLUMNS`

```python
MANIFEST_COLUMNS: Final[tuple[str, ...]] = ('archive_table', 'source_table', 'rows', 'row_hash', 'columns', 'source_builder', 'source_built_at', 'archived_at', 'duckdb_version')
```

### `MANIFEST_FILE`

```python
MANIFEST_FILE: Final[str] = 'manifest.json'
```

## Classes

### `ArchiveError`

The SBR odds tables could not be archived safely, so nothing was replaced.

*Bases:* `RuntimeError`

### `Market`

How one market is read from the price tables and named in the close tables.

**Fields:**

- `key: str`
- `prices_table: str`
- `market_filter: str` — SQL condition selecting this market's rows of ``prices_table``.
- `sides: tuple[str, str]` — The two outcomes, first then second: home and away, or over and under.
- `line: str | None` — Column holding the line: the home run line, the total, or None for the moneyline.
- `prob: str` — Column holding the first side's no-vig probability.
- `close_table: str`

#### `price_columns`

```python
def price_columns(self) -> tuple[str, str]
```

The two price columns, such as ``home_price`` and ``away_price``.

#### `decimal_columns`

```python
def decimal_columns(self) -> tuple[str, str]
```

The two decimal-odds columns, such as ``home_dec`` and ``away_dec``.

### `CloseSummary`

Counts a reader needs after a build.

**Fields:**

- `games: int`
- `games_with_close: dict[str, int]`
- `book_rows: dict[str, int]`
- `usable_rows: dict[str, int]`
- `fallback_rows: dict[str, int]`
- `outlier_rows: dict[str, int]`
- `suspect_first_pitch_games: list[int]`
- `non_primary_closes: list[int]`
- `mlb_games_with_close: dict[str, int]`
- `archived_now: list[str]`

## Functions

### `close_build`

```python
def close_build(market: Market) -> TableBuild
```

The build record of one market's per-book close table.

### `parse_first_pitch`

```python
def parse_first_pitch(payload: dict[str, Any]) -> list[dict[str, object]]
```

The scheduled instances in one hydrated schedule response, with their first pitch.

The park-local date is derived as ``src.odds_api_match.parse_schedule`` derives it, so an
instance here is the same instance the matcher used.

### `fetch_first_pitch`

```python
def fetch_first_pitch(get: Getter=requests.get) -> pd.DataFrame
```

Scheduled time and first pitch of every game the project covers, one request per year.

Raises:
    ValueError: If a year comes back with no games, which means the response was incomplete.

### `write_first_pitch`

```python
def write_first_pitch(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> None
```

Store the first-pitch reference in bronze.

Raises:
    ValueError: If ``frame`` has fewer played games than the stored table. A played game
        stays played, so fewer means the fetch came back incomplete.

### `team_key`

```python
def team_key(name: object) -> str | None
```

The franchise code of a team name, or the name the schedule uses for an All-Star side.

### `game_cutoffs`

```python
def game_cutoffs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

One row per played game: its cutoff, and the MLB home and away teams.

A game listed on two dates (a suspended game finished later) carries its original first
pitch on both, so the earliest scheduled time and first pitch are the game's own.

### `candidate_outcomes`

```python
def candidate_outcomes(connection: duckdb.DuckDBPyConnection, market: Market, cutoffs: pd.DataFrame) -> pd.DataFrame
```

Outcome rows taken before each game's cutoff, one per (event, snapshot, book, outcome).

Only the rows a close can come from are returned: each book's latest row, and every row
within the lead limit (where a fallback is looked for).

### `pair_outcomes`

```python
def pair_outcomes(outcomes: pd.DataFrame, cutoffs: pd.DataFrame, market: Market) -> tuple[pd.DataFrame, dict[str, int]]
```

One book row per (event, snapshot, book) holding both sides; and the pairing problems.

Moneyline and run-line outcomes are assigned to home and away by comparing the outcome's
team with the MLB home team, so a feed that lists the teams the other way round still comes
out right. The problems are counted separately, so one cannot hide another: outcomes that
are neither side, book rows with only one side, and book rows listed more than once. Each
must be zero for the build to go on.

### `add_prices_and_validity`

```python
def add_prices_and_validity(book_rows: pd.DataFrame, market: Market) -> pd.DataFrame
```

Add the derived price columns, the line columns and ``invalid`` to the book rows.

### `choose_events`

```python
def choose_events(book_rows: pd.DataFrame) -> pd.DataFrame
```

The event that supplies each game's close: game_pk, event_id, role, game_close_ts.

The primary event with the latest snapshot wins when that snapshot is within the lead limit.
Otherwise the game's event with the latest snapshot wins, whatever its role.

### `book_closes`

```python
def book_closes(book_rows: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame
```

Each book's close within the chosen event: its latest row, or a valid fallback.

The fallback is the book's last valid row within the lead limit, used when its latest row is
not a valid price.

### `flag_usable`

```python
def flag_usable(closes: pd.DataFrame, cutoffs: pd.DataFrame, market: Market) -> pd.DataFrame
```

Add ``after_scheduled``, ``outlier`` and ``usable`` to the per-book closes.

### `market_closes`

```python
def market_closes(connection: duckdb.DuckDBPyConnection, market: Market, cutoffs: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]
```

One market's per-book closes, and the pairing problems (see :func:`pair_outcomes`).

### `moneyline_consensus`

```python
def moneyline_consensus(closes: pd.DataFrame) -> pd.DataFrame
```

Median consensus over the usable moneyline closes, one row per game with a usable book.

### `line_consensus`

```python
def line_consensus(closes: pd.DataFrame, market: Market, names: dict[str, str]) -> pd.DataFrame
```

Consensus line and price over the usable closes, one row per game with a usable book.

``names`` maps the keys of :func:`_line_row` to the output columns.

### `close_by_game`

```python
def close_by_game(closes: dict[str, pd.DataFrame], cutoffs: pd.DataFrame) -> pd.DataFrame
```

One row per game with a candidate row in any market: its cutoff and all three consensuses.

### `coverage_rule`

```python
def coverage_rule(connection: duckdb.DuckDBPyConnection, stage: str, label: str, name: str) -> QualityRule
```

Of the MLB games with a primary event, :data:`MIN_CLOSE_COVERAGE` must have a close.

### `not_fewer_rule`

```python
def not_fewer_rule(connection: duckdb.DuckDBPyConnection, stage: str, table: str, label: str, name: str, allow_fewer: bool) -> QualityRule
```

A rebuild must not lose closes the table already has, unless that is allowed.

Only an Odds API table (one with ``close_source``) is compared; the first replacement of an
SBR table is not, because the two sources cover different seasons.

### `game_odds_rules`

```python
def game_odds_rules(connection: duckdb.DuckDBPyConnection, stage: str, max_books: int, allow_fewer: bool=False) -> list[QualityRule]
```

The gates the staged ``platinum.game_odds`` must pass before it replaces the table.

### `game_spread_total_rules`

```python
def game_spread_total_rules(connection: duckdb.DuckDBPyConnection, stage: str, max_books: dict[str, int], allow_fewer: bool=False) -> list[QualityRule]
```

The gates the staged ``platinum.game_spread_total`` must pass before it replaces the table.

### `close_table_rules`

```python
def close_table_rules(connection: duckdb.DuckDBPyConnection, stage: str, market: Market, problems: dict[str, int]) -> list[QualityRule]
```

The gates a staged per-book close table must pass.

``problems`` are the pairing counts from :func:`pair_outcomes`; each must be zero.

### `close_table_frame`

```python
def close_table_frame(closes: pd.DataFrame, market: Market) -> pd.DataFrame
```

The per-book closes of one market in the column order its table uses.

### `write_close_tables`

```python
def write_close_tables(connection: duckdb.DuckDBPyConnection, closes: dict[str, pd.DataFrame], problems: dict[str, dict[str, int]], by_game: pd.DataFrame, allow_fewer_closes: bool=False) -> None
```

Stage every table, run every gate, then replace all six tables in one transaction.

A failed gate replaces nothing. A failure during the replacement rolls every table back, so
the two platinum tables can never come from different sources.

### `default_archive_dir`

```python
def default_archive_dir() -> Path
```

Where the archive is also kept as files, so it survives a rebuilt warehouse.

### `table_fingerprint`

```python
def table_fingerprint(connection: duckdb.DuckDBPyConnection, table: str) -> tuple[int, str, str]
```

Row count, an order-independent hash of every row, and the column names with their types.

### `export_archive`

```python
def export_archive(connection: duckdb.DuckDBPyConnection, directory: Path) -> list[str]
```

Write each archive table that has no file yet to ``directory``, and the manifest beside it.

The archive otherwise exists only inside the warehouse file. Existing files are left alone.
Returns the files written now.

### `restore_archive`

```python
def restore_archive(connection: duckdb.DuckDBPyConnection, directory: Path) -> list[str]
```

Rebuild archive tables missing from the warehouse from the files in ``directory``.

Used after the warehouse file was rebuilt. Each restored table must match what the file
manifest recorded. Returns the tables restored now.

Raises:
    ArchiveError: If a listed file is missing or a restored table differs from its record.

### `archive_sbr_odds`

```python
def archive_sbr_odds(connection: duckdb.DuckDBPyConnection, directory: Path | None=None) -> list[str]
```

Copy each SBR odds table into ``archive`` unchanged, once. Returns the tables copied now.

An archive table that already exists is never rewritten; on every run it is checked against
its manifest row, so a changed archive stops the build. A table is copied only while it
still holds SBR data, so the Odds API tables can never be archived as SBR. Each copy and its
manifest row are written in one transaction and the copy is checked against its source by
row count, row hash and column types. The archive tables carry no build record: they are
not rebuilt and do not appear in the freshness report.

With ``directory``, archive tables missing from the warehouse are first restored from the
files there, and afterwards every archive table is also kept there as a file.

A source table that does not exist and was never archived is skipped: on a rebuilt warehouse
``src.odds_join`` no longer creates the platinum tables, so there is nothing to protect.

Raises:
    ArchiveError: If a table cannot be archived safely, or an archive table no longer
        matches its manifest row. Nothing is replaced in that case.

### `run`

```python
def run(connection: duckdb.DuckDBPyConnection, first_pitch: pd.DataFrame | None=None, *, archive_dir: Path | None=None, allow_fewer_closes: bool=False) -> CloseSummary
```

Archive the SBR tables if needed, then build every closing-line table.

With ``first_pitch`` None, the first-pitch times already in bronze are used. With
``archive_dir``, the archive is also restored from and kept in that folder. A build that
would leave fewer games with a close than the tables have now stops at a gate unless
``allow_fewer_closes`` is set.

Raises:
    ValueError: If ``first_pitch`` is None and bronze has no first-pitch table yet.
    ArchiveError: If the SBR tables cannot be archived safely.
    DataQualityError: If a staged table fails a gate. Nothing is replaced then.

### `main`

```python
def main(argv: Sequence[str] | None=None) -> int
```

Command-line entry point.
