# `src.odds_api.pull`

## Purpose

Pull historical odds from The Odds API for the books in our feed.

For every MLB game day since ``--start``, requests the snapshot at each 15-minute instant of
the New York day. A historical request returns the snapshot at or before the instant, so the
grid samples the market every quarter hour.

Markets: ``--markets`` picks moneyline (h2h, the default), spreads (run line), totals, or any
combination. Spreads and totals requested together come back from the same snapshot, so one
request per instant covers both.

Credits: a historical request costs 10 per region per market requested. The bookmaker filter
counts every 10 bookmakers as one region, so the default seven books cost 10 credits a request
for moneyline and 20 for spreads and totals together.

The default books are the seven in our SBR feed that have a US key in The Odds API. bet365
has no US key (only Bet365 AU), so it is left out. Pass ``--books`` to change the list.

Set the key in your terminal, never in a file:

    export ODDS_API_KEY=...
    python -m src.odds_api.pull --dry-run
    python -m src.odds_api.pull --max-requests 2
    python -m src.odds_api.pull
    python -m src.odds_api.pull --markets spreads,totals

Output is JSON Lines under ``data/raw/odds_api/`` (gitignored), one line per instant. The file
name follows the markets: ``h2h_moneyline_since_2024.jsonl`` or ``spreads_totals_since_2024.jsonl``.
A rerun skips instants already in the file, so an interrupted pull resumes where it stopped.

## Constants

### `logger`

```python
logger = get_logger(__name__, timestamped=True)
```

### `API_ROOT`

```python
API_ROOT: Final[str] = 'https://api.the-odds-api.com/v4'
```

### `SCHEDULE_URL`

```python
SCHEDULE_URL: Final[str] = 'https://statsapi.mlb.com/api/v1/schedule'
```

### `SPORT`

```python
SPORT: Final[str] = 'baseball_mlb'
```

### `ALL_MARKETS`

```python
ALL_MARKETS: Final[tuple[str, ...]] = ('h2h', 'spreads', 'totals')
```

Market keys the pull accepts, in the order they appear in file names.

### `DEFAULT_MARKETS`

```python
DEFAULT_MARKETS: Final[tuple[str, ...]] = ('h2h',)
```

### `MARKET_FILE_LABEL`

```python
MARKET_FILE_LABEL: Final[dict[str, str]] = {'h2h': 'h2h_moneyline', 'spreads': 'spreads', 'totals': 'totals'}
```

### `REGION`

```python
REGION: Final[str] = 'us'
```

### `GAME_TYPES`

```python
GAME_TYPES: Final[frozenset[str]] = frozenset({'R', 'F', 'D', 'L', 'W'})
```

Regular season and postseason. Spring training (S) and exhibitions are left out.

### `PARK_TIME`

```python
PARK_TIME: Final[ZoneInfo] = ZoneInfo('America/New_York')
```

### `SLOT`

```python
SLOT: Final[dt.timedelta] = dt.timedelta(minutes=15)
```

### `CREDITS_PER_MARKET_REGION`

```python
CREDITS_PER_MARKET_REGION: Final[int] = 10
```

### `BOOKS_PER_REGION`

```python
BOOKS_PER_REGION: Final[int] = 10
```

### `MAX_ATTEMPTS`

```python
MAX_ATTEMPTS: Final[int] = 5
```

### `REQUEST_TIMEOUT_SECONDS`

```python
REQUEST_TIMEOUT_SECONDS: Final[int] = 60
```

### `IN_FLIGHT_PER_WORKER`

```python
IN_FLIGHT_PER_WORKER: Final[int] = 2
```

Requests queued per worker. A fatal error or a low reserve stops new requests, so at most
this many are left running and billed after the stop.

### `BLOCK_BYTES`

```python
BLOCK_BYTES: Final[int] = 1 << 16
```

Read size when searching a file backwards for its last newline.

### `DEFAULT_START`

```python
DEFAULT_START: Final[dt.date] = dt.date(2024, 1, 1)
```

### `DEFAULT_END`

```python
DEFAULT_END: Final[dt.date] = dt.date(2026, 9, 30)
```

### `DEFAULT_BOOKS`

```python
DEFAULT_BOOKS: Final[tuple[str, ...]] = ('draftkings', 'fanduel', 'betmgm', 'williamhill_us', 'betrivers', 'fanatics', 'hardrockbet')
```

DraftKings, FanDuel, BetMGM, Caesars (williamhill_us), BetRivers, Fanatics and Hard Rock.

Hard Rock is in the ``us2`` region; a bookmaker list may mix regions.

### `RECORD_START`

```python
RECORD_START: Final[re.Pattern[str]] = re.compile('^\\{"requested": "([^"]+)"')
```

Start of one output line; used to read the completed instants cheaply.

### `Getter`

```python
Getter = Callable[..., requests.Response]
```

### `Snapshot`

```python
Snapshot = tuple[dict[str, object], str | None]
```

The response body and the remaining-credits header of one historical request.

## Classes

### `OddsApiError`

A request the pull cannot recover from. Messages never contain the API key.

*Bases:* `RuntimeError`

## Functions

### `iso_utc`

```python
def iso_utc(instant: dt.datetime) -> str
```

ISO 8601 UTC text, as the ``date`` parameter expects.

### `day_instants`

```python
def day_instants(day: dt.date) -> list[dt.datetime]
```

Every 15-minute instant from New York midnight to the next New York midnight.

The count is 96 on an ordinary day, 92 on the spring-forward day and 100 on fall-back.

### `request_plan`

```python
def request_plan(dates: Iterable[dt.date]) -> list[dt.datetime]
```

Sorted, de-duplicated instants for every date.

### `game_dates`

```python
def game_dates(start: dt.date, end: dt.date, get: Getter) -> list[dt.date]
```

Dates with at least one regular-season or postseason game, from the MLB Stats API.

The schedule is requested one calendar year at a time to keep each response small.

### `books_regions`

```python
def books_regions(books: Sequence[str]) -> int
```

Region equivalents the bookmaker list is billed as: one per 10 books, at least one.

### `credits_per_request`

```python
def credits_per_request(books: Sequence[str], markets: Sequence[str]=DEFAULT_MARKETS) -> int
```

Credits one historical request costs: 10 x markets x region equivalents.

### `parse_markets`

```python
def parse_markets(text: str) -> tuple[str, ...]
```

Market keys from a comma-separated list, in ``ALL_MARKETS`` order, without repeats.

### `default_output_name`

```python
def default_output_name(markets: Sequence[str]) -> str
```

File name for a pull, such as ``spreads_totals_since_2024.jsonl``.

### `completed_records`

```python
def completed_records(path: Path, record_start: re.Pattern[str] = RECORD_START) -> set[str]
```

What the requests already written are known by: the text ``record_start`` captures. A line
counts only if it is a complete record, ended by its newline.

### `drop_partial_last_line`

```python
def drop_partial_last_line(path: Path) -> int
```

Cut the unfinished last line a killed run can leave behind. Returns the bytes removed.

Every complete record ends in a newline, so bytes after the last newline are a fragment.
Cutting them lets the next append start on a line of its own.

### `redact`

```python
def redact(text: str, api_key: str) -> str
```

Remove the key from any text that might be logged or raised.

### `fetch_snapshot`

```python
def fetch_snapshot(get: Getter, api_key: str, instant: dt.datetime, books: Sequence[str], markets: Sequence[str]=DEFAULT_MARKETS) -> Snapshot
```

One historical request. Returns the body and the remaining-credits header.

Retries 429, 5xx and network errors with a growing pause. Any other error raises at once,
and so does a 200 whose body is not a snapshot, so no error text is stored as data.

### `run_pull`

```python
def run_pull(*, dates: Sequence[dt.date], books: Sequence[str], markets: Sequence[str]=DEFAULT_MARKETS, out: Path, api_key: str, get: Getter, workers: int, reserve: int, max_requests: int) -> int
```

Fetch every pending instant and append it to ``out``. Returns a process exit code.

### `parse_args`

```python
def parse_args(argv: Sequence[str] | None) -> argparse.Namespace
```

Command-line options; ``argv=None`` reads ``sys.argv``.

### `output_path`

```python
def output_path(args: argparse.Namespace) -> Path
```

The ``--out`` file, or the default file for the chosen markets.

### `main`

```python
def main(argv: Sequence[str] | None=None) -> int
```

Command-line entry point.
