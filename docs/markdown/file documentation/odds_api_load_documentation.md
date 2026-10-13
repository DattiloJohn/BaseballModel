# `src.odds_api_load`

## Purpose

Load the raw Odds API pull into the warehouse.

Reads a JSON Lines file written by src.odds_api_pull (one line per 15-minute instant) and
rebuilds three tables for that file's markets. Each table is rebuilt from the file on every run.

Moneyline (``--markets h2h``, the default):

    bronze.odds_api_snapshots     one row per instant; the snapshot JSON is kept as text
    silver.odds_api_events        one row per event listing, including listings with no prices
    silver.odds_api_h2h_prices    one row per (instant, event, bookmaker, outcome)

Spreads and totals (``--markets spreads,totals``) go to their own tables, so that load never
rewrites the moneyline tables:

    bronze.odds_api_spread_total_snapshots
    silver.odds_api_spread_total_events
    silver.odds_api_spread_total_prices   one row per (instant, event, bookmaker, market, outcome).
                                          point is the run line for spreads and the line for totals.
                                          totals_line_disagrees is true on both rows of a total
                                          whose Over and Under differ in line. Those rows are kept.

The feed sometimes lists one event twice in the same snapshot, with different bookmaker
last_update times and occasionally different prices. Both copies are kept, numbered by
copy_no (0 for the first listed, 1 for the second), with copies_in_snapshot giving the count.
Choosing between copies is left to the close logic, not made here.

Snapshots after an event's commence_time are in-play. They are kept, not dropped. Each price
row carries commence_ts, the bookmaker's last_update and the market's last_update, so the close
can be chosen later: the last snapshot before commence_ts, priced by a market whose last_update
is no later than that snapshot.

    python -m src.odds_api_load [--markets h2h|spreads,totals] [--in PATH]

## Constants

### `logger`

```python
logger = get_logger(__name__, timestamped=True)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/odds_api_load.py', 'src/odds_api_pull.py')
```

### `BATCH_INSTANTS`

```python
BATCH_INSTANTS: Final[int] = 500
```

Instants read per batch; each batch is written to the staging tables in one insert.

### `MONEYLINE`

```python
MONEYLINE: Final[tuple[str, ...]] = ('h2h',)
```

### `SPREADS_AND_TOTALS`

```python
SPREADS_AND_TOTALS: Final[tuple[str, ...]] = ('spreads', 'totals')
```

### `SILVER_COLUMNS`

```python
SILVER_COLUMNS: Final[tuple[str, ...]] = ('requested_ts', 'snapshot_ts', 'event_id', 'copy_no', 'copies_in_snapshot', 'sport_key', 'commence_ts', 'home_team', 'away_team', 'bookmaker_key', 'bookmaker_last_update', 'market_last_update', 'outcome_side', 'outcome_name', 'price')
```

The moneyline price table's columns, in order.

### `STAGED_COLUMNS`

```python
STAGED_COLUMNS: Final[tuple[str, ...]] = (*SILVER_COLUMNS, 'market_key', 'point')
```

Every price column as staged. The spreads and totals table keeps all of them.

### `PAIR_PARTITION`

```python
PAIR_PARTITION: Final[str] = 'PARTITION BY requested_ts, event_id, copy_no, bookmaker_key, market_key'
```

### `LINE_FLAG_SQL`

```python
LINE_FLAG_SQL: Final[str] = f"(market_key = 'totals' AND min(point) OVER ({PAIR_PARTITION}) <> max(point) OVER ({PAIR_PARTITION}))"
```

True on both rows of a total whose two sides carry different lines.

### `SPREAD_TOTAL_SELECT`

```python
SPREAD_TOTAL_SELECT: Final[str] = f'{', '.join(STAGED_COLUMNS)}, {LINE_FLAG_SQL} AS totals_line_disagrees'
```

### `TARGETS`

```python
TARGETS: Final[dict[tuple[str, ...], Targets]] = {MONEYLINE: Targets(bronze='bronze.odds_api_snapshots', events='silver.odds_api_events', prices='silver.odds_api_h2h_prices', price_select=', '.join(SILVER_COLUMNS), builder='python -m src.odds_api_load'), SPREADS_AND_TOTALS: Targets(bronze='bronze.odds_api_spread_total_snapshots', events='silver.odds_api_spread_total_events', prices='silver.odds_api_spread_total_prices', price_select=SPREAD_TOTAL_SELECT, builder='python -m src.odds_api_load --markets spreads,totals')}
```

### `BRONZE_COLUMNS`

```python
BRONZE_COLUMNS: Final[tuple[str, ...]] = ('requested_ts', 'snapshot_ts', 'previous_ts', 'next_ts', 'credits_remaining', 'n_events', 'snapshot')
```

### `INTEGER_COLUMNS`

```python
INTEGER_COLUMNS: Final[dict[str, tuple[str, ...]]] = {'bronze': ('credits_remaining', 'n_events'), 'silver': ('price', 'copy_no', 'copies_in_snapshot'), 'events': ('copy_no', 'copies_in_snapshot', 'n_bookmakers')}
```

### `FLOAT_COLUMNS`

```python
FLOAT_COLUMNS: Final[dict[str, tuple[str, ...]]] = {'silver': ('point',)}
```

### `TIMESTAMP_COLUMNS`

```python
TIMESTAMP_COLUMNS: Final[dict[str, tuple[str, ...]]] = {'bronze': ('requested_ts', 'snapshot_ts', 'previous_ts', 'next_ts'), 'silver': ('requested_ts', 'snapshot_ts', 'commence_ts', 'bookmaker_last_update', 'market_last_update'), 'events': ('requested_ts', 'commence_ts')}
```

### `BRONZE_DDL`

```python
BRONZE_DDL: Final[str] = '\nCREATE OR REPLACE TABLE _stage_bronze (\n    requested_ts TIMESTAMPTZ, snapshot_ts TIMESTAMPTZ, previous_ts TIMESTAMPTZ,\n    next_ts TIMESTAMPTZ, credits_remaining INTEGER, n_events INTEGER, snapshot VARCHAR\n)\n'
```

### `SILVER_DDL`

```python
SILVER_DDL: Final[str] = '\nCREATE OR REPLACE TABLE _stage_silver (\n    requested_ts TIMESTAMPTZ, snapshot_ts TIMESTAMPTZ, event_id VARCHAR, copy_no INTEGER,\n    copies_in_snapshot INTEGER, sport_key VARCHAR,\n    commence_ts TIMESTAMPTZ, home_team VARCHAR, away_team VARCHAR, bookmaker_key VARCHAR,\n    bookmaker_last_update TIMESTAMPTZ, market_last_update TIMESTAMPTZ, outcome_side VARCHAR,\n    outcome_name VARCHAR, price INTEGER, market_key VARCHAR, point DOUBLE\n)\n'
```

### `EVENT_COLUMNS`

```python
EVENT_COLUMNS: Final[tuple[str, ...]] = ('requested_ts', 'event_id', 'copy_no', 'copies_in_snapshot', 'sport_key', 'commence_ts', 'home_team', 'away_team', 'n_bookmakers')
```

### `EVENT_DDL`

```python
EVENT_DDL: Final[str] = '\nCREATE OR REPLACE TABLE _stage_events (\n    requested_ts TIMESTAMPTZ, event_id VARCHAR, copy_no INTEGER, copies_in_snapshot INTEGER,\n    sport_key VARCHAR, commence_ts TIMESTAMPTZ, home_team VARCHAR, away_team VARCHAR,\n    n_bookmakers INTEGER\n)\n'
```

### `WARNING_CHECKS`

```python
WARNING_CHECKS: Final[dict[str, str]] = {'totals with different lines on the two sides': "\n        SELECT count(*) FROM (\n            SELECT 1 FROM _stage_silver WHERE market_key = 'totals'\n            GROUP BY requested_ts, event_id, copy_no, bookmaker_key\n            HAVING count(DISTINCT point) <> 1\n        )"}
```

Groups kept as loaded and reported, not refused. Each is flagged in the price table.

## Classes

### `Targets`

The three tables one set of markets is loaded into, and the price columns they keep.

**Fields:**

- `bronze: str`
- `events: str`
- `prices: str`
- `price_select: str`
- `builder: str`

### `Builds`

Build records for the three tables of one load.

*Bases:* `NamedTuple`

**Fields:**

- `bronze: TableBuild`
- `prices: TableBuild`
- `events: TableBuild`

### `LoadSummary`

Row counts and checks from one load.

**Fields:**

- `instants: int`
- `event_listings: int`
- `events: int`
- `price_rows: int`
- `bookmakers: int`
- `first_instant: str`
- `last_instant: str`

## Functions

### `targets_for`

```python
def targets_for(markets: Sequence[str]) -> Targets
```

The tables for a market set. Only the two sets the pull writes have tables.

### `builds_for`

```python
def builds_for(targets: Targets) -> Builds
```

Build records for the three tables. Each is rebuilt from the file on every run.

### `read_records`

```python
def read_records(path: Path) -> Iterator[dict[str, Any]]
```

Each complete JSON line of the pull file, in file order.

### `bronze_row`

```python
def bronze_row(record: dict[str, Any]) -> dict[str, object]
```

One instant as a bronze row: its timestamps, credits and the snapshot as text.

### `silver_rows`

```python
def silver_rows(record: dict[str, Any], markets: Sequence[str]=MONEYLINE) -> list[dict[str, object]]
```

Every outcome price in one instant, with its event, bookmaker and market timestamps.

Raises:
    ValueError: If a market is not one of ``markets`` or does not have two outcomes, or an
        outcome does not name a team (or Over/Under for totals).

### `event_rows`

```python
def event_rows(record: dict[str, Any]) -> list[dict[str, object]]
```

One row per event listing in an instant, including listings with no bookmaker prices.

### `load_file`

```python
def load_file(path: Path, connection: duckdb.DuckDBPyConnection, markets: Sequence[str]=MONEYLINE) -> LoadSummary
```

Read the pull file and rebuild the three tables for ``markets`` from it.

### `default_input`

```python
def default_input(markets: Sequence[str]) -> Path
```

The pull's default output file for a market set.

### `main`

```python
def main(argv: Sequence[str] | None=None) -> int
```

Command-line entry point.
