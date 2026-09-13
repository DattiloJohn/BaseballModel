# `src.player_xwalk`

## Purpose

Canonical player-identity crosswalk — the single source of truth for player ids.

The player analog of ``teams.py``. Three id namespaces meet in this project:

===============  ============================  ==================================
namespace        example                       used by
===============  ============================  ==================================
MLBAM id         ``545361`` (int)              Statcast (``batter``/``pitcher``),
                                               MLB Stats API (``personId``)
Retrosheet id    ``troum001``                  Retrosheet lineups and events
FanGraphs id     ``10155``                     FanGraphs (optional)
===============  ============================  ==================================

MLBAM is the key every downstream table joins on; a Retrosheet ``player_id`` joins to
nothing until it passes through here. The Chadwick Bureau register (the public
crosswalk ``pybaseball.chadwick_register`` wraps) is ingested once into
``bronze.chadwick_register`` and conformed to ``silver.player_xwalk``, keyed and
uniqueness-enforced on ``mlbam_id``.

Chadwick carries no handedness; ``bats``/``throws`` come from Statcast downstream.

CLI
---
    python -m src.player_xwalk            # ingest bronze (if absent) + build silver.player_xwalk
    python -m src.player_xwalk --refresh  # re-download the register (weekly cadence)
    python -m src.player_xwalk --check    # uniqueness and coverage report, no writes

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/player_xwalk.py',)
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.player_xwalk'
```

### `CHADWICK_REGISTER`

```python
CHADWICK_REGISTER: Final[ChadwickRegisterSource] = ChadwickRegisterSource()
```

### `XWALK_COLUMNS`

```python
XWALK_COLUMNS: Final[dict[str, str]] = {'key_mlbam': 'mlbam_id', 'key_retro': 'retro_id', 'key_fangraphs': 'fangraphs_id', 'key_bbref': 'bbref_id', 'name_first': 'name_first', 'name_last': 'name_last', 'birth_year': 'birth_year', 'mlb_played_first': 'mlb_first_year', 'mlb_played_last': 'mlb_last_year'}
```

Register column -> conformed silver column; the order defines ``silver.player_xwalk``.

### `INTEGER_COLUMNS`

```python
INTEGER_COLUMNS: Final[frozenset[str]] = frozenset({'birth_year', 'mlb_first_year', 'mlb_last_year'})
```

### `PLAYER_XWALK_DDL`

```python
PLAYER_XWALK_DDL: Final[SqlText] = '\n    CREATE OR REPLACE TABLE silver.player_xwalk (\n        mlbam_id BIGINT PRIMARY KEY,\n        retro_id VARCHAR, fangraphs_id VARCHAR, bbref_id VARCHAR,\n        name_first VARCHAR, name_last VARCHAR,\n        birth_year INTEGER, mlb_first_year INTEGER, mlb_last_year INTEGER\n    )'
```

## Classes

### `ChadwickRegisterSource`

Where the Chadwick register lives: 16 CSV shards keyed by a hex character.

*Bases:* `BaseModel`

**Fields:**

- `base_url: str = 'https://raw.githubusercontent.com/chadwickbureau/register/master/data'`
- `shard_keys: str = '0123456789abcdef'` — ``people-0.csv`` … ``people-f.csv``, split by the first hex character of ``key_uuid``.
- `timeout_seconds: int = 90`

#### `shard_urls`

```python
def shard_urls(self) -> list[str]
```

URL of every shard, in shard order.

### `RegisterDownloadError`

Raised when a Chadwick register shard cannot be downloaded.

*Bases:* `RuntimeError`

### `XwalkUniquenessReport`

Identity invariants on ``silver.player_xwalk``.

*Bases:* `BaseModel`

**Fields:**

- `rows: int`
- `duplicate_mlbam_ids: int` — Must be 0. The primary key guarantees it; checked so a regression is visible.
- `duplicate_retro_ids: int` — Reported, not gated: two MLBAM ids sharing a Retrosheet id would corrupt Retrosheet
    joins, but a handful of such collisions exist upstream.
- `rows_with_retro_id: int`

### `XwalkCoverageReport`

How many ids the pipeline references resolve through the crosswalk.

Join coverage, not row count, is the real test. A field is ``None`` when its source
table is not built.

*Bases:* `BaseModel`

**Fields:**

- `statcast_batters_total: int | None = None`
- `statcast_batters_unmatched: int | None = None`
- `retro_players_total: int | None = None`
- `retro_players_unmatched: int | None = None`

## Functions

### `download_register`

```python
def download_register(source: ChadwickRegisterSource = CHADWICK_REGISTER) -> pd.DataFrame
```

Download and concatenate every register shard, as received (all source columns).

Raises:
    RegisterDownloadError: If a shard cannot be fetched.

### `ingest_chadwick`

```python
def ingest_chadwick(connection: duckdb.DuckDBPyConnection, refresh: bool = False) -> int
```

Load the register into ``bronze.chadwick_register`` and return its row count.

Idempotent: when the table exists the download is skipped unless ``refresh`` — the
register changes only when players debut, so a weekly refresh is plenty.

### `player_xwalk_sql`

```python
def player_xwalk_sql() -> SqlText
```

SELECT producing one conformed row per MLBAM id.

Keeps rows with an MLBAM id (everything downstream joins on it) that appear in an
MLB context (``mlb_played_last`` present) — dropping minor-league-only and non-MLB
people leaves the ~23K players who can appear in a game. On the rare duplicate id
the most complete row wins (has a Retrosheet id, then latest final season).

### `build_player_xwalk`

```python
def build_player_xwalk(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``silver.player_xwalk`` (with its primary key) and return its row count.

### `uniqueness_report`

```python
def uniqueness_report(connection: duckdb.DuckDBPyConnection) -> XwalkUniquenessReport
```

Compute :class:`XwalkUniquenessReport` (read-only).

### `coverage_report`

```python
def coverage_report(connection: duckdb.DuckDBPyConnection) -> XwalkCoverageReport
```

Compute :class:`XwalkCoverageReport` (read-only).

### `build`

```python
def build(refresh: bool = False) -> None
```

Ingest the register, conform the crosswalk and enforce its identity gate.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
