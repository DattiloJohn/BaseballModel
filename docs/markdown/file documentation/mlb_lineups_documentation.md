# `src.mlb_lineups`

## Purpose

Starting lineups from the MLB Stats API, and their agreement with Retrosheet.

These are the project's lineups: ``lineup_pipeline`` builds ``silver.lineup_actual`` from
``bronze.mlb_lineups`` for every season. Retrosheet's lineups, the source until 2026-10-09,
publish a season only after it ends. The MLB Stats API boxscore lists every player who batted with
a ``battingOrder`` code: the slot times 100, plus the substitution number, so ``300`` is
the starter in slot 3 and ``301`` the first player to replace him. A starter's first entry
in ``allPositions`` is the position he started at (the API's ``position`` is where he
finished). Codes match Retrosheet's: 1 = pitcher, 2-9 = fielders, 10 = DH.

``bronze.mlb_lineups`` stores one row per (game, side, slot) for games whose two sides
both list nine distinct starters in slots 1-9. :func:`retrosheet_agreement` audits it
against Retrosheet's lineups (``bronze.retro_lineups`` through the game and player
crosswalks): on 2016-2025 every batter in every slot agrees, and the only position
differences are Ohtani's two-way starts (P here, DH in Retrosheet).

CLI
---
    python -m src.mlb_lineups --seasons 2024 2025   # fetch games not stored yet
    python -m src.mlb_lineups --compare             # agreement with Retrosheet's lineups

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `LINEUP_SLOTS`

```python
LINEUP_SLOTS: Final[int] = 9
```

### `STARTER_CODE_STEP`

```python
STARTER_CODE_STEP: Final[int] = 100
```

``battingOrder`` is ``slot * 100 + substitution number``; starters are multiples of 100.

### `MISMATCH_EXAMPLES`

```python
MISMATCH_EXAMPLES: Final[int] = 20
```

### `LINEUPS_BUILD`

```python
LINEUPS_BUILD: Final[TableBuild] = TableBuild(table='bronze.mlb_lineups', layer='bronze', sources=('src/mlb_lineups.py',), builder='python -m src.mlb_lineups --seasons <seasons>')
```

### `MLB_LINEUPS_DDL`

```python
MLB_LINEUPS_DDL: Final[SqlText] = "\n    CREATE TABLE IF NOT EXISTS bronze.mlb_lineups (\n        game_pk       BIGINT,\n        team_side     VARCHAR,      -- 'home' | 'away'\n        batting_order TINYINT,      -- 1..9\n        mlbam_id      BIGINT,\n        player_name   VARCHAR,\n        position_code VARCHAR,      -- the API's code for the starting position, as sent\n        fielding_pos  TINYINT,      -- position_code as a number; NULL if not numeric\n        PRIMARY KEY (game_pk, team_side, batting_order)\n    )"
```

## Classes

### `LineupPerson`

A player's identity.

*Bases:* `StatsApiModel`

**Fields:**

- `id: int`
- `full_name: str | None = None`

### `LineupPosition`

A position the player played.

*Bases:* `StatsApiModel`

**Fields:**

- `code: str`

### `LineupPlayer`

A player entry in a team's boxscore.

*Bases:* `StatsApiModel`

**Fields:**

- `person: LineupPerson`
- `batting_order: str | None = None` — Absent for players who never batted (most pitchers since 2022).
- `all_positions: list[LineupPosition] = Field(default_factory=list)`

### `LineupSide`

One side of a boxscore.

*Bases:* `StatsApiModel`

**Fields:**

- `players: dict[str, LineupPlayer] = Field(default_factory=dict)`

### `LineupSides`

Both sides of a boxscore.

*Bases:* `StatsApiModel`

**Fields:**

- `away: LineupSide`
- `home: LineupSide`

### `LineupBoxscore`

``/api/v1/game/{game_pk}/boxscore``, reduced to the lineups.

*Bases:* `StatsApiModel`

**Fields:**

- `teams: LineupSides`

### `LineupRow`

One starter in ``bronze.mlb_lineups``.

*Bases:* `BaseModel`

**Fields:**

- `game_pk: int`
- `team_side: str`
- `batting_order: int`
- `mlbam_id: int`
- `player_name: str | None`
- `position_code: str | None`
- `fielding_pos: int | None`

### `FetchSummary`

How a fetch went.

*Bases:* `BaseModel`

**Fields:**

- `games_requested: int`
- `games_with_lineups: int`
- `games_without_clean_lineups: int`
- `games_failed: int`

### `SeasonAgreement`

One season's comparison of the two lineup sources.

*Bases:* `BaseModel`

**Fields:**

- `season: int`
- `games_in_both: int`
- `games_retrosheet_only: int`
- `games_mlb_only: int`
- `slots_compared: int`
- `player_mismatches: int`
- `position_mismatches: int`
- `games_with_any_mismatch: int`

### `LineupAgreementReport`

Slot-by-slot agreement of ``bronze.mlb_lineups`` with Retrosheet's lineups.

*Bases:* `BaseModel`

**Fields:**

- `seasons: list[SeasonAgreement]`
- `mismatch_examples: list[dict[str, str | int | None]]`

## Functions

### `starting_lineup`

```python
def starting_lineup(game_pk: int, team_side: str, side: LineupSide) -> list[LineupRow]
```

The side's nine starters in slot order, or ``[]`` unless slots 1-9 each have one.

### `game_lineups`

```python
def game_lineups(game_pk: int, boxscore: LineupBoxscore) -> list[LineupRow]
```

Both sides' starters, or ``[]`` if either side is not a clean nine.

### `fetch_game_lineups`

```python
def fetch_game_lineups(game_pk: int) -> list[LineupRow] | None
```

One game's starters; ``None`` if the boxscore cannot be fetched or parsed.

### `fetch_lineups`

```python
def fetch_lineups(game_pks: list[int], max_workers: int = DEFAULT_WORKERS) -> tuple[pd.DataFrame, FetchSummary]
```

Fetch every game's starters concurrently; returns the rows and a summary.

### `games_to_fetch`

```python
def games_to_fetch(connection: duckdb.DuckDBPyConnection, seasons: list[int]) -> list[int]
```

``game_pk`` of the seasons' games in ``silver.games`` not yet in ``bronze.mlb_lineups``.

### `load_into`

```python
def load_into(connection: duckdb.DuckDBPyConnection, lineups: pd.DataFrame) -> int
```

Append the fetched games not already stored; returns the rows inserted.

### `retrosheet_lineups_sql`

```python
def retrosheet_lineups_sql() -> SqlText
```

Retrosheet's starters resolved to ``game_pk`` and MLBAM id, clean nine-versus-nine games only.

The project's lineup source before 2026-10-09, kept to audit ``bronze.mlb_lineups``.

### `retrosheet_agreement`

```python
def retrosheet_agreement(connection: duckdb.DuckDBPyConnection) -> LineupAgreementReport
```

Compare the two sources on every slot of every game both have.

### `print_agreement`

```python
def print_agreement(report: LineupAgreementReport) -> None
```

The per-season table and the first mismatching slots.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
