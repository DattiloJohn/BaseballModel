# `src.retrosheet.verify_crosswalk`

## Purpose

Independent verification of ``silver.game_crosswalk`` against both source datasets.

Does not trust the pipeline's own reporting: it re-reads the Retrosheet games
(``bronze.retro_games``) and the MLB games (``silver.games``) from the warehouse, joins
them through the crosswalk and checks that every matched pair agrees on teams, score and
date. Run:

    python -m src.retrosheet.verify_crosswalk

## Constants

### `logger`

```python
logger = get_logger('retrosheet.verify', timestamped=True)
```

### `DISAGREEMENTS_CSV`

```python
DISAGREEMENTS_CSV: Final = PROCESSED_DIR / 'crosswalk_disagreements.csv'
```

## Classes

### `CrosswalkVerification`

Round-trip checks of every matched crosswalk row.

*Bases:* `BaseModel`

**Fields:**

- `rows: int`
- `retro_ids_unique: bool`
- `null_retro_ids: int`
- `matched: int`
- `game_pk_collisions: int`
- `game_pk_not_in_mlb: int`
- `teams_disagree: int`
- `scores_disagree: int`
- `date_gap_beyond_window: int`
- `exact_matches: int`
- `exact_with_any_disagreement: int`
- `mlb_games: int`
- `mlb_games_covered: int`
- `mlb_games_uncovered: int`

#### `passed`

```python
def passed(self) -> bool
```

Whether every integrity check holds.

## Functions

### `verify`

```python
def verify(connection: duckdb.DuckDBPyConnection) -> CrosswalkVerification
```

Round-trip every matched crosswalk row back to both sources.

Disagreeing rows are written to ``crosswalk_disagreements.csv`` for inspection.

### `main`

```python
def main() -> int
```

Command-line entry point: print the checks; exit 1 if any fails.
