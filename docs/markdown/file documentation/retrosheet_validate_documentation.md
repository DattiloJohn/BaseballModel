# `src.retrosheet.validate`

## Purpose

Phase 3 — validate parsed Retrosheet games before matching.

Hard errors (missing or duplicate game ids, unparseable dates, unknown teams) stop the
pipeline. Soft issues (duplicate game keys, missing scores, implausible game lengths,
incomplete seasons) are warnings. Results are rendered to ``validation_report.md``.

## Constants

### `logger`

```python
logger = get_logger('retrosheet.validate', timestamped=True)
```

### `PLAUSIBLE_OUTS`

```python
PLAUSIBLE_OUTS: Final[tuple[int, int]] = (30, 200)
```

A nine-inning game has ~51-54 outs; extra innings go higher, but outside this is suspect.

## Classes

### `IncompleteSeason`

A season with noticeably fewer games than expected.

*Bases:* `BaseModel`

**Fields:**

- `games: int`
- `expected: int`

### `GameValidationStats`

Counts behind each validation check.

*Bases:* `BaseModel`

**Fields:**

- `total_games: int`
- `games_by_season: dict[int, int]`
- `missing_game_ids: int`
- `duplicate_game_ids: int` — Distinct ids that appear more than once.
- `duplicate_games: int` — Rows sharing (date, home, away, doubleheader).
- `missing_dates: int`
- `missing_scores: int`
- `unknown_teams: int`
- `corrupt_records: int`
- `incomplete_seasons: dict[int, IncompleteSeason]`

### `ValidationResult`

Outcome of validating the games table, with the offending rows for inspection.

*Bases:* `BaseModel`

**Fields:**

- `passed: bool`
- `stats: GameValidationStats`
- `errors: list[str]`
- `warnings: list[str]`
- `problem_rows: dict[str, pd.DataFrame] = Field(default_factory=dict)`

## Functions

### `validate_games`

```python
def validate_games(games: pd.DataFrame) -> ValidationResult
```

Run every structural check on the games table.

### `validation_report_markdown`

```python
def validation_report_markdown(result: ValidationResult) -> str
```

Render the validation result as markdown.

### `render_validation_report`

```python
def render_validation_report(result: ValidationResult) -> str
```

Write ``validation_report.md`` and return its markdown.
