# `src.retrosheet.report`

## Purpose

Phase 6 — matching statistics and the matching report.

## Constants

### `logger`

```python
logger = get_logger('retrosheet.report', timestamped=True)
```

## Classes

### `MatchingStats`

How the Retrosheet games resolved against the MLB games.

*Bases:* `BaseModel`

**Fields:**

- `total_retrosheet_games: int`
- `matched_games: int`
- `exact_matches: int`
- `high_confidence_matches: int`
- `manual_review: int`
- `unmatched_in_mlb_era: int`
- `no_mlb_data: int`
- `duplicate_matches: int`
- `potential_collisions: int`
- `games_by_status: dict[str, int]`
- `matched_games_by_season: dict[int, int]`

## Functions

### `matching_stats`

```python
def matching_stats(crosswalk: pd.DataFrame) -> MatchingStats
```

Compute :class:`MatchingStats` from the crosswalk.

### `matching_report_markdown`

```python
def matching_report_markdown(stats: MatchingStats) -> str
```

Render :class:`MatchingStats` as the matching report markdown.

### `render_matching_report`

```python
def render_matching_report(crosswalk: pd.DataFrame) -> str
```

Write ``matching_report.md`` and return its markdown.
