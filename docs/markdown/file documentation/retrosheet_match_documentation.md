# `src.retrosheet.match`

## Purpose

Phase 4/5 — deterministically match Retrosheet games to MLB ``game_pk``.

Both sides are reduced to Retrosheet team codes and the park-local date, then matched
on a tiered key. The MLB side is ``silver.games``; no API calls are made.

Confidence tiers
----------------
100  exact     date + home + away + doubleheader + both scores agree
 95  very high date + home + away + both scores agree, doubleheader differs
 90  high      date + home + away + doubleheader agree, scores differ (or ±N days, scores agree)
 80  possible  date + home + away agree only
 70  review    anything weaker

## Constants

### `logger`

```python
logger = get_logger('retrosheet.match', timestamped=True)
```

### `CONFIDENCE_EXACT`

```python
CONFIDENCE_EXACT: Final[int] = 100
```

### `CONFIDENCE_VERY_HIGH`

```python
CONFIDENCE_VERY_HIGH: Final[int] = 95
```

### `CONFIDENCE_HIGH`

```python
CONFIDENCE_HIGH: Final[int] = 90
```

### `CONFIDENCE_POSSIBLE`

```python
CONFIDENCE_POSSIBLE: Final[int] = 80
```

### `CONFIDENCE_REVIEW`

```python
CONFIDENCE_REVIEW: Final[int] = 70
```

### `MATCH_THRESHOLD`

```python
MATCH_THRESHOLD: Final[int] = 90
```

Confidence at or above which a match is accepted automatically.

### `REVIEW_THRESHOLD`

```python
REVIEW_THRESHOLD: Final[int] = 70
```

Confidence in [REVIEW_THRESHOLD, MATCH_THRESHOLD) goes to manual review.

### `SUSPENDED_GAME_MAX_GAP_DAYS`

```python
SUSPENDED_GAME_MAX_GAP_DAYS: Final[int] = 3
```

### `MatchStatus`

```python
MatchStatus = Literal['matched', 'manual_review', 'rejected', 'unmatched', 'no_mlb_data']
```

### `CROSSWALK_COLUMNS`

```python
CROSSWALK_COLUMNS: Final[list[str]] = ['retrosheet_game_id', 'mlb_gamepk', 'confidence_score', 'matched_fields', 'matching_method', 'validation_status', 'matching_timestamp', 'season', 'game_date', 'home_team', 'away_team']
```

## Classes

### `CandidateClassification`

Confidence, agreeing fields and method for one Retrosheet/MLB candidate pair.

*Bases:* `NamedTuple`

**Fields:**

- `confidence: int`
- `matched_fields: list[str]`
- `method: str`

## Functions

### `load_mlb_games`

```python
def load_mlb_games(connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

MLB games from ``silver.games`` with Retrosheet-style matching keys.

The crosswalk and the odds join share this one spine and one park-local date.
Opens a read-only warehouse connection when none is given.

### `derive_doubleheader`

```python
def derive_doubleheader(games: pd.DataFrame) -> pd.DataFrame
```

Assign a Retrosheet-style doubleheader number to each MLB game.

0 = single game; within a (date, home, away) pair with two games the one that started
first becomes 1 and the other 2 (``gamePk`` breaks a tie). Not ``gamePk`` order: the
second game of a doubleheader has the smaller id in about half of 2016-2025's 328
doubleheaders, while start time matched Retrosheet's numbering in all of them.

### `classify_candidate`

```python
def classify_candidate(doubleheader_agrees: bool, scores_agree: bool, winner_agrees: bool, same_date: bool) -> CandidateClassification
```

Score one candidate pair; date, home and away agree by construction of the join.

### `keyed_candidates`

```python
def keyed_candidates(retro: pd.DataFrame, mlb: pd.DataFrame, join_keys: list[str], same_date: bool) -> pd.DataFrame
```

Inner-join Retrosheet to MLB games on ``join_keys`` and score every candidate pair.

Overlapping non-key columns carry ``_r``/``_m`` suffixes.

### `date_window_candidates`

```python
def date_window_candidates(retro: pd.DataFrame, mlb: pd.DataFrame, max_gap_days: int = SUSPENDED_GAME_MAX_GAP_DAYS) -> pd.DataFrame
```

Candidates for suspended games: same teams and exact score, dates a few days apart.

Retrosheet dates a suspended game by its original date while MLB uses the completion
date, so the dates differ but the final score is identical and disambiguates.

### `greedy_assign`

```python
def greedy_assign(candidates: pd.DataFrame) -> pd.DataFrame
```

One-to-one assignment: no Retrosheet game or ``gamePk`` is used twice.

Candidates are taken best-first (highest confidence, then smallest date gap), so each
``gamePk`` goes to its strongest claimant.

### `finalize_crosswalk`

```python
def finalize_crosswalk(retro: pd.DataFrame, matched: pd.DataFrame, mlb_seasons: set[int], timestamp: str) -> pd.DataFrame
```

One crosswalk row per Retrosheet game with its match and status label.

### `build_crosswalk`

```python
def build_crosswalk(retro_games: pd.DataFrame, mlb_games: pd.DataFrame | None = None) -> pd.DataFrame
```

Build the Retrosheet → MLB crosswalk for every Retrosheet game.

Candidates come from three passes — the exact key, the same date ignoring the
doubleheader number, and a date window with an exact score for suspended games — and
are resolved by :func:`greedy_assign` so each ``gamePk`` maps to at most one game.

### `find_collisions`

```python
def find_collisions(crosswalk: pd.DataFrame) -> pd.DataFrame
```

Rows where one MLB ``gamePk`` is claimed by more than one Retrosheet game.
