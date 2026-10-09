# `src.umpire`

## Purpose

Home-plate umpire tendencies and starting pitchers' share of border pitches.

**Umpire score.** For every taken pitch (called strike, ball or blocked ball) an
expected-strike model gives the chance it is called a strike from its location — side
to side, and height within the batter's zone — the batter's and pitcher's hands and the
count. The model is LightGBM, trained on seasons up to
:data:`~src.lightgbm_params.GRADER_LAST_TRAINING_SEASON` (2021) like the other frozen
graders. A pitch's residual is called strike (1/0) minus that chance.

The whole league drifts: residuals average −1.0 per 100 taken pitches in 2016, +0.6 in
2019 and −2.1 in 2025, as large as the spread between umpires. Each pitch is therefore
measured against the league *at the time*: the league's mean residual on earlier dates of
the same season, shrunk toward the previous season's mean
(:attr:`UmpireSettings.league_prior_pitches`). Only earlier dates are used, so nothing
from the game day or later enters.

An umpire's score before a game is his adjusted residual per 100 taken pitches over his
earlier plate games, each weighted by recency (half-life 365 days), shrunk toward 0
(neutral) by 1,200 taken pitches. Both were tuned on seasons 2017–2021 (``--tune``);
weighting the whole career equally overstated umpires by about 20% because their
tendencies drift. Positive = more strikes than his peers = pitcher-friendly. A debut umpire
scores 0. The pitcher-friendly flag marks a score of +0.5 or more.

**Categories** (fixed thresholds on the score, :class:`UmpireSettings`):
``most_pitcher_friendly`` ≥ +1.5 > ``pitcher_friendly`` ≥ +0.5 > ``neutral`` ≥ −0.5 >
``hitter_friendly`` ≥ −1.5 > ``most_hitter_friendly``.

**Border pitches.** Umpires differ mostly on pitches near the zone edge (their spread on
edge pitches is about five times that elsewhere), so a pitcher-friendly umpire should
help the pitcher who works the edges. A pitch is a border pitch when it lies in Baseball
Savant's "shadow" region: between 67% and 133% of the zone's half-width or half-height
from its centre, the zone being the plate plus a ball's radius side to side and the
batter's zone plus a ball's radius top and bottom. A starter's border share before a
game is his share of border pitches over all earlier starts, shrunk toward the league's
2016–2021 share by a number of pitches estimated the same way.

``gold.umpire_game``          one row per MLB game: the plate umpire, the game's taken
                              pitches, called and expected strikes and league adjustment
                              (post-game), and the umpire's pre-game score and category.
``gold.starter_edge_share``   one row per starter per game: his pitches and border
                              pitches in the game (post-game) and his pre-game border
                              share.

The plate umpire is known before the game (crews are assigned ahead), and every score
and share uses earlier games only.

CLI
---
    python -m src.umpire          # build both tables
    python -m src.umpire --check  # data-quality report, no writes
    python -m src.umpire --tune   # recency sweep on seasons 2017-2021, no writes

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/umpire.py', 'src/lightgbm_params.py', 'src/retrosheet/config.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.umpire'
```

### `UMPIRE_TABLE`

```python
UMPIRE_TABLE: Final[str] = 'gold.umpire_game'
```

### `EDGE_TABLE`

```python
EDGE_TABLE: Final[str] = 'gold.starter_edge_share'
```

### `UmpireCategory`

```python
UmpireCategory: TypeAlias = Literal['most_pitcher_friendly', 'pitcher_friendly', 'neutral', 'hitter_friendly', 'most_hitter_friendly']
```

### `UMPIRE_CATEGORIES`

```python
UMPIRE_CATEGORIES: Final[tuple[UmpireCategory, ...]] = ('most_pitcher_friendly', 'pitcher_friendly', 'neutral', 'hitter_friendly', 'most_hitter_friendly')
```

From the most pitcher-friendly umpires to the most hitter-friendly.

### `TAKEN_DESCRIPTIONS`

```python
TAKEN_DESCRIPTIONS: Final[tuple[str, ...]] = ('called_strike', 'ball', 'blocked_ball')
```

Pitches the umpire judged. Automatic balls/strikes, pitchouts and hit batters are left out.

### `SETTINGS`

```python
SETTINGS: Final[UmpireSettings] = UmpireSettings()
```

### `EXPECTED_STRIKE_FEATURES`

```python
EXPECTED_STRIKE_FEATURES: Final[tuple[str, ...]] = ('plate_x', 'zone_height', 'right_handed_batter', 'right_handed_pitcher', 'balls', 'strikes')
```

Location side to side (ft), height within the batter's zone (0 = bottom, 1 = top),
hands and count.

### `EXPECTED_STRIKE_PARAMS`

```python
EXPECTED_STRIKE_PARAMS: Final[LightGBMParams] = LightGBMParams(objective='binary', n_estimators=200, learning_rate=0.1, num_leaves=63, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=1.0, reg_lambda=1.0, random_state=17)
```

### `TUNING_SEASONS`

```python
TUNING_SEASONS: Final[tuple[int, int]] = (2017, GRADER_LAST_TRAINING_SEASON)
```

Seasons the recency weighting is chosen on (2016 is the first history).

### `HALF_LIVES`

```python
HALF_LIVES: Final[tuple[float | None, ...]] = (90.0, 180.0, 365.0, 545.0, 730.0, 1095.0, None)
```

### `PRIOR_PITCHES`

```python
PRIOR_PITCHES: Final[tuple[float, ...]] = (250.0, 530.0, 800.0, 1200.0, 1800.0, 2500.0)
```

### `QUALITY_ZERO_CHECKS`

```python
QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = ('missing_games', 'duplicate_games', 'invalid_category', 'debut_not_neutral', 'duplicate_starts', 'edge_share_out_of_range')
```

### `MAX_GAMES_WITHOUT_UMPIRE`

```python
MAX_GAMES_WITHOUT_UMPIRE: Final[int] = 25
```

The five games the Retrosheet crosswalk does not match, plus a little slack.

### `CATEGORY_COLUMNS`

```python
CATEGORY_COLUMNS: Final[tuple[str, ...]] = tuple((f'umpire_{category}' for category in UMPIRE_CATEGORIES))
```

One 0/1 column per category; all 0 for a game without a plate umpire.

### `SCORE_COLUMN`

```python
SCORE_COLUMN: Final[str] = 'umpire_score'
```

### `EDGE_GAP_COLUMN`

```python
EDGE_GAP_COLUMN: Final[str] = 'sp_edge_share_diff'
```

Home starter's pre-game border share minus the away starter's.

### `FLAG_COLUMN`

```python
FLAG_COLUMN: Final[str] = 'umpire_pitcher_friendly_flag'
```

1 when the umpire's pre-game score is ≥ :attr:`UmpireSettings.pitcher_friendly_flag_from`
(pitcher-friendly or most pitcher-friendly), else 0 (also 0 without a plate umpire).

### `INTERACTION_COLUMN`

```python
INTERACTION_COLUMN: Final[str] = 'umpire_score_x_edge_gap'
```

Umpire score × border-share gap: a pitcher-friendly umpire (positive score) should
help the side whose starter works the edges more (positive gap).

## Classes

### `UmpireSettings`

Category thresholds, the league adjustment and the border-pitch region.

*Bases:* `BaseModel`

**Fields:**

- `most_pitcher_friendly_from: float = 1.5`
- `pitcher_friendly_from: float = 0.5`
- `neutral_from: float = -0.5`
- `hitter_friendly_from: float = -1.5` — Score thresholds (strikes above expected per 100 taken pitches); each lower edge
    belongs to the more pitcher-friendly category.
- `umpire_half_life_days: float | None = 365.0` — Age (days) at which an earlier plate game counts half; ``None`` weights the whole
    career equally.

    ``--tune`` on seasons 2017-2021 (taken-pitch-weighted squared error of each game's
    residual per 100 against the pre-game score; slope 1 = calibrated): 365 days with 1,200
    prior pitches 6.5741 (slope 1.02), 180 / 800 6.5743 (0.99), 545 / 1,200 6.5828 (0.98),
    career-equal with the method-of-moments 530 (the first version) 6.6522 (0.81).
    Weighting the whole career equally overstated umpires by ~20%, because tendencies drift
    (year-to-year correlation ≈ 0.65).
- `umpire_prior_pitches: float = 1200.0` — Neutral (0) taken pitches mixed into an umpire's weighted history (tuned with the half-life).
- `pitcher_friendly_flag_from: float = 0.5` — Score at which the pitcher-friendly flag is set: either pitcher-friendly category.
- `league_prior_pitches: float = 20000.0` — Taken pitches of the previous season's league mean mixed into the season-to-date
    league mean (about a week of games), so the first days of a season are stable.
- `plate_half_width_ft: float = 17.0 / 24.0`
- `ball_radius_ft: float = 1.45 / 12.0`
- `shadow_inner: float = 0.67`
- `shadow_outer: float = 1.33` — Savant's shadow region: 67%–133% of the zone's half-size from its centre.

### `ShrinkageEstimate`

Method-of-moments shrinkage: pseudo-observations at the prior.

*Bases:* `NamedTuple`

**Fields:**

- `pseudo_count: float`
- `between_variance: float`
- `within_variance: float`

### `ScoreFit`

How well pre-game scores predict the calls in the game itself.

*Bases:* `BaseModel`

**Fields:**

- `games: int`
- `mse: float` — Taken-pitch-weighted squared error of the game's residual per 100 against the score.
- `slope: float` — Least-squares slope of the game's residual on the score (1 = calibrated).

### `UmpireQualityReport`

Coverage and validity checks on both tables.

*Bases:* `BaseModel`

**Fields:**

- `umpire_rows: int`
- `mlb_games: int`
- `missing_games: int`
- `duplicate_games: int`
- `games_without_umpire: int` — Games with no plate umpire, in seasons Retrosheet has published (through
    ``retrosheet.config.LAST_SEASON``).
- `games_awaiting_retrosheet: int` — Games in later seasons, which have no umpire until Retrosheet publishes them.
- `games_without_calls: int`
- `invalid_category: int`
- `debut_not_neutral: int` — An umpire's first plate game must score exactly 0.
- `mean_umpire_score: float | None`
- `edge_rows: int`
- `duplicate_starts: int`
- `starts_without_pitches: int`
- `edge_share_out_of_range: int`
- `mean_edge_share: float | None`

## Functions

### `taken_pitches_sql`

```python
def taken_pitches_sql() -> str
```

Every judged pitch with a location, in game and pitch order.

### `expected_strikes`

```python
def expected_strikes(pitches: pd.DataFrame) -> pd.Series[float]
```

Each pitch's called-strike probability from a model fit on seasons ≤ 2021 only.

### `game_call_totals`

```python
def game_call_totals(pitches: pd.DataFrame, expected: pd.Series[float]) -> pd.DataFrame
```

Per game: taken pitches, called and expected strikes, and summed binomial variance.

### `league_adjustment`

```python
def league_adjustment(games: pd.DataFrame, prior_pitches: float) -> pd.Series[float]
```

Each game's league mean residual per pitch, from earlier dates only.

The season-to-date mean over dates before the game's date, shrunk toward the mean of
the previous season in ``games`` (0 for the first) by ``prior_pitches``.

### `shrinkage_from_groups`

```python
def shrinkage_from_groups(excess: pd.Series[float], counts: pd.Series[float], variance_sums: pd.Series[float]) -> ShrinkageEstimate
```

Pseudo-count = per-observation variance / true between-group variance.

``excess`` is each group's summed deviation from its expectation, ``counts`` its
observations and ``variance_sums`` its summed per-observation variance.

Raises:
    ValueError: If the groups show no variance beyond chance.

### `prior_career_totals`

```python
def prior_career_totals(rows: pd.DataFrame, key: str, columns: Sequence[str], order: Sequence[str]) -> pd.DataFrame
```

For each row, the sums of ``columns`` over the same ``key``'s earlier rows.

### `categorize`

```python
def categorize(scores: pd.Series[float], settings: UmpireSettings = SETTINGS) -> pd.Series[str]
```

The :data:`UMPIRE_CATEGORIES` label of each score (``None`` where the score is missing).

### `plate_umpires_sql`

```python
def plate_umpires_sql() -> str
```

The plate umpire of every ``silver.games`` game (``NULL`` where unmatched).

### `game_calls_frame`

```python
def game_calls_frame(connection: duckdb.DuckDBPyConnection, settings: UmpireSettings = SETTINGS) -> pd.DataFrame
```

Every game with its plate umpire, call totals and league-adjusted residual (post-game).

### `recency_weighted_scores`

```python
def recency_weighted_scores(games: pd.DataFrame, half_life_days: float | None, prior_pitches: float) -> pd.DataFrame
```

Each plate game's pre-game umpire score from the umpire's earlier games only.

An earlier game counts ``0.5 ** (days since it / half_life_days)`` (1 when
``half_life_days`` is ``None``). The score is ``100 × weighted residual /
(weighted taken pitches + prior_pitches)``. A game without pitch tracking is scored
but adds nothing to the history. Returns ``prior_games``, ``prior_taken_pitches``
(unweighted), ``prior_weighted_pitches`` and ``umpire_score``, indexed like ``games``;
games without an umpire get ``NaN``.

### `umpire_game_frame`

```python
def umpire_game_frame(connection: duckdb.DuckDBPyConnection, settings: UmpireSettings = SETTINGS) -> pd.DataFrame
```

Rows of ``gold.umpire_game``.

### `score_fit`

```python
def score_fit(games: pd.DataFrame, scores: pd.Series[float], seasons: tuple[int, int]) -> ScoreFit
```

:class:`ScoreFit` on the games of ``seasons`` (inclusive) with an umpire and calls.

### `tune_umpire_score`

```python
def tune_umpire_score(games: pd.DataFrame) -> pd.DataFrame
```

Score fit on :data:`TUNING_SEASONS` for every half-life × prior-pitches pair.

### `starter_pitches_sql`

```python
def starter_pitches_sql(settings: UmpireSettings = SETTINGS) -> str
```

Per starter per game: pitches with a location and border (shadow-region) pitches.

### `starter_edge_frame`

```python
def starter_edge_frame(connection: duckdb.DuckDBPyConnection, settings: UmpireSettings = SETTINGS) -> tuple[pd.DataFrame, ShrinkageEstimate, float]
```

Rows of ``gold.starter_edge_share``, the shrinkage used and the league share.

### `build_tables`

```python
def build_tables(connection: duckdb.DuckDBPyConnection, settings: UmpireSettings = SETTINGS) -> None
```

Materialise ``gold.umpire_game`` and ``gold.starter_edge_share``.

### `quality_report`

```python
def quality_report(connection: duckdb.DuckDBPyConnection) -> UmpireQualityReport
```

Compute :class:`UmpireQualityReport` (read-only).

### `build`

```python
def build() -> None
```

Build both tables and enforce their data-quality gates.

### `umpire_features`

```python
def umpire_features(umpire_rows: pd.DataFrame, home_share: pd.Series[float], away_share: pd.Series[float]) -> pd.DataFrame
```

Category indicators, the flag, the score, the border-share gap and their interaction.

``umpire_rows`` carries ``umpire_score`` and ``umpire_category`` aligned with the
starters' pre-game shares.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
