# `src.pitch_plus`

## Purpose

Pitcher Stuff+ / Location+ — self-graded pitch quality, rolled per start.

Stuff+ and Location+ are not in Statcast; this module derives them inside the
warehouse in three steps.

1. **Grade every pitch with a two-stage outcome model.** The raw per-pitch run value
   (``delta_run_exp``) is ~98% batter/defence/sequence noise — only 2.2% of its
   variance is learnable from the pitch — so each grader instead predicts the
   *outcome* the pitch produces and prices it::

       xRV = Σ_c P̂(class c | features) · RV(c)        [+ contact term]

   The five classes (whiff / called_strike / ball / foul / in_play) are 3-22x more
   learnable than the run value itself. Balls in play get a second regressor on
   ``E[xwOBA | contact]``, mapped to runs by a line (global slope, per-count
   intercept), so contact quality is never flattened to one average. The grade is
   ``-xRV`` (higher = better).

   * **Stuff+** uses physical characteristics only: velocity, spin, extension,
     movement, release point, the pitch's velocity/movement *difference from the
     pitcher's own fastball*, and location-residual approach angles. No location,
     count or outcome.
   * **Location+** uses where the pitch ends up (plate x/z, normalised to the
     batter's zone) and the count. No velocity or movement.

   Both are handedness-neutral (movement/release mirrored by pitcher hand, plate x
   by batter stand) and take ``pitch_type`` as a categorical. Each grade is scaled
   **within season** — 100 = that season's average pitch, +10 = one standard
   deviation better — so the league-wide velocity climb (mean Stuff+ drifted
   97.8 → 100.5 under global scaling) cannot turn the feature into an era indicator
   or give the career window a service-time bias.

   **Approach angles are residualised, never raw.** Vertical approach angle depends
   only on the trajectory, yet correlates r = 0.88 with ``plate_z`` because steep
   pitches finish low. Raw VAA would smuggle ~77% of a location variable into the
   location-free Stuff+ features and break the disjointness that keeps the two
   metrics from double-counting. Subtracting the (pitch type, plate-height bin) mean
   drops that to r = 0.01 while keeping the signal (whiff-per-swing still doubles,
   13% → 27%, across ±1° of ``vaa_adj``).

   Two asymmetries are deliberate. Stuff+ prices outcomes with the **count-free**
   run values: with count-specific values an identical pitch would grade better at
   0-2 than 3-0, rewarding sequencing performance in a physics metric. Location+ has
   the count as a feature, so it uses the count-conditional table and its product is
   exact — and its contact line is count-conditional too.

   Stuff+ is the expected run value of a pitch *shape* thrown to a league-average
   distribution of intent: marginal over the locations that shape is thrown to, as
   any location-free stuff model must be.

2. ``gold.pitcher_game_plus`` — one row per (starter, game started): the mean
   Stuff+/Location+ over the start's pitches. Relief appearances are excluded via
   the box-score starter ids, the identity every starter feature uses.

3. ``gold.pitcher_rolling_plus_metrics`` — one row per (starter, game): form entering
   the game over the last 3/5/10 starts, season-to-date and career-to-date.

Leakage: every rolling frame ends at ``1 PRECEDING``; the 3/5/10/season windows reset
each season and career spans seasons on purpose. The graders never see the win label;
the win model's leakage boundary is the lag-1 rolling table.

CLI
---
    python -m src.pitch_plus                 # train graders and build both gold tables
    python -m src.pitch_plus --rolling-only  # rebuild the rolling table only
    python -m src.pitch_plus --check         # data-quality report, no writes
    python -m src.pitch_plus --benchmark     # reliability and predictive report, no writes

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/pitch_plus.py', 'src/lightgbm_params.py', 'src/pitch_trajectory.py', 'src/sql_helpers.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.pitch_plus'
```

### `TARGET_COLUMN`

```python
TARGET_COLUMN: Final[str] = 'delta_run_exp'
```

Run value from the batting team's perspective (lower = better for the pitcher).

### `FASTBALL_TYPES`

```python
FASTBALL_TYPES: Final[tuple[str, ...]] = ('FF', 'SI', 'FC')
```

Pitch types averaged into each pitcher-season's fastball reference.

### `TRAINING_SAMPLE_ROWS`

```python
TRAINING_SAMPLE_ROWS: Final[int] = 1500000
```

Cap on training rows (RAM/CPU); these surfaces are smooth and every pitch is still graded.

### `SAMPLE_RANDOM_STATE`

```python
SAMPLE_RANDOM_STATE: Final[int] = 17
```

### `PREDICT_CHUNK_ROWS`

```python
PREDICT_CHUNK_ROWS: Final[int] = 1000000
```

Rows scored per ``predict`` call; bounds the (rows x 5) probability matrix in memory.

### `RESIDUAL_BINS_PER_FT`

```python
RESIDUAL_BINS_PER_FT: Final[int] = 4
```

Bins per foot of plate height/side for the approach-angle residual (3-inch bins).

### `OutcomeClass`

```python
OutcomeClass = Literal['whiff', 'called_strike', 'ball', 'foul', 'in_play']
```

### `OUTCOME_CLASSES`

```python
OUTCOME_CLASSES: Final[tuple[OutcomeClass, ...]] = ('whiff', 'called_strike', 'ball', 'foul', 'in_play')
```

### `DESCRIPTIONS_BY_OUTCOME`

```python
DESCRIPTIONS_BY_OUTCOME: Final[dict[OutcomeClass, tuple[str, ...]]] = {'whiff': ('swinging_strike', 'swinging_strike_blocked', 'foul_tip'), 'called_strike': ('called_strike',), 'ball': ('ball', 'blocked_ball', 'hit_by_pitch'), 'foul': ('foul',), 'in_play': ('hit_into_play',)}
```

Stage-one labels, from ``description`` only.

Never from ``events``, which is plate-appearance-terminal and would leak the PA's
resolution into a per-pitch grade.

### `EXCLUDED_DESCRIPTIONS`

```python
EXCLUDED_DESCRIPTIONS: Final[tuple[str, ...]] = ('foul_bunt', 'missed_bunt', 'bunt_foul_tip', 'pitchout', 'swinging_pitchout', 'foul_pitchout')
```

Non-competitive pitches, excluded from training and grading.

Automatic balls/strikes and intentional balls need no entry: their ``delta_run_exp``
is NULL, so the target filter already drops them.

### `STUFF_FEATURES`

```python
STUFF_FEATURES: Final[tuple[str, ...]] = ('velo', 'spin', 'ext', 'pfx_x_adj', 'pfx_z', 'rel_x_adj', 'rel_z', 'velo_diff_fb', 'pfx_x_diff_fb', 'pfx_z_diff_fb', 'vaa_adj', 'haa_adj', 'arm_slot', 'mov_total', 'bauer')
```

### `LOCATION_FEATURES`

```python
LOCATION_FEATURES: Final[tuple[str, ...]] = ('plate_x_adj', 'plate_z', 'plate_z_norm', 'balls', 'strikes')
```

### `CATEGORICAL_FEATURES`

```python
CATEGORICAL_FEATURES: Final[tuple[str, ...]] = ('pitch_type',)
```

### `OUTCOME_MODEL_PARAMS`

```python
OUTCOME_MODEL_PARAMS: Final[LightGBMParams] = LightGBMParams(objective='multiclass', num_class=len(OUTCOME_CLASSES), n_estimators=200, learning_rate=0.08, num_leaves=31, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=17)
```

Stage one. Fewer, shallower trees than a 500x63 regression config: measured on a
900k/400k split they fit in 9.2s vs 27.2s with better multi-logloss (1.51154 vs 1.51201);
predicting 5.7M rows x 5 classes, not fitting, is the bottleneck.

### `CONTACT_MODEL_PARAMS`

```python
CONTACT_MODEL_PARAMS: Final[LightGBMParams] = LightGBMParams(objective='regression', n_estimators=200, learning_rate=0.08, num_leaves=31, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=17)
```

Stage two, ``E[xwOBA | contact]``: more leaf conservatism because it trains on the ~17%
of pitches put in play.

### `ROLLING_METRICS`

```python
ROLLING_METRICS: Final[list[str]] = ['stuff_plus', 'location_plus']
```

### `ROLLING_WINDOWS`

```python
ROLLING_WINDOWS: Final[RollingWindowSpec] = RollingWindowSpec(entity_column='pitcher_id', window_sizes=(3, 5, 10))
```

### `STUFF_GRADER`

```python
STUFF_GRADER: Final[PitchGrader] = PitchGrader(grade_column='stuff_plus', numeric_features=STUFF_FEATURES, count_aware=False)
```

### `LOCATION_GRADER`

```python
LOCATION_GRADER: Final[PitchGrader] = PitchGrader(grade_column='location_plus', numeric_features=LOCATION_FEATURES, count_aware=True)
```

### `QUALITY_ZERO_CHECKS`

```python
QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = ('duplicate_game_rows', 'duplicate_rolling_rows', 'first_start_with_rolling_value', 'season_reset_broken', 'seasons_with_mean_out_of_band')
```

## Classes

### `PitchGrader`

One of the two graders: its feature set and which run-value table prices it.

*Bases:* `BaseModel`

**Fields:**

- `grade_column: Literal['stuff_plus', 'location_plus']`
- `numeric_features: tuple[str, ...]`
- `count_aware: bool` — Price outcomes with the count-conditional table (only valid if the count is a feature).

#### `feature_columns`

```python
def feature_columns(self) -> list[str]
```

Numeric then categorical model inputs, in training order.

### `RunValueTables`

Empirical run-value lookups: what each outcome is worth, overall and by count.

These are state-transition lookups, not fitted quantities: the within-cell SD of
``delta_run_exp`` per (count, outcome) is 0.006-0.072 for every deterministic
outcome. All the noise lives in ``in_play``, which is why stage two exists. They
are keyed only on (outcome, count), so deriving them from ``delta_run_exp`` is not
circular.

*Bases:* `BaseModel`

**Fields:**

- `by_outcome: dict[str, float]` — Count-free mean run value per outcome class (prices Stuff+).
- `by_count_and_outcome: pd.DataFrame` — Columns ``balls, strikes, outcome_class, run_value`` (prices Location+).
- `contact_intercept_by_count: pd.DataFrame` — Columns ``balls, strikes, contact_intercept``: the xwOBA → runs line per count.
- `contact_intercept: float` — Pitch-weighted intercept over all balls in play (Stuff+).

    Not the mean of the per-count intercepts: counts differ ~75x in size (0-0 has ~200k
    balls in play, 3-0 ~2.6k), so an unweighted mean over-weights rare counts and
    shifts the line by ~0.03 runs.
- `contact_slope: float` — Global xwOBA → runs slope. Per-count slopes sit in 0.846-0.902 and the 3-0 cell is
    too small (~2.6k rows) to fit its own without overfitting.

### `RowRunValues`

Per-row prices for one grader: each outcome class's run value and the contact intercept.

*Bases:* `BaseModel`

**Fields:**

- `by_class: dict[str, NDArray[np.float64]]`
- `contact_intercepts: NDArray[np.float64]`

### `PitchPlusQualityReport`

Leakage and sanity checks on the two gold tables.

*Bases:* `BaseModel`

**Fields:**

- `game_rows: int`
- `rolling_rows: int`
- `pitchers: int`
- `duplicate_game_rows: int`
- `duplicate_rolling_rows: int`
- `first_start_with_rolling_value: int` — A starter's first career start must have NULL rolling values.
- `season_reset_broken: int` — First start of a later season must have NULL season-to-date but a career value.
- `mean_stuff_plus: float | None`
- `mean_location_plus: float | None`
- `stuff_vs_xwoba_allowed: float | None` — Face validity: better rolling Stuff+ must track lower xwOBA allowed (negative).
- `seasons_with_mean_out_of_band: int` — Seasons whose mean Stuff+ or Location+ leaves 97-103 despite per-season scaling.

### `SeasonScale`

Per-season mean and spread of the start-level grades.

*Bases:* `BaseModel`

**Fields:**

- `season: int`
- `mean_stuff: float | None`
- `sd_stuff: float | None`
- `mean_location: float | None`
- `sd_location: float | None`

### `PitchPlusBenchmark`

Is the grader sticky, and does it forecast?

In increasing order of difficulty a pitch grader must agree with itself within a
season (split-half: odd vs even starts), persist across seasons (year over year),
and forecast next season's run prevention better than this season's run
prevention does (``xwoba_vs_next_xwoba`` is the control, from the same query).

*Bases:* `BaseModel`

**Fields:**

- `year_over_year_stuff: float | None`
- `year_over_year_location: float | None`
- `year_over_year_pitcher_seasons: int`
- `split_half_stuff: float | None`
- `split_half_location: float | None`
- `split_half_pitcher_seasons: int`
- `stuff_vs_next_xwoba: float | None`
- `location_vs_next_xwoba: float | None`
- `xwoba_vs_next_xwoba: float | None`
- `prediction_pitcher_seasons: int`
- `scale_by_season: list[SeasonScale]`

## Functions

### `outcome_class_case_sql`

```python
def outcome_class_case_sql(description_column: str = 'description') -> SqlText
```

SQL ``CASE`` mapping a Statcast description to its outcome class (NULL if none).

### `pitch_features_sql`

```python
def pitch_features_sql() -> SqlText
```

One handedness-neutral feature row per gradable pitch.

The fastball reference (``fb_*``) is the pitcher's mean four-seam/sinker/cutter
velocity and movement that season; ``*_diff_fb`` is each pitch's deviation from
it. A pitcher without a fastball that season references himself (difference 0).

Two layers, because the approach-angle residual is a window over values the inner
layer computes: the inner layer emits raw VAA/HAA at the front of the plate, the
outer layer subtracts the (pitch type, location bin) mean. The reference frames
differ on purpose: HAA is an arm-side property (mirrored by ``p_throws``) while
``plate_x_adj`` is stance-mirrored, so the HAA residual partitions on the
pitcher-frame ``_plate_x_pit`` to avoid leaving a handedness artefact.

### `load_pitch_features`

```python
def load_pitch_features(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

Load the per-pitch feature frame, downcast to hold ~5.7M rows lean.

### `run_value_tables`

```python
def run_value_tables(connection: duckdb.DuckDBPyConnection) -> RunValueTables
```

Derive :class:`RunValueTables` from ``silver.pitches``.

The xwOBA → runs line comes from one pass: the global slope, then each count's
intercept re-centred on that slope so its line still passes through the count's
own (mean xwOBA, mean run value).

### `fit_outcome_model`

```python
def fit_outcome_model(gradable_features: pd.DataFrame, pitches: pd.DataFrame, training_index: pd.Index[int]) -> lgb.LGBMClassifier
```

Stage one: P(outcome class | features).

### `fit_contact_model`

```python
def fit_contact_model(gradable_features: pd.DataFrame, pitches: pd.DataFrame, training_index: pd.Index[int]) -> lgb.LGBMRegressor
```

Stage two: E[xwOBA | contact], trained on the balls in play in the training sample.

### `row_run_values`

```python
def row_run_values(gradable_rows: pd.DataFrame, classes: Sequence[str], tables: RunValueTables, count_aware: bool) -> RowRunValues
```

Price every outcome class for every gradable row.

Raises:
    ValueError: If a class has no run value for some row's count.

### `expected_run_values`

```python
def expected_run_values(gradable_features: pd.DataFrame, outcome_model: lgb.LGBMClassifier, contact_model: lgb.LGBMRegressor, prices: RowRunValues, contact_slope: float) -> NDArray[np.float64]
```

``Σ_c P(c)·RV(c) + P(in_play)·(intercept + slope·x̂wOBA)`` per row, scored in chunks.

Predictions stream into one accumulator: scoring all ~5.7M rows at once would hold
an (n x 5) float64 probability matrix (~230MB) plus the xwOBA vector.

### `grade_pitches`

```python
def grade_pitches(pitches: pd.DataFrame, grader: PitchGrader, tables: RunValueTables) -> NDArray[np.float64]
```

Two-stage grade per pitch: ``-xRV`` (higher = better for the pitcher).

Rows missing any of the grader's features are graded ``NaN`` so they drop out of a
start's mean instead of distorting it. Training uses a capped random sample; every
complete row is graded.

### `to_season_plus_scale`

```python
def to_season_plus_scale(raw_grades: NDArray[np.float64], seasons: NDArray[np.int64]) -> NDArray[np.float64]
```

Scale within season: 100 = that season's average pitch, +10 = one SD better.

Pitch-weighted by construction — every graded pitch enters its season's mean and SD
once — so a start averaging 100 threw a league-average arsenal that year. ``NaN``
grades stay ``NaN`` (``groupby.transform`` skips them).

### `mean_grades_per_pitcher_game`

```python
def mean_grades_per_pitcher_game(pitches: pd.DataFrame) -> pd.DataFrame
```

Equal-weight mean of the pitch grades per (pitcher, game), with the pitch count.

### `pitcher_game_plus_sql`

```python
def pitcher_game_plus_sql(pitcher_game_grades_view: str) -> SqlText
```

SELECT keeping only the games each pitcher started, with date, season and side.

### `grade_pitcher_games`

```python
def grade_pitcher_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

Grade every pitch with both graders and average the grades per (pitcher, game).

### `build_pitcher_game_plus`

```python
def build_pitcher_game_plus(connection: duckdb.DuckDBPyConnection) -> int
```

Train both graders and materialise ``gold.pitcher_game_plus``; return its row count.

### `pitcher_rolling_plus_metrics_sql`

```python
def pitcher_rolling_plus_metrics_sql() -> SqlText
```

SELECT for ``gold.pitcher_rolling_plus_metrics``: form over each starter's prior starts.

### `build_pitcher_rolling_plus_metrics`

```python
def build_pitcher_rolling_plus_metrics(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``gold.pitcher_rolling_plus_metrics`` and return its row count.

### `quality_report`

```python
def quality_report(connection: duckdb.DuckDBPyConnection) -> PitchPlusQualityReport
```

Compute :class:`PitchPlusQualityReport` (read-only).

### `quality_rules`

```python
def quality_rules(report: PitchPlusQualityReport) -> list[QualityRule]
```

The gates a fresh build must pass.

### `benchmark`

```python
def benchmark(connection: duckdb.DuckDBPyConnection) -> PitchPlusBenchmark
```

Compute :class:`PitchPlusBenchmark` (read-only).

### `build`

```python
def build(rolling_only: bool = False) -> None
```

Build the Stuff+/Location+ tables and enforce their data-quality gates.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
