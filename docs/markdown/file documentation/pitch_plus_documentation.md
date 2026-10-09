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

   The graders are frozen: they train on seasons up to ``GRADER_LAST_TRAINING_SEASON``
   and price with run values from those seasons, so a newly ingested season is graded
   by the same models and never re-grades history.

   * **Stuff+** uses physical characteristics only: velocity, spin, extension,
     movement, release point, the pitch's velocity/movement *difference from the
     fastball the pitcher throws to that batter side*, location-residual approach
     angles and the seam-shifted-wake pair (measured-vs-movement spin-axis deviation,
     from 2020 on, and spin efficiency). It also sees the batter's side, but grades
     every pitch against a fixed same-/opposite-hand mix, so a pitcher's Stuff+ does
     not depend on the lineups he faced. No location, count or outcome.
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

### `OBSERVED_SPIN_AXIS_FIRST_SEASON`

```python
OBSERVED_SPIN_AXIS_FIRST_SEASON: Final[int] = 2020
```

First season whose ``spin_axis`` is measured (Hawk-Eye) rather than derived from movement.

Before it the axis is inferred from the movement itself: in 2018-19 ~89% of fastballs,
sinkers and changeups deviate by < 0.5° from the movement-implied axis, against ~3% from
2021 on. Seam-shifted-wake deviation is therefore NULL before this season.

### `BALL_RADIUS_FT`

```python
BALL_RADIUS_FT: Final[float] = 9.125 / (2 * math.pi) / 12
```

Regulation circumference 9.125 in.

### `LIFT_CONSTANT_PER_FT`

```python
LIFT_CONSTANT_PER_FT: Final[float] = 0.5 * 0.074 * math.pi * BALL_RADIUS_FT ** 2 / 0.3203
```

``K = ρA/2m`` (ft⁻¹) with sea-level air density 0.0740 lb/ft³ and a 5.125 oz ball,
so the Magnus acceleration is ``K·C_L·v²`` (Alan Nathan's trajectory model).

### `MAX_SPIN_EFFICIENCY`

```python
MAX_SPIN_EFFICIENCY: Final[float] = 1.5
```

Cap on the spin-efficiency estimate; fit noise pushes a few pure-backspin pitches past 1.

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

### `BASE_STUFF_FEATURES`

```python
BASE_STUFF_FEATURES: Final[tuple[str, ...]] = ('velo', 'spin', 'ext', 'pfx_x_adj', 'pfx_z', 'rel_x_adj', 'rel_z', 'velo_diff_fb', 'pfx_x_diff_fb', 'pfx_z_diff_fb', 'vaa_adj', 'haa_adj', 'arm_slot', 'mov_total', 'bauer')
```

The original physical Stuff+ inputs (fastball reference pooled over both batter hands).

### `SEAM_FEATURES`

```python
SEAM_FEATURES: Final[tuple[str, ...]] = ('axis_dev', 'spin_eff')
```

Seam-shifted wake: measured-vs-movement spin-axis deviation and estimated spin efficiency.

### `HAND_SPECIFIC_FEATURES`

```python
HAND_SPECIFIC_FEATURES: Final[dict[str, tuple[str, str]]] = {'velo_diff_fb_hand': ('velo_diff_fb_same', 'velo_diff_fb_opp'), 'pfx_x_diff_fb_hand': ('pfx_x_diff_fb_same', 'pfx_x_diff_fb_opp'), 'pfx_z_diff_fb_hand': ('pfx_z_diff_fb_same', 'pfx_z_diff_fb_opp')}
```

Difference from the fastball the pitcher throws to *this* batter hand, and its two
versions (vs same-handed and vs opposite-handed batters) used to grade a pitch against
both hands.

### `ARSENAL_FEATURES`

```python
ARSENAL_FEATURES: Final[tuple[str, ...]] = ('arsenal_types', 'arsenal_velo_spread', 'arsenal_move_spread', 'nearest_move_gap', 'nearest_velo_gap')
```

The pitch's place in the pitcher's season arsenal (see :func:`pitch_features_sql`).

Computed but not used by :data:`STUFF_GRADER`: tested 2026-09-27 on the 2022-2025 holdout,
they barely helped the pitch-level fit (log loss 1.50318 -> 1.50274) but cut year-over-year
Stuff+ from 0.858 to 0.814 and weakened the correlation with next
season's xwOBA allowed (-0.400 -> -0.382) — season-level arsenal constants let the grader
learn the pitcher-season rather than the pitch.

### `ARSENAL_MIN_SHARE`

```python
ARSENAL_MIN_SHARE: Final[float] = 0.03
```

Usage share a pitch type needs in a pitcher-season to count as part of the arsenal.

### `ARSENAL_MIN_PITCHES`

```python
ARSENAL_MIN_PITCHES: Final[int] = 20
```

...and the pitch count, so a handful of early-season pitches cannot form a type.

### `PITCH_GROUPS`

```python
PITCH_GROUPS: Final[dict[str, tuple[str, ...]]] = {'fastball': ('FF', 'SI', 'FC', 'FA'), 'breaking': ('SL', 'ST', 'SV', 'CU', 'KC', 'CS')}
```

Pitch groups for per-group models; every other type (changeups, splitters, forkballs,
screwballs, knuckleballs, eephuses, unknowns) forms the ``offspeed`` group.

### `OFFSPEED_GROUP`

```python
OFFSPEED_GROUP: Final[str] = 'offspeed'
```

### `SAME_HAND_FEATURE`

```python
SAME_HAND_FEATURE: Final[str] = 'same_hand'
```

1 when batter and pitcher are on the same side (the platoon disadvantage for the hitter).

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

### `POOLED_FASTBALL_DIFFERENCES`

```python
POOLED_FASTBALL_DIFFERENCES: Final[tuple[str, ...]] = ('velo_diff_fb', 'pfx_x_diff_fb', 'pfx_z_diff_fb')
```

### `STUFF_FEATURES`

```python
STUFF_FEATURES: Final[tuple[str, ...]] = (*(feature for feature in BASE_STUFF_FEATURES if feature not in POOLED_FASTBALL_DIFFERENCES), *HAND_SPECIFIC_FEATURES, SAME_HAND_FEATURE, *SEAM_FEATURES)
```

The physical inputs with the fastball reference taken per batter hand, the batter's side
and the seam-shifted-wake pair.

Adopted 2026-09-27 over the base set on the 2022-2025 holdout (graders trained on
2016-2021): outcome log loss 1.50733 -> 1.50318, year-over-year Stuff+ 0.858 -> 0.858,
correlation with next season's xwOBA allowed -0.394 -> -0.400, split-half 0.975 -> 0.972.
Seam inputs alone: 1.50565; hand alone: 1.50465.

### `STUFF_GRADER`

```python
STUFF_GRADER: Final[PitchGrader] = PitchGrader(grade_column='stuff_plus', numeric_features=STUFF_FEATURES, count_aware=False, optional_features=('axis_dev',), hand_neutral=True)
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
- `optional_features: tuple[str, ...] = ()` — Inputs that may be NULL (LightGBM routes missing values); every other one is required.
- `hand_neutral: bool = False` — Grade each pitch against a fixed same-/opposite-hand batter mix rather than the batter
    it met, so a pitcher's grade does not depend on the lineups he faced. Requires
    :data:`SAME_HAND_FEATURE` and every :data:`HAND_SPECIFIC_FEATURES` key as inputs.
- `group_models: bool = False` — Fit a separate model pair per pitch group (:data:`PITCH_GROUPS`) instead of one.

    Off for :data:`STUFF_GRADER`: tested 2026-09-27, per-group models fit pitches better
    (holdout log loss 1.50318 -> 1.50063) but lowered year-over-year Stuff+ from 0.858
    to 0.826 and split-half from 0.972 to 0.965 for a marginal gain against next
    season's xwOBA (-0.400 -> -0.405).

#### `feature_columns`

```python
def feature_columns(self) -> list[str]
```

Numeric then categorical model inputs, in training order.

#### `required_columns`

```python
def required_columns(self) -> list[str]
```

Columns a pitch must have to be graded (the hand variants too when hand-neutral).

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

### `spin_efficiency_sql`

```python
def spin_efficiency_sql(alias: str) -> SqlText
```

Transverse / total spin from the mid-flight Magnus acceleration (NULL without spin).

``alias`` must expose the mid-flight velocity ``_vx/_vy/_vz``, the gravity-free
acceleration ``_gx/_gy/_gz`` and the release ``_spin`` (rpm). The Magnus part is the
acceleration perpendicular to the velocity; ``C_L = a_M / (K v²)``, inverted through
``C_L = S / (0.4 + 2.32 S)`` for the spin factor ``S = r·ω / v``.

### `pitch_features_sql`

```python
def pitch_features_sql() -> SqlText
```

One handedness-neutral feature row per gradable pitch.

The fastball reference (``fb_*``) is the pitcher's mean four-seam/sinker/cutter
velocity and movement that season; ``*_diff_fb`` is each pitch's deviation from
it. A pitcher without a fastball that season references himself (difference 0).
The hand-specific reference uses only the fastballs thrown to batters of one side
(falling back to the pooled reference): ``*_diff_fb_same``/``*_diff_fb_opp`` are the
differences a pitch has against same- and opposite-handed batters, and
``*_diff_fb_hand`` the one for the batter it actually met.

Arsenal context (per pitcher-season, both batter sides): ``arsenal_types`` counts the
types thrown at least ``ARSENAL_MIN_SHARE`` of the time and ``ARSENAL_MIN_PITCHES``
times; ``arsenal_velo_spread``/``arsenal_move_spread`` are the usage-weighted standard
deviations of those types' average velocity and movement (inches); ``nearest_move_gap``
is the movement distance from the pitch's type to the closest other arsenal type and
``nearest_velo_gap`` the velocity difference to it (NULL for a one-pitch arsenal).

Seam-shifted wake: ``axis_dev`` is the measured spin axis minus the axis the movement
implies (both mirrored for left-handers; 180° = pure backspin), wrapped to ±180° and
NULL before ``OBSERVED_SPIN_AXIS_FIRST_SEASON``. ``spin_eff`` is transverse over total
spin, the transverse spin recovered from the Magnus acceleration at mid-flight via
Nathan's lift model ``C_L = S / (0.4 + 2.32·S)``.

The approach-angle residual is computed over values the inner layers produce: the
inner layer emits raw VAA/HAA at the front of the plate, the outer layer subtracts
the (pitch type, location bin) mean. The bin means come from the training seasons
only (``GRADER_LAST_TRAINING_SEASON``), so a new season never shifts them; a
(pitch type, bin) never seen in training leaves the residual NULL. The reference
frames differ on purpose: HAA is an arm-side property (mirrored by ``p_throws``)
while ``plate_x_adj`` is stance-mirrored, so the HAA residual bins on the
pitcher-frame ``_plate_x_pit`` to avoid leaving a handedness artefact.

Rows come back in pitch order (game, at-bat, pitch), so the training sample drawn
from them is reproducible.

### `load_pitch_features`

```python
def load_pitch_features(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

Load the per-pitch feature frame, downcast to hold ~5.7M rows lean.

``pitch_type`` keeps only the categories seen in the training seasons.

### `run_value_tables`

```python
def run_value_tables(connection: duckdb.DuckDBPyConnection) -> RunValueTables
```

Derive :class:`RunValueTables` from the training seasons of ``silver.pitches``.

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

### `pitch_groups`

```python
def pitch_groups(pitch_types: pd.Series[str]) -> pd.Series[str]
```

Each pitch's group from :data:`PITCH_GROUPS`, ``offspeed`` for every other type.

### `same_hand_share`

```python
def same_hand_share(training_rows: pd.DataFrame) -> float
```

Share of the training pitches thrown to same-handed batters: the fixed grading mix.

### `as_batter_side`

```python
def as_batter_side(rows: pd.DataFrame, same_side: bool, feature_columns: list[str]) -> pd.DataFrame
```

``rows``' model inputs as if every pitch were thrown to a same- (or opposite-) handed batter.

The side flag is set and each hand-specific fastball difference is taken against the
pitcher's fastball to that side.

### `grade_pitches`

```python
def grade_pitches(pitches: pd.DataFrame, grader: PitchGrader, tables: RunValueTables) -> NDArray[np.float64]
```

Two-stage grade per pitch: ``-xRV`` (higher = better for the pitcher).

Rows missing any of the grader's required features are graded ``NaN`` so they drop
out of a start's mean instead of distorting it (optional features may be missing). A
hand-neutral grader scores each pitch as the training seasons' mix of same- and
opposite-handed batters, so a pitch's grade does not depend on who was at the plate.
Training uses a capped random sample of the training seasons; every complete row is
graded. A grader with ``group_models`` fits one model pair per pitch group
(:data:`PITCH_GROUPS`), sharing the sample cap out by group size.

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

### `single_threaded`

```python
def single_threaded(connection: duckdb.DuckDBPyConnection) -> Iterator[None]
```

Run ``connection`` on one DuckDB thread inside the block, then restore its setting.

Parallel ``sum`` / ``avg`` add their inputs in thread-dependent order, so a float
aggregate can differ in its last bits from run to run. Code whose output must be
bit-for-bit reproducible (a model trained on such aggregates) reads them here.

### `grade_pitcher_games`

```python
def grade_pitcher_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

Grade every pitch with both graders and average the grades per (pitcher, game).

The run-value tables and pitch features are read on one DuckDB thread: Stuff+'s
fastball-difference and approach-angle inputs are float averages that otherwise differ
in their last bits between runs, and the grader turned that into a median 0.3-point
(max 5) run-to-run difference in per-start Stuff+.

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
