# `src.swing_decision`

## Purpose

Swing Decision+ — did the hitter make the higher-value swing/take choice?

A SEAGER-style plate-discipline metric (cf. Robert Orr, Baseball Prospectus). For every
pitch, two models estimate the expected run value of *swinging* and of *taking*; the
hitter is credited with the value of the choice he made minus the value of the one he
did not. Both sides are model expectations rather than the pitch's actual outcome, so
the metric is free of outcome luck.

Scope: the swing-timing ("commitment") component of the original idea is not built.
Statcast exposes no commit time, and bat tracking exists only for ~2023-24 — too
sparse to roll across 2016-24.

Pipeline
--------
1. Two LightGBM regressors on ``delta_run_exp`` (batter's perspective): one trained on
   pitches the batter swung at, one on pitches he took. Features are location (plate x
   mirrored by stance, plate z, zone-normalised height), count, movement and pitch type
   — never the outcome. Both models score every pitch. They are frozen: trained on
   seasons up to ``GRADER_LAST_TRAINING_SEASON`` only, so a newly ingested season is
   scored by the same models and never re-scores history.
2. ``decision value = EV(chosen) - EV(alternative)`` per pitch, averaged per
   (batter, game) overall and for splits (chase, in-zone, two-strike, pitch class,
   takes), then scaled to 100 = the training seasons' average, +10 = one of their
   standard deviations.
3. ``gold.swing_decision_game``     per (batter, game) scores and swing/chase rates.
4. ``gold.swing_decision_rolling``  lag-1 rolling means over each hitter's prior games.
5. ``gold.swing_decision_lineup``   per (game, side) batting-order-weighted lineup
   scores from the actual starting nine — the model-ready team feature.

The run-value models are pitch-context descriptors that never see the win label; the
leakage boundary for the win model is the lag-1 rolling table.

CLI
---
    python -m src.swing_decision                 # train models and build all tables
    python -m src.swing_decision --rolling-only  # rebuild rolling + lineup tables only
    python -m src.swing_decision --check         # data-quality report, no writes
    python -m src.swing_decision --benchmark     # correlations with hitter metrics

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/swing_decision.py', 'src/lightgbm_params.py', 'src/sql_helpers.py', 'src/functions.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.swing_decision'
```

### `TARGET_COLUMN`

```python
TARGET_COLUMN: Final[str] = 'delta_run_exp'
```

Run value of the pitch from the batter's perspective (higher = better for the hitter).

### `STRIKE_ZONE_HALF_WIDTH_FT`

```python
STRIKE_ZONE_HALF_WIDTH_FT: Final[float] = 0.83
```

Half the plate plus a ball's width; the vertical zone comes from ``sz_bot``/``sz_top``.

### `SWING_DECISIONS`

```python
SWING_DECISIONS: Final[tuple[str, ...]] = ('swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip', 'hit_into_play')
```

### `TAKE_DECISIONS`

```python
TAKE_DECISIONS: Final[tuple[str, ...]] = ('ball', 'called_strike', 'blocked_ball', 'hit_by_pitch')
```

Bunts, pitchouts and automatic calls are in neither set: they are not real decisions.

### `FASTBALL_TYPES`

```python
FASTBALL_TYPES: Final[tuple[str, ...]] = ('FF', 'SI', 'FC')
```

### `BREAKING_TYPES`

```python
BREAKING_TYPES: Final[tuple[str, ...]] = ('SL', 'CU', 'ST', 'SV', 'KC')
```

### `OFFSPEED_TYPES`

```python
OFFSPEED_TYPES: Final[tuple[str, ...]] = ('CH', 'FS')
```

### `NUMERIC_FEATURES`

```python
NUMERIC_FEATURES: Final[list[str]] = ['plate_x_adj', 'plate_z', 'plate_z_norm', 'balls', 'strikes', 'pfx_x_adj', 'pfx_z']
```

### `CATEGORICAL_FEATURES`

```python
CATEGORICAL_FEATURES: Final[list[str]] = ['pitch_type', 'p_throws']
```

### `MODEL_FEATURES`

```python
MODEL_FEATURES: Final[list[str]] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
```

### `TRAINING_SAMPLE_ROWS`

```python
TRAINING_SAMPLE_ROWS: Final[int] = 1500000
```

Cap on training rows per model (RAM/CPU); every pitch is still scored.

### `SAMPLE_RANDOM_STATE`

```python
SAMPLE_RANDOM_STATE: Final[int] = 17
```

### `RUN_VALUE_MODEL_PARAMS`

```python
RUN_VALUE_MODEL_PARAMS: Final[LightGBMParams] = LightGBMParams(objective='regression', n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=17)
```

### `GAME_SCORES`

```python
GAME_SCORES: Final[dict[str, str]] = {'dv_all': 'decision_quality_plus', 'dv_ooz': 'chase_decision_plus', 'dv_iz': 'zone_decision_plus', 'dv_2k': 'two_strike_decision_plus', 'dv_fb': 'fb_decision_plus', 'dv_bb': 'bb_decision_plus', 'dv_os': 'os_decision_plus', 'dv_take': 'take_quality_plus'}
```

Per-game mean decision value of each split -> published plus score (higher = better).

### `ROLLING_METRICS`

```python
ROLLING_METRICS: Final[list[str]] = ['decision_quality_plus', 'chase_decision_plus', 'two_strike_decision_plus', 'take_quality_plus']
```

### `ROLLING_WINDOWS`

```python
ROLLING_WINDOWS: Final[RollingWindowSpec] = RollingWindowSpec(entity_column='batter_id', window_sizes=(3, 5, 10, 25, 45))
```

### `LINEUP_METRICS`

```python
LINEUP_METRICS: Final[list[str]] = ['rolling_decision_quality_plus_season', 'rolling_decision_quality_plus_10', 'rolling_decision_quality_plus_45', 'rolling_chase_decision_plus_season', 'rolling_chase_decision_plus_45', 'rolling_two_strike_decision_plus_season', 'rolling_two_strike_decision_plus_45', 'rolling_take_quality_plus_season', 'rolling_take_quality_plus_45']
```

Rolling hitter scores aggregated to the lineup (season plus short/long form windows).

### `MIN_LINEUP_HITTERS`

```python
MIN_LINEUP_HITTERS: Final[int] = 7
```

Hitters that must carry a value before a lineup aggregate is published.

A batting-order-weighted mean over 4 of 9 hitters still returns a number and would
reach the model looking as reliable as a full lineup. Below the floor the value is
NULL, which the model median-fills. Seven of nine hitters cover ~78% of a side's PAs.

### `UNKNOWN_SLOT_WEIGHT`

```python
UNKNOWN_SLOT_WEIGHT: Final[float] = 4.0
```

Weight for a batting-order slot outside 1-9 (not expected in clean lineups).

### `QUALITY_ZERO_CHECKS`

```python
QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = ('duplicate_game_rows', 'duplicate_rolling_rows', 'first_game_with_rolling_value', 'season_reset_broken', 'games_without_two_lineup_sides', 'thin_lineups_with_value')
```

## Classes

### `SwingDecisionQualityReport`

Leakage and sanity checks on the Swing Decision+ tables.

*Bases:* `BaseModel`

**Fields:**

- `game_rows: int`
- `rolling_rows: int`
- `lineup_rows: int`
- `batters: int`
- `duplicate_game_rows: int`
- `duplicate_rolling_rows: int`
- `first_game_with_rolling_value: int` — A hitter's first career game must have NULL rolling values.
- `season_reset_broken: int` — First game of a later season must have NULL season-to-date but a career value.
- `mean_decision_quality_plus: float | None`
- `games_with_both_lineup_sides: int`
- `games_without_two_lineup_sides: int`
- `thin_lineups_with_value: int` — Lineups below :data:`MIN_LINEUP_HITTERS` hitters that still carry a value.
- `lineups_below_hitter_floor: int`

### `SwingDecisionBenchmark`

Does Decision Quality+ track hitter quality, and how much of it is new vs wOBA?

*Bases:* `BaseModel`

**Fields:**

- `decision_vs_woba: float | None`
- `decision_vs_xwoba: float | None`
- `decision_vs_strikeout_rate: float | None`
- `decision_vs_walk_rate: float | None`
- `decision_share_orthogonal_to_woba_pct: float | None` — ``100 * (1 - r^2)`` with wOBA: the share of the score's variance wOBA misses.
- `chase_plus_vs_chase_rate: float | None`

## Functions

### `pitch_decisions_sql`

```python
def pitch_decisions_sql() -> SqlText
```

One row per genuine swing/take decision with its model features and run value.

Rows come back in pitch order (game, at-bat, pitch), so the training sample drawn
from them is reproducible.

### `load_pitch_decisions`

```python
def load_pitch_decisions(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

Load the decision frame with categorical and float32 columns to keep it lean.

The categorical features keep only the categories seen in the training seasons.

### `has_complete_features`

```python
def has_complete_features(decisions: pd.DataFrame) -> NDArray[np.bool_]
```

Rows whose model features are all present; only these are trained on or scored.

### `fit_run_value_model`

```python
def fit_run_value_model(decisions: pd.DataFrame, training_rows: NDArray[np.bool_]) -> lgb.LGBMRegressor
```

Fit a run-value regressor on the selected rows (swings or takes).

Args:
    decisions: Frame from :func:`load_pitch_decisions`.
    training_rows: Boolean mask of the rows to train on. The sample is drawn by
        position, so the same rows in the same order always give the same sample.

### `decision_values`

```python
def decision_values(decisions: pd.DataFrame, swing_model: lgb.LGBMRegressor, take_model: lgb.LGBMRegressor) -> NDArray[np.float64]
```

``EV(chosen) - EV(alternative)`` per pitch; positive means the better choice.

Rows with a missing feature get ``NaN``.

### `add_decision_splits`

```python
def add_decision_splits(decisions: pd.DataFrame, values: NDArray[np.float64]) -> pd.DataFrame
```

Attach the decision value, its split versions and the swing-rate indicators.

A split column is ``NaN`` outside its split so the per-game mean skips it.

### `to_plus_scale`

```python
def to_plus_scale(raw_values: pd.Series[float], reference: pd.Series[float] | None = None) -> pd.Series[float]
```

Scale to 100 = mean and +10 = one standard deviation, clipped to 40-160.

Args:
    raw_values: Values to scale.
    reference: Values whose mean and standard deviation define the scale; defaults
        to ``raw_values`` themselves.

### `aggregate_game_decisions`

```python
def aggregate_game_decisions(decisions: pd.DataFrame) -> pd.DataFrame
```

Per (batter, game): each split's mean decision value as a plus score, plus rates.

The plus scale is set by the training seasons (``GRADER_LAST_TRAINING_SEASON``).

### `score_game_decisions`

```python
def score_game_decisions(decisions: pd.DataFrame) -> pd.DataFrame
```

Train both run-value models on the training seasons and return the per-game scores.

### `build_swing_decision_game`

```python
def build_swing_decision_game(connection: duckdb.DuckDBPyConnection) -> int
```

Train, score and materialise ``gold.swing_decision_game``; return its row count.

### `swing_decision_rolling_sql`

```python
def swing_decision_rolling_sql() -> SqlText
```

SELECT for ``gold.swing_decision_rolling``: means over each hitter's prior games.

### `build_swing_decision_rolling`

```python
def build_swing_decision_rolling(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``gold.swing_decision_rolling`` and return its row count.

### `swing_decision_lineup_sql`

```python
def swing_decision_lineup_sql() -> SqlText
```

SELECT for ``gold.swing_decision_lineup``: batting-order-weighted lineup scores.

The posted lineup is LEFT JOINed to the rolling table so every side yields a row even
when no hitter has a rolling value — a missing *value*, not a missing *row*. The
hitter floor is counted per metric because coverage differs between windows (a
season-to-date value exists earlier than a 45-game one). The lineup is known before
first pitch and the hitter stats are lag-1, so the aggregate is leakage-safe.

### `build_swing_decision_lineup`

```python
def build_swing_decision_lineup(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``gold.swing_decision_lineup`` and return its row count.

### `quality_report`

```python
def quality_report(connection: duckdb.DuckDBPyConnection) -> SwingDecisionQualityReport
```

Compute :class:`SwingDecisionQualityReport` (read-only).

### `benchmark`

```python
def benchmark(connection: duckdb.DuckDBPyConnection) -> SwingDecisionBenchmark
```

Compute :class:`SwingDecisionBenchmark` (read-only).

### `build`

```python
def build(rolling_only: bool = False) -> None
```

Build the Swing Decision+ tables and enforce their data-quality gates.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.

## Change of 2026-10-11: start-time ordering

The rolling table (`gold.swing_decision_rolling`) is built by `rolling_table_sql`, which now orders
each batter's games by start time (see `sql_helpers_documentation.md`). The table's quality checks
use the same order. About 2,736 game rows were rolled in the wrong order before; on the working copy
the season-reset check fell from 7 violations to 0. `gold.swing_decision_lineup` and the lineup
Swing Decision+ columns in the V2 baseline depend on this table, so they changed too.
