# `src.tune_windows`

## Purpose

Search for the best feature-window lengths by walk-forward Brier score.

Sweeps the window knobs of the feature pipeline — the team rolling-average window, the
starting-pitcher Statcast window, the bullpen-usage window and the schedule-density
window — one dimension at a time with the others at their defaults. Each candidate
rebuilds the features, prepares the same model frame the notebooks train on (March-May
excluded) and scores the curated feature set with the leakage-safe, season-by-season
:func:`~src.run_models.walk_forward_validation`.

The signal is thin (~0.247 Brier ceiling against a 0.249 base rate), so differences
between windows are often within noise: the report prints each dimension's spread so a
"winner" can be judged. Lower Brier is better.

    python -m src.tune_windows
    python -m src.tune_windows --dims rolling sp        # only some dimensions
    python -m src.tune_windows --feature-set v1         # score the v1 set instead of v2
    python -m src.tune_windows --full-ensemble          # slow: the deployed ensemble
    python -m src.tune_windows --out data/window_sweep.csv

By default candidates are scored with a fast single calibrated HistGradientBoosting
model, which is good enough to *rank* windows.

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `WindowDimension`

```python
WindowDimension = Literal['rolling', 'sp', 'bullpen', 'rest']
```

### `DIMENSIONS`

```python
DIMENSIONS: Final[tuple[WindowDimension, ...]] = ('rolling', 'sp', 'bullpen', 'rest')
```

### `DEFAULT_SEARCH_SPACE`

```python
DEFAULT_SEARCH_SPACE: Final[WindowSearchSpace] = WindowSearchSpace()
```

### `BASELINE_WINDOWS`

```python
BASELINE_WINDOWS: Final[FeatureWindowSettings] = DEFAULT_FEATURE_WINDOWS.model_copy(update={'bullpen_windows': (MODELED_BULLPEN_WINDOW,)})
```

Defaults for the dimensions not being swept (the model uses one bullpen window).

## Classes

### `WindowSearchSpace`

Candidate lengths for each swept window.

*Bases:* `BaseModel`

**Fields:**

- `rolling: tuple[int, ...] = (20, 30, 40, 45, 55, 70, 90, 120, 162)` — Team rolling-average window, in games.
- `sp: tuple[int, ...] = (20, 30, 40, 50, 60, 75, 90)` — Starting-pitcher Statcast window, in starts.
- `bullpen: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 10)` — The single bullpen-usage window the model uses, in games.
- `rest: tuple[int, ...] = (1, 3, 5, 7, 10, 14, 21)` — The single game-density window used per candidate, in days.

#### `candidates`

```python
def candidates(self, dimension: WindowDimension) -> tuple[int, ...]
```

The grid for ``dimension``.

### `WindowSweepResult`

Walk-forward score of one window candidate.

*Bases:* `BaseModel`

**Fields:**

- `dimension: WindowDimension`
- `value: int`
- `brier: float`
- `n_features: int`
- `seconds: float`

## Functions

### `fast_calibrated_model`

```python
def fast_calibrated_model(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels) -> CalibratedClassifierCV
```

A quick, well-calibrated single model — enough to rank windows.

Calibrated through :func:`src.run_models.calibrate_prefit`, the project's one
calibration point, so it raises no scikit-learn deprecation warning.

### `candidate_windows`

```python
def candidate_windows(dimension: WindowDimension, value: int) -> FeatureWindowSettings
```

Baseline windows with ``dimension`` set to ``value``.

### `evaluate_windows`

```python
def evaluate_windows(windows: FeatureWindowSettings, connection: duckdb.DuckDBPyConnection, version: FeatureSetVersion, lineup_features: pd.DataFrame | None, estimator_builder: EstimatorBuilder) -> tuple[float, int]
```

Rebuild the features with ``windows`` and return (mean walk-forward Brier, feature count).

Raises:
    ValueError: If the rebuilt frame lacks a column of the feature set.

### `sweep`

```python
def sweep(dimensions: tuple[WindowDimension, ...], estimator_builder: EstimatorBuilder = fast_calibrated_model, version: FeatureSetVersion = 'v2', search_space: WindowSearchSpace = DEFAULT_SEARCH_SPACE) -> pd.DataFrame
```

Score every candidate of each dimension; one :class:`WindowSweepResult` row per candidate.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
