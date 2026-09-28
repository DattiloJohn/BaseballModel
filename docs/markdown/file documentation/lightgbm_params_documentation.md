# `src.lightgbm_params`

## Purpose

Validated LightGBM hyper-parameters for the pitch-level graders.

``pitch_plus`` (Stuff+/Location+) and ``swing_decision`` (Swing Decision+) each train
LightGBM models on millions of pitches. Their hyper-parameters are declared as
:class:`LightGBMParams` so a typo or wrong type fails at import time rather than being
silently ignored by LightGBM's ``**kwargs``.

The graders are **frozen**: they learn only from seasons up to
:data:`GRADER_LAST_TRAINING_SEASON`, and every reference statistic they grade against
(run-value prices, approach-angle residual means, plus scales, category lists) comes
from those seasons too. Ingesting a new season therefore grades it with the same
models and never rewrites the grades of games already in the warehouse, and training
is deterministic, so a rebuild reproduces them.

## Constants

### `SILENT`

```python
SILENT: Literal[-1] = -1
```

LightGBM ``verbose`` level that suppresses training output.

### `GRADER_LAST_TRAINING_SEASON`

```python
GRADER_LAST_TRAINING_SEASON: Final[int] = 2021
```

Last season the graders train on and take their reference statistics from.

``pitch_tunnel`` fixes its 0–100 scale and percentiles on the same seasons.

Matches the project's tuning cutoff, so grades for 2022 onward are out-of-sample.
Changing it retrains the graders and rewrites every grade.

## Classes

### `LightGBMParams`

Hyper-parameters shared by the grader regressors and classifiers.

*Bases:* `BaseModel`

**Fields:**

- `objective: Literal['regression', 'multiclass', 'binary']`
- `n_estimators: int`
- `learning_rate: float`
- `num_leaves: int`
- `min_child_samples: int`
- `subsample: float`
- `subsample_freq: int`
- `colsample_bytree: float`
- `reg_lambda: float`
- `random_state: int`
- `num_class: int | None = None` — Number of outcome classes; required for, and only used by, ``multiclass``
    (``binary`` needs none).

#### `regressor`

```python
def regressor(self, n_jobs: int) -> lgb.LGBMRegressor
```

A new, unfitted ``LGBMRegressor`` with these parameters.

#### `classifier`

```python
def classifier(self, n_jobs: int) -> lgb.LGBMClassifier
```

A new, unfitted ``LGBMClassifier`` (multiclass or binary) with these parameters.

## Functions

### `frozen_categories`

```python
def frozen_categories(values: pd.Series[str], training_rows: pd.Series[bool]) -> pd.Series[pd.CategoricalDtype]
```

``values`` as a categorical whose categories are those seen in the training rows.

A value first seen after the training seasons becomes ``NaN`` (so the row is left
ungraded) instead of adding a category that would renumber the others.
