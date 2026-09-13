# `src.lightgbm_params`

## Purpose

Validated LightGBM hyper-parameters for the pitch-level graders.

``pitch_plus`` (Stuff+/Location+) and ``swing_decision`` (Swing Decision+) each train
LightGBM models on millions of pitches. Their hyper-parameters are declared as
:class:`LightGBMParams` so a typo or wrong type fails at import time rather than being
silently ignored by LightGBM's ``**kwargs``.

## Constants

### `SILENT`

```python
SILENT: Literal[-1] = -1
```

LightGBM ``verbose`` level that suppresses training output.

## Classes

### `LightGBMParams`

Hyper-parameters shared by the grader regressors and classifiers.

*Bases:* `BaseModel`

**Fields:**

- `objective: Literal['regression', 'multiclass']`
- `n_estimators: int`
- `learning_rate: float`
- `num_leaves: int`
- `min_child_samples: int`
- `subsample: float`
- `subsample_freq: int`
- `colsample_bytree: float`
- `reg_lambda: float`
- `random_state: int`
- `num_class: int | None = None` — Number of outcome classes; required for, and only used by, ``multiclass``.

#### `regressor`

```python
def regressor(self, n_jobs: int) -> lgb.LGBMRegressor
```

A new, unfitted ``LGBMRegressor`` with these parameters.

#### `classifier`

```python
def classifier(self, n_jobs: int) -> lgb.LGBMClassifier
```

A new, unfitted multiclass ``LGBMClassifier`` with these parameters.

## Functions

*(none)*
