# `src.reporting`

## Purpose

Console reports and plots for model search, calibration, importance and walk-forward.

Library modules compute; this module presents. Everything here prints or draws and
returns the tables it shows, so notebooks can keep working with them.

## Constants

### `TREE_MODEL_NAMES`

```python
TREE_MODEL_NAMES: Final[tuple[str, ...]] = ('XGBoost', 'LightGBM', 'CatBoost', 'Random Forest', 'Gradient Boosting', 'AdaBoost')
```

Families whose calibrated wrapper exposes ``estimator.feature_importances_``.

### `TOP_FEATURES`

```python
TOP_FEATURES: Final[int] = 20
```

### `PERMUTATION_REPEATS`

```python
PERMUTATION_REPEATS: Final[int] = 10
```

### `CALIBRATION_PLOT_BINS`

```python
CALIBRATION_PLOT_BINS: Final[int] = 20
```

### `SWEEP_NOISE_SPREAD`

```python
SWEEP_NOISE_SPREAD: Final[float] = 0.0005
```

A walk-forward Brier spread below this across a window dimension is within noise.

### `LEADERBOARD_COLUMNS`

```python
LEADERBOARD_COLUMNS: Final[tuple[str, ...]] = ('model', 'test_brier', 'test_logloss', 'test_acc', 'test_auc', 'train_brier', 'train_logloss', 'train_acc', 'brier_gap', 'acc_gap')
```

## Classes

*(none)*

## Functions

### `model_leaderboard`

```python
def model_leaderboard(models: Mapping[str, ProbabilityModel], x_test: Features, y_test: Labels, x_train: Features | None = None, y_train: Labels | None = None) -> pd.DataFrame
```

Every model ranked by test Brier (the metric optimised and selected on).

With training data, in-sample metrics and the train/test gaps are added: a model that
separates the two by more than a couple of points is fitting noise.

### `print_model_leaderboard`

```python
def print_model_leaderboard(table: pd.DataFrame, y_test: Labels, y_train: Labels | None = None) -> None
```

Print :func:`model_leaderboard` with the base-rate baseline.

### `plot_roc_and_calibration`

```python
def plot_roc_and_calibration(models: Mapping[str, ProbabilityModel], x_test: Features, y_test: Labels) -> None
```

ROC curves and reliability diagrams for every model.

### `print_model_search_report`

```python
def print_model_search_report(result: ModelSearchResult, x_train: Features, x_test: Features, y_train: Labels, y_test: Labels, plot: bool = True) -> pd.DataFrame
```

Print the winner, the leaderboard and the deployed Brier; plot the curves.

Returns:
    The leaderboard table.

### `print_calibration_report`

```python
def print_calibration_report(summary: pd.DataFrame, reliability_curve: pd.DataFrame, best_model_name: str, market_games: int, test_games: int) -> None
```

Print the calibration summary (with the market reference) and the best model's curve.

### `print_walk_forward`

```python
def print_walk_forward(folds: pd.DataFrame, labels: Labels) -> None
```

Print walk-forward results with their mean and the base-rate baseline.

### `tree_feature_importances`

```python
def tree_feature_importances(models: Mapping[str, object], columns: Sequence[str]) -> dict[str, pd.Series[float]]
```

Raw split importances of each tree family's underlying (uncalibrated) estimator.

### `plot_tree_feature_importances`

```python
def plot_tree_feature_importances(importances: Mapping[str, pd.Series[float]]) -> None
```

One horizontal bar chart of importances per tree family.

### `consensus_importance`

```python
def consensus_importance(importances: Mapping[str, pd.Series[float]]) -> pd.DataFrame
```

Importances normalised per family, with their mean and spread across families.

### `report_consensus_importance`

```python
def report_consensus_importance(table: pd.DataFrame) -> None
```

Print and plot the top consensus importances with their spread.

### `permutation_importance_table`

```python
def permutation_importance_table(models: Mapping[str, object], x_test: Features, y_test: Labels, n_jobs: int) -> pd.DataFrame
```

Mean Brier improvement from each feature, per model and averaged, best first.

### `report_permutation_importance`

```python
def report_permutation_importance(table: pd.DataFrame) -> pd.Series[float]
```

Print and plot the top permutation importances; return the harmful features.

### `print_backtest_report`

```python
def print_backtest_report(games: pd.DataFrame, settings: backtest.BacktestSettings) -> None
```

Print band coverage, band Brier (model vs market), the value-bet tables and the baseline.

### `print_sweep_report`

```python
def print_sweep_report(results: pd.DataFrame) -> None
```

Best window per dimension, with the spread that says whether the choice matters.
