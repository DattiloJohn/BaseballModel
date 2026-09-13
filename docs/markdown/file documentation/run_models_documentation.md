# `src.run_models`

## Purpose

Model search, calibration, ensembling and walk-forward evaluation.

:func:`run_all_models` searches a registry of classifiers for the best Brier score under
time-series cross-validation, calibrates each on a held-out slice (Platt/sigmoid and
isotonic, keeping whichever calibrates better on a clean selection slice), builds a
Brier-weighted soft-voting ensemble of the boosters, fits base-rate shrinkage, and
returns everything in a :class:`ModelSearchResult`. :func:`walk_forward_validation`
gives the honest season-by-season estimate. Printing and plotting live in
:mod:`src.reporting`; reliability tables in :mod:`src.calibration_metrics`.

Brier-focused design choices, all made here:

1. the calibration method is chosen per model on a clean selection slice;
2. regularised hyper-parameter spaces are explored by randomised search;
3. ensemble weights minimise Brier rather than averaging;
4. the deployed model is shrunk toward the base rate;
5. weak or slow families are pruned.

## Constants

### `SEED`

```python
SEED: Final[int] = 2025
```

### `CV_SPLITS`

```python
CV_SPLITS: Final[int] = 5
```

### `SCORING`

```python
SCORING: Final[str] = 'neg_brier_score'
```

### `CALIBRATION_SLICE_FRACTION`

```python
CALIBRATION_SLICE_FRACTION: Final[float] = 0.15
```

Share of the training rows (after the fit slice) used to fit calibrators.

### `SELECTION_SLICE_FRACTION`

```python
SELECTION_SLICE_FRACTION: Final[float] = 0.15
```

Final share of the training rows used to choose calibration, weights and shrinkage.

### `CALIBRATION_FRACTION`

```python
CALIBRATION_FRACTION: Final[float] = 0.2
```

Tail share of the training seasons used for calibration in walk-forward evaluation.

### `CALIBRATION_METHODS`

```python
CALIBRATION_METHODS: Final[tuple[str, ...]] = ('sigmoid', 'isotonic')
```

### `SHRINKAGE_IDENTITY_THRESHOLD`

```python
SHRINKAGE_IDENTITY_THRESHOLD: Final[float] = 0.999
```

Shrinkage weights at or above this are treated as no shrinkage.

### `N_JOBS`

```python
N_JOBS: Final[int] = get_settings().runtime.n_jobs
```

CPU cap for model search and permutation importance (env ``BASEBALL_N_JOBS``).

### `DECISION_THRESHOLD`

```python
DECISION_THRESHOLD: Final[float] = 0.534
```

Probability above which a game is called a home win.

The home-win base rate over the modeled games: a home win is called only when the model
is more confident than the home-field prior. Affects accuracy only, never Brier,
log-loss or AUC. Shared by the leaderboard and every ``predict`` so they cannot drift.

### `ENSEMBLE_NAME`

```python
ENSEMBLE_NAME: Final[str] = 'Ensemble (XGB+LGBM+Cat)'
```

### `ENSEMBLE_MEMBERS`

```python
ENSEMBLE_MEMBERS: Final[tuple[str, ...]] = ('XGBoost', 'LightGBM', 'CatBoost')
```

### `Features`

```python
Features: TypeAlias = pd.DataFrame
```

### `Labels`

```python
Labels: TypeAlias = 'pd.Series[int]'
```

### `Probabilities`

```python
Probabilities: TypeAlias = NDArray[np.float64]
```

### `EstimatorBuilder`

```python
EstimatorBuilder: TypeAlias = Callable[[Features, Labels, Features, Labels], ProbabilityModel]
```

``(x_fit, y_fit, x_cal, y_cal) -> fitted, calibrated model``.

### `ParameterGrid`

```python
ParameterGrid: TypeAlias = dict[str, list[object]]
```

## Classes

### `ProbabilityModel`

Anything that returns ``(n, 2)`` class probabilities.

*Bases:* `Protocol`

#### `predict_proba`

```python
def predict_proba(self, features: Features) -> Probabilities
```

Probabilities of (away win, home win) for each row.

### `ProbabilityEnsemble`

Weighted soft vote over already-fitted members' calibrated probabilities.

``weights`` (convex, summing to 1) are optimised for Brier; ``None`` averages.
Every member is calibrated, so the blend stays calibrated while its variance shrinks.

*Bases:* `ClassifierMixin, BaseEstimator`

#### `fit`

```python
def fit(self, features: Features, labels: Labels | None = None) -> ProbabilityEnsemble
```

Mark the ensemble fitted; the members already are.

#### `predict_proba`

```python
def predict_proba(self, features: Features) -> Probabilities
```

Weighted average of the members' class probabilities.

#### `predict`

```python
def predict(self, features: Features) -> NDArray[np.int64]
```

Home win (1) when the blended probability reaches :data:`DECISION_THRESHOLD`.

### `ShrinkageWrapper`

Blend a model's home-win probability toward the base rate.

``p' = weight * p + (1 - weight) * base_rate``. A slightly overconfident model (common
on a low-signal target) scores a lower Brier when shrunk; ``weight = 1`` is the
identity, so the optimiser can always decline to shrink.

*Bases:* `ClassifierMixin, BaseEstimator`

#### `fit`

```python
def fit(self, features: Features, labels: Labels | None = None) -> ShrinkageWrapper
```

Mark the wrapper fitted; the wrapped model already is.

#### `predict_proba`

```python
def predict_proba(self, features: Features) -> Probabilities
```

Class probabilities after shrinkage.

#### `predict`

```python
def predict(self, features: Features) -> NDArray[np.int64]
```

Home win (1) when the shrunk probability reaches :data:`DECISION_THRESHOLD`.

### `ModelSpec`

One model family: an unfitted estimator, its search space and search budget.

*Bases:* `BaseModel`

**Fields:**

- `estimator: object`
- `parameter_space: ParameterGrid | list[ParameterGrid]`
- `search_iterations: int | None` — Randomised-search samples; ``None`` searches the full grid.

### `SelectionSplits`

The training rows split, in time order, into fit, calibration and selection slices.

*Bases:* `NamedTuple`

**Fields:**

- `x_fit: Features`
- `y_fit: Labels`
- `x_cal: Features`
- `y_cal: Labels`
- `x_sel: Features`
- `y_sel: Labels`

### `ModelSearchScore`

The best hyper-parameters found for a family and their cross-validated score.

*Bases:* `BaseModel`

**Fields:**

- `best_params: dict[str, object]`
- `best_cv_negative_brier: float`

### `ShrinkageFit`

Shrinkage weight fitted on the selection slice and the resulting Brier score.

*Bases:* `BaseModel`

**Fields:**

- `weight: float`
- `selection_brier: float`

### `ModelSearchResult`

Everything :func:`run_all_models` produces.

*Bases:* `BaseModel`

**Fields:**

- `best_model_name: str`
- `best_estimator: object` — The deployed winner: calibrated model or ensemble, shrunk when that helped.
- `search_scores: dict[str, ModelSearchScore]`
- `models: dict[str, object]` — Calibrated models plus the ensemble, unshrunk (``model.estimator`` stays reachable).
- `deployed_models: dict[str, object]`
- `shrinkage: dict[str, ShrinkageFit]`
- `test_brier: dict[str, float]` — Deployed-form test Brier per model; the winner is chosen on this.
- `base_rate: float`
- `training_seconds: float`

### `WalkForwardFold`

Out-of-sample metrics for one test season.

*Bases:* `BaseModel`

**Fields:**

- `season: int`
- `n_train: int`
- `n_test: int`
- `accuracy: float`
- `log_loss: float`
- `brier: float`
- `roc_auc: float`

## Functions

### `home_win_probability`

```python
def home_win_probability(model: ProbabilityModel, features: Features) -> Probabilities
```

The model's home-win probability for each row.

### `optimize_ensemble_weights`

```python
def optimize_ensemble_weights(member_probabilities: Sequence[Probabilities], labels: Labels) -> NDArray[np.float64]
```

Convex weights (non-negative, summing to 1) minimising the blend's Brier score.

Falls back to equal weights if the optimiser does not converge.

### `optimize_shrinkage`

```python
def optimize_shrinkage(probabilities: Probabilities, labels: Labels, base_rate: float) -> float
```

Blend weight in [0, 1] minimising the Brier score of ``w*p + (1-w)*base_rate``.

### `build_model_registry`

```python
def build_model_registry() -> dict[str, ModelSpec]
```

Every model family searched by :func:`run_all_models`, in search order.

Capacity budget
---------------
Home-win prediction carries very little signal: the base rate scores ~0.2494 Brier
and the best achievable here is ~0.2440 — about 0.005 of skill in ~13.5k rows. Test
Brier correlates with *train* Brier at r = -0.81 across families: every model that
fit the training set harder generalised worse, and a plain LDA beat every boosted
ensemble. So depth is capped at 2-3, leaves must hold hundreds of games, and L2
starts where older spaces ended. On a temporal holdout that cut the train/test Brier
gap ~3x while improving test Brier only ~0.0003 (about one standard error): the aim
is stable, trustworthy selection; the remaining headroom (the market scores ~0.2402)
lives in features, not hyper-parameters.

Search budget
-------------
``search_iterations`` scales with each space, since randomised search samples a
fixed number of points however large the grid. Every booster space includes a
"refuse the split" control (``gamma`` / ``min_split_gain`` / ``ccp_alpha``): on a
target this weak the best decision is often not to split. Internal early stopping is
absent on purpose — scikit-learn draws its validation slice at random, which would
let the stopping rule peek across the time boundary the CV enforces.

### `split_for_selection`

```python
def split_for_selection(x_train: Features, y_train: Labels) -> SelectionSplits
```

Split the training rows by position into fit / calibration / selection slices.

### `make_search`

```python
def make_search(spec: ModelSpec, cv: TimeSeriesSplit) -> GridSearchCV | RandomizedSearchCV
```

Full grid search for small spaces, randomised search otherwise.

### `search_models`

```python
def search_models(registry: Mapping[str, ModelSpec], x_fit: Features, y_fit: Labels, cv: TimeSeriesSplit) -> dict[str, GridSearchCV | RandomizedSearchCV]
```

Fit every family's hyper-parameter search on the fit slice.

### `calibrate_best_estimators`

```python
def calibrate_best_estimators(searches: Mapping[str, GridSearchCV | RandomizedSearchCV], splits: SelectionSplits) -> dict[str, CalibratedClassifierCV]
```

Refit each best estimator and keep its better calibration (sigmoid or isotonic).

Calibrators are fit on the calibration slice and compared on the selection slice.
Each calibrated model wraps one prefit estimator, so ``model.estimator`` stays
available for tree feature importances.

### `weighted_booster_ensemble`

```python
def weighted_booster_ensemble(models: Mapping[str, ProbabilityModel], splits: SelectionSplits) -> ProbabilityEnsemble | None
```

Brier-weighted soft vote of the calibrated boosters (``None`` if fewer than two).

### `fit_shrinkage`

```python
def fit_shrinkage(models: Mapping[str, ProbabilityModel], splits: SelectionSplits, base_rate: float) -> dict[str, ShrinkageFit]
```

Per-model shrinkage weight fitted on the selection slice (never the test set).

### `deploy_with_shrinkage`

```python
def deploy_with_shrinkage(models: Mapping[str, ProbabilityModel], shrinkage: Mapping[str, ShrinkageFit], base_rate: float, splits: SelectionSplits) -> dict[str, ProbabilityModel]
```

Wrap each model in its shrinkage unless the fitted weight is effectively 1.

### `run_all_models`

```python
def run_all_models(x_train: Features, x_test: Features, y_train: Labels, y_test: Labels) -> ModelSearchResult
```

Search, calibrate, ensemble and shrink every model; pick the best by test Brier.

The winner is chosen on the *test* set, so its test Brier is optimistically biased
(best of k on the holdout) — a "who won the holdout" report, not a generalisation
estimate; use :func:`walk_forward_validation` for that. Calibration and shrinkage
are still fit only on the selection slice; choosing by
``shrinkage[name].selection_brier`` would restore leakage-free selection.

### `default_ensemble_estimators`

```python
def default_ensemble_estimators() -> dict[str, object]
```

Fixed, sensible configurations for the three ensemble boosters.

Good defaults rather than a per-fold search, so walk-forward stays fast while still
evaluating the deployed ensemble approach. Threads are capped at :data:`N_JOBS`; with
the default cap of 4 the walk-forward results and 2024 predictions are identical to
all-core training.

### `build_calibrated_ensemble`

```python
def build_calibrated_ensemble(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels, estimators: Mapping[str, object] | None = None) -> ProbabilityEnsemble
```

Fit each booster, sigmoid-calibrate it on the calibration slice, weight the vote.

Mirrors :func:`run_all_models` (sigmoid calibration, Brier-optimised weights) so
walk-forward reflects the deployed modelling choices.

### `fill_with_training_medians`

```python
def fill_with_training_medians(x_fit: Features, *others: Features) -> tuple[Features, ...]
```

Fill missing values with the fit slice's medians (then 0 for all-missing columns).

### `evaluate_fold`

```python
def evaluate_fold(test_season: int, train: tuple[Features, Labels], test: tuple[Features, Labels], estimator_builder: EstimatorBuilder, calibration_fraction: float) -> WalkForwardFold
```

Train on the earlier seasons (time-ordered fit/calibration split) and score one season.

### `walk_forward_validation`

```python
def walk_forward_validation(features: Features, labels: Labels, seasons: pd.Series[int], estimator_builder: EstimatorBuilder = build_calibrated_ensemble, min_train_seasons: int = 1, calibration_fraction: float = CALIBRATION_FRACTION) -> pd.DataFrame
```

Expanding-window, season-by-season out-of-sample evaluation.

Each season after the first ``min_train_seasons`` is scored by a model trained on
every earlier season and calibrated on the tail of that training data — showing
whether the edge is stable across seasons or one lucky split.

Args:
    features: Feature columns.
    labels: Home-win labels aligned to ``features``.
    seasons: Each row's season, aligned to ``features``.
    estimator_builder: Builds the fitted model; defaults to the deployed ensemble.
    min_train_seasons: Seasons that must precede the first test season.
    calibration_fraction: Tail share of the training rows used for calibration.

Returns:
    One row per test season (indexed by season) with
    ``n_train, n_test, accuracy, log_loss, brier, roc_auc``.
