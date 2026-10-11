# `src.run_models`

## Purpose

Model search, calibration, ensembling and walk-forward evaluation.

:func:`run_all_models` searches a registry of classifiers for the best Brier score under
time-series cross-validation, calibrates each on a held-out slice (Platt/sigmoid and
isotonic, keeping whichever calibrates better on a clean selection slice), builds a
Brier-weighted soft-voting ensemble of the boosters, fits base-rate shrinkage, picks the
winner on the selection slice and returns everything — with each model's test Brier as an
honest holdout score — in a :class:`ModelSearchResult`. :func:`walk_forward_validation`
gives the season-by-season estimate. Printing and plotting live in
:mod:`src.reporting`; reliability tables in :mod:`src.calibration_metrics`.

Brier-focused design choices, all made here:

1. the calibration method is chosen per model on a clean selection slice;
2. regularised hyper-parameter spaces are explored by randomised search;
3. ensemble weights minimise Brier rather than averaging;
4. the deployed model is shrunk toward the base rate;
5. the winner is chosen on the selection slice, never on the test set.

Every split is positional, so the rows must be in time order (the model frame is sorted
by game time).

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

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
CALIBRATION_SLICE_FRACTION: Final[float] = 0.2
```

Share of the training rows (after the fit slice) used to fit calibrators.

### `SELECTION_SLICE_FRACTION`

```python
SELECTION_SLICE_FRACTION: Final[float] = 0.2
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

A fixed historical home-win base rate (June–September games), not recomputed from the
data: a home win is called only when the model is more confident than the home-field
prior. Affects accuracy only, never Brier, log-loss or AUC. Shared by the leaderboard and
every ``predict`` so they cannot drift.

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

### `SHALLOW_CAPACITY`

```python
SHALLOW_CAPACITY: Final[BoosterCapacity] = BoosterCapacity()
```

### `STUMP_CAPACITY`

```python
STUMP_CAPACITY: Final[BoosterCapacity] = BoosterCapacity(xgboost_max_depth=1, lightgbm_num_leaves=2, catboost_depth=1)
```

Depth-1 trees (one split each): an additive model with no feature interactions.

### `EnsembleCapacity`

```python
EnsembleCapacity: TypeAlias = Literal['stumps', 'shallow', 'deep']
```

### `DEFAULT_ENSEMBLE_CAPACITY`

```python
DEFAULT_ENSEMBLE_CAPACITY: Final[EnsembleCapacity] = 'stumps'
```

Booster preset for walk-forward and the backtest.

Each step was adopted on 2026-09-27 under the pre-registered rule (choose on 2017-2021,
confirm on 2022-2025, June-September, paired date-block bootstrap), V2 walk-forward Brier:

* ``deep`` -> ``shallow``: 0.24465 -> 0.24143 (-0.0032, CI -0.0045..-0.0020, 4/4 seasons)
  on 2017-2021; 0.24455 -> 0.24264 (-0.0019, CI -0.0028..-0.0010, 4/4) on 2022-2025.
* ``shallow`` -> ``stumps`` (depth-1 trees, same leaf sizes): 0.24143 -> 0.24082 (-0.0006,
  CI -0.0012..-0.0001, 3/4) and 0.24264 -> 0.24208 (-0.0006, CI -0.0010..-0.0001, 4/4).
  Smaller minimum leaves (XGBoost 50/20, LightGBM 100/50) did worse at either depth.

``shallow`` and ``deep`` are kept to reproduce results recorded before each change.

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

Raises:
    ValueError: If the ensemble has no members.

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
- `search_iterations: PositiveInt | None` — Randomised-search samples; ``None`` searches the full grid.

### `SelectionSplits`

The training rows split, in time order, into fit, calibration and selection slices.

A ``NamedTuple`` rather than a Pydantic model: its fields are pandas objects, which
Pydantic could only pass through unvalidated.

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

- `best_model_name: str` — The model with the lowest deployed-form Brier on the selection slice.
- `best_estimator: object` — The deployed winner: calibrated model or ensemble, shrunk when that helped.
- `search_scores: dict[str, ModelSearchScore]`
- `models: dict[str, object]` — Calibrated models plus the ensemble, unshrunk (``model.estimator`` stays reachable).
- `deployed_models: dict[str, object]`
- `shrinkage: dict[str, ShrinkageFit]`
- `test_brier: dict[str, float]` — Deployed-form test Brier per model: an honest holdout score, never used to choose.
- `base_rate: float`
- `training_seconds: float`

### `BoosterCapacity`

Tree size and minimum leaf size of the ``shallow`` walk-forward boosters.

CatBoost's default symmetric trees have no minimum leaf size, so only its depth is set.

*Bases:* `BaseModel`

**Fields:**

- `xgboost_max_depth: PositiveInt = 2`
- `lightgbm_num_leaves: int = Field(default=7, ge=2)` — 2 leaves = a stump (depth 1); LightGBM grows leaf-wise, so leaves, not depth, cap size.
- `catboost_depth: PositiveInt = 3`
- `xgboost_min_child_weight: float = Field(default=100.0, gt=0)` — Minimum hessian per leaf; with p ≈ 0.5 each game adds ~0.25, so 100 ≈ 400 games.
- `lightgbm_min_child_samples: PositiveInt = 200`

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
ensemble. So the boosters' depth stays mostly shallow (LightGBM/CatBoost/HGB at 1-4
or their leaf caps; XGBoost at 1-3 or its default 6 via ``max_depth=None``), leaves
must hold hundreds of games, and L2 starts where older spaces ended. Random Forest and
Gradient Boosting also sample deep trees (``max_depth`` up to 20 and 40) but only with
large leaves (``min_samples_leaf`` >= 50); AdaBoost boosts trees of depth 1-3 with the
same leaf floor (widening it to 1600 trees and 25-game leaves scored no better
and tripled the search time, 2026-10-06). On a temporal holdout the shallow spaces
cut the train/test Brier gap ~3x while improving test Brier only ~0.0003 (about one
standard error): the aim is stable, trustworthy selection; the remaining headroom
(the market scores ~0.2402) lives in features, not hyper-parameters.

Search budget
-------------
``search_iterations`` scales with each space, since randomised search samples a
fixed number of points however large the grid. Every booster space includes a
"refuse the split" control (``gamma`` / ``min_split_gain`` / ``ccp_alpha``): on a
target this weak the best decision is often not to split. Internal early stopping is
off for every tree family, because scikit-learn draws its validation slice at random;
only the MLP uses it (see :func:`_neural_specs` for the trade-off).

### `split_for_selection`

```python
def split_for_selection(x_train: Features, y_train: Labels) -> SelectionSplits
```

Split the training rows by position into fit / calibration / selection slices.

Raises:
    ValueError: If a slice would be empty (too few training rows).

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

``ConvergenceWarning`` is silenced here only: the MLP's stopping rule usually ends
training before ``max_iter``, and a warning when it does not is expected, not news.

### `calibrate_prefit`

```python
def calibrate_prefit(estimator: object, method: str, x_cal: Features, y_cal: Labels) -> CalibratedClassifierCV
```

Calibrate an already-fitted estimator on ``(x_cal, y_cal)`` without refitting it.

The single place calibration is built. It still uses ``cv="prefit"``, deprecated in
scikit-learn 1.6 and removed in 1.8 (the warning is silenced here only). Its
replacement, ``CalibratedClassifierCV(FrozenEstimator(estimator))``, fits the sigmoid
to a marginally different optimum — XGBoost's calibrated probabilities move by up to
7e-8 (checked 2026-09-27) — so it is not adopted yet to keep every recorded result
reproducible; switch here before upgrading to 1.8.

### `underlying_estimator`

```python
def underlying_estimator(model: CalibratedClassifierCV) -> object
```

The fitted estimator inside a :func:`calibrate_prefit` model.

### `calibrate_best_estimators`

```python
def calibrate_best_estimators(searches: Mapping[str, GridSearchCV | RandomizedSearchCV], splits: SelectionSplits) -> dict[str, CalibratedClassifierCV]
```

Keep each best estimator's better calibration (sigmoid or isotonic).

The searches' ``best_estimator_`` is already refitted on the fit slice (``refit=True``),
so it is calibrated as is. Calibrators are fit on the calibration slice and compared on
the selection slice; :func:`underlying_estimator` recovers the fitted model for tree
feature importances.

Raises:
    ValueError: If no calibration of a model scores a finite selection Brier.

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
def run_all_models(x_train: Features, x_test: Features, y_train: Labels, y_test: Labels, registry: Mapping[str, ModelSpec] | None = None) -> ModelSearchResult
```

Search, calibrate, ensemble and shrink every model; pick the best on the selection slice.

The winner is the model whose deployed (shrunk) form scores the lowest Brier on the
selection slice — the same slice that chose its calibration and shrinkage — so the
test set never influences any choice and every ``test_brier`` is an honest holdout
score. The selection slice is small (~20% of the training rows), so close runners-up
can swap places between runs of different data; :func:`walk_forward_validation` is the
season-by-season estimate.

Args:
    x_train: Training features, in time order.
    x_test: Holdout features.
    y_train: Training labels aligned to ``x_train``.
    y_test: Holdout labels aligned to ``x_test``.
    registry: Model families to search; defaults to :func:`build_model_registry`.

### `default_ensemble_estimators`

```python
def default_ensemble_estimators(capacity: EnsembleCapacity = DEFAULT_ENSEMBLE_CAPACITY) -> dict[str, object]
```

Fixed configurations for the three ensemble boosters.

Fixed rather than searched per fold, so walk-forward stays fast. ``stumps`` (the
default) are depth-1 trees — an additive model with no feature interactions;
``shallow`` follows the registry's capacity budget (depth 2-3); both use leaves of
100+ games and strong L2 (:data:`STUMP_CAPACITY`, :data:`SHALLOW_CAPACITY`). ``deep`` is
the original default (depth 4-6, small leaves, no extra L2), which overfits. Threads
are capped at :data:`N_JOBS`.

### `shallow_ensemble_estimators`

```python
def shallow_ensemble_estimators(capacity: BoosterCapacity = SHALLOW_CAPACITY) -> dict[str, object]
```

The regularised boosters (``stumps`` / ``shallow`` presets), sized by ``capacity``.

### `build_calibrated_ensemble`

```python
def build_calibrated_ensemble(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels, estimators: Mapping[str, object] | None = None) -> ProbabilityEnsemble
```

Fit each booster, sigmoid-calibrate it on the calibration slice, weight the vote.

This is the walk-forward and backtest model: the *approach* of :func:`run_all_models`'
ensemble (calibrated boosters, Brier-optimised weights) with fixed hyper-parameters
(:func:`default_ensemble_estimators`, the ``stumps`` preset) and sigmoid calibration only — no per-fold search
or isotonic option — so it estimates the ensemble approach, not the exact searched
model. Each estimator is cloned before fitting, so the caller's objects stay unfitted.

### `fill_with_training_medians`

```python
def fill_with_training_medians(x_fit: Features, *others: Features) -> tuple[Features, ...]
```

Fill missing values with the fit slice's medians (then 0 for all-missing columns).

### `fold_probabilities`

```python
def fold_probabilities(train: tuple[Features, Labels], x_test: Features, estimator_builder: EstimatorBuilder, calibration_fraction: float) -> Probabilities
```

Fit on ``train`` (time-ordered fit/calibration split) and predict ``x_test``.

### `season_metrics`

```python
def season_metrics(season: int, n_train: int, labels: Labels, probabilities: Probabilities) -> WalkForwardFold
```

Out-of-sample metrics for one test season's games.

### `walk_forward_predictions`

```python
def walk_forward_predictions(features: Features, labels: Labels, seasons: pd.Series[int], estimator_builder: EstimatorBuilder = build_calibrated_ensemble, min_train_seasons: int = 1, calibration_fraction: float = CALIBRATION_FRACTION) -> pd.DataFrame
```

Per-game out-of-sample probabilities from the same folds as :func:`walk_forward_validation`.

Returns:
    One row per test game, indexed like ``features``, with ``season``, ``label`` and
    ``probability`` — for paired, game-by-game model comparisons.

Raises:
    ValueError: If no season has both earlier training seasons and games to score.

### `walk_forward_validation`

```python
def walk_forward_validation(features: Features, labels: Labels, seasons: pd.Series[int], estimator_builder: EstimatorBuilder = build_calibrated_ensemble, min_train_seasons: int = 1, calibration_fraction: float = CALIBRATION_FRACTION) -> pd.DataFrame
```

Expanding-window, season-by-season out-of-sample evaluation.

Each season after the first ``min_train_seasons`` is scored by a model trained on
every earlier season and calibrated on the tail of that training data — showing
whether the edge is stable across seasons or one lucky split. The metrics are
computed from :func:`walk_forward_predictions`, so both always share their folds.

Args:
    features: Feature columns, in time order.
    labels: Home-win labels, aligned to ``features`` by position.
    seasons: Each row's season, aligned to ``features`` by position.
    estimator_builder: Builds the fitted model; defaults to the deployed ensemble.
    min_train_seasons: Seasons that must precede the first test season.
    calibration_fraction: Tail share of the training rows used for calibration.

Returns:
    One row per test season (indexed by season) with
    ``n_train, n_test, accuracy, log_loss, brier, roc_auc``.

Raises:
    ValueError: If no season has both earlier training seasons and games to score.

### `season_table`

```python
def season_table(games: pd.DataFrame, seasons: pd.Series[int]) -> pd.DataFrame
```

Season-by-season metrics of :func:`walk_forward_predictions` output.

Args:
    games: That function's output: ``season``, ``label`` and ``probability`` per game.
    seasons: Each row's season of the full feature frame, aligned by position; the
        training rows of a test season are those with an earlier season.

Returns:
    One row per test season (indexed by season), as :func:`walk_forward_validation`.
