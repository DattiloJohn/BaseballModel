# `src.model_experiments`

## Purpose

Pre-registered model experiments with experiment tracking in the warehouse.

Every experiment is a named, configured model scored by the same protocol against its
suite's baseline, so results are comparable and reproducible:

* **Walk-forward** out-of-sample predictions (:func:`src.run_models.walk_forward_predictions`):
  each season is predicted by a model fitted on earlier seasons only.
* **Scored** on June–September games (:data:`ValidationProtocol.scored_months`) that both
  the candidate and the baseline predict.
* **Chosen on 2017-2021, confirmed on 2022-2026.** The confirmation period ends at `CONFIRMATION_LAST_SEASON` (2026, fixed in the protocol; a later season is not scored until it is raised deliberately). Until 2026-10-11 the period had no end and grew with the warehouse: the suites recorded on 2026-09-27 and 2026-09-30 were confirmed on 2022-2025 (6,310 games), and those recorded since the 2026 season was ingested (2026-10-09) on 2022-2026 (7,861 games). Each row of `meta.model_experiments` stores its protocol and game count. The adoption rule
  (:meth:`src.calibration_metrics.PairedBrierComparison.meets_adoption_rule`) must hold
  in *both* periods; the confirmation period never informs a choice.
* **Metrics:** Brier (primary), log loss, ROC AUC, accuracy at
  :data:`src.run_models.DECISION_THRESHOLD`, the calibration line, and the paired Brier
  difference against the baseline with a date-block bootstrap interval.

Two suites exist:

``compact``
    The Elo-anchored model (:mod:`src.elo_model`): regularisation, the Brier training
    objective, recency weighting, spline and interaction terms, and LightGBM on the same
    inputs.
``market``
    The consensus no-vig opening line (2021 on) alone, as an input of the Elo-anchored
    model, or as its prior (a fixed offset the features adjust). Scored on games with an
    opening line and chosen on 2022-2023, confirmed on 2024-2025 (:data:`MARKET_PROTOCOL`).
``v2``
    The V2 walk-forward booster ensemble: the ``stumps`` (default), ``shallow`` and ``deep``
    booster presets, smaller minimum leaves, and all-months training.
``weather_compact`` / ``weather_v2``
    Game-time weather (:mod:`src.weather`) added to the Elo-anchored model / the V2
    ensemble: the temperature and wind category indicators alone, with the matchup-power
    interactions, with the Elo interactions, and with both.
``umpire_compact`` / ``umpire_v2``
    The plate umpire's tendency (:mod:`src.umpire`) added to the same two models: the five
    category indicators, the single pitcher-friendly flag, the border-pitcher terms (umpire
    score, starters' border-share gap and their product), and categories with the
    border-pitcher terms.

Each weather and umpire suite tests a :class:`FeatureFamily`: its baseline is the same model
on the same frame with every column of the family removed.

Results go to ``meta.model_experiments`` (one row per experiment and period) with the
code version, seed, protocol and configuration.

CLI
---
    python -m src.model_experiments --suite compact           # run and print
    python -m src.model_experiments --suite v2 --record       # also record in the warehouse
    python -m src.model_experiments --suite weather_compact   # weather in the Elo-anchored model
    python -m src.model_experiments --history                 # recorded experiments

## Constants

### `Suite`

```python
Suite: TypeAlias = Literal['compact', 'v2', 'market', 'weather_compact', 'weather_v2', 'umpire_compact', 'umpire_v2']
```

### `Period`

```python
Period: TypeAlias = Literal['selection', 'confirmation']
```

### `ParameterValue`

```python
ParameterValue: TypeAlias = float | int | str | bool | None
```

### `SEASON_HELPER`

```python
SEASON_HELPER: Final[str] = '_training_season'
```

Column the compact suite appends so builders can weight rows by season; dropped before fitting.

### `COMPACT_LIGHTGBM_PARAMETERS`

```python
COMPACT_LIGHTGBM_PARAMETERS: Final[dict[str, Any]] = {'n_estimators': 400, 'learning_rate': 0.02, 'num_leaves': 7, 'min_child_samples': 200, 'reg_lambda': 50.0, 'subsample': 0.7, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'random_state': SEED, 'n_jobs': 1, 'verbose': -1}
```

Shallow LightGBM for the 13 compact inputs (single-threaded, so fits are deterministic).

### `SPLINE_FEATURES`

```python
SPLINE_FEATURES: Final[tuple[str, ...]] = (elo_model.ELO_LOGIT, 'strength_rd_pg_diff')
```

### `PROTOCOL`

```python
PROTOCOL: Final[ValidationProtocol] = ValidationProtocol()
```

### `MARKET_PROTOCOL`

```python
MARKET_PROTOCOL: Final[ValidationProtocol] = ValidationProtocol(selection_first_season=2022, selection_last_season=2023, confirmation_first_season=2024, confirmation_last_season=2025)
```

Opening lines start in 2021, so the first walk-forward season with a trained market model
is 2022: choose on 2022-2023, confirm on 2024-2025.

### `SUITE_PROTOCOLS`

```python
SUITE_PROTOCOLS: Final[dict[Suite, ValidationProtocol]] = {'compact': PROTOCOL, 'v2': PROTOCOL, 'market': MARKET_PROTOCOL, 'weather_compact': PROTOCOL, 'weather_v2': PROTOCOL, 'umpire_compact': PROTOCOL, 'umpire_v2': PROTOCOL}
```

### `MIN_MARKET_TRAINING_GAMES`

```python
MIN_MARKET_TRAINING_GAMES: Final[int] = 500
```

A market model trains only once this many earlier games have an opening line.

### `BOOKKEEPING_COLUMNS`

```python
BOOKKEEPING_COLUMNS: Final[tuple[str, ...]] = (SEASON_HELPER, elo_model.OPEN_LOGIT, elo_model.HAS_OPEN)
```

Columns carried for weighting or the market suite, never inputs of the compact models.

### `MarketUse`

```python
MarketUse: TypeAlias = Literal['alone', 'feature', 'prior']
```

### `Variant`

```python
Variant: TypeAlias = tuple[str, str, tuple[str, ...]]
```

A pre-registered experiment: name, description and the column groups it keeps.

### `WEATHER_FAMILY`

```python
WEATHER_FAMILY: Final[FeatureFamily] = FeatureFamily(name='weather', group_columns=dict(feature_sets.WEATHER_GROUP_COLUMNS.items()), variants=(('no weather', 'the same model without weather (baseline)', ()), ('weather categories', 'temperature and wind category indicators', ('indicators',)), ('weather categories + power', 'indicators, the matchup power gap and indicator x power gap', ('indicators', 'power')), ('weather categories + Elo', 'indicators and indicator x Elo log-odds', ('indicators', 'favorite')), ('weather categories + power + Elo', 'indicators with both sets of interactions', ('indicators', 'power', 'favorite'))))
```

### `UMPIRE_FAMILY`

```python
UMPIRE_FAMILY: Final[FeatureFamily] = FeatureFamily(name='umpire', group_columns=dict(feature_sets.UMPIRE_GROUP_COLUMNS.items()), variants=(('no umpire', 'the same model without umpire columns (baseline)', ()), ('umpire categories', 'the five plate-umpire category indicators', ('categories',)), ('pitcher-friendly umpire flag', "one 0/1 column: the umpire's pre-game score is +0.5 or more", ('flag',)), ('umpire border pitchers', "umpire score, starters' border-share gap and score x gap", ('border',)), ('umpire categories + border pitchers', 'the category indicators plus the border-pitcher terms', ('categories', 'border'))))
```

### `FAMILY_SUITES`

```python
FAMILY_SUITES: Final[dict[Suite, tuple[FeatureFamily, Literal['compact', 'v2']]]] = {'weather_compact': (WEATHER_FAMILY, 'compact'), 'weather_v2': (WEATHER_FAMILY, 'v2'), 'umpire_compact': (UMPIRE_FAMILY, 'compact'), 'umpire_v2': (UMPIRE_FAMILY, 'v2')}
```

Each feature-family suite: the family and the model it is added to.

### `EXPERIMENTS_TABLE`

```python
EXPERIMENTS_TABLE: Final[str] = 'meta.model_experiments'
```

## Classes

### `ValidationProtocol`

How every experiment is scored.

*Bases:* `BaseModel`

**Fields:**

- `selection_first_season: int = 2017`
- `selection_last_season: int = GRADER_LAST_TRAINING_SEASON`
- `confirmation_first_season: int = GRADER_LAST_TRAINING_SEASON + 1`
- `confirmation_last_season: int = CONFIRMATION_LAST_SEASON` (2026; the market protocol uses 2025)
- `scored_months: tuple[int, ...] = elo_model.SCORED_MONTHS`

#### `period_of`

```python
def period_of(self, seasons: pd.Series[int]) -> pd.Series[str]
```

``selection`` / ``confirmation`` / ``""`` (unscored) for each season.

### `ExperimentSpec`

One named, configured experiment.

*Bases:* `BaseModel`

**Fields:**

- `name: str`
- `suite: Suite`
- `description: str`
- `parameters: dict[str, ParameterValue]`

### `PeriodResult`

An experiment's scores over one period, and its difference from the baseline.

*Bases:* `BaseModel`

**Fields:**

- `games: int`
- `brier: float`
- `log_loss: float`
- `roc_auc: float`
- `accuracy: float`
- `calibration_slope: float`
- `calibration_intercept: float`
- `brier_difference: float` — Candidate − baseline Brier on identical games (0 for the baseline itself).
- `ci_low: float`
- `ci_high: float`
- `seasons_improved: int`
- `seasons: int`
- `meets_rule: bool`

### `ExperimentResult`

A scored experiment, ready to record.

*Bases:* `BaseModel`

**Fields:**

- `experiment_id: str`
- `run_at: datetime`
- `code_version: str`
- `spec: ExperimentSpec`
- `baseline: str`
- `seed: int`
- `protocol: ValidationProtocol`
- `periods: dict[Period, PeriodResult]`

#### `adopted`

```python
def adopted(self) -> bool
```

The rule holds on both the selection and the confirmation period.

### `ExperimentData`

What a suite models: aligned features, labels, seasons, dates and game ids.

*Bases:* `NamedTuple`

**Fields:**

- `features: pd.DataFrame`
- `labels: pd.Series[int]`
- `seasons: pd.Series[int]`
- `dates: pd.Series[pd.Timestamp]`
- `game_ids: pd.Series[int]`

### `WithoutBookkeeping`

A fitted model that never sees :data:`BOOKKEEPING_COLUMNS` when predicting.

#### `predict_proba`

```python
def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]
```

The wrapped model's probabilities for ``features`` minus the bookkeeping columns.

### `MarketModel`

Predicts only games with an opening line; ``NaN`` for the rest.

``alone`` returns the no-vig opening line itself; ``feature`` and ``prior`` wrap a model
fitted on games with a line (``None`` when too few earlier games had one).

#### `predict_proba`

```python
def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]
```

``(n, 2)`` probabilities, ``NaN`` where there is no opening line or no model.

### `FeatureFamily`

A block of optional columns, tested as pre-registered variants of one model.

*Bases:* `NamedTuple`

**Fields:**

- `name: str` — Parameter key recorded with each experiment, e.g. ``weather``.
- `group_columns: dict[str, tuple[str, ...]]`
- `variants: tuple[Variant, ...]` — The first keeps no group: the baseline.

#### `columns`

```python
def columns(self) -> tuple[str, ...]
```

Every column of the family, in group order (what its suites load).

### `WithoutColumns`

A fitted model that is handed ``features`` minus ``columns`` when predicting.

#### `predict_proba`

```python
def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]
```

The wrapped model's probabilities for ``features`` without ``columns``.

### `CatalogEntry`

A spec, how to build its model, and (V2 only) whether it trains on every month.

*Bases:* `NamedTuple`

**Fields:**

- `spec: ExperimentSpec`
- `builder: EstimatorBuilder`
- `all_months: bool = False`

## Functions

### `without_bookkeeping`

```python
def without_bookkeeping(features: pd.DataFrame) -> pd.DataFrame
```

``features`` minus whichever :data:`BOOKKEEPING_COLUMNS` it has.

### `season_weights`

```python
def season_weights(seasons: NDArray[np.int64], half_life: float | None) -> NDArray[np.float64] | None
```

``0.5 ** ((latest - season) / half_life)``; ``None`` weights every row equally.

### `compact_builder`

```python
def compact_builder(make_model: Callable[[], Pipeline], half_life: float | None = None) -> EstimatorBuilder
```

A walk-forward builder fitting ``make_model()`` on the fit and calibration rows together.

Like :func:`src.elo_model.compact_logistic`, the calibration slice is folded back
into the fit (a logistic model needs no separate calibration). With ``half_life``,
rows are weighted by season recency.

### `logistic_model`

```python
def logistic_model(inverse_regularization: float) -> Callable[[], Pipeline]
```

Standardised L2 logistic regression (the production compact model at C = 0.01).

### `brier_logistic_model`

```python
def brier_logistic_model(l2_strength: float) -> Callable[[], Pipeline]
```

Standardised linear-logistic model fitted on the Brier score.

### `spline_model`

```python
def spline_model(inverse_regularization: float, knots: int = 5) -> Callable[[], Pipeline]
```

Cubic splines on :data:`SPLINE_FEATURES` (a GAM-style additive curve), linear otherwise.

### `interaction_model`

```python
def interaction_model(inverse_regularization: float) -> Callable[[], Pipeline]
```

Every pairwise product of the standardised inputs, strongly regularised.

### `lightgbm_model`

```python
def lightgbm_model(brier_objective: bool) -> Callable[[], Pipeline]
```

Shallow LightGBM on the compact inputs, boosted on log loss or on the Brier score.

### `market_builder`

```python
def market_builder(use: MarketUse, inverse_regularization: float = 0.01) -> EstimatorBuilder
```

A walk-forward builder using the opening line alone, as a feature, or as a prior.

``feature`` adds the line's log-odds to the compact inputs (a learned weight);
``prior`` uses it as a fixed offset (:class:`src.elo_model.MarketPriorLogistic`). Both
fit on the earlier games that have a line, fit and calibration rows together.

### `ensemble_builder`

```python
def ensemble_builder(capacity: EnsembleCapacity, booster: BoosterCapacity | None = None) -> EstimatorBuilder
```

The walk-forward booster ensemble: a preset, or the ``shallow`` boosters resized by ``booster``.

### `feature_group_builder`

```python
def feature_group_builder(builder: EstimatorBuilder, family: FeatureFamily, groups: tuple[str, ...]) -> EstimatorBuilder
```

``builder`` fitted and applied without the ``family`` columns outside ``groups``.

### `experiment_catalog`

```python
def experiment_catalog(suite: Suite) -> list[CatalogEntry]
```

Every experiment of ``suite``; the first entry is the baseline.

### `compact_data`

```python
def compact_data(connection: duckdb.DuckDBPyConnection, include_market: bool = False, extra_game_features: tuple[str, ...] = ()) -> ExperimentData
```

The Elo-anchored model's frame with :data:`SEASON_HELPER` (and the opening line).

``extra_game_features`` appends those ``platinum.game_features`` columns (a feature
family's columns).

Raises:
    ValueError: If ``include_market`` and no game has an opening line. ``platinum.game_odds``
        holds the Odds API closing lines, which have no opening line; the SBR opening lines
        are in ``archive.platinum_game_odds``.

### `v2_data`

```python
def v2_data(connection: duckdb.DuckDBPyConnection, all_months: bool, extra_columns: tuple[str, ...] = ()) -> ExperimentData
```

The V2 notebook's frame and columns (with team strength), optionally every month.

``extra_columns`` appends those ``game_features`` columns (a feature family's columns).

### `out_of_sample`

```python
def out_of_sample(data: ExperimentData, builder: EstimatorBuilder) -> pd.DataFrame
```

Walk-forward predictions keyed by game id, with season, label and date.

### `period_result`

```python
def period_result(labels: pd.Series[int], candidate: pd.Series[float], baseline: pd.Series[float], dates: pd.Series[pd.Timestamp], seasons: pd.Series[int]) -> PeriodResult
```

All metrics for one period's games.

### `score_experiment`

```python
def score_experiment(candidate: pd.DataFrame, baseline: pd.DataFrame, protocol: ValidationProtocol = PROTOCOL) -> dict[Period, PeriodResult]
```

Score ``candidate`` against ``baseline`` on the scored games both predict.

### `code_version`

```python
def code_version() -> str
```

Short git commit of the working tree, marked ``-dirty`` when it has local changes.

### `run_suite`

```python
def run_suite(connection: duckdb.DuckDBPyConnection, suite: Suite, only: list[str] | None = None) -> list[ExperimentResult]
```

Run ``suite`` (or the named experiments of it) against its baseline.

### `ensure_experiment_table`

```python
def ensure_experiment_table(connection: duckdb.DuckDBPyConnection) -> None
```

Create :data:`EXPERIMENTS_TABLE` (one row per experiment and period) if absent.

### `result_rows`

```python
def result_rows(results: list[ExperimentResult]) -> pd.DataFrame
```

Flatten results into :data:`EXPERIMENTS_TABLE` rows.

### `record_results`

```python
def record_results(connection: duckdb.DuckDBPyConnection, results: list[ExperimentResult]) -> int
```

Append ``results`` to :data:`EXPERIMENTS_TABLE`; return the rows written.

### `load_history`

```python
def load_history(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

Every recorded experiment row, newest first (empty if nothing is recorded yet).

### `format_results`

```python
def format_results(results: list[ExperimentResult]) -> str
```

A compact comparison table.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.

## Changes of 2026-10-11: the `player_v2` suite

`player_v2` is a feature-family suite on the V2 booster ensemble (`stumps`, the default), with the
same protocol as the other suites: choose on 2017–2021, confirm on the later seasons. Its baseline
is the V2 set with the lineup block pinned (`feature_sets.LINEUP_BASE_COLUMNS`). `PLAYER_FAMILY`
has ten pre-registered variants (the baseline, then batter expected, plate discipline, contact,
decision, all batter groups, starter extension, batter and starter together, the platoon matchup,
and everything). The family's columns come from `platinum.lineup_features` (through `v2_data`'s
extra columns). Columns of `platinum.lineup_features` are exempt from the `meta.feature_columns` allowlist
(`require_pre_game_features` permits them because that table is lag-1 by construction), so the player family's
columns are not checked against it. An extra column that is not in the lineup table (the weather and umpire
families' `game_features` columns) is checked against the allowlist. Until 2026-10-11 `v2_data` exempted every
extra column, which left those families' columns unchecked; all of them are in the allowlist.
