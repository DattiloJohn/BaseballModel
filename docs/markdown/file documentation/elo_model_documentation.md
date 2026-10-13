# `src.elo_model`

## Purpose

Elo-anchored compact model: Elo's win probability plus a few strong pre-game signals.

The 140-column ensemble loses to Elo alone by ~0.005 Brier, because it dilutes the
strongest signal. This model starts from Elo instead: a heavily regularized logistic
regression on Elo's log-odds and twelve pre-game differences (home − away) that
describe what Elo does not see — tonight's lineups, the starters' skill, bullpens and
rest. Every input is recorded before first pitch:

* ``gold.team_strength``      Elo (with its starter adjustment), blended run differential
* ``platinum.lineup_features`` the posted lineups' wOBA/xwOBA, lineup-vs-starter matchup,
                              starters' shrunk xwOBA allowed and innings, bullpen FIP
* ``gold.pitcher_game_stats`` the starters' shrunk K% − BB% entering the game
* ``gold.pitcher_rolling_plus_metrics`` the starters' career Stuff+ entering the game
* ``platinum.game_features``  rest days and day-after-night

Walk-forward: each season is predicted by a model fit on every earlier season (all
months), and scored June–September like the other models.

Selection (on 2017-2021 only, June–September): this feature set at ``C = 0.01`` beat
Elo + lineup/starter signals and a recalibrated Elo. Held-out 2022-2024: 0.2398 vs
0.2411 for Elo alone (paired Δ −0.0013, CI below zero, 3/3 seasons).

CLI
---
    python -m src.elo_model   # walk-forward evaluation against Elo alone

## Constants

### `ELO_LOGIT`

```python
ELO_LOGIT: Final[str] = 'elo_logit'
```

### `COMPACT_FEATURES`

```python
COMPACT_FEATURES: Final[tuple[str, ...]] = (ELO_LOGIT, 'strength_rd_pg_diff', 'lineup_woba_diff', 'lineup_xwoba_diff', 'net_matchup_woba', 'SP_xwoba_allowed_eb_diff', 'sp_k_minus_bb_diff', 'sp_stuff_plus_diff', 'bp_fip_diff', 'bp_fip_r30_diff', 'SP_ip_std_diff', 'rest_days_diff', 'day_after_night_diff')
```

Model inputs, all pre-game home − away differences except Elo's log-odds.

### `GAME_FEATURE_INPUTS`

```python
GAME_FEATURE_INPUTS: Final[tuple[str, ...]] = ('strength_rd_pg_diff', 'rest_days_diff', 'day_after_night_diff')
```

Inputs read from ``platinum.game_features``; checked against its pre-game allowlist.

### `OPEN_LOGIT`

```python
OPEN_LOGIT: Final[str] = 'open_logit'
```

Log-odds of the consensus no-vig opening line (``platinum.game_odds``).

Null for every game since 2026-10-12: that table now holds the Odds API closing lines, which
have no opening line. The SBR opening lines (2021 on) are in ``archive.platinum_game_odds``.

### `HAS_OPEN`

```python
HAS_OPEN: Final[str] = 'has_open'
```

1 when the game has an opening line. Kept separately because walk-forward fills a missing
``open_logit`` with the training median, which would pass for a real line.

### `SCORED_MONTHS`

```python
SCORED_MONTHS: Final[tuple[int, ...]] = (6, 7, 8, 9)
```

Months the evaluation scores, as for the other models (training uses all months).

### `SETTINGS`

```python
SETTINGS: Final[CompactModelSettings] = CompactModelSettings()
```

## Classes

### `CompactModelSettings`

Regularization of the logistic layer.

*Bases:* `BaseModel`

**Fields:**

- `inverse_regularization: float = 0.01` — ``C`` of the L2-penalized logistic regression on standardized inputs.

    Chosen on 2017-2021 June–September from 0.01 / 0.1 / 1: 0.23817 / 0.23836 / 0.23842.

### `MarketPriorLogistic`

Logistic regression that starts from the opening line: ``logit p = open + b + z·w``.

The opening line's log-odds (:data:`OPEN_LOGIT`) is an *offset* — a prior with a fixed
coefficient of 1 — and the standardised features ``z`` only learn how far to move off
it, under the L2 penalty ``|w|² / (2C)`` of scikit-learn's convention. As
``inverse_regularization`` shrinks, predictions fall back to the market. Fits and
predicts only rows with an opening line (:data:`HAS_OPEN`); other rows get ``NaN``.

*Bases:* `ClassifierMixin, BaseEstimator`

#### `fit`

```python
def fit(self, features: pd.DataFrame, labels: pd.Series[int]) -> MarketPriorLogistic
```

Fit on the rows with an opening line.

Raises:
    ValueError: If no row has an opening line or the optimiser fails.

#### `predict_proba`

```python
def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]
```

``(n, 2)`` probabilities; ``NaN`` for rows without an opening line.

## Functions

### `compact_frame_sql`

```python
def compact_frame_sql(extra_game_features: Sequence[str] = ()) -> str
```

One row per decided game (ties dropped): the label and :data:`COMPACT_FEATURES`.

Also the opening line (:data:`OPEN_LOGIT`, :data:`HAS_OPEN`), which is not an input
of the default model, and any ``extra_game_features`` of ``platinum.game_features``
(for experiments such as the weather suites).

### `load_compact_frame`

```python
def load_compact_frame(connection: duckdb.DuckDBPyConnection, extra_game_features: Sequence[str] = ()) -> pd.DataFrame
```

The model frame, with ``extra_game_features`` of ``platinum.game_features`` appended.

Raises:
    FeatureLeakageError: If a ``platinum.game_features`` input is not on the
        warehouse's pre-first-pitch allowlist.
    ValueError: If a join fanned out.

### `compact_logistic`

```python
def compact_logistic(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels, settings: CompactModelSettings = SETTINGS) -> Pipeline
```

Standardize and fit the L2 logistic layer on every training row.

The calibration slice is not needed (a logistic regression is already calibrated),
so it is folded back into the fit.

### `walk_forward`

```python
def walk_forward(frame: pd.DataFrame) -> pd.DataFrame
```

Out-of-sample probability for every game after the first season, with Elo alongside.

### `evaluation_report`

```python
def evaluation_report(predictions: pd.DataFrame, holdout_from: int = 2022) -> pd.DataFrame
```

Per-season June–September Brier of the model and of Elo alone, plus summary rows.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
