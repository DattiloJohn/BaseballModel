# `src.calibration_metrics`

## Purpose

Reliability tables and the Brier-score decomposition for home-win probabilities.

``sklearn.calibration.calibration_curve`` returns only the bin means: it drops the
per-bin counts and silently omits empty bins. Predicted win probabilities pile up near
0.5, so an eye-catching gap at 0.8 often rests on a handful of games; these tables keep
the counts and a binomial standard error so real miscalibration can be told apart from
small-sample noise. :func:`calibration_slope_intercept` summarises calibration in two
numbers (1 and 0 when calibrated).

## Constants

### `BinStrategy`

```python
BinStrategy = Literal['quantile', 'uniform']
```

### `ProbabilitySource`

```python
ProbabilitySource: TypeAlias = 'ArrayLike | Mapping[str, ArrayLike | ProbabilityModel]'
```

A bare probability array, ``{name: probabilities}`` or ``{name: fitted model}``.

### `UNNAMED_MODEL`

```python
UNNAMED_MODEL: Final[str] = 'model'
```

## Classes

### `CalibrationBin`

One probability bin of a reliability curve.

*Bases:* `BaseModel`

**Fields:**

- `model: str`
- `bin: int`
- `bin_lo: float`
- `bin_hi: float`
- `n: int`
- `share: float` — Share of all rows in this bin.
- `mean_pred: float`
- `frac_pos: float`
- `gap: float` — ``frac_pos - mean_pred``.
- `se: float` — Binomial standard error of ``frac_pos``.
- `gap_sigma: float` — Gap in standard errors (``NaN`` when the SE is 0); ``|gap_sigma| > 2`` is notable.

### `CalibrationSummary`

Brier score, its Murphy decomposition, ECE and MCE for one model.

*Bases:* `BaseModel`

**Fields:**

- `model: str`
- `brier: float`
- `reliability: float` — Count-weighted squared distance from the diagonal; what calibration fixes.
- `resolution: float` — Count-weighted squared distance of the bins from the base rate; discrimination.
- `uncertainty: float` — ``base_rate * (1 - base_rate)``, the irreducible floor.
- `ece: float`
- `mce: float`
- `base_rate: float`
- `n_bins_used: int`

### `CalibrationLine`

Logistic recalibration ``logit(P(y=1)) = intercept + slope * logit(p)``.

*Bases:* `BaseModel`

**Fields:**

- `slope: float` — < 1: predictions too extreme (overconfident); > 1: too timid.
- `intercept: float` — > 0: home wins under-predicted overall; < 0: over-predicted.

### `PairedBrierComparison`

Candidate-minus-baseline Brier on identical games (negative = candidate better).

*Bases:* `BaseModel`

**Fields:**

- `games: int`
- `mean_difference: float`
- `ci_low: float`
- `ci_high: float` — Bootstrap interval of the mean difference, resampling whole calendar days (Eastern; a doubleheader is one day).
- `season_differences: dict[int, float]`
- `seasons_improved: int`

#### `meets_adoption_rule`

```python
def meets_adoption_rule(self, min_seasons_share: float = 6 / 7, min_gain: float = 0.0003) -> bool
```

Whether the pre-registered adoption rule holds.

The interval excludes 0, or nearly every season improves and the mean gain is at
least ``min_gain``.

## Functions

### `probability_columns`

```python
def probability_columns(probabilities: ProbabilitySource, features: Features | None = None) -> dict[str, NDArray[np.float64]]
```

Normalise ``probabilities`` to ``{name: 1-D home-win probabilities}``.

Raises:
    ValueError: If a fitted model is given without ``features``.

### `calibration_table`

```python
def calibration_table(y_true: ArrayLike, probabilities: ProbabilitySource, features: Features | None = None, n_bins: int = 10, strategy: BinStrategy = 'quantile') -> pd.DataFrame
```

Reliability curve as a tidy frame, one :class:`CalibrationBin` row per non-empty bin.

Args:
    y_true: Outcomes (0/1).
    probabilities: Arrays or fitted models (see :data:`ProbabilitySource`).
    features: Required only when ``probabilities`` holds fitted models.
    n_bins: Bins per model.
    strategy: ``quantile`` puts equal counts in each bin, so every row is equally
        trustworthy (right for tightly clustered predictions); ``uniform`` cuts
        [0, 1] into equal widths, the usual reliability-diagram axis.

Raises:
    ValueError: If a model's probabilities do not align with ``y_true``.

### `calibration_summary`

```python
def calibration_summary(y_true: ArrayLike, probabilities: ProbabilitySource, features: Features | None = None, n_bins: int = 10, strategy: BinStrategy = 'quantile') -> pd.DataFrame
```

One :class:`CalibrationSummary` row per model, sorted by Brier score.

``Brier = reliability - resolution + uncertainty`` separates the two things a
calibration curve shows at once. A well-calibrated model with near-zero resolution
scores almost exactly the base-rate Brier while looking perfect on a reliability
diagram. ``ece`` is the count-weighted mean |gap|; ``mce`` the worst bin.

### `calibration_slope_intercept`

```python
def calibration_slope_intercept(labels: ArrayLike, probabilities: ArrayLike) -> CalibrationLine
```

Fit the calibration line by unpenalised logistic regression on the predicted log-odds.

Probabilities are clipped to ``[1e-6, 1 - 1e-6]`` so certain predictions stay finite.

### `paired_brier_difference`

```python
def paired_brier_difference(labels: ArrayLike, baseline: ArrayLike, candidate: ArrayLike, dates: ArrayLike, seasons: ArrayLike, n_resamples: int = 2000, seed: int = 0, confidence: float = 0.95) -> PairedBrierComparison
```

Compare two sets of probabilities on the same games.

Games on one calendar day share conditions (and doubleheaders share teams), so the bootstrap
resamples calendar days, not games and not first-pitch times. Before 2026-10-11 the blocks were
first-pitch times (`calendar_day_codes` now reduces them to Eastern dates). On the player_v2 comparisons the
day blocks widen the selection interval slightly and change no flag.
