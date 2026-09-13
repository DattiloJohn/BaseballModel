# `src.calibration_metrics`

## Purpose

Reliability tables and the Brier-score decomposition for home-win probabilities.

``sklearn.calibration.calibration_curve`` returns only the bin means: it drops the
per-bin counts and silently omits empty bins. Predicted win probabilities pile up near
0.5, so an eye-catching gap at 0.8 often rests on a handful of games; these tables keep
the counts and a binomial standard error so real miscalibration can be told apart from
small-sample noise.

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
