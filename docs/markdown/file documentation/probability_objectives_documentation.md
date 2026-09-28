# `src.probability_objectives`

## Purpose

Brier-score training objectives, for comparing against the default log-loss fits.

Every model in the project is trained on log loss (logistic regression, the boosters'
``binary``/``Logloss`` objectives) and judged on the Brier score. Both are proper scoring
rules, so either objective is minimised in expectation by the true probability; they
differ in how hard they punish confident misses (log loss without bound, Brier at most
1). These estimators train on the Brier score directly so the two can be compared on
identical folds (:mod:`src.model_experiments`):

* :class:`BrierLogisticRegression` — a linear-logistic model fitted by minimising the
  mean squared error of its probabilities plus an L2 penalty;
* :func:`lightgbm_brier_objective` and :class:`BrierLightGBMClassifier` — LightGBM
  boosted on the same loss through a custom objective.

Measured 2026-09-27 on the Elo-anchored compact model (select 2017-2021, confirm
2022-2025): no Brier-objective variant beat the log-loss fit.

## Constants

### `MIN_HESSIAN`

```python
MIN_HESSIAN: float = 1e-06
```

Floor for the Brier objective's Hessian, which turns negative for confident misses.

## Classes

### `BrierLogisticRegression`

``p = sigmoid(b + x·w)`` fitted by minimising ``mean(w_i (p_i - y_i)^2) + l2·|w|^2 / n``.

Expects standardised inputs (pair it with ``StandardScaler`` in a pipeline); the
intercept is not penalised. Sample weights are normalised to mean 1.

*Bases:* `ClassifierMixin, BaseEstimator`

#### `fit`

```python
def fit(self, features: pd.DataFrame | NDArray[np.float64], labels: ArrayLike, sample_weight: ArrayLike | None = None) -> BrierLogisticRegression
```

Minimise the penalised Brier score with L-BFGS from zero coefficients.

Raises:
    ValueError: If the optimiser fails.

#### `predict_proba`

```python
def predict_proba(self, features: pd.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]
```

``(n, 2)`` probabilities of (away win, home win).

### `BrierLightGBMClassifier`

LightGBM boosted on the Brier score.

A custom objective makes LightGBM return raw scores, so :meth:`predict_proba` applies
the sigmoid itself. Boosting starts from a score of 0 (probability 0.5); enough trees
recover the base rate.

*Bases:* `ClassifierMixin, BaseEstimator`

#### `get_params`

```python
def get_params(self, deep: bool = True) -> dict[str, Any]
```

The LightGBM parameters (so ``clone`` reproduces the estimator).

#### `set_params`

```python
def set_params(self, **parameters: Any) -> BrierLightGBMClassifier
```

Update LightGBM parameters.

#### `fit`

```python
def fit(self, features: pd.DataFrame, labels: ArrayLike, sample_weight: ArrayLike | None = None) -> BrierLightGBMClassifier
```

Boost on the Brier score.

#### `predict_proba`

```python
def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]
```

``(n, 2)`` probabilities of (away win, home win).

## Functions

### `brier_gradient_and_hessian`

```python
def brier_gradient_and_hessian(labels: ArrayLike, raw_scores: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

First and second derivatives of ``(sigmoid(f) - y)^2`` with respect to the score ``f``.

With ``p = sigmoid(f)``: ``grad = 2(p - y)p(1 - p)`` and
``hess = 2p(1 - p)[p(1 - p) + (p - y)(1 - 2p)]``. The Hessian is floored at
:data:`MIN_HESSIAN` because the loss is not convex in ``f``.

### `lightgbm_brier_objective`

```python
def lightgbm_brier_objective(labels: NDArray[Any] | None, raw_scores: NDArray[Any]) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

LightGBM custom objective (sklearn API signature ``(y_true, y_pred)``) for the Brier score.

Raises:
    ValueError: If LightGBM passes no labels.
