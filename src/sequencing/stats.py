"""Small-sample statistics for sequence analysis: intervals, shrinkage, multiple comparisons.

Sequences are discovered by searching many candidates, so a raw rate on a few dozen pitches is
unreliable and the best of thousands will look good by chance. Three tools handle that:

* :func:`wilson_interval` for an honest interval on a rate;
* :func:`fit_beta_prior` and :func:`shrunk_rate`, an empirical-Bayes (beta-binomial) estimate
  that pulls small groups toward the mean of all groups;
* :func:`benjamini_hochberg`, the false-discovery-rate correction across every sequence tested.

:data:`MIN_PITCHES` is the sample below which a group is flagged ``low_sample``.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy import stats

MIN_PITCHES: Final[int] = 100
"""Fewer pitches than this and a sequence is flagged low-sample."""
Z_95: Final[float] = 1.959963984540054
MIN_PRIOR_STRENGTH: Final[float] = 2.0
MAX_PRIOR_STRENGTH: Final[float] = 5000.0
Floats = NDArray[np.float64]


def wilson_interval(successes: Floats, trials: Floats, z: float = Z_95) -> tuple[Floats, Floats]:
    """Wilson score interval of each rate (NaN where there are no trials)."""
    n = np.asarray(trials, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.asarray(successes, dtype=np.float64) / n
        denominator = 1.0 + z * z / n
        centre = (p + z * z / (2.0 * n)) / denominator
        half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return centre - half, centre + half


def fit_beta_prior(successes: Floats, trials: Floats) -> tuple[float, float]:
    """Method-of-moments beta prior ``(mean, strength)`` for many groups' rates.

    The spread of the groups' observed rates, less the spread binomial noise alone would give
    (weighted by trials), is the true spread between groups; the prior strength is the pseudo
    sample size that spread implies, kept within ``[2, 5000]``.
    """
    n = np.asarray(trials, dtype=np.float64)
    keep = n > 0
    s, n = np.asarray(successes, dtype=np.float64)[keep], n[keep]
    if len(n) == 0:
        return 0.5, MIN_PRIOR_STRENGTH
    mean = float(s.sum() / n.sum())
    rates = s / n
    weights = n / n.sum()
    observed_variance = float((weights * (rates - mean) ** 2).sum())
    noise = float((weights * mean * (1.0 - mean) / n).sum())
    true_variance = max(observed_variance - noise, 1e-12)
    strength = mean * (1.0 - mean) / true_variance - 1.0
    return mean, float(np.clip(strength, MIN_PRIOR_STRENGTH, MAX_PRIOR_STRENGTH))


def shrunk_rate(successes: Floats, trials: Floats, mean: float, strength: float) -> Floats:
    """Posterior mean of each group's rate under a beta prior ``(mean, strength)``."""
    shrunk: Floats = (np.asarray(successes) + mean * strength) / (np.asarray(trials) + strength)
    return shrunk


def shrunk_interval(
    successes: Floats, trials: Floats, mean: float, strength: float, level: float = 0.95
) -> tuple[Floats, Floats]:
    """Credible interval of each group's rate under the beta prior."""
    alpha = np.asarray(successes) + mean * strength
    beta = np.asarray(trials) - np.asarray(successes) + (1.0 - mean) * strength
    tail = (1.0 - level) / 2.0
    return stats.beta.ppf(tail, alpha, beta), stats.beta.ppf(1.0 - tail, alpha, beta)


def proportion_pvalue(successes: Floats, trials: Floats, baseline: Floats) -> Floats:
    """Two-sided normal-approximation p-value of each rate against a known baseline rate."""
    n = np.asarray(trials, dtype=np.float64)
    p0 = np.asarray(baseline, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.asarray(successes) / n - p0) / np.sqrt(p0 * (1.0 - p0) / n)
    values: Floats = 2.0 * stats.norm.sf(np.abs(z))
    return np.where(np.isfinite(values), values, 1.0)


def benjamini_hochberg(p_values: Floats) -> Floats:
    """Benjamini-Hochberg adjusted p-values (q-values): reject where ``q <= alpha``."""
    p = np.asarray(p_values, dtype=np.float64)
    count = len(p)
    if count == 0:
        return p
    order = np.argsort(p)
    scaled = p[order] * count / np.arange(1, count + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    q = np.empty(count)
    q[order] = np.minimum(adjusted, 1.0)
    return q


def shrink_toward_zero(effects: Floats, standard_errors: Floats) -> Floats:
    """Normal-normal empirical-Bayes shrinkage of effects toward 0.

    The between-group variance ``tau^2`` is the spread of the effects less the average
    sampling variance (method of moments, never below 0); each effect keeps the share
    ``tau^2 / (tau^2 + se^2)`` of itself, so noisy groups are pulled hardest.
    """
    effect = np.asarray(effects, dtype=np.float64)
    variance = np.asarray(standard_errors, dtype=np.float64) ** 2
    usable = np.isfinite(effect) & np.isfinite(variance)
    if usable.sum() < 2:
        return effect * 0.0
    tau2 = max(float(np.var(effect[usable]) - variance[usable].mean()), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        keep = tau2 / (tau2 + variance)
    return np.where(usable, effect * np.nan_to_num(keep), np.nan)
