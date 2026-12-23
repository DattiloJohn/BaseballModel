"""Model C: is a sequence effective, once the pitch itself and its context are accounted for?

In plain words: asks whether the order of pitches matters once the pitch itself is taken into
account.

For each sequence (the earlier pitches then the pitch) the question is whether the pitch does
more than a pitch of its kind, in its count, place and speed, would do anywhere. The answer is a
**residual**: actual rate minus the rate a model that knows the pitch but not the earlier pitches
expects (:func:`src.sequencing.pitch_outcome.predict_pitch_outcome`, ``pitch`` feature set,
fitted on earlier seasons). Three baselines are reported:

* league: the residual itself (the pitch-only model is the league's expectation);
* pitcher: the residual less this pitcher's own mean residual on that class;
* hitter: the residual less this hitter's own mean residual on that class.

**Confounding.** Pitchers choose their sequences by hitter, count and their own habits, so a
residual mixes the setup's effect with that choice. Two things reduce it. The pitch-only model
already holds the count, the hands and the pitch's own shape and place. And the optional
**inverse-propensity weights** reweight each pitch by ``1 / P(setup | context)``, where
``P`` is the probability the next-pitch model (:mod:`src.sequencing.next_pitch`) gave to the
setup pitch that was actually thrown, evaluated on the setup pitch's own pre-pitch context; so a
setup a pitcher almost always throws in that spot counts for little, a surprising one for more.
Weights are clipped (``clip``) and the effective sample size reported. This is an adjustment for
*observed* context; unobserved reasons for a pitcher's choice remain, and the table is an
association (README §5), not a causal estimate.

Small samples: standard errors, normal-normal shrinkage toward 0 (``_shrunk``), a
Benjamini-Hochberg q-value over all sequences, ``low_sample``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats as scipy_stats

from src.analysis.analytics_schemas import Column
from src.sequencing.estimators import Probabilities
from src.sequencing.outcomes import RATE_DEFINITIONS, add_outcome_columns
from src.sequencing.pitch_types import PITCH_CLASSES
from src.sequencing.stats import MIN_PITCHES, benjamini_hochberg, shrink_toward_zero

EFFECT_RATES: Final[tuple[str, ...]] = ("swing_rate", "whiff_per_swing", "csw_rate")
SEQUENCE_KEYS: Final[tuple[str, ...]] = ("game_pk", "at_bat_number", "pitcher", "batter")
PROPENSITY_CLIP: Final[float] = 0.05
Floats = NDArray[np.float64]


def previous_pitch_propensity(rows: pd.DataFrame, probabilities: Probabilities) -> Floats:
    """P(the setup pitch that was thrown) from the next-pitch model at the setup pitch's context.

    Args:
        rows: Rows in game order with the sequence keys and ``prev1_code``.
        probabilities: The next-pitch model's class probabilities for ``rows``.

    Returns:
        For each row, the probability the model gave the previous pitch's class on the previous
        pitch's own row; NaN for the first pitch of a sequence.
    """
    shifted = (
        pd.DataFrame(probabilities, index=rows.index)
        .groupby([rows[key] for key in SEQUENCE_KEYS], sort=False)
        .shift(1)
    )
    previous = shifted.to_numpy(dtype=np.float64)
    code = rows["prev1_code"].to_numpy(dtype=np.int64)
    valid = (code >= 0) & np.isfinite(previous[:, 0])
    out = np.full(len(rows), np.nan)
    out[valid] = previous[np.flatnonzero(valid), code[valid]]
    return out


def _setup(frame: pd.DataFrame, length: int) -> Column:
    label = frame[f"prev{length - 1}_class"]
    for lag in range(length - 2, 0, -1):
        label = label + ">" + frame[f"prev{lag}_class"]
    return label + ">" + frame["cur_class"]


def _group_sums(codes: NDArray[np.int64], size: int, *arrays: Floats) -> list[Floats]:
    return [
        np.bincount(codes, weights=array, minlength=size).astype(np.float64) for array in arrays
    ]


def _own_mean(excess: Floats, weight: Floats, keys: Column) -> Floats:
    """Each row's group mean of ``excess`` per unit of ``weight`` (its pitcher or hitter's)."""
    codes, _ = pd.factorize(keys)
    top, bottom = _group_sums(codes.astype(np.int64), int(codes.max()) + 1, excess, weight)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean: Floats = top[codes] / bottom[codes]
    return np.nan_to_num(mean)


def evaluate_sequence_effectiveness(
    pitches: pd.DataFrame,
    expected: pd.DataFrame,
    propensity: Floats | None = None,
    length: int = 2,
    rates: Sequence[str] = EFFECT_RATES,
    min_pitches: int = MIN_PITCHES,
    clip: float = PROPENSITY_CLIP,
    center: bool = True,
) -> pd.DataFrame:
    """Residual effectiveness of every ``length``-pitch sequence: see the module docstring.

    Args:
        pitches: ``gold.pitch_sequence`` rows (with transition features) of the evaluation
            season(s); the model must not have been fitted on them.
        expected: ``predict_pitch_outcome(pitch-only)`` for the same rows (same index).
        propensity: Per-row ``P(setup)`` from :func:`previous_pitch_propensity`, or ``None`` for
            an unweighted table.
        length: Sequence length (2-5).
        rates: Which rates (names of :data:`~src.sequencing.outcomes.RATE_DEFINITIONS`).
        min_pitches: Sequences with fewer pitches are dropped.
        clip: Smallest propensity used (largest weight is ``1 / clip``).
        center: Subtract the evaluation set's overall bias (``_season_bias``: the mean of actual
            minus expected over every pitch, weighted like the groups) from every effect.

    Returns:
        One row per sequence: ``pitches``, ``ess`` (effective sample size), and per rate
        ``_actual``, ``_expected``, ``_season_bias``, ``_excess``, ``_excess_ipw`` (weighted), ``_se``, ``_z``,
        ``_p``, ``_q``, ``_shrunk``, ``_vs_pitcher``, ``_vs_hitter``; ``low_sample``.
    """
    keep = pitches["cur_class"].notna()
    for lag in range(1, length):
        keep &= pitches[f"prev{lag}_class"].notna()
    frame = add_outcome_columns(pitches[keep])
    exp = expected.loc[frame.index]
    codes, labels = pd.factorize(_setup(frame, length))
    size = len(labels)
    codes = codes.astype(np.int64)
    weights: Floats = np.ones(len(frame), dtype=np.float64)
    if propensity is not None:
        p = pd.Series(propensity, index=pitches.index).loc[frame.index].to_numpy(dtype=np.float64)
        weights = np.asarray(
            np.where(np.isfinite(p), 1.0 / np.clip(p, clip, 1.0), 1.0), dtype=np.float64
        )
    out = pd.DataFrame({"sequence": labels})
    count = np.bincount(codes, minlength=size).astype(np.float64)
    (sum_w,) = _group_sums(codes, size, weights)
    (sum_w2,) = _group_sums(codes, size, weights**2)
    out["pitches"] = count.astype(np.int64)
    out["ess"] = sum_w**2 / np.where(sum_w2 > 0, sum_w2, np.nan)
    for rate in rates:
        numerator, denominator = RATE_DEFINITIONS[rate]
        den = frame[denominator].to_numpy(dtype=np.float64)
        actual = frame[numerator].to_numpy(dtype=np.float64)
        p_exp = exp[rate].to_numpy(dtype=np.float64)
        excess = (actual - p_exp) * den
        variance = p_exp * (1.0 - p_exp) * den
        n, a, e, x, _v, wx, wd, wv = _group_sums(
            codes, size, den, actual * den, p_exp * den, excess, variance,
            weights * excess, weights * den, weights**2 * variance,
        )  # fmt: skip
        # The pitch-only model is fitted on earlier seasons, so it can be off by a constant on
        # this one (drift in the league's rates, the zone, the classes). That constant is the
        # season's bias; subtracting it leaves effects relative to the average sequence.
        bias = float(np.sum(weights * excess) / np.sum(weights * den)) if center else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"{rate}_actual"] = a / n
            out[f"{rate}_expected"] = e / n
            out[f"{rate}_season_bias"] = bias
            out[f"{rate}_excess"] = x / n - bias
            out[f"{rate}_excess_ipw"] = wx / wd - bias
            out[f"{rate}_se"] = np.sqrt(wv) / wd
            out[f"{rate}_z"] = out[f"{rate}_excess_ipw"] / out[f"{rate}_se"]
            for name, keys in (("pitcher", frame["pitcher"]), ("hitter", frame["batter"])):
                own = _own_mean(excess, den, keys.astype(str) + "|" + frame["cur_class"])
                (adjusted,) = _group_sums(codes, size, excess - own * den)
                out[f"{rate}_vs_{name}"] = adjusted / n
        out[f"{rate}_p"] = 2.0 * scipy_stats.norm.sf(np.abs(out[f"{rate}_z"].fillna(0.0)))
        out[f"{rate}_shrunk"] = shrink_toward_zero(
            out[f"{rate}_excess_ipw"].to_numpy(), out[f"{rate}_se"].to_numpy()
        )
    out = out[out["pitches"] >= min_pitches].reset_index(drop=True)
    for rate in rates:
        out[f"{rate}_q"] = benjamini_hochberg(out[f"{rate}_p"].to_numpy())
    out["low_sample"] = out["pitches"] < MIN_PITCHES
    return out.sort_values("pitches", ascending=False).reset_index(drop=True)


def load_stored_propensity(
    connection: duckdb.DuckDBPyConnection,
    rows: pd.DataFrame,
    season: int,
    run_id: str | None = None,
) -> Floats:
    """``P(setup pitch)`` for ``rows`` of a season from a recorded next-pitch run.

    Reads ``meta.next_pitch_predictions`` (the walk-forward probabilities of the stored model for
    that season, scored by models fitted on earlier seasons only), aligns them to ``rows``
    (outcome-matrix rows with the sequence keys and ``prev1_code``) and applies
    :func:`previous_pitch_propensity`.

    Args:
        connection: Warehouse connection.
        rows: The season's pitches in game order (``load_outcome_matrix`` output).
        season: The season.
        run_id: A recorded run; the newest run that scored ``season`` when omitted.
    """
    if run_id is None:
        found = connection.execute(
            "SELECT p.run_id FROM meta.next_pitch_predictions p JOIN meta.next_pitch_runs r "
            f"USING (run_id) WHERE p.season = {int(season)} ORDER BY r.run_at DESC LIMIT 1"
        ).fetchone()
        if found is None:
            raise ValueError(f"no recorded next-pitch run scored season {season}")
        run_id = str(found[0])
    columns = ", ".join(f"p_{name.lower()}" for name in PITCH_CLASSES)
    stored = connection.execute(
        f"SELECT game_pk, at_bat_number, pitch_number, {columns} FROM meta.next_pitch_predictions "
        f"WHERE run_id = '{run_id}' AND season = {int(season)} AND model = 'lightgbm'"
    ).df()
    keyed = rows[["game_pk", "at_bat_number", "pitch_number"]].merge(
        stored, on=["game_pk", "at_bat_number", "pitch_number"], how="left"
    )
    probabilities = keyed[[f"p_{name.lower()}" for name in PITCH_CLASSES]].to_numpy(np.float64)
    return previous_pitch_propensity(rows, probabilities)


def main(argv: list[str] | None = None) -> int:
    """Print the residual effectiveness of one season's 2-pitch sequences.

    The pitch-only outcome models are fitted on the seasons before it; the propensity weights
    come from a recorded next-pitch run (:func:`load_stored_propensity`).
    """
    import argparse

    from src.core.config import get_settings
    from src.sequencing.next_pitch import training_seasons
    from src.sequencing.pitch_outcome import (
        OutcomeSettings,
        fit_pitch_outcome_models,
        load_outcome_matrix,
        predict_pitch_outcome,
    )
    from src.warehouse.warehouse import connect

    parser = argparse.ArgumentParser(description="Sequence effectiveness (Model C)")
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--run-id", help="recorded next-pitch run for the propensities")
    parser.add_argument("--no-weights", action="store_true", help="skip the propensity weights")
    parser.add_argument("--json", help="write the table to this JSON file")
    arguments = parser.parse_args(argv)
    settings = OutcomeSettings(n_jobs=get_settings().runtime.n_jobs)
    with connect(read_only=True) as connection:
        train = pd.concat(
            [
                load_outcome_matrix(
                    season, connection, settings.train_rows_per_season, settings.seed
                )
                for season in training_seasons(arguments.season)
            ],
            ignore_index=True,
        )
        test = load_outcome_matrix(arguments.season, connection)
        models = fit_pitch_outcome_models(train, "pitch", settings)
        expected = predict_pitch_outcome(test, models)
        weights = None
        if not arguments.no_weights:
            weights = load_stored_propensity(connection, test, arguments.season, arguments.run_id)
    table = evaluate_sequence_effectiveness(test, expected, weights, min_pitches=300)
    columns = [
        "sequence",
        "pitches",
        "ess",
        "csw_rate_excess_ipw",
        "csw_rate_q",
        "whiff_per_swing_excess_ipw",
        "whiff_per_swing_q",
    ]
    print(table[columns].head(20).round(4).to_string())
    print(
        f"{int((table['csw_rate_q'] < 0.05).sum())} of {len(table)} sequences with q < 0.05 on csw_rate"
    )
    if arguments.json:
        table.to_json(arguments.json, orient="records")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
