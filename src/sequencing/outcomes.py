"""What happens to the pitch after a sequence: outcome rates, sequence tests, adjusted effects.

In plain words: measures what happens after certain orders of pitches.

The unit is the **pitch**, not the plate appearance: a sequence ``FF>SL`` is credited with the
slider's outcome (swing, whiff, chase, contact quality, run value), and the earlier pitches are
its setup. Plate-appearance outcomes (a strikeout, a walk) are reported only as *pitch-ending*
rates: the share of these pitches that ended the plate appearance that way.

Nothing here is causal. Pitchers choose their sequences, so a sequence's outcomes mix the
effect of the setup with who threw it, to whom, in which count. :func:`evaluate_pitch_sequences`
compares a pitch after a setup with the same pitch class overall; the context adjustment in
:func:`calculate_sequence_context_adjusted_metrics` compares it with what the pitch itself would
earn (an expected value from a model that knows the pitch but not the setup). Even then the
residual is an association (README §5).

Small samples are handled three ways: Wilson intervals, an empirical-Bayes rate pulled toward the
same pitch class's overall rate, and a Benjamini-Hochberg q-value across every sequence tested.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import pandas as pd

from src.analysis.analytics_schemas import Column
from src.sequencing.stats import (
    MIN_PITCHES,
    benjamini_hochberg,
    fit_beta_prior,
    proportion_pvalue,
    shrunk_rate,
    wilson_interval,
)

STRIKEOUT_EVENTS: Final[tuple[str, ...]] = ("strikeout", "strikeout_double_play")
WEAK_CONTACT_CODE: Final[int] = 1
"""``launch_speed_angle`` 1 is Savant's "weak" bucket."""

RATE_DEFINITIONS: Final[dict[str, tuple[str, str]]] = {
    "swing_rate": ("cur_swing", "den_all"),
    "whiff_per_swing": ("cur_whiff", "den_swing"),
    "contact_per_swing": ("cur_contact", "den_swing"),
    "chase_rate": ("cur_chase", "den_out_of_zone"),
    "called_strike_rate": ("cur_called_strike", "den_all"),
    "csw_rate": ("cur_csw", "den_all"),
    "hard_hit_per_bip": ("cur_hard_hit", "den_in_play"),
    "barrel_per_bip": ("cur_barrel", "den_in_play"),
    "weak_per_bip": ("cur_weak", "den_in_play"),
    "ground_ball_per_bip": ("cur_ground_ball", "den_in_play"),
    "fly_ball_per_bip": ("cur_fly_ball", "den_in_play"),
    "strikeout_ending": ("cur_strikeout", "den_all"),
    "walk_ending": ("cur_walk", "den_all"),
}
"""Rate name to (numerator column, denominator column) of :func:`add_outcome_columns`."""
FLAG_COLUMNS: Final[tuple[str, ...]] = (
    "cur_swing", "cur_whiff", "cur_contact", "cur_chase", "cur_called_strike", "cur_csw",
    "cur_hard_hit", "cur_barrel",
)  # fmt: skip
HEADLINE_RATES: Final[tuple[str, ...]] = ("whiff_per_swing", "chase_rate", "csw_rate")


def _flag(condition: Column) -> Column:
    """A 0/1 int8 column from a condition; a missing value (all-null source) is 0."""
    return condition.fillna(False).astype(bool).astype("int8")


def _missing_flags(out: pd.DataFrame) -> pd.DataFrame:
    """Derive the base flags a frame lacks from ``cur_swing``, ``cur_whiff``, result and zone.

    ``gold.pitch_sequence`` carries every flag; the outcome-model matrix carries only the
    ingredients, and the contact, called-strike, CSW and chase flags follow from them.
    """
    result, zone = out["cur_result"], out["cur_zone"]
    derived = {
        "cur_contact": (out["cur_swing"] == 1) & (out["cur_whiff"] == 0),
        "cur_called_strike": result == "called_strike",
        "cur_csw": result.isin(["whiff", "called_strike"]),
        "cur_chase": (out["cur_swing"] == 1) & zone.between(11, 14),
        "cur_hard_hit": pd.Series(False, index=out.index),
        "cur_barrel": pd.Series(False, index=out.index),
    }
    for name, condition in derived.items():
        if name not in out.columns:
            out[name] = _flag(condition)
    return out


def _optional(out: pd.DataFrame, name: str) -> pd.Series[Any]:
    """The column ``name``, or an all-missing column when the frame does not carry it."""
    return out[name] if name in out.columns else pd.Series(np.nan, index=out.index)


def add_outcome_columns(pitches: pd.DataFrame) -> pd.DataFrame:
    """Add the 0/1 numerators and denominators of :data:`RATE_DEFINITIONS` and run value.

    ``run_value`` is from the pitcher's side, in runs (``-delta_run_exp``): positive helps him.
    Statcast's ``delta_run_exp`` is a base-out run-expectancy change of the whole play, so it is
    right for comparing pitches in one analysis and wrong for exact run accounting (README §9).
    Columns the frame does not carry (contact quality, batted-ball type, events) give 0 for the
    rates that need them.
    """
    out = _missing_flags(pitches.copy())
    for flag in FLAG_COLUMNS:
        # A pitch without tracking has a NULL flag: it counts in no numerator.
        out[flag] = out[flag].fillna(0).astype("int8")
    in_play = out["cur_result"] == "in_play"
    out["den_all"] = 1
    out["den_swing"] = out["cur_swing"]
    out["den_out_of_zone"] = out["cur_zone"].between(11, 14).fillna(False).astype("int8")
    out["den_in_play"] = in_play.astype("int8")
    weak = _optional(out, "cur_launch_speed_angle") == WEAK_CONTACT_CODE
    out["cur_weak"] = _flag(in_play & weak)
    out["cur_ground_ball"] = _flag(in_play & (_optional(out, "cur_bb_type") == "ground_ball"))
    out["cur_fly_ball"] = _flag(in_play & (_optional(out, "cur_bb_type") == "fly_ball"))
    out["cur_strikeout"] = _flag(_optional(out, "cur_events").isin(STRIKEOUT_EVENTS))
    out["cur_walk"] = _flag(_optional(out, "cur_events") == "walk")
    out["run_value"] = -out["cur_delta_run_exp"]
    out["exit_velocity"] = _optional(out, "cur_launch_speed").where(in_play)
    out["xwoba_on_contact"] = _optional(out, "cur_xwoba").where(in_play)
    return out


def calculate_sequence_outcome_metrics(
    pitches: pd.DataFrame,
    by: Sequence[str],
    rates: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Outcome rates of the current pitch for each group (e.g. ``["prev1_class", "cur_class"]``).

    Each rate has its successes, trials, the rate, a 95% Wilson interval (``_low``/``_high``) and
    an empirical-Bayes ``_shrunk`` rate (pulled toward the all-group mean, with a strength fitted
    on the groups themselves). ``pitches`` is the group size; ``low_sample`` flags fewer than
    :data:`~src.sequencing.stats.MIN_PITCHES`. Also: ``exit_velocity``, ``xwoba_on_contact`` and
    ``run_value_per_100`` (runs saved per 100 pitches, the pitcher's side).
    """
    names = list(rates) if rates is not None else list(RATE_DEFINITIONS)
    frame = add_outcome_columns(pitches) if "den_all" not in pitches.columns else pitches
    columns = sorted({column for name in names for column in RATE_DEFINITIONS[name]})
    sums = frame.groupby(list(by), sort=True, observed=True)[columns].sum()
    out = sums.index.to_frame(index=False)
    out["pitches"] = frame.groupby(list(by), sort=True, observed=True).size().to_numpy()
    for name in names:
        numerator, denominator = RATE_DEFINITIONS[name]
        s = sums[numerator].to_numpy(dtype=np.float64)
        n = sums[denominator].to_numpy(dtype=np.float64)
        low, high = wilson_interval(s, n)
        mean, strength = fit_beta_prior(s, n)
        out[f"{name}_n"] = n
        out[name] = np.divide(s, n, out=np.full_like(s, np.nan), where=n > 0)
        out[f"{name}_low"], out[f"{name}_high"] = low, high
        out[f"{name}_shrunk"] = shrunk_rate(s, n, mean, strength)
    grouped = frame.groupby(list(by), sort=True, observed=True)
    out["exit_velocity"] = grouped["exit_velocity"].mean().to_numpy()
    out["xwoba_on_contact"] = grouped["xwoba_on_contact"].mean().to_numpy()
    out["run_value_per_100"] = 100.0 * grouped["run_value"].mean().to_numpy()
    out["low_sample"] = out["pitches"] < MIN_PITCHES
    return out


def _setup_label(frame: pd.DataFrame, length: int) -> Column:
    """The pitches before the current one as ``"FF>SL"`` (oldest first)."""
    label = frame[f"prev{length - 1}_class"]
    for lag in range(length - 2, 0, -1):
        label = label + ">" + frame[f"prev{lag}_class"]
    return label


def evaluate_pitch_sequences(
    pitches: pd.DataFrame,
    length: int = 2,
    rates: Sequence[str] = HEADLINE_RATES,
    min_pitches: int = MIN_PITCHES,
    fdr: float = 0.05,
) -> pd.DataFrame:
    """Does the setup change what the pitch does? Every ``length``-pitch sequence, tested.

    For each sequence (the earlier ``length - 1`` pitches and the pitch itself), each rate is
    compared with the **same pitch class thrown after anything**: ``<rate>_baseline``, the
    difference ``_diff``, the empirical-Bayes difference ``_shrunk_diff`` (small samples pulled
    toward 0) and a two-sided z-test ``_p``. ``_q`` corrects ``_p`` for the number of sequences
    tested (Benjamini-Hochberg) and ``_fdr`` is true where ``_q <= fdr``. Sequences with fewer
    than ``min_pitches`` pitches are dropped; ``low_sample`` flags those under
    :data:`~src.sequencing.stats.MIN_PITCHES` when ``min_pitches`` is lowered below it.
    """
    keep = pitches["cur_class"].notna()
    for lag in range(1, length):
        keep &= pitches[f"prev{lag}_class"].notna()
    frame = add_outcome_columns(pitches[keep]).assign(setup=lambda f: _setup_label(f, length))
    baseline = calculate_sequence_outcome_metrics(frame, ["cur_class"], rates).set_index(
        "cur_class"
    )
    table = calculate_sequence_outcome_metrics(frame, ["setup", "cur_class"], rates)
    table.insert(0, "sequence", table["setup"] + ">" + table["cur_class"])
    table = table[table["pitches"] >= min_pitches].reset_index(drop=True)
    for name in rates:
        s = table[name] * table[f"{name}_n"]
        n = table[f"{name}_n"]
        base = table["cur_class"].map(baseline[name]).to_numpy(dtype=np.float64)
        _, strength = fit_beta_prior(s.to_numpy(), n.to_numpy())
        table[f"{name}_baseline"] = base
        table[f"{name}_diff"] = table[name] - base
        table[f"{name}_shrunk_diff"] = (s + base * strength) / (n + strength) - base
        table[f"{name}_p"] = proportion_pvalue(s.to_numpy(), n.to_numpy(), base)
        table[f"{name}_q"] = benjamini_hochberg(table[f"{name}_p"].to_numpy())
        table[f"{name}_fdr"] = table[f"{name}_q"] <= fdr
    return table.sort_values("pitches", ascending=False).reset_index(drop=True)


def calculate_sequence_context_adjusted_metrics(
    pitches: pd.DataFrame,
    expected: pd.DataFrame,
    by: Sequence[str],
    rates: Sequence[str] = ("swing_rate", "whiff_per_swing", "csw_rate"),
) -> pd.DataFrame:
    """Actual minus expected rates by group, where *expected* ignores the sequence.

    Args:
        pitches: The pitches (aligned with ``expected``).
        expected: One column per rate in ``rates`` holding each pitch's expected probability of
            the numerator event given the pitch and its context but **not** the earlier
            pitches (from :func:`src.sequencing.pitch_outcome.fit_pitch_outcome_models`). For a
            conditional rate (whiff per swing) the expected value is only read on the swings.
        by: Grouping columns.
        rates: Which rates to adjust.

    Returns:
        Per group: ``pitches`` and, per rate, ``_actual``, ``_expected``, ``_excess`` (the
        difference), its standard error under independent Bernoulli pitches (``_se``) and
        ``_z``. A positive ``_excess`` means the outcome happened more than the pitch alone
        predicts; it is an association, not an effect.
    """
    frame = add_outcome_columns(pitches)
    groups = list(by)
    out = frame.groupby(groups, sort=True, observed=True).size().rename("pitches").reset_index()
    for name in rates:
        numerator, denominator = RATE_DEFINITIONS[name]
        weight = frame[denominator].to_numpy(dtype=np.float64)
        p = expected[name].to_numpy(dtype=np.float64)
        work = frame[groups].copy()
        work["n"] = weight
        work["actual"] = frame[numerator].to_numpy(dtype=np.float64) * weight
        work["expected"] = p * weight
        work["variance"] = p * (1.0 - p) * weight
        sums = work.groupby(groups, sort=True, observed=True)[
            ["n", "actual", "expected", "variance"]
        ].sum()
        n = sums["n"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"{name}_actual"] = sums["actual"].to_numpy() / n
            out[f"{name}_expected"] = sums["expected"].to_numpy() / n
            out[f"{name}_excess"] = out[f"{name}_actual"] - out[f"{name}_expected"]
            out[f"{name}_se"] = np.sqrt(sums["variance"].to_numpy()) / n
            out[f"{name}_z"] = out[f"{name}_excess"] / out[f"{name}_se"]
    out["low_sample"] = out["pitches"] < MIN_PITCHES
    return out
