r"""How small an effect each model's adoption test can find: planted signals, real harness.

In plain words: works out how big an improvement must be before our tests could notice it.

Every candidate input is judged by the paired walk-forward test and the adoption rule (choose on
2017-2021, confirm on 2022-2026). This module measures that test's **power**: how often a column
that truly carries a known amount of information passes, and how often pure noise passes.

The simulation, per model:

1. **Truth.** The model's own baseline is fitted once on every row (in sample), on the real
   outcomes. Its predictions are taken as the true chance (home win), the true mean (runs,
   strikeouts) or the true location of the margin distribution (spread). Counts get the
   negative-binomial size fitted around those means, margins the ordered logit
   (:class:`~src.spreads.spread_models.MarginDistribution`).
2. **Planted signal.** A hidden standard-normal ``z`` per row moves the truth by ``beta``: the
   home-win log-odds by ``beta * z``; a count's mean by the factor ``exp(beta * z - beta**2/2)``
   (mean-preserving); a margin's location by ``beta * z`` runs.
3. **Known effect.** The gain an oracle that knows ``z`` has over the best prediction without
   it is the variance over ``z`` of the expected outcome, averaged over the scored rows. It is
   computed exactly (Gauss-Hermite quadrature), and ``beta`` is solved so that this **planted
   gain** equals a target: a Brier gain for the home-win models, a squared-error gain for the
   others, in the same units as the harness's differences.
4. **Replicates.** Outcomes are drawn from the planted truth for every row. The model's real
   walk-forward is run twice on them, with its baseline columns and with the baseline columns
   plus ``planted_signal`` (= ``z``), and the two are compared with the harness's own scoring
   (:func:`src.modeling.model_experiments.score_experiment` for the home-win models,
   :func:`src.modeling.datapoint_ablation.compare` for the others). A gain of 0 plants pure
   noise: its pass rate is the test's false-positive rate.

Each replicate uses the same random numbers at every gain (common random numbers: ``z`` and
the uniforms behind the outcomes depend only on the replicate), so the power curve moves only
with the gain.

Limits. The baseline is correctly specified for the truth (the truth is its own fit), the
planted column is independent of every other input, and the simulated outcomes are independent
from game to game (real days share weather and doubleheaders share teams). Each makes the test
look slightly more powerful than it is for a real feature, which is partly redundant with the
inputs the model has. Simulated margins stop at ±10 runs (the distribution's end categories).

CLI
---
    python -m src.modeling.power_calculator --model home_compact --replicates 100 \
        --out data/research/power_calculator_2026-11-16
    python -m src.modeling.power_calculator --model totals --summary \
        --out data/research/power_calculator_2026-11-16

Results are appended to ``<out>/<model>_replicates.csv`` as they finish, and a rerun skips the
replicates already there, so a stopped run resumes. ``<out>/<model>_summary.csv`` holds the
power at each gain and ``<out>/<model>_truth.npz`` the truth every worker reads.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats
from scipy.special import expit, logit

from src.core.config import get_logger
from src.features import feature_sets
from src.features.datapoint_registry import ModelName
from src.modeling import model_experiments as me
from src.modeling.datapoint_ablation import PERIODS, Period, PeriodScore, compare
from src.modeling.parallel_runs import default_workers, map_single_threaded
from src.modeling.run_models import (
    CALIBRATION_FRACTION,
    EstimatorBuilder,
    fold_slices,
    home_win_probability,
)
from src.spreads import spread_features, spread_models
from src.spreads.spread_models import SUPPORT, MarginDistribution
from src.strikeouts import strikeout_features, strikeout_models
from src.totals import total_features, total_models
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

Outcome = Literal["binary", "count", "margin"]
MODEL_NAMES: Final[tuple[ModelName, ...]] = (
    "home_compact",
    "home_v2",
    "totals",
    "spread",
    "strikeouts",
)
OUTCOMES: Final[dict[ModelName, Outcome]] = {
    "home_compact": "binary",
    "home_v2": "binary",
    "totals": "count",
    "spread": "margin",
    "strikeouts": "count",
}
PLANTED_COLUMN: Final[str] = "planted_signal"
"""The candidate's extra column: the hidden ``z`` itself."""
DEFAULT_GAINS: Final[dict[ModelName, tuple[float, ...]]] = {
    "home_compact": (0.0, 0.0001, 0.0002, 0.0003, 0.0005, 0.001, 0.002),
    "home_v2": (0.0, 0.0001, 0.0002, 0.0003, 0.0005, 0.001, 0.002),
    "totals": (0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32),
    "spread": (0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32),
    "strikeouts": (0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08),
}
"""Planted gains per model: Brier for the home-win models (baseline about 0.24), squared error of
the expected runs (about 20), margin (about 20) and strikeouts (about 4.9). 0 is pure noise."""
TARGET_POWER: Final[float] = 0.8
QUADRATURE_NODES: Final[int] = 40
SEED: Final[int] = 20261116


# ---------------------------------------------------------------------------
# The truth and the planted signal (pure)
# ---------------------------------------------------------------------------
class Truth(NamedTuple):
    """The true outcome model of every row, before any signal is planted."""

    outcome: Outcome
    location: NDArray[np.float64]
    """True home-win chance (binary), mean (count) or margin location (margin), per row."""
    size: float = 0.0
    """Negative-binomial size of a count (unused otherwise)."""
    margins: MarginDistribution | None = None
    """The margin distribution (margin only)."""


def planted_location(truth: Truth, beta: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
    """The truth with ``beta * z`` planted (the shape of ``z``, broadcast against the rows)."""
    location = truth.location.reshape(-1, *([1] * (z.ndim - 1))) if z.ndim > 1 else truth.location
    if truth.outcome == "binary":
        chance = np.clip(location, 1e-9, 1 - 1e-9)
        result: NDArray[np.float64] = expit(logit(chance) + beta * z)
        return result
    if truth.outcome == "count":
        mean: NDArray[np.float64] = location * np.exp(beta * z - beta**2 / 2)
        return mean
    shifted: NDArray[np.float64] = location + beta * z
    return shifted


def expected_outcome(truth: Truth, location: NDArray[np.float64]) -> NDArray[np.float64]:
    """The expected outcome at each planted location (any shape)."""
    if truth.outcome != "margin":
        return location
    assert truth.margins is not None
    chances = truth.margins.probabilities(location.ravel())
    expected: NDArray[np.float64] = chances @ np.asarray(SUPPORT, dtype=np.float64)
    return expected.reshape(location.shape)


def planted_gain(truth: Truth, beta: float, rows: NDArray[np.bool_] | None = None) -> float:
    """Mean squared-error (Brier) gain of knowing ``z`` over the best prediction without it.

    For each row that is the variance over ``z`` of the expected outcome, computed with
    Gauss-Hermite quadrature on the standard normal; ``rows`` picks the rows averaged.
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(QUADRATURE_NODES)
    weights = weights / weights.sum()
    selected = truth if rows is None else truth._replace(location=truth.location[rows])
    grid = np.broadcast_to(nodes, (len(selected.location), len(nodes)))
    values = expected_outcome(selected, planted_location(selected, beta, grid))
    mean = values @ weights
    variance = ((values - mean[:, None]) ** 2) @ weights
    return float(variance.mean())


def beta_for_gain(
    truth: Truth, gain: float, rows: NDArray[np.bool_] | None = None, tolerance: float = 1e-10
) -> float:
    """The ``beta`` whose :func:`planted_gain` equals ``gain`` (0 for a gain of 0).

    Raises:
        ValueError: If ``gain`` is negative or no ``beta`` up to 1,000 reaches it.
    """
    if gain < 0:
        raise ValueError("a planted gain cannot be negative")
    if gain == 0:
        return 0.0
    low, high = 0.0, 0.01
    while planted_gain(truth, high, rows) < gain:
        low, high = high, high * 2
        if high > 1000:
            raise ValueError(f"no planted signal reaches a gain of {gain}")
    while high - low > tolerance * max(1.0, high):
        middle = (low + high) / 2
        low, high = (middle, high) if planted_gain(truth, middle, rows) < gain else (low, middle)
    return (low + high) / 2


class Draw(NamedTuple):
    """One replicate's random numbers: the hidden signal and the outcome uniforms."""

    z: NDArray[np.float64]
    uniforms: NDArray[np.float64]


def replicate_draw(rows: int, replicate: int, seed: int = SEED) -> Draw:
    """The replicate's random numbers, the same at every gain (common random numbers)."""
    generator = np.random.default_rng((seed, replicate))
    z = generator.standard_normal(rows)
    return Draw(z, generator.random(rows))


def simulate_outcomes(truth: Truth, beta: float, draw: Draw) -> NDArray[np.int64]:
    """Outcomes drawn from the planted truth by inverting each row's distribution."""
    location = planted_location(truth, beta, draw.z)
    if truth.outcome == "binary":
        wins: NDArray[np.int64] = (draw.uniforms < location).astype(np.int64)
        return wins
    if truth.outcome == "count":
        success = truth.size / (truth.size + location)
        counts = stats.nbinom.ppf(draw.uniforms, truth.size, success)
        drawn: NDArray[np.int64] = np.maximum(np.nan_to_num(counts), 0).astype(np.int64)
        return drawn
    assert truth.margins is not None
    cumulative = truth.margins.cumulative(location)
    category = (draw.uniforms[:, None] > cumulative).sum(axis=1)
    margins: NDArray[np.int64] = np.asarray(SUPPORT, dtype=np.int64)[category]
    return margins


# ---------------------------------------------------------------------------
# The models (warehouse frames and the harness's walk-forwards)
# ---------------------------------------------------------------------------
class PowerFrame(NamedTuple):
    """A model's baseline inputs and real outcomes, as its harness test reads them."""

    model: ModelName
    features: pd.DataFrame
    labels: pd.Series[Any]
    seasons: pd.Series[int]
    dates: pd.Series[Any]
    game_ids: pd.Series[int]
    scored: NDArray[np.bool_]
    """Rows the harness scores (a protocol period, and for the home-win models June-September)."""


def _scored_rows(seasons: pd.Series[int], dates: pd.Series[Any], months: bool) -> NDArray[np.bool_]:
    in_period: NDArray[np.bool_] = me.PROTOCOL.period_of(seasons).ne("").to_numpy(dtype=bool)
    if not months:
        return in_period
    month = pd.to_datetime(dates).dt.month
    in_months: NDArray[np.bool_] = month.isin(me.PROTOCOL.scored_months).to_numpy(dtype=bool)
    return in_period & in_months


def _home_frame(model: ModelName, data: me.ExperimentData) -> PowerFrame:
    features = data.features.reset_index(drop=True)
    return PowerFrame(
        model, features, data.labels.reset_index(drop=True), data.seasons.reset_index(drop=True),
        data.dates.reset_index(drop=True), data.game_ids.reset_index(drop=True),
        _scored_rows(data.seasons, data.dates, months=True),
    )  # fmt: skip


def _plain_frame(
    model: ModelName, frame: pd.DataFrame, base: list[str], label: str, season: str
) -> PowerFrame:
    frame = frame.reset_index(drop=True)
    dates = pd.to_datetime(frame["game_date"]).dt.date
    seasons = frame[season].astype(int)
    return PowerFrame(
        model, frame[base], frame[label], seasons, dates, frame["game_pk"],
        _scored_rows(seasons, dates, months=False),
    )  # fmt: skip


def load_power_frame(model: ModelName) -> PowerFrame:
    """The baseline frame of ``model``, loaded as :mod:`src.modeling.datapoint_ablation` loads it."""
    with connect(read_only=True) as connection:
        if model == "home_compact":
            return _home_frame(model, me.compact_data(connection))
        if model == "home_v2":
            return _home_frame(model, me.v2_data(connection, False))
        if model == "totals":
            return _totals_frame(connection)
        if model == "spread":
            inputs = spread_features.load_spread_inputs(connection)
            frame = spread_features.prepare_spread_frame(inputs)
            base = spread_features.build_spread_feature_set(
                spread_features.v2_feature_columns(inputs), spread_features.SPREAD_GROUPS
            ).columns
            return _plain_frame(
                model, frame, list(base), spread_features.MARGIN_COLUMN, feature_sets.SEASON_COLUMN
            )
        inputs_k = strikeout_features.load_strikeout_inputs(connection)
        frame_k = strikeout_features.prepare_strikeout_frame(inputs_k)
        base_k = strikeout_features.build_strikeout_feature_set(
            strikeout_features.STRIKEOUT_GROUPS
        ).columns
        return _plain_frame(
            model, frame_k, list(base_k), strikeout_features.STRIKEOUT_COLUMN,
            strikeout_features.SEASON_COLUMN,
        )  # fmt: skip


def _totals_frame(connection: Any) -> PowerFrame:
    inputs = total_features.load_total_inputs(connection)
    lineup_columns = feature_sets.lineup_feature_columns(inputs.lineup_features)
    v2_columns = feature_sets.build_feature_set(
        "v2", lineup_columns, include_team_strength=True,
        bullpen_groups=("rest", "roster", "available"),
    ).columns  # fmt: skip
    frame = total_features.prepare_total_frame(inputs)
    base = total_features.build_total_feature_set(
        v2_columns, list(frame.columns), total_features.BASE_GROUPS
    ).columns
    return _plain_frame(
        "totals", frame, list(base), total_features.TOTAL_COLUMN, feature_sets.SEASON_COLUMN
    )


def _home_builder(model: ModelName) -> EstimatorBuilder:
    if model == "home_compact":
        return me.compact_builder(me.logistic_model(0.01))
    return me.ensemble_builder("stumps")


def _count_builder(model: ModelName) -> total_models.TotalBuilder:
    if model == "totals":
        return total_models.build_total_ensemble
    return strikeout_models.build_strikeout_ensemble


def fit_truth(frame: PowerFrame) -> Truth:
    """The model's baseline fitted on every row with the real outcomes (the truth)."""
    train = (frame.features, frame.labels)
    outcome = OUTCOMES[frame.model]
    if outcome == "binary":
        slices = fold_slices(train, frame.features, CALIBRATION_FRACTION)
        fitted = _home_builder(frame.model)(slices.x_fit, slices.y_fit, slices.x_cal, slices.y_cal)
        chance = np.asarray(home_win_probability(fitted, slices.x_test), dtype=np.float64)
        return Truth("binary", chance)
    if outcome == "count":
        means = total_models.fold_totals(train, frame.features, _count_builder(frame.model)).means
        location = np.asarray(means, dtype=np.float64)
        return Truth("count", location, total_models.fit_dispersion(frame.labels, location))
    prediction = spread_models.fold_spreads(
        train, frame.features, spread_models.build_spread_ensemble
    )
    location = np.asarray(prediction.means, dtype=np.float64)
    distribution = spread_models.fit_margin_distribution(frame.labels, location)
    return Truth("margin", location, margins=distribution)


def save_truth(truth: Truth, path: Path) -> None:
    """Write ``truth`` to ``path`` (an ``.npz`` every worker reads)."""
    margins = truth.margins
    np.savez(
        path,
        outcome=np.array(truth.outcome),
        location=truth.location,
        size=np.array(truth.size),
        slope=np.array(np.nan if margins is None else margins.slope),
        cutpoints=np.array([] if margins is None else margins.cutpoints, dtype=np.float64),
    )


def load_truth(path: Path) -> Truth:
    """The truth :func:`save_truth` wrote."""
    with np.load(path) as stored:
        outcome: Outcome = str(stored["outcome"])  # type: ignore[assignment]
        margins = (
            MarginDistribution(
                slope=float(stored["slope"]),
                cutpoints=tuple(float(c) for c in stored["cutpoints"]),
            )
            if outcome == "margin"
            else None
        )
        return Truth(outcome, stored["location"].astype(np.float64), float(stored["size"]), margins)


def walk_forward(frame: PowerFrame, features: pd.DataFrame, labels: pd.Series[Any]) -> pd.DataFrame:
    """The model's harness walk-forward on ``features`` and ``labels``."""
    if OUTCOMES[frame.model] == "binary":
        data = me.ExperimentData(features, labels, frame.seasons, frame.dates, frame.game_ids)
        return me.out_of_sample(data, _home_builder(frame.model))
    if frame.model == "spread":
        return spread_models.walk_forward_spreads(features, labels, frame.seasons).games
    return total_models.walk_forward_totals(
        features, labels, frame.seasons, builder=_count_builder(frame.model)
    )


def score(
    frame: PowerFrame, candidate: pd.DataFrame, baseline: pd.DataFrame
) -> dict[Period, PeriodScore]:
    """Candidate against baseline, scored as the model's harness test scores it.

    Always by the pre-registered rule (``me.PROTOCOL``), so saved replicates stay comparable on
    resume; each row keeps the difference and interval, from which other rules (such as
    ``me.ELO_ANCHORED_RULE``) are re-derived.
    """
    if OUTCOMES[frame.model] == "binary":
        results = me.score_experiment(candidate, baseline, me.PROTOCOL)
        return {
            period: PeriodScore(
                games=r.games, mean_difference=r.brier_difference, ci_low=r.ci_low,
                ci_high=r.ci_high, seasons_improved=r.seasons_improved, seasons=r.seasons,
                meets_rule=r.meets_rule,
            )
            for period, r in results.items()
        }  # fmt: skip
    index = baseline.index
    return compare(
        baseline["label"], baseline["mean"], candidate.loc[index, "mean"],
        frame.dates.loc[index], baseline["season"],
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Replicates
# ---------------------------------------------------------------------------
class PowerTask(NamedTuple):
    """One replicate at one planted gain (plain data, so a worker process can take it)."""

    model: ModelName
    gain: float
    beta: float
    replicate: int
    truth_path: str


_LOADED: Final[dict[ModelName, tuple[PowerFrame, Truth]]] = {}
"""This process's frames and truths, loaded on first use."""


def _frame_and_truth(task: PowerTask) -> tuple[PowerFrame, Truth]:
    if task.model not in _LOADED:
        _LOADED[task.model] = (load_power_frame(task.model), load_truth(Path(task.truth_path)))
    return _LOADED[task.model]


def run_replicate(task: PowerTask) -> dict[str, object]:
    """Draw outcomes with the planted signal, run both walk-forwards and score them."""
    frame, truth = _frame_and_truth(task)
    started = time.time()
    draw = replicate_draw(len(frame.features), task.replicate)
    labels: pd.Series[int] = pd.Series(
        simulate_outcomes(truth, task.beta, draw), index=frame.features.index
    )
    candidate_features = frame.features.assign(**{PLANTED_COLUMN: draw.z})
    baseline = walk_forward(frame, frame.features, labels)
    candidate = walk_forward(frame, candidate_features, labels)
    scores = score(frame, candidate, baseline)
    row: dict[str, object] = {
        "model": task.model, "gain": task.gain, "beta": task.beta,
        "replicate": task.replicate, "seconds": round(time.time() - started, 1),
    }  # fmt: skip
    for period, period_score in scores.items():
        row |= {f"{period}_{name}": value for name, value in period_score.model_dump().items()}
    row["adopt"] = all(scores[period].meets_rule for period in PERIODS)
    return row


def planned_tasks(
    model: ModelName,
    truth: Truth,
    scored: NDArray[np.bool_],
    gains: tuple[float, ...],
    replicates: int,
    truth_path: Path,
    done: set[tuple[float, int]] = frozenset(),  # type: ignore[assignment]
) -> list[PowerTask]:
    """Every (gain, replicate) not in ``done``, replicate by replicate so early results span gains."""
    betas = {gain: beta_for_gain(truth, gain, scored) for gain in gains}
    return [
        PowerTask(model, gain, betas[gain], replicate, str(truth_path))
        for replicate in range(replicates)
        for gain in gains
        if (gain, replicate) not in done
    ]


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def summarise(replicates: pd.DataFrame) -> pd.DataFrame:
    """Pass rates and mean measured differences at each planted gain.

    ``recovered`` is the share of the planted gain the candidate's measured difference shows
    (negative differences are gains), averaged over both periods.
    """
    grouped = replicates.groupby("gain")
    summary = pd.DataFrame(
        {
            "replicates": grouped.size(),
            "beta": grouped["beta"].first(),
            "power_selection": grouped["selection_meets_rule"].mean(),
            "power_confirmation": grouped["confirmation_meets_rule"].mean(),
            "power_both": grouped["adopt"].mean(),
            "difference_selection": grouped["selection_mean_difference"].mean(),
            "difference_confirmation": grouped["confirmation_mean_difference"].mean(),
        }
    )
    measured = -(summary["difference_selection"] + summary["difference_confirmation"]) / 2
    gains = summary.index.to_series()
    summary["recovered"] = (measured / gains).where(gains > 0)
    return summary.reset_index()


def minimum_detectable_gain(
    summary: pd.DataFrame, column: str = "power_both", power: float = TARGET_POWER
) -> float | None:
    """The smallest planted gain reaching ``power`` in ``column``, interpolated linearly.

    None when no planted gain reaches it. Power is read as a curve in the gain, so a
    non-monotone stretch (replicate noise) uses the first crossing.
    """
    ordered = summary.sort_values("gain")
    gains, values = ordered["gain"].to_numpy(), ordered[column].to_numpy()
    for position in range(len(gains)):
        if values[position] < power:
            continue
        if position == 0:
            return float(gains[0])
        g0, g1, v0, v1 = (
            gains[position - 1],
            gains[position],
            values[position - 1],
            values[position],
        )
        return float(g0 + (power - v0) * (g1 - g0) / (v1 - v0))
    return None


def format_summary(model: ModelName, summary: pd.DataFrame) -> str:
    """The summary table and the gains detectable with 80% power, as text."""
    lines = [f"{model}", summary.to_string(index=False, float_format=lambda v: f"{v:.5g}")]
    for column in ("power_selection", "power_confirmation", "power_both"):
        detectable = minimum_detectable_gain(summary, column)
        shown = "not reached" if detectable is None else f"{detectable:.5g}"
        lines.append(f"gain detectable with {TARGET_POWER:.0%} power ({column}): {shown}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def _done(path: Path) -> tuple[pd.DataFrame, set[tuple[float, int]]]:
    if not path.exists():
        return pd.DataFrame(), set()
    existing = pd.read_csv(path)
    return existing, set(zip(existing["gain"], existing["replicate"], strict=True))


def _truth(model: ModelName, out: Path) -> tuple[Truth, NDArray[np.bool_]]:
    """The saved truth of ``model``, fitted and saved first if there is none yet."""
    path = out / f"{model}_truth.npz"
    frame = load_power_frame(model)
    if path.exists():
        truth = load_truth(path)
        if len(truth.location) != len(frame.features):
            raise ValueError(
                f"{path} has {len(truth.location)} rows, the frame {len(frame.features)}"
            )
    else:
        truth = fit_truth(frame)
        save_truth(truth, path)
    _LOADED[model] = (frame, truth)  # replicates run in this process reuse the loaded frame
    return truth, frame.scored


def run(
    model: ModelName, gains: tuple[float, ...], replicates: int, out: Path, workers: int
) -> pd.DataFrame:
    """Score every replicate of ``model`` not yet in ``out``, append it, and return the summary."""
    out.mkdir(parents=True, exist_ok=True)
    truth, scored = _truth(model, out)
    rows_path = out / f"{model}_replicates.csv"
    existing, done = _done(rows_path)
    tasks = planned_tasks(model, truth, scored, gains, replicates, out / f"{model}_truth.npz", done)
    logger.info("%s: %d replicates to run, %d already done", model, len(tasks), len(done))
    rows: list[dict[str, object]] = [
        {str(key): value for key, value in record.items()} for record in existing.to_dict("records")
    ]
    for row in map_single_threaded(run_replicate, tasks, workers):
        rows.append(row)
        pd.DataFrame(rows).to_csv(rows_path, index=False)
        logger.info(
            "%s gain %s replicate %s: adopt %s", model, row["gain"], row["replicate"], row["adopt"]
        )
    summary = summarise(pd.DataFrame(rows))
    summary.to_csv(out / f"{model}_summary.csv", index=False)
    return summary


def main(argv: list[str] | None = None) -> int:
    """Run (or summarise) the power simulation of one model."""
    parser = argparse.ArgumentParser(description="Power of the adoption test, by planted signals")
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--out", type=Path, required=True, help="results folder")
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--gains", type=float, nargs="+", help="planted gains (default per model)")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument(
        "--summary", action="store_true", help="only summarise the saved replicates"
    )
    arguments = parser.parse_args(argv)
    model: ModelName = arguments.model
    if arguments.summary:
        summary = summarise(pd.read_csv(arguments.out / f"{model}_replicates.csv"))
    else:
        gains = tuple(arguments.gains) if arguments.gains else DEFAULT_GAINS[model]
        summary = run(model, gains, arguments.replicates, arguments.out, arguments.workers)
    print(format_summary(model, summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
