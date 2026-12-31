"""Tunnel gate — does a pitch's tunnel with the previous pitch predict how it fares?

In plain words: checks whether two pitches that look alike at first really fool hitters.

Tunneling claims a pitch works better when it shares the previous pitch's path up to the
hitter's commit point and splits off afterwards. The start-level tunnel scores
(``pitch_tunnel``) correlate only weakly with strikeouts and add nothing to the win model,
so before any tunneling rebuild this gate asks the question at the pitch level, with
nested models on consecutive pitches of the same plate appearance:

* **current**  — the pitch's own shape, release, location, count and platoon side
  (what Stuff+ and Location+ see);
* **sequence** — plus plain sequencing: the previous pitch type and the change in speed,
  movement and plate location from it;
* **tunnel**   — plus the tunnel geometry of the pair: separation at release, at the
  commit point and at the plate, late break and the late-break ratio ``pitch_tunnel``
  scores.

Each model is a LightGBM classifier fitted on pairs from seasons up to
``GRADER_LAST_TRAINING_SEASON`` and scored by log loss on the later seasons, for three
outcomes of the second pitch: whiff per swing, chase (swing at a pitch outside the
zone) and called-strike-plus-whiff. The gain of *tunnel* over *sequence* carries a
95% interval from a bootstrap over game dates. **The gate passes** when that interval
lies below zero for at least one outcome; otherwise tunneling adds nothing a model
cannot already see and the tunnel features should be dropped rather than rebuilt.

Nothing is written to the warehouse.

CLI
---
    python -m src.pitch_metrics.tunnel_gate   # fit, score and print the gate report
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON, LightGBMParams, frozen_categories
from src.core.sql_helpers import SqlText, sql_in_list
from src.pitch_metrics.pitch_plus import DESCRIPTIONS_BY_OUTCOME
from src.pitch_metrics.pitch_tunnel import SEPARATION_FLOOR_FT, position_at_commit_point_sql
from src.pitch_metrics.swing_decision import SWING_DECISIONS, TAKE_DECISIONS
from src.statcast.fit_reference import pitches_at_reference_sql
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

CURRENT_FEATURES: Final[tuple[str, ...]] = (
    "velo",
    "spin",
    "ext",
    "pfx_x_adj",
    "pfx_z",
    "rel_x_adj",
    "rel_z",
    "plate_x_adj",
    "plate_z_norm",
    "balls",
    "strikes",
    "same_hand",
    "pitch_type",
)
"""The second pitch's own inputs (handedness-mirrored, as in the graders)."""
SEQUENCE_FEATURES: Final[tuple[str, ...]] = (
    "prev_pitch_type",
    "same_type",
    "velo_change",
    "pfx_x_change",
    "pfx_z_change",
    "plate_x_change",
    "plate_z_change",
)
"""How the pitch differs from the one before it, with no trajectory geometry."""
TUNNEL_FEATURES: Final[tuple[str, ...]] = (
    "release_sep",
    "commit_sep",
    "plate_sep",
    "late_break",
    "tunnel_ratio",
)
"""The pair's tunnel geometry (feet), as ``pitch_tunnel`` measures it for average shapes."""
CATEGORICAL_FEATURES: Final[tuple[str, ...]] = ("pitch_type", "prev_pitch_type")

FEATURE_SETS: Final[dict[str, tuple[str, ...]]] = {
    "current": CURRENT_FEATURES,
    "sequence": CURRENT_FEATURES + SEQUENCE_FEATURES,
    "tunnel": CURRENT_FEATURES + SEQUENCE_FEATURES + TUNNEL_FEATURES,
}
"""Nested models: each adds one block to the one before."""

OUTCOMES: Final[dict[str, tuple[str, str]]] = {
    "whiff_per_swing": ("is_swing", "is_whiff"),
    "chase": ("out_of_zone and is_decision", "is_swing"),
    "csw": ("is_decision", "is_csw"),
}
"""Outcome -> (``DataFrame.query`` row filter, 0/1 label), on columns of :func:`pitch_pairs_sql`."""

GATE_MODEL_PARAMS: Final[LightGBMParams] = LightGBMParams(
    objective="binary",
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=500,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=17,
)
TRAINING_SAMPLE_ROWS: Final[int] = 1_500_000
"""Cap on training pairs per outcome (RAM/CPU); every holdout pair is scored."""
SAMPLE_RANDOM_STATE: Final[int] = 17
BOOTSTRAP_DRAWS: Final[int] = 1000


def pitch_pairs_sql() -> SqlText:
    """One row per pitch with a previous pitch in the same plate appearance.

    Both pitches need a full trajectory fit. The second pitch carries the outcome flags;
    the separations use the raw (unmirrored) coordinates, since both pitches come from
    the same pitcher. Rows come back in pitch order, so a sample drawn from them is
    reproducible.
    """
    commit_x, commit_z = position_at_commit_point_sql("p")
    whiffs = sql_in_list(list(DESCRIPTIONS_BY_OUTCOME["whiff"]))
    return f"""
        WITH p AS (
            SELECT game_pk, game_date, game_year AS season, at_bat_number, pitch_number,
                   COALESCE(pitch_type, 'UN') AS pitch_type, description, zone,
                   release_speed AS velo, release_spin_rate AS spin, release_extension AS ext,
                   pfx_x * (CASE WHEN p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS pfx_x_adj,
                   pfx_z,
                   release_pos_x * (CASE WHEN p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS rel_x_adj,
                   release_pos_z AS rel_z,
                   plate_x * (CASE WHEN stand = 'L' THEN -1.0 ELSE 1.0 END) AS plate_x_adj,
                   (plate_z - sz_bot) / NULLIF(sz_top - sz_bot, 0) AS plate_z_norm,
                   plate_x, plate_z, balls, strikes,
                   CAST(stand = p_throws AS INTEGER) AS same_hand,
                   release_pos_x AS rx, release_pos_y AS ry, release_pos_z AS rz,
                   vx0, vy0, vz0, ax, ay, az
            FROM {pitches_at_reference_sql()} AS pitch
            WHERE vy0 IS NOT NULL AND ay IS NOT NULL AND release_pos_x IS NOT NULL
              AND plate_x IS NOT NULL
        ),
        c AS (SELECT p.*, {commit_x} AS xc, {commit_z} AS zc FROM p),
        pairs AS (
            SELECT cur.*,
                   prev.pitch_type AS prev_pitch_type,
                   CAST(cur.pitch_type = prev.pitch_type AS INTEGER) AS same_type,
                   cur.velo - prev.velo AS velo_change,
                   cur.pfx_x_adj - prev.pfx_x_adj AS pfx_x_change,
                   cur.pfx_z - prev.pfx_z AS pfx_z_change,
                   cur.plate_x_adj - prev.plate_x_adj AS plate_x_change,
                   cur.plate_z_norm - prev.plate_z_norm AS plate_z_change,
                   sqrt((cur.rx-prev.rx)*(cur.rx-prev.rx) + (cur.rz-prev.rz)*(cur.rz-prev.rz))
                       AS release_sep,
                   sqrt((cur.xc-prev.xc)*(cur.xc-prev.xc) + (cur.zc-prev.zc)*(cur.zc-prev.zc))
                       AS commit_sep,
                   sqrt((cur.plate_x-prev.plate_x)*(cur.plate_x-prev.plate_x)
                        + (cur.plate_z-prev.plate_z)*(cur.plate_z-prev.plate_z)) AS plate_sep
            FROM c cur
            JOIN c prev ON prev.game_pk = cur.game_pk AND prev.at_bat_number = cur.at_bat_number
                       AND prev.pitch_number = cur.pitch_number - 1
        )
        SELECT game_pk, CAST(game_date AS DATE) AS game_date, season,
               {", ".join(CURRENT_FEATURES)},
               prev_pitch_type, same_type, velo_change, pfx_x_change, pfx_z_change,
               plate_x_change, plate_z_change,
               release_sep, commit_sep, plate_sep,
               plate_sep - commit_sep AS late_break,
               (plate_sep - commit_sep) / (release_sep + commit_sep + {SEPARATION_FLOOR_FT})
                   AS tunnel_ratio,
               description IN {sql_in_list(SWING_DECISIONS + TAKE_DECISIONS)} AS is_decision,
               description IN {sql_in_list(SWING_DECISIONS)} AS is_swing,
               description IN {whiffs} AS is_whiff,
               description = 'called_strike' OR description IN {whiffs} AS is_csw,
               COALESCE(zone > 9, FALSE) AS out_of_zone
        FROM pairs
        ORDER BY game_pk, at_bat_number, pitch_number
    """


def load_pitch_pairs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The pair frame, with pitch-type categories fixed by the training seasons."""
    pairs = connection.execute(pitch_pairs_sql()).df()
    in_training = pairs["season"] <= GRADER_LAST_TRAINING_SEASON
    for column in CATEGORICAL_FEATURES:
        pairs[column] = frozen_categories(pairs[column], in_training)
    float_columns = pairs.select_dtypes("float64").columns
    pairs[float_columns] = pairs[float_columns].astype("float32")
    return pairs


class ModelComparison(BaseModel):
    """Holdout log loss of two nested models and the bootstrap interval of their difference."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    base: str
    candidate: str
    mean_difference: float
    """Candidate − base holdout log loss per pitch (negative = the candidate is better)."""
    ci_low: float
    ci_high: float


class OutcomeGate(BaseModel):
    """The three nested models for one outcome."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    outcome: str
    training_pairs: int
    holdout_pairs: int
    holdout_base_rate: float
    log_loss: dict[str, float]
    """Holdout log loss per feature set."""
    sequence_vs_current: ModelComparison
    tunnel_vs_sequence: ModelComparison

    @property
    def tunnel_helps(self) -> bool:
        """The tunnel block lowers holdout log loss with the whole interval below zero."""
        return self.tunnel_vs_sequence.ci_high < 0


class TunnelGateReport(BaseModel):
    """Every outcome's comparison and the overall verdict."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    outcomes: list[OutcomeGate]

    @property
    def passes(self) -> bool:
        """Tunneling earns a rebuild when it helps at least one outcome."""
        return any(outcome.tunnel_helps for outcome in self.outcomes)


def binary_log_loss(
    labels: NDArray[np.int_], probabilities: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Per-row log loss, with probabilities clipped away from 0 and 1."""
    clipped = np.clip(probabilities, 1e-15, 1 - 1e-15)
    losses: NDArray[np.float64] = -(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped))
    return losses


def date_block_interval(
    differences: NDArray[np.float64],
    dates: NDArray[Any],
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = SAMPLE_RANDOM_STATE,
) -> tuple[float, float]:
    """95% interval of the mean per-row difference, resampling whole game dates.

    Pitches on one date share umpires, weather and lineups, so dates are the resampling
    unit rather than pitches. ``dates`` may hold any block key (``tunnel_plus`` passes
    pitcher ids).
    """
    codes, _ = pd.factorize(pd.Series(dates))
    sums = np.bincount(codes, weights=differences)
    counts = np.bincount(codes)
    generator = np.random.default_rng(seed)
    picks = generator.integers(0, len(sums), size=(draws, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _comparison(
    base: str,
    candidate: str,
    losses: dict[str, NDArray[np.float64]],
    dates: NDArray[np.datetime64],
) -> ModelComparison:
    difference = losses[candidate] - losses[base]
    low, high = date_block_interval(difference, dates)
    return ModelComparison(
        base=base,
        candidate=candidate,
        mean_difference=float(difference.mean()),
        ci_low=low,
        ci_high=high,
    )


def evaluate_outcome(pairs: pd.DataFrame, outcome: str) -> OutcomeGate:
    """Fit the nested models for ``outcome`` on the training seasons, score the rest."""
    row_filter, label_column = OUTCOMES[outcome]
    rows = pairs.query(row_filter)
    labels = rows[label_column].astype(int).to_numpy()
    in_training = (rows["season"] <= GRADER_LAST_TRAINING_SEASON).to_numpy()
    training_rows = rows.loc[in_training]
    if len(training_rows) > TRAINING_SAMPLE_ROWS:
        training_rows = training_rows.sample(TRAINING_SAMPLE_ROWS, random_state=SAMPLE_RANDOM_STATE)
    training_labels = rows.loc[training_rows.index, label_column].astype(int)
    holdout = rows.loc[~in_training]
    losses: dict[str, NDArray[np.float64]] = {}
    for name, features in FEATURE_SETS.items():
        model = GATE_MODEL_PARAMS.classifier(n_jobs=get_settings().runtime.n_jobs)
        model.fit(
            training_rows[list(features)],
            training_labels,
            categorical_feature=[f for f in features if f in CATEGORICAL_FEATURES],
        )
        probabilities = np.asarray(model.predict_proba(holdout[list(features)]))[:, 1]
        losses[name] = binary_log_loss(labels[~in_training], probabilities)
        logger.info("  %s / %s: holdout log loss %.5f", outcome, name, losses[name].mean())
    dates = holdout["game_date"].to_numpy()
    return OutcomeGate(
        outcome=outcome,
        training_pairs=len(training_rows),
        holdout_pairs=len(holdout),
        holdout_base_rate=float(labels[~in_training].mean()),
        log_loss={name: float(loss.mean()) for name, loss in losses.items()},
        sequence_vs_current=_comparison("current", "sequence", losses, dates),
        tunnel_vs_sequence=_comparison("sequence", "tunnel", losses, dates),
    )


def evaluate(connection: duckdb.DuckDBPyConnection) -> TunnelGateReport:
    """Run the gate for every outcome (read-only)."""
    pairs = load_pitch_pairs(connection)
    logger.info("  %d consecutive-pitch pairs", len(pairs))
    return TunnelGateReport(outcomes=[evaluate_outcome(pairs, outcome) for outcome in OUTCOMES])


def format_report(report: TunnelGateReport) -> str:
    """The gate report as a plain-text table."""
    lines = [
        f"{'outcome':16} {'holdout':>9} {'rate':>6} {'current':>9} {'sequence':>9} {'tunnel':>9}"
        f"  {'tunnel − sequence (95% CI)':>34}"
    ]
    for gate in report.outcomes:
        comparison = gate.tunnel_vs_sequence
        lines.append(
            f"{gate.outcome:16} {gate.holdout_pairs:>9,} {gate.holdout_base_rate:>6.3f} "
            f"{gate.log_loss['current']:>9.5f} {gate.log_loss['sequence']:>9.5f} "
            f"{gate.log_loss['tunnel']:>9.5f}  {comparison.mean_difference:+.6f} "
            f"({comparison.ci_low:+.6f} to {comparison.ci_high:+.6f})"
        )
    lines.append(f"gate: {'PASS' if report.passes else 'FAIL'} (tunnel block must beat sequencing)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the pitch-level tunneling gate and print its result.

    Does a pitch's tunnel with the previous pitch predict how it fares?
    """
    argparse.ArgumentParser(description="Pitch-level tunneling gate").parse_args(argv)
    with connect(read_only=True) as connection:
        report = evaluate(connection)
    print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
