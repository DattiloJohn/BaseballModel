"""Pitcher Stuff+ / Location+ — self-graded pitch quality, rolled per start.

Stuff+ and Location+ are not in Statcast; this module derives them inside the
warehouse in three steps.

1. **Grade every pitch with a two-stage outcome model.** The raw per-pitch run value
   (``delta_run_exp``) is ~98% batter/defence/sequence noise — only 2.2% of its
   variance is learnable from the pitch — so each grader instead predicts the
   *outcome* the pitch produces and prices it::

       xRV = Σ_c P̂(class c | features) · RV(c)        [+ contact term]

   The five classes (whiff / called_strike / ball / foul / in_play) are 3-22x more
   learnable than the run value itself. Balls in play get a second regressor on
   ``E[xwOBA | contact]``, mapped to runs by a line (global slope, per-count
   intercept), so contact quality is never flattened to one average. The grade is
   ``-xRV`` (higher = better).

   * **Stuff+** uses physical characteristics only: velocity, spin, extension,
     movement, release point, the pitch's velocity/movement *difference from the
     pitcher's own fastball*, and location-residual approach angles. No location,
     count or outcome.
   * **Location+** uses where the pitch ends up (plate x/z, normalised to the
     batter's zone) and the count. No velocity or movement.

   Both are handedness-neutral (movement/release mirrored by pitcher hand, plate x
   by batter stand) and take ``pitch_type`` as a categorical. Each grade is scaled
   **within season** — 100 = that season's average pitch, +10 = one standard
   deviation better — so the league-wide velocity climb (mean Stuff+ drifted
   97.8 → 100.5 under global scaling) cannot turn the feature into an era indicator
   or give the career window a service-time bias.

   **Approach angles are residualised, never raw.** Vertical approach angle depends
   only on the trajectory, yet correlates r = 0.88 with ``plate_z`` because steep
   pitches finish low. Raw VAA would smuggle ~77% of a location variable into the
   location-free Stuff+ features and break the disjointness that keeps the two
   metrics from double-counting. Subtracting the (pitch type, plate-height bin) mean
   drops that to r = 0.01 while keeping the signal (whiff-per-swing still doubles,
   13% → 27%, across ±1° of ``vaa_adj``).

   Two asymmetries are deliberate. Stuff+ prices outcomes with the **count-free**
   run values: with count-specific values an identical pitch would grade better at
   0-2 than 3-0, rewarding sequencing performance in a physics metric. Location+ has
   the count as a feature, so it uses the count-conditional table and its product is
   exact — and its contact line is count-conditional too.

   Stuff+ is the expected run value of a pitch *shape* thrown to a league-average
   distribution of intent: marginal over the locations that shape is thrown to, as
   any location-free stuff model must be.

2. ``gold.pitcher_game_plus`` — one row per (starter, game started): the mean
   Stuff+/Location+ over the start's pitches. Relief appearances are excluded via
   the box-score starter ids, the identity every starter feature uses.

3. ``gold.pitcher_rolling_plus_metrics`` — one row per (starter, game): form entering
   the game over the last 3/5/10 starts, season-to-date and career-to-date.

Leakage: every rolling frame ends at ``1 PRECEDING``; the 3/5/10/season windows reset
each season and career spans seasons on purpose. The graders never see the win label;
the win model's leakage boundary is the lag-1 rolling table.

CLI
---
    python -m src.pitch_plus                 # train graders and build both gold tables
    python -m src.pitch_plus --rolling-only  # rebuild the rolling table only
    python -m src.pitch_plus --check         # data-quality report, no writes
    python -m src.pitch_plus --benchmark     # reliability and predictive report, no writes
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Literal

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.config import get_logger, get_settings
from src.lightgbm_params import LightGBMParams
from src.pitch_trajectory import PLATE_FRONT_FT, flight_time_sql
from src.sql_helpers import (
    RollingWindowSpec,
    SqlText,
    fetch_count,
    fetch_optional_float,
    rolling_table_sql,
    sql_in_list,
    starting_pitchers_sql,
)
from src.warehouse import connect
from src.warehouse_meta import (
    QualityRule,
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
    zero_rules,
)

if TYPE_CHECKING:
    import lightgbm as lgb
    from pandas.core.groupby.generic import SeriesGroupBy

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/pitch_plus.py",
    "src/lightgbm_params.py",
    "src/pitch_trajectory.py",
    "src/sql_helpers.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.pitch_plus"

# --- grader configuration ---------------------------------------------------
TARGET_COLUMN: Final[str] = "delta_run_exp"
"""Run value from the batting team's perspective (lower = better for the pitcher)."""
FASTBALL_TYPES: Final[tuple[str, ...]] = ("FF", "SI", "FC")
"""Pitch types averaged into each pitcher-season's fastball reference."""
TRAINING_SAMPLE_ROWS: Final[int] = 1_500_000
"""Cap on training rows (RAM/CPU); these surfaces are smooth and every pitch is still graded."""
SAMPLE_RANDOM_STATE: Final[int] = 17
PREDICT_CHUNK_ROWS: Final[int] = 1_000_000
"""Rows scored per ``predict`` call; bounds the (rows x 5) probability matrix in memory."""
RESIDUAL_BINS_PER_FT: Final[int] = 4
"""Bins per foot of plate height/side for the approach-angle residual (3-inch bins)."""

OutcomeClass = Literal["whiff", "called_strike", "ball", "foul", "in_play"]
OUTCOME_CLASSES: Final[tuple[OutcomeClass, ...]] = (
    "whiff",
    "called_strike",
    "ball",
    "foul",
    "in_play",
)
DESCRIPTIONS_BY_OUTCOME: Final[dict[OutcomeClass, tuple[str, ...]]] = {
    "whiff": ("swinging_strike", "swinging_strike_blocked", "foul_tip"),
    "called_strike": ("called_strike",),
    # HBP folds into ``ball``: the batter did not swing and the count/base state advances.
    # A sixth class would have 58 rows at 3-0; folding costs a uniform ~0.0007 runs/pitch
    # bias that the z-scale absorbs.
    "ball": ("ball", "blocked_ball", "hit_by_pitch"),
    "foul": ("foul",),
    "in_play": ("hit_into_play",),
}
"""Stage-one labels, from ``description`` only.

Never from ``events``, which is plate-appearance-terminal and would leak the PA's
resolution into a per-pitch grade.
"""
EXCLUDED_DESCRIPTIONS: Final[tuple[str, ...]] = (
    "foul_bunt",
    "missed_bunt",
    "bunt_foul_tip",
    "pitchout",
    "swinging_pitchout",
    "foul_pitchout",
)
"""Non-competitive pitches, excluded from training and grading.

Automatic balls/strikes and intentional balls need no entry: their ``delta_run_exp``
is NULL, so the target filter already drops them.
"""

# Feature sets are disjoint so Stuff+ and Location+ measure different things.
STUFF_FEATURES: Final[tuple[str, ...]] = (
    "velo",
    "spin",
    "ext",
    "pfx_x_adj",
    "pfx_z",
    "rel_x_adj",
    "rel_z",
    "velo_diff_fb",
    "pfx_x_diff_fb",
    "pfx_z_diff_fb",
    "vaa_adj",
    "haa_adj",
    "arm_slot",
    "mov_total",
    "bauer",
)
LOCATION_FEATURES: Final[tuple[str, ...]] = (
    "plate_x_adj",
    "plate_z",
    "plate_z_norm",
    "balls",
    "strikes",
)
CATEGORICAL_FEATURES: Final[tuple[str, ...]] = ("pitch_type",)

OUTCOME_MODEL_PARAMS: Final[LightGBMParams] = LightGBMParams(
    objective="multiclass",
    num_class=len(OUTCOME_CLASSES),
    n_estimators=200,
    learning_rate=0.08,
    num_leaves=31,
    min_child_samples=300,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=17,
)
"""Stage one. Fewer, shallower trees than a 500x63 regression config: measured on a
900k/400k split they fit in 9.2s vs 27.2s with better multi-logloss (1.51154 vs 1.51201);
predicting 5.7M rows x 5 classes, not fitting, is the bottleneck."""
CONTACT_MODEL_PARAMS: Final[LightGBMParams] = LightGBMParams(
    objective="regression",
    n_estimators=200,
    learning_rate=0.08,
    num_leaves=31,
    min_child_samples=500,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=17,
)
"""Stage two, ``E[xwOBA | contact]``: more leaf conservatism because it trains on the ~17%
of pitches put in play."""

ROLLING_METRICS: Final[list[str]] = ["stuff_plus", "location_plus"]
ROLLING_WINDOWS: Final[RollingWindowSpec] = RollingWindowSpec(
    entity_column="pitcher_id", window_sizes=(3, 5, 10)
)


class PitchGrader(BaseModel):
    """One of the two graders: its feature set and which run-value table prices it."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    grade_column: Literal["stuff_plus", "location_plus"]
    numeric_features: tuple[str, ...]
    count_aware: bool
    """Price outcomes with the count-conditional table (only valid if the count is a feature)."""

    def feature_columns(self) -> list[str]:
        """Numeric then categorical model inputs, in training order."""
        return [*self.numeric_features, *CATEGORICAL_FEATURES]


STUFF_GRADER: Final[PitchGrader] = PitchGrader(
    grade_column="stuff_plus", numeric_features=STUFF_FEATURES, count_aware=False
)
LOCATION_GRADER: Final[PitchGrader] = PitchGrader(
    grade_column="location_plus", numeric_features=LOCATION_FEATURES, count_aware=True
)


# ---------------------------------------------------------------------------
# Step 1a — per-pitch features
# ---------------------------------------------------------------------------
def outcome_class_case_sql(description_column: str = "description") -> SqlText:
    """SQL ``CASE`` mapping a Statcast description to its outcome class (NULL if none)."""
    whens = " ".join(
        f"WHEN {description_column} IN {sql_in_list(descriptions)} THEN '{outcome}'"
        for outcome, descriptions in DESCRIPTIONS_BY_OUTCOME.items()
    )
    return f"CASE {whens} END"


def pitch_features_sql() -> SqlText:
    """One handedness-neutral feature row per gradable pitch.

    The fastball reference (``fb_*``) is the pitcher's mean four-seam/sinker/cutter
    velocity and movement that season; ``*_diff_fb`` is each pitch's deviation from
    it. A pitcher without a fastball that season references himself (difference 0).

    Two layers, because the approach-angle residual is a window over values the inner
    layer computes: the inner layer emits raw VAA/HAA at the front of the plate, the
    outer layer subtracts the (pitch type, location bin) mean. The reference frames
    differ on purpose: HAA is an arm-side property (mirrored by ``p_throws``) while
    ``plate_x_adj`` is stance-mirrored, so the HAA residual partitions on the
    pitcher-frame ``_plate_x_pit`` to avoid leaving a handedness artefact.
    """
    flight_time = flight_time_sql("p", PLATE_FRONT_FT)
    bins = RESIDUAL_BINS_PER_FT
    fastballs = sql_in_list(FASTBALL_TYPES)
    return f"""
        WITH fb AS (
            SELECT pitcher, game_year AS season,
                   avg(release_speed) FILTER (WHERE pitch_type IN {fastballs}) AS fb_velo,
                   avg(pfx_x)         FILTER (WHERE pitch_type IN {fastballs}) AS fb_pfx_x,
                   avg(pfx_z)         FILTER (WHERE pitch_type IN {fastballs}) AS fb_pfx_z
            FROM silver.pitches
            GROUP BY pitcher, game_year
        ),
        base AS (
        SELECT
            p.game_pk, p.pitcher, p.game_year AS season, {TARGET_COLUMN} AS target,
            {outcome_class_case_sql("p.description")} AS outcome_class,
            -- NULL off contact so the stage-two model trains on balls in play only
            CASE WHEN p.description = 'hit_into_play'
                 THEN p.estimated_woba_using_speedangle END AS xwoba_contact,
            COALESCE(p.pitch_type, 'UN') AS pitch_type,
            (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS _sp,
            (CASE WHEN p.stand   = 'L' THEN -1.0 ELSE 1.0 END) AS _sb,
            -- Stuff+ inputs (physical only)
            p.release_speed AS velo,
            p.release_spin_rate AS spin,
            p.release_extension AS ext,
            p.pfx_x * (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS pfx_x_adj,
            p.pfx_z AS pfx_z,
            p.release_pos_x * (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS rel_x_adj,
            p.release_pos_z AS rel_z,
            (p.release_speed - COALESCE(fb.fb_velo, p.release_speed)) AS velo_diff_fb,
            (p.pfx_x - COALESCE(fb.fb_pfx_x, p.pfx_x))
                * (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS pfx_x_diff_fb,
            (p.pfx_z - COALESCE(fb.fb_pfx_z, p.pfx_z)) AS pfx_z_diff_fb,
            -- approach angles at the front of the plate: plate_z never enters the formula
            degrees(atan2(p.vz0 + p.az*{flight_time},
                          abs(p.vy0 + p.ay*{flight_time}))) AS vaa_raw,
            degrees(atan2(p.vx0 + p.ax*{flight_time}, abs(p.vy0 + p.ay*{flight_time})))
                * (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS haa_raw,
            -- era-safe stand-in for Statcast's arm_angle, which is empty before 2021
            -- (r = 0.73-0.77 with it where both exist)
            degrees(atan2(p.release_pos_z - 5.0,
                          abs(p.release_pos_x
                              * (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END)))) AS arm_slot,
            sqrt(p.pfx_x*p.pfx_x + p.pfx_z*p.pfx_z) AS mov_total,
            p.release_spin_rate / NULLIF(p.release_speed, 0) AS bauer,
            p.plate_x * (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END) AS _plate_x_pit,
            -- Location+ inputs (location and count only)
            p.plate_x * (CASE WHEN p.stand = 'L' THEN -1.0 ELSE 1.0 END) AS plate_x_adj,
            p.plate_z AS plate_z,
            (p.plate_z - p.sz_bot) / NULLIF(p.sz_top - p.sz_bot, 0) AS plate_z_norm,
            p.balls AS balls, p.strikes AS strikes
        FROM silver.pitches p
        LEFT JOIN fb ON p.pitcher = fb.pitcher AND p.game_year = fb.season
        WHERE {TARGET_COLUMN} IS NOT NULL
          AND p.description NOT IN {sql_in_list(EXCLUDED_DESCRIPTIONS)}
        )
        SELECT * EXCLUDE (vaa_raw, haa_raw, _plate_x_pit),
               -- the clamps pool sparse tails into the edge bin rather than letting
               -- them self-cancel
               vaa_raw - avg(vaa_raw) OVER (PARTITION BY pitch_type,
                   round(LEAST(GREATEST(plate_z, 0.0), 5.0) * {bins})) AS vaa_adj,
               haa_raw - avg(haa_raw) OVER (PARTITION BY pitch_type,
                   round(LEAST(GREATEST(_plate_x_pit, -2.5), 2.5) * {bins})) AS haa_adj
        FROM base
        WHERE outcome_class IS NOT NULL
    """


def load_pitch_features(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load the per-pitch feature frame, downcast to hold ~5.7M rows lean."""
    pitches = connection.execute(pitch_features_sql()).df()
    pitches["pitch_type"] = pitches["pitch_type"].astype("category")
    pitches["outcome_class"] = pitches["outcome_class"].astype("category")
    float_columns = pitches.select_dtypes("float64").columns
    pitches[float_columns] = pitches[float_columns].astype("float32")
    return pitches


# ---------------------------------------------------------------------------
# Step 1b — run values of each outcome
# ---------------------------------------------------------------------------
class RunValueTables(BaseModel):
    """Empirical run-value lookups: what each outcome is worth, overall and by count.

    These are state-transition lookups, not fitted quantities: the within-cell SD of
    ``delta_run_exp`` per (count, outcome) is 0.006-0.072 for every deterministic
    outcome. All the noise lives in ``in_play``, which is why stage two exists. They
    are keyed only on (outcome, count), so deriving them from ``delta_run_exp`` is not
    circular.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    by_outcome: dict[str, float]
    """Count-free mean run value per outcome class (prices Stuff+)."""
    by_count_and_outcome: pd.DataFrame
    """Columns ``balls, strikes, outcome_class, run_value`` (prices Location+)."""
    contact_intercept_by_count: pd.DataFrame
    """Columns ``balls, strikes, contact_intercept``: the xwOBA → runs line per count."""
    contact_intercept: float
    """Pitch-weighted intercept over all balls in play (Stuff+).

    Not the mean of the per-count intercepts: counts differ ~75x in size (0-0 has ~200k
    balls in play, 3-0 ~2.6k), so an unweighted mean over-weights rare counts and
    shifts the line by ~0.03 runs.
    """
    contact_slope: float
    """Global xwOBA → runs slope. Per-count slopes sit in 0.846-0.902 and the 3-0 cell is
    too small (~2.6k rows) to fit its own without overfitting."""


def _gradable_pitch_filter() -> SqlText:
    return (
        f"{TARGET_COLUMN} IS NOT NULL AND description IS NOT NULL "
        f"AND description NOT IN {sql_in_list(EXCLUDED_DESCRIPTIONS)}"
    )


def _run_value_by_outcome(connection: duckdb.DuckDBPyConnection) -> dict[str, float]:
    rows = connection.execute(f"""
        SELECT {outcome_class_case_sql()} AS oc, avg({TARGET_COLUMN}) FROM silver.pitches
        WHERE {_gradable_pitch_filter()} GROUP BY 1 HAVING oc IS NOT NULL""").fetchall()
    run_values = {str(outcome): float(value) for outcome, value in rows}
    missing = set(OUTCOME_CLASSES) - set(run_values)
    if missing:
        raise ValueError(
            f"no run value derived for outcome class(es) {sorted(missing)}; "
            "the grader cannot price them"
        )
    return run_values


def _run_value_by_count_and_outcome(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return connection.execute(f"""
        SELECT balls, strikes, {outcome_class_case_sql()} AS outcome_class,
               avg({TARGET_COLUMN}) AS run_value
        FROM silver.pitches
        WHERE {_gradable_pitch_filter()} GROUP BY 1,2,3 HAVING outcome_class IS NOT NULL""").df()


def run_value_tables(connection: duckdb.DuckDBPyConnection) -> RunValueTables:
    """Derive :class:`RunValueTables` from ``silver.pitches``.

    The xwOBA → runs line comes from one pass: the global slope, then each count's
    intercept re-centred on that slope so its line still passes through the count's
    own (mean xwOBA, mean run value).
    """
    contact_filter = (
        f"description = 'hit_into_play' AND {TARGET_COLUMN} IS NOT NULL "
        "AND estimated_woba_using_speedangle IS NOT NULL"
    )
    slope = fetch_optional_float(
        connection,
        f"""
        SELECT regr_slope({TARGET_COLUMN}, estimated_woba_using_speedangle) FROM silver.pitches
        WHERE {contact_filter}""",
    )
    if slope is None:
        raise ValueError("no balls in play with xwOBA: cannot fit the contact run-value line")
    count_means = connection.execute(f"""
        SELECT balls, strikes, avg(estimated_woba_using_speedangle) mx, avg({TARGET_COLUMN}) my,
               count(*) n
        FROM silver.pitches WHERE {contact_filter} GROUP BY 1,2""").df()
    count_means["contact_intercept"] = count_means["my"] - slope * count_means["mx"]
    weights = count_means["n"]
    weighted_intercept = float(
        (count_means["my"] * weights).sum() / weights.sum()
        - slope * (count_means["mx"] * weights).sum() / weights.sum()
    )
    return RunValueTables(
        by_outcome=_run_value_by_outcome(connection),
        by_count_and_outcome=_run_value_by_count_and_outcome(connection),
        contact_intercept_by_count=count_means[["balls", "strikes", "contact_intercept"]],
        contact_intercept=weighted_intercept,
        contact_slope=slope,
    )


# ---------------------------------------------------------------------------
# Step 1c — two-stage grading
# ---------------------------------------------------------------------------
def _training_index(gradable_features: pd.DataFrame) -> pd.Index[int]:
    if len(gradable_features) <= TRAINING_SAMPLE_ROWS:
        return gradable_features.index
    return gradable_features.sample(TRAINING_SAMPLE_ROWS, random_state=SAMPLE_RANDOM_STATE).index


def fit_outcome_model(
    gradable_features: pd.DataFrame, pitches: pd.DataFrame, training_index: pd.Index[int]
) -> lgb.LGBMClassifier:
    """Stage one: P(outcome class | features)."""
    model = OUTCOME_MODEL_PARAMS.classifier(n_jobs=get_settings().runtime.n_jobs)
    model.fit(
        gradable_features.loc[training_index],
        pitches.loc[training_index, "outcome_class"],
        categorical_feature=list(CATEGORICAL_FEATURES),
    )
    return model


def fit_contact_model(
    gradable_features: pd.DataFrame, pitches: pd.DataFrame, training_index: pd.Index[int]
) -> lgb.LGBMRegressor:
    """Stage two: E[xwOBA | contact], trained on the balls in play in the training sample."""
    contact_index = training_index[pitches.loc[training_index, "xwoba_contact"].notna().to_numpy()]
    model = CONTACT_MODEL_PARAMS.regressor(n_jobs=get_settings().runtime.n_jobs)
    model.fit(
        gradable_features.loc[contact_index],
        pitches.loc[contact_index, "xwoba_contact"],
        categorical_feature=list(CATEGORICAL_FEATURES),
    )
    return model


class RowRunValues(BaseModel):
    """Per-row prices for one grader: each outcome class's run value and the contact intercept."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    by_class: dict[str, NDArray[np.float64]]
    contact_intercepts: NDArray[np.float64]


def row_run_values(
    gradable_rows: pd.DataFrame, classes: Sequence[str], tables: RunValueTables, count_aware: bool
) -> RowRunValues:
    """Price every outcome class for every gradable row.

    Raises:
        ValueError: If a class has no run value for some row's count.
    """
    if count_aware:
        counts = pd.MultiIndex.from_arrays([gradable_rows["balls"], gradable_rows["strikes"]])
        run_value_grid = tables.by_count_and_outcome.pivot_table(
            index=["balls", "strikes"], columns="outcome_class", values="run_value"
        )
        by_class = {label: run_value_grid[label].reindex(counts).to_numpy() for label in classes}
        intercepts = (
            tables.contact_intercept_by_count.set_index(["balls", "strikes"])["contact_intercept"]
            .reindex(counts)
            .to_numpy()
        )
    else:
        by_class = {
            label: np.full(len(gradable_rows), tables.by_outcome[label]) for label in classes
        }
        intercepts = np.full(len(gradable_rows), tables.contact_intercept)
    for label, run_values in by_class.items():
        if np.isnan(run_values).any():
            raise ValueError(f"missing run value for class {label!r} in some counts")
    return RowRunValues(by_class=by_class, contact_intercepts=intercepts)


def expected_run_values(
    gradable_features: pd.DataFrame,
    outcome_model: lgb.LGBMClassifier,
    contact_model: lgb.LGBMRegressor,
    prices: RowRunValues,
    contact_slope: float,
) -> NDArray[np.float64]:
    """``Σ_c P(c)·RV(c) + P(in_play)·(intercept + slope·x̂wOBA)`` per row, scored in chunks.

    Predictions stream into one accumulator: scoring all ~5.7M rows at once would hold
    an (n x 5) float64 probability matrix (~230MB) plus the xwOBA vector.
    """
    classes = [str(label) for label in outcome_model.classes_]
    expected = np.zeros(len(gradable_features), dtype="float64")
    for chunk_start in range(0, len(gradable_features), PREDICT_CHUNK_ROWS):
        chunk = slice(chunk_start, min(chunk_start + PREDICT_CHUNK_ROWS, len(gradable_features)))
        chunk_features = gradable_features.iloc[chunk]
        probabilities = np.asarray(outcome_model.predict_proba(chunk_features))
        predicted_xwoba = np.asarray(contact_model.predict(chunk_features))
        for class_position, label in enumerate(classes):
            if label == "in_play":
                expected[chunk] += probabilities[:, class_position] * (
                    prices.contact_intercepts[chunk] + contact_slope * predicted_xwoba
                )
            else:
                expected[chunk] += probabilities[:, class_position] * prices.by_class[label][chunk]
    return expected


def grade_pitches(
    pitches: pd.DataFrame, grader: PitchGrader, tables: RunValueTables
) -> NDArray[np.float64]:
    """Two-stage grade per pitch: ``-xRV`` (higher = better for the pitcher).

    Rows missing any of the grader's features are graded ``NaN`` so they drop out of a
    start's mean instead of distorting it. Training uses a capped random sample; every
    complete row is graded.
    """
    feature_columns = grader.feature_columns()
    complete = pitches[feature_columns].notna().all(axis=1)
    gradable_features = pitches.loc[complete, feature_columns]
    training_index = _training_index(gradable_features)
    outcome_model = fit_outcome_model(gradable_features, pitches, training_index)
    contact_model = fit_contact_model(gradable_features, pitches, training_index)
    classes = [str(label) for label in outcome_model.classes_]
    prices = row_run_values(pitches.loc[complete], classes, tables, grader.count_aware)
    expected = expected_run_values(
        gradable_features, outcome_model, contact_model, prices, tables.contact_slope
    )
    grades = np.full(len(pitches), np.nan, dtype="float64")
    grades[complete.to_numpy()] = -expected
    return grades


def to_season_plus_scale(
    raw_grades: NDArray[np.float64], seasons: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Scale within season: 100 = that season's average pitch, +10 = one SD better.

    Pitch-weighted by construction — every graded pitch enters its season's mean and SD
    once — so a start averaging 100 threw a league-average arsenal that year. ``NaN``
    grades stay ``NaN`` (``groupby.transform`` skips them).
    """
    grades = pd.Series(raw_grades)
    by_season: SeriesGroupBy[float, int] = grades.groupby(pd.Series(seasons, index=grades.index))
    scaled = 100.0 + 10.0 * (grades - by_season.transform("mean")) / by_season.transform("std")
    scaled_values: NDArray[np.float64] = scaled.to_numpy()
    return scaled_values


def mean_grades_per_pitcher_game(pitches: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight mean of the pitch grades per (pitcher, game), with the pitch count."""
    return (
        pitches.groupby(["pitcher", "game_pk"], observed=True)
        .agg(
            stuff_plus=("stuff_plus", "mean"),
            location_plus=("location_plus", "mean"),
            pitches=("target", "size"),
        )
        .reset_index()
    )


# ---------------------------------------------------------------------------
# Step 2 — per-start table
# ---------------------------------------------------------------------------
def pitcher_game_plus_sql(pitcher_game_grades_view: str) -> SqlText:
    """SELECT keeping only the games each pitcher started, with date, season and side."""
    return f"""
        WITH starts AS ({starting_pitchers_sql()})
        SELECT s.pitcher_id, s.game_pk, CAST(s.game_date AS DATE) AS game_date,
               s.season, s.is_home,
               round(pg.stuff_plus, 2)    AS stuff_plus,
               round(pg.location_plus, 2) AS location_plus,
               pg.pitches
        FROM starts s
        JOIN {pitcher_game_grades_view} pg ON pg.pitcher = s.pitcher_id AND pg.game_pk = s.game_pk
        ORDER BY s.pitcher_id, s.season, s.game_date, s.game_pk
    """


def _log_run_values(tables: RunValueTables) -> None:
    ranked = sorted(tables.by_outcome.items(), key=lambda outcome_value: outcome_value[1])
    logger.info(
        "  run values by outcome (count-free): %s",
        ", ".join(f"{outcome} {value:+.4f}" for outcome, value in ranked),
    )
    logger.info("  xwOBA->runs slope: %.4f", tables.contact_slope)


def grade_pitcher_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Grade every pitch with both graders and average the grades per (pitcher, game)."""
    tables = run_value_tables(connection)
    _log_run_values(tables)
    pitches = load_pitch_features(connection)
    seasons = pitches["season"].to_numpy()
    for grader in (STUFF_GRADER, LOCATION_GRADER):
        pitches[grader.grade_column] = to_season_plus_scale(
            grade_pitches(pitches, grader, tables), seasons
        )
    return mean_grades_per_pitcher_game(pitches)


def build_pitcher_game_plus(connection: duckdb.DuckDBPyConnection) -> int:
    """Train both graders and materialise ``gold.pitcher_game_plus``; return its row count."""
    started_at = time.time()
    pitcher_games = grade_pitcher_games(connection)
    logger.info("  graded pitches (%.1fs)", time.time() - started_at)
    build = TableBuild(
        table="gold.pitcher_game_plus",
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.pitches", "silver.game_boxscore", "silver.games"),
        builder=BUILDER_COMMAND,
    )
    connection.register("_pitcher_game_grades", pitcher_games)
    try:
        return materialize_table(connection, build, pitcher_game_plus_sql("_pitcher_game_grades"))
    finally:
        connection.unregister("_pitcher_game_grades")


# ---------------------------------------------------------------------------
# Step 3 — rolling table
# ---------------------------------------------------------------------------
def pitcher_rolling_plus_metrics_sql() -> SqlText:
    """SELECT for ``gold.pitcher_rolling_plus_metrics``: form over each starter's prior starts."""
    return rolling_table_sql(
        "gold.pitcher_game_plus",
        ["pitcher_id", "game_pk", "game_date", "season", "is_home"],
        ROLLING_METRICS,
        ROLLING_WINDOWS,
        round_digits=2,
    )


def build_pitcher_rolling_plus_metrics(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``gold.pitcher_rolling_plus_metrics`` and return its row count."""
    build = TableBuild(
        table="gold.pitcher_rolling_plus_metrics",
        layer="gold",
        sources=SOURCES,
        depends_on=("gold.pitcher_game_plus",),
        builder=f"{BUILDER_COMMAND} --rolling-only",
    )
    return materialize_table(connection, build, pitcher_rolling_plus_metrics_sql())


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class PitchPlusQualityReport(BaseModel):
    """Leakage and sanity checks on the two gold tables."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    game_rows: int
    rolling_rows: int
    pitchers: int
    duplicate_game_rows: int
    duplicate_rolling_rows: int
    first_start_with_rolling_value: int
    """A starter's first career start must have NULL rolling values."""
    season_reset_broken: int
    """First start of a later season must have NULL season-to-date but a career value."""
    mean_stuff_plus: float | None
    mean_location_plus: float | None
    stuff_vs_xwoba_allowed: float | None
    """Face validity: better rolling Stuff+ must track lower xwOBA allowed (negative)."""
    seasons_with_mean_out_of_band: int
    """Seasons whose mean Stuff+ or Location+ leaves 97-103 despite per-season scaling."""


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_game_rows",
    "duplicate_rolling_rows",
    "first_start_with_rolling_value",
    "season_reset_broken",
    "seasons_with_mean_out_of_band",
)


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def quality_report(connection: duckdb.DuckDBPyConnection) -> PitchPlusQualityReport:
    """Compute :class:`PitchPlusQualityReport` (read-only)."""
    return PitchPlusQualityReport(
        game_rows=fetch_count(connection, "SELECT count(*) FROM gold.pitcher_game_plus"),
        rolling_rows=fetch_count(
            connection, "SELECT count(*) FROM gold.pitcher_rolling_plus_metrics"
        ),
        pitchers=fetch_count(
            connection, "SELECT count(DISTINCT pitcher_id) FROM gold.pitcher_game_plus"
        ),
        duplicate_game_rows=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT pitcher_id, game_pk "
            "FROM gold.pitcher_game_plus GROUP BY 1,2 HAVING count(*)>1)",
        ),
        duplicate_rolling_rows=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT pitcher_id, game_pk "
            "FROM gold.pitcher_rolling_plus_metrics GROUP BY 1,2 HAVING count(*)>1)",
        ),
        first_start_with_rolling_value=fetch_count(
            connection,
            """
            SELECT count(*) FROM (
                SELECT rolling_stuff_plus_career, row_number() OVER (PARTITION BY pitcher_id
                       ORDER BY season, game_date, game_pk) AS rn
                FROM gold.pitcher_rolling_plus_metrics
            ) WHERE rn = 1 AND rolling_stuff_plus_career IS NOT NULL""",
        ),
        season_reset_broken=fetch_count(
            connection,
            """
            SELECT count(*) FROM (
                SELECT rolling_stuff_plus_season, rolling_stuff_plus_career,
                       row_number() OVER (PARTITION BY pitcher_id, season
                           ORDER BY game_date, game_pk) AS rn_s,
                       row_number() OVER (PARTITION BY pitcher_id
                           ORDER BY season, game_date, game_pk) AS rn_c
                FROM gold.pitcher_rolling_plus_metrics
            ) WHERE rn_s = 1 AND rn_c > 1
              AND (rolling_stuff_plus_season IS NOT NULL
                   OR rolling_stuff_plus_career IS NULL)""",
        ),
        mean_stuff_plus=_rounded(
            fetch_optional_float(connection, "SELECT avg(stuff_plus) FROM gold.pitcher_game_plus"),
            1,
        ),
        mean_location_plus=_rounded(
            fetch_optional_float(
                connection, "SELECT avg(location_plus) FROM gold.pitcher_game_plus"
            ),
            1,
        ),
        stuff_vs_xwoba_allowed=_rounded(
            fetch_optional_float(
                connection,
                """
                SELECT corr(r.rolling_stuff_plus_season, p.xwoba_allowed_std)
                FROM gold.pitcher_rolling_plus_metrics r
                JOIN gold.pitcher_game_stats p
                  ON r.pitcher_id = p.mlbam_id AND r.game_pk = p.game_pk
                WHERE r.rolling_stuff_plus_season IS NOT NULL
                  AND p.xwoba_allowed_std IS NOT NULL""",
            ),
            3,
        ),
        seasons_with_mean_out_of_band=fetch_count(
            connection,
            """
            SELECT count(*) FROM (
                SELECT season, avg(stuff_plus) ms, avg(location_plus) ml
                FROM gold.pitcher_game_plus GROUP BY 1
            ) WHERE ms < 97 OR ms > 103 OR ml < 97 OR ml > 103""",
        ),
    )


def quality_rules(report: PitchPlusQualityReport) -> list[QualityRule]:
    """The gates a fresh build must pass."""
    correlation = report.stuff_vs_xwoba_allowed
    return [
        *zero_rules(report, QUALITY_ZERO_CHECKS),
        # graders centre near 100; a little slack for start-weighting
        range_rule("mean_stuff_plus", report.mean_stuff_plus, 95, 105),
        range_rule("mean_location_plus", report.mean_location_plus, 95, 105),
        # sign only: the magnitude moves whenever the grader changes
        QualityRule(
            check_name="stuff_vs_xwoba_allowed",
            passed=correlation is not None and correlation < 0,
            detail=f"stuff_vs_xwoba_allowed = {correlation} (expected < 0)",
        ),
    ]


# ---------------------------------------------------------------------------
# Benchmark — reliability and predictive value. Run before and after any grader
# change; the SQL is pinned so the two sides are comparable.
# ---------------------------------------------------------------------------
class SeasonScale(BaseModel):
    """Per-season mean and spread of the start-level grades."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    season: int
    mean_stuff: float | None
    sd_stuff: float | None
    mean_location: float | None
    sd_location: float | None


class PitchPlusBenchmark(BaseModel):
    """Is the grader sticky, and does it forecast?

    In increasing order of difficulty a pitch grader must agree with itself within a
    season (split-half: odd vs even starts), persist across seasons (year over year),
    and forecast next season's run prevention better than this season's run
    prevention does (``xwoba_vs_next_xwoba`` is the control, from the same query).
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    year_over_year_stuff: float | None
    year_over_year_location: float | None
    year_over_year_pitcher_seasons: int
    split_half_stuff: float | None
    split_half_location: float | None
    split_half_pitcher_seasons: int
    stuff_vs_next_xwoba: float | None
    location_vs_next_xwoba: float | None
    xwoba_vs_next_xwoba: float | None
    prediction_pitcher_seasons: int
    scale_by_season: list[SeasonScale]


def _optional_float(value: object) -> float | None:
    return None if value is None else float(str(value))


def _fetch_row(connection: duckdb.DuckDBPyConnection, sql: SqlText) -> tuple[object, ...]:
    row = connection.execute(sql).fetchone()
    if row is None:
        raise ValueError("benchmark query returned no rows")
    return tuple(row)


def benchmark(connection: duckdb.DuckDBPyConnection) -> PitchPlusBenchmark:
    """Compute :class:`PitchPlusBenchmark` (read-only)."""
    year_over_year = _fetch_row(
        connection,
        """
        WITH ps AS (SELECT pitcher_id, season, avg(stuff_plus) s, avg(location_plus) l
                    FROM gold.pitcher_game_plus GROUP BY 1,2 HAVING count(*)>=10)
        SELECT round(corr(a.s,b.s),4), round(corr(a.l,b.l),4), count(*)
        FROM ps a JOIN ps b ON a.pitcher_id=b.pitcher_id AND b.season=a.season+1""",
    )
    split_half = _fetch_row(
        connection,
        """
        WITH r AS (SELECT pitcher_id, season, stuff_plus, location_plus,
                     row_number() OVER (PARTITION BY pitcher_id, season
                                        ORDER BY game_date, game_pk) rn
                   FROM gold.pitcher_game_plus),
        h AS (SELECT pitcher_id, season,
                avg(stuff_plus)    FILTER (WHERE rn%2=1) s_odd,
                avg(stuff_plus)    FILTER (WHERE rn%2=0) s_even,
                avg(location_plus) FILTER (WHERE rn%2=1) l_odd,
                avg(location_plus) FILTER (WHERE rn%2=0) l_even
              FROM r GROUP BY 1,2 HAVING count(*)>=10)
        SELECT round(corr(s_odd,s_even),4), round(corr(l_odd,l_even),4), count(*) FROM h""",
    )
    prediction = _fetch_row(
        connection,
        """
        WITH ps AS (SELECT pitcher_id, season, avg(stuff_plus) s, avg(location_plus) l
                    FROM gold.pitcher_game_plus GROUP BY 1,2 HAVING count(*)>=10),
        xw AS (SELECT mlbam_id pid, season, avg(xwoba_allowed_std) x
               FROM gold.pitcher_game_stats WHERE xwoba_allowed_std IS NOT NULL
               GROUP BY 1,2 HAVING count(*)>=10)
        SELECT round(corr(a.s,n1.x),4), round(corr(a.l,n1.x),4),
               round(corr(x0.x,n1.x),4), count(*)
        FROM ps a JOIN xw n1 ON n1.pid=a.pitcher_id AND n1.season=a.season+1
                  JOIN xw x0 ON x0.pid=a.pitcher_id AND x0.season=a.season""",
    )
    season_rows = connection.execute("""
        SELECT season, round(avg(stuff_plus),2), round(stddev_samp(stuff_plus),2),
               round(avg(location_plus),2), round(stddev_samp(location_plus),2)
        FROM gold.pitcher_game_plus GROUP BY 1 ORDER BY 1""").fetchall()
    return PitchPlusBenchmark(
        year_over_year_stuff=_optional_float(year_over_year[0]),
        year_over_year_location=_optional_float(year_over_year[1]),
        year_over_year_pitcher_seasons=int(str(year_over_year[2])),
        split_half_stuff=_optional_float(split_half[0]),
        split_half_location=_optional_float(split_half[1]),
        split_half_pitcher_seasons=int(str(split_half[2])),
        stuff_vs_next_xwoba=_optional_float(prediction[0]),
        location_vs_next_xwoba=_optional_float(prediction[1]),
        xwoba_vs_next_xwoba=_optional_float(prediction[2]),
        prediction_pitcher_seasons=int(str(prediction[3])),
        scale_by_season=[
            SeasonScale(
                season=int(row[0]),
                mean_stuff=_optional_float(row[1]),
                sd_stuff=_optional_float(row[2]),
                mean_location=_optional_float(row[3]),
                sd_location=_optional_float(row[4]),
            )
            for row in season_rows
        ],
    )


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------
def build(rolling_only: bool = False) -> None:
    """Build the Stuff+/Location+ tables and enforce their data-quality gates."""
    with connect() as connection:
        logger.info("Pitcher Stuff+ / Location+")
        if not rolling_only:
            build_pitcher_game_plus(connection)
        build_pitcher_rolling_plus_metrics(connection)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce_quality_rules(connection, "gold.pitcher_game_plus", quality_rules(report))
        summary = benchmark(connection).model_dump(exclude={"scale_by_season"})
        logger.info("  benchmark: %s", summary)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build pitcher Stuff+/Location+ tables")
    parser.add_argument(
        "--rolling-only",
        action="store_true",
        help="rebuild gold.pitcher_rolling_plus_metrics without retraining the graders",
    )
    parser.add_argument("--check", action="store_true", help="data-quality report, no writes")
    parser.add_argument(
        "--benchmark", action="store_true", help="reliability and predictive report, no writes"
    )
    arguments = parser.parse_args(argv)
    if arguments.check or arguments.benchmark:
        with connect(read_only=True) as connection:
            if arguments.check:
                print("dq:", quality_report(connection).model_dump())
            if arguments.benchmark:
                result = benchmark(connection)
                print("benchmark:", result.model_dump(exclude={"scale_by_season"}))
                print("scale by season:")
                for season_scale in result.scale_by_season:
                    print("  ", season_scale.model_dump())
        return 0
    build(rolling_only=arguments.rolling_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
