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

   The graders are frozen: they train on seasons up to ``GRADER_LAST_TRAINING_SEASON``
   and price with run values from those seasons, so a newly ingested season is graded
   by the same models and never re-grades history.

   * **Stuff+** uses physical characteristics only: velocity, spin, extension,
     movement, release point, the pitch's velocity/movement *difference from the
     fastball the pitcher throws to that batter side*, location-residual approach
     angles and the seam-shifted-wake pair (measured-vs-movement spin-axis deviation,
     from 2020 on, and spin efficiency). It also sees the batter's side, but grades
     every pitch against a fixed same-/opposite-hand mix, so a pitcher's Stuff+ does
     not depend on the lineups he faced. No location, count or outcome.
   * **Location+** uses where the pitch ends up (plate x/z, normalised to the
     batter's zone) and the count. No velocity or movement.

   Both are handedness-neutral (movement/release mirrored by pitcher hand, plate x
   by batter stand) and take ``pitch_type`` as a categorical. Each grade is scaled
   against **the league up to that day** — 100 = the average pitch of the season's
   earlier dates (the previous season's early on), +10 = one standard deviation better
   — so the league-wide velocity climb (mean Stuff+ drifted 97.8 → 100.5 under global
   scaling) cannot turn the feature into an era indicator or give the career window a
   service-time bias.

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
each season and career spans seasons on purpose. A start's grade uses nothing after that
start: the fastball reference runs to the start itself and the scale to the day before
(until 2026-11-28 both used the whole season). The one exception is the first season: with
no earlier one, the prior mixed into its scale is its own whole-season mean and spread.
The graders never see the win label; the win model's leakage boundary is the lag-1
rolling table.

CLI
---
    python -m src.pitch_metrics.pitch_plus                 # train graders and build both gold tables
    python -m src.pitch_metrics.pitch_plus --rolling-only  # rebuild the rolling table only
    python -m src.pitch_metrics.pitch_plus --check         # data-quality report, no writes
    python -m src.pitch_metrics.pitch_plus --benchmark     # reliability and predictive report, no writes
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final, Literal

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON, LightGBMParams, frozen_categories
from src.core.sql_helpers import (
    ALL_COUNTED,
    RollingWindowSpec,
    SqlText,
    fetch_count,
    fetch_optional_float,
    rolling_table_sql,
    sql_in_list,
    starting_pitchers_sql,
)
from src.statcast.pitch_trajectory import PLATE_FRONT_FT, flight_time_sql, plate_at_front_sql
from src.warehouse.finished_later import counted_condition
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
    zero_rules,
)

if TYPE_CHECKING:
    import lightgbm as lgb

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/pitch_metrics/pitch_plus.py",
    "src/core/lightgbm_params.py",
    "src/statcast/pitch_trajectory.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.pitch_metrics.pitch_plus"

# --- grader configuration ---------------------------------------------------
TARGET_COLUMN: Final[str] = "delta_run_exp"
"""Run value from the batting team's perspective (lower = better for the pitcher)."""
FASTBALL_TYPES: Final[tuple[str, ...]] = ("FF", "SI", "FC")
"""Pitch types averaged into each pitcher-season's fastball reference."""
TRAINING_SAMPLE_ROWS: Final[int] = 1_500_000
"""Cap on training rows (RAM/CPU); these surfaces are smooth and every pitch is still graded."""
SAMPLE_RANDOM_STATE: Final[int] = 17
REFERENCE_MIN_FASTBALLS: Final[int] = 30
"""Season-to-date fastballs (through the current game) the reference needs; below it the
previous season's mean stands in."""
EXACT_SUM_PLACES: Final[int] = 12
"""Decimal places of the fixed-point sums behind the fastball references and the
approach-angle means."""
SCALE_PRIOR_PITCHES: Final[int] = 20_000
"""Pitches of the previous season's mean and spread mixed into the season-to-date scale
(about a week of games, as in the umpire module), so April is stable."""
PREDICT_CHUNK_ROWS: Final[int] = 1_000_000
"""Rows scored per ``predict`` call; bounds the (rows x 5) probability matrix in memory."""
RESIDUAL_BINS_PER_FT: Final[int] = 4
"""Bins per foot of plate height/side for the approach-angle residual (3-inch bins)."""
OBSERVED_SPIN_AXIS_FIRST_SEASON: Final[int] = 2020
"""First season whose ``spin_axis`` is measured (Hawk-Eye) rather than derived from movement.

Before it the axis is inferred from the movement itself: in 2018-19 ~89% of fastballs,
sinkers and changeups deviate by < 0.5° from the movement-implied axis, against ~3% from
2021 on. Seam-shifted-wake deviation is therefore NULL before this season.
"""
BALL_RADIUS_FT: Final[float] = 9.125 / (2 * math.pi) / 12
"""Regulation circumference 9.125 in."""
LIFT_CONSTANT_PER_FT: Final[float] = 0.5 * 0.0740 * math.pi * BALL_RADIUS_FT**2 / 0.3203
"""``K = ρA/2m`` (ft⁻¹) with sea-level air density 0.0740 lb/ft³ and a 5.125 oz ball,
so the Magnus acceleration is ``K·C_L·v²`` (Alan Nathan's trajectory model)."""
MAX_SPIN_EFFICIENCY: Final[float] = 1.5
"""Cap on the spin-efficiency estimate; fit noise pushes a few pure-backspin pitches past 1."""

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
BASE_STUFF_FEATURES: Final[tuple[str, ...]] = (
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
"""The original physical Stuff+ inputs (fastball reference pooled over both batter hands)."""
SEAM_FEATURES: Final[tuple[str, ...]] = ("axis_dev", "spin_eff")
"""Seam-shifted wake: measured-vs-movement spin-axis deviation and estimated spin efficiency."""
HAND_SPECIFIC_FEATURES: Final[dict[str, tuple[str, str]]] = {
    "velo_diff_fb_hand": ("velo_diff_fb_same", "velo_diff_fb_opp"),
    "pfx_x_diff_fb_hand": ("pfx_x_diff_fb_same", "pfx_x_diff_fb_opp"),
    "pfx_z_diff_fb_hand": ("pfx_z_diff_fb_same", "pfx_z_diff_fb_opp"),
}
"""Difference from the fastball the pitcher throws to *this* batter hand, and its two
versions (vs same-handed and vs opposite-handed batters) used to grade a pitch against
both hands."""
ARSENAL_FEATURES: Final[tuple[str, ...]] = (
    "arsenal_types",
    "arsenal_velo_spread",
    "arsenal_move_spread",
    "nearest_move_gap",
    "nearest_velo_gap",
)
"""The pitch's place in the pitcher's season arsenal (see :func:`pitch_features_sql`).

Computed but not used by :data:`STUFF_GRADER`: tested 2026-09-27 on the 2022-2025 holdout,
they barely helped the pitch-level fit (log loss 1.50318 -> 1.50274) but cut year-over-year
Stuff+ from 0.858 to 0.814 and weakened the correlation with next
season's xwOBA allowed (-0.400 -> -0.382) — season-level arsenal constants let the grader
learn the pitcher-season rather than the pitch."""
ARSENAL_MIN_SHARE: Final[float] = 0.03
"""Usage share a pitch type needs in a pitcher-season to count as part of the arsenal."""
ARSENAL_MIN_PITCHES: Final[int] = 20
"""...and the pitch count, so a handful of early-season pitches cannot form a type."""
PITCH_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "fastball": ("FF", "SI", "FC", "FA"),
    "breaking": ("SL", "ST", "SV", "CU", "KC", "CS"),
}
"""Pitch groups for per-group models; every other type (changeups, splitters, forkballs,
screwballs, knuckleballs, eephuses, unknowns) forms the ``offspeed`` group."""
OFFSPEED_GROUP: Final[str] = "offspeed"
SAME_HAND_FEATURE: Final[str] = "same_hand"
"""1 when batter and pitcher are on the same side (the platoon disadvantage for the hitter)."""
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
    optional_features: tuple[str, ...] = ()
    """Inputs that may be NULL (LightGBM routes missing values); every other one is required."""
    hand_neutral: bool = False
    """Grade each pitch against a fixed same-/opposite-hand batter mix rather than the batter
    it met, so a pitcher's grade does not depend on the lineups he faced. Requires
    :data:`SAME_HAND_FEATURE` and every :data:`HAND_SPECIFIC_FEATURES` key as inputs."""

    group_models: bool = False
    """Fit a separate model pair per pitch group (:data:`PITCH_GROUPS`) instead of one.

    Off for :data:`STUFF_GRADER`: tested 2026-09-27, per-group models fit pitches better
    (holdout log loss 1.50318 -> 1.50063) but lowered year-over-year Stuff+ from 0.858
    to 0.826 and split-half from 0.972 to 0.965 for a marginal gain against next
    season's xwOBA (-0.400 -> -0.405)."""

    def feature_columns(self) -> list[str]:
        """Numeric then categorical model inputs, in training order."""
        return [*self.numeric_features, *CATEGORICAL_FEATURES]

    def required_columns(self) -> list[str]:
        """Columns a pitch must have to be graded (the hand variants too when hand-neutral)."""
        required = [c for c in self.feature_columns() if c not in self.optional_features]
        if self.hand_neutral:
            required += [column for pair in HAND_SPECIFIC_FEATURES.values() for column in pair]
        return required


POOLED_FASTBALL_DIFFERENCES: Final[tuple[str, ...]] = (
    "velo_diff_fb",
    "pfx_x_diff_fb",
    "pfx_z_diff_fb",
)
STUFF_FEATURES: Final[tuple[str, ...]] = (
    *(feature for feature in BASE_STUFF_FEATURES if feature not in POOLED_FASTBALL_DIFFERENCES),
    *HAND_SPECIFIC_FEATURES,
    SAME_HAND_FEATURE,
    *SEAM_FEATURES,
)
"""The physical inputs with the fastball reference taken per batter hand, the batter's side
and the seam-shifted-wake pair.

Adopted 2026-09-27 over the base set on the 2022-2025 holdout (graders trained on
2016-2021): outcome log loss 1.50733 -> 1.50318, year-over-year Stuff+ 0.858 -> 0.858,
correlation with next season's xwOBA allowed -0.394 -> -0.400, split-half 0.975 -> 0.972.
Seam inputs alone: 1.50565; hand alone: 1.50465."""
STUFF_GRADER: Final[PitchGrader] = PitchGrader(
    grade_column="stuff_plus",
    numeric_features=STUFF_FEATURES,
    count_aware=False,
    optional_features=("axis_dev",),
    hand_neutral=True,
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


def spin_efficiency_sql(alias: str) -> SqlText:
    """Transverse / total spin from the mid-flight Magnus acceleration (NULL without spin).

    ``alias`` must expose the mid-flight velocity ``_vx/_vy/_vz``, the gravity-free
    acceleration ``_gx/_gy/_gz`` and the release ``_spin`` (rpm). The Magnus part is the
    acceleration perpendicular to the velocity; ``C_L = a_M / (K v²)``, inverted through
    ``C_L = S / (0.4 + 2.32 S)`` for the spin factor ``S = r·ω / v``.
    """
    speed = f"sqrt({alias}._vx*{alias}._vx + {alias}._vy*{alias}._vy + {alias}._vz*{alias}._vz)"
    along = (
        f"(({alias}._gx*{alias}._vx + {alias}._gy*{alias}._vy + {alias}._gz*{alias}._vz) / {speed})"
    )
    magnus = (
        f"sqrt(GREATEST({alias}._gx*{alias}._gx + {alias}._gy*{alias}._gy + {alias}._gz*{alias}._gz"
        f" - {along}*{along}, 0))"
    )
    lift = f"({magnus} / ({LIFT_CONSTANT_PER_FT} * {speed}*{speed}))"
    spin_factor = f"(0.4*{lift} / NULLIF(1 - 2.32*{lift}, 0))"
    transverse_rpm = f"({spin_factor} * {speed} / {BALL_RADIUS_FT} * 60 / (2*pi()))"
    return (
        f"CASE WHEN {alias}._spin > 0 THEN "
        f"LEAST(GREATEST({transverse_rpm} / {alias}._spin, 0), {MAX_SPIN_EFFICIENCY}) END"
    )


_REFERENCE_COLUMNS: Final[tuple[tuple[str, str, str], ...]] = (
    ("v", "release_speed", "fb_velo"),
    ("x", "pfx_x", "fb_pfx_x"),
    ("z", "pfx_z", "fb_pfx_z"),
)
"""(key, Statcast column, reference column) of each fastball reference quantity."""


def _exact_sum(expression: str) -> SqlText:
    """A sum that cannot depend on the order the rows are added in.

    Float sums differ in their last bits when rows arrive in another order, as they do
    once games are added. The Stuff+ trees amplify that: removing the games from July 2026
    moved earlier grades by a median 0.44 points (2026-11-28). Summing in fixed-point
    decimals is exact, so the training inputs stay bit-identical.
    """
    return f"sum(CAST({expression} AS DECIMAL(28, {EXACT_SUM_PLACES})))"


def fastball_reference_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """CTEs ending in ``fb_ref``: each pitcher-game's fastball reference as of that game.

    One row per (pitcher, game, side), side ``A`` (all batters), ``L`` or ``R``. A
    quantity is the season-to-date fastball mean through this game once that holds
    ``REFERENCE_MIN_FASTBALLS`` fastballs; below it, the mean of the pitcher's latest
    earlier season; without one, the season-to-date mean however small (NULL with no
    fastball at all). Games run in first-pitch order. A game ``counted`` excludes adds
    nothing to a later reference but still uses its own pitches.

    Args:
        counted: SQL boolean over ``p.game_pk``: the game may enter a history.
    """
    keys = [key for key, _, _ in _REFERENCE_COLUMNS]
    per_game = ", ".join(
        f"count({column}) AS n{key}, {_exact_sum(column)} AS s{key}"
        for key, column, _ in _REFERENCE_COLUMNS
    )
    filled = ", ".join(
        f"coalesce(f.n{key}, 0) AS n{key}, coalesce(f.s{key}, 0) AS s{key}" for key in keys
    )
    running = ", ".join(
        f"coalesce(sum(CASE WHEN counted THEN {part}{key} ELSE 0 END) OVER earlier, 0)"
        f" + {part}{key} AS t{part}{key}"
        for key in keys
        for part in "ns"
    )
    season_means = ", ".join(
        f"sum(s{key}) FILTER (WHERE counted)"
        f" / nullif(sum(n{key}) FILTER (WHERE counted), 0) AS m{key}"
        for key in keys
    )
    previous = ", ".join(
        f"last_value(m{key} IGNORE NULLS) OVER (PARTITION BY pitcher, side ORDER BY season"
        f" ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS p{key}"
        for key in keys
    )
    chosen = ", ".join(
        f"CASE WHEN r.tn{key} >= {REFERENCE_MIN_FASTBALLS} THEN r.ts{key} / r.tn{key}"
        f" ELSE coalesce(q.p{key}, r.ts{key} / nullif(r.tn{key}, 0)) END AS {name}"
        for key, _, name in _REFERENCE_COLUMNS
    )
    return f"""
        fb_spine AS (
            SELECT DISTINCT p.pitcher, p.game_year AS season, p.game_pk,
                   g.game_date AS game_start, {counted} AS counted
            FROM silver.pitches p JOIN silver.games g ON g.game_pk = p.game_pk
        ),
        fb_games AS (
            SELECT pitcher, game_pk,
                   CASE WHEN GROUPING(stand) = 1 THEN 'A' ELSE stand END AS side, {per_game}
            FROM silver.pitches
            WHERE pitch_type IN {sql_in_list(FASTBALL_TYPES)}
            GROUP BY GROUPING SETS ((pitcher, game_pk, stand), (pitcher, game_pk))
        ),
        fb_rows AS (
            SELECT s.*, h.side, {filled}
            FROM fb_spine s CROSS JOIN (VALUES ('A'), ('L'), ('R')) h(side)
            LEFT JOIN fb_games f
                   ON f.pitcher = s.pitcher AND f.game_pk = s.game_pk AND f.side = h.side
        ),
        fb_to_date AS (
            SELECT *, {running} FROM fb_rows
            WINDOW earlier AS (PARTITION BY pitcher, season, side ORDER BY game_start, game_pk
                               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ),
        fb_season AS (
            SELECT pitcher, season, side, {season_means}
            FROM fb_rows GROUP BY pitcher, season, side
        ),
        fb_previous AS (SELECT pitcher, season, side, {previous} FROM fb_season),
        fb_ref AS (
            SELECT r.pitcher, r.game_pk, r.side, {chosen}
            FROM fb_to_date r
            JOIN fb_previous q
              ON q.pitcher = r.pitcher AND q.season = r.season AND q.side = r.side
        )"""


def pitch_features_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One handedness-neutral feature row per gradable pitch.

    The fastball reference (``fb_*``) is the pitcher's four-seam/sinker/cutter velocity
    and movement as of that game (:func:`fastball_reference_sql`); ``*_diff_fb`` is each
    pitch's deviation from it. A pitcher with no fastball to refer to references himself
    (difference 0). The hand-specific reference uses only the fastballs thrown to batters
    of one side (falling back to the pooled reference): ``*_diff_fb_same``/``*_diff_fb_opp``
    are the differences a pitch has against same- and opposite-handed batters, and
    ``*_diff_fb_hand`` the one for the batter it actually met. ``game_start`` and
    ``counted`` carry through for the scale.

    Arsenal context (per pitcher-season, both batter sides): ``arsenal_types`` counts the
    types thrown at least ``ARSENAL_MIN_SHARE`` of the time and ``ARSENAL_MIN_PITCHES``
    times; ``arsenal_velo_spread``/``arsenal_move_spread`` are the usage-weighted standard
    deviations of those types' average velocity and movement (inches); ``nearest_move_gap``
    is the movement distance from the pitch's type to the closest other arsenal type and
    ``nearest_velo_gap`` the velocity difference to it (NULL for a one-pitch arsenal).

    Seam-shifted wake: ``axis_dev`` is the measured spin axis minus the axis the movement
    implies (both mirrored for left-handers; 180° = pure backspin), wrapped to ±180° and
    NULL before ``OBSERVED_SPIN_AXIS_FIRST_SEASON``. ``spin_eff`` is transverse over total
    spin, the transverse spin recovered from the Magnus acceleration at mid-flight via
    Nathan's lift model ``C_L = S / (0.4 + 2.32·S)``.

    The approach-angle residual is computed over values the inner layers produce: the
    inner layer emits raw VAA/HAA at the front of the plate, the outer layer subtracts
    the (pitch type, location bin) mean. The bins locate the pitch at the front of the
    plate in every season (:func:`~src.statcast.pitch_trajectory.plate_at_front_sql`): from 2026
    Statcast measures the plate at its middle, which would put a pitch about an inch
    lower and in a steeper bin. The bin means come from the training seasons
    only (``GRADER_LAST_TRAINING_SEASON``), so a new season never shifts them; a
    (pitch type, bin) never seen in training leaves the residual NULL. The reference
    frames differ on purpose: HAA is an arm-side property (mirrored by ``p_throws``)
    while ``plate_x_adj`` is stance-mirrored, so the HAA residual bins on the
    pitcher-frame ``_plate_x_pit`` to avoid leaving a handedness artefact.

    Rows come back in pitch order (game, at-bat, pitch), so the training sample drawn
    from them is reproducible.

    Args:
        counted: SQL boolean over ``p.game_pk``: the game may enter a history.
    """
    flight_time = flight_time_sql("p", PLATE_FRONT_FT)
    bins = RESIDUAL_BINS_PER_FT
    arm_side = "(CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END)"
    hand_differences = ",\n            ".join(
        f"p.release_speed - COALESCE({ref}.fb_velo, fb.fb_velo, p.release_speed) AS velo_diff_fb_{side},\n"
        f"            (p.pfx_x - COALESCE({ref}.fb_pfx_x, fb.fb_pfx_x, p.pfx_x)) * {arm_side}"
        f" AS pfx_x_diff_fb_{side},\n"
        f"            p.pfx_z - COALESCE({ref}.fb_pfx_z, fb.fb_pfx_z, p.pfx_z) AS pfx_z_diff_fb_{side}"
        for ref, side in (("fs", "same"), ("fo", "opp"))
    )
    actual_hand = ",\n               ".join(
        f"CASE WHEN b.{SAME_HAND_FEATURE} = 1 THEN b.{same} ELSE b.{opposite} END AS {feature}"
        for feature, (same, opposite) in HAND_SPECIFIC_FEATURES.items()
    )
    return f"""
        WITH {fastball_reference_sql(counted)},
        arsenal_types AS (   -- each pitch type's usage and average shape per pitcher-season
            SELECT pitcher, game_year AS season, pitch_type, count(*) AS n,
                   avg(release_speed) AS velo,
                   avg(pfx_x * (CASE WHEN p_throws = 'L' THEN -1.0 ELSE 1.0 END)) AS mx,
                   avg(pfx_z) AS mz
            FROM silver.pitches
            WHERE pitch_type IS NOT NULL AND release_speed IS NOT NULL
              AND pfx_x IS NOT NULL AND pfx_z IS NOT NULL
            GROUP BY pitcher, game_year, pitch_type
        ),
        arsenal AS (   -- the types that count as part of the arsenal
            SELECT * FROM (
                SELECT *, n / sum(n) OVER (PARTITION BY pitcher, season) AS share
                FROM arsenal_types
            ) WHERE share >= {ARSENAL_MIN_SHARE} AND n >= {ARSENAL_MIN_PITCHES}
        ),
        arsenal_spread AS (   -- usage-weighted spread of the arsenal's velocities and shapes
            SELECT pitcher, season, count(*) AS arsenal_types,
                   sqrt(GREATEST(sum(share*velo*velo)/sum(share)
                                 - pow(sum(share*velo)/sum(share), 2), 0)) AS arsenal_velo_spread,
                   12*sqrt(GREATEST(sum(share*mx*mx)/sum(share) - pow(sum(share*mx)/sum(share), 2)
                                    + sum(share*mz*mz)/sum(share) - pow(sum(share*mz)/sum(share), 2),
                                    0)) AS arsenal_move_spread
            FROM arsenal GROUP BY pitcher, season
        ),
        nearest AS (   -- per pitch type: the closest other arsenal type by movement (inches)
            SELECT a.pitcher, a.season, a.pitch_type,
                   12*min(sqrt((a.mx-b.mx)*(a.mx-b.mx) + (a.mz-b.mz)*(a.mz-b.mz))) AS nearest_move_gap,
                   first(a.velo - b.velo ORDER BY (a.mx-b.mx)*(a.mx-b.mx) + (a.mz-b.mz)*(a.mz-b.mz),
                         b.pitch_type) AS nearest_velo_gap
            FROM arsenal_types a
            JOIN arsenal b ON b.pitcher = a.pitcher AND b.season = a.season
                          AND b.pitch_type <> a.pitch_type
            GROUP BY a.pitcher, a.season, a.pitch_type
        ),
        base AS (
        SELECT
            p.game_pk, p.at_bat_number, p.pitch_number,
            p.pitcher, p.game_year AS season, {TARGET_COLUMN} AS target,
            g.game_date AS game_start, {counted} AS counted,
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
            -- batter side and the fastball reference for each side
            CAST(p.stand = p.p_throws AS INTEGER) AS {SAME_HAND_FEATURE},
            {hand_differences},
            -- seam-shifted wake: measured axis minus the movement-implied axis
            CASE WHEN p.game_year >= {OBSERVED_SPIN_AXIS_FIRST_SEASON} THEN
                ((CASE WHEN p.p_throws = 'L' THEN 360 - p.spin_axis ELSE p.spin_axis END)
                 - (180 + degrees(atan2(-p.pfx_x * {arm_side}, p.pfx_z)) + 360) % 360
                 + 540) % 360 - 180
            END AS axis_dev,
            -- Magnus acceleration at mid-flight (gravity removed, drag = the along-velocity part)
            p.vx0 + p.ax*{flight_time}/2 AS _vx, p.vy0 + p.ay*{flight_time}/2 AS _vy,
            p.vz0 + p.az*{flight_time}/2 AS _vz,
            p.ax AS _gx, p.ay AS _gy, p.az + 32.174 AS _gz,
            p.release_spin_rate AS _spin,
            -- the pitch's place in the pitcher's season arsenal
            asp.arsenal_types, asp.arsenal_velo_spread, asp.arsenal_move_spread,
            nr.nearest_move_gap, nr.nearest_velo_gap,
            -- the approach-angle bins locate the pitch at the front of the plate in every season
            {plate_at_front_sql("p", "x")} * (CASE WHEN p.p_throws = 'L' THEN -1.0 ELSE 1.0 END)
                AS _plate_x_pit,
            {plate_at_front_sql("p", "z")} AS _plate_z_front,
            -- Location+ inputs (location and count only), as stored: from 2026 they compare the
            -- middle of the plate with the called ABS zone, which the frozen grader fits best
            p.plate_x * (CASE WHEN p.stand = 'L' THEN -1.0 ELSE 1.0 END) AS plate_x_adj,
            p.plate_z AS plate_z,
            (p.plate_z - p.sz_bot) / NULLIF(p.sz_top - p.sz_bot, 0) AS plate_z_norm,
            p.balls AS balls, p.strikes AS strikes
        FROM silver.pitches p
        JOIN silver.games g ON g.game_pk = p.game_pk
        LEFT JOIN fb_ref fb
               ON fb.pitcher = p.pitcher AND fb.game_pk = p.game_pk AND fb.side = 'A'
        LEFT JOIN fb_ref fs
               ON fs.pitcher = p.pitcher AND fs.game_pk = p.game_pk AND fs.side = p.p_throws
        LEFT JOIN fb_ref fo
               ON fo.pitcher = p.pitcher AND fo.game_pk = p.game_pk
              AND fo.side = CASE WHEN p.p_throws = 'L' THEN 'R' ELSE 'L' END
        LEFT JOIN arsenal_spread asp ON asp.pitcher = p.pitcher AND asp.season = p.game_year
        LEFT JOIN nearest nr
               ON nr.pitcher = p.pitcher AND nr.season = p.game_year AND nr.pitch_type = p.pitch_type
        WHERE {TARGET_COLUMN} IS NOT NULL
          AND p.description NOT IN {sql_in_list(EXCLUDED_DESCRIPTIONS)}
        ),
        binned AS (
            -- the clamps pool sparse tails into the edge bin rather than letting them
            -- self-cancel
            SELECT *,
                   round(LEAST(GREATEST(_plate_z_front, 0.0), 5.0) * {bins}) AS _vaa_bin,
                   round(LEAST(GREATEST(_plate_x_pit, -2.5), 2.5) * {bins}) AS _haa_bin
            FROM base
            WHERE outcome_class IS NOT NULL
        ),
        vaa_ref AS (
            SELECT pitch_type, _vaa_bin,
                   CAST({_exact_sum("vaa_raw")} AS DOUBLE) / count(vaa_raw) AS vaa_mean
            FROM binned
            WHERE season <= {GRADER_LAST_TRAINING_SEASON} GROUP BY ALL
        ),
        haa_ref AS (
            SELECT pitch_type, _haa_bin,
                   CAST({_exact_sum("haa_raw")} AS DOUBLE) / count(haa_raw) AS haa_mean
            FROM binned
            WHERE season <= {GRADER_LAST_TRAINING_SEASON} GROUP BY ALL
        )
        SELECT b.* EXCLUDE (vaa_raw, haa_raw, _plate_x_pit, _plate_z_front, _vaa_bin, _haa_bin,
                            _vx, _vy, _vz, _gx, _gy, _gz, _spin),
               b.vaa_raw - v.vaa_mean AS vaa_adj,
               b.haa_raw - h.haa_mean AS haa_adj,
               {actual_hand},
               {spin_efficiency_sql("b")} AS spin_eff
        FROM binned b
        LEFT JOIN vaa_ref v
               ON v.pitch_type = b.pitch_type AND v._vaa_bin IS NOT DISTINCT FROM b._vaa_bin
        LEFT JOIN haa_ref h
               ON h.pitch_type = b.pitch_type AND h._haa_bin IS NOT DISTINCT FROM b._haa_bin
        ORDER BY b.game_pk, b.at_bat_number, b.pitch_number
    """


def load_pitch_features(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load the per-pitch feature frame, downcast to hold ~5.7M rows lean.

    ``pitch_type`` keeps only the categories seen in the training seasons.
    """
    counted = counted_condition(connection, "p.game_pk")
    pitches = connection.execute(pitch_features_sql(counted)).df()
    pitches["pitch_type"] = frozen_categories(
        pitches["pitch_type"], pitches["season"] <= GRADER_LAST_TRAINING_SEASON
    )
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


def _training_season_filter() -> SqlText:
    return f"game_year <= {GRADER_LAST_TRAINING_SEASON}"


def _gradable_pitch_filter() -> SqlText:
    return (
        f"{TARGET_COLUMN} IS NOT NULL AND description IS NOT NULL "
        f"AND description NOT IN {sql_in_list(EXCLUDED_DESCRIPTIONS)} "
        f"AND {_training_season_filter()}"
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
    """Derive :class:`RunValueTables` from the training seasons of ``silver.pitches``.

    The xwOBA → runs line comes from one pass: the global slope, then each count's
    intercept re-centred on that slope so its line still passes through the count's
    own (mean xwOBA, mean run value).
    """
    contact_filter = (
        f"description = 'hit_into_play' AND {TARGET_COLUMN} IS NOT NULL "
        f"AND estimated_woba_using_speedangle IS NOT NULL AND {_training_season_filter()}"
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
def _training_index(
    training_features: pd.DataFrame, cap: int = TRAINING_SAMPLE_ROWS
) -> pd.Index[int]:
    """The rows the graders fit on: all of ``training_features``, or a fixed-seed sample.

    The sample is drawn by position, so the same training rows in the same order always
    give the same sample, whatever later seasons the full frame holds.
    """
    if len(training_features) <= cap:
        return training_features.index
    return training_features.sample(cap, random_state=SAMPLE_RANDOM_STATE).index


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


def pitch_groups(pitch_types: pd.Series[str]) -> pd.Series[str]:
    """Each pitch's group from :data:`PITCH_GROUPS`, ``offspeed`` for every other type."""
    group_of = {pitch_type: group for group, types in PITCH_GROUPS.items() for pitch_type in types}
    groups: pd.Series[str] = pitch_types.astype(str).map(group_of).fillna(OFFSPEED_GROUP)
    return groups


def same_hand_share(training_rows: pd.DataFrame) -> float:
    """Share of the training pitches thrown to same-handed batters: the fixed grading mix."""
    return float(training_rows[SAME_HAND_FEATURE].mean())


def as_batter_side(rows: pd.DataFrame, same_side: bool, feature_columns: list[str]) -> pd.DataFrame:
    """``rows``' model inputs as if every pitch were thrown to a same- (or opposite-) handed batter.

    The side flag is set and each hand-specific fastball difference is taken against the
    pitcher's fastball to that side.
    """
    side_rows = rows[feature_columns].copy()
    side_rows[SAME_HAND_FEATURE] = int(same_side)
    for feature, (same_column, opposite_column) in HAND_SPECIFIC_FEATURES.items():
        side_rows[feature] = rows[same_column if same_side else opposite_column].to_numpy()
    return side_rows


def grade_pitches(
    pitches: pd.DataFrame, grader: PitchGrader, tables: RunValueTables
) -> NDArray[np.float64]:
    """Two-stage grade per pitch: ``-xRV`` (higher = better for the pitcher).

    Rows missing any of the grader's required features are graded ``NaN`` so they drop
    out of a start's mean instead of distorting it (optional features may be missing). A
    hand-neutral grader scores each pitch as the training seasons' mix of same- and
    opposite-handed batters, so a pitch's grade does not depend on who was at the plate.
    Training uses a capped random sample of the training seasons; every complete row is
    graded. A grader with ``group_models`` fits one model pair per pitch group
    (:data:`PITCH_GROUPS`), sharing the sample cap out by group size.
    """
    complete = pitches[grader.required_columns()].notna().all(axis=1)
    gradable_rows = pitches.loc[complete]
    in_training = (gradable_rows["season"] <= GRADER_LAST_TRAINING_SEASON).to_numpy()
    same_share = same_hand_share(gradable_rows.loc[in_training]) if grader.hand_neutral else None
    groups = (
        pitch_groups(gradable_rows["pitch_type"]).to_numpy()
        if grader.group_models
        else np.full(len(gradable_rows), "all")
    )
    training_rows = int(in_training.sum())
    expected = np.zeros(len(gradable_rows), dtype="float64")
    for group in sorted(set(groups)):
        in_group = groups == group
        # the sample cap is shared out by group size, so grouping never adds training rows
        group_training_rows = int((in_group & in_training).sum())
        cap = (
            TRAINING_SAMPLE_ROWS
            if training_rows <= TRAINING_SAMPLE_ROWS
            else TRAINING_SAMPLE_ROWS * group_training_rows // training_rows
        )
        expected[in_group] = _expected_run_values_of(
            gradable_rows.loc[in_group], grader, tables, same_share, cap
        )
    grades = np.full(len(pitches), np.nan, dtype="float64")
    grades[complete.to_numpy()] = -expected
    return grades


def _expected_run_values_of(
    rows: pd.DataFrame,
    grader: PitchGrader,
    tables: RunValueTables,
    same_share: float | None,
    cap: int,
) -> NDArray[np.float64]:
    """Fit one outcome/contact model pair on ``rows``' training seasons and price every row.

    With ``same_share`` (a hand-neutral grader) each row is priced as that mix of a
    same-handed and an opposite-handed batter.
    """
    feature_columns = grader.feature_columns()
    features = rows[feature_columns]
    in_training = (rows["season"] <= GRADER_LAST_TRAINING_SEASON).to_numpy()
    training_index = _training_index(features.loc[in_training], cap)
    outcome_model = fit_outcome_model(features, rows, training_index)
    contact_model = fit_contact_model(features, rows, training_index)
    classes = [str(label) for label in outcome_model.classes_]
    prices = row_run_values(rows, classes, tables, grader.count_aware)
    if same_share is None:
        return expected_run_values(
            features, outcome_model, contact_model, prices, tables.contact_slope
        )
    expected: NDArray[np.float64] = sum(
        (
            weight
            * expected_run_values(
                as_batter_side(rows, same_side, feature_columns),
                outcome_model,
                contact_model,
                prices,
                tables.contact_slope,
            )
            for same_side, weight in ((True, same_share), (False, 1.0 - same_share))
        ),
        start=np.zeros(len(rows)),
    )
    return expected


def to_date_plus_scale(
    raw_grades: NDArray[np.float64], pitches: pd.DataFrame
) -> NDArray[np.float64]:
    """Scale against the league up to each day: 100 = average, +10 = one SD better.

    A pitch is measured against the mean and spread of the graded pitches on *earlier*
    dates of its season, mixed with ``SCALE_PRIOR_PITCHES`` pitches at the previous
    season's mean and spread (the latest earlier season; the first season uses its own).
    Pitches of games that may not enter a history (``counted`` false) are graded but
    measure nothing. ``NaN`` grades stay ``NaN``.

    Args:
        raw_grades: One grade per row of ``pitches``.
        pitches: Columns ``season``, ``game_start`` and ``counted``.
    """
    seasons = pitches["season"].to_numpy()
    days = pitches["game_start"].dt.normalize().to_numpy()
    measured = np.isfinite(raw_grades) & pitches["counted"].to_numpy(dtype=bool)
    values = np.where(measured, raw_grades, 0.0)
    daily = (
        pd.DataFrame(
            {"season": seasons, "day": days, "n": measured * 1.0, "x": values, "q": values**2}
        )
        .groupby(["season", "day"], sort=True)
        .sum()
    )
    before = daily.groupby(level="season").cumsum() - daily
    totals = daily.groupby(level="season").sum()
    own = pd.DataFrame({"x": totals["x"] / totals["n"], "q": totals["q"] / totals["n"]})
    previous = own.ffill().shift(1)
    previous.iloc[0] = own.iloc[0]
    prior = previous.reindex(before.index.get_level_values("season"))
    weight = before["n"] + SCALE_PRIOR_PITCHES
    mean = (before["x"] + SCALE_PRIOR_PITCHES * prior["x"].to_numpy()) / weight
    square = (before["q"] + SCALE_PRIOR_PITCHES * prior["q"].to_numpy()) / weight
    table = pd.DataFrame({"mean": mean, "sd": np.sqrt(square - mean**2)})
    rows = table.reindex(pd.MultiIndex.from_arrays([seasons, days])).to_numpy()
    scaled: NDArray[np.float64] = 100.0 + 10.0 * (raw_grades - rows[:, 0]) / rows[:, 1]
    return scaled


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


@contextmanager
def single_threaded(connection: duckdb.DuckDBPyConnection) -> Iterator[None]:
    """Run ``connection`` on one DuckDB thread inside the block, then restore its setting.

    Parallel ``sum`` / ``avg`` add their inputs in thread-dependent order, so a float
    aggregate can differ in its last bits from run to run. Code whose output must be
    bit-for-bit reproducible (a model trained on such aggregates) reads them here.
    """
    previous = connection.execute("SELECT current_setting('threads')").fetchone()
    assert previous is not None
    connection.execute("SET threads = 1")
    try:
        yield
    finally:
        connection.execute(f"SET threads = {int(previous[0])}")


def grade_pitcher_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Grade every pitch with both graders and average the grades per (pitcher, game).

    The run-value tables and pitch features are read on one DuckDB thread: Stuff+'s
    fastball-difference and approach-angle inputs are float averages that otherwise differ
    in their last bits between runs, and the grader turned that into a median 0.3-point
    (max 5) run-to-run difference in per-start Stuff+.
    """
    with single_threaded(connection):
        tables = run_value_tables(connection)
        pitches = load_pitch_features(connection)
    _log_run_values(tables)
    for grader in (STUFF_GRADER, LOCATION_GRADER):
        pitches[grader.grade_column] = to_date_plus_scale(
            grade_pitches(pitches, grader, tables), pitches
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
        depends_on=(
            "silver.pitches",
            "silver.game_boxscore",
            "silver.games",
            "silver.finished_later",
        ),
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
def pitcher_rolling_plus_metrics_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """SELECT for ``gold.pitcher_rolling_plus_metrics``: form over each starter's prior starts."""
    return rolling_table_sql(
        "gold.pitcher_game_plus",
        ["pitcher_id", "game_pk", "game_date", "season", "is_home"],
        ROLLING_METRICS,
        ROLLING_WINDOWS,
        round_digits=2,
        counted=counted,
    )


def build_pitcher_rolling_plus_metrics(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``gold.pitcher_rolling_plus_metrics`` and return its row count."""
    build = TableBuild(
        table="gold.pitcher_rolling_plus_metrics",
        layer="gold",
        sources=SOURCES,
        depends_on=("gold.pitcher_game_plus", "silver.games"),
        builder=f"{BUILDER_COMMAND} --rolling-only",
    )
    return materialize_table(
        connection,
        build,
        pitcher_rolling_plus_metrics_sql(counted_condition(connection)),
    )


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
    """Seasons whose mean Stuff+ or Location+ leaves 97-103 despite the in-season scale."""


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
        # a career value is due once an earlier start counts (one finished later does not)
        season_reset_broken=fetch_count(
            connection,
            f"""
            SELECT count(*) FROM (
                SELECT rolling_stuff_plus_season, rolling_stuff_plus_career,
                       row_number() OVER (PARTITION BY pitcher_id, season
                           ORDER BY game_date, game_pk) AS rn_s,
                       count(*) FILTER (WHERE counted) OVER (
                           PARTITION BY pitcher_id ORDER BY season, game_date, game_pk
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS earlier_counted
                FROM (SELECT *, {counted_condition(connection)} AS counted FROM gold.pitcher_rolling_plus_metrics)
            ) WHERE rn_s = 1
              AND (rolling_stuff_plus_season IS NOT NULL
                   OR (rolling_stuff_plus_career IS NULL AND earlier_counted > 0))""",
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
    location_vs_next_walk_rate: float | None
    """Location+'s yardstick: correlation with next season's walk rate (negative = good)."""
    walk_rate_vs_next_walk_rate: float | None
    """The control: this season's walk rate against next season's."""
    walk_pitcher_seasons: int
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
    walks = _fetch_row(
        connection,
        """
        WITH ps AS (SELECT pitcher_id, season, avg(location_plus) l
                    FROM gold.pitcher_game_plus GROUP BY 1,2 HAVING count(*)>=10),
        bb AS (SELECT s.pitcher_id, s.season,
                   count(*) FILTER (WHERE p.events = 'walk') * 1.0 / nullif(count(*) FILTER (
                       WHERE p.events IS NOT NULL
                         AND p.events NOT IN ('truncated_pa', 'intent_walk')), 0) AS w
               FROM gold.pitcher_game_plus s
               JOIN silver.pitches p ON p.game_pk = s.game_pk AND p.pitcher = s.pitcher_id
               GROUP BY 1,2)
        SELECT round(corr(a.l,n1.w),4), round(corr(w0.w,n1.w),4), count(*)
        FROM ps a JOIN bb n1 ON n1.pitcher_id=a.pitcher_id AND n1.season=a.season+1
                  JOIN bb w0 ON w0.pitcher_id=a.pitcher_id AND w0.season=a.season""",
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
        location_vs_next_walk_rate=_optional_float(walks[0]),
        walk_rate_vs_next_walk_rate=_optional_float(walks[1]),
        walk_pitcher_seasons=int(str(walks[2])),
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
