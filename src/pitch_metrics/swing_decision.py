"""Swing Decision+ — did the hitter make the higher-value swing/take choice?

A SEAGER-style plate-discipline metric (cf. Robert Orr, Baseball Prospectus). For every
pitch, two models estimate the expected run value of *swinging* and of *taking*; the
hitter is credited with the value of the choice he made minus the value of the one he
did not. Both sides are model expectations rather than the pitch's actual outcome, so
the metric is free of outcome luck.

Scope: the swing-timing ("commitment") component of the original idea is not built.
Statcast exposes no commit time, and bat tracking exists only for ~2023-24 — too
sparse to roll across 2016-24.

Pipeline
--------
1. Two LightGBM regressors on ``delta_run_exp`` (batter's perspective): one trained on
   pitches the batter swung at, one on pitches he took. Features are location (plate x
   mirrored by stance, plate z, zone-normalised height), count, movement and pitch type
   — never the outcome. Both models score every pitch. They are frozen: trained on
   seasons up to ``GRADER_LAST_TRAINING_SEASON`` only, so a newly ingested season is
   scored by the same models and never re-scores history.
2. ``decision value = EV(chosen) - EV(alternative)`` per pitch, averaged per
   (batter, game) overall and for splits (chase, in-zone, two-strike, pitch class,
   takes), then scaled to 100 = the training seasons' average, +10 = one of their
   standard deviations.
3. ``gold.swing_decision_game``     per (batter, game) scores and swing/chase rates.
4. ``gold.swing_decision_rolling``  lag-1 rolling means over each hitter's prior games.
5. ``gold.swing_decision_lineup``   per (game, side) batting-order-weighted lineup
   scores from the actual starting nine — the model-ready team feature.

The run-value models are pitch-context descriptors that never see the win label; the
leakage boundary for the win model is the lag-1 rolling table.

CLI
---
    python -m src.pitch_metrics.swing_decision                 # train models and build all tables
    python -m src.pitch_metrics.swing_decision --rolling-only  # rebuild rolling + lineup tables only
    python -m src.pitch_metrics.swing_decision --check         # data-quality report, no writes
    python -m src.pitch_metrics.swing_decision --benchmark     # correlations with hitter metrics
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import TYPE_CHECKING, Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.functions import SLOT_PA_WEIGHTS
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON, LightGBMParams, frozen_categories
from src.core.sql_helpers import (
    ALL_COUNTED,
    RollingWindowSpec,
    SqlText,
    fetch_count,
    fetch_optional_float,
    game_start_source_sql,
    rolling_table_sql,
    sql_in_list,
)
from src.warehouse.finished_later import counted_condition
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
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
    "src/pitch_metrics/swing_decision.py",
    "src/core/lightgbm_params.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/core/functions.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.pitch_metrics.swing_decision"

TARGET_COLUMN: Final[str] = "delta_run_exp"
"""Run value of the pitch from the batter's perspective (higher = better for the hitter)."""
STRIKE_ZONE_HALF_WIDTH_FT: Final[float] = 0.83
"""Half the plate plus a ball's width; the vertical zone comes from ``sz_bot``/``sz_top``."""

SWING_DECISIONS: Final[tuple[str, ...]] = (
    "swinging_strike",
    "swinging_strike_blocked",
    "foul",
    "foul_tip",
    "hit_into_play",
)
TAKE_DECISIONS: Final[tuple[str, ...]] = ("ball", "called_strike", "blocked_ball", "hit_by_pitch")
"""Bunts, pitchouts and automatic calls are in neither set: they are not real decisions."""

FASTBALL_TYPES: Final[tuple[str, ...]] = ("FF", "SI", "FC")
BREAKING_TYPES: Final[tuple[str, ...]] = ("SL", "CU", "ST", "SV", "KC")
OFFSPEED_TYPES: Final[tuple[str, ...]] = ("CH", "FS")

NUMERIC_FEATURES: Final[list[str]] = [
    "plate_x_adj",
    "plate_z",
    "plate_z_norm",
    "balls",
    "strikes",
    "pfx_x_adj",
    "pfx_z",
]
CATEGORICAL_FEATURES: Final[list[str]] = ["pitch_type", "p_throws"]
MODEL_FEATURES: Final[list[str]] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TRAINING_SAMPLE_ROWS: Final[int] = 1_500_000
"""Cap on training rows per model (RAM/CPU); every pitch is still scored."""
SAMPLE_RANDOM_STATE: Final[int] = 17
RUN_VALUE_MODEL_PARAMS: Final[LightGBMParams] = LightGBMParams(
    objective="regression",
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=300,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=17,
)

GAME_SCORES: Final[dict[str, str]] = {
    "dv_all": "decision_quality_plus",
    "dv_ooz": "chase_decision_plus",
    "dv_iz": "zone_decision_plus",
    "dv_2k": "two_strike_decision_plus",
    "dv_fb": "fb_decision_plus",
    "dv_bb": "bb_decision_plus",
    "dv_os": "os_decision_plus",
    "dv_take": "take_quality_plus",
}
"""Per-game mean decision value of each split -> published plus score (higher = better)."""

ROLLING_METRICS: Final[list[str]] = [
    "decision_quality_plus",
    "chase_decision_plus",
    "two_strike_decision_plus",
    "take_quality_plus",
]
ROLLING_WINDOWS: Final[RollingWindowSpec] = RollingWindowSpec(
    entity_column="batter_id", window_sizes=(3, 5, 10, 25, 45)
)

LINEUP_METRICS: Final[list[str]] = [
    "rolling_decision_quality_plus_season",
    "rolling_decision_quality_plus_10",
    "rolling_decision_quality_plus_45",
    "rolling_chase_decision_plus_season",
    "rolling_chase_decision_plus_45",
    "rolling_two_strike_decision_plus_season",
    "rolling_two_strike_decision_plus_45",
    "rolling_take_quality_plus_season",
    "rolling_take_quality_plus_45",
]
"""Rolling hitter scores aggregated to the lineup (season plus short/long form windows)."""

MIN_LINEUP_HITTERS: Final[int] = 7
"""Hitters that must carry a value before a lineup aggregate is published.

A batting-order-weighted mean over 4 of 9 hitters still returns a number and would
reach the model looking as reliable as a full lineup. Below the floor the value is
NULL, which the model median-fills. Seven of nine hitters cover ~78% of a side's PAs.
"""

UNKNOWN_SLOT_WEIGHT: Final[float] = 4.0
"""Weight for a batting-order slot outside 1-9 (not expected in clean lineups)."""


# ---------------------------------------------------------------------------
# Per-pitch decisions and the run-value models
# ---------------------------------------------------------------------------
def pitch_decisions_sql() -> SqlText:
    """One row per genuine swing/take decision with its model features and run value.

    Rows come back in pitch order (game, at-bat, pitch), so the training sample drawn
    from them is reproducible.
    """
    return f"""
        SELECT batter AS batter_id, game_pk, game_date, game_year AS season,
               {TARGET_COLUMN} AS target,
               (description IN {sql_in_list(SWING_DECISIONS)}) AS is_swing,
               COALESCE(pitch_type, 'UN') AS pitch_type,
               COALESCE(p_throws, 'U') AS p_throws,
               plate_x * (CASE WHEN stand='L' THEN -1.0 ELSE 1.0 END) AS plate_x_adj,
               plate_z,
               (plate_z - sz_bot) / NULLIF(sz_top - sz_bot, 0) AS plate_z_norm,
               balls, strikes,
               pfx_x * (CASE WHEN p_throws='L' THEN -1.0 ELSE 1.0 END) AS pfx_x_adj,
               pfx_z,
               (abs(plate_x) <= {STRIKE_ZONE_HALF_WIDTH_FT}
                AND plate_z BETWEEN sz_bot AND sz_top) AS in_zone
        FROM silver.pitches
        WHERE {TARGET_COLUMN} IS NOT NULL AND plate_x IS NOT NULL AND sz_top IS NOT NULL
          AND batter IS NOT NULL
          AND description IN {sql_in_list(SWING_DECISIONS + TAKE_DECISIONS)}
        ORDER BY game_pk, at_bat_number, pitch_number
    """


def load_pitch_decisions(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load the decision frame with categorical and float32 columns to keep it lean.

    The categorical features keep only the categories seen in the training seasons.
    """
    decisions = connection.execute(pitch_decisions_sql()).df()
    in_training = decisions["season"] <= GRADER_LAST_TRAINING_SEASON
    for column in CATEGORICAL_FEATURES:
        decisions[column] = frozen_categories(decisions[column], in_training)
    float_columns = decisions.select_dtypes("float64").columns
    decisions[float_columns] = decisions[float_columns].astype("float32")
    return decisions


def has_complete_features(decisions: pd.DataFrame) -> NDArray[np.bool_]:
    """Rows whose model features are all present; only these are trained on or scored."""
    complete: NDArray[np.bool_] = decisions[MODEL_FEATURES].notna().all(axis=1).to_numpy()
    return complete


def fit_run_value_model(
    decisions: pd.DataFrame, training_rows: NDArray[np.bool_]
) -> lgb.LGBMRegressor:
    """Fit a run-value regressor on the selected rows (swings or takes).

    Args:
        decisions: Frame from :func:`load_pitch_decisions`.
        training_rows: Boolean mask of the rows to train on. The sample is drawn by
            position, so the same rows in the same order always give the same sample.
    """
    training_frame = decisions.loc[training_rows & has_complete_features(decisions)]
    if len(training_frame) > TRAINING_SAMPLE_ROWS:
        training_frame = training_frame.sample(
            TRAINING_SAMPLE_ROWS, random_state=SAMPLE_RANDOM_STATE
        )
    model = RUN_VALUE_MODEL_PARAMS.regressor(n_jobs=get_settings().runtime.n_jobs)
    model.fit(
        training_frame[MODEL_FEATURES],
        training_frame["target"],
        categorical_feature=CATEGORICAL_FEATURES,
    )
    return model


def _predicted_run_values(
    model: lgb.LGBMRegressor, decisions: pd.DataFrame, complete: NDArray[np.bool_]
) -> NDArray[np.float64]:
    run_values = np.full(len(decisions), np.nan)
    run_values[complete] = np.asarray(model.predict(decisions.loc[complete, MODEL_FEATURES]))
    return run_values


def decision_values(
    decisions: pd.DataFrame, swing_model: lgb.LGBMRegressor, take_model: lgb.LGBMRegressor
) -> NDArray[np.float64]:
    """``EV(chosen) - EV(alternative)`` per pitch; positive means the better choice.

    Rows with a missing feature get ``NaN``.
    """
    complete = has_complete_features(decisions)
    swing_value = _predicted_run_values(swing_model, decisions, complete)
    take_value = _predicted_run_values(take_model, decisions, complete)
    swung = decisions["is_swing"].to_numpy()
    values: NDArray[np.float64] = np.where(
        swung, swing_value - take_value, take_value - swing_value
    )
    return values


def add_decision_splits(decisions: pd.DataFrame, values: NDArray[np.float64]) -> pd.DataFrame:
    """Attach the decision value, its split versions and the swing-rate indicators.

    A split column is ``NaN`` outside its split so the per-game mean skips it.
    """
    swung = decisions["is_swing"].to_numpy()
    in_zone = decisions["in_zone"].to_numpy()
    out_of_zone = ~in_zone
    pitch_type = decisions["pitch_type"].astype(str)
    decisions["dv"] = values
    decisions["dv_all"] = values
    decisions["dv_ooz"] = np.where(out_of_zone, values, np.nan)
    decisions["dv_iz"] = np.where(in_zone, values, np.nan)
    decisions["dv_2k"] = np.where(decisions["strikes"].to_numpy() == 2, values, np.nan)
    decisions["dv_fb"] = np.where(pitch_type.isin(FASTBALL_TYPES).to_numpy(), values, np.nan)
    decisions["dv_bb"] = np.where(pitch_type.isin(BREAKING_TYPES).to_numpy(), values, np.nan)
    decisions["dv_os"] = np.where(pitch_type.isin(OFFSPEED_TYPES).to_numpy(), values, np.nan)
    decisions["dv_take"] = np.where(~swung, values, np.nan)
    decisions["_swing"] = swung.astype(float)
    decisions["_ooz_swing"] = (out_of_zone & swung).astype(float)
    decisions["_iz_swing"] = (in_zone & swung).astype(float)
    decisions["_ooz"] = out_of_zone.astype(float)
    decisions["_iz"] = in_zone.astype(float)
    return decisions


def to_plus_scale(
    raw_values: pd.Series[float], reference: pd.Series[float] | None = None
) -> pd.Series[float]:
    """Scale to 100 = mean and +10 = one standard deviation, clipped to 40-160.

    Args:
        raw_values: Values to scale.
        reference: Values whose mean and standard deviation define the scale; defaults
            to ``raw_values`` themselves.
    """
    reference = raw_values if reference is None else reference
    mean = reference.mean()
    standard_deviation = reference.std()
    divisor = standard_deviation if standard_deviation else 1
    return (100 + 10 * (raw_values - mean) / divisor).clip(40, 160).round(1)


def aggregate_game_decisions(decisions: pd.DataFrame) -> pd.DataFrame:
    """Per (batter, game): each split's mean decision value as a plus score, plus rates.

    The plus scale is set by the training seasons (``GRADER_LAST_TRAINING_SEASON``).
    """
    games = (
        decisions.groupby(["batter_id", "game_pk"], observed=True)
        .agg(
            game_date=("game_date", "first"),
            season=("season", "first"),
            n_decisions=("dv", "size"),
            dv_all=("dv_all", "mean"),
            dv_ooz=("dv_ooz", "mean"),
            dv_iz=("dv_iz", "mean"),
            dv_2k=("dv_2k", "mean"),
            dv_fb=("dv_fb", "mean"),
            dv_bb=("dv_bb", "mean"),
            dv_os=("dv_os", "mean"),
            dv_take=("dv_take", "mean"),
            swings=("_swing", "sum"),
            ooz_swings=("_ooz_swing", "sum"),
            iz_swings=("_iz_swing", "sum"),
            ooz=("_ooz", "sum"),
            iz=("_iz", "sum"),
        )
        .reset_index()
    )
    games["swing_rate"] = (games["swings"] / games["n_decisions"]).round(4)
    games["chase_rate"] = (games["ooz_swings"] / games["ooz"].replace(0, np.nan)).round(4)
    games["zswing_rate"] = (games["iz_swings"] / games["iz"].replace(0, np.nan)).round(4)
    # the scale is fixed by the training seasons, so a new season never rescales history
    in_training = games["season"] <= GRADER_LAST_TRAINING_SEASON
    for raw_column, score_column in GAME_SCORES.items():
        games[score_column] = to_plus_scale(games[raw_column], games.loc[in_training, raw_column])
    output_columns = [
        "batter_id",
        "game_pk",
        "game_date",
        "season",
        *GAME_SCORES.values(),
        "swing_rate",
        "chase_rate",
        "zswing_rate",
        "n_decisions",
    ]
    return games[output_columns]


def score_game_decisions(decisions: pd.DataFrame) -> pd.DataFrame:
    """Train both run-value models on the training seasons and return the per-game scores."""
    trainable = (
        has_complete_features(decisions)
        & (decisions["season"] <= GRADER_LAST_TRAINING_SEASON).to_numpy()
    )
    swung = decisions["is_swing"].to_numpy()
    swing_model = fit_run_value_model(decisions, trainable & swung)
    take_model = fit_run_value_model(decisions, trainable & ~swung)
    values = decision_values(decisions, swing_model, take_model)
    return aggregate_game_decisions(add_decision_splits(decisions, values))


def build_swing_decision_game(connection: duckdb.DuckDBPyConnection) -> int:
    """Train, score and materialise ``gold.swing_decision_game``; return its row count."""
    started_at = time.time()
    game_scores = score_game_decisions(load_pitch_decisions(connection))
    logger.info("  scored swing decisions (%.1fs)", time.time() - started_at)
    build = TableBuild(
        table="gold.swing_decision_game",
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.pitches",),
        builder=BUILDER_COMMAND,
    )
    connection.register("_decision_game_scores", game_scores)
    try:
        return materialize_table(
            connection,
            build,
            """
            SELECT * REPLACE (CAST(game_date AS DATE) AS game_date,
                              CAST(season AS SMALLINT) AS season)
            FROM _decision_game_scores ORDER BY batter_id, season, game_date, game_pk
            """,
        )
    finally:
        connection.unregister("_decision_game_scores")


# ---------------------------------------------------------------------------
# Rolling form and the lineup aggregate
# ---------------------------------------------------------------------------
def swing_decision_rolling_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """SELECT for ``gold.swing_decision_rolling``: means over each hitter's prior games."""
    return rolling_table_sql(
        "gold.swing_decision_game",
        ["batter_id", "game_pk", "game_date", "season"],
        ROLLING_METRICS,
        ROLLING_WINDOWS,
        round_digits=1,
        counted=counted,
    )


def build_swing_decision_rolling(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``gold.swing_decision_rolling`` and return its row count."""
    build = TableBuild(
        table="gold.swing_decision_rolling",
        layer="gold",
        sources=SOURCES,
        depends_on=("gold.swing_decision_game", "silver.games"),
        builder=f"{BUILDER_COMMAND} --rolling-only",
    )
    return materialize_table(
        connection, build, swing_decision_rolling_sql(counted_condition(connection))
    )


def _slot_weight_case() -> SqlText:
    whens = " ".join(f"WHEN {slot} THEN {weight}" for slot, weight in SLOT_PA_WEIGHTS.items())
    return f"CASE la.batting_order {whens} ELSE {UNKNOWN_SLOT_WEIGHT} END"


def _guarded_weighted_mean(metric: str) -> SqlText:
    """Slot-weighted lineup mean of ``metric``; NULL unless enough hitters carry a value."""
    output_column = "lineup_" + metric.removeprefix("rolling_")
    return (
        f"CASE WHEN count({metric}) >= {MIN_LINEUP_HITTERS} THEN "
        f"round(sum({metric}*w) FILTER (WHERE {metric} IS NOT NULL) "
        f"/ NULLIF(sum(w) FILTER (WHERE {metric} IS NOT NULL), 0), 1) END AS {output_column}"
    )


def swing_decision_lineup_sql() -> SqlText:
    """SELECT for ``gold.swing_decision_lineup``: batting-order-weighted lineup scores.

    The posted lineup is LEFT JOINed to the rolling table so every side yields a row even
    when no hitter has a rolling value — a missing *value*, not a missing *row*. The
    hitter floor is counted per metric because coverage differs between windows (a
    season-to-date value exists earlier than a 45-game one). The lineup is known before
    first pitch and the hitter stats are lag-1, so the aggregate is leakage-safe.
    """
    metric_columns = ", ".join(f"r.{metric}" for metric in LINEUP_METRICS)
    weighted_means = ",\n               ".join(
        _guarded_weighted_mean(metric) for metric in LINEUP_METRICS
    )
    return f"""
        WITH j AS (
            -- carry only la.season: an unmatched hitter's r.season would be NULL
            SELECT la.game_pk, la.is_home, la.season AS season, {_slot_weight_case()} AS w,
                   r.batter_id, {metric_columns}
            FROM silver.lineup_actual la
            LEFT JOIN gold.swing_decision_rolling r
              ON r.batter_id = la.mlbam_id AND r.game_pk = la.game_pk
        )
        SELECT game_pk, is_home, CAST(any_value(season) AS SMALLINT) AS season,
               count(batter_id) AS n_hitters,
               {weighted_means}
        FROM j GROUP BY game_pk, is_home
        ORDER BY game_pk, is_home
    """


def build_swing_decision_lineup(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``gold.swing_decision_lineup`` and return its row count."""
    build = TableBuild(
        table="gold.swing_decision_lineup",
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.lineup_actual", "gold.swing_decision_rolling"),
        builder=f"{BUILDER_COMMAND} --rolling-only",
    )
    return materialize_table(connection, build, swing_decision_lineup_sql())


# ---------------------------------------------------------------------------
# Data quality and benchmark
# ---------------------------------------------------------------------------
class SwingDecisionQualityReport(BaseModel):
    """Leakage and sanity checks on the Swing Decision+ tables."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    game_rows: int
    rolling_rows: int
    lineup_rows: int
    batters: int
    duplicate_game_rows: int
    duplicate_rolling_rows: int
    first_game_with_rolling_value: int
    """A hitter's first career game must have NULL rolling values."""
    season_reset_broken: int
    """First game of a later season must have NULL season-to-date but a career value."""
    mean_decision_quality_plus: float | None
    games_with_both_lineup_sides: int
    games_without_two_lineup_sides: int
    thin_lineups_with_value: int
    """Lineups below :data:`MIN_LINEUP_HITTERS` hitters that still carry a value."""
    lineups_below_hitter_floor: int


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_game_rows",
    "duplicate_rolling_rows",
    "first_game_with_rolling_value",
    "season_reset_broken",
    "games_without_two_lineup_sides",
    "thin_lineups_with_value",
)


class SwingDecisionBenchmark(BaseModel):
    """Does Decision Quality+ track hitter quality, and how much of it is new vs wOBA?"""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    decision_vs_woba: float | None
    decision_vs_xwoba: float | None
    decision_vs_strikeout_rate: float | None
    decision_vs_walk_rate: float | None
    decision_share_orthogonal_to_woba_pct: float | None
    """``100 * (1 - r^2)`` with wOBA: the share of the score's variance wOBA misses."""
    chase_plus_vs_chase_rate: float | None


def quality_report(connection: duckdb.DuckDBPyConnection) -> SwingDecisionQualityReport:
    """Compute :class:`SwingDecisionQualityReport` (read-only)."""
    mean_score = fetch_optional_float(
        connection, "SELECT avg(decision_quality_plus) FROM gold.swing_decision_game"
    )
    lineup_games = "SELECT game_pk FROM gold.swing_decision_lineup GROUP BY 1"
    thin_lineups = (
        f"SELECT count(*) FROM gold.swing_decision_lineup WHERE n_hitters < {MIN_LINEUP_HITTERS}"
    )
    return SwingDecisionQualityReport(
        game_rows=fetch_count(connection, "SELECT count(*) FROM gold.swing_decision_game"),
        rolling_rows=fetch_count(connection, "SELECT count(*) FROM gold.swing_decision_rolling"),
        lineup_rows=fetch_count(connection, "SELECT count(*) FROM gold.swing_decision_lineup"),
        batters=fetch_count(
            connection, "SELECT count(DISTINCT batter_id) FROM gold.swing_decision_game"
        ),
        duplicate_game_rows=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT batter_id, game_pk "
            "FROM gold.swing_decision_game GROUP BY 1,2 HAVING count(*)>1)",
        ),
        duplicate_rolling_rows=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT batter_id, game_pk "
            "FROM gold.swing_decision_rolling GROUP BY 1,2 HAVING count(*)>1)",
        ),
        first_game_with_rolling_value=fetch_count(
            connection,
            f"""
            SELECT count(*) FROM (
                SELECT rolling_decision_quality_plus_career, row_number() OVER (
                    PARTITION BY batter_id ORDER BY season, game_start, game_pk) rn
                FROM {game_start_source_sql("gold.swing_decision_rolling")} AS games
            ) WHERE rn=1 AND rolling_decision_quality_plus_career IS NOT NULL""",
        ),
        season_reset_broken=fetch_count(
            connection,
            f"""
            SELECT count(*) FROM (
                SELECT rolling_decision_quality_plus_season s,
                       rolling_decision_quality_plus_career c,
                       row_number() OVER (PARTITION BY batter_id, season
                           ORDER BY game_start, game_pk) rn_s,
                       count(*) FILTER (WHERE counted) OVER (
                           PARTITION BY batter_id ORDER BY season, game_start, game_pk
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS earlier_counted
                FROM {game_start_source_sql("gold.swing_decision_rolling", counted_condition(connection))}
                     AS games
            ) WHERE rn_s=1 AND (s IS NOT NULL OR (c IS NULL AND earlier_counted > 0))""",
        ),
        mean_decision_quality_plus=None if mean_score is None else round(mean_score, 1),
        games_with_both_lineup_sides=fetch_count(
            connection, f"SELECT count(*) FROM ({lineup_games} HAVING count(*)=2)"
        ),
        games_without_two_lineup_sides=fetch_count(
            connection, f"SELECT count(*) FROM ({lineup_games} HAVING count(*)<>2)"
        ),
        thin_lineups_with_value=fetch_count(
            connection, f"{thin_lineups} AND lineup_decision_quality_plus_season IS NOT NULL"
        ),
        lineups_below_hitter_floor=fetch_count(connection, thin_lineups),
    )


def _correlation_with_batter_stat(
    connection: duckdb.DuckDBPyConnection, rolling_column: str, stat_column: str
) -> float | None:
    value = fetch_optional_float(
        connection,
        f"""
        SELECT corr(r.{rolling_column}, p.{stat_column}) FROM gold.swing_decision_rolling r
        JOIN gold.batter_game_stats p ON r.batter_id=p.mlbam_id AND r.game_pk=p.game_pk
        WHERE r.{rolling_column} IS NOT NULL AND p.{stat_column} IS NOT NULL""",
    )
    return None if value is None else round(value, 3)


def benchmark(connection: duckdb.DuckDBPyConnection) -> SwingDecisionBenchmark:
    """Compute :class:`SwingDecisionBenchmark` (read-only)."""
    season_score = "rolling_decision_quality_plus_season"
    with_woba = _correlation_with_batter_stat(connection, season_score, "woba_std")
    chase_correlation = fetch_optional_float(
        connection,
        """
        SELECT corr(rolling_chase_decision_plus_season, chase_rate)
        FROM gold.swing_decision_rolling r
        JOIN gold.swing_decision_game g USING (batter_id, game_pk)
        WHERE rolling_chase_decision_plus_season IS NOT NULL""",
    )
    return SwingDecisionBenchmark(
        decision_vs_woba=with_woba,
        decision_vs_xwoba=_correlation_with_batter_stat(connection, season_score, "xwoba_std"),
        decision_vs_strikeout_rate=_correlation_with_batter_stat(
            connection, season_score, "k_pct_std"
        ),
        decision_vs_walk_rate=_correlation_with_batter_stat(connection, season_score, "bb_pct_std"),
        decision_share_orthogonal_to_woba_pct=(
            None if with_woba is None else round(100 * (1 - with_woba**2), 1)
        ),
        chase_plus_vs_chase_rate=None if chase_correlation is None else round(chase_correlation, 3),
    )


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------
def build(rolling_only: bool = False) -> None:
    """Build the Swing Decision+ tables and enforce their data-quality gates."""
    with connect() as connection:
        logger.info("Swing Decision+ (decision quality)")
        if not rolling_only:
            build_swing_decision_game(connection)
        build_swing_decision_rolling(connection)
        build_swing_decision_lineup(connection)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        rules = [
            *zero_rules(report, QUALITY_ZERO_CHECKS),
            range_rule("mean_decision_quality_plus", report.mean_decision_quality_plus, 95, 105),
        ]
        enforce_quality_rules(connection, "gold.swing_decision_game", rules)
        logger.info("  benchmark: %s", benchmark(connection).model_dump())


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build Swing Decision+ tables")
    parser.add_argument(
        "--rolling-only",
        action="store_true",
        help="rebuild the rolling and lineup tables without retraining the models",
    )
    parser.add_argument("--check", action="store_true", help="data-quality report, no writes")
    parser.add_argument(
        "--benchmark", action="store_true", help="correlations with hitter metrics, no writes"
    )
    arguments = parser.parse_args(argv)
    if arguments.check or arguments.benchmark:
        with connect(read_only=True) as connection:
            if arguments.check:
                print("dq:", quality_report(connection).model_dump())
            if arguments.benchmark:
                print("benchmark:", benchmark(connection).model_dump())
        return 0
    build(rolling_only=arguments.rolling_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
