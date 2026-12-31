"""Pitch tunneling — how well a starter disguises his pitch types until late in flight.

Tunneling rewards pitches that look identical out of the hand and at the hitter's
decision point, then diverge late. The scores are built from the Statcast 9-parameter
trajectory fit, entirely in DuckDB, in three steps:

1. **Reconstruct trajectories.** Statcast gives each pitch a constant-acceleration fit
   (velocity ``vx0/vy0/vz0`` and acceleration ``ax/ay/az`` referenced at y = 50 ft, except
   in 2016, where they are referenced at the release point ``release_pos_y``).
   The pitch's position is solved in closed form (the Alan Nathan / Baseball Prospectus
   method) at the **commit point**, 23.8 ft from the plate, where the hitter must decide.
2. **Compare average pitch shapes.** Per (pitcher, game, pitch type) the trajectory is
   averaged, and the game's primary fastball is paired with every other pitch type:

   * ``release_dist`` — separation of release points (small = no early tell)
   * ``commit_dist``  — separation at the commit point (small = well tunneled)
   * ``late_break``   — extra separation gained between commit point and plate

   A pair's quality is ``late_break / (release_dist + commit_dist)``. This average-shape
   formulation is stable and usage-robust, unlike pitch-to-pitch sequence versions.
3. **Scale and roll.** Qualities are z-scaled to 0–100 (50 = league average), weighted by
   usage into overall scores, split into named fastball pairings, and rolled over each
   starter's previous 3/5/10 starts, season to date and career.

   The scale is frozen like the pitch graders: the league mean and standard deviation,
   and the percentile ranks, come from the starts of seasons up to
   ``GRADER_LAST_TRAINING_SEASON``, so a newly ingested season never rescales history.

``gold.pitch_tunnel_game``     one row per (starter, game started).
``gold.pitch_tunnel_rolling``  the tunneling form a starter brings into each start (lag 1).

The scores are physics descriptors that never see the win label; the leakage boundary
for the model is the lag-1 rolling table.

CLI
---
    python -m src.pitch_metrics.pitch_tunnel                 # build both tables
    python -m src.pitch_metrics.pitch_tunnel --rolling-only  # rebuild only the rolling table
    python -m src.pitch_metrics.pitch_tunnel --check         # data-quality report, no writes
    python -m src.pitch_metrics.pitch_tunnel --benchmark     # correlations with other skill metrics
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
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
from src.statcast.pitch_trajectory import (
    REFERENCE_PLANE_FT,
    flight_time_sql,
    plate_at_front_sql,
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

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/pitch_metrics/pitch_tunnel.py",
    "src/core/lightgbm_params.py",
    "src/statcast/pitch_trajectory.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.pitch_metrics.pitch_tunnel"

# --- trajectory physics -----------------------------------------------------
COMMIT_POINT_FT: Final[float] = 23.8
"""Hitter's commit ("tunnel") point, ~170 ms of flight left (Baseball Prospectus)."""
FIT_AT_RELEASE_SEASON: Final[int] = 2016
"""Season whose ``vx0/vy0/vz0`` are referenced at ``release_pos_y`` (54.5 ft), not at 50 ft.

Each pitch's own fit shows it: from the release point the 2016 fit reaches the stored plate
location to a median 0.0035 ft (all pitches within 0.05 ft) and ``release_speed`` equals the
length of ``v0``; referenced at 50 ft almost none does. 2017 onward is the reverse.
"""
MINIMUM_PAIR_PITCHES: Final[int] = 3
"""Pitches of a type needed in a game before it can form a pair."""
SEPARATION_FLOOR_FT: Final[float] = 0.10
"""Added to the release + commit separation so near-identical shapes cannot divide by ~0."""

# --- pitch-type roles -------------------------------------------------------
PRIMARY_FASTBALL_TYPES: Final[tuple[str, ...]] = ("FF", "SI", "FC")
"""Candidates for the game's primary (anchor) fastball."""
SECONDARY_PITCH_GROUPS: Final[dict[str, str]] = {
    "SL": "slider",
    "ST": "slider",
    "SV": "slider",
    "CH": "change",
    "CU": "curve",
    "KC": "curve",
    "FS": "splitter",
}
"""Secondary pitch type -> named fastball-pairing group."""

SCALED_SCORES: Final[dict[str, str]] = {
    "overall_raw": "overall_tunnel_score",
    "weighted_raw": "weighted_tunnel_score",
    "slider_raw": "fb_slider_tunnel",
    "change_raw": "fb_change_tunnel",
    "curve_raw": "fb_curve_tunnel",
    "splitter_raw": "fb_splitter_tunnel",
    "relsim_raw": "release_similarity",
    "trajsim_raw": "trajectory_similarity",
    "latebreak_raw": "late_break_score",
    "best_raw": "best_tunnel_score",
    "worst_raw": "worst_tunnel_score",
}
"""Raw per-game metric -> published 0–100 score (every raw metric is higher = better)."""

PERCENTILE_SCORES: Final[dict[str, str]] = {
    "overall_raw": "overall_tunnel_pctl",
    "weighted_raw": "weighted_tunnel_pctl",
}
"""Raw per-game metric -> published percentile among the reference seasons' starts."""

ROLLING_METRICS: Final[list[str]] = [
    "overall_tunnel_score",
    "weighted_tunnel_score",
    "fb_slider_tunnel",
    "fb_change_tunnel",
    "fb_curve_tunnel",
    "fb_splitter_tunnel",
    "release_similarity",
    "trajectory_similarity",
    "late_break_score",
]
"""Scores rolled into per-start form."""

ROLLING_WINDOWS: Final[RollingWindowSpec] = RollingWindowSpec(
    entity_column="pitcher_id", window_sizes=(3, 5, 10)
)


# ---------------------------------------------------------------------------
# Trajectory SQL
# ---------------------------------------------------------------------------
def _displacement_sql(alias: str, axis: str, flight_time: SqlText) -> SqlText:
    """``v·t + a·t²/2`` along ``axis`` (``x`` or ``z``) for a constant-acceleration flight."""
    return f"{alias}.v{axis}0*({flight_time}) + 0.5*{alias}.a{axis}*({flight_time})*({flight_time})"


def position_at_commit_point_sql(
    alias: str, season_column: str = "season"
) -> tuple[SqlText, SqlText]:
    """``(x, z)`` SQL expressions at the commit point for a pitch or averaged shape ``alias``.

    Where the fit is referenced at 50 ft, the position there is recovered by solving backward
    from the measured release point, then projected forward to the commit point. In
    :data:`FIT_AT_RELEASE_SEASON` the fit starts at the release point, so it is projected
    forward from there. ``season_column`` names the column of ``alias`` holding the season.
    """
    time_to_release = flight_time_sql(alias, f"{alias}.ry")
    time_to_commit = flight_time_sql(alias, COMMIT_POINT_FT)
    # flight_time_sql starts at 50 ft: shift the target plane to start at the release point
    time_from_release = flight_time_sql(
        alias, f"{COMMIT_POINT_FT} + {REFERENCE_PLANE_FT} - {alias}.ry"
    )

    def position(axis: str) -> SqlText:
        release = f"{alias}.r{axis}"
        # Written without extra parentheses around the forward displacement on purpose: the
        # left-to-right evaluation order reproduces the published values bit for bit.
        at_reference = f"({release} - ({_displacement_sql(alias, axis, time_to_release)}))"
        from_reference = f"({at_reference} + {_displacement_sql(alias, axis, time_to_commit)})"
        from_release = f"({release} + {_displacement_sql(alias, axis, time_from_release)})"
        return (
            f"(CASE WHEN {alias}.{season_column} = {FIT_AT_RELEASE_SEASON} "
            f"THEN {from_release} ELSE {from_reference} END)"
        )

    return position("x"), position("z")


def pitch_shapes_cte() -> SqlText:
    """CTEs ``raw_shape`` and ``shape``: averaged trajectory per (pitcher, game, pitch type).

    ``shape`` adds the reconstructed commit-point position ``xc``/``zc``. The plate position
    is taken at the front of the plate in every season (Statcast measures it at the middle
    from 2026), so the late break between commit point and plate keeps one length.
    """
    commit_x, commit_z = position_at_commit_point_sql("s")
    return f"""
        raw_shape AS (
            SELECT pitcher, game_pk, game_year AS season, pitch_type,
                   count(*) AS n,
                   avg(release_pos_x) AS rx, avg(release_pos_y) AS ry, avg(release_pos_z) AS rz,
                   avg(vx0) AS vx0, avg(vy0) AS vy0, avg(vz0) AS vz0,
                   avg(ax)  AS ax,  avg(ay)  AS ay,  avg(az)  AS az,
                   avg({plate_at_front_sql("p", "x")}) AS plate_x,
                   avg({plate_at_front_sql("p", "z")}) AS plate_z
            FROM silver.pitches p
            WHERE pitch_type IS NOT NULL AND vy0 IS NOT NULL AND ay IS NOT NULL
              AND release_pos_x IS NOT NULL AND plate_x IS NOT NULL
            GROUP BY pitcher, game_pk, game_year, pitch_type
        ),
        shape AS (
            SELECT s.*, {commit_x} AS xc, {commit_z} AS zc
            FROM raw_shape s
        )
    """


# ---------------------------------------------------------------------------
# gold.pitch_tunnel_game
# ---------------------------------------------------------------------------
def _fastball_preference_sql() -> SqlText:
    """Rank of a primary fastball type in :data:`PRIMARY_FASTBALL_TYPES` (1 = preferred).

    Breaks ties between equally used fastballs deterministically. Without it the anchor
    (and therefore every pair score of the start) depended on DuckDB's row order.
    """
    whens = " ".join(
        f"WHEN '{pitch_type}' THEN {rank}"
        for rank, pitch_type in enumerate(PRIMARY_FASTBALL_TYPES, start=1)
    )
    return f"CASE pitch_type {whens} END"


def _pitch_group_case() -> SqlText:
    branches = " ".join(
        f"WHEN '{pitch_type}' THEN '{group}'"
        for pitch_type, group in SECONDARY_PITCH_GROUPS.items()
    )
    return f"CASE p.sec_type {branches} ELSE 'other' END"


def _scaled_score_columns() -> tuple[SqlText, SqlText]:
    """``(reference statistics select list, scaled 0–100 score select list)``.

    The statistics (mean, sd and non-null count of every raw metric) are taken over the
    ``reference`` starts.
    """
    statistics = ", ".join(
        f"avg({raw}) AS {raw}_m, stddev_samp({raw}) AS {raw}_s, count({raw}) AS {raw}_n"
        for raw in SCALED_SCORES
    )
    scaled = ",\n            ".join(
        f"round(LEAST(100, GREATEST(0, 50 + 15*({raw} - st.{raw}_m)/NULLIF(st.{raw}_s,0))), 1) AS {score}"
        for raw, score in SCALED_SCORES.items()
    )
    return statistics, scaled


def _reference_rank_ctes() -> SqlText:
    """Per percentile metric, each distinct reference value with the reference starts at or below it."""
    return ",\n        ".join(
        f"""{raw}_rank AS (
            SELECT {raw} AS raw, max(rn) AS at_or_below FROM (
                SELECT {raw}, row_number() OVER (ORDER BY {raw}) AS rn
                FROM reference WHERE {raw} IS NOT NULL
            ) GROUP BY {raw}
        )"""
        for raw in PERCENTILE_SCORES
    )


def _reference_percentile_columns() -> tuple[SqlText, SqlText]:
    """``(ASOF joins, percentile select list)`` placing each start among the reference starts.

    A start's percentile is the share of reference starts strictly below it, over
    ``n - 1``: exactly ``percent_rank`` for the reference starts themselves, capped at
    100 for a later start beyond the reference maximum.
    """
    joins = "\n        ".join(
        f"ASOF LEFT JOIN {raw}_rank ON j.{raw} > {raw}_rank.raw" for raw in PERCENTILE_SCORES
    )
    percentiles = ",\n            ".join(
        f"CASE WHEN j.{raw} IS NOT NULL THEN round(100*LEAST(1.0, "
        f"coalesce({raw}_rank.at_or_below, 0) / GREATEST(st.{raw}_n - 1, 1)), 1) END AS {pctl}"
        for raw, pctl in PERCENTILE_SCORES.items()
    )
    return joins, percentiles


def pitch_tunnel_game_sql() -> SqlText:
    """SELECT for ``gold.pitch_tunnel_game``: per-start scaled tunneling scores.

    Scores and percentiles are placed against the ``reference`` starts (seasons up to
    ``GRADER_LAST_TRAINING_SEASON``), so later seasons never move an earlier start's values.
    """
    statistics, scaled_scores = _scaled_score_columns()
    percentile_joins, percentiles = _reference_percentile_columns()
    return f"""
        WITH {pitch_shapes_cte()},
        anchor AS (   -- the game's primary fastball: most thrown, ties by declared preference
            SELECT pitcher, game_pk, pitch_type AS anchor_type FROM (
                SELECT pitcher, game_pk, pitch_type,
                       row_number() OVER (
                           PARTITION BY pitcher, game_pk ORDER BY n DESC, {_fastball_preference_sql()}
                       ) rn
                FROM shape WHERE pitch_type IN {sql_in_list(PRIMARY_FASTBALL_TYPES)}
            ) WHERE rn = 1
        ),
        pairs AS (   -- primary fastball vs each other pitch type
            SELECT a.pitcher, a.game_pk, a.season,
                   b.pitch_type AS sec_type, (a.n + b.n) AS w,
                   sqrt((a.rx-b.rx)*(a.rx-b.rx) + (a.rz-b.rz)*(a.rz-b.rz)) AS release_dist,
                   sqrt((a.xc-b.xc)*(a.xc-b.xc) + (a.zc-b.zc)*(a.zc-b.zc)) AS commit_dist,
                   sqrt((a.plate_x-b.plate_x)*(a.plate_x-b.plate_x)
                        + (a.plate_z-b.plate_z)*(a.plate_z-b.plate_z)) AS plate_dist
            FROM shape a
            JOIN anchor an ON a.pitcher=an.pitcher AND a.game_pk=an.game_pk
                          AND a.pitch_type=an.anchor_type
            JOIN shape b  ON b.pitcher=a.pitcher AND b.game_pk=a.game_pk
                          AND b.pitch_type <> a.pitch_type
            WHERE a.n >= {MINIMUM_PAIR_PITCHES} AND b.n >= {MINIMUM_PAIR_PITCHES}
        ),
        pair_scored AS (
            SELECT p.*,
                   (plate_dist - commit_dist) AS late_break,
                   (plate_dist - commit_dist) / (release_dist + commit_dist + {SEPARATION_FLOOR_FT}) AS ratio,
                   {_pitch_group_case()} AS grp
            FROM pairs p
        ),
        per_game AS (
            SELECT pitcher AS pitcher_id, game_pk,
                   avg(ratio)                          AS overall_raw,
                   sum(ratio*w) / NULLIF(sum(w),0)     AS weighted_raw,
                   avg(ratio) FILTER (WHERE grp='slider')   AS slider_raw,
                   avg(ratio) FILTER (WHERE grp='change')   AS change_raw,
                   avg(ratio) FILTER (WHERE grp='curve')    AS curve_raw,
                   avg(ratio) FILTER (WHERE grp='splitter') AS splitter_raw,
                   -avg(release_dist)                  AS relsim_raw,   -- higher = more similar
                   -avg(commit_dist)                   AS trajsim_raw,  -- higher = more tunneled
                   avg(late_break)                     AS latebreak_raw,
                   max(ratio)                          AS best_raw,
                   min(ratio)                          AS worst_raw,
                   first(sec_type ORDER BY ratio DESC, sec_type)
                       FILTER (WHERE ratio IS NOT NULL) AS best_pair,
                   first(sec_type ORDER BY ratio ASC, sec_type)
                       FILTER (WHERE ratio IS NOT NULL) AS worst_pair,
                   count(*)                            AS n_pairs
            FROM pair_scored GROUP BY pitcher, game_pk
        ),
        totals AS (SELECT pitcher, game_pk, sum(n) AS n_pitches FROM shape GROUP BY 1,2),
        starts AS ({starting_pitchers_sql()}),
        joined AS (
            SELECT s.pitcher_id, s.game_pk, CAST(s.game_date AS DATE) AS game_date,
                   s.season, s.is_home, pg.*, t.n_pitches
            FROM starts s
            JOIN per_game pg ON pg.pitcher_id = s.pitcher_id AND pg.game_pk = s.game_pk
            JOIN totals t   ON t.pitcher = s.pitcher_id AND t.game_pk = s.game_pk
        ),
        reference AS (SELECT * FROM joined WHERE season <= {GRADER_LAST_TRAINING_SEASON}),
        st AS (SELECT {statistics} FROM reference),
        {_reference_rank_ctes()}
        SELECT j.pitcher_id, j.game_pk, j.game_date, j.season, j.is_home,
            {scaled_scores},
            j.best_pair, j.worst_pair, j.n_pairs, j.n_pitches,
            {percentiles}
        FROM joined j CROSS JOIN st
        {percentile_joins}
        ORDER BY j.pitcher_id, j.season, j.game_date, j.game_pk
    """


def build_pitch_tunnel_game(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``gold.pitch_tunnel_game`` and return its row count."""
    build = TableBuild(
        table="gold.pitch_tunnel_game",
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.pitches", "silver.game_boxscore", "silver.games"),
        builder=BUILDER_COMMAND,
    )
    return materialize_table(connection, build, pitch_tunnel_game_sql())


def pitch_tunnel_rolling_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """SELECT for ``gold.pitch_tunnel_rolling``: rolling means over each starter's prior starts."""
    return rolling_table_sql(
        "gold.pitch_tunnel_game",
        ["pitcher_id", "game_pk", "game_date", "season", "is_home"],
        ROLLING_METRICS,
        ROLLING_WINDOWS,
        round_digits=1,
        counted=counted,
    )


def build_pitch_tunnel_rolling(connection: duckdb.DuckDBPyConnection) -> int:
    """Materialise ``gold.pitch_tunnel_rolling`` and return its row count."""
    build = TableBuild(
        table="gold.pitch_tunnel_rolling",
        layer="gold",
        sources=SOURCES,
        depends_on=("gold.pitch_tunnel_game", "silver.games"),
        builder=f"{BUILDER_COMMAND} --rolling-only",
    )
    return materialize_table(
        connection, build, pitch_tunnel_rolling_sql(counted_condition(connection))
    )


# ---------------------------------------------------------------------------
# Data quality and benchmark
# ---------------------------------------------------------------------------
class TunnelQualityReport(BaseModel):
    """Leakage and sanity checks on the tunneling tables."""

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
    mean_overall_score: float | None
    score_out_of_range: int


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_game_rows",
    "duplicate_rolling_rows",
    "first_start_with_rolling_value",
    "season_reset_broken",
    "score_out_of_range",
)


class TunnelBenchmark(BaseModel):
    """Correlation of season-to-date tunneling with independently built skill metrics."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    overall_vs_csw: float | None
    overall_vs_strikeout_rate: float | None
    overall_vs_xwoba_allowed: float | None
    weighted_vs_csw: float | None
    weighted_vs_xwoba_allowed: float | None
    overall_vs_stuff_plus: float | None
    overall_vs_location_plus: float | None


def quality_report(connection: duckdb.DuckDBPyConnection) -> TunnelQualityReport:
    """Compute :class:`TunnelQualityReport` (read-only)."""
    mean_overall = fetch_optional_float(
        connection, "SELECT avg(overall_tunnel_score) FROM gold.pitch_tunnel_game"
    )
    return TunnelQualityReport(
        game_rows=fetch_count(connection, "SELECT count(*) FROM gold.pitch_tunnel_game"),
        rolling_rows=fetch_count(connection, "SELECT count(*) FROM gold.pitch_tunnel_rolling"),
        pitchers=fetch_count(
            connection, "SELECT count(DISTINCT pitcher_id) FROM gold.pitch_tunnel_game"
        ),
        duplicate_game_rows=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT pitcher_id, game_pk "
            "FROM gold.pitch_tunnel_game GROUP BY 1,2 HAVING count(*)>1)",
        ),
        duplicate_rolling_rows=fetch_count(
            connection,
            "SELECT count(*) FROM (SELECT pitcher_id, game_pk "
            "FROM gold.pitch_tunnel_rolling GROUP BY 1,2 HAVING count(*)>1)",
        ),
        first_start_with_rolling_value=fetch_count(
            connection,
            """
            SELECT count(*) FROM (
                SELECT rolling_overall_tunnel_score_career, row_number() OVER (
                    PARTITION BY pitcher_id ORDER BY season, game_date, game_pk) rn
                FROM gold.pitch_tunnel_rolling
            ) WHERE rn=1 AND rolling_overall_tunnel_score_career IS NOT NULL""",
        ),
        # a career value is due once an earlier start counts (one finished later does not)
        season_reset_broken=fetch_count(
            connection,
            f"""
            SELECT count(*) FROM (
                SELECT rolling_overall_tunnel_score_season AS s,
                       rolling_overall_tunnel_score_career  AS c,
                       row_number() OVER (PARTITION BY pitcher_id, season ORDER BY game_date, game_pk) rn_s,
                       count(*) FILTER (WHERE counted) OVER (
                           PARTITION BY pitcher_id ORDER BY season, game_date, game_pk
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS earlier_counted
                FROM (SELECT *, {counted_condition(connection)} AS counted FROM gold.pitch_tunnel_rolling)
            ) WHERE rn_s=1 AND (s IS NOT NULL OR (c IS NULL AND earlier_counted > 0))""",
        ),
        mean_overall_score=None if mean_overall is None else round(mean_overall, 1),
        score_out_of_range=fetch_count(
            connection,
            "SELECT count(*) FROM gold.pitch_tunnel_game "
            "WHERE overall_tunnel_score < 0 OR overall_tunnel_score > 100",
        ),
    )


def _rolling_correlation(
    connection: duckdb.DuckDBPyConnection,
    rolling_column: str,
    other_table: str,
    other_column: str,
    other_pitcher_column: str = "mlbam_id",
) -> float | None:
    value = fetch_optional_float(
        connection,
        f"""
        SELECT corr(r.{rolling_column}, p.{other_column})
        FROM gold.pitch_tunnel_rolling r JOIN {other_table} p
          ON r.pitcher_id = p.{other_pitcher_column} AND r.game_pk = p.game_pk
        WHERE r.{rolling_column} IS NOT NULL AND p.{other_column} IS NOT NULL""",
    )
    return None if value is None else round(value, 3)


def benchmark(connection: duckdb.DuckDBPyConnection) -> TunnelBenchmark:
    """Compute :class:`TunnelBenchmark` (read-only)."""
    overall, weighted = (
        "rolling_overall_tunnel_score_season",
        "rolling_weighted_tunnel_score_season",
    )
    pitcher_stats, plus_metrics = "gold.pitcher_game_stats", "gold.pitcher_rolling_plus_metrics"
    return TunnelBenchmark(
        overall_vs_csw=_rolling_correlation(connection, overall, pitcher_stats, "csw_pct_std"),
        overall_vs_strikeout_rate=_rolling_correlation(
            connection, overall, pitcher_stats, "k_pct_std"
        ),
        overall_vs_xwoba_allowed=_rolling_correlation(
            connection, overall, pitcher_stats, "xwoba_allowed_std"
        ),
        weighted_vs_csw=_rolling_correlation(connection, weighted, pitcher_stats, "csw_pct_std"),
        weighted_vs_xwoba_allowed=_rolling_correlation(
            connection, weighted, pitcher_stats, "xwoba_allowed_std"
        ),
        overall_vs_stuff_plus=_rolling_correlation(
            connection, overall, plus_metrics, "rolling_stuff_plus_season", "pitcher_id"
        ),
        overall_vs_location_plus=_rolling_correlation(
            connection, overall, plus_metrics, "rolling_location_plus_season", "pitcher_id"
        ),
    )


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------
def build(rolling_only: bool = False) -> None:
    """Build the tunneling tables and enforce their data-quality gates."""
    with connect() as connection:
        logger.info("Pitch tunneling")
        if not rolling_only:
            build_pitch_tunnel_game(connection)
        build_pitch_tunnel_rolling(connection)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        rules = [
            *zero_rules(report, QUALITY_ZERO_CHECKS),
            range_rule("mean_overall_score", report.mean_overall_score, 45, 55),
        ]
        enforce_quality_rules(connection, "gold.pitch_tunnel_game", rules)
        logger.info("  benchmark: %s", benchmark(connection).model_dump())


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build pitch-tunneling tables")
    parser.add_argument(
        "--rolling-only", action="store_true", help="rebuild only gold.pitch_tunnel_rolling"
    )
    parser.add_argument("--check", action="store_true", help="data-quality report, no writes")
    parser.add_argument(
        "--benchmark", action="store_true", help="correlations with skill metrics, no writes"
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
