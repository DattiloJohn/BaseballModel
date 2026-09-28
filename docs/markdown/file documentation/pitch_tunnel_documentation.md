# `src.pitch_tunnel`

## Purpose

Pitch tunneling — how well a starter disguises his pitch types until late in flight.

Tunneling rewards pitches that look identical out of the hand and at the hitter's
decision point, then diverge late. The scores are built from the Statcast 9-parameter
trajectory fit, entirely in DuckDB, in three steps:

1. **Reconstruct trajectories.** Statcast gives each pitch a constant-acceleration fit
   (velocity ``vx0/vy0/vz0`` and acceleration ``ax/ay/az`` referenced at y = 50 ft).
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
    python -m src.pitch_tunnel                 # build both tables
    python -m src.pitch_tunnel --rolling-only  # rebuild only the rolling table
    python -m src.pitch_tunnel --check         # data-quality report, no writes
    python -m src.pitch_tunnel --benchmark     # correlations with other skill metrics

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/pitch_tunnel.py', 'src/lightgbm_params.py', 'src/pitch_trajectory.py', 'src/sql_helpers.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.pitch_tunnel'
```

### `COMMIT_POINT_FT`

```python
COMMIT_POINT_FT: Final[float] = 23.8
```

Hitter's commit ("tunnel") point, ~170 ms of flight left (Baseball Prospectus).

### `MINIMUM_PAIR_PITCHES`

```python
MINIMUM_PAIR_PITCHES: Final[int] = 3
```

Pitches of a type needed in a game before it can form a pair.

### `SEPARATION_FLOOR_FT`

```python
SEPARATION_FLOOR_FT: Final[float] = 0.1
```

Added to the release + commit separation so near-identical shapes cannot divide by ~0.

### `PRIMARY_FASTBALL_TYPES`

```python
PRIMARY_FASTBALL_TYPES: Final[tuple[str, ...]] = ('FF', 'SI', 'FC')
```

Candidates for the game's primary (anchor) fastball.

### `SECONDARY_PITCH_GROUPS`

```python
SECONDARY_PITCH_GROUPS: Final[dict[str, str]] = {'SL': 'slider', 'ST': 'slider', 'SV': 'slider', 'CH': 'change', 'CU': 'curve', 'KC': 'curve', 'FS': 'splitter'}
```

Secondary pitch type -> named fastball-pairing group.

### `SCALED_SCORES`

```python
SCALED_SCORES: Final[dict[str, str]] = {'overall_raw': 'overall_tunnel_score', 'weighted_raw': 'weighted_tunnel_score', 'slider_raw': 'fb_slider_tunnel', 'change_raw': 'fb_change_tunnel', 'curve_raw': 'fb_curve_tunnel', 'splitter_raw': 'fb_splitter_tunnel', 'relsim_raw': 'release_similarity', 'trajsim_raw': 'trajectory_similarity', 'latebreak_raw': 'late_break_score', 'best_raw': 'best_tunnel_score', 'worst_raw': 'worst_tunnel_score'}
```

Raw per-game metric -> published 0–100 score (every raw metric is higher = better).

### `PERCENTILE_SCORES`

```python
PERCENTILE_SCORES: Final[dict[str, str]] = {'overall_raw': 'overall_tunnel_pctl', 'weighted_raw': 'weighted_tunnel_pctl'}
```

Raw per-game metric -> published percentile among the reference seasons' starts.

### `ROLLING_METRICS`

```python
ROLLING_METRICS: Final[list[str]] = ['overall_tunnel_score', 'weighted_tunnel_score', 'fb_slider_tunnel', 'fb_change_tunnel', 'fb_curve_tunnel', 'fb_splitter_tunnel', 'release_similarity', 'trajectory_similarity', 'late_break_score']
```

Scores rolled into per-start form.

### `ROLLING_WINDOWS`

```python
ROLLING_WINDOWS: Final[RollingWindowSpec] = RollingWindowSpec(entity_column='pitcher_id', window_sizes=(3, 5, 10))
```

### `QUALITY_ZERO_CHECKS`

```python
QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = ('duplicate_game_rows', 'duplicate_rolling_rows', 'first_start_with_rolling_value', 'season_reset_broken', 'score_out_of_range')
```

## Classes

### `TunnelQualityReport`

Leakage and sanity checks on the tunneling tables.

*Bases:* `BaseModel`

**Fields:**

- `game_rows: int`
- `rolling_rows: int`
- `pitchers: int`
- `duplicate_game_rows: int`
- `duplicate_rolling_rows: int`
- `first_start_with_rolling_value: int` — A starter's first career start must have NULL rolling values.
- `season_reset_broken: int` — First start of a later season must have NULL season-to-date but a career value.
- `mean_overall_score: float | None`
- `score_out_of_range: int`

### `TunnelBenchmark`

Correlation of season-to-date tunneling with independently built skill metrics.

*Bases:* `BaseModel`

**Fields:**

- `overall_vs_csw: float | None`
- `overall_vs_strikeout_rate: float | None`
- `overall_vs_xwoba_allowed: float | None`
- `weighted_vs_csw: float | None`
- `weighted_vs_xwoba_allowed: float | None`
- `overall_vs_stuff_plus: float | None`
- `overall_vs_location_plus: float | None`

## Functions

### `position_at_commit_point_sql`

```python
def position_at_commit_point_sql(alias: str) -> tuple[SqlText, SqlText]
```

``(x, z)`` SQL expressions at the commit point for an averaged shape ``alias``.

The position at the reference plane is recovered by solving backward from the
measured release point, then projected forward to the commit point.

### `pitch_shapes_cte`

```python
def pitch_shapes_cte() -> SqlText
```

CTEs ``raw_shape`` and ``shape``: averaged trajectory per (pitcher, game, pitch type).

``shape`` adds the reconstructed commit-point position ``xc``/``zc``.

### `pitch_tunnel_game_sql`

```python
def pitch_tunnel_game_sql() -> SqlText
```

SELECT for ``gold.pitch_tunnel_game``: per-start scaled tunneling scores.

Scores and percentiles are placed against the ``reference`` starts (seasons up to
``GRADER_LAST_TRAINING_SEASON``), so later seasons never move an earlier start's values.

### `build_pitch_tunnel_game`

```python
def build_pitch_tunnel_game(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``gold.pitch_tunnel_game`` and return its row count.

### `pitch_tunnel_rolling_sql`

```python
def pitch_tunnel_rolling_sql() -> SqlText
```

SELECT for ``gold.pitch_tunnel_rolling``: rolling means over each starter's prior starts.

### `build_pitch_tunnel_rolling`

```python
def build_pitch_tunnel_rolling(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``gold.pitch_tunnel_rolling`` and return its row count.

### `quality_report`

```python
def quality_report(connection: duckdb.DuckDBPyConnection) -> TunnelQualityReport
```

Compute :class:`TunnelQualityReport` (read-only).

### `benchmark`

```python
def benchmark(connection: duckdb.DuckDBPyConnection) -> TunnelBenchmark
```

Compute :class:`TunnelBenchmark` (read-only).

### `build`

```python
def build(rolling_only: bool = False) -> None
```

Build the tunneling tables and enforce their data-quality gates.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
