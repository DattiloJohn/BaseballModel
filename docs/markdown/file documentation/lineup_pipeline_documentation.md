# `src.lineup_pipeline`

## Purpose

Lineup pipeline — who actually started, and the model-ready lineup features.

``silver.lineup_actual``
    One row per (game, side, batting slot) with the starter's MLBAM id: exactly 9 slots per
    side. ``fielding_pos`` 1 = pitcher batting (NL, pre-2022), 10 = DH. This is the spine
    every per-hitter feature hangs off and the ground truth a pre-game lineup predictor
    would be scored against.

``platinum.lineup_features``
    One row per game: slot-weighted lineup wOBA/xwOBA, lineup shape, the platoon-aware
    projection against the opposing starter's hand, starter and bullpen blocks, and
    home-minus-away differences. Views ``platinum.training_set_lineup`` and
    ``platinum.inference_set_lineup`` LEFT JOIN it onto the team model's inputs.

Source: ``bronze.mlb_lineups``, the MLB Stats API boxscore starters (``src.mlb_lineups``),
for every season. They are keyed by ``game_pk`` and MLBAM id already, so no crosswalk is
needed, and they exist as soon as a game ends. Retrosheet's lineups were the source until
2026-10-09; on 2016-2025 the two agree on every batter in every slot
(``python -m src.mlb_lineups --compare`` keeps checking), and Retrosheet publishes a season
only after it ends. ``retro_id`` is looked up through ``silver.player_xwalk``.

CLI
---
    python -m src.lineup_pipeline                  # silver.lineup_actual + platinum.lineup_features
    python -m src.lineup_pipeline --no-features    # silver.lineup_actual only
    python -m src.lineup_pipeline --features-only  # platinum.lineup_features only
    python -m src.lineup_pipeline --check          # DQ and coverage report, no writes

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/lineup_pipeline.py', 'src/player_slots.py', 'src/functions.py', 'src/teams.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.lineup_pipeline'
```

### `STARTER_STAT_COLUMNS`

```python
STARTER_STAT_COLUMNS: Final[tuple[str, ...]] = ('fip_std', 'xfip_std', 'k_pct_std', 'bb_pct_std', 'hr9_std', 'whip_std', 'csw_pct_std', 'gb_pct_std', 'xwoba_allowed_eb', 'xwoba_allowed_vs_L', 'xwoba_allowed_vs_R', 'ip_std', 'days_rest')
```

``gold.pitcher_game_stats`` columns carried into the ``home_SP_``/``away_SP_`` blocks.

### `BULLPEN_STAT_COLUMNS`

```python
BULLPEN_STAT_COLUMNS: Final[tuple[str, ...]] = ('bp_fip', 'bp_kbb_pct', 'bp_hr9', 'bp_whip', 'bp_fip_r30')
```

``gold.bullpen_game_stats`` relief-corps columns (published as differences only).

### `LINEUP_DIFFERENCE_FEATURES`

```python
LINEUP_DIFFERENCE_FEATURES: Final[tuple[str, ...]] = ('lineup_woba', 'lineup_xwoba', 'lineup_top3_woba', 'lineup_bot3_woba', 'n_thin')
```

Lineup aggregates that get a ``{feature}_diff`` column.

``lineup_woba_vs_sp`` is excluded because its difference ships as ``net_matchup_woba``.

### `LINEUP_WOBA_RANGE`

```python
LINEUP_WOBA_RANGE: Final[tuple[float, float]] = (0.2, 0.45)
```

Plausible bounds for a projected lineup wOBA.

### `LINEUP_ACTUAL_DDL`

```python
LINEUP_ACTUAL_DDL: Final[SqlText] = "\n    CREATE OR REPLACE TABLE silver.lineup_actual (\n        game_pk       BIGINT,\n        game_date     DATE,\n        season        SMALLINT,\n        team_side     VARCHAR,      -- 'home' | 'away'\n        is_home       BOOLEAN,\n        team_code     VARCHAR,      -- Retrosheet team code (ATH for the 2025+ Athletics)\n        batting_order TINYINT,      -- 1..9\n        mlbam_id      BIGINT,\n        retro_id      VARCHAR,\n        player_name   VARCHAR,\n        fielding_pos  TINYINT,      -- 1=P (batting), 2..9 field, 10=DH\n        source        VARCHAR,      -- 'mlb_api'\n        PRIMARY KEY (game_pk, team_side, batting_order)\n    )"
```

### `UNIVERSAL_DH_SEASON`

```python
UNIVERSAL_DH_SEASON: Final[int] = 2022
```

First season with the DH in both leagues. A pitcher in a lineup from then on is a two-way
player batting as the DH: MLB lists Ohtani's 65 such starts under his first position (P),
Retrosheet as the DH (10), and the DH is what he was in the batting order.

### `SERVING_VIEWS`

```python
SERVING_VIEWS: Final[dict[str, SqlText]] = {'training_set': '\n        CREATE OR REPLACE VIEW platinum.training_set_lineup AS\n        SELECT t.* EXCLUDE (is_win_home), lf.* EXCLUDE (game_pk), t.is_win_home\n        FROM platinum.training_set t\n        LEFT JOIN platinum.lineup_features lf USING (game_pk)\n    ', 'inference_set': '\n        CREATE OR REPLACE VIEW platinum.inference_set_lineup AS\n        SELECT i.*, lf.* EXCLUDE (game_pk)\n        FROM platinum.inference_set i\n        LEFT JOIN platinum.lineup_features lf USING (game_pk)\n    '}
```

Team-model view -> its ``*_lineup`` counterpart.

A LEFT JOIN, so row filtering (ties, March-May) and the leakage boundary are inherited
unchanged; a model opts in by reading the ``*_lineup`` view.

### `LINEUP_ACTUAL_ZERO_CHECKS`

```python
LINEUP_ACTUAL_ZERO_CHECKS: Final[tuple[str, ...]] = ('sides_without_nine', 'duplicate_slots', 'duplicate_players', 'invalid_batting_order', 'unresolved_mlbam_ids')
```

### `STATCAST_AGREEMENT_ZERO_CHECKS`

```python
STATCAST_AGREEMENT_ZERO_CHECKS: Final[tuple[str, ...]] = ('away_leadoff_mismatches', 'crosswalk_starter_mismatches', 'boxscore_starter_mismatches')
```

### `LINEUP_FEATURES_ZERO_CHECKS`

```python
LINEUP_FEATURES_ZERO_CHECKS: Final[tuple[str, ...]] = ('duplicate_games', 'null_home_lineup_woba', 'null_away_lineup_woba', 'home_lineup_woba_out_of_range')
```

## Classes

### `LineupActualQualityReport`

Structural invariants on ``silver.lineup_actual``.

*Bases:* `BaseModel`

**Fields:**

- `rows: int`
- `games: int`
- `sides_without_nine: int`
- `duplicate_slots: int`
- `duplicate_players: int`
- `invalid_batting_order: int`
- `unresolved_mlbam_ids: int`
- `dh_and_pitcher_batting: int` — Sides with both a DH and a batting pitcher (reported, not gated).

### `StatcastAgreementReport`

Lineups and starters checked against Statcast's pitch-by-pitch record.

Statcast names who actually batted first and pitched first in every MLB game, so it
checks the stored leadoffs, MLB's box-score starters and the Retrosheet game crosswalk
(which weather and umpire data still read) independently of each.

*Bases:* `BaseModel`

**Fields:**

- `team_games: int` — Team-games with both a stored lineup and Statcast pitches.
- `away_leadoff_mismatches: int` — Stored away leadoff hitter is not the side's first batter in Statcast. The away side
    bats before it takes the field, so its leadoff cannot be replaced first.
- `home_leadoff_mismatches: int` — The same for the home side (reported, not gated): a home starter hurt fielding the
    top of the 1st is replaced before he bats (Jung Hoo Lee, 2024-05-12).
- `crosswalk_starter_mismatches: int` — Retrosheet's starter, read through ``silver.game_crosswalk``, is not the side's first
    pitcher in Statcast: the game is linked to the wrong Retrosheet game.
- `boxscore_starter_mismatches: int` — MLB's box-score starter is not the side's first pitcher in Statcast.

### `SeasonLineupCoverage`

Modeled games and games with a built lineup in one season.

*Bases:* `BaseModel`

**Fields:**

- `season: int`
- `modeled_games: int`
- `games_with_lineup: int`

### `LineupCoverageReport`

Lineup coverage of the modeled game universe (``silver.games``).

*Bases:* `BaseModel`

**Fields:**

- `modeled_games: int`
- `built_games: int`
- `coverage_pct: float`
- `by_season: list[SeasonLineupCoverage]`

### `LineupFeaturesQualityReport`

Invariants on ``platinum.lineup_features``.

*Bases:* `BaseModel`

**Fields:**

- `rows: int`
- `rows_match_lineup_games: bool`
- `duplicate_games: int`
- `null_home_lineup_woba: int`
- `null_away_lineup_woba: int`
- `home_lineup_woba_out_of_range: int`

## Functions

### `lineup_actual_sql`

```python
def lineup_actual_sql() -> SqlText
```

SELECT of every starter in ``bronze.mlb_lineups``, restricted to clean nine-versus-nine games.

``bronze.mlb_lineups`` stores only games whose sides both list nine distinct starters;
the same rule is enforced here so a partial lineup can never reach the feature layer.
Dropped games show up in :func:`coverage_report`.

### `build_lineup_actual`

```python
def build_lineup_actual(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``silver.lineup_actual`` (with its primary key) and return its row count.

### `lineup_features_sql`

```python
def lineup_features_sql() -> SqlText
```

SELECT for ``platinum.lineup_features``: one model-ready row per game.

Hitters enter as order-invariant aggregates (slot-weighted lineup wOBA/xwOBA, top-3
and bottom-3 strength, and each hitter's split against the opposing starter's hand);
starters enter as rich individual blocks. ``net_matchup_woba`` is home offense vs the
away starter minus away offense vs the home starter. Every input is a lag-1 gold row,
so the output inherits the leakage guarantee. A hitter without a stats row (0.24% of slots)
falls back to the league wOBA prior, so a complete game never has a NULL aggregate.
The bullpen block is published as differences only: its absolute home/away pairs were
collinear noise.

### `build_lineup_serving_views`

```python
def build_lineup_serving_views(connection: duckdb.DuckDBPyConnection) -> list[str]
```

Create each ``*_lineup`` view whose team-model view exists; return the views created.

### `build_lineup_features`

```python
def build_lineup_features(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``platinum.lineup_features`` plus its serving views; return the row count.

### `statcast_agreement_report`

```python
def statcast_agreement_report(connection: duckdb.DuckDBPyConnection) -> StatcastAgreementReport
```

Compute :class:`StatcastAgreementReport` (read-only).

### `lineup_actual_quality_report`

```python
def lineup_actual_quality_report(connection: duckdb.DuckDBPyConnection) -> LineupActualQualityReport
```

Compute :class:`LineupActualQualityReport` (read-only).

### `coverage_report`

```python
def coverage_report(connection: duckdb.DuckDBPyConnection) -> LineupCoverageReport
```

Compute :class:`LineupCoverageReport` (read-only).

### `lineup_features_quality_report`

```python
def lineup_features_quality_report(connection: duckdb.DuckDBPyConnection) -> LineupFeaturesQualityReport
```

Compute :class:`LineupFeaturesQualityReport` (read-only).

### `lineup_features_quality_rules`

```python
def lineup_features_quality_rules(report: LineupFeaturesQualityReport) -> list[QualityRule]
```

The gates a fresh ``platinum.lineup_features`` build must pass.

### `build`

```python
def build(build_actual: bool = True, build_features: bool = True) -> None
```

Build the requested lineup tables and enforce their data-quality gates.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.

## Changes of 2026-10-11: batting-slot and starter features

`platinum.lineup_features` gained the columns the registry in `src.player_slots` defines: for each
side and batting slot 1–9, the hitter's own lag-1 values (`home_batter_3_xwoba_eb`, …, 324 columns),
and the starter extension (`home_SP_k_pct_eb`, `SP_k_pct_eb_diff`, …, 30 columns). The slot rows
join `silver.lineup_actual` to `gold.batter_game_stats` and `gold.swing_decision_rolling` by
`(mlbam_id, game_pk)`. A hitter without a row is NULL.

Quality gates added: `slot_join_fan_out` (the hitter joins add no rows and the starter table has one row per
game and side; must be 0) and `slot_pivot_mismatch` (must be 0). `slot_pivot_mismatch` compares every lineup
row, feature by feature, with the pivot cell of its own game, side and batting slot, and also counts pivot
values with no lineup row behind them. A value that is lost, taken from the wrong source, or placed on the
wrong side, in the wrong slot or in the wrong game is counted. The matchup cell must equal one of the hitter's
two platoon splits. (Until 2026-10-11 the gate compared each feature's total count and sum over all 18
positions, which a swap between two slots or two sides left unchanged.) The NULL
share of each slot column is reported, not gated, because NULL means a real condition (no stats row,
or no earlier game that season). `build_lineup_features` now lists `gold.swing_decision_rolling`
and `src/player_slots.py` as upstream and source.

Functions added: `slot_join_fan_out(connection) -> int`, `slot_pivot_mismatch(connection) -> int` and
`slot_null_shares(connection) -> dict[str, float]` (the NULL share of every registry slot column).
