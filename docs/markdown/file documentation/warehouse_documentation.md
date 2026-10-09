# `src.warehouse`

## Purpose

Layered DuckDB warehouse — the single source of truth for the pipeline.

External files are ingested once into ``bronze``; every downstream layer is derived
inside the database.

========  ====================================================================
bronze    Raw, as received. Only the type coercion needed to load.
silver    Cleaned, conformed and deduplicated; conformed keys; no feature logic.
gold      Aggregated baseball analytics.
platinum  Model-ready features — information available before first pitch only.
meta      Build provenance, run history, ingest log and data-quality results.
========  ====================================================================

This module builds the tables it owns (``silver.games`` … ``platinum.game_features``
and the serving views). Other tables are built by their own modules; the full build
order is documented in docs/markdown/README.md and reported by ``--check``.

CLI
---
    python -m src.warehouse --layers bronze silver gold
    python -m src.warehouse --layers all
    python -m src.warehouse --check        # per-table freshness, exit 1 if anything is stale
    python -m src.warehouse --validate     # schema, grain and key checks (read-only)
    python -m src.warehouse --auto         # rebuild stale layers this module owns
    python -m src.warehouse --list

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `WAREHOUSE_SOURCES`

```python
WAREHOUSE_SOURCES: Final[tuple[str, ...]] = ('src/warehouse.py', 'src/sql_helpers.py', 'src/functions.py')
```

Source files that determine the silver tables built here.

### `GAME_FEATURE_SOURCES`

```python
GAME_FEATURE_SOURCES: Final[tuple[str, ...]] = ('src/data_pipeline.py', 'src/statcast_aggregates.py', 'src/functions.py', 'src/sql_helpers.py', 'src/teams.py', 'src/weather.py', 'src/umpire.py')
```

Source files that determine ``platinum.game_features``.

### `GAME_FEATURE_UPSTREAMS`

```python
GAME_FEATURE_UPSTREAMS: Final[tuple[str, ...]] = ('bronze.mlb_boxscore', 'silver.pitches', 'gold.team_game_statcast', 'gold.team_batting_statcast', 'gold.sp_game_statcast', 'gold.sp_platoon', 'gold.pitcher_rolling_plus_metrics', 'gold.pitch_tunnel_rolling', 'gold.swing_decision_lineup', 'gold.team_strength', 'gold.game_weather', 'gold.umpire_game', 'gold.starter_edge_share')
```

### `RETROSHEET_PARQUET_EXCLUDED`

```python
RETROSHEET_PARQUET_EXCLUDED: Final[frozenset[str]] = frozenset({'game_crosswalk'})
```

### `SAFE_ID_COLUMNS`

```python
SAFE_ID_COLUMNS: Final[tuple[str, ...]] = ('game_pk', 'game_id', 'gamePk', 'game_date', 'season_x', 'home_id', 'away_id', 'home_name', 'away_name', 'homeSP_ID', 'awaySP_ID', 'homeSP_name', 'awaySP_name')
```

Identifiers and scheduling facts that are known before first pitch.

### `EARLY_SEASON_MONTHS`

```python
EARLY_SEASON_MONTHS: Final[tuple[int, ...]] = (3, 4, 5)
```

Months excluded from training: rolling features are still mostly empty early in a season.

### `WAREHOUSE_CONTRACTS`

```python
WAREHOUSE_CONTRACTS: Final[tuple[TableContract, ...]] = (_contract('bronze.mlb_boxscore', 'game_pk'), _contract('bronze.mlb_lineups', 'game_pk, team_side, batting_order', game_key='game_pk'), _contract('bronze.statcast_pitches', 'game_pk, at_bat_number, pitch_number'), _contract('bronze.chadwick_register', 'key_uuid'), _contract('bronze.retro_games', 'retrosheet_game_id'), _contract('bronze.retro_batting'), _contract('bronze.retro_fielding'), _contract('bronze.retro_pitching'), _contract('bronze.retro_game_info'), _contract('bronze.retro_lineups'), _contract('bronze.retro_parks'), _contract('bronze.retro_umpires'), _contract('bronze.retro_events'), _contract('bronze.retro_event_starts'), _contract('bronze.retro_substitutions'), _contract('bronze.retro_weather'), _contract('silver.games', 'game_pk'), _contract('silver.teams', 'team_id, team_name'), _contract('silver.team_game', 'game_pk, team_id', game_key='game_pk'), _contract('silver.game_boxscore', 'game_pk', game_key='game_pk'), _contract('silver.pitches', 'game_pk, at_bat_number, pitch_number', game_key='game_pk'), _contract('silver.game_crosswalk', 'retrosheet_game_id'), _contract('silver.player_xwalk', 'mlbam_id'), _contract('silver.lineup_actual', 'game_pk, team_side, batting_order', game_key='game_pk'), _contract('silver.odds_book_lines', 'game_date, start_utc, home_team, away_team, sportsbook'), _contract('gold.team_game_statcast', 'game_pk, is_home', game_key='game_pk'), _contract('gold.team_batting_statcast', 'game_pk, bat_is_home', game_key='game_pk'), _contract('gold.sp_game_statcast', 'game_pk, pitcher', game_key='game_pk'), _contract('gold.sp_platoon', 'game_pk, pitcher, stand', game_key='game_pk'), _contract('gold.batter_game_stats', 'mlbam_id, game_pk', game_key='game_pk'), _contract('gold.pitcher_game_stats', 'mlbam_id, game_pk', game_key='game_pk'), _contract('gold.bullpen_game_stats', 'team_id, game_pk', game_key='game_pk'), _contract('gold.pitcher_game_plus', 'pitcher_id, game_pk', game_key='game_pk'), _contract('gold.pitcher_rolling_plus_metrics', 'pitcher_id, game_pk', game_key='game_pk'), _contract('gold.pitch_tunnel_game', 'pitcher_id, game_pk', game_key='game_pk'), _contract('gold.pitch_tunnel_rolling', 'pitcher_id, game_pk', game_key='game_pk'), _contract('gold.swing_decision_game', 'batter_id, game_pk', game_key='game_pk'), _contract('gold.swing_decision_rolling', 'batter_id, game_pk', game_key='game_pk'), _contract('gold.swing_decision_lineup', 'game_pk, is_home', game_key='game_pk'), _contract('gold.odds_by_game', 'game_date, start_utc, away_code, home_code'), _contract('gold.team_strength', 'game_pk', game_key='game_pk'), _contract('gold.game_weather', 'game_pk', game_key='game_pk'), _contract('gold.umpire_game', 'game_pk', game_key='game_pk'), _contract('gold.starter_edge_share', 'game_pk, is_home', game_key='game_pk'), _contract('platinum.game_features', 'game_pk', game_key='game_pk'), _contract('platinum.lineup_features', 'game_pk', game_key='game_pk'), _contract('platinum.game_odds', 'gamePk', game_key='gamePk'), TableContract(table='platinum.training_features', kind='view'), TableContract(table='platinum.training_labels', kind='view'), TableContract(table='platinum.training_set', kind='view'), TableContract(table='platinum.inference_set', kind='view'), TableContract(table='platinum.training_set_lineup', kind='view'), TableContract(table='platinum.inference_set_lineup', kind='view'))
```

### `LAYER_BUILDERS`

```python
LAYER_BUILDERS: Final[dict[Layer, Callable[[duckdb.DuckDBPyConnection, int], None]]] = {'bronze': build_bronze, 'silver': build_silver, 'gold': build_gold, 'platinum': build_platinum}
```

## Classes

### `WarehouseNotBuiltError`

Raised when a read-only connection is requested but the warehouse file does not exist.

*Bases:* `FileNotFoundError`

### `TableContract`

A documented warehouse table or view and its uniqueness grain.

*Bases:* `BaseModel`

**Fields:**

- `table: str`
- `kind: Literal['table', 'view'] = 'table'`
- `grain: tuple[str, ...] = ()`
- `game_key: str | None = None` — Column that must resolve to ``silver.games.game_pk``.

### `ValidationIssue`

One problem found by :func:`validate_warehouse`.

*Bases:* `BaseModel`

**Fields:**

- `table: str`
- `check: str`
- `detail: str`

## Functions

### `connect`

```python
def connect(read_only: bool = False, path: Path | None = None) -> duckdb.DuckDBPyConnection
```

Open the warehouse.

Args:
    read_only: Open without write access (consumers; never blocks a writer's reads).
    path: Warehouse file; defaults to the configured warehouse path.

Raises:
    WarehouseNotBuiltError: If ``read_only`` and the file does not exist.

### `bootstrap`

```python
def bootstrap(connection: duckdb.DuckDBPyConnection) -> None
```

Create the schemas, the reusable SQL macros and the ``meta`` tables.

### `build_bronze`

```python
def build_bronze(connection: duckdb.DuckDBPyConnection, run_id: int, replace_statcast: bool = False) -> None
```

Load Statcast landing files and Retrosheet parquet, and track bronze tables loaded elsewhere.

### `load_statcast_landing_files`

```python
def load_statcast_landing_files(connection: duckdb.DuckDBPyConnection, run_id: int, replace_statcast: bool = False) -> None
```

Load Statcast landing CSVs into ``bronze.statcast_pitches``.

By default only games not already in bronze are appended, and columns that newer
Statcast files add are added to the table. The landing files are disposable and the
warehouse holds the only copy of historical pitches, so replacing the table with
whatever CSVs happen to be present (one season, say) would destroy data; that
requires ``replace_statcast=True``.

### `load_retrosheet_parquet`

```python
def load_retrosheet_parquet(connection: duckdb.DuckDBPyConnection, run_id: int) -> None
```

Load the parsed Retrosheet game-log tables written by ``src.retrosheet.pipeline``.

### `adopt_bronze_tables_loaded_elsewhere`

```python
def adopt_bronze_tables_loaded_elsewhere(connection: duckdb.DuckDBPyConnection) -> None
```

Record provenance for bronze tables without moving their build time forward.

### `silver_games_select`

```python
def silver_games_select() -> SqlText
```

Canonical game spine: one row per ``game_pk`` from the box score.

### `build_silver_games`

```python
def build_silver_games(connection: duckdb.DuckDBPyConnection, run_id: int) -> None
```

``silver.games`` — the spine every source maps to (``game_pk`` is the primary key).

### `build_silver_teams`

```python
def build_silver_teams(connection: duckdb.DuckDBPyConnection, run_id: int) -> None
```

``silver.teams`` — team dimension derived from the spine (franchise renames appear as rows).

### `build_silver_team_game`

```python
def build_silver_team_game(connection: duckdb.DuckDBPyConnection, run_id: int) -> None
```

``silver.team_game`` — one row per team-game, the grain team aggregates join on.

### `build_silver_game_boxscore`

```python
def build_silver_game_boxscore(connection: duckdb.DuckDBPyConnection, run_id: int) -> None
```

``silver.game_boxscore`` — box-score lines with innings converted to true decimals.

### `build_silver_pitches`

```python
def build_silver_pitches(connection: duckdb.DuckDBPyConnection, run_id: int) -> None
```

``silver.pitches`` — Statcast pitches of regular-season games in the spine only.

### `build_silver_game_crosswalk`

```python
def build_silver_game_crosswalk(connection: duckdb.DuckDBPyConnection, run_id: int) -> None
```

``silver.game_crosswalk`` — Retrosheet game id ↔ MLB ``game_pk`` (from the match step).

### `build_silver`

```python
def build_silver(connection: duckdb.DuckDBPyConnection, run_id: int) -> None
```

Build every silver table owned by this module.

### `build_gold`

```python
def build_gold(connection: duckdb.DuckDBPyConnection, run_id: int) -> None
```

Build ``gold.team_game_statcast``; the other gold tables have their own builders.

### `feature_columns`

```python
def feature_columns(game_feature_columns: Sequence[str], raw_game_columns: Sequence[str]) -> list[str]
```

Pre-first-pitch columns of the feature frame, decided by provenance.

Every column the feature pipeline *creates* is lagged by construction. Every column
it *inherits* from ``bronze.mlb_boxscore`` describes the completed game (final
scores, box-score lines, per-game Statcast aggregates). Deriving the allowlist from
that rule — instead of blocklisting known-bad names — means a new raw column added
upstream is excluded by default rather than silently becoming a perfect predictor.

### `create_serving_views`

```python
def create_serving_views(connection: duckdb.DuckDBPyConnection, allowed_columns: Sequence[str]) -> None
```

Publish the feature allowlist and the leakage-safe training/inference views.

### `build_platinum`

```python
def build_platinum(connection: duckdb.DuckDBPyConnection, run_id: int) -> None
```

Materialise ``platinum.game_features`` and publish the serving views.

### `validate_warehouse`

```python
def validate_warehouse(connection: duckdb.DuckDBPyConnection) -> list[ValidationIssue]
```

Check every documented table and view: existence, binding, grain and game keys.

Tables present in the warehouse but not documented in :data:`WAREHOUSE_CONTRACTS`
are reported too, so the documentation cannot silently fall behind.

### `build_layers`

```python
def build_layers(layers: Sequence[Layer], replace_statcast: bool = False) -> None
```

Build the given layers in order on a read-write connection.

### `log_layer_summary`

```python
def log_layer_summary(connection: duckdb.DuckDBPyConnection) -> None
```

Log the number of tables in each schema.

### `owned_layers_to_rebuild`

```python
def owned_layers_to_rebuild(report: Sequence[TableFreshness]) -> list[Layer]
```

Layers containing a stale table that ``warehouse.py`` itself rebuilds.

### `print_freshness`

```python
def print_freshness(report: Sequence[TableFreshness]) -> int
```

Print the freshness report and return the number of stale tables.

### `list_tables`

```python
def list_tables() -> None
```

Print every warehouse table and view with its row count.

### `run_freshness_check`

```python
def run_freshness_check() -> int
```

``--check``: print per-table freshness and return 1 if any table is stale.

### `run_validation`

```python
def run_validation() -> int
```

``--validate``: print schema/grain/key issues and return 1 if any were found.

### `run_auto_rebuild`

```python
def run_auto_rebuild() -> int
```

``--auto``: rebuild stale layers owned here and list stale tables owned elsewhere.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
