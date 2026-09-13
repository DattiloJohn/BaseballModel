# BaseballModel — Architecture

The project predicts **MLB home-team win probability** before first pitch. It covers
~19,390 regular-season games from 2016 to 2024 (2020 is absent). Models are judged by
**Brier score** under season-by-season walk-forward validation.

**DuckDB is the single source of truth.** `data/warehouse.duckdb` holds every dataset
in layers (bronze → silver → gold → platinum, plus `meta`). External files are ingested
into bronze once; everything downstream is derived inside the database. The model
notebooks build the feature frame in-process from the warehouse (~3 s, identical to the
stored `platinum.game_features`).

This document describes the code as it is. `docs/markdown/LINEUP_REDESIGN.md` is the
original plan for the lineup features and is kept for its rationale.

---

## 1. Data flow

```
 EXTERNAL SOURCE            INGEST COMMAND                     WAREHOUSE TABLES
───────────────────────────────────────────────────────────────────────────────────────
 Baseball Savant       →  statcast_download.py (landing CSV) →  bronze.statcast_pitches
                          + warehouse --layers bronze            (append unseen games)
 MLB Stats API         →  fetch_mlb_games.py                 →  bronze.mlb_boxscore
 Chadwick register     →  player_xwalk.py                    →  bronze.chadwick_register
 Retrosheet game logs  →  retrosheet/pipeline.py (parquet)   →  bronze.retro_*  (via warehouse)
 Retrosheet events     →  retrosheet/events.py               →  bronze.retro_events/…
 SBR odds JSON         →  odds_join.py                       →  silver/gold/platinum odds

 warehouse.py            bronze → silver.games · teams · team_game · game_boxscore ·
                                   pitches · game_crosswalk
 player_xwalk.py                  silver.player_xwalk
 lineup_pipeline.py               silver.lineup_actual
 warehouse.py                     gold.team_game_statcast
 player_features.py               gold.batter_game_stats · pitcher_game_stats · bullpen_game_stats
 pitch_plus.py                    gold.pitcher_game_plus · pitcher_rolling_plus_metrics
 pitch_tunnel.py                  gold.pitch_tunnel_game · pitch_tunnel_rolling
 swing_decision.py                gold.swing_decision_game · _rolling · _lineup
 warehouse.py  → data_pipeline.py platinum.game_features (+ lazily gold.team_batting_statcast,
                 statcast_aggregates.py   sp_game_statcast, sp_platoon) · meta.feature_columns ·
                                   views training_set / inference_set
 lineup_pipeline.py               platinum.lineup_features · views *_lineup

 NOTEBOOKS   data_pipeline.build_game_features → feature_sets → run_models / backtest → reporting
```

### Build order (runbook)

The build is a DAG spread over several commands. A clean rebuild runs them in this order
(`PY` = the framework Python 3.12 interpreter):

| # | Command | Builds |
|---|---|---|
| 1 | `$PY -m src.statcast_download --start-year Y --end-year Y` | landing CSVs (only when adding Statcast) |
| 2 | `$PY -m src.fetch_mlb_games --seasons Y …` | `bronze.mlb_boxscore` (idempotent upsert) |
| 3 | `$PY -m src.warehouse --layers bronze silver` | Statcast append, `bronze.retro_*` from parquet, silver spine |
| 4 | `$PY -m src.retrosheet.pipeline --skip-download` then `$PY -m src.warehouse --layers silver` | crosswalk parquet → `silver.game_crosswalk` (the matcher reads `silver.games`, so silver is built on both sides of it) |
| 5 | `$PY -m src.player_xwalk` | `silver.player_xwalk` |
| 6 | `$PY -m src.lineup_pipeline --no-features` | `silver.lineup_actual` |
| 7 | `$PY -m src.warehouse --layers gold` | `gold.team_game_statcast` |
| 8 | `$PY -m src.player_features` | batter / pitcher / bullpen form |
| 9 | `$PY -m src.pitch_plus` (or `--rolling-only`) | Stuff+/Location+ (full run retrains the graders) |
| 10 | `$PY -m src.pitch_tunnel` | tunneling |
| 11 | `$PY -m src.swing_decision` (or `--rolling-only`) | Swing Decision+ (full run retrains the models) |
| 12 | `$PY -m src.warehouse --layers platinum` | `platinum.game_features`, allowlist, serving views |
| 13 | `$PY -m src.lineup_pipeline --features-only` | `platinum.lineup_features`, `*_lineup` views |
| 14 | `$PY -m src.odds_join` | odds tables |

`$PY -m src.warehouse --check` prints every table's freshness, layer by layer, with the
command that rebuilds it; `--auto` rebuilds the stale layers `warehouse.py` owns and lists
the rest.

### Freshness semantics (`warehouse_meta.py`)

Every builder records the table it wrote in `meta.build_state` as a `TableBuild`: its source
files and their content fingerprint, the upstream tables it read, and its rebuild command.

- **ok** — its code is unchanged and no declared upstream was rebuilt later or is stale.
- **stale** — its own source changed, a source file is missing, or an upstream is newer or
  stale (staleness propagates down the DAG).
- **legacy** — built before provenance was tracked; it is reported, not guessed at. Five
  tables stay legacy on purpose. The LightGBM grader outputs (`gold.pitcher_game_plus`,
  `gold.swing_decision_game`) change only when the graders are deliberately retrained,
  because retraining is not bit-reproducible. The lazily cached Statcast aggregates
  (`gold.team_batting_statcast`, `gold.sp_game_statcast`, `gold.sp_platoon`) are reused
  rather than recomputed, because a recompute shifts their float sums in the last digits.
- **untracked** — present in the warehouse with no build record.

Bronze tables are raw data: editing a loader does not invalidate data already ingested.
Lazily materialised gold aggregates are reused only when their fingerprint still matches
(legacy rows are trusted). Data-quality gates write every rule to `meta.dq_results` and
raise `DataQualityError` on failure.

---

## 2. Modules

### Top level and notebooks

| File | Purpose |
|---|---|
| `src/notebooks/BaseballModel.ipynb` | Model notebook for the **v1** feature set: model search on a 60/40 time split, calibration, walk-forward, feature importance, 2024 out-of-sample predictions and the value-bet backtest. Thin: all logic lives in `src/`. |
| `src/notebooks/BaseballModelV2.ipynb` | The same notebook for the **v2** feature set (adds the lineup block) with a wider edge grid. |
| `src/notebooks/TuneWindows.ipynb` | Window-length sweep (`src.tune_windows`) with plots. |
| `src/notebooks/PitchTunnelViz.ipynb` | Six interactive Plotly views validating the tunneling metric; exports `docs/html/pitch_tunnel_viz.html`. |
| `pyproject.toml` | Tool configuration only: pytest, mypy (strict + pydantic plugin), ruff. |
| `requirements.txt` | All pinned dependencies (runtime + tests/type-checking/linting), pinned to the verified environment. |
| `docs/markdown/` | This file, `LINEUP_REDESIGN.md` (status banner at the top) and the historical DQ scorecard. |
| `docs/html/` | The exported tunneling viz and the historical DQ audit report. |

### Foundations

| Module | Purpose |
|---|---|
| `config.py` | `ProjectSettings` (paths derived from the repo root, never the working directory; `n_jobs`; DuckDB threads; warehouse override) read from `BASEBALL_N_JOBS`, `BASEBALL_DUCKDB_THREADS`, `BASEBALL_WAREHOUSE`; `get_logger`. |
| `sql_helpers.py` | SQL text helpers shared by the builders: `sql_in_list`, `table_exists`, typed scalar fetches, the lag-1 rolling generator (`RollingWindowSpec`, `rolling_table_sql`) and the box-score starting-pitcher CTE. |
| `warehouse_meta.py` | Build provenance (`TableBuild`, `record_build`, `materialize_table`), freshness evaluation, ingest log and data-quality gates. |
| `functions.py` | Pure sabermetric formulas (rates on PA / batters faced, WHIP, FIP…), innings-pitched notation, canonical swing/whiff description sets, batting-order PA weights, American-odds conversion and the lag-1 rolling-mean helper. No I/O. |
| `teams.py` | Team identity maps across Statcast abbreviations, Retrosheet codes and MLB full names. |
| `lightgbm_params.py` | Validated `LightGBMParams` for the pitch-level graders. |
| `pitch_trajectory.py` | Constant-acceleration flight-time SQL shared by tunneling and Stuff+ (kept separate so editing one builder never invalidates the other's provenance). |

### Warehouse and ingest

| Module | Purpose |
|---|---|
| `warehouse.py` | Connection helper, bootstrap (schemas, macros, `meta`), one builder per silver/gold/platinum table, the pre-first-pitch feature allowlist (`feature_columns`), serving views, table contracts and the CLI (`--layers`, `--check`, `--auto`, `--validate`, `--list`, `--replace-statcast`). Statcast landing files are appended (unseen `game_pk`s only); a full replace needs `--replace-statcast`. |
| `statcast_download.py` | Downloads Statcast from Baseball Savant in date chunks to landing CSVs, with retries. |
| `fetch_mlb_games.py` | MLB Stats API schedule + boxscore/linescore → `bronze.mlb_boxscore`. Payloads are validated by strict Pydantic models; starter = flagged starter, else longest outing, else first listed pitcher. Idempotent. |
| `player_xwalk.py` | Chadwick register → `bronze.chadwick_register` → `silver.player_xwalk` (MLBAM-keyed, most complete row wins duplicates), uniqueness and coverage reports. |
| `odds_join.py` | Validates and flattens the SBR moneyline feed, removes the vig, takes the median across books, and matches games on park-local date + franchise codes, disambiguating doubleheaders by score. Writes `silver.odds_book_lines`, `gold.odds_by_game`, `platinum.game_odds`. |
| `retrosheet/config.py` | Seasons, URLs, expected game counts and the 161-field game-log layout. |
| `retrosheet/download.py` | Game-log archives with retries; `DownloadResult` log rows. |
| `retrosheet/parse.py` | Game logs → games, game_info, umpires, lineups, team batting/pitching/fielding, parks (event tables emitted empty). |
| `retrosheet/validate.py` | Hard errors (ids, dates, teams) and warnings; `ValidationResult` with typed stats. |
| `retrosheet/match.py` | Tiered Retrosheet → `game_pk` matching with greedy one-to-one assignment. |
| `retrosheet/report.py` | `MatchingStats` and the matching report. |
| `retrosheet/pipeline.py` | Orchestrates download → parse → validate → match → report. |
| `retrosheet/events.py` | Event files → play-by-play, substitutions, starting lineups and weather in `bronze.retro_*`. |
| `retrosheet/verify_crosswalk.py` | Independent round-trip audit of `silver.game_crosswalk` against `bronze.retro_games` and `silver.games`. |

### Gold feature builders

Each exposes `*_sql()` generators, `build_*` executors that record their build, a typed
quality report enforced as a gate, a benchmark where useful, and a CLI (`--check`, plus
`--rolling-only` / `--features-only` where a partial rebuild makes sense).

| Module | Tables | Notes |
|---|---|---|
| `player_features.py` | `gold.batter_game_stats`, `gold.pitcher_game_stats`, `gold.bullpen_game_stats` | Season-to-date, recent, career and platoon form. `*_eb` columns shrink season rates toward the player's career, itself shrunk toward the season's league constants (`LEAGUE_SEASON_CONSTANTS`). Season cFIP. |
| `pitch_plus.py` | `gold.pitcher_game_plus`, `gold.pitcher_rolling_plus_metrics` | Stuff+ (physics only, location-residual approach angles) and Location+ (location + count) from a two-stage outcome model: 5-class LightGBM plus `E[xwOBA | contact]`, priced by empirical run-value tables. Scaled within season. |
| `pitch_tunnel.py` | `gold.pitch_tunnel_game`, `gold.pitch_tunnel_rolling` | Commit-point reconstruction of average pitch shapes; primary-fastball pairs scored by late break over release + commit separation. Anchor and best/worst-pair ties break deterministically. |
| `swing_decision.py` | `gold.swing_decision_game`, `_rolling`, `_lineup` | Swing vs take run-value models; decision value = EV(chosen) − EV(alternative). The lineup aggregate is slot-weighted and NULL below 7 contributing hitters. |
| `lineup_pipeline.py` | `silver.lineup_actual`, `platinum.lineup_features` | Clean nine-vs-nine lineups resolved to MLBAM ids; lineup wOBA/xwOBA/shape, platoon projection against the opposing starter's hand, starter and bullpen blocks, `net_matchup_woba`. |

### Features

| Module | Purpose |
|---|---|
| `statcast_aggregates.py` | Data access for the features: per-game Statcast sums/counts in DuckDB (`gold.team_game_statcast`, `team_batting_statcast`, `sp_game_statcast`, `sp_platoon`), the lazy gold cache, optional gold loaders and starter handedness. |
| `data_pipeline.py` | `build_game_features(windows) -> FeatureArtifacts`: team games → lag-1 rolling team rates → rest/density, Pythagenpat, bullpen usage, starter Statcast, Stuff+, tunneling, starter-vs-lineup matchup, batting platoon matchup, lineup Swing Decision+. Every block is joined as `home_*`/`away_*` + `*_diff`, and every merge is fan-out guarded (`MergeFanOutError`). Lazy notebook attributes `game_features`, `raw_games`, `team_games`. |

### Modeling

| Module | Purpose |
|---|---|
| `feature_sets.py` | The curated `v1`/`v2` `FeatureSet`s built from named groups (window-aware), `prepare_model_frame` (March–May dropped, `is_win_home` label) and the leakage guard `require_pre_game_features` against `meta.feature_columns`. |
| `run_models.py` | `ModelSpec` registry (LDA, Logistic, XGBoost, LightGBM, CatBoost, RF, GBM, HGB, MLP), `run_all_models → ModelSearchResult` (search → calibrate → Brier-weighted booster ensemble → shrinkage → test-set pick), `walk_forward_validation`, `build_calibrated_ensemble`. |
| `calibration_metrics.py` | Reliability tables with counts and binomial SEs; Brier decomposition, ECE and MCE. |
| `backtest.py` | Season out-of-sample predictions and the value-bet backtest against the consensus closing line. |
| `reporting.py` | All console reports and plots: leaderboard, ROC/reliability curves, calibration, walk-forward, feature importance, backtest, window sweep. |
| `tune_windows.py` | Window sweep scored by walk-forward Brier on the prepared model frame and curated feature set. |

### Tests (`tests/`, 253 tests)

Synthetic in-memory DuckDB fixtures and small frames — no warehouse file, no network.

| File | Covers |
|---|---|
| `test_leakage.py` | Lag-1 rolling never includes the current game; season resets. |
| `test_functions.py` | Formulas, rate denominators, description sets, odds conversion, innings notation. |
| `test_config.py`, `test_sql_helpers.py`, `test_warehouse_meta.py` | Settings validation, SQL helpers, provenance/freshness convergence, DQ persistence, `materialize_table`. |
| `test_player_features.py`, `test_bullpen_features.py`, `test_sp_rest_days.py` | Player/bullpen form and starter rest. |
| `test_pitch_plus.py`, `test_lightgbm_params.py` | Rolling SQL, feature SQL, outcome classes, approach-angle residual, run-value pricing, season scaling, start-only join, quality gates. |
| `test_pitch_tunnel.py` | Trajectory reconstruction, rolling SQL, deterministic tie-breaks, pipeline join. |
| `test_swing_decision.py` | Decision SQL, per-game aggregation and plus scale, rolling SQL, lineup aggregate and thin-lineup guard, pipeline join. |
| `test_lineup_pipeline.py`, `test_player_xwalk.py` | Lineup completeness gate and features; crosswalk conform, dedup, coverage and ingest. |
| `test_fetch_mlb_games.py`, `test_odds_join.py`, `test_retrosheet.py` | Payload models, starter identification, idempotent loads; odds flatten/consensus/doubleheader match; Retrosheet parse/validate/match/events/verification. |
| `test_modeling.py` | Feature sets and leakage guard, ensemble/shrinkage helpers, walk-forward, calibration metrics, backtest arithmetic, window candidates. |

---

## 3. Warehouse inventory

Row counts from the live warehouse (September 2026).

| Layer | Table (rows) |
|---|---|
| **bronze** | `statcast_pitches` (6,806,138) · `mlb_boxscore` (19,390) · `chadwick_register` (517,320) · `retro_games` / `retro_game_info` / `retro_weather` (25,193) · `retro_batting` / `retro_fielding` / `retro_pitching` (50,386) · `retro_lineups` (453,474) · `retro_umpires` (151,158) · `retro_parks` (48) · `retro_events` (2,292,073) · `retro_event_starts` (489,262) · `retro_substitutions` (291,666) |
| **silver** | `games` (19,390, spine) · `teams` (31) · `team_game` (38,780) · `game_boxscore` (19,390) · `pitches` (5,744,925) · `game_crosswalk` (25,193) · `player_xwalk` (23,592) · `lineup_actual` (348,930) · `odds_book_lines` (49,590) |
| **gold** | `team_game_statcast` / `team_batting_statcast` / `sp_game_statcast` (38,780) · `sp_platoon` (76,514) · `batter_game_stats` (401,044) · `pitcher_game_stats` / `bullpen_game_stats` (38,780) · `pitcher_game_plus` / `pitcher_rolling_plus_metrics` (38,780) · `pitch_tunnel_game` / `pitch_tunnel_rolling` (38,705) · `swing_decision_game` / `swing_decision_rolling` (401,617) · `swing_decision_lineup` (38,770) · `odds_by_game` (10,583) |
| **platinum** | `game_features` (19,390 × 491: 490 pipeline columns + `_built_at`) · `lineup_features` (19,385 × 65) · `game_odds` (19,390) · views `training_features` / `training_labels` / `training_set` (12,911) · `inference_set` (empty) · `training_set_lineup` / `inference_set_lineup` |
| **meta** | `build_state` · `pipeline_run` · `ingest_log` · `dq_results` · `feature_columns` (380-column allowlist) |

Every documented table's existence, binding, grain and game keys are checked by
`$PY -m src.warehouse --validate`, which also reports undocumented tables.

---

## 4. Leakage rules

- Every rolling or cumulative feature excludes the current game: SQL frames end at
  `1 PRECEDING`; pandas rolling uses `shift(1)`/`closed='left'`. Fixed and season windows
  reset each season; career windows span seasons deliberately.
- `meta.feature_columns` is derived by provenance, not a blocklist: identifiers known before
  first pitch plus every column the pipeline *creates*. Anything inherited from the raw box
  score describes the finished game and is excluded, so a new raw column is excluded by
  default. The notebooks call `feature_sets.require_pre_game_features` before training.
- `platinum.lineup_features` uses posted lineups (known pre-game) joined to lag-1 player rows.
- Walk-forward trains on earlier seasons only; medians for missing values come from the fit
  slice; calibration uses the time-ordered tail of the training data.
- Known full-sample quantities (see §7): grader training and scaling, the tunneling z-scale,
  the Swing Decision+ scale and starter handedness (`mode(p_throws)`). They describe pitch
  context, not outcomes of the modeled games, but are computed over all seasons.

---

## 5. Definitions that are intentionally different

| Concept | Where | Definition |
|---|---|---|
| Swing / whiff | `functions.SWING_DESCRIPTIONS`, `WHIFF_DESCRIPTIONS` (team and starter aggregates, CSW) | Savant convention; foul tips and bunt misses are whiffs. |
| | `swing_decision.SWING_DECISIONS` / `TAKE_DECISIONS` | Genuine decisions only; bunts, pitchouts and automatic calls excluded. |
| | `pitch_plus.DESCRIPTIONS_BY_OUTCOME` | Five outcome classes; HBP folds into `ball`; bunts and pitchouts excluded. |
| Fastball | `pitch_plus`, `pitch_tunnel` | `FF`, `SI`, `FC` (per-pitcher reference / anchor). |
| | `statcast_aggregates.FASTBALL_TYPES_FOR_STARTER_STUFF` | `FF`, `SI`, `FT`, `FA` (starter fastball velocity and movement). |
| In zone | `statcast_aggregates` (team plate discipline) | Statcast `zone` 1–9 vs 11–14. |
| | `swing_decision` | Geometry: `|plate_x| ≤ 0.83` and `sz_bot ≤ plate_z ≤ sz_top`. |
| Batted ball | `statcast_aggregates` | `type='X'` with spray coordinates (pull-air); `type='X'` with exit velocity (team EV); `launch_speed` present and not a foul (batted-ball types); `type='X'` (starter hard-hit/barrel). |
| | `player_features` | `type='X' AND launch_speed IS NOT NULL`. |
| Starter rest | `data_pipeline.sp_rest_days_diff` | Days between the starter's box-score starts within the season. |
| | `player_features.days_rest` | Statcast `pitcher_days_since_prev_game` (counts relief appearances). |
| FIP constant | `functions.fielding_independent_pitching` (team rolling FIP) | Flat 3.15. |
| | `player_features` | Season cFIP from `LEAGUE_SEASON_CONSTANTS`. |
| Starter platoon form | `data_pipeline._rolling_platoon_xwoba` | Rolling window with no season reset. |

---

## 6. Conventions

- **Typing.** Every function and method in `src/` and `tests/` is annotated; `mypy src tests`
  runs in strict mode with the Pydantic plugin and reports 0 errors. `Any` is not used;
  untyped third-party estimators are reached through `Protocol`s (`ProbabilityModel`), and
  each remaining `# type: ignore[code]` carries its reason.
- **Pydantic.** Configuration and internal records use `ConfigDict(strict=True, frozen=True,
  extra="forbid")` (`ProjectSettings`, `TableBuild`, `LightGBMParams`, `FeatureSet`,
  `BacktestSettings`, quality reports, …). External payloads (MLB Stats API, SBR feed) are
  strict about types but ignore unknown fields. Models that carry DataFrames allow arbitrary
  types. `NamedTuple` is used where runtime validation would reject duck-typed values
  (DataFrame/Series bundles, per-row classifications). Row-level validation of the large
  tables stays in vectorised SQL/pandas quality gates.
- **Structure.** SQL generators are pure (`*_sql() -> SqlText`); executors are thin and
  record their build; loaders do I/O; `reporting.py` presents. Library code logs; only CLI
  `main()`s and notebooks print.
- **Errors.** Module-owned exceptions with actionable messages: `WarehouseNotBuiltError`,
  `DataQualityError`, `MergeFanOutError`, `FeatureLeakageError`, `RegisterDownloadError`,
  `StatcastDownloadError`, `DownloadError`, `ValidationFailedError`, `SettingsError`.
- **Style.** `ruff check` (E, W, F, I, N, D/google, UP, B, SIM, C90 ≤ 10, RUF) and
  `ruff format` at 100 columns, notebooks included.
- **Per-file documentation.** Every `.py` module under `src/` (including
  `src/retrosheet/`) and every `.ipynb` notebook under `src/notebooks/` has a matching
  reference doc in `docs/markdown/file documentation/`. See "Per-file documentation"
  below for the naming and content rules.

### Per-file documentation

Every Python module and Jupyter notebook in the project needs a matching reference
doc in `docs/markdown/file documentation/`, generated directly from the file's own
docstrings/signatures (or, for a notebook, its markdown and code cells) — never
hand-written from memory, so it can't drift from what the code actually does. This
applies going forward: a new `.py` file or notebook is not complete until its doc
exists alongside it.

**Naming.** `{name}_documentation.md`, where `{name}` is the file's stem, prefixed
with its immediate parent folder under `src/` when it's not directly in `src/` (so
names never collide across subfolders):
- `src/pitch_plus.py` -> `pitch_plus_documentation.md`
- `src/retrosheet/config.py` -> `retrosheet_config_documentation.md`
- `src/notebooks/BaseballModel.ipynb` -> `notebooks_BaseballModel_documentation.md`

**Content, in this order — sections with nothing to show are omitted:**
1. Title — the file's dotted module path (or notebook path).
2. `## Purpose` — the module docstring verbatim (or, for a notebook, its opening
   markdown cell(s)).
3. `## Constants` — public (non-`_`-prefixed) top-level constants/type aliases, in
   source order, each with its value and its docstring if one follows it.
4. `## Classes` — public classes in source order: docstring, fields (for
   Pydantic models/NamedTuples), then each public method's signature and docstring.
5. `## Functions` — public top-level functions in source order: signature and
   docstring.
6. For a notebook: its cells in order instead of 3–5 — each markdown cell's text,
   each code cell as a fenced code block.
7. `## Unclear / Needs Follow-up` — only when something in the file isn't explained
   by its own code, comments and docstrings (an unsourced magic number, a name that
   doesn't match what the code does, an undocumented inconsistency with a sibling
   file). Most files should have nothing here; it is not a checklist to fill in for
   every file.

---

## 7. Design decisions

1. **In-process feature build for modeling.** The notebooks call `build_game_features`
   rather than reading `platinum.game_features`; the results are identical, and the stored
   table remains the inspectable and serving artifact.
2. **Ties are kept in notebook training** (12,912 rows); `platinum.training_set` excludes the
   one tie (12,911 rows).
3. **Test-set model selection in `run_all_models`** is a holdout report; walk-forward is the
   unbiased estimate.
4. **Deterministic builds.** SQL tie-breaks are explicit. DuckDB's parallel float aggregation
   still sums in thread-dependent order, which occasionally flips a rounded value: between
   default-thread runs ~10 of 38,770 `gold.swing_decision_lineup` rows move by 0.1.
   `BASEBALL_DUCKDB_THREADS=1` is reproducible run to run, but its values in those rows
   differ from the original multi-threaded build. The September 2026 rebuild installed a
   verified default-thread build that equals the original warehouse except for the
   tunneling fix.
5. **Grader retraining is explicit** (`--rolling-only` rebuilds downstream tables without
   retraining), because LightGBM training on the full warehouse is not bit-reproducible.
6. **CatBoost writes no training logs** (`allow_writing_files=False`).
7. **CPU cap.** Model search, permutation importance and the walk-forward ensemble all use
   `BASEBALL_N_JOBS` (default 4). Capping the ensemble boosters was verified to leave the
   walk-forward Brier and the 2024 predictions bit-identical to all-core training.

---

## 8. Common commands

```bash
PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3

$PY -m src.warehouse --check             # per-table freshness with rebuild commands
$PY -m src.warehouse --validate          # contracts: existence, grain, game keys
$PY -m src.warehouse --list              # tables and row counts
$PY -m src.warehouse --layers all        # rebuild the layers warehouse.py owns
$PY -m src.pitch_plus --rolling-only     # rebuild Stuff+ rolling without retraining
$PY -m src.swing_decision --rolling-only # rebuild Swing Decision+ rolling + lineup
$PY -m src.lineup_pipeline --features-only
$PY -m src.retrosheet.verify_crosswalk   # audit the game crosswalk
$PY -m src.tune_windows --dims rolling sp
$PY -m pytest -q                         # 253 tests
$PY -m mypy src tests                    # strict type check
$PY -m ruff check src tests *.ipynb && $PY -m ruff format --check src tests *.ipynb
```

Use the framework Python 3.12 (it has duckdb, catboost, lightgbm and the pinned stack).

---

## 9. Known gaps and technical debt

1. **The model does not beat the market.** Walk-forward mean Brier is ~0.2428 (v2) against
   a closing line near 0.240; the 2024 backtest loses at every edge threshold after vig.
2. **No live inference path.** `platinum.inference_set` is empty and there is no expected-
   lineup model (redesign Phases 5–6).
3. **Retrosheet events, weather and umpires feed no features.**
4. **Full-sample constants** in the graders, the tunneling z-scale, the Swing Decision+
   scale and starter handedness (§4).
5. **Semantically different definitions** remain separate (§5): the flat FIP constant for
   team FIP, two starter rest features, starter platoon form without a season reset.
6. **Reproducibility limits.** Grader training is not bit-reproducible on the full warehouse.
   Rounded SQL aggregates (notably `gold.swing_decision_lineup`) can flip at a rounding
   boundary between default-thread builds; order-deterministic aggregation
   (`sum(… ORDER BY batting_order)`) would fix it at the cost of a one-time change in those rows.
7. **scikit-learn deprecation.** `CalibratedClassifierCV(cv="prefit")` is deprecated in 1.6
   and removed in 1.8; migrate to `FrozenEstimator` before upgrading.
8. **`warehouse.duckdb` is the only copy of Statcast** (the landing CSVs were deleted), and
   the Retrosheet game logs are no longer on disk (re-downloadable). Back the warehouse up.
