# BaseballModel — Architecture

The project predicts **MLB home-team win probability** before first pitch. It covers
~24,295 regular-season games from 2016 to 2026 (2020 is absent; 2026 still lacks its
Retrosheet-derived weather and umpires, §9 gap 10). Models are judged by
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
 MLB Stats API         →  mlb_lineups.py                     →  bronze.mlb_lineups (starting lineups)
 Chadwick register     →  player_xwalk.py                    →  bronze.chadwick_register
 Retrosheet game logs  →  retrosheet/pipeline.py (parquet)   →  bronze.retro_*  (via warehouse)
 Retrosheet events     →  retrosheet/events.py               →  bronze.retro_events/…
 SBR odds JSON         →  odds_join.py                       →  silver/gold/platinum odds

 warehouse.py            bronze → silver.games · teams · team_game · game_boxscore ·
                                   pitches · game_crosswalk
 player_xwalk.py                  silver.player_xwalk
 lineup_pipeline.py               silver.lineup_actual (from bronze.mlb_lineups)
 warehouse.py                     gold.team_game_statcast
 player_features.py               gold.batter_game_stats · pitcher_game_stats · bullpen_game_stats
 pitch_plus.py                    gold.pitcher_game_plus · pitcher_rolling_plus_metrics
 pitch_tunnel.py                  gold.pitch_tunnel_game · pitch_tunnel_rolling
 swing_decision.py                gold.swing_decision_game · _rolling · _lineup
 team_strength.py                 gold.team_strength (Marcel prior + Elo)
 weather.py                       gold.game_weather (game-time temperature / wind categories)
 umpire.py                        gold.umpire_game · starter_edge_share (plate-umpire tendency, starters' border share)
 warehouse.py  → data_pipeline.py platinum.game_features (+ lazily gold.team_batting_statcast,
                 statcast_aggregates.py   sp_game_statcast, sp_platoon) · meta.feature_columns ·
                                   views training_set / inference_set
 lineup_pipeline.py               platinum.lineup_features · views *_lineup

 NOTEBOOKS   data_pipeline.build_game_features → feature_sets → run_models / backtest → reporting
 EXPERIMENTS elo_model / run_models → model_experiments → meta.model_experiments
```

### Build order (runbook)

The build is a DAG spread over several commands. A clean rebuild runs them in this order
(`PY` = the framework Python 3.12 interpreter):

| # | Command | Builds |
|---|---|---|
| 1 | `$PY -m src.statcast_download --start-year Y --end-year Y` | landing CSVs (only when adding Statcast) |
| 2 | `$PY -m src.fetch_mlb_games --seasons Y …` | `bronze.mlb_boxscore` (idempotent upsert) |
| 2a | `$PY -m src.mlb_lineups --seasons Y …` | `bronze.mlb_lineups`: MLB Stats API starting lineups, the source of `silver.lineup_actual` (step 6); `--compare` audits them against Retrosheet's lineups |
| 3 | `$PY -m src.warehouse --layers bronze silver` | Statcast append, `bronze.retro_*` from parquet, silver spine |
| 4 | `$PY -m src.retrosheet.pipeline --from-warehouse` then `$PY -m src.warehouse --layers silver` (re-matches `bronze.retro_games` to `silver.games`; use `--skip-download` instead when the raw game logs are on disk — they are not now) | crosswalk parquet → `silver.game_crosswalk` (the matcher reads `silver.games`, so silver is built on both sides of it) |
| 5 | `$PY -m src.player_xwalk` | `silver.player_xwalk` |
| 6 | `$PY -m src.lineup_pipeline --no-features` | `silver.lineup_actual` |
| 7 | `$PY -m src.warehouse --layers gold` | `gold.team_game_statcast` |
| 8 | `$PY -m src.pitch_plus` (or `--rolling-only`) | Stuff+/Location+ (a full run retrains the frozen graders; reproducible, see §7). Before step 9: the starter priors read career Stuff+ |
| 9 | `$PY -m src.player_features` | batter / pitcher / bullpen form, incl. the Stuff+-informed starter priors |
| 10 | `$PY -m src.team_strength` | `gold.team_strength`: Marcel-style run-differential prior + Elo with a starter adjustment (reads `silver.games`, `silver.game_boxscore`, and `bronze.retro_games` for 2015/2020) |
| 11 | `$PY -m src.weather` | `gold.game_weather`: Retrosheet game-time weather → temperature and wind categories (reads `bronze.retro_weather` through `silver.game_crosswalk`) |
| 12 | `$PY -m src.umpire` | `gold.umpire_game` (plate umpire's pre-game strikes-above-expected score and category; frozen expected-strike model on seasons ≤ 2021) and `gold.starter_edge_share` (starters' pre-game border-pitch share); reads `silver.pitches`, `silver.games`, `silver.game_boxscore`, `silver.game_crosswalk`, `bronze.retro_umpires` |
| 13 | `$PY -m src.pitch_tunnel` | tunneling (0–100 scale frozen on seasons ≤ 2021) |
| 14 | `$PY -m src.swing_decision` (or `--rolling-only`) | Swing Decision+ (a full run retrains the frozen models; reproducible, see §7) |
| 15 | `$PY -m src.warehouse --layers platinum` | `platinum.game_features`, allowlist, serving views |
| 16 | `$PY -m src.lineup_pipeline --features-only` | `platinum.lineup_features`, `*_lineup` views |
| 17 | `$PY -m src.odds_join` | odds tables |

`$PY -m src.warehouse --check` prints every table's freshness, layer by layer, with the
command that rebuilds it; `--auto` rebuilds the stale layers `warehouse.py` owns and lists
the rest.

### Adding a season

What 2026 needed (2026-10-09), in order:

1. Back up `data/warehouse.duckdb` (§9, gap 8).
2. Steps 1–2a for the season, then `$PY -m src.player_xwalk --refresh` (the register gains
   the season's debuts and their Retrosheet ids).
3. Odds: in `mlb-odds-scraper/`, run `scraper.py <first day> <last day> -t moneyline -o
   my_data_Y.json` from its own virtual environment (`venv/`, its `requirements.txt`; the
   framework Python lacks `aiohttp`). The python.org interpreter has no CA bundle, so set
   `SSL_CERT_FILE` to `certifi.where()` or every request fails certificate verification.
   Merge the new dates into `my_data.json` (keep a `my_data.pre-Y.json` copy).
4. Code rows: `player_features.LEAGUE_SEASON_CONSTANTS` and `stat_stability.WOBA_WEIGHTS`
   (recovered from Savant's leaderboard as its docstring describes).
5. Steps 3–17. The graders are frozen, so earlier seasons' rows are unchanged except for
   rounding-boundary flips (§9, gap 6); 2026 was checked table by table against the backup.
6. When Retrosheet publishes the season: raise `retrosheet.config.LAST_SEASON`, download
   and parse it (step 4 without `--from-warehouse`), rerun steps 4–17 for its weather and
   umpires (§9, gap 10), and run `$PY -m src.mlb_lineups --compare` to audit the season's
   lineups against Retrosheet's.

### Freshness semantics (`warehouse_meta.py`)

Every builder records the table it wrote in `meta.build_state` as a `TableBuild`: its source
files and their content fingerprint, the upstream tables it read, and its rebuild command.

- **ok** — its code is unchanged and no declared upstream was rebuilt later or is stale.
- **stale** — its own source changed, a source file is missing, or an upstream is newer or
  stale (staleness propagates down the DAG).
- **legacy** — built before provenance was tracked; it is reported, not guessed at. No
  table is legacy since the September 2026 rebuilds. The grader outputs
  (`gold.pitcher_game_plus`, `gold.swing_decision_game`) are ordinary tracked tables: the
  graders are frozen and retrain reproducibly.
- **untracked** — present in the warehouse with no build record.

Fingerprints hash each source file's bytes, so even a comment or docstring edit marks the
tables built from it stale. Bronze tables are raw data: editing a loader does not invalidate
data already ingested. The lazily materialised Statcast aggregates
(`gold.team_batting_statcast`, `gold.sp_game_statcast`, `gold.sp_platoon`) are reused only
while their own verdict is **ok**, so a rebuilt `silver.pitches` or `bronze.mlb_boxscore`
forces a recompute (which can move their float sums in the last digits). Data-quality gates write every rule to `meta.dq_results` and
raise `DataQualityError` on failure.

---

## 2. Modules

### Top level and notebooks

| File | Purpose |
|---|---|
| `src/notebooks/BaseballModel.ipynb` | Model notebook for the **v1** feature set: model search on a 60/40 time split, calibration, walk-forward, feature importance, 2024 out-of-sample predictions and the value-bet backtest. Thin: all logic lives in `src/`. |
| `src/notebooks/BaseballModelV2.ipynb` | The same notebook for the **v2** feature set (adds the lineup block and the team-strength columns, drops the starter tunneling scores): 2024 and 2025 out-of-sample predictions and backtests with a wider edge grid, plus the Elo-anchored model (`elo_model.py`) with its own walk-forward and backtest. |
| `src/notebooks/TuneWindows.ipynb` | Window-length sweep (`src.tune_windows`) with plots. |
| `src/notebooks/PitchTunnelViz.ipynb` | Six interactive Plotly views validating the tunneling metric; exports `docs/html/pitch_tunnel_viz.html`. |
| `src/notebooks/StatStability.ipynb` | Stat stabilization and predictive power (`src.stat_stability`): FanGraphs-style reliability curves (Cronbach's alpha and split-half), the "best speed" vs next-year wOBAcon sweep, first-K-games → next-N-games and season → next-season correlations. Thin: parameters and charts only. |
| `pyproject.toml` | Tool configuration only: pytest, mypy (strict + pydantic plugin), ruff. |
| `requirements.txt` | All pinned dependencies (runtime + tests/type-checking/linting), pinned to the verified environment. |
| `docs/markdown/` | This file, `LINEUP_REDESIGN.md` (status banner at the top), the model/hyperparameter/loss study `model_optimization_2026-09-27.md` (with addenda, including the 2026-09-30 weather test), the free-data-source research and integration plan `data_sources_research_2026-09-30.md`, the latest DQ scorecard `dq_scorecard_2026-09-26.md` (8.5/10, PASS with caveats) and the historical one (`dq_scorecard.md`, 2026-08-18). |
| `docs/html/` | The exported tunneling viz, the latest DQ audit report (`dq_audit_report_2026-09-26.html`) and the historical one (`dq_audit_report.html`). |

### Foundations

| Module | Purpose |
|---|---|
| `config.py` | `ProjectSettings` (paths derived from the repo root, never the working directory; `n_jobs`; DuckDB threads; warehouse override) read from `BASEBALL_N_JOBS`, `BASEBALL_DUCKDB_THREADS`, `BASEBALL_WAREHOUSE`; `get_logger`. |
| `sql_helpers.py` | SQL text helpers shared by the builders: `sql_in_list`, `table_exists`, typed scalar fetches, the lag-1 rolling generator (`RollingWindowSpec`, `rolling_table_sql`) and the box-score starting-pitcher CTE. |
| `warehouse_meta.py` | Build provenance (`TableBuild`, `record_build`, `materialize_table`), freshness evaluation, ingest log and data-quality gates. |
| `functions.py` | Pure sabermetric formulas (rates on PA / batters faced, WHIP, FIP…), innings-pitched notation, canonical swing/whiff description sets, batting-order PA weights, American-odds conversion and the lag-1 rolling-mean helper. No I/O. |
| `teams.py` | Team identity maps across Statcast abbreviations, Retrosheet codes and MLB full names. |
| `lightgbm_params.py` | Validated `LightGBMParams` for the pitch-level graders (deterministic fits), the grader freeze `GRADER_LAST_TRAINING_SEASON` (2021) and `frozen_categories`. |
| `pitch_trajectory.py` | Constant-acceleration flight-time SQL shared by tunneling and Stuff+ (kept separate so editing one builder never invalidates the other's provenance). |

### Warehouse and ingest

| Module | Purpose |
|---|---|
| `warehouse.py` | Connection helper, bootstrap (schemas, macros, `meta`), one builder per silver/gold/platinum table, the pre-first-pitch feature allowlist (`feature_columns`), serving views, table contracts and the CLI (`--layers`, `--check`, `--auto`, `--validate`, `--list`, `--replace-statcast`). Statcast landing files are appended (unseen `game_pk`s only); a full replace needs `--replace-statcast`. |
| `statcast_download.py` | Downloads Statcast from Baseball Savant in date chunks to landing CSVs, with retries. |
| `fetch_mlb_games.py` | MLB Stats API schedule + boxscore/linescore → `bronze.mlb_boxscore` for every official regular-season game (`Final` or `Completed Early`, i.e. rain-shortened). Payloads are validated by strict Pydantic models; starter = the pitcher credited with the game start (`gamesStarted`), else the first to appear — never the longest outing, which swaps in the reliever when a starter is knocked out early. Idempotent, and games already stored are skipped before any boxscore is requested. |
| `mlb_lineups.py` | MLB Stats API boxscore starters → `bronze.mlb_lineups` (one row per game, side and slot; a starter's `battingOrder` is a multiple of 100 and his first `allPositions` entry is where he started), kept only when both sides list nine distinct starters in slots 1–9. The project's lineup source since 2026-10-09 (`lineup_pipeline` builds `silver.lineup_actual` from it), replacing Retrosheet's, which publish a season only after it ends. `--compare` (`retrosheet_agreement`) audits it slot by slot against Retrosheet's lineups (`bronze.retro_lineups` through the game and player crosswalks): on 2016–2025 every one of 393,498 slots names the same batter, and the only position differences are Ohtani's 65 two-way starts (MLB lists him as the pitcher, Retrosheet as the DH). Statcast's batting order (first nine plate appearances) disagrees with both on 226 of 23,931 checked 2021–2025 team-games, every one a substitute batting in the starter's slot. |
| `player_xwalk.py` | Chadwick register → `bronze.chadwick_register` → `silver.player_xwalk` (MLBAM-keyed, most complete row wins duplicates), uniqueness and coverage reports. |
| `odds_join.py` | Validates and flattens the SBR moneyline feed, removes the vig, flags price pairs that are not a real two-sided price (`open_invalid` / `close_invalid`: placeholders such as BetMGM's -10000/-10000 opens, a side recorded as 0, implied probabilities summing outside 1.00–1.10; raw odds kept), drops "closing" lines captured after first pitch (open-to-close move > 0.15 in no-vig probability), and takes the median of the `close_usable` books only — a valid close with a valid open to check it against — so flagged prices never reach the consensus or the backtest; and matches games on park-local date + franchise codes, telling a doubleheader's games apart by start time (one feed game per MLB game). The feed's doubleheaders were repaired on 2026-09-25: the vendored scraper keyed games by team pair, so game 2 overwrote game 1; it now keys by SBR `gameId`, and the original feed is kept as `mlb-odds-scraper/my_data.pre-doubleheader-fix.json`. Writes `silver.odds_book_lines`, `gold.odds_by_game`, `platinum.game_odds`. The game tables carry `open_home_prob_novig`, the median no-vig opening price (a pre-game input, unlike every closing column). |
| `retrosheet/config.py` | Seasons, URLs, expected game counts and the 161-field game-log layout. |
| `retrosheet/download.py` | Game-log archives with retries; `DownloadResult` log rows. |
| `retrosheet/parse.py` | Game logs → games, game_info, umpires, lineups, team batting/pitching/fielding, parks (event tables emitted empty). |
| `retrosheet/validate.py` | Hard errors (ids, dates, teams) and warnings; `ValidationResult` with typed stats. |
| `retrosheet/match.py` | Tiered Retrosheet → `game_pk` matching with greedy one-to-one assignment. A doubleheader's games are numbered by start time, not `game_pk` (the second game has the smaller id in about half of them). |
| `retrosheet/report.py` | `MatchingStats` and the matching report. |
| `retrosheet/pipeline.py` | Orchestrates download → parse → validate → match → report; `--from-warehouse` re-matches the stored `bronze.retro_games` when the raw game logs are gone. |
| `retrosheet/events.py` | Event files → play-by-play, substitutions, starting lineups and weather in `bronze.retro_*`. |
| `retrosheet/verify_crosswalk.py` | Independent round-trip audit of `silver.game_crosswalk` against `bronze.retro_games` and `silver.games`. |

### Gold feature builders

Each exposes `*_sql()` generators, `build_*` executors that record their build, a typed
quality report enforced as a gate, a benchmark where useful, and a CLI (`--check`, plus
`--rolling-only` / `--features-only` where a partial rebuild makes sense).

| Module | Tables | Notes |
|---|---|---|
| `player_features.py` | `gold.batter_game_stats`, `gold.pitcher_game_stats`, `gold.bullpen_game_stats` | Season-to-date, recent, career and platoon form. `*_eb` columns shrink season rates toward the player's career, itself shrunk toward the season's league constants (`LEAGUE_SEASON_CONSTANTS`). Season cFIP. Starter `*_eb_stuff` columns move the prior mean by career Stuff+ (slopes fitted on seasons ≤ 2021); measured in the Elo model 2026-09-27 and not adopted (2022–25 confirmation +0.00003). |
| `pitch_plus.py` | `gold.pitcher_game_plus`, `gold.pitcher_rolling_plus_metrics` | Stuff+ (physics only: location-residual approach angles, fastball reference per batter side, seam-shifted wake = measured-vs-movement spin-axis deviation from 2020 plus spin efficiency; graded hand-neutral against a fixed same-/opposite-hand mix) and Location+ (location + count) from a two-stage outcome model: 5-class LightGBM plus `E[xwOBA | contact]`, priced by empirical run-value tables. Scaled within season. Frozen on seasons ≤ `lightgbm_params.GRADER_LAST_TRAINING_SEASON` (2021): training, run values and approach-angle residual means. |
| `tunnel_gate.py` | — (read-only) | Pitch-level gate for tunneling: nested LightGBM models on consecutive pitches of a plate appearance (current pitch → + sequencing → + tunnel geometry), trained ≤ 2021 and scored on later seasons by log loss with a date-block bootstrap, for whiff per swing, chase and CSW. `python -m src.tunnel_gate`. |
| `pitch_tunnel.py` | `gold.pitch_tunnel_game`, `gold.pitch_tunnel_rolling` | Commit-point reconstruction of average pitch shapes; primary-fastball pairs scored by late break over release + commit separation. Anchor and best/worst-pair ties break deterministically. The 0–100 scale and percentiles are frozen on seasons ≤ 2021 (`GRADER_LAST_TRAINING_SEASON`). |
| `swing_decision.py` | `gold.swing_decision_game`, `_rolling`, `_lineup` | Swing vs take run-value models; decision value = EV(chosen) − EV(alternative). The lineup aggregate is slot-weighted and NULL below 7 contributing hitters. Frozen on seasons ≤ 2021: training and the 100/+10 scale. |
| `team_strength.py` | `gold.team_strength` | Cross-season team strength per game, recorded before the game: a Marcel-style run-differential prior (previous three seasons weighted 5/4/3, regressed toward 0) blended with the season-to-date run differential, and FiveThirtyEight-style Elo (home +24, one-third reversion between seasons, margin-of-victory multiplier) with a starter adjustment from rolling Game Score v2. Parameters tuned on seasons ≤ 2021 (`--tune`). |
| `weather.py` | `gold.game_weather` | Game-time weather per game from Retrosheet (recorded at first pitch, wind direction already field-relative): temperature category (`dome`, `cold` < 55 °F, `cool` < 70, `mild` < 80, `warm` < 90, `hot`) and wind category (`dome`, `unknown` = a varying or calm wind per MLB's record, or `out`/`in`/`across` × `light` < 10 mph / `strong`). Also the model columns' definitions: 0/1 indicators (one dome indicator, under temperature), the matchup power gap (barrel-rate differences) and each indicator × the power gap and × Elo log-odds. Tested 2026-09-30, not adopted. |
| `umpire.py` | `gold.umpire_game`, `gold.starter_edge_share` | Plate-umpire tendency: a frozen LightGBM expected-strike model (location, zone height, hands, count; seasons ≤ 2021) gives each taken pitch's strike chance; residuals are measured against the league on earlier dates of the season (shrunk toward the previous season's mean), and an umpire's pre-game score is his recency-weighted residual per 100 taken pitches over earlier plate games (half-life 365 days), shrunk toward 0 by 1,200 taken pitches; both tuned on 2017–2021 (`--tune`), which made the scores calibrated (slope 1.02 in 2017–21, 1.03 in 2022–25, against 0.82 for the first career-equal version). Five categories on fixed thresholds (≥ +1.5 most pitcher-friendly, ≥ +0.5, ≥ −0.5 neutral, ≥ −1.5, below: most hitter-friendly). Starters' pre-game border share: career share of pitches in Savant's shadow region (67–133% of the zone half-size), shrunk toward the 2016–2021 league share (1,326 pitches). Model columns: 5 category indicators, the pitcher-friendly flag `umpire_pitcher_friendly_flag` (score ≥ +0.5), the score, the border-share gap and score × gap. Tested 2026-09-30, not adopted. |
| `lineup_pipeline.py` | `silver.lineup_actual`, `platinum.lineup_features` | Clean nine-vs-nine starting lineups from the MLB Stats API (`bronze.mlb_lineups`, every season; `team_code` is the Retrosheet code, `retro_id` comes from the player crosswalk, and a pitcher batting from 2022 on — Ohtani's two-way starts — is the DH, as Retrosheet records it); lineup wOBA/xwOBA/shape, platoon projection against the opposing starter's hand, starter and bullpen blocks, `net_matchup_woba`. Its gate checks the lineups against Statcast: away leadoff = Statcast's first batter, and both Retrosheet's (through the game crosswalk, which weather and umpires still read) and the box score's starter = Statcast's first pitcher; home leadoff differences are reported only (a starter hurt fielding the top of the 1st never bats). |

### Features

| Module | Purpose |
|---|---|
| `statcast_aggregates.py` | Data access for the features: per-game Statcast sums/counts in DuckDB (`gold.team_game_statcast`, `team_batting_statcast`, `sp_game_statcast`, `sp_platoon`), the lazy gold cache (reused only while its freshness verdict is `ok`, so a rebuilt `silver.pitches` or `bronze.mlb_boxscore` forces a recompute), optional gold loaders and starter handedness. |
| `data_pipeline.py` | `build_game_features(windows) -> FeatureArtifacts`: team games → lag-1 rolling team rates → rest/density, Pythagenpat, bullpen usage, starter Statcast, Stuff+, tunneling, starter-vs-lineup matchup, batting platoon matchup, lineup Swing Decision+, cross-season team strength (`gold.team_strength`), game-time weather categories and their interactions (`gold.game_weather`, `add_weather`), the plate umpire's tendency with the starters' border shares (`gold.umpire_game`, `gold.starter_edge_share`, `add_umpire`). Every block is joined as `home_*`/`away_*` + `*_diff`, and every merge is fan-out guarded (`MergeFanOutError`). Lazy notebook attributes `game_features`, `raw_games`, `team_games`. |

### Modeling

| Module | Purpose |
|---|---|
| `feature_sets.py` | The curated `v1`/`v2` `FeatureSet`s built from named groups (window-aware; `v2` has no tunneling since 2026-09-27: the tunnel gate failed and dropping the 8 columns was neutral, +0.00002 Brier, CI ±0.0006), `prepare_model_frame` (`exclude_months`, default March–May; `is_win_home` label), the opt-in `TEAM_STRENGTH_COLUMNS` group (`include_team_strength`), the opt-in weather groups `WEATHER_GROUP_COLUMNS` (`weather_groups`: indicators, power, favorite) and umpire groups `UMPIRE_GROUP_COLUMNS` (`umpire_groups`: categories, flag, border), in no default set and the leakage guard `require_pre_game_features` against `meta.feature_columns`. |
| `run_models.py` | `ModelSpec` registry (LDA, Logistic, XGBoost, LightGBM, CatBoost, RF, GBM, HGB, AdaBoost, MLP), `run_all_models → ModelSearchResult` (search → calibrate → Brier-weighted booster ensemble → shrinkage → selection-slice pick; one calibration point, `calibrate_prefit`), `walk_forward_validation`, per-game `walk_forward_predictions`, `build_calibrated_ensemble` with `default_ensemble_estimators(capacity)` (`stumps` = depth-1 trees, default since 2026-09-27; `shallow` and `deep` = earlier presets; `BoosterCapacity` sizes the regularised boosters). |
| `calibration_metrics.py` | Reliability tables with counts and binomial SEs; Brier decomposition, ECE and MCE; `paired_brier_difference` (game-by-game comparison of two models on identical games, bootstrap by date, pre-registered adoption rule); `calibration_slope_intercept` (logistic calibration line). |
| `elo_model.py` | Elo-anchored compact model: an L2 logistic regression (C = 0.01, chosen on 2017–2021) on Elo's log-odds plus twelve pre-game differences (blended run differential, lineup wOBA/xwOBA and matchup, starters' shrunk xwOBA allowed, K−BB% and career Stuff+, innings, bullpen FIP, rest). Walk-forward by season (fit on all months of earlier seasons), scored June–September; inputs from `platinum.game_features` are checked against the pre-game allowlist. `python -m src.elo_model` prints the evaluation. `MarketPriorLogistic` uses the no-vig opening line as a fixed offset (tested 2026-09-27: does not beat the opening line alone; not adopted). |
| `model_experiments.py` | Pre-registered experiments with tracking: Pydantic `ExperimentSpec`/`ValidationProtocol`/`ExperimentResult`, the `compact` (Elo-anchored model variants), `v2` (booster presets, leaf sizes, all-months training) `market` (opening line alone / as a feature / as a prior, scored 2022–2025) and the feature-family suites (`FeatureFamily`: the same model with and without a block of optional columns) `weather_compact` / `weather_v2` (weather categories alone, + power interactions, + Elo interactions, + both) and `umpire_compact` / `umpire_v2` (umpire categories, the pitcher-friendly flag, border-pitcher terms, categories + border) catalogs, walk-forward scoring on June–September (choose on 2017–2021, confirm on 2022–2025, adoption rule in both), results in `meta.model_experiments`. `python -m src.model_experiments --suite compact|v2|market|weather_compact|weather_v2|umpire_compact|umpire_v2 [--only NAME …] [--record]`, `--history`. |
| `probability_objectives.py` | Brier-score training objectives: `BrierLogisticRegression`, the LightGBM custom objective and `BrierLightGBMClassifier` (tested 2026-09-27: no gain over log loss). |
| `backtest.py` | Season out-of-sample predictions and the value-bet backtest against the consensus closing line. |
| `reporting.py` | All console reports and plots: leaderboard, ROC/reliability curves, calibration, walk-forward, feature importance, backtest, window sweep. |
| `tune_windows.py` | Window sweep scored by walk-forward Brier on the prepared model frame and curated feature set. |
| `stat_stability.py` | Analysis only (read-only, never feeds the model). A registry (`STATS`, `available_stats()`) of every stat in the warehouse, each the mean of a per-event value: Statcast measurements per pitch / batted ball / swing, derived rates (K%, BB%, wOBA, xwOBA, wOBAcon, barrel%, whiff%, chase%, CSW%…) and per-game grades (Stuff+, Location+, tunnel scores, Swing Decision+). `stabilization` (Cronbach's alpha and Spearman–Brown split-half vs sample size over player-seasons) with `stabilization_point`; `predictive_power` (Pearson r with a Fisher-z interval between a stat over a player's first K games and a target over the next N games, or season → next season; `TopPercent` and `SampleBin` options); `threshold_curve` ("best speed" sweep); `plot_stabilization` / `plot_prediction` in a minimal style (red dashed reference lines at alpha 0.5 and 0.7); `plot_stabilization` layout options: `title_loc`, `reference_legend`, `mark_crossings` (dots the first sample reaching each reference level), `x_scale="log"`, `x_max`, `line_width`. `plot_stabilization_options` draws the alpha curves once per layout (`StabilizationPlotOption`: end labels, legend, marked points, log axis, first 150 events, references at 0.6/0.8, thin lines), each with a centred title and a legend for the reference lines. `plot_stabilization_grid` draws one small panel per stat (`columns`, default 5, tight layout; alpha solid, split-half dotted, red reference lines, one shared legend), readable for all 62 batter stats at once. `plot_prediction_grid` does the same for predictive power: one panel per stat (or per sample-size `bin`), correlation with its 95% interval shaded, optional `series` lines, a shared y-axis and legend. Both grids share one layout (`_grid_layout` / `_finish_grid`) and are only as wide as their panels when there are fewer than `columns`. Beyond 8 series, lines cycle dotted then dash-dot (`series_style`) so every stat stays distinct. `unregistered_pitch_columns` flags new Statcast columns. Events and games are ordered by start time (doubleheader `game_pk`s often run backwards). Validated 2026-10-01: the reliability, pairing and correlation maths match an independent implementation to machine precision, and the stat definitions match Baseball Savant's 2024 leaderboards within rounding for AVG/OBP/SLG/BABIP/K%/BB%/xwOBAcon, exit velocity and launch angle (bunts excluded), barrel%/hard-hit%, batted-ball types and the swing/zone/chase/whiff/contact rates (Savant's swing set). wOBA, wOBAcon and xwOBA use season weights (`WOBA_WEIGHTS`, recovered from Savant's 2016–2025 leaderboards; median gap to Savant's wOBA 0.0004–0.0006 since 2021, against 0.007–0.017 for Statcast's fixed per-pitch `woba_value`). Known by-definition differences: bat speed/swing length average all tracked swings; sweet-spot% half-counts the rounded 8° and 32°; first-pitch strike% is ~0.1 pt from Savant. CLI `--list`, `--stabilize`. |

### Tests (`tests/`, 445 tests)

Synthetic in-memory DuckDB fixtures and small frames — no warehouse file, no network.

| File | Covers |
|---|---|
| `test_leakage.py` | Lag-1 rolling never includes the current game; season resets. |
| `test_functions.py` | Formulas, rate denominators, description sets, odds conversion, innings notation. |
| `test_config.py`, `test_sql_helpers.py`, `test_warehouse_meta.py` | Settings validation, SQL helpers, provenance/freshness convergence, a cached aggregate rebuilt once its upstream is, DQ persistence, `materialize_table`. |
| `test_player_features.py`, `test_bullpen_features.py`, `test_sp_rest_days.py` | Player/bullpen form and starter rest; Stuff+-informed starter priors and the weighted slope. |
| `test_pitch_plus.py`, `test_lightgbm_params.py` | Rolling SQL, feature SQL, outcome classes, approach-angle residual, run-value pricing, season scaling, start-only join, quality gates, frozen graders (a later season leaves earlier grades bit-identical), deterministic LightGBM, frozen categories, hand-neutral Stuff+ (a pitch grades the same whichever batter it met), optional spin-axis input. |
| `test_tunnel_gate.py` | Consecutive-pitch pairs, outcome filters, per-row log loss, date-block interval, gate verdict. |
| `test_pitch_tunnel.py` | Trajectory reconstruction, rolling SQL, deterministic tie-breaks, pipeline join, frozen scale and percentiles. |
| `test_swing_decision.py` | Decision SQL, per-game aggregation and plus scale, rolling SQL, lineup aggregate and thin-lineup guard, pipeline join, frozen models and scale. |
| `test_mlb_lineups.py` | Starters picked by `battingOrder` (substitutes and non-batters ignored), the starting position from `allPositions`, a raw non-numeric position code kept, a side without nine clean slots dropping the game, unknown payload fields ignored, idempotent loading, and the per-season agreement counts. |
| `test_lineup_pipeline.py`, `test_player_xwalk.py` | Lineups built from the MLB API rows (Retrosheet team codes, the two-way DH rule, retro ids from the player crosswalk), the completeness gate and features, the Statcast agreement check (a swapped crosswalk link is flagged; home vs away leadoff); crosswalk conform, dedup, coverage and ingest. |
| `test_fetch_mlb_games.py`, `test_odds_join.py`, `test_retrosheet.py` | Payload models, starter identification, `Completed Early` games kept, stored games never re-downloaded, idempotent loads; odds flatten/consensus/doubleheader match; Retrosheet parse/validate/match (doubleheaders numbered by start time)/events/verification, crosswalk from the warehouse. |
| `test_modeling.py` | Feature sets and leakage guard, model-registry search spaces, ensemble/shrinkage helpers, walk-forward (aggregate and per-game), calibration metrics and the paired Brier test, backtest arithmetic, window candidates. |
| `test_elo_model.py` | Logistic layer, walk-forward never seeing its own or later seasons' results, June–September scoring, pre-game allowlist guard. |
| `test_model_experiments.py`, `test_probability_objectives.py` | Protocol periods, recency weights, catalog builders (valid probabilities, season helper ignored), scoring and adoption, calibration line, tracking round-trip; Brier gradient/Hessian vs finite differences, Brier logistic fit, weighted rows, LightGBM Brier classifier. |
| `test_team_strength.py` | Game Score v2, Marcel weights/regression, a season never informing its own prior, lag-1 blend, Elo zero-sum updates, home edge, reversion, pre-game values unaffected by the game's own result, starter adjustment sign. |
| `test_weather.py` | Category boundaries (each lower edge belongs to the warmer / stronger category), dome override, unknown direction, unmatched games, quality gates, indicator and interaction arithmetic, the pipeline join, opt-in feature groups, and that a weather experiment never sees the groups it leaves out. |
| `test_umpire.py` | Category thresholds, shrinkage recovering a known between-group variance, the league adjustment using only earlier dates and the previous season, career sums that exclude the row itself, recency-weighted scores against an explicit weighted sum, the score-fit slope, umpire scores (debut = 0, ranking, an out-of-sample game's own calls never moving its score, untracked games still rated), the shadow-region boundaries, feature arithmetic, the pipeline join, opt-in groups and the umpire suites. |
| `test_stat_stability.py` | Cronbach's alpha and split-half against the theoretical reliability of simulated talent + noise (≈ 0 for pure noise), first-n events and player thresholds, games ordered by start time (doubleheaders), season wOBA weights and the missing-season guard, stabilization points, top-percent aggregation, Fisher-z intervals, in-season windows never sharing a game with their horizon, consecutive-season pairing, sample bins, every registered stat binding to the schema, the unregistered-column guard, an end-to-end K% run on a tiny warehouse, and the plots (end labels vs legend, unit labels, red dashed reference lines, the minimal frame and white background, no red series colour, every plot option alpha-only, centred and minimal with a reference legend, crossing points, zoom and log axis, a refused chart for a method the curves lack, negative reliabilities kept visible, distinct styles for many series, the 5-column stabilization and prediction grids). |

---

## 3. Warehouse inventory

Row counts from the live warehouse (2026-10-09, after adding 2026).

| Layer | Table (rows) |
|---|---|
| **bronze** | `statcast_pitches` (7,567,911) · `mlb_boxscore` (24,295) · `mlb_lineups` (437,310) · `chadwick_register` (526,894) · `retro_games` / `retro_game_info` / `retro_weather` (25,193) · `retro_batting` / `retro_fielding` / `retro_pitching` (50,386) · `retro_lineups` (453,474) · `retro_umpires` (151,158) · `retro_parks` (48) · `retro_events` (2,292,073) · `retro_event_starts` (489,262) · `retro_substitutions` (291,666) |
| **silver** | `games` (24,295, spine) · `teams` (32: 31 franchise names, plus the Athletics' 2025 name "Athletics" under the same team id) · `team_game` (48,590) · `game_boxscore` (24,295) · `pitches` (7,184,424) · `game_crosswalk` (25,193) · `player_xwalk` (23,696) · `lineup_actual` (437,310) · `odds_book_lines` (82,653) |
| **gold** | `team_game_statcast` / `team_batting_statcast` / `sp_game_statcast` (48,590) · `sp_platoon` (95,843) · `batter_game_stats` (500,303) · `pitcher_game_stats` / `bullpen_game_stats` (48,590) · `pitcher_game_plus` / `pitcher_rolling_plus_metrics` (48,590) · `pitch_tunnel_game` / `pitch_tunnel_rolling` (48,412) · `swing_decision_game` / `swing_decision_rolling` (500,971) · `swing_decision_lineup` (48,590) · `odds_by_game` (15,743) · `team_strength` / `game_weather` / `umpire_game` (24,295) · `starter_edge_share` (48,590) |
| **platinum** | `game_features` (24,295 × 555: 554 pipeline columns, incl. 40 weather and 11 umpire columns, + `_built_at`) · `lineup_features` (24,295 × 65) · `game_odds` (24,295 × 19, incl. the no-vig opening line `open_home_prob_novig`) · views `training_features` / `training_labels` / `training_set` (16,046) · `inference_set` (empty) · `training_set_lineup` / `inference_set_lineup` |
| **meta** | `build_state` · `pipeline_run` · `ingest_log` · `dq_results` · `feature_columns` (444-column allowlist) · `model_experiments` (experiment tracking, one row per experiment and period) |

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
- **Frozen graders.** Stuff+/Location+ and Swing Decision+ train on seasons ≤
  `lightgbm_params.GRADER_LAST_TRAINING_SEASON` (2021) and take every reference statistic
  from them: run-value prices, approach-angle residual means, the Swing Decision+ scale and
  the category lists. Grades from 2022 on are out-of-sample, and ingesting a season never
  re-grades history (tested: appending a later season leaves earlier grades bit-identical).
  LightGBM fits are deterministic and the training sample is drawn from rows in pitch order.
  The tunneling 0–100 scale (league mean and SD) and tunnel percentiles are fixed on the
  same seasons' starts.
- **Weather.** `gold.game_weather` is Retrosheet's record at first pitch, so the weather
  columns are pre-game for these first-pitch models but would leak for a prediction made
  hours earlier (at the opening line), which needs a forecast instead.
- **Umpires.** The plate umpire is assigned before the game. His score uses only his earlier
  plate games, measured against the league on earlier dates; starters' border shares use
  earlier starts only. As with the graders, the expected-strike model and both shrinkage
  constants are fit on seasons ≤ 2021 (the umpire recency weighting is tuned on 2017–2021), so
  2016–2021 scores are in-sample and 2022 on are not.
- **Market data.** Only the opening line (`open_home_prob_novig`, posted before the game)
  may be a model input, and only in the opt-in `market` experiments; closing lines are
  benchmarks and backtest prices, never inputs.
- **Model choice.** `run_all_models` picks its winner on the selection slice, and every
  `model_experiments` change is chosen on 2017–2021 (2022–2023 for the market suite) and
  must be confirmed on the later seasons; no test season informs a choice.
- Known full-sample quantities (see §7): starter handedness (`mode(p_throws)`), plus
  in-sample grades for 2016–2021. They describe pitch context, not outcomes of the modeled
  games.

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
  runs in strict mode with the Pydantic plugin and reports 0 errors. `Any` appears only where
  arbitrary keyword arguments pass through to LightGBM or scikit-learn
  (`probability_objectives.py`, `model_experiments.py`, one test double); untyped
  third-party estimators are otherwise reached through `Protocol`s (`ProbabilityModel`), and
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
2. **Training covers June to the end of the regular season** (`EARLY_SEASON_MONTHS` drops
   March–May), so it includes a few early-October games; model evaluation scores
   June–September only (`elo_model.SCORED_MONTHS`). **Ties are kept in notebook training**
   (16,047 rows, 2016–2026);
   `platinum.training_set` excludes the one tie (16,046 rows).
3. **Model selection in `run_all_models`** uses the selection slice (the last 20% of the
   training rows), never the test set, so every test Brier is an honest single-split holdout
   score (changed 2026-09-27; it used to pick by test Brier). Walk-forward remains the
   season-by-season estimate.
4. **Deterministic builds.** SQL tie-breaks are explicit. DuckDB's parallel float aggregation
   still sums in thread-dependent order, which occasionally flips a rounded value: between
   default-thread runs about 10 `gold.swing_decision_lineup` rows move by 0.1.
   `BASEBALL_DUCKDB_THREADS=1` is reproducible run to run, but its values in those rows
   differ from the original multi-threaded build. The September 2026 rebuild installed a
   verified default-thread build that equals the original warehouse except for the
   tunneling fix.
5. **Grader retraining is explicit** (`--rolling-only` rebuilds downstream tables without
   retraining). Every grader retrains bit-identically on the same data (verified 2026-10-04:
   two Stuff+ builds, and in-memory re-grades of Location+, Swing Decision+ and the
   umpire's expected-strike model). Stuff+ needed a fix for that: its fastball-difference
   and approach-angle inputs are float averages that DuckDB's parallel aggregation summed in
   a different order each run, which became a median 0.3-point (max 5) per-start difference.
   `pitch_plus.grade_pitcher_games` now reads its inputs on one DuckDB thread
   (`single_threaded`); the grades are then identical across builds and for any
   `BASEBALL_N_JOBS` (checked with 1 and 4). Stuff+ is still sensitive to its training data: adding 30
   rain-shortened games to 2016–2021 moved per-start Stuff+ by a median 0.9 points
   (correlation 0.938, including that noise; Location+ 0.992, Swing Decision+ 0.996).
6. **CatBoost writes no training logs** (`allow_writing_files=False`).
7. **CPU cap.** Model search, permutation importance and the walk-forward ensemble all use
   `BASEBALL_N_JOBS` (default 4). Capping the ensemble boosters was verified (September 2026,
   with the then-default `deep` preset) to leave the walk-forward Brier and the 2024
   predictions bit-identical to all-core training.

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
$PY -m src.elo_model                     # Elo-anchored model: walk-forward vs Elo alone
$PY -m src.model_experiments --suite v2 --record   # run and record an experiment suite
$PY -m src.model_experiments --history   # every recorded experiment
$PY -m src.tunnel_gate                   # pitch-level tunneling gate (read-only)
$PY -m pytest -q                         # 445 tests
$PY -m mypy src tests                    # strict type check
$PY -m ruff check src tests && $PY -m ruff format --check src tests   # notebooks included
```

Use the framework Python 3.12 (it has duckdb, catboost, lightgbm and the pinned stack).

---

## 9. Known gaps and technical debt

1. **No model beats the market.** Figures are June–September walk-forward Brier; the full
   evidence is in `docs/markdown/model_optimization_2026-09-27.md` and
   `meta.model_experiments`. They were recorded before the 2026-10-04 rebuild that added the
   51 rain-shortened games and fixed one doubleheader's Retrosheet link; after it the
   Elo-anchored model scores 0.23973 against Elo's 0.24024 on 2017–2025 (Δ −0.00051, 6/8
   seasons), against 0.23979 / 0.24033 before.
   - **Best model: the Elo-anchored compact model** (`elo_model.py`). Before that rebuild it
     scored 0.23818 on 2017–2021 and 0.24141 on 2022–2025, and 0.23980 on 2017–2025 against
     0.24033 for Elo alone (paired Δ −0.00055, 6/8 seasons).
   - **The V2 ensemble.** With the `stumps` walk-forward boosters (adopted 2026-09-27) it
     averages 0.2415 per season (2017–2025, V2 notebook), down from 0.2446 with the original
     `deep` boosters. It still adds nothing on top of the Elo-anchored model: its stacking
     weight is ≈ 0. v1 has not been re-measured since the booster change.
   - **The market.** The no-vig opening line alone beats the Elo-anchored model on 2022–2025
     games with odds (−0.00055 on 2022–23, −0.00109 on 2024–25), and the closing line is
     better still. Using the opening line as the model's prior or as a feature never beat
     the line by itself.
   - **2025** was the hardest season for every forecaster: market 0.2447, Elo 0.2457.
   - **Backtest.** The 2024–2025 value-bet backtest still loses after the vig: in the
     probability band 0.4–0.6 with no minimum edge, V2 returns −6.2% on 1,338 bets and the
     Elo-anchored model −6.0%.
   - The model search, loss functions (Brier vs log loss), splines, interactions, recency
     weighting, recalibration and stacking were all tested without gain. The remaining
     headroom is information the model lacks, such as projected lineups (gap 2).
   - (Before the 2026-09-25 starter fix, the walk-forward read ~0.2428, because the old
     longest-outing starter leaked the result.)
2. **No live inference path.** `platinum.inference_set` is empty and there is no expected-
   lineup model (redesign Phases 5–6).
3. **Retrosheet events feed no features.** Weather (`gold.game_weather`, 40 columns) and
   umpire tendency (`gold.umpire_game` / `gold.starter_edge_share`, 11 columns incl. the pitcher-friendly flag) are in
   `platinum.game_features` but in no model: tested 2026-09-30, neither passed in the
   Elo-anchored model or V2 (`model_optimization_2026-09-27.md`, weather and umpire
   addenda).
4. **Full-sample constants** in starter handedness (§4). The graders and the tunneling scale
   are frozen on 2016–2021, so those seasons' grades are in-sample.
5. **Semantically different definitions** remain separate (§5): the flat FIP constant for
   team FIP, two starter rest features, starter platoon form without a season reset.
6. **Reproducibility limits.** Rounded SQL aggregates (notably `gold.swing_decision_lineup`) can flip at a rounding
   boundary between default-thread builds; order-deterministic aggregation
   (`sum(… ORDER BY batting_order)`) would fix it at the cost of a one-time change in those rows.
7. **scikit-learn deprecation.** `CalibratedClassifierCV(cv="prefit")` is deprecated in 1.6
   and removed in 1.8. It now lives in one place, `run_models.calibrate_prefit` (warning
   silenced there). `FrozenEstimator` is a near-identical replacement (XGBoost's calibrated
   probabilities move ≤ 7e-8), not adopted yet to keep recorded results reproducible; switch
   it before upgrading.
8. **`warehouse.duckdb` is the only copy of Statcast** (the landing CSVs were deleted), and
   the Retrosheet game logs are no longer on disk (re-downloadable). Back the warehouse up.
9. **Lineups are MLB's starting lineups** (`mlb_lineups.py`, since 2026-10-09). The Statcast
   check in `lineup_pipeline` gates the away leadoff and both starters, which catches a
   shifted or mislabelled lineup but not a single wrong name further down one. Retrosheet
   is the independent audit (`--compare`): on 2016–2025 it agrees on every batter in every
   slot. The 2026-10-04 audit's suspected Retrosheet error, 2025-09-02 SF@COL (`game_pk`
   776486, Adames and Chapman batting 3rd–4th where Statcast shows Schmitt and D. Smith), is
   not one: MLB's official boxscore lists the same starters. Neither came to bat: Schmitt
   and Smith replaced them and took the game's 3rd and 4th plate appearances.
10. **2026 has no Retrosheet data yet.** Retrosheet publishes a season after it ends (its
    2026 files returned 404 on 2026-10-09), and `retrosheet.config.LAST_SEASON` is 2025.
    Until it does, 2026's 2,429 games have no game crosswalk, so no game-time weather or
    plate umpire; the weather and umpire quality gates count them as
    `games_awaiting_retrosheet` instead of failing. Neither feeds a model (gap 3). Lineups no
    longer depend on Retrosheet (gap 9), so 2026 has lineups and lineup features like every
    other season.
