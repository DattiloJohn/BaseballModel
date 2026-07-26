# BaseballModel — File Reference

What every file in this project does, and how data flows between them.

The model predicts **MLB home-team win probability**. It is a Statcast +
MLB-Stats-API model: ~19,390 regular-season games across 2016–2024 (2020 absent),
382 columns, evaluated by walk-forward validation on Brier score.

**DuckDB is the single source of truth.** `data/warehouse.duckdb` holds every
dataset in four layers (bronze → silver → gold → platinum). No CSV or Parquet file
is read anywhere in the feature path; external files are ingested once into bronze
and everything downstream is derived inside the database.

---

## Data flow at a glance

```
 EXTERNAL SOURCES              INGEST MODULES              WAREHOUSE LAYER
────────────────────────────────────────────────────────────────────────────────
 Baseball Savant   ──────→  StatcastData.py      ──→  bronze.statcast_pitches
 MLB Stats API     ──────→  fetch_mlb_games.py   ──→  bronze.mlb_boxscore
 Retrosheet logs   ──────→  retrosheet/pipeline  ──→  bronze.retro_* (9 tables)
 Retrosheet events ──────→  retrosheet/events.py ──→  bronze.retro_events/weather/…
 SBR odds JSON     ──────→  odds_join.py         ──→  silver.odds_book_lines
                                                       gold.odds_by_game
                                                       platinum.game_odds
                                   │
                            warehouse.py  (bronze → silver → gold)
                                   │
                            data_pipeline.py  (feature engineering)
                                   │
                            platinum.game_features  →  run_models.py
```

---

## Top-level

| File | Purpose |
|---|---|
| `BaseballModel.ipynb` | **Main modelling notebook.** Loads `MLB` from `data_pipeline`, selects the feature columns, trains/compares models, runs walk-forward validation and feature importance, then backtests 2024 betting returns against the consensus closing line. Reads only from DuckDB. |
| `BaseballModelV2.ipynb` | **Lineup-level modelling notebook.** Mirrors `BaseballModel.ipynb` exactly, but merges `platinum.lineup_features` onto `MLB` and appends the 38 numeric lineup columns to `columns` (three cells marked `V2 ADDITION`; everything downstream is unchanged). This is the notebook that trains/evaluates the lineup redesign (Phase 4). Prereq: warehouse built through Phase 3. |
| `ARCHITECTURE.md` | This file. |
| `.gitignore` | Excludes `*.duckdb`, `data/raw/`, and the vendored `mlb-odds-scraper/` repo. |

---

## `src/` — pipeline modules

### Warehouse & data access

| File | Purpose |
|---|---|
| **`warehouse.py`** | **The warehouse builder and the definition of the layer architecture.** Creates the 5 schemas, SQL macros (`safe_div`, `american_to_prob`, `spray_angle`), and the `meta` tables that form the freshness contract. `build_bronze/silver/gold/platinum()` construct each layer; `connect()` is the shared connection helper every other module uses. CLI: `python -m src.warehouse --layers all`, `--list`. |
| **`data_pipeline.py`** | **The feature engineering engine — the largest and most important module.** Reads Statcast from `silver.pitches` and games from `bronze.mlb_boxscore`, builds every model feature, and exposes the result as `MLB`. Contains the three DuckDB aggregate builders (team batting, SP per-start, SP platoon), all rolling/lag logic, and the `add_*` feature blocks (rest, Pythagorean, bullpen, SP Statcast, SP×lineup matchup). Uses PEP-562 lazy attributes, so `from src.data_pipeline import MLB` builds on first access rather than at import. |
| **`teams.py`** | **Canonical team identity maps.** Reconciles the three vocabularies (Statcast abbreviation, Retrosheet code, MLB full name). Previously duplicated in two modules that had silently diverged on `ATH`; consolidated here so that cannot recur. |
| **`player_xwalk.py`** | **Canonical player-identity crosswalk** — the player analog of `teams.py`. Ingests the Chadwick Bureau register into `bronze.chadwick_register` and conforms it to `silver.player_xwalk`, reconciling MLBAM ↔ Retrosheet ↔ FanGraphs ↔ bbref ids keyed on MLBAM. 100% join coverage of Statcast batters and Retrosheet lineup players. Phase 0 of the lineup redesign (see `LINEUP_REDESIGN.md`). CLI: `python -m src.player_xwalk [--refresh|--check]`. |
| **`lineup_pipeline.py`** | **`silver.lineup_actual`** (Phase 1) + **`platinum.lineup_features`** (Phase 3). `lineup_actual`: who actually started, one row per (game, side, batting slot), batter resolved to `mlbam_id` (`bronze.retro_lineups` → `game_pk` via crosswalk → `mlbam_id` via xwalk); only clean 9-vs-9 games pass the completeness gate; **100% coverage** (19,385/19,390; 5 gaps are suspended games below match threshold). `lineup_features`: **1 row/game, model-ready** — joins each lineup's 9 hitters + 2 SPs to their gold as-of rows and pivots to the hybrid representation: order-invariant PA-slot-weighted projected lineup wOBA/xwOBA + shape (top-3/bottom-3) + **platoon-aware** projection vs the opposing SP's hand, rich `home_SP_*`/`away_SP_*` blocks, and the flagship `net_matchup_woba`. Verified signal: home-win rate rises monotonically 45.8%→60.3% across `net_matchup_woba` quintiles. CLI: `python -m src.lineup_pipeline [--check] [--no-features]`. |
| **`player_features.py`** | **`gold.batter_game_stats` + `gold.pitcher_game_stats` + `gold.bullpen_game_stats`** — leakage-safe per-(player/team, game) form entering each game. **Bullpen** = the team relief corps' rolling FIP / K−BB% / HR9 / WHIP (boxscore team-pitching minus the starter, real innings; season-to-date + r30, min-10-IP guard, season cFIP) — adds bullpen *quality* to the existing bullpen *usage* (`bullpen_ip_*`). Face-valid (2022 Astros lowest bp_fip). Surfaced into `platinum.lineup_features` as **diffs-only** `bp_*_diff` (5 cols; the home/away absolute pairs were collinear noise, so unlike the lineup/SP blocks bullpen ships diffs-only); on the curated V2 set it lowers walk-forward Brier 0.2448→0.2443 and lifts AUC 0.5840→0.5856. (On the raw 259-col baseline it is redundant with `teamPitchingFIP` and does not help — evaluate on the curated set.) Rolling windows (season-to-date / r15 / r30 / career / platoon vs L-R) built with `ROWS BETWEEN … AND 1 PRECEDING` (the player-grain lag=1). **Hierarchical empirical-Bayes `*_eb` columns are what the model consumes**: season-to-date shrunk toward the player's CAREER rate, itself shrunk toward that season's FanGraphs league wOBA (`LEAGUE_CONSTANTS`) — so a veteran's opener falls back to his career, not league average. FIP/xFIP use the season-correct cFIP. Always populated; paired `*_pa` sample sizes. Batters from `silver.pitches` (401K rows); starters from the boxscore SP line (real IP) + Statcast (38.8K rows). Phase 2 of the lineup redesign. CLI: `python -m src.player_features [--table batter|pitcher] [--check]`. |
| **`functions.py`** | Pure sabermetric formulas (OBP, SLG, wOBA, FIP, xFIP, WHIP, hard-hit/barrel/GB rates…), the `empirical_bayes` shrinkage helper (regress a rate toward a prior with `k` stabilization trials — the player-feature robustness step), the canonical swing/whiff/CSW pitch-description sets, and the lagged rolling-average helper `add_team_rolling_average_with_lag`. No I/O — everything here is a testable function. |

### Ingest

| File | Purpose |
|---|---|
| **`StatcastData.py`** | Downloads Statcast pitch data from Baseball Savant in monthly chunks (`download_statcast_range`) and aggregates it to per-(game, team) rows. Aggregation streams **one chunk at a time** so the multi-GB corpus never sits in memory. Largely superseded by the SQL aggregate in `data_pipeline.build_team_game_statcast`; retained as the downloader. |
| **`fetch_mlb_games.py`** | Fetches MLB Stats API schedule + boxscore for given seasons (team batting/pitching lines, both starting pitchers) and upserts into `bronze.mlb_boxscore`. **Idempotent** — existing `game_pk`s are skipped, so re-running a season is a no-op. CLI: `python -m src.fetch_mlb_games --seasons 2016 2017 …`. |
| **`odds_join.py`** | Flattens the SBR moneyline JSON and joins it to MLB `gamePk`. The feed has no game id, so it matches on franchise code + park-local date, disambiguating doubleheaders by final score (98.7% match rate). Writes `silver.odds_book_lines`, `gold.odds_by_game`, `platinum.game_odds`. |

### Modelling

| File | Purpose |
|---|---|
| **`run_models.py`** | Model training and evaluation. Searches a registry of estimators (XGBoost, LightGBM, CatBoost, RF, GBM, HistGB), isotonic-calibrates each, builds a weight-optimised soft-voting ensemble with base-rate shrinkage, and provides **`walk_forward_validation`** — the leakage-safe, season-by-season evaluation that is the project's primary metric. |
| **`tune_windows.py`** | Sweeps the four rolling-window knobs (team window, SP window, bullpen, rest) one dimension at a time, rebuilding the dataset for each candidate and ranking by walk-forward Brier. Prints the spread so you can see whether a "winner" is real or noise. |

### `src/retrosheet/` — Retrosheet ETL

Currently ingested into bronze but **feeding no model features**. It is the only
reproduction path for that data, since the raw game logs are no longer on disk.

| File | Purpose |
|---|---|
| `config.py` | Paths, seasons, the 161-field game-log layout, logging. Re-exports the team maps from `teams.py`. |
| `download.py` | Phase 1 — downloads `gl{season}.zip` game-log archives with retries. |
| `parse.py` | Phase 2 — parses game logs into normalized tables (games, batting, pitching, fielding, lineups, umpires, parks). Game logs are game-level, so `events`/`substitutions`/`weather` are emitted empty-with-schema here. |
| **`events.py`** | Ingests Retrosheet **event files** (`{season}eve.zip` → `.EVA`/`.EVN`) — the play-by-play the game logs lack. Parses `info` records into **weather**, `sub` into substitutions, `play` into 2.29M events (tracking the current pitcher so every play carries a `pitcher_id`). Writes straight to bronze. |
| `validate.py` | Phase 3 — schema/range/duplicate validation; hard-stops the pipeline on failure. |
| `match.py` | Phase 4/5 — deterministic Retrosheet↔`gamePk` crosswalk. Tiered confidence scoring (exact key → score agreement → date window for suspended games) with greedy one-to-one assignment. |
| `report.py` | Phase 6 — renders the matching/validation reports. |
| `pipeline.py` | Orchestrates phases 1–7. Restartable and idempotent. |
| `verify_crosswalk.py` | Independent audit of the crosswalk against both source datasets. |

---

## `tests/` — 41 tests

| File | Covers |
|---|---|
| `test_functions.py` | 19 tests — the pure sabermetric formulas and odds math (division-by-zero, NaN handling, known values). |
| `test_leakage.py` | 4 tests — **the most important tests.** Assert the rolling-feature builder never includes the current game (lag=1) and that windows reset correctly. |
| `test_retrosheet.py` | 18 tests — Retrosheet parsing, validation, and crosswalk matching. |

Run with: `python -m pytest tests/ -q`

---

## `data/`

| Path | Contents |
|---|---|
| **`warehouse.duckdb`** | **Everything.** ~2.9 GB, 31 tables across bronze/silver/gold/platinum/meta. |
| `raw/`, `processed/` | Landing zones. Largely emptied — the warehouse is now the sole copy of most datasets. |

### Warehouse layers

| Layer | Meaning | Key tables |
|---|---|---|
| **bronze** | Raw, as-received, immutable | `statcast_pitches` (6.8M), `mlb_boxscore` (19,390), `retro_*` (13 tables, 3.9M), `chadwick_register` (517K) |
| **silver** | Cleaned, conformed, deduplicated | `games` (spine, PK-enforced), `pitches` (5.7M, regular-season only), `teams`, `team_game`, `player_xwalk` (23.6K, PK on `mlbam_id`), `lineup_actual` (349K, PK on game/side/slot, full 2016–2024), `game_crosswalk` (19,385 matched), `odds_book_lines` |
| **gold** | Aggregated analytics | `team_game_statcast`, `team_batting_statcast`, `sp_game_statcast`, `sp_platoon`, `batter_game_stats` (401K, per hitter-game, leakage-safe), `pitcher_game_stats` (38.8K, per starter-game), `bullpen_game_stats` (38.8K, per team-game relief-corps quality), `odds_by_game` |
| **platinum** | Model-ready, pre-first-pitch only | `game_features` (19,390 × 382), `lineup_features` (19,385 × 41, 1 row/game), `game_odds`, views `training_set` / `inference_set` and their `*_lineup` supersets (team + lineup block) |
| **meta** | The freshness contract | `pipeline_run`, `ingest_log`, `dq_results` |

---

## `mlb-odds-scraper/` (vendored, gitignored)

A separate cloned repo holding `my_data.json` — the SBR moneyline feed (2021–2024,
5 sportsbooks, opening + closing lines) that `odds_join.py` consumes. Also contains
two exploratory notebooks (`flatten_odds.ipynb`, `join_odds_to_mlb.ipynb`) whose
logic now lives in `src/odds_join.py`.

---

## Common commands

```bash
PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3   # has duckdb + catboost

$PY -m src.warehouse --layers all        # rebuild the warehouse
$PY -m src.warehouse --list              # list every table + row count
$PY -m src.fetch_mlb_games --seasons 2024   # pull MLB games into bronze
$PY -m src.retrosheet.events --seasons all  # ingest play-by-play + weather
$PY -m src.odds_join                     # rebuild the odds tables
$PY -m src.tune_windows --dims rolling sp   # sweep window lengths
$PY -m pytest tests/ -q                  # 41 tests
```

> Use the framework Python 3.12, not anaconda — anaconda lacks `duckdb`.

---

## Known gaps

1. **Retrosheet mostly feeds no features (lineups now do).** The lineup redesign
   (`LINEUP_REDESIGN.md`) now consumes `retro_lineups` via `silver.lineup_actual`
   (Phase 1 done). Events, weather, and umpires (~3.5M rows) remain unused in
   bronze — turning those into features is the remaining outstanding work.
2. **No park factors.** The old `park_factor` was removed (it was dead for 2021 and
   had ~0 permutation importance). Nothing replaced it.
3. **The model does not beat the market (but the gap is narrowing).** The
   team-only model's 2024 Brier is ~0.249 vs the market's 0.2402. Adding the
   lineup block (`platinum.training_set_lineup`, Phase 3) lowers **pooled
   walk-forward Brier 0.2467 → 0.2448** (fixed-estimator bake-off, 6 of 7 seasons
   better) and 2024 Brier to **0.2454** — closing ~40% of the 2024 gap to the
   closing line. Notably the 41 lineup features *alone* (0.2450) nearly match the
   259 team features. On a matched-estimator 2024 ROI backtest the lineup block
   cuts the betting loss by >half at every edge threshold (e.g. −13.4% → −1.4% at
   the 0.04 edge) but **stays negative — it does not yet clear the ~5% vig.** The
   definitive test (deployed tuned ensemble on `training_set_lineup`) is
   outstanding; treat it as a calibration exercise until that clears.
4. **`warehouse.duckdb` is the only copy** of the Statcast pitches — the landing
   CSVs were deleted. Retrosheet and MLB data are re-downloadable; Statcast would
   cost hours. **Back it up.**
