# Retrosheet → MLB Crosswalk: Pipeline Overview

This document explains how the Retrosheet game-log ETL and MLB `gamePk` crosswalk
pipeline works end to end — the data sources, each processing phase, the matching
methodology, the outputs, and how to run and independently validate it.

- **Code:** `src/retrosheet/`
- **Outputs:** `data/processed/retrosheet/`
- **Reports:** `data/processed/retrosheet/reports/`

---

## 1. Objective

Acquire, parse, normalize, and validate Retrosheet game-log data for 2015–2025,
then produce a **deterministic mapping between each Retrosheet Game ID and the MLB
Stats API `gamePk`** already stored locally, so the two datasets can be joined at
the game level. No MLB Stats API calls are made.

---

## 2. Data sources (discovered, not assumed)

| Source | What it is | Location |
|---|---|---|
| **Retrosheet game logs** | One 161-field, comma-separated row per game (date, teams, scores, park, attendance, duration, day/night, umpires, W/L/S pitchers, starting lineups). No header. | `https://www.retrosheet.org/gamelogs/gl{season}.zip` → `data/raw/retrosheet/{season}/` |
| **MLB "database"** | A game-level CSV (there is no DB engine in the project). One row per game with `gamePk`, `game_date` (UTC start), full team names, and final scores. **Covers 2021–2024 only.** | `data/MLB2021_2024New.csv` |

The MLB side has **no** venue, game-type, scheduled-innings, day/night, or explicit
doubleheader field, so those are either derived or not used as match criteria.
Retrosheet game logs have **no** play-by-play events, per-player box scores, or
weather (temperature/wind/sky) — those live only in Retrosheet *event* files.

---

## 3. Architecture

```
src/retrosheet/
├── config.py     # paths, seasons, 161-field gamelog layout, team maps, logging
├── download.py   # Phase 1 — idempotent download + integrity + retry + logs
├── parse.py      # Phase 2 — gamelog → normalized parquet tables
├── validate.py   # Phase 3 — structural checks + hard-stop + report
├── match.py      # Phase 4/5 — deterministic matcher + crosswalk
├── report.py     # Phase 6 — matching report
├── pipeline.py   # orchestrator + CLI (python -m src.retrosheet.pipeline)
└── verify_crosswalk.py  # independent round-trip validation of the crosswalk
```

The pipeline is **restartable and idempotent**: downloads skip valid archives, and
parsing/validation/matching are pure functions of the raw files that overwrite the
derived outputs deterministically on every run.

---

## 4. Phases

### Phase 1 — Download
- Downloads `gl{season}.zip` for every season into `data/raw/retrosheet/{season}/`.
- Verifies each archive with a **zip CRC test** and a **Content-Length** check; a
  corrupt or partial file is re-fetched with exponential backoff (up to 4 tries).
- A valid, already-extracted season is **skipped**.
- Every attempt is appended to `download_log.csv`; failures also to `error_log.csv`.
- Raw files are preserved untouched.

### Phase 2 — Parse
Parses each `GL{season}.TXT` (161 fields, verified against a real row) into
normalized tables. The Retrosheet Game ID is constructed as
`HOME + YYYYMMDD + doubleheader` (e.g. `CHN202104010`).

Fully populated from game logs:
`games`, `game_info`, `umpires`, `lineups`, `parks`, and team-level
`batting` / `pitching` / `fielding` (game logs carry team totals, not player box
scores). Emitted **empty with a defined schema** because they require event files:
`events`, `substitutions`, `weather`.

### Phase 3 — Validate (hard-stop)
Checks the games table and **stops the pipeline** on any hard error:
- **Hard errors:** missing/duplicate Game IDs, unparseable dates, unknown team codes.
- **Warnings (non-blocking):** duplicate games, missing scores, implausible
  `length_outs`, incomplete seasons (>10% below the expected game count).

Results are rendered to `validation_report.md`.

### Phase 4/5 — Match & Crosswalk
Described in detail in §5. Produces `game_crosswalk.parquet` / `.csv` and the
`manual_review.csv` queue.

### Phase 6 — Report
Renders `matching_report.md` (totals, per-status and per-season breakdowns,
collisions).

### Phase 7 — Deliverables
`retrosheet_games.parquet`, `retrosheet_events.parquet`, `game_crosswalk.parquet`,
`game_crosswalk.csv`, `manual_review.csv`, `validation_report.md`,
`matching_report.md`, `download_log.csv`, `error_log.csv`.

---

## 5. Matching methodology

**Step 1 — Normalize both datasets to the same keys.**
- MLB full team name → Retrosheet 3-letter code (`New York Yankees` → `NYA`; both
  `Cleveland Indians` and `Cleveland Guardians` → `CLE`; `Athletics` → `OAK`).
- MLB UTC start time → **US-Eastern calendar date** (every MLB park is behind UTC,
  so ET conversion reproduces the local date Retrosheet records).
- MLB has no doubleheader field, so it is **derived**: within a `(date, home, away)`
  group the earlier `gamePk` becomes game 1, the later game 2; single games are 0.

**Step 2 — Generate candidate pairs from three passes:**
1. **Exact key** — `date + home + away + doubleheader`.
2. **Same date + teams**, ignoring the doubleheader ordinal.
3. **Date-window + exact score** (±3 days) — catches *suspended* games, which
   Retrosheet dates by the original day and MLB by the completion day.

**Step 3 — Greedy one-to-one assignment.**
All candidates are sorted best-first (highest confidence, then smallest date gap)
and assigned so that **no Retrosheet game and no `gamePk` is used twice**. This is
what guarantees zero collisions.

**Step 4 — Confidence score** (from which fields agree):

| Score | Meaning |
|---|---|
| **100** | date + teams + doubleheader + both scores all agree (exact) |
| **95** | date + teams + both scores agree; only the doubleheader *ordinal* differs |
| **90** | date+teams+DH agree but scores differ, **or** ±1–3 day window with exact score |
| **80** | date + teams only |
| **70** | weak / teams+score within a window |
| **< 70** | rejected |

Matches at **≥ 90** are accepted automatically; **70–89** go to `manual_review.csv`;
in-era games with no acceptable candidate are also queued for review.

**Validation fields not used:** start time, venue, and innings are absent on the MLB
side, so they cannot serve as match criteria. Matching rests on date + teams +
doubleheader + score + winning team.

---

## 6. Results (2015–2025 run)

| Metric | Value |
|---|---|
| Retrosheet games parsed | 25,193 |
| Validation | ✅ PASSED |
| MLB games (2021–2024) | 9,695 |
| **Matched (confidence ≥ 90)** | **9,693 (99.98% of MLB games)** |
| Exact (100) | 9,505 |
| Doubleheader-ordinal (95) | 188 |
| Collisions / duplicate matches | 0 |
| In-era unmatched (manual review) | 25 |
| `no_mlb_data` (2015–20, 2025) | 15,475 |

The 188 games at confidence 95 are **not errors**: date, teams, and both scores
match exactly; only the doubleheader *numbering convention* differs between the two
sources. The 25 in-era unmatched games are genuine surplus (Retrosheet occasionally
records more games for a matchup than the MLB table does, from suspensions/makeups).

---

## 7. Output schema (key tables)

**`game_crosswalk.parquet` / `.csv`** — one row per Retrosheet game:

| Column | Description |
|---|---|
| `retrosheet_game_id` | e.g. `CHN202104010` |
| `mlb_gamepk` | matched MLB gamePk (`<NA>` if unmatched) |
| `confidence_score` | 0–100 (see §5) |
| `matched_fields` | pipe-delimited agreeing fields |
| `matching_method` | `exact_key`, `key_scores_dh_diff`, `date_window_scores`, … |
| `validation_status` | `matched` / `manual_review` / `unmatched` / `no_mlb_data` |
| `matching_timestamp` | UTC ISO timestamp of the run |
| `season`, `game_date`, `home_team`, `away_team` | context |

**`retrosheet_games.parquet`** — the full game-level table (date, teams, scores,
park, attendance, duration, innings, day/night, W/L/S pitchers, starters, status).

---

## 8. How to run

```bash
PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3

# Full pipeline, all seasons
$PY -m src.retrosheet.pipeline

# A season range
$PY -m src.retrosheet.pipeline --seasons 2021 2024

# Reuse already-downloaded raw files
$PY -m src.retrosheet.pipeline --skip-download

# Force re-download
$PY -m src.retrosheet.pipeline --force
```

> Note: in an interactive `zsh` shell, avoid trailing `# comments` on the command
> line unless `setopt interactive_comments` is set — otherwise the `#` is passed as
> an argument.

---

## 9. How to validate

Independent round-trip verification (re-loads both sources, does not trust the
pipeline's own reporting):

```bash
$PY -m src.retrosheet.verify_crosswalk
```

It confirms: unique/non-null Retrosheet IDs, **zero** gamePk collisions, every
mapped gamePk exists in the MLB table, and every matched pair agrees on teams,
scores, and date (within the suspended-game window). Any disagreement is written to
`crosswalk_disagreements.csv`. Unit tests: `python -m unittest discover -s tests`.

---

## 10. Known limitations

- **Coverage:** the MLB table covers **2021–2024**, so matches exist only for that
  overlap; 2015–2020 and 2025 Retrosheet games are labelled `no_mlb_data`.
- **Event-level tables** (`events`, `substitutions`, `weather`) and **player-level**
  box scores are empty-with-schema — they require Retrosheet *event* files
  (`.EVN/.EVA`) parsed with Chadwick `cwtools`, which is out of the game-logs-only
  scope chosen for this build.
- **Weather, scheduled start time, venue, innings** are not available for
  cross-validation from the current sources.
