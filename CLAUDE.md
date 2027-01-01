# BaseballModel

Predicts **MLB home-team win probability** before first pitch (2016–2026, about 24,300 games;
the 2000–2015 box-score history is installed in `data/warehouse.duckdb` since 2026-12-09),
and separately the **total runs** of a game. Models are judged by **Brier score** under
season-by-season walk-forward validation.

**Full documentation is in `docs/markdown/README.md`** (about 4,400 lines, 590 KB: never open it
whole). Read the relevant part before working on a module, with the `project-ops` skill's
`docs BaseballModel show 4` (or `9.26`), `toc` and `find`; without that skill, use `rg` and read
line ranges. §1 data flow and build order, §2 modules, §3 warehouse inventory, §4 leakage rules, §5 definitions that intentionally differ, §6 conventions, §7 design
decisions, §8 commands and dashboards, §9 known gaps.

## Environment

- Always use the framework Python 3.12, which has duckdb, catboost, lightgbm and the pinned stack:
  `PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`
- Dependencies are pinned in `requirements.txt`; `pyproject.toml` holds only tool configuration.
- Code shared with NBA and NFL lives in `~/sports-core` (README §2, Foundations). The projects use an
  installed copy: after a change there, run its checks and `$PY -m pip install --no-deps ~/sports-core`.
- Settings come from environment variables: `BASEBALL_N_JOBS` (default 4, the CPU cap),
  `BASEBALL_DUCKDB_THREADS`, and `BASEBALL_WAREHOUSE` (build into a copy).

## Architecture

- **DuckDB is the single source of truth.** `data/warehouse.duckdb` is built in layers:
  bronze → silver → gold → platinum, plus `meta`. External data enters bronze once, and
  everything downstream is derived inside the database.
- `src/` is organised in folders by purpose: `core/`, `warehouse/`, `statcast/`, `mlb/`,
  `retrosheet/`, `odds/`, `pitch_metrics/`, `players/`, `features/`, `modeling/`, `totals/`,
  `spreads/`, `analysis/`, `notebooks/`. Imports are absolute (`from src.core.config import …`), and
  commands run as modules (`$PY -m src.pitch_metrics.pitch_plus`).
- Notebooks are thin: all logic lives in `src/`. `src/notebooks/BaseballModel.ipynb` serves both
  feature sets through `FEATURE_SET_VERSION` (`"v1"` or `"v2"`, default `"v2"`).
- 2020 (60 games per team) is a normal season in every table and model since 2026-12-16.
- Since 2026-10-12, `platinum.game_odds` and `platinum.game_spread_total` hold only the Odds API
  closing lines (2024–2026). The SBR odds are frozen in the `archive` schema.

## Leakage rules (README §4)

- Every rolling or cumulative feature excludes the current game: SQL frames end at
  `1 PRECEDING`, and pandas uses `shift(1)` or `closed='left'`.
- Order games by first-pitch time (`game_start`, then `game_pk`), not by date. Calendar dates
  are Eastern.
- **First-pitch times have no time zone.** `silver.games.game_date` (and every `game_start` copied
  from it) is a plain `TIMESTAMP` in Eastern wall-clock time, not UTC, and the DuckDB session
  zone is `America/New_York`. `pd.to_datetime(..., utc=True)` relabels it as UTC: fine for
  sorting, wrong as an instant. Never store a relabelled time (keep it naive, as
  `silver.games` has it), and compare a cutoff against times converted the same way. A
  time-zone-aware column (`TIMESTAMPTZ`, odds snapshots, cutoffs) must be converted, not
  relabelled, before it meets a game time.
- A game finished on a later day (`silver.finished_later`) counts in no history: SQL window
  aggregates take `FILTER (WHERE counted)`, pandas windows mask it; it keeps its own pre-game row.
- `meta.feature_columns` is an allowlist built from provenance. Call
  `feature_sets.require_pre_game_features` before training.
- Walk-forward trains on earlier seasons only. Model choices are made on 2017–2021 and
  confirmed on later seasons; a test season never informs a choice.
- The graders (Stuff+/Location+, Swing Decision+, tunneling, umpire model) are frozen on
  seasons ≤ 2021.
- Closing lines are benchmarks and backtest prices, never model inputs.

## Common commands

Prefer the `project-ops` skill, which runs these and prints only what matters: `check BaseballModel`
for the tests, types and lint, and `warehouse BaseballModel stale` for freshness.

```bash
$PY -m src.warehouse.warehouse --check      # freshness per table, with rebuild commands
$PY -m src.warehouse.warehouse --validate   # table contracts: primary and foreign keys
$PY -m src.warehouse.health                 # full read-only check-up (the warehouse-health skill)
$PY -m pytest -q                            # tests: synthetic fixtures, no warehouse, no network
$PY -m mypy                                 # strict mode, must report 0 errors
$PY -m ruff check src tests && $PY -m ruff format --check src tests
```

The full rebuild order is the runbook in README §1. Build into a copy, never the live file: the
`project-ops` commands `warehouse BaseballModel clone`, `verify` and `swap` make the copy, compare
every table, check `meta.dq_results` (a failed quality gate still records the table as fresh) and
replace the live file. Do not write one-off diff scripts.

## Sharing the computer

- **Tests:** while editing, run only the test files your change affects. Run the full suite once on the
  final state, before a commit or PR, and again if the code changes after that.
- **Heavy jobs:** `BASEBALL_N_JOBS` caps one process, not the Mac (8 cores, 16 GB). Run one model search,
  notebook run or warehouse rebuild at a time across all sessions and projects; check with `uptime` and
  `ps` first. If two must overlap, give each `BASEBALL_N_JOBS=2`.

## Conventions

- Annotate every function. mypy runs strict with the Pydantic plugin. Pydantic models use
  `ConfigDict(strict=True, frozen=True, extra="forbid")`.
- SQL generators are pure (`*_sql() -> SqlText`), executors are thin and record their build,
  and loaders do the I/O. Library code logs; only CLI `main()`s and notebooks print.
- Ruff runs at 100 columns, with google docstrings and complexity ≤ 10.
- **All documentation lives in the README.** Document a new module by its row in §2 and by its
  entries in §3 and §8. Do not create separate per-file docs.
- Editing a module changes the fingerprints of the tables built from it, and those tables then
  read as stale. An edit to `core/sql_helpers.py` alone leaves 85 of 124 tables stale, so edit shared
  helpers deliberately.
- Win explainer, betting ROI and feature power are published as private artifacts (links in README §2)
  and republished to the same link after every rebuild. Stat stability and Baseball Analysis are never
  published as artifacts.
