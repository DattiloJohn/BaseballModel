---
name: rebuild-warehouse
description: Rebuild some or all of the DuckDB warehouse (data/warehouse.duckdb) safely — build into a copy, run the runbook steps in order, diff against the live file, check the quality gates, then swap. Use when tables are stale, after changing a table-building module, or when the user asks to rebuild, refresh or re-stamp warehouse tables.
---

# Rebuild the warehouse

`ops` below is the command line of the `project-ops` skill: load that skill first for the full
command. If it is not installed, tell the user and stop.

The authoritative runbook is README §1 "Build order (runbook)" (steps 1–20) and "Freshness
semantics". Read them before starting with `ops docs BaseballModel show "build order"` and
`show "freshness semantics"`; this skill adds what is specific to this project.

`PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`, run from the repo root.

## 1. Decide what needs rebuilding

`ops warehouse BaseballModel stale` lists every stale table with the command that rebuilds it.
Rebuild the stale tables and everything downstream of them, in runbook order. Do not rebuild a
table that is not stale unless the user asks: default-thread rebuilds can flip rounding ties (README §7 item 4).

Ordering traps:
- Step 4 (Retrosheet crosswalk) reads `silver.games`, so silver is built on both sides of it.
- Step 8 (`pitch_plus`) must run before step 9 (`player_features`): the starter priors read
  career Stuff+.
- A full `pitch_plus` or `swing_decision` run **retrains the frozen graders**. Use
  `--rolling-only` unless the user wants the graders retrained.
- Step 15 (`--layers platinum`) and step 16 (`lineup_pipeline --features-only`) come after
  every gold table they read.
- Steps 18–20 (Odds API) use `--no-fetch` unless `bronze.mlb_first_pitch` must be refreshed.
  Never run `src.odds.odds_api.pull` without asking: it spends credits.

## 2. Build into a copy

Nothing may write to the live file between the clone and the swap, or the swap refuses and the
rebuild is wasted. That means the 6:00 AM Eastern daily update (when there are new games),
`model_experiments --record`, a notebook with `RECORD_RUN` and a full `feature_power` build.

1. Close every other connection (notebooks, dashboards): DuckDB allows one writer.
2. `ops warehouse BaseballModel clone <reason>` checks the disk space, copies the live file and
   prints the `BASEBALL_WAREHOUSE=<copy>` prefix for every build command. No separate backup is
   needed: the swap keeps the old file.
3. Run the build steps with that prefix, in runbook order. Run long steps in the background and
   keep CPU capped (`BASEBALL_N_JOBS`, default 4).

For bit-reproducible values on the window builders, use `BASEBALL_DUCKDB_THREADS=1`
(DuckDB's parallel float sums and RANGE windows depend on the thread count; README §7 item 4).

## 3. Verify the copy

- Before running it, list the tables the change should affect, then
  `ops warehouse BaseballModel verify --expect <those tables or patterns>`. It compares every
  table, reports new failed quality gates and runs the contracts.
- Explain every `UNEXPECTED` line (rounding-tie flips are known, README §9 gap 6). Do not add a
  table to `--expect` only to make it pass.
- Run `ops check BaseballModel` if code changed.

Report the result to the user (tables changed, rows changed, why) before swapping.

## 4. Swap and follow up

- Only after the user agrees: `ops warehouse BaseballModel swap`. It keeps the old file as
  `data/warehouse_backup_<reason>_<date>.duckdb`; say so, because each one is about 12 GB.
- Run `ops warehouse BaseballModel stale` again: everything should be fresh.
- If model inputs changed, say which recorded numbers in README §9 are now stale. Recording a
  new run is the `record-and-pin-run` skill.
- If any dashboard reads the rebuilt tables, refresh and republish it (`refresh-dashboards`
  skill).
- Update README §3 row counts if they changed.
