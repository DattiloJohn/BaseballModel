---
name: rebuild-warehouse
description: Rebuild some or all of the DuckDB warehouse (data/warehouse.duckdb) safely — build into a copy, run the runbook steps in order, diff against the live file, check the quality gates, then swap. Use when tables are stale, after changing a table-building module, or when the user asks to rebuild, refresh or re-stamp warehouse tables.
---

# Rebuild the warehouse

The authoritative runbook is README §1 "Build order (runbook)" (`docs/markdown/README.md`,
steps 1–20) and "Freshness semantics". Read those sections before starting; this skill is
the safety routine around them.

`PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`, run from the repo root.

## 1. Decide what needs rebuilding

```bash
$PY -m src.warehouse.warehouse --check
```

It lists every stale table with the command that rebuilds it. Rebuild the stale tables and
everything downstream of them, in runbook order. Do not rebuild a table that is not stale
unless the user asks: default-thread rebuilds can flip rounding ties (README §7 item 4).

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

1. Back up the live file first:
   `cp data/warehouse.duckdb data/warehouse_backup_<reason>_<YYYY-MM-DD>.duckdb`.
2. Make a working copy and point every command at it:
   `BASEBALL_WAREHOUSE=<copy path> $PY -m …`.
3. Close every other connection (notebooks, dashboards): DuckDB allows one writer.
4. Run long steps in the background and keep CPU capped (`BASEBALL_N_JOBS`, default 4).

For bit-reproducible values on the window builders, use `BASEBALL_DUCKDB_THREADS=1`
(DuckDB's parallel float sums and RANGE windows depend on the thread count; README §7 item 4).

## 3. Verify the copy before it replaces anything

- **Quality gates:** query `meta.dq_results` for every rebuilt table. A failed gate still
  writes the table and records it as fresh, so `--check` will not show the failure.
- **Contracts:** `BASEBALL_WAREHOUSE=<copy> $PY -m src.warehouse.warehouse --validate`.
- **Full-catalog diff** against the live file: enumerate tables from `information_schema`
  (do not hand-write a list), compare row counts, and run `EXCEPT ALL` both ways per table.
  Expect changes only in the tables you meant to change; explain every other difference
  (rounding-tie flips are known, README §9 gap 6).
- **Isolation:** `$PY -m src.warehouse.isolated_seasons --check` (2020 must not leak).
- Run `$PY -m pytest -q` if code changed.

Report the diff to the user (tables changed, rows changed, why) before swapping.

## 4. Swap and follow up

- Replace the live file with the verified copy only after the user agrees.
- Run `--check` on the live file: everything should be fresh.
- If model inputs changed, say which recorded numbers in README §9 are now stale. Recording a
  new run is the `record-and-pin-run` skill.
- If any dashboard reads the rebuilt tables, refresh and republish it (`refresh-dashboards`
  skill).
- Update README §3 row counts if they changed.
