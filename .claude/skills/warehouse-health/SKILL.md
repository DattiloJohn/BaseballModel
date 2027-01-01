---
name: warehouse-health
description: Check that the DuckDB warehouse is correct and fast, and add or repair its primary and foreign keys. Use when the user asks to review, audit, validate or health-check the database, asks about keys, constraints, indexes, slow queries or file size, or when a new table needs a contract.
---

# Warehouse health

`PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`, run from the repo root. Run
these commands; do not write one-off audit queries for what they already check.

| Need | Command |
|---|---|
| Full check-up (read-only, about 15 s) | `$PY -m src.warehouse.health` |
| Keys and references only | `$PY -m src.warehouse.warehouse --validate` |
| Which declared keys DuckDB does not enforce yet | `$PY -m src.warehouse.keys` |
| Add the missing keys (to a copy only) | `BASEBALL_WAREHOUSE=<copy> $PY -m src.warehouse.keys --apply` |
| Slowest table builds | `$PY -m src.warehouse.warehouse_meta --timings` |

## Reading the check-up

- `contracts` names the table and the broken rule. `constraint` means the data is fine and the key is
  not in DuckDB yet: add it with `keys --apply`. Anything else is a data problem: find the cause in
  the builder, never delete rows to make it pass.
- A player missing from `silver.player_xwalk` is a logged warning: the daily update does not refresh
  the player register. `$PY -m src.warehouse.player_xwalk --refresh` fixes it.
- `freshness` notes are stale tables: use the `rebuild-warehouse` skill.
- `speed` over a limit: compare `EXPLAIN ANALYZE` with the limit's query first; a busy computer
  (`uptime`) is the usual cause.

## Adding a table

Add its contract to `src/warehouse/contracts.py` in the same change:
`_contract(table, grain, game_key=, references=, unenforced=)`. The build then adds the primary key by
itself (`record_build`).

- Use `unenforced=LARGE` for a table of several million rows that nothing joins to by its full key,
  and `EMPTY_KEY_VALUES` when a key column can be empty.
- List every id column that has a parent in `references`.

## Rules

- **Foreign keys are checked, not enforced,** except from the `meta` run tables to their runs. DuckDB
  refuses to replace a table an enforced key points at, so one on `silver.games` would stop every
  rebuild. Do not add one to a data layer.
- **Do not add indexes for speed.** DuckDB reads by column and skips row groups; the keys are there for
  correctness. Measure before and after if you think a query needs one.
- **Never write to the live file.** `ops warehouse BaseballModel clone`, apply, `verify`, show the user,
  then `swap` (the `project-ops` skill). `verify` reports a newly keyed table as `schema` without
  comparing its rows; `keys --apply` compares them itself and undoes any table that changed. Give
  `--expect` the exact tables `python -m src.warehouse.keys` lists for the live file, never a wildcard.
