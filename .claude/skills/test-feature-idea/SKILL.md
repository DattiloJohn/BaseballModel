---
name: test-feature-idea
description: Test whether a new feature or feature family improves the home-win models — build it leakage-safe, verify it independently, register an experiment suite, run it walk-forward, and adopt only if it wins on 2017–2021 and holds on later seasons. Use when the user has a feature idea, a new data source, or asks "does X help the model?".
---

# Test a feature idea

`ops` below is the command line of the `project-ops` skill: load that skill first for the full
command. If it is not installed, tell the user and stop.

Brier score decides everything. With `ops docs BaseballModel show <section>`, read README §4
(leakage rules), §5 (definitions that intentionally differ) and the §9 entries for earlier
feature rounds (weather, umpires, bullpen availability, swing timing, graders) before starting: many ideas have been tried.
`PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`.

## 1. Check it is new

Search the README (`ops docs BaseballModel find '<idea>'`) and
`$PY -m src.modeling.model_experiments --history` for the idea or a close variant.
If it was tested, say what happened and ask whether the new version differs enough to retest.

## 2. Build it leakage-safe

- New gold table: a builder in the folder it belongs to (README §6 Layout), with pure
  `*_sql()` generators, `SOURCES` listing every module it imports (tested by
  `test_build_sources.py`), and quality gates.
- Every value comes from games that started **earlier**: SQL frames end at `1 PRECEDING`,
  order by first-pitch time (`game_start`, then `game_pk`), Eastern calendar dates, priors from
  earlier seasons only.
- Anything fitted (scales, shrinkage, reference models) is frozen on seasons ≤ 2021.
- Closing lines are never inputs.
- Build into a warehouse copy (`ops warehouse BaseballModel clone <reason>` prints the
  `BASEBALL_WAREHOUSE` prefix). Do not swap yet: step 3 comes first.

## 3. Verify it independently (before any experiment)

- Recompute a sample or all rows **in pandas from the definition**, not by copying the SQL.
  Compare values against the **unrounded** recomputation and compare the NULL pattern.
- Look for real-data cases the fixtures miss: bunts, sacrifices, doubleheaders, all-strikeout
  windows, debuts, players who change teams, games with no listed starter.
- Recompute hard-coded constants separately; a checker that imports them cannot catch them.
- Self-test each checker: plant known errors in a separate scratch copy, never in the copy that
  will be swapped, and confirm it counts them.
- Look-ahead test: remove or rewrite every game from a cutoff onward and confirm no earlier
  row changes.
- Unit tests in `tests/` on synthetic fixtures, plus mutation tests of the new code in a
  scratch copy of the source (never the working tree).
- Keep verification scripts in the scratchpad unless the user asks for them in the repo.

## 4. Register and run the experiment

- Once step 3 passes, `verify` and `swap` the copy as in the `rebuild-warehouse` skill, with the
  user's agreement. Do this before any `--record` run: recording writes to the live warehouse, and
  the swap would then refuse.
- Add a `FeatureFamily` and its suites (`<name>_compact` for the Elo-anchored model,
  `<name>_v2` for the V2 ensemble) in `src/modeling/model_experiments.py`, following
  `FAMILY_SUITES`. The baseline is the same model with the family's columns removed.
- Make sure the V2 frame's leak guard allows the new columns only from their own table.
- Run: `$PY -m src.modeling.model_experiments --suite <name>_v2 --record` (and `_compact`).
  Run it in the background; it can take a long time. Record from a clean commit when the
  result will be cited.
- Save any fitted candidate model (`model_store.save_model`); never let a fit be lost.

## 5. Decide

- **Adopt only if** the adoption rule (`PairedBrierComparison.meets_adoption_rule`) holds on
  the choice period 2017–2021 **and** on the confirmation period. Never pick a variant by
  looking at the confirmation seasons.
- Report per-season Brier deltas, the bootstrap interval and seasons won, not just the mean.
- Not adopted: leave the table as experiments-only, as earlier rounds did.
- Adopted: wire it into the feature set, then use the `record-and-pin-run` skill.

## 6. Document

Add the module's row to README §2, its tables to §3, its commands to §8, and the result
(adopted or not, with the numbers) to §9. Say plainly if an earlier claim turned out wrong.
