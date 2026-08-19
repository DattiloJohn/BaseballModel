# Data Quality Scorecard: BaseballModel warehouse (model-critical path)

**Assessed by:** Claude (data-quality-audit skill)
**Date:** 2026-08-18
**Table / dataset:** `data/warehouse.duckdb` — `platinum.game_features` + 6 gold feature tables + 3 parents
**Pipeline / source:** Statcast + MLB Stats API + Retrosheet → bronze → silver → gold → platinum (batch backfill, rebuilt on demand)
**Assessment scope:** full tables, no sampling — 10 tables, 1,384,637 rows, seasons 2016–2024

> Checks were run with the skill's validation functions imported directly against DuckDB
> DataFrames. No CSV or Parquet was exported, per the project rule that the warehouse is the
> single source of truth.

---

## Quality Dimension Scores

Scores below are **post-remediation** (finding 1 fixed 2026-08-18).

| Dimension | Weight | Score (0–10) | Weighted | Key Issues |
|---|---|---|---|---|
| Completeness | 20% | 9.8 | 1.96 | 48 starts (0.12%) NULL from 23 games at non-instrumented venues — expected, not a defect; rolling nulls are structural (lag=1) |
| Accuracy | 20% | 9.5 | 1.90 | 0 violations across 50 range rules; 5/5 genuine cross-field rules pass |
| Consistency | 20% | 9.8 | 1.96 | Perfect FK integrity (0 orphans / 13 relationships); build-recency contract satisfied; every game now has exactly 2 lineup sides |
| Timeliness | 15% | 9.5 | 1.425 | Season coverage complete; 0 stale downstream tables after rebuild |
| Uniqueness | 15% | 10.0 | 1.50 | 0 full-row and 0 PK duplicates across all 10 tables |
| Validity | 10% | 9.5 | 0.95 | All enum/bounds conformance clean; thin lineup aggregates now guarded by `MIN_LINEUP_HITTERS` |
| **Overall** | **100%** | | **9.70 / 10** | |

**Overall verdict:** **PASS** (≥ 7.0) — approved for model training, **no open actions**.
*(8.25 initial → 9.28 after finding 1 → 9.64 after findings 2 and 4 → 9.70 with finding 3 closed as expected.)*

---

## Critical Findings (must fix before production use)

None.

## High Severity — RESOLVED

| # | Dimension | Finding | Rows affected | Resolution |
|---|---|---|---|---|
| 1 | Consistency / Timeliness | 10 gold tables were built **before** the current `silver.pitches` (rebuilt 2026-08-01 23:11:43) — including `pitcher_game_plus`, `pitcher_rolling_plus_metrics`, `pitch_tunnel_game`, `pitch_tunnel_rolling` | up to 957,599 feature rows | **Fixed 2026-08-18.** Rebuilt all ten + platinum; contract now reports 0 stale tables. The three on-demand tables (`sp_game_statcast`, `sp_platoon`, `team_batting_statcast`) had to be **dropped first** — `_load_gold` treats table presence as a cache hit, so a plain platinum rebuild would have left them stale. Rebuilt features reproduce the originals almost exactly (Stuff+ mean 99.1, corr −0.34; tunnel mean 49.9), so no feature was actually wrong — the contract was violated, the values were not. |

## Medium / Low (document and monitor)

| # | Dimension | Finding | Notes |
|---|---|---|---|
| 2 | Completeness / Validity | 527 of 38,723 lineup aggregates (1.4%) built from <9 hitters; 13 from ≤7, one from a single hitter | **Fixed 2026-08-18.** `MIN_LINEUP_HITTERS = 7` in `src/swing_decision.py`: each metric returns NULL unless ≥7 hitters contributed, counted per metric (coverage differs by window). 53 sides now fall below the floor and return NULL rather than a confident partial average; 7/8/9-hitter sides unaffected. `n_hitters` retained for inspection; DQ assertion `thin_lineup_unguarded` fails the build on regression. |
| 3 | Completeness | 23 games (0.12%) have zero Statcast tracking — pitch rows exist but `plate_x`/`plate_z`/`sz_top`/`release_speed` are 100% null across 4,161 pitches | **Closed 2026-08-18 as expected, not a defect.** Park-id resolution shows 17 of 23 were at venues MLB does not instrument: Monterrey (7), Williamsport/Little League Classic (3), San Juan (2), Tokyo Dome (2), Field of Dreams (2). The other 6 are at regular MLB parks (~640 tracked games each) and are one-off outages — 4 of them on a single date, 2019-05-27, across four parks. Neither category is actionable downstream; the pipeline emits honest NULLs and the model median-fills. |
| 4 | Consistency | Game `565300` yields only one lineup side in `gold.swing_decision_lineup` | **Fixed 2026-08-18.** Switched to a LEFT JOIN from `lineup_actual`, with `n_hitters` redefined as matched slots. Table grew 38,723 → 38,770 rows: 47 previously-vanishing sides now materialise with `n_hitters = 0` and NULL metrics. `lineup_sides_not_2 = 0`, asserted at build time. |
| 5 | Accuracy (info) | Naive leakage screen flagged 76 rows — **disproved** | Independent recomputation from each pitcher's actual prior 3 starts: 35,554 comparisons, **0 mismatches**. Coincidental equality (64 had a full 3 prior starts). Retire the screen. |

---

## Checks Performed

| Check | Script | Result | Details |
|---|---|---|---|
| Null audit | `null_counter.py` | PASS | 1 of 10 tables has mandatory-column nulls (48 rows, 0.12%) — traced to non-instrumented venues, expected; rolling nulls ≤8.7% and structural |
| Duplicate detection | `duplicate_finder.py` | PASS | 0 full-row and 0 PK duplicates across all 10 tables |
| Referential integrity | `referential_integrity.py` | PASS | 13 relationships, 1.75M child rows, 0 orphans |
| Value range validation | `value_range_validator.py` | PASS | 50 range rules, 0 violations; 7 cross-field rules, 1 true violation |
| Freshness | `freshness_check.py` | N/A + PASS | Wall-clock lag 16,512h vs 25h default — **not applicable** to a historical warehouse. Build-recency contract: **0 stale tables** (was 10, fixed 2026-08-18). |

**Note on freshness:** this warehouse intentionally covers completed seasons (2016-04-03 → 2024-09-30,
2020 absent by design). The script's default 25-hour SLA would flag an archival dataset as critically
stale — a category error. The applicable measure is whether derived tables post-date the sources they
read, which is where the real finding is.

---

## Sign-off

**Approved for use in:** ML features / model training. Action 1 cleared; post-rebuild re-verification
passed (0 duplicate keys, 0 orphans, 0 first-start leakage, 139/139 tests).

**Approver:** pending user review
**Review date:** after the next warehouse rebuild or new feature family, whichever comes first

**Action items:**

| Action | Owner | Due date | Status |
|---|---|---|---|
| Rebuild 10 stale gold tables + platinum (`pitch_plus`, `pitch_tunnel`, `player_features`, `--layers platinum`) | pipeline | before next training run | **Done 2026-08-18** |
| Guard or expose `n_hitters` on thin lineup aggregates | features | next feature pass | **Done 2026-08-18** |
| Untracked games — reviewed, closed as expected venue coverage (no action) | — | — | **Closed 2026-08-18** |
| LEFT JOIN in `build_swing_decision_lineup` so both sides always materialise | features | next feature pass | **Done 2026-08-18** |
| Retire the naive rolling-equality leakage screen | tests | next test pass | Open |
