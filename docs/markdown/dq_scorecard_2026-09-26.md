# Data Quality Scorecard: BaseballModel warehouse (model and odds path)

**Assessed by:** Claude (data-quality-audit skill)
**Date:** 2026-09-26
**Table / dataset:** `data/warehouse.duckdb`: `silver.games`, `teams`, `team_game`, `game_boxscore`,
`player_xwalk`, `lineup_actual`, `pitches`, `odds_book_lines`; `gold.team_strength`;
`platinum.lineup_features`, `game_odds`
**Pipeline / source:** Statcast, MLB Stats API, Retrosheet, Chadwick and the SBR odds feed
feed bronze → silver → gold → platinum. It is a batch backfill, rebuilt on demand.
**Assessment scope:** full tables with no sampling: 11 tables, 6,303,530 rows, seasons 2016–2024
(2020 absent by design). `silver.pitches` was checked on its 13 key and validation columns.

> The skill's scripts were run on temporary Parquet copies in the session scratchpad, which were
> deleted afterwards. The warehouse remains the single source of truth.
>
> The findings also draw on the 2026-09-25 external validation, which compared the warehouse with
> the MLB Stats API (schedule, standings, box scores), Retrosheet, FanGraphs Guts, the
> SportsbookReviewsOnline 2021 archive, Covers.com and live SBR pages.

> **Status updates after this scorecard (2026-09-26 → 2026-09-27).** The scores below are
> the assessment as of 2026-09-26 and are not re-scored. Since then:
>
> - **The 2025 season is ingested and validated** (finding 2 and its action item; the
>   Timeliness row predates the ingest).
> - **The pitch-level graders are frozen on seasons ≤ 2021 and retrain bit-reproducibly.**
>   This covers Stuff+/Location+, Swing Decision+ and the tunneling scale, so finding 9's
>   "non-reproducible Stuff+ retrain" no longer applies. Ingesting a season no longer
>   re-grades earlier games.
> - **Stuff+ gained seam-shifted-wake and batter-hand inputs.**
> - **The odds tables carry the no-vig opening line** (`open_home_prob_novig`).
>
> Findings 1, 3–8 and the fingerprint false positive (9) are otherwise unchanged. See
> `docs/markdown/README.md` §9 and `model_optimization_2026-09-27.md`.

---

## Quality Dimension Scores

| Dimension | Weight | Score (0–10) | Weighted | Key Issues |
|---|---|---|---|---|
| Completeness | 20% | 8.5 | 1.70 | 46 official rain-shortened ("Completed Early") games missing (0.24%). Odds gaps: 23 games in 2024, and odds exist only for 2021–2024 (a limit of the source). Feature nulls are structural. |
| Accuracy | 20% | 8.5 | 1.70 | Scores match MLB/Retrosheet in 100% of games; standings match all 240 team-seasons; Statcast starter pitch counts match the box score in 100% of games; odds match Covers (median gap 0.004). Open definitional issues: the wOBA shrinkage-prior scale, FIP without HBP, and automatic balls in rate denominators. |
| Consistency | 20% | 9.0 | 1.80 | 14 foreign keys checked, 1 gap: 5 home/away-swapped games have no lineup features. 7/7 cross-field rules pass. The freshness fingerprint gives false "stale" results. |
| Timeliness | 15% | 6.0 | 0.90 | The 2025 season is complete and partly in bronze (Statcast, Retrosheet), but not loaded to silver/model. Builds are current (`--check` up to date). |
| Uniqueness | 15% | 10.0 | 1.50 | 0 full-row and 0 grain duplicates across 10 tables; each odds feed game is matched to exactly one MLB game. |
| Validity | 10% | 9.0 | 0.90 | Enums and bounds conform. 655 odds lines (Cleveland 2021) have game type `Unknown`. Invalid and placeholder prices are now flagged. |
| **Overall** | **100%** | | **8.50 / 10** | |

**Overall verdict:** **PASS** (≥ 7.0). Approved for model training and research, with the caveats
below. Not yet suitable for pricing current games: see finding 2.

---

## Critical Findings (must fix before production use)

None open. Resolved on 2026-09-25:

| # | Dimension | Finding | Rows affected | Resolution |
|---|---|---|---|---|
| R1 | Accuracy | The recorded starting pitcher was the longest outing, not the actual starter, so openers and early exits were replaced by relievers. This leaked the game result into every starter feature. | 2,641 of 38,780 team-games (6.8%) | Fixed in `fetch_mlb_games`, which now uses the pitcher credited with `gamesStarted`. All box scores were re-fetched and the pipeline rebuilt. The starter now matches Statcast's first pitcher in 100% of games. |

## High Severity (fix within 5 business days)

| # | Dimension | Finding | Rows affected | Impact |
|---|---|---|---|---|
| 1 | Completeness | Official rain-shortened games (MLB status `Completed Early`) are never ingested: `fetch_mlb_games` keeps only `detailedState == "Final"`. | 46 games (0.24%), 2–10 per season | The games count in the standings but are missing from training. Rolling windows and rest-day features skip them around those dates. |

Resolved on 2026-09-25 (HIGH):

- **In-game "closing" odds:** 706 book lines, which leaked results into the market benchmark and the backtest. They are now flagged `close_in_game` and excluded.
- **Doubleheader odds overwrite:** about 160 games had game 2's odds on game 1. The scraper is fixed, the feed patched, and matching is now by start time.

## Medium / Low (document and monitor)

| # | Dimension | Finding | Notes |
|---|---|---|---|
| 2 | Timeliness | **Resolved 2026-09-26: the 2025 season is ingested from every source.** Before that, the latest game in silver was 2024-09-30, a lag of 17,435 h against a "latest completed season" target of about 8,760 h. | 2025 Statcast (770,795 pitches) and Retrosheet 2025 are already in bronze. Missing: 2025 MLB box scores and the 2025 odds (the raw feed runs to 2025-08-16). The ongoing 2026 season is not ingested at all. **MEDIUM.** |
| 3 | Consistency | 5 MLB games have no `platinum.lineup_features` row. In these, the designated home team played in the other park (2017 MIA@MIL Hurricane Irma series, 2021-08-10 TOR@LAA, 2022-05-10 OAK@DET). | MLB and Retrosheet disagree on home/away, so the crosswalk never matches them. Orphan rate 0.03%. **MEDIUM.** |
| 4 | Accuracy | Feature definitions:<br>• batter wOBA is shrunk toward the FanGraphs league wOBA, while its numerators use Savant `woba_value`, about 0.012 higher;<br>• FIP omits HBP;<br>• swing, whiff and CSW denominators include `automatic_ball`/`automatic_strike` (about 0.4% of 2017+ rows). | Small, systematic biases. They don't leak, and the model median-fills around them. **MEDIUM.** |
| 5 | Completeness | 23 games in 2024 have no closing odds: 8 on 2024-03-29 (SBR has no lines), 4 rain-shortened, 4 doubleheader games missing from SBR, 3 unmatched ordinary games. | These affect the market benchmark and backtest only, not model features. **LOW.** |
| 6 | Validity | 655 odds book lines have `game_type = 'Unknown'`: every Cleveland 2021 date, because the scraper maps game type by name and SBR says "Guardians" where MLB's 2021 schedule says "Indians". | The field is informational; no join uses it. **LOW.** |
| 7 | Accuracy | On about 14 doubleheader games, SBR itself assigns some books' lines to the wrong game of the pair. They differ from Covers by more than 0.06. | This is a source-level problem that the matcher can't fix. **LOW.** |
| 8 | Accuracy | About 40 Statcast pitches have implausible locations (\|plate_x\| up to 11 ft, plate_z up to 13 ft). | 0.001% of pitches: tracking glitches or genuine wild pitches. A further 195 outliers are 2016 intentional balls, which are real. **LOW.** |
| 9 | Consistency (process) | The `--check` freshness fingerprint hashes whole source files, so a docstring or contract-list edit in `warehouse.py` marks the entire DAG stale. | This is a false positive, but it forces full rebuilds, including a non-reproducible Stuff+ retrain. **LOW.** |
| 10 | Completeness (info) | Structural nulls, all by design:<br>• starter season-to-date stats are null at each starter's first start of a season (11.6% of diffs; verified 19,385/19,385);<br>• bullpen rates are null below the 10-relief-inning floor (2.2%);<br>• launch speed is null on 1.09% of balls in play;<br>• release speed is null on 0.52% of pitches (untracked venues). | Expected. No action. |

---

## Checks Performed

| Check | Script | Result | Details |
|---|---|---|---|
| Null audit | `null_counter.py` | PASS | 10 tables. 0 mandatory-column nulls. 37 flagged columns in `lineup_features` are all structural: first start of season, verified exactly. |
| Duplicate detection | `duplicate_finder.py` | PASS | 10 tables, each checked on its contract grain: 0 full-row and 0 key duplicates. |
| Referential integrity | `referential_integrity.py` | FAIL (minor) | 14 relationships. 13 have 0 orphans; `silver.games` → `platinum.lineup_features` has 5 missing (0.03%, finding 3). |
| Value range validation | `value_range_validator.py` | PASS with notes | 8 tables, 39 rules, 7 flagged. After triage: 2 real defects (findings 6 and 8, both LOW). The other 5 are real baseball: position-player pitches under 35 mph, Elo extremes (2019 DET 1,343, 2022 LAD 1,655), and `n_books = 0` for a game with only in-game lines. |
| Cross-field rules | SQL | PASS | 7/7: team-game runs = score; 2 team rows per game; box-score runs = score; label = score; 9 batters per side; home ≠ away; one feed game per MLB game. |
| Freshness | `freshness_check.py` | FAIL (data) / N/A (build) | Data lag 17,435 h against a season target of 8,760 h (finding 2). Build clock 33 h against the 25 h default doesn't apply to an on-demand warehouse; `--check` reports every table up to date. |

---

## Sign-off

**Approved for use in:** model training, walk-forward evaluation and research. Not for pricing
live games until finding 2 is addressed.

**Approver:** pending user review
**Review date:** after the next warehouse rebuild or new data season, whichever comes first

**Action items:**

| Action | Owner | Due date | Status |
|---|---|---|---|
| Ingest `Completed Early` games (`is_final_regular_season`) and rebuild | pipeline | next rebuild | Open |
| Load the 2025 season: MLB box scores, silver/gold/platinum, odds feed through 2025 | pipeline | before the next model evaluation | **Done 2026-09-26.** 2,425 games (the 5 rain-shortened ones are still excluded, finding 1). Validated against the MLB schedule and standings (30/30 teams), Statcast (4,850/4,850 starters and pitch counts), Retrosheet (2,425 matched, batting lines 0 mismatches) and odds (2,415 matched). Fixes needed on the way: suspended games inserted twice by `fetch_mlb_games`; the 2025 Athletics naming (Statcast `ATH`, Retrosheet `ATH`, SBR "Athletics Athletics"). |
| Match home/away-swapped games in the crosswalk | pipeline | next rebuild | Open |
| Align the wOBA prior with Savant scale; add HBP to FIP; drop automatic balls/strikes from rate denominators | features | next feature pass (measure with the paired Brier test) | Open |
| Map game type by date and franchise code, not team name, in the scraper | odds | next odds rebuild | Open |
| Make the freshness fingerprint ignore docstrings, comments and the contract list | tooling | next tooling pass | Open |
| Fix starter identification | pipeline | — | **Done 2026-09-25** |
| Exclude in-game closes; fix doubleheader odds; flag invalid prices | odds | — | **Done 2026-09-25** |
