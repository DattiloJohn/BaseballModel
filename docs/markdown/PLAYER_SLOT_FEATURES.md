# Player-level batting-order and starter features — plan and results

Status: **implemented, validated, and applied to the live warehouse on 2026-10-11 (§6.6). Uncommitted.** The V2 model is unchanged: no player-level variant met the adoption rule (§6.3). A second validation pass the same day (§6.7) fixed three code defects, and the affected tables were rebuilt single-thread and applied at 15:57 (§6.7).
This document is the plan, the decisions behind it, and the results (section 6). `README.md`
describes the system as built; update it when a change lands.

## 1. The current feature flow (as inspected)

| Stage | Where | What it produces |
|---|---|---|
| Hitter-game facts | `player_features.batter_game_stats_sql` → `gold.batter_game_stats` (500,303 rows) | Lag-1 season-to-date, r15, r30, career and platoon wOBA/xwOBA, OBP/SLG/ISO/BABIP, K%, BB%, barrel%, hard-hit%, and empirical-Bayes `woba_eb`/`xwoba_eb` |
| Hitter-game decisions | `swing_decision.py` → `gold.swing_decision_game` (per batter-game) and `gold.swing_decision_rolling` (lag-1: decision quality, chase, two-strike and take quality over 3/5/10/25/45, season and career) | Swing Decision+ family |
| Starter-game facts | `player_features.pitcher_game_stats_sql` → `gold.pitcher_game_stats` (one row per start) | Box-score FIP, xFIP, K%, BB%, HR/9, WHIP, IP, starts, Statcast CSW/GB/barrel, EB K%/BB%/xwOBA-allowed, Stuff-informed priors |
| Bullpen | `gold.bullpen_game_stats` | Team relief-corps rolling FIP/K-BB%/HR9/WHIP |
| Lineup spine | `silver.lineup_actual` (9 slots per side, MLBAM id) | Who started, in which slot |
| Lineup features | `lineup_pipeline.lineup_features_sql` → `platinum.lineup_features` (24,295 × 65) | Slot-PA-weighted lineup wOBA/xwOBA (order-invariant aggregate), top-3/bottom-3, platoon projection vs the opposing SP hand, SP block (`home_SP_*`), bullpen differences, `net_matchup_woba` |
| Team and game features | `data_pipeline.build_game_features` → `platinum.game_features` | Team rolling, rest, bullpen usage, starter Statcast, Stuff+, Elo, weather, umpire |
| Model frame | `feature_sets.build_feature_set("v2", lineup_feature_columns(...))` | The V2 baseline: 139 columns = 62 lineup + 77 game-side |
| Experiments | `model_experiments.run_suite` (`FeatureFamily` + `FAMILY_SUITES`) | Walk-forward Brier, paired against the baseline; `meta.model_experiments` |

The request asks for batter-slot columns in the lineup block. `docs/markdown/LINEUP_REDESIGN.md`
(§7, Option 1) rejected nine positional blocks: the slot carries little independent signal,
and it adds sparsity. The current design uses an order-invariant aggregate. This work
tests the positional form directly on the walk-forward protocol instead of rejecting it on
argument.

## 2. Findings from the audit that change the plan

1. **Doubleheader ordering leaks.** Player and swing-decision windows are ordered by
   `(game_date, game_pk)`. In 2,742 batter doubleheader days (batter-level, 2016–2026) the
   `game_pk` order disagrees with the start-time order, so the earlier game's pre-game window
   can contain the later game's results. The fix needs start times, which exist in
   `silver.games.game_date` (a `TIMESTAMP`). `silver.games` is already the spine for every
   game. Team-level features are not affected: `data_pipeline` sorts team games by the full
   boxscore timestamp.
2. **Existing V2 baseline changes silently when `platinum.lineup_features` gains columns.**
   `feature_sets.lineup_feature_columns` takes every numeric column. New columns would enter
   the baseline with no error, the notebook, `tune_windows`, and `model_experiments` alike.
   The fix pins the 62 existing names and fails loudly on drift.
3. **Quality gates run after the write.** A failed gate in `lineup_pipeline` or
   `player_features` leaves a table recorded as fresh, and the failure appears only in
   `meta.dq_results`. Every build step here must check `meta.dq_results` explicitly.
4. **Several requested batter stats do not exist at batter level in gold.** Raw swing, chase,
   zone-swing and whiff rates are not rolled anywhere. The gold `chase_rate` / `zswing_rate`
   use a geometric zone and decisions only, which differs from Savant's zone 11–14 and 1–9
   used by the stability study, so they are not reused.
5. **Existing shrinkage constants conflict with the measured stabilization points.** The
   project's stat-stability study (`dashboards/stat_stability_data.json`) puts batter wOBA at
   523–558 PA (α = 0.5), against the `woba_stabilization_pa = 200` prior in
   `player_features.ShrinkagePriors`. That is an
   existing-feature question and is reported, not changed here. The new EB constants use the
   measured points (§4).

## 3. Decisions

- **Doubleheader fix (correctness, disclosed).** Every rolling window that is keyed by game
  date and `game_pk` orders by start time instead: `silver.games.game_date`, then `game_pk`.
  Changed tables: `gold.batter_game_stats`, `gold.pitcher_game_stats`, `gold.bullpen_game_stats`,
  `gold.swing_decision_rolling` and, through them, `gold.swing_decision_lineup` and the
  baseline's lineup Swing Decision+ columns. The baseline is re-measured after the fix, and
  its change is reported separately from every candidate.
- **Batter rates added to the existing gold table** (`gold.batter_game_stats`, extended, not a
  new table). Each new rate gets the same column pattern as existing rates:
  `{stat}_std`, `{stat}_r15`, `{stat}_r30`, `{stat}_career`, `{stat}_eb`. All are lag-1.
  Definitions follow `statcast_aggregates` (Savant zone, the swing and whiff sets in
  `functions.py`, and the pull-air rule imported from `statcast_aggregates`).
- **Empirical Bayes uses stabilization points measured on the selection seasons 2016–2021** (with
  `src.stat_stability.stabilization`, α = 0.5, in each stat's own unit): K% 26 PA, BB% 97 PA, barrel% 44 BIP,
  hard-hit% 27 BIP, average exit velocity 36 BIP, sweet-spot% 255 BIP, chase% 48 out-of-zone pitches,
  Z-swing% 63 in-zone pitches, whiff% 36 swings, swing% 104 pitches, xBA 137 BIP. Pull-air% was not measured,
  so it uses fb% (86 BIP, selection seasons) as a proxy, and the registry says so. The first version used the
  all-season values in `dashboards/stat_stability_data.json` (37, 97, 44, 36, 44, 314, 48, 78, 53, 104, 145); the
  confirmation seasons were inside that measurement, so the constants were re-measured (§6.2). Existing `*_eb`
  columns keep their constants.
- **Hierarchical EB, as the existing batter `*_eb` columns do.** Season-to-date shrinks toward
  the player's rate over earlier seasons (the prior; the current season is excluded from it, §6.2), which shrinks toward a league constant. League constants are
  one value per season, measured on that season's own games (the `LEAGUE_SEASON_CONSTANTS` convention).
  That is a within-season look-ahead at the league level, quantified in §6.5; it is not frozen on 2016–2021.
- **Starters.** Existing `home_SP_*` columns stay. Extension columns are added alongside:
  EB K%, BB%, K−BB%, Stuff-informed xwOBA-allowed/K%/BB% priors, recent (10-start) FIP and
  xwOBA-allowed, barrel-allowed, and innings per start (derived). Each gets absolute home and
  away values plus a `_diff`, as the existing starter block does.
- **Slot features live in `platinum.lineup_features`** (extended, not a new table). Names:
  `{side}_batter_{slot}_{feature}`, e.g. `home_batter_3_xwoba_eb`, `away_batter_9_chase_eb`,
  `home_batter_1_decision_quality_plus_season`. Slots are 1–9 from `silver.lineup_actual`.
  Each hitter's value is his own lag-1 row for that game. A hitter without that row gets NULL
  (no stats row for the hitter in that game: 0.24% of slots, 1,057 of 437,310; the causes are in §6.1). NULL is a missing value, not a
  league prior, so the model's medians handle it.
- **A central registry** (`src/player_slots.py`, new) defines each slot feature (stem, source
  column, feature group) and each starter extension. The lineup pivot, the feature-set groups
  and the experiment variants are all generated from it. No hand-maintained lists elsewhere.
- **Baseline fence.** `feature_sets.LINEUP_BASE_COLUMNS` pins the 62 existing lineup columns.
  `lineup_feature_columns` returns exactly those and raises if the table has a numeric
  column it does not know. New columns enter a model only through a registered group.
- **Experiments** use the existing `FeatureFamily` / `FAMILY_SUITES` mechanism, a new suite
  `player_v2`, the V2 booster ensemble and the existing protocol: choose on 2017–2021, confirm
  on 2022–2026 (ending at `CONFIRMATION_LAST_SEASON`, fixed in the protocol), adoption rule from `calibration_metrics`. Every candidate is paired with the
  same baseline on the same games. Results go to `meta.model_experiments` in the working copy.
- **Build target.** All builds and experiments run on a working copy
  (`BASEBALL_WAREHOUSE`). The live `data/warehouse.duckdb` is written only after the user
  confirms, because the project's standing rule is to confirm before writing the live
  warehouse.
- **Not changed:** the V2 notebook (it has uncommitted edits by the user), team-level SQL,
  the frozen graders, the existing `*_eb` constants, and `statcast_aggregates.py` (editing it
  would make the team Statcast tables stale).

## 4. Candidate inventory and what enters the first experiment

| Group | Slot features (EB unless noted) | Source | New SQL? |
|---|---|---|---|
| expected | `xwoba_eb`, `xwoba_r30` | `gold.batter_game_stats` | no |
| plate discipline | `k_pct_eb`, `bb_pct_eb`, `chase_eb`, `zswing_eb`, `whiff_eb` | new batter rates / `batter_game_stats` | yes (rates) |
| contact | `barrel_eb`, `hardhit_eb`, `ev_eb`, `sweet_spot_eb`, `pull_air_eb` | new batter rates | yes |
| decision | `decision_quality_plus_season`, `chase_decision_plus_season`, `two_strike_decision_plus_season`, `take_quality_plus_season` | `gold.swing_decision_rolling` | no (after the fix) |
| matchup | `woba_vs_sp_eb` (platoon split vs the opposing starter's hand) | `gold.batter_game_stats` | no |
| starter rates | `k_pct_eb`, `bb_pct_eb`, `k_minus_bb_eb`, `ip_per_start` | `gold.pitcher_game_stats` | derived |
| starter stuff | `xwoba_allowed_eb_stuff`, `k_pct_eb_stuff`, `bb_pct_eb_stuff` | `gold.pitcher_game_stats` | no |
| starter recent | `fip_r10`, `xwoba_allowed_r10` | `gold.pitcher_game_stats` | no |
| starter contact | `barrel_pct_allowed_std` | `gold.pitcher_game_stats` | no |

Excluded, with reasons: batter CSW% (driven by the pitcher's stuff and the umpire's calls),
batter zone% and called-strike% (pitch selection and framing), BABIP (defence and luck),
bat tracking (only 2023–2026), and wOBA (redundant with xwOBA at the same stabilization
scale; it stays available in the gold table).

Experiment catalog (`player_v2`, as registered in `model_experiments.PLAYER_FAMILY`; every row is a
walk-forward run against the same baseline):

| # | Variant | Groups |
|---|---|---|
| 0 | no player features (baseline) | none |
| 1 | batter expected | expected (xwOBA EB and last 30, xBA EB) |
| 2 | batter plate discipline | discipline |
| 3 | batter contact | contact |
| 4 | batter decision | decision |
| 5 | batter slots | expected, discipline, contact, decision |
| 6 | starter extension | starter rates, stuff, recent, contact |
| 7 | batter slots and starter extension | the batter groups and the starter groups |
| 8 | slot matchup | the platoon matchup (wOBA against the opposing starter's hand) |
| 9 | everything | the batter groups, the matchup and the starter groups |

## 5. Implementation order and checks

1. Ordering fix in SQL helpers, the batter and pitcher and bullpen SQL, and swing-decision
   rolling. Tests: a doubleheader case where game 2 has the smaller `game_pk`. Expected
   changed rows: the 2,742 batter pairs, plus pitchers and bullpen as measured.
2. Batter rates in `gold.batter_game_stats`. Tests: hand-computed rates on synthetic pitches,
   lag-1 exclusion of the current game, and season reset.
3. `src/player_slots.py` registry; `lineup_pipeline` pivot; starter extension; quality gate
   fields for the new columns (a null-rate and range check on every new column).
4. Feature-set fence and groups; tests that the baseline list is unchanged.
5. `player_v2` suite; tests of the catalog and the no-leak guard.
6. Build the working copy in order: `player_features` (batter, pitcher, bullpen),
   `swing_decision --rolling-only`, `lineup_pipeline` (`--features-only`), then `--check`,
   `--validate`, and the `meta.dq_results` gate rows.
7. Before/after diffs on the working copy: row counts, nulls, and changed values, with the
   changed-row counts reported.
8. Full checks: `pytest`, `mypy src tests`, `ruff check`.
9. Run `player_v2` on the working copy. Record to the working copy's `meta.model_experiments`.
   Report the selection and confirmation results per variant.

## 6. Results

Everything below was run on a working copy of the warehouse (`BASEBALL_WAREHOUSE`), copied from the live file at
10:48 on 2026-10-11, rebuilt, validated, and then applied to `data/warehouse.duckdb` at 14:46 (§6.6). The file it
replaced is `data/warehouse_backup_pre_player_slots_2026-10-11.duckdb`.

### 6.1 Verification before the experiments

The first checks ran before the fixes in §6.2, and §6.6 reruns them on the final state. Two defects came out of that
first round and were fixed before the final build:

- **Independent recomputation.** A pandas script written from the definitions (not from the SQL) recomputed the
  batter rates and windows, ordering each batter's games by first-pitch time. This found two real defects: batted-ball
  rates counted sacrifice bunts (the batter table's own barrel and hard-hit counts exclude them), and xBA read NULL
  for a window of strikeouts only, where the expected value is 0.
- **Lineup pivot.** `slot_join_fan_out = 0` and `slot_pivot_mismatch = 0` on 24,295 games, before the later rebuilds.

### 6.2 Corrections made after the first run

The first run left five items open. All five are now fixed, each with its own measured effect on the V2
stumps baseline (paired, same games). The baseline at the first run, before these fixes, is 0.24042 (selection) and
0.24254 (confirmation); after them it is 0.24028 and 0.24246 on the final state (0.24247 before the last rebuild).
Before the session it was 0.24038 and 0.24254: the notebook run recorded on 2026-10-10, which the pre-session backup
reproduces season by season. Over the whole session the baseline moves by −0.00009 on selection [−0.00037, +0.00016]
and −0.00007 on confirmation [−0.00020, +0.00006], paired on the same games.

| Fix | What changed | Paired effect on the baseline |
|---|---|---|
| Calendar dates | rest, density, streak, day-after-night and starter rest use the Eastern date (`data_pipeline.calendar_dates`), not UTC. Re-measured on the final state against the UTC date: selection +0.00003 [−0.00008, +0.00014]; confirmation 0.00000 [−0.00004, +0.00004]. (The earlier Eastern-only figures, −0.00006 and +0.00002, were on an intermediate state.) | see left |
| EB prior | the career prior is the rate over earlier seasons only (batter and pitcher `_eb`). Measured before the last rebuild | selection −0.00008 [−0.00033, +0.00019]; confirmation −0.00008 [−0.00022, +0.00005] |
| Bootstrap blocks | calendar days in Eastern time, not first-pitch times | interval widths only; no adoption flag changes |
| Stabilization points | re-measured on the selection seasons 2016–2021 (eight constants changed: K% 37→26, hard-hit 36→27, exit velocity 44→36, sweet spot 314→255, pull-air proxy 78→86, Z-swing 78→63, whiff 53→36, xBA 137 vs 145) | none on the baseline (the rates are not in it); changes the batter-slot inputs |
| Confirmation window | the end season is explicit in the protocol (2026; the market protocol 2025) | none; the same periods as before |

The calendar-date fix changes existing features; the share of team-games that change is in
`file documentation/data_pipeline_documentation.md`. The EB fix changes the batter `woba_eb` and `xwoba_eb`
that feed the lineup block, and the pitcher `xwoba_allowed_eb`; their change is in
`file documentation/player_features_documentation.md`.

The stabilization points were re-measured with `src.stat_stability.stabilization` on 2016–2021 only. Run on
all seasons 2016–2026, the same call reproduces the saved dashboard values (37, 36, 44, 314, 78, 78, 53, 145),
which checks the method. Each value is the first point of the measurement grid at which reliability reaches 0.5, so
the true point lies within one grid step below it: about 8 batted balls, 12 plate appearances, 15 zone pitches, 17
swings or 34 pitches.

### 6.3 Pre-registered experiment (`player_v2`, V2 booster ensemble, walk-forward)

Paired against the corrected baseline on identical games. Brier difference (candidate − baseline), with the
95% calendar-day block bootstrap interval, and the number of seasons improved. Selection is 2017–2019 and 2021
(4 seasons, 6,381 games); confirmation is 2022–2026 (5 seasons, 7,861 games, ending at the protocol's
`CONFIRMATION_LAST_SEASON`). Adoption needs the rule in both. The rule passes when the interval lies below zero,
or when at least ceil(6/7 × seasons) seasons improve and the mean improves by at least 0.0003; with four or five
seasons every season must improve.

| Variant | Selection Δ [95% CI] (seasons better) | Confirmation Δ [95% CI] (seasons better) | Adopted |
|---|---|---|---|
| no player features (baseline) | 0.24028 | 0.24246 | — |
| batter expected (xwOBA EB and last 30, xBA EB) | +0.00063 [+0.00000, +0.00126] (0/4) | +0.00004 [−0.00014, +0.00021] (2/5) | no |
| batter plate discipline | +0.00013 [−0.00043, +0.00068] (1/4) | +0.00006 [−0.00015, +0.00029] (1/5) | no |
| batter contact | +0.00037 [−0.00020, +0.00092] (1/4) | +0.00004 [−0.00013, +0.00023] (2/5) | no |
| batter decision (Swing Decision+, season) | +0.00007 [−0.00045, +0.00058] (2/4) | −0.00005 [−0.00020, +0.00012] (3/5) | no |
| batter slots (all four batter groups) | +0.00070 [−0.00010, +0.00152] (1/4) | +0.00016 [−0.00009, +0.00040] (1/5) | no |
| starter extension | +0.00019 [−0.00020, +0.00060] (2/4) | −0.00013 [−0.00032, +0.00004] (3/5) | no |
| batter slots and starter extension | +0.00050 [−0.00027, +0.00127] (1/4) | +0.00001 [−0.00027, +0.00029] (3/5) | no |
| slot matchup (wOBA against the opposing starter's hand) | −0.00007 [−0.00058, +0.00045] (2/4) | +0.00020 [+0.00000, +0.00042] (0/5) | no |
| everything | +0.00061 [−0.00023, +0.00149] (1/4) | +0.00004 [−0.00026, +0.00034] (3/5) | no |

No candidate meets the adoption rule. Eight of the nine point estimates are positive in selection (the slot matchup
is the exception), and every selection interval includes zero except batter expected, whose lower bound is 0.00000. The first run had the
batter expected and batter contact intervals above zero. Those intervals were computed on first-pitch
timestamps, and the stabilization points and the EB prior were then different; after the fixes, contact's
interval includes zero and expected's touches it. No confirmation interval excludes zero. Nine candidates were
tested, so a single interval near zero is weak evidence either way. The last digit of these figures depends on how a rebuild
rounds a few exact ties (§6.7). The table is the run recorded at 15:54 on the single-thread rebuild now in the live file;
on the earlier default-thread build the starter extension read +0.00022 [−0.00014, +0.00060] on selection, and on
another default rebuild its confirmation seasons-improved count read 4 of 5.

**Reading.** Per-slot blocks add noise, if anything, and they do not earn their columns for this model. That is
what `LINEUP_REDESIGN.md` §7 predicted when it rejected positional blocks in favour of an order-invariant
aggregate. The starter extension is the closest to a gain: three of five confirmation seasons improve, but its
selection period does not agree, so the rule is not met.

**Not tested here.** A regularised ensemble for 300+ extra columns (column subsampling, feature-group
penalties), and per-window ablations beyond xwOBA's two windows. Each would be a new pre-registered suite with
its own selection period.

### 6.4 The team schedule's UTC dates are fixed

Before 2026-10-11, `data_pipeline._team_schedule` took the calendar date from the UTC timestamp, so games
starting at 8 pm Eastern or later moved to the next date, while the night-game flag used Eastern time. About
28% of team-games were affected: rest, density, streak and day-after-night. Starter rest changed for about 36%
of starts. The change is measured in §6.2, and the rebuilt features match a brute-force recount on every
team-date.

`_team_schedule` also orders each team's games by first-pitch time, then `game_id`. A doubleheader's two games
share a calendar date, and their game pks are not always in the order played. The pipeline already passed the
rows in start order, so the change alters no stored value: the old and new sorts give identical output on the
real input. The unit test covers a doubleheader whose game pks run against start time.

### 6.5 What this does not show

- It does not show that player-level features cannot help a different model, a different target (run totals,
  the market), or a regularised version of this one. It shows they do not help this ensemble at its default
  settings on this protocol.
- The league rates used for shrinkage are one value per season, measured on that season's own games, as
  `LEAGUE_SEASON_CONSTANTS` is. That is a within-season look-ahead at the league level only, not at any
  player's own games: leave-own-season-out moves `woba_eb` by at most 0.00013 (checked by a separate reviewer).
- Two posted lineups disagree with Statcast's first batter (games 448033 and 745345; the `leadoff_mismatches`
  gate). Both starters agree with the box score. The lineup is used as recorded.
- The adoption interval is a calendar-day bootstrap. The other comparisons in `model_experiments` use the same
  function.
- The lineup is the posted lineup as recorded. A late scratch is not modelled.
- Pull-air shrinkage uses a proxy stabilization point (fly-ball%, measured on the selection seasons).
- Starter handedness (`mode(p_throws)`) is a full-sample hand, as the existing lineup block already is. A
  reviewer found it identical to the as-of hand wherever a platoon branch would change.
- Swing Decision+ and Stuff+ before 2022 are fitted on the seasons they grade (in-sample, as `README.md` §4
  says). Not re-examined here.
- The existing wOBA prior (0.310 for 2024, 0.318 for 2023) sits on a different basis from the `woba_value` rates
  it shrinks (0.3198 and 0.3289 on `silver.pitches`). A recomputation with the matching basis moves 2024 `woba_eb`
  by 0.0014 on average. Existing constant; reported, not changed.
- The existing xwOBA prior weight (150 PA) and the `woba` prior (200 PA) were not re-measured on the selection
  seasons here; only the constants of the new rates were.
- The recorded `player_v2` rows come from the working tree before it is committed (`-dirty`), so no commit
  identifies them yet.

### 6.6 Validation and the live warehouse

**Applied.** On 2026-10-11 at 14:46 the validated working copy was copied over `data/warehouse.duckdb`. The file it
replaced is kept as `data/warehouse_backup_pre_player_slots_2026-10-11.duckdb`: the backup was byte-identical to the
live file before the copy, and the live file is byte-identical to the validated copy after it.
`python -m src.warehouse --check` reports it up to date and `--validate` reports it valid.

**How the values were checked.** Each changed column was recomputed in pandas from its source tables, written from
the definitions rather than from the SQL. A stored value must equal the correct rounding of the unrounded result. A
tie can round either way, because DuckDB and numpy round exact halves differently. The checks ran against the working
copy before the apply and again against the live file, with identical results.

| Table and columns | Independent recomputation | Result |
|---|---|---|
| `gold.batter_game_stats`: 56 rate columns (`*_std`, `*_r15`, `*_r30`, `*_career`, `*_eb`) | PA-level Statcast, first-pitch order | 0 mismatches, 500,303 batter-games |
| `gold.batter_game_stats`: 27 published columns (PA and wOBA windows, platoon, EB, standard rates) | same | 0 mismatches |
| `gold.pitcher_game_stats`: all 27 published columns, the Stuff-adjusted ones included (the second pass, §6.7) | box-score starter lines and the starter's pitches, earlier-season prior, the Stuff slope and centre refitted | 0 mismatches, 48,590 starter-games |
| `gold.bullpen_game_stats`: 6 columns | team total minus starter, rolling windows | 0 mismatches, 48,590 team-games |
| `gold.swing_decision_rolling`: 28 columns | averages over prior games (3, 5, 10, 25, 45, season, career) | 0 mismatches, 500,971 hitter-games |
| `gold.swing_decision_lineup`: 9 columns | batting-order-weighted mean of the hitters' rolling values | 0 mismatches, 48,590 lineups |
| `platinum.game_features`: rest, density, streak, day-after-night, starter rest (24 columns) | UTC start from `bronze.mlb_boxscore`, Eastern dates, first-pitch order | 0 mismatches. Eastern dates equal `silver.games` local dates for all 24,295 games |
| `platinum.game_features`: lineup decision copies and differences | the verified lineup table | 0 mismatches |
| `platinum.lineup_features`: 324 slot columns | each cell from its hitter's row (batter, decision, matchup split by the starter's hand) | 0 mismatches, 7,821,070 cells |
| `platinum.lineup_features`: 30 starter extension columns and the existing starter block | the starter's pitcher row | 0 mismatches |
| `platinum.lineup_features`: lineup aggregates, bullpen differences, `net_matchup_woba` | the verified components | 0 mismatches |

Other checks:

- The in-memory `build_game_features`, which the experiment suite uses, equals the stored `platinum.game_features` on
  all 553 data columns.
- Unchanged tables are identical to the pre-change copy: every silver table except `silver.game_crosswalk` (only its
  `matching_timestamp` changed, §6.7), every bronze table, and `gold.team_game_statcast`,
  `sp_game_statcast`, `sp_platoon`, `swing_decision_game`, `pitcher_game_plus`, `pitcher_rolling_plus_metrics`, the
  pitch-tunnel tables, `team_strength`, `umpire_game`, `starter_edge_share`, `game_weather` and `game_odds`.
- `gold.team_batting_statcast`: 74 rows differ by at most 1e-12, from the order in which DuckDB sums floats.
- Quality gates: 77 of 78 current checks pass. The failing check is `silver.lineup_actual.leadoff_mismatches` = 2
  (last run 2026-10-04). The posted leadoff of games 448033 (2016) and 745345 (2024) is not the first Statcast batter.
  Both starters agree with the box score. This predates the work and is not changed here.
- `player_v2` rerun on the final state and recorded (`--record`): no variant adopted (§6.3).
- 546 tests passed at this point (570 after §6.7); mypy is clean (84 files); ruff check and format are clean;
  `git diff --check` is clean.

**Experiment rows.** `meta.model_experiments` holds 186 rows, 60 of them from today: 20 from 14:28, the final run,
and 40 from 11:14 and 13:55. The 11:14 rows predate the five fixes. The 13:55 rows differ from the 14:28 rows by at
most 0.00001, and only because a rebuild rounds a few exact ties differently (§6.7), not because tables were stale
as an earlier draft said. The 11:14 and 13:55 rows were deleted on request when the re-stamped copy was applied (§6.7).

### 6.7 Second validation pass: code and data

A second pass on 2026-10-11 read every changed source line, re-checked the data starting from the catalog, and tested
the tests. It corrected statements made above, fixed three defects in the code, and changed no value in the live file.

**Corrections to earlier statements.**

- *"Every silver table is identical"* was wrong. The first diff used a hand-written table list that left out
  `silver.game_crosswalk`, `silver.odds_book_lines`, `gold.odds_by_game`, every bronze table and the meta schema. A
  diff of the whole catalog against the pre-session backup (63 tables and views, `EXCEPT ALL` in both directions)
  finds 46 identical and 17 changed. Sixteen are the tables of §6.6, their views and the meta records. The seventeenth
  is `silver.game_crosswalk`: all 25,193 rows differ, in `matching_timestamp` only. The rebuild script re-ran the
  Retrosheet crosswalk step, which also rewrote the tracked files `data/processed/retrosheet/game_crosswalk.csv`,
  `game_crosswalk.parquet` and `manual_review.csv` with the new timestamp. Every other column equals the committed files.
- *The confirmation period was not always 2022–2026.* It had no end season, so it grew with the warehouse. The suites
  recorded on 2026-09-27 and 2026-09-30 were confirmed on 2022–2025 (6,310 games); 2026 entered once the season was
  ingested on 2026-10-09 (7,861 games). `player_v2` and the two V2 runs of 2026-10-10 use 2022–2026.
- *The 13:55 and 14:28 experiment rows* differ because a rebuild rounds a few exact ties differently, not because
  tables were stale (see "Rebuilds are not bit-identical" below).
- *The stabilization grid* is not "about ten units" for every rate (§6.2 now gives the step per unit).
- *The Stuff-adjusted starter column* is now recomputed in full, not fitted (below).

**Defects fixed in the code.**

1. *Provenance.* `src/batter_rates.py` holds the SQL, the stabilization points and the league rates of 56 batter
   columns, but no table listed it as a build source, so a change to it left `--check` reporting "up to date".
   `player_features.SOURCES` now lists it and `src/statcast_aggregates.py` (the pull-side definition).
2. *The pivot gate.* `slot_pivot_mismatch` compared each feature's total count and sum over all 18 side-slot
   positions. A swap between two slots, two sides or two games leaves those totals unchanged. The gate now compares
   every lineup row with the pivot cell of its own game, side and slot, and counts pivot values with no lineup row.
3. *The leak guard.* `v2_data` exempted every extra column of a feature family from the pre-game allowlist. That is
   right for lineup-table columns and wrong for the weather and umpire families' `game_features` columns. Only
   lineup-table columns are exempt now. All 49 weather and umpire columns are in the allowlist, so no result changes.

Smaller corrections: a matchup feature's `column` is now used (and validated) instead of ignored; several docstrings
that still said "career" for the prior, or named the wrong source table, were corrected.

**The tests were tested.** Each session change was broken on purpose in a scratch copy of the source, 33 ways, and the
suite run against each. Ten breakages passed unnoticed: start-time ordering in the rolling helper, the pitcher and
the bullpen windows; the batter wOBA prior using the career; starter rest on UTC dates; the market protocol's end
season; the strikeout-only xBA fix; the sweet-spot and zone boundaries; and the leak guard. Tests were added for each,
and for the three defects above. All 40 breakages are now caught. The suite has 570 tests (546 before).

**Data checks added.**

| Check | Result |
|---|---|
| Every published column of `gold.pitcher_game_stats` (27), with the Stuff slope and centre refitted in pandas | 0 mismatches, 48,590 starts |
| The 120 per-season league-rate constants (`LEAGUE_BATTER_RATES`), recomputed from `silver.pitches` | all match to their printed digits |
| The 12 stabilization constants against the measurement on 2016–2021 | all match |
| `LINEUP_BASE_COLUMNS` against the numeric lineup columns of the pre-session table | same 62 columns in the same order |
| Bootstrap blocks for the harness's real inputs | exactly the 1,071 Eastern calendar days (10,125 first-pitch times) |
| Paired Brier difference and interval, recomputed without the module | same mean, games and Brier; an independently seeded interval agrees |
| The 14:28 experiment rows, re-run read-only on the live file | all 20 rows reproduce on every metric |
| The pre-session V2 baseline, rebuilt from the backup with the old date rule | reproduces the notebook run of 2026-10-10 season by season |
| The checkers themselves: 16 kinds of error planted in a clone | every planted error found, with matching counts |
| Rebuilding the changed tables from the current code on a clone | identical to the live file except rounding ties (next paragraph) |

**Rebuilds are not bit-identical.** With DuckDB's default 8 threads, float sums are added in a thread-dependent order,
and a value on an exact rounding tie then rounds either way. Three consecutive rebuilds of
`gold.swing_decision_lineup` differed from each other in 16 or 17 of 48,590 rows, each by 0.1, and
`gold.batter_game_stats` in 1 of 500,303 rows. With `BASEBALL_DUCKDB_THREADS=1` the rebuilds are exactly repeatable.
Every value on either side of a tie passes the independent checks. Between two rebuilt warehouses the suite's figures
move by at most 0.00003, and the starter extension's seasons-improved count reads 3 or 4 of 5. No decision changes.
The underlying aggregates predate this work; making them order-independent is a separate task.

**Numbers downstream of the changed features.** The session changed existing features, so models that read them moved.

| Figure | Before the session | Now |
|---|---|---|
| V2 baseline, selection / confirmation | 0.24038 / 0.24254 | 0.24028 / 0.24246 (paired −0.00009 [−0.00037, +0.00016] and −0.00007 [−0.00020, +0.00006]) |
| V2 per-season average, 2017–2025 / with 2026 | 0.2414 / 0.2417 | 0.2413 / 0.2416 |
| Elo-anchored model, 2017–2025 (Elo alone 0.24024) | 0.23974 | 0.23959 (Δ −0.00066, CI −0.00142 to +0.00003, 6/8) |
| Elo-anchored model, 2017–2026 (Elo alone 0.24068) | 0.24006 | 0.23995 (Δ −0.00073, CI −0.00142 to −0.00003, 7/9) |
| Opening line against the compact model, 2022–23 / 2024–25 | −0.00055 / −0.00112 | −0.00032 / −0.00105 |

The value-bet backtest was not re-measured, and the saved model artifacts were fitted on the earlier features.

**State of the live file.** The fixes above edit files that tables are fingerprinted on, which marked seven tables
stale: `silver.lineup_actual`, the three `player_features` tables, `gold.swing_decision_lineup`,
`platinum.game_features` and `platinum.lineup_features`. They were rebuilt on a copy with `BASEBALL_DUCKDB_THREADS=1`,
so the build is exactly repeatable. The copy differed from the previous live file in 41 cells by one rounding unit each
(10 batter, 1 starter, 30 swing-lineup), plus their copies downstream. On request it replaced the live file on
2026-10-11 at 15:57; the file it replaced is `data/warehouse_backup_pre_restamp_2026-10-11.duckdb`. `--check` and
`--validate` are clean, 77 of 78 gates pass (the leadoff check, as before), and every independent check reports 0
mismatches on the live file.

**Experiment rows now.** The 40 superseded `player_v2` rows (11:14 and 13:55) were deleted on request. Two batches
remain: 15:54, recorded on the live file's current tables and shown in §6.3, and 14:28, recorded on the previous
default-thread build. They agree on 19 of 20 rows; the starter extension on selection is the exception.
