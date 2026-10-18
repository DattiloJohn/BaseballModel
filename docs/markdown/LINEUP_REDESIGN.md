# Lineup-Level Redesign — Architecture & Migration Plan

> **Status (September 2026).** Phases 0–3 are built: `silver.player_xwalk`
> (`src/player_xwalk.py`), `silver.lineup_actual` and `platinum.lineup_features`
> (`src/lineup_pipeline.py`), and the player gold tables (`src/player_features.py`).
> Phase 4 is realised as the model notebook `src/notebooks/BaseballModel.ipynb`, whose
> `FEATURE_SET_VERSION` picks the `v1` team-level feature set or `v2`, which adds the lineup block
> (two notebooks, `BaseballModel` and `BaseballModelV2`, until 2026-10-18);
> see `src/feature_sets.py`. Phases 5 (live lineup prediction) and 6 (cleanup of dominated
> team features) are **not started**. `docs/markdown/README.md` describes the system as built;
> this document is the original plan and is kept for its rationale.

A plan to move from **team-aggregate** features to **expected-starting-lineup**
features, keeping the existing DuckDB `bronze → silver → gold → platinum`
architecture, the one-row-per-game grain, the walk-forward Brier metric, and the
`lag=1` leakage discipline.

> Grounding note: this plan is written against the *actual* warehouse
> (`data/warehouse.duckdb`, 31 tables). Where it references existing tables
> (`silver.pitches`, `bronze.retro_lineups`, `gold.sp_platoon`, …) those exist
> today. Everything prefixed `gold.batter_*`, `gold.pitcher_*`, `platinum.lineup_features`
> is new.

---

## 0. The one thing that must be built first: a player-ID crosswalk

Nothing in this plan works until player identities are reconciled, exactly as
`teams.py` reconciled the three *team* vocabularies. You have **three player-ID
namespaces** in the warehouse today and they do not join:

| Source | ID field | Example table |
|---|---|---|
| Baseball Savant / Statcast | **MLBAM id** (`batter`, `pitcher`, integer) | `silver.pitches` |
| MLB Stats API | **MLBAM id** (`personId`) | `bronze.mlb_boxscore` |
| Retrosheet | **retro id** (`player_id`, e.g. `troum001`) | `bronze.retro_lineups`, `retro_events` |

The good news: Statcast and MLB Stats API **both use MLBAM ids**, so live/modern
data already joins. Retrosheet (your only historical *actual-lineup* source) is
the odd one out.

**Build `silver.player_xwalk`** from the Chadwick Bill James register
(`chadwickbureau/register`, the same table `pybaseball.playerid_lookup` wraps):

```
silver.player_xwalk
  mlbam_id      BIGINT   -- key used everywhere downstream
  retro_id      VARCHAR
  fangraphs_id  VARCHAR  -- needed if you add FanGraphs (§6)
  bbref_id      VARCHAR
  name_full, birth_year, bats, throws, primary_pos
```

Ingest it once into bronze (`bronze.chadwick_register`), conform to
`silver.player_xwalk` with a uniqueness test on `mlbam_id`. This is the direct
analog of `teams.py` and belongs next to it. **Every** player join in the rest of
this document goes through `mlbam_id`.

---

## 1. Target architecture

Same four layers, same DuckDB, additive. The new grain that appears in gold is
**one row per (player, game)**; it collapses back to **one row per game** only at
the platinum layer, preserving your existing contract for `run_models.py`.

```
 EXISTING (unchanged)                       NEW (added)
─────────────────────────────────────────────────────────────────────────────
 bronze.statcast_pitches                    bronze.chadwick_register
 bronze.mlb_boxscore                        bronze.mlb_lineups        (official/probable)
 bronze.retro_* (lineups, events…)          bronze.mlb_transactions   (IL, call-ups)
        │                                    bronze.mlb_probables      (probable SP)
        ▼                                           │
 silver.pitches, silver.games ──────┐               ▼
                                     │        silver.player_xwalk
                                     │        silver.lineup_actual   (who started, order, pos)
                                     │        silver.lineup_expected (pre-game prediction)
                                     ▼               │
 gold.team_game_statcast            gold.batter_game_stats   ← rolling/platoon per hitter-game
 gold.sp_game_statcast              gold.pitcher_game_stats  ← rolling/platoon per pitcher-game
 gold.sp_platoon                    gold.bullpen_game_state  ← team bullpen freshness
        │                                           │
        ▼                                           ▼
 platinum.game_features  ◀──── LEFT JOIN ──── platinum.lineup_features (1 row/game)
        │
        ▼
 run_models.py  (team model, lineup model, or ensemble of both)
```

Design choice: **star schema, not fully normalized.** Keep a `batter_game_stats`
fact keyed by `(mlbam_id, game_pk, as_of_date)` and dimension-lite lookups
(`player_xwalk`, `silver.teams`). Normalizing rolling stats into long form
(player × window × metric) is elegant but murders DuckDB query planning when you
need 9 batters × 8 metrics × 3 windows wide per game. Store the fact wide-ish per
player-game; pivot to per-game at the platinum boundary.

---

## 2. DuckDB schema (new tables)

### Bronze (raw, immutable)
```sql
bronze.chadwick_register   -- id crosswalk source
bronze.mlb_lineups         -- Stats API live/gamefeed starters: game_pk, side, order, mlbam_id, pos
bronze.mlb_probables       -- probable starting pitchers per game_pk (posted days ahead)
bronze.mlb_transactions    -- IL placements/activations, recalls, options (typeCode, mlbam_id, date)
```
`bronze.retro_lineups` (exists) supplies **historical actual** starters 2016–2024.
`bronze.mlb_lineups` supplies **modern actual + live** starters. They union into
silver.

### Silver (clean, conformed, deduped)
```sql
silver.player_xwalk        -- §0
silver.lineup_actual        -- game_pk, team_side, batting_order(1-9), mlbam_id,
                            --   fielding_pos, is_home, game_date  [what actually started]
silver.lineup_expected      -- same shape, but the PRE-GAME prediction + a
                            --   `source` col: 'official' | 'projected' | 'recency'
```
`lineup_actual` is built by: retro_lineups (→ mlbam via xwalk) for historical,
mlb_lineups for modern, deduped on `(game_pk, team_side, batting_order)` with a
one-9-per-side constraint test.

### Gold (aggregated, leakage-safe, **as-of** grain)
```sql
gold.batter_game_stats
  mlbam_id, game_pk, game_date, is_home,
  -- season-to-date (as of the day BEFORE game_date):
  obp_std, slg_std, woba_std, xwoba_std, babip_std, barrel_pct_std, hardhit_pct_std, k_pct_std, bb_pct_std, pa_std,
  -- rolling 15 & 30 game:
  woba_r15, xwoba_r15, obp_r15, ... , woba_r30, xwoba_r30, ...,
  -- platoon (vs LHP / vs RHP), season-to-date:
  woba_vs_L, woba_vs_R, xwoba_vs_L, xwoba_vs_R, pa_vs_L, pa_vs_R,
  -- career (multi-season prior for stabilization):
  woba_career, pa_career,
  -- shrunk / empirical-Bayes estimates (the columns the model actually uses):
  woba_eb, xwoba_eb, wrcplus_eb
gold.pitcher_game_stats     -- FIP, xFIP, SIERA, k_pct, bb_pct, gb_pct, hr9, csw_pct,
                            --   xwoba_allowed, platoon vs L/R, rolling by START (not day)
gold.bullpen_game_state     -- team_side, game_pk: bp_woba_r30, bp_fip_r30,
                            --   pitches_last_1d/2d/3d, back_to_back_count, high_lev_ip_r7
```

**Every gold row is computed strictly from data dated `< game_date`** (the
`as_of` / `lag=1` rule). This is enforced the same way `functions.add_team_rolling_average_with_lag`
does it today — the window frame is `ROWS BETWEEN N PRECEDING AND 1 PRECEDING`,
never `CURRENT ROW`.

### Platinum (model-ready, one row per game)
```sql
platinum.lineup_features    -- 1 row / game_pk, the pivoted lineup block (§7)
-- and either extend platinum.game_features with these columns, or keep separate
-- and LEFT JOIN in a new view platinum.training_set_lineup.
```

---

## 3. ETL pipeline (incremental daily)

The pipeline is a DAG of idempotent, date-scoped steps. Daily run only touches
the new date's games + the player-dates they affect.

```
1. INGEST (bronze, append-only, upsert on natural key)
   a. mlb schedule + probables + official lineups for date D      → bronze.mlb_lineups, mlb_probables
   b. mlb transactions for date D                                 → bronze.mlb_transactions
   c. Statcast pitches for date D-1 (Savant lags ~1 day)          → bronze.statcast_pitches (exists)
   d. (weekly) refresh chadwick_register                          → bronze.chadwick_register

2. NORMALIZE IDS (silver)
   - resolve every mlbam/retro id via silver.player_xwalk; log unresolved ids to meta.dq_results

3. CONFORM LINEUPS (silver)
   - silver.lineup_actual  ← union(retro historical, mlb modern), deduped
   - silver.lineup_expected ← §5 fallback ladder, stamped with `source`

4. ROLLING / SPLIT STATS (gold)  -- the expensive step, but INCREMENTAL
   - Only recompute batter_game_stats / pitcher_game_stats for
     (players in date-D lineups) and only their as-of-D row.
   - Rolling windows read the player's own prior games (already in gold),
     so this is O(players today), not O(all history).

5. BULLPEN STATE (gold)
   - gold.bullpen_game_state for date-D teams from pitch/appearance log.

6. ASSEMBLE (platinum)
   - For each date-D game: pull 9 batters + SP per side from lineup_expected,
     join their gold as-of rows, pivot/aggregate into platinum.lineup_features (§7),
     LEFT JOIN onto platinum.game_features.

7. VALIDATE (meta.dq_results) — §8 runs after each stage; hard-stop on P0 failures.
```

**Incrementality in DuckDB.** Use `INSERT … ON CONFLICT DO UPDATE` (DuckDB
supports upsert with a PK/unique index) keyed on the natural grain
(`(mlbam_id, game_pk)` for gold, `game_pk` for platinum). Keep a
`meta.build_state` row per (table, date) — you already have `meta.build_state`
with 115 rows — so a re-run of a completed date is a no-op, matching how
`fetch_mlb_games.py` skips existing `game_pk`s today.

---

## 4. Feature engineering plan

### 4.1 Windows — recommendation (which to keep)

Baseball rate stats stabilize slowly; short windows are mostly noise. Concrete
recommendation per stat family:

| Window | Hitters | Pitchers | Verdict |
|---|---|---|---|
| Season-to-date | ✅ keep | ✅ keep | Best single signal; core feature. |
| Rolling 7 games | ❌ drop | ❌ drop | ~30 PA / 1 start — pure noise, negative EV vs complexity. |
| Rolling 15 games | ✅ keep | ⚠️ = last ~3 starts | Useful *hot/cold* signal for hitters; thin for SP. |
| Rolling 30 games | ✅ keep | ✅ keep (by **start**, not day) | Best "current form" window. |
| Last 50 / 100 PA | ❌ drop | n/a | Nearly collinear with rolling-15/30; not worth the second grain. |
| Career | ✅ keep as **prior only** | ✅ prior only | Not a feature itself — feeds the empirical-Bayes shrinkage. |
| Platoon (vs L / vs R) | ✅ **keep — high value** | ✅ keep | The single biggest reason to go player-level; platoon edge is why lineups change daily. |

So the surviving per-hitter window set is: **season-to-date, rolling-15,
rolling-30, platoon-vs-hand, career-prior**. For pitchers: **season-to-date,
rolling-30-starts, platoon-vs-hand, career-prior**. This is deliberately narrow —
9 hitters × 5 windows × 8 metrics is already 360 raw numbers per game; do not
expand it further without walk-forward evidence.

### 4.2 The robustness problem: small samples (do not skip this)

The reason a naive lineup model *underperforms* the team model is **sample size**.
On April 5, a hitter has 20 PA; a June call-up has 8 PA; a platoon-vs-LHP split
might be 15 PA all year. Raw rate stats on tiny samples are wild and tree models
overfit them.

**Fix: empirical-Bayes / regression-to-the-mean for every rate stat.** Store both
the raw and the shrunk value; the model uses the shrunk one (`*_eb` columns):

```
woba_eb = (woba_observed * PA + league_woba * PA_stabilize) / (PA + PA_stabilize)
```
with the known stabilization points (roughly: OBP ~300 PA, wOBA ~200, SLG ~320,
K% ~60 PA, BB% ~120, HR% ~170, xwOBA stabilizes faster than wOBA). For platoon
splits, shrink toward the player's *own overall* rate, then toward league. This
single transformation is worth more than any extra window.

Add an explicit `*_pa` (sample-size) column alongside each rate so the model can
learn to discount thin splits itself.

### 4.3 Pitchers

Per-start grain (not per-day). Metrics: **FIP, xFIP, SIERA, K%, BB%, GB%, HR/9,
CSW%, xwOBA-allowed, and platoon xwOBA vs L/R.** Your `functions.py` already has
FIP/xFIP/WHIP and the CSW pitch-description sets, and `gold.sp_platoon` already
computes SP wOBA/xwOBA vs `stand` — extend that table rather than starting over.
SIERA is the one genuinely new formula to add to `functions.py` (with a unit test
against a known value, matching the existing test pattern).

### 4.4 Bullpen — recommendation: **stay team-level, but add freshness**

Player-level bullpen features are a trap: you cannot know *which* 3–4 relievers
will pitch, in what leverage, before the game. Keep bullpen as a **team rolling
aggregate** (`bp_fip_r30`, `bp_woba_r30`) and add the features that actually
move win prob and *are* knowable pre-game:

- `pitches_last_1d / 2d / 3d` (fatigue),
- `back_to_back_count` (relievers used yesterday & the day before → unavailable),
- `closer_available` flag, `high_leverage_ip_last7`,
- `bp_days_rest_weighted`.

This is the right altitude: bullpen usage is a team/scheduling phenomenon, lineups
are a player phenomenon.

### 4.5 Team context (keep everything you have)

Rest days, Pythagorean, travel, park — all your existing team features survive as
`platinum.game_features` and are LEFT-JOINed in. Lineup features *augment*, they
don't replace.

### 4.6 Additional lineup-aware features (high-value subset)

From your list, the ones most likely to pay off, ranked:

1. **Projected lineup wOBA / wRC+** — Σ(hitter `woba_eb` × expected PA-share for
   their slot). This is the flagship aggregate; see §7.
2. **SP × opposing-lineup platoon matchup** — count of opposing hitters with the
   platoon advantage vs this SP, and their aggregate `woba_vs_hand`. You already
   have the SP-vs-lineup matchup scaffold in `data_pipeline`.
3. **Lineup handedness**: `n_LHB`, `n_switch`, `n_RHB` (drives platoon vs the SP).
4. **Days rest per starter / regulars-rested count** — captures "B-lineup" games.
5. **Lineup continuity** — # starters shared with the team's previous game
   (proxy for rest-day/scrub lineups; historically predictive of run scoring).
6. **Star concentration** — top-3 hitters' aggregate `wrcplus_eb`.
7. **Bullpen freshness** (§4.4).

Lower priority / skip for v1 (weak signal, high engineering cost, or leakage-prone):
average sprint speed, catcher framing, infield/outfield defense, "team chemistry",
travel fatigue beyond simple rest, expected lineup WAR. Defense/framing are real
but small and better folded into a single team-defense prior than nine sparse
columns. Add them only after the core lineup block beats the team model.

---

## 5. Predicting the lineup before it's official

Key fact that reframes the whole problem: **official lineups are posted ~3–4
hours before first pitch**, well before game time. So at normal inference time you
usually *have* the real lineup — the prediction problem only bites for early
markets (morning-of, or days ahead). Design a **fallback ladder**, stamped into
`silver.lineup_expected.source`:

```
1. OFFICIAL   — Stats API live feed once lineups posted (T-4h → T-0). Use as-is.
2. PROJECTED  — a daily projected-lineup feed (Rotowire / Baseball Press /
                FantasyPros) for the window before official posting.
3. RECENCY    — model your own: for each slot, most frequent starter in last 10
                team games AT that position, adjusted for:
                  • platoon: swap in the strong-side platoon bat vs today's SP hand,
                  • rest: if a regular started the last N games, down-weight (rest day),
                  • IL/transactions (bronze.mlb_transactions): drop IL'd players,
                  • call-ups: include recent debutants from transactions.
4. TEAM-LEVEL FALLBACK — if you can't field 9 with confidence, fall back to the
                existing team-aggregate features for that game (this is *why* you
                keep the team model — see §9 ensemble).
```

**Crucial training/inference symmetry to avoid leakage-by-optimism:** train on
whatever source you'll actually have at inference. If you train on *actual*
lineups but deploy on *predicted* ones, you overstate accuracy. Practical
recommendation: **train on actual starters** (they're genuinely known pre-first-pitch
and it's the cleanest signal), and separately **measure the degradation** by
scoring the model on `lineup_expected` (recency/projected) vs `lineup_actual`.
Report both Brier numbers. The gap is your "how much does lineup uncertainty cost
me" metric.

Edge cases to handle explicitly in `silver.lineup_expected`:
- **Doubleheaders**: two `game_pk`s same date/teams — key on `game_pk`, never date;
  you already disambiguate DHs by score in `odds_join.py`, reuse that logic.
- **Late scratches**: official lineup can change; snapshot with a timestamp and take
  the last pre-first-pitch version.
- **Pinch hitters / in-game subs**: irrelevant to the *starting* lineup — the model
  is pre-game, so use `retro_lineups` starters / `sub_type='start'`, ignore
  `retro_substitutions` except for validation.
- **Pitchers batting / universal DH**: post-2022 both leagues use DH; pre-2022 NL
  pitchers hit — handle the DH slot conditionally by season.

---

## 6. Data sources — what each adds

| Source | Have it? | Contributes | Verdict |
|---|---|---|---|
| **MLB Stats API** | ✅ | Schedule, boxscores, **official + probable lineups (live feed)**, transactions/IL | **Primary.** Add the lineup, probables, transaction endpoints — this is where live lineups come from. |
| **Baseball Savant (Statcast)** | ✅ | Per-pitch, per-player xwOBA/Barrel/HardHit/CSW, `stand`/`p_throws` for platoon | **Primary.** Already player-level via `batter`/`pitcher` MLBAM ids. Your best hitter/pitcher-quality source. |
| **Retrosheet** | ✅ (bronze, unused) | **Historical actual lineups 2016–2024** (`retro_lineups`), plus events for validation | **Primary for history.** This is the #1 currently-wasted asset (`docs/markdown/README.md` "Known gaps" #1). Turning `retro_lineups` into features is exactly this project. |
| **Chadwick register** | ❌ add | The player-ID crosswalk (§0) | **Required.** Cheap, static, weekly refresh. |
| **FanGraphs** | ❌ optional | wRC+, WAR, SIERA, projections (Steamer/ZiPS depth charts = a *projected-lineup* + true-talent source) | **High value, add after v1.** wRC+ and projections are hard to compute yourself well; Steamer depth charts also solve lineup prediction. Note ToS on scraping. |
| **Baseball Reference / Lahman** | ❌ optional | Biographical, historical career lines, handedness | Lahman is a fine offline source for `bats`/`throws`/age if you'd rather not lean on Chadwick alone. Low priority. |
| **Projected-lineup feed** (Rotowire/Baseball Press/FantasyPros) | ❌ add | Pre-official expected lineups (the §5 PROJECTED tier) | Add if you care about early markets; otherwise the RECENCY model suffices. |

You do **not** need a new pitch source — Statcast already carries everything at
player grain. The gaps are all *identity* (Chadwick) and *lineup* (Stats API live
+ Retrosheet history).

---

## 7. Modeling — how to represent a lineup

Evaluate the three options against **prediction quality + robustness**, which is
what your walk-forward Brier rewards:

**Option 1 — 9 positional feature blocks (`home_batter_1_*` … `_9_*`).**
Rejected as the primary design. Batting-*order slot* carries very little
independent signal (a #2 hitter vs #5 hitter differ by ~0.5 PA/game and managers
assign slots inconsistently), yet it creates 9× the columns, 9× the sparsity, and
lets tree models carve spurious splits on "batter_7_xwOBA". It also breaks under
lineup uncertainty — if you mis-predict who bats 6th vs 7th, every positional
feature shifts even though the *set* of hitters is right.

**Option 2 — pure aggregates** (mean OBP, projected lineup wOBA, top-4 vs bottom-3).
Robust and low-dimensional, but throws away the star-concentration and
matchup-shape information that is the point of going player-level.

**Option 3 — hybrid. ✅ Recommended.** Specifically:
- **Primary signal = order-invariant aggregate**: `proj_lineup_woba` =
  Σ(hitter `woba_eb` × PA-weight for their slot), plus `proj_lineup_wrcplus`,
  `proj_lineup_xwoba`. PA-weights are the (nearly fixed) league PA-share by lineup
  slot (~4.6 down to ~3.9 PA/game), so slot enters only as a smooth weight, not a
  hard feature. This is robust to slot mis-prediction.
- **Plus a small set of shape features**: top-3 aggregate wRC+, bottom-3 aggregate
  wRC+, lineup handedness counts, platoon-matchup count vs the SP (§4.6).
- **Plus full individual features for the two players who dominate variance**: the
  two **starting pitchers** (SP is ~the single biggest per-game lever). Keep SP as
  rich individual feature blocks (`home_SP_*`, `away_SP_*`) — that's where Option-1-style
  granularity actually pays.

Net: **rich individual features for pitchers, aggregate-with-a-few-shape-features
for hitters.** This maximizes signal where it exists (SP, overall lineup strength,
platoon shape) while staying robust to the noise (exact batting slot) and the
sparsity that would otherwise sink a tree ensemble. Validate by adding the lineup
block to the existing feature set and comparing walk-forward Brier — ship it only
if it beats the team-only model out of sample.

---

## 8. Validation & data-quality tests

Automated checks per stage, written into `meta.dq_results` (the table exists),
run by the pipeline with **P0 = hard-stop**, matching `retrosheet/validate.py`'s
existing pattern. Mirror them with pytest cases alongside the current 41 tests.

**Lineup integrity (silver.lineup_actual / _expected)**
- Exactly 9 batting slots per (game_pk, team_side); no gaps 1–9. *(P0)*
- No duplicate `mlbam_id` within a lineup. *(P0)*
- `batting_order ∈ 1..9`, `fielding_pos ∈ 1..10` (10=DH). *(P0)*
- Every `mlbam_id` resolves in `silver.player_xwalk`; unresolved → dq_results. *(P0)*
- DH slot present iff (season ≥ 2022 or AL home pre-2022). *(P1)*
- Modern games: `lineup_actual` matches the Stats API official lineup ≥ 99%
  (sampled reconciliation). *(P1)*

**Leakage (the most important — extend `tests/test_leakage.py`)**
- Every `gold.*_game_stats` row uses only rows with `game_date < target game_date`.
  Assert the window frame excludes CURRENT ROW (the existing lag=1 test, extended
  to the player grain). *(P0)*
- A player's first-ever game has NULL rolling features, not zero and not the
  season value. *(P0)*
- Platoon splits as-of date D exclude PA from game D. *(P0)*

**Stats sanity (gold)**
- Rate stats in plausible ranges (OBP 0–1, wOBA 0–.600, K% 0–.6…). *(P1)*
- `*_pa` ≥ 0 and monotonically non-decreasing over a player's season. *(P1)*
- No unexpected NULLs after the empirical-Bayes step (shrinkage should always
  produce a value once league prior exists). *(P1)*

**Join / assembly (platinum)**
- `platinum.lineup_features` has exactly 1 row per `game_pk`, count ==
  `platinum.game_features`. *(P0)*
- No game loses rows in the LEFT JOIN (every game keeps its team features even if
  lineup is incomplete → team-fallback). *(P0)*
- Row-count and null-rate diff report vs previous build (you already diff
  before/after; keep that habit).

**Historical consistency**
- Season-level aggregates of the player features reconcile to known league totals
  (e.g. league wOBA by season within tolerance). *(P1)*

---

## 9. Migration plan (from team-level to lineup-level)

Additive and reversible — never break the working −2.4% baseline.

**Phase 0 — Identity.** Build `bronze.chadwick_register` → `silver.player_xwalk`
+ uniqueness test. (Unblocks everything.)

**Phase 1 — Actual lineups.** Build `silver.lineup_actual` from `retro_lineups`
(historical) + Stats API (modern). Validate §8 lineup-integrity. No features yet —
just prove you can field a correct 9 for all 19,390 games.

**Phase 2 — Player gold tables.** `gold.batter_game_stats` /
`gold.pitcher_game_stats` with the §4 windows + empirical-Bayes. Reuse
`functions.py` formulas and the lag helper; add SIERA + EB shrinkage as new tested
functions. Extend `tests/test_leakage.py` to the player grain.

**Phase 3 — Platinum lineup block.** Assemble `platinum.lineup_features` (§7
hybrid) keyed to `lineup_actual`. LEFT JOIN onto `game_features`. Now you have a
combined feature set but haven't changed the model.

**Phase 4 — Model bake-off.** In `run_models.py`, train three configs on the same
walk-forward splits: (a) team-only [current], (b) lineup+team, (c) an **ensemble**
of the two (soft-vote, which your infra already supports). Compare Brier and 2024
ROI. Ship whichever wins out-of-sample. Keep the team model as the fallback for
games with incomplete lineups (§5 tier 4).

**Phase 5 — Live lineup prediction.** Add `bronze.mlb_lineups`/`mlb_probables`/
`mlb_transactions` ingest and `silver.lineup_expected` (§5 ladder). Measure the
actual-vs-expected Brier gap. This is only needed for live deployment / early
markets; backtesting uses actual lineups.

**Phase 6 — Cleanup.** Once the lineup model wins, retire dead code and any
team-level features it dominates (permutation-importance ~0), exactly as the
`park_factor` removal was done. Update `docs/markdown/README.md` (resolve "Known gap #1").

---

## 10. Expected performance, tradeoffs, and honest risks

**Upside.** The team model's stated ceiling is ~0.247 Brier and it loses to the
market (0.2460 vs 0.2403). The largest *known* miss for a team model is exactly
what lineups encode: rest-day "B lineups", platoon advantage vs today's SP, and
call-up/IL churn. Player-level features are the most plausible path to closing the
~0.006 Brier gap to the closing line. SP-vs-lineup platoon matchup is the single
most promising new feature.

**Tradeoffs / risks (be sober):**
- **Sample size** is the real enemy; without the §4.2 empirical-Bayes shrinkage,
  the lineup model will likely *lose* to the team model, especially April–May.
- **Dimensionality**: even the hybrid adds dozens of columns to a 382-col set on
  ~19K rows. Watch for overfit; the aggregate-first design (§7) is specifically to
  contain this. Let permutation importance prune.
- **Lineup-prediction error** caps live gains — the market already prices official
  lineups. Your edge, if any, is in the projected-lineup window or in better
  *combining* lineup quality with everything else, not in the lineup itself.
- **Engineering cost & incremental correctness**: the player grain multiplies the
  data ~18× (players/game). The incremental daily design (§3) is not optional at
  this scale — a full rebuild per day would be too slow.
- Net expectation: a **modest** Brier improvement (single-digit thousandths) if
  the shrinkage and hybrid representation are done right; a **regression** if they
  aren't. Treat it as a calibration experiment gated on walk-forward evidence,
  consistent with how this project already reasons about itself.

---

## 11. Keeping it modular / production-ready

- **`player_xwalk` next to `teams.py`** — one canonical identity module per entity
  type; no per-module id logic (the same discipline that fixed the `ATH` divergence).
- **Formulas stay pure in `functions.py`** (SIERA, empirical-Bayes shrinkage,
  PA-weighting) with unit tests against known values — no I/O, same as today.
- **One builder function per gold table** in a new `src/lineup_pipeline.py`
  (parallel to `data_pipeline.py`), each idempotent, date-scoped, upsert-based,
  logging to `meta.build_state` — don't bloat the already-huge `data_pipeline.py`.
- **Windows as config knobs** — feed the batter/pitcher window lengths through the
  same `tune_windows.py` sweep machinery so they're tuned, not guessed.
- **Extend the test suite** (leakage at player grain is the priority) and wire the
  §8 dq checks into the pipeline as hard-stops.
- **Remove obsolete code/tables** only after the bake-off proves the replacement,
  and record it in `docs/markdown/README.md` — the repo's established change ritual.

---

### TL;DR of the recommendations
1. Build a Chadwick player-ID crosswalk first — nothing works without it.
2. `retro_lineups` (already in bronze, unused) is your historical actual-lineup goldmine.
3. Keep windows to **season / r15 / r30 / platoon / career-prior**; drop 7-game and PA-based.
4. **Empirical-Bayes shrinkage on every rate stat** is the make-or-break robustness step.
5. Represent hitters as an **order-invariant projected-lineup aggregate + a few shape features**, pitchers as **rich individual blocks**; bullpen stays **team-level + freshness**.
6. Official lineups post ~3–4h pre-game, so train on **actual** starters; build a recency/projection fallback only for early markets, and keep the **team model as ensemble + fallback**.
7. Migrate additively in phases, gated on walk-forward Brier — never break the working baseline.
