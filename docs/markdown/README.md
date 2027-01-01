# BaseballModel — Architecture

The project predicts **MLB home-team win probability** before first pitch. It covers
~25,193 regular-season games from 2016 to 2026 (2020's 60-game season included since 2026-12-16, see "The 2020 season"; 2026's Retrosheet weather and
umpires were loaded on 2026-12-21, §9 gap 10). **The 2000–2015 history (38,870 more
games, box scores, lineups and play-by-play only) is installed in
`data/warehouse.duckdb` since 2026-12-09 (§9 item 44).** Models are judged by
**Brier score** under season-by-season walk-forward validation.

**DuckDB is the single source of truth.** `data/warehouse.duckdb` holds every dataset
in layers (bronze → silver → gold → platinum, plus `meta`). External files are ingested
into bronze once; everything downstream is derived inside the database. The model
notebooks build the feature frame in-process from the warehouse (~3 s, identical to the
stored `platinum.game_features`).

This document describes the code as it is. `docs/markdown/LINEUP_REDESIGN.md` is the
original plan for the lineup features and is kept for its rationale.

---

## Start here: the project in plain English

**What it does.** Before a baseball game starts, the project estimates the chance that the home team
wins. It also estimates the total runs, the winning margin and the starting pitchers' strikeouts.

**How it works, step by step.**

1. **Collect.** It downloads the results and details of past games from public sources.
2. **Store.** Everything goes into one database file, called the *warehouse*. Raw downloads are
   kept as they came, and cleaned-up tables are made from them.
3. **Describe.** For each game it works out facts known *before* the first pitch: how strong each
   team is, who is pitching, who is batting, the weather.
4. **Learn.** A model studies past seasons to see which facts went with winning.
5. **Test.** The model predicts a season it has never seen, and its answers are compared with what
   happened. This is repeated season by season.
6. **Show.** Notebooks and web pages present the results.

**How good is it?** The score is the *Brier score*: how far the predicted chances were from what
happened, where **lower is better** and always saying "50%" scores 0.25. The main model scores
about 0.240. Baseball is close to a coin flip, so small differences matter. The model beats a plain
team rating, but it does **not** beat the betting market, and nothing here has shown a reliable way to
make money from betting.

**Where things are.**

| Folder in `src/` | In plain words |
|---|---|
| `mlb/`, `statcast/`, `retrosheet/`, `weather/`, `odds/` | Collect: one folder for each source of data |
| `warehouse/` | Store: builds the database, checks it and updates it every morning |
| `players/`, `pitch_metrics/`, `features/` | Describe: how good the players, pitches and teams are |
| `modeling/` | Learn and test: who will win |
| `totals/`, `spreads/`, `strikeouts/` | Learn and test: total runs, winning margin, strikeouts |
| `pbp_winner/` | A separate try at predicting the winner from play-by-play alone |
| `sequencing/` | Which pitch comes next, and whether the order of pitches matters |
| `analysis/` | Explains things, such as why a team won or how far a statistic can be trusted; it does not predict games |
| `core/` | Small tools the other folders share |
| `notebooks/` | Pages to run step by step and read. **Start with `BaseballModel.ipynb`** |

Outside `src/`, `dashboards/` holds the web pages and `tests/` the automatic checks of the code.
Most code files open with a line starting "In plain words". Files that build database tables do not
have one yet: changing even a comment in them marks their tables as out of date, so it waits for
the next rebuild of those tables.

**Words you will meet.**

| Word | Meaning |
|---|---|
| Feature, input | A fact about a game that the model may use |
| Leakage | Accidentally using something that was not known before the game. It makes a model look better than it is, so section 4 lists the rules against it |
| Walk-forward | Testing in time order: learn from earlier seasons, predict the next one |
| Calibration | Whether a "60% chance" really happens about 60% of the time |
| Elo | A team strength rating that goes up after wins and down after losses |
| Closing line | The betting market's last price before the game; used only for comparison |
| Bronze, silver, gold, platinum | The layers of the database: raw, cleaned, calculated, ready for the model |
| Stale | A table that is out of date because its code or its data changed |
| Stuff+, Location+ | Grades for how hard a pitch is to hit, and how well it was placed; 100 is average |
| Experiment | An idea that was tested. Many were tried, and few were adopted |

Everything below is the technical reference.

---

## 1. Data flow

```
 EXTERNAL SOURCE            INGEST COMMAND                     WAREHOUSE TABLES
───────────────────────────────────────────────────────────────────────────────────────
 Baseball Savant       →  statcast_download.py (landing CSV) →  bronze.statcast_pitches
                          + warehouse --layers bronze            (append unseen games)
 MLB Stats API         →  fetch_mlb_games.py                 →  bronze.mlb_boxscore
 MLB Stats API         →  mlb_lineups.py                     →  bronze.mlb_lineups (starting lineups)
 MLB Stats API         →  mlb_play_by_play.py (gzip JSON) →  bronze.mlb_pbp_plays/events/runners/credits
 Chadwick register     →  player_xwalk.py                    →  bronze.chadwick_register
 Retrosheet game logs  →  retrosheet/pipeline.py (parquet)   →  bronze.retro_*  (via warehouse)
 Retrosheet events     →  retrosheet/events.py               →  bronze.retro_events/…
 SBR odds JSON         →  odds_join.py                       →  silver/gold SBR odds (legacy)
 The Odds API          →  odds_api/pull.py (JSON Lines)      →  bronze/silver odds_api_* prices
 The Odds API          →  odds_api/props_pull.py (JSON Lines) → bronze/silver odds_api_pitcher_prop_*
                          + odds_api/props_load.py, props_players.py (MLB ids)
                          + odds_api/load.py
 MLB Stats API         →  odds_api/match.py, odds_api/close.py → silver.odds_api_event_games,
                                                                 bronze.mlb_first_pitch, closing lines,
                                                                 platinum.game_odds, game_spread_total

 warehouse.py            bronze → silver.games · teams · team_game · game_boxscore ·
                                   pitches · game_crosswalk
 player_xwalk.py                  silver.player_xwalk
 lineup_pipeline.py               silver.lineup_actual (from bronze.mlb_lineups)
 warehouse.py                     gold.team_game_statcast
 player_features.py               gold.batter_game_stats · pitcher_game_stats · bullpen_game_stats
 pitch_plus.py                    gold.pitcher_game_plus · pitcher_rolling_plus_metrics
 pitch_tunnel.py                  gold.pitch_tunnel_game · pitch_tunnel_rolling
 swing_decision.py                gold.swing_decision_game · _rolling · _lineup
 team_strength.py                 gold.team_strength (Marcel prior + Elo)
 weather.py                       gold.game_weather (game-time temperature / wind categories)
 umpire.py                        gold.umpire_game · starter_edge_share (plate-umpire tendency, starters' border share)
 bullpen_availability.py          gold.pitcher_appearance · reliever_rest_effect · reliever_availability ·
                                   bullpen_availability (who is on hand and rested; experiments only)
 platoon_splits.py                gold.platoon_game_splits · platoon_player_game · platoon_game
                                   (same/opposite-hand splits and groups; experiments only)
   platoon_corrected.py           gold.platoon_corrected_inputs (corrected versions of the V2
                                   platoon inputs; experiments only)
 defense.py                       gold.catcher_framing_game · fielding_responsibility ·
                                   fielder_defense_game · defense_game (catcher framing and
                                   fielders' outs above expected; experiments only)
 warehouse.py  → data_pipeline.py platinum.game_features (+ lazily gold.team_batting_statcast,
                 statcast_aggregates.py   sp_game_statcast, sp_platoon) · meta.feature_columns ·
                                   views training_set / inference_set
 lineup_pipeline.py               platinum.lineup_features · views *_lineup

 NOTEBOOKS   data_pipeline.build_game_features → feature_sets → run_models / backtest → reporting
 EXPERIMENTS elo_model / run_models → model_experiments → meta.model_experiments
 RUNS        run_models → model_runs → meta.model_runs · model_run_seasons · model_run_predictions
 MODELS      search winner → model_store → data/models/*.joblib · meta.model_artifacts
 ANALYSIS    silver.pitches → win_explainer → nothing stored (each game's margin in 24 pieces)
 TOTALS      total_features → total_models → total_backtest / total_reporting
             → BaseballModelTotal.ipynb · data/models/totals/*.joblib · meta.total_model_*
 SPREADS     spread_features → spread_models → spread_backtest / spread_reporting
             → BaseballModelSpread.ipynb · data/models/spreads/*.joblib · meta.spread_model_*
 STRIKEOUTS  strikeout_features → strikeout_models → strikeout_backtest / strikeout_reporting
             → BaseballModelStrikeouts.ipynb · data/models/strikeouts/*.joblib · meta.strikeout_model_*
```

### Build order (runbook)

The build is a DAG spread over several commands. A clean rebuild runs them in this order
(`PY` = the framework Python 3.12 interpreter):

| # | Command | Builds |
|---|---|---|
| 1 | `$PY -m src.statcast.statcast_download --start-year Y --end-year Y` | landing CSVs (only when adding Statcast) |
| 2 | `$PY -m src.mlb.fetch_mlb_games --seasons Y …` | `bronze.mlb_boxscore` (idempotent upsert) |
| 2a | `$PY -m src.mlb.mlb_lineups --seasons Y …` | `bronze.mlb_lineups`: MLB Stats API starting lineups, the source of `silver.lineup_actual` (step 6); `--compare` audits them against Retrosheet's lineups |
| 3 | `$PY -m src.warehouse.warehouse --layers bronze silver` | Statcast append, `bronze.retro_*` from parquet, silver spine |
| 4 | `$PY -m src.retrosheet.pipeline --from-warehouse` then `$PY -m src.warehouse.warehouse --layers silver` (re-matches `bronze.retro_games` to `silver.games`; use `--skip-download` instead when the raw game logs are on disk — they are not now) | crosswalk parquet → `silver.game_crosswalk` (the matcher reads `silver.games`, so silver is built on both sides of it) |
| 5 | `$PY -m src.warehouse.player_xwalk` | `silver.player_xwalk` |
| 6 | `$PY -m src.players.lineup_pipeline --no-features` | `silver.lineup_actual` |
| 6b | `$PY -m src.warehouse.finished_later` | `silver.finished_later`: the games finished on a later day (suspended and resumed: Retrosheet `suspended`, or played on two dates in `bronze.mlb_first_pitch`), which no history counts (§9 item 28). Needs `bronze.mlb_first_pitch`, which step 20 refreshes: a from-scratch build fetches it first. Every builder from step 7 on reads it; without it every game counts |
| 7 | `$PY -m src.warehouse.warehouse --layers gold` | `gold.team_game_statcast` |
| 8 | `$PY -m src.pitch_metrics.pitch_plus` (or `--rolling-only`) | Stuff+/Location+ (a full run retrains the frozen graders; reproducible, see §7). Before step 9: the starter priors read career Stuff+ |
| 9 | `$PY -m src.players.player_features` | batter / pitcher / bullpen form, incl. the Stuff+-informed starter priors |
| 10 | `$PY -m src.features.team_strength` | `gold.team_strength`: Marcel-style run-differential prior + Elo with a starter adjustment (reads `silver.games` and `silver.game_boxscore`) |
| 11 | `$PY -m src.features.weather` | `gold.game_weather`: Retrosheet game-time weather → temperature and wind categories (reads `bronze.retro_weather` through `silver.game_crosswalk`) |
| 12 | `$PY -m src.features.umpire` | `gold.umpire_game` (plate umpire's pre-game strikes-above-expected score and category; frozen expected-strike model on seasons ≤ 2021) and `gold.starter_edge_share` (starters' pre-game border-pitch share); reads `silver.pitches`, `silver.games`, `silver.game_boxscore`, `silver.game_crosswalk`, `bronze.retro_umpires` |
| 12a | `$PY -m src.players.bullpen_availability` | `gold.pitcher_appearance` (every pitcher's line in every game), `gold.reliever_rest_effect` (how much less a reliever is used in each of ten rest states, frozen on seasons ≤ 2021), `gold.reliever_availability` (each reliever on hand for each team-game) and `gold.bullpen_availability` (five pre-game columns per team-game); reads `silver.pitches`, `silver.games`, `silver.game_boxscore`. About two seconds. Nothing downstream reads it except the `bullpen_*` experiment suites (not adopted, §9 item 16) |
| 12a2 | `$PY -m src.players.platoon_splits` | `gold.platoon_game_splits` (plate appearances and expected wOBA by own side and opponent's hand, per game and player), `gold.platoon_player_game` (each lineup hitter's and listed starter's as-of hand, shrunk same/opposite-hand split and group) and `gold.platoon_game` (each batting side's nine against the opposing starter); reads `silver.pitches`, `silver.games`, `silver.lineup_actual`, `silver.game_boxscore`. About 2 seconds |
| 12a3 | `$PY -m src.players.platoon_corrected` | `gold.platoon_corrected_inputs` (corrected versions of the V2 platoon inputs, one row per game, `pfix_<group>__<column>`); reads `gold.batter_game_stats`, `gold.pitcher_game_stats`, `gold.platoon_player_game`, `silver.lineup_actual`. Under a second |
| 12a4 | `$PY -m src.players.defense` | `gold.catcher_framing_game` (each catcher's taken pitches, league-adjusted strikes above expected and pre-game framing score, per game and side), `gold.fielding_responsibility` (each position's share of outs per batted-ball type and 5° spray bin, with the bin's xBA offset; frozen on seasons ≤ 2021), `gold.fielder_defense_game` (each fielder's chances, outs above expected and pre-game rating, per game and side) and `gold.defense_game` (per game side: the starting catcher's extra strikes, tonight's fielders' and the team's own outs above expected per game); reads `silver.pitches`, `silver.games`, `silver.lineup_actual`, `silver.game_crosswalk`, `bronze.retro_games`, `bronze.mlb_schedule_info` (the venue of a game Retrosheet does not cover: run step 12c first). Refits the umpire module's frozen expected-strike model (the same rows and fit). Experiments only (§9 item 27) |
| 12a5 | `$PY -m src.strikeouts.strikeout_pitch_inputs` (`--report`: the gates, read-only) | `gold.strikeout_pitch_inputs` (added 2026-10-25): one row per start (48,590), the 32 lag-1 pitch-level inputs of the strikeout model's `pitch_detail` group (arm angle, spin-axis deviation, release spread, four-seam approach angle, mix entropy, velocity fade, times-through-order penalty, edge called strikes, count leverage, two-strike selection, run value, contact quality allowed, team shift rate, and the lineup's two-strike, bat-tracking, location and arm-slot rates). Reads `silver.pitches`, `silver.games`, `silver.game_boxscore`, `silver.lineup_actual` and `silver.finished_later`; about 25 seconds, single-threaded reads (bit-identical rebuilds). Gates: one row per box-score start, no duplicate, mean arm angle, approach angle, entropy, two-strike contact and run value in range |
| 12a6 | `$PY -m src.strikeouts.strikeout_matchup_inputs` (`--report`: the gates, read-only) | `gold.strikeout_matchup_inputs` (added 2026-10-25): one row per start (48,590), the strikeout model's `matchup` group (research items 33–34): tonight's lineup's strikeout rate against pitchers in the starter's fastball-speed band and against pitchers of his arsenal group, each with its gap from the lineup's overall rate, plus the starter's pre-game fastball speed, band and group (not inputs). Reads `silver.pitches`, `silver.games`, `silver.game_boxscore`, `silver.lineup_actual` and `silver.finished_later`; about 10 seconds, single-threaded reads. Gates: one row per box-score start, no duplicate, banded and grouped shares, mean rates and gap in range |
| 12a7 | `$PY -m src.strikeouts.strikeout_umpire_inputs` (`--report`: the gates, read-only) | `gold.strikeout_umpire_inputs` (added 2026-10-26): one row per game (24,295), the strikeout model's `umpire` group (research item 89): the plate umpire's strikeouts and walks per plate appearance above expected over his previous 100 plate games (`umpire_k_above_exp`, `umpire_bb_above_exp`), with the game's own counts and expected counts (not inputs). Reads `silver.pitches`, `silver.games`, `gold.batter_game_stats`, `gold.umpire_game` and `silver.finished_later` (after `player_features` and the umpire table); about a second. A season has no plate umpires until Retrosheet publishes it. Gates: one row per game, no duplicate, valued share, mean rates above expected and the actual-to-expected strikeout ratio in range |
| 12a8 | `$PY -m src.strikeouts.strikeout_context_inputs` (`--report`: the gates, read-only) | `gold.strikeout_context_inputs` (added 2026-10-30): one row per start (48,590), the strikeout model's `game_context` and `hook` groups (research items 45/93, 47, 57, 64 and 92): `no_dh_game` (pitchers bat for both sides, read from the posted lineups), `is_night`, `local_start_hour` and `twilight_start` (the Eastern first-pitch time converted to the park's time zone), `era_pitch_clock`, `era_abs`, and the team's starters' mean pitches, mean batters faced and third-time-through-the-order share over its previous 20 games (`team_starter_pitches_r20`, `team_starter_bf_r20`, `team_tto3_share_r20`; a team-level proxy for the manager's hook, since no managers are held). Reads `silver.games`, `silver.game_boxscore`, `silver.game_crosswalk`, `silver.lineup_actual`, `bronze.retro_games`, `gold.pitcher_appearance` and `silver.finished_later`; about a second. Gates: one row per start, no duplicate, every start has a time zone, no pitcher bats from 2022, the no-DH share before 2022, night share and its agreement with Retrosheet's day/night flag, twilight share, hook coverage and level. |
| 12c | `$PY -m src.mlb.fetch_schedule_info` (`--refresh`: download again; `--report`: gates) | `bronze.mlb_schedule_info` (added 2026-10-30): one row per regular-season game (2000-2026) from the MLB schedule: the venue (id, coordinates, **its own time zone**, elevation, field azimuth, wall distances, capacity, roof), the series (game number, length), MLB's day/night label, the doubleheader flag, attendance, duration and first pitch. One request per season, cached under `data/raw/mlb_schedule_info/`. Run **before** step 12a4 (the venue, for ballparks) and step 12a8 (the time zone). Gates: every `silver.games` game present on its own date, a venue and a zone on every row, durations present. |
| 12c2 | `$PY -m src.mlb.mlb_play_by_play --download` once (new games only), then `--build` (`--report`: gates) | `bronze.mlb_pbp_plays`, `bronze.mlb_pbp_events`, `bronze.mlb_pbp_runners`, `bronze.mlb_pbp_credits` (added 2026-12-03): MLB's play-by-play for every `silver.games` game, rebuilt from the cached responses in `data/raw/mlb_play_by_play/` (one request per game, never repeated). Needs `silver.games`, `bronze.mlb_boxscore` and `silver.pitches` for its gates. Feeds the season totals (12d1b) and the play-by-play experiment modules. |
| 12d | `$PY -m src.statcast.savant_leaderboards` (`--refresh`, `--report`) | Baseball Savant's season leaderboards, one CSV per board and season cached under `data/raw/savant_leaderboards/` with a pause between requests; a cached file is never asked for again. **Model inputs:** `bronze.savant_sprint_speed` (6,671; 2015-2026) and `bronze.savant_pop_time` (952; 2015-2026, the 2026 board fetched 2026-12-28 with the owner's approval): a game season reads the previous completed season's board, so the 2026 rows are first read by 2027 games. **Dashboard only** (added 2026-11-29, season 2026, never model inputs): `savant_batter_percentiles` (612), `savant_batting_run_value` (653), `savant_baserunning_run_value` (612), `savant_fielding_run_value` (654), `savant_outs_above_average` (505), `savant_arm_strength` (388) and, for the pitcher card (added 2026-11-29, fetched with the owner's approval), `savant_pitcher_percentiles` (706), `savant_pitching_run_value` (861) and `savant_pitch_arsenal_run_value` (3,738: one row per pitcher and pitch type). A file is parsed before it is cached, so a wrong season or a changed header caches nothing. MLB.com's terms of use restrict automated collection; on 2026-11-29 the owner chose to fetch these files with this script for local, personal use. |
| 12d1b | `$PY -m src.players.season_stats` (`--report`: the gates, read-only) | `gold.batter_season_stats` (8,871) and `gold.pitcher_season_stats` (9,101; both added 2026-12-22): one row per (season, player) of traditional season totals for the cards. Runs, RBI, stolen bases, caught stealing and the pitching lines from the MLB play-by-play; wins, losses and saves from Retrosheet's game logs. Needs the play-by-play, Retrosheet and silver layers, and runs before 12d2 and 12d3; a few seconds. Not a model input. Gates: grain, every game of a covered season has plays, every decision's pitcher has a row, and each season's league runs, RBI, steals, caught stealing, earned runs and outs within a small share of Retrosheet's. |
| 12d2 | `$PY -m src.players.batter_card` (`--report`: the gates, read-only) | `gold.batter_card` (416,937; added 2026-11-29): the hitter percentile card of the Baseball Analysis page, one row per (season, hitter, statistic) for every hitter with a plate appearance in 2016-2026: the 20 rows of Savant's card (`shown_by_default`) and 27 further statistics a viewer can add (among them runs, RBI, OPS, stolen bases and caught stealing), each with its `direction` (higher, lower or neutral). Batting values from `silver.pitches`; run values, outs above average, arm strength and sprint speed from the `savant_*` boards (only sprint speed before 2026). Percentiles are Savant's where its board ranks the player, else ranked by the project. After 12d, 12d1b and the silver layer; about 10 seconds. Not a model input. Gates: grain, 47 rows per card, percentiles 1-100, mean qualified xwOBA, and a mean gap of at most 1.5 percentile points between Savant's batting ranks and the project's for the same players. Also builds `gold.batter_card_splits` (600,732; added 2026-11-29): the card's 36 batting rows (season totals are not split) per pitcher hand (below), with gates for grain, row count per card, percentile range, every percentile computed, and **vs LHP plus vs RHP equal to the whole season in every count and sum**. |
| 12d3 | `$PY -m src.players.pitcher_card` (`--report`: the gates, read-only) | `gold.pitcher_card` (464,151; added 2026-11-29), the pitchers' card: one row per (season, pitcher, statistic) for every pitcher who faced a batter in 2016-2026, 35 further statistics a viewer can add (wins, losses, saves, innings, strikeouts, ERA, WHIP, xwOBA, xSLG, xISO, xOBP, slash line allowed, wOBA, BABIP, home run rate, barrels, maximum exit velocity, K-BB, CSW, swinging strikes, first-pitch strikes, zone contact; neutral: zone and swing rates, fastball and curve spin, arm angle, launch angle, batted-ball and spray shares) after the 16 default rows (pitching, fastball, breaking and offspeed run value; xERA, xBA, fastball velocity, exit velocity, chase, whiff, K, BB, barrel, hard-hit, ground balls, extension), and `gold.pitcher_card_splits` (724,920): the 40 pitching rows per batter side. Run values are Savant's (2026 only); xERA's value is the project's estimate. After 12d, 12d1b and the silver layer; about 10 seconds. Not a model input. Gates: grain, rows per card, percentile range, no percentile without a value, **vs RHB plus vs LHB equal to the season in every count and sum**, every Savant-ranked statistic moving with its `direction`, **every Savant-ranked statistic's** mean gap between Savant's ranks and the project's for the same pitchers at most 1.5 percentile points, and every one ordered as Savant ranks it (rank correlation at least 0.99). The project ranks by Savant's rules where they differ: maximum exit velocity against every player with a ball in play (on both cards), and tied pitcher barrel counts at the least favourable place. |
| 12d4 | `$PY -m src.players.pitch_usage` (`--report`: the gates, read-only) | `gold.pitcher_pitch_usage` (72,270; added 2026-11-29), the pitcher card's pitch usage panel: one row per (season, pitcher, pitch type, batter side) with the pitches, the share of the pitches to that side and the run value, for 2016-2026. After the silver layer; about a second. Not a model input. Gates: grain, a row for each side, each faced side's shares summing to 100, cells adding up to the pitcher's pitches, listed types covering at least 99% of pitches. |
| 12e | `$PY -m src.weather.iem_asos` (`--refresh`, `--report`) | `bronze.asos_observations` (3.6 million rows): hourly airport weather (temperature, dew point, humidity, altimeter setting, sea-level pressure) from Iowa Environmental Mesonet for 35 stations near the ballparks, 2016-2026 (35 requests, 264 MB cached under `data/raw/iem_asos/`). Gates: every ballpark within 40 km of its station. |
| 12f | `$PY -m src.features.schedule_travel` (`--report`) | `gold.schedule_travel` (24,295; added 2026-10-30), research items 50, 52-54, 58-63 and 67: trip length, time zones crossed (wrapped to the short way round), travel distance, getaway day, series position, doubleheader, interleague and division flags (Houston in the NL Central through 2012), standings pressure (end of the previous day; the season's own length and playoff places: 60 games and two places per division in 2020, one wild card to 2011, two to 2021, three since), previous result, one-run and Pythagorean records. After 12c. |
| 12g | `$PY -m src.features.game_setting` (`--report`) | `gold.game_setting` (24,295), items 45/93, 57, 64, 66, 68 and 92 for all models: no-DH, night, local start hour, twilight, rule eras, the teams' recent pace and the home crowd (zero attendance treated as missing). After 12a8 and 12c. |
| 12h | `$PY -m src.features.team_roles` (`--report`) | `gold.team_roles` (24,295), items 30, 47, 48, 49 and 55: bullpen K% and whiff, defensive efficiency, position players pitching (a fielding start on record, so submariners and knuckleballers are not flagged), closer rest and the manager-hook proxy. |
| 12i | `$PY -m src.features.park_ball` (`--report`) | `gold.park_ball` (24,295), items 44, 71, 74, 75 and 76: wall distances, elevation, field azimuth, sun elevation and the sun in the fielders' eyes, league and park ball carry (baseline frozen on seasons up to 2021), park home-run factors by batter hand, lineup pull-air x short porch. |
| 12j | `$PY -m src.features.lineup_context` (`--report`) | `gold.lineup_context` (24,295), items 36-43, 46 and 97: lineup sprint speed, steal attempts and catcher pop time, bench, regulars resting, rookies, hot/cold, handedness, leadoff OBP, age, backup catcher. After 12d. |
| 12k | `$PY -m src.features.starter_extras` (`--report`) | `gold.starter_extras` (24,295), items 35, 56 and 100: shrunk hitter-vs-pitcher and battery strikeout history, spring-training fastball speed (only spring rows dated before the pitcher's first game; held for 2019 and 2021-2026). After 12j. |
| 12l | `$PY -m src.features.air_weather` (`--report`) | `gold.air_weather` (24,295), items 69 and 70: temperature, dew point, humidity, vapour pressure, ballpark-level pressure and air density from the latest complete station report at least 60 minutes before the scheduled start. After 12e. Dodger Stadium's station stops reporting in 2024, so its 2024-2026 games are empty. |
| 12b | `$PY -m src.pitch_metrics.swing_timing` | `gold.timing_windows` (the contact-depth window of each timing context, fitted on 2023–2024), `gold.batter_swing_game` (39 swing-timing and contact rates per batter-game, rolled lag-1), `gold.starter_pitch_mix` (each starter's pitch-family and fastball-band mix over his previous starts) `gold.team_timing` (each team's lag-1 share of well-timed swings and its timing level) and `gold.lineup_swing_matchup` (lineup aggregates, starter matchups, per-slot columns and the timing flags and level shares per game); reads `silver.pitches`, `silver.games`, `silver.game_boxscore`, `silver.lineup_actual`. About 20 seconds. Nothing downstream reads it except the `swing_*` experiment suites (not adopted, §9 items 21 and 22) |
| 13 | `$PY -m src.pitch_metrics.pitch_tunnel` | tunneling (0–100 scale frozen on seasons ≤ 2021) |
| 14 | `$PY -m src.pitch_metrics.swing_decision` (or `--rolling-only`) | Swing Decision+ (a full run retrains the frozen models; reproducible, see §7) |
| 15 | `$PY -m src.warehouse.warehouse --layers platinum` | `platinum.game_features`, allowlist, serving views |
| 16 | `$PY -m src.players.lineup_pipeline --features-only` | `platinum.lineup_features`, `*_lineup` views |
| 17 | `$PY -m src.odds.odds_join` | The six SBR odds tables in silver and gold (legacy). It no longer writes `platinum.game_odds` or `platinum.game_spread_total` |
| 18 | `$PY -m src.odds.odds_api.load` then `$PY -m src.odds.odds_api.load --markets spreads,totals` | `bronze.odds_api_*snapshots`, `silver.odds_api_*events`, `silver.odds_api_h2h_prices`, `silver.odds_api_spread_total_prices`, from the pull files in `data/raw/odds_api/` (the pull itself, `src.odds.odds_api.pull`, spends Odds API credits and is run by hand); `$PY -m src.odds.odds_api.props_load` loads the pitcher prop pull (`src.odds.odds_api.props_pull`, also run by hand) into `bronze.odds_api_pitcher_prop_snapshots` and `silver.odds_api_pitcher_prop_prices`, then `$PY -m src.odds.odds_api.props_players` matches the pitchers to MLB ids (`silver.odds_api_pitcher_prop_players`) |
| 19 | `$PY -m src.odds.odds_api.match --no-fetch` | `silver.odds_api_event_games`: each Odds API event's `game_pk` and role |
| 20 | `$PY -m src.odds.odds_api.close --no-fetch` | `silver.odds_api_close_h2h` / `_spreads` / `_totals` (each book's closing line), `gold.odds_api_close_by_game` (consensus), and `platinum.game_odds`, `platinum.game_spread_total`. Without `--no-fetch` it first refreshes `bronze.mlb_first_pitch` from the MLB schedule; the first build on a warehouse must run that way, because the table does not exist yet. Quality gates run on every staged table before anything is replaced, and the six tables are replaced in one transaction. `--allow-fewer-closes` lets a rebuild leave fewer games with a close than the tables have now |
| 21 | `$PY -m src.sequencing.pipeline` | `gold.pitch_sequence`, `gold.pitcher_pitch_mix_prior`, `gold.batter_pitch_seen_prior` (pitch sequencing, §2): reads `silver.pitches`, `silver.games` and `silver.finished_later` (step 6b); nothing else reads them, so it can run any time after step 6b |

**Odds tables since 2026-10-12.** `platinum.game_odds` and `platinum.game_spread_total` hold the
Odds API closing lines only (2024-03-20 to 2026-09-30): the last price each book showed before the
actual first pitch, and a consensus across books. They keep their old columns, with every
opening-line column empty, because this source has no opening line; seasons before 2024 have no
closing line there. The SBR tables that were used until then, with the 2021–2023 closes and all
opening lines, are frozen in the `archive` schema (`archive.platinum_game_odds`,
`archive.platinum_game_spread_total` and the six silver/gold tables; `archive.manifest` lists
them). The same eight tables are kept as parquet files with their manifest in
`data/archive/sbr_odds/`, and `src.odds.odds_api.close` restores the archive from those files into a
warehouse that was rebuilt from scratch. Every build checks the archive tables against the manifest
and stops if one has changed or is missing while its source table exists. The code that made the
copies was removed on 2026-12-27, so these tables and files are the only ones. The `market` experiment suite reads the opening line from `platinum.game_odds`, so it now
stops with an error that says so; the default Elo model does not use the opening line.
Two old columns changed meaning: `start_utc` is now the start time the feed listed at the closing
snapshot (use `close_cutoff_utc` for the moment the close was measured against), and
`odds_match_conf` is `schedule` where a game has a close and `unmatched` elsewhere. Compare
`close_ts` with `close_cutoff_utc`, not `first_pitch_utc`: for one game MLB's first pitch is wrong
(`first_pitch_suspect`) and the scheduled time was the cutoff.

Since 2026-10-11, steps 9, 14, 15 and 16 are needed to pick up the start-time ordering and the
player-level columns. The rolling tables that read `sql_helpers.rolling_table_sql` are rebuilt with
`--rolling-only`: the swing-decision rolling table changes (on doubleheader pairs), while the pitch-plus and
pitch-tunnel rolling tables came out identical, since no starter has a doubleheader pair. Build into a copy, never the live file:
the `project-ops` skill's `warehouse BaseballModel clone`, `verify` and `swap` make the copy, compare every
table, check `meta.dq_results` (a failed quality gate still records the table as fresh) and replace the
live file.

`$PY -m src.warehouse.warehouse --check` prints every table's freshness, layer by layer, with the
command that rebuilds it; `--auto` rebuilds the stale layers `warehouse.py` owns and lists
the rest.

### Adding a season

What 2026 needed (2026-10-09), in order:

1. Work in a copy (`project-ops`: `warehouse BaseballModel clone season_Y`); the swap at the end keeps the
   old file as the backup.
2. Steps 1–2a for the season, then `$PY -m src.warehouse.player_xwalk --refresh` (the register gains
   the season's debuts and their Retrosheet ids).
3. Odds: in `mlb-odds-scraper/`, run `scraper.py <first day> <last day> -t moneyline -o
   my_data_Y.json` from its own virtual environment (`venv/`, its `requirements.txt`; the
   framework Python lacks `aiohttp`). The python.org interpreter has no CA bundle, so set
   `SSL_CERT_FILE` to `certifi.where()` or every request fails certificate verification.
   Merge the new dates into `my_data.json` (keep a `my_data.pre-Y.json` copy). This feeds the
   legacy SBR tables only. The closing lines in `platinum.game_odds` come from The Odds API:
   pull the season with `src.odds.odds_api.pull` (it spends credits; `--dry-run` prints the cost),
   then run steps 18–20.
4. Code rows: `player_features.LEAGUE_SEASON_CONSTANTS` and `stat_stability.WOBA_WEIGHTS`
   (recovered from Savant's leaderboard as its docstring describes).
5. Steps 3–17. The graders are frozen, so earlier seasons' rows are unchanged except for
   rounding-boundary flips (§9, gap 6); 2026 was checked table by table against the backup.
6. When Retrosheet publishes the season: raise `retrosheet.config.LAST_SEASON`, download
   and parse it (step 4 without `--from-warehouse`), rerun steps 4–17 for its weather and
   umpires (§9, gap 10), and run `$PY -m src.mlb.mlb_lineups --compare` to audit the season's
   lineups against Retrosheet's.

### The 2020 season

2020 (898 games, 60 per team) is an ordinary season in every layer and in modeling since
2026-12-16. It was stored apart in a schema `isolated` from 2026-10-11 until then; that schema
and its two modules are gone. What 2020 changes:

- **Graders** train on seasons up to 2021, so they now learn from 2020 too, and pitch grades
  differ for every season from the ones before 2026-12-16.
- **Priors** read the previous season: 2021 reads 2020's short season.
- **Rules that year:** seven-inning doubleheaders (dropped from totals and spreads like
  2021's) and the DH in both leagues (`lineup_pipeline.UNIVERSAL_DH_SEASONS_SQL`).
- **Not held:** spring training.
- **Home and away:** in 28 games the team listed as home by MLB is not Retrosheet's (games
  played in the opponent's park). `silver.games` follows MLB.
- Model runs recorded before 2026-12-16 did not include 2020 and are not comparable.
- **Counts and scores quoted elsewhere in this file predate it.** With 2020:
  `silver.games` 25,193 games from 2016 (64,063 from 2000), `silver.pitches` 7,448,687,
  `platinum.training_set` 43,216 rows, `gold.pitch_sequence` 7,424,728.
- **Effect on the home-win models** (2026-12-16, June–September Brier on the same 14,242
  games, walk-forward): Elo-anchored 0.23961 before and after, V2 0.24139 before and 0.24142
  after. 2020 itself scores 0.24206 and 0.24241.
- **Crosswalk:** games the two sources list with home and away exchanged are matched as
  `sides_swapped` (28 in 2020; 8 older relocated games, which now have weather and umpires).

### Freshness semantics (`warehouse_meta.py`)

Every builder records the table it wrote in `meta.build_state` as a `TableBuild`: its source
files and their content fingerprint, the upstream tables it read, and its rebuild command.

- **ok** — its code is unchanged and no declared upstream was rebuilt later or is stale.
- **stale** — its own source changed, a source file is missing, or an upstream is newer or
  stale (staleness propagates down the DAG).
- **untracked** — present in the warehouse with no build record.

The grader outputs (`gold.pitcher_game_plus`, `gold.swing_decision_game`) are ordinary tracked
tables: the graders are frozen and retrain reproducibly.

Fingerprints hash each source file's bytes, so even a comment or docstring edit marks the
tables built from it stale. Bronze tables are raw data: editing a loader does not invalidate
data already ingested. The lazily materialised Statcast aggregates
(`gold.team_batting_statcast`, `gold.sp_game_statcast`, `gold.sp_platoon`) are reused only
while their own verdict is **ok**, so a rebuilt `silver.pitches` or `bronze.mlb_boxscore`
forces a recompute (which can move their float sums in the last digits). Data-quality gates write every rule to `meta.dq_results` and
raise `DataQualityError` on failure.

Fingerprints also hash each source file's path, so moving a module makes its tables read
"source file missing". When `src/` was split into folders (2026-10-17), the records were pointed at
the new paths once instead of rebuilding the tables (§9 item 23, phase 3); the one-time command
was removed on 2026-12-27.

---

## 2. Modules

`src/` is organised in folders by purpose (since 2026-10-17; the file names did not change).
Imports and commands name the folder: `from src.statcast.statcast_sql import …`,
`python -m src.pitch_metrics.pitch_plus`. Files saved before the move still load
(`core/moved_modules.py`), and the build records were moved to the new paths without a
rebuild.

| Folder | Holds |
|---|---|
| `core/` | Shared building blocks that build no table: settings, SQL and query helpers, HTTP retries, sabermetric formulas, team identities, the grader settings, the old-to-new module map |
| `warehouse/` | The DuckDB warehouse, its build records and freshness, the player crosswalk |
| `statcast/` | Baseball Savant: the download, the shared Statcast SQL, the per-game aggregates, the trajectory physics |
| `mlb/` | The MLB Stats API: box scores and starting lineups |
| `retrosheet/` | Retrosheet game logs, events and the game crosswalk |
| `odds/` | Betting lines: the legacy SBR feed and The Odds API |
| `pitch_metrics/` | Pitch- and swing-level graders: Stuff+/Location+, tunneling, Swing Decision+, swing timing |
| `players/` | Player, lineup and bullpen form |
| `features/` | The game-level feature frame, the feature sets and the game context (team strength, weather, umpire) |
| `modeling/` | The home-win models, experiments, saved runs and models, backtest and reports |
| `totals/` | The total-runs model |
| `spreads/` | The run-margin (spread) model |
| `strikeouts/` | The starting-pitcher strikeouts model |
| `lineup_optimizer/` | The Bayesian hitter model, the exact run engine and a batting-order search |
| `sequencing/` | Pitch sequencing: the pitch-sequence table and the pitcher and batter history, transitions and Markov matrices, sequence outcomes, profiles, the next-pitch and pitch-outcome models, the reports |
| `analysis/` | Read-only studies: stat stability, the win explainer, the per-season xERA anchors |
| `notebooks/` | The notebooks (thin; all logic lives in the folders above) |

### Top level and notebooks

| File | Purpose |
|---|---|
| `src/notebooks/BaseballModel.ipynb` | The home-win model notebook for both feature sets: set `FEATURE_SET_VERSION` (`"v1"` or `"v2"`, default `"v2"`) in its parameters cell (tagged `parameters`). `v2` adds the lineup block, the team-strength columns, the bullpen-availability groups and the chosen player groups, and drops the starter tunneling scores; `v1` is the original set. The rest is shared: model search on a 60/40 time split (`test_size=0.4`) (loaded from the saved search when one exists), calibration, the saved winner, walk-forward (`RECORD_RUN`), optional feature importance (`RUN_FEATURE_IMPORTANCE`), 2024 and 2025 out-of-sample predictions and backtests, and the Elo-anchored model (`elo_model.py`) with its own walk-forward and backtest. Merged from `BaseballModel.ipynb` (v1) and `BaseballModelV2.ipynb` on 2026-10-18; both modes reproduce their old notebook's feature columns, model frame and walk-forward exactly. Thin: all logic lives in `src/`. |
| `src/notebooks/BaseballModelTotal.ipynb` | The same notebook for the **total runs** of a game (home + away; added 2026-10-14): level inputs of both sides plus the run environment (`total_features.py`), a regression model search scored by squared error with a negative-binomial distribution around each expected total (`total_models.py`), over/under calibration at 7.5/8.5/9.5 and against the closing total, the saved winner (`total_store.py`), walk-forward, permutation importance, 2024–2026 out-of-sample over/under backtests against the consensus closing total (`total_backtest.py`), and a compact Poisson GLM as the simpler baseline. See "Totals model". |
| `src/notebooks/BaseballModelSpread.ipynb` | The same notebook for the home team's **run margin** (home − away; added 2026-10-24): the adopted V2 home-win inputs plus run-rate differences and the run environment (`spread_features.py`), a regression model search scored by squared error with an ordered-logit margin distribution around each expected margin (`spread_models.py`), run-line calibration at home −1.5 / −0.5 (the home win) / +1.5 and against the closing run line, the saved winner (`spread_store.py`), walk-forward (with the home-win Brier the margin distribution implies), permutation importance, 2024–2026 out-of-sample run-line backtests against the consensus closing run line (`spread_backtest.py`), and a compact ridge on the Elo-anchored model's fourteen inputs as the simpler baseline. See "Spread model". |
| `src/notebooks/BaseballModelStrikeouts.ipynb` | The same notebook for a **starting pitcher's strikeouts** (one row per starter per game; added 2026-10-24): 111 inputs in seven groups — the pitcher's existing lag-1 skill columns, his form and workload over his last 3/5/10 starts (strikeouts per batter, whiff, CSW, chase, pitches and batters per start, opener role), tonight's lineup (slot-weighted K%, platoon share, a log5 matchup), the park, league, umpire and catcher (`strikeout_features.py`), his arsenal (spin, movement, velocity gap, extension, contact allowed, whiff/K%/put-away by pitch family) and the hitters' plate discipline (zone share seen, contact in and out of the zone, whiff by pitch family, the mix matchup; `strikeout_arsenal.py`) — a regression search scored by squared error with a negative-binomial distribution around each expected count (`strikeout_models.py`, on the totals machinery), over/under calibration at 3.5–6.5 and against the closing strikeout prop line, the saved two-part model (`strikeout_store.py`), walk-forward with a decile check, permutation importance, 2024–2026 out-of-sample over/under backtests against the consensus closing prop line built from the Odds API pitcher props (`strikeout_backtest.py`), a compact twelve-input model, the choose-then-bet backtest, and the input-group ablation behind the inputs. Section 11 fits the PyMC model of `strikeout_bayes.py` against a one-part compact GLM, and the same levels on top of the one-part preset's prediction (both off by default: about 30 minutes each). Since 2026-12-21 the walk-forward, backtest, compact model, saved model and recorded run are the **two-part** model (batters faced times strikeouts per batter, `strikeout_twopart.py`); the search and its diagnostics stay one-part, and section 12 compares the two. See "Strikeout model". |
| `src/notebooks/LineupOptimizer.ipynb` | Best batting order for nine hitters you enter, and the results of the lineup backtest and recovery study (kernel `baseball-model`; under a minute). |
| `src/notebooks/TuneWindows.ipynb` | Window-length sweep (`src.modeling.tune_windows`) with plots. |
| `src/notebooks/PitchTunnelViz.ipynb` | Six interactive Plotly views validating the tunneling metric; exports `docs/html/pitch_tunnel_viz.html`. |
| `src/notebooks/StatStability.ipynb` | Stat stabilization and predictive power (`src.analysis.stat_stability`): FanGraphs-style reliability curves (Cronbach's alpha and split-half), first-K-games → next-N-games and season → next-season correlations for the same players and stats as the reliability section (`PREDICT_ENTITY`, `PREDICT_STATS`). Thin: parameters and charts only. |
| `dashboards/` | Every builder shares `page_builder.py`: its three files (`dashboard_files(name)`: template, page, saved data), JSON cleaning (`json_safe`, `json_records`), the refresh time (`refresh_time`, stored as the data's `built`; every header shows it as "Last refreshed 10/17/2026 8:05 PM EDT", or the date alone for data saved before 2026-10-17), the page write (the template's `__DATA__` replaced by the data, and `__SHARED_SCRIPT__` in the feature-power and win-explainer templates by `shared_page.js`: the definition bubble, sortable table and chart setup both pages use) and the `--reuse` command line (`run_builder`). `build_stat_stability_dashboard.py` computes every stat's reliability curves and predictive power through `src.analysis.stat_stability` (one stat at a time inside `reuse_loads`, so its events are read once, and season and window means come from per-game totals) and writes `stat_stability_dashboard.html` from the page every dashboard shares (`page/stability` in sports-core) and `stat_stability_settings.js` (baseball's units and the two stats shown first). **The page (since 2026-12-24)** sets two stats side by side: the sample at which each becomes half signal, a sentence saying which settles sooner and which says more about next season (it names a winner only when the two 95% ranges do not overlap), their reliability curves, with up to five more stats, and the same comparison row by row. "Predict next season's" chooses what the next-season results are measured against, the same stat or any other, from a season-pair matrix the build checks against `season_to_season`. "Every stat" lists them all, by what they predict or by when they can be trusted; "Show stats counted in" narrows the menus and that table and leaves the chosen stats alone, so stats counted in different units can share the chart; "More choices" holds alpha or split-half and the sample size shown. `python -m dashboards.build_stat_stability_dashboard` (about 20 minutes; `--reuse` rebuilds the page from the saved `stat_stability_data.json`). Local only: its artifact was deleted on purpose (2026-12). The page is also the "Stat stability" tab of Baseball Analysis. |
| `dashboards/build_feature_power_dashboard.py` | Predictive power of the win model's V2 inputs, as a separate dashboard (`feature_power_dashboard.html`, data in `feature_power_data.json`, page from `feature_power_template.html`). Computes, from the warehouse and the saved model: each input's game-level correlation with the home-win label (with season-by-season values and AUC); team-view reliability (block reliability, split-half with Spearman–Brown, season-to-season) and prediction (first K games to the next 40, season to next season) for 120 team-perspective series; drift and missing share by season; redundant input pairs; the recorded walk-forward calibration and per-season Brier; the saved model's permutation importance on its holdout; the model card; and the experiment and run registries. Definitions and caveats are in the section "Model-input predictive power dashboard" below. `python -m dashboards.build_feature_power_dashboard [--reuse]`. Published as a private artifact: https://claude.ai/artifact/Mts6DLdFHNfAFbeJS1kX9k. |
| `dashboards/build_win_explainer_dashboard.py` | The win explainer as a dashboard (`win_explainer_dashboard.html`, data in `win_explainer_data.json`, page from `win_explainer_template.html`): a game picker that shows any game's largest pieces from the winner's side, the share of the margin each piece carries, the improvement finder against both input sets (the V2 baseline and V2 plus the player groups), and the pieces behind the recorded run's misses. Definitions, results and limits are in the section "Win explainer" below. `python -m dashboards.build_win_explainer_dashboard [--reuse]` (about 45 seconds). Published as a private artifact: https://claude.ai/artifact/AQL275uzt3JpwuV1aihanG. |
| `dashboards/build_betting_roi_dashboard.py` | What each model's bets would have returned at the best sportsbook price, by hour before first pitch (`betting_roi_dashboard.html`, data in `betting_roi_data.json`, page from `betting_roi_template.html`; added 2026-10-16). It stores every book's Odds API moneyline and total at 6, 5, 4, 3, 2 and 1 hours before first pitch and at the close (`odds_api.close.market_closes` on cutoffs moved earlier by the hour, so the same validity and outlier rules as the close), the out-of-sample predictions of V2 (the pinned recorded run, `model_runs.ADOPTED_V2_RUN_ID`: `bcaec8f1` since 2026-12-31, `e1185219` before), the Elo-anchored model, Elo, the totals model and the compact totals model (`total_backtest.out_of_sample_totals`), and two references: the market consensus at that hour and a no-skill baseline that bets both sides of every game at the best price. The page picks bets with the backtests' edge rule (model chance minus 1 ÷ decimal price, side with the larger edge, above the minimum edge) for the books, seasons, months, side, chance band and edge range the viewer chooses, and shows the return with a day-bootstrap interval, closing-line value, the model's own expected return, units over time and every bet. Totals are void on games that were not regulation games or were suspended and finished another day (`bronze.mlb_first_pitch`). **Strikeout props** (a third market, added 2026-10-25): the starting pitchers' strikeout over/unders from `silver.odds_api_pitcher_prop_prices` at 3, 2 and 1 hours before first pitch and at the close (the props were pulled 0–180 minutes out, so there are no 6-, 5- or 4-hour prices; `STRIKEOUT_LEADS`). Each book's price at an hour is its main line from `strikeout_backtest.load_book_lines` (`book_quotes_sql(lead_minutes=…)`, the closing-line rules with the cutoff moved earlier; lead 0 reproduces the 14,213 closes exactly). The page holds one row per modeled start with a line (`strikeouts.starts`: the game's position, the book's pitcher name, home or away, the strikeouts), the strikeout model's and the compact strikeout model's out-of-sample mean and negative-binomial size (`strikeout_twopart.out_of_sample_twopart`, the two-part model, with the notebook's inputs and leak guard), and the consensus close for closing-line value. The bet rule is the totals rule on each book's own prop line (`total_bets(..., market="strikeouts")`); every modeled start's prop stands, and the calibration weights are fitted per strikeout hour the same way. The builder repeats the betting rule in Python (`moneyline_bets`, `total_bets`, `no_skill_*`); `--report` prints the defaults, and the page agreed with it bet for bet on 152 setting combinations (strikeouts: 288 more, 2026-10-25). Results are in §9 gap 17. `python -m dashboards.build_betting_roi_dashboard [--reuse] [--report]` (about 40 seconds before the strikeout market; the two strikeout models' refits now add several minutes). Published as a private artifact: https://claude.ai/artifact/1D5YvDFPuyupoFBUURukGq (it embeds per-book Odds API prices, which their terms allow storing but not redistributing). |
| `dashboards/build_baseball_analysis_dashboard.py` | Baseball Analysis, a free-form explorer (added 2026-10-18; `baseball_analysis_dashboard.html`, manifest in `baseball_analysis_data.json`, page from the shared page and `baseball_analysis_page/`). **The page (since 2026-12-24)** is the one every dashboard shares, kept once in `~/sports-core` (`sports_core.dashboard_page`): the Explorer, the Data tab, the charts, the themes, the settings box and the Stat stability tab. `dashboards/baseball_analysis_page/` holds only what is baseball's: `scripts/00_baseball_settings.js` (team colors, first chart, rule changes, the notes for the AI), the player card and page, the Games tab, Leaderboard, Data health and the canvas drawings, their styles and their HTML. The builder's `template()` joins the two, and a file here may not have the name of a shared one. To change something both live dashboards have, edit `~/sports-core`, raise its version and install it (its README has the steps); it goes online with the next morning's jobs. The builder exports every table of the bronze, silver, gold and platinum schemas to one zstd Parquet file each in `dashboards/baseball_analysis_parquet/` (gitignored, about 3.1 GB; written to a `.staging` folder first and swapped in only when every table has succeeded, so a build that stops keeps the previous snapshot) and embeds a manifest (row counts, columns, DuckDB types, a numeric/date/text role per column). Every base table is in it: the nine over a million rows (`bronze.statcast_pitches`, `bronze.retro_events`, `bronze.asos_observations`, `silver.pitches`, the three `silver.odds_api_*_prices` tables, `gold.pitch_sequence`, `gold.platoon_game_splits`) were added 2026-12-02. **Range reads:** a file over 95 MB (`RANGE_READ_BYTES`: among them `silver.pitches` 792 MB, `bronze.statcast_pitches` 825 MB, `gold.pitch_sequence` 472 MB and `bronze.mlb_pbp_plays` 99 MB) is marked `range_read` in the manifest and never loaded whole: charts ask for the byte ranges of the columns they need (hyparquet over HTTP), and the SQL editor registers it by URL so DuckDB-WASM reads only the row groups and columns a query touches (opened with `reliableHeadRequests`, `allowFullHTTPReads` false and `forceFullHTTPReads` false: with a filesystem block, 1.32.0 takes a missing `forceFullHTTPReads` as true and downloads the whole file). This needs a server that answers `Range` requests, `dashboards/serve.py`; under Python's `http.server` the page says so instead of downloading. Checked 2026-12-02: a two-column chart of `silver.pitches` (7.18M rows) read 8.9 MB in 62 requests and drew in 4.5 s; a grouped query on `bronze.statcast_pitches` read about 25 MB and matched native DuckDB, as did a join of it with `gold.pitch_sequence` and the chart counts of `gold.pitch_sequence`; Cancel stopped a two-table join in 0.3 s; a restart after a stuck query read `silver.pitches` again; a card statistic from `silver.pitches` matched native DuckDB. Ask AI lists the text values of a range-read table, or one over 1,000,000 rows, with `SELECT DISTINCT` in DuckDB over the whole table (about 5 s for `silver.pitches`), never by loading its columns. When the viewer adds no table, the model first picks up to 4 from the names of every table (`ASK_ABOUT` adds a line to the main ones), one extra request per new question; if it names none, keywords pick (`ASK_HINTS`). Left out: views, the raw JSON `snapshot` column of the three `bronze.odds_api_*snapshots` tables, and the `meta` and `archive` schemas. 2020 is a season like any other (its separate `isolated` tables and union views went on 2026-12-16): standings use its playoff format (top two per division plus two wild cards per league), and the line score shows only the innings played (seven-inning doubleheaders in 2020–21). HUGEINT and unsigned 64-bit columns are exported as DOUBLE; the build checks each file's row count against the warehouse. The page picks a table, a chart (histogram, scatter with a least-squares line and r, trend by value/day/week/month/year, bars, box plot, correlation matrix, rows), its columns, a split-by column (8 most common values) and up to four filters; it reads only the columns a chart needs with hyparquet (fzstd for zstd), aggregates in JavaScript, summarises the columns in use and shows the DuckDB query that gives the same numbers. A SQL editor runs DuckDB SQL on the snapshot in the browser (DuckDB-WASM 1.32.0 from jsDelivr, loaded on the first run, so that run needs an internet connection; it loads only the `schema.table` names the query mentions; Cmd/Ctrl+Enter runs). Since 2026-12-14 Run takes the highlighted part when it holds a statement (the button then reads "Run highlighted"), and a script of up to 10 `;`-separated statements runs in order, each result on its own tab (export, chart and pin act on the tab shown; the first failure stops the run and keeps the earlier results). Both SQL boxes (this one and the card's own-statistic box) are CodeMirror editors (added 2026-11-29) with SQL colouring and suggestions from the manifest: schemas, then tables and columns after `schema.` or a table alias, full table names after FROM or JOIN, and, without a prefix, the columns of tables the box already names, each with its type and definition (definitions hidden on narrow screens); Tab or Enter takes a suggestion, Escape then Tab leaves the query box. The 14 CodeMirror files come from jsDelivr through an import map with exact versions (`@codemirror/view` held on 6.43.15: with 6.44 in Chrome 156, typing over a selection that reached the end of a multi-line query left a stray empty line); if they cannot load, the boxes stay plain text areas. Bars, Trend and Box plot draw the 95% interval of each mean (Student's t, exact quantiles below 11 degrees of freedom; Wilson for a 0/1 column; checked against SciPy and statsmodels), groups with fewer than 30 values are drawn lighter, and every hover shows n (non-missing values). Split by takes up to 3 columns, one series per combination. Rows shows every column and every row by default (or the first 1,000 / 100) in a grid that draws only the cells in view; column pickers have Select all / Clear. Timestamps with a time zone are read in Eastern time, matching the warehouse's DuckDB TimeZone. Results show as a table and can be charted like a table (`query.result`, up to 1,000,000 rows, fewer for a wide result: at most 40 million values (`MAX_RESULT_VALUES`), so `SELECT *` of a 121-column pitch table keeps 330,578 rows, about 0.8 GB in the tab, where 1,000,000 took 3 GB; a column that comes from a snapshot table keeps its definition). Checked against native DuckDB on a CTE-plus-join query and a 500,303-row result. **Ask a local AI** (added 2026-11-30), above the SQL editor, has a model on this computer draft a query. It needs Ollama running at 127.0.0.1:11434 and a model (`ollama pull qwen2.5-coder:7b`, 4.7 GB, the default; any installed model can be picked). The page chooses up to four tables from words in the question (editable), sends their columns, definitions (left out for a very wide table), the values of short text columns and a few notes on the card and pitch usage tables, at most about 5,500 tokens of an 8,192 context (hovering or focusing the token count under the box explains the limits). It then checks the reply without running it: one SELECT; text compared with a known value (a near miss such as `K%` for `K %` is corrected and reported); DuckDB can read it (`DESCRIBE`). A failed check goes back to the model once; player tables joined without matching seasons draw a warning. The draft goes into the editor (Cmd+Z or Restore brings back the old query), is never run by the page, and a draft that fails or returns nothing offers Fix with AI. **Do not trust it unchecked:** with qwen2.5-coder:7b, 4 of 6 questions written before they were tried came out right (7 of 10 earlier ones, which the page was built against); the others included believable wrong answers (sliders for sweepers, a side's usage for the season share, and, on a second try after a failed check, the slugging statistic in a sweeper question) that no check catches. A draft that needed a second try says what the first one got wrong. **Table structure** (added 2026-11-30), under the query, is for debugging one: a block for each table the query names (a table left out of the snapshot shows why), for the last run's result (the names and types DuckDB returned; none after a failed run) and for the table picked on the Explorer tab, each column with its type and definition. A box filters every block by column name or definition and lists other tables with a column named like that; another table can be added; clicking a column name puts it at the editor's cursor. **Cancel** (added 2026-11-30) stops the editor's running query. The editor has its own DuckDB connection and sends a `SELECT` rather than querying it, so DuckDB works in steps and a cancel gets in between two of them; one query runs at a time. A step that has not stopped after 2 seconds (a cross join whose filter keeps nothing, say) makes the page restart DuckDB: temporary tables are lost, anything else waiting on DuckDB fails with a message, and the next run reloads its tables. A cancelled run leaves the earlier result in place. (The restart reads DuckDB-WASM 1.32.0's private `_pendingRequests`; recheck it after a version bump.) **Saved queries and history** (added 2026-11-30): Save query keeps the editor's text under a name (an existing name asks before replacing), and every run that succeeds is listed with its time, rows, columns and duration (the last 200; failed and cancelled runs are not listed). Loading either is undone with Cmd+Z; Delete and Clear history offer Undo. Saved queries are kept by `dashboards/serve.py` in `data/dashboard_state/dashboard_state.json` (since 2026-12-02), so every server, port and browser that opens the page through it sees the same list; the history is kept in `localStorage`, for one browser and one address. See the `serve.py` row for how the shared list is kept in step. **Compare results** (added 2026-11-30): Pin result keeps the last result, and every later successful run is compared with it on the columns they share by name, whatever the row order. Rows are matched on key columns the page picks from identifier-like columns (editable; they must pick out one row on each side), showing changed values at full precision, a count and largest difference per column, and added and removed rows (the first 200 of each); an optional tolerance treats close numbers as equal. Without a key, whole rows are counted as `EXCEPT ALL` does, both ways. Two one-row results are compared with each other. Values are compared as the page holds them: NaN and infinity read as missing, timestamps to the millisecond, integers beyond 2^53 are rounded, and only the rows the page kept of a longer result are compared. The pinned result is kept in IndexedDB, so it survives a reload, such as after the snapshot is rebuilt. Checked: the comparison agreed with DuckDB's `EXCEPT ALL` and key joins on 1,500 random result pairs, and on a 206,960-row pair from `gold.pitcher_card_splits` it gave the same counts as the warehouse (200,462 the same, 4,538 changed, 960 added, 1,960 removed). **Export CSV** and **Export Excel** (added 2026-11-30) download every row the page kept (the same rows the page kept) at full precision, time-zone timestamps in Eastern time as shown. The CSV is UTF-8 with a byte-order mark and CRLF lines, a missing value empty and an empty string `""`. The Excel file (one sheet, `Query`, bold frozen header, real dates except before 1900, text cut at Excel's 32,767 characters) is written by the page itself, with no library. Checked: a 7,986-row table read back identical to native DuckDB from both files; 544,320 rows took 0.5 s (CSV) and 9 s (Excel). Opened in Numbers (2026-11-30): all 127,776 cells of that table matched, decimals to about 15 significant digits; Numbers drops milliseconds and shows the page's escape for a literal `_x0041_`-style text, which the Excel file format defines. Not yet opened in Excel itself. Every column has a plain-English definition (`dashboards/baseball_analysis_definitions.py`, written from the code that builds each table), shown under each column picker, in the picker's preview as you hover or arrow through its searchable list (it searches names and definitions), and on hover over column names; the build stops when a column has none, and when `platinum.game_features` was built with other windows than `DEFAULT_FEATURE_WINDOWS`, whose team and starter windows the definitions quote. Checked against DuckDB on `bronze.retro_games`, `platinum.game_features`, `gold.batter_game_stats` and `gold.batter_swing_game` (means, counts, filters and r agree). **Local only**: artifacts do not serve Parquet files, so it is not published. Open it through the `dashboards` launch configuration (`python -m dashboards.serve`; Python's `http.server` cannot serve the range-read tables) at http://localhost:8765/baseball_analysis_dashboard.html. The page uses the window's width less 5% on each side (since 2026-11-30): the percentile cards, chart and tables stretch with it, and the Rows grid widens its columns when they stop short of the edge. Card views with one panel (everyone, or one hand) lay out in two columns where there is room: batting or pitching rows on the left, the other sections and pitch usage on the right (a hitter's one-hand rows are split between the two). A **Settings** section in the header (added 2026-11-30) sets the text font, heading font, code and label font (IBM Plex and Archivo, fonts already on the computer, or common Google fonts — Roboto, Open Sans, Lato, Montserrat, Poppins, Inter, Noto Sans, Raleway, Nunito, Merriweather, and Roboto Mono, JetBrains Mono, Fira Code, Source Code Pro for code — each loaded from Google only once chosen), text size (a typed percentage, 70 to 200 in steps of 5, 125 by default, both since 2026-12-02; a value outside or between steps is held to the nearest allowed one; fonts, chart labels, row heights and card layout follow) and the theme: the computer's, light, dark, or one of 15 named themes (Solarized, GitHub, Gruvbox and Catppuccin in light and dark, Nord, Dracula, Monokai, One Dark, Tokyo Night, and high-contrast light and dark; added 2026-12-02). A theme sets the page's background, text, rule and accent colours; chart series, percentile and diverging colours stay the page's light or dark set, so a colour means the same thing in every theme. Text in each theme was checked to read at least as well as the default's. Choices are kept in the browser (`baseball-analysis-settings-v1`; a size saved by the old list is carried over), applied before the page is drawn, and cleared by Reset to defaults. Every font size in the page's styles is a multiple of `--text-scale`, so write new ones that way. At the top of the page, a **player percentile card** (added 2026-11-29) draws `gold.batter_card` in the layout of Savant's percentile rankings: pick a hitter and season; qualified statistics show a solid bar and number, unqualified ones a faded striped bar, a dagger marks a percentile ranked by the project, and values not held for a season read as such. **Players** switches between hitters and pitchers (`gold.pitcher_card`, `gold.pitcher_card_splits`, added 2026-11-29): the pitcher card has the same three-column default (all batters, vs RHB, vs LHB) and remembers its own player. The pitcher card also shows **pitch usage** (`gold.pitcher_pitch_usage`, added 2026-11-29): usage against left- and right-handed batters with each pitch's run value per side, in the card's right column under the run value rows (beside them in the three-column view, beside the rows in a one-hand view, centred under the panels in the two-hand view), in Savant's pitch colours with the name printed on each row. **Add statistics** (2026-11-29; each card keeps its own list, and own statistics are ranked against hitters qualified on xwOBA or pitchers qualified on xERA) ticks any of the table's further statistics onto the card (neutral ones in violet), or adds the viewer's own: a name, a DuckDB query returning `season`, `player_id` and `value` (one row per hitter and season; a form writes the query from a snapshot table's column), which is better, and decimals. The page runs it with DuckDB-WASM and ranks it against the season's qualified hitters (those qualified on xwOBA) with the same rule as the table. The ticked statistics and own statistics of both cards are kept in the same shared file as the saved queries (since 2026-12-02), so they follow the page to any server or port; the player, season and view are kept in the browser. Each added row has a remove button. **Pitcher hand** defaults to three columns side by side: all pitchers (the whole card, batting first so its rows line up), vs RHP and vs LHP; it can also show all pitchers alone, vs LHP, vs RHP, or the two hands (`gold.batter_card_splits`). Split columns hold batting rows only, and a viewer's own statistics read there as not split. **Compare seasons** (added 2026-12-03), under the card's controls, puts a player's cards for several seasons side by side: one button per season the player has a card in, the chosen season always on and any others toggled, one column per season, oldest first (every player-season card holds the same rows in the same order, so the columns line up row for row). While comparing, Split offers everyone, vs left, vs right, vs left and vs right, or all with both sides (added 2026-12-03); its choice is kept apart from the single-season view's. Each split is a band of its own (All, vs R, vs L), one column per season, so a split reads across the years and a season reads down its column. Added and own statistics show in every column (own statistics read as not split in the side bands), a pitcher's pitch usage sits at the foot of each column of one band (the whole-season band, else the last) with its notes once in the key, and each row's hover names its season and side (`xwOBA · 2024 vs LHP`). The picked seasons are kept in the browser with the card's other choices and apply to whichever player is shown (a season the player has no card in is left out). Checked 2026-12-03 on a scratch store: hitters and pitchers, a gap year, a pitcher's `none thrown` row, an own statistic per season, the vs-left split, the two- and three-band splits for hitters and pitchers, Clear returning the earlier view, 200% text and a phone width without sideways scrolling. **Player page** (added 2026-12-05, ideas 1–22 of `data/research/reports/200 dashboard ideas 2026-12-04.md`), under the percentile card. **Header:** bats and throws (S when the smaller side has at least 10% of a season's pitches), Savant's age, position (a hitter's most starts in `silver.lineup_actual`; a pitcher is SP when starts are at least relief outings in `gold.pitcher_appearance`), the teams by season (most pitches) and links to Baseball-Reference and FanGraphs from `silver.player_xwalk`. **Address:** the card writes `#player=<id>&role=<hitters|pitchers>&season=<year>&panel=<panel>` to the address bar, so a link (Copy link to this player) opens that player, season and panel, including after a paste into an open tab. **Card additions:** a ▲/▼ badge with the change from the season before; in the whole-season view a sparkline of the row's percentile by season (it narrows before the bar does at large text sizes, and is hidden under 520 px wide), and in every view the by-season percentiles in the row's hover. **Rank against** re-ranks the card's percentiles within qualified players (the table's own percentiles), every player with a value, the same position (pitchers: starters or relievers), the same team or the same batting side or throwing hand; a pool of fewer than 5 players (`POOL_MIN`) shows no percentile, and a note names the pool. **Side by side with** puts a second player's card beside the first, for the same season (with the split bands); it and Compare seasons clear each other. **Panels** (hitters 11, pitchers 12): career grid (every season's percentile and value, coloured by percentile); similar players (cosine similarity of the card's default-statistic percentiles, centred on 50, over statistics both seasons qualified on; every season or this season only; each opens that player); form (rolling 15/30-game and season-to-date batting values from `gold.batter_game_stats`, 10-start and season-to-date values from `gold.pitcher_game_stats`, starters only); game log; arsenal (each pitch's usage, speed, spin, movement and whiff against the league's same-handed pitchers, run value per side from `gold.pitcher_pitch_usage`); movement plot over a fixed league sample (`reservoir(8000 ROWS) REPEATABLE (42)`); release point, extension and arm angle; spray chart by outcome and count; zone heat maps (a 10×12 grid of 4-inch cells: share of pitches, swing %, whiff % per swing, called-strike % per take, xwOBA; a cell needs 6 pitches, 3 for xwOBA); bat tracking (bat speed, swing length, attack angle and direction, swing-path tilt, against the league's means over all tracked swings, not Savant's competitive swings); count profile; times through the order; situational splits (bases empty, runners on, scoring position, innings 1–3/4–6/7+, home/away, day/night from `bronze.mlb_schedule_info`, each hand, month); Stuff+/Location+ by start (`gold.pitcher_rolling_plus_metrics`); Swing Decision+ trend (`gold.swing_decision_rolling`); defence (the project's own outs above expected from `gold.fielder_defense_game` and catcher framing from `gold.catcher_framing_game`, `counted` games only; not Savant's OAA). Pitch-level panels read one season of `silver.pitches` (about 24 range requests, under a second) on the page's own DuckDB connection, ordered by first pitch through `silver.games`; they count pitches, swings, whiffs, zone and plate appearances with Savant's sets as `src.analysis.stat_stability` defines them, and wOBA only where `woba_denom > 0`. **Leakage labels:** the rolling and season-to-date values drawn by Rolling trend (the panel called Form until 2026-12-09; `*_r15`, `*_r30`, `*_std`, `*_r10`, and for pitcher K %, BB %, CSW % and WHIP a last-10-starts window the page computes from `silver.game_boxscore` and `silver.pitches` with `gold.pitcher_game_stats`' definitions, rows `10 PRECEDING AND 1 PRECEDING`, finished-later games left out; checked 2026-12-09 equal to a pandas recomputation for three starters, one with a finished-later start, whose season-to-date versions equal the table's `*_std`), Stuff+ by start and Swing Decision+ (`rolling_*`) are pre-game values, and their notes say each point is the value *entering* the game or start; the game's own grades and facts are drawn separately. Checked 2026-12-05 on a scratch store: every panel for Judge 2025 and Skubal 2025 with no console errors; Judge's situation totals equal the card (679 PA, .331/.457/.688, xwOBA .457; wOBA .466 in DuckDB once intentional walks, which carry a `woba_value` with a zero denominator, are left out); the four pools against an independent Python ranking (everyone 100th of 673, RF 98th of 28, right-handed 100th of 127, NYY 94th of 9); Ohtani as a pitcher through a pasted link; a reliever (Clase), a one-season player (McGonigle), a player with gap years (Hoskins), a phone width, and 200% text at 530, 600 and 1,024 px (the bar keeps at least 96 px). Limits: the panels are descriptive (not model inputs); form and Stuff+ by start cover starters only; arm angle is Statcast's and blank where Savant leaves it blank; the pools re-rank the card's values and do not apply Savant's own ranks. **More player panels** (added 2026-12-05, ideas 25, 26, 30, 35–38): pitchers gain Tunnels (season-mean flight of two pitch types from release to the front of the plate, the gap at the 23.8 ft commit point and at the plate, and `gold.pitch_tunnel_game` by start), Sequencing (next-pitch shares within the plate appearance, from `silver.pitches`, not the 472 MB `pitch_sequence`), Pitch labels (monthly usage, speed and break, flagging a pitch added, dropped or moved by 10 points of usage between halves), Velocity curve (primary fastball speed by inning and by groups of 15 pitches, starts only) and Spin axis (a clock, hours = (degrees / 30 + 6) mod 12, against the league's same-hand circular mean); hitters gain Swing timing (Statcast's contact depth by pitch class and inside/middle/away, and miss distance on whiffs, against the league) and, for catchers, Framing map (called strikes caught against the league's rate in each location cell, `fielder_2`, beside `gold.catcher_framing_game`'s adjusted total). **Games, teams and pitches** (added 2026-12-05, ideas 23–58; on its own Games tab since 2026-12-24), a card once under the percentile card with four groups and a date, game, season and team picker. *One game:* game page (line score built from the pitches and checked against the final score and box-score hits, starters, the Odds API close or "No closing line held", Retrosheet weather with wind codes in words, the air before first pitch, the plate umpire's game and score entering it, Elo entering, a link to Baseball Savant's game feed, batting and pitching lines), win probability (Statcast's `home_win_exp` by plate appearance and the biggest swings), at-bat replay (each pitch on the zone and its flight from release), weather (every airport observation from six hours before to four after first pitch), pre-game (the game's `platinum.game_features` values limited to the allowlist, identifiers left out) and series. *One day:* scoreboard and standings entering the date (the AL's East, Central and West in one row and the NL's in a second, teams by their Statcast abbreviation with the full name on hover). *One team:* team page, **Compare teams** (since 2026-12-24: the team beside another one, 26 statistics for results, batting, and pitching and defense, each with its percentile among the season's teams; runs from `silver.team_game`, hits, walks and strikeouts from `silver.game_boxscore`, and from 2016 the pitch figures from `gold.team_batting_statcast`; per game rather than per inning because the box score's innings are rounded, and without OBP or ERA because it holds no hit batters and only the starters' earned runs), schedule and travel (`gold.schedule_travel`, shown in miles: the table's kilometres ÷ 1.609344), bullpen grid (pitches on each of the seven days before, with `gold.reliever_availability`'s yesterday, two-days-before and availability values), lineup history, positions played, head-to-head, results against left- and right-handed starters, run distributions and luck (Pythagenpat, exponent ((RS + RA) / G)^0.287, and BaseRuns without HBP). *The league:* Elo history (a dropdown with one checkbox per team, up to four highlighted; the other boxes are disabled while four are ticked; team names are the season's, so 2018 shows the Indians and the Oakland Athletics), run expectancy (RE24 from the first pitch of each plate appearance, leaving out the bottom of the ninth and later and the last inning of games shorter than nine), biggest swings (leverage list; Statcast holds no leverage index), exit velocity × launch angle grid with the barrel region, umpires, parks, 2025 against 2026 called zones, and a pitch filter builder. **Sorting:** every table in the card except the line score sorts by a click on its header (or Enter or Space): numbers high to low first, text A to Z, again to reverse; records sort by win share, streaks by signed length, and blanks stay at the bottom. **Plate plane:** maps in feet move 2026 pitches from the middle to the front of the plate along their own flight (§9 gap 19), as `src.statcast.pitch_trajectory.plate_at_front_sql` does; zone-relative maps keep the stored values (each season's own zone, the 2026 ABS zone included). **Leakage labels:** Elo, umpire score, park factors, reliever availability, standings and travel are values *entering* the game; standings count decided games before the date and leave out games finished on a later day. The builder adds three manifest keys through `page_facts`: `pre_game_columns` (`meta.feature_columns`; the build stops if it is empty), `divisions` (`src.features.schedule_travel.DIVISIONS`) and `statcast_codes` (each team id's abbreviation in `silver.pitches`, which the views need to filter pitches by team because `silver.games` names teams in full; a team with two codes stops the build). The page reads TIMESTAMPTZ columns as `epoch_ms()` because DuckDB-WASM cannot `strftime` them, and casts a summed flag to DOUBLE because DuckDB-WASM returns DECIMAL sums wrong. Checked 2026-12-05 on a scratch store: every view on 2026-09-27 and every new panel (Skubal 2025, Judge 2025, Bailey 2025) with no console errors, and every view on 2019-07-04 rendering without a load failure; standings equal `gold.schedule_travel`'s win percentage, games back and playoff margin for all 28 teams that played on 2026-09-27; the Mets–Nationals line score equals `silver.game_boxscore` (R 4 and 6, H 9 and 9) and win probability ends at 100% for the winner; all 24 RE24 cells for 2026 equal an independent pandas computation; the page's front-of-plate SQL equals `plate_at_front_sql` exactly on 1.42 million 2025–26 pitches; the bullpen grid's last two days equal `pitches_1d` and `pitches_2d`; Bailey's framing map equals a native DuckDB run (+197.2 strikes on 8,913 takes; the model gives +168.5). Limits: closing lines cover 2024–2026 only; the views are descriptive, not model inputs; the Savant link opens MLB's site (check MLB's terms) and the page downloads nothing from it. **Charts (added 2026-12-05; ideas 113–138 of the dashboard-ideas list).** New chart types: heatmap (`floor` bins, constants printed in the SQL), hexagonal bins for the scatter (a pixel hex grid; ties go to the nearer centre in pixels, the same arithmetic in JS and SQL), violin and ridgeline (Gaussian kernel, Silverman bandwidth, drawn on one scale), regression (normal equations from the SQL sums X'X and X'y; coefficients, SEs, t, p, standardized β), and a pivot with subtotals (`GROUP BY GROUPING SETS`). Options (`Chart options`, off by default): log axis (values at or below 0 are dropped and counted), rule-change markers (2020, 2023, 2026, at the first game of the season), mean and percentile reference lines, weighted means, exact order-statistic intervals for the median and other percentiles, a seeded bootstrap interval for the SD, running total, share and index-to-100 transforms (never two y-axes; a second measure is indexed to 100 on one axis), a moving average, binned means on a scatter, game number in the season (one row per team-game needed), and normal or negative-binomial curves over a histogram (negative binomial by method of moments, drawn only for whole numbers from 0 up whose variance exceeds the mean). Dragging across a chart turns the range into ordinary filters. Each chart can download as PNG (SVG for the SVG charts) and copy its numbers as CSV or Markdown. Several charts: **small multiples** (up to 12 panels by a text or number column, bins and axes shared, each panel's SQL printed), **play** through the values of a column (at most 40 frames, bins and scales fixed to all frames), **presets** per table, and a **chart board** of saved charts: saved in the shared store (`saved-charts`), shown in a grid, with **linked views** (brushing a card filters the other cards on the *same table*; a card ignores its own brush; no joins). **Team colors** (opt-in) change colors only; names stay in the legend, axis and tooltips. The 30 teams' two colors are the *Color 1 and Color 2* columns of the table at teamcolorcodes.com/mlb-color-codes (read 2026-12-05 by a fetch agent from the verbatim part of the page; the page states no license for them). Team colors are not a color-blind-safe palette (many navies, near-black and look-alike reds fail the dataviz validator as a categorical palette: worst pairs below 1 ΔE), so the page applies the validator's own checks (`validate_palette.js`: OKLCH lightness band, chroma floor, contrast of 3 against the theme, normal-vision ΔE of 15 and protan/deutan ΔE of 8 between every pair) **per chart**: a team takes its first color, else its second, only if that color fits the theme and is distinct from every other color on that chart (teams are taken in name order, so the result does not depend on series order); a team that cannot take its own color takes the next free color of the page's default palette that is distinct from the team colors in use, and the note says how many did. So a few teams show in their own colors and the rest in the default palette, and every team color drawn passes the validator (with 30 teams on one chart only 3 do, checked with the validator itself in both themes). Athletics uses the Oakland Athletics colors; Cleveland Indians has none in the source. Verified against native DuckDB, scipy and numpy: heatmap and hexagon cells exactly, violin group statistics, regression coefficients, standard errors and p-values against numpy, pivot cells and subtotals, the negative-binomial overlay against scipy, bin counts of a small-multiple panel and the peak of a play frame, a linked brush's filtered trend (14,777 rows) and an 18-case before/after hash comparison of the existing charts (no change). Limits: small multiples and play cover histogram, scatter (points) and trend; the board's cards ignore small multiples and play; hexagons are not played or split. `python -m dashboards.build_baseball_analysis_dashboard [--reuse]` (about 40 seconds, measured 2026-12-02). **Parchment design review (2026-12-14, against Anthropic's frontend-design skill):** sentence-case labels with no line above the title, a short header with Settings in the corner, a flat rail parted by rules, darker action brown and field edges for contrast, the framed stability page given the same headings and labels, all four tabs visible on a phone, and the first heading-font choice renamed “Theme’s own”; the percentile-cell values are now readable in every theme. The theme as it was before is in `dashboards/themes/parchment_v1.json`. **One color per theme (2026-12-21):** every theme paints the page and its cards in the same color, painted on `<html>` (so Parchment's tan page is now cream, and Ember keeps its glow over that color), and the Stat stability tab takes the page's fonts, text size, headings, cards and buttons. The older descriptions below of a separate page color are history. **Leaderboard tab (2026-12-22; one table since 2026-12-24):** `#tab=leaderboard`, one row per player and one column per statistic of the chosen group (Value, Batting, Fielding, Running for hitters), each value tinted by its percentile: red better than most, blue worse; the column it is sorted by also shows the percentile. Click a column, or choose it under Sort by, to rank by it, and again to turn it around; a name opens the card. Ranking is by value (a lower-is-better statistic starts at its smallest, ties share a place), percentiles are the card's own within each season, and All seasons ranks the best single seasons. Qualified only is on by default; without it those below the qualifying minimum join, pale and with a †. The traditional totals (runs, RBI, OPS, stolen bases, caught stealing; wins, losses, saves, innings, strikeouts, ERA, WHIP) are card statistics from `gold.*_season_stats`. The table is shared (`28b_leaderboard.js` in sports-core's page); `cardCells` in `baseball_analysis_page/scripts/29h_leaderboard.js` reads the card tables for it. **Header (2026-12-22):** the facts under the title (games through, last refreshed, last checked, tables, rows) always sit on one row: `fitFacts` shrinks their text until they fit, down to 9px, and a narrower screen swipes along the row; the line “Warehouse snapshot · DuckDB → Parquet” is gone. **Parchment dark (2026-12-20, the default):** the NFL dashboard's theme, with its colors: the same layout in umber with cream and amber ink, in Settings → Theme right after Parchment. The layout rules select `data-theme^="parchment"`, the colors that differ are variables (`--head`, `--head-soft`, `--field-edge`, `--fade`, `--lift`), the Stat stability frame takes the same heading colors, and a test checks its text, accent and reference colors for contrast (7:1 for the inks, 4.5:1 for muted text and the accent). A browser that saved Parchment as the default of its day (settings `look` 2) moves to Parchment dark once; one that chose Parchment after this change (`look` 3) keeps it. **Parchment theme (2026-12-14):** the default look until 2026-12-20, after a second reference image: cream cards on tan, brown and amber serif headings, gold rules, note-app tabs, lone chart series in brown. Ember is still in Settings → Theme and is saved to `dashboards/themes/ember.json` (a test keeps the two equal). A browser that saved Ember or “Match the computer” as the default of its day moves to Parchment once. **Ember theme (added 2026-12-13):** the look before it, after a reference image the owner gave: warm near-black cards, an orange accent, a rounded frame on an amber glow, pill tabs with icons, a serif title and dotted headline numbers. A chart with one series draws it orange (`--single`, the first series color in every other theme); charts with several keep the shared dark colors, since orange as the first of them blurs into the spray chart's amber and red. The Stat stability frame takes the theme's colors; the standalone dashboard does not. **Stat stability fills the width (2026-12-14):** inside this page the framed stability dashboard drops its own 1180 px cap and side padding; on its own it is unchanged. **Charts fit the screen (2026-12-14):** each chart keeps its design height or the height the screen has room for (`--chart-fit`, and `chartFit()` for the drawings sized in script), so a chart with its title and buttons is on one screen (a very large text size on a short screen can still run over). A bar chart with more categories than fit scrolls inside its box, with the value axis at the top. This also fixes a long bar chart leaving its height on the next chart drawn. **Data tab (added 2026-12-13):** the SQL query card and **Table structure** are on their own tab, `#tab=data`, moved off the Explorer; “Chart this result” switches to the Explorer, and Back returns. The spray chart's outs are labelled **Out/Error**. **Stat stability tab (added 2026-12-09):** the page has two tabs, Explorer and Stat stability, a third since 2026-12-13, **Percentile card**, between them, and a fourth the same day, **Data**, after Explorer: the player card and its panels moved out of the Explorer, are drawn the first time the tab opens (a hidden card has no width to draw in), and own the `#player=…` address, so older player links open this tab and the Explorer has no address of its own. The Stat stability tab is a copy of `stat_stability_dashboard.html` in a same-origin frame (`srcdoc`, made when the tab first opens, so its scripts and styles stay apart from the explorer's), embedded by `write_page_with_stability` as a JSON string in place of `__STABILITY_PAGE__`; the address is `#tab=stability`, the theme follows the explorer's, and the build stops if the stability page has not been built. The copy updates only when this page is rebuilt: rebuild the stability dashboard first, then this one (`--reuse` is enough), then publish. The standalone stability artifact is unchanged. **Canvas features (added 2026-12-09):** five opt-in uses of the 2D canvas, in `baseball_analysis_page/scripts/29d_canvas_drawings.js` (the fifth is in the shared page): (1) **Download card image** and **Copy card image** under the percentile card draw the rows the card shows (every bar, percentile, value and the pitch-usage rows) as a PNG at twice the screen's resolution (side by side, both players are named and each keeps its own column); (2) the hitter Spray chart panel's **View → Field (canvas)** draws the same filtered balls on a drawn field with the ball under the pointer described (both views draw the fence of the park the hitter batted in most as the home team that season, from the five distances in `bronze.mlb_schedule_info`, joined straight at assumed angles of -45, -22.5, 0, 22.5 and 45 degrees, each labelled with its distance, with the four bases 90 ft apart; no wall heights. Added 2026-12-13. A season with no recorded venue, 2020, has no fence and the field view shows 250–400 ft reference arcs instead); (3) the pitcher **Flight** panel animates each pitch type's average flight from the side (height against distance; the top-down view was removed 2026-12-09) (the Tunnels panel's constant-acceleration path, types with 25+ pitches) in slow motion and records it to WebM, then plays the file back to check it; (4) the **Pitch map** panel (hitters and pitchers) draws the player's located pitches at the front of the plate over an optional league backdrop of every located pitch of the season (density or dots), always drawn by a worker (the page draws it only where workers are missing; the choice was removed from the panel 2026-12-09); (5) the Explorer scatter's **Draw the points as → Every point (canvas worker)** draws every row in the plotting area through a worker (with a log axis, small multiples, play or on a board card it falls back to the sample; the worker keeps only the latest chart's rows), while Chart.js keeps the axes and the tooltips from the seeded sample; the default sample is unchanged. The worker runs the page's own drawing functions (built from their source text), so its pixels equal the page's. Verified 2026-12-09 in headless Chrome 158 at 1× and 2× and in Chrome 156: the card image's 43 rows, values and percentiles equal the card's and its bar pixels its colors, and the copied PNG decodes; the spray field's 453 balls (132 four-seamers) equal the chart view and DuckDB; each flight's plate arrival time and location equal a DuckDB recomputation to 4 decimals, and the recording's late frame carries more ink than its early one; the league backdrop holds 709,909 pitches (2025, as DuckDB), worker and page layers are byte-identical, and the player's nine zone cells equal an independent recomputation (pitcher 2025 and 2026, hitter 2025 and 2026, 2026 moved to the front of the plate); the every-point scatter's count equals DuckDB (24,289 and 274,327 rows) with every sampled point inked. Limits: the card image's first PNG encode can take a few seconds; the league backdrop reads about 700,000 locations the first time; very large tables (millions of rows) are slow to load before any drawing. **Chart types (added 2026-12-15):** the Explorer's picker has 11 original charts (histogram, scatter, trend, bars, box, heatmap, violin, regression, pivot, correlation, rows) and 37 more in sections (compare, parts of a whole, over time, flow, relationships, single values, distribution) that cover the chart families of Tableau, Power BI and Domo: stacked and 100% stacked bars, lollipop, radar, waterfall, Pareto, bars and line, population pyramid, dumbbell, bullet; pie, donut, polar area, funnel, treemap, sunburst, packed bubbles, waffle, Marimekko, word cloud; area, stacked, 100% stacked and stream area, step line, slope, bump, control chart (SPC), high-low, candlestick, Gantt, calendar; Sankey; bubble, strip plot; gauge and KPI cards; the Pivot also shades its cells (a highlight table). Each is a `DRAW` function in the shared page that shows its own SQL and numbers like the older charts. The category charts share `categoryCells` (the bars use it too) and the trend ones `timeKey`; the tree, bubble, waffle, word, Sankey, calendar and gauge charts are drawn on the canvas by the `shapes` plugin, with the pure layouts (`squarify`, `packCircles`, `placeWords`, `waffleCells`, `controlLimits`, `layoutSankey`) between `layout:begin` and `layout:end` so the tests run them in Node. No new library: Chart.js draws the rest. Parts-of-a-whole charts show at most 8 slices and fold the rest into “Other”; a chart with two measures keeps one axis unless it is asked for a second. Not charts and left out: R/Python visuals, custom visuals, slicers, text/image/button boxes, 3D and the AI visuals; maps need boundary files and are not built. Checked 2026-12-15: bars and trend output identical before and after the refactor (7 configurations), every chart drawn on three tables including a query result with no console error, and the numbers of all 37 new charts compared with the SQL they show, run in native DuckDB. **Data models (added 2026-12-15):** the Explorer's "Join tables" tab, under the chart, builds `model.<name>` from a base table, up to three joins (left or inner, keys defaulting to `game_pk`/`gamePk` or a shared id) and up to eight calculated columns (DuckDB expressions; a later one may use an earlier one). The model is a table like any other to the charts: DuckDB-WASM runs its query once into a temp table, and the chart SQL wraps that query, so it runs in the warehouse too. The card warns when a join repeats base rows (sums and averages then weight them), leaves base rows unmatched, or matches on a date (doubleheaders). Definitions are kept in the browser's `localStorage` (not the shared store), and a model is limited to the same row cap as a query result. In DuckDB-WASM, registering a table with a time-zone column sets the session zone to America/New_York, as the warehouse has it. **Data health tab (added 2026-12-15):** see `dashboards/data_health.py`. **History from 2000 (2026-12-14):** the snapshot follows the warehouse, so games, box scores, lineups, play-by-play and team tables run from 2000; pitches and what is built from them (pitcher appearances, reliever availability, percentile cards) start in 2016, Retrosheet weather and umpire names in 2015 and closing lines in 2024. For a season without pitches, the game page's line score and batting and pitching lines, the team page's leaders (ranked by OPS), the luck table's extra-inning games and the opposing starter's hand come from `bronze.mlb_pbp_plays`; run expectancy, biggest swings, exit velocity, pitch filter, umpires and bullpen usage say they need pitches, and player names are plain text. Standings use one wild card a league through 2011 and put Houston in the NL Central through 2012. Checked: play-by-play runs and hits equal the box score's for all 38,870 games before 2016. |
| `dashboards/prepared_tables.py` | Tables made for the Baseball Analysis page that the warehouse does not hold (added 2026-12-29), each a query exported with the snapshot and shown in the page's SQL. `page.team_games`: one row per team and regular-season game since 2000 (128,126), from `silver.team_game` and `silver.games`, with the result, final margin, wins minus losses so far and the opponent's full-season record. The Dashboard tab's Team Performance (`baseball_analysis_page/scripts/00a_team_dashboard.js`) is drawn from it. `page.batting_lines` (1,356,977 rows) and `page.pitching_lines` (514,735), added 2026-12-30, hold each player's line in each game since 2000, sorted by `game_pk`; a click on a game in that dashboard's Game log lists them (`row_details` in `00_baseball_settings.js`). Counts come from the play-by-play (`player_lines_sql`, `pitching_lines_sql`; runs charged officially). A starter who never batted or ran keeps a line of zeros (`silver.lineup_actual`); the official starter (`silver.game_boxscore`) leads the pitching even with no batter faced, and a reliever gone within one plate appearance keeps what is charged, or a line of zeros once a pitch is thrown (`silver.pitches`); relievers are listed in the order they came in. A substitute who only fielded has no line. Against `bronze.mlb_boxscore`: at most 3 team-games a season differ in at bats and none in any other batting total; 7 starter lines differ over 2000–2026 (5 innings, 1 walk, 1 strikeout); 2 team-games' pitching strikeouts differ from the opponent's batting; team runs match the score in all 128,126; against Retrosheet's count of pitchers used (2015 on, 55,244 team-games) 27 list too few and 34 too many. **After the fact, never model features.** A `--reuse` build made before a full export lacks these tables: the page then leaves the dashboard out, or its games do not open. |
| `dashboards/new_dashboard.py`, `dashboards/starter/` | Creates a new dashboard in any project from the code Baseball Analysis and NFL Analysis have in common (added 2026-12-23). `new_dashboard.py` copies `starter/` to `<project>/dashboards/<title as a name>/`, fills in the title, warehouse, schemas and port, writes the exact commands into its `START_HERE.md`, and refuses to overwrite an existing folder. The page itself is not copied: since 2026-12-24 it is the shared one in `~/sports-core` (`sports_core.dashboard_page`), so a fix there reaches every dashboard at its next build. That page holds the Explorer (48 chart types, joins, saved charts), the Data tab (SQL, exports, comparisons, the local AI box) and the optional Stat stability tab, the Compare tab (since 2026-12-24: two players or two teams of a season side by side, with percentiles, from the tables named under `[compare_players]` and `[compare_teams]` in `settings.toml`), split into small files that each open with a plain-English explanation; the copied folder adds the settings, the descriptions, the builder and an example tab (`page/scripts/34_my_section.js`). The player cards, leaderboard, games and data health tabs stay out because they are specific to a sport. A person edits `settings.toml` (checked by `settings.py`) and `column_descriptions.csv` (the build adds a line for each new column and never changes a written one; it is hand-written text, not intermediate data). The dashboard runs only on this computer: hosting is not included. |
| `dashboards/data_health.py` | The facts on Baseball Analysis's "Data health" tab, read from the warehouse at every page build (`--reuse` included): per snapshot table, its row count now against the snapshot's, its latest date (its game date; else the newest of its other date columns and of the games its `game_pk` or Retrosheet game id points to, postseason included through `bronze.mlb_first_pitch`; else a schedule or commence time; else its season; else "no date column"), and the `--check` freshness verdict (a stale SBR odds table whose raw feed is gone and that still equals its `archive` copy reads "frozen", with no rebuild command); plus every quality check whose latest outcome in `meta.dq_results` is a failure (a build that fails a gate is still recorded as fresh). A check is left out once a later run of its table repeats a check it was recorded with but not that one (it was renamed or dropped). A warehouse that cannot be read is reported on the tab, not an error. Its facts go into the page's embedded data at build time (not into the saved manifest file), so a page-only publish stays valid. A schedule or odds table can date past the last played game. |
| `dashboards/serve.py` | The local web server for the dashboards (added 2026-12-02; the server itself is `sports_core.dashboard_server` since 2026-12-24, shared with NFL Analysis and every dashboard made from the starter, and this file says which folder to show and which lists to keep): `http.server`'s static file server on a threaded server, with single byte ranges answered (`206 Partial Content`, `Content-Range`, `416` past the end; several ranges at once get the whole file) and `Cache-Control: no-store` on every response (a browser's cached whole copy of a Parquet file otherwise answered DuckDB's range check, and rebuilt files could be read stale). Baseball Analysis needs it for its range-read tables. **Shared store** (added 2026-12-02): Baseball Analysis's saved queries, saved charts and the statistics added to its percentile cards live in one JSON file, `data/dashboard_state/dashboard_state.json` (gitignored with `data/`), so they are the same on every server and port, where `localStorage` belongs to one address. `GET /__state__` returns `{id, values}`; `PUT /__state__/<name>` stores one value (`STATE_NAMES`: `saved-queries`, `saved-charts`, `card-statistics`), written under a lock to a temporary file and moved into place; a body over 5 MB is refused (413), as is a request whose `Origin` is another site (403). The page keeps a copy in `localStorage`, sends each change as a change (what was added, changed or removed) to the store's latest lists, and picks up other tabs' changes when it is looked at again, so a tab left open on another port neither restores what was since deleted nor drops what was since added. The first time an address meets a store (recorded in `baseball-analysis-shared-v1` with the store's id), that address's own lists are merged in: the same name and SQL once, a name with other SQL kept with a number (`Same name (2)`); ticked statistics by name, own statistics by id. Without the store (Python's `http.server`) the page keeps its lists in `localStorage` as before. Checked 2026-12-02 with two servers on one scratch store: the first-visit merge, a save and a delete on one port seen on the other after a reload, a stale tab's delete applied without undoing the other port's changes, an own statistic and ticked statistics on both cards appearing on the other port, and the `http.server` fallback. A body that is not JSON the store can hold (a lone surrogate, `NaN`, nesting too deep) or a negative `Content-Length` is a 400, and a store file that cannot be read (damaged, not `{"id", "values"}`, or holding what a PUT would refuse) reads as empty and is moved aside as `dashboard_state.corrupt-<time>.json` by the next write instead of being overwritten; a write holds an `flock` on `dashboard_state.lock` in the folder, so servers on several ports sharing it take turns (checked in `tests/test_dashboard_server.py` of `sports-core`, including a second process made to wait). `python -m dashboards.serve [--port 8765] [--bind 127.0.0.1] [--state-dir DIR]`, serving `dashboards/`; the `dashboards` launch configuration runs it. |
| `dashboards/hosted/worker.js`, `wrangler.toml` | The hosted Baseball Analysis (added 2026-12-06): a Cloudflare Worker that serves the page and the Parquet snapshot from an R2 bucket for invited viewers, in place of `dashboards/serve.py`. GET and HEAD only; a single byte range is answered with 206 and the same rules as `serve.py`'s `byte_range` (suffix, open-ended, 416 past the end, several ranges get the whole object); every answer says `Cache-Control: no-store` plus `nosniff`, no-referrer, frame-deny and same-origin resource headers. Only the page and `baseball_analysis_parquet/v<12 hex>/<name>.parquet` have a key (the manifest, `serve.py`, `wrangler.toml` and path tricks are 404). A body is read with an ETag condition, so an object replaced between the size check and the read is a 503 (retry) or 404, never a wrong-length answer; an R2 failure is a bare 502. There is no `/__state__` store (GET 404, PUT 405), so the page keeps each viewer's saved queries, charts and card statistics in their own browser, as it does under Python's `http.server`. **Fails closed:** every request must carry a Cloudflare Access token for this application (header `Cf-Access-Jwt-Assertion` or cookie `CF_Authorization`), whose RS256 signature (keys from `https://<team>.cloudflareaccess.com/cdn-cgi/access/certs`, cached 10 minutes per team, refetched for an unknown key id at most once a minute while the certs answer, never cached unless the answer is a list; when the certs cannot be fetched everyone is refused and each request retries, with no backoff), issuer, audience and expiry (a missing or non-numeric `exp` is refused) the Worker checks itself; with `ACCESS_TEAM_DOMAIN` or `ACCESS_AUD` unset (whitespace and a pasted `https://` address are tolerated) it answers 503 to everyone, with no or a bad token 403. The bucket holds exactly what you upload: **everything in the local snapshot, the Odds API tables included** (your choice 2026-12-06; those tables' terms generally bar redistribution and Savant/MLB terms were approved only for your own downloads, so inviting others is your terms call: to leave tables out, drop them from the manifest, rebuild the page and upload with the default pruning: the Worker serves every `v<hash>` folder, so an old version you keep stays downloadable). **Ask AI on the hosted page (2026-12-14)** runs on Cloudflare: `/api/ask` on this Worker calls Workers AI, behind the same Access check. `GET` lists the models (`ASK_MODELS` in `worker.js`, each with its tooltip text); the page shows them in a drop-down, the first as default: `qwen3.8-27b` (reasoning effort low, at most 2,000 reply tokens, its reasoning included) and `qwen2.5-coder-32b-instruct` (at most 600). A `POST` naming any other model is refused, input is at most 60,000 characters, and only a JSON `POST` whose `Origin` is the site itself is run, so another site cannot spend it with a viewer's cookie. (`qwq-32b` and `qwen3-30b` were asked for or considered, but Cloudflare retired both on 2026-11-20.) The question and the chosen tables' columns, definitions and listed values go to Workers AI (Cloudflare says it does not train on them). Cost: 10,000 neurons a day are free; estimated at about 26 (large tables) to 130 (one small table) coder questions, and from about 12 (large tables, full reply) to 135 (short reply) on `qwen3.8-27b`, not counting the extra request that picks the tables when none are chosen; past that the Free plan answers with an error until 00:00 UTC and Workers Paid charges $0.011 per 1,000. A copy served from this computer (`localhost`) still uses Ollama. Tested against stand-in models; neither real model has been tried. Tested without Cloudflare in `tests/test_hosted_worker.py` (Node's test runner against a fake R2 bucket and generated RSA keys: ranges, 416, HEAD, read-only, key whitelist, every token failure, key caching and rotation, replaced objects, unconfigured), and by mutation: 31 single-line mutants of the Worker (unchecked signature, audience, issuer, expiry, `nbf`, key id or algorithm, dropped security headers, writes allowed, 416 dropped, and so on) each fail the tests on a scratch copy. End to end, the real page through the Worker (a Node server adding a signed token, as Access does) over the real files read a 792 MB `silver.pitches` range (RE24 view) and fell back to browser storage. Not tested: a real Cloudflare deployment (in particular that the Worker's hand-set `Content-Length` survives on HEAD answers, which the page's `reliableHeadRequests` relies on: check `curl -I` with a token after deploying, and run `npx wrangler deploy --dry-run` first); the free plan's request and storage limits (R2's free tier is about 10 GB, and 3.3 GB of snapshot fits (an upload holds the old and new versions until it finishes, about 6 GB), but check Cloudflare's current limits). A viewer's Access session ends on its own schedule (set in the Access application, 24 hours by default as last known), and the page then needs a reload. |
| `dashboards/publish_hosted.py` | Plans and sends the hosted files (added 2026-12-06): the built page plus every Parquet file the manifest names (130 files, 2.70 GB on 2026-12-06), each checked to exist, to be non-empty, to match the manifest's byte count (the page gives that count to the Parquet reader) and to be named in the page. Every upload goes to its own folder `baseball_analysis_parquet/v<12 hex>/` (a hash of the files' names, sizes and times), the Parquet files first and the page last, with the page's embedded `"folder"` rewritten (in a temporary copy; the local page is untouched) to point at that folder: a file is never replaced in place, an open tab keeps reading the version it loaded, and a failed transfer leaves the live page on the old complete folder. Dry run by default; `--upload` runs `rclone copy` (multipart, so the 800 MB pitch tables fit; only files whose bytes changed are sent: the rest are copied inside the bucket from the version the live page reads, with `--copy-dest`) with the R2 credentials (`R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, optional `R2_BUCKET`) passed only through rclone's environment (inherited `RCLONE_*` settings are dropped so a verbose setting cannot print the secret). After a successful upload every other version folder is deleted (`--keep-old` skips that); an open tab on a deleted version needs a reload. Creates no bucket, Worker or Access application. Tests: `tests/test_publish_hosted.py` (the plan and its checks, version changes, page rewrite, order of transfers, prune, credentials), mutation-checked. |
| `pyproject.toml` | Tool configuration only: pytest, mypy (strict + pydantic plugin), ruff. |
| `requirements.txt` | All pinned dependencies (runtime + tests/type-checking/linting), pinned to the verified environment. |
| `docs/markdown/` | This file, `LINEUP_REDESIGN.md` (status banner at the top), `PLAYER_SLOT_FEATURES.md` (the plan and results of the player-level slot and starter features, 2026-10-11), the 53 older per-file references in `file documentation/` (§9 item 11), the model/hyperparameter/loss study `model_optimization_2026-09-27.md` (with addenda, including the 2026-09-30 weather test), the free-data-source research and integration plan `data_sources_research_2026-09-30.md`, the latest DQ scorecard `dq_scorecard_2026-09-26.md` (8.5/10, PASS with caveats) and the historical one (`dq_scorecard.md`, 2026-08-18). |
| `docs/html/` | The exported tunneling viz, the latest DQ audit report (`dq_audit_report_2026-09-26.html`) and the historical one (`dq_audit_report.html`). |

### Foundations (`src/core/`)

**The shared package.** Code that BaseballModel, NBA and NFL all use lives in its own project,
`~/sports-core` (`sports_core`, added 2026-12-23): downloads, database questions, settings and
logging, calibration checks, run records, and the model lists, the model search and the command
that runs them (`sports_core.model_lists`, `model_search`, `run_models`), and the page every dashboard
shares (`sports_core.dashboard_page`, 0.3.0, 2026-12-24). The projects use an *installed* copy, so after a change
there run its checks and `$PY -m pip install --no-deps ~/sports-core`. The files here that use it
(`http_client.py`, `duckdb_queries.py`, `config.py`, `modeling/calibration_metrics.py`,
`modeling/model_runs.py`) keep their names, so nothing else had to change. Table freshness does not
watch the package: never move code there that decides what goes into a table. A recorded run stores the
package's version, so raise `version` in its `pyproject.toml` with every change. `requirements.txt` finds the
package as `../sports-core`, so install from the repository root with the two folders side by side.

| Module | Purpose |
|---|---|
| `config.py` | `ProjectSettings` (paths derived from the repo root, never the working directory; `n_jobs`; DuckDB threads; warehouse override) read from `BASEBALL_N_JOBS`, `BASEBALL_DUCKDB_THREADS`, `BASEBALL_WAREHOUSE`; `get_logger`. |
| `sql_helpers.py` | SQL text helpers shared by the builders: `sql_in_list`, `table_exists`, typed scalar fetches (`fetch_count`, `fetch_optional_float`), the lag-1 rolling generator (`RollingWindowSpec`, `rolling_table_sql`) and the box-score starting-pitcher CTE. |
| `single_thread.py` | `single_threaded`: run a block on one DuckDB thread, then restore the setting. It decides the last bits of stored float averages, so every builder that uses it lists it in `SOURCES`. |
| `duckdb_queries.py` | `query_row` (the first row, or an error when there is none) and `qualified_table_exists` (`meta.model_runs` form), from the shared package (`sports_core.database`, added 2026-12-23). `sql_helpers.py` re-exports the general SQL helpers (`fetch_count`, `table_exists`, …) from the same module |
| `http_client.py` | Downloads that try again after a failure, from the shared package (`sports_core.downloads`): `RetryPolicy` (tries, first wait, exponential or linear growth, optional cap) and `with_retries` (no wait after the last try), which every downloader uses; and the response protocols the downloaders read (`JsonResponse`, `StatusResponse`) with their getters, so a test can pass a small fake for `requests.get`. |
| `functions.py` | Pure sabermetric formulas (rates on PA / batters faced, WHIP, FIP…), innings-pitched notation, canonical swing/whiff description sets, batting-order PA weights, American-odds conversion and the lag-1 rolling-mean helper. No I/O. |
| `teams.py` | Team identity maps across Statcast abbreviations, Retrosheet codes and MLB full names. |
| `parks.py` | `park_keys`: one ballpark key per game, used by the totals inputs and the defence tables. Retrosheet's park where the game has one; else the park of the game's MLB venue (`bronze.mlb_schedule_info`), read from the games that have both; else `venue-<id>` for a venue no covered game was played at. The home team never decides it. A game with neither a park nor a venue is refused. |
| `lightgbm_params.py` | Validated `LightGBMParams` for the pitch-level graders (deterministic fits), the grader freeze `GRADER_LAST_TRAINING_SEASON` (2021) and `frozen_categories`. |
| `moved_modules.py` | Where each module lived before `src/` was split into folders (2026-10-17): `MOVED_TO_FOLDER` (old module name → its folder; file names did not change), `moved_reference` (rewrites an old dotted name, file path or command to the new one; rewriting twice changes nothing) and `load_pickle`, which reads a saved model or search pickled under the old module names (each old name is importable only while the file loads) and checks the type it holds. `model_store`, `total_store` and `total_models` load every file through it. |

### Warehouse (`src/warehouse/`)

| Module | Purpose |
|---|---|
| `warehouse.py` | Connection helper, bootstrap (schemas, macros, `meta`), one builder per silver/gold/platinum table, the pre-first-pitch feature allowlist (`feature_columns`), serving views and the CLI (`--layers`, `--check`, `--auto`, `--validate`, `--list`, `--replace-statcast`). Statcast landing files are appended (unseen `game_pk`s only); a full replace needs `--replace-statcast`. |
| `contracts.py` | The table contracts and the checks that run them (added 2026-12-01; read by `--validate`). A `TableContract` gives a table's grain (its primary key), its game key, its other foreign keys (player, team, Retrosheet game, park, odds event, model run) and, where the key is not in DuckDB, why. `WAREHOUSE_CONTRACTS` covers the data layers (124 tables and views), `META_CONTRACTS` the keyed `meta` tables (since 2027-01-01). `validate_warehouse` reports a missing table, a view that does not bind, a repeated or empty key, a value missing from its parent, a key DuckDB should enforce and does not, and a table with no contract. A player missing from `silver.player_xwalk` is only a logged warning, because the daily update does not refresh the register. |
| `keys.py` | The keys DuckDB enforces (added 2027-01-01, §7 item 8). `add_primary_key` runs inside `record_build`, so every rebuilt table gets its key; `--apply` adds all missing ones to an older warehouse, one transaction per table, undone if the table's row hash changes. |
| `health.py` | One read-only check-up (added 2027-01-01): contracts, freshness, failing gates, file space and five timed queries with limits. Exit 1 on a problem; the `warehouse-health` skill runs it. |
| `warehouse_meta.py` | Build provenance (`TableBuild`, `record_build`, `materialize_table`), freshness evaluation, ingest log and data-quality gates. Since 2026-11-10 `record_build` also writes `meta.build_state.build_seconds`: the time the process worked since it started or last recorded a build (empty for tables built earlier); `python -m src.warehouse.warehouse_meta --timings` lists every table's last build, slowest first. The module is not a fingerprinted source, so editing it makes no table stale. |
| `finished_later.py` | `silver.finished_later` (one row per game finished on a later day, with its `source`: `retrosheet`, `first_pitch` or `both`; added 2026-10-19). Statcast files a resumed game's every pitch under the day it started, so a history ordered by first pitch would let the games played before the resumption see innings and a result that had not happened. The rule: such a game adds nothing to any history (rolling, cumulative, career, earlier-season, league, park, rating) and still gets its own pre-game values. SQL builders add a `counted` column to their per-game rows (`counted_condition(connection)`, passed to the pure `*_sql()` generators, default every game) and put `COUNTED_FILTER` (`FILTER (WHERE counted)`, in `core/sql_helpers.py`) before each window aggregate, so the game keeps its slot in an N-game window and adds nothing; pandas builders mask it with `load_finished_later(connection)`. A game also counts when `bronze.mlb_first_pitch` lists it with more than one start time on the same date (before 2016 MLB stamps some resumptions with a placeholder time such as 03:33Z on the start date). Since 2026-12-09 `bronze.mlb_first_pitch` covers 2000–2026 (not 2020), so the table holds 56 games (25 in 2000–2015, 31 from 2016 on; 33 are in both sources, 23 in the first-pitch source only); it also caught a 2023 game the Retrosheet source and the 2024-on first-pitch table both missed (Mets–Marlins, 716404, suspended 2023-09-28, resumed 2023-10-02). Gate: 56–66 games, no duplicates. `python -m src.warehouse.finished_later`. |
| `player_xwalk.py` | Chadwick register → `bronze.chadwick_register` → `silver.player_xwalk` (MLBAM-keyed, most complete row wins duplicates), uniqueness and coverage reports. |
| `daily_update.py` | The unattended 6 AM update (added 2026-12-07, §8 "Daily update"): finds completed games the warehouse lacks, builds them into an APFS clone with the §1 steps, refuses to swap on a failed step or gate, a shrunken table, a missing new game or a repeated pitch, keeps the replaced file as `data/warehouse_previous.duckdb` until the next update starts, then rebuilds and uploads the hosted Baseball Analysis. |
| `daily_fetch.py` | What the loaders would not refresh for a season in progress: the new games' Savant pitches (one landing file per day, held back while a recent game's pitches stop short of the final score), the current season's schedule details and Savant boards, and `bronze.mlb_first_pitch`. |

### Statcast (`src/statcast/`)

| Module | Purpose |
|---|---|
| `statcast/coverage.py` | `PITCHES_FIRST_SEASON` (2016) and `VENUE_COORDINATES_FIRST_SEASON` (2016): the first season each kind of data exists, so a quality gate that needs pitches or ballpark coordinates is scoped to the seasons that have them (added 2026-12-09 with the 2000–2015 history). Builders that use it list it in their `SOURCES`. |
| `statcast_download.py` | Downloads Statcast from Baseball Savant in date chunks to landing CSVs, with retries. |
| `statcast_sql.py` | Pitch-level Statcast definitions as SQL conditions on `silver.pitches`: swing and whiff (from `functions`' description sets), in and out of the zone, the spray angle, the pull field and a tracked batted ball. Models that classify pitches their own way (Swing Decision+, Stuff+, the stat-stability registry) keep their own sets on purpose. |
| `statcast_aggregates.py` | Data access for the features: per-game Statcast sums/counts in DuckDB (`gold.team_game_statcast`, `team_batting_statcast`, `sp_game_statcast`, `sp_platoon`), the lazy gold cache (reused only while its freshness verdict is `ok`, so a rebuilt `silver.pitches` or `bronze.mlb_boxscore` forces a recompute), optional gold loaders and starter handedness. |
| `pitch_trajectory.py` | Constant-acceleration flight-time SQL shared by tunneling and Stuff+ (kept separate so editing one builder never invalidates the other's provenance), and `plate_at_front_sql`: the plate location at the front of the plate in every season. From 2026 Statcast measures it at the middle, and the helper moves those pitches back along their own trajectory (§9, gap 19). |
| `fit_reference.py` | `pitches_at_reference_sql`: `silver.pitches` with `vx0/vy0/vz0` referenced at 50 ft in every season. 2016 stores them at the release point (`FIT_AT_RELEASE_SEASON`, §9 item 56). Read the fit through it: Stuff+ (`pitch_plus`), `strikeout_pitch_inputs`, the candidate kinematics, the analytics loader (`analytics_data`), `pitch_tunnel`, `tunnel_gate` and `sequencing/tunneling` do. Its own module, so only those builders go stale when it changes. |

### MLB Stats API (`src/mlb/`)

| Module | Purpose |
|---|---|
| `mlb_api.py` | Fixed facts about the MLB Stats API: the schedule URL and the states of a game played to an official result. |
| `fetch_mlb_games.py` | MLB Stats API schedule + boxscore → `bronze.mlb_boxscore` for every official regular-season game (`Final` or `Completed Early`, i.e. rain-shortened). Payloads are validated by strict Pydantic models; starter = the pitcher credited with the game start (`gamesStarted`), else the first to appear — never the longest outing, which swaps in the reliever when a starter is knocked out early. Idempotent, and games already stored are skipped before any boxscore is requested. Since 2026-12-09 the final score is `teamStats.batting.runs` of the boxscore (equal to the linescore's for all 24,295 games, so the linescore request is gone), each response is kept as sent under `data/raw/mlb_boxscore/{game_pk}.json.gz` (652 MB for 38,905 games; `fetch_boxscore_payload` reads the file and requests a game only when it is missing, and only caches a response that validates), `mlb_lineups.py` reads the same files, and the default is 6 workers. A game listed `Final` that nobody batted in (35 in 2000: no score, no at-bats, no play-by-play) is skipped (`was_played`), not stored as a 0-0 tie. On 2026-10-18 the table's 62 legacy columns from its original CSV (the per-team Statcast block `home_team` … `away_game_date`, filled only for 2021–2024, plus the partial `season` and the `season_y` alias) were dropped from `bronze.mlb_boxscore`, `isolated.mlb_boxscore` and `platinum.game_features`; no code read them, the serving views and every kept column hashed identically before and after, and the backups from 2026-10-17 still hold them. `season_x` stays (the model's season column). |
| `mlb_lineups.py` | MLB Stats API boxscore starters → `bronze.mlb_lineups` (one row per game, side and slot; a starter's `battingOrder` is a multiple of 100 and his first `allPositions` entry is where he started), kept only when both sides list nine distinct starters in slots 1–9. The project's lineup source since 2026-10-09 (`lineup_pipeline` builds `silver.lineup_actual` from it), replacing Retrosheet's, which publish a season only after it ends. `--compare` (`retrosheet_agreement`) audits it slot by slot against Retrosheet's lineups (`bronze.retro_lineups` through the game and player crosswalks): on 2016–2025 every one of 393,498 slots names the same batter, and the only position differences are Ohtani's 65 two-way starts (MLB lists him as the pitcher, Retrosheet as the DH). Statcast's batting order (first nine plate appearances) disagrees with both on 226 of 23,931 checked 2021–2025 team-games, every one a substitute batting in the starter's slot. |
| `mlb_play_by_play.py` | MLB Stats API play-by-play (`/api/v1/game/{game_pk}/playByPlay`, added 2026-12-03) → four bronze tables: `mlb_pbp_plays` (one row per plate appearance: inning, batter, pitcher, hands, result, RBI, the score and count after it), `mlb_pbp_events` (each pitch, and what happens between pitches: pickoffs, step-offs, steals, wild pitches, substitutions with the position and the player replaced, timer violations, automatic balls), `mlb_pbp_runners` (each runner movement: start and end base, out base and out number, MLB's reason code, earned or unearned and the pitcher a run is charged to) and `mlb_pbp_credits` (each fielder's putout, assist, error or deflection on a movement). `--download` requests every `silver.games` game not yet cached (6 workers), keeping each response as sent, gzipped (about 100 KB a game, 2.3 GB for the 24,295 games of 2016–2026), under `data/raw/mlb_play_by_play/{season}/{game_pk}.json.gz`; a response without plays is not cached. `--build` rebuilds the tables from the cache alone, season by season. Values are as sent; Statcast keeps the pitch tracking (`pitchData`/`hitData` are dropped). **Conventions:** `at_bat_index` counts from 0, so `at_bat_index + 1` is Statcast's `at_bat_number`; a play's `pitcher_id` is the pitcher who *finished* it (a starter pulled during his first batter is not the first play's pitcher), and `batter_id` the batter who finished it (a pinch hitter sent up mid-count); automatic balls are `no_pitch` events with a pitch number (Statcast lists them as pitches), and `no_pitch` code `N` has none; times are UTC instants (`TIMESTAMPTZ`). **Gates** (`meta.dq_results`): every `silver.games` game of the built seasons has plays, no repeated keys, the last play's score is the final score and the runners reaching `score` are each team's runs in every game, the first play's pitcher is the box-score starter (share ≤ 0.001), no half inning past three outs, and pitches per plate appearance and the batter agree with `silver.pitches` (share ≤ 0.001 each). A 25-game pilot (2016–2026, 7 of them games finished on a later day) passed every gate but the starter (746755, Crochet pulled after four pitches and a rain delay) and the batter (3 plate appearances with a mid-count pinch hitter, 2 strikeouts and a lineout; Statcast names the replaced batter on the last pitch of one, 565534). From Statcast alone, the full data should show about 6 starter mismatches in 48,590 team-games and at most 190 batter changes in 1.84 million plate appearances, well inside both tolerances. **Full build (2026-12-03):** all 24,295 games, 1,842,923 plate appearances; every gate passed: final score and scored runs agree in every game, pitches per plate appearance agree with Statcast in all 1,842,596 shared ones, 6 starter mismatches in 48,590 team-games and 22 batter mismatches. The API has 327 plate appearances Statcast lacks, every one without a pitch (an inning ended by a pickoff or caught stealing before a pitch, balks, game advisories); Statcast's `at_bat_number` still counts them, and Statcast has none the API lacks. The build takes about 6 minutes and peaks near 5 GB of memory (it parses a season at a time); a build into a scratch file and the live build were identical row for row. **Terms:** each response carries MLB's notice limiting use to individual, non-commercial, non-bulk purposes; the user chose to pull the history anyway. 2020 (898 games) was pulled 2026-12-22, when the season totals needed it; the experiment modules that read these tables now include it. |

### Retrosheet (`src/retrosheet/`)

| Module | Purpose |
|---|---|
| `retrosheet/config.py` | Seasons, URLs, expected game counts and the 161-field game-log layout. |
| `retrosheet/download.py` | Game-log archives with retries; `DownloadResult` log rows. |
| `retrosheet/parse.py` | Game logs → games, game_info, umpires, lineups, team batting/pitching/fielding, parks (event tables emitted empty). |
| `retrosheet/validate.py` | Hard errors (ids, dates, teams) and warnings; `ValidationResult` with typed stats. |
| `retrosheet/match.py` | Tiered Retrosheet → `game_pk` matching with greedy one-to-one assignment. A doubleheader's games are numbered by start time, not `game_pk` (the second game has the smaller id in about half of them). |
| `retrosheet/report.py` | `MatchingStats` and the matching report. |
| `retrosheet/pipeline.py` | Orchestrates download → parse → validate → match → report; `--from-warehouse` re-matches the stored `bronze.retro_games` when the raw game logs are gone. Its files replace the bronze tables whole, so it refuses a `--seasons` list that lacks a season `bronze.retro_games` holds, and writes them only after validation. |
| `retrosheet/events.py` | Event files → play-by-play, substitutions, starting lineups and weather in `bronze.retro_*`. Replaces the tables whole: a run that lacks a stored season, or has no event files for a requested one, loads nothing and exits 1. |
| `retrosheet/verify_crosswalk.py` | Independent round-trip audit of `silver.game_crosswalk` against `bronze.retro_games` and `silver.games`. |

### Odds (`src/odds/`)

| Module | Purpose |
|---|---|
| `odds_join.py` | Validates and flattens the SBR moneyline feed, removes the vig, flags price pairs that are not a real two-sided price (`open_invalid` / `close_invalid`: placeholders such as BetMGM's -10000/-10000 opens, a side recorded as 0, implied probabilities summing outside 1.00–1.10; raw odds kept), drops "closing" lines captured after first pitch (open-to-close move > 0.15 in no-vig probability), and takes the median of the `close_usable` books only — a valid close with a valid open to check it against — so flagged prices never reach the consensus or the backtest; and matches games on park-local date + franchise codes, telling a doubleheader's games apart by start time (one feed game per MLB game). The feed's doubleheaders were repaired on 2026-09-25: the vendored scraper keyed games by team pair, so game 2 overwrote game 1; it now keys by SBR `gameId`, and the original feed is kept as `mlb-odds-scraper/my_data.pre-doubleheader-fix.json`. Writes the six SBR tables in silver and gold (`silver.odds_book_lines`, `gold.odds_by_game`, and the run-line and total pairs). Legacy since 2026-10-12: it no longer writes `platinum.game_odds`; the SBR version of that table, with `open_home_prob_novig` (the median no-vig opening price), is `archive.platinum_game_odds`. |
| `odds_api/pull.py` | Pulls historical odds from The Odds API on a 15-minute grid for every game day (`--markets h2h` or `spreads,totals`), to JSON Lines in `data/raw/odds_api/`. Spends credits; `--dry-run` prints the cost. Resumable, with a credit reserve and a bounded number of requests in flight. |
| `odds_api/props_pull.py` | Pulls historical pitcher prop odds (the six standard `pitcher_*` markets, no alternates) from the event-odds endpoint, one game per request, at the seven books of the other pulls. For every game in `gold.odds_api_close_by_game` it takes the snapshots 0 (the close: one second before the cutoff), 30, 60, 90, 120, 150 and 180 minutes before the game's cutoff, from the event its moneyline closed on; all closes are fetched first, then each earlier offset. Writes `data/raw/odds_api/pitcher_props_since_2024.jsonl`, one record per (event, offset) with the billed credits (`x-requests-last`); a 404 is recorded and not retried. At most 60 credits a request, about 3.1M for the full plan; `--dry-run` prints it, `--offsets` narrows it. Resumable, with a credit reserve. The 2024–2026 pull (2026-10-24) billed 2,990,720 credits: 51,744 requests, 10 not found. |
| `odds_api/props_load.py` | Loads the pitcher prop pull into `bronze.odds_api_pitcher_prop_snapshots` (one row per request: game, event, offset, cutoff, status, snapshot times, credits, snapshot JSON) and `silver.odds_api_pitcher_prop_prices` (one row per request, book, market and outcome: pitcher name as the feed gives it, side, line, American price). Every outcome is kept as listed: `line_copy` numbers a (pitcher, side, line) a book lists twice, and `paired` says whether the opposite side of that line is listed (Over-only ladders are not). Staging checks refuse a snapshot at or after the cutoff, one for another event, a duplicate key, a non-American price, or a side or line that does not fit the market. Pitchers are matched to MLB ids by `odds_api/props_players.py`. Replaces its tables whole, so it refuses a file that lacks a request the bronze table holds. |
| `odds_api/props_players.py` | Matches each (game, book pitcher name) in the prop prices to an MLBAM id, within the game it was offered for, so namesakes are told apart (the 2025 Mariners had two Luis Castillos). Pools in order: pitchers who threw in the game (`silver.pitches`); pitchers of either team that season (scratched starters, postseason games), a same-name tie there settled by starts (at least 5, strictly more); the same two pools with a loose match (same last name and first initial, as Zach/Zac; or first and last name swapped); then every pitcher that season (All-Star games). Names are compared without accents, punctuation, suffixes or middle initials, against the Statcast and Chadwick names. A name more than one pitcher fits is left without an id (`ambiguous`). Writes `silver.odds_api_pitcher_prop_players` with the method, the pitcher's team in the game and whether he started. On 2026-10-24 all 14,519 pairs matched; checked against the MLB Stats API (all 537 ids are pitchers; all 199 postseason and All-Star matches pitched in that game). |
| `odds_api/load.py` | Loads a pull file into `bronze.odds_api_*snapshots`, `silver.odds_api_*events` and the price tables (`silver.odds_api_h2h_prices`, `silver.odds_api_spread_total_prices`), with staging checks on keys, prices and lines. Replaces its tables whole, so it refuses a file that lacks a request the bronze table holds. |
| `odds_api/match.py` | Matches each Odds API event to a `game_pk` against the MLB schedule (teams as an unordered pair, start time, one event per scheduled instance) and gives it a role: primary, secondary, unplayed or unmatched. Writes `silver.odds_api_event_games`. |
| `odds_api/close.py` | Closing lines: each book's last price before the actual first pitch (`bronze.mlb_first_pitch`, from the MLB schedule) for the moneyline, run line and total, and a consensus per game (median for the moneyline; the most quoted line for the others). Guards: a first pitch more than 5 minutes before the scheduled time is not believed; a snapshot more than 30 minutes early is not a close; a book's live-format or invalid row falls back to its last valid one; outliers against the other books are left out. Writes the three `silver.odds_api_close_*` tables, `gold.odds_api_close_by_game`, and `platinum.game_odds` / `platinum.game_spread_total` (old columns, opening lines empty), after quality gates. Before the first replacement it archives the eight SBR odds tables unchanged in `archive`. |

### Gold feature builders

Each exposes `*_sql()` generators, `build_*` executors that record their build, a typed
quality report enforced as a gate, a benchmark where useful, and a CLI (`--check`, plus
`--rolling-only` / `--features-only` where a partial rebuild makes sense). They live in
three folders.

#### Pitch and swing graders (`src/pitch_metrics/`)

| Module | Tables | Notes |
|---|---|---|
| `season_stats.py` (`src/players/`) | `gold.batter_season_stats`, `gold.pitcher_season_stats` | Traditional season totals (runbook 12d1b) that the two cards show: runs, RBI, steals; wins, losses, saves, innings, strikeouts, ERA, WHIP. A walk finished by a reliever who came in at 2-0, 2-1, 3-0, 3-1 or 3-2 stays with the pitcher who left, as MLB scores it: with that rule 50,380 of the 50,386 starts of 2016-2026 match the box score endpoint (`bronze.mlb_boxscore`) on innings, hits, runs, earned runs, walks and strikeouts (the other six left before finishing a batter and the box score shows zeros for them) (checked 2026-12-22). Per-player runs, RBI and steals are MLB's own attribution, checked only as league totals. A runner who never batted that season has no row (9 of the runs of 2016-2026; no RBI, steals or caught stealing); the pitching totals add up to the play-by-play exactly. An ERA or WHIP qualifies from one inning per team game, not the card's batters-faced rule; a season total (runs, RBI, steals, wins, losses, saves, innings, strikeouts) counts for everyone who has it, its percentile ranked against the regulars. Known source differences (checked 2026-12-22 against the Retrosheet event files): one 2017 stolen base MLB codes as an advance on the play (Dozier), one mid-appearance out that official scoring gives the pitcher who left (2024, two pitchers' innings), and one hit scored differently (2022). |
| `batter_card.py` (`src/players/`) | `gold.batter_card` | The hitter percentile card (runbook 12d2), dashboard only. Batting statistics from pitches: Savant's thirteen and 27 statistics that can be added (runs, RBI, OPS, steals, slash line, wOBA, BABIP, home runs, barrels, expected on-base percentage without intentional walks or sacrifice flies, unestimated balls in play counted as they ended; expected batting average, slugging and isolated power leave out an at-bat ending on a ball in play without an estimate (2026: 0.45% of at-bats ending in play, 2016: 2.1%; changed 2026-11-29, since Savant's ranks fit that closer than counting no expected hit), maximum exit velocity, launch angle, batted-ball mix and pull/opposite shares of unbunted balls in play, swing, zone-swing and zone-contact rates, swing length). Batted-ball, spray, swing tendencies, launch angle and swing length are `neutral`: neither good nor bad, ranked higher for a higher value. (plate appearances count every ending event but truncated ones; average exit velocity leaves out bunts; a catcher's interference is never a batted ball, though Statcast files it as one (2026-11-29: Savant's pitch-type hard-hit rates match on all 9 rows of 2026 holding one only with it left out; it stays a swing and a plate appearance); bat speed and squared-up share use competitive swings: tracked, unbunted, outside the hitter's slowest tenth, or 60+ mph sent off at 90+ mph) plus Savant's run values, range, arm and speed. **Splits** (`gold.batter_card_splits`, `pitcher_hand` L/R): the same formulas on each hand's pitches (competitive swings are chosen over the whole season, so the hands add up to it), ranked against hitters qualified against that hand (2.1 plate appearances per team game times the league's share against the hand that season: about 90-100 vs LHP, 240-250 vs RHP; the project's rule). Run values, fielding and speed are not split; no outside source was available to check split values. On 2026 the values equal Savant's card for the hitter checked (all 20 default rows), and the project's batting ranks sit 1.1 percentile points from Savant's on average over the ranked statistics (that figure covers batting rows; maximum exit velocity is ranked against every hitter with a ball in play, as Savant ranks it). Two hitter statistics still miss 1.5 points and are outside that gate or averaged into it: outs above average, 8.4 (2.2 if ranked against every player on its board, not yet applied), and swing length, 3.5 (no pool tried does better than 3.3); both keep Savant's order (rank correlation 0.997 or more), so only their computed percentiles are off scale; added statistics Savant does not rank were not checked against Savant; their counting inputs were checked against the box scores (hits, strikeouts, walks and home runs equal every season's totals, at bats within 3). Where Savant gives no rank the percentile is the project's: against Savant's ranked players, or a qualifying pool (2.1 plate appearances per team game; 1,000 outs in the field, arm value within outfield/infield/catcher; a sprint-board listing). Those fielding rules are assumptions (the checked hitter's arm value ranks 68 against Savant's 66). |
| `pitcher_card.py` (`src/players/`) | `gold.pitcher_card`, `gold.pitcher_card_splits` | The pitchers' percentile card (runbook 12d3), dashboard only, built on the hitter card's row logic. Rates use the hitter card's formulas grouped by pitcher; fastball velocity, spin and extension are over four-seamers and sinkers and curve spin over curveballs and knuckle curves (checked: those sets track Savant's ranks closest); the pitch-family run values add every pitch's unrounded run value (`delta_pitcher_run_exp`) and round once for display, over the pitchers of Savant's arsenal board (changed 2026-11-29: adding that board's whole-run values per pitch type put 190 of 813 fastball, 125 of 803 breaking and 6 of 651 offspeed values of 2026 a run off the unrounded sum; the re-pulled pitches reproduce the board's per-type values on 3,727 of 3,738 rows; fastball FF/FA/SI/FC, breaking SL/ST/CU/KC/CS/SV, offspeed CH/FS/FO; a family never thrown reads `none thrown`). xERA is 4.30 + 30 x (xwOBA - 0.320), the pipeline's anchors, not Savant's formula. Qualified at 1.25 batters faced per team game (2026: exactly Savant's 339 ranked pitchers). Checked on 2026: the project's ranks sit 0.70 percentile points from Savant's on average, and one pitcher's ten Savant ranks match his row in the file. Ground-ball and extension percentiles, run-value percentiles and all split values have no outside check. The largest mean gap of any ranked statistic is under 1.5 points. |
| `pitch_usage.py` (`src/players/`) | `gold.pitcher_pitch_usage` | Pitch usage by batter side (runbook 12d4), dashboard only, laid out like the table on Baseball Savant's player page. Rules read off Savant for 2026: knuckle and slow curves count as curveballs; pitchouts and unidentified pitches count nowhere; a type is listed at 0.5% of the pitcher's pitches or more (inferred: types at 0.35% and 0.45% were absent, one at 0.52% shown); types are ordered by overall share; usage prints as a whole percent, `<1%` or `0%`; run values add the unrounded pitch values per side and round once. Checked: every cell of six player pages (152) matches; against the 2026 pitch-type file, pitches and usage shares match on all 3,738 rows, and the two sides' run values added together round to the file's value on 3,722 (largest gap 0.52 runs). Earlier seasons and the per-side split beyond those six pages have no outside check. |
| `pitch_plus.py` | `gold.pitcher_game_plus`, `gold.pitcher_rolling_plus_metrics` | Stuff+ (physics only: location-residual approach angles, fastball reference per batter side, seam-shifted wake = measured-vs-movement spin-axis deviation from 2020 plus spin efficiency; graded hand-neutral against a fixed same-/opposite-hand mix) and Location+ (location + count) from a two-stage outcome model: 5-class LightGBM plus `E[xwOBA | contact]`, priced by empirical run-value tables. Scaled within season. Frozen on seasons ≤ `lightgbm_params.GRADER_LAST_TRAINING_SEASON` (2021): training, run values and approach-angle residual means. |
| `tunnel_gate.py` | — (read-only) | Pitch-level gate for tunneling: nested LightGBM models on consecutive pitches of a plate appearance (current pitch → + sequencing → + tunnel geometry), trained ≤ 2021 and scored on later seasons by log loss with a date-block bootstrap, for whiff per swing, chase and CSW. `python -m src.pitch_metrics.tunnel_gate`. |
| `tunnel_plus_inputs.py` | — (read-only) | Inputs of the failed Tunnel+ screen (§9 item 57), 2017–2021: each pitch's early look (0.20 s after release, re-aimed at one target) against the pitcher's other types to the same batter side, from earlier games only: release gap, early gaps, confusability, surprise, plus three history counts. 2016 is left out (its trajectory fit starts at the release point, not at the 50 ft this module assumes). |
| `tunnel_plus.py` | — (read-only; writes `data/research/tunnel_plus_stage1/report.json`) | Tunnel+ stage-1 screen, run 2026-12-30 and failed (§9 item 57): a baseline outcome model (Stuff+ and Location+ inputs, previous pitch, history counts) and a shallow layer on its raw scores that adds only the tunnel inputs; pitcher folds with nested stacking; decided against the baseline and a shuffled placebo with pitcher-bootstrap intervals. |
| `pitch_tunnel.py` | `gold.pitch_tunnel_game`, `gold.pitch_tunnel_rolling` | Commit-point reconstruction of average pitch shapes; primary-fastball pairs scored by late break over release + commit separation. Anchor and best/worst-pair ties break deterministically. The 0–100 scale and percentiles are frozen on seasons ≤ 2021 (`GRADER_LAST_TRAINING_SEASON`). Reads the fit through `statcast/fit_reference` (2016 is stored at the release point; §9 item 55). |
| `swing_decision.py` | `gold.swing_decision_game`, `_rolling`, `_lineup` | Swing vs take run-value models; decision value = EV(chosen) − EV(alternative). The lineup aggregate is slot-weighted and NULL below 7 contributing hitters. Frozen on seasons ≤ 2021: training and the 100/+10 scale. |
| `swing_timing.py` | `gold.timing_windows`, `gold.batter_swing_game`, `gold.starter_pitch_mix`, `gold.team_timing`, `gold.lineup_swing_matchup` | Swing timing and contact, kept apart by what Statcast measures. **Rates** (`SWING_RATES`, each a count over a stated denominator, with its kind): fastball (four-seam and sinker) swing, whiff and hard-hit rates in three velocity bands (under 93, 93–96, 96+ mph; `SwingTimingSettings.velocity_bands`); whiff and hard-hit rates for six pitch families (the slider family holds Statcast's sweepers); pull and opposite-field shares (a timing *proxy*); two-strike whiff, zone contact, high-fastball whiff and 96+ chase rates; and bat tracking from 2023 (bat speed, fast-swing share, swing length, attack angle and direction, swing-path tilt, contact point overall and on 96+ fastballs, squared-up share), which is never filled in before it was measured. Each rate is rolled like the batter table's (season, last 15 and 30 games, career, empirical Bayes; every window ends at the previous game, by first pitch), shrunk toward the latest **earlier** season's league rate by its measured alpha = 0.5 point (`STABILIZATION_POINTS`). **Starter mix:** pitch-family and fastball-band shares over the starter's previous 10 starts, shrunk toward the previous season's league mix by 100 pitches. **Lineup table:** batting-order-weighted lineup averages (NULL below 7 hitters), each hitter's expected whiff rate against the opposing starter's mix, home minus away, and three per-slot columns. Models read its `MODEL_COLUMNS` through `load_game_features`. **Timing levels** (§9 item 22): a tracked swing is well timed when its contact point falls in the window where well-hit balls of its pitch class (hard, breaking, off-speed) and location (inside, middle, outside the batter's way) are met, fitted on 2023–2024 (`timing_windows_sql`); `good_timing_pct` is the share of such swings, and a hitter's (empirical Bayes) and a team's (last 15 games) share is placed in one of five levels (`TIMING_LEVELS`: poor, below average, average, good, great) by the previous season's 10th, 30th, 70th and 90th percentiles. The game table carries each team's level as five 0/1 flags and the share of each lineup at each level. Gates: no duplicate keys, no season or career value on a first game, shares in 0–1, no bat tracking or timing before 2023, starter mixes summing to 1, windows with a low edge below the high, levels 1–5, flags one-hot, level shares adding to 1, one row per game. Tested 2026-10-16 and 2026-10-17, not adopted (§9 items 21 and 22). |

#### Players, lineups and bullpens (`src/players/`)

| Module | Tables | Notes |
|---|---|---|
| `player_features.py` | `gold.batter_game_stats`, `gold.pitcher_game_stats`, `gold.bullpen_game_stats` | Season-to-date, recent, career and platoon form. `*_eb` columns shrink season rates toward the player's rate over earlier seasons, itself shrunk toward the season's league constants (`LEAGUE_SEASON_CONSTANTS`). Season cFIP. Starter `*_eb_stuff` columns move the prior mean by career Stuff+ (slopes fitted on seasons ≤ 2021); measured in the Elo model 2026-09-27 and not adopted (2022–25 confirmation +0.00003). Since 2026-10-11 every window is ordered by first-pitch time (`game_start`, then `game_pk`), so a doubleheader's games roll in the order they were played, and the batter table carries the rates of `src/players/batter_rates.py` (K%, BB%, barrel%, hard-hit%, exit velocity, sweet-spot%, pull-air%, chase%, Z-swing%, whiff%, swing%, xBA: `_r15`, `_r30`, `_career`, `_eb`). |
| `batter_rates.py` | — (SQL generators for `gold.batter_game_stats`) | The batter Statcast rates: each a per-game numerator and denominator (`BatterRate`), rolled over season, last 15/30 games and career, with an empirical-Bayes estimate shrunk toward a per-season league rate (`LEAGUE_BATTER_RATES`). Definitions follow `statcast_aggregates`; batted-ball counts use plate-appearance-ending pitches; shrinkage points are the measured alpha = 0.5 stabilization points. Documented in `file documentation/batter_rates_documentation.md`. **Plate appearances counted** (`COUNTED_PA`, 2026-11-29): a pitch with a wOBA denominator, or any strikeout, walk or hit batter. Savant sends some of those three without a denominator (2016-2025 in the 2026-11-29 pull: 1,478 strikeouts and 632 walks, 1.7-1.9% of 2016's); they count in PA, K, BB, HBP and at-bats here and in `strikeout_umpire_inputs`, while wOBA and xwOBA sums stay on the denominator, as Savant's published values do (checked on 2026). |
| `player_slots.py` | — (registry; generates names for `platinum.lineup_features`) | The player-level feature registry: `SLOT_FEATURES` (18 hitter features for each batting slot 1–9 and each side, 324 columns, from the batter, swing-decision and platoon sources) and `STARTER_FEATURES` (10 starter extensions, 30 columns). Every name, group and pivot is generated here. Documented in `file documentation/player_slots_documentation.md`. |
| `bullpen_availability.py` | `gold.pitcher_appearance`, `gold.reliever_rest_effect`, `gold.reliever_availability`, `gold.bullpen_availability` | The bullpen rebuilt reliever by reliever from the pitch data (the existing bullpen inputs are team averages). **On hand:** a pitcher who relieved for the team in the previous 14 calendar days (Eastern dates; earlier the same day in a doubleheader), is not the game's starter, and has not pitched for another team since. This finds 92.3% of relief appearances; a team has 10.2 relievers on hand on average. **Rest state:** pitches thrown yesterday or earlier today (none, 1–15, 16–25, 26–35, more) × whether he also pitched two days ago. **Availability:** how often relievers in a state pitch, relative to how often they usually do (their relief games over the team's games in the window), as a share of the rested state's figure, capped at 1; measured once on seasons ≤ 2021 and frozen like the graders: 1.00 rested, 0.81 rested but used two days ago, 0.64 / 0.22 after 1–15 pitches (without / with an outing two days ago), 0.46 / 0.13 after 16–25, 0.21 / 0.05 after 26–35, 0.03 / 0.01 after more. **Quality:** expected wOBA allowed over every earlier plate appearance of his career (the starters' xwOBA definition), shrunk toward the previous season's league wOBA by 150 plate appearances. **Weight:** batters he faced in relief in the window. Team columns: `bp_rested_share` (weighted availability; mean 0.75, SD 0.12), `bp_pitches_3d` (relief pitches in the previous three days), `bp_full_xwoba` (weighted quality of everyone on hand), `bp_avail_xwoba` (weighted again by availability), `bp_fatigue_xwoba` (available minus full). Models read home minus away (`*_diff`) through `load_game_features`; the table is not joined into `platinum.game_features`. Gates: no duplicate keys, every team-game present, no reliever whose counted work includes the game itself, no starter listed in his own game's bullpen, availabilities in 0–1, all ten rest states measured. `--report` prints the rest effect and the gates. Tested 2026-10-13, not adopted (§9 item 16). |
| `platoon_splits.py` | `gold.platoon_game_splits`, `gold.platoon_player_game`, `gold.platoon_game` | Same-hand and opposite-hand splits (added 2026-10-19; experiments only). **Hand, as of each game:** a hitter is a switch hitter when at least 10% and 20 of his earlier plate appearances came from each side, otherwise his more common side; a pitcher's is the hand he threw with more often; no earlier plate appearance, unknown (NULL). No full-sample `mode()`. **Split difference** `D` = expected wOBA vs opposite − vs same over his whole career before the game (a switch hitter's opposite is against right-handers); for a pitcher (allowed), positive = better against same-handed hitters. **Shrinkage** toward his hand group's league gap: `D_eb = (h·D + k·G)/(h + k)`, `h` the harmonic mean of the two split counts, `G` and `k` (`PLATOON_CONSTANTS`) fitted on 2016–2021 and frozen: gap .018 / .034 / .009 for right-, left- and switch hitters, .015 / .029 for right- and left-handed pitchers; `k` 15,541 / 1,760 / 491 and 763 / 440 (`k = 2·per-PA variance / covariance of consecutive-season splits`; `--fit` recomputes them). Right-handed hitters' split skill barely varies, so their splits stay at the league gap. **Groups** (margin 0.015 of xwOBA): hitters neutral / platoon / reverse, starters neutral / standard / reverse (with `better_vs` R or L). The split rates are the career level (shrunk with 150 PA toward the previous season's league wOBA) ± the shrunk split weighted by his own same/opposite shares. **Game columns** (each batting side against the opposing starter, `pl_*`, home minus away as `*_diff`): hitters with the platoon advantage (opposite hand or switch) and their share; the lineup's slot-weighted split rate against the starter, the starter's against tonight's nine and their sum minus the league rate; hitter group × advantage counts, the starter's group and group × same-hand share. Sums are exact decimals, so a rebuild is bit-identical at any thread count. Gates: one row per key, every game side present, no row counting its own game, nine hitters, counts adding to nine, shares in [0, 1], no 2020. Checked 2026-10-19 against an independent pandas recomputation of every row (0 differences beyond 1.3e-11; a planted-error copy was caught), a look-ahead test (games from 2023-07-01 scrambled: 0 earlier rows changed) and 18 mutants (16 caught; the 2 survivors cannot change a value). Tested and not adopted (§9 item 25). `python -m src.players.platoon_splits [--report] [--fit]`. |
| `platoon_corrected.py` | `gold.platoon_corrected_inputs` | Corrected versions of the platoon inputs V2 already reads (added 2026-10-19; experiments only), each under `pfix_<group>__<column>` and swapped in place of `<column>` by the `platoon_fix_*` suites. **hand:** `home/away_lineup_woba_vs_sp` and `net_matchup_woba` from the current `woba_vs_L_eb` / `woba_vs_R_eb` with the starter's as-of hand from `platoon_player_game` (unknown: the hitter's `woba_eb`). **offset_lineup:** the same columns from the hitter's `woba_eb` plus his shrunk career split (`+ p_same·split_eb` against an opposite-handed starter, `− p_opp·split_eb` against a same-handed one; a switch hitter's opposite split is the one against right-handers). **offset_starter:** `home/away_SP_xwoba_allowed_vs_L/R` and the two differences from `xwoba_allowed_eb` plus the starter's shrunk split by the same rule. **rates_lineup / rates_starter:** `platoon_player_game`'s `xwoba_opp_eb` / `xwoba_same_eb` directly (career level). Unknown hands fall back to the level (league prior for a hitter with no history; NULL for a rates starter). Gates: one row per game of `pitcher_game_stats`, no 2020, no NULL lineup or offset value, values in range. Checked 2026-10-19 against an independent pandas recomputation from `silver.pitches` (0 differences beyond rounding ties; 57 planted errors caught), the hand group reproducing the live `lineup_woba_vs_sp` wherever the as-of hand is known (7 rounding ties in 47,402 sides), a look-ahead test (pitches from 2024-07-01 deleted: 0 of 18,269 earlier rows changed) and 13 mutants (all caught). Tested and not adopted (§9 item 26). `python -m src.players.platoon_corrected [--report]`. |
| `defense.py` | `gold.catcher_framing_game`, `gold.fielding_responsibility`, `gold.fielder_defense_game`, `gold.defense_game` | Catcher framing and team defence (added 2026-10-19; experiments only). **Framing:** every taken pitch's called strike minus the umpire module's frozen expected-strike probability, minus the league's mean residual on earlier dates of the season (the umpire module's league adjustment), credited to `fielder_2`; a catcher's framing score is his recency-weighted residual per 100 taken pitches over earlier games, half-life 60 days, shrunk toward 0 by 500 pitches (`--tune` on 2017–2021: 11.344 against 11.402 at 180 days and 11.614 career-equal; slope 1.00). The short half-life means the score follows the pitching staff and the park's tracking as well as the catcher. Umpire and pitcher are not separated out. **Defence:** a ball in play is a non-home-run batted ball with xBA and a spray direction (sacrifices have no xBA); converted = neither hit nor error; outs above expected = converted − (1 − xBA), minus the frozen offset of its batted-ball type × 5° spray bin (the bin's ≤ 2021 mean minus its type's; without it third basemen ran −5.5 and centre fielders +4.9 per 100 chances), minus the league mean for its type on earlier dates (2,000 balls of the previous season's mean mixed in), minus its park's mean over every earlier game there, shrunk by a pseudo-count fitted on ≤ 2021 park-seasons (1,877 balls; Coors −3.2, Fenway −2.3 per 100 before adjustment). Parks are `parks.park_keys` (Retrosheet's; 2026 from the MLB venue). **Responsibility:** `hit_location` charges a ground-ball single to the outfielder who picked it up, so each position's share of the *outs* per type × bin (≤ 2021) splits every ball's chance and outs among positions 3–9 (the fielders on that pitch). A fielder's rating: recency-weighted outs above expected per 100 chances, half-life 365 days, 400 chances at 0 (287.773 against 288.388 career-equal / 100); the team's own: the same over every ball it fielded, 180 days, 2,000 balls. **Game columns** (per side, the team in the field; home minus away as `*_diff`): `def_framing_strikes` = starting catcher's score × 79.7 taken pitches per team-game / 100; `def_lineup_outs` = Σ over positions 3–9 of the starting fielder's rating × the position's chances per team-game / 100; `def_team_outs` = team score × 24.0 balls in play per team-game / 100 (league rates from ≤ 2021). **Games finished on a later day** (the 30 suspended-and-resumed games of `silver.finished_later`, §4) add nothing to any history, league or park adjustment, because Statcast files their resumed innings under the day they started; they still get their own pre-game values (added 2026-10-19 after the first build). Gates: one row per key, every game side present, no 2020, debuts score exactly 0 (catchers, fielders, teams), at most 10 sides without a catcher or seven fielders, shares summing to 1, no spray bin under 100 training outs, means and spreads in range. Checked 2026-10-19 against an independent pandas recomputation of every row of all four tables from `silver.pitches` (explicit sums over earlier games, its own late-finish rule and league adjustments; 0 differences beyond 6e-15, NULL patterns equal; its self-test caught all 21 planted errors and the tables built without the late-finish rule), the grader's per-game expected strikes equal `gold.umpire_game`'s, a look-ahead test (games from 2024-07-01 rewritten and their first-pitch rows deleted: 0 earlier rows changed) and 25 mutants (all caught). Inputs: the posted lineup's fielder at each position is Statcast's on the first pitch in 99.94–99.99% of sides (the rest are 49 swapped starters and 107 starters replaced before their team fielded, where Statcast's fielder plays the whole game; credit follows Statcast, the pre-game value follows the lineup), and lineup positions equal Retrosheet's in 349,776 of 349,776 starting fielders. Against Baseball Savant's leaderboards (2018, 2023, 2025): season framing strikes correlate 0.96–0.996 with framing runs (0.11–0.12 runs per strike), and fielders' outs above expected 0.50–0.60 with OAA (OAA uses positioning that is not public). Crediting each out to the fielder who made it instead of by share correlates worse (0.39–0.45), so shares stay. Season leaders match the public framing and OAA leaders (2018: Grandal, Mathis, Flowers; Bradley, Inciarte, Ahmed); year-to-year correlation 0.50 (catchers, 3,000+ taken pitches) and 0.62 (fielders, 150+ chances). `python -m src.players.defense [--report] [--tune]`. |
| `lineup_pipeline.py` | `silver.lineup_actual`, `platinum.lineup_features` | Clean nine-vs-nine starting lineups from the MLB Stats API (`bronze.mlb_lineups`, every season; `team_code` is the Retrosheet code, `retro_id` comes from the player crosswalk, and a pitcher batting from 2022 on — Ohtani's two-way starts — is the DH, as Retrosheet records it); lineup wOBA/xwOBA/shape, platoon projection against the opposing starter's hand, starter and bullpen blocks, `net_matchup_woba`. Its gate checks the lineups against Statcast: away leadoff = Statcast's first batter, and both Retrosheet's (through the game crosswalk, which weather and umpires still read) and the box score's starter = Statcast's first pitcher; home leadoff differences are reported only (a starter hurt fielding the top of the 1st never bats). Since 2026-10-11 `platinum.lineup_features` also carries the hitter-level columns of `src/players/player_slots.py` (each batting slot's own lag-1 values, `home_batter_3_xwoba_eb` and so on) and the starter extension (`home_SP_k_pct_eb`, `SP_k_pct_eb_diff`), with two gates: no join fan-out, and a pivot that carries every non-NULL hitter value. |

#### Game context (`src/features/`)

| Module | Tables | Notes |
|---|---|---|
| `team_strength.py` | `gold.team_strength` | Cross-season team strength per game, recorded before the game: a Marcel-style run-differential prior (previous three seasons weighted 5/4/3, regressed toward 0) blended with the season-to-date run differential, and FiveThirtyEight-style Elo (home +24 at the home team's own park, 0 at a neutral site, −24 at the visitor's park, from `bronze.mlb_schedule_info` venues: a home park has ≥ 10 scheduled home games that season; seven-inning games scale the gap by √(7/9); one-third reversion between seasons, margin-of-victory multiplier) with a starter adjustment from rolling Game Score v2. Parameters tuned on seasons ≤ 2021 (`--tune`). |
| `weather.py` | `gold.game_weather` | Game-time weather per game from Retrosheet (recorded at first pitch, wind direction already field-relative): temperature category (`dome`, `cold` < 55 °F, `cool` < 70, `mild` < 80, `warm` < 90, `hot`) and wind category (`dome`, `unknown` = a varying or calm wind per MLB's record, or `out`/`in`/`across` × `light` < 10 mph / `strong`). Also the model columns' definitions: 0/1 indicators (one dome indicator, under temperature), the matchup power gap (barrel-rate differences) and each indicator × the power gap and × Elo log-odds. Tested 2026-09-30, not adopted. |
| `umpire.py` | `gold.umpire_game`, `gold.starter_edge_share` | Plate-umpire tendency: a frozen LightGBM expected-strike model (location, zone height, hands, count; seasons ≤ 2021) gives each taken pitch's strike chance; residuals are measured against the league on earlier dates of the season (shrunk toward the previous season's mean), and an umpire's pre-game score is his recency-weighted residual per 100 taken pitches over earlier plate games (half-life 365 days), shrunk toward 0 by 1,200 taken pitches; both tuned on 2017–2021 (`--tune`), which made the scores calibrated (slope 1.02 in 2017–21, 1.03 in 2022–25, against 0.82 for the first career-equal version). Five categories on fixed thresholds (≥ +1.5 most pitcher-friendly, ≥ +0.5, ≥ −0.5 neutral, ≥ −1.5, below: most hitter-friendly). Starters' pre-game border share: career share of pitches in Savant's shadow region (67–133% of the zone half-size), shrunk toward the 2016–2021 league share (1,326 pitches). Model columns: 5 category indicators, the pitcher-friendly flag `umpire_pitcher_friendly_flag` (score ≥ +0.5), the score, the border-share gap and score × gap. Tested 2026-09-30, not adopted. |

### Feature frame and feature sets (`src/features/`)

| Module | Purpose |
|---|---|
| `data_pipeline.py` | `build_game_features(windows) -> FeatureArtifacts`: team games → lag-1 rolling team rates → rest/density, Pythagenpat, bullpen usage, starter Statcast, Stuff+, tunneling, starter-vs-lineup matchup, batting platoon matchup, lineup Swing Decision+, cross-season team strength (`gold.team_strength`), game-time weather categories and their interactions (`gold.game_weather`, `add_weather`), the plate umpire's tendency with the starters' border shares (`gold.umpire_game`, `gold.starter_edge_share`, `add_umpire`). Every block is joined as `home_*`/`away_*` + `*_diff`, and every merge is fan-out guarded (`MergeFanOutError`). Lazy notebook attributes `game_features`, `raw_games`, `team_games`. Window lengths come from `FeatureWindowSettings` (`DEFAULT_FEATURE_WINDOWS`): since 2026-10-18 a 20-game team window, a 5-start starter window, one 4-game bullpen-usage window and one 21-day schedule-density window (before: 45 games, 45 starts, 3/5/7 games and 1/7/10/14 days; §9 item 24); Pythagenpat keeps 45 games. |
| `feature_sets.py` | The curated `v1`/`v2` `FeatureSet`s built from named groups (window-aware; `v2` has no tunneling since 2026-09-27: the tunnel gate failed and dropping the 8 columns was neutral, +0.00002 Brier, CI ±0.0006), `prepare_model_frame` (`exclude_months`, default March–May; `is_win_home` label), the opt-in `TEAM_STRENGTH_COLUMNS` group (`include_team_strength`), the experiment suites' weather groups `WEATHER_GROUP_COLUMNS` (indicators, power, favorite) and umpire groups `UMPIRE_GROUP_COLUMNS` (categories, flag, border), in no default set and the leakage guard `require_pre_game_features` against `meta.feature_columns`. Since 2026-10-11 `LINEUP_BASE_COLUMNS` pins the 62 lineup columns of the V2 baseline and `lineup_feature_columns` refuses any other unreviewed numeric column, so a new column cannot enter the baseline by appearing in the table; the player groups (`PLAYER_GROUP_COLUMNS`) are opt-in and V2-only. `BULLPEN_GROUP_COLUMNS` (rest, roster, available) names the five `gold.bullpen_availability` differences; no default set includes them. They are opt-in through `build_feature_set(…, bullpen_groups=…)` with `prepare_model_frame(…, bullpen_features=load_game_features(connection))`, which joins them by `game_pk`. Since 2026-10-13 the model notebook's v2 mode switches all three groups on (`BULLPEN_GROUPS`), by the user's choice: the experiments did not adopt them (§9 item 16). It also switches on the player groups `starter_recent` and `starter_contact` (`PLAYER_GROUPS`, 9 columns). With the 2026-10-18 windows that is 150 inputs: the 136-input baseline (139 before the four schedule-density columns became one), 5 bullpen and 9 player columns. Set both to `()` for the baseline. |

### Modeling (`src/modeling/`)

| Module | Purpose |
|---|---|
| `searches.py` | The four searches `python -m sports_core.run_models` can run here (`SEARCHES`: `win`, `totals`, `spread`, `strikeouts`; added 2026-12-23): the games and inputs of each notebook, cut the same way (`cut_games`), and where the result is saved, so a notebook finds a search the command saved and the other way round. Saving `win`, `totals` or `spread` also saves the winner as a model, as the notebooks do. |
| `run_models.py` | `run_all_models → ModelSearchResult` (search → calibrate → Brier-weighted booster ensemble → shrinkage → selection-slice pick) on the shared `ModelSpec` registry (LDA, Logistic, XGBoost, LightGBM, CatBoost, RF, GBM, HGB, AdaBoost, MLP). The registry and the search are in `sports_core` since 2026-12-23 (`classifier_models`, `run_classifier_search`, `calibrate_prefit`); this file keeps the seed, the CPU cap and the 0.534 decision threshold. Also `walk_forward_validation`, per-game `walk_forward_predictions`, `season_table` (its season metrics), `build_calibrated_ensemble` with `default_ensemble_estimators(capacity)` (`stumps` = depth-1 trees, default since 2026-09-27; `shallow` and `deep` = earlier presets; `BoosterCapacity` sizes the regularised boosters). `season_folds`, `fold_slices` and `concat_folds` (2026-11-10) are the expanding-window folds and the fit/calibration split that the home-win, totals and spread walk-forwards share. |
| `calibration_metrics.py` | Reliability tables with counts and binomial SEs; Brier decomposition, ECE and MCE; `paired_brier_difference` (game-by-game comparison of two models on identical games, bootstrap by date, pre-registered adoption rule, and since 2026-11-17 `z_score`: the difference in standard errors read off the 95% interval, optionally inflated by a measured noise spread); `calibration_slope_intercept` (logistic calibration line); `mean_bins` (mean predicted and actual per decile, for totals, margins and strikeouts). |
| `elo_model.py` | **The primary home-win model** (since 2026-12-21; V2 stays as the comparison). Elo-anchored compact model: an L2 logistic regression (C = 0.01, chosen on 2017–2021) on Elo's log-odds plus thirteen pre-game differences (blended run differential, lineup wOBA/xwOBA and matchup, starters' shrunk xwOBA allowed, K−BB% and career Stuff+, innings, bullpen FIP, rest, and since 2026-10-19 tonight's fielders' outs above expected, `def_lineup_outs_diff` from `gold.defense_game`, §9 item 27). Walk-forward by season (fit on all months of earlier seasons), scored June–September; inputs from `platinum.game_features` are checked against the pre-game allowlist. `python -m src.modeling.elo_model` prints the evaluation; `--record` also records the June–September walk-forward in `meta.model_runs` and saves the model fitted on every season (the adopted run is `1a88558163184ba6a49776a137cb7b80`, the saved model `1abb9e9bad76488f8d6dc55f29a6f87d`, both since 2026-12-31; no holdout scores, since it trains on every season). `MarketPriorLogistic` uses the no-vig opening line as a fixed offset (tested 2026-09-27: does not beat the opening line alone; not adopted). |
| `market_verdict.py` | The pre-registered test of a home-win model against the closing line (fixed 2026-12-03, before any play-by-play model work): every decided game with an Odds API close in a season (`platinum.game_odds.close_home_prob_novig`), model Brier minus close Brier, a calendar-day paired bootstrap (10,000 resamples, seed 20261203), and the pass rule *upper 95% bound below zero*. A model must predict every game (`compare_to_close` refuses gaps, duplicates and probabilities of 0 or 1). `--development` scores 2024, which model choices that need the market may use freely; `--final` scores the sealed 2025–2026 (no Brier of any kind on them before then), needs a clean working tree and appends the result, commit and a hash of the predictions to `data/research/market_verdict_log.jsonl`. Starting point on 2024: Elo-anchored +0.00146 (interval +0.00013 to +0.00276), Elo alone +0.00266; V2 predicts June–September only, so it cannot take the test. |
| `model_experiments.py` | Pre-registered experiments with tracking: Pydantic `ExperimentSpec`/`ValidationProtocol`/`ExperimentResult`, the `compact` (Elo-anchored model variants), `v2` (booster presets, leaf sizes, all-months training) `market` (opening line alone / as a feature / as a prior, scored 2022–2025) and the feature-family suites (`FeatureFamily`: the same model with and without a block of optional columns) `weather_compact` / `weather_v2` (weather categories alone, + power interactions, + Elo interactions, + both) and `umpire_compact` / `umpire_v2` (umpire categories, the pitcher-friendly flag, border-pitcher terms, categories + border) catalogs, walk-forward scoring on June–September (choose on 2017–2021, confirm on 2022–2026 (`CONFIRMATION_LAST_SEASON`; the suites recorded before the 2026 season was ingested on 2026-10-09 were confirmed on 2022–2025), adoption rule in both), results in `meta.model_experiments`. `python -m src.modeling.model_experiments --suite compact|v2|market|weather_compact|weather_v2|umpire_compact|umpire_v2 [--only NAME …] [--record]`, `--history`. Suite `player_v2` (added 2026-10-11): ten pre-registered variants of the V2 ensemble that add batting-slot groups, the platoon matchup and the starter extension to the pinned baseline (`python -m src.modeling.model_experiments --suite player_v2`). Added 2026-10-19: the suites `platoon_compact` / `platoon_v2` (same/opposite-hand splits and platoon groups from `gold.platoon_game`, joined like the bullpen columns; §9 item 25). Also 2026-10-19: replacement families (`FeatureFamily.replaces`): a kept group's columns are copied over the model columns they replace (same name and position) and dropped, so the candidate sees the baseline's layout with new values; suites `platoon_fix_compact` / `platoon_fix_v2` (corrected platoon inputs from `gold.platoon_corrected_inputs`; §9 item 26). Added 2026-10-13: `ridge linear model` in the `v2` suite (a standardised ridge regression of the 0/1 label on the 139 inputs, strength chosen by leave-one-out inside each training fold, output kept inside 0.01–0.99; `--suite v2 --only "ridge linear model"`), and the suites `bullpen_compact` / `bullpen_v2` (bullpen rest, roster quality, available quality, and all three, added to the Elo-anchored model and to the V2 ensemble). The bullpen columns come from their own table: `with_bullpen_availability` joins them by `game_pk`, accepts only that table's model columns, and `v2_data` / `compact_data` keep every other extra column on the `meta.feature_columns` allowlist. Since 2026-11-10 the CLI reads the suite on a read-only connection and opens the warehouse for writing only to record the finished results, so a running suite no longer locks other processes out. Since 2026-11-17 each `ValidationProtocol` carries its `AdoptionRule` (stored in the row's `protocol` JSON): the seven Elo-anchored feature suites (`*_compact`, `ELO_ANCHORED_PROTOCOL`) use `ELO_ANCHORED_RULE`, a one-sided test at p < 0.10 in each period on z with the noise spreads the power calculator measured (1.0 and 1.03); `compact`, `market` and every V2 suite keep the pre-registered rule (§9 item 31). Added 2026-12-12: the suites `offset` / `offset_v2` (Elo's log-odds as a fixed offset, §9 item 46; 2017–2024 only). Since 2026-12-12 new suites use `SEALED_PROTOCOL` or `SEALED_ELO_ANCHORED_PROTOCOL` (confirm on 2022–2024; 2025–26 are never predicted). Also 2026-12-12: the Phase 3 suites `openers`, `club_debut_compact`, `rapm_compact` and `comps_compact` (`PLAYER_SUITES`; inputs computed in memory by the modules of §9 item 51). Added 2026-12-13: the ten Phase 5 bundle suites (`BUNDLE_SUITES`, `starter_splits_compact` … `people_compact`; §9 item 52), each the whole bundle against the Elo-anchored model, with as many noise columns as a placebo. `--selection-only` is the first gate (data stop at 2021, nothing can count as adopted), `--placebo` adds a noise column to the baseline, and every period also records the Murphy `reliability` and `resolution`. |
| `offset_models.py` | Models that start from Elo's log-odds as a fixed offset (2026-12-12, §9 item 46; neither adopted): `OffsetLogistic` (L2 on the other inputs only; the offset's coefficient fixed at 1, or fitted without penalty) and `OffsetBooster` (XGBoost, LightGBM or CatBoost boosting from the offset, which each library drops at prediction unless it is added back). `ResidualBooster` (§9 item 48) adds linear trees to a fitted logistic's log-odds. Run by the suites `offset` (against the Elo-anchored model) and `offset_v2` (against the V2 ensemble) of `model_experiments.py`, which confirm on 2022–2024 and cut the data there, so 2025 and 2026 are never predicted. |
| `refit_models.py` | Predictions that need more than one fit per test season (§9 item 48; experiments only): `refit_predictions` refits the Elo-anchored logistic inside each test season on every game dated before the predicted day, optionally with exponential weights counted in game dates; games finished on a later day never enter current-season training. `choose_by_earlier_seasons` takes, per test season, the candidate that predicted the earlier test seasons best. |
| `post_calibrators.py` | Beta calibration and inductive Venn–Abers for a fitted booster, on the walk-forward's calibration slice, in place of the sigmoid (§9 item 48; experiments only). |
| `rating_systems.py` | Team rating systems tried against Elo (§9 item 49; experiments only): pi-ratings, score-driven run ratings, time-weighted Poisson attack and defence (Dixon–Coles), segment Elo, score-driven starter ratings in a copy of the Elo pass, a Kalman margin rating, dynamic Bradley–Terry with starters, TrueSkill and dynamic model averaging. Each reads a game before updating on it; anything one game moves for other clubs updates once a day. |
| `rating_inputs.py` | The data behind `rating_systems.py` (Elo's game set plus inning scores and each starter's runs and batters), the settings tuned on 2001–2015 and frozen in `RATING_SETTINGS`, and `rating_table`: every rating's pre-game log-odds per game, computed through 2024 only. |
| `player_lines.py` | Per-player, per-game pitching and batting lines from the play-by-play, 2000 on (§9 item 51; experiments only): plate appearances, outs, outcomes and runs while on the mound (an inherited runner is charged to the reliever), and `sums_before`, a player's or club's totals over earlier days. |
| `opener_elo.py` | Openers in Elo's starter adjustment (§9 item 51; experiments only): a pre-game opener flag from the starter's earlier appearances, and three changes to the rolling Game Score run through the copy of the Elo pass in `rating_systems.py`. The engine is not touched. |
| `club_prior.py` | A club's runs per batter from its own debutants' first 100 batters, as a prior for starters under 15 career innings (§9 item 51; experiments only). |
| `rapm.py` | Player effects from game results (§9 item 51; experiments only): a ridge on tonight's nine and starter on each side, refit weekly on earlier games, for run margin and as a logistic over the Elo log-odds. Settings tuned on 2002–2015. |
| `comps.py` | Comparable-player projections for thin histories (§9 item 51; experiments only): the nearest earlier player-seasons' next year, against the league prior. |
| `bundles/` | The ten Phase 5 input bundles (§9 item 52; experiments only, none adopted): starter splits, talent and recent change, lineup use, hitter talent, matchup, bullpen, calendar, parks and people. One `table(connection, last_season)` per module, built in memory with days strictly before the game; `base.py` holds the as-of sums, `filters.py` the Kalman and score-driven ratings (settings from 2001–2015), `run_model.py` a Markov run model, `suites.py` the ten `*_compact` suites and their noise placebos. Each suite tests its bundle against the Elo-anchored model; a separate placebo variant adds as many noise columns instead. |
| `model_runs.py` | Saved model runs: `record_run` writes one walk-forward run in a single transaction to `meta.model_runs` (pooled Brier, log loss, AUC and accuracy; the configuration and environment as JSON; `input_hash`, a SHA-256 of the training matrix in row order; the git commit, with a digest of the uncommitted changes when the tree is dirty; the build of each data table read), `meta.model_run_seasons` (season-by-season folds) and `meta.model_run_predictions` (every out-of-sample probability by `game_pk`). Opt-in only: the model notebook's `RECORD_RUN` flag (off by default). Fitted models are saved by `model_store.py`; a run is reproduced from its commit, seed and `input_hash`. `python -m src.modeling.model_runs --history`. |
| `model_store.py` | Saved fitted models: `save_model(connection, FittedModel(estimator, feature_columns, medians), …)` writes the estimator with the feature columns in fit order and the training medians to `data/models/<artifact_id>.joblib` (gitignored) and indexes it in `meta.model_artifacts`: the file's SHA-256 and size, the library versions, the code version and data builds, the training seasons and rows, the base rate and the holdout scores (`holdout_metrics`: games, Brier, log loss, AUC and accuracy, the metrics a recorded run stores). `load_model` checks the SHA-256 and the library versions before unpickling (refuses a mismatch unless `allow_version_mismatch=True`); `home_win_probabilities` fills, orders and scores raw feature rows as the notebook does and raises on a missing column. Saved on every run of the model notebook (`SAVE_MODEL`, on by default). The adopted V2 model is pinned as `ADOPTED_V2_ARTIFACT_ID` (`2ee32ae4…`, the Gradient Boosting search winner, since 2026-12-31); the primary home-win model is `1abb9e9b…` (`elo_model.py` above), since 2026-12-31. `python -m src.modeling.model_store --list`. |
| `probability_objectives.py` | Brier-score training objectives: `BrierLogisticRegression`, the LightGBM custom objective and `BrierLightGBMClassifier` (tested 2026-09-27: no gain over log loss). |
| `backtest.py` | Season out-of-sample predictions and the value-bet backtest against the consensus closing line. Also the shared choose-then-bet backtest (added 2026-10-24), used by the spread and totals notebooks with their own betting rule (`BetsAtEdge`): `BetSetting` (band and minimum edge), `setting_grid` (`CHOICE_BANDS` × `CHOICE_EDGES`, fixed in advance), `grid_results`, `choose_setting` (best ROI among settings with at least `MIN_CHOICE_BETS` = 100 bets; none if nothing made money) and `choose_then_bet` (the setting chosen on season N−1, predicted by a model trained up to N−2, applied untouched to season N, predicted by a model refitted up to N−1). `TwoSidedMarket`, `in_market_band`, `settle_two_sided` and `two_sided_value_bets` (2026-11-10) are the settlement and value-bet rule of a market with two sides and a push; the totals, spread and strikeout backtests each name their columns in a `MARKET` constant and call them. |
| `reporting.py` | All console reports and plots: leaderboard, ROC/reliability curves, calibration, walk-forward, feature importance, backtest, window sweep. |
| `tune_windows.py` | Window sweep scored by walk-forward Brier on the prepared model frame and curated feature set. |

### Totals (`src/totals/`)

| Module | Purpose |
|---|---|
| `total_features.py` | The totals target and inputs: `load_total_inputs` (read-only: `platinum.game_features`, `platinum.lineup_features`, the bullpen tables, `gold.game_weather`, and a game history with each game's Retrosheet park and whether it is a regulation game: nine innings, and not suspended and finished on a later day, from `silver.finished_later`), `prepare_total_frame` (the V2 frame plus the level, bullpen and built columns and `total_runs`, regulation games only), the built lag-1 inputs (`league_runs_per_game`, `park_run_effects` (parks from `core/parks.park_keys`), `team_run_rates`, `known_roofs`, `environment_features`), `seasons_without_weather`, the groups (`levels`, `bullpen_levels`, `run_rates`, `environment`; `level_columns`, `build_total_feature_set`), `COMPACT_TOTAL_COLUMNS`, and the guard `require_pre_game_total_features`. |
| `total_models.py` | The totals models: the negative-binomial run distribution (`fit_dispersion`, `line_probabilities` with pushes on whole-number lines), `total_metrics` (MSE, RMSE, MAE, bias, Poisson deviance, log score), the wrappers (`RecalibratedMean`, `MeanEnsemble`, `ShrunkMean`, `TotalRunsModel`), `build_total_registry` and `run_total_models` (the totals twin of `run_all_models`, both on `sports_core` since 2026-12-23; the wrappers add the lowest mean, `MINIMUM_MEAN`), the booster blend's weights fitted on the calibration slice (so the selection slice only chooses), saved totals searches (`save_total_search` / `load_total_search`, files `searches/total_search_*.joblib`, reused only under the same `registry_fingerprint`: changing a search space or budget runs the search again), `walk_forward_totals` / `total_season_table` with the fixed preset `build_total_ensemble`, the compact baseline `build_compact_total_model`, and `paired_squared_error_difference`. |
| `total_backtest.py` | Over/under backtest: `out_of_sample_totals` (a season predicted from the seasons before it), `load_game_totals` (`platinum.game_spread_total`), `total_bettable_games` (outcome over/under/push and the model's chances at the closing line), `total_value_bets` / `total_value_bet_table` (edge over the vig-included implied probability with the push set aside, flat stake, pushes refunded), `bet_every_side_roi_pct`., and the choose-then-bet backtest with the over/under rule (`grid_results`, `choose_then_bet`: `src.modeling.backtest`'s, with `total_value_bets`; the band is on the over chance) |
| `total_reporting.py` | The totals notebook's reports: the leaderboard by holdout squared error (with each model's gain over the training mean on train and test, since a raw train−test gap mostly measures how variable the seasons are), predicted-vs-actual deciles, over/under calibration at 7.5/8.5/9.5, the comparison with the closing total, walk-forward, permutation importance and the backtest. |
| `store_common.py` (in `src/modeling/`) | What the home-win, totals, spread and strikeout stores and searches share (2026-11-10; the home-win stores since 2026-12-27): the saved-model stamp and file write (`serialize`, `artifact_stamp`, `write_artifact`), the checked load (`read_artifact`: checksum and library versions, naming the ones that changed), `filled_features`, the run stamp and one-transaction write (`check_run_inputs`, `run_stamp`, `write_run`), the saved-search mechanics (`search_file`, `write_search`, `read_search`) and the `--list`/`--history` command line (`store_cli`). Each store keeps its own tables, schemas, scores and public functions; registry fingerprints are unchanged, so earlier saved searches and models load as before. |
| `total_store.py` | Saved totals models (`save_total_model`, `load_total_model`, `expected_totals`; files in `data/models/totals/`, indexed in `meta.total_model_artifacts`) and recorded totals walk-forward runs (`record_total_run`: `meta.total_model_runs`, `meta.total_model_run_seasons`, `meta.total_model_run_predictions`). Separate from the home-win tables, which the dashboards read. CLI `--list`, `--history`. |

### Spreads (`src/spreads/`)

| Module | Purpose |
|---|---|
| `spread_features.py` | The margin target and inputs: `load_spread_inputs` (read-only: the totals' inputs from `total_features.load_total_inputs`, and the four Elo-anchored inputs the V2 frame lacks — `elo_logit`, `sp_k_minus_bb_diff`, `sp_stuff_plus_diff`, `def_lineup_outs_diff` — from `elo_model.load_compact_frame`), `prepare_spread_frame` (the model notebook's v2 frame with bullpen availability, plus the built columns and `home_margin`, regulation games only: the totals' rule), `v2_feature_columns` (the adopted V2 set: team strength, `starter_recent`/`starter_contact`, bullpen `rest`/`roster`/`available`), the groups (`v2`, `run_rates`: home − away runs scored and allowed per game from `total_features.team_run_rates`; `environment`: the totals' six), `COMPACT_SPREAD_COLUMNS` (= `elo_model.COMPACT_FEATURES`), and the guard `require_pre_game_spread_features` (refuses the score, the margin and every market column, `spread_close`/`spread_open` included). |
| `spread_models.py` | The spread models: the margin distribution `MarginDistribution` (an ordered logit in the expected margin over −10…10 without 0, free cut points; `fit_margin_distribution` by maximum likelihood with an exact gradient, `at_least`, `home_win`, `log_pmf`, `line_probabilities` with pushes on whole-number lines), `spread_metrics` (MSE, RMSE, MAE, bias, log score, home-win Brier), the wrappers (`RecalibratedMargin`, `MarginBlend`, `ShrunkMargin`, the shared classes under the names saved models use, and `SpreadModel`; no floor, a margin can be negative), the regressor registry (`sports_core.model_lists.margin_models`: Ridge, elastic net, the three boosters, Random Forest, histogram boosting and an MLP, all squared error) and `run_spread_models` (the twin of `run_total_models`), saved spread searches (`save_spread_search` / `load_spread_search`, files `searches/spread_search_*.joblib`, keyed by input hash and `registry_fingerprint`), `walk_forward_spreads` (games plus each season's distribution) / `spread_season_table` with the fixed preset `build_spread_ensemble` (ridge, alpha 10,000, and the three boosters as stumps), the compact baseline `build_compact_spread_model` (ridge, alpha 10,000; both alphas chosen on the 2017–2021 folds), and `paired_squared_error_difference`. |
| `spread_backtest.py` | Run-line backtest: `out_of_sample_spreads` (a season predicted from the seasons before it, with its distribution), `load_game_spreads` (`platinum.game_spread_total`), `spread_bettable_games` (outcome home/away/push and the model's chances at the closing run line), `spread_value_bets` / `spread_value_bet_table` (edge over the vig-included implied probability, flat stake, pushes refunded), `bet_every_side_roi_pct` (home, away, favourite or underdog), and the choose-then-bet backtest with the run-line rule (`grid_results`, `choose_then_bet`: `src.modeling.backtest`'s, with `spread_value_bets`). |
| `spread_reporting.py` | The spread notebook's reports: the leaderboard by holdout squared error (with each model's gain over the training mean, the home-win Brier and the distribution's slope), predicted-vs-actual deciles with a 95% noise band and each model's bias and slope (`calibration_metrics.mean_bins`, `margin_calibration`, `plot_margin_calibration`), cover calibration at home −1.5/−0.5/+1.5, the comparison with the closing run line, walk-forward and the backtest (permutation importance is `total_reporting`'s). |
| `spread_store.py` | Saved spread models (`save_spread_model`, `load_spread_model`, `expected_margins`; files in `data/models/spreads/`, indexed in `meta.spread_model_artifacts` with the distribution as JSON) and recorded spread walk-forward runs (`record_spread_run`: `meta.spread_model_runs`, `meta.spread_model_run_seasons` with each season's distribution, `meta.spread_model_run_predictions`). Separate from the home-win and totals tables. CLI `--list`, `--history`. |

### Strikeouts (`src/strikeouts/`)

| Module | Purpose |
|---|---|
| `strikeout_features.py` | The strikeout target and inputs, one row per starting pitcher per game: `load_strikeout_inputs` (read-only; pure SQL generators `start_lines_sql` — each start's box-score strikeouts, pitches and outs with Statcast's batters faced, swings, whiffs, called strikes, zone and chase counts, first pitches, two-strike batters and fastball speed — `team_hand_lines_sql`, `pitcher_side_lines_sql`, `appearances_sql`, `lineup_sql` and `lineup_batters_sql` over the posted lineup, `pitcher_tables_sql` over the lag-1 pitcher tables, `game_context_sql`), the built lag-1 inputs (`lagged_window_sums`, `pitcher_history_features` over the last 3/5/10 starts across seasons and the season, `days_since_last_start`, `relief_shares`, `team_starter_pitches`, `team_k_rates_by_hand`, `pitcher_side_rates`, `log5_strikeout_chance` / `lineup_log5`, `strikeout_environment` with the totals' park and league machinery applied to strikeouts per game), `prepare_strikeout_frame` (starts of regulation games, every month, first-pitch order), `SLOT_WEIGHTS` (plate appearances per game against the starter by batting slot, 2016–2021), the five groups (`build_strikeout_feature_set`), `COMPACT_STRIKEOUT_COLUMNS`, and the guard `require_pre_game_strikeout_features` (every input built here, read from a named lag-1 table, or from `platinum.game_features` on the allowlist; the start's own counts, the target and every market column refused). |
| `strikeout_arsenal.py` | The `arsenal` and `lineup_discipline` groups (added 2026-10-24): pure SQL `pitcher_arsenal_lines_sql` (per start: spin of the fastballs and breaking balls, the four-seamer's induced vertical break, the fastballs' run and the breaking balls' total break in inches, fastball and slower-pitch speeds, extension, contact on swings out of and in the zone, and per pitch family — `FAMILIES`: hard FF/SI/FC, breaking SL/ST/SV/CU/KC/CS, off-speed CH/FS/FO/SC — swings, whiffs, plate appearances ending, strikeouts and two-strike pitches) and `batter_discipline_lines_sql` (per hitter and game: located and in-zone pitches, swings, contact in and out of the zone, swings and whiffs by family); `ArsenalSettings.first_season_rates` (the league rates for 2016); `pitcher_arsenal_features` (last 10 starts across seasons; family rates shrunk by 40 plate appearances or 50 swings); `batter_discipline_rates` (last 120 games, shrunk by 200 pitches, 100 or 50 swings); `lineup_discipline` (slot-weighted, and `matchup_whiff`: the family whiff rates weighted by the starter's pitch mix). |
| `strikeout_windows.py` | What every strikeout builder shares: `lagged_window_sums` (the lag-1 window and all-history sums: shift before summing, so a row's own value never enters), `in_time_order`, `league_rates` (each rate over the previous season present, a fixed rate for the first), `ratio`, `shrunk`, `slot_weighted` with `SLOT_WEIGHTS`, `wall_clock`, and the SQL `STARTERS_SQL`, `lineup_sql` and `pitcher_hands_sql`. |
| `strikeout_pitch_inputs.py` | Builds `gold.strikeout_pitch_inputs` (runbook step 12a5), the `pitch_detail` group: the 20 pitch-level items of `data/research/reports/100 potential datapoints 2026-10-25.md` as 32 lag-1 columns per start. Pure SQL `start_lines_sql` (the starter's own pitches, numbered in order: arm angle, the Stuff+ spin-axis deviation from 2020, fastball release spread, the four-seam approach angle at the front of the plate on high pitches, early and late fastball speed, plate appearances and expected wOBA by time through the order, taken and called shadow-zone pitches as the umpire model draws the shadow, count leverage, run value, contact quality, pitch-type and location counts), `batter_lines_sql` and `team_alignment_sql`; `pitcher_features` (last 10 starts; the arm-angle change over 3 starts against the career; times through the order over 30), `batter_rates` (last 120 games), `lineup_features` (slot weights, the arm-slot and location matchups), `team_shift_rates` (last 20 games), `build_frame`, `materialize`, the gates (`quality_report`, `enforce`). The shadow bounds and the first measured spin-axis season are copied from `features/umpire.py` and `pitch_metrics/pitch_plus.py` (tested equal) so the table does not depend on those builders. |
| `strikeout_matchup_inputs.py` | Builds `gold.strikeout_matchup_inputs` (runbook step 12a6), the `matchup` group: research items 33 (lineup K% against the starter's fastball-speed band: under 92, 92–94, 94–96, 96 and up; his band from his last 5 games before tonight, rounded to 6 decimals first so a mean of exactly 94 does not fall below by float noise) and 34 (lineup K% against similar pitchers: k-means arsenal groups, 6 per throwing hand, on four-seam, sinker, cutter, slider, curve and off-speed shares with fastball speed, fitted on 2016–2021 pitcher-seasons of 500+ pitches and frozen like the graders; a pitcher's group in a game from his pitches this season and last, through that game for past opponents and before it for tonight's starter, 100+ pitches). SQL `pitcher_games_sql`, `plate_appearances_sql`, `starts_sql`; `profile_counts`, `profiles`, `fit_groups`, `assign_groups`, `velo_band`, `label_games`, `starter_matching`, `batter_rates` (last 120 games; overall K% shrunk to the previous season's league rate, each band and group to his own overall rate, 60 plate appearances each), `lineup_matchups` (slot weights), `build_frame`, `materialize`, the gates. Validated 2026-10-25: every value equals an independent loop recomputation from raw pitches (to 4e-13), a scramble of everything after July 2023 moves no earlier value, a start's own game moves its own values only through the frozen 2016–2021 fit (none with the fit held fixed). |
| `strikeout_umpire_inputs.py` | Builds `gold.strikeout_umpire_inputs` (runbook step 12a7), the `umpire` group: research item 89. `game_lines_sql` (per game, plate appearances as the batter table counts them, `batter_rates.COUNTED_PA`, strikeouts with the double play, unintentional walks, and the sum of each batter's pre-game `k_pct_eb` / `bb_pct_eb` from `gold.batter_game_stats`), `expected_counts` (the previous season's league rate for plate appearances without a batter rate), `umpire_rates` (his previous 100 plate games, lag-1, a game finished later keeping its slot and adding nothing; (K − expected) / (PA + 2,000), likewise walks, shrunk toward 0), `build_frame`, `materialize`, the gates. Pitchers are not controlled for (umpires rotate). Strikeouts run 1.3% above the batters' expected rates overall (league K% rose), so the mean is +0.002 rather than 0, the same for every umpire. |
| `strikeout_context_inputs.py` | Builds `gold.strikeout_context_inputs` (runbook step 12a8), the `game_context` and `hook` groups: research items 45/93, 47, 57, 64 and 92. `starts_sql` (box-score starters with their team), `games_sql` (the park's time zone from the MLB schedule, Retrosheet's day/night flag, and whether pitchers bat: a position-1 slot in **both** lineups, since under the two-way player rule Shohei Ohtani's 2021 starts put one in his own lineup only), `team_starts_sql` (each team's starter per game from `gold.pitcher_appearance`, with the finished-later mask); `local_start_hours` (Eastern wall-clock converted, not relabelled, to the park's zone), `game_context`, `team_hook` (previous 20 games, lag-1, a game finished later keeping its slot and adding nothing, at least 5 counted starts), `build_frame`, `materialize`, the gates. Night is a local first pitch from 17:00 (99.5% agreement with Retrosheet's day/night flag; the 110 disagreements are starts at 16:05-16:15), twilight 16:00-18:59. |
| `datapoint_common.py` | The shared contract of the datapoint families: `FamilySpec` (table, items, side and game columns), `side_names`, `pivot_sides` (team-game rows to `home_`/`away_`/`_diff`), `load_family_columns` (only model columns), `orient_for_start` (own/opponent for a starter), `ordered` (team-games in time order), and the build steps every family shares: `materialize_frame` and `run_family` (the command line). |
| `datapoint_registry.py` | The 100-datapoint list as data: `FAMILY_ITEMS` (46 items in eight families), `NOT_BUILT` (every other item with its reason), `UNBUILT` (registered, not built: 51, 72, 73, 94), `DONE_BEFORE`, and `PREREGISTERED`, the test matrix fixed before any family existed (5 models x 8 families, choose 2017-2021 / confirm 2022-2026). `load_specs` returns the built families. |
| `schedule_travel.py`, `game_setting.py`, `team_roles.py`, `park_ball.py`, `lineup_context.py`, `starter_extras.py`, `air_weather.py` | The seven built datapoint families (runbook 12f-12l), each a pure-SQL/pandas builder with settings, gates and a `SPEC`. Definitions are in each module's docstring. Every one was recomputed independently from raw tables by a validator that did not read the builder (0 mismatches), with planted errors caught, as-of rebuilds identical and mutation/unit tests. |
| `fetch_schedule_info.py`, `savant_leaderboards.py`, `iem_asos.py` | The three free downloads behind them (runbook 12c-12e), cached as raw files and loaded to bronze once. `savant_leaderboards.py` also fetches the six dashboard-only boards behind the percentile card (one `Board` spec each: address, seasons, columns, gates). |
| `datapoint_ablation.py` | The harness that scores a family on a model against the same model without it, with the project's paired test and adoption rule (`python -m src.modeling.datapoint_ablation --model M [--family F] [--items] [--everything] --out CSV`). Home-win models reuse `model_experiments` (the new family tables are in `FAMILY_TABLES`; `home_compact` is scored by `ELO_ANCHORED_RULE` since 2026-11-17); totals, spread and strikeouts follow their notebooks' calls. Since 2026-11-10 the tests are planned up front (`planned_tests`) and scored in `--workers` processes (default `BASEBALL_N_JOBS`; `--workers 1` runs them in one process), each worker loading the frame and fitting the baseline once; the scores do not depend on the worker count. |
| `parallel_runs.py` | `map_single_threaded(function, tasks, workers)`: independent fits in up to `BASEBALL_N_JOBS` freshly started processes, each with one model thread and one thread per maths library (`BASEBALL_N_JOBS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `MKL_NUM_THREADS` set to 1 for the workers), so the CPU cap holds; results come back in task order as they finish, and a worker that did not start single-threaded raises. Checked 2026-11-10: the totals, spread and strikeout walk-forwards are bit-identical with one thread and with four, and an 11-test totals ablation gave identical scores serially (2 min 21 s) and in four workers (1 min 41 s); a test takes about twice as long in a worker (23 s against 11.5 s), so the gain approaches 2× on long runs. Used by `datapoint_ablation.py`. |
| `power_calculator.py` | The power of the adoption test (2026-11-16): how small an effect each model's harness test can find. The model's own baseline, fitted on every row with the real outcomes, is taken as the truth; a hidden standard-normal `z` is planted (home-win log-odds + `beta·z`; a count's mean × `exp(beta·z − beta²/2)`; a margin's location + `beta·z` runs), with `beta` solved so that the **planted gain** (the oracle's Brier or squared-error gain over the best prediction without `z`, exact by Gauss-Hermite quadrature, averaged over the scored rows) equals a target. Each replicate draws outcomes from the planted truth, runs the model's real walk-forward without and with `planted_signal` (= `z`), and scores them as the harness does (`model_experiments.score_experiment` for the home-win models, `datapoint_ablation.compare` for the others); gain 0 plants pure noise (the false-positive rate). Common random numbers across gains; replicates in `parallel_runs` workers; results appended to `<out>/<model>_replicates.csv` (a rerun resumes), `<model>_summary.csv` (power per period and in both, measured difference, share recovered) and `<model>_truth.npz`. Optimistic in three ways (correctly specified baseline, planted column independent of every input, games independent), so its powers are upper bounds. Always scores the pre-registered rule, so resumed replicates stay comparable; other rules are re-derived from each row's difference and interval. Results in §9 item 31. |
| `gap_atlas.py` | Where the models lose to the market (2026-11-17, 200-ideas #3; read-only, builds no table): each model's out-of-sample prediction beside the SBR no-vig close of the same game (`archive`), split by pre-game situations (debut, returning and short-rest starters, openers from `gold.pitcher_game_stats`; month, after the trade deadline, doubleheader, day after night; Coors Field, dome, cold, hot, strong wind from `platinum.game_features`; big favourite, coin flip, model-market disagreement of 5% and 10%). Per situation: model and market Brier, the gap with a calendar-day bootstrap interval, the excess over every other game (own bootstrap), the lean (model minus market, turned to the side the situation is about; for totals the over) and the mean disagreement; situations or leans with fewer than 30 games are left out. Models: the Elo-anchored logistic fitted walk-forward here (every month), the adopted V2 run and the totals walk-forward run (`meta.*_run_predictions`; the over chance at the closing line from its negative binomial, given no push). `check_seasons` allows 2021 only: the market starts in 2021 and 2022–2026 are confirmation seasons. Results in §9 item 33. |
| `strikeout_usage.py` | The `usage` group of the strikeout model (added 2026-10-25, trimmed the same day to item 21, `USAGE_MODEL_COLUMNS` = `pitches_7d`, `pitches_14d`; the other 13 columns are still built and verified, for experiments): items 21–29 of `data/research/reports/100 potential datapoints 2026-10-25.md` (starter usage, workload and health) that the warehouse can build, as 15 columns per start, built in pandas when the frame is prepared (no table of its own). Reads every appearance from `gold.pitcher_appearance` (`usage_appearances_sql`: starts and relief, Statcast pitches and batters faced) and birth dates from `bronze.chadwick_register` (`birth_dates_sql`: text fields cast, a missing month or day taken as July 1, a player whose rows disagree left without a date). `recent_pitches` (pitches in the 7 and 14 days before the game, all appearances), `layoff_features` (days since his last appearance; starts since a gap of 30 days or more within the season, a proxy for the injured list, which the warehouse does not hold), `season_workload` (batters faced this season, against his most in an earlier season since 2016, last season's batters and its jump over his earlier high; missing where the season before is 2015 or 2020), `start_leash` (season-high pitches, the share of his last 10 starts of 100 or more pitches, rest minus the median of his last 10 in-season gaps, his team's share of starts under 50 pitches over its last 20), `bulk_relief_shares` (relief of 50 or more pitches in his last 10 appearances) and age on game day (and its square around 28). Three unbounded values are capped at fixed limits (`UsageSettings`): days since the last appearance at 60, rest against his usual at −10 to +30 and the season-to-high ratio at 2; uncapped, gaps of 300–2,400 days that the 2017 fold's model (trained on 2016 alone, with no 2015 to show an off-season) had never seen sent its GLM to predictions of hundreds of strikeouts. Items 24 (rehab starts), 31 (minor-league rates) and 32 (projections) need data the warehouse does not have; 30 is a totals idea. |
| `strikeout_models.py` | The strikeout models on the totals machinery (`total_models`: negative-binomial distribution, metrics, recalibration, blend, shrinkage, walk-forward): `build_strikeout_registry` (the totals' families with smaller budgets, `sports_core.model_lists.count_models`, which NBA's props also use), `run_strikeout_models`, saved strikeout searches (`save_strikeout_search` / `load_strikeout_search`, files `searches/strikeout_search_*.joblib`, keyed by input hash and the strikeout `registry_fingerprint`), the one-part preset `build_strikeout_ensemble`, used by the diagnostics (Poisson GLM alpha 0.001 and the three boosters at depth 3, chosen on the 2017–2021 folds), the compact `build_compact_strikeout_model` (Poisson GLM, alpha 3), `walk_forward_strikeouts` (scored with `total_models.total_season_table`), `paired_squared_error_difference`, and `group_ablation` (walk-forward with each input group left out and grown group by group; choosing folds fitted on a frame cut at 2021). |
| `strikeout_backtest.py` | Closing strikeout prop lines built from `silver.odds_api_pitcher_prop_prices` (`book_quotes_sql`, `priced_quotes`, `book_closes`, `consensus_closes`, `load_strikeout_closes`: each book's last valid quote within 30 minutes of the cutoff, its main line nearest even, the most-quoted line across books with median prices, names matched to MLBAM ids by `silver.odds_api_pitcher_prop_players`), `out_of_sample_strikeouts`, `strikeout_bettable_starts`, `strikeout_value_bets` / `strikeout_value_bet_table`, `bet_every_side_roi_pct`, and the choose-then-bet backtest (`grid_results`, `choose_then_bet`: `src.modeling.backtest`'s with `strikeout_value_bets`). |
| `strikeout_reporting.py` | The strikeout notebook's own reports (the leaderboard, calibration, market check, walk-forward and permutation importance are `total_reporting`'s): the prop lines used (3.5/4.5/5.5/6.5), `mean_calibration_table` (expected against actual strikeouts by decile, with z-scores) and its plot, the backtest and the group ablation. |
| `strikeout_store.py` | Saved strikeout models (`save_strikeout_model`, `load_strikeout_model`, `expected_strikeouts`; files in `data/models/strikeouts/`, indexed in `meta.strikeout_model_artifacts`) and recorded strikeout walk-forward runs (`record_strikeout_run`: `meta.strikeout_model_runs`, `meta.strikeout_model_run_seasons`, `meta.strikeout_model_run_predictions` keyed by run, game and pitcher). Separate from the home-win, totals and spread tables. CLI `--list`, `--history`. |
| `strikeout_bayes.py` | A Bayesian hierarchical strikeout model fitted with PyMC (added 2026-11-02; an experiment, nothing in the adopted model, the saved runs or the dashboards uses it): a negative-binomial regression on the twelve compact inputs with a pooled level for each pitcher and each opposing team (`BayesStrikeoutSettings`, `strikeout_bayes_model`, `fit_bayes_strikeouts`). The posterior is kept as `BayesMean`: its expected count is the mean over draws of `exp(mean + variance / 2)`, so a pitcher never fitted is drawn around zero and not under-predicted by the log link, and `line_probabilities` mixes the negative binomial of every kept draw. `BayesStrikeoutBuilder` is a `TotalBuilder` (it fits the fit and calibration slices together and keeps each fit's `FitDiagnostics`: r-hat, effective sample size, divergences, seconds); `walk_forward_bayes`, `walk_forward_offset` (the levels on top of another model's prediction), `season_comparison`, `paired_periods` and `over_brier` compare it with another walk-forward. `effect_form="walk"` and `season_noise` keep the variants that lost (see "Bayesian strikeout model"). Samples with nutpie, four chains, capped at `BASEBALL_N_JOBS`. Used by notebook section 11. |
| `strikeout_twopart.py` | The strikeout model as **batters faced times strikeouts per batter** (added 2026-11-03; **adopted 2026-12-21**): the two are uncorrelated (0.001), so the expected count is their product. `TwoPartBuilder` (a `TotalBuilder`) fits the batters-faced count with the totals recipe (`build_total_ensemble` on the `batters` column, `default_batters_estimators`), fits each rate member to strikeouts per batter weighted by batters faced (`fit_rate_member`, a Poisson fit with batters faced as the exposure; `default_rate_estimators`), recalibrates and blends the products (`ProductMean`) on the calibration slice and fits the negative-binomial size around the blend. The start's own batters faced is in the features (`twopart_inputs`) only as a target and a weight; the model reads just the numeric inputs, and a test scrambles it. `walk_forward_twopart`, `compact_estimators` (a GLM for each part on the twelve compact inputs). `out_of_sample_twopart` and `fit_twopart` serve the backtest, the betting dashboard and the saved model. Used by the notebook's sections 4, 6, 8 and 12. |

### Play-by-play winner model (`src/pbp_winner/`, added 2026-12-08)

A home-win model whose inputs come only from `bronze.mlb_pbp_*`. `silver.games` supplies the
schedule (teams, first-pitch time) and `silver.finished_later` the games that count in no history.
It stands apart from the V2 and Elo-anchored models: nothing else reads it.

| Module | Purpose |
|---|---|
| `features.py` | One row per game, built in temporary tables (a read-only connection will do). 13 inputs, home minus away: the project's Elo and run-differential prior fed with play-by-play scores and starter lines; batting wOBA (fixed weights), strikeout and walk rates over the last 162 team games and wOBA over the last 15; the starter's career wOBA allowed and K−BB rate, batters per start (last 10) and days of rest; the bullpen's wOBA and K−BB rate and its batters faced in the last 3 days. Thin samples are shrunk toward fixed league values. `UpcomingGame` adds an unplayed game. |
| `model.py` | Season-by-season walk-forward of five candidates (three logistic strengths, boosted stumps, a small neural network) against the training home-win rate and Elo alone. The model is chosen by Brier on 2017–2021 and reported on 2022–2024; **2025–2026 are neither scored nor trained on**. Saves the winner (`meta.model_artifacts`, `models/` beside the warehouse) and predicts one unplayed game. |

**Result (2026-12-08):** L2 logistic regression, `C = 0.01`.

| Brier | Selection 2017–2021 (9,719 games) | Confirmation 2022–2024 (7,289 games) |
|---|---|---|
| Chosen model | 0.24088 | 0.24132 |
| Elo alone | 0.24041 | 0.24203 |
| Training home-win rate | 0.24888 | 0.24942 |
| Neural network | 0.24475 | 0.24237 |

On 2022–2024: accuracy 57.9%, ROC AUC 0.604, log loss 0.6755, calibration slope 0.93. Against Elo
alone it is −0.00071 Brier (95% −0.00144 to +0.00003, better in 3 of 3 seasons) there, but worse on
the selection seasons, so most of the signal is team strength. The Elo settings were tuned on
2017–2021, which flatters Elo and the model alike in those seasons.

**Modern AI models tested and not adopted (2026-12-09).** On the frozen 2016–2024 frame, under
a rule written before any result (one-sided test at 0.10 against the logistic on 2017–2021; only a
passer is scored on 2022–2024):

| Model | Brier 2017–2021 | Minus the logistic (95%) |
|---|---|---|
| Logistic (current) | 0.24088 | |
| TabICL v2, pretrained tabular foundation model, 13 inputs | 0.24149 | +0.00061 (+0.00012 to +0.00109) |
| TabICL v2, 24 inputs (each side's own values) | 0.24139 | +0.00051 (−0.00007 to +0.00112) |
| TabM, deep tabular ensemble | 0.24196 | +0.00108 (+0.00041 to +0.00173) |

All three were worse in 4 of 4 seasons, so 2022–2024 was not scored for them. Their predictions
correlate 0.96–0.97 with the logistic's, and even refitting their calibration on the scored games
(a flattering diagnostic) left them behind (0.24118–0.24143), which is consistent with the inputs,
not the model, being the limit. TabM ran at the library's default size, untuned, and stopped after
1–5 epochs (it overfits almost at once here), so this does not rule out a smaller one. Scripts and outputs are in `data/research/pbp_winner_sota_2026-12-09/`; they run in
a separate environment (`~/venvs/sota`), and `requirements.txt` is unchanged.

**Raw-play transformer tested and not adopted (2026-12-09, user chose it as "another model").**
It reads each side's last 192 team plate appearances, last 96 reliever plate appearances and the
starter's last 160 (event, inning, outs, runners, batter and pitcher hand, run batted in, days
ago; no player identities and no score), instead of the 13 summaries. Sequences passed the
leakage checks (corrupting every later game moved 0 of 843 million earlier values; truncated and
independently recomputed sequences matched; two planted leaks were caught), and a planted-signal
control reached 0.98 AUC, so a loss is not a broken model. Rule and design were written before
training (`PREREGISTRATION.md`), 27,874 parameters, three seeds averaged, CPU:

| Variant | Brier 2017–2021 | Minus the logistic (95%) | Better seasons |
|---|---|---|---|
| Logistic (current) | 0.24088 | | |
| Transformer on top of the logistic's log-odds | 0.24095 | +0.00006 (−0.00012 to +0.00025) | 1/4 |
| Transformer alone | 0.24626 | +0.00538 (+0.00388 to +0.00692) | 0/4 |

Neither passed, so 2022–2024 was not scored. Alone, it is far below Elo (AUC 0.556 against
0.603 for Elo and 0.602 for the logistic on the same 9,719 games). Too few games to learn from raw
plays what 13 summaries give is the likely reason (training sets were 2,427 to 9,717 games; size was
not varied, so this is untested). Scripts and
outputs are in `data/research/pbp_winner_transformer_2026-12-09/`. Retested with 2000–2015
history below; it still did not hold.

**Every model retested from 2000 (2026-12-09 to 2026-12-11, user asked), not adopted.** Same
models and settings, only the first training season moved from 2016 to 2000 (58,300 labelled
games; frame stops at 2024, 2025–2026 still sealed). The 13 inputs and the raw-play sequences were
rebuilt from 2000 and both passed the leakage checks again (12 cutoffs, 2001–2021; 0 earlier values
moved; truncated and recomputed games matched; planted leaks caught). Each scored season is one
fold trained on every earlier season. Rule and design were written first (`PREREGISTRATION.md`),
reference = the current logistic trained from 2016, single best passer scored once on 2022–2024:

| Trained from 2000 | Brier 2017–2021 | Minus current (95%) | Better seasons | Rule |
|---|---|---|---|---|
| Transformer on the logistic | 0.24001 | −0.00087 (−0.00146 to −0.00033) | 4/4 | PASS, best |
| Logistic C=1 / 0.1 / 0.01 | 0.24006 | −0.00083 to −0.00082 | 4/4 | PASS |
| TabICL, 24 inputs | 0.24006 | −0.00082 | 3/4 | PASS |
| TabICL, 13 inputs | 0.24014 | −0.00075 | 3/4 | PASS |
| Elo alone | 0.24036 | −0.00052 | 2/4 | fail |
| Neural network / boosted stumps / TabM | 0.24055–0.24073 | −0.00033 to −0.00016 | 2–3/4 | fail |
| Transformer alone | 0.24493 | +0.00404 | 0/4 | fail |

On 2022–2024 (7,289 games) the transformer on the logistic scored 0.24142 against 0.24132 for the
current model: +0.00010 (−0.00022 to +0.00042), better in 1/3 seasons (2022 +0.00033, 2023 +0.00011,
2024 −0.00014), so it fails and the pre-registered rule stops there. Its lead over the plain
logistic from 2000 on 2017–2021 was 0.00005, noise, and several of its seeds stopped at 0 epochs
(that fit is the logistic itself): the 2017–2021 gain came from the extra seasons, not the model.
At the user's request (2026-12-11) a second look scored the current logistic (C=0.01) trained from 2000, chosen in writing before scoring: 0.24140, +0.00008 (−0.00023 to +0.00039), better in 1/3 seasons (2022 +0.00024, 2023 +0.00010, 2024 −0.00010), also a fail. Training from 2000 does not improve this model on 2022–2024. TabICL's
pre-registered fallback was not needed (the 24-input run ended silently once, then finished with
8 estimators at a 33 GB peak). Scripts, decisions and outputs are in
`data/research/pbp_winner_history_2026-12-09/`.

**Leakage.** Every window ends at the previous game, ordered by `silver.games.game_date` then
`game_pk`. The one fact read from the predicted game is who threw first
(`features.starters_sql`). Checked on the real tables (scripts and output in
`data/research/pbp_winner_2026-12-08/`): corrupting every result from eight first-pitch cutoffs
moved none of 1,223,885 earlier values; 100 games predicted from data truncated at their first
pitch reproduced the backtest exactly; an independent pass over the games reproduced the eleven
starter, batting and bullpen inputs for all 24,295; and four planted errors were all caught.

**Limits.** The derived starter differs from the box score on 5 of 48,590 sides, all where the
box-score starter has no plate appearance; in one of them (game 746755) he left during the first
batter with no substitution event, so his replacement is used. Posted lineups, injuries, parks and
weather are not inputs. Histories start in 2016.

**A rerun today trains from 2000** (noted 2026-12-13): neither `features.py` nor `labelled_games`
filters by first season, and the 2000–2015 history installed on 2026-12-09 is now in
`silver.games` and the play-by-play. A rerun therefore does not reproduce the table above, which
was computed on histories from 2016; the retest from 2000 above is the closer guide.

### Lineup optimizer (`src/lineup_optimizer/`, added 2026-12-31)

**The command `order` gives the best batting order of nine hitters you choose, against one starter.** Choosing the nine is
not built.

```bash
$PY -m src.lineup_optimizer order --hitters "Name 1" ... "Name 9" --starter "Name" --side away
# optional: --park "Fenway Park" (left out: an average park), --date 2026-09-15 (left out: today)
```

It takes names (accents and case ignored) or MLB ids, and stops with the choices when a name is unknown or shared. It uses
only games before the date, from the five years before it, and needs about half a minute. It prints each hitter's estimate
against that starter, the expected runs, and the gain over the order entered and over a wOBA sort. A hitter or starter
without a plate appearance in those years is refused. Runs are for nine innings, also for the home team. The gains it
prints are too high: on real games about 60% of the gain over the team's order showed up (25% to 100% fits; §9 item 62). `src/notebooks/LineupOptimizer.ipynb` runs the same command and shows the backtest. Plan: `data/research/reports/Lineup optimizer plan 2026-12-31.md`. Read-only on the warehouse; no table is
written and no other model reads it.

| Module | Purpose |
|---|---|
| `inputs.py` | Every plate appearance from `bronze.mlb_pbp_plays` with its seven-way outcome (out, strikeout, walk or hit batter, 1B, 2B, 3B, HR) and the five yes/no steps behind it: free base, strikeout, homer, hit, extra bases. Leaves out intentional walks, catcher interference, sacrifice bunts and pitchers batting (career batters faced above career plate appearances). |
| `hitter_model.py` | One hierarchical logistic regression per step: season, hand matchup, home, age, hitter, pitcher, each one's own hand gap, park. `drift` gives players a level per season that walks from the last; `static` one level per window. The posterior is a Gaussian around the mode at frozen spreads (`fit_step`, `StepFit.draw`); `learn_spreads` finds the spreads' highest Laplace marginal posterior. |
| `learned_spreads.json` | The spreads and prior strengths learned on 2014–2016 and frozen. |
| `count_rates.py` | The two methods it is compared with: `existing` (the shrunk rates and log5 of `modeling/bundles`, with strikeouts added) and `simple` (a Beta distribution per step with fitted strength). |
| `pymc_check.py` | The `static` model sampled in full with PyMC, to check the fast method. |
| `evaluation.py` | Monthly walk-forward scores, the game-block bootstrap, and coverage of the predictive intervals. |
| `transitions.py` | What each outcome does to runners, outs and score, counted from innings 1–8 of `bronze.mlb_pbp_plays` and `mlb_pbp_runners` (`plays_sql`), so steals, double plays and errors are included. Also, by base-out state, the chance of a managed plate appearance (intentional walk, sacrifice bunt, interference) and of the inning ending on the bases; the starter's chance of leaving by batters faced; and the fitted shifts. |
| `engine.py` | The exact calculation over (batter number, inning, outs and bases, starter or bullpen): `expected_runs`, and `run_distribution` for the chance of each run total. |
| `simulator.py` | The same game played at random, written apart from the engine and used only to check it. |
| `learned_shifts.json` | How the hitter model's chances move by base-out state and time through the order, from its errors in 2017–2021. |
| `engine_checks.py` | Engine against simulator, run expectancy by state and nine-inning totals on held-out seasons; `lineup_chances` turns nine hitters and a starter into the engine's input. |
| `solvers.py` | `OrderScorer` (the engine's answer for many orders of the same nine, about 0.3 ms each), `find_order` (swap any two hitters while it helps, from the quality sort, a rule of thumb and eight random orders), `every_order` (all 362,880) and `best_on_average` over posterior draws. |
| `recovery.py` | The recovery study: invented worlds with known talent, orders picked from refitted estimates and scored with the truth. |
| `recommend.py` | The `order` command: names to ids, nine model rows, the mean of 4,000 posterior draws of their chances (`StepFit.draw_odds` solves for just those rows), `find_order`, and the text. |
| `backtest.py` | Orders picked before real games against the teams' orders, both scored by the same hitters' later games. |
| `shrinkage.py` | A trial correction: pulls each hitter's estimate toward his lineup's average. Used by `backtest.py`, not by `order` (§9 item 62). |
| `__main__.py` | Commands `order`, `spreads`, `pymc`, `score`, `coverage`, `shifts`, `engine`, `recovery`, `backtest`. |

**Leakage.** A month is predicted from days before its first day; games finished later are in no history; the spreads
come from 2014–2016, before every scored season. The engine's rules for a season come from
the three seasons before it. Results, limits and rules: §9 items 58 to 61.

### Analysis (`src/analysis/`)

| Module | Purpose |
|---|---|
| `stat_stability.py` | Analysis only (read-only, never feeds the model). A registry (`STATS`, `available_stats()`) of every stat in the warehouse, each the mean of a per-event value: Statcast measurements per pitch / batted ball / swing, derived rates (K%, BB%, wOBA, xwOBA, wOBAcon, barrel%, whiff%, chase%, CSW%…) per-game grades (Stuff+, Location+, tunnel scores, Swing Decision+) and the bat-tracking timing shares (`good_timing_pct`, `early_timing_pct`, `late_timing_pct`: a tracked swing's contact point inside, in front of or behind its `swing_timing` window; `StatDefinition.join_sql` joins the windows computed from `silver.pitches`, so they need no `gold.timing_windows`). `stabilization` (Cronbach's alpha and Spearman–Brown split-half vs sample size over player-seasons) with `stabilization_point`; `predictive_power` (Pearson r with a Fisher-z interval between a stat over a player's first K games and a target over the next N games, or season → next season); `season_to_season` (a full season vs the next, each stat needing a full season in its own unit, `season_minimum_events`: 300 PA, 1,500 pitches, 200 batted balls, 20 starts); `STAT_DEFINITIONS` (a plain-English definition of each stat, shown on hover in the dashboard; a test fails if a registered stat lacks one). `plot_stabilization_grid` draws one small panel per stat (`columns`, default 5, tight layout; alpha solid, split-half dotted, red reference lines, one shared legend), readable for all 65 batter stats at once. `plot_prediction_grid` does the same for predictive power: one panel per stat (or per sample-size `bin`), correlation with its 95% interval shaded, optional `series` lines, a shared y-axis and legend. Both grids share one layout (`_grid_layout` / `_finish_grid`) and are only as wide as their panels when there are fewer than `columns`. Beyond 8 series, lines cycle dotted then dash-dot (`series_style`) so every stat stays distinct. `unregistered_pitch_columns` flags new Statcast columns. Events and games are ordered by start time (doubleheader `game_pk`s often run backwards). Validated 2026-10-01: the reliability, pairing and correlation maths match an independent implementation to machine precision, and the stat definitions match Baseball Savant's 2024 leaderboards within rounding for AVG/OBP/SLG/BABIP/K%/BB%/xwOBAcon, exit velocity and launch angle (bunts excluded), barrel%/hard-hit%, batted-ball types and the swing/zone/chase/whiff/contact rates (Savant's swing set). wOBA, wOBAcon and xwOBA use season weights (`WOBA_WEIGHTS`, recovered from Savant's 2016–2025 leaderboards; median gap to Savant's wOBA 0.0004–0.0006 since 2021, against 0.007–0.017 for Statcast's fixed per-pitch `woba_value`). Eight of the percentile cards' rates were added 2026-12-22 (xBA, xSLG, xISO and xOBP per chance, pull and opposite-field%, K-BB% for pitchers, squared-up%), 106 stats in all; their season means equal the cards' for every player-season, squared-up% against the card's test with no slowest-tenth cut. Known by-definition differences: squared-up% counts every tracked swing, bunts left out (the card drops each hitter's slowest tenth of the season, which would let later games choose the early swings); bat speed/swing length average all tracked swings; sweet-spot% half-counts the rounded 8° and 32°; first-pitch strike% is ~0.1 pt from Savant. CLI `--list`, `--stabilize`. |
| `win_explainer.py` | Analysis only (read-only, never feeds the model, nothing stored). Why a team won: `load_pieces` splits every game's run margin into the 24 `PIECES` (strikeouts, walks, contact quality and results on contact for hitters and for pitching, each against the starter and the bullpen; sequencing; baserunning; the last at-bat rule; untracked runs) and `check_identity` enforces that they sum to the official margin. `winner_perspective`, `top_reasons(values, count)` and `format_game` explain one game; `importance` gives each piece's share of the margin. `history_features` builds lag-1 histories of the pieces (a screen, not a feature build), and `walk_forward_ridge`, `out_of_sample_r2`, `paired_gain`, `margin_share`, `margin_share_gain` and `surprise_shares` measure what a set of pre-game inputs anticipates. `python -m src.analysis.win_explainer --game GAME_PK [--top N]`, `--summary`. See "Win explainer". |
| `xera_anchors.py` | Analysis only (nothing written to the warehouse; added 2026-10-18). Each season's own anchors for reading `teamSP_sc_xera` as an ERA: league wOBA and full xwOBA (`lg_xwoba`, the xERA anchor, on Statcast's fixed-weight scale, from `silver.pitches`), league ERA (`lg_era`, from the MLB Stats API team pitching totals) and runs per wOBA point two ways (linear weights from `delta_run_exp`, about 27; the within-season team fit, about 30 pooled). The feature pipeline keeps its fixed anchors (`data_pipeline.XERA_LEAGUE_WOBA` and the two beside it), which the tree models and the home-minus-away differences do not notice. `python -m src.analysis.xera_anchors [--output PATH]` prints the table and writes `data/research/xera_anchors.csv`. |
| `analytics_schemas.py` | Contracts of the analytics library (added 2026-11-16; read-only, builds no table): `MetricInfo`/`metric_table` (each metric's label, definition and `kind`: `official` = published definition checked against the publisher, `independent` = our calculation of a standard stat, `custom` = a project model such as Stuff+, never labelled official, `estimated`), `Qualification` (a minimum sample), `require_columns` / `MissingColumnsError` and the `Column` type alias. |
| `analytics_data.py` | The library's only warehouse reader: `PitchQuery` (batters, pitchers, seasons, validated column names) -> `pitch_query_sql` (pure; filters run inside DuckDB; ordered by first-pitch time, `game_pk`, at-bat, pitch; `plate_x/z` returned at the front of the plate in every season) -> `load_pitches` (`PITCHING_COLUMNS` adds scores, movement, release and trajectory; `whole_games=True` returns every pitch of the games a filter matches, which outs, runs and times through the order need), plus `load_player_names` (MLBAM id to name through `silver.player_xwalk`). |
| `metrics/pitch_flags.py` | `add_pitch_flags`: the one place the library defines a swing, whiff, chase, plate appearance, at-bat, hit, barrel, hard-hit, sweet spot and pull/centre/opposite field. It reuses `stat_stability`'s Savant swing/whiff sets and `WOBA_WEIGHTS`, so a rate equals the registry's rate on the same pitches. Flags are int32 (summing narrow integers wrapped around once: 113 + 20 walks gave -123 as int8). |
| `metrics/hitting.py`, `metrics/plate_discipline.py` | `group_counts(flagged, by)` sums the flags for any grouping (player, season, pitcher hand, pitch type, count, team, league); `hitting_rates` (AVG, OBP, SLG, OPS, ISO, BABIP, wOBA, runs created, K%, BB%, K/BB, HR%, XBH%, xBA, xSLG, xwOBA, xwOBACON, wOBACON, xwOBA - wOBA), `contact_rates` (hard-hit, barrel, sweet-spot, GB/LD/FB/PU), `exit_velocity_summary`, `pull_center_oppo`, `discipline_rates` (swing, Z-swing, chase, whiff, SwStr, contact, Z/O-contact, CSW, called strike, zone, first-pitch swing/strike, two-strike whiff), `compare_to_league`, and `HITTING_METRICS` / `DISCIPLINE_METRICS` labels. Counts first, rates second, so a career is the sum of seasons' counts. Checked 2026-11-16 against `stat_stability` for all 455 hitters with 100+ PA in 2024: 17 of 21 rates identical (AVG, SLG, OBP, K%, BB%, barrel%, hard-hit%, sweet-spot%, GB%, swing, Z-swing, chase, whiff, CSW, Z-contact, F-strike, xwOBACON). Differences by design: wOBA, xwOBA and wOBACON count the ~370 plate appearances a season whose `woba_denom` is NULL (max gap 0.006 at 38 PA), and BABIP uses the official (H - HR) / (AB - K - HR + SF) rather than the registry's per-ball form (max 0.0018). Not yet built: wRC+ / wRAA (needs a wOBA scale and park factors), the defence, baserunning, team, game and comparison modules, the examples notebook and animations (plan: `~/.claude/plans/`, round 1 phases 1-2). |
| `metrics/pitching.py` | Pitching from pitch data (added 2026-11-16). `add_pitching_context` (run it on whole games, `PitchQuery(whole_games=True)`, then filter to the pitchers) adds `outs` and `runs_allowed` from the out count and the batting team's score on the *next* pitch of the half inning (outs on the bases and runs on wild pitches count, credited to the pitcher of the pitch before; a half inning's last pitch takes the outs left to three and the larger of its own score and the team's score at the start of its next half inning, because Statcast sometimes posts an inning-ending run a half inning late; the play's own outs count only in a game's unfinished last half: a walk-off or a game ended before the 9th), `role` (SP = threw his side's first pitch), `times_through_order` (capped at 4), `pitch_in_game` / `pitch_count_bucket`, `runners`, `risp`, `pitching_home`. `pitching_rates`: IP, K%, BB%, K/BB, K/9, BB/9, HR/9, H/9, WHIP, RA9, LOB%, FIP (the project's per-season constants; **all walks, intentional too**, the convention behind them) and xFIP only when `league_hr_fb` is given (`league_hr_per_fly_ball(league_counts)`: 0.13-0.17 with Statcast's labels, not the 0.103 the starter features assume); `incomplete_games` (the 6 games whose posted score is tied at the last pitch: Statcast lacks their closing plate appearance); `game_log_volatility`. **Not built, and they say why when called:** ERA and xERA (earned runs are not in pitch data) and SIERA (coefficients and the sign rule of the squared net-ground-ball term not confirmed from a primary source). See "Analytics validation" below for the tie-out to raw data. |
| `metrics/pitch_shape.py`, `metrics/arsenal.py` | `add_pitch_shape` (induced vertical break from `pfx_z`, arm-side break from `api_break_x_arm`, drop with gravity, in inches; vertical and horizontal approach angle at the plate front from each pitch's own trajectory fit, the flight time test-equal to `pitch_trajectory.flight_time_sql`), `circular_mean_degrees` (spin axis), `release_consistency` (release-point standard deviations, small groups dropped); `arsenal_table(shaped, by, usage_within, minimum_pitches)`: per pitcher and pitch type (add `stand` for splits against lefties and righties) usage, velocity (average and max), spin, spin axis, movement, extension, release, approach angles, whiff, chase, CSW, zone, xwOBA / wOBA / SLG allowed, hard-hit, barrel, GB / FB / LD, and `runs_saved_per_100` (Statcast run value, pitcher side; not the project's Stuff+); `compare_arsenals` puts two or more pitchers side by side with differences. 2024 FF average approach angle -4.7 degrees; Skubal FF 96.9 mph / 16.3 in induced break. |
| `metrics/batted_ball.py`, `metrics/location.py` | `classify_batted_balls` keeps balls in play and adds `contact_quality` (Savant's six `launch_speed_angle` categories: weak, topped, under, flare_burner, solid_contact, barrel), `launch_angle_type` (below 10 / 10-25 / 25-50 / above 50 degrees), `ev_bucket`, `spray_angle`, pull/center/oppo and the landing spot in feet (`spray_x_ft`, `spray_y_ft`, `estimated_distance_ft`). **Spray feet are estimated**: 2.5 ft per Statcast pixel about home plate reproduces `hit_distance_sc` to a median 0.6% (2024 fly balls and line drives; home runs 0.9%). `contact_quality_table` (balls, share, hit and HR rate, mean xBA / xSLG / xwOBA per category and group), `ev_la_cells` and `attach_cell_rates` (empirical hit, HR and barrel rates per exit-velocity x launch-angle cell; descriptive of the frame passed in, so build them from earlier seasons before attaching to balls that are predicted), `location_grid` (any flag's rate per pitch or swing in plate cells; out-of-range pitches are left out, never clipped). Contact by pitch type, location or count is the same functions with that column in `by`. |
| `charts/` | Plotly figures from DataFrames, no warehouse access (added 2026-11-16). `theme.py` (colour-blind-safe palette, one colour per pitch type and contact category, `drop_unplottable` / `note_dropped`: a row with a missing coordinate is never drawn at zero, and the chart's footnote says how many were left out). `field.py`: `ParkDimensions` (five fence distances, left line to right line, validated 250-500 ft) with `GENERIC_PARK` (330/375/400/375/330, **not a real park**: no park dimensions are loaded yet, so a real fence needs a source that has been approved), the fence joined by monotone interpolation (a smooth sketch, not a survey), regulation infield (90 ft bases, mound 60.5 ft, 17-inch plate), `beyond_fence`, `is_fair`, `add_field`. `strike_zone.py`: Statcast's zone (0.83 ft half width, the batter's `sz_bot`/`sz_top`, thirds), catcher's or pitcher's view. `hitting.py`: `spray_chart`, `exit_velocity_launch_angle` (95 mph line, 8-32 degree band), `ev_la_heatmap`. `pitching.py`: `pitch_movement_chart`, `release_point_chart`, `pitch_location_chart`, `location_heatmap`, `usage_chart`. `statistical.py`: `rolling_chart`, `bar_chart`, `distribution_chart`, `regression_chart`. Looked at in the browser pane on Judge's and Skubal's 2024 seasons (Judge: 58 home runs, 88% of them beyond the generic fence; the rest are balls whose estimated landing spot is shorter than the generic 330-400 ft). |
| `metrics/rolling.py` | `rolling_rate`: rolling mean over the last N *events* (plate appearances, pitches ...) per player, `lag_one=True` ends each window at the previous event. Only rows whose event flag is 1 count; tested for per-player windows, skipped non-events and that changing current or later rows moves no earlier value. |
| `animations/pitch_reconstruction.py` | Pitch and at-bat animations (added 2026-11-16), from Statcast's **measured trajectory fit**: `pitch_path` evaluates the 9-parameter fit from the release point to the front of the plate (it starts at the raw release point to 1e-13 ft and ends within 0.0025 ft, median, of Statcast's plate location in 2017, 2021, 2024 and 2026; it is not video and is not extended past the plate); a pitch without the fit raises `MissingTrajectoryError`, no path is invented. `animate_pitches` flies one or several pitches on a common clock (a single pitch, a pitcher comparison, a tunneling pair) in a side view and the catcher's view with the batter's own strike zone; `animate_at_bat` shows a plate appearance pitch by pitch (count, pitch, result, numbered locations of earlier pitches, the plate appearance's outcome). Both have Play, Pause, Restart, speed buttons (real time, 0.25x, 0.1x) and a slider (frames; one step per pitch for an at-bat). `pitch_label`, `outcome_label`. Not built: batted-ball flight, player-tracking and swing animations (tracking is not public; batted-ball flight would be an estimate). Checked by `docs/validation/analytics/val_j.py` and `tests/test_analytics_animations.py`. |
| `notebooks/use-functions.ipynb` | One runnable example of every public function, chart and animation of the analytics library (section 14 lists what is not available). Parameters cell: `SEASON`, `BATTER`, `PITCHER`, `OTHER_PITCHER`. Runs in about 10 seconds on the live warehouse and is saved with its outputs (interactive Plotly figures, about 4.7 MB). `tests/test_use_functions_notebook.py` fails when a public function, class or chart of the analytics modules is missing from it, or when a saved cell errored. It asks for the kernel `baseball-model` (the framework Python 3.12: `$PY -m ipykernel install --user --name baseball-model`), not the generic `python3`, which on this machine points at another project's virtual environment; its first cell stops with that fix if the kernel lacks duckdb. To rebuild the saved outputs: `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=baseball-model src/notebooks/use-functions.ipynb`. |
| `docs/validation/analytics/` | **Analytics validation (2026-11-16)**: seven runnable scripts that tie the library to the raw data (`PYTHONPATH=. $PY docs/validation/analytics/val_a_b.py` and so on; each prints PASS/FAIL, takes 1-4 minutes, needs the warehouse; `val_common.compare` outer-joins library and raw on the key and compares every cell; `known_residuals.json` freezes the traced residuals, so a new mismatch, or a traced one disappearing, fails a check; `WRITE_KNOWN=1` rewrites it). **A** `silver.pitches` equals `bronze.statcast_pitches` for the spine's games in every column, both directions; the loader returns all 7,448,687 pitches, in first-pitch/game/at-bat/pitch order with no duplicate keys, with `plate_x/z` equal to the raw values before 2026. **B** 408,066 cells: 46 count columns (pitches, swings, whiffs, zone and chase counts, PA, AB, hits by type, walks, HBP, SF, K, wOBA PAs, balls in play by type, hard-hit, barrels, sweet spot, total bases) per batter-season, 2016-2026, recomputed in plain SQL from the raw table: 0 mismatches. **C** team-game batting against two sources independent of Statcast: Retrosheet (604,632 cells, 2016-2026 with 2020 since 2026-12-27; the sides of the 33 games played in the other club's park are lined up by club) and the MLB box score (352,702 cells, 2016-2026): hits, doubles, triples, home runs, walks, strikeouts, HBP, SF, SH all equal in every game; the residue is 117 + 12 cells, all traced: Retrosheet's catcher-interference plate appearances that Statcast has no pitch row for (about 90 team-games: a batter awarded first before any pitch), interference by the pitcher or first baseman that Statcast labels `field_error` (12 team-games, AB +1, two of them the 2026 shift violations; the box score agrees with Retrosheet), 2 games whose last play was reversed on review and is missing from Statcast, 1 hit and 1 HBP where Retrosheet disagrees with the box score or Statcast has a NULL `events` (the HBP: the pitch is `hit_by_pitch` but its PA outcome is empty). **D** team and starter pitching against the box score (every game 2016-2026): hits, walks, strikeouts and home runs allowed equal in all 50,386 team-games; outs equal in 50,368, runs allowed in 50,381 (the 5 left are the games whose last plate appearance Statcast lacks, tied on the scoreboard); the 18 outs residuals are 5 of those plus 13 walk-off or called final plays where the batter was safe on an error, so the play's outs cannot be read from the pitch row; the starter is the box score's starter in all 50,386 team-games, his pitch count (without automatic balls and strikes) equal in all 50,386 and strikes in all but 5 (+1), his hits, home runs and strikeouts equal, walks differ in 36 starts, **all** of them walks completed by a reliever on the starter's count (official scoring charges the departing starter), and outs differ by +1 in 16 starts (the starter's last out belongs to a plate appearance Statcast lacks: checked on 447076, where `at_bat_number` 49 does not exist); the starter's runs never exceed the box score's (the rest are inherited runners). **E** constants: league wOBA is within 0.0032 of league OBP in every season; the project FIP constants equal the constants re-derived from Retrosheet's league earned runs, putouts, HR, walks, HBP and strikeouts within 0.011 (2016-2025), and the library's league FIP is within 0.011 of Retrosheet's league ERA; league xFIP equals league FIP when HR/FB comes from the same labels. **F** approach angles equal those from a numerically solved flight time to 2e-14 degrees; the trajectory reproduces the stored plate location to a median 0.0025 ft. **G** rolling windows equal a brute-force loop and an independent raw-SQL window query, and scrambling all later plate appearances leaves every earlier lagged value unchanged. **H** the checkers catch planted errors: one extra home run is reported as exactly 1 cell; 8 mutants of constants and event sets (hard-hit 94 mph, barrel code, sacrifice flies, automatic balls, sweet-spot edge, triples, strikeout double plays, no runs) are all caught; the one survivor (a double play worth one out in `OUTS_BY_EVENT`) is an equivalent mutant, because that table only prices an unfinished final play. **I** the location grid equals raw binning, every spray-chart point equals a raw ball at 2.5 ft per pixel, and the arsenal pitch counts equal raw. Found and fixed by this validation: outs and runs were wrong in 104 + 11 team-games (inning-ending plays with a runner out, walk-offs, runs posted a half inning late), FIP used unintentional walks against constants derived with all walks, and xFIP used a HR/FB rate from another source. **Limits that remain:** the Statcast data itself lacks about 100 plate appearances in 7.2 million pitches (catcher interference before a pitch, reversed final plays, 6 games' closing plate appearances, about 15 pitches that end a plate appearance with a NULL `events`); wOBA PAs here include the ~370 a season whose `woba_denom` is NULL; landing spots are estimates (median 0.9% long, 93.6% of 2024 home runs within 3%, 96.0% within 5%). |

### Saving runs and fitted models

The model notebook (`BaseballModel.ipynb`) keeps two things. The fitted model is saved on every run; the walk-forward
run is recorded only when asked.

**Walk-forward runs** (`model_runs.py`; the `RECORD_RUN` flag in the walk-forward cell).
`record_run` writes one row to `meta.model_runs` (pooled Brier, log loss, AUC, and accuracy
at the project's 0.534 decision threshold, `run_models.DECISION_THRESHOLD`),
one row per test season to `meta.model_run_seasons` and one row per game to
`meta.model_run_predictions`, in one transaction. Each run also records:

- `input_hash`: SHA-256 of the training matrix (the column names, then every row in time
  order);
- `code_version`: the git commit, or `commit+digest` when the tree has uncommitted changes
  (the digest covers the diff and the contents of untracked files), with `dirty` set;
- `data_versions`: the row count, build time and code fingerprint of
  `platinum.game_features`, `platinum.lineup_features` and `platinum.game_odds`;
- `config` and `environment`: the feature columns, the booster hyper-parameters, and the
  library versions.

**Fitted models** (`model_store.py`; the `SAVE_MODEL` flag in the "Saving the fitted model"
cell, on by default: every model run saves its winner). `save_model` writes the search winner to `data/models/<artifact_id>.joblib` and
indexes it in `meta.model_artifacts`, with the same code, data and environment fields and:

- `sha256` and `size_bytes` of the file;
- `feature_columns`, the order the estimator was fitted on;
- `training_seasons`, `training_rows` and `base_rate`;
- its holdout scores, the same metrics a recorded run stores: `test_games`, `test_brier`,
  `test_log_loss`, `test_roc_auc` and `test_accuracy` (at the 0.534 decision threshold).
  The notebook computes them with `holdout_metrics(y_test, probabilities)` and passes them
  to `save_model(…, holdout=…)`. The games differ from a walk-forward run's, so a saved
  model's scores and a recorded run's are not a comparison.

A saved model is a `FittedModel`: the estimator, its feature columns and the training
medians. The notebook fills missing values with those medians and then with zeros before it
scores. `home_win_probabilities` does the same, selects the columns in order, and raises if
a column is missing.

```python
from src.modeling import model_store
from src.warehouse.warehouse import connect

with connect(read_only=True) as connection:
    saved = model_store.load_model(connection, artifact_id)
probabilities = model_store.home_win_probabilities(saved.fitted, raw_feature_rows)
```

`load_model` checks before it unpickles anything. It refuses a file that is missing or whose
SHA-256 differs from the index, and a file built with different library versions, unless
`allow_version_mismatch=True` is passed. Use that flag only after checking that the holdout
Brier still matches the recorded one.

Cautions:

- joblib files are pickles, and loading one runs code. Load only files this project wrote.
  The checksum guards against corruption and accidental edits. It does not guard against
  someone who can rewrite both the file and its index row.
- `data/models/` is gitignored, like the warehouse. The index lives in the warehouse, so keep
  a model file and its row together.
- The saved winner is the notebook's own fit, not a refit. The notebook holds out the last 40%
  of the games (`test_size=0.4`). Its estimator is fit on the first 60% of the training games in
  time order, which is about the first 36% of all games (2016 to early September 2019). The next 12% of
  games calibrate it, and the next 12% set its shrinkage. `training_rows` in the index (10,167)
  counts the whole training split, not the rows the estimator saw. The adopted model
  `2ee32ae4` (since 2026-12-31) uses this split, as did `ee84493d`, `cf0b3270`, `66d5244a`, `72b06e32` and `59a0a315`
  before it; the one before those, `8dbfb0bb`, was saved from
  a 75/25 split (12,035 training rows, a 4,012-game holdout). A model for live use needs a
  separate fit on all seasons.

`python -m src.modeling.model_runs --history` lists the runs and `python -m src.modeling.model_store --list`
lists the saved models, newest first.

### Model-input predictive power dashboard

`dashboards/feature_power_dashboard.html` is a standalone page, separate from the stat-stability
explorer. It reads the V2 win model's inputs (150 columns, the model notebook's v2 mode with its
bullpen and player groups; the build stops if the pinned model's inputs differ) and shows how each one relates to
the outcome, how consistently it reads a team, and how the saved model uses it.

**What the page shows.**

- **Association with home wins.** Every input against the home-win label across all 16,945
  model games (the saved model's search used only 10,167 of them): Pearson r with a 95% Fisher-z
  interval, which assumes independent games (a bootstrap over game days gives the same width); AUC, where below 0.5
  means the input points the other way; and r season by season with a count of seasons that
  agree on the sign. A table of redundant pairs (the 40 most correlated of 55 with |r| ≥ 0.8)
  flags any exact duplicate (none since the 2026-10-18 windows; §9 item 12).
- **Definitions on hover.** Every input name (and every team series) shows a plain-English
  definition on hover or keyboard focus: the statistic, its window, and the side it describes.
  They come from `STEM_DEFINITIONS` in the build script, and the build stops if an input has
  none. One input is not home minus away: `sp_matchup_xwOBA_diff` is the away starter's value
  minus the home starter's.
- **Reliability (team view).** Block reliability: the correlation between a team's first n
  games and its next n, for n = 5, 10, 15, 20, 30, 40 and 50. Split-half with Spearman–Brown,
  and season-to-season correlation with its interval. These are this page's own definitions;
  the stat-stability explorer's split-half uses odd and even events.
- **Prediction (team view).** Correlations forward in time, not tests of a fitted model: a team's
  first K model games from June 1 (K = 10, 20, 30) against its win rate over the next 40 games,
  and a team's season mean against its win rate the following season (a scatter of the 240
  team-season pairs). The page gives a baseline: a team's own win rate this season predicts its
  next season's at r 0.537, the benchmark each input should beat. The next-season table also
  flags carried-over series and lower-is-better sign conventions.
- **Drift and missing data.** Each season's mean as a z-score against the spread of individual
  games, and the missing share by season. Home win rate by season.
- **The model.** The saved model's card (training window, holdout games, Brier, log loss, AUC
  and accuracy, versions, checksum);
  the calibration of the recorded walk-forward run; its Brier by season; permutation importance
  on the saved model's holdout; the experiment registry (selection and confirmation Brier
  differences, and whether each was adopted); the run registry; and a table of every saved
  model with the same holdout metrics. The card, calibration and permutation panels describe the model in use, pinned by
  id: `model_runs.ADOPTED_V2_RUN_ID` (run `bcaec8f1`, "v2 walk-forward", Brier 0.24142 on 15,295
  games) and `model_store.ADOPTED_V2_ARTIFACT_ID` (model `2ee32ae4`, "v2 Gradient Boosting
  (model search winner)", holdout Brier 0.24359), both since 2026-12-31, recorded from commit
  `01db81c` on the warehouse rebuilt with the 2016 pitch-fit fix (§9 items 55 and 56). Against the
  run before it (`e1185219`, 0.24141, model `ee84493d`, CatBoost, holdout 0.24365) on the same
  games, the Brier differs by +0.00002 (95% -0.00007 to +0.00010): no measurable change. The
  Elo-anchored model is the primary home-win model (run `1a885581`); these panels still describe V2. Runs and models saved from experiments
  that were not adopted appear in the registries and never replace those panels. The page is a snapshot: rebuild it
  after recording an experiment, a run or a model.

**Definitions.**

- *Team view.* Each team's own side of every game. A home-minus-away difference is flipped
  for the away team; a home input and its away partner become one "own side" series; an Elo
  probability becomes the team's own win probability. 88 differences, 30 own-side series,
  `net_matchup_woba` and `elo_prob_home` make the 120 series.
- *Team-season.* A team's games in the model frame: June through the end of the regular season
  (October is about 1% of them), about 107 games (never fewer than 100). "Season" in this dashboard means those games, not the whole regular
  season, because the model frame drops March–May.
- *Next season* uses consecutive seasons only. 2020 was a 60-game season, under the 100-game
  floor, so it has no team-season and no pair; its games count in the game view. Numbers quoted
  from runs before 2026-12-16 did not include 2020 at all.
- *Permutation importance* shuffles one input's values across the holdout (the last 40% of the
  model frame in time order, as the pinned model `2ee32ae4` was split; 6,778 games; the build
  script's `TEST_SHARE` must match the split of whichever model is pinned) and records the Brier increase, averaged
  over ten shuffles, with the spread across shuffles. That spread is not a confidence interval.
  `elo_prob_home` leads at 0.0011 Brier (shuffle SD 0.0004); every other effect is about 0.0002
  or less. The shuffle standard error ignores holdout sampling: a
  bootstrap over holdout days put three of the four most extreme inputs within noise of zero
  (measured on the earlier XGBoost build),
  so the panel shows that no single input apart from `elo_prob_home` matters much, not which
  inputs hurt. The holdout Brier must reproduce the recorded
  one, or the build stops.

**Caveats the page states.**

- Rolling inputs overlap from game to game, so block reliability and split-half overstate how
  independent the games are. Read them as how steadily an input tracks a team.
- Correlations are univariate. A strong input can add nothing beyond the others, and the
  permutation ranking shares credit between correlated inputs.
- The calibration and Brier-by-season panels describe the recorded walk-forward run (the V2
  ensemble, 15,295 out-of-sample games), not the saved Gradient Boosting model, which the
  permutation panel uses.
- Team-season pairs are few (225 to 240 for next season, 270 to 300 for next games,
  depending on the series and window), so intervals are wide.
- Against the win-rate baseline (r 0.537), the strongest series add a little: partial r given
  this season's win rate is about 0.22–0.26 for `pyth_winpct_diff`, the Elo and strength series
  and `bp_kbb_pct_diff`, and 0.08 for `teamwOBA_rolling_avg_diff` (0.05 with the 45-game window).
- Game-view intervals assume independent games. A bootstrap over game days gives the same
  width (checked for `elo_prob_home` and `teamOBP_rolling_avg_diff`); clustering by team-season
  was not tested. The season-to-season spread of r (SD about 0.04–0.05 for those two, median 0.03
  across all inputs) is the better guide.
- The prior and Elo series (`prior_rd_pg_diff`, `strength_rd_pg_diff`, `elo_pre_diff`,
  `own:elo_prob_home`) carry state across seasons. They are marked *carried over*, and they are
  left off the default reliability chart because their reliability reflects how the state is
  built.
- The Elo starter adjustment (`sp_adj_diff`) measures a starter against his own team's rolling
  Game Score, so its team-season mean runs against team quality (−0.57 with the same season's win
  rate, −0.32 with the next) and its game-level r with home wins is 0.02. That is the design, not
  a defect. Tested 2026-10-10 on Elo-alone Brier (June–September, chosen on 2017–2021, confirmed
  on 2022–2025), neither fix passed the adoption rule: starting an unknown starter at his team's
  score (−0.00006, then +0.00007) and measuring starters against the league average (−0.00019,
  then −0.00005, both intervals spanning zero). Dropping the adjustment is worse in both periods
  (+0.00050 and +0.00082, intervals above zero), so it stays as it is. It is marked *carried
  over*.
- Permutation importance is noisy. Most inputs sit within noise of zero, and the top-ranked input
  changed with the number of shuffles between earlier builds (ten here, three in the first). Read the ranking as
  a rough guide.
- The model panels describe two different things: the saved Gradient Boosting
  winner (its 6,778-game holdout) and the recorded V2 walk-forward run (15,295 out-of-sample
  games). They are
  not a comparison.

**Rebuilding.** `python -m dashboards.build_feature_power_dashboard` recomputes the data (about
two minutes, permutation included) and writes both files. `--reuse` rebuilds only the page
from the saved data. The build needs a saved model; without one the permutation panel and the
model card say so and the rest of the page still builds.

**Checks.** `tests/test_feature_power.py` covers the pure functions on synthetic data. The saved
numbers were recomputed twice from the warehouse by separate agents, each with its own code, and
compared with the saved data and the embedded page. The second run matched on all eight slices:
the game view, team view, reliability, prediction, permutation, drift, registries and the embedded
page, at six decimals. The first run found two wrong team-name labels, which are fixed (names
now follow each season in `silver.teams`). A critic read the page's claims against the methods;
its fourteen valid points were corrected: the October months in the frame, the 2020 wording,
the carried-over state (including the Elo starter adjustment), the independence assumption,
"in-sample" versus forward-in-time, the permutation noise and its ten shuffles, the sign
conventions for away and allowed-type series, the baseline the inputs must beat, the June 1 start
of the first-K windows, the two model panels not being a comparison, and the reliability
definitions. The critic's own figures (for example the baseline r 0.537) match the rebuilt data.

### Win explainer (`win_explainer.py`, `dashboards/build_win_explainer_dashboard.py`)

A descriptive tool: it says why each game was won, and uses that to ask what the win model
already anticipates. Everything in it is known only after the game. It writes nothing to the
warehouse, none of its columns is in the feature allowlist, and nothing in the feature
pipeline imports it.

**The accounting.** Run expectancy is the average number of runs a team scores from a
base-out state to the end of the half-inning: one table of 24 states per season, from innings
1 to 8 (2024: 0.491 with the bases empty and none out, 2.324 with the bases loaded). Every
pitch is valued by the runs that scored plus the change in run expectancy. That telescopes, so
for every team in every game, runs equal the expectancy its half-innings started with plus the
value of every pitch. Each plate appearance is then split:

- its *event value*, the season's average value of that outcome whatever the base-out state
  (2024: home run +1.395, triple +1.040, double +0.755, single +0.468, hit by pitch +0.351,
  walk +0.322, out on a ball in play −0.268, strikeout −0.270);
- for a batted ball, *contact* (the average event value of similar contact: the season's
  batted balls are put in 100 equal groups by Statcast expected wOBA) and *results* (the
  event value less that: defense, ballpark, runner speed and luck);
- *sequencing*, the actual value less the event value: the same events worth more or less
  because of when they came. A double play's second out, a sacrifice fly's run and a runner
  taking an extra base are sequencing.

Pitches that change the base-out state without ending a plate appearance (steals, pickoffs,
wild pitches, balks) are *baserunning*. Strikeouts, walks, contact and results are kept apart
for the opposing starter and bullpen and measured against the league rate for the same number
of batters, so a long start at the league's rate is worth nothing. The *last at-bat rule*
piece holds what the rules force: the home team bats one inning fewer when it leads, stops at
the winning run in a walk-off, and extra innings start with a runner on second. *Untracked*
is any run in the official score that the pitch data does not show (11 games).

From one team's side a game is 24 pieces, and they sum to the final margin exactly: the
largest gap over all 25,193 games is 1e-14 runs.

**What decides games** (share of the margin's variance, all games; hitters and pitching,
starter and bullpen added together):

| Component | Kind | Share |
|---|---|---|
| Results on contact | defense, park, speed and luck together | 35.0% |
| Contact quality | skill | 29.4% |
| Sequencing | timing | 21.8% |
| Strikeouts | skill | 11.1% |
| Walks and hit batters | skill | 5.4% |
| Baserunning | skill | 2.2% |
| Last at-bat rule | rule | −5.1% |

The rule's share is negative because the home team bats less exactly when it is ahead.

**Improvement finder.** For each piece: how much of the margin it carries, how well the
model's pre-game inputs predict it, how well its own history does, and what the history adds.
Predictions are ridge regressions made season by season from earlier seasons only, with the
strength chosen inside the training seasons; R² is out-of-sample over the 14,397 model games
of 2017–2026 (June onward). The histories are 52 columns: each team's rate per batter over its
previous 30 games of the season (at least 10) for every hitting and fielding piece, and each
starter's over his previous 10 starts (at least 3). Results of 2026-10-13:

| | V2 baseline (139 inputs) | V2 + player groups (493 inputs) |
|---|---|---|
| R² of the run margin from the inputs | 4.87% | 4.64% |
| R² from the histories alone | 3.13% | 3.13% |
| R² from both | 4.71% | 4.55% |
| Gain from adding the histories (95% interval over game days) | −0.16 points (−0.31 to −0.00) | −0.09 points (−0.20 to +0.03) |
| Brier, linear model of the win label, 2017–2021 | 0.23844 → 0.23894 with histories | 0.23940 → 0.23950 |
| Brier, 2022–2026 | 0.24216 → 0.24226 | 0.24251 → 0.24249 |

The dashboard was rebuilt on 2026-10-18 with the new feature windows (§9 item 24), so its inputs
are 136 and 490 and its figures differ slightly from the table: R² from the inputs 4.87% and
4.61%, from both 4.75% and 4.52%, and the gain from the histories −0.13 points (−0.28 to
+0.03) and −0.09 (−0.20 to +0.03). The baseline's interval now includes zero; the reading
below is unchanged.

The 2026-12-21 rebuild covers 15,295 model games (2020 included) with 136 and 490 inputs:
R² from the inputs 4.62% and 4.41%, from the histories 3.10%, from both 4.60% and 4.35%, and
the gain from the histories −0.02 points (−0.21 to +0.17) and −0.05 (−0.18 to +0.06). The rebuild of 2026-12-31 (2016 pitch-fit fix, §9 item 56) left these R² values unchanged
to two decimals and moved the gains and their intervals by at most 0.01 points.

Reading:

- The inputs anticipate about 5% of the margin's variance. Sequencing and results on contact
  are 57% of it and nothing here predicts them (R² at most 0.4%).
- The pieces' own histories add nothing to the margin or to picking winners, for either input
  set. They do predict some pieces better than the inputs alone, most clearly strikeouts
  (starter 16.7% → 18.1%, hitters against the starter 12.4% → 14.0%, bullpen 2.9% → 3.9%) and
  hitters' contact quality against the starter (2.7% → 3.0%), but those gains do not carry to
  the margin.
- The player groups do not anticipate more of the margin than the baseline.

**Model misses.** The recorded walk-forward run of the adopted V2 model (pinned by
`model_runs.ADOPTED_V2_RUN_ID`, `bcaec8f1` since 2026-12-31, 150 inputs) explains 4.23% of the
margin's variance (earlier runs: `e1185219` and `334a0ea1` 4.23%, `2e53e2d1` and `cba9e94a` 4.32%, `756b098e` 4.31%, `c9e62e91` 4.32%, `b4a5d9d7` 4.33%, `cdbae570` 4.22%). Each piece's share of the rest sits next
to its share of the margin; the model sees coming mostly strikeouts and contact in the
starter's innings.

**Limits.**

- The starter and bullpen pieces depend on when the pitcher was changed, which depends on the
  score.
- Results on contact is not all luck: defense, park and speed are in it and cannot be told
  apart here.
- Run expectancy, event values and contact values are each season's own averages, known only
  after the season. A feature taken from this module would need constants frozen on earlier
  seasons, like the graders.
- The finder uses linear models and one history window of each kind, so it can miss signal a
  richer model would find. It is a screen, not the pre-registered test, and the seasons from
  2022 have been used in earlier comparisons.
- Statcast's own `delta_run_exp` is not used: it is not a base-out run expectancy (a solo home
  run with two out is valued at 2.59 runs) and a team's values miss its runs by 1.6 runs a
  game (SD). Its `delta_home_win_exp` does not sum to the result either.

**Checks.** `tests/test_win_explainer.py` plays whole simulated games pitch by pitch
(`tests/win_simulation.py`) and checks the accounting, the league centring, the explanations,
the histories (a game's own result never enters its history) and the screen (later seasons
never reach an earlier prediction). The 2024 season was recomputed independently in pandas
from the raw pitches: all 4,858 team-games match to 3e-13 runs. The page's shares, its model
misses and one history value were recomputed by hand, and the published copy embeds the saved
data exactly.

### Totals model (`BaseballModelTotal.ipynb`, `total_*.py`)

Predicts the **total runs** of a game (home + away) the way the model notebook (v2) predicts the home
win, and backtests it against the closing total. Built 2026-10-14; first full run the same day
(`data/runs/BaseballModelTotal_20261014.ipynb`, about 12 minutes, 10.5 of them the search).

**Target.** `home_score + away_score` of regulation games only. Dropped: a game called before the
home team pitched nine innings (`silver.game_boxscore.homePitchingIP < 9`, which matches
Retrosheet's `length_outs` except for six games in 2016–2025 and also covers 2026), the tie, every
2021 doubleheader game (scheduled for seven innings, even the ones that went to extras), and the
30 suspended games finished on a later day (their result was not known on the day they started):
the 29 Retrosheet marks `suspended`, and any game `bronze.mlb_first_pitch` lists as played on
two dates (it lists such a game once per day it was played), both read from
`silver.finished_later`. The second rule agrees with
Retrosheet on the 7 such games of 2024–2025 and on the one of 2026 (game 824912, Giants at Braves, started 2026-06-16 and finished the next day; added
2026-10-16). Books void totals bets on games called early. Extra innings count. 15,921 games remain
(June–October, 2016–2026); totals have a mean of about 9 and a variance about 2.2
times the mean.

**Inputs (194).** Levels, not differences: the home and away value of every V2 input (164),
each bullpen's FIP, K−BB%, HR/9, WHIP, 30-day FIP and availability (20), each team's runs scored
and allowed per game so far this season (4), and the environment (6): the ballpark's run effect
(Retrosheet park, from earlier games at that park only: three earlier seasons against their
season means and this season's earlier games against the league level of their date, shrunk by
40 games; a game Retrosheet does not cover takes the park of its MLB
venue, `core/parks.py`), the league's runs per game on earlier dates (shrunk toward the previous season by 400
games), temperature and roof at first pitch (`gold.game_weather`), the umpire score and the
month. Elo, the run-differential priors, Pythagenpat and the net lineup matchup only say which
team is better and are left out.

**Model.** `run_total_models` mirrors `run_all_models`: eight regressor families searched on
the fit slice by squared error, each recalibrated (identity or a straight line) and shrunk
toward the training mean on the later slices, the boosters blended, and a negative-binomial
size fitted so each expected total gives the chance of going over a line (pushes on
whole-number lines included). Walk-forward and the backtest use a fixed preset
(`build_total_ensemble`: a Poisson GLM and the three boosters as stumps).

**Results (run of 2026-10-15, after the review fixes; `data/runs/BaseballModelTotal_20261015.ipynb`,
1 h 44 min, of which the search with the widened spaces took 1 h 43 min).**

| | Squared error | RMSE |
|---|---|---|
| Search winner (Ridge, alpha 3000, chosen on the selection slice), 6,369 test games | 19.648 | 4.433 |
| Best on the test set (CatBoost, not chosen: its selection score was worse) | 19.591 | 4.426 |
| Every game at the training mean, same games | 20.207 | 4.495 |
| Walk-forward preset, mean of 9 seasons | 20.215 | 4.496 |
| Earlier seasons' mean, same games | 20.623 | 4.541 |
| Compact Poisson GLM (14 inputs), mean of 9 seasons | 20.059 | 4.479 |

- The walk-forward preset beats the earlier seasons' mean in 7 of 9 seasons. The 14-input
  compact GLM beats the full 194-input preset game by game: −0.157 squared error (95% interval
  −0.229 to −0.086), better in 6 of 9 seasons. Most of the extra inputs add noise.
- The strongest inputs, by permutation on the test set, are the park effect (+0.151 squared
  error when shuffled) and temperature (+0.127); the next is a fifth of that. 80 of 194 inputs do
  not help the winner.
- Against the closing total on the 4,662 test games that have one: the expected total is as
  close to the actual total as the line is (19.624 vs 19.633), but the chance of going over the
  closing line scores a Brier of 0.2522 against the market's 0.2498 (pushes set aside). The
  line sits 0.54 runs below the mean total because it is a median-type number.
- **No betting edge.** 2024–2026 out of sample, inside the trusted band (over chance 0.40–0.60),
  thresholds 0–0.04 lose −3.3% to −5.0% (754 to 2,728 bets); 0.05 and 0.06 show +1.0% and +3.6%
  on 452 and 240 bets, which is within noise (one season of 450 bets has an ROI standard error of
  about 5%). On 2024–2025 alone (complete inputs) the same pattern: −3.3% to −5.0% up to 0.04.
  The compact model loses −2.2% to −7.9% at every threshold that places more than a few bets.
  Betting every over or every under loses −4.1% and −4.7% over the three seasons.
- **Choose the setting on one season, bet the next** (notebook section 9, added 2026-10-24; the
  same rule as the spread notebook's). Full model: no setting with 100+ bets made money on 2024
  (best −1.1%) or 2025 (best −3.4%), so it bets nothing in 2025 or 2026. Compact model: nothing
  made money on 2024, so no bets in 2025; chosen on 2025 (band 0.40–0.60, edge 0.03: +2.9% on 414
  bets), 2026 lost −9.3% (413 bets, 187–211, 15 pushes).
  The wider search for a profitable strategy, with this model and without it, is §9 gap 17.
- The first run (2026-10-14, before the fixes and with the narrower search spaces) gave the same
  winner and the same conclusions (test squared error 19.616).
- The 2026-10-16 resumed-game rule (one 2026 game out, 15,922 → 15,921) changed only 2026: the
  game's result no longer counts toward the league level, park effects and run rates of the 1,335
  later 2026 games, and every 2016–2025 row and walk-forward prediction is bit-identical. The
  walk-forward preset's 2026 squared error went from 20.146 to 20.159 (1,541 → 1,540 games; on the
  1,540 kept games 20.1591 → 20.1592), its 9-season mean from 20.215 to 20.217; the earlier
  seasons' mean from 20.623 to 20.624; the compact GLM from 20.059 to 20.061 (2026: 20.118 →
  20.130). Seasons won and the compact-versus-full comparison (−0.157) are unchanged. The search
  and the backtest above were not re-run.

**Limits.** Retrosheet publishes a season after it ends; until then that season's temperature
and umpire are missing (filled with training medians), its roof flag is each
park's share of closed-roof games in its latest season, and its park is that of its MLB venue
(`core/parks.py`, since 2026-11-28; before, the home team's usual park, which misplaced 11 games
of 2026). 2026 has had Retrosheet's own parks, including Las Vegas Ballpark's, since 2026-12-21;
the scores below were measured before that. Re-scored on 2026-11-28 (2026,
June on): totals squared error 20.102 → 20.147 (+0.044, 95% +0.011 to +0.093), mostly two Las
Vegas games of 29 and 32 runs that the borrowed Sacramento park had predicted slightly better,
and the Sacramento games that no longer count those games; the Elo-anchored, spread and
strikeout scores moved by 0.00001, 0.0002 and 0.000002 or less
(`data/research/park_fix_2026-11-28/`). The fix places games correctly and was not tuned on
these scores. A 2025 test with the same three columns blanked
cost +0.13 squared error, so 2026 scores are not like-for-like.
Closing totals exist only for 2024–2026 (the SBR totals for 2021–2023 are in `archive`).

### Spread model (`BaseballModelSpread.ipynb`, `spread_*.py`)

Predicts the home team's **run margin** (home − away runs) the way the totals notebook predicts
the total, and backtests it against the closing run line. Built 2026-10-23/24; first full run
`data/runs/BaseballModelSpread_20261024.ipynb` (12 h 24 min, almost all of it the search: CatBoost
alone took about 11 hours single-threaded; the search is saved, so later runs load it).

**Target.** `home_score − away_score` of the totals' regulation games (the same 15,921 games,
June–October, 2016–2026). A run line needs nine innings, or eight and a half with
the home team ahead, which is what `homePitchingIP >= 9` measures. A regulation game never ends
level, so the margin is never 0. Margins have a mean of about +0.1 and a variance of about 20.
They are lopsided around 0: 16.8% of games are one-run home wins but only 11.1% one-run home
losses (walk-offs stop at the winning run; a home team leading after the top of the ninth does
not bat).

**Inputs (158).** The adopted V2 home-win set exactly as the model notebook's v2 mode builds it
(150: differences, team strength, `starter_recent`/`starter_contact`, bullpen
`rest`/`roster`/`available`), home − away runs scored and allowed per game this season (2, from
the totals' lag-1 run rates), and the totals' run environment (6). The compact model uses the
Elo-anchored model's fourteen inputs (`elo_model.COMPACT_FEATURES`).

**Model.** `run_spread_models` mirrors `run_total_models` with squared-error objectives
throughout (Ridge, elastic net, XGBoost, LightGBM, CatBoost, Random Forest, histogram boosting,
MLP). Each model carries an **ordered logit** of the margin given its expected margin
(`MarginDistribution`: cut points between the margins −10…10 without 0, free so the +1/−1
asymmetry is kept, and one slope), fitted on held-out rows; it gives the chance of covering any
run line and the home-win chance `P(margin >= 1)`. Walk-forward and the backtest use a fixed
preset (`build_spread_ensemble`: ridge, alpha 10,000, and the three boosters as stumps); the
compact model is one ridge, alpha 10,000. Both alphas were chosen on the 2017–2021 folds with the
frame cut at 2021 (grids in the constants' docstrings).

**Results (run of 2026-10-24).**

| | Squared error | Home-win Brier |
|---|---|---|
| Search winner (CatBoost, depth 4, chosen on the selection slice), 6,369 test games | 19.812 | 0.2436 |
| Best on the test set (elastic net, not chosen: its selection score was worse) | 19.764 | 0.2432 |
| Every game at the training mean / home-win rate, same games | 20.508 | 0.2492 |
| Walk-forward preset, mean of 9 seasons | 19.845 | 0.2403 |
| Earlier seasons' mean margin / home-win rate, same games | 20.853 | 0.2490 |

- The walk-forward preset beats the earlier seasons' mean in all 9 seasons. The 14-input compact
  ridge is as good as the full 158-input preset: −0.048 squared error (95% interval −0.109 to
  +0.010), better in 7 of 9 seasons.
- **Calibration of the expected margin.** Walk-forward (every game out of sample, refitted each
  season): bias +0.012 runs, slope 0.987, decile chi-square 7.6 (a perfect model averages 10;
  95% below 18.3), every decile within 1.5 standard errors. The search models' holdout plot sits
  about 0.16 runs below the diagonal (slopes 0.93–1.02): they were trained on 2016 to mid-2022
  (home margin +0.14 a game) and scored on mid-2022 to 2026 (+0.04) without refitting. Removing
  the shift leaves only noise (every model's chi-square below 18.3). Tested 2026-10-24 and not
  adopted (none beat the preset on the 2017–2021 folds): re-centring on the last one or two
  seasons, recency weights with half-lives of 1, 2 and 4 seasons, and a level-shift
  recalibration in the search (it cannot help: the calibration slice, 2019–2021, still averages
  +0.12). Both plots show the 95% noise band and each model's bias and slope
  (`spread_reporting.plot_margin_calibration`, `margin_calibration`).
- The margin distribution fits out of sample: over the nine walk-forward seasons, the predicted
  share of every margin from −10 to +10 is within 3 standard errors of the observed share (the
  largest gap is +2, z = 2.8). Its implied home-win Brier (0.2403 walk-forward) is a by-product,
  not comparable to the home-win model's (different months and games).
- The strongest inputs, by permutation on the test set, are the starters' innings depth
  (`SP_ip_std_diff`), Elo, the away starter's expected wOBA allowed and the run-differential
  priors; 67 of 158 inputs do not help the winner.
- Against the closing run line on the 4,661 test games that have one: the model's chance of the
  home team covering scores a Brier of 0.2409 against the market's 0.2389.
- **No betting edge.** 2024–2026 out of sample, inside the band (home-cover chance 0.40–0.60),
  thresholds 0–0.04 lose −1.6% to −9.0% (266 to 1,407 bets); 0.05 and 0.06 show +7.7% and
  +13.7% on 164 and 97 bets, which is noise (2024–2025 alone: −1.7% and +1.6%). The losses come
  from laying −1.5: the model is more optimistic than the market about favourites covering
  (on the −1.5 bets it placed, it expected 45%; the market 41%; 2025's won 30%). The compact
  model loses −2.0% to −12.8% at every threshold. Betting every home, away, favourite or underdog
  side loses −6.1%, −3.7%, −7.2% and −2.6% over the three seasons.
- **Choose the setting on one season, bet the next** (notebook section 9, added 2026-10-24).
  Reading the best row of a threshold table chooses on the graded season. Instead: the band and
  edge with the best ROI on season N−1 (predicted by a model trained up to N−2; at least 100
  bets; none if nothing made money), applied untouched to season N (model refitted up to N−1).
  Full model: chosen on 2024 (band 0.35–0.65, edge 0.04: +2.8% on 122 bets), 2025 lost −14.4%
  (94 bets, 38–56); no setting made money in 2025, so no bets in 2026. Compact model: chosen on
  2024 (band 0.40–0.60, edge 0.03: +4.6% on 137 bets), 2025 lost −11.0% (105 bets); no bets in
  2026. Holding the choosing season out of training instead costs accuracy: trained up to N−2,
  the preset's squared error is worse in 8 of 8 seasons (19.675 against 19.594).

**Checks (2026-10-24).** Rebuilt from raw tables without the pipeline code: the game set (hand-built
regulation rule), every margin against `silver.games`, `bronze.mlb_boxscore` and Retrosheet
(14,378 games), every input against its source row, the V2 columns against the home-win notebook's
in-memory build (24,295 games, no difference), and the environment against the totals frame.
Look-ahead: every result after a first-pitch instant scrambled at eight cutoffs (2017–2026), no
input of an earlier-starting game moved (a doubleheader's second game rightly uses the first).
The model: a 2024 fold rebuilt by hand (identical), the distribution against statsmodels'
`OrderedModel` (slope 0.39785 vs 0.39786, cut points within 1e-4), every fit converged, the
metrics against scikit-learn, and every backtest bet of 2024–2026 settled by hand at six settings.
The run-line data: the no-vig cover chance is the home side's; every closing line is a half-run
line; slight home favourites (50–55% on the moneyline) often take +1.5, never a strong favourite.

**Limits.** Scores of 2026 quoted here were measured before its Retrosheet weather and umpires were loaded (2026-12-21). Closing run lines exist only for 2024–2026. Thirteen games closed at ±2.5.

### Strikeout model (`BaseballModelStrikeouts.ipynb`, `src/strikeouts/`)

Predicts how many batters a **starting pitcher strikes out**, the way the totals notebook predicts
a game's runs, and backtests it against the closing strikeout prop line. Built 2026-10-24; full
run with the 143 inputs `data/runs/BaseballModelStrikeouts_20261025_143inputs.ipynb` (40 minutes,
27 of them the search, which is saved and reloads on a fresh build; the 111-input run of
2026-10-24 is `..._20261024_111inputs.ipynb`).

**Target and rows.** The starter's strikeouts in the box score, one row per starter of every
regulation game (the totals' rule: books void pitcher props on games called early), every month,
2016–2026: 48,180 starts. Mean about 4.8, variance about 6.5. The count agrees with
Statcast on every start and with Retrosheet's play-by-play on all 43,320 starts of 2016–2025
(2026, loaded 2026-12-21, has not been compared); in 8 games Retrosheet names the announced starter after a late swap, and the
box score's pitcher threw the first pitch in each.

**Inputs (143, eight groups; `strikeout_features.py`, `strikeout_arsenal.py`, `strikeout_pitch_inputs.py`).** `pitcher_skill` (21): the lag-1 pitcher
columns already in the warehouse (season and empirical-Bayes K%, BB%, CSW%, strike%, xwOBA,
career innings, Stuff+/Location+, pitch mix and fastball bands, throwing hand). `pitcher_form`
(19): strikeouts per batter over his last 3/5/10 starts (windows run across seasons) and this
season, raw and shrunk toward the previous season's league rate by 70 batters, strikeouts per
start, whiff, swinging-strike, CSW, chase, zone, first-pitch-strike and two-strike put-away rates,
walk rate, fastball speed over his last three starts and against his career. `workload` (21):
pitches per start over his last 3/5/10 starts and the season, his last start's pitches, the most
in his last five, batters and outs per start, pitches per batter, the share of starts under 50
pitches, starts this season and in his career, days of rest, his role (pitched within 4 days,
share of his last 10 appearances in relief, days since his last start), his team's starters'
mean pitches over their last 20 starts, the bullpen's rest and pitches over three days, and his
team's Elo win chance. `opponent` (14): tonight's lineup weighted by how often each slot faces a
starter (`SLOT_WEIGHTS`, 2.93 plate appearances for the leadoff hitter to 1.87 for the ninth,
measured on 2016–2021): K%, 30-game K%, whiff, chase, swing, in-zone swing and walk rates, the
platoon-edge share, the known hitters, a log5 matchup (each hitter against the pitcher's K% versus
his side, shrunk by 150 batters), the opposing team's K% this season against the pitcher's hand,
and its rolling whiff, chase and CSW rates. `environment` (9): the park's strikeout effect and the
league's strikeouts per game (the totals' park and league machinery on strikeouts), the umpire,
the starting catcher's framing and the defence's framed strikes, temperature, roof, month and
home. `arsenal` (19, his last ten starts): fastball (four-seam and sinker) and breaking-ball spin,
the four-seamer's induced vertical break, the fastballs' run, the breaking balls' total break,
the speed gap between his fastballs and his breaking and off-speed pitches, extension, CSW%,
contact allowed on swings out of and in the zone, and for his hard, breaking and off-speed
pitches the whiff rate per swing, the strikeout rate per plate appearance ending on that family
(Savant's arsenal K%) and the put-away rate per two-strike pitch, shrunk toward the previous
season's starters. `lineup_discipline` (8, each hitter's last 120 games, slot-weighted): the share
of pitches he sees in the zone, contact on swings out of the zone, in it and overall, whiff rates
against each family, and `matchup_whiff`, those rates weighted by the starter's pitch mix.
`pitch_detail` (32, stored in `gold.strikeout_pitch_inputs`, runbook step 12a5): the 20 pitch-level
items of `data/research/reports/100 potential datapoints 2026-10-25.md`, listed column by column
in that report and in the module docstring.

**Which inputs help** (notebook section 10; walk-forward preset, mean squared error over the
2017–2021 folds with the frame cut at 2021 / over 2022–2026): the warehouse's existing pitcher
columns alone 5.651 / 5.312; all seven groups 5.155 / 4.742. Leaving out the workload costs
+0.149 / +0.115, the environment +0.051 / +0.045, the form +0.033 / +0.022, the arsenal +0.022 /
+0.006, the lineup discipline +0.010 / +0.018, the skill columns +0.009 / +0.016 and the opponent
group +0.008 / +0.037 (much less than before the discipline group, which overlaps it: +0.135 /
+0.178 without it): every group helps in both periods. Tested and adopted before
section 10 was run: the role columns (5.229 → 5.183; openers and bulk-day starters had been
predicted at 3.0 strikeouts against 2.1 actual), and the log5 matchup with catcher framing
together (−0.013, 95% interval −0.027 to +0.001, 3 of 4 seasons better, −0.020 on 2022–2026:
close to noise). Tested and not adopted: the opposing lineup's Swing Decision+ (−0.001 both
periods). Tested and adopted on 2026-10-24, after the first full run: `arsenal` and
`lineup_discipline` together, −0.0137 (95% interval −0.0255 to −0.0016, 4 of 4 seasons better) and
−0.0217 on 2022–2026 (−0.0298 to −0.0130, 5 of 5). Neither passes alone: the arsenal −0.0069
(interval −0.0165 to +0.0026) / −0.0037; the discipline +0.0116 (worse) / −0.0159; within the
arsenal, spin and movement −0.0063 / −0.0025, CSW and contact allowed −0.0065 / −0.0015, the
pitch-type rates +0.0024 / +0.0019; and the pair without the pitch-type rates only −0.0053 (−0.0176
to +0.0074) / −0.0188. Hitters' zone share seen has no correlation with strikeouts by itself (0.00).
Added on 2026-10-25 at the user's request, whatever the result: `pitch_detail`, the 20
pitch-level items. Together +0.0010 on 2017–2021 (95% interval −0.0111 to +0.0129) and −0.0023 on
2022–2026 (−0.0076 to +0.0027): within noise. Items added one at a time range from −0.0029 (the
times-through-order penalty) to +0.0112 (the team shift rate) on 2017–2021 and from −0.0017 to
+0.0029 on 2022–2026 (per item in the research report). That spread is mostly the walk-forward
boosters' random column sampling: items empty before 2021 or 2023 (arm angle, spin axis, bat
tracking) score +0.002 to +0.004 on 2017–2021, where they carry no information, and pairs of them
score identically.

Added on 2026-10-25 at the user's request: `usage` (`strikeout_usage.py`, research items
21–23 and 25–29, 15 columns). Together +0.0275 on 2017–2021 (95% interval +0.016 to +0.039, 0 of
4 seasons better) and −0.0058 on 2022–2026 (4 of 5): worse where choices are made (158-input run
`..._20261025_158inputs.ipynb`, walk-forward 4.934). Only item 21 (pitches in the last 7/14 days)
helped in both periods (−0.0088, interval below 0 / −0.0037), so the user kept item 21 alone; the
other 13 columns are built but left out. Then `tunneling` (2 columns, the starter's overall
tunneling score over his last 10 starts and career, `gold.pitch_tunnel_rolling`, lag-1, windows
reset each season except the career): −0.0005 on 2017–2021 (−0.0058 to +0.0045, 2 of 4) and
−0.0031 on 2022–2026 (−0.0060 to −0.0001, 4 of 5); added at the user's request (147 inputs). Full run with the
147 inputs `data/runs/BaseballModelStrikeouts_20261025_147inputs.ipynb` (38 minutes): walk-forward
preset 4.917 (4.925 with 143, 4.934 with 158), 9 of 9 seasons better than the baseline; search
winner Poisson GLM again, test squared error 4.878 (XGBoost best on the test set, 4.785); compact
model +0.302 worse; still no betting edge (band over Brier 0.250–0.252 against the market's
0.247–0.250; choose-then-bet +2.0% in 2025 on 243 bets, −2.8% in 2026 on 671).

Then `matchup` (4 columns, `gold.strikeout_matchup_inputs`, research items 33–34): −0.0052 on
2017–2021 (95% interval −0.013 to +0.002, 3 of 4 seasons better) and −0.0012 on 2022–2026 (2 of
5), within noise (item 33 −0.0045 / −0.0016, item 34 +0.0020 / −0.0008); added at the user's
request. Full run with the 151 inputs `data/runs/BaseballModelStrikeouts_20261025_151inputs.ipynb`
(46 minutes): walk-forward preset 4.914 (4.917 with 147), 9 of 9 seasons better than the baseline;
search winner Poisson GLM, test squared error 4.869 (XGBoost best on the test set, 4.786); compact
model +0.305 worse; no betting edge (choose-then-bet −3.4% in 2025 on 562 bets).

Then `umpire` (2 columns, `gold.strikeout_umpire_inputs`, research item 89, 2026-10-26): +0.0022 on
2017–2021 (95% interval −0.004 to +0.009, 1 of 4 seasons better) and −0.0002 on 2022–2026 (3 of
5): no measurable gain (the model already has `umpire_score`); added at the user's request and
validated independently (every value recomputed by separate code, 0 mismatches). Full run with the
153 inputs `data/runs/BaseballModelStrikeouts_20261026_153inputs.ipynb`: walk-forward preset 4.915
(4.914 with 151), 9 of 9 seasons better than the baseline; search winner Poisson GLM, test squared
error 4.872 (XGBoost best on the test set, 4.782); compact model +0.305 worse; no betting edge
(choose-then-bet −2.6% in 2025 on 546 bets).

Then `game_context` (6 columns) and `hook` (3), `gold.strikeout_context_inputs`, research items
45/93, 47, 57, 64 and 92, 2026-10-30, **not adopted** (columns built and verified, in the frame,
not model inputs: `strikeout_features.EXPERIMENT_GROUPS`). Walk-forward squared error added to the
153 inputs (base 5.146 on 2017–2021, 4.732 on 2022–2026), 2017–2021 / 2022–2026, 95% paired
bootstrap interval, seasons better: both groups −0.0069 (−0.0137 to −0.0005, 4 of 4) / +0.0010
(−0.0030 to +0.0052, 1 of 5); `game_context` −0.0030 (2 of 4) / −0.0023 (3 of 5); `hook` −0.0045
(3 of 4) / +0.0004 (1 of 5); item 45/93 no-DH −0.0029 / −0.0010; item 57 night +0.0002 / −0.0000;
item 64 local hour and twilight +0.0051 / −0.0006; item 92 eras +0.0003 / +0.0008. Nothing helps in
both periods, so none was added. The no-DH flag matches the home club's league on all 12,143
pre-2022 games with a Retrosheet league (it needs a pitcher in both lineups: Shohei Ohtani's 2021
starts put one in his own lineup only). Validated: every value of all 48,590 starts recomputed by
separate code (0 mismatches, 6 of 6 planted errors caught), a rebuild bit-identical, scrambling
every game from three cutoffs on moved no earlier hook value, 14 of 14 code mutations caught by
the tests.

**Validated 2026-10-25 (151 inputs, eleven groups with `matchup`).** Every one of the 151 inputs
equals an independent recomputation (own SQL from raw tables, plain-Python windows) or a fresh
join of its lag-1 table, nulls included, to float rounding (largest 5e-13); the 170 numeric
columns shared with the earlier validated 143-input frame are bit-identical. A scramble of every
pandas-built source after eight cutoffs (2017–2026) moves no earlier input (the start's own line
included); the matchup table moves a start's own values only through its frozen 2016–2021 k-means
fit. The target and row set agree with Retrosheet; the closing lines rebuild from raw prices; the
model math (season scores, a hand-built 2024 fold, the over/under chances, the backtest predictions
equal to the walk-forward ones, 36 bet settings settled by hand, choose-then-bet) checks out.

**Model (`strikeout_models.py`).** The totals machinery on starts: the totals' eight families
with smaller search budgets, recalibration, the booster blend, shrinkage and a negative-binomial
distribution around each expected count (its size reaches the Poisson limit). Since 2026-12-21
walk-forward and the backtest use the two-part model (below). The one-part presets it replaced,
still used by the diagnostics, are `build_strikeout_ensemble` (a Poisson GLM, alpha 0.001, and the
three boosters at depth 3; unlike the totals' stumps: a rate times a workload interacts) and, for
the compact model, a Poisson GLM (alpha 3) on twelve inputs, each chosen on the 2017–2021 folds
(grids in the constants' docstrings).

**Results of the one-part model (run of 2026-10-25, 143 inputs; the 111-input run in brackets).**

| | Squared error | Over-chance Brier at the closing line |
|---|---|---|
| Search winner (Poisson GLM, alpha 0.1, chosen on the selection slice; MLP before), 19,272 test starts | 4.855 (4.798) | |
| Best on the test set (XGBoost, not chosen) | 4.791 (4.781) | |
| Every start at the training mean, same starts | 6.242 | |
| Walk-forward preset, mean of 9 seasons | 4.925 (4.926) | |
| Earlier seasons' mean, same starts | 6.529 | |
| Compact GLM, mean of 9 seasons | 5.219 | |
| Winner on the 13,952 test starts with a closing line | 4.902 (4.830) | 0.2522 (0.2507) |
| The closing line itself, same starts | 4.807 | 0.2465 |

- **Since 2026-12-21 (two-part, run `f9b34a54`, 153 inputs, Retrosheet 2026 loaded):** walk-forward
  squared error 4.924 (mean of 10 seasons) against 6.584 for the earlier seasons' mean, better in
  all 10 (re-recorded 2026-12-31 as `dea724f3`, §9 item 56: 4.925, still better in all 10). The rows above are the one-part model's.
- The walk-forward preset beats the earlier seasons' mean in all 9 seasons (−25%); the 32
  pitch-detail columns leave it unchanged (4.925 against 4.926). The search winner is worse on
  the test set than the 111-input winner (4.855 against 4.798): the selection slice chose the GLM,
  whose bias is +0.27 strikeouts on the test seasons. The compact model is worse in every season
  (+0.295, 95% interval +0.268 to +0.320).
- The strongest inputs by permutation of the winner are the log5 matchup, career starts and
  innings, short rest and the lineup's whiff rates against hard and breaking pitches; 28 of 143
  do not help it.
- Walk-forward deciles: the lowest (openers) is predicted 0.13 strikeouts high (z = −4.5), the
  eighth 0.10 low (z = +2.8); the rest within ±2.
- **No betting edge.** The closing line is still more accurate (squared error and over Brier).
  2024–2026 inside the band (over chance 0.40–0.60), thresholds 0–0.10 return −6.9% to +0.7%
  (295 to 5,390 bets): 2025 alone made +1.5% to +8.9%, 2024 lost −4.3% to −23.9% and 2026 −1.6%
  to −13.7%. Betting every over or every under loses −7.2% and −5.7%. Choose-then-bet: chosen on
  2024 (no band, edge 0.08: +2.5% on 797 bets), 2025 lost −0.4% (841 bets); chosen on 2025 (band
  0.40–0.60, edge 0.04: +8.9% on 766 bets), 2026 lost −1.6% (689 bets). (111 inputs: no bets in
  2025, −2.9% in 2026.)

**The distribution (tested 2026-10-24).** The negative binomial's shape is not quite right for
starter strikeouts: out of sample it gives 1.6% of starts no strikeout against 2.4% actual
(early knockouts) and puts slightly too much weight on 3–4. An ordered logit over the counts 0–15
(free cut points, the expected count or its log as location) and the same re-centred to keep each
start's expected count both scored a worse log score in both periods (2017–2021 / 2022–2026: NB
2.2188 / 2.1700, re-centred logit 2.2235 / 2.1720) and a worse over-chance Brier on 2022–2026, so
the negative binomial is kept. The over chances' period bias (about −2.5 points at 4.5 in
2017–2021, about 0 in 2022–2026) comes from the expected count following the league's strikeout
level a season late (−0.06 a start while strikeouts rose to 2021, +0.05 since), which no
distribution corrects.

**Checks (2026-10-24).** All 111 inputs recomputed from raw tables by independent loops (every
start, values and NULLs identical; the checkers caught 25/25, 16/16 and 12/12 planted errors); four
upstream lag-1 inputs rebuilt from earlier starts only; the row set rebuilt from the regulation
rule; a scramble of every result at eight first-pitch cutoffs moved no earlier input; the 14,213
closing lines rebuilt from the raw prices (identical; the 261 not on a modeled start are 199
postseason or All-Star games, 37 games called early and 25 priced pitchers who did not start);
a 2024 fold rebuilt by hand (identical), the scores against scikit-learn and the written-out
negative binomial, every bet of 36 settings settled by hand, and the choose-then-bet choice by
hand. One bug was found and fixed: the outs per start read the box score's decimal innings
(5.6667) as baseball notation (5.2). A second was fixed in the definitions: automatic balls and
strikes (no-pitch intentional walks' balls and pitch-clock violations, 0.3–0.5% of rows, without a
type or zone) counted as pitches; they are now left out (`THROWN`), as Baseball Savant counts
pitches, so CSW% and zone% equal Savant's definitions exactly on all 128 starters with 1,500+
pitches in 2024. Swing-based rates (whiff, chase, contact) differ from Savant's by 0.1 point on
average (at most 0.7) because the project's swing set leaves out foul bunts and swings at pitchouts
(`src.core.functions.SWING_DESCRIPTIONS`), as every other model input does; that convention is
kept. Pitches outside the three families (0.85%: untyped, knuckleballs, generic `FA` fastballs,
eephus, intentional balls, pitchouts) join no family. `load_strikeout_inputs` runs its queries on one DuckDB
thread (and restores the setting): in parallel, float sums added in a varying order moved the
fastball-speed and lineup inputs by up to 4e-14 between builds, which changed the input hash and
kept the saved search from ever being reused; every build is now bit-identical. 20 of 21 mutations of the new code are caught by the tests;
the survivor is equivalent.

**Limits.** Scores of 2026 quoted here were measured before its Retrosheet weather and umpires were loaded (2026-12-21). Closing prop lines exist only for 2024–2026. From 2026 Statcast's `zone` compares the
middle of the plate with the batter's ABS zone (§9, gap 19): the share of pitches in the zone falls
from 50.6% (2025) to 47.5% and chase rises from 28.1% to 30.3%, so every zone-based input (zone
share, chase, contact in and out of the zone) reads differently in 2026, and early-2026 windows mix
both definitions; as for the other models, the 2026 zones are not restated. Openers on short rest are still predicted
a little high (2.3 against 2.0 strikeouts on 2022–2026).

#### Bayesian strikeout model (PyMC; `strikeout_bayes.py`, notebook section 11)

An experiment added 2026-11-02 at the user's request; **not adopted**, and nothing in the adopted
model, the saved runs or the dashboards uses it. A negative-binomial regression on the twelve
compact inputs (standardised, normal(0, 0.5) priors) plus one pooled level for each pitcher and
each opposing team (non-centred normals, half-normal(0.2) spreads, size ~ gamma(2, 0.1)). It is
fitted on all earlier seasons at once (the fit and calibration slices together, no
recalibration) and predicts the posterior mean, draw by draw. Four chains of 500 tuning and 500
draws with nutpie. Because the inputs are the compact model's, the comparison with the compact
Poisson GLM isolates the model. PyMC 6.3.2, PyTensor 3.3.7, ArviZ 1.3.0 and nutpie 0.16.11 are
pinned in `requirements.txt`: the latest PyMC (6.4.0) would have raised scipy from the pinned
1.16.3 to 1.18.1, so scipy is held and pip picks 6.3.2; nothing else pinned moved (only
`cachetools` 7.1.4 → 6.2.6, needed by PyMC and Streamlit alone).

| Walk-forward, 9 seasons | Mean squared error | Change against the compact GLM, 2017–2021 | 2022–2026 | Over Brier at the close (13,952 starts) |
|---|---|---|---|---|
| Compact Poisson GLM (alpha 3, recalibrated) | 5.2197 | | | 0.2561 |
| Bayesian, no pooled levels | 5.2132 | +0.0144 (−0.0003 to +0.0294), 3 of 4 seasons better | −0.0228 (−0.0314 to −0.0138), 5 of 5 | 0.2554 |
| Bayesian, pitcher and team levels | 5.2384 | +0.0705 (+0.0276 to +0.1129), 1 of 4 | −0.0222 (−0.0512 to +0.0088), 4 of 5 | 0.2573 |
| The closing line | | | | 0.2465 |

- **The pooled levels add nothing.** Against the same model without them: +0.0561 on 2017–2021
  (+0.0146 to +0.0959, 1 of 4 seasons better) and +0.0006 on 2022–2026 (−0.0278 to +0.0300). The
  12 inputs already carry what the pitcher's identity would add; the levels have a spread of
  about 0.15 on the log scale (the opposing team's 0.02) and mainly absorb overdispersion (the
  negative-binomial size rises from 45 to 80). The first fold trains on one season (4,840
  starts), where the levels overfit most (2017: +0.109).
- **A level that follows the seasons does worse.** On the 2019 fold (no levels 5.5455): a
  static pitcher level 5.5001, the opposing team's alone 5.5462, a random walk over each
  pitcher's seasons (`effect_form="walk"`) 5.5970, with the team's as well 5.5771, and with a
  one-season deviation on top (`season_noise`) 5.6663. A level fitted to a whole season, later
  starts included, knows more about that season than the lagged inputs can, so the fit leans on
  it and discounts them (the coefficients on `k_pct_eb` and `k_rate_shrunk_r10` fall from 0.012
  and 0.097 to −0.005 and 0.037); the next season's inputs are then under-weighted against a
  stale level. The carried levels do carry signal (their next-season slope was 1.30 ± 0.04 in the
  walk fit with a one-season deviation, pitcher only), but not enough to repay the discounted inputs. The static level is the default.
- **The Bayesian regression itself matches the GLM.** With no levels it reproduces the
  unpenalised Poisson GLM to 4 decimals (2025: 5.0634 against 5.0638; 2019: 5.5457 against
  5.5458), which checks the PyMC setup. Its edge over the compact GLM on 2022–2026 is the
  compact GLM's penalty and recalibration, not Bayes: that GLM's alpha 3 was chosen on the
  2017–2021 folds and costs about 0.02 on the later, larger fits (2025 unpenalised 5.0638,
  alpha 3 with no recalibration 5.1200, as run 5.0799).
- **Sampling.** No-levels fits are healthy in 9 of 9 (r-hat 1.004–1.010, effective sample size of
  the global parameters 752–1,211). The fits with levels are healthy in 0 of 9: no divergences,
  but r-hat 1.010–1.025 and effective sample size 163–322 against the gate of 400 (the spreads
  mix slowly). Point predictions barely depend on it; the spreads are less precise than they
  look. Not fixed (a low-rank mass matrix, a centred level for pitchers with many starts, more
  draws). One fit takes 47 s (4,840 starts) to 340 s (43,328); the nine take 28.7 minutes with
  levels and 19 without, against about a second for the GLM.
- **Verified.** A plain-loop recomputation of the 2019 fold from the raw posterior draws equals
  the model's predictions to 1.5e-14 on all 4,830 starts (712 with a pitcher never fitted), the
  fit holds no season after 2018, a pitcher's carried level equals the mean of his last fitted
  draws, and re-running the fold through the walk-forward path reproduces the stored fold
  exactly (difference 0). 14 planted bugs in the prediction logic are all caught by the tests;
  an unseen pitcher is drawn around zero and the expectation adds half the variance, because a
  flat zero would under-predict him by about 1% through the log link (exp of half the fitted variance).
- **Levels on top of the 153-input preset (tested 2026-11-02, `walk_forward_offset`).** The log of
  the preset's own walk-forward mean (out of sample for every start, so no look-ahead) is the one
  numeric input; a slope, an intercept and the static pitcher and team levels correct it. Eight
  folds, 2018–2026 (the preset's 2017 is training-only). Mean squared error: preset 4.8962, slope
  and intercept alone 4.9034, with the levels 4.9094. Against the preset, alone: +0.0115 (+0.0013
  to +0.0220) on 2018–2021 and +0.0041 (+0.0006 to +0.0075) on 2022–2026; with the levels:
  +0.0178 (−0.0042 to +0.0394, 1 of 3 seasons better) and +0.0093 (−0.0024 to +0.0205, 2 of 5).
  The levels' own effect over the recalibrated base is −0.0062 (−0.0238 to +0.0111) and −0.0051
  (−0.0158 to +0.0057): too small to tell from noise. Over Brier at the close 0.2497 (preset),
  0.2495 and 0.2496, against 0.2465. The preset is already calibrated and the levels carry
  nothing it lacks. Sampling: 8 of 8 healthy without levels, 0 of 8 with (r-hat 1.010–1.019,
  effective sample size 190–499); 6 and 30 minutes.
- **Not tried.** The hierarchy on the spread or totals models; a differently built pitcher
  effect (for example one fitted to the lagged inputs' residuals, not to the outcomes).

#### Two-part strikeout model (batters faced × strikeouts per batter; `strikeout_twopart.py`, notebook section 12)

Tested 2026-11-03 at the user's request, as the follow-up to the Bayesian experiment. **It beats
the one-part model in both periods with the same learners and inputs**; **adopted 2026-12-21**: the
notebook's walk-forward, backtest, saved model and saved run, and the betting dashboard, use it (the
search in notebook section 3 and its diagnostics are still one-part). The table below is from the
test of 2026-11-03. A starter's strikeouts are his batters faced (workload: openers, leashes)
times his strikeouts per batter (skill against the lineup). Across the 48,180 starts the two are
uncorrelated (0.001) and batters faced alone is 17% of the strikeouts' variance, so
`E[strikeouts] = E[batters faced] × E[strikeouts per batter]`. The batters-faced part is the
totals recipe on the `batters` count; each rate member is a Poisson fit of strikeouts per batter
weighted by batters faced (batters faced as the exposure, so a start that ended after three
batters is three batters of evidence); the products are recalibrated and blended on the
calibration slice, with the negative-binomial size fitted around the blend.

| Walk-forward, 9 seasons | One-part | Two-part | Change, 2017–2021 | Change, 2022–2026 | Over Brier at the close (13,952 starts) |
|---|---|---|---|---|---|
| Compact: a Poisson GLM per part, the 12 inputs | 5.2197 | **5.2023** | −0.0191 (−0.0342 to −0.0035), 3 of 4 seasons better | −0.0164 (−0.0231 to −0.0096), 5 of 5 | 0.2561 → 0.2561 |
| Preset: the four members per part, 153 inputs | 4.9148 | **4.8900** | −0.0404 (−0.0581 to −0.0227), 3 of 4 | −0.0124 (−0.0215 to −0.0038), 5 of 5 | 0.2497 → 0.2490 |

The closing line scores 0.2465. Log score 2.2232 → 2.2208 (compact) and 2.1894 → 2.1850 (preset).

- **Where the gain is.** In the short starts: by the start's actual batters faced (a diagnostic,
  not an input), the 2,013 starts under 12 batters fall from 6.676 to 6.079 (preset) and the
  12–17 group from 5.750 to 5.732; 18–22 is unchanged (4.377) and 23+ is a hair worse (4.996 →
  5.004). The one-part model still over-predicts short starts (+1.6 strikeouts after, +1.9
  before, conditioning on the outcome). Season by season (preset): 2017 +0.054 (one training
  season), 2018 −0.025, 2019 −0.157, 2021 −0.034, then −0.001, −0.008, −0.006, −0.020, −0.028 on
  2022–2026: the choosing period's gain leans on 2019, and the confirming seasons' is about 0.25%
  of the error, better in all five.
- **The split alone does it.** The compact model uses a Poisson GLM on both sides, the same
  learner and inputs as the one-part compact GLM, and gains 0.017–0.019 in both periods: the
  exposure weighting (rate learned without workload noise) and a penalty for each part, not
  more flexible learners.
- **Batters faced is well predicted** (out-of-sample squared error 14.24 against 24.18 for the
  training mean, 41% lower with the 153 inputs; 18.36, 24% lower, with the compact twelve).
- **Penalties.** The compact GLMs' strengths were chosen on the 2017–2021 folds with the frame
  cut at 2021 (grid in `COMPACT_BATTERS_ALPHA`'s docstring: batters faced hardly matters, the
  rate wants 0.03). The preset-sized GLM members take the preset's 0.001 scaled by the
  information ratio (4.8 strikeouts and 22.3 batters per start), and the batters-faced boosters'
  leaf weight is scaled by the same ratio; nothing else was tuned.
- **Verified.** Scrambling the batters faced of the test season and every later one (8,932 starts
  changed) leaves every fold-2025 prediction and size bit-identical for both models; a by-hand
  rebuild of the compact folds 2019 and 2025 (two sklearn GLMs, two straight lines) equals the
  module's predictions exactly; 14 planted bugs are caught by the 11 tests.
- **Not tried.** A compound distribution (batters faced as a negative binomial, strikeouts
  binomial or beta-binomial given them) in place of one negative binomial around the product; a
  PyMC version of the two parts; separate input sets per part; tuning the boosters of each part
  apart.

### Pitch sequencing (`src/sequencing/`, `PitchSequencing.ipynb`)

What a pitcher throws after what, how it works against a hitter, and how well the next pitch can
be predicted: 7.16M pitches, 2016–2026 (`silver.pitches` less the pitch-clock
automatic balls and strikes). **The goal is Model A, the next pitch's class**, predicted from what
is known before it is thrown. The descriptive analytics (transitions, Markov matrices, sequence
outcomes, pitcher and hitter profiles, tunneling) and the outcome models (B, C) share the same
three gold tables. Nothing here feeds the home-win, totals, spread or strikeout models, and the
tables are read-only analytics (no closing line is touched).

**Tables** (`$PY -m src.sequencing.pipeline`, about a minute; build into a copy first):

| Table | Grain | Holds |
|---|---|---|
| `gold.pitch_sequence` (7,424,728) | pitch: `(game_pk, at_bat_number, pitch_number)` | The count and situation; the previous four pitches' class and result and the previous two pitches' speed, location and shape (`prev1_` … `prev4_`); counts of fastballs, breaking balls and offspeed pitches so far (`seq_*`); the pitcher's earlier pitches of the game by class (`game_*`); and the pitch itself (`cur_*`: class, speed, location, result, swing/whiff/chase/contact flags, contact quality, run value). |
| `gold.pitcher_pitch_mix_prior` (208,707) | `(pitcher, game_pk)` | Counts over the pitcher's previous 40 games (a game finished on a later day adds nothing): by class, by batter side, by count group, and by the previous pitch of the plate appearance (the first-order transitions). 153 count columns. |
| `gold.batter_pitch_seen_prior` (501,586) | `(batter, game_pk)` | Counts over the batter's previous 100 games: pitches seen, swings and whiffs by class, and pitches seen from each pitcher hand. |

**Sequence.** The pitches one pitcher throws to one batter in one plate appearance,
`(game_pk, at_bat_number, pitcher, batter)`. A relief change inside an at-bat (556 of 1.84M)
starts a new sequence, so "the previous pitch" is always the same pitcher's. Pitches with an
unknown `pitch_type` (0.4–1% a season) keep their slot, with a missing class.

**Column rule (leakage, §4).** Columns that start `cur_`, `out_` or `target_` describe the pitch
itself or the finished plate appearance and are never inputs of the next-pitch model
(`next_pitch_data.require_pre_pitch` refuses them, and a test fails if a feature block holds one).
Every other column is known before the pitch. A mutation test changes a pitch's type, speed,
location and result and checks that nothing known before that pitch moves. History tables end at
`1 PRECEDING` over games (`ROWS`, not date ranges: §9 item 20) and mask `silver.finished_later`.

**Pitch classes** (`pitch_types.py`; the fifth grouping in the repository, kept apart because the
others answer other questions, §5): `FF` (with `FA`), `SI`, `FC`, `SL`, `ST` (sweeper), `CU` (curve,
knuckle curve, slow curve, slurve), `CH`, `FS` (with forkball), `OTHER`. Families: fastball (`FF`,
`SI`, `FC`), breaking (`SL`, `ST`, `CU`), offspeed (`CH`, `FS`). **Drift:** Statcast split the sweeper
out of the slider in 2023 and relabelled earlier seasons only in part (`ST` is 0.2% of 2016's
pitches, 8% of 2026's), so a class's meaning moves with the season; the model sees a pitcher's own
recent mix, not league-wide class shares across seasons. Results: `ball`, `called_strike`, `whiff`
(Savant's set, a foul tip is a whiff), `foul`, `in_play`.

**Protocol.** Walk-forward by season: a test season is scored by models fitted on earlier seasons
only (`next_pitch.training_seasons`). 2016 is history. Choices (feature blocks) are made on the
selection seasons 2017–2021 and confirmed on 2022–2026; a confirmation season informs nothing.
Primary metrics: multiclass log loss and Brier (the sum over the nine classes of the squared error:
0 is perfect, 2 is worst); read beside accuracy and top-2 and top-3 accuracy. Intervals resample
calendar days (`tunnel_gate.date_block_interval`). LightGBM trains on a fixed random sample of
150,000 pitches per earlier season (the CPU cap, §6), with the latest 10% of training games held
back for early stopping.

**What is established and what is ours.** Established, and read only in outline (search summaries,
not the full papers): next-pitch prediction as a classification problem with count-dependent
predictability (Ganeshapillai and Guttag, MIT Sloan Sports Analytics Conference 2012, a linear
SVM for fastball against not); pitch tunnels and the commit point near 23.8 ft (Long, Judge and
Pavlidis, Baseball Prospectus, 2017; already in `pitch_tunnel.py`); CSW, chase and whiff as Savant
and FanGraphs define them; sequencing studies at FanGraphs and The Hardball Times that find the
previous pitch matters, that effects differ by pitcher and that repeated-pitch results are
confounded by who throws them. Ours: the nine-class vocabulary; the trailing-count priors with
empirical-Bayes shrinkage; the back-off chain for Markov baselines; the residual effectiveness of a
sequence over a pitch-only expectation with inverse-propensity weights from Model A; applying the
existing tunnel geometry to consecutive pitches.

| Module | Purpose |
|---|---|
| `pitch_types.py` | The vocabulary: `PITCH_CLASSES`, `CLASS_BY_PITCH_TYPE`, families, result classes, and the SQL generators for class, family, result, swing and count group. |
| `sequence_table.py` | `gold.pitch_sequence`: `pitch_sequence_sql`, the gates (grain, lag logic, vocabulary, league swing, whiff, chase and four-seam rates) and the CLI. |
| `pitcher_history.py` | `gold.pitcher_pitch_mix_prior` and `gold.batter_pitch_seen_prior`: `history_sql`, `PITCHER_GAMES` and `BATTER_GAMES` (40 and 100 games), the gates (grain, no counts without prior games, window length, contexts adding up). |
| `pipeline.py` | `build_pitch_sequences`: the three tables in order. |
| `data.py` | The only reader: `AnalysisFilter` (season, pitcher, hitter, game, pitch class, result, sides, hands, count, sequence position) and `load_pitch_sequences`. |
| `features.py` | `create_pitch_transition_features` (class codes, count code, repeats, changes between the last two pitches), `class_entropy`. |
| `estimators.py` | `ShrinkageChain`: league mix, then each level `(n + s·parent)/(N + s)`; `BASELINE_LEVELS` (league, pitcher, count, pitcher by count, Markov 1–3, pitcher Markov 1–2, pitcher by count Markov). |
| `priors.py` | Empirical-Bayes mixes from the trailing counts: `pitcher_mix_features` (whole mix → batter side → count group → previous pitch), `batter_seen_features`, `previous_season_rates` (a season's prior league is the previous season's), `PriorSettings` (100 / 50 / 150 / 50 pseudo-pitches). |
| `transitions.py` | `calculate_transition_probabilities`, `calculate_markov_transition_matrix` (orders 1–4, by any column), `analyze_pitch_sequence_frequency` (n-grams discovered from the data, with lift), `usage_after`. |
| `stats.py` | `wilson_interval`, `fit_beta_prior`/`shrunk_rate`, `shrink_toward_zero`, `proportion_pvalue`, `MIN_PITCHES` (100). |
| `outcomes.py` | `add_outcome_columns`, `calculate_sequence_outcome_metrics` (13 rates with Wilson and shrunk values), `evaluate_pitch_sequences` (a sequence against the same pitch after anything, with q-values). |
| `profiles.py` | `analyze_pitcher_sequence_tendencies`, `analyze_hitter_sequence_vulnerabilities`, `generate_pitcher_sequence_report`, `generate_hitter_sequence_report` (Pydantic reports whose fields are DataFrames). |
| `tunneling.py` | `pair_geometry_sql` (release, commit-point and plate separation of consecutive pitches), `calculate_pitch_tunneling_metrics`. |
| `evaluation.py` | `score_probabilities` (log loss, Brier, accuracy, top-2, top-3), `scores_by_group`, `calibration_table`, `expected_calibration_error`, `confusion_matrix`. |
| `next_pitch_data.py` | The feature blocks (`situation`, `sequence`, `game`, `pitcher_prior`, `batter_prior`, `tunnel`), `load_season_matrix`, `require_pre_pitch`. |
| `next_pitch.py` | Model A: `WalkForward` (LightGBM multiclass, multinomial logistic regression, the arsenal-masked variant, 10 static and 4 rolling baselines), `run_ablation`, `training_seasons`, `detail_tables`. |
| `pitch_outcome.py` | Model B: five separate models (swing; whiff given swing; called strike given take; contact quality on balls in play; run value) in a `pitch` and a `sequence` feature set; `predict_pitch_outcome`; `walk_forward_outcomes`. |
| `sequence_effectiveness.py` | Model C: `evaluate_sequence_effectiveness` (residual over the pitch-only expectation, with propensity weights from `previous_pitch_propensity`, pitcher- and hitter-baseline versions, shrinkage, q-values). |
| `reports.py` | One-page HTML reports (`write_pitcher_report`, `write_hitter_report`) and `write_interactive_explorer` (filters in the browser). |
| `src/analysis/charts/sequencing.py` | The Plotly charts: transition heat map, sequence frequency and effectiveness, usage by count, a plate appearance on the zone, location by sequence, two-class comparison, hitter vulnerability, calibration, confusion, model comparison. |
| `src/analysis/charts/sequencing_model.py` | Ten charts of how well the next-pitch model works and what sequences do (2026-11-24): log loss by pitcher (dumbbell against his trailing 40-game mix) and by count, the feature-block waterfall, one at-bat's predicted classes against the pitch thrown, log loss by season, the gain by pitch number in the at-bat, pitcher fingerprints (small-multiple transition matrices), a volcano of sequence effects against sample size, whiffs on the release-by-plate separation plane, and top-k accuracy. |
| `src/sequencing/chart_data.py` | The tables behind those charts, from stored results only (nothing is fitted or written): `score_season` / `load_scored_pitches` (per-pitch log loss and true-class rank for the recorded LightGBM run and for the `rolling_pitcher` baseline rebuilt from `gold.pitcher_pitch_mix_prior`, cached in `data/research/pitch_sequencing/scored_pitches.parquet`), `scores_by_pitcher` / `scores_by_count`, `gain_by_pitch_number`, `top_k_curve`, `ablation_steps` and `season_scores` (from the selection runs' JSON beside the cache), `at_bat_predictions`, `pitcher_transition_table`, `tunnel_grid`. |

**Metric definitions.** *Swing*: Savant's set (`stat_stability.SAVANT_SWING_DESCRIPTIONS`). *Whiff per
swing*, *contact per swing*, *CSW* (whiffs + called strikes per pitch), *called-strike rate*,
*chase* (swings at `zone` 11–14 per pitch there; from 2026 `zone` compares the middle of the plate with the
ABS zone, §9 gap 19). Per ball in play: *hard hit* (≥ 95 mph), *barrel* (`launch_speed_angle` 6), *weak* (code 1),
ground-ball and fly-ball shares. *Strikeout / walk ending*: the share of these pitches that ended the
plate appearance that way (a pitch-ending rate, not a plate-appearance rate). *Run value*: runs saved
per pitch from the pitcher's side, `-delta_run_exp` (right for comparing pitches in one analysis, wrong
for exact run accounting, §9). *Entropy*: bits of the next-pitch class distribution (0: always one
pitch; 3.17: uniform over nine). *Lift*: a sequence's share over the product of its pitches' overall
shares (pitchers who favour one pitch inflate it). *Shrunk*: pulled toward the group mean by a
beta prior fitted on the groups themselves. *q*: Benjamini-Hochberg across every sequence tested.
*Excess*: actual minus the pitch-only model's expectation. *ESS*: Kish effective sample size of the
propensity weights. *low_sample*: under 100 pitches.

**Commands.**

```bash
$PY -m src.sequencing.pipeline                                        # the three tables
$PY -m src.sequencing.sequence_table --report                         # gates only, read-only
$PY -m src.sequencing.next_pitch --seasons 2017 2018 2019 2020 2021   # Model A, selection folds
$PY -m src.sequencing.next_pitch --ablate --rows 80000 --seasons 2017 2018 2019 2020 2021
$PY -m src.sequencing.pitch_outcome --seasons 2017 2018 2019 2021     # Model B
$PY -m src.sequencing.reports pitcher 657277 --seasons 2024 --out docs/html/pitch_sequencing_pitcher.html
$PY -m src.sequencing.reports hitter 665742 --seasons 2024 --out docs/html/pitch_sequencing_hitter.html
$PY -m src.sequencing.reports explorer --seasons 2024 --out docs/html/pitch_sequencing_explorer.html
```

**Example workflow** (`PitchSequencing.ipynb`): `load_pitch_sequences(AnalysisFilter(seasons=(2024,)))`
→ `create_pitch_transition_features` → `calculate_markov_transition_matrix(order=2)` →
`evaluate_pitch_sequences` → `generate_pitcher_sequence_report(pitcher, seasons)` → the charts.

**Model charts** (`PitchSequencingCharts.ipynb`, 2026-11-24): the ten charts above over the 2022-2026 recorded run; the first run scores 3.5M pitches in about 20 s and caches them. Read from it: the model gains 0.22 log loss over the trailing mix overall; the gain is 0.20 on the first pitch, peaks near 0.25 on pitches 3 to 5 and falls to 0.13 in at-bats of nine or more pitches; and the whiff-rate gradient on the tunnel plane runs along plate separation, not release separation.

**Tunneling.** The existing trajectory geometry (`pitch_tunnel`, commit point 23.8 ft) applied to a pitch
and the one before it: `release_sep`, `commit_sep`, `plate_sep`, `late_break = plate_sep - commit_sep` and
`tunnel_ratio = late_break / (release_sep + commit_sep + 0.10)`. It is a fit of Statcast's constant-acceleration
trajectory, **not a measurement of what a hitter sees**, and `tunnel_gate` (2026-09-27) already found that
tunnel features added nothing to whiff, chase or CSW models. Here the previous pitch's separation from the
one before it is a candidate block of Model A, and the pair table shows the plain high-minus-low relation with an
interval (it moves with the second pitch's own break, so it is not evidence that deception caused anything).

**Results (recorded 2026-11-23; selection 2017–2021, confirmation 2022–2026).** All numbers are
walk-forward: a test season scored by models fitted on earlier seasons only.

*Model A, the next pitch.* Mean over the test seasons weighted by pitches (log loss, Brier,
accuracy, top-3; lower loss is better; 9 classes, so the uniform guess is 2.20):

| Model | Selection log loss | Confirmation log loss | Confirmation Brier | Accuracy | Top-3 |
|---|---|---|---|---|---|
| **LightGBM** (five blocks) | **1.119** | **1.180** | **0.629** | **0.480** | **0.905** |
| Rolling pitcher mix by batter side (best baseline) | 1.252 | 1.332 | 0.683 | 0.427 | 0.862 |
| Multinomial logistic regression | 1.251 | 1.342 | 0.674 | 0.455 | 0.877 |
| Rolling pitcher mix, by previous pitch / by count | 1.247 / 1.250 | 1.342 / 1.343 | 0.682 / 0.682 | 0.434 / 0.434 | 0.858 / 0.855 |
| Static pitcher mix (fitted once on the training seasons) | 1.517 | 1.636 | 0.742 | 0.391 | 0.778 |
| First/second/third-order Markov (league) | 1.619 / 1.571 / 1.548 | 1.787 / 1.735 / 1.705 | 0.783 / 0.770 / 0.761 | 0.362 / 0.370 / 0.377 | 0.701 / 0.726 / 0.738 |
| Count mix / league mix | 1.735 / 1.757 | 1.900 / 1.925 | 0.817 / 0.823 | 0.321 | 0.633 / 0.627 |

LightGBM beats every baseline in all nine test seasons (confirmation seasons 1.117, 1.145, 1.182,
1.203, 1.252; the best baseline 1.264, 1.298, 1.336, 1.354, 1.407); its calibration error (row-weighted
mean gap per class and bin) is 0.005. The loss rises through the seasons for every model: the classes
drift (sweepers, 2023), and 2026 has the new plate and zone. The arsenal-masked variant (a class the
pitcher has not thrown in 40 games scaled by 0.02) is slightly worse (1.183) and is not adopted. Two
runs of the selection folds are byte-identical (the fits are deterministic). The rolling baselines beat
the static ones by 0.27–0.30 because a pitcher's mix drifts and his earlier seasons' pitches are a stale
guide; pitch-by-pitch Markov counts are poor on their own (second and third order are thin) and the
league Markov chain barely beats the count mix.

*Which blocks matter* (LightGBM on 80,000 pitches per training season, selection seasons only; the rule
set beforehand was to keep a block that lowers the weighted log loss by at least 0.0005):

| Blocks, cumulative | Log loss | Brier | Top-2 |
|---|---|---|---|
| situation (count, outs, bases, score, hands) | 1.694 | 0.772 | 0.570 |
| + sequence (the previous pitches) | 1.476 | 0.699 | 0.673 |
| + game (the pitcher's mix so far today) | 1.219 | 0.633 | 0.759 |
| + pitcher prior (his trailing 40 games, shrunk) | 1.128 | 0.608 | 0.783 |
| + batter prior (what the batter has seen) | 1.127 (kept: -0.0008) | 0.607 | 0.783 |
| + tunnel (previous pitch's separation) | 1.127 (dropped: 0.0000) | 0.607 | 0.783 |

What the pitcher has thrown **today** is worth the most after the previous pitches (-0.26); his
trailing mix adds -0.09; the earlier tunnel null is reproduced. Per count group the model is best
behind in the count (log loss 1.095 in 2024) and worst ahead and even (1.257, 1.244). The fitted LightGBM
(trained 2016–2025, 1.35M sampled pitches) is saved in `meta.model_artifacts`, the recorded run is
`meta.next_pitch_runs` (3.56M per-pitch probabilities in `meta.next_pitch_predictions`).

*Model B, pitch outcome* (selection seasons, log loss for the three binary models and RMSE for the
regressions; `pitch` against `pitch` + the earlier pitches): swing 0.4625 → 0.4622 (2017), 0.4516 →
0.4524, 0.4553 → 0.4546, 0.4490 → 0.4483; whiff given swing 0.4699 → 0.4693, 0.4639 → 0.4634, 0.4717 →
0.4710, 0.4763 → 0.4751; called strike given take 0.1788 → 0.1781, 0.1563 → 0.1558, 0.1540 → 0.1534, 0.1495
→ 0.1491; contact quality RMSE and run-value RMSE do not move (0.3947 → 0.3951; 0.2277 → 0.2279). The
earlier pitches help the whiff and called-strike models by about 0.0005–0.0007 in every season and are
a wash for swing and the regressions: the outcome of a pitch is almost all the pitch itself, its place
and the count. This agrees with `tunnel_gate`'s earlier finding.

*Model C, sequence effectiveness* (2024; pitch-only models fitted on 2016–2023, propensities from the
recorded Model A run, residuals centred on the season's bias): 21 of 65 two-pitch sequences with at
least 300 pitches have a Benjamini-Hochberg q below 0.05 on CSW. The largest: a four-seam followed by a
slider −2.6 points (q < 0.001; a whiff-per-swing effect of −1.8), a four-seam followed by a sweeper −2.3,
four-seam followed by a curve −1.6, a four-seam followed by a sinker +2.7, a sinker followed by a four-seam
+2.2, a four-seam followed by a four-seam +1.4. Repeating a pitch is mostly a small plus; a breaking
ball right after a four-seam a small minus. These are associations over pitchers' own choices (§9 item
36): the weights adjust for observed context, not for why a pitcher chose a sequence.

*Metric validation.* On the 709,511 pitches of 2024, swing 47.980%, whiff per swing 25.343%, chase
28.546% and CSW 28.538% equal `analysis/metrics/pitch_flags` to five decimals. Independent checks: the
lags, running counts and in-game counts of the table against a pandas recomputation on sampled games, and
431 pitcher-game history rows (finished-later games included) against pandas, 0 mismatches.

*Cost.* `gold.pitch_sequence` builds in 16–21 s, the history tables in 7–23 s together; one season's
feature matrix loads in about 5 s; a Model A fold takes 78–490 s on four threads (the 2026 fold, the
largest training set, is the slowest). The full confirmation run (five folds, recording, the saved model) is about 35 minutes.


**Limitations.**

1. *Association, not cause.* Pitchers choose their sequences by hitter and count. The residual
   over the pitch-only expectation and the propensity weights adjust for observed context only.
2. *Class drift.* The sweeper was split from the slider in 2023 and relabelled in part for earlier seasons;
   the 2016–2022 models see a different `ST` than 2023–2026's.
3. *2026 plate and zone.* Locations are corrected to the front of the plate in every season, but `zone`
   (so chase and in-zone) changed meaning in 2026 (§9 gap 19).
4. *Run value* is Statcast's `delta_run_exp`, not exact accounting (§9).
5. *Leverage* has no index in Statcast; the profiles use "late and close" (inning 7+, within two runs).
6. *Hitter and pitcher tables* are small samples: read `pitches`, `low_sample` and the shrunk values; the
   q-values correct only the sequence searches, not every table.
7. *Priors* use fixed windows (40 and 100 games) and strengths (`PriorSettings`), chosen in advance, not tuned.
   A debuting pitcher has the league's previous-season mix; a pitch he has not thrown in 40 games is rare in
   his prior (the arsenal-masked variant is tested, not assumed).
8. *Training sample.* LightGBM sees 150,000 pitches per earlier season, not all of them (CPU cap); a full-data
   fit might do slightly better.
9. *Tunneling* is a trajectory approximation (above). Pitch-clock automatic balls and strikes are dropped,
   and `FA` (position players pitching) is counted as a four-seam.
10. *2020* was a 60-game season; 2021's priors read it.


### Tests (`tests/`, 2,488 tests)

Synthetic in-memory DuckDB fixtures and small frames — no warehouse file, no network.

| File | Covers |
|---|---|
| `test_leakage.py` | Lag-1 rolling never includes the current game; season resets. |
| `test_batter_rates.py` | The batter rates on a five-pitch batter line counted by hand (values, the lag-1 rule, season resets with the career continuing), the empirical-Bayes formula against the league constants, the rejection of bad names, the league table, the sacrifice-bunt exclusion from batted-ball rates, a strikeout-only window reading an xBA of 0, and the zone and sweet-spot boundaries. |
| `test_schedule_dates.py` | Eastern calendar dates for the schedule features: an evening first pitch keeps its Eastern date, consecutive evening games are one day apart, a doubleheader follows first-pitch order when `game_pk` disagrees, and starter rest counts from the Eastern date. |
| `test_calendar_blocks.py` | The bootstrap's calendar-day blocks: plain dates pass through (time-zone-aware stamps are tested in sports-core). |
| `test_player_slots.py` | The player-level registry (duplicate features refused, slot numbers, side-slot-feature naming), the baseline fence in `feature_sets` (an unreviewed column refused, a missing pinned column refused, player groups opt-in and V2-only), the `player_v2` catalog, and the lineup pivot on a two-game fixture: a hitter who bats third then fifth, home and away kept apart, a missing row left NULL, the platoon split, the starter difference, and a duplicated stats row caught by the fan-out gate. |
| `test_team_rolling.py` | The team rolling averages of `data_pipeline`: changing a game and every later game never moves that game's features (the look-ahead rule), every raw statistic reaches the next game, windows stay inside a season and team, a game finished later adds nothing, and the overall and per-hand rates use their own counts. |
| `test_functions.py` | Formulas, rate denominators, description sets, odds conversion, innings notation. |
| `test_config.py`, `test_sql_helpers.py`, `test_warehouse_meta.py` | Settings validation, SQL helpers, provenance/freshness convergence, a cached aggregate reused only while fresh (rebuilt after its upstream, or without a build record), DQ persistence, `materialize_table`. |
| `test_contracts.py`, `test_keys.py`, `test_health.py` | Table contracts (repeated and empty keys, missing parents, unknown players as warnings, missing columns and keys), adding keys without changing a row (undone on a planted change or an orphan, every column seen by the digest), new run stores needing no keys added, and what fails the health check |
| `test_moved_modules.py` | The old-to-new module map: dotted names, commands, `mock.patch` targets and file paths move, the Odds API package with its modules, longer names (`src.warehouse_meta`, the long-gone `src.odds_api_match`) and other modules left alone, rewriting twice changes nothing, every module is where the map says; `load_pickle` reads a file saved under an old module name as today's class, the old names are importable only while loading, new files load as they are, an unexpected object or an unknown module is refused. |
| `test_player_features.py`, `test_bullpen_features.py`, `test_sp_rest_days.py` | Player/bullpen form and starter rest; Stuff+-informed starter priors and the weighted slope. |
| `test_pitch_plus.py`, `test_lightgbm_params.py` | Rolling SQL, feature SQL, outcome classes, approach-angle residual, run-value pricing, season scaling, start-only join, quality gates, frozen graders (a later season leaves earlier grades bit-identical), deterministic LightGBM, frozen categories, hand-neutral Stuff+ (a pitch grades the same whichever batter it met), optional spin-axis input, approach-angle bins taken at the front of the plate from 2026 while the Location+ inputs keep the stored plate. |
| `test_pitch_trajectory.py` | The front-of-plate location: seasons before 2026 keep the stored value to the bit, a 2026 or later pitch measured at the middle lands on an independent numpy solve of the front, a descending pitch rises by about an inch, and a pitch without a trajectory fit has no front position. |
| `test_tunnel_gate.py` | Consecutive-pitch pairs, outcome filters, per-row log loss, date-block interval, gate verdict. |
| `test_tunnel_plus.py` | Hand-computed history centroids and counts, no later or finished-later game in a history, previous-pitch joins, nested folds, joint placebo shuffle, layer on baseline scores, verdict. |
| `test_pitch_tunnel.py` | Trajectory reconstruction, the plate position at the front of the plate from 2026, rolling SQL, deterministic tie-breaks, pipeline join, frozen scale and percentiles. |
| `test_swing_decision.py` | Decision SQL, per-game aggregation and plus scale, rolling SQL, lineup aggregate and thin-lineup guard, pipeline join, frozen models and scale. |
| `test_mlb_lineups.py` | Starters picked by `battingOrder` (substitutes and non-batters ignored), the starting position from `allPositions`, a raw non-numeric position code kept, a side without nine clean slots dropping the game, unknown payload fields ignored, idempotent loading, and the per-season agreement counts. |
| `test_pbp_winner.py` | A synthetic four-team league: no input sees its own or a later result; predicting from truncated data equals the backtest; a game finished later enters no history; first-game priors and a hand-computed starter value; the starter is whoever threw first; ties, unplayed games and 2025 on are never labelled; the choice uses only the selection seasons; fit and predict; name lookup. |
| `test_mlb_play_by_play.py` | A hand-built three-play response: rows and keys of the four tables, nested and missing values, pitch tracking dropped, empty or index-less responses refused; the cache (as sent, gzipped, no partial file, failed or empty responses not cached, only uncached games requested); the typed build (UTC instants) and the gates passing on an agreeing game and catching a wrong score, scored runs, starter, pitch count and an unbuilt season. |
| `test_lineup_pipeline.py`, `test_player_xwalk.py` | Lineups built from the MLB API rows (Retrosheet team codes, the two-way DH rule, retro ids from the player crosswalk), the completeness gate and features, the Statcast agreement check (a swapped crosswalk link is flagged; home vs away leadoff); crosswalk conform, dedup, coverage and ingest. |
| `test_fetch_mlb_games.py`, `test_odds_join.py`, `test_retrosheet.py` | Payload models, starter identification, `Completed Early` games kept, stored games never re-downloaded, idempotent loads; odds flatten/consensus/doubleheader match; Retrosheet parse/validate/match (doubleheaders numbered by start time)/events/verification, crosswalk from the warehouse. |
| `test_odds_api_props_load.py` | Flattening each prop outcome with its game and request, Yes/No markets without a line, repeated lines numbered by `line_copy`, Over-only lines unpaired, 404s as bronze rows without prices, reruns rebuilding the same tables, and refusals (unknown market, wrong side, missing line, another event's snapshot, a snapshot at the cutoff, a duplicate request, a non-American price, an empty file) that leave no table behind. |
| `test_odds_api_props_players.py` | Name keys (accents, suffixes, middle initials, Statcast and register names), the pool order (a pitcher in the game beats a namesake elsewhere, a scratched starter found on his team, a loose match in the game before the league, the league last), ambiguity left unmatched, the tie settled by starts and its limits, the team and started flags, and the table build (an All-Star game without team ids; an unknown team stops the build). |
| `test_odds_api_props_pull.py` | The props plan (closes first, then each offset), the close requested one second before the cutoff, the event chosen from the close table, the credit cost, the request URL and parameters, 404s recorded rather than raised, retries, resume after a cut record, the credit reserve, a fatal error stopping the pull, and the API key never shown. |
| `test_odds_api_pull.py`, `test_odds_api_load.py` | The pull's 15-minute grid in New York time (92 and 100 instants on the clock-change days), the credit cost by books and markets, file names, resume after a cut record, the credit reserve, retries, a fatal error stopping new requests, and the API key never shown; the load's flattening (one row per book and outcome, lines on spreads and totals), staging checks (unknown outcomes, three-outcome markets, duplicate keys, run-line pairs that do not cancel), time-zone-aware timestamps and reruns that rebuild the same tables. |
| `test_odds_api_match.py`, `test_odds_api_close.py` | Event matching: doubleheaders paired by start time, postponed games and their make-ups, home and away listed the other way round, All-Star and postseason games, time changes, secondary and unmatched events. Closing lines: the first-pitch cutoff (an implausibly early first pitch not believed, the scheduled time as fallback, suspended games), the last snapshot before first pitch, the 30-minute limit, invalid and outlier prices and lines, live-format fallbacks, the consensus (median moneyline, most-quoted line with its tie rules), the SBR archive left alone by a build, restored from its files, and a source table without an archive copy stopping the build, the platinum layout and the suspect-first-pitch flag, every quality gate, and a failed or shrinking rebuild replacing nothing. |
| `test_modeling.py` | Feature sets and leakage guard, the home-win search with this project's classes and 0.534 threshold (the shared search has its own tests in `~/sports-core/tests`), walk-forward (aggregate and per-game), calibration metrics and the paired Brier test, backtest arithmetic, window candidates. |
| `test_backtest.py` | Which predicted games can be bet: only games with a closing price are kept, a season with no closing line is an error rather than an empty report, and no predictions give no games. |
| `test_elo_model.py` | Logistic layer, walk-forward never seeing its own or later seasons' results, June–September scoring, pre-game allowlist guard; `record()` stores the June–September games under their own ids and saves a model fitted on every season. |
| `test_offset_models.py` | The offset logistic against an independent Newton solver (fixed and free slope); each booster library against its own prediction with the offset handed back; the trees not relearning the offset; the offset suites never predicting 2025 or 2026. |
| `test_sealed_runs.py` | A sealed suite never predicts 2025 or later; the selection-only gate stops at 2021 and cannot adopt; the placebo column reaches only its own model and is the same on every run; the sealed protocols score 2017–2024; a constant model has one calibration bin. |
| `test_phase1_models.py` | The in-season refit reproduces the season-by-season prediction before a season's first refit, never sees a result from the predicted day or later, keeps unfinished games out and matches a direct weighted fit; per-season choice uses earlier seasons only; Venn–Abers against a refit with each label; beta calibration on a known distortion; the sigmoid stays the default; the residual booster adds its trees to the base log-odds; each Phase 1 suite has its baseline first and at most three variants. |
| `test_rating_systems.py` | No rating moves for a result on its own day or later, and an uncounted game moves nothing; the Elo copy reproduces Elo; pi against a hand calculation; the Kalman filter against the exact Gaussian posterior; TrueSkill against numerical integration; the Poisson fit against a general optimiser; model averaging against Bayesian averaging; calibration reads the tuning years only; ratings join on game id. |
| `test_phase3_inputs.py` | Play-by-play lines and earlier-day totals by hand; the opener flag's window and threshold and the three Elo changes; the club record's debut window, signs and thin gate; the ridge against dense solves, with no week reading its own games; comparable pairs, neighbours and the league rates |
| `test_phase5_bundles.py` | The Phase 5 helpers on synthetic data: as-of sums exclude the same day and suspended games, the filters against the scalar recursion, the run model against a simulation, log5, the speed-band edge, the placebo, and the three fixes of 2026-12-13 (no history is 0, power per at-bat, no clock without an observation; filter settings ignore seasons after 2015). |
| `test_phase5_builders.py` (fixture: `phase5_warehouse.py`) | All ten Phase 5 `table()` builders on a seeded synthetic warehouse: columns, pinned column sums (a change detector: check a change against the pre-registration before re-pinning), nothing from a later day, the doubleheader opener or a finished-later game is read, and hand-worked cases for single rules (cold night, velocity window and last start, closer innings, call-ups and substitutes, umpire prior, Coors hangover, overseas trips, exposure band, log5, free bases, runner-only plays). |
| `test_model_experiments.py`, `test_probability_objectives.py` | Protocol periods, recency weights, catalog builders (valid probabilities, season helper ignored), scoring and adoption, calibration line, tracking round-trip, the ridge candidate (probabilities kept inside the floor, the fit using the calibration rows, its catalog entry), the V2 frame's leak guard (allowlisted game features, lineup-table columns, bullpen columns from their own table only); Brier gradient/Hessian vs finite differences, Brier logistic fit, weighted rows, LightGBM Brier classifier. |
| `test_team_strength.py` | Game Score v2, Marcel weights/regression, a season never informing its own prior, lag-1 blend, Elo zero-sum updates, home edge, reversion, pre-game values unaffected by the game's own result, starter adjustment sign. |
| `test_weather.py` | Category boundaries (each lower edge belongs to the warmer / stronger category), dome override, unknown direction, unmatched games, quality gates, indicator and interaction arithmetic, the pipeline join, opt-in feature groups, and that a weather experiment never sees the groups it leaves out. |
| `test_umpire.py` | Category thresholds, shrinkage recovering a known between-group variance, the league adjustment using only earlier dates and the previous season, career sums that exclude the row itself, recency-weighted scores against an explicit weighted sum, the score-fit slope, umpire scores (debut = 0, ranking, an out-of-sample game's own calls never moving its score, untracked games still rated), the shadow-region boundaries, feature arithmetic, the pipeline join, opt-in groups and the umpire suites. |
| `test_build_sources.py` | Every builder's `SOURCES` (every `src` module that declares one, found by the test, infrastructure aside) names the project modules it imports, directly or through another (infrastructure aside), so a table cannot miss a change to a module it depends on; the one known gap (`umpire` and `sql_helpers`) must stay a gap until it is listed; and the checker finds a planted missing module. |
| `test_statcast_sql.py` | The shared Statcast conditions run in DuckDB: the spray angle (0° to center, ±45° to the corners), the pull field by the batter's side and its 15° edge, the zones, swing and whiff against the description sets, and the tracked-batted-ball test with a renamed launch-angle column. |
| `test_page_builder.py` | The dashboards' shared plumbing: JSON cleaning (NaN, infinity and None to null, rounding, NumPy scalars to Python values, booleans kept), the three file names, the page as the template with the data embedded, `--reuse` reading the saved data without computing, and a fresh build saving it; the shared script placed where a template asks for it; the refresh label (Eastern time with EDT or EST by date, UTC converted, noon and midnight, a date-only value from older data), the stored time, the label on the page but not in the saved data, and every template showing it and every builder storing it. |
| `test_feature_power.py` | The predictive-power dashboard's pure functions on synthetic schedules and an in-memory DuckDB: each input's kind and team series; a difference flipped for the away team; each game counted once per side; teams below the minimum games dropped; a constant team-season value gives block and split-half reliability of 1, with Spearman–Brown; consecutive seasons paired and gaps not; next-games pairs; correlation against numpy with its interval; non-finite values cleaned; every input has a hover definition naming its side; the registries empty before any run is saved; a newer run of another model does not replace the run in use. |
| `test_total_models.py` | The negative-binomial distribution (over/under/push add up, half and whole lines, the size recovered from simulated totals, scipy's log pmf), every metric against its formula, the wrappers, a small search (winner by selection error, holdout scores recomputed, the test set never moving a choice, saved searches found only for their data), walk-forward (later seasons never move an earlier prediction, the season table and its baseline), the compact model and the paired comparison; empty or missing inputs refused, a search saved under another registry not reused. |
| `test_searches.py` | The searches the shared command runs: the latest 40% of the games kept for testing, gaps filled from the training games only, each search with its project's list, a made-up data set or an untrusted file not taken as saved, the search file written before the warehouse is touched, and every model, setting and seed the same as in `src/modeling/agreed_models.json` (after a change made on purpose, `$PY -m sports_core.run_models BaseballModel --accept` updates that file). |
| `test_parks.py` | Ballpark keys on hand-made games: Retrosheet's park wins; an uncovered game takes its venue's park whatever the home team; the venue's latest covered season decides; a venue never covered keeps a key of its own; a game with neither is refused; the index is kept; the defence park query returns a venue for matched and unmatched games. |
| `test_total_features.py` | The league level (earlier dates only, a day with only a shortened game, the previous season as prior), parks (effects from earlier games only, the season window), team run rates (earlier regulation games only, doubleheaders), the frame (regulation summer games, unknown weather left missing), level columns and groups, and the guard refusing results and market columns even when exempted; the regulation rule (2021 doubleheaders and suspended games out), a game resumed on another day caught from `silver.finished_later` without a Retrosheet row (a game postponed and then played in one day is not), loading refusing a warehouse without that table, park overrides, 2026 roofs from the park's last season, a game's own score never moving its own park effect (bit for bit), seasons without weather. |
| `test_total_backtest.py` | Over/under outcomes and chances, unmatched and unpriced games dropped, settlement with pushes refunded, edge thresholds and the band, betting every over or under, out-of-sample predictions that never see their season, and the totals store (save/load round trip, altered files refused, a recorded run in three tables, bad predictions refused before any write, misaligned totals or labels refused).; and the choose-then-bet rule with the over/under rule plugged in (pushes refunded, the band on the over chance) |
| `test_spread_models.py` | The margin distribution (categories skip 0 and lump the ends, chances add up and follow the cut points, `at_least` against summed chances, half, whole and pick'em lines, the exact gradient, the parameters recovered from simulated margins, the log chance), the metrics against their formulas, the wrappers with negative margins, a small search (every model deployed, the signal and the slope found, saved searches refused for other data or registries), and walk-forward (each fold trains on earlier seasons only, a later season never moves an earlier prediction, the presets). |
| `test_spread_features.py` | The frame (regulation summer games and their margins, the built and joined columns, the V2 index kept), run-rate differences counted by hand from earlier regulation games, a game's own result never moving its inputs, the groups and feature set, the guard refusing results and market columns even when exempt, the exemptions, and the V2 builder refusing the spread version. |
| `test_strikeout_features.py` | Lag-1 window sums (the row never in its own window, all-history sums from zero, a row's own value never in its sum bit for bit); a pitcher's history on hand-made starts (windows skip a start finished later, season windows reset while the last-N windows run across seasons, the last start and days since skip it too, short starts, the team's hook, shrinkage toward the previous season, a start's own result never moving its inputs); relief shares; side rates from strictly earlier appearances (a side not faced in a game carries the earlier rate); log5 against its formula; the lineup log5 (a switch hitter bats opposite the pitcher, an unknown side takes the overall rate, a hitter without a K% left out, slot weights); a team's K% against each hand (earlier games of the season, the previous season's rate against that hand); the SQL in DuckDB (batters without the truncated appearance, strikeouts, swings and whiffs with the foul tip, called strikes, zone and chase, first pitches, two-strike batters, fastball speed, outs from 5⅔ innings stored as a true decimal, team and side lines, hands, the lineup weights and platoon share); the feature set (every default input accounted for, groups left out, results, markets, unknown and off-allowlist columns refused); loading on one DuckDB thread with the connection's setting restored. 20 of 21 mutations of the new code are caught; the survivor is equivalent. |
| `test_strikeout_arsenal.py` | The arsenal and discipline SQL in DuckDB on hand-made pitches (spin of fastballs only, a breaking ball without spin, rise and run in inches, total break, slower speeds, extension, family swings, whiffs, plate appearances, strikeouts and two-strike pitches with a cutter thrown on one strike, contact in and out of the zone, a pitch without a zone not located); pitcher windows (earlier counted starts only, a start finished later keeping its slot, CSW and contact allowed, family K% shrunk toward the previous season's counted league rate, a start's own counts never moving its inputs); a hitter's zone share; the slot-weighted lineup and the mix matchup (a hitter without rates left out, no mix giving no matchup); previous-season rates across the 2020 gap. 13 of 14 mutations are caught; the survivor is equivalent. |
| `test_strikeout_pitch_inputs.py` | The copied constants equal the umpire model's shadow region and the grader's first measured spin-axis season; the per-start SQL in DuckDB on hand-made pitches (an automatic ball not a pitch, pitch-type and location counts with inside and outside by batter side, the high four-seamer's descending approach angle, early fastballs, times through the order, 1-1 strikes, pitches ahead, a 101 mph barrel hard hit and a 92 mph ball in play not, a shadow-zone take, run value), the team alignment (a shade is not a shift) and hitter lines; pitcher windows (a debut start without any value, entropy included; a start finished later keeping its slot; the pooled release spread and the mix entropy by formula; the best whiff family needing 30 swings; a start's own counts never moving its inputs); previous-season league rates across 2020; the slot-weighted lineup, arm-slot and location matchups and the attack-angle gap; the team shift rate from earlier games. 10 of 10 mutations are caught. |
| `test_strikeout_usage.py` | The `usage` inputs on a hand-made history of two pitchers, 2017–2021 without 2020, every value worked out by hand: an ordinary start (the 7- and 14-day windows, an appearance exactly 7 days back included, this season's batters against the 2017 high, the season-high and 100-pitch share, rest against his usual, the team's opener share, age), the start back from a 50-day layoff, a start after a game finished on a later day (it keeps its slot and adds nothing), season totals from earlier seasons only (last season missing for 2021), bulk relief; no value using the game itself or a later one; a missing birth date; the register's text fields, missing parts and conflicting dates; the three caps; the group registered (item 21 only) and passing the leak guard; the `tunneling` group read lag-1 from `gold.pitch_tunnel_rolling`. 12 of 12 mutations are caught. |
| `test_strikeout_matchup_inputs.py` | The matchup inputs on hand-made pitches and games: the SQL in DuckDB (automatic balls and knuckleballs in no class, a speedless four-seamer, truncated plate appearances left out); band edges with a 93.99999999999999 mean; profiles over this season and last with a game finished later adding nothing and the minimum pitches; the k-means fit unchanged by later seasons and its groups ordered by speed; nearest-centre assignment with the right-handers' offset; shrunk hitter rates by hand; slot-weighted lineup means and gaps, a start without a band; the starter's speed and group from earlier games only. 15 of 15 mutations are caught. |
| `test_strikeout_umpire_inputs.py` | The umpire inputs on hand-made games: the SQL in DuckDB (an intentional walk and a sacrifice bunt not plate appearances, the double-play strikeout, the batter rates summed, the umpire joined); the previous season's league rate across 2020; unrated plate appearances at the league rate; the window with a game finished later and a game without an umpire, the shrinkage by hand; a doubleheader ordered by first pitch, not game_pk; the stored time equal to silver.games (no time zone); the SQL with a game finished later and one without an umpire row; a game's own counts never moving its values. 8 of 8 mutations are caught. |
| `test_strikeout_context_inputs.py` | The context inputs on hand-made games: every zone name valid; Retrosheet's park beating the home club's zone; Eastern times converted (not relabelled) to Pacific, Central, Phoenix (across the November clock change), Tokyo and London; night, twilight and era edges to the minute; the SQL in DuckDB (a pitcher in both lineups only, a two-way player's one-sided lineup not a no-DH game, each starter joined to his own team, starters only); the hook window by hand (previous games only, oldest dropped, other teams excluded, a finished-later game keeping its slot and adding nothing, a missing pitch count adding nothing, 19 batters as the third time through, the minimum of 5 counted starts); a game's own and later values never moving an earlier one. 14 of 14 mutations are caught. |
| `test_pitcher_card.py` | The pitcher card: its statistics on hand-made pitches; the xERA anchors and pitch families equal the project's; family run values summed, a family never thrown marked; lower-is-better ranking; splits adding up and ranking within a batter side; the added statistics (pitch spin, arm angle, strike rates, what he allows). |
| `test_pitch_usage.py` | Pitch usage on hand-made pitches: curve codes merged and types ordered by overall use; usage over every counted pitch to the side, unlisted types included; `<1%` and `0%`; run values added unrounded and printed signed; the 0.5% listing cut; pitchouts and unknown types counted nowhere; a side never faced. |
| `test_season_stats.py` | The season totals on a synthetic play-by-play: runs, RBI and steals to the right player, a plain pickoff not a caught stealing, a season without plays, inherited and unearned runs, the mid-appearance walk rule, innings written as outs. |
| `test_batter_card.py` | The percentile card: swing sets equal the project's Savant sets; batting rate denominators on hand-made pitches (intentional walks, interference, truncated and pitch-clock events); bunts out of exit velocity only; competitive swings; squared up; percentiles with ties and lower-is-better; Savant ranks winning over computed ones; qualifying rules; arm value by position group; every row per hitter without any leaderboard; hand splits adding up to the season, each hand's qualifying bar and ranking, batting rows only; the added statistics' formulas (slash line, expected values without intentional walks, batted-ball mix and spray without bunts, swing tendencies) and neutral ranking. |
| `test_datapoint_common.py`, `test_schedule_travel.py`, `test_game_setting.py`, `test_team_roles.py`, `test_park_ball.py`, `test_lineup_context.py`, `test_starter_extras.py`, `test_air_weather.py`, `test_fetch_schedule_info.py`, `test_savant_leaderboards.py`, `test_iem_asos.py` | The datapoint families on hand-made games: every definition worked by hand (windows, ties, finished-later games, season resets, doubleheaders, daylight-saving offsets, sun position against analytic cases, air density against the standard atmosphere), the SQL in DuckDB, the downloaders with fake responses (cache, retries, 2020 never asked for), and the registry (every one of the 100 items accounted for exactly once). |
| `test_strikeout_models.py` | The registry and its budgets, the fingerprint following the search spaces and differing from the totals'; a small search finding the signal, its save and load, refusal under another registry or for other data; walk-forward from earlier seasons only (a later season never moves an earlier prediction, the baseline), the preset's four members, and the group ablation's rows and signs. |
| `test_strikeout_bayes.py` | The random-walk layout (sorted rows, starts, gaps, a skipped season lengthening a step but the missing 2020 not); the lookup of a pitcher's latest fitted season (input order kept, unseen before his first season); expected counts against the closed form written out draw by draw (a seen, a long-absent and an unseen pitcher), the log-link variance for an unseen one, sampled means averaging to the expectation, the mixed over/under chances equal to one negative binomial when nothing is uncertain and to the average of each draw's own size otherwise; the settings strict, the health gate, `global_names` per configuration; the season table and paired periods on walk-forwards with known errors; the over-chance Brier on starts worked out by hand; and short real fits on simulated starts (coefficients and pitcher effects recovered, the walk form and a no-effects fit, the builder inside the real walk-forward); the offset inputs (the preset's log means, the first season training-only, row order irrelevant). 14 planted bugs in the prediction logic are all caught. |
| `test_strikeout_twopart.py` | The rate fit on starts with unequal exposures worked out by hand (one start of 100 batters and 100 of one: the pooled rate is total strikeouts over total batters, 0.6, not the 0.99 mean of the rates), through a pipeline and a bare estimator, a start that faced nobody weightless, the original estimator left unfitted; the product of stand-in parts that raise if given the batters column; the batters column refused as an input and placed last; simulated starts (both parts learned, the size fitted on the calibration slice, the mean prediction there equal to the mean outcome, the walk-forward scoring every season after the first) and a test start's own batters faced scrambled or overwritten with 999 without moving a prediction. 14 planted bugs are all caught. Also: one season's predictions equal its walk-forward fold with the two-part default, and the saved model's calibration slice and medians. |
| `test_lineup_optimizer_hitter_model.py` | Simulated hitters: steps and outcome chances are inverse, the mode has zero slope, draws match the dense covariance, the season walk by hand, switch hitters' gap has contrast, known spreads and talent come back, no method sees the month it predicts, uncounted games, month cutoffs, league-average players get league rates, interval coverage, a short PyMC run, the frozen file loads. |
| `test_lineup_optimizer_engine.py` | The exact engine equals `bundles/run_model.py` under its rules, hand-worked innings (homers only, a bullpen change, an inning ended on the bases), the distribution adds up to the mean, the separate simulator agrees with every feature switched on, movement and managed shares, starter exits, order groups and known shifts on made-up plays. |
| `test_lineup_optimizer_solvers.py` | The fast order scorer equals the engine, quality sort and rule of thumb, swaps, a search with a known answer, the average over draws; the recovery study's invented histories, scoring with the truth, independent noise per step, intervals by world. |
| `test_lineup_optimizer_recommend.py` | Finding people by name, id, shared name and old park name; problems reported together; the nine rows; fast draws against the exact matrix answer; the same order however the nine are entered; the text. |
| `test_lineup_optimizer_backtest.py` | What counts as later, lineups of nine different starters, raw shares, and a made-up month: changing it up to the game's day changes nothing, changing the rest of it changes only the judge that uses it, changing later games changes scores but no order; later surprise by hand. |
| `test_lineup_optimizer_shrinkage.py` | The pull by hand, no pull, a full pull, and the fit recovering known pulls. |
| `test_strikeout_backtest.py` | Prop quotes (invalid pairs dropped: a placeholder, a non-American price, a side listed twice, an arbitrage), each book's close (latest snapshot, main line nearest even, ties to the lower line), the consensus (most-quoted line, ties to the nearest even then the lower, medians, names without an id dropped, two names for one pitcher refused), the quote SQL (only paired first copies before the cutoff, within 30 minutes, not updated late; with a lead, only the snapshot 30–60 minutes out not updated after that mark); bettable starts joined on game and pitcher with the negative-binomial chances; value bets with pushes refunded and the band; betting every over; choose-then-bet; out-of-sample predictions from earlier seasons only; the store (round trip, altered file refused, a run in three tables keyed by game and pitcher, bad runs refused before anything is written). |
| `test_spread_backtest.py` | Run-line outcomes and chances (cover, miss and a whole-line push), unmatched and unpriced games dropped, settlement with pushes refunded, edge thresholds and the band, betting every home, away, favourite or underdog side, out-of-sample prediction from earlier seasons only, the choose-then-bet rule (the setting comes from the season before only, no bets when nothing made money, too few bets cannot be chosen, the grid and labels); the store: a model round trip with its distribution, an altered file refused, a run recorded in three tables with each season's distribution, and bad runs refused before anything is written. |
| `test_win_explainer.py`, `win_simulation.py` | The win explainer on whole simulated games (strikeouts, walks, hits, double plays, steals, a starter and a bullpen, walk-offs, extra innings): every game adds up to its margin and a changed piece is refused; runs are the starting expectancy plus every piece; run expectancy and event values have the usual shape; sequencing and results cancel over a season; batters split between starter and bullpen; only a walk-off has a game-ending play; steals are baserunning; runs missing from the pitch data are untracked; pieces are measured against the league rate per batter; an away win swaps hitters with pitching; top reasons keep the total; lag-1 histories never see their own game and restart each season; walk-forward predictions never see later seasons; R², the day-block interval, margin shares and model-surprise shares. |
| `test_xera_anchors.py` | The per-season xERA anchors' arithmetic: the within-season slope ignores season levels, and runs per wOBA point equal plate appearances per nine × the earned share ÷ the wOBA scale. |
| `test_bullpen_availability.py` | Appearances (team by half-inning, starter flag, the xwOBA rule on and off contact); who is on hand (the 14-day window and its setting, the game's own outing never counted, the starter excluded, starters-only pitchers excluded, leaving for and returning from another team, a reliever who never pitches again staying for the window, a game with no listed starter); rest states (bucket edges, yesterday and two days ago, the first game of a doubleheader); career quality and the previous-season prior; the rest effect (relative to the usual rate, capped at the rested state, later seasons never moving it, bit-identical); team columns and home-minus-away; a simulated two-season league built end to end and checked against a plain-Python reading of the rules; no look-ahead (removing or rewriting a game and everything after it changes no earlier row, while an earlier game does); the gates and planted faults; the experiment wiring (groups, suites, the join, the leak guard). |
| `test_platoon_splits.py` | Same and opposite hand on hand-made games: plate appearances by own side and opponent's hand, the estimate on contact only (a walk carrying a Statcast estimate keeps its wOBA value); the more common side, the switch rule at its 10% and 20-PA edges, the pitcher's hand, a debut left NULL; the shrinkage written out (one-sided history = the league gap, a switch hitter's opposite against right-handers, a pitcher's split), the level and split rates averaging back to it, the frozen constants; hitter and starter groups; a doubleheader's first game counted in the second and never the own game, a rewritten later game changing nothing before; the side columns (advantage, switch hitters against a left-hander, slot weights over known hitters, an unknown starter hand, home minus away); the gates on a small league and planted faults; the family wiring (groups = model columns, no default set, suites, the leak guard, a missing table). |
| `test_platoon_corrected.py` | The corrected platoon inputs on a hand-made game: each group's value for a left-handed nine against a left- and a right-hander, a switch hitter's "same" rate against a left-hander, unknown hands falling back to the level, a hitter without stats at the league prior with slot weights, the starter's vs L / vs R for each hand and NULL rates for an unknown hand; the gates on a clean build and planted faults; the replacement wiring (targets are model columns, no default set reads the new columns, every variant keeps the baseline's layout and swaps exactly its targets at fit and predict, the suites' baselines). |
| `test_defense.py` | Framing and defence on hand-made data: pre-game scores from earlier rows only (a doubleheader's first game counts in the second, keys start fresh, older games decay), earlier-dates league means with the previous season as prior, starters without a row getting zeros, responsibility shares from training outs only and the bin offsets, a ball split among fielders by share (pitcher and catcher not credited), the taken-pitch and ball-in-play SQL (fielding side, conversion, exclusions, clipped bins), team sides, league rates from training seasons, the park adjustment's sign, the per-game amounts; the gates on a clean build and planted faults; the family wiring (groups = model columns, no default set, the leak guard, a missing table). |
| `test_swing_timing.py` | Swing timing on hand-made pitches: every rate's numerator and denominator for one game worked out by hand (velocity-band boundaries at 93.0 and 96.0, a missing speed in no band, a foul tip as a whiff, the sweeper as a slider, an untyped pitch in no family, bunts and sacrifices out of the batted-ball and direction samples, the pull side flipped for a lefty, bat-tracking means, contact points and squared up); the windows (lag-1, season reset with the career continuing, a doubleheader in first-pitch order against its game pks, shrinkage toward the previous season's league rate and the first season's own, no bat tracking before its first measured game); the starter mix (previous starts only, the window, the debut, the previous season's league target, fastball bands, shares adding to 1); the lineup table (home hitters facing the away starter, slots kept by side, a missing hitter left missing, the minimum number of hitters); the gates on a clean build and on planted faults; the registry; the experiment wiring (suites, the join, the leak guard). Timing: contexts (class, location toward the batter, no context without a type, a location or a side), the window fit (quartiles of well-hit depths in the fit seasons only), well-timed swings (window edges included, whiffs counted, slow swings, bunts and unclassed pitches left out), the five levels and their edges, cut points from the previous season, the team share (previous games only, the batting side, the season reset, the previous season's league target, nothing before tracking), lineup level shares (seven hitters needed) and one-hot team flags. 21 of 22 mutations of the first build and 15 of 15 of the timing code are caught; the survivor is equivalent. |
| `test_betting_roi_dashboard.py` | The best-line returns dashboard on hand-made games: American to decimal odds, prices aligned to the game order with missing ones as 0, the consensus needing three books; the best price and the first book on a tie; moneyline edges, the strict minimum edge, home winning equal edges, book, season and month filters, a tie void; totals picking the best line and side across books (checked against `line_probabilities` by hand), pushes counted as staked, non-regulation games void; the no-skill baseline on both markets; an empty book selection placing no bets; strikeout props: the best book, line and side of each start (by hand), a whole line hit exactly as a push, seasons and months taken from each start's game, the close using its own prices, the no-skill baseline on the most-quoted line, starts in page order with only priced starts of the page's games, grids keyed on the start row. |
| `test_win_explainer_dashboard.py` | The win-explainer dashboard's functions on simulated games: every piece names its counterpart; games are stored column by column and the page's script can rebuild the winner's side from them; one input set is scored against every piece and both periods of the win screen; predictions outside 0–1 are pulled in; the importance, model-miss and reference tables. |
| `test_leaderboard.py` | The Leaderboard tab's query (`rankedCellsSql`, run through node and DuckDB on a small card): lower-is-better first, turned around, ties share a place, qualified only and the row limit, all seasons together, quoted statistic names, the tab's place and controls, and load order: a tab is built only when first shown (so the Explorer's games card no longer holds up the other tabs) and a query's files download before its turn in the queue (the script tests skip without node). |
| `test_team_comparison.py` | **Compare teams** in the games card: the page's query (`teamComparisonSql`) run by DuckDB on three small games and every one of its 26 statistics worked out by hand (a tie, another season left out, contact taken from the other side's pitching row), and which ones are better when low |
| `test_baseball_analysis_dashboard.py` | The Baseball Analysis builder: each DuckDB type's role on the page; HUGEINT, unsigned 64-bit, TIME and INTERVAL columns cast for the browser; dropped columns left out of the export query and identifiers quoted; a table written to one Parquet file whose rows equal the table's exactly (EXCEPT ALL both ways); an empty table; a finished build replacing the old snapshot and a stopped one keeping it (leftover staging files cleared, a first build with no old snapshot); the `meta` and `archive` schemas never exported; every column of the saved manifest has a definition; side, difference, batting-slot and window parts compose correctly (pitcher tables in starts, hitters in games); an unknown column stops the build, as does a `game_features` table built with other windows.; the pre-game allowlist, the 30 divisions and the Statcast codes reach the manifest; an empty `meta.feature_columns` or a team with two Statcast codes stops the build; the treemap, circle-packing, word, waffle, control-limit and Sankey layouts fill their space without overlap (run in Node) and every chart in the picker has a drawing function. |
| `test_new_dashboard.py` | The dashboard starter: a dashboard created in a temporary project and built from a tiny database the way its guide says (an empty table, no season or team, a list, a TIME, an ENUM, a 128-bit column and an id a browser would round, a table name the page cannot read, a view and a table left out); the file's rows equal the table's; no gap left in the page, and data that looks like a gap or ends a script left as text; valid JavaScript, and the page's scripts started in node with a stand-in browser (`run_dashboard_page.mjs`) to check what they compute (skipped without node); a description saved by Excel kept; nothing overwritten, and nothing created by a refused request; a settings or description mistake named before anything is replaced; the Compare tab's queries answered by DuckDB, with their ranks, ties and missing values; the theme list equal to the page's (the shared page's own rules, such as readable colors in every theme, are tested in `~/sports-core/tests/test_dashboard_page.py`); byte ranges, no file served but the page and its data, the saved choices and a damaged store |
| `tests/test_data_health.py` | Latest-date choice, row counts, missing tables, only the latest outcome of each quality check still in use (a renamed or dropped one is left out), and an unreadable warehouse, on an in-memory fixture. |
| `test_chart_statistics.py` | The statistics inside the Baseball Analysis chart options, with the page's own JavaScript run in Node (skipped without it) against scipy and numpy: lgamma, t p-values, normal CDF, exact binomial ranks for percentile intervals, kernel density, OLS, equal-count binned means, moving average, weighted mean, cumulative/share/index, hexagon assignment to the nearest centre, normal and negative-binomial overlays, team-colour table and WCAG contrast. |
| `test_model_store.py` | Saved models: a logistic and a boosted model score identically after a save and load (training medians fill gaps, then zeros); the index row matches the file's SHA-256 and size and the feature order; the holdout metrics match scikit-learn and the 0.534 decision threshold, and are stored and read back; a model without a holdout stores nulls; a changed or missing file, a library-version change (unless allowed), an unknown id and a missing feature column are each refused; the listing is empty before the first save. |
| `test_model_runs.py` | Saved runs: a recorded run writes its run, season and per-game prediction rows; predictions must have a `game_pk`, a probability in [0, 1] and no game listed twice; a dirty checkout is versioned by its content (untracked files included; the hash and the other cases are tested in sports-core); `load_runs` is empty before the first run. |
| `test_stat_stability.py` | Cronbach's alpha and split-half against the theoretical reliability of simulated talent + noise (≈ 0 for pure noise), first-n events and player thresholds, games ordered by start time (doubleheaders), season wOBA weights and the missing-season guard, stabilization points, Fisher-z intervals, in-season windows never sharing a game with their horizon, consecutive-season pairing, minimum events, full-season minimums per unit and the season-to-season comparison, every registered stat binding to the schema, the unregistered-column guard, the timing shares (on time, early and late at the window's edges, whiffs included; swings without a location, a timing class, a fitted window or tracking left out; windows from the fit seasons only), an end-to-end K% run on a tiny warehouse, and the plots (the white background, no red series colour, distinct styles for many series, the 5-column stabilization and prediction grids), and the card rates added 2026-12-22 (balls without an estimate, intentional walks, the batter's side for pull%, every tracked swing for squared-up%). |
| `test_sequencing_table.py` | `gold.pitch_sequence` on hand-built plate appearances: lags 1–4 in order, the previous result, speed and location, running family counts that exclude the pitch itself, a relief change starting a new sequence while the game count carries over, pitch-clock automatic balls dropped, an unknown `pitch_type` keeping its slot, games ordered by first pitch, the pitch classes, and a mutation test (changing a pitch's type, speed, location and result moves nothing known before it, only later lags). |
| `test_sequencing_history.py` | The trailing pitcher and batter counts: a game never counts itself and the first has nothing, counts equal the sum of earlier games, the window is a number of games, a game finished later adds nothing but keeps its slot, transitions count the previous pitch, side and count-group columns add up to the whole mix. |
| `test_sequencing_estimators.py` | `ShrinkageChain` by hand (root add-one mix, one level `(n + s·root)/(N + s)`, an unseen context falling back to its parent, every baseline's rows summing to 1, chunked scoring identical), and the empirical-Bayes priors (a season uses the previous season's league, no history gives the league mix at every level, history moves the mix toward the pitcher as computed by hand, a batter's whiff shrunk toward the league). |
| `test_sequencing_stats_eval.py` | Wilson interval and Benjamini-Hochberg q-values against known values, the beta prior recovering a simulated spread, shrinkage pulling small groups harder, `shrink_toward_zero`; log loss, Brier, top-k, confusion, calibration and the calendar-day comparison against hand-computed or simulated answers. |
| `test_sequencing_analytics.py` | Pitch classes and count groups; Markov matrices summing to 1 at every order and by group, first-order counts and probabilities, second-order labels (oldest first), sequences discovered and not listed, `usage_after`; outcome rates by group and the sequence test against the same pitch after anything; zero excess for an exact expectation with and without propensity weights; the season bias removed by centering; the propensity of the setup pitch at its own row; the protocol (a season trains on earlier seasons only, selection before confirmation, no feature starts `cur_`/`out_`/`target_`, the arsenal mask). |
| `test_sequencing_models.py` | Model B on synthetic pitches (every loader column exists, hitter-frame mirroring, both feature sets fit, predict in range and score, the sets nested, sequence effectiveness on the outcome matrix) and the Model A dataset builder (every block column present, the target is the pitch's own class code). |
| `test_sequencing_reports.py` | The pitcher and hitter tables with their sample flags, every chart returning a figure, low samples drawn faded, the location density a distribution, and the interactive explorer page embedding the data and every filter. |
| `test_sequencing_store.py` | Recorded next-pitch runs (the three `meta` tables, probabilities summing to 1) and `predict_with` (class order, rows summing to 1, a class absent from training at 0). |
| `test_sequencing_charts.py` | The chart tables on hand-computed data (true-class rank, per-pitcher and per-count gain, the pooled pitch-number tail, monotone top-k, row-weighted ablation steps and the missing-file message, thin transition rows masked, swings-only tunnel grid) and every one of the ten figures building with data. |

---

## 3. Warehouse inventory

**Counts after the 2000–2015 load (2026-12-09, installed as `data/warehouse.duckdb`):** `bronze.mlb_boxscore` 63,165, `bronze.mlb_lineups` 1,136,970, `bronze.mlb_schedule_info` 63,347, `bronze.mlb_first_pitch` 65,286, the four `bronze.mlb_pbp_*` tables 4,835,064 / 20,245,856 / 6,577,904 / 5,669,924, `silver.games` and every per-game table 63,165 (per-team tables 126,330), `silver.finished_later` 56, `silver.lineup_actual` 1,136,970, `platinum.game_features` 63,165 and `platinum.training_set` 42,318 (16,046 before). Pitch-level tables (`silver.pitches`, Statcast, graders) are unchanged. The rows below are the pre-load file's (2016–2026).

Row counts from the live warehouse (2026-10-09, after adding 2026); the `platinum` column counts and
the allowlist size were rechecked on 2026-10-18.

| Layer | Table (rows) |
|---|---|
| **bronze** | `statcast_pitches` (7,572,479) · `mlb_boxscore` (24,295) · `mlb_lineups` (437,310) · `mlb_pbp_plays` (4,901,711) · `mlb_pbp_events` (20,537,768) · `mlb_pbp_runners` (6,667,968) · `mlb_pbp_credits` (5,745,605) (MLB play-by-play, 2000-2026; 2020 added 2026-12-22) · `chadwick_register` (526,894) · `retro_games` / `retro_game_info` / `retro_weather` (27,622) · `retro_batting` / `retro_fielding` / `retro_pitching` (55,244) · `retro_lineups` (497,196) · `retro_umpires` (165,732) · `retro_parks` (49) · `retro_events` (2,512,345) · `retro_event_starts` (537,842) · `retro_substitutions` (320,954) · `odds_api_pitcher_prop_snapshots` (51,744) · `mlb_schedule_info` (24,302) · `savant_sprint_speed` (6,671) · `savant_pop_time` (952) · `savant_batter_percentiles` / `savant_baserunning_run_value` (612) · `savant_batting_run_value` (653) · `savant_fielding_run_value` (654) · `savant_outs_above_average` (505) · `savant_arm_strength` (388) · `savant_pitcher_percentiles` (706) · `savant_pitching_run_value` (861) · `savant_pitch_arsenal_run_value` (3,738) (the last nine: season 2026, the percentile cards only) · `asos_observations` (3.6 million) |
| **silver** | `games` (24,295, spine) · `finished_later` (30: games finished on a later day, §9 item 28) · `teams` (32: 31 franchise names, plus the Athletics' 2025 name "Athletics" under the same team id) · `team_game` (48,590) · `game_boxscore` (24,295) · `pitches` (7,184,425) · `game_crosswalk` (27,622) · `player_xwalk` (23,696) · `lineup_actual` (437,310) · `odds_book_lines` (82,653; SBR, legacy) · `odds_api_h2h_prices` (10,053,858) · `odds_api_spread_total_prices` (19,828,156) · `odds_api_event_games` (7,574) · `odds_api_close_h2h` / `_spreads` / `_totals` (about 49,000 each: one row per game and book) · `odds_api_pitcher_prop_prices` (4,394,591; 2024–2026, 7,381 games) · `odds_api_pitcher_prop_players` (14,519: one per game and book pitcher name, with the MLBAM id) |
| **gold** | `pitcher_pitch_usage` (72,270: usage and run value per pitch type and batter side, dashboard only, 2026-11-29) · `pitcher_card` (464,151) · `pitcher_card_splits` (724,920: the pitcher percentile card and its batter-side splits) · `batter_season_stats` (8,871) · `pitcher_season_stats` (9,101: traditional season totals, 2026-12-22) · `batter_card` (416,937: the percentile card, dashboard only, 2026-11-29) · `batter_card_splits` (600,732: its batting rows by pitcher hand) · `team_game_statcast` / `team_batting_statcast` / `sp_game_statcast` (48,590) · `sp_platoon` (95,721) · `batter_game_stats` (500,311) · `pitcher_game_stats` / `bullpen_game_stats` (48,590) · `pitcher_game_plus` / `pitcher_rolling_plus_metrics` (48,590) · `pitch_tunnel_game` / `pitch_tunnel_rolling` (48,412) · `swing_decision_game` / `swing_decision_rolling` (500,980) · `swing_decision_lineup` (48,590) · `strikeout_pitch_inputs` (48,590: the strikeout model's 32 pitch-level inputs per start, 2026-10-25) · `strikeout_matchup_inputs` (48,590: the strikeout model's 4 matchup inputs per start, items 33–34, 2026-10-25) · `strikeout_umpire_inputs` (24,295: the plate umpire's strikeout and walk rates above expected per game, item 89, 2026-10-26) · `strikeout_context_inputs` (48,590: the strikeout model's 9 game-setting and hook inputs per start, items 45/93, 47, 57, 64 and 92, 2026-10-30) · `schedule_travel` · `game_setting` · `team_roles` · `park_ball` · `lineup_context` · `starter_extras` · `air_weather` (each 24,295 games, the datapoint families of 2026-10-30) · `odds_by_game` (15,743; SBR, legacy) · `odds_api_close_by_game` (7,392) · `team_strength` / `game_weather` / `umpire_game` (24,295) · `starter_edge_share` (48,590) · `pitcher_appearance` (208,708) · `reliever_rest_effect` (10) · `reliever_availability` (492,336) · `bullpen_availability` (48,590) · `timing_windows` (9) · `batter_swing_game` (501,745) · `starter_pitch_mix` / `team_timing` (48,590) · `lineup_swing_matchup` (24,295) · `platoon_game_splits` (1,094,046) · `platoon_player_game` (485,900) · `platoon_game` (48,590) · `platoon_corrected_inputs` (24,295) · `catcher_framing_game` (54,821) · `fielding_responsibility` (431) · `fielder_defense_game` (377,807) · `defense_game` (48,590) · `pitch_sequence` (7,161,144) · `pitcher_pitch_mix_prior` (208,707) · `batter_pitch_seen_prior` (501,586: pitch sequencing, 2026-11-23) |
| **platinum** | `game_features` (24,295 × 478: 477 pipeline columns, incl. 40 weather and 11 umpire columns, + `_built_at`; 555 before the legacy box-score columns were dropped and the windows changed on 2026-10-18) · `lineup_features` (24,295 × 419: 65 lineup columns, 324 batting-slot and 30 starter-extension columns) · `game_odds` (24,295 × 25: the Odds API closing moneyline consensus for 7,288 games of 2024–2026; the 19 old columns with the opening-line ones empty, then the close time, first pitch, cutoff, lead, source and a suspect-first-pitch flag) · `game_spread_total` (24,295 × 39: the closing run line and total, same layout) · views `training_features` / `training_labels` / `training_set` (16,046) · `inference_set` (empty) · `training_set_lineup` / `inference_set_lineup` |
| **meta** | `build_state` · `pipeline_run` · `ingest_log` · `dq_results` · `feature_columns` (429-column allowlist) · `model_experiments` (experiment tracking, one row per experiment and period) · `model_runs` · `model_run_seasons` · `model_run_predictions` (saved walk-forward runs, opt-in) · `model_artifacts` (saved fitted models, one row each; the model notebook saves its winner on every run) · `total_model_artifacts` / `total_model_runs` / `total_model_run_seasons` / `total_model_run_predictions` (the totals model's own, created on its first save; never mixed with the home-win tables) · `spread_model_artifacts` / `spread_model_runs` / `spread_model_run_seasons` / `spread_model_run_predictions` (the spread model's own, likewise) · `strikeout_model_artifacts` / `strikeout_model_runs` / `strikeout_model_run_seasons` / `strikeout_model_run_predictions` (the strikeout model's own, likewise; predictions keyed by game and pitcher) · `next_pitch_runs` · `next_pitch_seasons` · `next_pitch_predictions` (recorded next-pitch walk-forward runs) |

Every documented table's existence, binding, grain and game keys are checked by
`$PY -m src.warehouse.warehouse --validate` (contracts in `src/warehouse/contracts.py`), which also
reports undocumented tables.

---

## 4. Leakage rules

- Every rolling or cumulative feature excludes the current game: SQL frames end at
  `1 PRECEDING`; pandas rolling uses `shift(1)`/`closed='left'`. Fixed and season windows
  reset each season; career windows span seasons deliberately.
- **Order is first-pitch time, not date.** Player-grain windows order by `game_start` (the
  `silver.games` timestamp), then `game_pk`, since 2026-10-11. Ordering by the calendar date and
  `game_pk` let the earlier game of a doubleheader see the later game's result, when `game_pk`
  disagreed with the order played. Fixed in `sql_helpers.rolling_table_sql` and the batter, pitcher,
  bullpen and swing-decision builders. Team-level pipeline windows already sort by the boxscore
  timestamp. **Calendar dates are Eastern** (since 2026-10-11): rest, density, streak and starter rest
  took the UTC date, which moved every game starting at 8 pm Eastern or later to the next day
  (`data_pipeline.calendar_dates`). A team's games are ordered by first-pitch time, since a
  doubleheader's two games share a date. The empirical-Bayes prior of every `*_eb` column is the rate over
  EARLIER seasons only; the current season enters the season term alone.
- **A game finished on a later day counts in no history** (since 2026-10-19). Statcast and
  `silver.games` file a suspended-and-resumed game under the time it started, so ordering by first
  pitch alone let the games played before the resumption see its later innings and result. The 30
  such games are in `silver.finished_later` (runbook step 6b); every builder leaves them out of its
  windows, cumulative sums, earlier-season sums, league and park adjustments and ratings (SQL:
  `FILTER (WHERE counted)` on each window aggregate; pandas: masked before rolling), and they keep
  their own pre-game values (§9 item 28). A new history must do the same.
- `meta.feature_columns` is derived by provenance, not a blocklist: identifiers known before
  first pitch plus every column the pipeline *creates*. Anything inherited from the raw box
  score describes the finished game and is excluded, so a new raw column is excluded by
  default. The notebooks call `feature_sets.require_pre_game_features` before training.
- `platinum.lineup_features` uses posted lineups (known pre-game) joined to lag-1 player rows.
- Walk-forward trains on earlier seasons only; medians for missing values come from the fit
  slice; calibration uses the time-ordered tail of the training data.
- **Frozen graders.** Stuff+/Location+ and Swing Decision+ train on seasons ≤
  `lightgbm_params.GRADER_LAST_TRAINING_SEASON` (2021) and take every reference statistic
  from them: run-value prices, approach-angle residual means, the Swing Decision+ scale and
  the category lists. Grades from 2022 on are out-of-sample, and ingesting a season never
  re-grades history (tested: appending a later season leaves earlier grades bit-identical).
  LightGBM fits are deterministic and the training sample is drawn from rows in pitch order.
  The tunneling 0–100 scale (league mean and SD) and tunnel percentiles are fixed on the
  same seasons' starts.
- **Weather.** `gold.game_weather` is Retrosheet's record at first pitch, so the weather
  columns are pre-game for these first-pitch models but would leak for a prediction made
  hours earlier (at the opening line), which needs a forecast instead.
- **Umpires.** The plate umpire is assigned before the game. His score uses only his earlier
  plate games, measured against the league on earlier dates; starters' border shares use
  earlier starts only. As with the graders, the expected-strike model and both shrinkage
  constants are fit on seasons ≤ 2021 (the umpire recency weighting is tuned on 2017–2021), so
  2016–2021 scores are in-sample and 2022 on are not.
- **Bullpen availability.** Every value for a game comes from games that started earlier: the
  relievers on hand, their pitches yesterday and earlier today, their career expected wOBA and
  the three-day workload. A reliever who has since pitched for another team is dropped once
  that other game has started. The quality prior is the previous season's league wOBA, because
  the current season's is not known until it ends. Only the ten availability numbers are
  fitted, on seasons ≤ 2021, so 2017–2021 values are in-sample for those ten numbers and 2022
  on are not. Checked on the real tables by rebuilding with every pitch from a chosen first
  pitch onward removed (15 cutoffs in 2022–2026): every row at or before the cutoff was
  unchanged.
- **Totals.** The totals inputs follow the same rules: every value comes from games that
  started earlier (the league's scoring level from earlier dates; a park's effect from its
  earlier games, earlier seasons measured against their completed season's mean and this
  season's against the league level of their own date). The game's score, the target and
  every market column are refused as inputs even when exempted. The closing total is the
  threshold and the price of a bet, never an input.
- **Spreads.** The spread inputs are the V2 inputs and the totals' built inputs, under the same
  rules; the run-rate differences are differences of the totals' lag-1 run rates (checked on the
  real tables by an independent pandas loop over `silver.games`: identical). The game's score,
  the margin and every market column (`spread_close*`, `spread_open*` included) are refused as
  inputs even when exempted. The closing run line is the threshold and the price of a bet,
  never an input.
- **Strikeouts.** Every built strikeout input comes from the pitcher's, team's, park's or
  league's starts and games that began earlier (`game_start`, then `game_pk`; a game finished
  later keeps its slot and adds nothing; all-history sums shift before summing, so a start's
  own counts never enter, not even in the last bit). Two pre-game facts are not lag-1: the
  posted lineup and the pitcher's throwing hand. `require_pre_game_strikeout_features` accepts
  only columns built here, read from a named lag-1 table, or read from `platinum.game_features`
  with every source column on the allowlist; the start's own counts (pitches, batters,
  strikeouts…), the score and every market column (`k_close*`, `prop_*` included) are refused.
  Checked on 2026-10-24: all 111 inputs recomputed from raw tables by independent loops (every
  start, values and NULLs identical; the checkers caught 25/25, 16/16 and 12/12 planted errors),
  four upstream lag-1 inputs (`starts_std`, `k_pct_std`, `rolling_stuff_plus_5`,
  `share_four_seam`) rebuilt from earlier starts only, and a scramble of every result at eight
  first-pitch cutoffs (2017–2026) moved no input of a start at or before the cutoff. The closing prop line is the threshold and the
  price of a bet, never an input.
- **Market data.** Only the opening line (`open_home_prob_novig`, posted before the game)
  may be a model input, and only in the opt-in `market` experiments; closing lines are
  benchmarks and backtest prices, never inputs. Since 2026-10-12 `platinum.game_odds` carries no
  opening line (it is in `archive.platinum_game_odds`), so the `market` experiments cannot run
  against the current table.
- **Model choice.** `run_all_models` picks its winner on the selection slice, and every
  `model_experiments` change is chosen on 2017–2021 (2022–2023 for the market suite) and
  must be confirmed on the later seasons; no test season informs a choice.
- Known full-sample quantities (see §7): starter handedness (`mode(p_throws)`), plus
  in-sample grades for 2016–2021. They describe pitch context, not outcomes of the modeled
  games.

---

## 5. Definitions that are intentionally different

| Concept | Where | Definition |
|---|---|---|
| Swing / whiff | `functions.SWING_DESCRIPTIONS`, `WHIFF_DESCRIPTIONS` (team and starter aggregates, CSW) | Savant convention; foul tips and bunt misses are whiffs. |
| | `swing_decision.SWING_DECISIONS` / `TAKE_DECISIONS` | Genuine decisions only; bunts, pitchouts and automatic calls excluded. |
| | `pitch_plus.DESCRIPTIONS_BY_OUTCOME` | Five outcome classes; HBP folds into `ball`; bunts and pitchouts excluded. |
| Fastball | `pitch_plus`, `pitch_tunnel` | `FF`, `SI`, `FC` (per-pitcher reference / anchor). |
| | `statcast_aggregates.FASTBALL_TYPES_FOR_STARTER_STUFF` | `FF`, `SI`, `FT`, `FA` (starter fastball velocity and movement). |
| | `sequencing.pitch_types` | Nine pitch classes (`FF`+`FA`, `SI`, `FC`, `SL`, `ST`, `CU`+`KC`+`CS`+`SV`, `CH`, `FS`+`FO`, `OTHER`); fastball family = `FF`, `SI`, `FC` (the cutter counts, as at Savant). |
| Pitch result | `sequencing.pitch_types` | `ball`, `called_strike`, `whiff` (Savant's set: foul tips and bunt misses), `foul`, `in_play`; pitch-clock automatic balls and strikes are not pitches and are dropped. |
| In zone | `statcast_aggregates` (team plate discipline) | Statcast `zone` 1–9 vs 11–14. From 2026 it compares the middle of the plate with the batter's ABS zone (§9, gap 19). |
| | `swing_decision` | Geometry: `|plate_x| ≤ 0.83` and `sz_bot ≤ plate_z ≤ sz_top`. Same 2026 change. |
| Batted ball | `statcast_aggregates` | `type='X'` with spray coordinates (pull-air); `type='X'` with exit velocity (team EV); `launch_speed` present and not a foul (batted-ball types); `type='X'` (starter hard-hit/barrel). |
| | `player_features` | `type='X' AND launch_speed IS NOT NULL`. |
| Starter rest | `data_pipeline.sp_rest_days_diff` | Days between the starter's box-score starts within the season. |
| | `player_features.days_rest` | Statcast `pitcher_days_since_prev_game` (counts relief appearances). |
| FIP constant | `functions.fielding_independent_pitching` (team rolling FIP) | Flat 3.15. |
| | `player_features` | Season cFIP from `LEAGUE_SEASON_CONSTANTS`. |
| Starter platoon form | `data_pipeline._rolling_platoon_xwoba` | Rolling window with no season reset. |

---

## 6. Conventions

- **Typing.** Every function and method in `src/`, `tests/` and `dashboards/` is annotated; `mypy`
  (its files are set in `pyproject.toml`) runs in strict mode with the Pydantic plugin and reports 0 errors. `Any` appears only where
  arbitrary keyword arguments pass through to LightGBM or scikit-learn
  (`probability_objectives.py`, `model_experiments.py`, one test double); untyped
  third-party estimators are otherwise reached through `Protocol`s (`ProbabilityModel`), and
  each remaining `# type: ignore[code]` carries its reason.
- **Pydantic.** Configuration and internal records use `ConfigDict(strict=True, frozen=True,
  extra="forbid")` (`ProjectSettings`, `TableBuild`, `LightGBMParams`, `FeatureSet`,
  `BacktestSettings`, quality reports, …). External payloads (MLB Stats API, SBR feed) are
  strict about types but ignore unknown fields. Models that carry DataFrames allow arbitrary
  types. `NamedTuple` is used where runtime validation would reject duck-typed values
  (DataFrame/Series bundles, per-row classifications). Row-level validation of the large
  tables stays in vectorised SQL/pandas quality gates.
- **Layout.** `src/` is split into folders by purpose (section 2): `core/` for shared helpers that
  build nothing, one folder per data source (`statcast/`, `mlb/`, `retrosheet/`, `odds/`), the gold
  builders by subject (`pitch_metrics/`, `players/`, `features/`), then `modeling/`, `totals/`
  and `analysis/`. A new module goes in the folder of the code it works with; imports are absolute
  (`from src.core.config import …`). Moving a module that builds a table changes its
  tables' fingerprints (see "Freshness semantics").
- **Structure.** SQL generators are pure (`*_sql() -> SqlText`); executors are thin and
  record their build; loaders do I/O; `reporting.py` presents. Library code logs; only CLI
  `main()`s and notebooks print.
- **Errors.** Module-owned exceptions with actionable messages: `WarehouseNotBuiltError`,
  `DataQualityError`, `MergeFanOutError`, `FeatureLeakageError`, `RegisterDownloadError`,
  `StatcastDownloadError`, `DownloadError`, `ValidationFailedError`, `SettingsError`.
- **Style.** `ruff check` (E, W, F, I, N, D/google, UP, B, SIM, C90 ≤ 10, RUF) and
  `ruff format` at 100 columns, notebooks included.
- **Documentation lives in this README.** Every module, notebook, command and stored
  artifact is described here (sections 2, 3 and 8). Do not add separate per-file reference
  docs; the files already in `docs/markdown/file documentation/` are listed in section 9.

### Documentation

All documentation lives in this README. A new module or notebook is documented by its row
in section 2, by its entries in the tables of sections 3 and 8 where they apply, and by a
paragraph here when a reader must know how it behaves. Reference text is not generated into
separate files.

---

## 7. Design decisions

1. **In-process feature build for modeling.** The notebooks call `build_game_features`
   rather than reading `platinum.game_features`; the results are identical, and the stored
   table remains the inspectable and serving artifact.
2. **Training covers June to the end of the regular season** (`EARLY_SEASON_MONTHS` drops
   March–May), so it includes a few early-October games; model evaluation scores
   June–September only (`elo_model.SCORED_MONTHS`). **Ties are kept in notebook training**
   (16,945 rows, 2016–2026);
   `platinum.training_set` excludes ties (43,216 rows from 2000, of which 16,944 are 2016 onward).
3. **Model selection in `run_all_models`** uses the selection slice (the last 20% of the
   training rows), never the test set, so every test Brier is an honest single-split holdout
   score (changed 2026-09-27; it used to pick by test Brier). Walk-forward remains the
   season-by-season estimate.
4. **Deterministic builds.** SQL tie-breaks are explicit. DuckDB's parallel float aggregation
   still sums in thread-dependent order, which occasionally flips a rounded value: between
   default-thread runs about 10 `gold.swing_decision_lineup` rows move by 0.1.
   `BASEBALL_DUCKDB_THREADS=1` is reproducible run to run, but its values in those rows
   differ from the original multi-threaded build. The September 2026 rebuild installed a
   verified default-thread build that equals the original warehouse except for the
   tunneling fix.
5. **Grader retraining is explicit** (`--rolling-only` rebuilds downstream tables without
   retraining). Every grader retrains bit-identically on the same data (verified 2026-10-04:
   two Stuff+ builds, and in-memory re-grades of Location+, Swing Decision+ and the
   umpire's expected-strike model). Stuff+ needed a fix for that: its fastball-difference
   and approach-angle inputs are float averages that DuckDB's parallel aggregation summed in
   a different order each run, which became a median 0.3-point (max 5) per-start difference.
   `pitch_plus.grade_pitcher_games` now reads its inputs on one DuckDB thread
   (`single_threaded`); the grades are then identical across builds and for any
   `BASEBALL_N_JOBS` (checked with 1 and 4). Stuff+ is still sensitive to its training data: adding 30
   rain-shortened games to 2016–2021 moved per-start Stuff+ by a median 0.9 points
   (correlation 0.938, including that noise; Location+ 0.992, Swing Decision+ 0.996).
6. **CatBoost writes no training logs** (`allow_writing_files=False`).
7. **CPU cap.** Model search, permutation importance and the walk-forward ensemble all use
   `BASEBALL_N_JOBS` (default 4). Capping the ensemble boosters was verified (September 2026,
   with the then-default `deep` preset) to leave the walk-forward Brier and the 2024
   predictions bit-identical to all-core training.
8. **Primary keys are enforced, foreign keys are checked** (2027-01-01). DuckDB enforces 132 primary
   keys; they cost about 1.3 GB and 16 seconds in all. Eleven large or partly empty tables and
   `meta.feature_columns` have their key checked by `--validate` only, each with its reason in the
   contract. DuckDB (1.5.4) refuses to replace or rename a table that an enforced foreign key points
   at, and cannot add one to an existing table, so a real key to `silver.games` would stop every
   rebuild. Foreign keys are therefore declared in the contracts and checked by `--validate`, except
   nine real ones from the append-only `meta` run tables to their runs. `COPY FROM DATABASE` fails on
   tables with a real foreign key, so copy the file instead. The keys are for correctness, not
   speed: there are no other indexes, because typical reads already take 1 to 25 ms and the training
   set 0.3 s. Of the slow builders profiled, `lineup_context`, `umpire` and `starter_extras` spend
   under 2 s in SQL and the rest in Python; `pitcher_card` is mostly SQL, because its quality report
   computes the two totals queries a second time. The graders and odds loads were not profiled.

---

## 8. Common commands

The `project-ops` skill covers the everyday ones: `check BaseballModel` (tests, types, lint), `warehouse
BaseballModel stale`, `docs BaseballModel find '…'`. The rest:

```bash
PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3

$PY -m src.warehouse.warehouse --check             # per-table freshness with rebuild commands
$PY -m src.warehouse.warehouse_meta --timings      # how long each table's last build took, slowest first
$PY -m src.warehouse.finished_later                 # the games finished on a later day (runbook step 6b)
$PY -m src.warehouse.warehouse --validate          # contracts: existence, primary and foreign keys
$PY -m src.warehouse.health                        # full read-only check-up, exit 1 on a problem
$PY -m src.warehouse.keys --apply                  # add missing keys (to a copy, never the live file)
$PY -m src.warehouse.warehouse --list              # tables and row counts
$PY -m src.mlb.mlb_play_by_play --download          # cache the play-by-play of games not cached yet (--seasons, --limit, --workers)
$PY -m src.mlb.mlb_play_by_play --build             # the four bronze.mlb_pbp_* tables from the cache, with their gates; refuses to drop a stored season missing from the cache (--report: gates only)
$PY -m src.pbp_winner.model                         # play-by-play winner model: walk-forward report, then save (--no-save)
$PY -m src.pbp_winner.model --predict --home Yankees --away "Red Sox" --home-starter "Gerrit Cole" --away-starter "Garrett Crochet" --start 2027-04-01T19:05
$PY -m src.sequencing.pipeline                     # pitch sequencing tables (gold.pitch_sequence + the two history tables)
$PY -m src.sequencing.next_pitch --seasons 2022 2023 2024 2025 2026   # next-pitch walk-forward scores (see §2, Pitch sequencing)
$PY -m src.warehouse.warehouse --layers all        # rebuild the layers warehouse.py owns
$PY -m src.pitch_metrics.pitch_plus --rolling-only     # rebuild Stuff+ rolling without retraining
$PY -m src.pitch_metrics.swing_decision --rolling-only # rebuild Swing Decision+ rolling + lineup
$PY -m src.players.lineup_pipeline --features-only
$PY -m src.retrosheet.verify_crosswalk   # audit the game crosswalk
$PY -m src.modeling.tune_windows --dims rolling sp
$PY -m sports_core.run_models --list                # every model search of all three projects, with its size
$PY -m sports_core.run_models BaseballModel:totals   # run one and save it (hours; --check: a short run, nothing saved)
$PY -m src.modeling.elo_model                     # Elo-anchored model: walk-forward vs Elo alone
$PY -m src.modeling.elo_model --record            # primary home-win model: record the run, save the model
$PY -m src.modeling.market_verdict --development --predictions p.parquet   # a model vs the 2024 close (--final: the sealed 2025-26 verdict, logged)
$PY -m src.modeling.model_experiments --suite v2 --record   # run and record an experiment suite
$PY -m src.modeling.model_experiments --history   # every recorded experiment
$PY -m src.modeling.model_experiments --suite offset   # Elo log-odds as a fixed offset (offset_v2: under the V2 boosters); 2017-2024 only
$PY -m src.modeling.model_experiments --suite NAME --selection-only --placebo   # first gate: 2017-2021 only, plus a noise column
$PY -m src.modeling.rating_inputs --tune           # rating settings on 2001-2015 (reads only, ~5 minutes)
$PY -m src.modeling.rapm --tune                    # player-ridge settings on 2002-2015 (reads only)
$PY -m src.statcast.savant_leaderboards           # Savant leaderboards from the cached files (--refresh: download again; --report: gates)
$PY -m src.players.season_stats                   # traditional season totals, before the cards (--report: gates)
$PY -m src.players.batter_card                    # the hitter percentile card and its hand splits, after the line above (--report: gates)
$PY -m src.players.pitcher_card                   # the pitcher percentile card and its splits (--report: gates)
$PY -m src.players.pitch_usage                    # pitch usage by batter side for the pitcher card (--report: gates)
$PY -m src.players.bullpen_availability          # rebuild the four bullpen-availability tables (--report: rest effect and gates)
$PY -m src.modeling.model_experiments --suite bullpen_v2   # bullpen availability in the V2 ensemble (bullpen_compact: Elo-anchored model)
$PY -m src.pitch_metrics.swing_timing                  # rebuild the five swing-timing tables (--report: the gates)
$PY -m src.players.platoon_splits                      # rebuild the three platoon-split tables (--report: gates; --fit: refit the constants)
$PY -m src.modeling.model_experiments --suite platoon_v2   # platoon splits in the V2 ensemble (platoon_compact: Elo-anchored model)
$PY -m src.players.platoon_corrected                   # rebuild the corrected platoon inputs (--report: gates)
$PY -m src.modeling.model_experiments --suite platoon_fix_v2   # corrected platoon inputs in place of V2's (platoon_fix_compact: Elo-anchored)
$PY -m src.players.defense                            # rebuild the four framing and defence tables (--report: gates; --tune: recency sweep)
$PY -m src.modeling.model_experiments --suite defense_v2   # framing and defence in the V2 ensemble (defense_compact: Elo-anchored model)
$PY -m src.modeling.model_experiments --suite swing_v2     # swing timing in the V2 ensemble (swing_compact: Elo-anchored model)
$PY -m src.modeling.power_calculator --model home_compact --replicates 200 --out data/research/power_calculator_2026-11-16   # power of the adoption test (--summary: re-read saved replicates)
$PY -m src.modeling.gap_atlas --out data/research/gap_atlas_2026-11-17   # model-minus-market Brier by game situation, 2021 (--models elo_anchored v2 totals)
$PY -m src.modeling.model_runs --history         # every saved walk-forward run
$PY -m src.modeling.model_store --list           # every saved fitted model
$PY -m src.totals.total_store --list           # every saved totals model (--history: recorded totals runs)
$PY -m src.spreads.spread_store --list         # every saved spread model (--history: recorded spread runs)
$PY -m src.strikeouts.strikeout_store --list   # every saved strikeout model (--history: recorded strikeout runs)
$PY -m dashboards.build_feature_power_dashboard   # predictive-power dashboard (about two minutes)
$PY -m dashboards.build_feature_power_dashboard --reuse   # rebuild the page from its saved data
$PY -m src.analysis.win_explainer --game 745804 --top 6   # why one game was won (--summary: all games)
$PY -m src.analysis.xera_anchors                 # per-season xERA anchors (writes data/research/xera_anchors.csv)
$PY -m dashboards.build_win_explainer_dashboard   # win-explainer dashboard (about 45 seconds)
$PY -m dashboards.build_betting_roi_dashboard --report   # best-line returns by hour (about 10 minutes: refits the strikeout models)
$PY -m dashboards.build_baseball_analysis_dashboard   # Parquet snapshot + Baseball Analysis page (local only, about 40 seconds)
# The Stat stability tab embeds dashboards/stat_stability_dashboard.html: after rebuilding that one, run this with --reuse and publish
$PY -m dashboards.serve                                # serve dashboards/ at localhost:8765 with byte ranges and the shared store (Baseball Analysis needs it)
$PY -m dashboards.new_dashboard --title "NBA Analysis" --project ~/NBA   # create a new dashboard there from dashboards/starter/ (its START_HERE.md has the next steps)
$PY -m dashboards.publish_hosted                       # plan the hosted upload (dry run; --upload sends it with rclone and deletes older versions; --keep-old keeps them)
$PY -m dashboards.publish_hosted --upload --if-changed  # rebuild and send the page only if it differs from the live one outside its data
$PY -m dashboards.publish_hosted --checked             # only write "Last checked" into the live page (a manual --upload removes it until the next daily run)
$PY -m src.pitch_metrics.tunnel_gate                   # pitch-level tunneling gate (read-only)
$PY -m src.pitch_metrics.tunnel_plus                   # Tunnel+ stage-1 screen (read-only, long)
$PY -m pytest -q                         # about 2,400 tests
$PY -m mypy                              # strict type check of src, tests and dashboards
$PY -m ruff check src tests && $PY -m ruff format --check src tests   # notebooks included
```

Use the framework Python 3.12 (it has duckdb, catboost, lightgbm and the pinned stack).

### Hosting Baseball Analysis for other people (Cloudflare R2 + Worker + Access)

The hosted copy is read-only and private: only people you invite can open it. One-time setup, in the
Cloudflare dashboard unless noted (an account is yours to create; none of it is automated; the menu names below are from Cloudflare's documentation as last known and were not checked against the live dashboard):

1. **Bucket:** R2 > create bucket `baseball-analysis` (keep it private; no public access or custom domain on it).
2. **R2 API token:** R2 > Manage API tokens > create one with *Object Read & Write* on that bucket; export
   `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` in your shell (never in a file in the repo).
3. **Upload:** `brew install rclone`, then `$PY -m dashboards.publish_hosted` (check the plan), then
   `$PY -m dashboards.publish_hosted --upload` (it deletes the older version folders afterwards; `--keep-old` keeps them, but the Worker serves every version folder and the free tier is about 10 GB).
   Rebuild the page with `--reuse` or fully first, and upload again after every rebuild: each upload is a new
   `v<hash>/` folder, and the page is sent last, so viewers switch to it when they reload.
4. **Worker:** `cd dashboards/hosted && npx wrangler login && npx wrangler deploy` (the first deploy answers 503 until
   step 5 sets the two variables). The `[ai]` binding in `wrangler.toml` needs no setup of its own; redeploy after any
   change to `worker.js`, since uploading the page does not update the Worker.
5. **Access:** Zero Trust > Access > Applications > add a *Self-hosted* application for the Worker's address, policy
   *Allow* with the invited email addresses (one-time PIN login). For a `workers.dev` address, the Worker's
   Settings > Domains & Routes may offer an *Enable Cloudflare Access* toggle that creates this application for you;
   otherwise add the application by hand and enter the Worker's hostname. Either way, open the application and copy
   its **AUD tag**, and note your **team name**, then put them in `wrangler.toml` as `ACCESS_AUD` and
   `ACCESS_TEAM_DOMAIN` and run `npx wrangler deploy` again. The Worker checks the token itself, so an application
   that does not cover the address shuts the site (403) rather than opening it.
6. **Check as an outsider:** the address in a private window must ask for an email code; an address not on the list
   must be refused; `curl -I <address>` without a login must not return 200.

The Worker refuses every request without a valid token, so a missing or disabled Access application shuts the site
rather than opening it. Local use is unchanged (`dashboards.serve`).

### Daily update (6 AM Eastern, added 2026-12-07)

`src/warehouse/daily_update.py`, started by launchd from `scripts/com.baseball.daily-update.plist`
(the Mac's own clock, Eastern). With no new games it makes one schedule request, sends the page again if anything
but its data has changed (since 2026-12-24: a new layout, for example, after a change here or in
`~/sports-core`), and writes "Last checked" into the hosted page. The data files are not sent again,
so off-season days cost one or two small uploads. The header also shows "Games through", the latest game in the snapshot. The owner approved the daily MLB Stats API and Baseball Savant requests on
2026-12-07, knowing MLB's terms restrict automated collection.

```bash
$PY -m src.warehouse.daily_update --dry-run      # list the new games, change nothing
$PY -m src.warehouse.daily_update --no-publish   # update the warehouse only
$PY -m src.warehouse.daily_update --resume-uploads   # after fixing what paused them
```

**One-time setup** (the owner runs these; the keys are typed at a prompt and never stored in a file):

```bash
cp scripts/com.baseball.daily-update.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.baseball.daily-update.plist
sudo pmset repeat wakeorpoweron MTWRFSU 05:55:00
security add-generic-password -U -s baseball-analysis-r2 -a R2_ACCOUNT_ID -T /usr/bin/security -w
security add-generic-password -U -s baseball-analysis-r2 -a R2_ACCESS_KEY_ID -T /usr/bin/security -w
security add-generic-password -U -s baseball-analysis-r2 -a R2_SECRET_ACCESS_KEY -T /usr/bin/security -w
```

Remove it with `launchctl bootout gui/$(id -u)/com.baseball.daily-update` and `sudo pmset repeat cancel`.
The log is `data/logs/daily_update.log`; a failure also raises a macOS notification. A run missed
while the Mac slept starts at the next wake. To undo an update, move
`data/warehouse_previous.duckdb` back over `data/warehouse.duckdb` (before the next run, which
deletes it). Keep at least 12 GB free. LaunchAgents run only while you are logged in, so after a full
shutdown the job waits for the next login. Each publish uploads the whole snapshot (about 3 GB).

**Upload failures.** Before each upload, folders left by failed ones are deleted (all but the version the
live page reads), so the bucket holds at most two copies, about 6 GB of the 10 GB free. After three
failed publishes in a row, uploads pause: the warehouse keeps updating and a notification repeats
daily until `--resume-uploads`. Cloudflare has no hard spending cap for R2, so keep the budget alert.

**It does not:** ask the Odds API (so new games have no closing line); download airport weather, the
Chadwick player register or Retrosheet (new games have no `gold.air_weather` values, and players
debuting after the last register refresh have no crosswalk row); pick up later Savant corrections to
games already loaded; record or retrain a model; or republish any dashboard but Baseball Analysis
(the other four are artifacts only a Claude session can publish). It runs whatever code is checked
out, and each publish rewrites the tracked `baseball_analysis_data.json` and `_dashboard.html`.

**Before a new season** it stops with a notification until the season's setup is done: §1 "Adding a
season", the season tuples in `fetch_schedule_info`, `mlb_play_by_play` and `savant_leaderboards`,
`odds_api.close.SCHEDULE_LAST_YEAR`, the card boards' row-count gates (an April board is small), and
then `daily_update.LAST_READY_SEASON`.

### Updating the dashboards

Run from the repository root. Without `--reuse`, each command recomputes its dashboard's data
from the current warehouse, the saved models and the recorded runs, and rewrites
`dashboards/<name>_data.json` and `<name>_dashboard.html`. With `--reuse` it rebuilds only the
page from the saved data (after a template edit, in a second or two). Each page's header but Baseball
Analysis's shows when its data was last refreshed, in Eastern time; `--reuse` keeps that time, since the data
is not recomputed.

The `project-ops` skill's `page BaseballModel build NAME [--reuse]` runs the builder, prepares the page for
publishing and prints the artifact link it belongs to:

| `NAME` | Full build |
|---|---|
| `win_explainer` | about 45 seconds |
| `betting_roi` | about 10 minutes |
| `feature_power` | about two minutes |
| `stat_stability` | about 20 minutes |
| `baseball_analysis` | about two minutes; local only |

Without that skill, run the builders themselves (`$PY -m dashboards.build_<NAME>_dashboard`; betting ROI takes
`--report`).

- None of them rebuilds a warehouse table, retrains a saved model or records a run. After new
  games are loaded, update the warehouse first (the runbook in section 1). For V2's numbers to
  cover them, also record a new run in the model notebook with
  `FEATURE_SET_VERSION = "v2"` (`RECORD_RUN`) and pin it
  (`model_runs.ADOPTED_V2_RUN_ID`, `model_store.ADOPTED_V2_ARTIFACT_ID`). When the pinned model
  was saved with a different holdout than the current one, also set `TEST_SHARE` in
  `dashboards/build_feature_power_dashboard.py` to that model's split (0.4 for the notebook's
  60/40 split), or the feature-power build stops on the holdout Brier check.
- The feature-power build opens the warehouse read-write, so nothing else can have the file
  open. It refreshes the three cached Statcast aggregates if they are out of date.
- Win explainer, betting ROI and feature power are also published as private artifacts (each link is
  in its section 2 row), and each is republished to the same link after every rebuild, `--reuse` included. `page build` has already
  removed the document wrapper, which the artifact service adds itself.

---

## 9. Known gaps and technical debt

1. **No model beats the market.** Figures are June–September walk-forward Brier; the full
   evidence is in `docs/markdown/model_optimization_2026-09-27.md` and
   `meta.model_experiments`. They were recorded before the 2026-10-04 rebuild that added the
   51 rain-shortened games and fixed one doubleheader's Retrosheet link; after it the
   Elo-anchored model scores 0.23973 against Elo's 0.24024 on 2017–2025 (Δ −0.00051, 6/8
   seasons), against 0.23979 / 0.24033 before.
   **After the 2026-10-11 changes to existing features** (Eastern calendar dates, the
   earlier-season empirical-Bayes prior, first-pitch ordering of player windows), re-measured
   that day: the Elo-anchored model scores 0.23959 against Elo's unchanged 0.24024 on
   2017–2025 (Δ −0.00066, CI −0.00142 to +0.00003, 6/8 seasons) and 0.23995 against 0.24068
   with 2026 (Δ −0.00073, CI −0.00142 to −0.00003, 7/9). The V2 ensemble averages 0.2413 per
   season on 2017–2025 and 0.2416 with 2026 on the experiment harness, same games (the run in
   `meta.model_runs` predates the change and reads 0.2414 / 0.2417). The opening line's margin
   over the Elo-anchored model is −0.00032 on 2022–23 and −0.00105 on 2024–25. The backtest and
   the other figures in this list were not re-measured, and the saved model artifacts were
   fitted before the change.
   - **Best model: the Elo-anchored compact model** (`elo_model.py`). Before that rebuild it
     scored 0.23818 on 2017–2021 and 0.24141 on 2022–2025, and 0.23980 on 2017–2025 against
     0.24033 for Elo alone (paired Δ −0.00055, 6/8 seasons).
   - **The V2 ensemble.** With the `stumps` walk-forward boosters (adopted 2026-09-27) it
     averages 0.2414 per season on 2017–2025 and 0.2417 with 2026 (the run recorded 2026-10-10
     in `meta.model_runs`), down from 0.2446 with the original
     `deep` boosters. It still adds nothing on top of the Elo-anchored model: its stacking
     weight is ≈ 0. v1 has not been re-measured since the booster change.
   - **The market.** The no-vig opening line alone beats the Elo-anchored model on 2022–2025
     games with odds (−0.00055 on 2022–23, −0.00109 on 2024–25), and the closing line is
     better still. Using the opening line as the model's prior or as a feature never beat
     the line by itself.
   - **The market at 6 hours out is already as good as the close (measured 2026-10-15).** On the
     4,660 June–September 2024–2026 games of the recorded V2 run (`cdbae570`), the median no-vig
     price of the Odds API books scores 0.24185 Brier 6, 5 and 4 hours before first pitch,
     0.24188 at 3, 0.24182 at 2, 0.24186 at 1 and 0.24176 at the close. V2 scores 0.24449, worse
     by +0.0026 at every lead (interval about +0.0015 to +0.0038, worse in all 3 seasons), the
     Elo-anchored model by +0.0018 and Elo alone by +0.0025. The market's late moves are real
     (it prices the posted lineups mostly 4 to 1 hours out) but too small to move Brier by more
     than about 0.0002. V2 knows the lineups and starters before a 6-hour market does and
     still loses there. A blend of V2 with the market helps at no lead. An independent rebuild
     from the raw price rows reproduced every number. Scripts and data:
     `data/research/model_vs_market_by_lead_2026-10-15/` (outside git).
   - **2025** was the hardest season for every forecaster: market 0.2447, Elo 0.2457.
   - **Backtest.** The 2024–2025 value-bet backtest still loses after the vig: in the
     probability band 0.4–0.6 with no minimum edge, V2 returns −6.2% on 1,338 bets and the
     Elo-anchored model −6.0%.
   - The model search, loss functions (Brier vs log loss), splines, interactions, recency
     weighting, recalibration and stacking were all tested without gain. The remaining
     headroom is information the model lacks, such as projected lineups (gap 2).
   - (Before the 2026-09-25 starter fix, the walk-forward read ~0.2428, because the old
     longest-outing starter leaked the result.)
2. **No live inference path.** `platinum.inference_set` is empty and there is no expected-
   lineup model (redesign Phases 5–6).
3. **Retrosheet events feed no features.** Weather (`gold.game_weather`, 40 columns) and
   umpire tendency (`gold.umpire_game` / `gold.starter_edge_share`, 11 columns incl. the pitcher-friendly flag) are in
   `platinum.game_features` but in no model: tested 2026-09-30, neither passed in the
   Elo-anchored model or V2 (`model_optimization_2026-09-27.md`, weather and umpire
   addenda).
4. **Full-sample constants** in starter handedness (§4): harmless, see item 26 (the as-of
   hand never disagrees where known; replacing it changed nothing). The graders and the
   tunneling scale are frozen on 2016–2021, so those seasons' grades are in-sample.
5. **Semantically different definitions** remain separate (§5): the flat FIP constant for
   team FIP, two starter rest features, starter platoon form without a season reset (not
   tested). The hitter and starter platoon-split definitions were corrected and tested in
   item 26, not adopted.
6. **Reproducibility limits.** Rounded SQL aggregates (notably `gold.swing_decision_lineup`) can flip at a rounding
   boundary between default-thread builds; order-deterministic aggregation
   (`sum(… ORDER BY batting_order)`) would fix it at the cost of a one-time change in those rows.
7. **scikit-learn deprecation.** `CalibratedClassifierCV(cv="prefit")` is deprecated in 1.6
   and removed in 1.8. It now lives in one place, `sports_core.model_search.calibrate_prefit` (warning
   silenced there). `FrozenEstimator` is a near-identical replacement (XGBoost's calibrated
   probabilities move ≤ 7e-8), not adopted yet to keep recorded results reproducible; switch
   it before upgrading.
8. **Back the warehouse up.** Every pitch of 2016–2026 was re-pulled on 2026-11-29 (item 37);
   those landing files are in `data/raw/statcast/`, gzipped, so the bronze loader (which reads
   `*.csv`) finds none and keeps `bronze.statcast_pitches` as it is. To reload them, decompress
   and run `--layers bronze --replace-statcast`. The 2026 files pulled on 2026-10-09 are in
   `data/raw/statcast_pulled_2026-10-09/`; the July pull of 2016–2025 is only in the warehouse
   backups. The Retrosheet game logs are no longer on disk (re-downloadable; the event files for
   2015–2025 are in `data/raw/retrosheet/events/`).
9. **Lineups are MLB's starting lineups** (`mlb_lineups.py`, since 2026-10-09). The Statcast
   check in `lineup_pipeline` gates the away leadoff and both starters, which catches a
   shifted or mislabelled lineup but not a single wrong name further down one. Retrosheet
   is the independent audit (`--compare`): on 2016–2025 it agrees on every batter in every
   slot. The 2026-10-04 audit's suspected Retrosheet error, 2025-09-02 SF@COL (`game_pk`
   776486, Adames and Chapman batting 3rd–4th where Statcast shows Schmitt and D. Smith), is
   not one: MLB's official boxscore lists the same starters. Neither came to bat: Schmitt
   and Smith replaced them and took the game's 3rd and 4th plate appearances.
10. **Retrosheet arrives after each season (closed for 2026 on 2026-12-21).** Retrosheet
    publishes a season once it ends; 2026 was loaded on 2026-12-21
    (`retrosheet.config.LAST_SEASON = 2026`, all 2,429 games matched exactly), so 2026 has the
    crosswalk, game-time weather and plate umpires. Only `gl2026.zip` and `2026eve.zip` were
    downloaded; the parsed 2026 game log was appended to the 2015–2025 rows already in bronze.
    During a season the weather and umpire quality gates count its games as
    `games_awaiting_retrosheet` instead of failing.
11. **Per-file reference docs predate the README-only rule.** `docs/markdown/file documentation/`
    holds 53 generated files. They are out of date for `run_models.py` (`season_table`), 20 of
    them still name the paths from before the folder move (`src/teams.py` and so on), and
    they are not kept current (the model notebook's file was regenerated when the V1 and V2
    notebooks were merged, 2026-10-18). Either fold
    their content into this README or delete the folder; the decision is open.
12. **Near-duplicate inputs.** With the 45-start starter window the model frame carried an
    exact duplicate pair, `teamSP_sc_csw_rate_diff` and `SP_csw_pct_std_diff` (r = 1.0). Since
    the 5-start window (2026-10-18, item 24) they differ (r = 0.865), and no pair is exact. Seven
    pairs of the 150 V2 inputs exceed |r| = 0.95 (for example `home_SP_stuff_plus_5` and
    `home_SP_stuff_plus_10`, r = 0.985; `teamOPS_rolling_avg_diff` and
    `teamwOBA_rolling_avg_diff`, r = 0.984; `elo_pre_diff` and `elo_prob_home`, r = 0.972). The
    feature-power dashboard lists them. Nothing has been removed: removing an input changes the model, and
    that needs the usual both-period test.
13. **Stability-based windows were tested and not adopted (2026-10-10).** Each windowed input
    was given the number of games at which its Cronbach's alpha first reaches 0.7, measured on
    team games (team rolling inputs, run differential for Pythagenpat) or starts (starter
    Statcast) over 2016–2021. Team-game windows ranged from 16 games (swing rate) to 156 (OBP),
    around the 45-game default; starter windows ranged from 2 starts (fastball effective speed)
    to 31 (xERA). Ten inputs were dropped: six that never reach 0.7
    (`teamxwOBAminuswOBA`, `teamxBA`, `teamBattingSweetSpotRate`, `teamSP_WHIP`,
    `teamSP_sc_hard_hit`, `teamSP_sc_barrel`) and four made redundant by the Stuff+ and
    Location+ windows. V2 walk-forward against the 45-game baseline: −0.00012 on 2017–2021
    (CI −0.00057 to +0.00032, 2 of 4 seasons) and +0.00016 on 2022–2026 (CI −0.00007 to
    +0.00040, 2 of 5). Recorded in `meta.model_experiments` as "stability windows (alpha 0.7)".
    A 60/40 model search on these 129 inputs picked CatBoost (holdout Brier 0.244022), saved as
    artifact `f72631a9dd2849719268116454bb2ddd`. Game by game on the 6,419 holdout games it is
    −0.00062 against the saved 139-input winner (day-block bootstrap CI −0.00129 to +0.00009),
    which does not change the walk-forward verdict.
    Limits: Stuff+, Location+ and lineup Swing Decision+ could only use windows that are already
    built (3, 5, 10 starts; 45 games or season), and `sp_matchup_xwOBA_diff` and `bp_fip_r30`
    kept their windows.
14. **Feature selection was tested and not adopted (2026-10-10).** On the 45-game inputs, each
    training fold dropped one input of every pair with |r| ≥ 0.95, then kept the inputs an
    L1 logistic regression gave a non-zero weight. Folds kept 9 to 56 of the 139 inputs. V2
    walk-forward against the full 139: +0.00055 on 2017–2021 (CI −0.00016 to +0.00130, better
    in 1 of 4 seasons) and +0.00028 on 2022–2026 (CI −0.00001 to +0.00059, 1 of 5). Recorded
    in `meta.model_experiments` as "feature selection (prune 0.95 + L1)". A 60/40 model search
    on the 51 inputs selected from the 9,628 training rows picked XGBoost (holdout Brier
    0.244569), saved as artifact `7f1d43c3078c4c768ab3d482944ed89f`. Game by game on the 6,419
    holdout games it is −0.00007 against the saved 139-input winner (day-block bootstrap CI
    −0.00057 to +0.00044): no measurable difference. The selection saw the labels of the
    search's own calibration and selection slices, so the winner choice is slightly
    optimistic; the holdout games were not used.
15. **The win explainer's finder found no missed margin signal (2026-10-13).** The pieces' own
    lag-1 histories predict some pieces better than the model's inputs (strikeouts most) but
    add nothing to the run margin (−0.16 points of R², interval −0.31 to −0.00) or to picking
    winners, for the 139-input baseline or the 493-input set. See "Win explainer". Leads it
    left open: contact quality is 29% of the margin and at most 3% predictable; the bullpen's
    pieces are anticipated far less than the starter's (since tested as bullpen availability,
    item 16, not adopted); results on contact against the starter show a small repeatable
    part (R² 0.4% from history). The other two are untested.
    One thing the screen showed in passing: a plain ridge model of the win label on the 139
    inputs scored 0.23844 on 2017–2021 and 0.24215 on 2022–2026, against 0.24038 and 0.24254
    for the recorded V2 ensemble run on the same 14,242 June–September games (−0.00194,
    interval −0.00304 to −0.00079, 4 of 4 seasons; −0.00038, interval −0.00106 to +0.00032,
    4 of 5). It was
    then registered as an experiment (`ridge linear model`, `v2` suite, 2026-10-13) and scored
    under the protocol against the stumps ensemble on June–September: −0.00185 on 2017–2021
    (6,381 games; interval −0.00296 to −0.00075; 4 of 4 seasons; passes the rule) and −0.00031
    on 2022–2026 (7,861 games; interval −0.00099 to +0.00041; 4 of 5; does not pass). Not
    adopted: the rule needs both periods. It was registered after the screen had shown this
    result on these same seasons, so the first period is not a fresh test, and the
    confirmation period is the one that failed. A fit on the 9,628 training games is saved as
    artifact `9ac7b7cc08b14c70a5ca5e44427df99e` (holdout Brier 0.243587 on 6,419 games).
16. **Bullpen availability was tested and not adopted (2026-10-13).** `src/players/bullpen_availability.py`
    rebuilds each bullpen from the pitch data: who is on hand, how rested each reliever is,
    and how good the rested ones are (module table above). Five home-minus-away columns in
    three groups were added to the Elo-anchored model (`bullpen_compact`) and to the V2
    ensemble (`bullpen_v2`); Brier difference against the same model without them, 2017–2021
    then 2022–2026:

    | Variant | Elo-anchored model | V2 ensemble |
    |---|---|---|
    | rest (`bp_rested_share`, `bp_pitches_3d`) | −0.00001, +0.00004 | −0.00004, +0.00007 |
    | roster quality (`bp_full_xwoba`) | −0.00005, −0.00014 | −0.00001, −0.00008 |
    | available quality (`bp_avail_xwoba`, `bp_fatigue_xwoba`) | +0.00015, −0.00019 | +0.00008, +0.00005 |
    | everything | +0.00013, −0.00015 | +0.00001, −0.00000 |

    No variant passes in both periods in either model. One passes in one period only
    (available quality in the Elo-anchored model, 2022–2026: interval −0.00037 to −0.00000,
    4 of 5 seasons) after being worse in 2017–2021 (+0.00015). Among sixteen comparisons, one
    passing on its own is weak evidence, which is why the rule asks for both periods. Every
    difference is within 0.0002. The rest effect itself is
    real and large (a reliever who threw 26–35 pitches yesterday is used about a fifth as
    often as a rested one), but it separates the two teams of a game very little. Home minus
    away, the rested share has SD 0.14, and the quality that availability adds or removes
    (available minus everyone on hand) has SD 0.004 of xwOBA, a third of the spread in roster
    quality itself (0.012). Both models already see bullpen quality through their own inputs
    (`bp_fip_diff`, `bp_fip_r30_diff`; V2 also has `bullpen_ip_5g_diff`, `bp_kbb_pct_diff`,
    `bp_hr9_diff` and `bp_whip_diff`). The tests cannot tell the new columns' effect from
    zero. The tables stay in the warehouse for analysis; nothing reads them but the two
    suites. Fits with all five columns are saved as artifacts
    `7a071557fcb84edda14d130a309da502` (V2 stumps ensemble, 144 inputs, holdout Brier
    0.243692 on 6,419 games) and `9659021ae1a042fbbe1c876718e7111e` (Elo-anchored, 18 inputs,
    0.243132 on its own 9,718-game holdout, which includes April and May).
    Checks: an independent pandas recomputation from the written rules matched all 208,708
    appearances, 492,336 reliever rows (unrounded) and 48,590 team-games; it first found a
    look-ahead in the SQL (a reliever who never pitched again was dropped from the bullpen
    at once), fixed before any model was run. After the build, the two suites and the saved
    fits, 97 of the other 101 tables and views were identical to the backup (55.7 million rows
    compared both ways) and four `meta` tables had only gained rows: `build_state` 4,
    `dq_results` 28 (two builds), `model_experiments` 20, `model_artifacts` 3. Backup taken
    first: `data/warehouse_backup_pre_bullpen_2026-10-13.duckdb`.
    The model notebook's v2 mode (the V2 notebook until 2026-10-18) has used the five columns since 2026-10-13 (`BULLPEN_GROUPS`), by the
    user's choice and against this result; the pre-registered baselines and the recorded
    runs before that date do not include them.
    Open: the four tables are not in `warehouse.WAREHOUSE_CONTRACTS`, so `--validate` lists
    them as undocumented, as it already does 18 others (the odds, schedule and first-pitch
    tables). Adding them is an edit to `src/warehouse/warehouse.py`, which marks most tables stale
    (§1, freshness), so it is left for the next planned rebuild. (Done 2026-12-01: the four
    tables and the 18 others are in `src/warehouse/contracts.py`.)
17. **No model is profitable to bet; two price-shopping rules beat the closing line, by too
    little to use (2026-10-15).** The goal was a strategy that makes money after the
    bookmaker's margin. The work is archived outside git in
    `data/research/betting_edge_2026-10-15/`: the protocol (`edge/PROTOCOL.md`), the data build
    (`edge/build.py`), the evaluator (`edge/common.py`, `edge/confirm2.py`), the seven strategies
    (`edge/strategies/`, each file states its rule, information timing and fitted constants),
    every family's analysis scripts (`edge/work/`), the three verification folders
    (`edge/verify/`) and the sealed 2025–2026 data (`edge_sealed/`, SHA-256 in
    `confirmation.relative.sha256`). From `edge/`, `python confirm2.py ../edge_sealed/confirmation`
    reproduces `confirmation_result.json` exactly (checked 2026-10-15).
    - **Protocol.** Strategies were built on 2017–2024 only. Per-book prices (The Odds API, 6
      books, at 360, 180 and 60 minutes before first pitch and at the close) exist for 2024
      alone (2025–2026 add Fanatics); SBR consensus prices for 2021–2024. Constants were hard-coded and the files frozen
      by SHA-256; only then was the 2025–2026 data built and sealed, and each strategy run on it
      once. The evaluator looks up every price and settles every bet itself (moneyline ties
      void, totals void on games that were not regulation games, pushes on whole-number lines).
      Two tests, each with a calendar-day bootstrap and a Holm correction over all seven
      strategies: **ROI-profitable** (ROI above 0) and **CLV-confirmed** (mean closing-line
      value above 0 against both the proportional and the additive no-vig consensus close). The
      close was checked first: on the 2021–2024 SBR closes the slope of the result on the
      closing log-odds is 1.012 ± 0.054 and no intercept differs from 0, so mean CLV estimates
      expected ROI. Two seasons cannot show a 1% edge in ROI (standard error about 6–14%), which
      is why the CLV test was added (before any 2025–2026 result was computed).
    - **The models add nothing beyond the market.** In a logistic of the result on the closing
      log-odds plus the model's disagreement with them, the disagreement coefficient is null for
      V2 (−0.12, interval −0.48 to +0.24, SBR close 2021–2023), the Elo-anchored model (−0.13)
      and Elo (+0.03), and again on 2024. The totals model's coefficient was positive on
      2021–2023 (0.20 ± 0.10) but 0 in 2022 and in 2024 (−0.01 ± 0.26 against the book
      consensus close); a blend weight fitted on 2021–2023 made 2024 worse than the market
      alone. No model-based strategy survived selection. The only model input left in a
      strategy is Elo, as a predictor of where the line moves.
    - **Fixed rules lose without line shopping.** 221 category rules on the SBR closes (home or
      away, favourites, price bands, overs or unders, parks, months, weekdays) all lose
      overall; the 3 that were positive in every season match what chance gives (3.0 on
      average if the close is fair). The best price across the 6 books of 2024 still carries a margin
      of about 2.5–2.75%, and every structural side loses against it.
    - **Results on 2025–2026** (1 unit per bet, 95% intervals in brackets):

      | Strategy | Rule | Bets | ROI | CLV proportional / additive | Verdict |
      |---|---|---|---|---|---|
      | `early_entry_1` | moneyline 6, 3 or 1 hours out, at a price that beats the predicted close (leading-book gap, Elo, momentum) under both de-vigs | 339 | −0.3% [−10.8, +10.0] | +0.72% [+0.40, +1.02] / +0.48% [+0.16, +0.80] | CLV-confirmed |
      | `market_structure_2` | moneyline 1 hour out, best price 0.5% above the books' median additive fair price | 97 | +5.3% [−17.0, +27.2] | +1.23% [+0.89, +1.60] / +0.80% [+0.56, +1.04] | CLV-confirmed |
      | `market_structure_1` | same-moment arbitrage across books, moneyline and totals | 70 pairs | +1.37% [+0.50, +3.16] | not meaningful for pairs | ROI-profitable |
      | `early_entry_2` | totals 6, 3 or 1 hours out, at the modal line, against the predicted close | 209 | +8.7% [−4.7, +21.6] | +0.22% / +0.23% | neither |
      | `totals_close_2` | totals 1 hour out against a predicted close | 47 | +18.9% [−8.8, +45.6] | +0.59% [−0.03, +1.16] / +0.58% | neither |
      | `totals_close_1` | totals at the close, price shopping with a parity-aware run distribution | 178 | +1.2% [−12.1, +15.0] | ROI test only (lead 0) | neither |
      | `ml_close_1` | moneyline at the close, best price against the consensus | 436 | −9.0% [−20.2, +1.8] | ROI test only (lead 0) | neither |

    - **Adversarial checks** (one per surviving strategy, each trying to refute it; all three
      "hold with caveats"). Every result reproduced exactly from the raw Odds API snapshots, and
      no bet used a later price. The caveats decide the practical answer:
      - *Speed.* The bet prices are outliers that do not last. For `early_entry_1`, 38% were
        worse at the same book 15 minutes later; bet at that later price the CLV is −0.56% /
        −0.79%. A constant-hazard model puts the additive edge at +0.27% with 2 minutes of
        delay and about 0 at 5. For `market_structure_2`, 30 of 97 prices were gone 15 minutes
        later (they carry 46% of the CLV); 15 minutes late the CLV is −0.17% additive.
      - *Soft books.* 71% of `early_entry_1` bets and 56% of `market_structure_2` bets are at
        BetRivers, at prices a median 4.65% better than the other books for `early_entry_1`.
        That is the profile that gets an account limited, and which state the feed's BetRivers
        prices come from is unknown.
      - *De-vig method.* Under a power de-vig the CLV is +0.36% [+0.03, +0.69] for
        `early_entry_1` and +0.57% [+0.28, +0.84] for `market_structure_2`.
      - *Weakening.* `early_entry_1` is +0.72% in 2025 and +0.31% [−0.11, +0.72] in 2026
        (additive). About 40% of its additive CLV comes through the Elo term; Elo's starter
        adjustment uses the actual starter, but that part is worth only about 0.08 points.
      - *A pricing window.* From 2026-07-31 to about 2026-09-08 four books quoted moneylines at
        about a 2% margin instead of 4–4.6% (Hard Rock's August "10¢" promotion is public; the
        other three are unexplained). 40 of the 97 `market_structure_2` bets and 40 of the 70
        arbitrage pairs fall in it. `market_structure_2` outside it: +0.93% additive.
      - *Arbitrage.* One glitched quote (a BetRivers total of 11.0 shown for one snapshot a
        minute before first pitch; the game ended on 11) supplies 0.54 of the 0.96 units. The
        locked-in margin over all 70 pairs is 0.63%; 15 of the 31 close-time pairs were priced
        after the scheduled start; none survives losing its better-priced leg. Pairs priced
        before the start, held 15 minutes or more and on the same line: 23 pairs, 0.49%.
    - **What it is worth.** At 1 unit a bet and perfect execution at the snapshot price,
      `early_entry_1` (about 170 bets a season) expects about +0.6 to +0.8 units a season
      against a season standard deviation of 13–14 units; `market_structure_2` (about 49 bets)
      expects +0.13 to +0.39 units against 7.7; clean arbitrage about +0.06 units. A 0.5% edge
      needs on the order of 100,000 bets to show in results. Realising any of it needs funded
      accounts at up to seven books in one state, a real-time odds feed, bets placed within a minute
      or two, and books that do not limit the account. Conclusion: the market's close is
      efficient against everything this project has. The price differences between books are
      real but are not a usable income; nothing from this research was moved into `src/`.
    - **Returns at the best price, by hour (2026-10-16, best-line returns dashboard).** Every
      book, June–September 2024–2026, any edge above 0, one unit per game:

      | Model | Return, 6 h to close | Beat the close by |
      |---|---|---|
      | V2 ensemble | −5.3% to −6.1% (each interval below 0) | −1.9% to −2.2% |
      | Elo-anchored | −4.2% to −5.5% | −1.6% to −2.2% |
      | Elo alone | −3.3% to −4.6% | −2.1% to −2.3% |
      | No skill (both sides of every game) | −2.3% to −2.6% | −2.3% to −2.6% |
      | Totals model | −1.9% to −2.7% | −2.8% to −3.2% |
      | Compact totals model | −0.4% to −1.7% (intervals include 0) | −2.8% to −3.0% |
      | No skill, totals | −2.9% to −3.1% | −3.0% to −3.2% |

      No hour is better than another beyond noise, and no model beats the no-skill baseline on
      closing-line value by more than about 0.9 points: the totals models' better-than-baseline
      returns come with the baseline's closing-line value, so they are luck. The models use
      game-time lineups and starters at every hour, which flatters the early hours. An
      independent rebuild from the raw price rows and an adversarial review reproduced every
      figure. Rebuilt the same day after the totals model's resumed-game rule (one 2026 game
      out of its frame) and another session's 10:08 rebuild of the 2026 starter Stuff+ and
      tunnel scores: only 2026 predictions of the totals models and the Elo-anchored model
      moved, and only the two ranges above changed (Elo-anchored −4.3% → −4.2% at best, totals
      model −2.0% → −1.9%); every closing-line figure rounds the same.
18. **Data sources that could still help (researched 2026-10-16).** The report
    `data/research/reports/Data sources for a betting edge.md` (notes in
    `data/research/research_notes/`, outside git) builds on `data_sources_research_2026-09-30.md`.
    Its answer: more baseball inputs are unlikely to help, because the published evidence and this
    project's tests agree the full-game close is efficient. What remains documented as
    inefficient is price behaviour (overreacting intraday moves, books lagging a sharp price) and
    derivative markets. Its order of next steps:
    1. A free test of whether open-to-close moves are reversed by results, on the data already held.
    2. Probe whether The Odds API archive holds Pinnacle, BetOnline/LowVig and the US exchanges
       (Kalshi, Polymarket) for MLB. Not yet checked; it costs about 10 credits per snapshot.
    3. Pinnacle's 2016 MLB lines from the free `pinnacle.data` R package.
    4. Kalshi and Polymarket price history, from free APIs.
    5. A self-built poller for lineups, probable pitchers and umpires from 2027, because no source
       sells their publication times.
    6. A live push odds feed, for 2027 only.
    7. Derivative-market odds history: first five innings, team totals, alternate lines.
    8. Weather forecasts as they were issued (IEM MOS, HRRR), not the observed weather.

    9. A FanGraphs membership ($80 a year): preseason projection archives only, so a nightly
       rest-of-season capture would start in 2027.

    Bat tracking, fielding and framing leaderboards (revised after the fact), betting splits and
    umpire tendencies (the 2026 challenge system changed the zone) rank low; jet lag is worth one
    cheap test. 2025–2026 are spent as a confirmation set, so a new strategy needs 2027 data to
    confirm.
    From 2026 Statcast measures `plate_x`, `plate_z`, `sz_top` and `sz_bot` differently, which can
    shift location and zone features trained on 2016–2025 (not yet checked).
19. **Statcast changed its plate location and strike zone in 2026 (measured 2026-10-16; plan
    step 1 applied the same day).** Savant's CSV documentation says that from 2026 `plate_x`/`plate_z` are measured at
    the middle of home plate instead of the front, and that `sz_top`/`sz_bot` are each batter's
    automated (ABS) zone (`data/research/reports/Data sources for a betting edge.md`). The
    warehouse confirms both:
    - **Plate plane.** Each pitch's 9-parameter fit was solved for its height at the front of the
      plate (y = 17/12 ft) and at the middle (y = 17/24 ft). Stored `plate_z` matches the front
      in 2017–2025 and the middle in 2026, both to a median 0.0025 ft. (2016's fit starts at the
      release point, not at 50 ft; solved from there it matches the front too, missing the stored
      plate location by a median 0.004 ft.) Moving a 2026 pitch back to
      the front raises it by 0.96 in on average (1st–99th percentile 0.42–1.71 in; four-seamers
      0.69 in, curveballs 1.45 in) and moves it up to 0.6 in toward the pitcher's arm side. A
      constant shift would leave 0.30 in RMS error. For the same pitcher and pitch type, 2026
      pitches sit 0.84 in lower than in 2025 as stored, and 0.09 in higher once moved back
      (2024→2025: +0.27 in).
    - **Zone limits.** In 2026 every batter has one `sz_top`/`sz_bot` pair for the whole season,
      at 53.5% and 27% of one height; the ratio is 1.9815 on every pitch. Before 2026 the zone
      varied from pitch to pitch, with a median within-batter SD of 0.07 ft. For the 381 batters
      with 300+ pitches in both seasons, the ABS top is 2.55 in lower and the bottom 0.29 in
      higher, so the zone is 2.84 in shorter. The change in the top varies by 1.56 in (SD) from
      batter to batter. Height explains 42% of a batter's pre-2026 zone top; his previous season
      explains 85%.
    - **The zone change is a rule change, not only a new measurement.** On takes, the stored
      2026 zone matches the umpire's ball/strike call 95.0% of the time. The 2025 zone matched
      92.9%, and so does a 2026 zone rebuilt the old way. Takes over the middle of the plate that
      were above the batter's ABS top (plus a ball's radius) but inside his old zone were called
      strikes 71% of the time in 2025 and 47% in 2026. The Gameday `zone` column uses the same
      rule in both seasons (the zone padded by a ball's radius, 99.86% agreement); only its
      inputs changed.

    **Effect on the data.** League zone% fell from 50.6% (2025) to 47.5% and chase% rose from
    28.1% to 30.3%. The largest year-to-year moves in 2021–2025 were 1.1 and 1.5 points. The
    comparison below restates 2026 under the 2025 definition: the plate moved to the front, each
    batter's previous-season mean zone (a height fit for batters new in 2026), and `zone`
    recomputed. Under it, 2026 reads 52.5% and 27.5%: pitchers also threw more pitches inside the
    old-style zone. Rebuilding 2025 from 2024 zones the same way reproduces its zone% (50.60% vs
    50.58%). It adds noise to the team zone% difference, however: an SD of 0.004, 31% of the
    input's own SD.

    **Effect on the model inputs.** The table compares 2026 June–September (1,542 games) as
    stored with the 2025 definition. Sampling noise is the input's standard error from its window
    (binomial for team rates; start-to-start or game-to-game SD over √window for the graded
    scores, and over about eight hitters for lineups).

    | Inputs | 2025 definition − stored | Beyond noise? |
    |---|---|---|
    | Team zone%, z-swing% and chase% differences (6, V1 and V2) | Mean 0. Per-game SD is 0.40–0.78 of the sampling error. r = 0.84 (batter zone%) to 0.99. | No |
    | Starter Stuff+ 5/10 (4) | SD 0.28–0.30, or 0.3–0.4 of the sampling error; r = 0.997 | No |
    | Starter Location+ 5/10 (4) | SD 0.33–0.36, or 0.66–0.87 of the sampling error; r = 0.91 | No |
    | Lineup Swing Decision+ over 45 games (8, V1 and V2) and the season (8, V1) | Levels move: decision quality +0.6, chase +1.1, two-strike +0.7, take quality −1.3. That is 1.2–3.1 times the sampling error and 0.6–1.3 training SDs. | Yes |
    | Lineup decision quality over 10 games (2, V1) | +0.6, or 0.6 of the sampling error | No |
    | Starter tunneling (8, V1) | −1.46 on every start (stored 2026 is inflated), 0.15 training SD | No, but systematic |
    | Elo-anchored `sp_stuff_plus_diff` | SD 0.19 against a training SD of 5.06; r = 0.9993 | No |

    No model notices. Scoring 2026 June–September with every input restated changes the Brier of
    the saved V2 CatBoost winner (trained on 2016–2022) by +0.00001 (95% CI −0.00007 to
    +0.00010). The saved V2 MLP moves by +0.00030 (CI −0.00008 to +0.00068), and the
    Elo-anchored model's walk-forward by −0.000004. The frozen graders fit 2026 outcomes best
    with the stored zone-relative inputs:
    - Location+ log loss: 1.03039 as stored, 1.03182 under the 2025 definition, and 1.04045 with
      the plate moved to the front while keeping the ABS zone.
    - Swing Decision+ mean squared error: 0.046234, 0.046306 and 0.046253 in the same order.

    Stuff+ uses the plate only to bin its approach-angle residuals, and it fits slightly better
    with the plate at the front: 1.50198 → 1.50194. As stored, 2026 `vaa_adj` is biased by
    +0.087°.

    **Plan.** Step 1 was applied on 2026-10-16; steps 2, 3 and 5 are open.
    1. **Move only the plane-dependent physics back to the front of the plate, from 2026 on
       (applied 2026-10-16).** `pitch_trajectory.plate_at_front_sql` adds the exact per-pitch
       displacement between the middle (`PLATE_MIDDLE_FT`, 8.5 in) and the front
       (`PLATE_FRONT_FT`) along the pitch's own 9-parameter fit, from
       `PLATE_AT_MIDDLE_FIRST_SEASON` (2026). Earlier seasons return the stored column itself, and a
       2026 pitch without a fit gets NULL (one pitch, which has no approach angle or commit point
       either). The helper is used in two places:
       - `pitch_plus.pitch_features_sql`, for the approach-angle residual bins (`_vaa_bin`,
         `_haa_bin`, `_plate_x_pit`). The Location+ inputs keep the stored plate.
       - `pitch_tunnel.pitch_shapes_cte`, for the plate position behind the late break.

       **How it was applied.** The warehouse was backed up to
       `data/warehouse_backup_pre_plate_front_2026-10-16.duckdb`. The change was then built into
       a copy with `BASEBALL_DUCKDB_THREADS=1`, running runbook steps 8, 13, 9
       (`--table pitcher`), 15 and 16. Every quality gate passed, and the verified copy was
       installed as the live file.

       **What the diff against the backup found.** Every table was compared, all 99 of them.
       Every row of 2016–2025 is identical, and 89 tables did not change at all. Seven tables
       changed, in 2026 rows only. Three `meta` tables also changed: the build state of those
       seven was updated, and the quality results and run log gained rows without altering any
       old one. The seven tables:
       - `gold.pitcher_game_plus`: `stuff_plus` moves with a per-start SD of 0.38; Location+ is
         unchanged.
       - `gold.pitcher_rolling_plus_metrics`: the rolling Stuff+ columns move with an SD of
         about 0.3.
       - `gold.pitch_tunnel_game` and `gold.pitch_tunnel_rolling`: the overall score falls by
         1.48 on average and the percentile by 2.8; 56 starts change their best pair.
       - `gold.pitcher_game_stats` and `platinum.lineup_features`: the `*_eb_stuff` priors move
         by at most about 0.001.
       - `platinum.game_features`: 42 Stuff+ and tunneling columns change. Its `_built_at`
         timestamp also differs on every row.

       The new values agree with the independent in-memory regrade above (per-start Stuff+
       r = 0.999999, largest difference 0.08). The remaining differences come from the front
       plane: the code uses 1.417 ft and the regrade used 17/12 ft, which moves 118 of 714,138
       pitches across a bin edge. In the in-memory test, the saved CatBoost and MLP moved by
       +0.000001 and −0.000003 Brier. Main-checkout code older than this change sees the seven
       tables as stale; rebuilding them with that code would undo the change.
    2. **Keep the stored zone and plate wherever they are compared with the zone.** That is
       `sz_top`, `sz_bot` and `zone`, plus the stored plate coordinates, in:
       - team plate discipline (`statcast_aggregates`);
       - Location+ and Swing Decision+;
       - `batter_rates` / `player_slots` chase and zone-swing;
       - `umpire`;
       - `stat_stability`, whose `sz_top`/`sz_bot` measures are constant per batter from 2026.

       They describe the zone being called. Restating 2026 into the old frame would hide a real
       2-point chase rise, and both graders fit worse with it. Rebuilding zones from height is
       not needed for 2026: they already are height-based. Doing it for earlier seasons is not
       possible yet. Only 13.5% (2016) to 92% (2025) of pitches have a batter with a measured ABS
       height, although on those pitches an ABS-style zone matches 2025's calls nearly as well
       as the operator zone (92.80% vs 92.90%).
    3. **Record 2026 as a change of regime.** Against 2025, zone% is −3.1 points, chase% +2.2,
       and lineup Swing Decision+ chase −0.9; the largest earlier year-to-year move was 0.7. The
       location graders were frozen on 2016–2021, before the called zone moved. No restatement
       of their inputs can teach them that high pitches are now balls. Refitting them on ABS
       seasons is a decision for after 2027.
    4. **Correct the stale text** in `pitch_trajectory.PLATE_FRONT_FT` (done with step 1).
    5. **Retest after the rebuild.** Rerun the V2 walk-forward and the Elo-anchored model. The
       helper's own tests are in `tests/test_pitch_trajectory.py`, and the warehouse-level check
       is the diff in step 1.
20. **Multi-threaded DuckDB builds corrupted the earlier-season window sums (found and fixed
    2026-10-17).** A copy of the warehouse built with `BASEBALL_DUCKDB_THREADS=4` had 124 wrong
    `oppo_pct_eb` cells in `gold.batter_swing_game` (batter 608324, 2019, off by 0.017 to 0.048).
    Rebuilt from the same inputs on DuckDB 1.5.4 at 4 threads, the table was wrong in 6 of 91
    builds; the single-threaded live build is correct. Every failure had the same shape: one to
    ten `_eb` columns of one batter-season were wrong from some game to the end of that season (up
    to 0.075 on a share, 1.84 mph on bat speed), while `_std`, `_r15`, `_r30` and `_career` were
    right. The wrong values came from the earlier-season sums (`w_prior`, `RANGE BETWEEN UNBOUNDED
    PRECEDING AND 1 PRECEDING`), which DuckDB evaluated in one window operator with the career
    window because their sort orders share a prefix. The same batter-season could fail again in a
    later build (621493 in 2025, twice); which columns failed varied. No single wrong frame
    reproduces the values, so the fault is inside DuckDB's parallel window evaluation. No matching
    DuckDB issue, and no fix in 1.5.5–1.5.6, was found.
    - **The fix.** The earlier-season sums no longer use a RANGE window.
      `batter_rates.earlier_season_sums_sql` sums each count per (player, season), rolls the
      season totals with a ROWS frame ending one season back, and joins them to the game rows;
      `prior_sums` and `rate_prior_sums` name the sums, and `window_sum_columns` no longer emits
      them. The frame and the NULL handling are unchanged. Checked read-only against live:
      `gold.pitcher_game_stats` is identical on one thread; on `gold.batter_game_stats`, 5 half-unit
      ties in `_eb` columns round the other way (the unrounded values move by about 1e-16). Thirty
      four-thread builds of each table had no cell off by more than one rounding unit, while the
      old SQL failed 4 of 30 four-thread builds of the batter table. The builds are about 15%
      faster.
    - Before the fix, three rewrites of `w_prior` were tested on the swing table at 4 threads: the
      same GROUP BY approach (0 of 60 builds wrong), a `GROUPS` frame in the same sort (0 of 50)
      and a separate sort (0 of 40), against 6 of 91 for the RANGE window (pooled one-sided Fisher
      p = 0.003). Production at 8 threads (0 of 15) and 2 threads (0 of 10) did not fail, which is
      too few builds to rule those settings out.
    - **Live was not affected** (checked 2026-10-17, read-only, before the fix).
      `gold.batter_game_stats`, `gold.pitcher_game_stats`, `gold.bullpen_game_stats` and the eight
      ROWS-window tables (swing decision rolling and lineup, rolling Stuff+, tunnel rolling, the
      four bullpen-availability tables) were bit-identical to single-threaded rebuilds.
      Independent pandas recomputations match `gold.batter_game_stats` (83 columns, 41.0M
      values), `gold.pitcher_game_stats` (27 columns, 1.25M) and `gold.batter_swing_game` (78.5M).
    - **Rebuilt (2026-10-17).** The fix changed the code fingerprint, so 13 tables read as stale:
      the batter, pitcher and bullpen tables, the four bullpen-availability tables, the five
      swing-timing tables (item 21 uses the same sums) and `platinum.lineup_features`. All were
      rebuilt on one thread from main (backup
      `data/warehouse_backup_pre_prior_rebuild_2026-10-17.duckdb`). Only the predicted rounding
      ties changed: 5 cells of `gold.batter_game_stats` (`woba_eb` ×2, `woba_vs_L_eb`, `xba_eb`
      by 0.0001, `exit_velocity_eb` by 0.01) and the 4 `platinum.lineup_features` cells built
      from them. The other 11 tables kept identical contents, and no other table changed.
21. **Swing-timing features were tested and not adopted (2026-10-16).** The question was whether
    a hitter's handling of velocity and pitch types, his contact and its quality, and direct swing
    measurements predict pre-game win probability. `src/pitch_metrics/swing_timing.py` builds them (module table
    above); the tables were built and tested on a copy of the warehouse.
    - **What Statcast measures.** No column says a swing was early, on time or late.
      - *Directly measured on the swing (bat tracking).* Coverage is 0% of swings before 2023,
        42% in 2023 (second half), 93% in 2024 and 97% in 2025–26. The fields are bat speed,
        swing length, attack angle and direction, swing-path tilt, and the contact point
        (`intercept_ball_minus_batter_pos_y_inches`: how far in front of the batter the ball is
        met). `miss_distance` exists only in 2026 (23% of swings, stored as text) and is not used.
      - *Measured pitch outcomes* (swings, whiffs, fouls, exit velocity), sliced by velocity
        band, pitch family, count and zone. Coverage is 99–100% of pitches every season, and
        exit velocity 97–99.7% of batted balls.
      - *Timing proxy.* Spray direction (94–100% of batted balls) is validated against the
        measured contact point on 2024–26 batted balls. The ball is met 34.5 in in front of the
        batter when pulled, 28.8 to center and 23.4 to the opposite field, and spray angle
        correlates 0.63 with the contact point ball by ball. Faster fastballs are met deeper:
        25.6 in under 93 mph, 23.9 at 93–96, 22.3 at 96+. A single pulled ball is not proof of
        being early: location and intent confound it.
    - **Velocity and pitch labels over time.**
      - No measurement break shows in 2016→2017: the same pitchers' four-seamers lost 0.26 mph,
        as they lost 0.30 the next year.
      - The 2020 switch to Hawk-Eye shows as +0.09 mph for the same pitchers from 2019 to 2021,
        against an expected decline, and as +0.19 ft of extension.
      - League velocity also rises: four-seamers or sinkers at 96+ were 13.6% of those pitches
        in 2016 and 29.8% in 2026.
      - Bands are fixed (the speed the batter faces), and each rate shrinks toward the previous
        season's league rate, which follows the drift. Nothing is harmonised.
      - The sweeper code grew from 0.2% to 8.3% of pitches as sliders shrank, so rates use
        pitch families.
    - **Features.** There are 38 batter rates, each a count over a stated denominator, with
      denominators as follows:
      - *Velocity bands:* swings per pitch, whiffs per swing and hard-hit per batted ball, for
        each band.
      - *Pitch families:* whiffs per swing and hard-hit per batted ball for each of six
        families.
      - *Direction (proxy):* pull and opposite-field shares of tracked non-bunt batted balls,
        including the opposite-field share on 96+ fastballs and the pull share on breaking
        balls.
      - *Count and location:* two-strike whiffs per swing, zone contact per in-zone swing,
        whiffs per swing at fastballs in the top third of the zone or above it, and chases at
        96+ fastballs.
      - *Bat tracking:* nine means and shares (see "What Statcast measures").

      Contact per swing is 1 − whiff; in-play contact is not separate. Fouls per swing, in any
      band and with two strikes, never reach alpha 0.5 within a season (at most 0.38–0.47), so
      they were dropped.
    - **Windows, shrinkage and leakage.** Windows are the batter table's (season, last 15 and
      30 games, career, empirical Bayes), all lag-1 and ordered by first pitch.
      - Shrinkage weights are each rate's alpha = 0.5 point, measured on 2016–2021 (bat
        tracking on 2023–24). Velocity whiff stabilizes at 25–27 swings, hard-hit at 37–40
        batted balls and zone contact at 34 swings. Bat tracking stabilizes within 2–15 swings,
        because it is measured on the swing itself.
      - The league target is the latest earlier season's. Only a rate's first season (2016;
        2023 for bat tracking) uses its own, a within-season look-ahead at the league level only.
      - **Starter mix:** the previous 10 starts only.
      - **Lineup table:** batting-order-weighted means (NULL below 7 hitters), each hitter's
        expected whiff rate against the opposing starter's mix, home minus away, and per-slot
        columns for three metrics (54 columns).
      - **Coverage:** about 100% of games every season, and bat tracking 0% before 2023, 44% in
        2023 and 100% from 2024.
    - **Verification.**
      - An independent pandas recomputation from the definitions (not the SQL) matched 60
        random batters (1,735,958 values), all 48,590 starter mixes and all 24,295 lineup rows
        × 99 columns: zero value or NULL-pattern differences.
      - Each checker caught every error planted in it.
      - 21 of 22 mutations of the module are caught; the survivor is an equivalent change.
      - There are 28 tests (38 with item 22's).
    - **Results.** Pre-registered suites `swing_compact` (Elo-anchored model) and `swing_v2`
      (V2 ensemble), standard protocol, June–September. Brier difference against the same
      model without the columns, with the 95% calendar-day interval and the seasons improved,
      on 2017–2021 (4 seasons) then 2022–2026 (5):

      | Variant | Elo-anchored model | V2 ensemble |
      |---|---|---|
      | velocity (4 columns) | +0.00025 (1/4), +0.00017 (0/5) | −0.00005 (2/4), +0.00002 (2/5) |
      | contact and direction (5) | +0.00013 (1/4), +0.00014 (1/5) | −0.00000 (3/4), −0.00006 (3/5) |
      | starter matchup (2) | −0.00003 (3/4), +0.00006 (2/5) | +0.00001 (1/4), +0.00006 (2/5) |
      | all three (11) | +0.00020 (2/4), **+0.00042** [+0.00013, +0.00072] (0/5) | +0.00008 (1/4), +0.00001 (3/5) |
      | per-slot columns (54) | **+0.00323** [+0.00184, +0.00468] (0/4), **+0.00084** [+0.00030, +0.00136] (0/5) | +0.00036 (1/4), +0.00005 (2/5) |

      - No variant meets the adoption rule in either model.
      - The baselines reproduce the recorded ones: V2 0.24028 / 0.24246, Elo-anchored
        0.23794 / 0.24159.
      - Every V2 season moves by 0.0002 or less except for the per-slot columns, which are the
        only clear harm, as with `player_v2`
        (`docs/markdown/PLAYER_SLOT_FEATURES.md` §6.3).
      - The intervals in bold exclude zero, and all exclude a gain.
    - **Bat tracking**, which cannot enter the standard protocol (no data before 2023), was
      tested in two stages on its own seasons:
      - *Players.* Added to the existing batter rates, it improves the prediction of a batter's
        next-30-game xwOBA by 1.5 points of R² (interval 0.6 to 2.9, fitted on 2024, scored on
        2025–26). Velocity and pitch-family rates make the same prediction worse (−0.3 and −0.8
        points). Pitch-family rates do predict future whiff rate (+0.5 points, interval 0.1 to
        0.8).
      - *Games.* The four lineup bat-tracking differences, added to the recorded V2 run or to
        the Elo-anchored model's log-odds and refitted on earlier tracked seasons, make 2025–26
        worse: +0.00036 [−0.00022, +0.00093] and +0.00025 [−0.00018, +0.00069], on 3,103 games,
        worse in both seasons.
      - Bat tracking measures hitters well, but at the game level it adds nothing the model
        and the market do not already have.
    - **Not built, and why:**
      - An exit-velocity residual: there is no per-pitch expected exit velocity, and a band's
        mean minus a constant adds nothing.
      - Rates by every count: too thin per batter.
      - Miss distance: 2026 only.
      - A swing-timing label: nothing validates one.
      - The 15-game windows of the thinnest rates are stored, but no suite reads them.
      - Squared-up uses the published formula (1.23 × bat speed + 0.23 × pitch speed, 80%),
        with release speed for pitch speed. Bat speed averages swings at 50+ mph instead of
        Savant's competitive swings. Neither was checked against Savant's leaderboards.
    - **Limits.**
      - Zone-based rates inherit the 2026 zone change (item 19).
      - The experiments reuse the 2022–2026 confirmation period that every earlier suite used.
      - The first rows were recorded from an uncommitted tree on a warehouse copy. They were
        re-recorded from main (`695b612`) in the live `meta.model_experiments` on 2026-10-17 and
        match within 6e-8 Brier, with every verdict unchanged.
    - **State.** Merged to main (#6). The five tables (with item 22's) were installed in the live
      warehouse on 2026-10-17 (single-threaded; backup
      `data/warehouse_backup_pre_swing_timing_2026-10-17.duckdb`), and the 24 experiment rows are
      in the live `meta.model_experiments` (suites `swing_compact` and `swing_v2`, `695b612`). Nothing reads the tables, and nothing enters
      `platinum.lineup_features` unless a variant is adopted.
    - **Install check (2026-10-17).**
      - Only the five tables and their `meta.build_state` and `meta.dq_results` rows were added.
        Every other table's row count and checksum is unchanged, and `--check` is up to date.
      - A vectorised pandas recomputation of all 78,513,465 values of `gold.batter_swing_game`
        (every rate, window and shrunk value) matched within rounding. It caught every planted
        error. The starter-mix, lineup, window, team-timing and flag checks also pass on live.
      - The copy the experiments ran on had 124 wrong `oppo_pct_eb` values: one batter's 2019
        season, off by up to 0.048, from a multi-threaded build with the same code: the DuckDB
        window fault of item 20. 124 of 501,736 rows of a column no result depended on does not
        change any conclusion. Every other difference from
        the copy is a rounding tie (0.0001 or 0.01).
22. **Swing-timing levels were tested and not adopted (2026-10-17).** The request was a flag for
    whether a team is timing the ball great, good, average, below average or poor, and the share
    of its players at each level (`src/pitch_metrics/swing_timing.py`, module table above).
    - **Definition.** Statcast has no timing label, so one was built from bat tracking's contact
      point and checked on 2024 batted balls:
      - Contact quality peaks at a context-specific depth. Inside pitches are best met out in
        front (xwOBA on contact 0.47 at 36–40 in), middle pitches at 28–36 in, and outside pitches
        deeper (16–24 in). Fastballs are met deeper than breaking balls.
      - Each of nine contexts (hard, breaking, off-speed × inside, middle, outside the batter's
        way, 0.28 ft) gets the middle 50% of the contact depths of its well-hit balls (95+ mph at
        8–32°) in 2023–2024. Hard pitches down the middle are 24.9–32.8 in; breaking balls inside
        are 32.3–39.1 in.
      - A tracked swing (bat speed 50+ mph, no bunt; whiffs included) is well timed when its
        contact point is in its context's window.
      - About 30% of tracked swings are well timed every season, 31% early and 38% late. That is
        41% of balls in play, 16% of whiffs and 11% of blocked whiffs (85% of those are early:
        swinging over breaking balls).
    - **Levels.** A hitter's share (empirical Bayes, alpha = 0.5 at 98 swings) and a team's share
      (its previous 15 games, shrunk by 98 league swings) are compared with the previous season's
      values: below the 10th percentile poor, then below average, average (30th–70th), good, and
      from the 90th great. 2023, the first season, uses its own. Against the previous season, the
      shares of team-games at each level ran 6–11 / 11–26 / 33–41 / 19–26 / 7–15%.
      - The game table has five 0/1 flags per team (`home_team_timing_great` …) and the share of
        each lineup at each level (`home_lineup_timing_great_pct` …), with home minus away.
      - Everything is NULL before tracking: 44% of 2023 games, then every game.
    - **Is it a skill? It is a stable trait, not a result.**
      - Hitters with 300+ tracked swings: the share is reliable (alpha 0.7 at 289 swings) and
        repeats year to year (r = 0.71; the early and late shares 0.87).
      - It goes with fewer whiffs (r = −0.26) but not with xwOBA (0.01) or hard-hit rate
        (−0.12), and it does not predict next season's xwOBA (0.01). It reads more like where a
        hitter prefers to meet the ball than whether he is beating the pitch.
    - **Results.**
      - *Descriptive, 2024–26.* Home teams won 51.5% at "poor", 52.4%, 53.2%, 54.4% at "good"
        and 52.8% at "great", with no clean order by level difference either.
      - *Players.* Adding the share to the existing batter rates does not improve the prediction
        of a batter's next 30 games (xwOBA −0.001 points of R², interval −0.016 to +0.018; whiff
        rate −0.005).
      - *Games, 2025–26.* Added to the recorded V2 run's or the Elo-anchored model's log-odds,
        refitted on earlier tracked seasons only:

        | Added | V2 run | Elo-anchored |
        |---|---|---|
        | team flags (10) | +0.00082 [−0.00027, +0.00200] | +0.00076 [−0.00036, +0.00195] |
        | lineup level shares (10) | **+0.00114** [+0.00011, +0.00217] | **+0.00124** [+0.00022, +0.00226] |
        | both (20) | **+0.00206** [+0.00036, +0.00375] | **+0.00211** [+0.00044, +0.00383] |
        | team share and great-share differences (2) | +0.00001 [−0.00042, +0.00051] | −0.00004 [−0.00046, +0.00044] |

        Positive is worse, and bold intervals exclude zero. Discrete flags and shares cost
        accuracy; the continuous version is neutral. Nothing is adopted.
    - **Verification.**
      - An independent pandas recomputation matched the 9 windows, 61,749 good-timing values of
        60 random batters, all 24,296 team-games from 2022, and every lineup level share and team
        flag. Each checker caught every error planted in it.
      - 15 of 15 mutations of the timing code are caught; 38 tests in all.
      - The tests found two real defects before any data was built: a pitch without a location
        or without a batter side was given the middle location, and the flag gate summed missing
        flags as missing instead of failing them. Both are fixed.
    - **Limits.**
      - The windows are fitted on 2023–2024 and frozen, so those two seasons are in-sample. Only
        2025–2026 were evaluated.
      - What Savant's contact point means on a whiff is not documented. Whiffs are included as
        the user asked ("% of swings"); their mean depth is plausible (early on blocked breaking
        balls).
      - Being in the window is relative to all hitters, not to each hitter's own best depth, so
        it mixes timing with approach.
      - The team share uses every batter of the team, not just the starting lineup.
    - **Sample size: 15, 30 and 45 games (2026-10-17).** The three shares are now in
      `stat_stability` and on the stability dashboard. Hitters' first K games of 2024–2026 (the
      seasons with full tracking), each with 50 more games to predict:

      | First K games | Hitters | Tracked swings (median) | 10th–90th percentile | Reliability | r with next 50 games |
      |---|---|---|---|---|---|
      | 15 | 1,047 | 87 | 21.8–39.2% | 0.44–0.46 | 0.48 |
      | 30 | 913 | 185 | 23.1–37.6% | 0.63 | 0.60 |
      | 45 | 760 | 291 | 24.5–37.1% | 0.70–0.71 | 0.64 |

      - The league share is 30.2%. Reliability is the odd/even-game split-half and the share of
        the spread that is not binomial noise; the two agree. The spread between hitters' true
        shares is about 4.3–4.5 points at every K, so a longer sample removes noise, not signal.
      - Shrinking to the league with the 98-swing prior leaves r unchanged (0.60, 0.64).
      - Teams, over their last K games, against their next 50: reliability 0.51, 0.65 and 0.72
        and r 0.46, 0.54 and 0.60 for 15, 30 and 45 games (about 65 tracked swings a game). Teams
        differ little: the middle 80% of 30-game team shares is 27.9–32.5%. The flags use 15
        games, which is about half noise.
      - The early and late shares are far steadier than the good-timing share: reliability 0.92
        and 0.93 at 30 games, true spread about 12 and 14 points, and r 0.89 with the next 50
        games. Where a hitter meets the ball is close to a fixed trait. Being in the league
        window depends on how close that point sits to the league's well-hit depth, which
        supports the approach-not-timing reading above.
    - **State.** As item 21: merged to main (#6); the five tables are in the live warehouse
      (2026-10-17).
23. **Code audit (2026-10-17).** A review of `src/`, `dashboards/` and `tests/` (about 36,000
    and 17,500 lines) for duplicated code, unclear names and docstrings, typing and test gaps.
    It used mypy strict, ruff and scans of the syntax trees: identical function bodies (also with
    renamed variables), copied six-line blocks, constants defined in more than one module,
    one- and two-letter or generic names, short docstrings, imports of another module's private
    names and functions nothing calls.
    - **The constraint that sets the order.** A table's freshness fingerprint hashes the path and
      text of every module that builds it, so refactoring a warehouse module marks its tables
      stale. Some of them retrain LightGBM graders (Stuff+, tunnels, swing decisions). Work on
      modules that build no table, or whose tables rebuild cheaply, was done first (phase 1);
      the rest waits for one planned rebuild (phase 2).
    - **Phase 1, done.**
      - *Dashboards.* `dashboards/page_builder.py` replaces four copies of the page write, the
        `--reuse` command line and two different JSON cleaners. One builder imported helpers
        from another. Every builder now uses full module names (no `me`, `we`, `tb`, `tm`)
        and descriptive variables (77, 62, 26 and 14 one-letter or generic names before).
        `TotalQuote` and `_most_quoted_line` replace three copies of the totals-quote scan.
      - *A real defect.* The feature-power dashboard took "the newest saved model named `v2
        XGBoost (model search winner)`". Two later notebook runs saved models under that name
        with the bullpen columns, so the build crashed. The adopted run and model are now
        pinned by id (`model_runs.ADOPTED_V2_RUN_ID`, `model_store.ADOPTED_V2_ARTIFACT_ID`).
        The betting-returns and win-explainer dashboards use the same run id constant.
      - *Model layer.* `make_search` (in `sports_core.model_search` since 2026-12-23) takes the scorer, so `total_models` reuses it
        and its fit count instead of a copy. The ensemble name and members and the shrinkage
        threshold are defined once. `model_runs.data_versions` takes the table list and
        `create_meta_tables` the DDL, so `total_store` reuses both. `backtest.threshold_table`
        serves both markets' edge tables.
      - *Odds API.* The three copies of the getter type became `src/core/http_client.py`. The
        private `_count` and `_table_exists` gave way to `sql_helpers.fetch_count` and
        `duckdb_queries.qualified_table_exists`.
      - *Typing.* mypy strict reported 234 errors in 11 files, although this README said 0. A
        further 16 sat in `dashboards/`, which mypy did not check. Both are now 0, and
        `dashboards/` is in mypy's files.
    - **Verification.**
      - Every dashboard's data was computed from main and from the refactored code and
        compared. Betting returns, win explainer and stat stability are byte-identical.
        Feature power differs in exactly two values: `runs[].dirty` went from `1` to `true`,
        because booleans are now kept as booleans, and the page reads both the same. For the
        comparison only, both runs used the pinned model and a loose Brier check (see the open
        decisions).
      - The 11 Odds API tables were rebuilt offline from the refactored code on one thread.
        Every table's row count and checksum is unchanged.
      - 1,041 tests pass, and mypy strict and ruff are clean.
    - **Open decisions.**
      - *The feature-power holdout check* (resolved 2026-10-18). The model pinned then
        reproduced its recorded holdout Brier only to 0.244582 against 0.244578, because its
        holdout inputs had moved with the 2026 plate fix and later rebuilds. The model was
        re-saved on current data instead of loosening the check: the refitted V2 model and run
        (item 24) are pinned, the build again matches within 1e-9, and the dashboards were
        rebuilt on them.
      - *Two bronze build records name removed commands.* `bronze.mlb_schedule_games` and
        `bronze.mlb_first_pitch` still list `python -m src.odds_api_match` and
        `src.odds_api_close`. Bronze is exempt from code staleness, so they read as current.
        Refreshing them means fetching the MLB schedule again, which is free.
      - *The feature-power build opens the warehouse read-write* (through
        `get_feature_artifacts`), so it cannot run beside any other process. A dashboard
        should only read.
    - **Phase 2 (done 2026-10-17): the warehouse builders**, with one planned rebuild.
      - *Statcast conditions.* `src/statcast/statcast_sql.py` holds the swing and whiff lists, the zone
        tests, the spray angle (home plate's chart coordinates named) and the pull field, and a
        tracked-batted-ball test that takes the launch-angle column's name. `batter_rates`,
        `statcast_aggregates` and `swing_timing` use it, so no module imports another's
        private names any more.
      - *Downloads.* `http_client.RetryPolicy` and `with_retries` replace five retry loops
        (`fetch_mlb_games`, `retrosheet.events`, `retrosheet.download`, `statcast_download`,
        `odds_api.pull`), each keeping its own policy. The one change: no wait after the last
        failed try, where Statcast and the Odds API used to sleep before giving up.
        `src/mlb/mlb_api.py` holds the schedule URL (three copies) and the official game states (two).
      - *Queries.* `bullpen_availability` and `swing_timing` use `sql_helpers.fetch_count` and
        `fetch_optional_float` instead of private copies.
      - *Source lists.* Several builders imported modules their `SOURCES` did not list
        (`sql_helpers` in six, `functions` and `player_slots` in `swing_timing`,
        `batter_rates` and `functions` in `bullpen_availability`). All are listed now, except
        `sql_helpers` in `umpire`, which would retrain its expected-strike model.
        `tests/test_build_sources.py` fails when a builder's imports and its list drift apart.
      - *Names and docstrings.* One-letter loop and math names are gone from `swing_timing`,
        `stat_stability`, `odds_api.close` and `odds_api.match`, `team_strength` among them.
        `odds_api.match` builds the feed's and the schedule's team keys with one pair of
        helpers instead of two copies. Every command-line `main` now says what it builds and
        what its options do.
      - *Left alone on purpose.*
        - `functions.py`, `teams.py` and `odds_join.py`: the six SBR odds tables list them,
          and their scraper inputs are gone (only the archive is left), so any edit would mark
          tables stale that cannot be rebuilt. That blocks the single American-odds
          conversion for now.
        - `sql_helpers.py` and `warehouse.py`: an edit marks the silver layer stale, and its
          crosswalk rebuild needs the Retrosheet files.
        - Model settings that happen to match (fastball types in Stuff+, tunnels and Swing
          Decision+, their training sample sizes, the rolling windows of Stuff+ and tunnels):
          they belong to independent models, so sharing one constant would couple them.
        - The plot functions' `x=` argument in `stat_stability`, which the StatStability
          notebook uses.
      - *A mistake on the way.* A script comparing the old and new SQL of `swing_timing` called
        every function that takes no argument, including `build()`, so it rebuilt the five
        swing tables in the live warehouse twice, multi-threaded, before the planned rebuild.
        The planned single-thread rebuild replaced them, and the comparison below covers them.
      - *Verification.* The 33 tables the changes marked stale were rebuilt on one thread from this
        code, and every table was compared with its state before phase 2.
        - 110 of the 114 tables are identical, the five swing-timing tables included.
        - The other four moved only in floating-point summation order.
          `gold.team_batting_statcast`, `sp_game_statcast` and `sp_platoon` differ in unrounded
          sums by at most 8×10⁻¹⁶ of their value. `platinum.game_features` differs in 13 cells,
          each a 4-decimal rounding tie that moved by 0.0001. The SQL that builds them is
          unchanged: byte-identical for the two starter tables, whitespace only for the batting
          one. So this is the build's summation order (§9 item 6, reproducibility limits),
          not the refactor.
        - Every swing-timing SQL builder produces byte-identical SQL after the renames.
        - 1,058 tests pass, and mypy strict and ruff are clean.
    - **Phase 3 (2026-10-17): `src/` in folders.** The 51 flat modules moved into 11 folders
      by purpose (section 2, "Modules"), keeping their file names: `core/`, `warehouse/`,
      `statcast/`, `mlb/`, `odds/` (with the `odds_api/` package), `pitch_metrics/`, `players/`,
      `features/`, `modeling/`, `totals/` and `analysis/`; `retrosheet/` and `notebooks/` stayed.
      - *What a plain move would have broken.* Every one of the 74 build records names a moved
        path, so every silver, gold and platinum table would have read "source file missing",
        and the SBR tables cannot be rebuilt. The 12 home-win and 6 totals models and the 7 saved
        searches pickle `src.run_models`, `src.total_models` and so on, so none would have loaded.
      - *How it was done.* `git mv` for every file. One scripted pass rewrote every old name and
        path (imports, `SOURCES`, builder commands, `mock.patch` targets, the module names
        `isolated_seasons` runs, docstrings, notebook cells, this README) with
        `core/moved_modules.moved_reference`, and split `from src import a, b` by folder. By
        hand: `config.PROJECT_ROOT` (one level deeper), `load_pickle` at the four load sites,
        and `warehouse_meta.restamp_moved_sources` with its command.
      - *Verification.*
        - The syntax tree of every changed file and notebook cell, imports aside, equals the old
          one once the old string constants are mapped to the new names, and each scope imports
          the same objects. That holds for 128 files with no exception; the six allowed
          differences are the hand edits above, in files no table lists as a source. The check
          caught a planted constant change and an import of the same names from another module.
        - Rebuilt from the old and the new code on one thread, in two copies of the warehouse:
          `warehouse --layers gold` and `platinum`, the player features, team strength, weather,
          bullpen availability, swing timing, the Stuff+, tunnel and Swing Decision+ rolling
          tables, the lineup features and the 11 Odds API tables. All 34 rebuilt tables are
          identical (all 90 tables were checksummed), apart from `game_features._built_at`. The
          in-process frames of `build_game_features` are equal.
        - All 18 saved models give identical predictions on fixed rows and the 7 saved searches
          read back the same; `registry_fingerprint` is unchanged.
        - On a copy of the live warehouse, the re-stamp re-pointed 68 of 74 records (57 matched
          the old code; 11 bronze records keep their old fingerprints, which bronze freshness
          ignores; the other six are bronze and need nothing, two of them the open item above).
          `--check` then reads exactly as on main, a second run changes nothing, and
          `--list`, `--validate` (the same 27 known contract gaps), the model, run and
          experiment listings and `isolated_seasons --check` print the same as with the old
          code. The four dashboards rebuild from their saved data byte for byte.
        - 1,073 tests pass (15 new), and mypy strict and ruff are clean. Every notebook import
          runs.
        - *Live warehouse.* Re-stamped on 2026-10-17 after an APFS copy
          (`data/warehouse_backup_pre_src_folders_2026-10-17.duckdb`). Against that copy, 68
          records have new paths and builder commands and 57 new fingerprints; no build time,
          row count, layer or dependency changed, and no data table did. `--check` reads exactly
          as it did on main.
      - *What changed for the user.* Every command names its folder
        (`python -m src.warehouse.warehouse --check`). Code that loads an old model file with a
        bare `joblib.load` must use `model_store.load_model` or `total_store.load_total_model`.
        Old code (a checkout from before 2026-10-17) now reads every table as stale; reproduce
        old runs against a copy of the warehouse.
    - **Later or proposed.**
      - *Fingerprints.* Hash what a module does, not its file and path: an edited comment
        still marks tables stale. A moved file no longer forces a rebuild (phase 3:
        `restamp_moved_sources`). Imports are checked against the lists
        (`tests/test_build_sources.py`), but the lists are still written by hand (the test finds the
        builders itself since 2026-12-27).
      - *Long SQL builders* (`pitch_features_sql` 210 lines, the player-feature builders 168
        and 176, `experiment_catalog` 187, `odds_api.match.match_events` 153) would read better
        split into named parts.
      - *Tests.* There are no tests for `total_store` and no coverage tool.
      - *Format.* Resolved 2026-10-18: `BaseballModelV2.ipynb` (one character per list entry,
        failing `ruff format --check`) was merged into `BaseballModel.ipynb`, which passes
        `ruff format --check` and `ruff check`.
24. **Feature windows set to the TuneWindows picks (2026-10-18, by the user's choice).**
    `data_pipeline.FeatureWindowSettings` now defaults to a 20-game team window (was 45), a
    5-start starter window (45), one 4-game bullpen-usage window (3, 5 and 7; the model used 5)
    and one 21-day schedule-density window (1, 7, 10 and 14 days). The sweep
    (`TuneWindows.ipynb`) scored every season, the confirmation seasons included, and flagged
    all but the team window as within noise; the team window's best value, 20, was a lone dip
    (25 and 30 scored worse than several longer windows).
    - *Paired V2 test* (stumps ensemble, June–September, same protocol as the experiment
      suites). All four together: −0.00026 on 2017–2021 (CI −0.00082 to +0.00027, 1 of 4
      seasons) and −0.00003 on 2022–2026 (CI −0.00036 to +0.00029, 3 of 5). Each alone: team
      20 −0.00018 / +0.00006, starter 5 +0.00007 / +0.00004, bullpen 4 −0.00006 / −0.00001,
      rest 21 −0.00004 / −0.00002; every interval includes zero. Neutral: neither a gain nor a
      cost.
    - *Applied.* `platinum.game_features` and the allowlist were rebuilt (backup
      `data/warehouse_backup_pre_windows_2026-10-18.duckdb`); `bullpen_ip_5g_diff` became
      `bullpen_ip_4g_diff` and the four `games_last_*d_diff` columns one
      `games_last_21d_diff`. The model notebook was rerun as V2 (150 inputs): walk-forward mean
      Brier 0.2414 (2017–2026), against 0.2416 for the previous run. The search winner (MLP,
      selection-slice pick; test Brier 0.24448 on a 25% holdout) is saved as artifact
      `8dbfb0bb63dd43e4b66ce232c543f893`. That model and the walk-forward run `b4a5d9d7` (Brier 0.24136 on
      14,397 games; code version `4b99e3b+3a6eb0790f39`, a dirty tree on that commit) are pinned as the adopted V2
      (`model_store.ADOPTED_V2_ARTIFACT_ID`, `model_runs.ADOPTED_V2_RUN_ID`), and the
      feature-power, win-explainer and betting-returns dashboards were rebuilt on them.

25. **Same/opposite-hand splits and platoon groups were tested and not adopted (2026-10-19).**
    The question: do batter and pitcher stats by same hand vs opposite hand help, and does it
    help to know which players handedness matters to (a neutral hitter or pitcher against one
    clearly better against one side)? `src/players/platoon_splits.py` (module table above)
    labels every plate appearance same or opposite hand, shrinks each player's career split
    toward his hand group's league gap and puts hitters and starters in groups. Fifteen
    home-minus-away columns in three groups (advantage, split projection, groups) were added
    to the Elo-anchored model (`platoon_compact`) and the V2 ensemble (`platoon_v2`). Brier
    difference against the same model without them, 2017–2021 then 2022–2026 (bootstrap
    interval, seasons better):

    | Variant | Elo-anchored model | V2 ensemble |
    |---|---|---|
    | advantage | +0.00023 [−0.00012, +0.00059] 1/4 · +0.00012 [+0.00001, +0.00023] 1/5 | +0.00024 [+0.00006, +0.00042] 0/4 · +0.00003 [−0.00006, +0.00012] 1/5 |
    | split projection | +0.00013 [−0.00043, +0.00071] 2/4 · +0.00023 [−0.00016, +0.00063] 1/5 | −0.00011 [−0.00046, +0.00023] 2/4 · +0.00007 [−0.00020, +0.00033] 1/5 |
    | groups | +0.00084 [+0.00016, +0.00156] 1/4 · +0.00013 [−0.00009, +0.00035] 1/5 | −0.00008 [−0.00034, +0.00016] 2/4 · +0.00005 [−0.00005, +0.00015] 1/5 |
    | groups + projection | +0.00078 [−0.00003, +0.00160] 2/4 · +0.00020 [−0.00024, +0.00063] 2/5 | −0.00010 [−0.00045, +0.00022] 2/4 · +0.00002 [−0.00026, +0.00028] 1/5 |
    | everything | +0.00078 [−0.00003, +0.00160] 2/4 · +0.00021 [−0.00023, +0.00064] 2/5 | +0.00003 [−0.00034, +0.00039] 2/4 · +0.00004 [−0.00024, +0.00032] 1/5 |

    No variant meets the rule in either period. Per season (×10⁻⁵, 2017, 2018, 2019, 2021 |
    2022–2026), V2 split projection: +37, +3, −47, −39 | −35, +30, +15, +12, +11; V2 groups:
    −10, +6, +16, −44 | −6, +6, +17, +5, +4. The Elo-anchored model's large 2017 costs
    (groups +0.0023) probably come from training on 2016 alone, when every hand starts
    unknown (not checked).
    Why it does not help:
    - *Right-handed and left-handed hitters have almost no individual platoon skill to find.*
      The year-to-year covariance of right-handed hitters' splits is near zero (`k` = 15,541
      plate appearances), so every right-handed hitter is given about the league gap; of
      388,000 hitter-games with a known one-sided hand only 825 are neutral. The groups mean
      something only for switch hitters (65% neutral) and starters (40% neutral, 59%
      standard).
    - *The platoon advantage is already in V2.* `home/away_lineup_woba_vs_sp`,
      `net_matchup_woba`, `sp_matchup_xwOBA_diff` and the starters' vs-L/vs-R xwOBA carry the
      lineup-against-starter hand mix; the new columns restate it with shrinkage and tonight's
      nine.
    - *It is about the starter only.* 41% of plate appearances come against the bullpen,
      where late-inning matchups are chosen by hand.
    Also found: the existing `woba_vs_L_eb` / `woba_vs_R_eb` (`player_features.py`) shrink a
    hitter's split toward his overall wOBA, as if there were no platoon gap, and reset each
    season; the starters' `SP_xwoba_allowed_vs_L/R` are raw. That is a definition gap, not a
    leak. The tables stay in the warehouse for analysis; nothing reads them but the two
    suites. Recorded from a dirty tree (`73487a2-dirty`: the change was not yet committed).
    *Added the same day by the user's request:* the share of each lineup's hitters with the
    platoon advantage against the opposing starter, and the reverse, each starter's share of
    same-handed hitters. The starter's share is one minus the share of the lineup facing him,
    so the two lineup shares carry all four. Two variants were registered before running:
    the share difference alone (`advantage_share`) and both shares as separate columns
    (`share_by_side`, `home_pl_adv_share` / `away_pl_adv_share`). Neither passes:

    | Variant | Elo-anchored model | V2 ensemble |
    |---|---|---|
    | share difference | +0.00021 [−0.00013, +0.00054] 1/4 · +0.00012 [+0.00002, +0.00023] 1/5 | +0.00021 [+0.00004, +0.00037] 1/4 · +0.00002 [−0.00007, +0.00012] 2/5 |
    | share by side | +0.00017 [−0.00021, +0.00054] 1/4 · +0.00017 [+0.00004, +0.00030] 1/5 | +0.00029 [+0.00012, +0.00046] 0/4 · +0.00002 [−0.00007, +0.00010] 1/5 |

26. **Corrected platoon inputs were tested in place of the current ones and not adopted
    (2026-10-19).** Item 25 found three definition gaps in platoon inputs V2 already reads:
    hitters' `woba_vs_L_eb` / `woba_vs_R_eb` are season-to-date and shrink toward the hitter's
    own wOBA (no platoon gap), the starters' `SP_xwoba_allowed_vs_L/R` are raw season-to-date
    rates (NULL in 12% of games since 2017), and the starter's hand is a full-sample
    `mode(p_throws)` (item 4). `src/players/platoon_corrected.py` rebuilds the same columns
    from `gold.platoon_player_game` (module table above), and the `platoon_fix_*` suites
    swap them in at the same names and positions against the unchanged baseline. Variants
    were registered before running: as-of starter hand only; shrunk hitter splits (level +
    shrunk career split offset: `home/away_lineup_woba_vs_sp`, `net_matchup_woba`); those plus
    the starters' shrunk vs L / vs R (V2 only); and `platoon_player_game`'s split rates
    directly. Brier difference against the current inputs, 2017–2021 then 2022–2026
    (bootstrap interval, seasons better):

    | Variant | Elo-anchored model (`net_matchup_woba` only) | V2 ensemble |
    |---|---|---|
    | as-of starter hand | +0.00000 [−0.00001, +0.00002] 1/4 · +0.00000 [−0.00000, +0.00001] 2/5 | +0.00009 [−0.00001, +0.00019] 1/4 · +0.00005 [−0.00001, +0.00011] 1/5 |
    | shrunk hitter splits | −0.00016 [−0.00039, +0.00005] 4/4 · +0.00016 [+0.00001, +0.00032] 1/5 | +0.00004 [−0.00024, +0.00030] 2/4 · +0.00008 [−0.00003, +0.00019] 0/5 |
    | shrunk hitter and starter splits | — | +0.00011 [−0.00019, +0.00039] 1/4 · +0.00004 [−0.00008, +0.00016] 1/5 |
    | split rates | −0.00005 [−0.00047, +0.00038] 2/4 · +0.00020 [−0.00011, +0.00053] 2/5 | −0.00000 [−0.00047, +0.00046] 2/4 · +0.00014 [−0.00006, +0.00033] 0/5 |

    No variant meets the rule on 2017–2021, so none was taken to confirmation. The nearest,
    the Elo-anchored model's shrunk hitter splits (better in all four choice seasons but
    short of the 0.0003 mean gain), is worse in 2022–2026 with an interval above zero. Per
    season (×10⁻⁵, 2017, 2018, 2019, 2021 | 2022–2026): Elo-anchored shrunk hitter splits
    −17, −20, −17, −21 | −8, −3, +25, +17, +14; V2 shrunk hitter and starter splits −17, +12,
    +17, +29 | +16, −19, +12, +5, +3.
    Why it does not help:
    - *The hand fix changes almost nothing.* The as-of hand never disagrees with
      `mode(p_throws)` where it is known; it is unknown for 660 of 48,590 starts (232 in
      2016, about 50 debuts a season after), and a debutant's hand is public before the game
      anyway. Item 4's full-sample hand is a bookkeeping gap, not a source of error.
    - *The platoon part is small next to the level.* The corrected `net_matchup_woba`
      correlates 0.96 with `lineup_woba_diff` (the current one 0.90): a lineup's split against
      tonight's starter is mostly its overall quality, which the model already has.
    - *The noisy starter splits were already being ignored.* The corrected starter vs L / vs R
      difference has a standard deviation of 0.038 against the raw column's 0.100, yet adding
      the fix does not help: the stump ensemble was not leaning on the raw columns' noise.
    Also found in this round: the first run used a wrong rule for switch hitters (against a
    left-hander they took the vs-right split). The unit tests caught it, but the pandas
    checker had been written with the same rule and had passed. The table was fixed and
    rebuilt, the 18 rows of that run were deleted, and both suites were run again; the numbers
    above are from the fixed table. `gold.platoon_corrected_inputs` stays in the warehouse
    for analysis; only the two suites read it. `player_features.py` and `lineup_pipeline.py`
    are unchanged. Built and run in a warehouse copy, then built on the live file (identical
    rows) with the 18 result rows copied over. Recorded from a dirty tree (`73487a2-dirty`).
27. **Catcher framing and team defence were tested (2026-10-19): lineup defence passes the
    rule in the Elo-anchored model and was adopted there; nothing passes in V2.** The data-sources
    report (2026-09-30, §5.1) listed both as high-priority gaps that need no new source.
    `src/players/defense.py` (module table above) builds them from `silver.pitches`: framing
    from the umpire module's frozen expected-strike model credited to `fielder_2`, and outs
    above expected on balls in play (xBA, with spray-bin, league and park adjustments) split
    among the fielders by where outs are made. The `defense_*` suites add, home minus away,
    the starting catcher's extra strikes per game, tonight's seven fielders' outs above
    expected per game, the team's own outs above expected per game, framing with the fielders,
    and all three. Variants were registered before running. Brier difference against the same
    model without them, 2017–2021 then 2022–2026 (bootstrap interval, seasons better):

    | Variant | Elo-anchored model | V2 ensemble |
    |---|---|---|
    | catcher framing | +0.00004 [−0.00016, +0.00022] 2/4 · −0.00008 [−0.00023, +0.00007] 3/5 | +0.00029 [+0.00011, +0.00047] 0/4 · +0.00001 [−0.00008, +0.00010] 2/5 |
    | lineup defence | **−0.00030 [−0.00050, −0.00011] 4/4 · −0.00037 [−0.00065, −0.00009] 5/5** | +0.00004 [−0.00016, +0.00022] 2/4 · −0.00011 [−0.00023, +0.00001] 3/5 |
    | team defence | −0.00017 [−0.00033, −0.00001] 3/4 · −0.00018 [−0.00041, +0.00006] 4/5 | +0.00011 [−0.00008, +0.00029] 2/4 · −0.00000 [−0.00011, +0.00011] 3/5 |
    | framing + lineup defence | −0.00027 [−0.00058, +0.00001] 4/4 · −0.00045 [−0.00079, −0.00012] 5/5 | +0.00014 [−0.00006, +0.00033] 1/4 · −0.00009 [−0.00019, +0.00001] 3/5 |
    | everything | −0.00025 [−0.00055, +0.00003] 4/4 · −0.00042 [−0.00076, −0.00009] 5/5 | −0.00015 [−0.00033, +0.00003] 3/4 · −0.00010 [−0.00021, +0.00002] 3/5 |

    In the Elo-anchored model, lineup defence meets the rule on 2017–2021 and has the best
    2017–2021 Brier of the variants that do (team defence also meets it there, at −0.00017),
    so it was the one taken to confirmation, where it meets the rule again. It is the first
    feature family since the rule was introduced to pass both periods. Per season (×10⁻⁵, 2017,
    2018, 2019, 2021 | 2022–2026): −18, −44, −24, −33 | −17, −39, −14, −78, −36, better in all
    nine. Fitted on 2017–2021, its standardised coefficient is +0.050 (Stuff+'s is +0.049), and
    it correlates 0.42 with Elo's log-odds. In V2 no variant meets the rule on 2017–2021;
    framing alone is worse there with an interval above zero (+50, +4, +11, +49 per season).
    Why framing does not help: its tuned half-life is 60 days (`--tune`; career-equal weighting
    is clearly worse), so the score follows the pitching staff and the park's tracking as
    much as the catcher, information Elo and the starter inputs already carry. One disclosure:
    the spray-bin offset was added after a check on all seasons showed third basemen at −5.5
    and centre fielders at +4.9 outs per 100 chances, a definition bias rather than a skill
    difference. The offset itself is fitted on seasons ≤ 2021, and no Brier score, game
    result or confirmation season was looked at before it was fixed. The recency settings were
    tuned on 2017–2021 against each game's own defence, not on Brier. The table above is the first run
    (`c942c55-dirty`). After review the tables were rebuilt with the late-finish rule (module
    row), and both suites were recorded again from commit `1a593e3`: Elo-anchored lineup defence
    −0.00028 [−0.00050, −0.00010] 4/4 · −0.00036 [−0.00064, −0.00008] 5/5 (meets the rule in
    both periods); team defence −0.00015 [−0.00031, +0.00000] 3/4 (now just short on
    2017–2021); V2 everything −0.00013 [−0.00032, +0.00006] 2/4 · −0.00009 [−0.00020, +0.00001]
    3/5, framing alone +0.00024 [+0.00007, +0.00042]. **Adopted:** `def_lineup_outs_diff` is in
    `elo_model.COMPACT_FEATURES` since 2026-10-19; the wired model reproduces the variant
    (2022–2026 Brier 0.24123) and beats Elo alone by 0.00105 [−0.00174, −0.00036], 8/9 seasons.
    The `defense_compact` suite still drops the family's columns for its baseline, so it keeps
    measuring the gain. V2 and its notebook are unchanged.
    **Totals model: tested, not adopted.** Registered before running: each side's
    `def_lineup_outs` (levels, home and away) added to the compact Poisson GLM and to the full
    walk-forward preset, paired squared error on the totals games. Compact GLM +0.041 [+0.021,
    +0.061] 0/4 · −0.002 [−0.012, +0.009] 2/5; full preset −0.011 [−0.039, +0.016] 2/4 ·
    −0.008 [−0.021, +0.005] 4/5; neither meets the rule. The sign is right but the effect is
    small: both sides' lineup defence correlates −0.014 with the total (June–October), the best
    fifth of games by it average about 0.18 runs fewer than the worst, against a game-to-game
    standard deviation of about 4.5 runs. Built on a slim copy of the inputs
    (the disk could not hold a full copy), verified there, then built on the live file
    (identical rows).
28. **Games finished on a later day leaked into most lag-1 histories (found and fixed
    2026-10-19).** Thirty games of 2016–2026 were suspended and finished on a later day (29
    Retrosheet marks `suspended`, plus 824912 of 2026, which `bronze.mlb_first_pitch` lists as
    played on two dates). Statcast files every pitch of such a game, the resumed innings
    included, under the day it started, and `silver.games` gives it its start time, so every
    history ordered by first pitch let the games played before the resumption see innings and a
    result that had not happened. The leak dates from the first build of each table. Six of
    the games sat unfinished 14 to 142 days: Yankees at Nationals (2018-05-15 to 06-18), Athletics at
    Tigers (2019-05-19 to 09-06), Royals at Red Sox (2019-08-07 to 08-22), Marlins at Mets
    (2021-04-11 to 08-31), Padres at Braves (2021-07-19 to 09-24), Blue Jays at Red Sox
    (2024-06-26 to 08-26); their teams played 693 games in between. The other 24 were finished
    before either team played again and reached only league-wide quantities and Elo's path.
    Only the totals history and the defence tables already left them out.

    *Fix.* `src/warehouse/finished_later.py` builds `silver.finished_later` (runbook step 6b)
    and the rule in §4: such a game counts in no history and keeps its own pre-game values. SQL
    builders add a `counted` column and put `FILTER (WHERE counted)` before each window aggregate
    (`sql_helpers.rolling_table_sql`; `player_features`; `batter_rates`' window and earlier-season
    sums; `swing_timing`; `platoon_splits`; `bullpen_availability`'s career quality), so the game
    keeps its slot in an N-game window; the pandas builders mask it (`data_pipeline`'s team
    rolling rates, Pythagenpat, bullpen usage, starter Statcast and platoon windows through
    `functions.add_lagged_rolling_means`; `team_strength`: no Elo or Game Score update, no
    season-to-date or Marcel contribution; `umpire`: league adjustment, umpire scores, border
    shares; `defense`). Counts of earlier games (`prior_games`) count only games that count, and
    the season-reset gates of Stuff+, tunnels and Swing Decision+ expect a career value only
    after an earlier counted game. Left as they are: rest, density and streak columns (the game
    was played that day), reliever rest states (the resumed innings' real date is not in
    Statcast), the frozen fits, and the analysis-only histories (`win_explainer`,
    `stat_stability`), which feed nothing. `swing_timing`'s timing windows are a 2023–2024 fit,
    not a history, and still include the games.

    *Verification* (slim copies of the live inputs, runbook steps 7–16 one-threaded). Old code
    against the fix, rows changed outside the 30 games' own rows: `team_strength` and
    `platinum.game_features` 24,265 of 24,295 (Elo carries every change forward), `umpire_game`
    22,800, `lineup_features` 18,435, `batter_game_stats` 133,868 of 500,303,
    `batter_swing_game` 446,543, `swing_decision_rolling` 83,886, `platoon_player_game`
    125,458, `reliever_availability` 65,650, `bullpen_availability` 20,898, `pitcher_game_stats`
    4,417, `pitcher_rolling_plus_metrics` 2,716; the per-game tables and the defence tables
    unchanged. Look-ahead test: every outcome of the 15 games of 2022–2026 rewritten (pitches,
    box scores, scores; outside every fit frozen on ≤ 2021) and rebuilt; with the timing windows
    held equal, **no row of any other game changed in any gold or platinum table**, and the only
    differences are those games' own post-game rows. 1,168 tests (a test per source of the rule,
    one per builder family).

29. **The rest of the 100-datapoint list was built, validated and tested on all four models
    (2026-10-30/31): one input adopted, for totals only.** Seven families of 46 research-list items
    (`src/features/{schedule_travel,game_setting,team_roles,park_ball,lineup_context,
    starter_extras,air_weather}.py`, runbook 12f-12l, with three free downloads behind them,
    12c-12e) were built from held data plus the MLB schedule (ten requests), Baseball Savant's
    sprint-speed and pop-time boards (20 files) and Iowa Environmental Mesonet airport weather
    (35 requests). Scope was held data plus free downloads, market items 79-88 ignored (the user's
    choice). Not built: 24, 31 (per-player scraping breaks the MLB API's non-bulk terms), 32 (paid),
    65 (a delay before first pitch is known only after it), 77, 78, 90, 91, 95, 96, 98, 99, and,
    registered but unbuilt, 51 and 94 (transactions) and 72 and 73 (forecasts: about 1 GB of MOS
    downloads for a B-priority idea). `datapoint_registry.NOT_BUILT` / `UNBUILT` give each reason.

    *Validation.* Every family was recomputed from the raw tables by a validator subagent that did
    not read the builder (0 mismatches in every column of every family), with 6-18 planted errors
    caught, as-of rebuilds from truncated raw data identical at three cutoffs, and the module
    mutation-tested. The validators found, and these were fixed: 7 games mis-zoned in the earlier
    `strikeout_context_inputs` (3 in 2017, 1 in 2022, 3 in 2026, found by cross-checking the venue
    time zone the schedule lists: the club fallback read two Diamondbacks games in Mexico City as
    Phoenix); a position-player-pitching rule that flagged real relievers (Tyler Rogers alone made
    289 of 2,273 slow outings; it now needs a prior fielding start); an exact-tie rounding at 80.0 and
    85.0 mph; a constant batter-glare flag (now the sun in the fielders' eyes, 21% of games); zero
    attendance (a recording glitch at big-market parks, now missing); the Ohtani two-way rule in the
    no-DH flag; a small look-ahead in the lineup left-handed share (the hitter set depended on who
    batted that day); and spring-training rows dated on or after the games that read them. Known
    limits: Dodger Stadium's weather station stops reporting in 2024 (its 2024-26 games have no
    weather values); spring Statcast is held for 2019 and 2021-26 only; 2026 neutral-site games
    outside the schedule table would be mis-zoned (none found).

    *Re-validation against raw data (2026-10-31).* After the full runs every family was
    recomputed again by the same independent validators, this time on the live warehouse (0
    mismatches in every column of all seven families and `gold.strikeout_context_inputs`; the sun
    columns agree within 0.01 degrees of elevation and 0.06 of azimuth between two solar formulas,
    with the derived flag identical), the three downloads were parsed again from their raw files
    (`data/raw/`) with separate code and compared with bronze, and the columns each model received
    from `datapoint_inputs.add_datapoints` were compared with the gold tables (caps and
    own/opponent orientation included; 0 mismatches). The raw comparison found one fault the
    family validators could not see, because they read bronze the same way the builders do:
    `fetch_schedule_info` kept the *first* listing of a game, and a postponed game is listed twice
    (the postponement, with its original start, venue and series position, and the game as
    played). 402 rows held the postponement: two 2021 Blue Jays make-ups sat in Dunedin and
    Buffalo instead of Anaheim and Toronto (one with the wrong time zone, three hours off), and 275
    make-ups had their original series position. The loader now keeps the first *played* listing
    (`one_listing_per_game`; a suspended game keeps where it started). Rebuilt into a copy,
    re-validated (schedule = raw files in all 31 columns of 24,302 games; families 0 mismatches),
    then applied live: `bronze.mlb_schedule_info` (402 rows), `gold.schedule_travel` (308 games,
    mostly series fields), `gold.park_ball` (488, the venue histories behind park carry and park
    HR factors), `gold.game_setting` (22 attendance windows, one clock), `gold.air_weather` (2) and
    `gold.strikeout_context_inputs` (4 starts). Backup of the previous tables:
    `data/backup_schedule_listing_fix_2026-10-31.duckdb`. The test matrix and the full runs above
    used the previous values; about 1% of games moved, almost all in series fields, so the
    results were not rerun. The weather download equals its raw files once the 2020 rows are
    dropped (by design); the Savant boards equal theirs exactly.

    *Tests* (`src/modeling/datapoint_ablation.py`, results in `data/research/datapoint_matrix/`).
    Each family was fitted walk-forward with and without its columns on the home-win compact and V2
    models, totals, spread and strikeouts, and compared on identical games with the project's
    paired test and rule (choose 2017-2021, confirm 2022-2026; Brier difference for the home-win
    models, squared error of the expected count or margin for the rest). 84 tests were run: 40
    pre-registered (7 families + everything, 5 models), 10 supplementary (starter extras and
    everything without item 100) and 34 item-level (only for families that showed a signal in either
    period). The rule held in the choosing period for 7, in the confirming period for 16, and in
    **both for one**. Family-level (difference in choosing / confirming period; negative is better;
    [S] / [C]: the rule held in that period):

    | family | home compact | home V2 | totals | spread | strikeouts |
    |---|---|---|---|---|---|
    | schedule_travel | +0.0011 / +0.0001 | -0.0001 / +0.0002 | -0.0656 / +0.0078 [S] | +0.0177 / -0.0011 | +0.0146 / +0.0048 |
    | game_setting | +0.0007 / +0.0001 | +0.0000 / +0.0001 | +0.0206 / +0.0021 | +0.0141 / +0.0014 | +0.0060 / -0.0003 |
    | air_weather | +0.0002 / +0.0001 | +0.0001 / +0.0000 | -0.0249 / -0.0326 [C] | +0.0096 / -0.0030 | -0.0043 / -0.0011 |
    | park_ball | +0.0010 / +0.0001 | +0.0001 / +0.0000 | +0.0394 / +0.0006 | +0.0085 / -0.0126 | +0.0079 / -0.0001 |
    | lineup_context | +0.0007 / -0.0003 | +0.0002 / +0.0000 | +0.0057 / +0.0341 | +0.0150 / -0.0361 [C] | +0.0064 / +0.0054 |
    | team_roles | +0.0004 / +0.0002 | +0.0000 / +0.0001 | -0.0427 / +0.0050 [S] | +0.0065 / -0.0007 | +0.0016 / -0.0018 |
    | starter_extras | +0.0002 / -0.0001 | -0.0002 / -0.0001 | -0.0386 / -0.0099 [S] | -0.0071 / -0.0188 | unstable (below) |
    | all families | +0.0044 / +0.0003 | +0.0000 / -0.0001 | +0.1339 / +0.0387 | +0.0236 / -0.0474 [C] | unstable (below) |

    The home-win models gain nothing from any family (every difference within 0.0005 Brier or
    worse). Spread's confirming-period gains (lineup context, everything) come with worse
    choosing-period errors. *First run and the caps.* The first run's strikeout rows for
    `starter_extras` and everything showed squared-error differences of +102 and +2,156. Two
    plate-appearance counts that keep growing with the history were then capped at fixed limits
    (`FamilySpec.caps`: 150 and 400; added after seeing the blow-up, round numbers near the
    columns' range, not tuned) and the matrix was rerun; the first run is kept in
    `datapoint_matrix/first_run/`. The blow-up remained and item-level runs located it in **item
    100** (spring training): spring data exists from 2019, so the 2017-2018 folds see those
    columns almost empty and the model extrapolates when 2019 brings values. That is a statement
    about what can be learned, not about spring velocity. Without item 100 the strikeout rows are
    +0.0011 / +0.0003 (starter extras) and +0.0212 / +0.0016 (everything); items 35 and 56 alone
    were -0.0015 / +0.0020 and -0.0024 / -0.0029, within noise.

    *The one adoption.* Totals item 70 (`dew_point_f`, `humidity_pct`, `vapor_pressure_hpa` of
    `gold.air_weather`) meets the rule in both periods: -0.0642 (interval to -0.0171) on 2017-2021
    and -0.0203 (to -0.0025) on 2022-2026, with 4 of 5 confirming seasons better. It was found at
    item level inside a family whose confirming period had passed, among 84 tests, so a placebo was
    run: shuffling the three columns across games within each season, 40 times, met the rule in the
    choosing period once, in the confirming period never and in both never, and the real effects lie 4.2
    and 5.1 standard deviations from the placebo distribution. Caveats: the choosing-period gain is
    nearly all one season (2018: -0.30 against +0.02, +0.03 and -0.01 in 2017, 2019 and 2021) and
    the confirming gain is about 0.1% of the error (squared error about 19.6). The same item is not
    adopted anywhere else (home win, spread, strikeouts show nothing), and item 69 (pressure, air
    density) does not help. `total_features.TOTAL_GROUPS` now has a `humidity` group (191 inputs;
    `BASE_GROUPS` keeps the previous 188 as the matrix baseline) and the totals notebook lists it.
    Removing `"humidity"` from the tuple reverts it. The totals search and saved model were rerun
    with the 191 inputs on 2026-11-29 (next paragraph); the betting dashboard was rebuilt locally
    on 2026-11-28 and has not been republished.

    *Totals, spread and strikeouts recorded again (2026-11-28/29).* After the Stuff+ look-ahead
    fix and the ballpark fix, the three notebooks' default inputs were run through the walk-forward
    cell with a fresh search, from a clean checkout of `c8436ba` (the analysis sections after that
    cell were not rerun, so the other figures in this section date from the earlier runs). Mean
    squared error over the 9 walk-forward seasons, against the last notebook run of each model:

    | model (inputs) | recorded run, saved model | earlier | now | seasons better | holdout, earlier → now |
    |---|---|---|---|---|---|
    | totals (191) | `c3d8a9e7`, `0de8cee7` (Ridge) | 20.203 (10-24, 188 inputs) | 20.157 | 6 of 9 | 19.637 → 19.637 |
    | spread (158) | `196f01d2`, `bcfe380d` (CatBoost) | 19.845 (10-24) | 19.840 | 5 of 9 | 19.812 → 19.816 |
    | strikeouts (153) | `ed2cc567`, `3db511eb` (Poisson GLM) | 4.9148 (10-26) | 4.9165 | 6 of 9 | 4.872 → 4.864 |

    Spread home-win Brier 0.2403, unchanged. The same model family won each search. The totals
    change is mostly one season (2018, −0.33; the other eight average −0.01), the pattern
    `humidity` showed when it was adopted; the changes since the earlier run were not
    separated. Each saved model reloads to its stored holdout scores, each run's outcomes match the
    box scores, and a second walk-forward gives identical predictions
    (`data/research/h1_records_2026-11-28/`). `gap_atlas.TOTALS_RUN_ID` still names the 10-20 run
    its study used.

    *Full notebook runs with every datapoint (2026-10-31).* After the matrix, the four model
    notebooks were run end to end on copies that add every datapoint column of the seven families
    (`src/modeling/datapoint_inputs.py`, `add_datapoints`; the copies are generated by
    `data/runs/make_all_datapoints_notebooks.py`, so no notebook default changed). Each ran its own
    search, saved its winner as a new artifact and recorded a walk-forward run named "+ all
    datapoints" (flagged dirty: nothing was committed). Against each model's previous walk-forward
    run, season by season:

    | model | inputs (added) | previous run | all datapoints | seasons better |
    |---|---|---|---|---|
    | home-win V2 (Brier) | 232 (82) | 0.24132 (10-20) | 0.24124 | 4 of 9 |
    | totals (squared error) | 317 (126) | 20.194 (10-20, before `humidity`) | 20.266 | 2 of 9 |
    | spread (squared error) | 240 (82) | 19.845 (10-24) | 19.829 | 5 of 9 |
    | strikeouts, no item 100 | 314 (161) | 4.915 (153 inputs, 10-26) | 4.925 | 2 of 9 |

    Nothing is adopted from these runs. The spread gain is the matrix pattern again: all four
    choosing-period seasons (2017-2021) slightly worse (+0.007 to +0.049), all five confirming
    seasons better (-0.006 to -0.076), so it fails the rule. The totals baseline predates the
    adopted `humidity` group, so part of its gap is not the new columns. The first strikeout run,
    which included item 100, is recorded (`bbf0fe3a`) with a 2021 fold of 14,093 (the Poisson model
    extrapolating on spring columns that are empty in the earlier folds; the recorded mean of 1,496
    is meaningless); the rerun without item 100 replaced it as the reference (`e7ec3bdc`, 2021 fold
    5.02). Holdout winners changed (strikeouts: the ensemble, 4.778 against 4.872 for the Poisson
    model; spread: Random Forest), but the season-by-season walk-forward, which is the comparison
    the rule uses, shows no gain. Adding every datapoint together improves no model.

30. **200 research ideas (2026-11-16), none built yet.** `data/research/reports/200 research
    ideas 2026-11-16.md` lists 200 ideas for the four models that are not on the 100-datapoint
    list and not in this section: test power and evaluation (1–15), model structure (16–40),
    team ratings (41–55), player projections (56–80), matchups (81–95), starter depth, bullpen
    and managers (96–115), lineups and health (116–130), park and rules (131–145), totals
    (146–157), spread (158–165), strikeouts and props (166–180), new data (181–190) and
    market-aware research that never feeds a model (191–200). Each is tagged by model, data
    source (held, free, paid, capture from 2027) and priority. It leans toward test power,
    structure and missing information rather than more columns, because only two of about
    40 tested families were adopted. A pick goes through the usual protocol.
31. **The adoption test cannot see most of the effects it has been asked about (measured
    2026-11-16, `src/modeling/power_calculator.py`).** A column carrying a known gain was
    planted in simulated outcomes and run through each model's real harness test (module table
    above for the method; results and replicates in `data/research/power_calculator_2026-11-16/`,
    outside git). **Elo-anchored model**, 200 replicates per gain, share passing the rule:

    | Planted Brier gain | 2017–2021 | 2022–2026 | Both (adopted) | Measured gain |
    |---|---|---|---|---|
    | 0 (noise) | 0.5% | 0.5% | 0% | −0.00003 / −0.00001 (a noise column costs a little) |
    | 0.0001 | 8% | 10.5% | 1% | 74% of planted |
    | 0.0002 | 19% | 21% | 2% | 88% |
    | 0.0003 | 32.5% | 33% | 7.5% | 93% |
    | 0.0005 | 55% | 55.5% | 28% | 96% |
    | 0.001 | 84.5% | 83.5% | 70% | 98% |
    | 0.002 | 98.5% | 99.5% | 98% | 99% |

    The gain adopted with 80% power is **0.0014 Brier** (0.0009 in either period alone). Most
    feature families tested so far moved Brier by less than 0.0002 (bullpen availability, item
    16, by at most that), where a real effect is adopted 1–2% of the time: such tests were
    uninformative, not negative. The rule is strict, not
    loose: noise passes one period 0.5% of the time and both never, against 2.5% for a one-sided
    5% test per period. Read from the same replicates, a single one-sided 5% test on the two
    periods' standardised differences pooled would adopt a 0.0003 gain 65% of the time with a
    0.5% false-positive rate, but it lets the 2022–2026 seasons inform the choice, which the
    protocol forbids (§4), so it was not adopted. The powers are upper bounds:
    the baseline is correctly specified, the planted column is independent of every input and
    games are independent.

    The other four models, 40 replicates per gain (strikeouts 20) and 200 of noise (strikeouts
    100), share adopted (both periods) and the gain adopted with 80% power:

    | Model (scale) | Gains tried | Adopted, by gain | 80% power | Noise passes 2017–21 |
    |---|---|---|---|---|
    | V2 boosters (Brier) | 0, .0001 … .002 | 0, 0, 2.5, 5, 27.5, 72.5, 92.5% | **0.0014** | 7.5% |
    | Totals (runs²; noise ≈ 20) | 0, .01 … .32 | 0, 0, 10, 12.5, 47.5, 90, 100% | **0.14** (0.7%) | 14% |
    | Spread (margin score) | 0, .01 … .32 | 0.5, 2.5, 20, 50, 82.5, 95, 100% | **0.077** | 11% |
    | Strikeouts (Ks²; noise ≈ 4.8) | 0, .0025 … .08 | 1, 10, 35, 60, 85, 90, 100% | **0.018** (0.4%) | 28% |

    Noise was adopted once in 200 spread runs and once in 100 strikeout runs, never for V2 or
    totals. The 2022–2026 period has more power than 2017–2021 in every
    non-compact model (its 80% points: V2 0.0008, totals 0.07, spread 0.034, strikeouts 0.0075),
    because 2017–2021 has only four scored seasons and the seasons arm then needs 4 of 4. The
    boosted models recover only part of a planted gain (V2 45–80%, totals 12–88%), so a small
    real effect reaches them diluted; the Elo-anchored logistic recovers 74–99%. A noise column
    shifts the boosters' fits enough to pass 2017–2021 alone 7.5–28% of the time (strikeouts most,
    one replicate by −0.14 Ks²), and the −0.0003 floor of the seasons arm is a Brier-scale number
    that means nothing on squared runs or strikeouts. For scale: the two-part strikeout model
    ("Two-part strikeout model" above) gained 0.040 and 0.012 Ks², each above its period's 80%
    point (0.017 and 0.0075).

    **Alternative rules (2026-11-17).** Noise replicates
    were raised to 200 per model (strikeouts 100) to measure false-positive rates near 1%.
    Under noise each period's z = difference / (bootstrap CI width / 3.92) should have spread 1.
    It does in 2022–2026 (0.86–1.24) and for the Elo-anchored model in both periods, but in
    2017–2021 the boosters spread 1.29 (V2), 1.63 (totals), 1.46 (spread) and 2.71 (strikeouts)
    (robust spread, MAD × 1.48): refitting a booster on two to five training seasons adds
    variance the calendar-day bootstrap cannot see. So under the current rule noise passes
    2017–2021 alone 7.5% (V2), 14%, 11% and 28% of the time, and the boosters' apparent power at
    small gains (strikeouts' recovered share above 100%) is partly that noise; only the
    2022–2026 gate keeps the adopted rate at 0–1%. Two-stage rules that keep the protocol (one-
    sided test on 2017–2021, then a separate one on 2022–2026, z divided by the measured spread
    k for that model and period, k ≥ 1), with the gain adopted at 80% power and noise's
    adopted rate:

    | Model | Current | Calibrated p < 0.10 each | Calibrated p < 0.20 each |
    |---|---|---|---|
    | Elo-anchored | 0.0014 (0%) | **0.0009 (0%)** | 0.0006 (0.5%) |
    | V2 boosters | 0.0014 (0%) | 0.0011 (0.5%) | 0.0008 (2%) |
    | Totals | 0.14 (0%) | 0.14 (0%) | 0.12 (3%) |
    | Spread | 0.077 (0.5%) | 0.080 (1%) | 0.058 (3%) |
    | Strikeouts | 0.018 (1%) | 0.033 (1%) | 0.027 (2%) |

    For the Elo-anchored model (the model of the one adopted home-win feature, lineup defence) the
    calibrated p < 0.10 rule finds a 0.0003 gain 27.5% of the time instead of 7.5%, at no cost in
    false positives. For the boosters a calibrated rule buys little or loses power: their limit
    is fit-to-fit noise in 2017–2021, which a rule cannot remove; bagging seeds (200-ideas #14)
    would. k is measured on the same noise replicates the rates are counted on.

    **Adopted 2026-11-17 for the Elo-anchored feature suites** (user's decision):
    `model_experiments.ELO_ANCHORED_RULE` scores the seven `*_compact` feature suites and the
    `home_compact` datapoint ablation; `compact` (other model structures), `market` and all V2,
    totals, spread and strikeout tests keep the pre-registered rule. Re-scored from the recorded
    rows, no earlier decision changes: of 32 recorded `*_compact` variants (besides the seven
    baselines) the old rule
    adopted one (lineup defence) and the new one four, all defence variants (everything,
    framing + lineup defence, team defence), of which lineup defence is still the best on
    2017–2021 (z −2.81) and so still the choice; no weather, umpire, bullpen, swing or platoon
    variant passes, and none of the 10 `home_compact` datapoint-matrix rows passes 2017–2021.
    The 1% false-positive rate is per test: a suite of five variants has up to about 5%.
32. **Market-teacher screening does not work inside the protocol (2026-11-17, 200-ideas #1;
    not built into `src/`).** The idea: judge a candidate feature by the no-vig market price
    instead of results, whose noise hides small effects (item 31). Closing lines exist from 2021
    (SBR, `archive.platinum_game_odds`) and 2024 (Odds API), so 2021 is the only choosing season
    with a teacher; 2022–2026 would let the confirmation seasons inform the choice (§4). The
    Elo-anchored model on June–September 2021 (about 1,540 games), three forms, each checked
    against results on 2017–2019 (other games, choosing seasons):

    | Screen (2021) | What it measures | Rank correlation with 2017–2019 results |
    |---|---|---|
    | Fitted candidate scored against the close instead of results | Brier against the price | 0.42 over 32 recorded `*_compact` variants (2021 results: 0.32) |
    | Market log-odds minus our model's, on each column | what the market prices beyond our fit | 0.06 over 130 `_diff` columns (2021 results: 0.36) |
    | Market log-odds on the 14 model inputs plus the column | the market's own weight on the column | 0.35 close, 0.41 open (2021 results: 0.50) |

    The market's verdicts are three times as "significant" (median |t| 2.4 against 0.8 for 2021
    results) but no better at predicting results elsewhere, because they measure how the market
    weights a column, not whether it predicts wins. Where the two differ the market is often
    the one that is wrong for our purpose: it leans against lineup and team defence (lineup
    defence is the one adopted home-win feature: market t −2.0 and −3.8 against 2021 results
    +1.7 and +1.3) and against the Marcel prior (−5.6 against +2.1 on 2017–2019 results), and
    adding fitted columns of any kind moves the model away from the price (20 pure noise columns
    scored z +1.5 on average), so the first form mostly
    counts columns. Not adopted as a screen; the same finding argues against market-distilled
    training (#2, it would learn the market's weights) and leaves #177 and #198 without a basis.
    Scripts and outputs in `data/research/market_teacher_2026-11-17/` (outside git).
33. **Gap atlas: where the models lose to the market (2026-11-17, `src/modeling/gap_atlas.py`,
    200-ideas #3).** 2021 only (the one choosing season with closing prices); tables in
    `data/research/gap_atlas_2026-11-17/` (outside git). Model Brier minus market Brier on all
    games: Elo-anchored 0.0020 (0.0005 to 0.0034; 2,366 games, every month), V2 0.0022 (0.0001
    to 0.0043; 1,571 June–September games), totals 0.0004 (−0.0027 to 0.0036; 1,455 games, over
    at the closing line). 59 situation-by-model comparisons were made, so about 3 intervals
    would exclude zero by chance; four do (two-sided 95%, excess over other games):

    | Situation | Model | Games | Gap | Excess (95%) | Lean |
    |---|---|---|---|---|---|
    | Debut starter (< 15 career innings as a starter) | Elo-anchored | 444 | 0.0058 | +0.0047 (0.0003 to 0.0092) | +0.9 points to the debut team |
    | Model and market 5%+ apart | V2 | 361 | 0.0107 | +0.0110 (0.0030 to 0.0184) | model's side +7.1 points |
    | Doubleheader | V2 | 56 | 0.0190 | +0.0173 (0.0046 to 0.0325) | |
    | Model and market 10%+ apart (totals) | totals | 158 | 0.0192 | +0.0211 (0.0001 to 0.0423) | over +4.2 points |

    Two have a mechanism and outside support. **Large disagreements** are the known
    over-confidence against the market (`data/research/model_overconfidence_2026-10-16/`, 2024–2026 prices): where a model departs most from the
    price, the price is right. **Debut starters** carry 55% of the Elo-anchored model's
    whole gap (0.0058 × 444 of 0.0020 × 2,366 games; V2 37%), the model rating the debut side
    higher than the market; on 2017–2019 results (no market, separate games) the debut side won
    2.1 points (Elo-anchored, se 1.5) and 2.6 points (V2, se 1.9) less often than predicted. A
    fixed bias that size is worth only about 0.0001 Brier, so what the market adds there is who
    the debut pitcher is, the case for minor-league and prospect information (200-ideas #59–61).
    No calendar, weather, park, rest or opener situation shows an excess: April, the deadline
    and September are no worse than June. Opener games went the other way on results (+7.2 points
    on 2017–2019, −4.8 on 2021), so nothing there. The V2 doubleheader row (56 games; the
    Elo-anchored model shows nothing in its 104) is treated as chance.
34. **New-starter information from held data: nothing adopted (2026-11-17, after item 33).** The
    200-ideas #59-61 sources are not usable: minor-league stats need per-player MLB API requests,
    which break its non-bulk terms (the reason 100-list item 31 was not built, item 29); AAA
    Statcast starts in 2023, a confirmation season, under the same terms; prospect ranks come
    from MLB.com (no automated scripts) or FanGraphs (not recommended). Starter ratings use
    earlier *starts* only, so a pre-registered test added what the warehouse holds about a new
    starter to the Elo-anchored model (`ELO_ANCHORED_RULE`; script and outputs in
    `data/research/new_starter_2026-11-17/`, outside git, nothing in `src/`): a new-starter flag
    (< 15 career innings as a starter), the log of career innings as a starter, and a new
    starter's earlier MLB relief K-BB% (shrunk with 60 batters faced toward the 2016-2021 relief
    mean; windows end at `1 PRECEDING`, finished-later games not counted). Brier difference:

    | Variant | 2017-2021 (95%) | 2022-2026 (95%) | Adopted |
    |---|---|---|---|
    | Flag | −0.00002 (−0.00015 to 0.00011) | −0.00004 (−0.00019 to 0.00011) | no |
    | Flag + experience | −0.00010 (−0.00030 to 0.00011) | −0.00029 (−0.00055 to −0.00003) | no |
    | Flag + relief K-BB | +0.00002 (−0.00012 to 0.00016) | −0.00004 (−0.00019 to 0.00011) | no |
    | Everything | −0.00006 (−0.00028 to 0.00016) | −0.00030 (−0.00056 to −0.00004) | no |

    No variant passes 2017-2021 under either rule; two pass 2022-2026 alone, which cannot make the
    choice. The selection-period gain matches the item 33 estimate that fixing the debut-side bias
    is worth about 0.0001, under the 0.0009 the test can see (item 31). What the market knows about
    debut starters is who they are, which the warehouse does not hold. The one free source left is
    draft position (the MLB Stats API draft endpoint, one request per draft year), not pulled (the
    user's choice). The table is the rerun of 2026-11-17 with career innings rounded (some 15.0
    are stored as 14.999999999999998 in `gold.pitcher_game_stats`, so a plain `< 15` called them
    new); the first run differed only in the sixth decimal.
35. **Validation of items 31–34 against the raw data (2026-11-17).** Independent checkers in
    `data/research/validation_2026-11-17/` (outside git), each written without the code it checks
    and each shown to catch planted errors: the power tables recomputed from the replicate files
    (scored games 6,381 and 7,861 equal the decided June–September games in `silver.games`); the
    rule table and noise spreads; the re-scoring from `meta.model_experiments`; the market-teacher
    regressions re-derived for all 130 columns (two forms, identical t values), the defence t
    values and the game counts (1,541 and 2,366); every point estimate of the 62 gap-atlas rows
    from `silver.games`, `silver.game_boxscore` starter lines and the saved runs (0 mismatches);
    the three new-starter columns on all 24,295 games from `silver.pitches` and the box scores
    (0 mismatches) and their results rescored with separate code (0 mismatches). Found and
    fixed: the item 31 noise rates written from the first 40 noise runs (now the 200), the
    noise spread range, the count of recorded variants (32, not 39), the market placebo mean
    (+1.5, not +1.6), the atlas comparison count (59) and debut shares (55% and 37%), and the
    14.999999999999998-innings boundary in `gap_atlas.py` (2 starts in 2017–2019 flagged as
    debuts; the 2021 tables are byte-identical after the fix) and in the new-starter test.

36. **Pitch sequencing and the next-pitch model (2026-11-23, `src/sequencing/`).** Built to predict the
   next pitch's class from what is known before it is thrown, with the descriptive analytics and
   outcome models on the same tables (§2, Pitch sequencing). The next pitch is predictable beyond
   what any pitcher-mix baseline knows: LightGBM log loss 1.180 against 1.332 (the best rolling
   baseline) on 2022–2026, better in all nine test seasons, with calibration error 0.005; what the
   pitcher has thrown today and his trailing mix carry most of it, the batter's history a little
   (-0.0008) and the tunnel geometry nothing (reproducing `tunnel_gate`). What was not done or does
   not hold: sequence effects on a pitch's outcome are associations (the pitch-only expectation and
   the propensity weights adjust for observed context only; the earlier pitches add 0.0005–0.0007 to
   the whiff and called-strike models and nothing to swing or contact), pitch classes drift across
   seasons (the sweeper), 2026's plate and zone changed (gap 19), the leverage index is not in
   Statcast, LightGBM trains on 150,000 pitches per season, and the three tables and the three
   `next_pitch_*` tables are not in `WAREHOUSE_CONTRACTS` (adding them edits `warehouse.py`, which marks
   about 19 tables stale, so it was left for a decision): `--validate` lists them as documented but not
   contracted, as it does 18 other tables. Nothing here feeds the home-win, totals, spread or strikeout
   models. (The three tables have contracts since 2026-12-01, when the contracts moved to `contracts.py`.)
37. **All pitches re-pulled (2026-11-29; 2016–2019 and 2021–2026).** Against the earlier pulls no
   pitch is missing; the 2026 postseason (16 games) and one 2024 pitch are new. What changed:
   `delta_run_exp` on about 88% of pitches in every season (correlation 0.997, 99th percentile
   about 0.06); pitch types on 0.3–0.5% of pitches a season from 2022 (SL→ST, FC→SL, CU→KC/SV; 2026
   now matches Savant's pitch-type file on 3,727 of 3,745 rows, 3,530 before); expected values on
   200–2,000 batted balls a season before 2026. **Values lost, left as sent:** the wOBA denominator
   on 2,211 plate appearances that had one (870 of them in 32 games with no tracking at all) and
   hit coordinates in 12 games of 2016–2018 (670 balls; 21 fewer `fielder_defense_game` rows, and
   less spray data for pull and pull-air). Savant's published 2026 values leave a plate appearance
   without a denominator out of wOBA and xwOBA, so wOBA sums do too; counts take every strikeout,
   walk and hit batter (`batter_rates.COUNTED_PA`). Model counts still leave out batted balls
   without a denominator (about 1% of plate appearances, as before). The pitch graders were
   retrained on seasons up to 2021 (the owner's choice): against the previous values Stuff+
   correlates 0.947 per start, Location+ 0.993, Swing Decision+ 0.996, tunneling 0.9996; Stuff+
   against the next season's xwOBA allowed went from -0.395 to -0.411. Every frozen fit built from
   pitches (umpire strike model, fielding responsibility, reliever rest, park ball carry, timing
   windows) was refitted. Recorded model runs and the Brier numbers in this section that precede
   this item were computed on the earlier pitches. The home-win run and model were then recorded
   again and pinned (`cba9e94a`, `66d5244a`; §2); the recorded totals, spread and strikeout runs
   still come from the earlier pitches.

38. **Play-by-play against the market: phase 1 and phase 2 screens both failed, project
   stopped (2026-12-03).** The goal (the user's) was a home-win model built with the MLB play-by-play
   (`bronze.mlb_pbp_*`, §2 `mlb_play_by_play.py`) that beats the Odds API close on Brier, with no
   market input. The test was fixed first (`src/modeling/market_verdict.py`, commit 1f389e4): the
   Elo-anchored model starts +0.00146 behind the 2024 close (V2 cannot take the test: it predicts
   June–September only). Phase 1 was four feature families; phase 2, a run-value model, was to
   follow only if a family was adopted (the user's gate).

   *Prior evidence.* Team steal attempts were already tested in `lineup_context` (item 29: no
   gain), baserunning is 2.2% of the run margin's variance (win explainer), and team histories of
   the baserunning and fielding pieces added no margin signal there. So, at the user's choice, the
   families were screened in a throwaway script before any table was built
   (`data/research/pbp_family_screen_2026-12-03/`), with a pass mark of −0.0003 Brier.

   *Screen.* Each game's home-minus-away values from earlier games only (frames end at
   `1 PRECEDING` by first pitch; games finished on a later day count in no history), shrunk to
   2016 league rates: **lineup baserunning** (tonight's nine starters: steal attempts per time on
   first with second open, k = 50; steal success, k = 10; extra bases taken on singles and
   doubles, k = 20; outs on the bases per time on base, k = 100); **running-game control**
   (tonight's catcher and starter: attempts against per opportunity, k = 100; caught-stealing
   rate, k = 30; pickoff throws per opportunity, k = 100; the catcher from Statcast's
   `fielder_2`); **defence from the scoring** (team errors and unearned runs per game over the
   previous 162 games); **bullpen inherited runners** (the share of runners on base when a
   reliever entered who scored, previous 162 team games, k = 30). Look-ahead test: with every
   pitch and play from 2019-07-01 on deleted, the 8,544 earlier games were identical (largest
   difference 0.0, same missing values) and 15,737 later games changed. Scored on 2017–2021
   June–September (6,381 games) against the Elo-anchored model without the family; 2022–2026
   never entered the screen.

   | family | Brier change | 95% interval | seasons better | 2017 | 2018 | 2019 | 2021 |
   |---|---|---|---|---|---|---|---|
   | lineup baserunning | +0.00015 | −0.00016 … +0.00046 | 1/4 | −0.00049 | +0.00061 | +0.00026 | +0.00023 |
   | running-game control | +0.00021 | −0.00019 … +0.00060 | 2/4 | −0.00033 | +0.00091 | +0.00031 | −0.00005 |
   | defence from scoring | +0.00027 | +0.00008 … +0.00046 | 0/4 | +0.00085 | +0.00020 | +0.00002 | +0.00001 |
   | bullpen inherited runners | +0.00005 | −0.00003 … +0.00014 | 1/4 | +0.00003 | +0.00000 | −0.00005 | +0.00022 |
   | all four | +0.00067 | +0.00013 … +0.00118 | 0/4 | +0.00027 | +0.00145 | +0.00057 | +0.00039 |

   Every family makes the model worse. The most favourable end of any interval is about −0.0002,
   against the roughly −0.0025 the model would need to beat the close, so even a family the screen
   measured badly could not close a tenth of the gap. The screen's approximations (an error is
   credited on each runner movement it touches, so one error can count twice; a play's pitcher is
   the one who finished it, which blurs inherited-runner attribution) are far too small to turn
   +0.0007 into −0.0025. **The gate stopped the project at this point: no family table was
   built, and `market_verdict --final` was never run.** 2025–2026 remain unscored and
   sealed for any later attempt; no verdict log exists.

   *Phase 2, by the user's override.* After the phase 1 result, and before any phase 2 result
   existed, the user chose to build phase 2 anyway. Its design, variants and stop rule were
   written down before the first feature was built
   (`data/research/pbp_run_value_screen_2026-12-03/PREREGISTRATION.md`). Run expectancy for the 24
   base-out states (Statcast states per plate appearance; innings 1–8, the game's last
   half-inning dropped) and event values were fitted once on 2016–2019 and 2021, so 2017–2019 and
   2021 use values fitted on their own seasons (the grader convention). Batting events are valued
   by their mean RE24, centred on the average plate appearance (home run +1.38, double +0.77,
   single +0.46, walk +0.32, strikeout −0.27, ground-ball double play −0.82); running events from
   the play-by-play by the RE change of plate appearances with exactly one of them (steal of
   second +0.15, caught stealing at second −0.52, wild pitch +0.18, pickoff at first −0.42).
   Three lag-1 career ratings, home minus away: **lineup runs** (each listed starter's batting
   runs plus their own steal, caught-stealing and pickoff runs, per PA, k = 200; mean of the
   nine); **starter runs allowed** (batting and running events while on the mound, per batter
   faced, k = 300); **bullpen runs allowed** (the team's non-starters, previous 162 team games,
   k = 300). Look-ahead test as in phase 1: the 8,544 games before 2019-07-01 were unchanged
   (largest difference 3e-17), 15,737 later games changed. An independent pandas recomputation
   matched every game (largest difference 1e-13, same missing values). Correlation with the
   input each overlaps, 2017–2021: lineup runs with lineup wOBA 0.93; starter with starter xwOBA
   allowed −0.68; bullpen with bullpen FIP −0.60 (the signs follow each input's direction).

   Scored like phase 1 (2017–2021 June–September, 6,381 games, the Elo-anchored model with and
   without the variant), under the Elo-anchored adoption rule (`ELO_ANCHORED_RULE`, one-sided
   α = 0.10):

   | variant | Brier change | 95% interval | z | seasons better | 2017 | 2018 | 2019 | 2021 |
   |---|---|---|---|---|---|---|---|---|
   | lineup runs | +0.00000 | −0.00013 … +0.00012 | 0.00 | 3/4 | +0.00020 | −0.00001 | −0.00009 | −0.00011 |
   | starter + bullpen runs allowed | +0.00032 | −0.00007 … +0.00072 | 1.60 | 0/4 | +0.00026 | +0.00025 | +0.00056 | +0.00021 |
   | all three | +0.00033 | −0.00009 … +0.00075 | 1.52 | 0/4 | +0.00048 | +0.00026 | +0.00045 | +0.00011 |

   No variant passes, so by the pre-registered stop rule nothing was scored on 2022–2024, no
   variant was tried after the result, and `market_verdict --development` and `--final` were not
   run. The lineup rating repeats lineup wOBA (it adds exactly nothing); the pitching ratings,
   which overlap the existing inputs least, make the model worse in every season. None of the four
   phase 1 families or the three career run-value ratings improves the Elo-anchored model, and the
   gap to the close stays +0.00146 on 2024. **2025–2026 remain sealed.**
39. **Beat-the-market research, round 1: 14 candidates, none passed (2026-12-03).** The user's
   goal is to try as many models and features as it takes to beat the Odds API close on the
   home-win moneyline. Their choices:
   - The target is the moneyline only, scored by the fixed test of item 38
     (`market_verdict.py`).
   - No market inputs.
   - Exactly one finalist will ever see the sealed 2025–2026 seasons.
   - Round 1 is a wide, cheap screen.

   *Choosing the candidates.* They come from the 200-idea list (item 30). Anything already in
   `meta.model_experiments` was excluded: the booster classes, the Brier objective, the C grid,
   splines, interactions, recency weighting and stacking. Ideas the gap atlas (item 33) points
   at, where the model has little data, were favoured.

   *Pre-registration.* The 15 candidates, every constant and the stop rule were written down
   before any feature existed
   (`data/research/market_round1_2026-12-03/PREREGISTRATION.md`). Two amendments were made, both
   before any value existed:
   - Bullpen Stuff+ (#74/#104) was dropped. Stuff+ is graded for starters only, so the bullpen
     version would need a new grader.
   - The schedule adjustment's sign was corrected.

   *Setup.* Each candidate was added to the Elo-anchored model, or changed the way it is fitted,
   and was walk-forward scored on 2017–2021 June–September (6,381 games) against the unchanged
   model under `ELO_ANCHORED_RULE` (one-sided α = 0.10, z below −1.28). The season-phase
   candidate was declared in advance as aimed at the early season and scored on all months.
   The harness's base model reproduces `compact_logistic` exactly.

   | # | candidate | Brier change | 95% interval | z | seasons better | Mar–May change |
   |---|---|---|---|---|---|---|
   | R1 | offence/defence ratings → Pythagenpat log-odds | +0.00020 | −0.00001 … +0.00042 | +1.80 | 1/4 | +0.00010 |
   | R2 | the same from BaseRuns (deserved runs) | +0.00020 | +0.00005 … +0.00034 | +2.68 | 1/4 | −0.00002 |
   | R4 | the home team's own home edge (3 seasons, shrunk) | +0.00001 | −0.00012 … +0.00014 | +0.13 | 1/4 | +0.00003 |
   | R5 | BaseRuns differential per game, last 162 | −0.00000 | −0.00008 … +0.00007 | −0.11 | 3/4 | −0.00001 |
   | R6 | schedule-adjusted run differential | +0.00001 | −0.00002 … +0.00003 | +0.64 | 3/4 | +0.00003 |
   | R7 | lineup continuity from last season | +0.00009 | −0.00004 … +0.00022 | +1.33 | 2/4 | −0.00018 |
   | S5 | Elo × starters' low information | +0.00002 | −0.00003 … +0.00007 | +0.60 | 2/4 | +0.00004 |
   | P3 | expected starter depth × (starter − bullpen run value) | +0.00017 | −0.00011 … +0.00045 | +1.17 | 1/4 | +0.00050 |
   | P4 | tonight's lineup wOBA minus the team's usual | +0.00026 | −0.00008 … +0.00061 | +1.49 | 1/4 | +0.00022 |
   | S7 | Elo and run differential × early-season weight (all months) | +0.00019 | +0.00008 … +0.00031 | +3.17 | 1/4 | +0.00047 |
   | S1 | trained on BaseRuns win chance instead of 0/1 | +0.00181 | +0.00099 … +0.00260 | +4.41 | 0/4 | +0.00066 |
   | S4 | one penalty per input family (nested leave-one-season-out) | −0.00001 | −0.00013 … +0.00011 | −0.15 | 2/4 | −0.00020 |
   | S6 | 25 season-bootstrap fits averaged | +0.00003 | −0.00003 … +0.00008 | +1.01 | 2/4 | +0.00006 |
   | M1 | Elo as a fixed offset | +0.00008 | −0.00045 … +0.00061 | +0.29 | 1/4 | +0.00023 |

   **No candidate passes.** The best z is −0.15, against −1.28 needed. Per the stop rule:
   - nothing was scored on 2022–2024;
   - no candidate was changed after its result;
   - `market_verdict` was not run;
   - **2025–2026 remain sealed.**

   As item 31 predicted, the screen sees no effect of 0.0002 or less, and none of these comes
   near the roughly 0.0025 the model would need. Several candidates are worse in 2017, the year
   with only one training season.

   The deserved-outcome label (S1) is clearly harmful. Fitting to a smoother label makes the
   logistic over-confident against the real outcomes.

   Separate team, offence/defence and schedule ratings add nothing beyond Elo and the
   run-differential strength input. The early-season and uncertainty adjustments do not help
   March–May either.

   The survivor checks (a look-ahead test and an independent recomputation) were not needed.
   A round 2 needs its own pre-registration.
40. **Beat-the-market research, round 2: one candidate cleared selection and failed
   confirmation (2026-12-03).** This round followed item 39, at the user's request.

   *Pre-registration.* Nine candidates were written down before any value existed
   (`data/research/market_round2_2026-12-03/PREREGISTRATION.md`). Two candidates were dropped
   before building:
   - a decayed version of the item 38 run-value ratings, because it was a variant proposed
     after that result;
   - real bullpen Stuff+, because Stuff+ is graded for starters only.

   Three changes were made before any value existed:
   - the joint model's inputs to the base are out-of-fold;
   - the joint model's same-game results are training helpers only. Scrambling the test season's
     runs and innings moves its predictions by exactly 0;
   - its Poisson penalty was matched to the base's, since the written alpha was about 120 times
     too strong.

   Building also caught a column-name collision in the odds-ratio matchup that switched off its
   shrinkage. It was fixed before the screen.

   *Selection* was scored on 2017–2021 June–September against the Elo-anchored model under
   `ELO_ANCHORED_RULE`. J1a and J2 have no 2016 values, so they were scored on 2018–2021.

   | # | candidate | Brier change | 95% interval | z | seasons better |
   |---|---|---|---|---|---|
   | J1a | joint Poisson runs model, its log-odds as an input | −0.00013 | −0.00055 … +0.00026 | −0.63 | 2/3 |
   | J1b | the joint runs model alone | +0.00179 | +0.00047 … +0.00306 | +2.71 | 0/4 |
   | J2 | the spread (margin) model's win chance as an input | −0.00095 | −0.00163 … −0.00029 | −2.78 | 3/3 |
   | J3 | equal mean of the base and J1b | +0.00008 | −0.00057 … +0.00072 | +0.26 | 2/4 |
   | P5 | bullpen CSW% weighted by 30-day use | +0.00005 | −0.00024 … +0.00033 | +0.34 | 1/4 |
   | P6 | starter fastball velocity, last start against his own baseline | +0.00006 | −0.00003 … +0.00016 | +1.26 | 0/4 |
   | P7 | lineup EV90 (power) | +0.00020 | −0.00013 … +0.00051 | +1.23 | 1/4 |
   | P9 | event-level odds-ratio matchup with the starter, in runs | +0.00021 | −0.00004 … +0.00048 | +1.61 | 1/4 |
   | P10 | starter age, weighted by how little he has pitched | +0.00006 | −0.00006 … +0.00018 | +0.94 | 2/4 |

   *Checking J2.* J2 read the stored walk-forward spread run (`196f01d2`, 158 inputs, no
   market input). Three problems came up:
   - **Confound.** That run predicts only June–October games not called short. The base
     trained on the same rows, without the spread input, already gained −0.00035. Part of that
     is outcome-based: rain-shortened games are only known afterwards.
   - **Reproduction.** Refitting the stored configuration did not reproduce the run exactly
     (mean |Δp| 0.005). No spread, totals or feature code has changed since the run. Seven of
     its input tables were rebuilt later on 2026-11-29, after the full pitch re-pull (item 37).
   - **Disclosure.** Checking the stored run showed the spread model's own 2022–24 win Brier:
     an indirect look at the confirmation seasons.

   J2 was therefore refitted to predict every game in every month, trained as configured on
   earlier seasons only, and scored again. It still passed selection (2018–2021, all 4,756
   games): −0.00059 (−0.00107 … −0.00010), z −2.38, 3/3 seasons.

   It **failed confirmation** on 2022–2024 (4,758 games, scored once): −0.00004
   (−0.00040 … +0.00030), z −0.20. By season: 2022 +0.00019, 2023 −0.00006, 2024 −0.00026.

   **Nothing adopted.** There is no finalist, so `market_verdict` was not run, and
   **2025–2026 remain sealed.** Looks at 2022–2024 across rounds: 2, the indirect one and J2's
   confirmation.

   A model trained on run margin, blended with the Elo-anchored model, helped through 2021 and
   not after. With about 23 candidates screened across rounds 1–2, one false pass in selection
   was expected. The best confirmation season, 2024 at −0.00026, is about a sixth of the
   +0.00146 gap to the close.
41. **Beat-the-market research, round 3: 7 candidates, none passed (2026-12-03).** This round
   followed item 40, at the user's request.

   *Pre-registration.* Written before any value existed
   (`data/research/market_round3_2026-12-03/PREREGISTRATION.md`). It adds two rules:
   - **At most one model per round is scored on 2022-2024.** Those seasons had already been
     looked at twice.
   - **The expected false passes are written down:** about 0.7 among 7 candidates at the
     one-sided 10% level.

   **Correction.** Items 39 and 40 dropped bullpen Stuff+ because "Stuff+ is graded for starters
   only". That was wrong.
   - `pitch_plus.grade_pitcher_games` grades every pitch, relief included; only
     `pitcher_game_plus_sql` keeps starters.
   - Regraded with the frozen graders, starters match `gold.pitcher_game_plus` to within its
     rounding (≤ 0.005). 208,707 pitcher-games were graded.

   *Selection* was scored on 2017–2021 June–September against the Elo-anchored model under
   `ELO_ANCHORED_RULE`. C1 has no 2016 values, so it was scored on 2018–2021.

   | # | candidate | Brier change | 95% interval | z | seasons better |
   |---|---|---|---|---|---|
   | T1 | base trained on June–October games only | −0.00005 | −0.00044 … +0.00036 | −0.24 | 3/4 |
   | T1 | the same, scored on all months | +0.00001 | −0.00031 … +0.00034 | +0.08 | 1/4 |
   | E1 | inputs divided by the previous season's spread | +0.00006 | −0.00009 … +0.00021 | +0.75 | 2/4 |
   | B1 | bullpen Stuff+ and Location+, weighted by 30-day use | −0.00004 | −0.00052 … +0.00044 | −0.16 | 2/4 |
   | F1 | lineup's earlier plate appearances against the starter | +0.00011 | −0.00012 … +0.00033 | +0.99 | 2/4 |
   | G1 | ground-ball starter × fly-ball lineup | −0.00001 | −0.00020 … +0.00018 | −0.09 | 2/4 |
   | W1 | lineup's consecutive days started | +0.00003 | −0.00003 … +0.00010 | +1.07 | 2/4 |
   | C1 | starter runs-per-batter composite (ridge, from starts) | −0.00014 | −0.00052 … +0.00023 | −0.71 | 2/3 |

   **Nothing passed, and the round stopped.** No model was scored on 2022–2024, which stays
   at 2 looks. `market_verdict` was not run. **2025–2026 remain sealed.**

   T1 tested the training-row effect seen with J2 in item 40 using the month alone. It did
   not carry over: the −0.00035 found there came from also dropping games called short,
   which are known only afterwards.

   C1's composite is fitted on earlier seasons' starts only. Scrambling a test season's runs
   and batters faced moved its predictions by exactly 0.

   Across rounds 1–3, 30 candidates have been screened. Every effect was 0.0003 or smaller,
   apart from J2, which did not hold. The base still trails the 2024 close by 0.00146.
42. **Beat-the-market research, round 4: a ceiling on talent, and a team-strength forecast
   that did not hold (2026-12-03).** The user asked for the research to continue until the
   goal is met. Files are in `data/research/market_round4_2026-12-03/`.

   *Oracle bound (diagnostic, leaky by design, never a candidate).* Columns built from games
   played *after* the one predicted, within the same season, were added to the Elo-anchored
   model and scored on 2017–2021.

   | Oracle added | June–Sept | All months | April–May |
   |---|---|---|---|
   | Rest-of-season xwOBA of the lineup, the starter and the bullpen | −0.00030 | −0.00043 | −0.00072 |
   | Rest-of-season team run differential per game | −0.00092 | −0.00100 | −0.00122 |
   | Both | −0.00079 | −0.00090 | −0.00119 |
   | Full-season team run differential without the game itself | −0.00055 | −0.00083 | — |

   - A looser penalty (C = 0.1 to 100) does not raise it; the base's C = 0.01 does best.
   - **This is a lower bound, not a ceiling.** A rest-of-season average is a noisy proxy for
     talent. A split-half test (`oracle_reliability.py`) was run after the entry first
     said "at most":
     - rest-of-season run differential from alternate later games correlates only 0.33
       between halves;
     - the full proxy gains −0.00059 and each half −0.00038 (all months);
     - that implies a reliability of about 0.45, and a noise-free team-strength value of
       roughly −0.0013. Scaled to the shrunk oracle above, about −0.002.
   - **Perfect knowledge of current team strength would be worth about the size of the gap**
     to the close (0.00146 on 2024, 0.0020 on 2021, item 33). Player-level talent is worth
     much less. The market's edge is therefore consistent with a better estimate of each
     team's current strength, which the warehouse's pre-game data has not produced: rounds
     1–4 and phase 2 tried more than ten team ratings.

   *Round 4 tested that team-level part with a fair comparator: the base trained on exactly
   the same rows.* Two candidates were pre-registered after the oracle; the oracle's 2017–2021
   look chose the direction, as the pre-registration discloses. Both are ridge regressions,
   fitted on earlier seasons only, that forecast each team's rest-of-season strength from
   pre-game state (Elo, prior, season-to-date run differential and xwOBA, games played):
   - **D1** forecasts run differential per game.
   - **D2** forecasts the xwOBA difference per plate appearance.

   Checks run before the screen:
   - scrambling a test season's targets moved its forecasts by exactly 0;
   - a 2019-07-01 cutoff left all earlier rows unchanged;
   - a pandas recomputation of D1's rows matched to 9e-13, and a planted error was caught.

   | # | 2018–2021 (selection) | z | 2022–2024 (confirmation) | z |
   |---|---|---|---|---|
   | D1 | −0.00005 (−0.00012 … +0.00002), 2/3 | −1.30, passes | +0.00005 (−0.00007 … +0.00016), 0/3 | +0.79, fails |
   | D2 | −0.00005 (−0.00013 … +0.00003), 2/3 | −1.15, fails | — | — |

   **Nothing adopted.** 2022–2024 has now been looked at 3 times. `market_verdict` was not
   run, and **2025–2026 remain sealed.**

   **Correction to item 41.** It said round 2's −0.00035 "came from" dropping games called
   short. That overstates it.
   - Trained on June–October by month alone (T1), 2018–2021 was about −0.00015 (2018
     −0.00023, 2019 −0.00015, 2021 −0.00008).
   - The round 2 figure was scored on different, outcome-selected rows.
   - Part of the effect may be the month restriction. T1 still failed selection on 2017–2021.
43. **Beat-the-market research, round 5: projections and roster strength, none passed
   (2026-12-04).** Files are in `data/research/market_round5_2026-12-04/`.

   Item 42 found that current team strength is worth about the gap, so this round rebuilt
   strength from the players actually present. It used Marcel-style projections of each
   player's xwOBA (as hitter, or allowed as pitcher):
   - the current season to the previous game, weight 6, plus the three most recent held
     seasons, weights 5/4/3 (2021 uses 2019–2017);
   - regressed to the previous season's league with 2,400 (batters) or 3,000 (pitchers)
     weighted PA;
   - Marcel ageing.

   Nothing before had used recency-weighted multi-season projections with ageing. The four
   candidates:
   - M1: tonight's lineup.
   - M2: tonight's starter.
   - M3: the bullpen, weighted by relief pitches in the last 30 days.
   - R1: a roster strength. Batting projection weighted by each batter's PA for the team in
     the last 30 days, minus pitching projection weighted by batters faced.

   Rebuilding with a 2019-07-01 cutoff left all 8,544 earlier games unchanged, and 15,739 of
   15,746 later games changed.

   | # | 2017–2021 June–Sept | 95% interval | z | seasons better |
   |---|---|---|---|---|
   | M1 | −0.00012 | −0.00039 … +0.00017 | −0.81 | 3/4 |
   | M2 | +0.00013 | +0.00001 … +0.00026 | +2.07 | 0/4 |
   | M3 | +0.00002 | −0.00010 … +0.00016 | +0.38 | 2/4 |
   | R1 | −0.00000 | −0.00023 … +0.00023 | −0.02 | 3/4 |

   **Nothing passed, and the round stopped.** 2022–2024 stays at 3 looks. `market_verdict`
   was not run, and **2025–2026 remain sealed.**

   The starter projection was worse in every season. The base's empirical-Bayes starter rates
   plus Stuff+ already carry the starter better than a pooled xwOBA projection does.

   **Where the research stands after items 38–43.** About 36 candidates have been screened,
   and none was adopted. Two passed 2017–2021 and failed 2022–2024 (J2, D1).
   - Perfect knowledge of current team strength would be worth about the gap (item 42).
   - Every way of estimating it from the warehouse's pre-game data has fallen short: team
     ratings, run-value ratings, learned forecasts, projections and roster strength.
   - What the closing price knows beyond that is most likely roster and health news:
     injured-list moves, call-ups, trades, rest days. The warehouse does not hold it.
   - The obvious source is the MLB Stats API transactions endpoint, which raises the same
     terms question as the draft data declined in item 34. The other option is capturing
     news from 2027 on.

44. **2000–2015 history load (2026-12-09; built in a copy, validated, then installed as `data/warehouse.duckdb` the same day; the previous live file is kept as `data/warehouse.pre-history-2000.duckdb`, 12 GB, delete when no longer needed).**
    The user chose box scores, schedule, lineups and play-by-play for 2000–2015 in the model tables
    (2020 stays isolated) and to delete the 11 GB backup first. Built on branch `feat/history-2000`
    in a copy; the live file is untouched until the differences are reviewed.
    * **Sources.** 38,870 regular-season games (2000: 2,429 + 35 never played, then 2,426–2,431 a
      season) from the MLB Stats API: schedule, boxscore (1 request a game, cached), play-by-play
      (3.8 GB cached; 35 games of 2000 listed `Final` have no plays and no at-bats and were skipped),
      and `bronze.mlb_schedule_info` / `bronze.mlb_first_pitch` for 2000–2026. About 77,800
      play-by-play and boxscore requests, none repeated. Retrosheet (2015–2025) and Statcast
      (2016+) were not extended, so for 2000–2015 there are no pitches, weather or umpires.
    * **What 2000–2015 adds to the 2016+ rows.** Elo and Marcel priors now start in 2000 (the Elo
      difference to live falls from 2.5 points in 2016 to 0.01 in 2026), career and prior-season
      windows of box-score stats (`pa_career`, `ip_career`, park factors, fielder games), 81-game
      windows at the start of 2016, and the umpire and framing history. Every other 2016+ column
      is unchanged except two classes: small rounding differences (0.01 in rounded columns) and the
      2023 suspended game above, which moves bat
      tracking, lineup and platoon columns from late 2023 on (verified with a control: live plus
      that one game in `silver.finished_later` reproduces the new `starter_pitch_mix` and
      `team_timing` exactly and `batter_swing_game` apart from 0.01 rounding ties). The 19 `stuff_plus` (max 0.03) and 10
      `location_plus` differences all fall in 2023–2024, the same pattern, but no control was run
      on the graders, so their cause is not verified. The carried-over
      history is checked by pattern, not by a control: those differences fall in 2016 and fade
      with the season (Elo, `ip_career`, park factors, `pyth_resid_r81` in 2016 only), and every
      game-level table without a carried window (pitch tunnel, swing decision, pitch sequence,
      play-by-play) is identical on all 2016+ rows.
    * **Code changes.** Quality gates that need pitches, Retrosheet or ballpark coordinates are
      scoped to the seasons that have them (`src/statcast/coverage.py`: `PITCHES_FIRST_SEASON`
      2016, `VENUE_COORDINATES_FIRST_SEASON` 2016; umpire, platoon, strikeout, team-roles,
      starter-extras, park-ball, air-weather, weather and travel gates); the schedule-info gate
      is 2,400–2,600 games in the largest season; `core/teams.py` maps the 2000–2011 names (Anaheim Angels, Montreal
      Expos, Tampa Bay Devil Rays, Florida Marlins); `bronze.mlb_first_pitch` drops the one
      exact duplicate (the 2014 Sydney opener) and its grain includes `scheduled_ts`.
    * **Season constants.** `LEAGUE_SEASON_CONSTANTS` gained 2000–2014 FIP constants, derived from
      MLB's league pitching totals (`/teams/stats`, 15 requests) as lgERA − (13 HR + 3 (BB + HBP) −
      2 K) / IP plus 0.008; the same derivation is 0.005–0.011 below the stored 2015–2021 constants
      (mean 0.008, all within 0.003 of it), which is the calibration. Each game's FIP uses its own
      season's constant, so no 2016+ value depends on them; they price only the 2000–2014 rows'
      own FIP. The league wOBA for those seasons is a placeholder (the fallback 0.317): wOBA comes
      from pitches, and there are none before 2016. `stat_stability.WOBA_WEIGHTS` is not extended
      for the same reason.
      `platinum.training_set` grows from 16,046 to 42,318 rows, and its 2000–2015 rows have none
      of the Statcast, lineup-quality or weather features: a walk-forward run now trains on
      them unless the run is limited to 2016 on. The recorded model runs, pins and dashboards were
      built on 2016+ and are stale until re-recorded. The legacy SBR odds tables read as stale
      (`core/teams.py` changed) and cannot be rebuilt: their raw feed (`mlb-odds-scraper/my_data.json`)
      is not on disk; their data is unchanged.
    * **Installing the copy (done 2026-12-09, steps below followed in order; `src.retrosheet.pipeline --from-warehouse` ran on the installed file, then `--validate` was clean and `--check` listed only the six legacy SBR odds tables).** (1) Run `src.retrosheet.pipeline --from-warehouse`
      against the installed file before any `warehouse --layers silver`: the copy's builds wrote
      the shared `data/processed/retrosheet/` parquet, which was restored to live's version, and a
      silver build that reads live's version silently turns the copy's matched 2015 crosswalk rows back to
      `no_mlb_season` (umpires, weather and the Retrosheet source of `silver.finished_later` for
      2015 would go with them). (2) The copy's `bronze.mlb_first_pitch` was re-fetched on
      2026-12-09, so its 2024–2026 statuses are newer than live's (298 live rows differ: games
      then scheduled or just finished). (3) `fetch_first_pitch` now requests 26 seasons instead of
      3 on every run, including the daily update (about 25 seconds). (4) The
      `bronze.mlb_schedule_info` gate was a fixed total (62,000–66,000), which the 2027 schedule
      would have passed; since 2026-12-26 it is 2,400–2,600 games in the largest season.
    * **After the install (2026-12-09): blanks and season floors.** An independent audit found the
      2000–2014 weather one-hots and their `*_x_elo` products, and the 2000–2015 umpire columns and
      starter edge shares, coded as 0 (or the 0.4264 prior), not missing. `data_pipeline.add_weather`
      and `add_umpire` now set them to NULL before `RETROSHEET_FIRST_SEASON` and
      `PITCHES_FIRST_SEASON`; 2016+ values are identical (verified on `platinum.game_features`:
      only `_built_at` differs). A diff of every model's run-time frame on 2016+ games against the
      pre-history file also found that the strikeout inputs read 2000–2015 box-score starts with
      their missing pitch counts filled with 0, which left every 2016 rate (`k_rate_shrunk_*`,
      `league_k_rate`, `putaway_*`, `whiff_*`) NaN: `strikeout_features` now drops every input game
      before `PITCHES_FIRST_SEASON`, and the 2016+ frame again equals the old one apart from the Elo
      and career carry and the 716404 class. `feature_sets.MODEL_FIRST_SEASON` (2016) is the default
      first season of the V2, totals, spread and Elo frames (`prepare_model_frame(first_season=)`);
      a run that wants the history lowers it on purpose. The totals and spread run-rate inputs now
      carry real 2015 run data into 2016. The previous file is kept as
      `data/warehouse.pre-nulls.duckdb`.
    * **Files this task changed** (the working tree also holds the player-pages work):
      `src/mlb/{fetch_mlb_games,mlb_lineups,mlb_play_by_play,fetch_schedule_info}.py`,
      `src/statcast/coverage.py` (new), `src/core/teams.py`, `src/odds/odds_api/close.py`,
      `src/warehouse/{finished_later,contracts}.py`, `src/players/{player_features,
      platoon_splits,platoon_corrected,defense}.py`, `src/features/{umpire,weather,air_weather,
      park_ball,schedule_travel,game_setting,team_roles,starter_extras}.py`,
      `src/strikeouts/{strikeout_matchup_inputs,strikeout_context_inputs}.py`,
      `src/totals/total_features.py`, their tests, `docs/markdown/{README,MLB_STATS_API}.md`.
    * **Checks.** 2,157 tests, mypy strict and ruff pass; every gate in `meta.dq_results` passes
      on the copy (the play-by-play gates: 13 starter and 22 batter mismatches in 126,330
      team-games and 1.84 million Statcast plate appearances, final score and scored runs agree in
      all 63,165 games); `--validate` is clean; 56 suspended games match the schedule's resume
      fields exactly.
45. **200 untested ideas and 10 models (2026-12-09), none built yet.** `data/research/reports/200
    untested ideas and 10 models 2026-12-09.md`, for the home-win model only. N1–N151 are new:
    none is in `meta.model_experiments`, market rounds 1–5, the play-by-play screens or the three
    earlier lists (item 30's 200 ideas, the 100 datapoints, the 100 Stuff+/Location+ features;
    the exclusion list is `data/research/untested_ideas_2026-12-09/tested_inventory.md`).
    N152–N200 are the 49 strongest still-untested items of item 30, re-ranked. Sections: the
    2000–2015 history (N1–N12), rating methods (N13–N34), training design (N35–N52), calibration
    (N53–N60), evaluation (N61–N74), starters (N75–N90), lineups (N91–N100), special games and
    hygiene (N101–N115), bullpen (N116–N119), new data (N120–N127), rating hygiene (N128–N133),
    regime methods (N134–N142), model variants (N143–N151). Ten model families are ranked, with
    where each runs (score-driven GAS ratings first; NGBoost and more tabular deep nets advised
    against). Sources come from a deep-research run whose claims were put to a three-vote check
    (18 held, 7 refuted and not used). Twenty ideas are marked Tier 1; most others are below the
    0.0014 Brier the test can see (item 31). Correctness fixes that need no test (counted from
    `venue_id` against each club's usual venue): 121 seven-inning 2021 games (`scheduled_innings`
    unused), about 44 neutral-site games in 2016–2026 and 12 games moved to the opponent's or another
    club's park, all still given Elo's +24 home edge.
    **Fixed 2026-12-11** (`team_strength.venue_home_edges`; built into a copy first, see below).
    The 2000–2026 classification: 83 neutral games (56 in 2016–2026), 16 at the visitor's park
    (5 in 2016–2026), 121 seven-inning games. Only `gold.team_strength` and
    `platinum.game_features` changed; every game's Elo moves slightly because the ratings carry
    forward (median change 0.00001 in probability, largest 0.072). Measured on 2017–2026
    June–September: Elo alone 0.24068 → 0.24067; the Elo-anchored model 0.23961 → 0.23961
    (vs Elo −0.00107 → −0.00106, 8/9 seasons either way). On the targeted 2016–2026 games
    alone, Elo Brier went from 0.2542 to 0.2491 on the 56 neutral games, 0.3076 to 0.2654 on the
    5 at the visitor's park and 0.2460 to 0.2453 on the seven-inning games; on the 27 neutral
    games of 2000–2015 it got worse (0.2443 → 0.2517, home teams won 59%). These are
    correctness fixes, too few games to test. Installed as live 2026-12-11; the previous file is
    `data/warehouse.pre-venue-fix.duckdb` (12 GB). The pinned V2 run and saved models predate it.
46. **Elo as a fixed offset was tested and not adopted (2026-12-12; ideas N41 and N36 of item 45).**
    Variants were written down before scoring (`data/research/elo_offset_2026-12-12/`, outside git).
    Model-structure changes, so the pre-registered rule (item 31): choose on 2017–2021 (6,381
    June–September games), confirm on 2022–2024 (4,758). **2025 and 2026 were not predicted.**
    Differences are Brier against the Elo-anchored model on the same games, with the date-block
    bootstrap interval and seasons improved; negative is better.

    | Variant (suite `offset`) | Brier 2017–21 / 2022–24 | 2017–2021 | 2022–2024 |
    |---|---|---|---|
    | Elo-anchored model (baseline) | 0.23757 / 0.23951 | — | — |
    | N41: offset, coefficient 1 | 0.23765 / 0.23994 | +0.00008 (−0.00036, +0.00052), 1/4 | +0.00042 (−0.00002, +0.00087), 0/3 |
    | N41: Elo slope unpenalised (**chosen**) | 0.23754 / 0.23954 | −0.00003 (−0.00015, +0.00008), 2/4 | +0.00003 (−0.00004, +0.00010), 0/3 |
    | N36: boosters on the offset, compact inputs (**chosen**) | 0.23780 / 0.24028 | +0.00023 (−0.00053, +0.00097), 1/4 | +0.00076 (+0.00010, +0.00141), 0/3 |
    | N36: V2 boosters on the offset, V2 inputs | 0.23899 / 0.24060 | +0.00142 (+0.00035, +0.00249), 1/4 | +0.00108 (+0.00018, +0.00195), 0/3 |
    | Control: boosters on compact inputs, no offset | 0.23853 / 0.24017 | +0.00096 (+0.00017, +0.00174), 0/4 | +0.00066 (−0.00001, +0.00133), 0/3 |

    Secondary metrics, 2017–21 / 2022–24:

    | Variant | Log loss | ROC AUC | Accuracy | Calibration slope | Intercept |
    |---|---|---|---|---|---|
    | Baseline | 0.6677 / 0.6717 | 0.6193 / 0.6147 | 0.5835 / 0.5818 | 1.049 / 0.963 | 0.016 / −0.027 |
    | Offset, coefficient 1 | 0.6679 / 0.6726 | 0.6186 / 0.6128 | 0.5836 / 0.5824 | 0.985 / 0.893 | 0.024 / −0.018 |
    | Elo slope unpenalised | 0.6676 / 0.6718 | 0.6194 / 0.6145 | 0.5836 / 0.5834 | 1.038 / 0.954 | 0.017 / −0.026 |
    | Boosters, compact inputs | 0.6682 / 0.6733 | 0.6172 / 0.6112 | 0.5819 / 0.5836 | 0.991 / 0.987 | 0.004 / −0.030 |
    | V2 boosters | 0.6706 / 0.6740 | 0.6126 / 0.6095 | 0.5783 / 0.5818 | 1.018 / 0.959 | 0.037 / −0.032 |

    * **Why the offset does not help.** The baseline's coefficient on `elo_logit`, on its raw scale,
      is 0.34–0.43 across the folds. Without a penalty it is 0.47–0.59, so the penalty does shrink
      Elo, but removing it barely moves a prediction. A coefficient of 1 is about twice what the
      data asks for beside `strength_rd_pg_diff` and the lineup inputs, and it makes the model
      overconfident on 2022–2024 (calibration slope 0.89). On 2017–2021 the intervals rule out a
      gain above 0.0004 (coefficient 1) or 0.00015 (free slope). Neither variant passes the
      calibrated rule of item 31 either.
    * **The offset helps V2 in the choice period only.** Against the V2 ensemble itself (suite
      `offset_v2`, 0.24005 / 0.24039), boosting from the offset gains −0.00107 (−0.00192, −0.00020;
      3/4) on 2017–2021 and nothing on 2022–2024 (+0.00021; −0.00046, +0.00087; 1/3). The
      2017–2021 folds train on 1–4 seasons and the 2022–2024 folds on 5–7, so one possible reason
      is that boosters relearn Elo well enough once they have more rows; that was not tested. Even
      with the offset, V2 trails the Elo-anchored model by 0.0014 and 0.0011.
    * **Checks.** The offset equals `gold.team_strength`'s pre-game Elo and the labels equal
      `silver.games` (0 differences); the baseline and both offset logistics were refitted with a
      separate Newton solver (offset models within 3e-6; the baseline within 7e-4, sklearn's default
      tolerance, which moves its Brier by 0.000005 and no verdict); rewriting every game from 2023
      on left earlier predictions of both offset logistics unchanged; 13 planted bugs were all caught
      by `tests/test_offset_models.py`.
    * Recorded in `meta.model_experiments` (suites `offset`, `offset_v2`, from an
      uncommitted tree on `da476c8`). The two chosen candidates, fitted on 2016–2024, are saved as
      `fbd95582…` and `f660480b…` in `meta.model_artifacts`; no pin or dashboard changed.

47. **The adoption test re-measured with 2025–26 sealed, and Phase 0 of the testing plan (2026-12-12).** The plan for
    item 45's ideas is `data/research/reports/Testing plan for the 200 ideas and 10 models 2026-12-12.md`; Phase 0's
    results are in `data/research/phase0_2026-12-12/RESULTS.md` (both outside git). Nothing was adopted and no 2025 or
    2026 game was scored.
    * New suites use `SEALED_PROTOCOL` or `SEALED_ELO_ANCHORED_PROTOCOL` (confirm on 2022–2024). Screen with
      `--selection-only --placebo` before looking at confirmation. Suites recorded earlier keep their protocols, and
      running one in full still scores through 2026.
    * With three confirmation seasons the Elo-anchored model needs **0.00144** Brier (pre-registered rule) or
      **0.00113** (calibrated) for 80% detection, against 0.0014 and 0.0009 in item 31. Noise passed 2017–21 0.5% / 5%
      of the time, 2022–24 1.5% / 2.5%, and never both (200 runs).
    * On box-score inputs, 17 training seasons beat 5 by 0.0003 on 2017–21: real but under the 0.0005 set in advance,
      and adopted only 12–20% of the time at that size, so more history is not being pursued. Scoring only the games a feature touches adds no power. Other standard errors
      and a margin score behave like the date bootstrap; an Elo control variate is badly biased.
    * The V2 boosters' Brier moves by 0.00006–0.00009 (standard deviation) with the seed alone, and one of nine other
      seeds passed the rule's 2017–21 half against the default. Do not read V2 differences under about 0.0002.
    * Four audits (largest misses, starter identity, doubleheader timing, the experiment ledger) found no data error
      that changes a result. Every game 2 of a doubleheader started 30 minutes or more after game 1's last play;
      lineup posting times are not held.
48. **Phase 1 of the testing plan: in-season refits, penalties, calibrators, residual trees (2026-12-12). Nothing
    passed.** Suites `in_season`, `online`, `residual_booster`, `penalty` and `calibrators` were pre-registered in
    `data/research/phase1_2026-12-12/` (outside git) and screened on 2017–2021; no variant passed, so no variant's
    2022–2024 score was read. (The saved N144 candidate's `C` was chosen over 2017–2024 afterwards; only the value
    was printed.)
    * Refitting the Elo-anchored model inside the season moved Brier by −0.00009 (weekly) and −0.00009 / −0.00013
      (daily, half-life 180 / 720 game days), every interval spanning 0. Note that a suite of this kind also needs a
      decision before adoption: §4 trains on earlier seasons only.
    * Choosing or averaging `C` moved it by at most 0.00004 (a fixed `C` of 0.001 to 1 spans −0.00009 to +0.00036
      against 0.01). The half-life 180 gain is mostly its stronger effective penalty: −0.00002 with that held level.
      Linear trees boosted from the logistic: +0.00016.
    * On the V2 ensemble, beta calibration (+0.00001), Venn–Abers (+0.00009) and choosing the calibrator per season
      (+0.00016) did not beat the sigmoid; a noise column there cost 0.00018.
    * Known defect, left as run: beta calibration does not force Kull's slopes to be non-negative, so the saved N54
      artifact is not monotone at low scores. Do not reuse it.
    * Penalty by input reliability (N143) and SIMEX (N37) were not run: the main rate inputs are already shrunk at
      their source and the others have no measured error variance.
49. **Phase 2 of the testing plan: rating systems against Elo (2026-12-12). Nothing passed.** Pi-ratings, score-driven
    run ratings (GAS), Dixon–Coles, segment Elo, score-driven starter ratings, a Kalman margin rating, dynamic
    Bradley–Terry, TrueSkill, rating stacks and dynamic model averaging: eight suites, pre-registered in
    `data/research/phase2_2026-12-12/` (outside git), settings tuned on 2001–2015, screened on 2017–2021. No variant
    passed, so none was scored on 2022–2024.
    * Best against the Elo-anchored model: the Elo + pi + GAS + Dixon–Coles stack −0.00008 and pi beside Elo −0.00006
      (3 of 4 seasons each, intervals span 0).
    * Alone, no rating beat Elo (0.23826): score-driven starters 0.23828, model averaging 0.23856, pi 0.23878. Elo's
      settings were tuned on these years and theirs were not.
    * The ratings' log-odds correlate 0.94–0.99 with Elo's (segment ratings 0.78–0.89), which is why they add little.
    * The rule matters for two of them: under the calibrated rule used for feature suites, pi beside Elo (z −1.64) and
      the four-rating stack (z −1.37) would have gone on to 2022–2024. The pre-registered rule was kept.
    * Known defects, left as run and none changing a verdict: segment ratings scale seven-inning games twice; model
      averaging skips Raftery's extra forgetting step; batters faced counts caught-stealing entries.
    * Items 48 and 49 were checked by two independent reviews (2026-12-12): no leak found and every 2017–2021
      figure reproduced. Findings and what was done: `data/research/validation_2026-12-12/RESOLUTION.md`.
50. **The V2 ensemble's weights are in practice equal (found 2026-12-12, open).** `optimize_ensemble_weights` (`sports_core.model_search`)
    minimises a Brier score that changes so little between weights that SLSQP stops at its starting point (one third
    each) and reports success; all three saved ensembles hold exactly that. So V2 experiment comparisons are of an
    equal-weight ensemble. The saved pinned V2 model is a single Gradient Boosting model, not this ensemble; whether its
    model search compared candidates with the ensemble was not checked. Left unchanged: an independent check found exact
    weights score slightly worse out of sample (0.24011 against 0.24005 on 2017–2021), and a fix would move every V2
    baseline.
51. **Phase 3 of the testing plan: starters and players (2026-12-12). Nothing passed.** Openers in Elo's starter
    adjustment (N76, N77), a club's record with its debutants (N75), player effects from game results (N29) and
    comparable-player projections (N91): four suites, pre-registered in `data/research/phase3_2026-12-12/` (outside
    git), screened on 2017–2021; no variant passed, so none was scored on 2022–2024.
    * Openers: neutralising a flagged starter, with or without crediting the bulk pitcher, moved Brier by at most
      0.00002 (a flagged starter is in 8.8% of scored games); Game Score per batter faced, for every start, +0.00003.
    * The club debut prior was the closest miss: −0.00016, z −1.23 against the rule's −1.28. That margin is small (1.5%
      of 200 bootstrap seeds would pass), so it is not strong evidence either way.
    * Player effects from results added almost nothing over Elo (margin −0.00007, over Elo +0.00001); comparables
      −0.00004 to −0.00001.
    * Two independent reviews found two defects, both fixed and rescreened with no change of verdict: comparables were
      zero for every 2021 game (they looked for 2020), and a suspended game could set a pitcher's debut club. Disclosed
      choices and test gaps are in `RESULTS.md` there.
    * Phases 1–3 put nothing through the screen, so the plan's stop rule pointed to its Phase 5 bundles of new
      information (item 52).
52. **Phase 5 of the testing plan: ten bundles of new information (2026-12-13). Nothing passed.** 60 columns in ten
    bundles (B1–B10), pre-registered in `data/research/phase5_2026-12-12/` (outside git), each added whole to the
    Elo-anchored model and screened on 2017–2021; none passed, so no 2022–2024 game was scored.
    * Parks was the only bundle on the right side of zero (−0.00003, 2 of 4 seasons). Starter change, talent and
      splits added +0.00007 to +0.00019; calendar, umpire and team tendencies, bullpen, matchup and lineup use
      +0.00037 to +0.00094; hitter talent +0.00143, mostly in 2017–18 where the model trains on one or two seasons.
    * The 2017–2021 gate reaches 80% power at roughly 0.0008 Brier, so gains of a few ten-thousandths are not
      ruled out.
    * Against the average of 200 noise draws of the same width, only parks, starter change and (slightly) starter
      splits do better than noise.
    * Before any score: a look-ahead rebuild, a second implementation of all 60 columns and planted-bug checks
      found four builder defects, all fixed first.
    * After the scores, two validator subagents re-scored all ten bundles (same numbers) and rebuilt all 60 columns
      (no leakage). They found three departures from the pre-registration: a hitter with no history was not 0 in
      `opp_adj_diff`, isolated power was per plate appearance, and unobserved rows started a Kalman clock. All three
      were fixed and the affected bundles (B2, B4, B5) screened again; no verdict changed. Points the
      pre-registration left open stay as built (its Amendment 4).
    * `opening_week`, `overseas_diff`, `sp_cold_diff` and `cold_diff` are all but absent from June–September and
      were not really tested. `ump_home_bias` rests on the umpire model frozen on ≤2021 and is not clean on the
      screening seasons.
    * `tests/test_phase5_builders.py` (added after the validation) runs all ten builders. With
      `test_phase5_bundles.py` it catches all 83 planted bugs, 54 of them only through its pinned column sums, which
      show that a value changed and not that the old one was right.
    * Before any use on unplayed games: the builders find the previous season through the current season's
      own rows, so on an opening day with nothing on file 15 columns read 0 (2021-04-01). Screened months
      are unaffected; opening-day training rows hold values a live run would not have. Not fixed.
    * A second subagent validation found no look-ahead and two small departures from the pre-registration,
      since fixed (Amendment 5): `callup_diff` missed pinch-running and defensive debuts, and `velo_diff` dropped a
      last start older than 365 days. B3 and B7 were screened again (+0.00007, +0.00068); neither passes. No
      validator has seen the fix.
    * The recorded rows come from an uncommitted tree.
    * The themes (T1–T24), B11 and Phase 6 were not run (the plan's stop rule).
53. **Retrosheet 2026 loaded, baselines re-recorded, two models promoted (2026-12-21).**
    * **Data.** Only `gl2026.zip` and `2026eve.zip` were downloaded and appended to the history in
      bronze. All 2,429 games matched; no earlier season's value changed. A subagent checked the
      raw files against bronze, recomputed the 2026 umpire and stolen-base features and found no
      leakage. Old warehouse: `data/warehouse_backup_pre_retrosheet2026_2026-12-21.duckdb`.
    * **Promoted.** The Elo-anchored model is the primary home-win model (V2 stays as the
      comparison). The two-part strikeout model replaced the one-part model.
    * **Recorded** from commit `8201534` (notebooks in `data/runs/*_20261221.ipynb`): V2
      `334a0ea1` (0.24140, 15,295 games), Elo-anchored `a4fe784b` (0.23976, 15,140), totals
      `5f822414` (squared error 20.133, 15,060), spread `66168758` (19.956, 15,060), strikeouts
      `f9b34a54` (4.901 per start, 44,904). The totals and spread model searches were not re-run,
      so their saved models are unchanged.
    * **Home win, the same games in each column (Brier):**

      | Model | 2017–2021 (7,279) | 2022–2024 (4,758) | 2025–2026 (3,103) |
      |---|---|---|---|
      | Elo-anchored | 0.23810 | 0.23958 | 0.24393 |
      | V2 | 0.24020 | 0.24034 | 0.24571 |
      | Elo alone | 0.23876 | 0.24115 | 0.24493 |

      Elo-anchored minus V2: −0.00210 (95% −0.00316 to −0.00101), −0.00076 (−0.00177 to
      +0.00021, not conclusive) and −0.00179 (−0.00284 to −0.00072).
    * **The other models, squared error on the games the old and new run share:** totals 20.135 →
      20.117 (14,278 games), spread 19.829 → 19.827, strikeouts 4.921 → 4.889 (43,340 starts;
      two-part and the new data together).
54. **The last 27 bugs of the code audit fixed (2026-12-27).** Each code fix has a test that fails on
    the old code; the check scripts were rerun, and the `add-season` steps were only reworded.
    * **Changes table values once rebuilt** (measured against the live warehouse):
      `consecutive_games_streak` counts days in a row, so a doubleheader no longer restarts it. It
      changes `consecutive_games_streak_diff` in 2,856 games (1,280 of 25,193 since 2016) and nothing
      else in `platinum.game_features`. `gold.schedule_travel` changes in 2000-2012 and 2020 only
      (season length, playoff places, Houston's division). `gold.lineup_context` and
      `gold.starter_extras` are unchanged; they now work after 2026.
    * **Rebuilt 2026-12-27** on one thread, from commit `1ff37a6`: 80 of the 86 stale tables. The
      other six (`silver.odds_book_lines`, `odds_spread_lines`, `odds_total_lines`,
      `gold.odds_by_game`, `odds_spread_by_game`, `odds_total_by_game`) stay stale: the SBR files
      behind them are gone, and the `archive` schema keeps their copies. Of 160 tables compared with
      the old file, only `platinum.game_features` and `gold.schedule_travel` changed values, as
      listed above; `silver.game_crosswalk` has a new matching time and `platinum.lineup_features` a
      new column order. The refitted graders gave identical tables. Old warehouse:
      `data/warehouse_backup_audit_cleanup_2026-12-27.duckdb`.
    * **Recorded** from the same commit (notebooks in `data/runs/*_20261227.ipynb`), against the
      runs of item 53 on the same games. The Elo-anchored and two-part strikeout models do not read
      the streak and were not rerun.

      | Model | Run | Score | Before | Saved search winner |
      |---|---|---|---|---|
      | V2 (Brier, 15,295 games) | `e1185219` | 0.24141 | 0.24140 | CatBoost `ee84493d` |
      | Totals (squared error, 15,060) | `5eb74586` | 20.134 | 20.133 | Ensemble `beca165b` |
      | Spread (squared error, 15,060) | `75b953ce` | 19.956 | 19.956 | MLP `929f3444` |

      V2 is pinned to the new run and model so that they match the rebuilt warehouse, not because
      they predict better.
55. **The 2016 tunnel scores used the wrong reference plane (found and fixed 2026-12-30; live tables
    rebuilt 2026-12-31).** In 2016 Statcast's `vx0/vy0/vz0` are referenced at the release
    point (`release_pos_y`, constant 54.5 ft), not at 50 ft; the release points themselves are good.
    Referenced at release, all 715,719 fitted 2016 pitches reach the stored plate location within
    0.05 ft (median 0.0035) and `release_speed` equals the length of `v0`; referenced at 50 ft,
    0.003% do. 2017 onward is the reverse (99.97% or more). `pitch_tunnel`, `tunnel_gate` and
    `sequencing/tunneling.py` now read pitches through `statcast/fit_reference` (item 56).
    * **Effect** (computed against the live warehouse): 2016 commit points move a median 0.24 ft and
      its mean `trajectory_similarity` goes from 43.6 to 48.7 (2017: 51.1). For the same pitchers,
      FF against SL, CH and CU, the 2016→2017 change in commit distance is within that of later
      season pairs; the rest of the gap is unexplained. 2017+ commit points are
      bit-identical, but their 0–100 scores move because the frozen scale includes 2016: a linear
      rescale per score (overall: `50 + 1.028 × (old − 50) − 0.29`, per start −1.5 to +1.1;
      `trajectory_similarity` −4.8 to +1.5). Release similarity and best/worst pairs do not change.
      Rolling windows that hold 2016 starts move more than that: the career overall score changes by
      1.57 on average in 2017, 0.80 in 2018 and 0.27 in 2025–26 (last 10 starts: about 0.3).
    * **Rebuilt 2026-12-31** together with item 56's tables, on one thread, from commit `2f97302` (same code as merge `85a01d0`).
      In `platinum.game_features`, 45 of 477 columns changed (30 tunnel, 15 Stuff+) and in
      `lineup_features` 9 of 419 (Stuff+ starter priors); nothing before 2016. Of 160 tables compared,
      8 differ. The V1 and strikeout models read the tunnel scores: the strikeout model was rerun
      (item 56), V1 was not, and the recorded `tunnel_gate` and next-pitch runs trained on the old
      2016 geometry. No copy of the warehouse from before the rebuild is kept.
    * **Open:** `tunnel_gate` uses the stored 2026 `plate_x/z` (mid-plate), unlike the other two
      users of the commit point.
56. **Stuff+ and three other readers used the wrong reference plane for 2016 (fixed in code 2026-12-30;
    live tables rebuilt 2026-12-31).** 2016 stores `vx0/vy0/vz0` at the release point (the tunnel scores are
    item 55). `statcast/fit_reference.pitches_at_reference_sql` moves them to 50 ft; `silver.pitches`
    stays as Statcast sends it. Restated, the 2016 fit reaches the plate to a median 0.0035 ft, and
    2017+ velocities are bit-identical. Read through it: `pitch_plus` (approach angles, spin efficiency),
    `strikeout_pitch_inputs` (`ff_vaa_high_r10`: the 2016 per-start mean moves -0.31°), the candidate
    kinematics and the analytics loader (2016 pitch paths ended a median 0.35 ft from the plate
    location). `batter_card`'s plate speed is used only with bat speed, which 2016 lacks: no effect.
    * **Stuff+ effect** (rebuilt in a warehouse copy; Location+, which does not read the fit, is
      identical on all 50,386 starts): per start, 2016 changes by 1.14 points on average (correlation
      with old 0.943, largest 7.2) and 2017–2026 by 0.65–0.71 (0.977–0.983, largest 9.7), because the
      approach-angle bin means include 2016 and the grader retrains. Retraining noise is not separated
      from that (an earlier estimate was about 0.4 points per start for any input change).
      Career rolling Stuff+ entering a start changes by 0.92 (2016), 0.61 (2017) and 0.37–0.45 (2018 on); a pitcher-season of 10+ starts moves at most 3.4 (2016). Reliability barely
      moves (year over year 0.855 → 0.858, split half 0.970 → 0.969, next-season xwOBA r -0.419 →
      -0.423; not tested for significance). This is a correctness fix, not a measured improvement.
    * 2016 four-seam approach angles now read 0.33° steeper than 2017. The old values matched only
      because the error offset a higher 2016 release (6.08 ft against 5.96). Against 2018, whose vertical
      acceleration is close to 2016's, the 0.26° gap matches the 0.25 ft longer drop to the plate (with
      pitch height held at 2.25–2.75 ft: 0.20° steeper, from a 0.18 ft higher release).
    * **Models that read the changed values:** the Elo-anchored home-win model (the primary one;
      rolling career Stuff+ directly), V2 (through `game_features`), the strikeout model, the
      `_eb_stuff` starter priors, the spread model and the totals groups built from V2's columns.
    * **Rebuilt 2026-12-31** with item 55's tables; the frozen Stuff+ grader was retrained.
      `strikeout_pitch_inputs` changed in `ff_vaa_high_r10` and in `attack_vaa_gap`, which adds it to
      the lineup's attack angle: the changes beyond float noise are all starts with a 2016 start among
      the pitcher's last 10. `platoon_corrected_inputs`, the pitch-sequencing tables,
      `park_ball`, `lineup_context`, `starter_extras` and `strikeout_umpire_inputs` came out
      identical.
    * **Rerun 2026-12-31** from commit `01db81c`, same configurations and games (lower is better;
      new minus old, 95% interval):

      | Model | Old run → new run | Old | New | Difference |
      |---|---|---|---|---|
      | Elo-anchored (Brier, 15,140) | `a4fe784b` → `1a885581` | 0.239760 | 0.239751 | -0.000009 (-0.000040 to +0.000025) |
      | V2 (Brier, 15,295) | `e1185219` → `bcaec8f1` | 0.241406 | 0.241423 | +0.000017 (-0.000066 to +0.000097) |
      | Totals (squared error, 15,060) | `5eb74586` → `98ae0ab0` | 20.1336 | 20.1142 | -0.0194 (-0.0280 to -0.0107) |
      | Spread (squared error, 15,060) | `75b953ce` → `8f70c1f8` | 19.9564 | 19.9548 | -0.0016 (-0.0069 to +0.0038) |
      | Strikeouts (squared error, 44,904) | `f9b34a54` → `dea724f3` | 4.9013 | 4.9012 | -0.0002 (-0.0034 to +0.0030) |

      Only totals moved outside noise (about 0.1%, mostly 2017–2021, the seasons the Stuff+ grader
      trains on): not a shown improvement. The old Elo-anchored and strikeout runs date from
      2026-12-21, so their differences also hold the 2026-12-27 rebuild. Saved winners: V2 moved
      from CatBoost to Gradient Boosting (`2ee32ae4`, holdout 0.24359 against 0.24365), totals from
      the ensemble to XGBoost (`11112859`); Elo-anchored `1abb9e9b`, spread MLP `a84b0896`,
      strikeouts two-part `0caebcb8`. V2 is pinned to the new run and model so that they match the
      rebuilt warehouse, not because they predict better.
    * **Baseball Analysis page (fixed 2026-12-30):** its player card and game page drew 2016 flights
      from the raw velocities. Their two queries now read pitches through the same
      `pitches_at_reference_sql`, which the builder puts into the page (`DATA.pitch_source`). The
      column definitions say what 2016 holds.
      The definition text lives in `stat_stability.py`, a listed source of the pitch-sequencing
      tables, so `gold.pitch_sequence`, `gold.batter_pitch_seen_prior` and
      `gold.pitcher_pitch_mix_prior` read as stale until the 2026-12-31 rebuild, with no value changed.
    * **Not fixed:** `stat_stability.py` reads the stored `vx0/vy0/vz0`, so those three stats mix
      references across 2016.
57. **Outcome-trained Tunnel+: stage-1 screen failed, nothing built (2026-12-30).** The question was
    whether tunnel inputs lower the log loss of a pitch-outcome model that already has the Stuff+ and
    Location+ inputs, pitch type, the previous pitch and the history counts. The layer had to beat
    both the baseline and a shuffled placebo, with the 95% pitcher-bootstrap interval below zero.
    It did neither.
    * **Scope:** 2017–2021, 2,776,445 of 3,138,724 pitches scored (those with complete inputs),
      1,257 pitchers, 1,307 baseline rounds, three seeds. Plan:
      `data/research/reports/Tunnel plus plan 2026-12-30.md`; numbers:
      `data/research/tunnel_plus_stage1/report.json`.
    * **Holdout log loss:** baseline 0.954786, tunnel layer 0.954873, placebo 0.954905, shuffle
      within pitcher 0.954895, the same layer on the Stuff+ columns 0.955007.

      | Comparison (negative is better) | Difference | Pitcher 95% interval | Half-width |
      |---|---|---|---|
      | Tunnel − baseline (decides) | +0.000088 | +0.000042 to +0.000135 | 0.000046 |
      | Tunnel − placebo (decides) | −0.000031 | −0.000069 to +0.000004 | 0.000037 |

    * **Read it against the placebo.** Every added layer scored worse than the baseline, shuffled
      inputs included (placebo − baseline +0.000119), so "tunnel − baseline is positive" is mostly
      the cost of adding a layer, not harm from tunneling. A likely cause, not tested: the layer
      learns from baseline scores of models fitted on three folds and is applied to scores of a
      model fitted on four. So the screen could not have passed on a gain smaller than that cost.
      Against the placebo there is no demonstrated gain, and in this setup a gain above about
      0.00007 log loss is unlikely.
    * **Limits:** `confusability` and `surprise` are near zero for most pitches (pitch types are
      almost always separable at 0.20 s), so this says little about those two.
    * **Left as it was:** stages 2–4 were not run, no table was built, and the screen did not touch
      the formula tunnel score (item 55 changes its 2016 geometry). These seasons have now been used
      for this set of inputs: do not rerun the screen with a lighter layer or a trimmed list and
      read the result as confirmation.
58. **Bayesian hitter model: beats the existing shrunk rates (2026-12-31).** First stage of the lineup optimizer
    (§2, `src/lineup_optimizer/`). `drift` was chosen over `static` on 2017–2021 and scored once on 2022–2026. Rules:
    `data/research/hitter_model_2026-12-31/PREREGISTRATION.md` (outside git).

    | Log loss per plate appearance, chosen model minus | 2017–2021 (779,417) | 2022–2026 (909,847) |
    |---|---|---|
    | Existing rates, same monthly cutoff (decides) | −0.00553 (−0.00585, −0.00522) | −0.00446 (−0.00471, −0.00420) |
    | Existing rates, updated daily | −0.00446 (−0.00478, −0.00417) | −0.00355 (−0.00379, −0.00329) |
    | Simple Beta version | −0.00366 (−0.00389, −0.00342) | −0.00280 (−0.00300, −0.00259) |

    * Better in all ten seasons against each of them. League rates alone score 1.4732 and 1.4552.
    * **Part of the gain is not hitter skill:** the existing rates ignore hand, park, home and age. On hitter-season wOBA
      (100+ PA) the error is 0.0304 against 0.0324 (2017–2021) and 0.0284 against 0.0303 (2022–2026); against the
      daily rates, 0.0311 and 0.0291, a small gain whose interval excludes zero in both periods.
    * **80% intervals** for next-season hitter counts cover 78.8% on average in 2017–2021 (`static` 73.2%) and
      78.8% in 2022–2026 (rerun after a seed fix; 78.9% and 79.1% before it).
    * **PyMC check** (`static`, extra-base and home-run steps): r-hat at most 1.010, effective sample size at least 608, no
      divergences; all 14 learned spreads lie inside its 95% intervals. The other three steps and `drift` were not sampled.
    * **Limits:** the best-rated tenth of plate appearances is overrated (0.388 predicted wOBA, 0.375 actual, 2022–2026);
      walks are predicted slightly too often (9.6% against 9.3%); the five steps are fitted separately; new players
      start at the league average; batting order, times through the order and starter or reliever are not inputs.
59. **Exact run engine: passes its three checks (2026-12-31).** Second stage of the lineup optimizer (§2). Rules:
    `data/research/run_engine_2026-12-31/PREREGISTRATION.md` (outside git).
    * **Old chain:** under the simple rules of `bundles/run_model.py` it gives the same runs within 1e-9.
    * **Simulator:** 20 real September 2026 lineups, 200,000 games each: largest gap 2.75 standard errors, chi-square
      chance 0.24. Rerun after a refactor on 20 other lineups (now only hitters with earlier plate appearances): 1.47, 0.91.
    * **Run expectancy, 2022–2026** (rules from the three earlier seasons, that season's league rates): weighted mean error
      0.0045 runs over the 24 states, each within 0.03 runs or 3 standard errors. Largest gap: −0.058, first and third
      with none out (z −2.4).
    * **Visitors' nine innings, 2022–2026:** 4.315 runs a game against 4.296 actual (the old chain gives about 4.10).
      The engine's spread is too narrow: 6.2% shutouts against 7.4%, because it was given one average lineup and pitcher.
    * **Play tracking** agrees with Statcast's base-out state on 99.93% of plate appearances.
    * **Limits:** runner speed is not used; intentional walks and sacrifice bunts come at the league rate for the state, whoever
      bats; the bullpen is one average reliever; the starter's exit ignores the score; extra innings and the home team's
      skipped ninth are not modelled.
60. **Recovery study: optimized orders beat a quality sort (2026-12-31).** Third stage and the go/no-go of the lineup
    optimizer (§2). Rules and two amendments: `data/research/recovery_study_2026-12-31/PREREGISTRATION.md` (outside git).
    24 invented worlds: talent drawn from the hitter model's posterior, results invented for the real five years of plate
    appearances, the model refitted, orders picked for the same 30 real September 2026 lineups, scored with the true talent.
    True runs a game, 95% intervals over worlds, for these 30 lineups:

    | Order | Against the wOBA sort | 162 games |
    |---|---|---|
    | Optimized, averaged over 50 posterior draws (**decides**) | +0.0124 [+0.0116, +0.0132] | +2.0 |
    | Optimized at the average estimate | +0.0126 [+0.0117, +0.0134] | +2.0 |
    | Rule of thumb (best hitter 2nd, then 4th, 1st, 5th, 3rd) | −0.0027 [−0.0036, −0.0018] | −0.4 |
    | The order the team used | −0.0126 [−0.0141, −0.0111] | −2.0 |
    | Best with perfect knowledge | +0.0265 [+0.0255, +0.0275] | +4.3 |

    * **Passes**, above the 0.005 runs fixed as negligible. It recovers 47% of the possible gain and is worse than the sort in
      14% of cases. The mean gain is positive for all 30 lineups (0.004 to 0.028).
    * **Averaging over posterior draws does not help:** −0.0001 against the average estimate. Use the simpler one.
    * **The tool's claims are fair:** it claims +0.0133 and gets +0.0124; when it is at least 80% sure, it is right 90% of
      the time.
    * **Search:** within 0.001 runs of all 362,880 orders on every lineup checked, after a first version with one random
      start missed by 0.00101 on one of ten.
    * **Limits:** necessary, not sufficient. The invented talent obeys the model's form and the engine's runner rules are taken
      as right, both of which favour the optimizer. The "used" row judges managers by what the model knows, without injuries,
      rest or running speed.
61. **Lineup backtest on real games: passes, with a small gain (2026-12-31).** Fifth stage of the lineup optimizer (§2). Rules
    and one amendment: `data/research/lineup_backtest_2026-12-31/PREREGISTRATION.md` (outside git). 40 random team-games a
    month, April 2022 to July 2026. Orders were picked from games before the month and scored by the same nine hitters' games
    in the year after it, through the run engine. Of 1,120 lineups 228 were refused (a hitter or starter without history) and
    348 count (every hitter has 100+ later plate appearances). Runs a game, 95% intervals over the 30 teams:

    | Comparison | Model on later games (**decides**) | Raw later results | Claimed beforehand |
    |---|---|---|---|
    | Tool − team's order | **+0.0076 [+0.0061, +0.0091]** | +0.0037 [+0.0005, +0.0067] | +0.0236 |
    | Tool − wOBA sort | +0.0050 [+0.0034, +0.0064] | +0.0044 [+0.0021, +0.0066] | +0.0112 |
    | wOBA sort − team's order | +0.0027 [+0.0012, +0.0041] | −0.0007 [−0.0036, +0.0021] | +0.0124 |

    * **Passes** both judges: 0.6 to 1.2 runs in 162 games. The raw figure is below the 0.005 fixed as negligible. The tool's
      order was better in 69% (model) and 58% (raw) of lineups, and ahead in all five seasons.
    * **Not fully robust:** over all 892 lineups the raw interval includes zero (+0.0030 [−0.0009, +0.0065]).
    * **The tool overclaims:** 16% to 32% of its claimed gain over the team's order showed up. Part of this is the scoring: talent
      changes within the year, the deciding judge shrinks toward average, and the raw one ignores the starter and hands. The
      split is measured in item 62.
    * **Limits:** expected runs from the engine, not runs scored. Managers' knowledge of speed, rest and injuries is not seen.
      The 100-plate-appearance rule favours lineups of regulars (22 of 123 lineups in 2026).
62. **Why the lineup optimizer overclaims, and a correction that narrowly missed its rules (2027-01-01).** Rules, notes and
    scripts: `data/research/overclaiming_2026-12-31/` (outside git). Causes were looked for on 2017–2021 only.
    * **A fairer judge, `month`:** the forecast, moved by how far each hitter beat or missed it on the later days of the game's
      month (20+ plate appearances each). In invented results where the model is right it finds the whole claim (+0.0312 of
      +0.0297 runs a game, 2017–2021), so it hides nothing. The year-long model judge finds only about 60% even then.
    * **The overclaiming is real:** tool over team's order, 2017–2021: claimed +0.0297, found +0.0171 [+0.0071, +0.0271].
    * **Cause 1, estimates too spread out.** Pulling each step's log-odds toward the lineup's mean (walks −0.121, strikeouts
      −0.072, homers −0.142, hits +0.009, extra bases −0.150) lowers log loss in all five left-out seasons.
    * **Cause 2, probably what managers know:** given the estimate, later results fall about 1.1 wOBA points per batting slot
      given up. Recent slot did not improve forecasts in every season, so it is not used.
    * **Check on 2022–2026, once.** Log loss fell in all five seasons (−13.0e-5 [−16.6, −9.4] a plate appearance). The gain:

    | Comparison (234 lineups) | Found by `month` | Claimed, corrected | Claimed, uncorrected |
    |---|---|---|---|
    | Tool − team's order | +0.0142 [+0.0061, +0.0226] | +0.0197 | +0.0229 |
    | Tool − wOBA sort | +0.0105 [+0.0043, +0.0162] | +0.0094 | +0.0113 |

    * **Not adopted by the letter of the rules:** the corrected claim had to be no farther than the uncorrected one in both rows; in
      the second it is farther by 0.0002. The corrected tool picks the same order in 63% of lineups, and its orders score 0.0006
      [0.0000, 0.0011] runs a game worse by the year-long model judge. `backtest.py` and the notebook show the corrected version;
      the `order` command is unchanged apart from its caution.
