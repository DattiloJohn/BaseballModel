# Free baseball data sources: research, gap analysis and integration plan

*2026-09-30. A research and planning document; no code, tables or dependencies were added.*

**How to read the evidence labels.**

- **Verified (V)** means checked on 2026-09-30, either by querying the live warehouse, calling
  the endpoint, or reading the source's own documentation page (linked).
- **Reported (R)** means taken from a third-party page or a search result and not checked first-hand.
- **Recommendation / estimate** is my judgement, not a measured result. No predictive gain is
  claimed for any source: every feature proposal below has to pass the project's existing
  walk-forward adoption rule (`model_experiments.py`, select on 2017–21, confirm on 2022–25).

---

## 1. Executive summary

**The biggest gaps are not missing sources. They are data already in the warehouse that no
feature uses, plus three cheap additions.**

1. **Context that is loaded but unused (V).** Retrosheet game-time weather, umpire crews and
   park codes (`bronze.retro_weather`, `bronze.retro_umpires`, `bronze.retro_parks`) cover every
   game from 2015 to 2025, and no feature reads them (README §9 gap 3). Weather is temperature,
   wind and sky; umpires are all six positions.
2. **Pitch-level derivations nobody has built (V).** `silver.pitches` already carries:
   - the eight fielder IDs on every pitch (`fielder_2`…`fielder_9`), which supports catcher
     framing and team defence;
   - `pitcher_days_since_prev_game`, which supports bullpen fatigue and availability.

   No new source is needed for either.
3. **Market history stops at 2021 (V).** `platinum.game_odds` has opening and closing lines only
   for 2021–2025. **SportsbookReviewsOnline (SBRO)** still serves free season workbooks for
   2010–2021 (V: links resolve). Each workbook has opening and closing moneylines, run lines,
   opening and closing totals, and the listed starting pitchers. That gives:
   - a market benchmark for 2016–2019;
   - five more seasons for the `market` suite;
   - the **total**, a run-environment number the warehouse doesn't have at all.
4. **Venue metadata is missing (V).** The free MLB Stats API venues endpoint returns, per season:
   - coordinates, elevation and field azimuth;
   - roof type, turf, and fence distances.

   That is enough for park, altitude and travel features, and for turning wind direction into
   "blowing out" vs "blowing in". One small call per season.
5. **The MLB game feed supplies the context and the live path (V).** `/api/v1.1/game/{pk}/feed/live`
   returns in one call:
   - weather, umpires, venue, first-pitch time and probable pitchers;
   - the box score and line score the pipeline currently fetches in two calls.

   It is also the natural source for the missing live-inference path (README §9 gap 2).

**Sources not recommended for bulk use:**

- **Baseball-Reference / Sports Reference:** its data-use policy forbids building databases and
  AI training.
- **FanGraphs:** its terms of service forbid non-interface access and reproduction.
- **Seamheads ballparks:** licensed for individual research only, no redistribution.
- **The Odds API historical data:** paid plans only.
- **Open-Meteo:** free for non-commercial use only.

**Licensing flag on sources the project already uses.**

- **MLB Stats API.** Its copyright notice permits only "individual, non-commercial, non-bulk use"
  ([notice](http://gdx.mlb.com/components/copyright.txt), V).
- **Baseball Savant.** It falls under MLB.com's terms of use, which prohibit "automated scripts
  to collect information"
  ([terms](https://www.mlb.com/official-information/terms-of-use), V).

The current personal-research use is common practice, but it isn't granted by those terms.
Anything commercial, redistributed, or a service needs legal review (section 8).

---

## 2. Existing data inventory (verified against `data/warehouse.duckdb`)

| Source | How it arrives | Warehouse tables | Coverage | Feeds model features? |
|---|---|---|---|---|
| Baseball Savant Statcast search | `statcast_download.py` → **landing CSV** → bronze | `bronze.statcast_pitches` (6.81M × 121) → `silver.pitches` (6.46M) | 2016–2025 regular season, no 2020. `bat_speed` from mid-2023, `arm_angle` from 2021, `umpire` column **empty** (0 rows) | Yes: team/starter aggregates, Stuff+/Location+, tunnels, Swing Decision+, batter/pitcher form |
| MLB Stats API `schedule`, `game/{pk}/boxscore`, `linescore` | `fetch_mlb_games.py` (Pydantic responses, idempotent upsert) | `bronze.mlb_boxscore` (21,815) → `silver.games`, `game_boxscore`, `team_game` | 2016–2025, 2020 excluded | Yes: scores, starters, starter and team box lines |
| Retrosheet game logs | `retrosheet/pipeline.py` | `bronze.retro_games`, `retro_game_info` (25,193), `retro_parks` (48) | 2015–2025 including 2020 | Crosswalk to `game_pk`; Elo warm-up (2015, 2020) |
| Retrosheet event files | `retrosheet/events.py` | `retro_events` (2.29M), `retro_lineups`, `retro_event_starts`, `retro_substitutions`, `retro_batting/pitching/fielding`, **`retro_weather`**, **`retro_umpires`** | 2015–2025 | Lineups yes (`silver.lineup_actual`, 392,580 slots). **Weather, umpires and parks: no** |
| Chadwick register | `player_xwalk.py` from GitHub | `bronze.chadwick_register` (517K) → `silver.player_xwalk` (23.6K) | All persons | ID mapping |
| SBR odds (vendored `mlb-odds-scraper`) | `my_data.json` → `odds_join.py` | `silver.odds_book_lines` (62,539), `gold.odds_by_game`, `platinum.game_odds` | **2021–2025 only** (2021: 2,360 opens / 2,422 games; 2025: 2,416) | Opening line only in the opt-in `market` suite; closes are a benchmark |
| FanGraphs Guts constants | hard-coded `LEAGUE_SEASON_CONSTANTS` | none | 2015–2025 | League wOBA / cFIP priors |

**What the warehouse has but doesn't use:**

- **Retrosheet weather:**
  - temperature, wind speed, wind direction and sky for 25,193 games (2 temperatures missing,
    both in 2024);
  - wind direction is "unknown" in 5,162 games (20%);
  - `sky='dome'` in 4,057 games, which works as a roof-closed flag.
- **Retrosheet umpires:** all six positions for every game.
- **Retrosheet game info:** day/night (already in the rest features through `is_night`), plus
  attendance and duration. The last two are **post-game facts and must never become features**.
- **Statcast extras:**
  - `n_thruorder_pitcher` and `pitcher_days_since_prev_game` (95% populated);
  - the fielder IDs and fielding alignments;
  - `delta_run_exp`.

**Not in the warehouse at all:**

- venue geometry, elevation and roof type;
- humidity and pressure;
- park factors;
- umpire tendencies;
- catcher framing and team defence;
- sprint speed and baserunning;
- injuries, IL and transactions;
- active rosters and bullpen availability;
- opening and closing totals and run lines;
- any odds before 2021;
- Statcast 2015 and PITCHf/x 2008–2014;
- pre-game probable-pitcher snapshots;
- projected lineups;
- live inference.

**Architecture note.** `statcast_download.py` still lands CSV files before bronze. That is the
only CSV hop in the pipeline and conflicts with the no-CSV rule. A 2015 backfill (Phase 2) is
the moment to switch it to direct DataFrame → DuckDB.

---

## 3. Free data source catalog

### A. Official MLB data

| Source / endpoint | What it gives that we lack | Coverage | Access | Evidence |
|---|---|---|---|---|
| **`/api/v1.1/game/{pk}/feed/live`** | `gameData.weather` (condition, temp, wind), `boxscore.officials` (HP/1B/2B/3B umpires), `venue` (with `location.elevation`, `fieldInfo.roofType`), `datetime` (UTC first pitch, day/night), `probablePitchers`, per-player `batSide`/`pitchHand`/height; also contains the box score and line score | Every `game_pk` (checked on 2018-07-04 game 530695) | No auth, JSON | V: called it |
| **`/api/v1/venues?sportId=1&hydrate=location,fieldInfo&season=Y`** | Lat/long, **azimuthAngle** (field orientation), **elevation**, roof type, turf, fence distances, capacity | Per season (63 venues returned for 2018) | No auth | V |
| **`/api/v1/transactions?startDate&endDate`** | IL placements and activations, options, recalls, DFAs, trades, with dates and free-text descriptions | Historical (494 transactions for 2018-07-01..03) | No auth | V. **Caveat:** 2018 rows say "10-day *injured* list", a term MLB only adopted in 2019, so descriptions have been **rewritten retroactively** |
| **`/api/v1/teams/{id}/roster?rosterType=active&date=D`** | Active roster on a date (26-man), with status codes | Historical dates accepted (25 players for WSH 2018-07-04) | No auth | V. Whether this is a true point-in-time snapshot or a reconstruction is **not documented** |
| **`/api/v1/schedule?hydrate=probablePitcher,officials,weather,lineups`** | Same context for a whole date in one call; **the live inference source** for probables and posted lineups | Historical and live | No auth | V. For past games the "probable" matched the actual starter. There is **no evidence it is the pre-game announcement**, so don't treat it as a historical probable |
| **Savant Statcast search CSV** (`/statcast_search/csv`) | **Statcast 2015** (full Statcast) and **PITCHf/x 2008–2014** (pitch tracking, no launch data) in the same schema | 2008– | No auth; 25k-row cap per request (pybaseball's chunking works around it) | V: 2012 and 2015 dates return rows |
| **Savant leaderboards (CSV)** | OAA by fielder, **sprint speed**, **baserunning run value** (2016+), bat tracking (2023+, accepts date ranges) | Season-level (bat tracking: date-ranged) | `…&csv=true` | V: OAA, sprint speed, baserunning and bat-tracking CSVs return. **Catcher framing and Statcast park factors return HTML** (data embedded in the page), so they need page parsing |

**Licensing for all of A.** MLBAM content is limited to "individual, non-commercial, non-bulk use"
([copyright notice](http://gdx.mlb.com/components/copyright.txt)). The MLB.com terms prohibit
"automated scripts to collect information"
([terms of use](https://www.mlb.com/official-information/terms-of-use)). No published rate limit.

**Recommendation.** Stay at ≤1 request/s, cache everything in bronze, never re-pull what's
stored, and get legal review before any commercial use.

### B. Historical data

| Source | Data | Coverage | License | Evidence |
|---|---|---|---|---|
| **Retrosheet** game logs and event files ([site](https://www.retrosheet.org)) | Already ingested: play-by-play, lineups, subs, weather, umpires. Extendable back to 1910s logs and 1950s+ events | 2015–2025 in warehouse | Free, **commercial use allowed** with the attribution notice ([notice.txt](https://www.retrosheet.org/notice.txt)) | V |
| **Retrosheet biographical file** ([biofile](https://www.retrosheet.org/biofile.htm)) | **bats/throws** (incl. switch hitters), height, weight, debut, for players **and umpires** | Through 2025 | Same Retrosheet notice | V |
| **Retrosheet transactions** ([page](https://www.retrosheet.org/transactions/index.html)) | Historical transactions | **1873–2020, no longer maintained** (last update 2021-11-26) | Retrosheet notice | V. Use the MLB API for 2016+ |
| **Chadwick register** ([GitHub](https://github.com/chadwickbureau/register)) | Already used for ID crosswalk | Weekly updates (last push 2026-09-01) | **ODC-By 1.0** | V |
| **chadwickbureau/retrosheet** ([GitHub](https://github.com/chadwickbureau/retrosheet)) | Git mirror of Retrosheet files, convenient for reproducible pulls | Last push 2026-08-13 | Retrosheet notice | V |
| **Lahman database** ([SABR](https://sabr.org/lahman-database/)) | Season-level batting, pitching, fielding and team tables; the `Teams` table carries B-Ref batting/pitching park factors (BPF/PPF) | 1871–2025 (released 2026-01-02) | CC BY-SA 3.0 (R, [search](https://github.com/jknecht/baseball-archive-sqlite)) | V for release and coverage; R for license and BPF |
| chadwickbureau/baseballdatabank | Former Lahman mirror | **Gone** (GitHub 404) | — | V |
| **baseball.computer** ([site](https://baseball.computer/)) | Retrosheet-derived, queryable stats and play-by-play | Preview release, "acknowledged bugs" | CC BY-SA 4.0 + Retrosheet notice | V. Redundant with our own Retrosheet parse |

**Linking to `game_pk`.** Retrosheet already maps to `game_pk` through `silver.game_crosswalk`:
25,193 rows, every MLB game matched except 5 swapped-home games. New Retrosheet-derived tables
inherit that mapping, so no new ID work is needed.

### C. Advanced metrics: source, availability and whether to compute locally

| Metric | Authoritative source | Free? | Recommendation |
|---|---|---|---|
| wOBA, xwOBA, xBA, xSLG | Savant (per pitch); FanGraphs weights | Have it | Already computed from `silver.pitches` |
| wRC+ | FanGraphs (needs park factors) | ToS-restricted | Compute: wOBA + league constants (have) + **own park factors** (C1 below) |
| FIP, xFIP | Public formulas | Have FIP | xFIP needs league HR/FB, computable from Statcast `bb_type` |
| SIERA | Public formula (FanGraphs) | Formula public | Compute locally if wanted; marginal over K%, BB%, GB% |
| xERA | Savant leaderboard | Season-level | Already approximated by xwOBA-allowed |
| Stuff+, Location+, Pitching+ | FanGraphs (proprietary) | ToS-restricted | Already have our own frozen graders |
| Pitch run values | Savant `delta_run_exp` | Have it | Already in `silver.pitches` |
| **OAA** | Savant (needs fielder positioning, not public) | Season CSV | Use **prior season only** (end-of-season values leak). Local proxy below |
| **Catcher framing** | Savant (page-embedded) | Season-level | **Compute locally**: called pitches + `fielder_2` + location (C2) |
| DRS | Sports Info Solutions (shown on FanGraphs) | **Proprietary** | Not available |
| UZR | FanGraphs / MGL | **Proprietary**, ToS-restricted | Not available |
| **Sprint speed, baserunning run value** | Savant | Season CSV | Prior-season values as priors |
| Times-through-order | Statcast `n_thruorder_pitcher` | Have it | Compute starter TTO decay locally |
| Platoon splits | Statcast `stand`/`p_throws` | Have it | Already in `gold.sp_platoon` and lineup features |
| PECOTA, ZiPS, Steamer projections | BP (paid), FanGraphs (ToS) | **No** | Not available. Keep the local Marcel-style priors |

### D. Player, lineup and roster

- **Historical starting lineups.** Already exact (Retrosheet, validated 1080/1080 vs MLB). Posted
  before the game, so pre-game safe at first pitch.
- **Pre-game probable pitchers (historical).** No verified free snapshot source exists. SBRO's
  `Pitcher` column holds the pitchers listed for the betting line (V: workbook layout seen
  earlier this month), which is the closest free proxy. The MLB schedule's historical
  `probablePitcher` isn't a verified snapshot.
- **Projected lineups (live).** MLB `schedule?hydrate=lineups` / game feed once posted (~1–4 h
  before first pitch). There is no free historical archive of *projected* (pre-posting)
  lineups, so a projected-lineup model can only be backtested by simulating projections from
  earlier lineups.
- **Injuries / IL.** MLB transactions (V) give IL placement/activation dates for 2016+. Mind the
  retroactive wording. No free public injury *reports* (day-to-day) exist historically.
- **Rosters and bullpen availability.** The roster-by-date endpoint (V, snapshot semantics
  unverified). Reliever workload is computable from `silver.pitches`.

### E. Pitch-level

- **What we have.** Everything in this category except pre-2016.
  - Statcast 2015 adds one full Statcast season (V).
  - PITCHf/x 2008–2014 adds release, movement and location, but no batted-ball tracking (V:
    2012 rows have the same schema, with Statcast-only fields empty).
- **Restrictions.** pybaseball warns that Savant data "is subject to change (even for prior
  seasons)" ([pybaseball](https://github.com/jldbc/pybaseball), MIT, last push 2026-01-04).
  That is another reason the bronze layer must keep `_ingested_at` and never overwrite silently.
- **Volume.** ~0.75M rows × 121 columns per season, already handled.

### F. Weather, ballpark and context

| Source | Gives | Coverage | Access / limits | License | Evidence |
|---|---|---|---|---|---|
| **Retrosheet / MLB feed weather** (have Retrosheet) | Game-time temp, wind speed/direction, sky; roof closed | Every game | — | as above | V |
| **Iowa Environmental Mesonet ASOS** ([asos.py](https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?help=)) | **Observed** hourly airport METARs: temp, dew point, RH, wind, **altimeter / sea-level pressure** | Decades, synced every 10 min | Free, no key; 1 s per-IP throttle; ≤1,000 station-years per request | No explicit license on the help page (**review**); underlying METARs are US-government data | V |
| **NOAA ISD / Global Hourly** ([NCEI](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database)) | Same observations, authoritative archive | 1901– | Bulk HTTPS + Access Data Service API | US-government data; the page states no restrictions | V |
| **Meteostat** ([license](https://dev.meteostat.net/license.html)) | Station observations, bulk | Long history | Free | **CC BY 4.0, commercial OK** with attribution | V |
| **Open-Meteo** Historical Weather (ERA5) / Historical Forecast / **Previous Runs** ([terms](https://open-meteo.com/en/terms)) | Reanalysis from 1940; stitched forecasts from ~2021–22; **real day-N-ahead forecasts mostly from Jan 2024** (GFS temp from Mar 2021) | see left | <10k calls/day, 5k/h, 600/min | Data CC BY 4.0, but **free API non-commercial only** | V |
| **NWS API** ([docs](https://www.weather.gov/documentation/services-web-api)) | Hourly forecast by lat/lon, live only | Next 7 days | Free, User-Agent required | "free to use for any purpose" | V |
| **MLB venues endpoint** | Elevation, azimuth, roof, dimensions | Per season | see A | MLBAM | V |
| **Seamheads Ballparks** ([about](https://www.seamheads.com/ballparks/about.php)) | Dimensions, wall heights, altitude, 1- and 3-year park factors | About page says 2019; a [2022 blog post](https://seamheads.com/blog/2022/11/26/seamheads-ballparks-database-includes-2022-stats/) says 2022 | Download | "individual use for research… may not be re-distributed… commercial use prohibited" | V. **Not recommended** |
| **UmpScorecards** ([about](https://umpscorecards.com/page/about)) | Per-game HP accuracy, expected accuracy, run favour, **keyed by `game_pk`** | 2015– | Public JSON API (`/api/games?startDate&endDate`, V) | **No published terms** (review); not MLB-affiliated | V |

**Preference among weather sources.** The prompt asks for observations over retrospective
estimates, so ASOS/ISD observations are preferred over ERA5 for humidity and pressure. Game-time
temperature and wind should come from the official game record (MLB feed, with Retrosheet as
fallback). Airport winds don't describe in-park wind.

### G. Betting odds

| Source | Seasons | Open/close | Totals / run line | Timestamped | Books | Free | Terms | Evidence |
|---|---|---|---|---|---|---|---|---|
| **SBR feed** (have, vendored scraper) | 2021–2025 | Yes | Moneyline only as stored | Start time only | 5 books | Yes | Scraping SBR pages; **review** | V |
| **SBRO season workbooks** ([archive page](https://www.sportsbookreviewsonline.com/scoresoddsarchives/mlb/mlboddsarchives.htm)) | **2010–2021** (12 `.xlsx` links resolve) | Open + close ML | **Close run line + open/close total** | No | One line per game (source book not documented) | Yes | No terms on the page; **review** | V links; layout seen in our 2021 validation |
| The Odds API ([docs](https://the-odds-api.com/liveapi/guides/v4/#get-historical-odds)) | Snapshots since 2020-06-06 (10-min, 5-min from Sept 2022) | Timestamped | Yes | Yes | Many | **Historical = paid only** | — | V. Not recommended (cost) |
| Covers.com team pages | Multi-season | Close | — | No | Consensus | Web only | ToS (review); validation only | used in Sept audit |
| sports-statistics.com, Kaggle mirrors | Republished SBRO 2010–2021 | — | — | — | — | Yes | Unclear provenance | R. Redundant: use SBRO directly |
| OddsWarehouse, BigDataBall, FantasyData | 2009–2026 | Yes | Yes | varies | — | **Paid** | — | R. Not recommended |

The SBR feed and SBRO overlap on 2021. In that overlap they agree closely: median |Δ no-vig| of
0.004 (memory, 2026-09-25 validation), so SBRO is a credible pre-2021 extension. Its limit is one
price per game, not five books.

### H. Community libraries

- **pybaseball**: MIT, wraps Savant/FG/BRef/Lahman/Chadwick (V).
- **MLB-StatsAPI** ([toddrob99](https://github.com/toddrob99/MLB-StatsAPI)): **GPL-3.0** (V).
  Importing it would bring GPL obligations, and our own Pydantic clients in `fetch_mlb_games.py`
  already cover what we need.

**Recommendation:** add neither as a dependency. The project's own clients are typed and
validated, which these wrappers are not.

---

## 4. Ranked source comparison

| Source | Category | Available data | Historical coverage | Access | Free | Updates | Licensing / restrictions | Existing coverage | Potential value | Priority |
|---|---|---|---|---|---|---|---|---|---|---|
| Retrosheet weather/umpires/parks (in warehouse) | Context | Temp, wind, sky, roof, 6 umpires, park | 2015–2025 | Already loaded | Yes | Yearly | Attribution | **Loaded, unused** | Weather and umpire features at zero ingest cost | **High** |
| Statcast-derived (in warehouse) | Pitch | Framing, defence, reliever workload, TTO | 2016–2025 | Local SQL | Yes | Daily | MLBAM (already used) | **Loaded, unused** | Bullpen availability, defence and framing | **High** |
| MLB venues endpoint | Ballpark | Coordinates, elevation, azimuth, roof, dimensions | Per season | REST, ~10 calls total | Yes | Rarely changes | MLBAM non-bulk | None | Wind relative to field, altitude, travel, park | **High** |
| SBRO workbooks | Odds | Open/close ML, run line, totals, listed SP | 2010–2021 | 12 xlsx | Yes | Frozen | No terms posted, review | 2021 only (via SBR) | Market benchmark 2016–19, totals, open line | **High** |
| MLB game feed (`feed/live`) | Context / live | Weather, umpires, venue, first pitch, probables, box | 2016– and live | REST, 1 call/game | Yes | Live | MLBAM non-bulk, **review** | Box and line score only | Canonical context source plus the live path | **High** (live) / Medium (history, Retrosheet covers it) |
| IEM ASOS / NOAA ISD | Weather | Humidity, pressure, dew point (observed) | Decades | CGI / bulk | Yes | 10 min | Gov data; IEM terms unstated | None | Air density (needs temp + pressure + humidity) | Medium |
| MLB transactions | Roster | IL spells, call-ups, DFAs | 2016– | REST by date range | Yes | Daily | MLBAM, retro-edited text | None | Missing-star and depth signals | Medium |
| Statcast 2015 | Pitch | One more Statcast season | 2015 | Savant search | Yes | Frozen | MLBAM | None | Priors and one more training season | Medium |
| Savant season leaderboards (OAA, sprint, baserunning) | Fielding / running | Season values | 2016– | CSV | Yes | Daily in season | MLBAM | None | Prior-season priors only | Medium |
| Retrosheet biofile | Player | bats/throws, height, umpire bios | All | zip | Yes | Yearly | Attribution | Handedness from Statcast | Switch-hitter flag; umpire IDs | Low |
| UmpScorecards API | Umpire | Per-game HP accuracy | 2015– | JSON | Yes | Daily | **No terms**, review | None | Redundant with C2/C4 local umpire model | Low |
| PITCHf/x 2008–14 | Pitch | Tracking without batted ball | 2008–14 | Savant | Yes | Frozen | MLBAM | None | Longer careers for priors; large ingest | Low |
| Lahman | Season stats | Season tables, BPF/PPF | 1871–2025 | zip | Yes | Yearly | CC BY-SA | None | Mostly redundant | Low |
| Open-Meteo Previous Runs | Weather forecast | True pre-game forecasts | 2024– (some 2021–) | REST | Non-commercial | Daily | Non-commercial only | None | Leak-free *forecast* backtests for 2024–25 | Low (until there's a live path) |
| NWS API | Weather forecast | Live hourly forecast | Live only | REST | Yes | Hourly | Public | None | Live inference only | Low (Phase 5) |
| Baseball-Reference | Everything | — | — | Scraping | — | — | **Forbids databases and AI training** | — | — | **Not recommended** |
| FanGraphs | Advanced | — | — | Scraping | — | — | **ToS forbids non-interface access** | Guts constants only | — | **Not recommended** for bulk |
| Seamheads | Ballparks | — | ≤2022 | Download | — | Stale | **No redistribution, no commercial use** | — | — | **Not recommended** |
| The Odds API (historical) | Odds | — | 2020– | REST | **Paid** | — | — | — | — | **Not recommended** |
| Paid odds/data vendors | Odds | — | — | — | **Paid** | — | — | — | — | **Not recommended** |

---

## 5. Data gap analysis

### 5.1 Predictive candidates

Each row is a hypothesis to test, not a promised gain.

| Data gap | Recommended source | New data fields | Historical coverage | Predictive use case | Integration complexity | Priority |
|---|---|---|---|---|---|---|
| Weather at first pitch | `bronze.retro_weather` (have), MLB feed to validate | `temp_f`, `wind_mph`, `wind_out_cf` / `wind_in` components, `roof_closed` | 2015–2025 | Run environment; interacts with team power (fly-ball / HR rates) | **Low**: SQL over existing bronze plus the venue azimuth | High |
| Umpire tendencies | `bronze.retro_umpires` (have) + `silver.pitches` called pitches | HP ump rolling called-strike rate above expected, K/BB environment (**prior games only**) | 2016–2025 | Totals-type run environment; small strikeout-pitcher edge | Medium: expected-strike model (location, count, handedness), then rolling by umpire | High |
| Bullpen availability / fatigue | `silver.pitches` (have) | Per reliever: pitches over last 1/3/5 days, back-to-backs; team: rested high-leverage arms | 2016–2025 | The bullpen covers ~40% of innings; current bullpen features are rate stats, not availability | Medium | High |
| Catcher framing | `silver.pitches` (`fielder_2`, have) | Framing runs per called pitch, rolling (lag 1) | 2016–2025 | Run prevention not in pitcher stats | Medium (same expected-strike model as umpires) | High |
| Team defence | `silver.pitches` fielder IDs + `estimated_ba_using_speedangle` | Outs above expected on balls in play by the lineup's fielders, rolling | 2016–2025 | Defence is currently only implicit (BABIP) | Medium–High | Medium |
| Park, altitude, field orientation | MLB venues + our own multi-year results | `elevation_ft`, `park_run_factor_prior` (prior seasons only), `roof_type`, azimuth | 2016–2025 | Context for rate features (Coors), wind direction | Low | High |
| Travel and time zones | MLB venues coordinates + `silver.team_game` | Miles since last game, tz shift, eastward-travel flag | 2016–2025 | Fatigue; literature is mixed, so test it | Low | Medium |
| Market history and totals | SBRO 2010–2021 | Open/close ML, open/close total, run line, listed SPs | 2016–2020 new, 2021 overlap | Benchmark every season; the open total as a run-environment prior; more `market` suite seasons | Low–Medium (xlsx → bronze; reuse `odds_join` matching) | High |
| IL / missing regulars | MLB transactions | IL spells; "star on IL" lineup-quality deltas | 2016–2025 | Mostly already captured by the posted lineup at first pitch. Matters for **early** predictions (open line) | Medium (free text parsing) | Medium |
| Air density | ASOS / ISD + elevation | Pressure, RH → air density | 2016–2025 | Carry (physics); likely collinear with temperature and elevation | Medium (station mapping, timezones) | Medium |
| One more Statcast season | Savant 2015 | Same schema | 2015 | Longer priors for 2016 rolling and career windows | Low (existing downloader). Graders **must stay** trained on 2016–2021 | Medium |
| Sprint speed / baserunning | Savant leaderboards | Prior-season sprint speed, BsR | 2016– | Small run value | Low | Low |
| Switch-hitter handedness | Retrosheet biofile | `bats` | All | Lineup handedness counts (open item in the lineup plan) | Low | Low |

### 5.2 Reporting, benchmarking or completeness only

- **SBRO closing lines.** Benchmark only; never a feature (README §4).
- **Covers.** Validation only.
- **UmpScorecards.** Cross-check for our own umpire model.
- **Lahman.** Season reconciliation.
- **Attendance and duration** (already loaded). Post-game, reporting only.
- **2020 season.** Present in Retrosheet. MLB, Statcast and odds would need fetching.
  Excluding it is a modelling choice: 60 games, no fans, universal DH. It's worth loading into
  bronze/silver for completeness and career windows, while staying out of training until a test
  says otherwise.

### 5.3 Redundancies to avoid

- **Lahman and baseball.computer** duplicate Retrosheet/Statcast aggregates we compute ourselves.
- **FanGraphs/Savant season leaderboards** duplicate local per-game stats. They are useful only
  where the input data isn't public (OAA, sprint speed).
- **UmpScorecards** duplicates a local umpire model.
- **pybaseball and MLB-StatsAPI** duplicate existing clients.

---

## 6. DuckDB architecture recommendations

This keeps the current medallion layout, `meta.build_state` provenance, and the flat `src/`
modules. It adds only what the high-priority items need.

### Bronze (raw, append-only, `_ingested_at` + `_source` on every row)

| Table | Grain / key | From |
|---|---|---|
| `bronze.mlb_venues` | (`venue_id`, `season`) | venues endpoint, raw JSON fields flattened, plus `raw_json` |
| `bronze.mlb_game_context` | `game_pk` | game feed: weather condition/temp/wind text, officials (4 rows → wide), venue id, first-pitch UTC, probables, `raw_json` |
| `bronze.sbro_odds` | (`season`, `date_raw`, `rot`) | SBRO xlsx rows as-is (two rows per game: V/H), plus `source_file`, `file_sha256` |
| `bronze.mlb_transactions` | `transaction_id` (API `id`) | transactions endpoint |
| `bronze.asos_hourly` (Phase 3, optional) | (`station`, `valid_utc`) | IEM / ISD |

Notes on bronze:

- Re-pulling a source that changed (Savant revisions, retroactively edited transaction text) is
  stored as a new row with a new `_ingested_at`, never as an overwrite. Silver picks the latest.
- Keeping `raw_json` (DuckDB `JSON` type) makes schema evolution non-breaking: new API fields
  stay recoverable without re-fetching.

### Silver (normalised, validated, one source of truth per fact)

| Table | Key | Notes |
|---|---|---|
| `silver.venues` | (`venue_id`, `season`) | `latitude`, `longitude`, `elevation_ft`, `azimuth_deg`, `roof_type`, `turf`, fence distances, IANA `timezone` (derived once from coordinates and pinned in code) |
| `silver.game_context` | `game_pk` (FK `silver.games`) | `venue_id`, `first_pitch_utc`, `roof_closed`, `temp_f`, `wind_mph`, `wind_dir_code`, `hp_umpire_id`, … plus a `*_source` column per field (precedence in §8) |
| `silver.odds_book_lines` (extend) | existing | Add SBRO rows with `sportsbook='sbro'`, plus total and run-line columns (nullable for the SBR feed). One odds table, not a parallel one |
| `silver.il_spells` | (`mlbam_id`, `start_date`) | Placement → activation intervals parsed from transactions |

### Gold (reusable rolling aggregates; every window ends at `1 PRECEDING`)

- `gold.reliever_workload` (team-game): rested-arm counts, bullpen pitches over the last 1/3 days.
- `gold.called_strike_model` (pitch-level expected strike, frozen on ≤2021 like the other
  graders). It feeds:
  - `gold.umpire_rolling` (umpire, game date);
  - `gold.catcher_framing_rolling` (catcher, game).
- `gold.team_defense_rolling` (team-game).
- `gold.park_factors` (venue, season): built from **prior seasons only** (e.g. regressed 3-year
  runs index).
- `gold.odds_by_game`: gains `open_total` / `close_total`, and its coverage extends to 2016.

### Platinum

- New columns land in `platinum.game_features` through the existing pipeline, so
  `meta.feature_columns` picks them up by provenance.
- The current rule (created columns are allowed, inherited raw columns are excluded) protects
  against importing `attendance`/`duration`. Those must stay in bronze only, and a test should
  assert they never appear in the allowlist.
- Context features (weather, umpire, park, travel) go in a new `feature_sets` block, so V2 can
  opt in per experiment.

### Physical design

- DuckDB has no secondary indexes worth relying on for these workloads. Keep the current
  approach:
  - primary keys declared where cheap (they are enforced and also catch duplicates);
  - tables created sorted by (`game_date`, `game_pk`) for zone-map pruning.
- The new data is ~22k rows per table except ASOS, so there is no performance concern.
- Do **not** add an `odds_sbro_*` family or a separate context schema: they would duplicate the
  odds and game-feature chains that already exist.

---

## 7. Ingestion and validation design

### Pattern

Follow `fetch_mlb_games.py`, which already has Pydantic response models, `fetch_json`,
idempotent upsert, `meta.ingest_log` and `warehouse_meta.TableBuild`. Add one module per source,
no framework layer.

```python
# src/mlb_game_context.py  (sketch — not implemented)
class WeatherPayload(BaseModel):
    condition: str | None = None
    temp: int | None = None          # "89" → 89 via a field validator
    wind: str | None = None          # "3 mph, R To L" → parsed in silver, kept raw here

class OfficialPayload(BaseModel):
    official_type: str = Field(alias="officialType")
    official: PersonRef

class GameContextRecord(BaseModel):
    """One bronze.mlb_game_context row; validated before insert."""
    model_config = ConfigDict(frozen=True)
    game_pk: PositiveInt
    venue_id: PositiveInt
    first_pitch_utc: datetime
    day_night: Literal["day", "night"]
    weather: WeatherPayload
    officials: list[OfficialPayload]
    raw_json: str

class SourcePolicy(BaseModel):
    """Per-source politeness and retry settings."""
    min_seconds_between_requests: PositiveFloat = 1.0
    timeout_seconds: PositiveFloat = 30.0
    max_retries: NonNegativeInt = 4          # exponential backoff on 429/5xx only

def fetch_missing_game_context(connection, seasons, policy=SourcePolicy()) -> int:
    """Fetch feed/live only for game_pks in silver.games that are absent from bronze."""
```

### Rules for every ingester

1. **Incremental by anti-join.** `silver.games` minus the bronze keys already present. A re-run
   fetches nothing, which is the idempotence guarantee. Backfill is the same call with older
   seasons.
2. **Polite by default.**
   - MLB: one request per second, single-threaded (~22k games ≈ 6 h one-off).
   - IEM: ≥1 s, honouring its throttle.
   - SBRO: 12 files, once.
   - Every client sets a `User-Agent` and backs off on 429 or 5xx.
3. **No CSV.**
   - xlsx is read in memory (`pandas.read_excel` → DuckDB register → `INSERT`), with the file's
     SHA-256 recorded;
   - JSON goes directly from the Pydantic model to an Arrow table and then `INSERT`;
   - large bulk pulls such as Statcast 2015 go through DataFrame → DuckDB, with temporary
     Parquet only if memory requires it;
   - retire the Statcast landing-CSV step at the same time.
4. **One transaction per batch**, with `INSERT … ON CONFLICT DO NOTHING` on the bronze key, then
   a `meta.ingest_log` row.
5. **Schema drift.**
   - Pydantic models use `extra="ignore"`, plus `raw_json` retention.
   - A DQ rule counts payloads whose required fields failed validation. Over 0.5% fails the
     build, which catches API shape changes.
6. **DQ gates** (`meta.dq_results`, existing `DataQualityError`):
   - key uniqueness and FK to `silver.games`;
   - range checks (temperature 20–115 °F, wind 0–50 mph, elevation 0–5,300 ft, prices valid per
     `VALID_OVERROUND`);
   - coverage per season ≥ 99% of games;
   - SBRO vs SBR-feed 2021 overlap (median |Δ no-vig| ≤ 0.01);
   - MLB feed weather vs Retrosheet (temp agreement within 3 °F in ≥ 95% of games);
   - umpire ID agreement via the Chadwick/Retrosheet umpire IDs.
7. **Monitoring.** Each run writes counts fetched, skipped, failed and validated to
   `meta.pipeline_run`, and `--check` covers the new tables through `TableBuild`. Repeated 4xx
   from a source shows up as failed counts rather than silent gaps.

### Example workflows (for review, not implemented)

- **SBRO** (12 files):
  1. Read each xlsx.
  2. Pair V/H rows by `Rot` (odd/even).
  3. Normalise team codes in the existing `teams.py` (SBRO uses `CUB`, `CWS`, `LOS`, `SDG`…).
  4. Match to `game_pk` with the existing `odds_join.join_to_mlb` (start-time gap, then score),
     so doubleheaders resolve the same way.
  5. Flag invalid prices with the existing rules.
  6. Append to `silver.odds_book_lines` as `sportsbook='sbro'`.
- **Game context:**
  1. Anti-join.
  2. `feed/live`.
  3. Validate.
  4. Bronze insert.
  5. Silver: parse wind text ("3 mph, R To L"; "12 mph, Out To CF"), coalesce with Retrosheet
     by precedence, and compute `wind_out_component = speed × cos(wind bearing − field
     azimuth)` from the venue azimuth.
- **Locally derived features** (no ingest): SQL in `player_features.py`, or a new
  `context_features.py`, reading `silver.pitches` and `bronze.retro_*`, with the same frame
  discipline as today.

---

## 8. Data quality, provenance and historical accuracy

### Source precedence for conflicting fields

| Field | 1st | 2nd | Rationale / unresolved cases |
|---|---|---|---|
| Game identity, date, score, teams | MLB Stats API | Retrosheet | Unchanged from today. 5 swapped-home games remain unmatched |
| Starting pitchers | MLB box `gamesStarted` (= Statcast first pitcher, 100%) | Retrosheet | Already enforced |
| Lineups | Retrosheet | MLB box | Validated 1080/1080 |
| Weather (temp, wind, condition) | MLB feed | Retrosheet | Both are scorer/stringer records; disagreements are logged, not resolved. **No definitive source exists** |
| Roof closed | MLB feed `condition` ("Roof Closed"/"Dome") | Retrosheet `sky='dome'` | Retractable-roof parks only |
| Humidity, pressure | ASOS / ISD nearest station | — | No in-park source exists; airport ≠ ballpark |
| Umpires | MLB feed officials | Retrosheet | Mid-game umpire changes: keep the HP umpire at first pitch |
| Handedness | Statcast per-pitch `stand`/`p_throws` | MLB people → Retrosheet biofile | Switch hitters resolved per pitch |
| Player IDs | Chadwick register | MLB people | Already used |
| Odds 2021+ | SBR feed (multi-book consensus) | SBRO | 2021 overlap used for reconciliation |
| Odds 2010–2020 | SBRO | — | Single price per game; book unknown |
| Venue attributes | MLB venues (per season) | — | Dimensions change (renovations), so key by season |

### Identifier and time traps

- **Doubleheaders.** Odds matching already uses start-time gap; SBRO has no start time, so DH
  games need score agreement as the tiebreaker. Expect the same residual DH ambiguity the SBR
  feed had.
- **Time zones.** `silver.games.game_date` is naive ET. The game feed gives UTC first pitch.
  Weather joins (ASOS hourly) must use UTC first pitch, rounded down to the last observation
  *before* first pitch.
- **Team names.** The Athletics (2025 "Athletics"/ATH) and Cleveland (2021 Indians/Guardians,
  which already produced 655 'Unknown' odds lines) need `teams.py` to cover SBRO's code set
  before matching.
- **Retroactive revisions.**
  - Transaction descriptions are rewritten: 2018 rows already say "injured list", a 2019 term.
    Parse transaction *type codes and dates*, not wording.
  - Savant revises prior-season pitch data; bronze keeps versions by `_ingested_at`.
  - Retrosheet re-releases corrected files.
  - The warehouse's frozen-grader principle extends naturally: any reference statistic (park
    factors, the umpire expected-strike model) is fit on ≤2021 data or on strictly prior seasons.

### Leakage specific to the new data

| Data | Known before first pitch? | Rule |
|---|---|---|
| Game-time weather | Roughly. The record is at game start, so it's valid for a first-pitch model, **not** for a model priced at the open line hours earlier | For open-line use, only true forecasts (Open-Meteo Previous Runs, 2024+; NWS live) are leak-free. Report both backtests separately |
| HP umpire | Yes. Crews are assigned in advance and rotate predictably | Use the HP umpire at first pitch. Umpire *performance* features use prior games only |
| Season leaderboards (OAA, sprint, Lahman BPF, Savant park factors) | **No.** They are end-of-season | Use only season − 1 values (or a date-ranged endpoint) |
| Park factors | — | Computed from prior seasons only, never including the current season's games |
| Transactions / IL | Yes, by effective date | Join on `date < game_date`. The announcement date can lag; flag when parsed |
| Roster by date | Unverified snapshot semantics | Don't use for features until validated against transactions |
| Attendance, duration | **No** (post-game) | Never features; add an allowlist test |
| SBRO closing line, total | No (closes at first pitch, post-information) | Benchmark only. The **open** total may enter only the opt-in `market` suite, like the open line |
| SBRO listed pitchers | Yes, pre-game | Useful to measure scratch rates; not needed for first-pitch features |

### Licensing assessment

| Source | Status | Action |
|---|---|---|
| Retrosheet | Free, commercial OK, attribution notice required | Add the notice to README / reports |
| Chadwick register | ODC-By 1.0 | Attribution |
| Lahman | CC BY-SA 3.0 (reported) | Share-alike applies to redistributed derivatives |
| Meteostat | CC BY 4.0, commercial OK | Attribution |
| NOAA ISD | US-government data | Verify NCEI's use statement before redistribution |
| NWS API | "free to use for any purpose" | Set User-Agent |
| IEM ASOS | No license on the help page | **Review**; attribute IEM |
| Open-Meteo | CC BY 4.0 data, but the **free API is non-commercial** | OK for personal research. Commercial use needs a paid plan |
| MLB Stats API / Savant | "Individual, non-commercial, non-bulk"; ToS bans automated collection | **Legal review flag** for any commercial, redistributed or service use. This applies to sources already integrated |
| SBRO, SBR feed, Covers, UmpScorecards | No published terms found | **Legal review flag**; keep raw data private, don't redistribute |
| Sports Reference | Prohibits databases and AI training | **Do not use** |
| FanGraphs | ToS: interface-only access, no reproduction | **Do not scrape**; keep only the published constants already hard-coded (facts) |
| Seamheads | Individual research only, no redistribution | **Do not use** |

---

## 9. Implementation roadmap

Each phase is gated: new features go through `model_experiments.py` (pre-registered selection
2017–21, confirmation 2022–25, paired date-block bootstrap) before entering V2 or the Elo model.

### Phase 1: audit and gap analysis (this document)

- **Objective:** know what exists and what's missing.
- **Code:** none.
- **Done when:** this document is reviewed and the priority list approved. ✔ drafted.

### Phase 2: high-priority historical data

| | |
|---|---|
| **Objective** | Market history to 2016; venue metadata; Statcast 2015 |
| **Sources** | SBRO 2016–2021 (2010–2015 optional), MLB venues, Savant 2015 |
| **New data** | ~12k games of open/close ML and totals; ~35 venue-seasons × 10; ~0.7M pitches |
| **Code** | `src/sbro_odds.py` (xlsx → bronze → existing `odds_join`); `teams.py` SBRO codes; `src/mlb_venues.py`; `statcast_download.py` without the CSV landing; `odds_join`/`elo_model` total columns; `MARKET_PROTOCOL` selection window moved earlier once 2016–20 lines exist |
| **Dependencies** | `openpyxl` (pandas xlsx reader): **not installed in the framework Python (checked 2026-09-30)**, so it needs a dry-run install and a pin in `requirements.txt` (project rule) |
| **Complexity** | Low–Medium (SBRO DH matching is the only fiddly part) |
| **DQ checks** | 2021 SBRO vs SBR-feed agreement; ≥99% games matched per season; price validity; venue coverage of every `silver.games` venue |
| **Done when** | `platinum.game_odds` covers 2016–2025; market Brier reported for every season; graders still bit-identical for 2016–2025 after adding 2015 (the freeze must hold) |

### Phase 3: context and local advanced metrics

| | |
|---|---|
| **Objective** | Weather, umpire, park, travel, bullpen-availability, framing and defence features |
| **Sources** | Data already loaded (Retrosheet, Statcast) + Phase 2 venues; optional ASOS |
| **New data** | `silver.game_context`, `gold.reliever_workload`, `gold.called_strike_model`, `gold.umpire_rolling`, `gold.catcher_framing_rolling`, `gold.park_factors`, `gold.team_defense_rolling` |
| **Code** | `src/context_features.py` (weather/park/travel), additions to `player_features.py` (workload, framing), a feature-set block in `feature_sets.py`, experiment entries in `model_experiments.py` |
| **Dependencies** | Phase 2 venues (azimuth, coordinates) |
| **Complexity** | Medium (the expected-strike model is the main build; freeze it on ≤2021 like the other graders) |
| **DQ checks** | Wind parse coverage; umpire IDs resolve; framing totals sum to ~0 per season; park factors use no current-season games (test); bullpen workload equals Statcast pitch counts |
| **Done when** | Each feature family has a recorded experiment in `meta.model_experiments`, adopted or rejected |

### Phase 4: player and lineup information

| | |
|---|---|
| **Objective** | IL / availability and handedness detail; groundwork for a projected-lineup model |
| **Sources** | MLB transactions; Retrosheet biofile; optionally Savant sprint speed and baserunning (season − 1) |
| **New data** | `silver.il_spells`, a `bats` attribute on `silver.player_xwalk` |
| **Code** | `src/mlb_transactions.py`; lineup handedness counts in `lineup_pipeline.py` |
| **Complexity** | Medium (transaction parsing by type code) |
| **DQ checks** | Every placement has ≤1 open spell; spells don't overlap games the player appeared in (Statcast) |
| **Done when** | Spells validated; lineup handedness features tested |

### Phase 5: automated ingestion and the live path

| | |
|---|---|
| **Objective** | Daily incremental runs; fill `platinum.inference_set` |
| **Sources** | MLB `schedule?hydrate=probablePitcher,lineups,officials,weather`, game feed, NWS hourly forecast, current odds |
| **Code** | `src/mlb_game_context.py`; a daily runner that executes the runbook steps in order on new dates; `--check` covering new tables |
| **Complexity** | Medium–High (live state: probables and lineups change until first pitch) |
| **DQ checks** | Freshness SLA (yesterday's games loaded by 10:00 ET); failure counts; schema-drift rule |
| **Done when** | One full week of unattended daily runs with no gaps, and inference rows produced before first pitch |

### Phase 6: feature evaluation

- **Objective:** decide on evidence what enters V2 and the Elo-anchored model.
- **Method:**
  - identical temporal splits;
  - adoption rule as today;
  - benchmark against the market every season, now possible from 2016.
- **Done when:** a dated report like `model_optimization_2026-09-27.md` records each family's
  result. **No predictive improvement is estimated here.** Every earlier "obviously useful" idea
  (arsenal features, tunnels, stuff priors) failed this gate, so expect several of these to fail
  too.

---

## 10. Next steps (in order)

1. **Weather, umpire and park features from tables already loaded, plus MLB venue metadata.**
   *Status 2026-09-30:* the weather part is done (`gold.game_weather`, 40 feature columns).
   It was tested and **not adopted**: worse in the Elo-anchored model, neutral in V2 (see the
   weather addendum in `model_optimization_2026-09-27.md`). Umpires are done too
   (`gold.umpire_game`, `gold.starter_edge_share`): the measure predicts umpires' calls and
   scoring out of sample but was not adopted in either model (umpire addendum). Parks and
   venues are still open.
   - **Why first:** zero new sources (one ~10-call venue fetch), no licensing change, and it
     closes README gap 3.
   - **Cheapest high-value experiment:** temperature and wind-out components for a run-environment
     effect; HP-umpire strike tendency from prior games.
2. **SBRO odds 2016–2021.**
   - **Why second:** 12 files, which turn the market benchmark and the `market` suite from 4–5
     seasons into 9–10.
   - It also adds totals, the only free source of a pre-game run-environment number.
   - Needs a quick legal read since no terms are posted.
3. **Bullpen availability and catcher framing from `silver.pitches`.**
   - No new source.
   - These are the largest missing pieces of run prevention the model can't see today.
4. **Statcast 2015 backfill**, taking out the landing-CSV step at the same time (no-CSV rule).
   - Confirm the graders stay frozen on 2016–2021.
5. **MLB game feed context + transactions.** Do these when the live inference path (Phase 5)
   starts, because that path needs the same client. For history, Retrosheet already covers
   weather and umpires.

**Decisions for you before implementing:**

- Whether to accept the legal-review flags (MLB/Savant terms; SBRO/SBR terms unstated) for
  personal research use.
- Whether to load 2020 into silver for completeness, still excluded from training.
- Whether to add `openpyxl` (not installed today) for SBRO.

---

### Sources consulted (2026-09-30)

- **MLB:**
  - [MLBAM copyright notice](http://gdx.mlb.com/components/copyright.txt) ·
    [MLB.com terms of use](https://www.mlb.com/official-information/terms-of-use);
  - the Stats API endpoints called directly: `feed/live`, `venues`, `transactions`, `roster`,
    `schedule`;
  - Savant `statcast_search/csv` and the leaderboard CSVs (OAA, sprint speed, baserunning, bat
    tracking).
- **Historical:**
  - Retrosheet: [notice](https://www.retrosheet.org/notice.txt) ·
    [biofile](https://www.retrosheet.org/biofile.htm) ·
    [transactions](https://www.retrosheet.org/transactions/index.html);
  - [Chadwick register](https://github.com/chadwickbureau/register) ·
    [chadwickbureau/retrosheet](https://github.com/chadwickbureau/retrosheet);
  - [Lahman database (SABR)](https://sabr.org/lahman-database/) ·
    [Lahman license (search result)](https://github.com/jknecht/baseball-archive-sqlite) ·
    [baseball.computer](https://baseball.computer/).
- **Weather:**
  - Open-Meteo: [terms](https://open-meteo.com/en/terms) ·
    [historical forecast](https://open-meteo.com/en/docs/historical-forecast-api) ·
    [previous runs](https://open-meteo.com/en/docs/previous-runs-api);
  - [IEM ASOS](https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?help=) ·
    [NOAA ISD](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) ·
    [Meteostat license](https://dev.meteostat.net/license.html) ·
    [NWS API](https://www.weather.gov/documentation/services-web-api).
- **Ballparks and umpires:**
  - [Seamheads ballparks](https://www.seamheads.com/ballparks/about.php) ·
    [Seamheads 2022 update](https://seamheads.com/blog/2022/11/26/seamheads-ballparks-database-includes-2022-stats/);
  - [UmpScorecards](https://umpscorecards.com/page/about) ·
    [Kaggle umpire scorecards 2015–2022](https://www.kaggle.com/datasets/mattop/mlb-baseball-umpire-scorecards-2015-2022).
- **Odds:**
  - [SBRO MLB archive](https://www.sportsbookreviewsonline.com/scoresoddsarchives/mlb/mlboddsarchives.htm) ·
    [The Odds API historical](https://the-odds-api.com/liveapi/guides/v4/#get-historical-odds) ·
    [sports-statistics.com](https://sports-statistics.com/sports-data/mlb-historical-odds-scores-datasets/) ·
    [OddsWarehouse](https://www.oddswarehouse.com/products/mlb-historical-sports-betting-odds-database) ·
    [BigDataBall](https://www.bigdataball.com/datasets/mlb-data/).
- **Restricted sources:**
  - [Sports Reference data use](https://www.sports-reference.com/data_use.html) ·
    [bot traffic](https://www.sports-reference.com/bot-traffic.html) ·
    [FanGraphs terms](https://www.fangraphs.com/about/terms-of-service).
- **Libraries:**
  - [pybaseball](https://github.com/jldbc/pybaseball) ·
    [MLB-StatsAPI](https://github.com/toddrob99/MLB-StatsAPI) ·
    [mlb-odds-scraper](https://github.com/ArnavSaraogi/mlb-odds-scraper).
