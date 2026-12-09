# MLB Stats API reference

Base URL: `https://statsapi.mlb.com/api/`. JSON over `GET`, with no API key for the endpoints
this repo calls.

**This is not MLB's official documentation.** MLB publishes no open documentation for this API.
This file is built from:

| Part | Source | Checked against the live API? |
|---|---|---|
| Endpoint catalog (§4) | `MLB-StatsAPI` 1.9.0 (`statsapi/endpoints.py`), community-maintained | No |
| Repo usage and gotchas (§1, §2) | `src/`, plus the package for the request and wrapper notes | Repo facts: yes. Package notes: no |
| Response shapes (§5) | Cached responses in `data/raw/` and the parsers in `src/mlb/` | Real responses |
| Observed values (§6) | `bronze.mlb_schedule_info` and `bronze.mlb_pbp_*` | Real responses |
| Lookup lists (§8) | The live `meta` endpoint, fetched 2026-12-08 | Yes |

**Terms.** Responses carry this notice: "Copyright 2026 MLB Advanced Media, L.P.  Use of any content on this page acknowledges agreement to the terms posted here http://gdx.mlb.com/components/copyright.txt" The repo records that it limits use to
individual, non-commercial, non-bulk purposes. Keep pulls small, cache them, and do not
redistribute the data.

**Contents:** [1. How this repo uses it](#1-how-this-repo-uses-it) ·
[2. Gotchas](#2-gotchas) · [3. Calling the API](#3-calling-the-api) ·
[4. Endpoint catalog](#4-endpoint-catalog) · [5. Response shapes](#5-response-shapes) ·
[6. Observed values](#6-observed-values) · [7. Baseball Savant](#7-baseball-savant-a-separate-site) ·
[8. MLB's lookup lists](#8-mlbs-lookup-lists)

## 1. How this repo uses it

Paths are relative to `https://statsapi.mlb.com`.

**No odds data comes from the Stats API.** Odds come from The Odds API
(`https://api.the-odds-api.com/v4`). The modules under `src/odds/odds_api/` appear below only
because they also request MLB's schedule, to date and time the games.

| Request | Parameters sent | Module | Result |
|---|---|---|---|
| `/api/v1/schedule` | `sportId=1`, `startDate`, `endDate` | `src/mlb/fetch_mlb_games.py` | Games to load into `bronze.mlb_boxscore` |
| `/api/v1/schedule` | `sportId=1`, `gameType=R`, `startDate`, `endDate`, `hydrate=gameInfo,venue(location,fieldInfo,timezone)` | `src/mlb/fetch_schedule_info.py` | `bronze.mlb_schedule_info` |
| `/api/v1/schedule` | `sportId=1`, `startDate`, `endDate`, `hydrate=gameInfo` | `src/odds/odds_api/close.py` | `bronze.mlb_first_pitch` (MLB game times, no odds) |
| `/api/v1/schedule` | `sportId=1`, `startDate`, `endDate` | `src/odds/odds_api/pull.py`, `match.py` | Game dates, and `bronze.mlb_schedule_games` (MLB games, no odds) |
| `/api/v1/game/{gamePk}/boxscore` | none | `src/mlb/fetch_mlb_games.py` | Team lines, starters and the final score (`teamStats.batting.runs`) in `bronze.mlb_boxscore`; the response is kept under `data/raw/mlb_boxscore/{gamePk}.json.gz`, and `src/mlb/mlb_lineups.py` reads the same file, so a game is requested once |
| `/api/v1/game/{gamePk}/boxscore` | none | `src/mlb/mlb_lineups.py` | `bronze.mlb_lineups` (from the cached response above) |
| `/api/v1/game/{gamePk}/playByPlay` | none | `src/mlb/mlb_play_by_play.py` | `bronze.mlb_pbp_plays`, `_events`, `_runners`, `_credits` |
| `/api/v1/teams/stats` | `season`, `group=pitching`, `stats=season`, `sportIds=1`, `gameType=R` | `src/analysis/xera_anchors.py` | Team pitching totals |
| `/api/v1/schedule` | `sportId=1`, `startDate`, `endDate` | `src/warehouse/daily_fetch.py` (`new_games`) | Finished games the warehouse does not hold |

Shared constants are in `src/mlb/mlb_api.py`.

The daily update job (`src/warehouse/daily_update.py`) also reaches the API through the modules
above: it runs `fetch_mlb_games`, `mlb_lineups` and `mlb_play_by_play --download` as steps, and
`daily_fetch` refetches the current season's hydrated schedule and the first-pitch times.

## 2. Gotchas

**How far back (sampled 2026-12-08, `sportId=1`)**

| What | Earliest seen | Not there in |
|---|---|---|
| Season records (`seasons/all`) | 1876 | |
| Games in `schedule`, with boxscores | 1901 | 1876, 1877, 1890, 1900 (whole season: no games) |
| `playByPlay` plays | 1950 | 1949 and earlier samples |
| Full pitch sequences | 1988 | 1950-1980 samples held only about 1-2 pitches per play |
| Pitch type, speed and location | 2008 | 2007 sample |
| Exit velocity (`hitData.launchSpeed`) | 2015 | 2008 sample |

These come from one July 4 game per sampled season, so they bound each start date and do not show
that every game since is complete. Sampled: 1901, 1925, 1930, 1940, 1945, 1947, 1949, 1950, 1969,
1975, 1980, 1988, 2000, 2006, 2007, 2008 and 2015.

**Games and dates**

- A played game is `status.detailedState` in `Final` **or** `Completed Early`. Keeping only
  `Final` lost 51 games in 2016-2025.
- A suspended game resumed on a later day is listed under both dates. De-duplicate on `gamePk`.
- `gameDate` is a UTC instant. `officialDate` is the game's calendar date.
  `silver.games.game_date` is naive **Eastern** wall-clock time, so convert before comparing;
  never relabel (README §4).
- The schedule also returns spring training and postseason games. Filter on `gameType`.

**Boxscore**

- `players` is keyed `ID<mlbam id>`.
- `battingOrder` is a string: slot × 100 + substitution number (`"300"` started in slot 3,
  `"301"` replaced that starter).
- `allPositions[0]` is the starting position. `position` is where the player finished.
- `inningsPitched` is text in thirds notation: `"5.1"` means 5⅓ innings.
- A player who did not pitch has `stats.pitching = {}`.

**Play-by-play**

- `atBatIndex` starts at 0, so `atBatIndex + 1` is Statcast's `at_bat_number`.
- A runner can have more than one movement in one plate appearance.

**Requests**

- The live feed (`/feed/live` and its `diffPatch` and `timestamps`) is `v1.1`. The catalog's
  other endpoints default to `v1`.
- `/stats` returns 50 records unless you pass `limit`.
- Many endpoints take `fields=` to trim the response and `hydrate=` to embed related objects.
- Some endpoints take `sportId` and others `sportIds`; `gameType` and `gameTypes` also both
  occur. The catalog lists `gameTypes` for `schedule`, while this repo sends `gameType=R`
  (the cached 2025 response holds only `R` games).

**The Python wrapper (1.9.0)**

- `statsapi.get` **silently drops** a query parameter that is not in its catalog. Pass
  `force=True` to send it.
- Where an endpoint accepts alternative required parameters, only the **first** alternative
  passes the wrapper's check: `get("schedule", {"gamePk": 1})` raises `ValueError`, as do
  `transactions` by `startDate`/`endDate` and `league` by `leagueIds`. Use `force=True`
  (tested with the network mocked).
- It sets no timeout or retry. Pass `request_kwargs={"timeout": 30}`.

## 3. Calling the API

Plain `requests`, as the repo does:

```python
import requests

response = requests.get(
    "https://statsapi.mlb.com/api/v1/schedule",
    params={"sportId": 1, "date": "2026-07-04", "hydrate": "gameInfo"},
    timeout=30,
)
response.raise_for_status()
games = [game for day in response.json()["dates"] for game in day["games"]]
```

The wrapper, by endpoint name from §4:

```python
import statsapi

boxscore = statsapi.get("game_boxscore", {"gamePk": 776135}, request_kwargs={"timeout": 30})
```

To list the hydrations an endpoint offers (from the wrapper's own help text):

```python
statsapi.get("schedule", {"sportId": 1, "hydrate": "hydrations", "fields": "hydrations"})
```

In project code, reuse `fetch_json` (`src/mlb/fetch_mlb_games.py`) or `with_retries`
(`src/core/http_client.py`).

### Wrapper helper functions

| Function | Arguments |
|---|---|
| `statsapi.boxscore` | `(gamePk, battingBox=True, battingInfo=True, fieldingInfo=True, pitchingBox=True, gameInfo=True, timecode=None)` |
| `statsapi.boxscore_data` | `(gamePk, timecode=None)` |
| `statsapi.game_highlight_data` | `(gamePk)` |
| `statsapi.game_highlights` | `(gamePk)` |
| `statsapi.game_pace` | `(season=<current year>, sportId=1)` |
| `statsapi.game_pace_data` | `(season=<current year>, sportId=1)` |
| `statsapi.game_scoring_play_data` | `(gamePk)` |
| `statsapi.game_scoring_plays` | `(gamePk)` |
| `statsapi.get` | `(endpoint, params={}, force=False, *, request_kwargs={})` |
| `statsapi.last_game` | `(teamId)` |
| `statsapi.latest_season` | `(sportId=1)` |
| `statsapi.league_leader_data` | `(leaderCategories, season=None, limit=10, statGroup=None, leagueId=None, gameTypes=None, playerPool=None, sportId=1, statType=None)` |
| `statsapi.league_leaders` | `(leaderCategories, season=None, limit=10, statGroup=None, leagueId=None, gameTypes=None, playerPool=None, sportId=1, statType=None)` |
| `statsapi.linescore` | `(gamePk, timecode=None)` |
| `statsapi.lookup_player` | `(lookup_value, gameType=None, season=None, sportId=1)` |
| `statsapi.lookup_team` | `(lookup_value, activeStatus='Y', season=None, sportIds=1)` |
| `statsapi.meta` | `(type, fields=None)` |
| `statsapi.next_game` | `(teamId)` |
| `statsapi.notes` | `(endpoint)` |
| `statsapi.player_stat_data` | `(personId, group='[hitting,pitching,fielding]', type='season', sportId=1, season=None)` |
| `statsapi.player_stats` | `(personId, group='[hitting,pitching,fielding]', type='season', season=None)` |
| `statsapi.roster` | `(teamId, rosterType=None, season=<current year>, date=None)` |
| `statsapi.schedule` | `(date=None, start_date=None, end_date=None, team='', opponent='', sportId=1, game_id=None, leagueId=None, season=None, include_series_status=True)` |
| `statsapi.standings` | `(leagueId='103,104', division='all', include_wildcard=True, season=None, standingsTypes=None, date=None)` |
| `statsapi.standings_data` | `(leagueId='103,104', division='all', include_wildcard=True, season=None, standingsTypes=None, date=None)` |
| `statsapi.team_leader_data` | `(teamId, leaderCategories, season=<current year>, leaderGameTypes='R', limit=10)` |
| `statsapi.team_leaders` | `(teamId, leaderCategories, season=<current year>, leaderGameTypes='R', limit=10)` |

## 4. Endpoint catalog

All 64 endpoints in the package. `{ver}` is the API version. Where two required sets are joined by **or**, the package intends either one to be enough (see §2 for the wrapper's limitation).

### Schedule and seasons

#### `schedule`

`GET https://statsapi.mlb.com/api/{ver}/schedule`

- Path: `ver` (required, default `v1`)
- Query: `scheduleType`, `eventTypes`, `hydrate`, `teamId`, `leagueId`, `sportId`, `gamePk`, `gamePks`, `venueIds`, `gameTypes`, `date`, `startDate`, `endDate`, `opponentId`, `fields`, `season`
- Required query: `sportId` **or** `gamePk` **or** `gamePks`

#### `schedule_tied`

`GET https://statsapi.mlb.com/api/{ver}/schedule/games/tied`

- Path: `ver` (required, default `v1`)
- Query: `gameTypes`, `season`, `hydrate`, `fields`
- Required query: `season`

#### `schedule_postseason`

`GET https://statsapi.mlb.com/api/{ver}/schedule/postseason`

- Path: `ver` (required, default `v1`)
- Query: `gameTypes`, `seriesNumber`, `teamId`, `sportId`, `season`, `hydrate`, `fields`
- Required query: none

#### `schedule_postseason_series`

`GET https://statsapi.mlb.com/api/{ver}/schedule/postseason/series`

- Path: `ver` (required, default `v1`)
- Query: `gameTypes`, `seriesNumber`, `teamId`, `sportId`, `season`, `fields`
- Required query: none

#### `schedule_postseason_tuneIn`

`GET https://statsapi.mlb.com/api/{ver}/schedule/postseason/tuneIn`

- Path: `ver` (required, default `v1`)
- Query: `teamId`, `sportId`, `season`, `hydrate`, `fields`
- Required query: none
- Package note: The schedule_postseason_tuneIn endpoint appears to return no data.

#### `seasons`

`GET https://statsapi.mlb.com/api/{ver}/seasons{all}`

- Path: `ver` (required, default `v1`); `all` (boolean: `True` appends `/all`, default `False`)
- Query: `season`, `sportId`, `divisionId`, `leagueId`, `fields`
- Required query: `sportId` **or** `divisionId` **or** `leagueId`
- Package note: Include "all" parameter with value of True to query all seasons. The divisionId and leagueId parameters are supported when "all" is used.

#### `season`

`GET https://statsapi.mlb.com/api/{ver}/seasons/{seasonId}`

- Path: `ver` (required, default `v1`); `seasonId` (required)
- Query: `sportId`, `fields`
- Required query: `sportId`

### One game

#### `game`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/feed/live`

- Path: `ver` (required, default `v1.1`); `gamePk` (required)
- Query: `timecode`, `hydrate`, `fields`
- Required query: none

#### `game_diff`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/feed/live/diffPatch`

- Path: `ver` (required, default `v1.1`); `gamePk` (required)
- Query: `startTimecode`, `endTimecode`
- Required query: `startTimecode` + `endTimecode`

#### `game_timestamps`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/feed/live/timestamps`

- Path: `ver` (required, default `v1.1`); `gamePk` (required)
- Query: none
- Required query: none

#### `game_changes`

`GET https://statsapi.mlb.com/api/{ver}/game/changes`

- Path: `ver` (required, default `v1`)
- Query: `updatedSince`, `sportId`, `gameType`, `season`, `fields`
- Required query: `updatedSince`

#### `game_boxscore`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/boxscore`

- Path: `ver` (required, default `v1`); `gamePk` (required)
- Query: `timecode`, `fields`
- Required query: none

#### `game_linescore`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/linescore`

- Path: `ver` (required, default `v1`); `gamePk` (required)
- Query: `timecode`, `fields`
- Required query: none

#### `game_playByPlay`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/playByPlay`

- Path: `ver` (required, default `v1`); `gamePk` (required)
- Query: `timecode`, `fields`
- Required query: none

#### `game_winProbability`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/winProbability`

- Path: `ver` (required, default `v1`); `gamePk` (required)
- Query: `timecode`, `fields`
- Required query: none
- Package note: If you only want the current win probability for each team, try the game_contextMetrics endpoint instad.

#### `game_contextMetrics`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/contextMetrics`

- Path: `ver` (required, default `v1`); `gamePk` (required)
- Query: `timecode`, `fields`
- Required query: none

#### `game_content`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/content`

- Path: `ver` (required, default `v1`); `gamePk` (required)
- Query: `highlightLimit`
- Required query: none

#### `game_color`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/feed/color`

- Path: `ver` (required, default `v1`); `gamePk` (required)
- Query: `timecode`, `fields`
- Required query: none
- ⚠️ Returned **404** on 2026-12-08 for four regular-season games (446867 in 2016, 564734 in 2019, 776135 in 2025, 822678 in 2026), and as `v1.1` for 776135. `timestamps` also returned 404 for 776135; `diffPatch` was not tried. Its contents are unknown.

#### `game_color_diff`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/feed/color/diffPatch`

- Path: `ver` (required, default `v1`); `gamePk` (required)
- Query: `startTimecode`, `endTimecode`
- Required query: `startTimeCode` + `endTimeCode`
- ⚠️ The package requires `startTimeCode`/`endTimeCode` but lists the query parameters as `startTimecode`/`endTimecode`, so the wrapper needs `force=True`.

#### `game_color_timestamps`

`GET https://statsapi.mlb.com/api/{ver}/game/{gamePk}/feed/color/timestamps`

- Path: `ver` (required, default `v1`); `gamePk` (required)
- Query: none
- Required query: none

#### `game_uniforms`

`GET https://statsapi.mlb.com/api/{ver}/uniforms/game`

- Path: `ver` (required, default `v1`)
- Query: `gamePks`, `fields`
- Required query: `gamePks`

### People

#### `person`

`GET https://statsapi.mlb.com/api/{ver}/people/{personId}`

- Path: `ver` (required, default `v1`); `personId` (required)
- Query: `hydrate`, `fields`
- Required query: none

#### `people`

`GET https://statsapi.mlb.com/api/{ver}/people`

- Path: `ver` (required, default `v1`)
- Query: `personIds`, `hydrate`, `fields`
- Required query: `personIds`

#### `person_stats`

`GET https://statsapi.mlb.com/api/{ver}/people/{personId}/stats/game/{gamePk}`

- Path: `ver` (required, default `v1`); `personId` (required); `gamePk` (required)
- Query: `fields`
- Required query: none
- Package note: Specify "current" instead of a gamePk for a player's current game stats.

#### `people_changes`

`GET https://statsapi.mlb.com/api/{ver}/people/changes`

- Path: `ver` (required, default `v1`)
- Query: `updatedSince`, `fields`
- Required query: none

#### `people_freeAgents`

`GET https://statsapi.mlb.com/api/{ver}/people/freeAgents`

- Path: `ver` (required, default `v1`); `leagueId` (required)
- Query: `order`, `hydrate`, `fields`
- Required query: none
- ⚠️ The package declares a required `leagueId` path parameter that is not in the URL, so the wrapper silently drops a `leagueId` you pass, even with `force=True`.

#### `sports_players`

`GET https://statsapi.mlb.com/api/{ver}/sports/{sportId}/players`

- Path: `ver` (required, default `v1`); `sportId` (required, default `1`)
- Query: `season`, `gameType`, `fields`
- Required query: `season`

### Teams

#### `teams`

`GET https://statsapi.mlb.com/api/{ver}/teams`

- Path: `ver` (required, default `v1`)
- Query: `season`, `activeStatus`, `leagueIds`, `sportId`, `sportIds`, `gameType`, `hydrate`, `fields`
- Required query: none

#### `team`

`GET https://statsapi.mlb.com/api/{ver}/teams/{teamId}`

- Path: `ver` (required, default `v1`); `teamId` (required)
- Query: `season`, `sportId`, `hydrate`, `fields`
- Required query: none

#### `team_roster`

`GET https://statsapi.mlb.com/api/{ver}/teams/{teamId}/roster`

- Path: `ver` (required, default `v1`); `teamId` (required)
- Query: `rosterType`, `season`, `date`, `hydrate`, `fields`
- Required query: none

#### `team_stats`

`GET https://statsapi.mlb.com/api/{ver}/teams/{teamId}/stats`

- Path: `ver` (required, default `v1`); `teamId` (required)
- Query: `season`, `group`, `gameType`, `stats`, `sportIds`, `sitCodes`, `fields`
- Required query: `season` + `group`
- Package note: Use meta('statGroups') to look up valid values for group, meta('statTypes') for valid values for stats, and meta('situationCodes') for valid values for sitCodes. Use sitCodes with stats=statSplits.

#### `teams_stats`

`GET https://statsapi.mlb.com/api/{ver}/teams/stats`

- Path: `ver` (required, default `v1`)
- Query: `season`, `sportIds`, `group`, `gameType`, `stats`, `order`, `sortStat`, `fields`, `startDate`, `endDate`
- Required query: `season` + `group` + `stats`
- Package note: Use meta('statGroups') to look up valid values for group, and meta('statTypes') for valid values for stats.

#### `team_leaders`

`GET https://statsapi.mlb.com/api/{ver}/teams/{teamId}/leaders`

- Path: `ver` (required, default `v1`); `teamId` (required)
- Query: `leaderCategories`, `season`, `leaderGameTypes`, `hydrate`, `limit`, `fields`
- Required query: `leaderCategories` + `season`

#### `team_coaches`

`GET https://statsapi.mlb.com/api/{ver}/teams/{teamId}/coaches`

- Path: `ver` (required, default `v1`); `teamId` (required)
- Query: `season`, `date`, `fields`
- Required query: none

#### `team_personnel`

`GET https://statsapi.mlb.com/api/{ver}/teams/{teamId}/personnel`

- Path: `ver` (required, default `v1`); `teamId` (required)
- Query: `date`, `fields`
- Required query: none
- Tested 2026-12-08 (team 147, no `date`): `roster[]` of `person` (`id`, `fullName`, `link`, `nameSlug`), `jerseyNumber`, `job`, `jobId`, `title`. 27 people with 23 job types: medical, training, performance and other support staff.

#### `team_alumni`

`GET https://statsapi.mlb.com/api/{ver}/teams/{teamId}/alumni`

- Path: `ver` (required, default `v1`); `teamId` (required)
- Query: `season`, `group`, `hydrate`, `fields`
- Required query: `season` + `group`

#### `teams_affiliates`

`GET https://statsapi.mlb.com/api/{ver}/teams/affiliates`

- Path: `ver` (required, default `v1`)
- Query: `teamIds`, `sportId`, `season`, `hydrate`, `fields`
- Required query: `teamIds`

#### `teams_history`

`GET https://statsapi.mlb.com/api/{ver}/teams/history`

- Path: `ver` (required, default `v1`)
- Query: `teamIds`, `startSeason`, `endSeason`, `fields`
- Required query: `teamIds`

#### `team_uniforms`

`GET https://statsapi.mlb.com/api/{ver}/uniforms/team`

- Path: `ver` (required, default `v1`)
- Query: `teamIds`, `season`, `fields`
- Required query: `teamIds`

### Stats and standings

#### `stats`

`GET https://statsapi.mlb.com/api/{ver}/stats`

- Path: `ver` (required, default `v1`)
- Query: `stats`, `playerPool`, `position`, `teamId`, `leagueId`, `limit`, `offset`, `group`, `gameType`, `season`, `sportIds`, `sortStat`, `order`, `hydrate`, `fields`, `personId`, `metrics`, `startDate`, `endDate`
- Required query: `stats` + `group`
- Package note: If no limit is specified, the response will be limited to 50 records.

#### `stats_leaders`

`GET https://statsapi.mlb.com/api/{ver}/stats/leaders`

- Path: `ver` (required, default `v1`)
- Query: `leaderCategories`, `playerPool`, `leaderGameTypes`, `statGroup`, `season`, `leagueId`, `sportId`, `hydrate`, `limit`, `fields`, `statType`
- Required query: `leaderCategories`
- Package note: If excluding season parameter to get all time leaders, include statType=statsSingleSeason or you will likely not get any results.

#### `stats_streaks`

`GET https://statsapi.mlb.com/api/{ver}/stats/streaks`

- Path: `ver` (required, default `v1`)
- Query: `streakType`, `streakSpan`, `gameType`, `season`, `sportId`, `limit`, `hydrate`, `fields`
- Required query: `streakType` + `streakSpan` + `season` + `sportId` + `limit`
- Package note: Valid streakType values: "hittingStreakOverall" "hittingStreakHome" "hittingStreakAway" "onBaseOverall" "onBaseHome" "onBaseAway". Valid streakSpan values: "career" "season" "currentStreak" "currentStreakInSeason" "notable" "notableInSeason".

#### `standings`

`GET https://statsapi.mlb.com/api/{ver}/standings`

- Path: `ver` (required, default `v1`)
- Query: `leagueId`, `season`, `standingsTypes`, `date`, `hydrate`, `fields`
- Required query: `leagueId`

#### `highLow`

`GET https://statsapi.mlb.com/api/{ver}/highLow/{orgType}`

- Path: `ver` (required, default `v1`); `orgType` (required)
- Query: `statGroup`, `sortStat`, `season`, `gameType`, `teamId`, `leagueId`, `sportIds`, `limit`, `fields`
- Required query: `sortStat` + `season`
- Package note: Valid values for orgType parameter: player, team, division, league, sport, types.

#### `gamePace`

`GET https://statsapi.mlb.com/api/{ver}/gamePace`

- Path: `ver` (required, default `v1`)
- Query: `season`, `teamIds`, `leagueIds`, `leagueListId`, `sportId`, `gameType`, `startDate`, `endDate`, `venueIds`, `orgType`, `includeChildren`, `fields`
- Required query: `season`

#### `attendance`

`GET https://statsapi.mlb.com/api/{ver}/attendance`

- Path: `ver` (required, default `v1`)
- Query: `teamId`, `leagueId`, `season`, `date`, `leagueListId`, `gameType`, `fields`
- Required query: `teamId` **or** `leagueId` **or** `leagueListid`
- ⚠️ The package spells one required set `leagueListid`, but the query parameter is `leagueListId`.

### Organization and venues

#### `sports`

`GET https://statsapi.mlb.com/api/{ver}/sports`

- Path: `ver` (required, default `v1`)
- Query: `sportId`, `fields`
- Required query: none

#### `league`

`GET https://statsapi.mlb.com/api/{ver}/league`

- Path: `ver` (required, default `v1`)
- Query: `sportId`, `leagueIds`, `seasons`, `fields`
- Required query: `sportId` **or** `leagueIds`

#### `divisions`

`GET https://statsapi.mlb.com/api/{ver}/divisions`

- Path: `ver` (required, default `v1`)
- Query: `divisionId`, `leagueId`, `sportId`, `season`
- Required query: none
- Package note: Call divisions endpoint with no parameters to return a list of divisions.

#### `conferences`

`GET https://statsapi.mlb.com/api/{ver}/conferences`

- Path: `ver` (required, default `v1`)
- Query: `conferenceId`, `season`, `fields`
- Required query: none

#### `venue`

`GET https://statsapi.mlb.com/api/{ver}/venues`

- Path: `ver` (required, default `v1`)
- Query: `venueIds`, `season`, `hydrate`, `fields`
- Required query: `venueIds`

### Transactions, draft, officials

#### `transactions`

`GET https://statsapi.mlb.com/api/{ver}/transactions`

- Path: `ver` (required, default `v1`)
- Query: `teamId`, `playerId`, `date`, `startDate`, `endDate`, `sportId`, `fields`
- Required query: `teamId` **or** `playerId` **or** `date` **or** `startDate` + `endDate`

#### `draft`

`GET https://statsapi.mlb.com/api/{ver}/draft{prospects}{year}{latest}`

- Path: `ver` (required, default `v1`); `prospects` (boolean: `True` appends `/prospects`, default `False`); `year` (optional); `latest` (boolean: `True` appends `/latest`, default `False`)
- Query: `limit`, `fields`, `round`, `name`, `school`, `state`, `country`, `position`, `teamId`, `playerId`, `bisPlayerId`
- Required query: none
- Package note: No query parameters are honored when "latest" endpoint is queried (year is still required). Prospects and Latest cannot be used together.

#### `awards`

`GET https://statsapi.mlb.com/api/{ver}/awards{awardId}{recipients}`

- Path: `ver` (required, default `v1`); `awardId` (optional); `recipients` (boolean: `True` appends `/recipients`, default `True`)
- Query: `sportId`, `leagueId`, `season`, `hydrate`, `fields`
- Required query: none
- Package note: Call awards endpoint with no parameters to return a list of awardIds.

#### `jobs`

`GET https://statsapi.mlb.com/api/{ver}/jobs`

- Path: `ver` (required, default `v1`)
- Query: `jobType`, `sportId`, `date`, `fields`
- Required query: `jobType`
- Tested 2026-12-08 (`jobType=UMPR`): `roster[]` of `person` (`id`, `fullName`, `link`, `nameSlug`), `jerseyNumber`, `job`, `jobId`, `title`. 98 umpires. `jobType` takes the codes in §8 `jobTypes`.

#### `jobs_umpires`

`GET https://statsapi.mlb.com/api/{ver}/jobs/umpires`

- Path: `ver` (required, default `v1`)
- Query: `sportId`, `date`, `fields`
- Required query: none

#### `jobs_umpire_games`

`GET https://statsapi.mlb.com/api/{ver}/jobs/umpires/games/{umpireId}`

- Path: `ver` (required, default `v1`); `umpireId` (required)
- Query: `season`, `fields`
- Required query: `season`

#### `jobs_datacasters`

`GET https://statsapi.mlb.com/api/{ver}/jobs/datacasters`

- Path: `ver` (required, default `v1`)
- Query: `sportId`, `date`, `fields`
- Required query: none
- Tested 2026-12-08 (no parameters): `roster[]` of `person` (`id`, `fullName`, `link`, `nameSlug`), `jerseyNumber`, `job`, `jobId`, `title`. 215 people, all `Stringer` (`MSTR`).

#### `jobs_officialScorers`

`GET https://statsapi.mlb.com/api/{ver}/jobs/officialScorers`

- Path: `ver` (required, default `v1`)
- Query: `timecode`, `fields`
- Required query: none

### Events

#### `homeRunDerby`

`GET https://statsapi.mlb.com/api/{ver}/homeRunDerby/{gamePk}{bracket}{pool}`

- Path: `ver` (required, default `v1`); `gamePk` (required); `bracket` (boolean: `True` appends `/bracket`, default `False`); `pool` (boolean: `True` appends `/pool`, default `False`)
- Query: `fields`
- Required query: none

#### `league_allStarBallot`

`GET https://statsapi.mlb.com/api/{ver}/league/{leagueId}/allStarBallot`

- Path: `ver` (required, default `v1`); `leagueId` (required)
- Query: `season`, `fields`
- Required query: `season`

#### `league_allStarWriteIns`

`GET https://statsapi.mlb.com/api/{ver}/league/{leagueId}/allStarWriteIns`

- Path: `ver` (required, default `v1`); `leagueId` (required)
- Query: `season`, `fields`
- Required query: `season`

#### `league_allStarFinalVote`

`GET https://statsapi.mlb.com/api/{ver}/league/{leagueId}/allStarFinalVote`

- Path: `ver` (required, default `v1`); `leagueId` (required)
- Query: `season`, `fields`
- Required query: `season`

### Lookup values

#### `meta`

`GET https://statsapi.mlb.com/api/{ver}/{type}`

- Path: `ver` (required, default `v1`); `type` (required)
- Query: none
- Required query: none
- Package note: The meta endpoint is used to retrieve values to be used within other API calls. Available types: awards, baseballStats, eventTypes, gameStatus, gameTypes, hitTrajectories, jobTypes, languages, leagueLeaderTypes, logicalEvents, metrics, pitchCodes, pitchTypes, platforms, positions, reviewReasons, rosterTypes, scheduleEventTypes, situationCodes, sky, standingsTypes, statGroups, statTypes, windDirection.

## 5. Response shapes

`[]` marks an array. A listed key may be missing from some responses.

### `schedule` with `hydrate=gameInfo,venue(location,fieldInfo,timezone)`

Every key in the 10 cached season files (regular season).

```text
copyright: string
totalItems: int
totalEvents: int
totalGames: int
totalGamesInProgress: int
dates[]
  date: string
  totalItems: int
  totalEvents: int
  totalGames: int
  totalGamesInProgress: int
  games[]
    gamePk: int
    gameGuid: string
    link: string
    gameType: string
    season: string
    gameDate: string
    officialDate: string
    status
      abstractGameState: string
      codedGameState: string
      detailedState: string
      statusCode: string
      startTimeTBD: bool
      abstractGameCode: string
      reason: string
    teams
      away
        team
          id: int
          name: string
          link: string
        leagueRecord
          wins: int
          losses: int
          ties: int
          pct: string
        score: int
        isWinner: bool
        splitSquad: bool
        seriesNumber: int
      home
        team
          id: int
          name: string
          link: string
        leagueRecord
          wins: int
          losses: int
          ties: int
          pct: string
        score: int
        isWinner: bool
        splitSquad: bool
        seriesNumber: int
    venue
      id: int
      name: string
      link: string
      location
        address1: string
        city: string
        state: string
        stateAbbrev: string
        postalCode: string
        defaultCoordinates
          latitude: float
          longitude: float
        azimuthAngle: float
        elevation: int
        country: string
        phone: string
        address2: string
      timeZone
        tz: string
        id: string
        offset: int
        offsetAtGameTime: int
      fieldInfo
        capacity: int
        turfType: string
        roofType: string
        leftLine: int
        left: int
        leftCenter: int
        center: int
        rightCenter: int
        rightLine: int
        right: int
      active: bool
      season: string
    content
      link: string
    isTie: bool
    gameInfo
      attendance: int
      firstPitch: string
      gameDurationMinutes: int
      delayDurationMinutes: int
    gameNumber: int
    publicFacing: bool
    doubleHeader: string
    gamedayType: string
    tiebreaker: string
    calendarEventID: string
    seasonDisplay: string
    dayNight: string
    description: string
    scheduledInnings: int
    reverseHomeAwayStatus: bool
    inningBreakLength: int
    gamesInSeries: int
    seriesGameNumber: int
    seriesDescription: string
    recordSource: string
    ifNecessary: string
    ifNecessaryDescription: string
    rescheduleDate: string
    rescheduleGameDate: string
    rescheduledFrom: string
    rescheduledFromDate: string
    resumeDate: string
    resumeGameDate: string
    resumedFrom: string
    resumedFromDate: string
  events
```

### `game_playByPlay`

Top-level keys: `copyright`, `allPlays[]`, `currentPlay`, `scoringPlays[]`, `playsByInning[]`.
Below is one element of `allPlays[]`, merged over 200 cached games
(20 per season), so rare keys may be missing.

```text
result
  type: string
  event: string
  eventType: string
  description: string
  rbi: int
  awayScore: int
  homeScore: int
  isOut: bool
about
  atBatIndex: int
  halfInning: string
  isTopInning: bool
  inning: int
  startTime: string
  endTime: string
  isComplete: bool
  isScoringPlay: bool
  hasReview: bool
  hasOut: bool
  captivatingIndex: int
count
  balls: int
  strikes: int
  outs: int
matchup
  batter
    id: int
    fullName: string
    link: string
    nameSlug: string
  batSide
    code: string
    description: string
  pitcher
    id: int
    fullName: string
    link: string
    nameSlug: string
  pitchHand
    code: string
    description: string
  batterHotColdZones[]
    zone: string
    color: string
    temp: string
    value: string
  pitcherHotColdZones
  splits
    batter: string
    pitcher: string
    menOnBase: string
  postOnFirst
    id: int
    fullName: string
    link: string
    nameSlug: string
  postOnSecond
    id: int
    fullName: string
    link: string
    nameSlug: string
  postOnThird
    id: int
    fullName: string
    link: string
    nameSlug: string
  batterHotColdZoneStats
    stats[]
      type
        displayName: string
      group
        displayName: string
      exemptions
      splits[]
        stat
          name: string
          zones[]
            zone: string
            color: string
            temp: string
            value: string
pitchIndex[]: int
actionIndex[]: int
runnerIndex[]: int
runners[]
  movement
    originBase: null|string
    start: null|string
    end: null|string
    outBase: null|string
    isOut: bool|null
    outNumber: int|null
  details
    event: string
    eventType: string
    movementReason: null|string
    runner
      id: int
      fullName: string
      link: string
      nameSlug: string
    responsiblePitcher: null
      id: int
      link: string
    isScoringEvent: bool
    rbi: bool
    earned: bool
    teamUnearned: bool
    playIndex: int
  credits[]
    player
      id: int
      link: string
    position
      code: string
      name: string
      type: string
      abbreviation: string
    credit: string
playEvents[]
  details
    call
      code: string
      description: string
    description: string
    code: string
    ballColor: string
    trailColor: string
    isInPlay: bool
    isStrike: bool
    isBall: bool
    type
      code: string
      description: string
    isOut: bool
    hasReview: bool
    fromCatcher: bool
    disengagementNum: int
    event: string
    eventType: string
    awayScore: int
    homeScore: int
    isScoringPlay: bool
    runnerGoing: bool
    violation
      type: string
      description: string
      player
        id: int
        fullName: string
  count
    balls: int
    strikes: int
    outs: int
  pitchData
    startSpeed: float
    endSpeed: float
    strikeZoneTop: float
    strikeZoneBottom: float
    coordinates
      aY: float
      aZ: float
      pfxX: float
      pfxZ: float
      pX: float
      pZ: float
      vX0: float
      vY0: float
      vZ0: float
      x: float
      y: float
      x0: float
      y0: float
      z0: float
      aX: float
    breaks
      breakAngle: float
      breakLength: float
      breakY: float
      spinRate: int
      spinDirection: int
      breakVertical: float
      breakVerticalInduced: float
      breakHorizontal: float
    zone: int
    typeConfidence: float
    plateTime: float
    extension: float
    strikeZoneWidth: float
    strikeZoneDepth: float
  index: int
  pfxId: string
  playId: string
  pitchNumber: int
  startTime: string
  endTime: string
  isPitch: bool
  type: string
  hitData
    launchSpeed: float
    launchAngle: float
    totalDistance: float
    trajectory: string
    hardness: string
    location: string
    coordinates
      coordX: float
      coordY: float
  player
    id: int
    link: string
  actionPlayId: string
  isBaseRunningPlay: bool
  isSubstitution: bool
  position
    code: string
    name: string
    type: string
    abbreviation: string
  battingOrder: string
  replacedPlayer
    id: int
    link: string
  base: int
  reviewDetails
    isOverturned: bool
    inProgress: bool
    reviewType: string
    challengeTeamId: int
    player
      id: int
      fullName: string
      link: string
  injuryType: string
  umpire
    id: int
    link: string
playEndTime: string
atBatIndex: int
reviewDetails
  isOverturned: bool
  inProgress: bool
  reviewType: string
  challengeTeamId: int
  additionalReviews[]
    isOverturned: bool
    inProgress: bool
    reviewType: string
    challengeTeamId: int
  player
    id: int
    fullName: string
    link: string
```

### `game_boxscore` (partial)

No boxscore response is cached, so this lists only the fields the repo parses.

```text
teams.{away,home}
  team: id, name
  teamStats.batting: atBats, runs, hits, strikeOuts, baseOnBalls, doubles, triples, homeRuns
  teamStats.pitching: inningsPitched, hits, runs, earnedRuns, baseOnBalls, strikeOuts,
                      homeRuns, numberOfPitches, strikes
  pitchers[]: int (order of appearance)
  players.ID<mlbam id>
    person: id, fullName
    battingOrder: string
    allPositions[]: code
    stats.pitching: (team pitching fields), gamesStarted
```

### `game_linescore` (partial)

```text
teams.{away,home}.runs: int
```

### `teams_stats` (partial)

```text
stats[0].splits[]
  team: id
  stat: earnedRuns, runs, outs
```

## 6. Observed values

What appears in this warehouse (regular season, 2016-2019 and 2021-2026), **not** the complete
lists. MLB's own lists are in §8.

### Schedule

These come from `bronze.mlb_schedule_info`, which keeps one listing per game.

| Column | Values |
|---|---|
| `status` | `Cancelled`, `Completed Early`, `Final`, `Postponed` |
| `game_type` | `R` |
| `day_night` | `day`, `night` |
| `double_header` | `N`, `S`, `Y` |
| `roof_type` | `Dome`, `Open`, `Retractable` |
| `turf_type` | `Artificial Turf`, `Grass` |

### Plate appearance results (`result.eventType`)

| eventType | event |
|---|---|
| `balk` | `Balk` |
| `catcher_interf` | `Catcher Interference` |
| `caught_stealing_2b` | `Caught Stealing 2B` |
| `caught_stealing_3b` | `Caught Stealing 3B` |
| `caught_stealing_home` | `Caught Stealing Home` |
| `double` | `Double` |
| `double_play` | `Double Play` |
| `field_error` | `Field Error` |
| `field_out` | `Batter Out` |
| `field_out` | `Bunt Groundout` |
| `field_out` | `Bunt Lineout` |
| `field_out` | `Bunt Pop Out` |
| `field_out` | `Field Out` |
| `field_out` | `Flyout` |
| `field_out` | `Groundout` |
| `field_out` | `Lineout` |
| `field_out` | `Pop Out` |
| `fielders_choice` | `Fielders Choice` |
| `fielders_choice_out` | `Fielders Choice Out` |
| `force_out` | `Forceout` |
| `game_advisory` | `Game Advisory` |
| `grounded_into_double_play` | `Grounded Into DP` |
| `hit_by_pitch` | `Hit By Pitch` |
| `home_run` | `Home Run` |
| `intent_walk` | `Intent Walk` |
| `other_out` | `Runner Out` |
| `passed_ball` | `Passed Ball` |
| `pickoff_1b` | `Pickoff 1B` |
| `pickoff_2b` | `Pickoff 2B` |
| `pickoff_3b` | `Pickoff 3B` |
| `pickoff_caught_stealing_2b` | `Pickoff Caught Stealing 2B` |
| `pickoff_caught_stealing_3b` | `Pickoff Caught Stealing 3B` |
| `pickoff_caught_stealing_home` | `Pickoff Caught Stealing Home` |
| `pickoff_error_1b` | `Pickoff Error 1B` |
| `pickoff_error_2b` | `Pickoff Error 2B` |
| `pickoff_error_3b` | `Pickoff Error 3B` |
| `pitching_substitution` | `Pitching Substitution` |
| `runner_double_play` | `Runner Double Play` |
| `sac_bunt` | `Sac Bunt` |
| `sac_bunt_double_play` | `Sac Bunt Double Play` |
| `sac_fly` | `Sac Fly` |
| `sac_fly_double_play` | `Sac Fly Double Play` |
| `single` | `Single` |
| `stolen_base_2b` | `Stolen Base 2B` |
| `stolen_base_3b` | `Stolen Base 3B` |
| `stolen_base_home` | `Stolen Base Home` |
| `strikeout` | `Strikeout` |
| `strikeout_double_play` | `Strikeout Double Play` |
| `triple` | `Triple` |
| `triple_play` | `Triple Play` |
| `walk` | `Walk` |
| `wild_pitch` | `Wild Pitch` |

### Non-pitch event types (`playEvents[].details.eventType`)

| eventType |
|---|
| `balk` |
| `batter_timeout` |
| `caught_stealing_2b` |
| `caught_stealing_3b` |
| `caught_stealing_home` |
| `defensive_indiff` |
| `defensive_substitution` |
| `defensive_switch` |
| `ejection` |
| `error` |
| `forced_balk` |
| `game_advisory` |
| `injury` |
| `mound_visit` |
| `offensive_substitution` |
| `other_advance` |
| `other_out` |
| `passed_ball` |
| `pickoff_1b` |
| `pickoff_2b` |
| `pickoff_3b` |
| `pickoff_caught_stealing_2b` |
| `pickoff_caught_stealing_3b` |
| `pickoff_caught_stealing_home` |
| `pickoff_error_1b` |
| `pickoff_error_2b` |
| `pickoff_error_3b` |
| `pitcher_switch` |
| `pitching_substitution` |
| `runner_double_play` |
| `runner_placed` |
| `stolen_base_2b` |
| `stolen_base_3b` |
| `stolen_base_home` |
| `umpire_substitution` |
| `wild_pitch` |

### Event kinds (`playEvents[].type`)

| type |
|---|
| `action` |
| `no_pitch` |
| `pickoff` |
| `pitch` |
| `stepoff` |

### Pitch call codes (`details.code` where `isPitch`)

| code | description |
|---|---|
| `*B` | `Ball In Dirt` |
| `B` | `Ball` |
| `C` | `Called Strike` |
| `D` | `In play, no out` |
| `E` | `In play, run(s)` |
| `F` | `Foul` |
| `H` | `Hit By Pitch` |
| `I` | `Intent Ball` |
| `L` | `Foul Bunt` |
| `M` | `Missed Bunt` |
| `O` | `Foul Tip` |
| `P` | `Pitchout` |
| `Q` | `Swinging Pitchout` |
| `R` | `Foul Pitchout` |
| `S` | `Swinging Strike` |
| `T` | `Foul Tip` |
| `W` | `Swinging Strike (Blocked)` |
| `X` | `In play, out(s)` |
| `Z` | `In play, run(s)` |

### Pitch type codes (`details.type.code`)

| code |
|---|
| `AB` |
| `CH` |
| `CS` |
| `CU` |
| `EP` |
| `FA` |
| `FC` |
| `FF` |
| `FO` |
| `FS` |
| `IN` |
| `KC` |
| `KN` |
| `PO` |
| `SC` |
| `SI` |
| `SL` |
| `ST` |
| `SV` |
| `UN` |

### Runner movement reasons (`runners[].details.movementReason`)

| movementReason |
|---|
| `r_adv_force` |
| `r_adv_play` |
| `r_adv_throw` |
| `r_caught_stealing_2b` |
| `r_caught_stealing_3b` |
| `r_caught_stealing_home` |
| `r_defensive_indiff` |
| `r_doubled_off` |
| `r_force_out` |
| `r_hbr` |
| `r_interference` |
| `r_out_appeal` |
| `r_out_returning` |
| `r_out_stretching` |
| `r_pickoff_1b` |
| `r_pickoff_2b` |
| `r_pickoff_3b` |
| `r_pickoff_caught_stealing_2b` |
| `r_pickoff_caught_stealing_3b` |
| `r_pickoff_caught_stealing_home` |
| `r_pickoff_error_1b` |
| `r_pickoff_error_2b` |
| `r_pickoff_error_3b` |
| `r_rundown` |
| `r_runner_out` |
| `r_stolen_base_2b` |
| `r_stolen_base_3b` |
| `r_stolen_base_home` |
| `r_thrown_out` |

### Fielding credits (`runners[].credits[].credit`)

| credit |
|---|
| `c_catcher_interf` |
| `f_assist` |
| `f_assist_of` |
| `f_defensive_shift_violation_error` |
| `f_deflection` |
| `f_error_dropped_ball` |
| `f_fielded_ball` |
| `f_fielding_error` |
| `f_interference` |
| `f_putout` |
| `f_throwing_error` |
| `f_touch` |

## 7. Baseball Savant (a separate site)

Savant is not the Stats API. The repo downloads its leaderboards as CSV from
`https://baseballsavant.mlb.com/leaderboard/` (`src/statcast/savant_leaderboards.py`, which holds
the full query string of each board). Pitch-level Statcast data comes in through `pybaseball`.
New seasons or boards need your approval first.

| Board | Path |
|---|---|
| `sprint_speed` | `sprint_speed` |
| `pop_time` | `poptime` |
| `batter_percentiles` | `percentile-rankings` |
| `batting_run_value` | `swing-take` |
| `baserunning_run_value` | `baserunning-run-value` |
| `fielding_run_value` | `fielding-run-value` |
| `outs_above_average` | `outs_above_average` |
| `arm_strength` | `arm-strength` |
| `pitcher_percentiles` | `percentile-rankings` |
| `pitching_run_value` | `swing-take` |
| `pitch_arsenal_run_value` | `pitch-arsenal-stats` |

## 8. MLB's lookup lists

Served by `GET /api/v1/{name}`, one request per list, fetched 2026-12-08 and cached as sent
in `data/raw/mlb_meta/` (not in git). Some columns are left out here. Parameter names are
matched by name; the package states only `group`, `stats` and `sitCodes`.

| List | Values | Parameter it fills |
|---|---|---|
| [`gameTypes`](#gametypes) | 11 | `gameType`, `gameTypes` |
| [`gameStatus`](#gamestatus) | 210 |  |
| [`statTypes`](#stattypes) | 61 | `stats` |
| [`statGroups`](#statgroups) | 8 | `group` |
| [`situationCodes`](#situationcodes) | 602 | `sitCodes` |
| [`standingsTypes`](#standingstypes) | 13 | `standingsTypes` |
| [`rosterTypes`](#rostertypes) | 9 | `rosterType` |
| [`leagueLeaderTypes`](#leagueleadertypes) | 70 | `leaderCategories` |
| [`baseballStats`](#baseballstats) | 210 | `sortStat` |
| [`metrics`](#metrics) | 22 | `metrics` |
| [`eventTypes`](#eventtypes) | 74 |  |
| [`logicalEvents`](#logicalevents) | 73 |  |
| [`pitchTypes`](#pitchtypes) | 24 |  |
| [`pitchCodes`](#pitchcodes) | 39 |  |
| [`hitTrajectories`](#hittrajectories) | 7 |  |
| [`positions`](#positions) | 37 | `position` |
| [`reviewReasons`](#reviewreasons) | 27 |  |
| [`sky`](#sky) | 10 |  |
| [`windDirection`](#winddirection) | 11 |  |
| [`scheduleEventTypes`](#scheduleeventtypes) | 19 | `eventTypes` |
| [`jobTypes`](#jobtypes) | 393 | `jobType` |
| [`awards`](#awards) | 683 | `awardId` |
| [`platforms`](#platforms) | 12 |  |
| [`languages`](#languages) | 16 |  |

### gameTypes

| id | description |
|---|---|
| S | Spring Training |
| R | Regular Season |
| F | Wild Card |
| D | Division Series |
| L | League Championship Series |
| W | World Series |
| C | Championship |
| P | Postseason |
| A | All-Star Game |
| I | Intrasquad |
| E | Exhibition |

### gameStatus

| statusCode | abstractGameState | codedGameState | detailedState | reason |
|---|---|---|---|---|
| S | Preview | S | Scheduled |  |
| P | Preview | P | Pre-Game |  |
| PW | Live | P | Warmup |  |
| PR | Preview | P | Delayed Start: Rain | Rain |
| PS | Preview | P | Delayed Start: Snow | Snow |
| PG | Preview | P | Delayed Start: Wet Grounds | Wet Grounds |
| PV | Preview | P | Delayed Start: Venue | Venue |
| PF | Preview | P | Delayed Start: Fog | Fog |
| PC | Preview | P | Delayed Start: Cold | Cold |
| PD | Preview | P | Delayed Start: Air Quality | Air Quality |
| PB | Preview | P | Delayed Start: Wind | Wind |
| PI | Preview | P | Delayed Start: Inclement Weather | Inclement Weather |
| PP | Preview | P | Delayed Start: Power | Power |
| PY | Preview | P | Delayed Start: Ceremony | Ceremony |
| PL | Preview | P | Delayed Start: Lightning | Lightning |
| PE | Preview | P | Delayed Start: Emergency | Emergency |
| P9 | Preview | P | Delayed Start: COVID-19 | COVID-19 |
| PA | Preview | P | Delayed Start: Tragedy | Tragedy |
| PO | Preview | P | Delayed Start |  |
| I | Live | I | In Progress |  |
| IR | Live | I | Delayed: Rain | Rain |
| IS | Live | I | Delayed: Snow | Snow |
| IG | Live | I | Delayed: Wet Grounds | Wet Grounds |
| IV | Live | I | Delayed: Venue | Venue |
| IF | Live | I | Delayed: Fog | Fog |
| IC | Live | I | Delayed: Cold | Cold |
| ID | Live | I | Delayed: Air Quality | Air Quality |
| IB | Live | I | Delayed: Wind | Wind |
| II | Live | I | Delayed: Inclement Weather | Inclement Weather |
| IP | Live | I | Delayed: Power | Power |
| IY | Live | I | Delayed: Ceremony | Ceremony |
| IL | Live | I | Delayed: Lightning | Lightning |
| I9 | Live | I | Delayed: COVID-19 | COVID-19 |
| IE | Live | I | Delayed: Emergency | Emergency |
| IA | Live | I | Delayed: Tragedy | Tragedy |
| IH | Live | I | Instant Replay | Review |
| IO | Live | I | Delayed |  |
| IZ | Live | I | Delayed: About to Resume | About to Resume |
| IT | Live | I | Delayed: Tiebreaker | Tiebreaker |
| MF | Live | M | Manager challenge: Close play at 1st | Close play at 1st |
| MA | Live | M | Manager challenge: Tag play | Tag play |
| MU | Live | M | Manager challenge: Tag-up play | Tag-up play |
| MM | Live | M | Manager challenge: Timing play | Timing play |
| MC | Live | M | Manager challenge: Force play | Force play |
| MP | Live | M | Manager challenge: Home-plate collision | Home-plate collision |
| ME | Live | M | Manager challenge: Slide interference | Slide interference |
| MH | Live | M | Manager challenge: Home run | Home run |
| MO | Live | M | Manager challenge: Fair/foul in outfield | Fair/foul in outfield |
| MD | Live | M | Manager challenge: Catch/drop in outfield | Catch/drop in outfield |
| MT | Live | M | Manager challenge: Trap play in outfield | Trap play in outfield |
| MI | Live | M | Manager challenge: Hit by pitch | Hit by pitch |
| MB | Live | M | Manager challenge: Touching a base | Touching a base |
| MR | Live | M | Manager challenge: Passing runners | Passing runners |
| MN | Live | M | Manager challenge: Fan interference | Fan interference |
| MS | Live | M | Manager challenge: Stadium boundary call | Stadium boundary call |
| MG | Live | M | Manager challenge: Grounds rule | Grounds rule |
| MQ | Live | M | Manager challenge: Rules check | Rules check |
| MK | Live | M | Manager challenge: Record keeping | Record keeping |
| ML | Live | M | Manager challenge: Multiple issues | Multiple issues |
| MX | Live | M | Manager challenge |  |
| MV | Live | M | Manager challenge: Catchers Interference | Catchers Interference |
| MJ | Live | M | Player challenge: Pitch Result | Pitch Result |
| NF | Live | N | Umpire review: Close play at 1st | Close play at 1st |
| NA | Live | N | Umpire review: Tag play | Tag play |
| NW | Live | N | Umpire review: Def Shift Violation | Def Shift Violation |
| NU | Live | N | Umpire review: Tag-up play | Tag-up play |
| NM | Live | N | Umpire review: Timing play | Timing play |
| NC | Live | N | Umpire review: Force play | Force play |
| NP | Live | N | Umpire review: Home-plate collision | Home-plate collision |
| NE | Live | N | Umpire review: Slide interference | Slide interference |
| NH | Live | N | Umpire review: Home run | Home run |
| NO | Live | N | Umpire review: Fair/foul in outfield | Fair/foul in outfield |
| ND | Live | N | Umpire review: Catch/drop in outfield | Catch/drop in outfield |
| NT | Live | N | Umpire review: Trap play in outfield | Trap play in outfield |
| NI | Live | N | Umpire review: Hit by pitch | Hit by pitch |
| NB | Live | N | Umpire review: Touching a base | Touching a base |
| NR | Live | N | Umpire review: Passing runners | Passing runners |
| NN | Live | N | Umpire review: Fan interference | Fan interference |
| NS | Live | N | Umpire review: Stadium boundary call | Stadium boundary call |
| NG | Live | N | Umpire review: Grounds rule | Grounds rule |
| NQ | Live | N | Umpire review: Rules check | Rules check |
| NK | Live | N | Umpire review: Record keeping | Record keeping |
| NL | Live | N | Umpire review: Multiple issues | Multiple issues |
| NX | Live | N | Umpire review |  |
| NJ | Live | N | Umpire Challenge: Pitch Result | Pitch Result |
| DR | Final | D | Postponed: Rain | Rain |
| DS | Final | D | Postponed: Snow | Snow |
| DG | Final | D | Postponed: Wet Grounds | Wet Grounds |
| DV | Final | D | Postponed: Venue | Venue |
| DF | Final | D | Postponed: Fog | Fog |
| DC | Final | D | Postponed: Cold | Cold |
| DD | Final | D | Postponed: Air Quality | Air Quality |
| DB | Final | D | Postponed: Wind | Wind |
| DI | Final | D | Postponed: Inclement Weather | Inclement Weather |
| DP | Final | D | Postponed: Power | Power |
| DL | Final | D | Postponed: Lightning | Lightning |
| D9 | Final | D | Postponed: COVID-19 | COVID-19 |
| DE | Final | D | Postponed: Emergency | Emergency |
| DA | Final | D | Postponed: Tragedy | Tragedy |
| DO | Final | D | Postponed |  |
| CR | Final | C | Cancelled: Rain | Rain |
| CS | Final | C | Cancelled: Snow | Snow |
| CG | Final | C | Cancelled: Wet Grounds | Wet Grounds |
| CV | Final | C | Cancelled: Venue | Venue |
| CF | Final | C | Cancelled: Fog | Fog |
| CC | Final | C | Cancelled: Cold | Cold |
| CD | Final | C | Cancelled: Air Quality | Air Quality |
| CB | Final | C | Cancelled: Wind | Wind |
| CI | Final | C | Cancelled: Inclement Weather | Inclement Weather |
| CP | Final | C | Cancelled: Power | Power |
| CL | Final | C | Cancelled: Lightning | Lightning |
| C9 | Final | C | Cancelled: COVID-19 | COVID-19 |
| CE | Final | C | Cancelled: Emergency | Emergency |
| CA | Final | C | Cancelled: Tragedy | Tragedy |
| CO | Final | C | Cancelled |  |
| O | Final | O | Game Over |  |
| OR | Final | O | Completed Early: Rain | Rain |
| OS | Final | O | Completed Early: Snow | Snow |
| OG | Final | O | Completed Early: Wet Grounds | Wet Grounds |
| OV | Final | O | Completed Early: Venue | Venue |
| OF | Final | O | Completed Early: Fog | Fog |
| OC | Final | O | Completed Early: Cold | Cold |
| OD | Final | O | Completed Early: Air Quality | Air Quality |
| OB | Final | O | Completed Early: Wind | Wind |
| OI | Final | O | Completed Early: Inclement Weather | Inclement Weather |
| OP | Final | O | Completed Early: Power | Power |
| OL | Final | O | Completed Early: Lightning | Lightning |
| OE | Final | O | Completed Early: Emergency | Emergency |
| O9 | Final | O | Completed Early: COVID-19 | COVID-19 |
| OA | Final | O | Completed Early: Tragedy | Tragedy |
| OM | Final | O | Completed Early: Mercy | Mercy |
| OO | Final | O | Completed Early |  |
| OT | Final | O | Game Over: Tied | Tied |
| OW | Final | O | Game Over: Tied (won in tiebreaker) | Tied (won in tiebreaker) |
| F | Final | F | Final |  |
| FR | Final | F | Completed Early: Rain | Rain |
| FS | Final | F | Completed Early: Snow | Snow |
| FG | Final | F | Completed Early: Wet Grounds | Wet Grounds |
| FV | Final | F | Completed Early: Venue | Venue |
| FF | Final | F | Completed Early: Fog | Fog |
| FC | Final | F | Completed Early: Cold | Cold |
| FD | Final | F | Completed Early: Air Quality | Air Quality |
| FB | Final | F | Completed Early: Wind | Wind |
| FI | Final | F | Completed Early: Inclement Weather | Inclement Weather |
| FP | Final | F | Completed Early: Power | Power |
| FL | Final | F | Completed Early: Lightning | Lightning |
| F9 | Final | F | Completed Early: COVID-19 | COVID-19 |
| FE | Final | F | Completed Early: Emergency | Emergency |
| FA | Final | F | Completed Early: Tragedy | Tragedy |
| FM | Final | F | Completed Early: Mercy | Mercy |
| FO | Final | F | Completed Early |  |
| FT | Final | F | Final: Tied | Tied |
| FW | Final | F | Final: Tied (won in tiebreaker) | Tied (won in tiebreaker) |
| T | Live | T | Suspended |  |
| TR | Live | T | Suspended: Rain | Rain |
| TS | Live | T | Suspended: Snow | Snow |
| TG | Live | T | Suspended: Wet Grounds | Wet Grounds |
| TV | Live | T | Suspended: Venue | Venue |
| TF | Live | T | Suspended: Fog | Fog |
| TC | Live | T | Suspended: Cold | Cold |
| TD | Live | T | Suspended: Air Quality | Air Quality |
| TB | Live | T | Suspended: Wind | Wind |
| TI | Live | T | Suspended: Inclement Weather | Inclement Weather |
| TP | Live | T | Suspended: Power | Power |
| TL | Live | T | Suspended: Lightning | Lightning |
| TE | Live | T | Suspended: Emergency | Emergency |
| T9 | Preview | T | Scheduled: COVID-19 | COVID-19 |
| TA | Live | T | Suspended: Tragedy | Tragedy |
| TU | Live | T | Suspended: Appeal Upheld | Appeal Upheld |
| TO | Live | T | Suspended |  |
| U | Live | U | Suspended |  |
| UR | Live | U | Suspended: Rain | Rain |
| US | Live | U | Suspended: Snow | Snow |
| UG | Live | U | Suspended: Wet Grounds | Wet Grounds |
| UV | Live | U | Suspended: Venue | Venue |
| UF | Live | U | Suspended: Fog | Fog |
| UC | Live | U | Suspended: Cold | Cold |
| UD | Live | U | Suspended: Air Quality | Air Quality |
| UB | Live | U | Suspended: Wind | Wind |
| UI | Live | U | Suspended: Inclement Weather | Inclement Weather |
| UP | Live | U | Suspended: Power | Power |
| UL | Live | U | Suspended: Lightning | Lightning |
| UE | Live | U | Suspended: Emergency | Emergency |
| U9 | Live | U | Suspended: COVID-19 | COVID-19 |
| UA | Live | U | Suspended: Tragedy | Tragedy |
| UU | Live | U | Suspended: Appeal Upheld | Appeal Upheld |
| UO | Live | U | Suspended |  |
| UZ | Live | U | Suspended: About to Resume | About to Resume |
| Q | Final | Q | Forfeit |  |
| QK | Final | Q | Forfeit: Delay | Delay |
| QX | Final | Q | Forfeit: Appear | Appear |
| QQ | Final | Q | Forfeit: Lineup | Lineup |
| QJ | Final | Q | Forfeit: Ejection | Ejection |
| QI | Final | Q | Forfeit: Ineligible | Ineligible |
| QN | Final | Q | Forfeit: Refusal | Refusal |
| QV | Final | Q | Forfeit: Unplayable | Unplayable |
| QR | Final | Q | Forfeit: Rule | Rule |
| QO | Final | Q | Forfeit |  |
| R | Final | R | Forfeit |  |
| RK | Final | R | Forfeit: Delay | Delay |
| RX | Final | R | Forfeit: Appear | Appear |
| RQ | Final | R | Forfeit: Lineup | Lineup |
| RJ | Final | R | Forfeit: Ejection | Ejection |
| RI | Final | R | Forfeit: Ineligible | Ineligible |
| RN | Final | R | Forfeit: Refusal | Refusal |
| RV | Final | R | Forfeit: Unplayable | Unplayable |
| RR | Final | R | Forfeit: Rule | Rule |
| RO | Final | R | Forfeit |  |
| X | Other | X | Unknown |  |
| W | Other | W | Writing |  |

### statTypes

| displayName |
|---|
| projected |
| projectedRos |
| yearByYear |
| yearByYearAdvanced |
| yearByYearPlayoffs |
| season |
| standard |
| advanced |
| career |
| careerRegularSeason |
| careerAdvanced |
| seasonAdvanced |
| careerStatSplits |
| careerPlayoffs |
| gameLog |
| playLog |
| pitchLog |
| metricLog |
| metricAverages |
| pitchArsenal |
| outsAboveAverage |
| expectedStatistics |
| sabermetrics |
| sprayChart |
| tracking |
| vsPlayer |
| vsPlayerTotal |
| vsPlayer5Y |
| vsTeam |
| vsTeam5Y |
| vsTeamTotal |
| lastXGames |
| byDateRange |
| byDateRangeAdvanced |
| byMonth |
| byMonthPlayoffs |
| byDayOfWeek |
| byDayOfWeekPlayoffs |
| homeAndAway |
| homeAndAwayPlayoffs |
| winLoss |
| winLossPlayoffs |
| rankings |
| rankingsByYear |
| statsSingleSeason |
| statsSingleSeasonAdvanced |
| hotColdZones |
| availableStats |
| opponentsFaced |
| gameTypeStats |
| firstYearStats |
| lastYearStats |
| statSplits |
| statSplitsAdvanced |
| atGameStart |
| vsOpponents |
| sabermetricsMultiTeam |
| projected_Zips |
| projected_ZipsRos |
| projected_Zips2YR |
| projected_Zips3YR |

### statGroups

| displayName |
|---|
| hitting |
| pitching |
| fielding |
| catching |
| running |
| game |
| team |
| streak |

### situationCodes

| code | description | appliesTo |
|---|---|---|
| h | Home Games | batting, pitching, fielding, team |
| a | Away Games | batting, pitching, fielding, team |
| d | Day Games | batting, pitching, fielding, team |
| n | Night Games | batting, pitching, fielding, team |
| g | On Grass | batting, pitching, fielding, team |
| t | On Turf | batting, pitching, fielding, team |
| 2 | February |  |
| 3 | March | batting, pitching, fielding, team |
| 4 | April | batting, pitching, fielding, team |
| 5 | May | batting, pitching, fielding, team |
| 6 | June | batting, pitching, fielding, team |
| 7 | July | batting, pitching, fielding, team |
| 8 | August | batting, pitching, fielding, team |
| 9 | September | batting, pitching, fielding, team |
| 10 | October | batting, pitching, fielding, team |
| 11 | November |  |
| 12 | December |  |
| 1 | January |  |
| h0 | Season To Date |  |
| h1 | First Half | team |
| h2 | Second Half | team |
| preas | Pre All-Star | batting, pitching, team |
| posas | Post All-Star | batting, pitching, team |
| d1 | Yesterday |  |
| d7 | Last 7 Days |  |
| d30 | Last 30 Days |  |
| dmo | On Mondays | batting, pitching, fielding, team |
| dtu | On Tuesdays | batting, pitching, fielding, team |
| dwe | On Wednesdays | batting, pitching, fielding, team |
| dth | On Thursdays | batting, pitching, fielding, team |
| dfr | On Fridays | batting, pitching, fielding, team |
| dsa | On Saturdays | batting, pitching, fielding, team |
| dsu | On Sundays | batting, pitching, fielding, team |
| vlg | vs. League |  |
| vdv | vs. Division |  |
| vt | vs. Team |  |
| val | vs. AL | batting, pitching, team |
| vnl | vs. NL | batting, pitching, team |
| int | Interleague | fielding, team |
| ven | By Venue |  |
| l | Batting Left | batting, team |
| r | Batting Right | batting, team |
| vl | vs Left | batting, pitching, team |
| vr | vs Right | batting, pitching, team |
| vls | vs Left Handed Starter | team |
| vrs | vs Right Handed Starter | team |
| vgo | vs. Ground Ball Pitcher |  |
| vao | vs. Fly Ball Pitcher |  |
| vb | vs. Batter | pitching, team |
| vp | vs. Pitcher |  |
| 1r | One Run | team |
| sah | Team is ahead | batting, pitching, team |
| sbh | Team is behind | batting, pitching, team |
| sti | Score is tied | batting, pitching, team |
| ex | Extra Innnings | team |
| l10 | Last 10 | team |
| twn | In games won by team | batting, pitching, team |
| tls | In games lost by team | batting, pitching, team |
| tti | In tie games |  |
| taw | In games following a win | batting, pitching, team |
| tal | In games following a loss | batting, pitching, team |
| tat | In games following a tie |  |
| b1 | Batting First | batting, team |
| b2 | Batting Second | batting, team |
| b3 | Batting Third | batting, team |
| b4 | Batting Fourth | batting, team |
| b5 | Batting Fifth | batting, team |
| b6 | Batting Sixth | batting, team |
| b7 | Batting Seventh | batting, team |
| b8 | Batting Eighth | batting, team |
| b9 | Batting Ninth | batting, team |
| lo | Leading Off Inning | batting, pitching, team |
| p1 | Pitcher | batting, team |
| p2 | Catcher | batting, team |
| p3 | First Base | batting, team |
| p4 | Second Base | batting, team |
| p5 | Third Base | batting, team |
| p6 | Shortstop | batting, team |
| p7 | Left Field | batting, team |
| p8 | Center Field | batting, team |
| p9 | Right Field | batting, team |
| pO | Outfield |  |
| sp | Starter | pitching, team |
| rp | Reliever | pitching, team |
| pD | Designated Hitter | batting, team |
| pH | Pinch Hitter | batting, team |
| pR | Pinch Runner | batting, team |
| pX | Undefined (e.g. PH bats twice in an inning) | batting, team |
| dr1 | One Day of Rest | pitching, team |
| dr2 | Two Days of Rest | pitching, team |
| dr3 | Three Days of Rest | pitching, team |
| dr4 | Four Days of Rest | pitching, team |
| dr5 | Five Plus Days of Rest | pitching, team |
| fip | First Inning Pitched | pitching, team |
| fba | First Batter (RP Only) | pitching, team |
| i01 | First Inning | batting, pitching, team |
| i02 | Second Inning | batting, pitching, team |
| i03 | Third Inning | batting, pitching, team |
| i04 | Fourth Inning | batting, pitching, team |
| i05 | Fifth Inning | batting, pitching, team |
| i06 | Sixth Inning | batting, pitching, team |
| i07 | Seventh Inning | batting, pitching, team |
| i08 | Eighth Inning | batting, pitching, team |
| i09 | Ninth Inning | batting, pitching, team |
| ix | Extra Innings | batting, pitching, team |
| ig01 | Innings One to Six | batting, pitching, team |
| ig07 | Seventh or Later | batting, pitching, team |
| ig08 | Eighth or Later | batting, pitching, team |
| ig09 | Ninth or Later | batting, pitching, team |
| pi000 | First 75 Pitches | pitching, team |
| pi760 | Pitches 76 and Later | pitching, team |
| pi100 | First 100 Pitches | pitching, team |
| pi101 | Pitches 101 and Later | pitching, team |
| pi001 | Pitches 1-15 | pitching, team |
| pi016 | Pitches 16-30 | pitching, team |
| pi031 | Pitches 31-45 | pitching, team |
| pi046 | Pitches 46-60 | pitching, team |
| pi061 | Pitches 61-75 | pitching, team |
| pi076 | Pitches 76-90 | pitching, team |
| pi091 | Pitches 91-105 | pitching, team |
| pi106 | Pitches 106-120 | pitching, team |
| pi121 | Pitches 121 or Later | pitching, team |
| e | Empty (Not Leadoff) | batting, pitching, team |
| r0 | Bases Empty | batting, pitching, team |
| r123 | Bases Loaded | batting, pitching, team |
| r1 | Runner at 1st | batting, pitching, team |
| r12 | Runners at 1st & 2nd | batting, pitching, team |
| r13 | Runners at 1st & 3rd | batting, pitching, team |
| r2 | Runner at 2nd | batting, pitching, team |
| r23 | Runners at 2nd & 3rd | batting, pitching, team |
| r3 | Runner at 3rd | batting, pitching, team |
| ron | Runners On | batting, pitching, team |
| ron2 | Runners On - 2 Outs | batting, pitching, team |
| risp | Scoring Position | batting, pitching, team |
| risp2 | Scoring Position - 2 Outs | batting, pitching, team |
| r3l2 | 3rd, Less than 2 Outs | batting, pitching, team |
| o0 | No Outs | batting, pitching, team |
| o1 | One Out | batting, pitching, team |
| o2 | Two Outs | batting, pitching, team |
| lc | Late / Close | batting, pitching, team |
| fp | First Pitch | batting, pitching, team |
| ac | Ahead in Count | batting, pitching, team |
| bc | Behind in Count | batting, pitching, team |
| ec | Even Count | batting, pitching, team |
| 2s | Two Strikes | batting, pitching, team |
| fc | Full Count | batting, pitching, team |
| uc | Unknown or no Count | batting, pitching, team |
| c00 | 0-0 Count | batting, pitching, team |
| c01 | 0-1 Count | batting, pitching, team |
| c02 | 0-2 Count | batting, pitching, team |
| c10 | 1-0 Count | batting, pitching, team |
| c11 | 1-1 Count | batting, pitching, team |
| c12 | 1-2 Count | batting, pitching, team |
| c20 | 2-0 Count | batting, pitching, team |
| c21 | 2-1 Count | batting, pitching, team |
| c22 | 2-2 Count | batting, pitching, team |
| c30 | 3-0 Count | batting, pitching, team |
| c31 | 3-1 Count | batting, pitching, team |
| c32 | 3-2 Count | batting, pitching, team |
| hh1 | Home Games - first half |  |
| ah1 | Away Games - first half |  |
| dh1 | Day Games - first half |  |
| nh1 | Night Games - first half |  |
| gh1 | On Grass - first half |  |
| th1 | On Turf - first half |  |
| 3h1 | March - first half |  |
| 4h1 | April - first half |  |
| 5h1 | May - first half |  |
| 6h1 | June - first half |  |
| 7h1 | July - first half |  |
| 8h1 | August - first half |  |
| 9h1 | September - first half |  |
| 10h1 | October - first half |  |
| 11h1 | November - first half |  |
| 12h1 | December - first half |  |
| 1h1 | January - first half |  |
| 2h1 | February - first half |  |
| vlgh1 | vs. League - first half |  |
| vdvh1 | vs. Division - first half |  |
| vth1 | vs. Team - first half |  |
| 1rh1 | One Run - first half |  |
| exh1 | Extra Innnings - first half |  |
| l10h1 | Last 10 - first half |  |
| vlsh1 | vs Left Handed Starter - first half |  |
| vrsh1 | vs Right Handed Starter - first half |  |
| twnh1 | In games won by team - first half |  |
| tlsh1 | In games lost by team - first half |  |
| ttih1 | In tie games - first half |  |
| tawh1 | In games following a win - first half |  |
| talh1 | In games following a loss - first half |  |
| tath1 | In games following a tie - first half |  |
| hh2 | Home Games - second half |  |
| ah2 | Away Games - second half |  |
| dh2 | Day Games - second half |  |
| nh2 | Night Games - second half |  |
| gh2 | On Grass - second half |  |
| th2 | On Turf - second half |  |
| 3h2 | March - second half |  |
| 4h2 | April - second half |  |
| 5h2 | May - second half |  |
| 6h2 | June - second half |  |
| 7h2 | July - second half |  |
| 8h2 | August - second half |  |
| 9h2 | September - second half |  |
| 10h2 | October - second half |  |
| 11h2 | November - second half |  |
| 12h2 | December - second half |  |
| 1h2 | January - second half |  |
| 2h2 | February - second half |  |
| vlgh2 | vs. League - second half |  |
| vdvh2 | vs. Division - second half |  |
| vth2 | vs. Team - second half |  |
| 1rh2 | One Run - second half |  |
| exh2 | Extra Innnings - second half |  |
| l10h2 | Last 10 - first half |  |
| vlsh2 | vs Left Handed Starter - first half |  |
| vrsh2 | vs Right Handed Starter - first half |  |
| twnh2 | In games won by team - second half |  |
| tlsh2 | In games lost by team - second half |  |
| ttih2 | In tie games - second half |  |
| tawh2 | In games following a win - second half |  |
| talh2 | In games following a loss - second half |  |
| tath2 | In games following a tie - second half |  |
| pfa | Fastball |  |
| pff | Four-seam FB |  |
| pft | Two-seam FB |  |
| pfc | Cutter |  |
| psi | Sinker |  |
| pfs | Splitter |  |
| pfo | Forkball |  |
| psl | Slider |  |
| pcu | Curveball |  |
| pkc | Knuckle Curve |  |
| psc | Screwball |  |
| pgy | Gyroball |  |
| pch | Changeup |  |
| pkn | Knuckleball |  |
| pep | Eephus Pitch |  |
| zn01 | Pitches in Zone 1 |  |
| zn02 | Pitches in Zone 2 |  |
| zn03 | Pitches in Zone 3 |  |
| zn04 | Pitches in Zone 4 |  |
| zn05 | Pitches in Zone 5 |  |
| zn06 | Pitches in Zone 6 |  |
| zn07 | Pitches in Zone 7 |  |
| zn08 | Pitches in Zone 8 |  |
| zn09 | Pitches in Zone 9 |  |
| zn11 | Pitches in Zone 11 |  |
| zn12 | Pitches in Zone 12 |  |
| zn13 | Pitches in Zone 13 |  |
| zn14 | Pitches in Zone 14 |  |
| pfa01 | Fastball Zone 1 |  |
| pfa02 | Fastball Zone 2 |  |
| pfa03 | Fastball Zone 3 |  |
| pfa04 | Fastball Zone 4 |  |
| pfa05 | Fastball Zone 5 |  |
| pfa06 | Fastball Zone 6 |  |
| pfa07 | Fastball Zone 7 |  |
| pfa08 | Fastball Zone 8 |  |
| pfa09 | Fastball Zone 9 |  |
| pfa11 | Fastball Zone 11 |  |
| pfa12 | Fastball Zone 12 |  |
| pfa13 | Fastball Zone 13 |  |
| pfa14 | Fastball Zone 14 |  |
| pft01 | Two-seam FB Zone 1 |  |
| pft02 | Two-seam FB Zone 2 |  |
| pft03 | Two-seam FB Zone 3 |  |
| pft04 | Two-seam FB Zone 4 |  |
| pft05 | Two-seam FB Zone 5 |  |
| pft06 | Two-seam FB Zone 6 |  |
| pft07 | Two-seam FB Zone 7 |  |
| pft08 | Two-seam FB Zone 8 |  |
| pft09 | Two-seam FB Zone 9 |  |
| pft11 | Two-seam FB Zone 11 |  |
| pft12 | Two-seam FB Zone 12 |  |
| pft13 | Two-seam FB Zone 13 |  |
| pft14 | Two-seam FB Zone 14 |  |
| pff01 | Four-seam Fastball Zone 1 |  |
| pff02 | Four-seam Fastball Zone 2 |  |
| pff03 | Four-seam Fastball Zone 3 |  |
| pff04 | Four-seam Fastball Zone 4 |  |
| pff05 | Four-seam Fastball Zone 5 |  |
| pff06 | Four-seam Fastball Zone 6 |  |
| pff07 | Four-seam Fastball Zone 7 |  |
| pff08 | Four-seam Fastball Zone 8 |  |
| pff09 | Four-seam Fastball Zone 9 |  |
| pff11 | Four-seam Fastball Zone 11 |  |
| pff12 | Four-seam Fastball Zone 12 |  |
| pff13 | Four-seam Fastball Zone 13 |  |
| pff14 | Four-seam Fastball Zone 14 |  |
| pfc01 | Cutter Zone 1 |  |
| pfc02 | Cutter Zone 2 |  |
| pfc03 | Cutter Zone 3 |  |
| pfc04 | Cutter Zone 4 |  |
| pfc05 | Cutter Zone 5 |  |
| pfc06 | Cutter Zone 6 |  |
| pfc07 | Cutter Zone 7 |  |
| pfc08 | Cutter Zone 8 |  |
| pfc09 | Cutter Zone 9 |  |
| pfc11 | Cutter Zone 11 |  |
| pfc12 | Cutter Zone 12 |  |
| pfc13 | Cutter Zone 13 |  |
| pfc14 | Cutter Zone 14 |  |
| pfs01 | Splitter Zone 1 |  |
| pfs02 | Splitter Zone 2 |  |
| pfs03 | Splitter Zone 3 |  |
| pfs04 | Splitter Zone 4 |  |
| pfs05 | Splitter Zone 5 |  |
| pfs06 | Splitter Zone 6 |  |
| pfs07 | Splitter Zone 7 |  |
| pfs08 | Splitter Zone 8 |  |
| pfs09 | Splitter Zone 9 |  |
| pfs11 | Splitter Zone 11 |  |
| pfs12 | Splitter Zone 12 |  |
| pfs13 | Splitter Zone 13 |  |
| pfs14 | Splitter Zone 14 |  |
| pgy01 | Gyroball Zone 1 |  |
| pgy02 | Gyroball Zone 2 |  |
| pgy03 | Gyroball Zone 3 |  |
| pgy04 | Gyroball Zone 4 |  |
| pgy05 | Gyroball Zone 5 |  |
| pgy06 | Gyroball Zone 6 |  |
| pgy07 | Gyroball Zone 7 |  |
| pgy08 | Gyroball Zone 8 |  |
| pgy09 | Gyroball Zone 9 |  |
| pgy11 | Gyroball Zone 11 |  |
| pgy12 | Gyroball Zone 12 |  |
| pgy13 | Gyroball Zone 13 |  |
| pgy14 | Gyroball Zone 14 |  |
| pch01 | Changeup Zone 1 |  |
| pch02 | Changeup Zone 2 |  |
| pch03 | Changeup Zone 3 |  |
| pch04 | Changeup Zone 4 |  |
| pch05 | Changeup Zone 5 |  |
| pch06 | Changeup Zone 6 |  |
| pch07 | Changeup Zone 7 |  |
| pch08 | Changeup Zone 8 |  |
| pch09 | Changeup Zone 9 |  |
| pch11 | Changeup Zone 11 |  |
| pch12 | Changeup Zone 12 |  |
| pch13 | Changeup Zone 13 |  |
| pch14 | Changeup Zone 14 |  |
| pfo01 | Forkball Zone 1 |  |
| pfo02 | Forkball Zone 2 |  |
| pfo03 | Forkball Zone 3 |  |
| pfo04 | Forkball Zone 4 |  |
| pfo05 | Forkball Zone 5 |  |
| pfo06 | Forkball Zone 6 |  |
| pfo07 | Forkball Zone 7 |  |
| pfo08 | Forkball Zone 8 |  |
| pfo09 | Forkball Zone 9 |  |
| pfo11 | Forkball Zone 11 |  |
| pfo12 | Forkball Zone 12 |  |
| pfo13 | Forkball Zone 13 |  |
| pfo14 | Forkball Zone 14 |  |
| psi01 | Sinker Zone 1 |  |
| psi02 | Sinker Zone 2 |  |
| psi03 | Sinker Zone 3 |  |
| psi04 | Sinker Zone 4 |  |
| psi05 | Sinker Zone 5 |  |
| psi06 | Sinker Zone 6 |  |
| psi07 | Sinker Zone 7 |  |
| psi08 | Sinker Zone 8 |  |
| psi09 | Sinker Zone 9 |  |
| psi11 | Sinker Zone 11 |  |
| psi12 | Sinker Zone 12 |  |
| psi13 | Sinker Zone 13 |  |
| psi14 | Sinker Zone 14 |  |
| psl01 | Slider Zone 1 |  |
| psl02 | Slider Zone 2 |  |
| psl03 | Slider Zone 3 |  |
| psl04 | Slider Zone 4 |  |
| psl05 | Slider Zone 5 |  |
| psl06 | Slider Zone 6 |  |
| psl07 | Slider Zone 7 |  |
| psl08 | Slider Zone 8 |  |
| psl09 | Slider Zone 9 |  |
| psl11 | Slider Zone 11 |  |
| psl12 | Slider Zone 12 |  |
| psl13 | Slider Zone 13 |  |
| psl14 | Slider Zone 14 |  |
| pcu01 | Curveball Zone 1 |  |
| pcu02 | Curveball Zone 2 |  |
| pcu03 | Curveball Zone 3 |  |
| pcu04 | Curveball Zone 4 |  |
| pcu05 | Curveball Zone 5 |  |
| pcu06 | Curveball Zone 6 |  |
| pcu07 | Curveball Zone 7 |  |
| pcu08 | Curveball Zone 8 |  |
| pcu09 | Curveball Zone 9 |  |
| pcu11 | Curveball Zone 11 |  |
| pcu12 | Curveball Zone 12 |  |
| pcu13 | Curveball Zone 13 |  |
| pcu14 | Curveball Zone 14 |  |
| pkc01 | Knuckle Curve Zone 1 |  |
| pkc02 | Knuckle Curve Zone 2 |  |
| pkc03 | Knuckle Curve Zone 3 |  |
| pkc04 | Knuckle Curve Zone 4 |  |
| pkc05 | Knuckle Curve Zone 5 |  |
| pkc06 | Knuckle Curve Zone 6 |  |
| pkc07 | Knuckle Curve Zone 7 |  |
| pkc08 | Knuckle Curve Zone 8 |  |
| pkc09 | Knuckle Curve Zone 9 |  |
| pkc11 | Knuckle Curve Zone 11 |  |
| pkc12 | Knuckle Curve Zone 12 |  |
| pkc13 | Knuckle Curve Zone 13 |  |
| pkc14 | Knuckle Curve Zone 14 |  |
| pkn01 | Knuckleball Zone 1 |  |
| pkn02 | Knuckleball Zone 2 |  |
| pkn03 | Knuckleball Zone 3 |  |
| pkn04 | Knuckleball Zone 4 |  |
| pkn05 | Knuckleball Zone 5 |  |
| pkn06 | Knuckleball Zone 6 |  |
| pkn07 | Knuckleball Zone 7 |  |
| pkn08 | Knuckleball Zone 8 |  |
| pkn09 | Knuckleball Zone 9 |  |
| pkn11 | Knuckleball Zone 11 |  |
| pkn12 | Knuckleball Zone 12 |  |
| pkn13 | Knuckleball Zone 13 |  |
| pkn14 | Knuckleball Zone 14 |  |
| psc01 | Screwball Zone 1 |  |
| psc02 | Screwball Zone 2 |  |
| psc03 | Screwball Zone 3 |  |
| psc04 | Screwball Zone 4 |  |
| psc05 | Screwball Zone 5 |  |
| psc06 | Screwball Zone 6 |  |
| psc07 | Screwball Zone 7 |  |
| psc08 | Screwball Zone 8 |  |
| psc09 | Screwball Zone 9 |  |
| psc11 | Screwball Zone 11 |  |
| psc12 | Screwball Zone 12 |  |
| psc13 | Screwball Zone 13 |  |
| psc14 | Screwball Zone 14 |  |
| pep01 | Eephus Pitch Zone 1 |  |
| pep02 | Eephus Pitch Zone 2 |  |
| pep03 | Eephus Pitch Zone 3 |  |
| pep04 | Eephus Pitch Zone 4 |  |
| pep05 | Eephus Pitch Zone 5 |  |
| pep06 | Eephus Pitch Zone 6 |  |
| pep07 | Eephus Pitch Zone 7 |  |
| pep08 | Eephus Pitch Zone 8 |  |
| pep09 | Eephus Pitch Zone 9 |  |
| pep11 | Eephus Pitch Zone 11 |  |
| pep12 | Eephus Pitch Zone 12 |  |
| pep13 | Eephus Pitch Zone 13 |  |
| pep14 | Eephus Pitch Zone 14 |  |
| o001 | No Outs Zone 1 |  |
| o002 | No Outs Zone 2 |  |
| o003 | No Outs Zone 3 |  |
| o004 | No Outs Zone 4 |  |
| o005 | No Outs Zone 5 |  |
| o006 | No Outs Zone 6 |  |
| o007 | No Outs Zone 7 |  |
| o008 | No Outs Zone 8 |  |
| o009 | No Outs Zone 9 |  |
| o011 | No Outs Zone 11 |  |
| o012 | No Outs Zone 12 |  |
| o013 | No Outs Zone 13 |  |
| o014 | No Outs Zone 14 |  |
| o101 | One Out Zone 1 |  |
| o102 | One Out Zone 2 |  |
| o103 | One Out Zone 3 |  |
| o104 | One Out Zone 4 |  |
| o105 | One Out Zone 5 |  |
| o106 | One Out Zone 6 |  |
| o107 | One Out Zone 7 |  |
| o108 | One Out Zone 8 |  |
| o109 | One Out Zone 9 |  |
| o111 | One Out Zone 11 |  |
| o112 | One Out Zone 12 |  |
| o113 | One Out Zone 13 |  |
| o114 | One Out Zone 14 |  |
| o201 | Two Outs Zone 1 |  |
| o202 | Two Outs Zone 2 |  |
| o203 | Two Outs Zone 3 |  |
| o204 | Two Outs Zone 4 |  |
| o205 | Two Outs Zone 5 |  |
| o206 | Two Outs Zone 6 |  |
| o207 | Two Outs Zone 7 |  |
| o208 | Two Outs Zone 8 |  |
| o209 | Two Outs Zone 9 |  |
| o211 | Two Outs Zone 11 |  |
| o212 | Two Outs Zone 12 |  |
| o213 | Two Outs Zone 13 |  |
| o214 | Two Outs Zone 14 |  |
| ac01 | Ahead in Count Zone 1 |  |
| ac02 | Ahead in Count Zone 2 |  |
| ac03 | Ahead in Count Zone 3 |  |
| ac04 | Ahead in Count Zone 4 |  |
| ac05 | Ahead in Count Zone 5 |  |
| ac06 | Ahead in Count Zone 6 |  |
| ac07 | Ahead in Count Zone 7 |  |
| ac08 | Ahead in Count Zone 8 |  |
| ac09 | Ahead in Count Zone 9 |  |
| ac11 | Ahead in Count Zone 11 |  |
| ac12 | Ahead in Count Zone 12 |  |
| ac13 | Ahead in Count Zone 13 |  |
| ac14 | Ahead in Count Zone 14 |  |
| bc01 | Behind in Count Zone 1 |  |
| bc02 | Behind in Count Zone 2 |  |
| bc03 | Behind in Count Zone 3 |  |
| bc04 | Behind in Count Zone 4 |  |
| bc05 | Behind in Count Zone 5 |  |
| bc06 | Behind in Count Zone 6 |  |
| bc07 | Behind in Count Zone 7 |  |
| bc08 | Behind in Count Zone 8 |  |
| bc09 | Behind in Count Zone 9 |  |
| bc11 | Behind in Count Zone 11 |  |
| bc12 | Behind in Count Zone 12 |  |
| bc13 | Behind in Count Zone 13 |  |
| bc14 | Behind in Count Zone 14 |  |
| ec01 | Even Count Zone 1 |  |
| ec02 | Even Count Zone 2 |  |
| ec03 | Even Count Zone 3 |  |
| ec04 | Even Count Zone 4 |  |
| ec05 | Even Count Zone 5 |  |
| ec06 | Even Count Zone 6 |  |
| ec07 | Even Count Zone 7 |  |
| ec08 | Even Count Zone 8 |  |
| ec09 | Even Count Zone 9 |  |
| ec11 | Even Count Zone 11 |  |
| ec12 | Even Count Zone 12 |  |
| ec13 | Even Count Zone 13 |  |
| ec14 | Even Count Zone 14 |  |
| r001 | Bases Empty Zone 1 |  |
| r002 | Bases Empty Zone 2 |  |
| r003 | Bases Empty Zone 3 |  |
| r004 | Bases Empty Zone 4 |  |
| r005 | Bases Empty Zone 5 |  |
| r006 | Bases Empty Zone 6 |  |
| r007 | Bases Empty Zone 7 |  |
| r008 | Bases Empty Zone 8 |  |
| r009 | Bases Empty Zone 9 |  |
| r011 | Bases Empty Zone 11 |  |
| r012 | Bases Empty Zone 12 |  |
| r013 | Bases Empty Zone 13 |  |
| r014 | Bases Empty Zone 14 |  |
| rbl01 | Bases Loaded Zone 1 |  |
| rbl02 | Bases Loaded Zone 2 |  |
| rbl03 | Bases Loaded Zone 3 |  |
| rbl04 | Bases Loaded Zone 4 |  |
| rbl05 | Bases Loaded Zone 5 |  |
| rbl06 | Bases Loaded Zone 6 |  |
| rbl07 | Bases Loaded Zone 7 |  |
| rbl08 | Bases Loaded Zone 8 |  |
| rbl09 | Bases Loaded Zone 9 |  |
| rbl11 | Bases Loaded Zone 11 |  |
| rbl12 | Bases Loaded Zone 12 |  |
| rbl13 | Bases Loaded Zone 13 |  |
| rbl14 | Bases Loaded Zone 14 |  |
| ron01 | Runners On Zone 1 |  |
| ron02 | Runners On Zone 2 |  |
| ron03 | Runners On Zone 3 |  |
| ron04 | Runners On Zone 4 |  |
| ron05 | Runners On Zone 5 |  |
| ron06 | Runners On Zone 6 |  |
| ron07 | Runners On Zone 7 |  |
| ron08 | Runners On Zone 8 |  |
| ron09 | Runners On Zone 9 |  |
| ron11 | Runners On Zone 11 |  |
| ron12 | Runners On Zone 12 |  |
| ron13 | Runners On Zone 13 |  |
| ron14 | Runners On Zone 14 |  |
| rsp01 | Scoring Position Zone 1 |  |
| rsp02 | Scoring Position Zone 2 |  |
| rsp03 | Scoring Position Zone 3 |  |
| rsp04 | Scoring Position Zone 4 |  |
| rsp05 | Scoring Position Zone 5 |  |
| rsp06 | Scoring Position Zone 6 |  |
| rsp07 | Scoring Position Zone 7 |  |
| rsp08 | Scoring Position Zone 8 |  |
| rsp09 | Scoring Position Zone 9 |  |
| rsp11 | Scoring Position Zone 11 |  |
| rsp12 | Scoring Position Zone 12 |  |
| rsp13 | Scoring Position Zone 13 |  |
| rsp14 | Scoring Position Zone 14 |  |
| vl01 | vs Left Zone 1 |  |
| vl02 | vs Left Zone 2 |  |
| vl03 | vs Left Zone 3 |  |
| vl04 | vs Left Zone 4 |  |
| vl05 | vs Left Zone 5 |  |
| vl06 | vs Left Zone 6 |  |
| vl07 | vs Left Zone 7 |  |
| vl08 | vs Left Zone 8 |  |
| vl09 | vs Left Zone 9 |  |
| vl11 | vs Left Zone 11 |  |
| vl12 | vs Left Zone 12 |  |
| vl13 | vs Left Zone 13 |  |
| vl14 | vs Left Zone 14 |  |
| vr01 | vs Right Zone 1 |  |
| vr02 | vs Right Zone 2 |  |
| vr03 | vs Right Zone 3 |  |
| vr04 | vs Right Zone 4 |  |
| vr05 | vs Right Zone 5 |  |
| vr06 | vs Right Zone 6 |  |
| vr07 | vs Right Zone 7 |  |
| vr08 | vs Right Zone 8 |  |
| vr09 | vs Right Zone 9 |  |
| vr11 | vs Right Zone 11 |  |
| vr12 | vs Right Zone 12 |  |
| vr13 | vs Right Zone 13 |  |
| vr14 | vs Right Zone 14 |  |

### standingsTypes

| name | description |
|---|---|
| regularSeason | Regular Season Standings |
| wildCard | Wild card standings |
| divisionLeaders | Division Leader standings |
| wildCardWithLeaders | Wild card standings with Division Leaders |
| firstHalf | First half standings. Only valid for leagues with a split season. |
| secondHalf | Second half standings. Only valid for leagues with a split season. |
| springTraining | Spring Training Standings |
| postseason | Postseason Standings |
| byDivision | Standings by Division |
| byConference | Standings by Conference |
| byLeague | Standings by League |
| byOrganization | Standing by Organization |
| currentHalf | Current Half Standings. Returns standings in the current half for split season leagues and overall standings for full season leagues. |

### rosterTypes

| parameter | description |
|---|---|
| 40Man | 40 man roster for a team |
| fullSeason | Full roster including active and inactive players for a season |
| fullRoster | Full roster including active and inactive players |
| nonRosterInvitees | Non-Roster Invitees |
| active | Active roster for a team |
| allTime | All Time roster for a team |
| depthChart | Depth chart for a team |
| gameday | Roster for day of game |
| coach | Coach roster for a team |

### leagueLeaderTypes

| displayName |
|---|
| assists |
| shutouts |
| homeRuns |
| sacrificeBunts |
| sacrificeFlies |
| runs |
| groundoutToFlyoutRatio |
| stolenBases |
| battingAverage |
| groundOuts |
| numberOfPitches |
| onBasePercentage |
| caughtStealing |
| groundIntoDoublePlays |
| totalBases |
| earnedRunAverage |
| fieldingPercentage |
| walksAndHitsPerInningPitched |
| flyouts |
| hitByPitches |
| gamesPlayed |
| walks |
| sluggingPercentage |
| onBasePlusSlugging |
| runsBattedIn |
| triples |
| extraBaseHits |
| hits |
| atBats |
| strikeouts |
| doubles |
| totalPlateAppearances |
| intentionalWalks |
| wins |
| losses |
| saves |
| wildPitch |
| airOuts |
| balk |
| blownSaves |
| catcherEarnedRunAverage |
| catchersInterference |
| chances |
| completeGames |
| doublePlays |
| earnedRun |
| errors |
| gamesFinished |
| gamesStarted |
| hitBatsman |
| hitsPer9Inn |
| holds |
| innings |
| inningsPitched |
| outfieldAssists |
| passedBalls |
| pickoffs |
| pitchesPerInning |
| putOuts |
| rangeFactorPerGame |
| rangeFactorPer9Inn |
| saveOpportunities |
| stolenBasePercentage |
| strikeoutsPer9Inn |
| strikeoutWalkRatio |
| throwingErrors |
| totalBattersFaced |
| triplePlays |
| walksPer9Inn |
| winPercentage |

### baseballStats

| name | label | lookupParam | statGroups | isCounting |
|---|---|---|---|---|
| airOuts | Airouts | ao | pitching | yes |
| assists | Assist | a | fielding, catching | yes |
| atBats |  | ab | hitting, catching | yes |
| atBatsPerHomeRun |  |  | hitting | no |
| balk | Balk | bk | pitching | yes |
| battingAverage |  | avg | hitting, pitching, catching | no |
| babip |  | babip | hitting, pitching | no |
| qualityStarts |  | qs | pitching | yes |
| bequeathedRunners |  | bq | pitching | yes |
| bequeathedRunnersScored |  | bqs | pitching | yes |
| blownSaves |  | bs | pitching | yes |
| catcherEarnedRunAverage |  | cera | fielding | no |
| catchersInterference | Catcher's Interference | ci | fielding, catching | yes |
| caughtStealing | CS | cs | hitting, pitching, fielding, catching | yes |
| chances | Chances | tc | fielding, catching | yes |
| completeGames | Complete Game | cg | pitching | yes |
| doublePlays | DP | dp | fielding, catching | yes |
| doubles | 2B | d | hitting, pitching | yes |
| earnedRun |  | er | pitching, catching | yes |
| earnedRunAverage |  | era | pitching, catching | no |
| errors | E | e | fielding, catching | yes |
| exitVelocity |  | exitVelo | hitting, pitching | no |
| extraBaseHits |  | xbh | hitting | yes |
| fieldingPercentage |  | fpct | fielding, catching | no |
| flyouts | Flyouts | ao | hitting | yes |
| gamesFinished |  | gf | pitching | yes |
| gamesPlayed |  | g | hitting, pitching, fielding, catching, game | yes |
| gamesStarted |  | gs | pitching, fielding, game | yes |
| groundIntoDoublePlays | GIDP | gidp | hitting, pitching | yes |
| groundIntoDoublePlayOpportunities |  | gidp_opp | hitting, pitching | yes |
| groundIntoTriplePlays | GITP | gitp | hitting, pitching | yes |
| groundOuts | Groundouts | go | hitting, pitching | yes |
| groundoutToFlyoutRatio | Groundouts-flyouts | go_ao | hitting, pitching | no |
| hits |  | h | hitting, pitching, catching | yes |
| hitsRisp |  | hits_risp | pitching, hitting | yes |
| hitBatsman |  | hb | pitching, catching | yes |
| hitByPitches | HBP | hbp | hitting | yes |
| hitsPer9Inn |  | h_9 | pitching, catching | no |
| holds | Hold | hld | pitching | yes |
| homeRuns | HR | hr | hitting, pitching, catching | yes |
| homeRunsPerPlateAppearance |  |  | hitting, pitching | no |
| inheritedRunner | Inherited runners | ir | pitching | yes |
| inheritedRunnerScored | Scored | irs | pitching | yes |
| innings | Innings | inn | fielding, catching, game | yes |
| outsPitched | Outs Pitched | p_out | pitching | yes |
| inningsPitched | Innings Pitched | ip | pitching | yes |
| intentionalWalks | IBB | ibb | hitting, pitching, catching | yes |
| iso |  |  | hitting, pitching | no |
| leftOnBase |  | lob | hitting | yes |
| leftOnBaseRisp |  | lob_risp | hitting | yes |
| losses |  | l | pitching | yes |
| numberOfStrikes | Strikes | s | pitching | yes |
| numberOfBalls | Balls | b | pitching | yes |
| numberOfPitches | Pitches | np | hitting, pitching | yes |
| onBasePercentage |  | obp | hitting, pitching, catching | no |
| onBasePlusSlugging |  | ops | hitting, pitching | no |
| outfieldAssists | Outfield assists | ofa | fielding | yes |
| UZR | UZR | uzr | fielding | no |
| passedBalls | PB | pb | fielding, catching | yes |
| pickoffs | PO | po | hitting, pitching, catching | yes |
| pitchesPerInning |  | p_ip | pitching | no |
| pitchesPerPlateAppearance |  |  | hitting, pitching | no |
| putOuts | Put Outs | po | fielding | yes |
| rangeFactorPerGame | Range Factor Per Game | rf | fielding, catching | no |
| rangeFactorPer9Inn | Range Factor Per 9 Innings | rf_9 | fielding | no |
| reachedOnError |  | roe | hitting | yes |
| runs |  | r | hitting, pitching, catching | yes |
| runsBattedIn | RBI | rbi | hitting | yes |
| sacrificeBunts | SAC | sac | hitting, catching | yes |
| sacrificeFlies | SF | sf | hitting, catching | yes |
| saves |  | sv | pitching | yes |
| saveOpportunities |  | svo | pitching | yes |
| shutouts |  | sho | pitching | yes |
| sluggingPercentage |  | slg | hitting, pitching, catching | no |
| stolenBases | SB | sb | hitting, pitching, fielding, catching | yes |
| stolenBasePercentage | Stolen Base Percentage | sbpct | hitting, pitching, fielding, catching | no |
| strikeouts |  | so | hitting, pitching, catching | yes |
| strikeoutsPer9Inn |  | k_9 | pitching, catching | no |
| strikeoutsPerPlateAppearance |  |  | hitting, pitching | no |
| strikeoutWalkRatio |  | k_bb | pitching, catching | no |
| throwingErrors | Throwing Errors | throwing_e | fielding | yes |
| totalBases | TB | tb | hitting, pitching, catching | yes |
| totalBattersFaced | Batters faced | tbf | pitching, catching | yes |
| totalPlateAppearances |  | tpa | hitting | yes |
| triplePlays | TP | tp | fielding, catching | yes |
| triples | 3B | t | hitting, pitching | yes |
| walksPerStrikeout |  |  | hitting, pitching | no |
| walksPerPlateAppearance |  |  | hitting, pitching | no |
| walksAndHitsPerInningPitched |  | whip | pitching, catching | no |
| walks |  | bb | hitting, pitching, catching | yes |
| walksPer9Inn |  | bb_9 | pitching, catching | no |
| walkoffs |  | wo | hitting | yes |
| wildPitch | WP | wp | pitching, fielding, catching | yes |
| wins |  | w | pitching | yes |
| winPercentage |  | wpct | pitching | no |
| attendance |  | attendance | game | yes |
| duration |  | duration | game | yes |
| winStreak |  | win_streak | game | yes |
| lossStreak |  | loss_streak | game | yes |
| woba |  |  | hitting, pitching | no |
| xWoba |  |  | hitting, pitching | no |
| xWobacon |  |  | hitting, pitching | no |
| xAvg |  |  | hitting, pitching | no |
| xSlg |  |  | hitting, pitching | no |
| launchAngle |  | launchAngle | hitting, pitching | no |
| homeRunDistance |  | homeRunDistance | hitting, pitching | no |
| hitDistance |  | hitDistance | hitting, pitching | no |
| hangTime |  | hangTime | hitting | no |
| maxHeight |  | maxHeight | hitting | no |
| hitProbability |  | hitProbability | hitting | no |
| catchProbability |  | catchProbability | hitting, fielding | no |
| barrels |  | barrels | hitting, pitching | no |
| hardHits |  | hardHits | hitting, pitching | no |
| chase |  | chase | hitting, pitching | no |
| pitchOutsideZone |  | pitchOutsideZone | hitting, pitching | no |
| releaseSpeed |  | releaseSpeed | pitching | no |
| releaseSpinRate |  | releaseSpinRate | pitching | no |
| releaseExtension |  | releaseExtension | pitching | no |
| horizontalBreak |  | horizontalBreak | hitting, pitching | no |
| armStrength |  | armStrength | fielding | no |
| distanceCovered |  | distanceCovered | fielding | no |
| exchange |  | exchange | fielding | no |
| fielderBurstDistance |  | fielderBurstDistance | fielding | no |
| fielderJumpDistance |  | fielderJumpDistance | fielding | no |
| fielderReactionDistance |  | fielderReactionDistance | fielding | no |
| firstStep |  | firstStep | fielding, running | no |
| firstStepEfficiency |  | firstStepEfficiency | fielding | no |
| popTime1b |  | popTime1b | fielding | no |
| popTime2b |  | popTime2b | fielding | no |
| popTime3b |  | popTime3b | fielding | no |
| routeEfficiency |  | routeEfficiency | fielding | no |
| sprintSpeed |  | sprintSpeed | fielding, running | no |
| throwingAccuracy |  | throwingAccuracy | fielding | no |
| throwDistance |  | throwDistance | fielding | no |
| throwDistanceWithBounces |  | throwDistanceWithBounces | fielding | no |
| acceleration |  | acceleration | running | no |
| burst |  | burst | running | no |
| firstToHome |  | firstToHome | running | no |
| firstToSecond |  | firstToSecond | running | no |
| firstToThird |  | firstToThird | running | no |
| homeToHome |  | homeToHome | running, hitting | no |
| homeToFirst |  | homeToFirst | running, hitting | no |
| homeToSecond |  | homeToSecond | running, hitting | no |
| homeToThird |  | homeToThird | running, hitting | no |
| primaryLead |  | primaryLead | running | no |
| outOfBox |  | outOfBox | running | no |
| secondToHome |  | secondToHome | running | no |
| secondToThird |  | secondToThird | running | no |
| secondaryLead |  | secondaryLead | running | no |
| firstToSecondSteal |  | stealFirstToSecondSteal | running | no |
| secondToThirdSteal |  | secondToThirdSteal | running | no |
| thirdToHomeSteal |  | thirdToHomeSteal | running | no |
| tagFirstStep |  | tagFirstStep | running | no |
| firstToSecondTag |  | firstToSecondTag | running | no |
| secondToThirdTag |  | secondToThirdTag | running | no |
| thirdToHomeTag |  | thirdToHomeTag | running | no |
| thirdToHome |  | thirdToHome | running | no |
| outsAboveAverage |  |  | fielding | no |
| fieldingRunsPrevented |  |  | fielding | no |
| streak |  | streak | hitting, pitching, fielding | yes |
| war |  |  | hitting, pitching | yes |
| gameDate |  |  | hitting, pitching, catching, fielding, running | yes |
| verticalBreak |  | verticalBreak | hitting, pitching | no |
| burstDistance |  | burstDistance | fielding | no |
| wRaa |  |  | hitting, pitching | yes |
| wRc |  |  | hitting | yes |
| wRcPlus |  |  | hitting | no |
| rar |  |  | hitting | yes |
| batting |  |  | hitting | yes |
| fielding |  |  | hitting | yes |
| positional |  |  | hitting | yes |
| baseRunning |  |  | hitting | yes |
| wLeague |  |  | hitting | yes |
| replacement |  |  | hitting | yes |
| SPD |  |  | hitting | yes |
| UBR |  |  | hitting | yes |
| wGDP |  |  | hitting | yes |
| wSb |  |  | hitting | yes |
| FIP |  |  | pitching | no |
| xfip |  |  | pitching | no |
| fipMinus |  |  | pitching | no |
| ra9War |  |  | pitching | yes |
| sd |  |  | pitching | yes |
| md |  |  | pitching | yes |
| pli |  |  | pitching | no |
| inli |  |  | pitching | no |
| fmli |  |  | pitching | no |
| exli |  |  | pitching | no |
| eraMinus |  |  | pitching | no |
| jumpDistance |  | jumpDistance | fielding | no |
| attackAngle |  | attackAngle | hitting, pitching | no |
| batSpeed |  | batSpeed | hitting | no |
| homeRunXBallparks |  | homeRunXBallparks | hitting | no |
| homeRunVenueIds |  | homeRunXBallparks | hitting | no |
| swingingStrikePercentage | Swinging Strike% | swstr | pitching | yes |
| plateLocationZ |  | plateLocationZ | hitting, pitching | no |
| swingLength |  | swingLength | hitting, pitching | no |
| sword |  | sword | hitting, pitching | no |
| squaredUpPercentage |  | squaredUpPercentage | hitting, pitching | no |
| barrelPercentage |  | barrelPercentage | hitting, pitching | no |
| battedBallEvents |  | battedBallEvents | hitting, pitching | no |
| chasePercentage |  | chasePercentage | hitting, pitching | no |
| hardHitPercentage |  | hardHitPercentage | hitting, pitching | no |
| onBaseRate |  | obp | hitting, pitching, catching | no |
| pitcherArmAngle |  | pitcherArmAngle | pitching | no |
| batterDepthInBox |  | batterDepthInBox | hitting | no |
| batterDistanceOffPlate |  | batterDistanceOffPlate | hitting | no |
| batterDistanceBetweenFeet |  | batterDistanceBetweenFeet | hitting | no |
| batterStanceAngle |  | batterStanceAngle | hitting | no |
| whiffPercentage |  | whiffPercentage | pitching | no |

### metrics

| metricId | name | group | unit |
|---|---|---|---|
| 0 |  |  |  |
| 1000 | releaseSpinRate | pitching | RPM |
| 1001 | releaseExtension | pitching | FT |
| 1002 | releaseSpeed | pitching | MPH |
| 1028 | effectiveSpeed | pitching | MPH |
| 1003 | launchSpeed | hitting, pitching | MPH |
| 1005 | launchAngle | hitting, pitching | DEG |
| 1044 | generatedSpeed | hitting, pitching | MPH |
| 1039 | maxHeight | hitting | FT |
| 1049 | travelTime | hitting | SEC |
| 1027 | hangTime | hitting | SEC |
| 1091 | opportunityTimeGround |  |  |
| 1030 | distance | hitting | FT |
| 1050 | travelDistance | hitting | FT |
| 1031 | hrDistance | hitting | FT |
| 1033 | hitTrajectory | hitting | String |
| 1063 | launchSpinRate | hitting | RPM |
| 1076 | barreledBall | hitting | String |
| 1161 | deliveryTime | pitching | SEC |
| 1159 | limbApexSkeletal | fielding | FT |
| 1160 | distanceToCatchersMittSkeletal | pitching | IN |
| 17004 | homeRunXBallparks | hitting |  |

### eventTypes

| code | description | plateAppearance | hit | baseRunningEvent |
|---|---|---|---|---|
| pickoff_1b | Pickoff 1B | no | no | yes |
| pickoff_2b | Pickoff 2B | no | no | yes |
| pickoff_3b | Pickoff 3B | no | no | yes |
| pitcher_step_off | Pitcher Step Off | no | no | no |
| pickoff_error_1b | Pickoff Error 1B | no | no | yes |
| pickoff_error_2b | Pickoff Error 2B | no | no | yes |
| pickoff_error_3b | Pickoff Error 3B | no | no | yes |
| batter_timeout | Batter Timeout | no | no | no |
| mound_visit | Mound Visit | no | no | no |
| no_pitch | No Pitch | no | no | no |
| single | Single | yes | yes | no |
| double | Double | yes | yes | no |
| triple | Triple | yes | yes | no |
| home_run | Home Run | yes | yes | no |
| double_play | Double Play | yes | no | no |
| field_error | Field Error | yes | no | no |
| error | Error | no | no | yes |
| field_out | Field Out | yes | no | no |
| fielders_choice | Fielders Choice | yes | no | no |
| fielders_choice_out | Fielders Choice Out | yes | no | no |
| force_out | Forceout | yes | no | no |
| grounded_into_double_play | Grounded Into DP | yes | no | no |
| grounded_into_triple_play | Grounded Into TP | no | no | no |
| strikeout | Strikeout | yes | no | no |
| strike_out | Strike Out | yes | no | no |
| strikeout_double_play | Strikeout Double Play | yes | no | no |
| strikeout_triple_play | Strikeout Triple Play | yes | no | no |
| triple_play | Triple Play | yes | no | no |
| sac_fly | Sac Fly | yes | no | no |
| catcher_interf | Catcher Interference | yes | no | no |
| batter_interference | Batter Interference | yes | no | no |
| fielder_interference | Fielder Interference | no | no | no |
| runner_interference | Runner Interference | no | no | no |
| fan_interference | Fan Interference | yes | no | no |
| batter_turn | Batter Turn | no | no | no |
| ejection | Ejection | no | no | no |
| cs_double_play | Cs Double Play | no | no | yes |
| defensive_indiff | Defensive Indiff | no | no | yes |
| sac_fly_double_play | Sac Fly Double Play | yes | no | no |
| sac_bunt | Sac Bunt | yes | no | no |
| sac_bunt_double_play | Sac Bunt Double Play | yes | no | no |
| walk | Walk | yes | no | no |
| intent_walk | Intent Walk | yes | no | no |
| hit_by_pitch | Hit By Pitch | yes | no | no |
| injury | Injury | no | no | no |
| os_ruling_pending_prior | Official Scorer Ruling Pending | no | no | yes |
| os_ruling_pending_primary | Official Scorer Ruling Pending | yes | no | no |
| at_bat_start | At Bat Start | no | no | no |
| passed_ball | Passed Ball | no | no | yes |
| other_advance | Other Advance | no | no | yes |
| runner_double_play | Runner Double Play | no | no | yes |
| runner_placed | Runner Placed On Base | no | no | no |
| pitching_substitution | Pitching Substitution | no | no | no |
| offensive_substitution | Offensive Substitution | no | no | no |
| defensive_switch | Defensive Switch | no | no | no |
| umpire_substitution | Umpire Substitution | no | no | no |
| pitcher_switch | Pitcher Switch | no | no | no |
| game_advisory | Game Advisory | no | no | no |
| stolen_base | Stolen Base | no | no | no |
| stolen_base_2b | Stolen Base 2B | no | no | yes |
| stolen_base_3b | Stolen Base 3B | no | no | yes |
| stolen_base_home | Stolen Base Home | no | no | yes |
| caught_stealing | Caught Stealing | no | no | no |
| caught_stealing_2b | Caught Stealing 2B | no | no | yes |
| caught_stealing_3b | Caught Stealing 3B | no | no | yes |
| caught_stealing_home | Caught Stealing Home | no | no | yes |
| defensive_substitution | Defensive Sub | no | no | no |
| pickoff_caught_stealing_2b | Pickoff Caught Stealing 2B | no | no | yes |
| pickoff_caught_stealing_3b | Pickoff Caught Stealing 3B | no | no | yes |
| pickoff_caught_stealing_home | Pickoff Caught Stealing Home | no | no | yes |
| balk | Balk | no | no | yes |
| forced_balk | Disengagement Violation | no | no | yes |
| wild_pitch | Wild Pitch | no | no | yes |
| other_out | Runner Out | no | no | yes |

### logicalEvents

| code |
|---|
| sceneStateUpdate |
| newBatter |
| newLeftHandedBatter |
| newLeftHandedBatterWithPitches |
| newRightHandedBatter |
| newRightHandedBatterWithPitches |
| newRightHandedHit |
| newLeftHandedHit |
| batterSwitchedToLeftHanded |
| batterSwitchedToRightHanded |
| countChange |
| count42 |
| count41 |
| count40 |
| count33 |
| count32 |
| count31 |
| count30 |
| count23 |
| count22 |
| count21 |
| count20 |
| count13 |
| count12 |
| count11 |
| count10 |
| count03 |
| count02 |
| count01 |
| count00 |
| basesEmpty |
| runnerOnFirst |
| runnerOnSecond |
| runnerOnThird |
| runnersOnFirstAndSecond |
| runnersOnFirstAndThird |
| runnersOnSecondAndThird |
| basesLoaded |
| runnersInScoringPosition |
| gameStateChangeToInProgress |
| gameStateChangeToWarmup |
| gameStateChangeToPreview |
| gameStateChangeToPreGame |
| gameStateChangeToLineups |
| gameStateChangeToDelayed |
| gameStateChangeToDelayedStart |
| gameStateChangeToFinal |
| gameStateChangeToGameOver |
| gameStateChangeToCompletedEarly |
| gameStateChangeToSuspended |
| gameStateChangeToCancelled |
| gameStateChangeToPostponed |
| gameStateChangeToForfeit |
| gameStateChangeToInstantReplay |
| gameStateChangeToExtraInnings |
| abstractGameStateChangeToPregame |
| abstractGameStateChangeToLive |
| abstractGameStateChangeToDelayed |
| abstractGameStateChangeToFinal |
| abstractGameStateChangeToOther |
| UIGameStateChangeToPregame |
| UIGameStateChangeToLive |
| UIGameStateChangeToFinal |
| defensiveSubstitution |
| offensiveSubstitution |
| pitcherChange |
| pitcherChangeComplete |
| coachToMound |
| midInning |
| newHalfInning |
| newVideoHighlights |
| beginCommercialBreak |
| endCommercialBreak |

### pitchTypes

| code | description |
|---|---|
| FA | Fastball |
| FF | Four-seam FB |
| FT | Two-seam FB |
| FC | Cutter |
| FS | Splitter |
| FO | Forkball |
| SI | Sinker |
| ST | Sweeper |
| SL | Slider |
| CU | Curveball |
| KC | Knuckle Curve |
| SC | Screwball |
| GY | Gyroball |
| SV | Slurve |
| CS | Slow Curve |
| CH | Changeup |
| KN | Knuckleball |
| EP | Eephus Pitch |
| UN | Unknown |
| IN | Intentional Ball |
| PO | Pitchout |
| AB | Automatic Ball |
| AS | Automatic Strike |
| NP | No Pitch |

### pitchCodes

| code | description | ballStatus | strikeStatus | swingStatus | swingMissStatus | contactStatus |
|---|---|---|---|---|---|---|
| C | Strike - Called | no | yes | no | no | no |
| PSO | Pitcher Step Off | no | no | no | no | no |
| AC | Strike - Automatic (Pitch Timer Violation) | no | yes | no | no | no |
| VC | Ball - Automatic (Pitch Timer Violation - Catcher) | yes | no | no | no | no |
| S | Strike - Swinging | no | yes | yes | yes | no |
| VP | Ball - Automatic (Pitch Timer Violation - Pitcher) | yes | no | no | no | no |
| AB | Strike - Automatic (Batter Timeout Violation) | no | yes | no | no | no |
| L | Strike - Foul Bunt | no | yes | yes | no | yes |
| M | Strike - Missed Bunt | no | yes | yes | yes | no |
| K | Strike - Unknown | no | yes | no | no | no |
| F | Strike - Foul | no | yes | yes | no | yes |
| R | Strike - Foul on Pitchout | no | yes | yes | no | yes |
| VB | Ball - Automatic (IBB) | yes | no | no | no | no |
| T | Strike - Foul Tip | no | yes | yes | yes | no |
| X | Hit Into Play - Out(s) | no | yes | yes | no | yes |
| W | Strike - Swinging Blocked | no | yes | yes | yes | no |
| Q | Strike - Swinging on Pitchout | no | yes | yes | yes | no |
| E | Hit Into Play - Run(s) | no | yes | yes | no | yes |
| VS | Ball - Automatic (Shift Violation) | yes | no | no | no | no |
| D | Hit Into Play - No Out(s) | no | yes | yes | no | yes |
| Y | Pitchout Hit Into Play - Out(s) | no | yes | yes | no | yes |
| J | Pitchout Hit Into Play - No Out(s) | no | yes | yes | no | yes |
| Z | Pitchout Hit Into Play - Run(s) | no | yes | yes | no | yes |
| O | Strike - Bunt Foul Tip | no | yes | yes | yes | no |
| B | Ball - Called | yes | no | no | no | no |
| A | Strike - Automatic | no | yes | no | no | no |
| I | Ball - Intentional | yes | no | no | no | no |
| N | No Pitch | no | no | no | no | no |
| P | Ball - Pitchout | yes | no | no | no | no |
| H | Ball - Hit by Pitch | yes | no | no | no | no |
| *B | Ball - Ball In Dirt | yes | no | no | no | no |
| 3 | Pickoff Throw 3rd - Pitcher | no | no | no | no | no |
| 1 | Pickoff Throw 1st - Pitcher | no | no | no | no | no |
| +3 | Pickoff Throw 3rd - Catcher | no | no | no | no | no |
| 2 | Pickoff Throw 2nd - Pitcher | no | no | no | no | no |
| +2 | Pickoff Throw 2nd - Catcher | no | no | no | no | no |
| +1 | Pickoff Throw 1st - Catcher | no | no | no | no | no |
| . | Non Pitch | no | no | no | no | no |
| V | Ball - Automatic | yes | no | no | no | no |

### hitTrajectories

| code | description |
|---|---|
| bunt_grounder | Bunt - Ground Ball |
| bunt_popup | Bunt - Popup |
| bunt_line_drive | Bunt - Line Drive |
| line_drive | Line Drive |
| ground_ball | Ground Ball |
| fly_ball | Fly Ball |
| popup | Popup |

### positions

| code | abbrev | fullName | type |
|---|---|---|---|
| 1 | P | Pitcher | Pitcher |
| 2 | C | Catcher | Catcher |
| 3 | 1B | First Base | Infielder |
| 4 | 2B | Second Base | Infielder |
| 5 | 3B | Third Base | Infielder |
| 6 | SS | Shortstop | Infielder |
| 7 | LF | Outfielder | Outfielder |
| 8 | CF | Outfielder | Outfielder |
| 9 | RF | Outfielder | Outfielder |
| 10 | DH | Designated Hitter | Hitter |
| 11 | PH | Pinch Hitter | Hitter |
| 12 | PR | Pinch Runner | Runner |
| 13 | EH | Extra Hitter | Hitter |
| BR | BR | Base Runner | Runner |
| O | OF | Outfield | Outfielder |
| I | IF | Infield | Infielder |
| S | SP | Starting Pitcher | Pitcher |
| E | RP | Relief Pitcher | Pitcher |
| C | CP | Closer | Pitcher |
| U | UT | Utility | Infielder |
| V | UI | Utility Infielder | Infielder |
| W | UO | Utility Outfielder | Outfielder |
| K | RHP | Right-Handed Pitcher | Pitcher |
| L | LHP | Left-Handed Pitcher | Pitcher |
| M | RHS | Right-Handed Starter | Pitcher |
| N | LHS | Left-Handed Starter | Pitcher |
| G | LHR | Left-Handed Reliever | Pitcher |
| F | RHR | Right-Handed Reliever | Pitcher |
| A | P-IF | Pitcher - Infielder | Two-Way Player |
| J | P-OF | Pitcher - Outfielder | Two-Way Player |
| Z | P-UT | Pitcher - Utility | Two-Way Player |
| Y | TWP | Two-Way Player | Two-Way Player |
| 10 | B | Batter | Batter |
| X | X | Unknown | Unknown |
| R1 | R1 | Runner on First | Runner |
| R2 | R2 | Runner on Second | Runner |
| R3 | R3 | Runner on Third | Runner |

### reviewReasons

| code | description |
|---|---|
| A | Tag play |
| F | Close play at 1st |
| C | Force play |
| H | Home run |
| O | Fair/foul in outfield |
| D | Catch/drop in outfield |
| T | Trap play in outfield |
| J | Pitch result |
| I | Hit by pitch |
| P | Home-plate collision |
| E | Slide interference |
| M | Timing Play |
| U | Tag-up play |
| B | Touching a base |
| R | Passing runners |
| Y | Runner placement |
| S | Stadium boundary call |
| N | Fan interference |
| V | Catcher interference |
| Q | Rules check |
| K | Record keeping |
| G | Grounds rule |
| L | Multiple issues |
| X | Other |
| W | Defensive Shift |
| Z | Check Swing |
| AA | Runner Abandonment |

### sky

| code | description |
|---|---|
| Clear | Clear |
| Cloudy | Cloudy |
| Dome | Dome |
| Drizzle | Drizzle |
| Overcast | Overcast |
| Partly Cloudy | Partly Cloudy |
| Rain | Rain |
| Roof Closed | Roof Closed |
| Snow | Snow |
| Sunny | Sunny |

### windDirection

| code | description |
|---|---|
| Calm | Calm |
| In From CF | In From CF |
| In From LF | In From LF |
| In From RF | In From RF |
| L To R | L To R |
| None | None |
| Out To CF | Out To CF |
| Out To LF | Out To LF |
| Out To RF | Out To RF |
| R To L | R To L |
| Varies | Varies |

### scheduleEventTypes

| code | name |
|---|---|
| A | All-Star Weekend Event |
| T | Team Event |
| E | Exhibition |
| Z | Postseason Games |
| Y | Spring Training Games |
| W | Pitchers & Catchers Report |
| X | Full Squad Reports |
| H | STH Events |
| B | Ballpark Tours |
| I | Important Dates |
| O | Other |
| C | Cultural Events |
| D | Tracking Data Events |
| F | Festival |
| K | Kids & Family |
| M | Music |
| P | Promotion Logo - Background Image |
| Q | Promotion Logo - Single Date Image |
| S | Studio Event |

### jobTypes

| code | job |
|---|---|
| UMPR | Umpire |
| UDIR | Director of Instant Replay |
| ROFF | Replay Official |
| MSTR | Stringer |
| BOSS | BOSS Operator |
| FTCO | Field Timing Coordinator |
| VRMO | Video Room Monitor |
| TRCK | Tracking Operator |
| SCRB | Scrubber Operator |
| PITO | Pitchcast Operator |
| SCOR | Official Scorer |
| SUPV | Supervisor |
| MNGR | Manager |
| COAB | Bench Coach |
| NTRM | Interim Manager |
| ASSM | Associate Manager |
| COAT | Hitting Coach |
| COAH | Batting Coach |
| COHB | Hitting/Bench Coach |
| COHF | Hitting/First Base Coach |
| INFC | Infield Coach |
| COHT | Hitting/Third Base Coach |
| COHU | Hitting/Bullpen Coach |
| COHI | Interim Hitting Coach |
| COPI | Interim Pitching Coach |
| COAA | Assistant Hitting Coach |
| MLAH | Major League Assistant Hitting Coach |
| OFFC | Offensive Coordinator |
| COAP | Pitching Coach |
| COPA | Assistant Pitching Coach |
| DMLP | Director of ML Pitching |
| COA1 | First Base Coach |
| COFU | First Base/Bullpen Coach |
| COA3 | Third Base Coach |
| FUND | Fundamentals Coach |
| INBC | Interim Bench Coach |
| OBRC | Outfield and Baserunning Coordinator |
| BCCH | Bench/Catching Coach |
| DEFC | Defensive Coach |
| COAU | Bullpen Coach |
| BCGP | Bullpen, Catching/Game Planning Coach |
| INBU | Interim Bullpen Coach |
| DPBC | Director of Pitching Development & Bullpen Coach |
| MAJC | Major League Coach |
| MLHC | Major League Hitting Consultant |
| ADLA | Advisor, Latin America |
| ASBC | Assistant Bench Coach |
| SABO | Senior Advisor to the President of Baseball Operations |
| VPGM | Senior Vice President/General Manager |
| FTHC | Fourth Coach |
| HINS | Hitting Instructor |
| MLHS | Major League Hitting Strategist |
| QUAC | Quality Control Coach |
| MLPS | Major League Pitching Strategist |
| HANI | Hitting Analytics Instructor |
| PINC | Player Information Coach |
| DIPD | Director, Player Development |
| ACAS | Academy Supervisor |
| MLPI | Major League Player Information Coordinator |
| BASS | Bullpen Assistant |
| COOC | Complex Operations Coordinator |
| ANAC | Analytics Coordinator |
| BUCO | Bullpen Coordinator |
| CBCA | Coach/Bullpen Catcher |
| BCAT | Bullpen Catcher |
| MOBC | Major League Operations Assistant/Bullpen Catcher |
| MLSC | Major League Staff Coordinator |
| CATC | Catching Coach |
| CASC | Catching and Advance Scouting Coordinator |
| DCAC | Defensive Coordinator and Advance Coach |
| BOFF | Baserunning/Outfield and First Base Coach |
| COAC | Coach |
| PLIC | Player Information Coach |
| COSA | Special Assignment Coach |
| GAME | Game Planning Coach |
| SPHI | Special Assignment Hitting Coach |
| MADC | Major League administrative coach |
| MLRC | Major League Replay Coordinator |
| SADV | Special Advisor |
| SASU | Special Assistant |
| SBAD | Senior Baseball Advisor |
| COCO | Condition Coach |
| HCEM | Head Clubhouse and Equipment Manager |
| HEAD | Head Coach |
| ASSC | Assistant Coach |
| AUXC | Auxiliary Coach |
| TRIA | Trials Coach |
| STUD | Student Manager |
| COMM | Commissioner |
| LPRS | League President |
| CRPR | Coordinator, Run Prevention |
| CORP | Coordinator, Run Production |
| OWNR | Owner |
| FICO | Field Coordinator |
| AFCO | Assistand Field Coordinator |
| OWNP | Part Owner |
| IBRC | Infield & Baserunning Coordinator |
| PRES | President |
| PBBO | President, Baseball Operations |
| PBBG | President, Baseball Operations and General Manager |
| GMBO | General Manager & President, Baseball Operations |
| EVGM | Executive Vice President, General Manager |
| CBOF | Chief Baseball Officer |
| GMGR | General Manager |
| IGMG | Interim General Manager |
| GMAS | Assistant General Manager |
| GMAR | Assistant General Manager - Research and Development |
| GMAD | Assistant General Manager - Player Development |
| SVBO | Senior Vice President, Baseball Operations |
| VPRE | Vice President |
| SPOC | Senior Pitching Coordinator |
| VPPP | Vice President, Player Personnel |
| DIRP | Director of Player Personnel |
| DIRS | Director of Professional Scouting |
| VPSC | Vice President, Scouting |
| DIRA | Director of Amateur Scouting |
| ADAS | Assistant Director of Amateur Scouting |
| DMLO | Director of Minor League Operations |
| DIRI | Director, International Scouting |
| DBAR | Director of Baseball Analytics and Research |
| SIOA | Specialist of International Operations and Associate Counsel |
| VPIA | Vice President, International & Amateur Scouting |
| EDIR | Executive Director, International Recruiting |
| DIRD | Director of Player Development |
| ADPD | Assistant Director, Player Development |
| DMAD | Director of Medical Administration |
| DRDE | Director of Research and Development |
| SAGM | Special Assistant to the General Manager |
| SAML | Special Assistant to the GM and Major League Scout |
| SAMM | Special Assistant to the President and CEO |
| SAMA | Special Assistant to the GM and Major League Advance Scout |
| SAPD | Special Assistant to Player Development |
| SCOU | Scout |
| MPRS | Manager, Professional Scouting |
| NATC | National Crosschecker |
| ADSC | Advance Scout |
| DIET | Major League Dietitian |
| TTCM | Senior Director, Team Travel and Home Clubhouse Manager |
| DTET | Director of Team Travel |
| DTEP | Director, Team Travel and Player Services |
| DOPO | Director of Pitching Operations |
| TRSC | Traveling Secretary |
| CORT | Coordinator, Organizational Travel |
| CTET | Coordinator, Team Travel |
| DEAP | Director, Employee Assistance Program |
| DTES | Director, Team Security |
| MLVC | Major League Video Coordinator |
| MVIO | Manager, Video Operations |
| VIDO | Video Operations |
| VIDC | Video Coordinator |
| AVIC | Assistant Video Coordinator |
| SASF | Special Assistant |
| TRAV | Team Travel Manager |
| BOPO | Baseball Operations Operator |
| EAPR | Employee Assistance Program |
| EQAC | Manager of Equipment Acquisitions |
| ATRD | Associate Travel Director |
| SECY | Executive Security |
| EDTS | Executive Director, Team Security |
| TSEC | Team Security |
| MLCO | Major League Consultant |
| BOPA | Baseball Operations Assistant |
| ABOP | Administrator, Baseball Operations |
| ASST | Staff Assistant |
| INST | Instructor |
| HGRO | Head Groundskeeper |
| HPCO | Head Pitching Coordinator |
| HCOC | Head Conditioning Coach |
| MNTL | Mental Skills Coach |
| PERF | Performance Coach |
| PSYC | Psychology Coach |
| HSCC | Head Strength and Conditioning Coach |
| SCCC | Strength and Conditioning Coach |
| MLTC | Minor League Training Coordinator |
| SCSP | Strength and Conditioning Specialist |
| AMTC | Assistant Minor League Training Coordinator |
| APCO | Assistant Pitching Coordinator |
| AHCO | Assistant Hitting Coordinator |
| BPPI | Batting Practice Pitcher |
| TRAN | Translator |
| CLBM | Clubhouse Manager |
| AMEC | Assistant Manager, Equipment and Clubhouse Services |
| MVCL | Manager, Visiting Clubhouse |
| ASCC | Assistant Strength and Conditioning Coach |
| AMLC | Assistant Minor League Clubhouse Manager |
| MLCM | Minor League Clubhouse Manager |
| DCLO | Director, Clubhouse Operations |
| EQUP | Equipment Manager |
| EQUH | Equipment Manager (home) |
| EQUA | Equipment Manager (road) |
| FILD | Field Director |
| HCLM | Home Clubhouse Manager |
| MMLV | Manager, Major League Video |
| SCLM | Senior Clubhouse Manager |
| UMPC | Umpires Clubhouse Manager |
| VCLM | Visiting Clubhouse Manager |
| VCEM | Visiting Clubhouse Manager and Equipment Manager |
| ACLM | Assistant Clubhouse Manager |
| AHCM | Assistant Home Clubhouse Manager |
| AVCM | Assistant Visiting Clubhouse Manager |
| CLBA | Clubhouse Attendant |
| HCLA | Home Clubhouse Assistant |
| ACLA | Assistant Clubhouse Attendant |
| AEQM | Assistant Equipment Manager |
| AFID | Assistant Field Director |
| UMPA | Umpires' Room Attendant |
| MASC | Mascot |
| DLAO | Director, Latin American Operations |
| COND | Conditioning Coordinator |
| CBAS | Coordinator, Baserunning |
| COBO | Coordinator of Baseball Operations |
| CCAT | Coordinator, Catching |
| CDEF | Coordinator, Defensive |
| CHIT | Coordinator, Hitting |
| CMLI | Coordinator, Minor League Instruction |
| COPD | Coordinator, Player Development |
| PTCO | Pitching Coordinator |
| CPIT | Coordinator, Pitching |
| PRFC | Performance Coordinator |
| DCON | Director of Conditioning |
| CINS | Coordinator of Instruction |
| LFCO | Latin American Field Coordinator |
| MAHC | Minor League Assistant Hitting Coach |
| MLCC | Minor League Catching Coordinator |
| MLAC | Minor League Assistant Catching Coordinator |
| CCDP | Catching Coach/Defensive Positioning |
| MLAO | Minor League Assistant Hitting/Outfield Coordinator |
| MFCO | Minor League Field Coordinator |
| MLBC | Minor League Baserunning Coordinator |
| MHCO | Minor League Hitting Coordinator |
| MLEC | Minor League Equipment Coordinator |
| MICO | Minor League Infield Coordinator |
| OFIN | Outfield Instructor |
| ROFC | Roving Outfield Coordinator |
| MAFC | Minor League Assistant Field Coordinator |
| MLRP | Minor League Rehab Pitching Coordinator |
| MSSH | Minor League Short Season Hitting Coordinator |
| MSSP | Minor League Short Season Pitching Coordinator |
| MSCC | Minor League Strength and Conditioning Coordinator |
| HOSC | Head of Strength and Conditioning |
| REHA | Rehab Coordinator |
| MARC | Medical and Rehab Coordinator |
| PDAA | Player Development Advisor |
| SPAD | Senior Pitching Advisor |
| LSCO | Life Skills Coordinator |
| SCCR | Strength and Conditioning Coordinator |
| CFCO | Co-Field Coordinator |
| FOBC | Field, Outfield and Baserunning Coordinator |
| REHC | Rehabilitation Coach |
| ACOC | Assistant Conditioning Coordinator |
| ROHI | Roving Hitting Instructor |
| RVCI | Roving Catching Instructor |
| ROIN | Roving Instructor |
| ROPI | Roving Pitching Instructor |
| PERS | Personal Assistant |
| SSCC | Seasonal Strength and Conditioning Coach |
| SDDD | Senior Director of Major League data and development |
| DMPI | Director of Minor League Pitching Instruction |
| LDDC | Leadership Development Coordinator |
| REPC | Rehab Pitching Coach |
| EDUC | Education Coordinator |
| PITA | Pitching Assistant |
| DECS | Director of Equipment & Clubhouse Services |
| CMES | Coordinator of Medical Services |
| MLIC | Minor League International Medical Coordinator |
| DMES | Director of Medical Services |
| CIPP | Coordinator of International Player Programs |
| DMEO | Director, Medical Operations |
| DOPP | Director of Peak Performance |
| MEDD | Medical Director |
| ADPH | Assistant Director of Player Health |
| DRPH | Director of Player Health |
| DRPA | Director of Player Health/ Head Athletic Trainer |
| MEDO | Medical Operations Coordinator |
| ADMS | Assistant Director, Medical Services |
| HPHY | Head Physician |
| HTPH | Head Team Physician |
| SADO | Senior Advisor of Orthopedics |
| DREH | Director of Rehabilitation |
| SMAD | Senior Medical Advisor |
| DIPY | Director of Physical Performance |
| DSTC | Director of Strength and Conditioning |
| HAND | Hand Surgery |
| INTM | Internal Medicine |
| INTR | Internist |
| OPHT | Ophthalmology |
| OPTO | Optometry |
| ORTC | Orthopedic Consultant |
| ORTH | Orthopedist |
| PHYS | Physician |
| SAOR | Senior Associate Orthopedist |
| TMPH | Team Physician |
| CHIR | Chiropractor |
| DENT | Dentist |
| PHYE | Physician (E.A.P.) |
| PHYF | Physician (Florida) |
| PHYI | Physician (Internal) |
| PHYN | Team Physician (New York) |
| PHYO | Physician (Orthopedic) |
| PHYT | Physician (Tampa) |
| PODI | Podiatry |
| MEDA | Medical Assistant |
| MLMC | Minor League Medical Coordinator |
| LAMC | Latin American Medical Coordinator |
| STCO | Spring Training Coordinator |
| LASC | Latin American Strength and Conditioning Coordinator |
| HTRA | Head Trainer |
| AATR | Assistant Athletic Trainer |
| AATP | Assistant Athletic Trainer/Physical Therapist |
| MPTH | Manual and Performance Therapist |
| DRMC | Director of Mental Conditioning |
| ATHT | Athletic Trainer |
| ATRA | Assistant Trainer |
| ARCO | Assistant Rehabilitation Coordinator |
| CATH | Certified Athletic Trainer |
| CPPC | Co-Physical Performance Coordinator |
| TRNR | Trainer |
| SBIE | Senior Biomechanical Engineer |
| DAZF | Director of Arizona Facilities |
| HATR | Head Athletic Trainer |
| DEVE | Development Coach |
| HCAT | Head Certified Athletic Trainer |
| COPC | Complex Pitching Coach |
| CHTC | Complex Hitting Coach |
| ACAT | Assistant Certified Athletic Trainer |
| MASS | Massage Therapist |
| INTE | Interpreter |
| PTHR | Physical Therapist |
| HPTR | Head Physical Therapist |
| ASPT | Assistant Physical Therapist |
| STHE | Sports Therapist |
| CPHT | Certified Physical Therapist |
| PPCH | Physical Performance Coach |
| EXEC | Executive |
| GRAD | Graduate Assistant |
| MREP | MLB.com Reporter |
| MLBN | MLB Network Personality |
| OUTF | Outfield Coach |
| MEDI | Media Member |
| CELE | Celebrity |
| BPSF | Bullpen Staff |
| SAPC | Senior Advisor/Pitching Consultant |
| MOCO | Minor League Outfield Coordinator |
| DPRD | Director, Pitching Research and Development |
| OFCO | Outfield Coordinator |
| IFCO | International Field Coordinator |
| HCON | Hitting Consultant |
| MLSD | Minor League Sports Dietician |
| MBBD | Manager, Baseball Development |
| ADEC | Athletic Development Coordinator |
| PPTH | Performance Physical Therapist |
| HCOR | Hitting Coordinator |
| CAST | Bullpen Catcher |
| IPC | Integrated Performance Coach |
| IPCB | Integrated Baseball Performance Coach |
| AINA | Advance Information Assistant |
| MLPT | Minor League Physical Therapist |
| MHDV | Manager, Hitting Development |
| PSTG | Pitching Strategist |
| COAI | Coordinator, Advance Information |
| MPCO | Mental Performance Coordinator |
| TOPM | Team Operations Manager |
| APDQ | Assistant, Player Development Quality Control |
| COIN | Coach/Interpreter |
| SVAG | Senior Vice President/Assistant General Manager |
| RPRE | Run Prevention Coach |
| BIOA | Biomechanics Assistant |
| AFOD | Arizona Field Operations Director |
| RPRO | Run Production Coach |
| INPS | Major League Internal Player Stategist |
| CARP | Coaching Assistant/Replay Coordinator |
| SPPC | Special Projects Coordinator |
| COSD | Coordinator of Skill Development |
| DIRH | Director of Hitting |
| MLFC | Major League Field Coordinator |
| AMPC | Assistant Minor League Pitching Coordinator |
| ADBD | Assistant Director of Baseball Development |
| DOSP | Director of Sports Performance |
| COOR | Coordinator |
| DMLI | Director of Minor League Instruction |
| CCAP | Camp Coordinator/Assistant, Player Development |
| MLNC | Minor League Nutrition Coordinator |
| HPCF | High Performance Chef |
| VPPD | Senior Vice President, Player Development |
| AMSA | Amateur Scouting Analyst |
| SSHC | Short-Season Hitting Coordinator |
| AMSC | Assistant Minor League Strength and Conditioning Coordinator |
| APDE | Assistant, Player Development |
| SPEC | Special Consultant |
| LCDC | Latin/Cultural Development Coordinator |
| SBBA | Senior Baseball Advisor |
| QCCC | Quality Control/Catching Coach |
| SPAS | Special Assignment Scout |

### awards

| id | name | sportId | leagueId | active |
|---|---|---|---|---|
| MLBHOF | Hall Of Fame | 1 |  | yes |
| RETIREDUNI_108 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_109 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_110 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_111 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_112 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_113 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_114 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_115 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_116 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_117 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_118 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_119 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_120 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_121 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_133 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_134 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_135 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_136 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_137 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_138 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_139 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_140 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_141 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_142 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_143 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_144 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_145 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_146 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_147 | Uniform number retired | 1 |  | yes |
| RETIREDUNI_158 | Uniform number retired | 1 |  | yes |
| ALMVP | AL MVP |  | 103 | yes |
| NLMVP | NL MVP |  | 104 | yes |
| ALAWARD | The American League Award |  | 103 | no |
| ALCHALM | The Chalmers Award (AL) |  | 103 | no |
| NLCHALM | The Chalmers Award (NL) |  | 104 | no |
| NLAWARD | The National League Award |  | 104 | no |
| ALCY | AL Cy Young |  | 103 | yes |
| NLCY | NL Cy Young |  | 104 | yes |
| MLBCY | MLB Cy Young | 1 |  | no |
| ALROY | Jackie Robinson AL Rookie of the Year |  | 103 | yes |
| NLROY | Jackie Robinson NL Rookie of the Year |  | 104 | yes |
| MLBROY | MLB Rookie of the Year | 1 |  | no |
| WSMVP | Willie Mays World Series MVP | 1 |  | yes |
| WSCHAMP | World Series Championship | 1 |  | yes |
| WSCHAMPMGR | World Series Champion Manager | 1 |  | yes |
| ALMOY | AL Manager of the Year |  | 103 | yes |
| NLMOY | NL Manager of the Year |  | 104 | yes |
| ASMVP | Ted Williams All-Star MVP | 1 |  | yes |
| ALAS | AL All-Star |  | 103 | yes |
| NLAS | NL All-Star |  | 104 | yes |
| ALCSMVP | ALCS MVP |  | 103 | yes |
| NLCSMVP | NLCS MVP |  | 104 | yes |
| ALSS | AL Silver Slugger |  | 103 | yes |
| NLSS | NL Silver Slugger |  | 104 | yes |
| MLBAFIRST | All-MLB First Team | 1 |  | yes |
| MLBSECOND | All-MLB Second Team | 1 |  | yes |
| MLAGG | MLB Rawlings All-Time Gold Glove | 1 |  | no |
| ALPG | Rawlings AL Platinum Glove |  | 103 | yes |
| NLPG | Rawlings NL Platinum Glove |  | 104 | yes |
| ALGG | Rawlings AL Gold Glove |  | 103 | yes |
| NLGG | Rawlings NL Gold Glove |  | 104 | yes |
| MLGG | Rawlings MLB Gold Glove | 1 |  | no |
| WMLBDPOY | Wilson MLB Defensive Player of the Year | 1 |  | no |
| WALDPOY | Wilson AL Defensive Player of the Year |  | 103 | no |
| WNLDPOY | Wilson NL Defensive Player of the Year |  | 104 | no |
| WDPOY | Wilson Defensive Player of the Year | 1 |  | no |
| WTDPOY | Wilson Team Defensive Player of the Year | 1 |  | no |
| ALCPOY | AL Comeback Player of the Year |  | 103 | yes |
| NLCPOY | NL Comeback Player of the Year |  | 104 | yes |
| HRDERBYWIN | Home Run Derby Winner | 1 |  | yes |
| HRDERBY | Home Run Derby Participant | 1 |  | yes |
| MLBCOMHA | Commissioner’s Historic Achievement Award | 1 |  | yes |
| MLBRC | Roberto Clemente Award | 1 |  | yes |
| HUTCH | The Hutch Award | 1 |  | no |
| ALHAA | AL Hank Aaron Award |  | 103 | yes |
| NLHAA | NL Hank Aaron Award |  | 104 | yes |
| BABERUTH | Babe Ruth Award | 1 |  | yes |
| LOUBROCK | Lou Brock Award | 1 |  | yes |
| LOUGEHRIG | Lou Gehrig Award | 1 |  | yes |
| WARRENSPAHN | Warren Spahn Award | 1 |  | yes |
| TONYCONIGLIARO | Tony Conigliaro Award | 1 |  | yes |
| BOBFELLER | Bob Feller Act of Valor Award | 1 |  | yes |
| DHOY | Edgar Martinez Outstanding DH of the Year | 1 |  | yes |
| ALREL | Mariano Rivera AL Reliever of the Year |  | 103 | yes |
| NLREL | Trevor Hoffman NL Reliever of the Year |  | 104 | yes |
| MLBEXECOY | MLB Executive of the Year | 1 |  | yes |
| MLBAENT | MLB Awards Flow Mayor Entertainer of the Year | 1 |  | yes |
| MLBAPLAY | MLB Awards Premier Play of the Year | 1 |  | yes |
| ALRM | AL Relief Man Award |  | 103 | no |
| NLRM | NL Relief Man Award |  | 104 | no |
| DHLDMOY | DHL Delivery Man of the Year | 1 |  | no |
| DHLDMOM | DHL Delivery Man of the Month | 1 |  | no |
| ALPOM | AL Player of the Month |  | 103 | yes |
| NLPOM | NL Player of the Month |  | 104 | yes |
| ALPITOM | AL Pitcher of the Month |  | 103 | yes |
| NLPITOM | NL Pitcher of the Month |  | 104 | yes |
| ALROM | AL Rookie of the Month |  | 103 | yes |
| NLROM | NL Rookie of the Month |  | 104 | yes |
| ALRRELMON | AL Reliever of the Month |  | 103 | yes |
| NLRRELMON | NL Reliever of the Month |  | 104 | yes |
| ALPOW | AL Player of the Week |  | 103 | yes |
| NLPOW | NL Player of the Week |  | 104 | yes |
| MLBPLAYOW | MLB Play of the Week | 1 |  | yes |
| MLBCLUTCH | MLB Clutch Performer of the Year | 1 |  | no |
| MLBCLUTCHPOM | MLB Clutch Performer of the Month | 1 |  | no |
| MLBBML | Best Major Leaguer - MLB.com Awards | 1 |  | no |
| MLBBEP | Best Hitter - MLB.com Awards | 1 |  | no |
| MLBBSP | Best Pitcher - MLB.com Awards | 1 |  | no |
| MLBBROOK | Best Rookie - MLB.com Awards | 1 |  | no |
| MLBDEFP | Best Defensive Player - MLB.com Awards | 1 |  | no |
| MLBBRKP | Best Breakout Player - MLB.com Awards | 1 |  | no |
| MLBBOUP | Best Bounceback Player - MLB.com Awards | 1 |  | no |
| MLBMAN | Best Manager - MLB.com Awards | 1 |  | no |
| MLBSOCMP | Best Social Media Personality - MLB.com Awards | 1 |  | no |
| MLBSOCMP2 | Personality of the Year - MLB.com Awards | 1 |  | no |
| MLBBPOFF | Best Play, Offense - MLB.com Awards | 1 |  | no |
| MLBBPDEF | Best Play, Defense - MLB.com Awards | 1 |  | no |
| MLBBMOM | Best Moment - MLB.com Awards | 1 |  | no |
| MLBBPERF | Best Performance - MLB.com Awards | 1 |  | no |
| MLBBSMP | Best Social Media Post - MLB.com Awards | 1 |  | no |
| MLBBCF | Best Celebrity Fan - MLB.com Awards | 1 |  | no |
| MLBBINT | Best MLB Interview - MLB.com Awards | 1 |  | no |
| MLBBCALLT | Best Call, TV - MLB.com Awards | 1 |  | no |
| MLBBCALLR | Best Call, Radio - MLB.com Awards | 1 |  | no |
| MLBBEPFI | Best Player - MLB.com Awards | 1 |  | no |
| MLBBMPOST | Best Major Leaguer, Postseason - MLB.com Awards | 1 |  | no |
| MLBPOSMOM | Best Postseason Moment - MLB.com Awards | 1 |  | no |
| MLBCOMMVP | MLB MVP - MLB.com Awards | 1 |  | no |
| MLBCOMMVP2 | Most Valuable Major Leaguer - MLB.com Awards | 1 |  | no |
| MLBCOMPOY | Player of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMEVPOY | Everyday Player of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMHOY | Hitter of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMSOY | Starter of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMROY | Rookie of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMCOY | Closer of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMSMOY | Setup Man of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMDPOY | Defensive Player of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMPSMVP | Postseason MVP - MLB.com Awards | 1 |  | no |
| MLBCOMBREAK | Breakout Everyday Player of the Year MLB.com Award | 1 |  | no |
| MLBCOMMOY | Manager of the Year - MLB.com Awards | 1 |  | no |
| MLBEXEC | Executive of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMBREAKH | Breakout Hitter of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMBREAKP | Breakout Pitcher of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMCMBCK | Bounceback Player of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMDEPEND | Dependable Player of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMSTAR | Unsung Star of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMXFACTOR | X-Factor Player of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMPERFOY | Performance of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMHPERF | Hitting Performance of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMPPERF | Pitching Performance of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMMOMOY | Moment of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMPLAYOY | Play of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMWOFF | Walk-Off of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMOFT | Outfield Throw of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMWOWF | Wow Factor of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMODDOY | Oddity of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMPMOY | Postseason Moment of the Year - MLB.com Awards | 1 |  | no |
| MLBCOMCUT4 | Cut4 Topic of the Year - MLB.com Awards | 1 |  | no |
| MLBLEGEND | MLB Legendary Moments Award Presented by Budweiser | 1 |  | yes |
| SISPORTSMAN | SI's Sportsman of the Year | 1 |  | yes |
| APATHLETE | AP Male Athlete of the Year | 1 |  | yes |
| BAMLPOY | Baseball America Major League Player of the Year | 1 |  | yes |
| BAMLROY | Baseball America Major League Rookie of the Year | 1 |  | yes |
| BAMLMOY | Baseball America Major League Manager of the Year | 1 |  | yes |
| BAMLART | Baseball America Major League All-Rookie Team | 1 |  | yes |
| MLBPCPOY | MLB Players Choice Player of the Year | 1 |  | yes |
| MLBPCMOY | MLB Players Choice Man of the Year | 1 |  | yes |
| MLBPCALOP | MLB Players Choice AL Outstanding Player |  | 103 | yes |
| MLBPCNLOP | MLB Players Choice NL Outstanding Player |  | 104 | yes |
| MLBPCALPIT | MLB Players Choice AL Outstanding Pitcher |  | 103 | yes |
| MLBPCNLPIT | MLB Players Choice NL Outstanding Pitcher |  | 104 | yes |
| MLBPCALOR | MLB Players Choice AL Outstanding Rookie |  | 103 | yes |
| MLBPCNLOR | MLB Players Choice NL Outstanding Rookie |  | 104 | yes |
| MLBPCALCOM | MLB Players Choice AL Comeback Player |  | 103 | yes |
| MLBPCNLCOM | MLB Players Choice NL Comeback Player |  | 104 | yes |
| MLBPCCFA | MLB Players Choice Curt Flood Award | 1 |  | yes |
| MLBPPHIL | MLB Players Trust Philanthropist of the Year | 1 |  | yes |
| HEARTANDHUSTLE | MLBPAA Heart and Hustle Award | 1 |  | yes |
| ANAHEARTHUSTLE | MLBPAA Angels Heart and Hustle Award | 1 |  | yes |
| HOUHEARTHUSTLE | MLBPAA Astros Heart and Hustle Award | 1 |  | yes |
| OAKHEARTHUSTLE | MLBPAA Athletics Heart and Hustle Award | 1 |  | yes |
| TORHEARTHUSTLE | MLBPAA Blue Jays Heart and Hustle Award | 1 |  | yes |
| ATLHEARTHUSTLE | MLBPAA Braves Heart and Hustle Award | 1 |  | yes |
| MILHEARTHUSTLE | MLBPAA Brewers Heart and Hustle Award | 1 |  | yes |
| STLHEARTHUSTLE | MLBPAA Cardinals Heart and Hustle Award | 1 |  | yes |
| CHNHEARTHUSTLE | MLBPAA Cubs Heart and Hustle Award | 1 |  | yes |
| ARIHEARTHUSTLE | MLBPAA Diamondbacks Heart and Hustle Award | 1 |  | yes |
| LANHEARTHUSTLE | MLBPAA Dodgers Heart and Hustle Award | 1 |  | yes |
| SFNHEARTHUSTLE | MLBPAA Giants Heart and Hustle Award | 1 |  | yes |
| CLEHEARTHUSTLE | MLBPAA Guardians Heart and Hustle Award | 1 |  | yes |
| SEAHEARTHUSTLE | MLBPAA Mariners Heart and Hustle Award | 1 |  | yes |
| FLAHEARTHUSTLE | MLBPAA Marlins Heart and Hustle Award | 1 |  | yes |
| NYNHEARTHUSTLE | MLBPAA Mets Heart and Hustle Award | 1 |  | yes |
| WASHEARTHUSTLE | MLBPAA Nationals Heart and Hustle Award | 1 |  | yes |
| BALHEARTHUSTLE | MLBPAA Orioles Heart and Hustle Award | 1 |  | yes |
| SDGHEARTHUSTLE | MLBPAA Padres Heart and Hustle Award | 1 |  | yes |
| PHIHEARTHUSTLE | MLBPAA Phillies Heart and Hustle Award | 1 |  | yes |
| PITHEARTHUSTLE | MLBPAA Pirates Heart and Hustle Award | 1 |  | yes |
| TEXHEARTHUSTLE | MLBPAA Rangers Heart and Hustle Award | 1 |  | yes |
| TBAHEARTHUSTLE | MLBPAA Rays Heart and Hustle Award | 1 |  | yes |
| BOSHEARTHUSTLE | MLBPAA Red Sox Heart and Hustle Award | 1 |  | yes |
| CINHEARTHUSTLE | MLBPAA Reds Heart and Hustle Award | 1 |  | yes |
| COLHEARTHUSTLE | MLBPAA Rockies Heart and Hustle Award | 1 |  | yes |
| KCAHEARTHUSTLE | MLBPAA Royals Heart and Hustle Award | 1 |  | yes |
| DETHEARTHUSTLE | MLBPAA Tigers Heart and Hustle Award | 1 |  | yes |
| MINHEARTHUSTLE | MLBPAA Twins Heart and Hustle Award | 1 |  | yes |
| CHAHEARTHUSTLE | MLBPAA White Sox Heart and Hustle Award | 1 |  | yes |
| NYAHEARTHUSTLE | MLBPAA Yankees Heart and Hustle Award | 1 |  | yes |
| HOUMVP | Astros Most Valuable Player | 1 |  | yes |
| HOUPOY | Astros Pitcher of the Year | 1 |  | yes |
| HOUROY | Astros Rookie of the Year | 1 |  | yes |
| HOUKILE | Astros Darryl Kile Award | 1 |  | yes |
| OAKCATFISH | Athletics Jim Catfish Hunter Award | 1 |  | yes |
| OAKSERVICE | Athletics Dave Stewart Service Award | 1 |  | yes |
| TORLEVEL | Blue Jays Level of Excellence | 1 |  | yes |
| TORMVP | Blue Jays MVP | 1 |  | yes |
| TORPOY | Blue Jays Pitcher of the Year | 1 |  | yes |
| TORROY | Blue Jays Rookie of the Year | 1 |  | yes |
| TORMIP | Blue Jays Most Improved Player | 1 |  | yes |
| MILMVP | Brewers MVP | 1 |  | yes |
| MILPOY | Brewers Pitcher of the Year | 1 |  | yes |
| MILKUENN | Brewers Harvey Kuenn Award | 1 |  | no |
| MILNEWCOMER | Brewers Top Newcomer Award | 1 |  | yes |
| MILGOODGUY | Brewers Good Guy Award | 1 |  | yes |
| MILUNSUNG | Brewers Unsung Hero Award | 1 |  | yes |
| MILHARRISON | Brewers Michael Harrison Award | 1 |  | yes |
| STLKILE | Cardinals Darryl Kile Award | 1 |  | yes |
| ARIMVP | Diamondbacks MVP Award | 1 |  | yes |
| ARIPOY | Diamondbacks Pitcher of the Year | 1 |  | yes |
| ARIROY | Diamondbacks Rookie of the Year | 1 |  | yes |
| ARIGOODGUY | Diamondbacks Good Guy Award | 1 |  | yes |
| SFNWMA | Giants Willie McCovey Award | 1 |  | yes |
| CLEMANOY | Cleveland BBWAA Man of the Year Award | 1 |  | yes |
| CLEGOODGUY | Cleveland Frank Gibbons/Steve Olin Good Guy Award | 1 |  | yes |
| CLETOMAHAWK | Cleveland Gordon Cobbledick Golden Tomahawk Award | 1 |  | no |
| SEAMVP | Mariners MVP | 1 |  | yes |
| SEAUNSUNG | Mariners Unsung Hero Award | 1 |  | yes |
| FLAMVP | Marlins MVP | 1 |  | yes |
| FLAROY | Marlins Rookie of the Year | 1 |  | yes |
| FLACONINE | Marlins Jeff Conine Award | 1 |  | yes |
| FLAGOODGUY | Marlins Charlie Hough Good Guy Award | 1 |  | yes |
| BALMVA | Orioles Most Valuable Award | 1 |  | yes |
| SDGMVP | Padres MVP | 1 |  | yes |
| SDGCHAIRMAN | Padres Chairman's Award | 1 |  | yes |
| SDGNEW | Favorite New Padre Award | 1 |  | no |
| SDGPOY | Padres Clyde McCullough Pitcher of the Year Award | 1 |  | yes |
| SDGFIREMAN | Padres Darrel Akerfelds Bullpen Award | 1 |  | yes |
| PHIMVP | Phillies MVP Award | 1 |  | no |
| PHIPOY | Phillies Pitcher of the Year | 1 |  | no |
| PHISAA | Phillies Special Achievement Award | 1 |  | no |
| PHIGOODGUY | Phillies Good Guy Award | 1 |  | no |
| TEXMVP | Rangers MVP | 1 |  | yes |
| TEXPOY | Rangers Pitcher of the Year | 1 |  | yes |
| TEXROY | Rangers Rookie of the Year | 1 |  | yes |
| TEXGOODGUY | Rangers Harold McKinney Good Guy Award | 1 |  | yes |
| TEXWORKINGMAN | Rangers Richard Durrett Hardest Working Man Award | 1 |  | yes |
| BOSMVP | Thomas A. Yawkey Red Sox MVP | 1 |  | yes |
| BOSPOY | Red Sox Pitcher of the Year | 1 |  | yes |
| BOSROY | Red Sox Rookie of the Year | 1 |  | yes |
| BOSMANOY | Bosox Club Man of the Year Award | 1 |  | yes |
| BOSFIREMAN | Red Sox Fireman's Award | 1 |  | yes |
| BOSGOODGUY | Red Sox Good Guy Award | 1 |  | yes |
| BOSSPIRIT | Red Sox Jensen Spirit Award | 1 |  | yes |
| CINMVP | Reds Ernie Lombardi MVP Award | 1 |  | yes |
| CINPOY | Reds Johnny Vander Meer Award | 1 |  | yes |
| CINGOODGUY | Reds Joe Nuxhall Good Guy Award | 1 |  | yes |
| DETMVP | Tiger of the Year | 1 |  | yes |
| DETROY | Tigers Rookie of the Year | 1 |  | yes |
| MINMVP | Twins Calvin R. Griffith MVP Award | 1 |  | yes |
| MINPOY | Twins Joseph W. Haynes Pitcher of the Year Award | 1 |  | yes |
| MINROOK | Twins Bill Boni Outstanding Rookie Award | 1 |  | yes |
| MINIMPROVED | Twins Charles O. Johnson Most Improved Award | 1 |  | yes |
| MINDEFENSE | Twins Jim Kaat Defensive Player of the Year | 1 |  | yes |
| MINLEADER | Twins Bob Allison Leadership Award | 1 |  | yes |
| MINPOHLAD | Twins Carl R. Pohlad Community Service Award | 1 |  | yes |
| MINGOODGUY | Twins Mike Augustin Media Good Guy Award | 1 |  | yes |
| MINSIEBERT | Twins Dick Siebert Upper Midwest POY Award | 1 |  | yes |
| MINPUCKETT | Twins Kirby Puckett Alumni Community Service Award | 1 |  | yes |
| WBCMVP | World Baseball Classic MVP |  | 160 | yes |
| WBCTT | WBC All-Tournament Team |  | 160 | yes |
| WBCMVPA | World Baseball Classic Pool A MVP |  | 160 | no |
| WBCMVPB | World Baseball Classic Pool B MVP |  | 160 | no |
| WBCMVPC | World Baseball Classic Pool C MVP |  | 160 | no |
| WBCMVPD | World Baseball Classic Pool D MVP |  | 160 | no |
| WBCMVP1 | World Baseball Classic Pool E MVP |  | 160 | no |
| WBCMVP2 | World Baseball Classic Pool F MVP |  | 160 | no |
| FUTMVP | Futures Game Most Valuable Player | 21 |  | yes |
| FUTURES | Futures Game Selection | 21 |  | yes |
| FUTSKILLSWIN | Futures Skills Showcase Winner | 21 |  | no |
| FUTSKILLS | Futures Skills Showcase Participant | 21 |  | no |
| SBFIRST | All-Spring Breakout First Team | 21 |  | yes |
| SBSECOND | All-Spring Breakout Second Team | 21 |  | yes |
| AFLHOF | AFL Hall of Fame Member |  | 119 | yes |
| AFLMVP | AFL Most Valuable Player |  | 119 | yes |
| AFLHOY | AFL Hitter of the Year |  | 119 | yes |
| AFLBOY | AFL Breakout Player of the Year |  | 119 | yes |
| AFLDOY | AFL Defensive Player of the Year |  | 119 | yes |
| AFLPOY | AFL Pitcher of the Year |  | 119 | yes |
| AFLROY | AFL Reliever of the Year |  | 119 | yes |
| AFLSPORT | AFL Dernell Stenson Sportsmanship Award |  | 119 | yes |
| AFLPOWH | AFL Player of the Week |  | 119 | yes |
| AFLPOWP | AFL Pitcher of the Week |  | 119 | yes |
| AFLRSMVP | AFL Rising Stars MVP |  | 119 | yes |
| AFLRS | AFL Rising Stars |  | 119 | yes |
| AFLPSAS | AFL All-Prospect Team |  | 119 | yes |
| BAPOY | Baseball America Minor League Player of the Year | 21 |  | yes |
| BAPITCH | Baseball America Minor League Pitcher of the Year | 21 |  | yes |
| BAMILAS | Baseball America Minor League All-Star | 21 |  | yes |
| TOPSPINK | Topps Minor League Player of the Year | 21 |  | no |
| USAMLPOY | USA Today Minor League Player of the Year | 21 |  | yes |
| MiLBASHOY | MiLB Awards Hitting Prospect of the Year | 21 |  | yes |
| MiLBASPOY | MiLB Awards Pitching Prospect of the Year | 21 |  | yes |
| MiLBASPROSPECTS1 | MiLB Awards All-MiLB Prospect First Team | 21 |  | yes |
| MiLBASPROSPECTS2 | MiLB Awards All-MiLB Prospect Second Team | 21 |  | yes |
| MiLBASBRKP | MiLB Awards Breakout Player of the Year | 21 |  | yes |
| MiLBASDEBUT | MiLB Awards Debut of the Year | 21 |  | yes |
| MiLBASDPOY | MiLB Awards Defensive Player of the Year | 21 |  | yes |
| MiLBASPERFORM | MiLB Awards Best Single-Game Performance | 21 |  | yes |
| MiLBASPLAY | MiLB Awards Defensive Play of the Year | 21 |  | yes |
| MILBRT | MiLB Round Tripper Award | 21 |  | no |
| MILBRTAAA | MiLB Round Tripper Award, Triple-A | 11 |  | no |
| MILBRTAAX | MiLB Round Tripper Award, Double A | 12 |  | no |
| MILBRTAXX | MiLB Round Tripper Award, Class A | 21 |  | no |
| MILBRTSS | MiLB Round Tripper Award, Short-Season | 21 |  | no |
| MILBHR | MiLB Joe Bauman Home Run Award | 21 |  | yes |
| MILBHRAAA | MiLB Joe Bauman Home Run Award Triple A | 11 |  | no |
| MILBHRAAX | MiLB Joe Bauman Home Run Award Double A | 12 |  | no |
| MILBHRAFX | MiLB Joe Bauman Home Run Award Single A | 14 |  | no |
| MILBHRASX | MiLB Joe Bauman Home Run Award Short Season | 15 |  | no |
| MILBHRROK | MiLB Joe Bauman Home Run Award Rookie | 16 |  | no |
| MILBGG | Rawlings MiLB Gold Glove | 21 |  | yes |
| PIPELINEHOY | MLBPipeline.com Hitter of the Year | 21 |  | no |
| PIPELINEPOY | MLBPipeline.com Pitcher of the Year | 21 |  | yes |
| BAMMIBH | MiLB.com Best Hitter of the Year | 21 |  | no |
| BAMMIOP | MiLB.com Minor League Offensive Player of the Year | 21 |  | no |
| MILBMSP | MiLB.com Most Spectacular Pitcher | 21 |  | no |
| BAMMISP | MiLB.com Minor League Starting Pitcher of the Year | 21 |  | no |
| BAMMIRP | MiLB.com Minor League Relief Pitcher of the Year | 21 |  | no |
| BAMMISGP | MiLB.com Minor League Best Single-Game Performer | 21 |  | no |
| BAMMIBP | MiLB.com Breakthrough Performer | 21 |  | no |
| BAMHOMER | MiLB.com Home Run of the Year | 21 |  | no |
| BAMMOMENT | MiLB.com Moment of the Year | 21 |  | no |
| BAMPLAY | MiLB.com Play of the Year | 21 |  | no |
| MILBORGAS | MiLB.com Organization All-Star | 21 |  | yes |
| BAMMILBOFF | MiLB.com Best Offensive Player | 21 |  | no |
| BAMMILBRP | MiLB.com Best Relief Pitcher | 21 |  | no |
| BAMMILBSP | MiLB.com Best Starting Pitcher | 21 |  | no |
| MILBMSPAAA | MiLB Most Spectacular Pitcher, Triple-A | 11 |  | no |
| BAMAAABH | MiLB.com Triple-A Best Hitter of the Year | 11 |  | no |
| BAMAAAOP | MiLB.com Triple-A Offensive Player of the Year | 11 |  | no |
| BAMAAARP | MiLB.com Triple-A Relief Pitcher of the Year | 11 |  | no |
| BAMAAASP | MiLB.com Triple-A Starting Pitcher of the Year | 11 |  | no |
| BAMAAABP | MiLB.com Triple-A Breakthrough Performer | 11 |  | no |
| BAMAAASGP | MiLB.com Triple-A Best Single-Game Performer | 11 |  | no |
| BAMAAAPP | MiLB.com Triple-A Best Playoff Performer | 11 |  | no |
| MILBMSPAAX | MiLB Most Spectacular Pitcher, Double A | 12 |  | no |
| BAMAAXBH | MiLB.com Double-A Best Hitter of the Year | 21 |  | no |
| BAMAAXPP | MiLB.com Double-A Best Playoff Performer | 12 |  | no |
| BAMAAXBP | MiLB.com Double-A Breakthrough Performer | 12 |  | no |
| BAMAAXSGP | MiLB.com Double-A Best Single-Game Performer | 12 |  | no |
| BAMAAXOP | MiLB.com Double-A Offensive Player of the Year | 12 |  | no |
| BAMAAXRP | MiLB.com Double-A Relief Pitcher of the Year | 12 |  | no |
| BAMAAXSP | MiLB.com Double-A Starting Pitcher of the Year | 12 |  | no |
| BAMADVBH | MiLB.com Class A Adv. Best Hitter of the Year | 21 |  | no |
| BAMADVOP | MiLB.com Class A Adv. Offensive Player of the Year | 21 |  | no |
| BAMADVSP | MiLB.com Class A Adv. Starting Pitcher of the Year | 21 |  | no |
| BAMADVRP | MiLB.com Class A Adv. Relief Pitcher of the Year | 21 |  | no |
| BAMADVPP | MiLB.com Class A Adv. Best Playoff Performer | 21 |  | no |
| BAMADVSGP | MiLB.com Class A Adv. Best Single-Game Performer | 21 |  | no |
| BAMAXXBH | MiLB.com Class A Best Hitter of the Year | 21 |  | no |
| BAMAXXOP | MiLB.com Class A Offensive Player of the Year | 21 |  | no |
| BAMAXXSP | MiLB.com Class A Starting Pitcher of the Year | 21 |  | no |
| BAMAXXRP | MiLB.com Class A Relief Pitcher of the Year | 21 |  | no |
| BAMAXXPP | MiLB.com Class A Best Playoff Performer | 21 |  | no |
| BAMAXXSGP | MiLB.com Class A Best Single-Game Performer | 21 |  | no |
| BAMAXXBP | MiLB.com Class A Breakthrough Performer | 21 |  | no |
| MILBMSPSS | MiLB Most Spectacular Pitcher, Short-Season | 21 |  | no |
| BAMSSBH | MiLB.com Short-Season Best Hitter of the Year | 21 |  | no |
| BAMSSOP | MiLB.com Short-Season Offensive Player of the Year | 21 |  | no |
| BAMSSSP | MiLB.com Short-Season Starting Pitcher of the Year | 21 |  | no |
| BAMSSRP | MiLB.com Short-Season Relief Pitcher of the Year | 21 |  | no |
| BAMSSPP | MiLB.com Short-Season Best Playoff Performer | 21 |  | no |
| BAMSSSGP | MiLB.com Short-Season Best Single-Game Performer | 21 |  | no |
| BAMSSBP | MiLB.com Short-Season Breakthrough Performer | 21 |  | no |
| BAMMILBSCOFF | MiLB.com Staff Choice for Best Offensive Player | 21 |  | no |
| BAMMILBSCRP | MiLB.com Staff Choice for Best Relief Pitcher | 21 |  | no |
| BAMMILBSCSP | MiLB.com Staff Choice for Best Starting Pitcher | 21 |  | no |
| BAMMILBSCBRK | MiLB.com Staff Choice for Breakout Prospect | 21 |  | no |
| BAMMILBFCOFF | MiLB.com Fans' Choice for Best Offensive Player | 21 |  | no |
| BAMMILBFCRP | MiLB.com Fans' Choice for Best Relief Pitcher | 21 |  | no |
| BAMMILBFCSP | MiLB.com Fans' Choice for Best Starting Pitcher | 21 |  | no |
| BAMMILBFCBRK | MiLB.com Fans' Choice for Breakout Prospect | 21 |  | no |
| TOPAAAAS | Topps Triple-A All-Star | 11 |  | no |
| BAAAAAS | Baseball America Triple-A All-Star | 11 |  | yes |
| BAAAXAS | Baseball America Double-A All-Star | 12 |  | yes |
| BAHAXXAS | Baseball America High Class A All-Star | 13 |  | yes |
| BALAXXAS | Baseball America Low Class A All-Star | 14 |  | yes |
| BASSAS | Baseball America Short-Season All-Star | 15 |  | no |
| BAROAS | Baseball America Rookie All-Star | 16 |  | yes |
| BADSLAS | Baseball America DSL All-Star |  | 130 | no |
| MIKECOOL | Mike Coolbaugh Award | 21 |  | yes |
| CHIEFBEND | Sheldon "Chief" Bender Award | 21 |  | yes |
| AAACMVP | Bobby Murcer Triple-A Championship MVP | 11 |  | yes |
| BTSDMVP | Bricktown Showdown Most Valuable Player | 11 |  | no |
| ILMVP | INT Most Valuable Player |  | 117 | yes |
| ILMVPI | INT Pitcher of the Year |  | 117 | yes |
| ILMOY | INT Manager of the Year |  | 117 | yes |
| INTPROSPECT | INT Top MLB Prospect |  | 117 | yes |
| ILROY | INT Rookie of the Year |  | 117 | yes |
| ILMSAS | INT Mid-Season All-Star |  | 117 | no |
| INTPOWH | INT Player of the Week |  | 117 | yes |
| ILPSAS | INT Post-Season All-Star |  | 117 | yes |
| INTPOWP | INT Pitcher of the Week |  | 117 | yes |
| TOPINTPOY | Topps INT Player of the Year |  | 117 | no |
| ILTOPS | Triple-A All-Star Game Top Star, INT |  | 117 | no |
| INTPOM | INT Player of the Month |  | 117 | yes |
| AAAEPOMP | INT Pitcher of the Month |  | 117 | yes |
| PCLMVP | PCL Most Valuable Player |  | 112 | yes |
| PCLPOY | PCL Pitcher of the Year |  | 112 | yes |
| PCLROY | PCL Rookie of the Year |  | 112 | yes |
| PCLPROSPECT | PCL Top MLB Prospect |  | 112 | yes |
| PCLMOY | PCL Manager of the Year |  | 112 | yes |
| PCLLCMVP | PCL League Championship Most Valuable Player |  | 112 | no |
| PCLMSAS | PCL Mid-Season All-Star |  | 112 | no |
| PCLTOPS | Triple-A All-Star Game Top Star, PCL |  | 112 | no |
| PCLPOWH | PCL Player of the Week |  | 112 | yes |
| PCLPOWP | PCL Pitcher of the Week |  | 112 | yes |
| PCLPSAS | PCL Post-Season All-Star |  | 112 | yes |
| TOPPCLPOY | Topps PCL Player of the Year |  | 112 | no |
| PCLPOM | PCL Player of the Month |  | 112 | yes |
| AAAWPOMP | PCL Pitcher of the Month |  | 112 | yes |
| MEXMVP | MEX Most Valuable Player |  | 125 | yes |
| MEXPOY | MEX Pitcher of the Year |  | 125 | yes |
| MEXREOY | MEX Reliever of the Year |  | 125 | yes |
| MEXMOY | MEX Manager of the Year |  | 125 | yes |
| MEXROY | MEX Rookie of the Year |  | 125 | yes |
| MEXCPOY | MEX Comeback Player of the Year |  | 125 | yes |
| MEXDOY | MEX Defensive Player of the Year |  | 125 | yes |
| MEXMSAS | MEX Mid-Season All-Star |  | 125 | yes |
| MEXASMVP | MEX All-Star Game Most Valuable Player |  | 125 | yes |
| MEXPSMVP | MEX Finals Most Valuable Player |  | 125 | yes |
| MEXPSAS | MEX Post-Season All-Star |  | 125 | yes |
| TOPAAXAS | Topps Double-A All-Star | 12 |  | no |
| EASPOWH | EAS Player of the Week |  | 113 | yes |
| EASPOWP | EAS Pitcher of the Week |  | 113 | yes |
| ELTOPS | EAS All-Star Game Top Star |  | 113 | no |
| ELMOY | EAS Manager of the Year |  | 113 | yes |
| ELMSAS | EAS Mid-Season All-Star |  | 113 | no |
| ELMVP | EAS Most Valuable Player |  | 113 | yes |
| ELPOY | EAS Pitcher of the Year |  | 113 | yes |
| ELPROSPECT | EAS Top MLB Prospect |  | 113 | yes |
| ELPMVP | EAS Playoffs Most Valuable Player |  | 113 | yes |
| ELPSAS | EAS Post-Season All-Star |  | 113 | yes |
| ELROY | EAS Rookie of the Year |  | 113 | yes |
| EASPOM | EAS Player of the Month |  | 113 | yes |
| AANEPOMP | EAS Pitcher of the Month |  | 113 | yes |
| TOPEASPOY | Topps EAS Player of the Year |  | 113 | no |
| SOUPOWH | SOU Player of the Week |  | 111 | yes |
| SOUPOWP | SOU Pitcher of the Week |  | 111 | yes |
| SOUAVGTITLE | SOU Batting Champion Award |  | 111 | yes |
| SLTOPS | SOU All-Star Game Top Star |  | 111 | no |
| SLBHUS | SOU Best Hustler |  | 111 | no |
| SLBUTL | SOU Best Utility Player |  | 111 | no |
| SLCSMVP | SOU Championship Series Most Valuable Player |  | 111 | no |
| SLMOY | SOU Manager of the Year |  | 111 | yes |
| SLMSAS | SOU Mid-Season All-Star |  | 111 | no |
| SLMVP | SOU Most Valuable Player |  | 111 | yes |
| SLMOP | SOU Pitcher of the Year |  | 111 | yes |
| SLPROSPECT | SOU Top MLB Prospect |  | 111 | yes |
| SLPSAS | SOU Post-Season All-Star |  | 111 | yes |
| SOUERATITLE | SOU League ERA Title |  | 111 | yes |
| SOUPOM | SOU Player of the Month |  | 111 | yes |
| AASPOMP | SOU Pitcher of the Month |  | 111 | yes |
| TOPSOUPOY | Topps SOU Player of the Year |  | 111 | no |
| TEXPOWH | TEX Player of the Week |  | 109 | yes |
| TEXPOWP | TEX Pitcher of the Week |  | 109 | yes |
| TLTOPS | TEX All-Star Game Top Star |  | 109 | no |
| TLCOY | TEX Coach of the Year |  | 109 | yes |
| TLMOY | TEX Manager of the Year |  | 109 | yes |
| TLMSAS | TEX Mid-Season All-Star |  | 109 | no |
| TLPLOY | TEX Most Valuable Player |  | 109 | yes |
| TLPIOY | TEX Pitcher of the Year |  | 109 | yes |
| TLPROSPECT | TEX Top MLB Prospect |  | 109 | yes |
| TLPSAS | TEX Post-Season All-Star |  | 109 | yes |
| TEXPOM | TEX Player of the Month |  | 109 | yes |
| AACPOMP | TEX Pitcher of the Month |  | 109 | yes |
| TOPTEXPOY | Topps TEX Player of the Year |  | 109 | no |
| CALPOWH | CAL Player of the Week |  | 110 | yes |
| CALPOWP | CAL Pitcher of the Week |  | 110 | yes |
| CALTOPS | CAL All-Star Game Top Star |  | 110 | no |
| CALCSMVP | CAL Championship Series Most Valuable Player |  | 110 | no |
| CALMOY | CAL Manager of the Year |  | 110 | yes |
| CALCOY | CAL Coach of the Year |  | 110 | no |
| CALMSAS | CAL Mid-Season All-Star |  | 110 | no |
| CALMVP | CAL Most Valuable Player |  | 110 | yes |
| CALPOY | CAL Pitcher of the Year |  | 110 | yes |
| CALPROSPECT | CAL Top MLB Prospect |  | 110 | yes |
| CALROY | CAL Rookie of the Year |  | 110 | yes |
| CALPSAS | CAL Post-Season All-Star |  | 110 | yes |
| CALPOM | CAL Player of the Month |  | 110 | yes |
| CALPITCHOM | CAL Pitcher of the Month |  | 110 | yes |
| TOPCALPOY | Topps CAL Player of the Year |  | 110 | no |
| CARPOWH | CAR Player of the Week |  | 122 | yes |
| CARPOWP | CAR Pitcher of the Week |  | 122 | yes |
| CARTOPS | CAR All-Star Game Top Star |  | 122 | no |
| CARCSMVP | CAR Championship Series Most Valuable Player |  | 122 | no |
| CARMOY | CAR Manager of the Year |  | 122 | yes |
| CARMSAS | CAR Mid-Season All-Star |  | 122 | no |
| CARMVP | CAR Most Valuable Player |  | 122 | yes |
| CARPOY | CAR Pitcher of the Year |  | 122 | yes |
| CARPROSPECT | CAR Top MLB Prospect |  | 122 | yes |
| CARPSAS | CAR Post-Season All-Star |  | 122 | yes |
| CARPOM | CAR Player of the Month |  | 122 | yes |
| CARPITCHOM | CAR Pitcher of the Month |  | 122 | yes |
| TOPCARPOY | Topps CAR Player of the Year |  | 122 | no |
| FSLPOWH | FSL Player of the Week |  | 123 | yes |
| FSLPOWP | FSL Pitcher of the Week |  | 123 | yes |
| FSLTOPS | FSL All-Star Game Top Star |  | 123 | no |
| FSLCOY | FSL Coach of the Year |  | 123 | no |
| FSLMOY | FSL Manager of the Year |  | 123 | yes |
| FSLMSAS | FSL Mid-Season All-Star |  | 123 | no |
| FSLMVP | FSL Most Valuable Player |  | 123 | yes |
| FSLMVPI | FSL Pitcher of the Year |  | 123 | yes |
| FSLPROSPECT | FSL Top MLB Prospect |  | 123 | yes |
| FSLPSAS | FSL Post-Season All-Star |  | 123 | yes |
| FSLPOM | FSL Player of the Month |  | 123 | yes |
| FSLPITCHOM | FSL Pitcher of the Month |  | 123 | yes |
| TOPFSLPOY | Topps FSL Player of the Year |  | 123 | no |
| TOPAXXAS | Topps Class A All-Star |  |  | no |
| MIDPOWH | MID Player of the Week |  | 118 | yes |
| MWLTOPS | MID All-Star Game Top Star |  | 118 | no |
| MWLMOY | MID Manager of the Year |  | 118 | yes |
| MWLMSAS | MID Mid-Season All-Star |  | 118 | no |
| MWLMVP | MID Most Valuable Player |  | 118 | yes |
| MIDPIOY | MID Pitcher of the Year |  | 118 | yes |
| MIDPOWP | MID Pitcher of the Week |  | 118 | yes |
| MWLPSAS | MID Post-Season All-Star |  | 118 | yes |
| MWLPROY | MID Prospect of the Year |  | 118 | yes |
| MIDPOM | MID Player of the Month |  | 118 | yes |
| MIDPITCHOM | MID Pitcher of the Month |  | 118 | yes |
| TOPMIDPOY | Topps MID Player of the Year |  | 118 | no |
| SALPOWH | SAL Player of the Week |  | 116 | yes |
| SALPOWP | SAL Pitcher of the Week |  | 116 | yes |
| SALTOPS | SAL All-Star Game Top Star |  | 116 | no |
| SALCOY | SAL Coach of the Year |  | 116 | no |
| SALMOY | SAL Manager of the Year |  | 116 | yes |
| SALMSAS | SAL Mid-Season All-Star |  | 116 | no |
| SALMVP | SAL Most Valuable Player |  | 116 | yes |
| SALMOP | SAL Pitcher of the Year |  | 116 | yes |
| SALMOMLP | SAL Top MLB Prospect |  | 116 | yes |
| SALPSAS | SAL Post-Season All-Star |  | 116 | yes |
| SALPOM | SAL Player of the Month |  | 116 | yes |
| SALPITCHOM | SAL Pitcher of the Month |  | 116 | yes |
| TOPSALPOY | Topps SAL Player of the Year |  | 116 | no |
| TOPROAS | Topps Short-Season/Rookie All-Star |  | 116 | no |
| NYPPOWH | NYP Player of the Week |  | 127 | no |
| NYPPOWP | NYP Pitcher of the Week |  | 127 | no |
| NYPTOPS | NYP All-Star Game Top Star |  | 127 | no |
| NYPMOY | NYP Manager of the Year |  | 127 | no |
| NYPMSAS | NYP Mid-Season All-Star |  | 127 | no |
| NYPMVP | NYP Most Valuable Player |  | 127 | no |
| NYPPOM | MiLB.com NYP Player of the Month |  | 127 | no |
| NYPPSAS | NYP Post-Season All-Star |  | 127 | no |
| NYPROY | NYP Rookie of the Year |  | 127 | no |
| TOPNYPPOY | Topps NYP Player of the Year |  | 127 | no |
| NWLPIOTS | NWL/PIO Top Star |  |  | no |
| NORPOWH | NWL Player of the Week |  | 126 | yes |
| NORPOWP | NWL Pitcher of the Week |  | 126 | yes |
| NWLMOY | NWL Manager of the Year |  | 126 | yes |
| NORMSAS | NWL Mid-Season All-Star |  | 126 | no |
| NORTOPS | NWL Top Star |  | 126 | no |
| NWLMVP | NWL Most Valuable Player |  | 126 | yes |
| NWLPOY | NWL Pitcher of the Year |  | 126 | yes |
| NWLPROSPECT | NWL Top MLB Prospect |  | 126 | yes |
| NWLROY | NWL Rookie of the Year |  | 126 | yes |
| NORPOM | NWL Player of the Month |  | 126 | yes |
| NORPITCHOM | NWL Pitcher of the Month |  | 126 | yes |
| NWLPSAS | NWL Post-Season All-Star |  | 126 | yes |
| TOPNORPOY | Topps NWL Player of the Year |  | 126 | no |
| APPPOWH | APP Player of the Week |  | 120 | no |
| APPPOWP | APP Pitcher of the Week |  | 120 | no |
| APPMOY | APP Manager of the Year |  | 120 | no |
| APPPIOY | APP Pitcher of the Year |  | 120 | no |
| APPPOM | MiLB.com APP Player of the Month |  | 120 | no |
| APPPLOY | APP Player of the Year |  | 120 | no |
| APPPSAS | APP Post-Season All-Star |  | 120 | no |
| TOPAPPPOY | Topps APP Player of the Year |  | 120 | no |
| PIOMVP | PIO Most Valuable Player |  | 128 | no |
| PIOPOY | PIO Pitcher of the Year |  | 128 | no |
| PIOMOY | PIO Manager of the Year |  | 128 | no |
| PIOTOPS | PIO Top Star |  | 126 | no |
| PIOLGAS | PIO Mid-Season All-Star |  | 128 | no |
| PIOPOWH | PIO Player of the Week |  | 128 | no |
| PIOPOWP | PIO Pitcher of the Week |  | 128 | no |
| TOPPIOPOY | Topps PIO Player of the Year |  | 128 | no |
| PIOPSAS | PIO Post-Season All-Star |  | 128 | no |
| PIOPOM | MiLB.com PIO Player of the Month |  | 128 | no |
| AZLMOY | ACL Manager of the Year |  | 121 | yes |
| AZLMVP | ACL Most Valuable Player |  | 121 | yes |
| ACLPOY | ACL Pitcher of the Year |  | 121 | yes |
| ACLPROSPECT | ACL Top MLB Prospect |  | 121 | yes |
| ACLPOWH | ACL Player of the Week |  | 121 | yes |
| ACLPOWP | ACL Pitcher of the Week |  | 121 | yes |
| AZLPOM | ACL Player of the Month |  | 121 | yes |
| ACLPOMP | ACL Pitcher of the Month |  | 121 | yes |
| AZLPSAS | ACL Post-Season All-Star |  | 121 | yes |
| TOPAZLPOY | Topps AZL Player of the Year |  | 121 | no |
| DSLMOY | DSL Manager of the Year |  | 130 | yes |
| DSLMVP | DSL Most Valuable Player |  | 130 | yes |
| DSLPOY | DSL Pitcher of the Year |  | 130 | yes |
| DSLPROSPECT | DSL Top MLB Prospect |  | 130 | yes |
| DSLPSAS | DSL Post-Season All-Star |  | 130 | yes |
| DSLMSAS | DSL Mid-Season All-Star |  | 130 | yes |
| DSLPOMH | DSL Player of the Month |  | 130 | yes |
| DSLPOMP | DSL Pitcher of the Month |  | 130 | yes |
| DSLPOWH | DSL Player of the Week |  | 130 | yes |
| DSLPOWP | DSL Pitcher of the Week |  | 130 | yes |
| GCLPSAS | FCL Post-Season All-Star |  | 124 | yes |
| GCLMOY | FCL Manager of the Year |  | 124 | yes |
| GCLMVP | FCL Most Valuable Player |  | 124 | yes |
| FCLPOY | FCL Pitcher of the Year |  | 124 | yes |
| FCLPROSPECT | FCL Top MLB Prospect |  | 124 | yes |
| GCLPOM | FCL Player of the Month |  | 124 | yes |
| FCLPOMP | FCL Pitcher of the Month |  | 124 | yes |
| FCLPOWH | FCL Player of the Week |  | 124 | yes |
| FCLPOWP | FCL Pitcher of the Week |  | 124 | yes |
| TOPGCLPOY | Topps GCL Player of the Year |  | 124 | no |
| VSLCMVP | VSL Championship Most Valuable Player |  | 134 | no |
| VSLMVPI | VSL Most Valuable Pitcher |  | 134 | no |
| VSLMVP | VSL Most Valuable Player |  | 134 | no |
| VSLPSAS | VSL Post-Season All-Star |  | 134 | no |
| CSAS | Caribbean Series All-Star |  | 162 | yes |
| CSMOY | Caribbean Series Manager of the Year |  | 162 | yes |
| CSMVP | Caribbean Series MVP |  | 162 | yes |
| DWLMOY | DWL Manager of the Year |  | 131 | yes |
| DWLMVP | DWL Most Valuable Player |  | 131 | yes |
| DWLPOY | DWL Pitcher of the Year |  | 131 | yes |
| DWLROY | DWL Rookie of the Year |  | 131 | yes |
| DWLFMVP | DWL Finals MVP |  | 131 | yes |
| PR_DR_ASG_MVP | PRWL/DWL All Star Game MVP | 17 |  | yes |
| PWLCPOY | PWL Comeback Player of the Year |  | 133 | yes |
| PWLFMVP | PWL Finals Most Valuable Player |  | 133 | yes |
| PWLMOY | PWL Manager of the Year |  | 133 | yes |
| PWLMVP | PWL Most Valuable Player |  | 133 | yes |
| PWLPOY | PWL Pitcher of the Year |  | 133 | yes |
| PWLRPY | PWL - Reliever of the Year |  | 133 | yes |
| PWLPSAS | PWL Post-Season All-Star |  | 133 | yes |
| PWLROY | PWL Rookie of the Year |  | 133 | yes |
| PWLIPY | PWL Import Player of the Year |  | 133 | yes |
| LMPMOY | Mexican Pacific League Manager of the Year |  | 132 | yes |
| LMPMVP | Mexican Pacific League MVP |  | 132 | yes |
| LMPPOY | Mexican Pacific League Pitcher of the Year |  | 132 | yes |
| LMPRELY | Mexican Pacific Relief Pitcher of the Year |  | 132 | yes |
| LMPROY | Mexican Pacific League Rookie of the Year |  | 132 | yes |
| LMPFMVP | Mexican Pacific League Finals MVP |  | 132 | yes |
| VWLSUPOY | VWL Setup Pitcher of the Year |  | 135 | yes |
| VWLCPOY | VWL Comeback Player of the Year |  | 135 | yes |
| VWLMOY | VWL Manager of the Year |  | 135 | yes |
| VWLMVP | VWL Most Valuable Player |  | 135 | yes |
| VWLOPOY | VWL Offensive Player of the Year |  | 135 | yes |
| VWLPOY | VWL Pitcher of the Year |  | 135 | yes |
| VWLRLOY | VWL Reliever of the Year |  | 135 | yes |
| VWLROY | VWL Rookie of the Year |  | 135 | yes |
| VWLFMVP | VWL Finals MVP |  | 135 | yes |
| HWBDPOY | HWB Defensive Player of the Year |  | 405 | no |
| HWBMVP | HWB Most Valuable Player |  | 405 | no |
| HWBOPOY | HWB Offensive Player of the Year |  | 405 | no |
| HWBPOWP | HWB Pitcher of the Week |  | 405 | no |
| HWBPOY | HWB Pitcher of the Year |  | 405 | no |
| HWBPOWH | HWB Player of the Week |  | 405 | no |
| HWBPSAS | HWB Post-Season All-Star |  | 405 | no |
| ALPBPLOY | ALPB Player the Year |  | 436 | no |
| ALPBPIOY | ALPB Pitcher the Year |  | 436 | no |
| ALPBMOY | ALPB Manager the Year |  | 436 | no |
| ALPBMSAS | ALPB Mid-Season All-Star |  | 436 | no |
| ALPBPLOM | ALPB Player of the Month |  | 436 | no |
| ALPBPIOM | ALPB Pitcher of the Month |  | 436 | no |
| ALPBEOSAS | ALPB End-of-Season All-Star |  | 436 | no |
| ALPBRWBADT | ALPB Red, White & Blue All-Defensive Team |  | 436 | no |
| ALPBGG | ALPB Defensive Player of the Year |  | 436 | no |
| AFLHOW | AFL Hitter of the Week |  | 119 | yes |
| ABLFMVP | ABL Finals MVP |  | 595 | yes |

### platforms

| platformCode | platformDescription |
|---|---|
| web | Web |
| android-phone | Android Phone |
| android-tablet | Android Tablet |
| ios-phone | iOS Phone |
| ios-tablet | iOS Tablet |
| xbox-one | Xbox One |
| xbox-360 | Xbox 360 |
| roku | Roku |
| playstation | PlayStation |
| chromecast | Chromecast |
| atv | Apple TV |
| tvos | tvOS |

### languages

| languageCode | name | locale |
|---|---|---|
| en | English | en_US |
| xe | Elias | en_US |
| es | Spanish | es_ES |
| xc | English | en_US |
| ja | Japanese | ja_JA |
| ko | Korean | ko_KO |
| zh | Chinese | zh_ZH |
| fr | French | fr_FR |
| de | German | de_DE |
| it | Italian | it_IT |
| nl | Dutch | nl_NL |
| pt | Portuguese | pt_PT |
| el | Greek | el_EL |
| tl | Tagalog | tl_TL |
| j2 | Japanese 2 | j2_J2 |
| ov | English | en_US |
