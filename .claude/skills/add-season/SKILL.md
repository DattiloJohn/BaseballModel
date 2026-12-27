---
name: add-season
description: Add a new MLB season (or finish one when Retrosheet publishes it) to the warehouse — box scores, lineups, Statcast, odds, season constants, the rebuild and the table-by-table check against the backup. Use when the user wants to load a new season, extend the data to a new year, or fill in a season's Retrosheet weather and umpires.
---

# Add a season

Source: README §1 "Adding a season" (what 2026 needed, 2026-10-09) and the runbook steps it
names. Read both before starting (`ops docs BaseballModel show "adding a season"` and
`show "build order"`). `Y` = the new season.

`ops` below is the command line of the `project-ops` skill: load that skill first for the full
command. If it is not installed, tell the user and stop.

`PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`.

## Checklist

1. **Work in a copy:** `ops warehouse BaseballModel clone season_Y` (lower case, for example
   `season_2027`), and set the `BASEBALL_WAREHOUSE` it prints for every command below that writes
   the warehouse. The live file stays as it is until the swap, which keeps it as the backup.
2. **Raw data**, runbook steps 1–2a for `Y`:
   - `$PY -m src.statcast.statcast_download --start-year Y --end-year Y`
   - `$PY -m src.mlb.fetch_mlb_games --seasons Y`
   - `$PY -m src.mlb.mlb_lineups --seasons Y`
   - then `$PY -m src.warehouse.player_xwalk --refresh` (new debuts and their Retrosheet ids).
3. **Odds.**
   - Legacy SBR (optional, feeds the archive-era tables only): in `mlb-odds-scraper/`, run
     `scraper.py <first day> <last day> -t moneyline -o my_data_Y.json` with **its own venv**
     (the framework Python lacks `aiohttp`). Set `SSL_CERT_FILE` to `certifi.where()`, or every
     request fails certificate checks. Keep a `my_data.pre-Y.json` copy, then merge.
   - Closing lines (what `platinum.game_odds` uses): `src.odds.odds_api.pull` **spends Odds
     API credits**. Run it with `--dry-run` first, show the user the cost, and pull only after
     they agree. Then runbook steps 18–20.
4. **Season constants in code:** add the `Y` rows to
   `player_features.LEAGUE_SEASON_CONSTANTS` and `stat_stability.WOBA_WEIGHTS` (recovered from
   Savant's leaderboard as their docstrings describe). Check them against an independent
   source rather than a value derived from the same code. Season `Y` also reads the Savant boards of
   `Y-1` (`lineup_context`): move `savant_leaderboards.SEASONS` on to `Y-1` and `CARD_SEASONS`
   to `Y`, and ask the user before downloading.
5. **Rebuild** runbook steps 3–17 in the same copy, then verify and swap it with the
   `rebuild-warehouse` skill (its sections 3 and 4; do not clone again).
   The graders are frozen, so earlier seasons' rows must not change except for rounding-tie
   flips (README §9 gap 6). `verify` compares **every table with the live file**: explain every
   change outside season `Y`.
6. **Docs:** update the season range and row counts (README top, §3), `CLAUDE.md` if the
   range is quoted there, and README §9 gap 10 while Retrosheet is pending.

## When Retrosheet publishes season Y

1. Raise `retrosheet.config.LAST_SEASON`.
2. Download and parse it: runbook step 4 **without** `--from-warehouse`.
3. Rerun steps 4–17 for its weather and umpires (`rebuild-warehouse` skill).
4. Audit the lineups: `$PY -m src.mlb.mlb_lineups --compare`.
5. Close README §9 gap 10 for the season.
