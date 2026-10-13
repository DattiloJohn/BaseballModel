# `src.batter_rates`

## Purpose

Batter-level Statcast rates for `gold.batter_game_stats` (built by `src.player_features`).
Each rate is a per-game numerator and denominator (`BatterRate`), rolled over the same windows
as the batter table's existing rates:

| Column | Window |
|---|---|
| `{name}_std` | season to date, raw (not emitted for K%, BB%, barrel% and hard-hit%, which the table already publishes) |
| `{name}_r15`, `{name}_r30` | the last 15 and 30 games of the season |
| `{name}_career` | the career, spanning seasons |
| `{name}_eb` | empirical Bayes: the season rate shrunk toward the rate over earlier seasons, which is shrunk toward that season's league rate |

Every window ends at the game before the target (`1 PRECEDING`), and games are ordered by
first-pitch time (`game_start`, then `game_pk`), so a doubleheader's games roll in the order
they were played.

**Definitions** follow `src.statcast_aggregates`: Savant zones 1–9 (in) and 11–14 (out),
the swing and whiff sets in `src.functions`, a pulled fly ball or line drive (launch angle
of 10° or more, the team pull-air rule), and a sweet spot of 8–32°.

**Plate-appearance-ending counts.** Batted-ball rates (exit velocity, sweet spot, pull-air, barrel,
hard-hit, xBA) count only pitches that end a plate appearance (`woba_denom > 0`), as the batter
table's barrel and hard-hit counts already do. A sacrifice bunt is in play but ends no plate
appearance, so it is not a batted ball here. Chase, Z-swing, whiff and swing rates count every
pitch, because a swing can happen on any pitch.

**Shrinkage constants.** `BatterRate.stabilization` is each rate's alpha = 0.5 stabilization point in its own
denominator unit, measured with `src.stat_stability.stabilization` on the selection seasons 2016–2021 only (the
confirmation seasons do not inform it): K% 26 PA, BB% 97 PA, barrel% 44 BIP, hard-hit% 27 BIP, exit velocity
36 BIP, sweet spot 255 BIP, chase 48 out-of-zone pitches, Z-swing 63 in-zone pitches, whiff 36 swings, swing
104 pitches, xBA 137 BIP. Pull-air% is not in the stability study, so it uses fly-ball% (86 BIP, selection
seasons) as a proxy, and xBA is shrunk with the xBA-on-contact point although its denominator is at-bats. On all
seasons 2016–2026 the values were 37, 97, 44, 36, 44, 314, 48, 78, 53, 104, 145 and 78 (the fly-ball proxy); the
selection values replaced those. Each value is the first point of the measurement grid at which reliability reaches
0.5, so the true point lies within one grid step below it: about 8 batted balls, 12 plate appearances, 15 zone
pitches, 17 swings or 34 pitches.

**League rates.** `LEAGUE_BATTER_RATES` holds each season's league value for every rate, measured
on `silver.pitches` with the same definitions. As with `LEAGUE_SEASON_CONSTANTS`, a season's value
is its full-season rate. `require_league_seasons` makes the build fail for a season without a row.
All 120 values (10 seasons, 12 rates) were recomputed from `silver.pitches` in pandas on 2026-10-11 and match to
their printed digits.
The 2026 chase rate (0.303) is well above earlier seasons; it is the measured value, not a typo.

## Constants

- `NON_AT_BAT_EVENTS` — the plate-appearance events that are not at-bats (the batter table's list).
- `PA_ENDING` — `woba_denom > 0`: the pitch that ends a plate appearance.
- `TRACKED_BATTED_BALL_SQL` — a batted ball with tracked spray and launch angle.
- `PULLED_AIR_SQL` — a tracked batted ball in the air hit to the pull side.
- `SWING_LIST`, `WHIFF_LIST`, `IN_ZONE`, `OUT_OF_ZONE` — the SQL fragments of the Savant definitions.
- `BATTER_PITCH_COUNTS` — the pitch-level count expressions, one per name.
- `BATTER_PA_COUNTS` — the counts the batter table already computes (`pa`, `k`, `bb`, `barrels`, `batted`, `hardhit`).
- `BATTER_COUNT_COLUMNS` — every per-game count a rate may use (validated against the rates).
- `BATTER_RATES` — the twelve rates, in output order: K%, BB%, barrel%, hard-hit%, exit velocity, sweet spot, pull-air, chase, Z-swing, whiff, swing and xBA.
- `LEAGUE_BATTER_RATES` — the per-season league rates, 2016–2026 (2020 is absent from the data).

## Classes

- `BatterRate` — one rate: `name`, `numerator`, `denominator` (each a per-game count), `stabilization` and its unit, `description`, `emit_season_rate`, `round_digits`. Frozen, strict, extra fields forbidden; `name` must be lower snake case.
- `LeagueBatterRates` — one season's league value for each rate (the field names are the rate names).

## Functions

- `batter_pitch_counts_sql() -> SqlText` — per (batter, game) pitch-level counts from `silver.pitches`.
- `window_sum_columns(rate) -> list[str]` — the windowed sums of a rate's numerator and denominator (`s_`, `r15_`, `r30_`, `c_` prefixes, and `p_` for the earlier seasons the prior uses).
- `rate_output_columns(rate) -> list[str]` — the published `_std`, `_r15`, `_r30`, `_career` and `_eb` columns.
- `career_prior_sql(rate, league_column) -> SqlText` — the rate over earlier seasons (the `p_` sums) shrunk toward the season's league rate (the `priored` CTE).
- `season_eb_sql(rate) -> SqlText` — the season rate shrunk toward that prior (the `eb` CTE).
- `league_rates_cte() -> SqlText` — the `lg_rates(season, …)` VALUES CTE from `LEAGUE_BATTER_RATES`.
- `require_league_seasons(seasons) -> None` — raises `ValueError` for a season with no league row.
- `league_rate_names() -> tuple[str, ...]` — the league-rate column names.
- `rate_window_sums_sql()`, `rate_priors_sql()`, `rate_eb_sql()`, `rate_output_sql()` — the four generated select lists `player_features` splices into its SQL.

## Build source

`src/batter_rates.py` is listed in `player_features.SOURCES` (since 2026-10-11), so a change to a rate, a
stabilization point or a league rate marks `gold.batter_game_stats` stale. `src/statcast_aggregates.py` is listed
too, because the pull-side definition is imported from it.

## Checks

`tests/test_batter_rates.py` checks the hand-counted rates of a five-pitch batter line (values
and the lag-1 rule), the empirical-Bayes formula against the module's constants, season resets
with the career continuing, the rejection of unknown counts and bad names, the league table,
the sacrifice-bunt exclusion, a strikeout-only window reading an xBA of 0, and the zone (1–9 in,
11–14 out) and sweet-spot (8–32 degrees) boundaries. Separately, a pandas recomputation from the definitions, ordered by
start time, matched all 56 rate columns of all 500,303 batter-games (no value or NULL-pattern
differences), checked against the rounding rule and not a tolerance. It was rerun on the live file on
2026-10-11 (`PLAYER_SLOT_FEATURES.md` §6.6).
