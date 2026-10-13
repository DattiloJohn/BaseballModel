# `src.player_features`

## Purpose

Player and bullpen form entering each game — the per-player gold facts.

``gold.batter_game_stats``   one row per (hitter, game): season-to-date, last 15/30 games,
                             career and platoon (vs LHP / vs RHP) rates, plus
                             empirical-Bayes shrunk wOBA/xwOBA.
``gold.pitcher_game_stats``  one row per (starting pitcher, game started): box-score
                             rates on real innings plus Statcast contact quality.
``gold.bullpen_game_stats``  one row per (team, game): the relief corps' rolling quality.

**Leakage discipline.** Every rolling or cumulative column uses a window frame ending at
``1 PRECEDING``, so a game never contributes to its own features — the player-grain
analog of the team features' lag of one game.

**Small samples.** Raw rates are NULL until a player has prior games (an honest "no
data"). The ``*_eb`` columns are what the model consumes: season-to-date is shrunk toward
the player's rate over EARLIER seasons (the prior), which is itself shrunk toward that season's
FanGraphs league wOBA. The current season enters only the season term, never the prior, so no
game is counted twice. A veteran's season opener therefore falls back to his earlier-season level
and a rookie's to league average, and ``*_eb`` is always populated. FIP/xFIP use the
season-correct FIP constant. The paired ``*_pa`` sample sizes let the model discount thin
splits.

**Stuff-informed starter priors.** ``xwoba_allowed_eb_stuff``, ``k_pct_eb_stuff`` and
``bb_pct_eb_stuff`` repeat the starter shrinkage with a prior mean moved by the starter's
career Stuff+ entering the start (``gold.pitcher_rolling_plus_metrics``, lag 1): league
rate + slope × (Stuff+ − average starter Stuff+). The slopes are weighted least squares
on starts from seasons up to ``GRADER_LAST_TRAINING_SEASON``, so a new season never moves
them. Stuff+ stabilises far faster than results, so the prior matters most where the
results are thin (a debut, a season opener). Without a Stuff+ history the prior is the
plain league rate.

CLI
---
    python -m src.player_features                   # build all three tables
    python -m src.player_features --table batter    # just one
    python -m src.player_features --check           # data-quality report, no writes

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/player_features.py', 'src/batter_rates.py', 'src/statcast_aggregates.py', 'src/sql_helpers.py', 'src/functions.py', 'src/lightgbm_params.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.player_features'
```

### `TableChoice`

```python
TableChoice = Literal['batter', 'pitcher', 'bullpen']
```

### `LEAGUE_SEASON_CONSTANTS`

```python
LEAGUE_SEASON_CONSTANTS: Final[dict[int, LeagueSeasonConstants]] = {season: LeagueSeasonConstants(league_woba=league_woba, fip_constant=fip_constant) for season, (league_woba, fip_constant) in {2015: (0.313, 3.134), 2016: (0.318, 3.147), 2017: (0.321, 3.158), 2018: (0.315, 3.16), 2019: (0.32, 3.214), 2020: (0.32, 3.191), 2021: (0.314, 3.17), 2022: (0.31, 3.112), 2023: (0.318, 3.255), 2024: (0.31, 3.166), 2025: (0.313, 3.135), 2026: (0.317, 3.105)}.items()}
```

Season constants; extend when new seasons are ingested.

### `PRIORS`

```python
PRIORS: Final[ShrinkagePriors] = ShrinkagePriors()
```

### `BATTER_ZERO_CHECKS`

```python
BATTER_ZERO_CHECKS: Final[tuple[str, ...]] = ('duplicate_grain_rows', 'null_woba_eb', 'first_game_with_season_rate', 'woba_eb_out_of_range')
```

### `PITCHER_ZERO_CHECKS`

```python
PITCHER_ZERO_CHECKS: Final[tuple[str, ...]] = ('duplicate_grain_rows', 'null_xwoba_allowed_eb', 'first_start_with_season_fip', 'xwoba_allowed_eb_out_of_range')
```

### `BULLPEN_ZERO_CHECKS`

```python
BULLPEN_ZERO_CHECKS: Final[tuple[str, ...]] = ('duplicate_grain_rows', 'first_game_with_season_fip', 'negative_bullpen_innings', 'bullpen_fip_out_of_range')
```

## Classes

### `LeagueSeasonConstants`

FanGraphs "guts" constants for one season.

*Bases:* `BaseModel`

**Fields:**

- `league_woba: float` — League wOBA — the shrinkage target for hitters and for xwOBA allowed.
- `fip_constant: float` — Additive constant that puts FIP on the ERA scale.

### `ShrinkagePriors`

Priors and stabilization points for the empirical-Bayes rates.

A stabilization point is the sample size at which an estimate sits halfway between
the prior and the observed rate. League rates are fixed constants rather than
computed from the data, so the priors carry no information about the games they shrink.

*Bases:* `BaseModel`

**Fields:**

- `fallback_league_woba: float = 0.317` — League wOBA for seasons missing from :data:`LEAGUE_SEASON_CONSTANTS`.
- `fallback_fip_constant: float = 3.15`
- `league_strikeout_rate: float = 0.22`
- `league_walk_rate: float = 0.08`
- `league_home_runs_per_fly_ball: float = 0.103`
- `woba_stabilization_pa: int = 200`
- `xwoba_stabilization_pa: int = 150`
- `platoon_stabilization_pa: int = 100`
- `career_stabilization_pa: int = 200`
- `strikeout_rate_stabilization_bf: int = 70`
- `walk_rate_stabilization_bf: int = 170`
- `minimum_bullpen_innings: int = 10` — Rolling relief innings needed before a bullpen rate is published (else NULL).

### `BatterQualityReport`

Leakage and sanity checks on ``gold.batter_game_stats``.

*Bases:* `BaseModel`

**Fields:**

- `rows: int`
- `players: int`
- `duplicate_grain_rows: int`
- `null_woba_eb: int`
- `first_game_with_season_rate: int` — A player's first game must have a NULL season-to-date rate (no prior data).
- `woba_eb_out_of_range: int`

### `PitcherQualityReport`

Leakage and sanity checks on ``gold.pitcher_game_stats``.

*Bases:* `BaseModel`

**Fields:**

- `rows: int`
- `pitchers: int`
- `duplicate_grain_rows: int`
- `null_xwoba_allowed_eb: int`
- `first_start_with_season_fip: int`
- `xwoba_allowed_eb_out_of_range: int`

### `BullpenQualityReport`

Leakage and sanity checks on ``gold.bullpen_game_stats``.

*Bases:* `BaseModel`

**Fields:**

- `rows: int`
- `teams: int`
- `duplicate_grain_rows: int`
- `first_game_with_season_fip: int`
- `negative_bullpen_innings: int`
- `bullpen_fip_out_of_range: int` — Counts only subtraction-bug outliers; small 10–20 IP samples legitimately swing.

## Functions

### `league_constants_cte`

```python
def league_constants_cte() -> SqlText
```

A ``lg(season, lg_woba, cfip)`` VALUES CTE built from :data:`LEAGUE_SEASON_CONSTANTS`.

### `batter_game_stats_sql`

```python
def batter_game_stats_sql(priors: ShrinkagePriors = PRIORS) -> SqlText
```

SELECT for ``gold.batter_game_stats`` (one row per hitter per game with a PA).

Season-to-date and last-N windows reset each season (so the missing 2020 season and
prior-year form never leak in); the career window spans seasons because it is the
shrinkage prior.

### `build_batter_game_stats`

```python
def build_batter_game_stats(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``gold.batter_game_stats`` and return its row count.

### `weighted_slope_sql`

```python
def weighted_slope_sql(x: str, weight: str, count: str, row_filter: str) -> SqlText
```

Aggregate SQL for the weighted least-squares slope of ``count / weight`` on ``x``.

Each row is a rate ``count / weight`` observed on ``weight`` trials, so the weighted
sums need only ``count``: ``Σw·y = Σcount`` and ``Σw·x·y = Σx·count``.

### `pitcher_game_stats_sql`

```python
def pitcher_game_stats_sql(priors: ShrinkagePriors = PRIORS) -> SqlText
```

SELECT for ``gold.pitcher_game_stats`` (one row per starter per game started).

Innings-based rates (FIP, xFIP, HR/9, WHIP, K%, BB%) come from the box-score starter
line — real innings, no approximation; Statcast supplies contact quality and the
platoon split. Windows are per start: season-to-date and last 10 reset by season,
career spans seasons. The ``*_eb_stuff`` columns shift the shrinkage prior by the
starter's career Stuff+ (see the module docstring).

### `build_pitcher_game_stats`

```python
def build_pitcher_game_stats(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``gold.pitcher_game_stats`` and return its row count.

### `bullpen_game_stats_sql`

```python
def bullpen_game_stats_sql(priors: ShrinkagePriors = PRIORS) -> SqlText
```

SELECT for ``gold.bullpen_game_stats`` — a team's rolling relief-corps quality.

Rates are NULL until the rolling relief sample reaches the minimum innings: below
that, a couple of home runs swing FIP wildly, and the model median-fills a NULL the
same way it treats early-season team features.

### `build_bullpen_game_stats`

```python
def build_bullpen_game_stats(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``gold.bullpen_game_stats`` and return its row count.

### `batter_quality_report`

```python
def batter_quality_report(connection: duckdb.DuckDBPyConnection) -> BatterQualityReport
```

Compute :class:`BatterQualityReport` (read-only).

### `pitcher_quality_report`

```python
def pitcher_quality_report(connection: duckdb.DuckDBPyConnection) -> PitcherQualityReport
```

Compute :class:`PitcherQualityReport` (read-only).

### `bullpen_quality_report`

```python
def bullpen_quality_report(connection: duckdb.DuckDBPyConnection) -> BullpenQualityReport
```

Compute :class:`BullpenQualityReport` (read-only).

### `build`

```python
def build(tables: tuple[TableChoice, ...] = ('batter', 'pitcher', 'bullpen')) -> None
```

Build the requested tables and enforce their data-quality gates.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.

## Changes of 2026-10-11

- **Start-time ordering.** Every window of the batter, pitcher and bullpen tables is ordered by
  `game_start, game_pk` (the start time from `silver.games`), so a doubleheader's games roll in the
  order they were played. The batter table's quality check and the pitcher and bullpen checks use the
  same order. About 2,742 batter doubleheader rows changed window membership on the working copy;
  1,015 bullpen team-games changed.
- **Batter rates.** `gold.batter_game_stats` gained 56 columns for the rates in
  `src.batter_rates`: K%, BB%, barrel%, hard-hit%, exit velocity, sweet-spot%, pull-air%, chase%,
  Z-swing%, whiff%, swing% and xBA. Each has `_r15`, `_r30`, `_career` and `_eb` (K%, BB%, barrel% and
  hard-hit% also have the `_std` the table already published, so they add no `_std`). The rates are
  lag-1 and empirically Bayes-shrunk toward a per-season league rate. The batter table's first
  row per season is NULL for every raw rate, as before.
- `build_batter_game_stats` fails before it writes if a season with plate appearances in `silver.pitches`
  has no league row (`LEAGUE_BATTER_RATES`).
- **Build sources.** `SOURCES` lists `src/batter_rates.py` and `src/statcast_aggregates.py` since 2026-10-11.
  Before that a change to a batter rate, a stabilization point or a league rate did not mark
  `gold.batter_game_stats` stale, although the table is built from them.

## Change of 2026-10-11: the empirical-Bayes prior uses earlier seasons only

The career prior behind every `*_eb` column (`woba_eb`, `xwoba_eb`, the batter rate `_eb` columns, and the
pitcher `xwoba_allowed_eb` and `xwoba_allowed_eb_stuff`) was the career window through the previous game, which
includes the same season's earlier games. The season term then shrinks toward that prior, so the season's data
entered twice. The prior now sums earlier seasons only (`RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`
over `season`). `*_career` and `fip_career` are unchanged and still run through the previous game.
Measured on the V2 stumps baseline, paired: selection −0.00008 (interval −0.00033 to +0.00019), confirmation
−0.00008 (−0.00022 to +0.00005). The batter values were checked against an independent pandas recomputation on
every batter-game, and so was every published column of the pitcher table, the Stuff-adjusted columns included
(48,590 starts, no mismatch; `PLAYER_SLOT_FEATURES.md` §6.6).
