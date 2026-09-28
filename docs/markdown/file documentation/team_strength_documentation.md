# `src.team_strength`

## Purpose

Team-strength priors that carry across seasons: a Marcel-style prior and Elo.

Every other team feature is a rolling window that resets each season, so the model has
no view of a team before it has played, and March–May is left out of training. Two
priors fill that gap, both leakage-safe by construction:

1. **Marcel-style run-differential prior.** A team's run differential per game over the
   previous three seasons, weighted 5/4/3 (Tom Tango's Marcel weights) and regressed
   toward league average (0). In season it is blended with the season-to-date run
   differential, so a value exists from the first game and fades as games accumulate.
2. **Elo with a starting-pitcher adjustment** (after FiveThirtyEight's MLB model).
   Ratings update after every game, revert one-third toward 1500 between seasons, and
   give the home side 24 points. Each starter shifts his team's rating by
   ``pitcher_multiplier`` × (his rolling Game Score − his team's rolling starter Game
   Score), using Tango's Game Score v2 from the box-score starter line.

Results come from ``silver.games`` (2016 onward, with the box-score starters) plus
Retrosheet for the seasons the warehouse has no MLB games for (2015 and 2020), so the
priors see every season. Values are recorded *before* each game updates them.

``gold.team_strength``  one row per MLB game: each side's prior and blended run
differential per game, Elo before the game, starter adjustment, and the Elo home-win
probability.

CLI
---
    python -m src.team_strength          # build gold.team_strength
    python -m src.team_strength --check  # data-quality report, no writes
    python -m src.team_strength --tune   # parameter sweeps on seasons <= 2021, no writes

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `SOURCES`

```python
SOURCES: Final[tuple[str, ...]] = ('src/team_strength.py', 'src/teams.py')
```

### `BUILDER_COMMAND`

```python
BUILDER_COMMAND: Final[str] = 'python -m src.team_strength'
```

### `TABLE`

```python
TABLE: Final[str] = 'gold.team_strength'
```

### `LAST_TUNING_SEASON`

```python
LAST_TUNING_SEASON: Final[int] = 2021
```

Parameters are tuned on seasons up to here; later seasons stay out of every choice.

### `MARCEL`

```python
MARCEL: Final[MarcelPriorSettings] = MarcelPriorSettings()
```

### `ELO`

```python
ELO: Final[EloSettings] = EloSettings()
```

### `GAME_COLUMNS`

```python
GAME_COLUMNS: Final[tuple[str, ...]] = ('game_pk', 'season', 'start_time', 'home_team_id', 'away_team_id', 'home_score', 'away_score', 'home_sp_id', 'away_sp_id', 'home_sp_game_score', 'away_sp_game_score')
```

Columns of the chronological game frame the priors are computed from.

### `STRENGTH_METRICS`

```python
STRENGTH_METRICS: Final[tuple[str, ...]] = ('prior_rd_pg', 'strength_rd_pg', 'elo_pre', 'sp_adj')
```

Per-side columns of ``gold.team_strength`` (stored as ``home_*`` / ``away_*``).

### `QUALITY_ZERO_CHECKS`

```python
QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = ('missing_games', 'duplicate_games', 'null_priors', 'first_game_not_prior', 'probability_out_of_range')
```

## Classes

### `MarcelPriorSettings`

The run-differential prior and its in-season blend.

*Bases:* `BaseModel`

**Fields:**

- `season_weights: tuple[float, ...] = (5.0, 4.0, 3.0)` — Weights of the previous seasons, most recent first (Marcel).
- `regression_games: float = 400.0` — League-average (0 run differential) games added to the weighted games.

    In weighted-game units (a full prior season at weight 5 is 810). ``--tune`` on
    seasons <= 2021 (error predicting the next season's run differential per game):
    MSE 0.520 at 200, 0.514 at 400, 0.517 at 700, 0.545 at 1500.
- `blend_games: float = 60.0` — Games of prior mixed with the season-to-date run differential.

    ``--tune`` on seasons <= 2021 (error predicting the rest of the season's run
    differential per game): MSE 0.607 at 30, 0.598 at 45 and 60, 0.607 at 90.

### `EloSettings`

Elo ratings with a starting-pitcher adjustment (FiveThirtyEight-style).

*Bases:* `BaseModel`

**Fields:**

- `mean_rating: float = 1500.0`
- `home_advantage: float = 24.0` — Elo points for the home side (FiveThirtyEight).
- `season_reversion: float = 1 / 3` — Share of each rating's distance from the mean removed between seasons.
- `k_factor: float = 4.5` — Rating points moved per unit of surprise, before the margin multiplier.
- `pitcher_multiplier: float = 2.5` — Elo points per Game Score point of starter-vs-team difference (FiveThirtyEight: 4.7).
- `game_score_decay: float = 0.05` — Weight of the newest start in the rolling Game Scores.
- `league_game_score: float = 50.0` — Starting value of a rolling Game Score (Game Score v2 is scaled to average ~50).
- `margin_of_victory: bool = True` — Scale each update by ``ln(|run margin| + 1)``, damped when the favourite wins
    (FiveThirtyEight's autocorrelation correction), so a blowout moves ratings more.

    Tuning (``--tune``, Elo Brier on 2017-2021 only; 2022-2024 held out):

    * margin of victory with K 4.5: 0.24050 vs 0.24092 without it at K 6 (held-out
      2022-2024: 0.24211 vs 0.24238). The K/multiplier/decay/home-advantage surface is
      flat (top settings within 0.00007), so the existing starter settings were kept.
    * no gain, not adopted: home advantage 16-32; a season-start blend with the Marcel
      prior (Elo already carries the previous seasons); rest (points per day of rest);
      shrinking a starter's rolling Game Score toward his staff's; and replacing or
      supplementing Game Score with pre-game xwOBA-allowed / K-BB% / Stuff+ z-scores (the
      best tuning-period setting was worse on 2022-2024).

### `TeamStrengthQualityReport`

Coverage and sanity checks on ``gold.team_strength``.

*Bases:* `BaseModel`

**Fields:**

- `rows: int`
- `mlb_games: int`
- `missing_games: int`
- `duplicate_games: int`
- `null_priors: int`
- `first_game_not_prior: int` — A team's first game of a season must carry exactly its prior.
- `probability_out_of_range: int`
- `mean_elo: float | None` — Elo is zero-sum, so its average stays at the mean rating.
- `mean_elo_prob_home: float | None`

## Functions

### `game_score_v2`

```python
def game_score_v2(outs: pd.Series[float], strikeouts: pd.Series[float], walks: pd.Series[float], hits: pd.Series[float], runs: pd.Series[float], home_runs: pd.Series[float]) -> pd.Series[float]
```

Tom Tango's Game Score v2: ``40 + 2·outs + K − 2·BB − 2·H − 3·R − 6·HR``.

### `load_games`

```python
def load_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

Every completed regular-season game, oldest first.

MLB games (with starters) come from the warehouse; seasons the warehouse lacks but
Retrosheet has, up to the latest MLB season, are filled from Retrosheet (no starter
lines, so no pitcher adjustment in those games).

### `team_game_rows`

```python
def team_game_rows(games: pd.DataFrame) -> pd.DataFrame
```

One row per (game, team), in game order, with the team's runs scored and allowed.

### `season_totals`

```python
def season_totals(team_games: pd.DataFrame) -> pd.DataFrame
```

Games and run differential per (season, team).

### `marcel_prior`

```python
def marcel_prior(totals: pd.DataFrame, settings: MarcelPriorSettings = MARCEL) -> pd.DataFrame
```

Each team's prior run differential per game for every season it played in.

``sum(w·RD) / (sum(w·G) + regression_games)`` over the previous seasons, so a season
never informs its own prior. A team with no earlier seasons gets 0 (league average).

### `blended_strength`

```python
def blended_strength(team_games: pd.DataFrame, priors: pd.DataFrame, settings: MarcelPriorSettings = MARCEL) -> pd.DataFrame
```

Add ``prior_rd_pg`` and the lag-1 blend with the season-to-date run differential.

``strength_rd_pg = (prior · blend_games + RD so far) / (blend_games + games so far)``,
where "so far" excludes the current game.

### `elo_ratings`

```python
def elo_ratings(games: pd.DataFrame, settings: EloSettings = ELO) -> pd.DataFrame
```

Pre-game Elo, starter adjustments and home-win probability for every game.

One pass in game order. Before each game the stored values are read; after it the
team ratings and the rolling Game Scores are updated, so no game sees its own result.
Team ratings are updated against the starter-adjusted expectation, so a team is not
credited with a win its starter was expected to deliver.

### `team_strength_frame`

```python
def team_strength_frame(games: pd.DataFrame, marcel: MarcelPriorSettings = MARCEL, elo: EloSettings = ELO) -> pd.DataFrame
```

One row per game (every game in ``games``): both sides' priors, Elo and starter shift.

### `build_team_strength`

```python
def build_team_strength(connection: duckdb.DuckDBPyConnection) -> int
```

Materialise ``gold.team_strength`` (MLB games only) and return its row count.

### `quality_report`

```python
def quality_report(connection: duckdb.DuckDBPyConnection) -> TeamStrengthQualityReport
```

Compute :class:`TeamStrengthQualityReport` (read-only).

### `build`

```python
def build() -> None
```

Build ``gold.team_strength`` and enforce its data-quality gates.

### `tune_prior`

```python
def tune_prior(games: pd.DataFrame) -> pd.DataFrame
```

Errors of the prior and the blend against what followed, per parameter value.

``prior_mse`` scores the prior against the season's run differential per game (seasons
with three earlier seasons and a full schedule); ``blend_mse`` scores the in-season
blend against the rest of that season's run differential per game.

### `tune_elo`

```python
def tune_elo(games: pd.DataFrame) -> pd.DataFrame
```

Elo Brier score on seasons 2017..LAST_TUNING_SEASON for a grid of parameters.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
