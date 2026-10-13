# `src.backtest`

## Purpose

Season out-of-sample predictions and a value-bet backtest against the closing line.

The protocol matches the matching fold of :func:`src.run_models.walk_forward_validation`:
train on every earlier season, calibrate on the tail of that data, predict every game of
the test season. Bets are then placed against the multi-book consensus closing line
(``platinum.game_odds``, written by ``src.odds_api_close``): for each game, the side whose
model probability beats the book's vig-included implied probability by more than
``min_edge``, a flat stake, settled at the consensus decimal odds.

``platinum.game_odds`` holds the Odds API closing lines, which start in 2024. A season before
that has no closing line there; the SBR closes for 2021-2023 are in
``archive.platinum_game_odds``.

## Constants

### `ODDS_COLUMNS`

```python
ODDS_COLUMNS: Final[list[str]] = ['gamePk', 'home_score', 'away_score', 'close_home_dec', 'close_away_dec', 'close_home_prob_novig', 'n_books', 'odds_match_conf']
```

## Classes

### `BacktestSettings`

Stake, the calibrated probability band and the edge thresholds to report.

*Bases:* `BaseModel`

**Fields:**

- `test_season: int = 2024`
- `stake: float = 100.0`
- `band_low: float = 0.4`
- `band_high: float = 0.6` — Home-win probability band where the model is calibrated.
- `min_edges: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1)`

### `BacktestResultRow`

Outcome of betting every qualifying game at one edge threshold.

*Bases:* `BaseModel`

**Fields:**

- `min_edge: float`
- `n_bets: int`
- `record: str` — ``wins-losses``.
- `win_pct: float`
- `profit: float`
- `roi_pct: float`

## Functions

### `out_of_sample_predictions`

```python
def out_of_sample_predictions(model_frame: pd.DataFrame, feature_columns: Sequence[str], test_season: int, estimator_builder: EstimatorBuilder = build_calibrated_ensemble) -> pd.DataFrame
```

Home-win probability for every ``test_season`` game from a model trained on earlier seasons.

Returns:
    Columns ``gamePk, p_home``.

### `load_game_odds`

```python
def load_game_odds(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

``platinum.game_odds`` as written by ``src.odds_api_close``.

### `bettable_games`

```python
def bettable_games(predictions: pd.DataFrame, game_odds: pd.DataFrame) -> pd.DataFrame
```

Predictions joined to matched closing odds, with the home-win outcome.

Raises:
    ValueError: If there are predictions but none of their games has a closing line. A
        backtest on no games would report NaN for every figure; the usual cause is a season
        before 2024, which ``platinum.game_odds`` does not cover.

### `in_probability_band`

```python
def in_probability_band(games: pd.DataFrame, settings: BacktestSettings) -> pd.Series[bool]
```

Games whose predicted home-win probability lies in the calibrated band.

### `value_bets`

```python
def value_bets(games: pd.DataFrame, min_edge: float, stake: float, band: tuple[float, float] | None = None) -> BacktestResultRow
```

Bet the side with the larger positive edge over the implied probability, per game.

Args:
    games: From :func:`bettable_games`.
    min_edge: Edge a side must exceed to be bet.
    stake: Flat stake per bet.
    band: Optional ``(low, high)`` home-probability band restricting the games.

### `value_bet_table`

```python
def value_bet_table(games: pd.DataFrame, settings: BacktestSettings, use_band: bool = True) -> pd.DataFrame
```

:func:`value_bets` at every threshold in ``settings.min_edges``.

### `bet_all_home_roi_pct`

```python
def bet_all_home_roi_pct(games: pd.DataFrame, stake: float) -> float
```

ROI (%) of betting every home team — the naive baseline.
