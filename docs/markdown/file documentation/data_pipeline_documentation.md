# `src.data_pipeline`

## Purpose

Team- and game-level feature engineering for the home-win-probability model.

The pipeline turns one row per game (``bronze.mlb_boxscore``) into one row per game of
model features, in three stages:

1. **Team games** — each game is split into a home and an away team row and joined to
   the per-game Statcast aggregates (:mod:`src.statcast_aggregates`).
2. **Rolling team form** — every raw team statistic is averaged over the team's
   previous games (lag = 1, reset each season) and turned into sabermetric rates.
3. **Game blocks** — rolling rates, rest and schedule density, Pythagorean record,
   bullpen usage, starting-pitcher blocks and the cross-season team-strength priors
   (:mod:`src.team_strength`) are joined back onto the game row as
   ``home_*`` / ``away_*`` pairs plus ``*_diff`` = home − away. Game-time weather
   categories and their interactions (:mod:`src.weather`) and the plate umpire's
   tendency with the starters' border shares (:mod:`src.umpire`) come last.

Every feature describes information available before first pitch. Every merge that
adds columns is guarded against key fan-out, so a duplicated key fails loudly instead
of silently inflating the dataset.

``build_game_features()`` returns a :class:`FeatureArtifacts`. For notebooks, the module
also exposes ``game_features``, ``raw_games`` and ``team_games`` as lazily built
attributes (``from src.data_pipeline import game_features``).

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `DateLikeSeries`

```python
DateLikeSeries: TypeAlias = 'pd.Series[str] | pd.Series[pd.Timestamp]'
```

Game dates as loaded (ISO strings) or already parsed (timestamps).

### `DEFAULT_FEATURE_WINDOWS`

```python
DEFAULT_FEATURE_WINDOWS: Final[FeatureWindowSettings] = FeatureWindowSettings()
```

### `RAW_TEAM_GAME_COLUMNS`

```python
RAW_TEAM_GAME_COLUMNS: Final[list[str]] = ['teamBattingH', 'teamBatting2B', 'teamBatting3B', 'teamBattingHR', 'teamBattingBB', 'teamBattingAB', 'teamBattingK', 'teamBattingR', 'teamPitchingH', 'teamPitchingBB', 'teamPitchingK', 'teamPitchingHR', 'teamPitchingIP', 'teamSP_IP', 'teamSP_H', 'teamSP_R', 'teamSP_ER', 'teamSP_BB', 'teamSP_K', 'teamSP_HR', 'teamSP_PC', 'teamSP_STR', 'exit_velocity_sum', 'exit_velocity_nonnull_count', 'launch_angle_sum', 'launch_angle_nonnull_count', 'hit_distance_sc_sum', 'hit_distance_sc_nonnull_count', 'bat_speed_sum', 'bat_speed_nonnull_count', 'swing_length_sum', 'swing_length_nonnull_count', 'hc_x_sum', 'hc_x_nonnull_count', 'hc_y_sum', 'hc_y_nonnull_count', 'plate_x_sum', 'plate_x_nonnull_count', 'plate_z_sum', 'plate_z_nonnull_count', 'release_speed_sum', 'release_speed_nonnull_count', 'is_hard_hit_sum', 'is_barrel_sum', 'is_hr_sum', 'is_in_play_sum', 'is_ground_ball_sum', 'is_line_drive_sum', 'is_fly_ball_sum', 'is_popup_sum', 'batted_events_count', 'pitch_count', 'swing_count', 'whiff_count', 'csw_count', 'sweet_spot_count', 'bat_woba_num', 'bat_woba_den', 'bat_xwoba_num', 'bat_xwobacon_sum', 'bat_xslg_sum', 'bat_xba_sum', 'bat_bip', 'bat_bbe_n', 'bat_pull_air_n', 'bat_lhb_pa', 'bat_rhb_pa', 'bat_pitches', 'bat_pitches_in_zone', 'bat_pitches_out_zone', 'bat_z_swings', 'bat_o_swings', 'bat_swings', 'bat_whiffs', 'pit_pitches', 'pit_pitches_in_zone', 'pit_pitches_out_zone', 'pit_z_swings', 'pit_o_swings', 'pit_swings', 'pit_whiffs', 'pit_ev_sum', 'pit_bip', 'pit_hard_sum', 'pit_barrel_sum'] + [f'{component}_{suffix}' for component in (*BATTING_OFFENSE_SPLIT_COMPONENTS, *BATTING_DISCIPLINE_SPLIT_COMPONENTS, *TEAM_GAME_SPLIT_COMPONENTS) for suffix in ('vsL', 'vsR')]
```

Raw per-team-game columns that receive lagged rolling averages.

### `PLATOON_SPLIT_METRICS`

```python
PLATOON_SPLIT_METRICS: Final[list[str]] = ['teamwOBA', 'teamxwOBA', 'teamxwOBACON', 'teamxwOBAminuswOBA', 'teamxSLG', 'teamxBA', 'teamBatZonePct', 'teamBatZSwingPct', 'teamBatChasePct', 'teamBatSwingPct', 'teamBatWhiffPct', 'teamPullAirRate', 'teamBattingSweetSpotRate', 'teamBattingCSWRate', 'teamAvgEV', 'teamHardHit', 'teamBarrel', 'teamGBRate']
```

Batting rates split by opposing-pitcher hand and matched to the opposing starter.

### `ROLLING_TEAM_METRICS`

```python
ROLLING_TEAM_METRICS: Final[list[str]] = ['teamBattingR', 'teamOBP', 'teamSLG', 'teamAVG', 'teamOPS', 'teamBABIP', 'teamISO', 'teamKPct', 'teamBBPct', 'teamHRRate', 'teamRunsPerAB', 'teamwOBA', 'teamxwOBA', 'teamxwOBACON', 'teamxwOBAminuswOBA', 'teamxSLG', 'teamxBA', 'teamBatZonePct', 'teamBatZSwingPct', 'teamBatChasePct', 'teamBatSwingPct', 'teamBatWhiffPct', 'teamPitZonePct', 'teamPitZSwingPct', 'teamPitChasePct', 'teamPitSwingPct', 'teamPitWhiffPct', 'teamPitchAvgEV', 'teamPitchHardHit', 'teamPitchBarrel', 'teamLHBfrac', 'teamPullAirRate', 'teamBattingSweetSpotRate', 'teamBattingCSWRate', 'teamBattingPitchesPerPA', 'teamPitchingWHIP', 'teamPitchingFIP', 'teamPitchingKPct', 'teamPitchingBBPct', 'teamPitchingKBB', 'teamPitchingHRPer9', 'teamPitchingHitsPerNine', 'teamAvgEV', 'teamAvgLA', 'teamAvgDist', 'teamHardHit', 'teamBarrel', 'teamGBRate', 'teamLDRate', 'teamFBRate', 'teamPopupRate', 'teamInPlayRate', 'teamSP_WHIP', 'teamSP_FIP', 'teamSP_KPct', 'teamSP_BBPct', 'teamSP_StrPct', 'teamSP_PPI']
```

Derived rolling metrics pivoted to home/away/diff columns on each game.

### `SP_PLUS_METRICS`

```python
SP_PLUS_METRICS: Final[list[str]] = ['rolling_stuff_plus_3', 'rolling_stuff_plus_5', 'rolling_stuff_plus_10', 'rolling_stuff_plus_season', 'rolling_stuff_plus_career', 'rolling_location_plus_3', 'rolling_location_plus_5', 'rolling_location_plus_10', 'rolling_location_plus_season', 'rolling_location_plus_career']
```

Starter Stuff+/Location+ columns taken from ``gold.pitcher_rolling_plus_metrics``.

### `SP_TUNNEL_METRICS`

```python
SP_TUNNEL_METRICS: Final[list[str]] = ['rolling_overall_tunnel_score_5', 'rolling_overall_tunnel_score_10', 'rolling_overall_tunnel_score_season', 'rolling_weighted_tunnel_score_season', 'rolling_fb_slider_tunnel_season', 'rolling_fb_change_tunnel_season', 'rolling_fb_curve_tunnel_season', 'rolling_fb_splitter_tunnel_season', 'rolling_late_break_score_season', 'rolling_trajectory_similarity_season']
```

Curated starter tunneling columns taken from ``gold.pitch_tunnel_rolling``.

### `LINEUP_SD_METRICS`

```python
LINEUP_SD_METRICS: Final[list[str]] = ['lineup_decision_quality_plus_season', 'lineup_decision_quality_plus_10', 'lineup_decision_quality_plus_45', 'lineup_chase_decision_plus_season', 'lineup_chase_decision_plus_45', 'lineup_two_strike_decision_plus_season', 'lineup_two_strike_decision_plus_45', 'lineup_take_quality_plus_season', 'lineup_take_quality_plus_45']
```

Lineup Swing Decision+ columns taken from ``gold.swing_decision_lineup``.

### `TEAM_STRENGTH_METRICS`

```python
TEAM_STRENGTH_METRICS: Final[list[str]] = ['prior_rd_pg', 'strength_rd_pg', 'elo_pre', 'sp_adj']
```

Per-side columns taken from ``gold.team_strength`` (stored there as ``home_*``/``away_*``).

### `NIGHT_GAME_START_HOUR_EASTERN`

```python
NIGHT_GAME_START_HOUR_EASTERN: Final[int] = 17
```

### `PYTHAGENPAT_EXPONENT`

```python
PYTHAGENPAT_EXPONENT: Final[float] = 0.287
```

### `PYTHAGOREAN_MIN_GAMES`

```python
PYTHAGOREAN_MIN_GAMES: Final[int] = 5
```

### `XERA_LEAGUE_WOBA`

```python
XERA_LEAGUE_WOBA: Final[float] = 0.32
```

### `XERA_LEAGUE_ERA`

```python
XERA_LEAGUE_ERA: Final[float] = 4.3
```

### `XERA_RUNS_PER_WOBA_POINT`

```python
XERA_RUNS_PER_WOBA_POINT: Final[float] = 30.0
```

### `INCHES_PER_FOOT`

```python
INCHES_PER_FOOT: Final[float] = 12.0
```

## Classes

### `FeatureWindowSettings`

Window lengths for the rolling features (tuned with ``src.tune_windows``).

*Bases:* `BaseModel`

**Fields:**

- `team_window: int = 45` — Team rolling-average window, in games.
- `starter_window: int = 45` — Starting-pitcher Statcast and platoon windows, in starts.
- `bullpen_windows: tuple[int, ...] = (3, 5, 7)` — Bullpen innings-usage windows, in games.
- `rest_windows: tuple[int, ...] = (1, 7, 10, 14)` — Schedule-density windows, in days.
- `pythagorean_window: int = 45` — Runs scored/allowed window for Pythagenpat, in games (not part of the window sweep).

### `FeatureArtifacts`

The frames produced by :func:`build_game_features`.

*Bases:* `BaseModel`

**Fields:**

- `game_features: pd.DataFrame` — One row per game: identifiers, box-score columns and every engineered feature.
- `raw_games: pd.DataFrame` — One row per game as loaded from ``bronze.mlb_boxscore`` (innings converted).
- `team_games: pd.DataFrame` — One row per team-game before rolling, joined to the Statcast aggregates.

### `MergeFanOutError`

Raised when a merge changes the row count because a join key is duplicated.

*Bases:* `RuntimeError`

## Functions

### `assert_no_fan_out`

```python
def assert_no_fan_out(frame: pd.DataFrame, expected_rows: int, label: str) -> None
```

Raise :class:`MergeFanOutError` if a merge changed the row count.

### `load_raw_games`

```python
def load_raw_games(connection: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]
```

Load the box-score games and the per-team-game Statcast aggregate.

Innings pitched are converted from baseball notation once, here, so every
innings-denominated rate downstream divides by real innings. Rows are sorted
chronologically because the notebooks' train/test split relies on row order.

Returns:
    ``(raw_games, team_game_statcast)``.

### `build_team_games`

```python
def build_team_games(raw_games: pd.DataFrame, team_game_statcast: pd.DataFrame, connection: duckdb.DuckDBPyConnection, use_gold_cache: bool = True) -> pd.DataFrame
```

Reshape game rows into one row per team-game and attach the Statcast aggregates.

### `add_team_rolling_features`

```python
def add_team_rolling_features(team_games: pd.DataFrame, window: int = DEFAULT_FEATURE_WINDOWS.team_window) -> pd.DataFrame
```

Add lagged rolling averages of every raw team statistic and the derived rates.

### `join_team_rolling_metrics`

```python
def join_team_rolling_metrics(game_features: pd.DataFrame, team_games: pd.DataFrame, metrics: Sequence[str], add_diff: bool = True) -> pd.DataFrame
```

Attach each team's rolling ``<metric>_rolling_avg`` as ``away_*`` then ``home_*`` columns.

Teams are matched on ``team_id`` (not name), so franchise renames cannot break the join.

### `join_team_features`

```python
def join_team_features(game_features: pd.DataFrame, team_rows: pd.DataFrame, feature_columns: Sequence[str], label: str) -> pd.DataFrame
```

Attach per-team rows (keyed by ``game_id`` and ``team_name``) as home/away/diff columns.

### `join_starter_features`

```python
def join_starter_features(game_features: pd.DataFrame, raw_games: pd.DataFrame, starter_rows: pd.DataFrame, pitcher_column: str, feature_columns: Sequence[str], label: str, add_diff: bool = True) -> pd.DataFrame
```

Attach per-(game, pitcher) rows for each game's home and away starter.

Starters are identified by the box-score ``homeSP_ID`` / ``awaySP_ID``, so relief
appearances never enter.

### `add_rest_days`

```python
def add_rest_days(game_features: pd.DataFrame, team_games: pd.DataFrame, windows: Sequence[int] = DEFAULT_FEATURE_WINDOWS.rest_windows) -> pd.DataFrame
```

Add rest days, games in the last N days, back-to-back streak and day-after-night flags.

Calendar dates are Eastern (`calendar_dates`), the day the game was played. The schedule and the starter rest
days used the UTC date before 2026-10-11, which moved every game starting at 8 pm Eastern or later to the next
day. Changed on 2026-10-11: rest, density (`games_last_Nd`), streak and day-after-night for about 28% of
team-games; starter rest for about 36% of starts. Paired on the V2 stumps baseline, against the UTC date, the change
is +0.00003 [−0.00008, +0.00014] on selection and 0.00000 [−0.00004, +0.00004] on confirmation: both intervals span
zero. `_recent_game_counts` is now computed over row positions per team (a grouped `apply` returned a differently
shaped result when all teams had the same number of games), and matches a brute-force count on every team-date.
Share of team-games whose value changed, against the UTC date: `games_last_1d` 19.1%, `games_last_7d` 31.5%,
`rest_days` 25.5%, `consecutive_games_streak` 46.3%, `day_after_night` 9.6%. (`games_last_3d`, 29.5%, is from the
earlier 1/3/7-day run; the published windows are 1, 7, 10 and 14.) The night-game flag (`is_night`) is unchanged.

`_team_schedule` orders each team's games by first-pitch time, then `game_id`. Two games of a doubleheader share a
calendar date, and their game pks are not always in the order played, so the date alone cannot order them. The
pipeline already passes the rows in start order (`build_team_games` sorts by the boxscore timestamp), so the sort
changes no stored value: the stored table matches the start-time computation on every team-game. The sort makes the
function correct for any input order; `tests/test_schedule_dates.py` covers a doubleheader whose game pks run against
start time.

### `add_starter_rest_days`

```python
def add_starter_rest_days(game_features: pd.DataFrame, raw_games: pd.DataFrame) -> pd.DataFrame
```

Add each starting pitcher's days since his previous start (home/away/diff).

The timeline spans a pitcher's home and away starts and resets each season, so a
season opener is ``NaN`` rather than an off-season-length gap. The gap to the
previous start is known before first pitch, so no lag is needed.

### `add_pythagorean_win_percentage`

```python
def add_pythagorean_win_percentage(game_features: pd.DataFrame, raw_games: pd.DataFrame, window: int = DEFAULT_FEATURE_WINDOWS.pythagorean_window) -> pd.DataFrame
```

Add each team's rolling Pythagenpat expected win% and the home−away difference.

``exponent = ((RS + RA) / G) ** 0.287`` and ``win% = RS^exp / (RS^exp + RA^exp)``,
with RS/RA summed over the previous ``window`` games of the season (the current game
excluded), which regresses out won-lost luck.

### `add_bullpen_usage`

```python
def add_bullpen_usage(game_features: pd.DataFrame, team_games: pd.DataFrame, windows: Sequence[int] = DEFAULT_FEATURE_WINDOWS.bullpen_windows) -> pd.DataFrame
```

Add rolling bullpen innings (team innings minus starter innings), lagged one game.

### `add_starter_statcast`

```python
def add_starter_statcast(game_features: pd.DataFrame, raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection, window: int = DEFAULT_FEATURE_WINDOWS.starter_window, use_gold_cache: bool = True) -> pd.DataFrame
```

Add rolling starting-pitcher stuff and contact metrics (home/away/diff).

### `add_starter_stuff_plus`

```python
def add_starter_stuff_plus(game_features: pd.DataFrame, raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Add each starter's rolling Stuff+/Location+ (no-op when the gold table is not built).

### `add_starter_tunneling`

```python
def add_starter_tunneling(game_features: pd.DataFrame, raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Add each starter's rolling tunneling scores (no-op when the gold table is not built).

### `add_lineup_swing_decision`

```python
def add_lineup_swing_decision(game_features: pd.DataFrame, raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Add each side's lineup Swing Decision+ (no-op when the gold table is not built).

### `add_team_strength`

```python
def add_team_strength(game_features: pd.DataFrame, raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Add the cross-season team-strength priors (no-op when the gold table is not built).

Each side's Marcel-style run-differential prior and its in-season blend, pre-game Elo
and starter adjustment (as ``home_*`` / ``away_*`` / ``*_diff``), plus ``elo_prob_home``.
Unlike the rolling blocks these are populated from each team's first game of a season.

### `add_weather`

```python
def add_weather(game_features: pd.DataFrame, raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Add the game-time weather categories and their interactions (:mod:`src.weather`).

No-op when ``gold.game_weather`` is not built. Adds the 0/1 temperature and wind
indicators, the matchup power gap, and each indicator × the power gap and × the Elo
log-odds (so it runs after :func:`add_team_strength`).

### `add_umpire`

```python
def add_umpire(game_features: pd.DataFrame, raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Add the plate umpire's pre-game tendency and the starters' border shares (:mod:`src.umpire`).

No-op when ``gold.umpire_game`` or ``gold.starter_edge_share`` is not built. Adds the
five category indicators, the umpire score, each starter's pre-game border share,
their gap (home − away) and the score × gap interaction.

### `add_starter_lineup_matchup`

```python
def add_starter_lineup_matchup(game_features: pd.DataFrame, raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection, window: int = DEFAULT_FEATURE_WINDOWS.starter_window, use_gold_cache: bool = True) -> pd.DataFrame
```

Add each starter's projected xwOBA allowed against the lineup he faces.

``projected = xwOBA_vsL · opponent_LHB_share + xwOBA_vsR · (1 − opponent_LHB_share)``.
Both inputs are lagged. ``sp_matchup_xwOBA_diff`` is away − home, so a positive value
means the away starter is expected to be hit harder — favouring the home team.
Requires the ``*_teamLHBfrac_rolling_avg`` columns already on ``game_features``.

### `add_batting_platoon_matchup`

```python
def add_batting_platoon_matchup(game_features: pd.DataFrame, team_games: pd.DataFrame, raw_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame
```

Add each Statcast batting rate matched to the hand of the opposing starter.

For each metric in :data:`PLATOON_SPLIT_METRICS` the home offense's vs-hand split is
chosen by the away starter's hand (and vice versa) and differenced into
``<metric>_vsSPhand_rolling_avg_diff``. The per-hand columns are intermediates and are
dropped. When a starter's hand is unknown the matched value is ``NaN``.

### `build_game_features`

```python
def build_game_features(windows: FeatureWindowSettings = DEFAULT_FEATURE_WINDOWS, connection: duckdb.DuckDBPyConnection | None = None, use_gold_cache: bool = True) -> FeatureArtifacts
```

Run the full feature pipeline.

Args:
    windows: Rolling-window lengths.
    connection: Warehouse connection to reuse (DuckDB refuses a second handle to an
        open file with a different configuration). ``None`` opens the warehouse.
    use_gold_cache: Read the lazily materialised gold aggregates when current.

Returns:
    The game features plus the intermediate raw-game and team-game frames.

### `get_feature_artifacts`

```python
def get_feature_artifacts(refresh: bool = False) -> FeatureArtifacts
```

Build the feature artifacts once per process and return the cached result.

## Unclear / Needs Follow-up

- **`PYTHAGENPAT_EXPONENT = 0.287`** (used in `add_pythagorean_win_percentage`): the
  file gives no source or derivation for this exponent. (Checked 2026-09-25: 0.287 is the
  published Smyth/"Patriot" Pythagenpat value; a one-line source comment in the code would
  resolve this item.) "Pythagenpat" is a known
  sabermetric refinement of the classic Pythagorean win-expectancy formula (the
  exponent is estimated from runs-per-game rather than fixed at 2), and 0.287 sits in
  the range published for it, but nothing here says whose estimate this is, over what
  data it was fit, or why this constant rather than computing the exponent from the
  data the warehouse already has.
- **`XERA_LEAGUE_WOBA = 0.320`, `XERA_LEAGUE_ERA = 4.30`, `XERA_RUNS_PER_WOBA_POINT = 30.0`**
  (used in `_starter_statcast_metrics` to rescale xwOBA allowed onto an ERA-like
  scale): the neighboring comment explains that the mapping only needs to be
  *monotonic* (models use the ordering, not the scale) and calls the result
  "cosmetic" — that justifies not caring about precision, but not where these three
  specific anchor numbers came from, which season(s) they're meant to represent, or
  why they're hardcoded rather than computed from `LEAGUE_SEASON_CONSTANTS`
  (`player_features.py`), which already carries a real per-season league wOBA and FIP
  constant sourced from FanGraphs. The two constant sets could plausibly drift apart
  as more seasons are added to one but not the other.
