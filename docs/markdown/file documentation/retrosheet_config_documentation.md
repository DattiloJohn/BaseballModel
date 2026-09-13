# `src.retrosheet.config`

## Purpose

Retrosheet source configuration: seasons, URLs, expected sizes and the game-log layout.

Everything another module might need to know about Retrosheet lives here, so the rest
of the package has no magic field indices. Team-code maps live in :mod:`src.teams`;
filesystem locations come from :mod:`src.config`.

## Constants

### `RAW_DIR`

```python
RAW_DIR: Final[Path] = get_settings().paths.retrosheet_raw_dir
```

### `PROCESSED_DIR`

```python
PROCESSED_DIR: Final[Path] = get_settings().paths.retrosheet_processed_dir
```

### `REPORTS_DIR`

```python
REPORTS_DIR: Final[Path] = PROCESSED_DIR / 'reports'
```

### `EVENTS_DIR`

```python
EVENTS_DIR: Final[Path] = RAW_DIR / 'events'
```

### `FIRST_SEASON`

```python
FIRST_SEASON: Final[int] = 2015
```

### `LAST_SEASON`

```python
LAST_SEASON: Final[int] = 2025
```

### `SEASONS`

```python
SEASONS: Final[tuple[int, ...]] = tuple(range(FIRST_SEASON, LAST_SEASON + 1))
```

### `GAMELOG_URL_TEMPLATE`

```python
GAMELOG_URL_TEMPLATE: Final[str] = 'https://www.retrosheet.org/gamelogs/gl{season}.zip'
```

### `EVENTS_URL_TEMPLATE`

```python
EVENTS_URL_TEMPLATE: Final[str] = 'https://www.retrosheet.org/events/{season}eve.zip'
```

### `FULL_SEASON_GAMES`

```python
FULL_SEASON_GAMES: Final[int] = 2430
```

30 teams x 162 games / 2.

### `SHORTENED_SEASON_GAMES`

```python
SHORTENED_SEASON_GAMES: Final[dict[int, int]] = {2020: 900}
```

2020 was a 60-game season.

### `EXPECTED_GAMES`

```python
EXPECTED_GAMES: Final[dict[int, int]] = {season: SHORTENED_SEASON_GAMES.get(season, FULL_SEASON_GAMES) for season in SEASONS}
```

Approximate games per season.

### `INCOMPLETE_SEASON_TOLERANCE`

```python
INCOMPLETE_SEASON_TOLERANCE: Final[float] = 0.1
```

Flag a season whose game count is more than 10% below expected.

### `GAMELOG_FIELDS`

```python
GAMELOG_FIELDS: Final[dict[str, int]] = {'date': 0, 'doubleheader': 1, 'day_of_week': 2, 'away_team': 3, 'away_league': 4, 'away_game_number': 5, 'home_team': 6, 'home_league': 7, 'home_game_number': 8, 'away_score': 9, 'home_score': 10, 'length_outs': 11, 'day_night': 12, 'completion_info': 13, 'forfeit_info': 14, 'protest_info': 15, 'park_id': 16, 'attendance': 17, 'duration_minutes': 18, 'away_line_score': 19, 'home_line_score': 20, 'ump_hp_id': 77, 'ump_hp_name': 78, 'ump_1b_id': 79, 'ump_1b_name': 80, 'ump_2b_id': 81, 'ump_2b_name': 82, 'ump_3b_id': 83, 'ump_3b_name': 84, 'ump_lf_id': 85, 'ump_lf_name': 86, 'ump_rf_id': 87, 'ump_rf_name': 88, 'away_manager_id': 89, 'away_manager_name': 90, 'home_manager_id': 91, 'home_manager_name': 92, 'winning_pitcher_id': 93, 'winning_pitcher_name': 94, 'losing_pitcher_id': 95, 'losing_pitcher_name': 96, 'save_pitcher_id': 97, 'save_pitcher_name': 98, 'gw_rbi_id': 99, 'gw_rbi_name': 100, 'away_sp_id': 101, 'away_sp_name': 102, 'home_sp_id': 103, 'home_sp_name': 104, 'additional_info': 159, 'acquisition_info': 160}
```

### `OFFENSE_STAT_KEYS`

```python
OFFENSE_STAT_KEYS: Final[tuple[str, ...]] = ('AB', 'H', '2B', '3B', 'HR', 'RBI', 'SH', 'SF', 'HBP', 'BB', 'IBB', 'SO', 'SB', 'CS', 'GIDP', 'CI', 'LOB')
```

### `PITCHING_STAT_KEYS`

```python
PITCHING_STAT_KEYS: Final[tuple[str, ...]] = ('pitchers_used', 'individual_ER', 'team_ER', 'WP', 'balks')
```

### `DEFENSE_STAT_KEYS`

```python
DEFENSE_STAT_KEYS: Final[tuple[str, ...]] = ('PO', 'A', 'E', 'passed_balls', 'DP', 'TP')
```

Per-team stat blocks, in game-log order: offense, then pitching, then defense.

### `AWAY_STAT_BLOCK_START`

```python
AWAY_STAT_BLOCK_START: Final[int] = 21
```

### `HOME_STAT_BLOCK_START`

```python
HOME_STAT_BLOCK_START: Final[int] = 49
```

### `AWAY_STAT_FIELDS`

```python
AWAY_STAT_FIELDS: Final[dict[str, int]] = team_stat_fields(AWAY_STAT_BLOCK_START)
```

Field indices 21..48.

### `HOME_STAT_FIELDS`

```python
HOME_STAT_FIELDS: Final[dict[str, int]] = team_stat_fields(HOME_STAT_BLOCK_START)
```

Field indices 49..76.

### `AWAY_LINEUP_START`

```python
AWAY_LINEUP_START: Final[int] = 105
```

Nine (player id, name, position) triples: fields 105..131.

### `HOME_LINEUP_START`

```python
HOME_LINEUP_START: Final[int] = 132
```

Fields 132..158.

### `LINEUP_SLOTS`

```python
LINEUP_SLOTS: Final[int] = 9
```

### `UMPIRE_POSITIONS`

```python
UMPIRE_POSITIONS: Final[tuple[str, ...]] = ('hp', '1b', '2b', '3b', 'lf', 'rf')
```

## Classes

*(none)*

## Functions

### `team_stat_fields`

```python
def team_stat_fields(block_start: int) -> dict[str, int]
```

Map ``bat_*``/``pit_*``/``fld_*`` stat names to their absolute field index.

### `ensure_dirs`

```python
def ensure_dirs() -> None
```

Create the raw, processed and report directories (idempotent).
