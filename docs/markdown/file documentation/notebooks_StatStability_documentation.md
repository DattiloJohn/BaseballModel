# `src/notebooks/StatStability.ipynb`

## Purpose

# Stat stabilization and predictive power

How many events a stat needs before it reflects the player rather than noise, and how well a stat predicts the next games or the next season. Everything comes from `src/stat_stability.py`; this notebook only sets parameters and draws charts.

- **Stabilization**: Cronbach's alpha and split-half reliability (Spearman-Brown) vs sample size, over player-seasons (2016-2025, no 2020).
- **Prediction**: Pearson r between a stat over a window (a player's first K games, or a whole season) and a target over the next N games of the season, or the next season.

Every stat is the mean of a per-event value: `ss.available_stats()` lists what you can pass in.

## Cells

### Cell 0 (code)

```python
# Make the repo root importable regardless of where Jupyter set the working
# directory (this notebook lives in src/notebooks/, two levels below the root).
import sys
from pathlib import Path

_repo_root = Path.cwd()
while not (_repo_root / "src").is_dir() and _repo_root != _repo_root.parent:
    _repo_root = _repo_root.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
```

### Cell 1 (markdown)

# Stat stabilization and predictive power

How many events a stat needs before it reflects the player rather than noise, and how well a stat predicts the next games or the next season. Everything comes from `src/stat_stability.py`; this notebook only sets parameters and draws charts.

- **Stabilization**: Cronbach's alpha and split-half reliability (Spearman-Brown) vs sample size, over player-seasons (2016-2025, no 2020).
- **Prediction**: Pearson r between a stat over a window (a player's first K games, or a whole season) and a target over the next N games of the season, or the next season.

Every stat is the mean of a per-event value: `ss.available_stats()` lists what you can pass in.

### Cell 2 (code)

```python
import pandas as pd

from src import stat_stability as ss

pd.set_option("display.width", 160)
ss.available_stats()
```

### Cell 3 (markdown)

## 1. Your own stats

Set the stats and the player type, then run. With `sample_sizes=None` each stat uses a grid up to a season's worth of its own unit (pitches, PA, batted balls, swings, games…). `method="both"` adds the split-half line (dotted) to each panel; `pitch_types=("FF",)` restricts pitch-level stats to four-seamers.

### Cell 4 (code)

```python
from IPython.display import display

ENTITY = "batter"
STATS = ss.available_stats(ENTITY)["name"].tolist()  # every stat defined for batters (62)

curves = ss.stabilization(STATS, ENTITY, method="alpha")

# one panel per stat, 2 per row; dots where alpha first reaches 0.5 and 0.7
ss.plot_stabilization_grid(
    curves,
    method="alpha",
    columns=2,
    panel_size=(6, 4),  # inches per panel (default 3.2 x 2.5)
    title="Reliability",
    subtitle="Batters",
    x_max={"pa": 700, "bip": 400, "pitch": 1400, "game": 60, "swing": 500},
    mark_crossings=True,
)

# sample size at which each stat reaches alpha 0.5 and 0.7 (all 62 rows)
points = pd.concat([ss.stabilization_point(curves, level) for level in (0.5, 0.7)], axis=1)
with pd.option_context("display.max_rows", None):
    display(points)
```

### Cell 5 (code)

```python
PITCHER_STATS = ss.available_stats("pitcher")["name"].tolist()  # every stat defined for pitchers

pitcher_curves = ss.stabilization(PITCHER_STATS, "pitcher", method="alpha")

# one panel per stat, 2 per row; dots where alpha first reaches 0.5 and 0.7
ss.plot_stabilization_grid(
    pitcher_curves,
    method="alpha",
    columns=2,
    panel_size=(6, 4),  # inches per panel (default 3.2 x 2.5)
    title="Reliability",
    subtitle="Pitchers",
    x_max={"pa": 700, "bip": 400, "pitch": 900, "game": 35, "swing": 350},
    mark_crossings=True,
)

# sample size at which each stat reaches alpha 0.5 and 0.7 (every row)
pitcher_points = pd.concat(
    [ss.stabilization_point(pitcher_curves, level) for level in (0.5, 0.7)], axis=1
)
with pd.option_context("display.max_rows", None):
    display(pitcher_points)
```

### Cell 6 (markdown)

## 2. Predicting the next N games

The same players and stats as section 1: `PREDICT_ENTITY` and `PREDICT_STATS` default to `ENTITY` and `STATS`. Set `PREDICT_STATS` to a shorter list to look at a few, or switch both to `"pitcher"` and `PITCHER_STATS`.

Each stat over a player's first K games of a season vs the same stat over his next `HORIZON_GAMES` games. Only player-seasons with at least K + N games count, so every horizon is complete. A pitcher's games are his appearances, so for pitchers use shorter settings such as `HORIZON_GAMES = 10` and `WINDOWS = (3, 5, 10, 15, 20)`. All 62 batter stats take about five minutes.

### Cell 7 (code)

```python
PREDICT_ENTITY = ENTITY  # the same players as section 1
PREDICT_STATS = STATS  # the same stats as section 1, or a shorter list such as ["k_pct", "bb_pct", "xwoba", "woba"]
HORIZON_GAMES = 50
WINDOWS = (5, 10, 20, 40, 60, 81)

next_games = ss.predictive_power(
    PREDICT_STATS, PREDICT_ENTITY, horizon=HORIZON_GAMES, window_games=WINDOWS
)
ss.plot_prediction_grid(
    next_games,
    x="window",
    panel="stat",
    title=f"Predicting the next {HORIZON_GAMES} games",
    subtitle=f"{PREDICT_ENTITY.title()}s, same stat",
)

# correlation by window, one row per stat
with pd.option_context("display.max_rows", None):
    display(
        next_games.pivot(index="stat", columns="window", values="r").loc[PREDICT_STATS].round(3)
    )
```

### Cell 8 (markdown)

## 3. Predicting next season

The same `PREDICT_ENTITY` and `PREDICT_STATS`, a full season vs the next one (consecutive seasons only). `ss.season_to_season` asks each stat for a full season in its own unit (`ss.season_minimum_events`: 300 PA, 1,500 pitches, 200 batted balls, 20 starts...), so stats counted differently are compared on the same playing time.

- `r_same_stat`: the stat against itself next season, how much of it carries over.
- `r_next_xwoba`: the stat against the player's xwOBA next season (xwOBA allowed for pitchers, 300+ PA). For pitchers lower is better, so a strong negative value is a good predictor.

### Cell 9 (code)

```python
same_stat = ss.season_to_season(PREDICT_STATS, PREDICT_ENTITY)
to_xwoba = ss.season_to_season(PREDICT_STATS, PREDICT_ENTITY, target="xwoba", min_target_events=300)

next_season = (
    same_stat.set_index("stat")[["players", "r"]]
    .rename(columns={"r": "r_same_stat"})
    .join(to_xwoba.set_index("stat")["r"].rename("r_next_xwoba"))
)
with pd.option_context("display.max_rows", None):
    display(next_season.sort_values("r_same_stat", ascending=False).round(3))
```
