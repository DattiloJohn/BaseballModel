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
    x_max={"pa": 700, "bip": 400, "pitch": 900, "game": 60, "swing": 350},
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

## 2. Exit Velo and next year's wOBAcon

A hitter's exit velocity summarised by the mean of his top *p*% of batted balls, for every *p*, correlated with next season's wOBAcon, for two sample-size groups.

### Cell 7 (code)

```python
exit_velo = ss.threshold_curve("launch_speed", "wobacon", "batter")
ss.plot_prediction_grid(
    exit_velo,
    x="percentile",
    panel="bin",
    title="Exit Velo and Next Year's wOBAcon",
    subtitle="2016-2025",
    x_label="Exit Velo Threshold (Percentile)",
    y_label="Correlation to Next Year's wOBAcon",
);
```

### Cell 8 (code)

```python
exit_velo.pivot(index="percentile", columns="bin", values="r").idxmax()
```

### Cell 9 (markdown)

## 3. Predicting the next N games

Each stat over a player's first K games of a season vs the same stat (or `target=`) over his next `HORIZON_GAMES` games. Only player-seasons with at least K + N games count, so every horizon is complete.

### Cell 10 (code)

```python
HORIZON_GAMES = 50
WINDOWS = (5, 10, 20, 40, 60, 81)

next_games = ss.predictive_power(
    ["k_pct", "bb_pct", "xwoba", "woba"], "batter", horizon=HORIZON_GAMES, window_games=WINDOWS
)
ss.plot_prediction_grid(
    next_games,
    x="window",
    panel="stat",
    title=f"Predicting the next {HORIZON_GAMES} games",
    subtitle="Batters, same stat",
)
next_games
```

### Cell 11 (markdown)

## 4. Predicting next season

A full season vs the next one (consecutive seasons only): pitchers' Stuff+, Location+, CSW%, K% and xwOBA allowed against next season's xwOBA allowed (300+ PA). `min_window_events` counts each stat's own unit, so the per-start grades (20+ starts) and the pitch-level stats (1,500+ pitches, 300+ PA) each ask for about a full season.

### Cell 12 (code)

```python
common = dict(entity="pitcher", horizon="next_season", target="xwoba", min_horizon_events=300)
next_season = pd.concat(
    [
        ss.predictive_power(["stuff_plus", "location_plus"], min_window_events=20, **common),
        ss.predictive_power(["csw_pct"], min_window_events=1500, **common),
        ss.predictive_power(["k_pct", "xwoba"], min_window_events=300, **common),
    ],
    ignore_index=True,
)
next_season.sort_values("r", ascending=False)
```
