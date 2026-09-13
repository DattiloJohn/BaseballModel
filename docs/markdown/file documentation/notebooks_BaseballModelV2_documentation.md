# `src/notebooks/BaseballModelV2.ipynb`

## Purpose

# MLB home-win model — V2 feature set

V1 without the starter-rest feature and the season/10-game Swing Decision+ columns,
plus every numeric column of `platinum.lineup_features`: slot-weighted projected lineup
wOBA/xwOBA, platoon-aware splits against the opposing starter, `home_SP_*`/`away_SP_*`
blocks, bullpen differences and the flagship `net_matchup_woba` (all lag-1).

A batting platoon-matchup block (each team's Statcast offense vs the opposing starter's
hand) was tested and dropped: walk-forward Brier was a wash (+0.00004). The pipeline still
builds the `*_vsSPhand_rolling_avg_diff` columns (`data_pipeline.PLATOON_SPLIT_METRICS`).

Kernel: the framework Python 3.12 (`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`).
Every model is scored by **Brier score** (lower is better).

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

# MLB home-win model — V2 feature set

V1 without the starter-rest feature and the season/10-game Swing Decision+ columns,
plus every numeric column of `platinum.lineup_features`: slot-weighted projected lineup
wOBA/xwOBA, platoon-aware splits against the opposing starter, `home_SP_*`/`away_SP_*`
blocks, bullpen differences and the flagship `net_matchup_woba` (all lag-1).

A batting platoon-matchup block (each team's Statcast offense vs the opposing starter's
hand) was tested and dropped: walk-forward Brier was a wash (+0.00004). The pipeline still
builds the `*_vsSPhand_rolling_avg_diff` columns (`data_pipeline.PLATOON_SPLIT_METRICS`).

Kernel: the framework Python 3.12 (`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`).
Every model is scored by **Brier score** (lower is better).

### Cell 2 (code)

```python
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import backtest, feature_sets, reporting
from src.calibration_metrics import calibration_summary, calibration_table
from src.data_pipeline import get_feature_artifacts
from src.run_models import N_JOBS, SEED, run_all_models, walk_forward_validation
from src.warehouse import connect

warnings.filterwarnings("ignore")
FEATURE_SET_VERSION = "v2"
```

### Cell 3 (markdown)

## 1. Data and feature set

`prepare_model_frame` drops March–May (their rolling features rest on too few games) and
adds the `is_win_home` label. The feature set is checked against the warehouse's
pre-first-pitch allowlist (`meta.feature_columns`) before anything is trained.

### Cell 4 (code)

```python
game_features = get_feature_artifacts().game_features
with connect(read_only=True) as connection:
    lineup_features = connection.execute("SELECT * FROM platinum.lineup_features").df()
    game_odds = backtest.load_game_odds(connection)
    allowed_columns = feature_sets.load_allowed_feature_columns(connection)
lineup_columns = feature_sets.lineup_feature_columns(lineup_features)
print(f"loaded {len(lineup_features):,} games x {len(lineup_columns)} lineup features")

model_frame = feature_sets.prepare_model_frame(game_features, lineup_features)
feature_set = feature_sets.build_feature_set(FEATURE_SET_VERSION, lineup_columns)
feature_sets.require_pre_game_features(feature_set, allowed_columns, lineup_columns)
columns = list(feature_set.columns)
labels = model_frame[feature_sets.LABEL_COLUMN]
model_frame
```

### Cell 5 (markdown)

## 2. Model search on a time-ordered 60/40 split

`run_all_models` searches every family, calibrates each, builds the booster ensemble and
fits base-rate shrinkage. The winner is picked on the test set, so its test Brier is
optimistic — walk-forward (section 4) is the honest estimate.

### Cell 6 (code)

```python
x = model_frame[columns]
x_train, x_test, y_train, y_test = train_test_split(
    x, labels, test_size=0.4, random_state=SEED, shuffle=False
)
train_medians = x_train.median()
x_train = x_train.fillna(train_medians).fillna(0)
x_test = x_test.fillna(train_medians).fillna(0)

search = run_all_models(x_train, x_test, y_train, y_test)
leaderboard = reporting.print_model_search_report(search, x_train, x_test, y_train, y_test)
```

### Cell 7 (markdown)

## 3. Calibration

`calibration_summary`: Brier with its Murphy decomposition, ECE and MCE per model, with the
market closing line as a reference (odds start in 2021, so earlier test games drop out of
that row). `calibration_table`: the per-bin reliability curve with counts and binomial
standard errors — read `n` and `gap_sigma` before believing a gap.

### Cell 8 (code)

```python
summary = calibration_summary(y_test, search.models, features=x_test, n_bins=10)

test_game_ids = pd.DataFrame({"gamePk": model_frame.loc[x_test.index, "gamePk"].to_numpy()})
market_close = test_game_ids.merge(
    game_odds[["gamePk", "close_home_prob_novig"]], on="gamePk", how="left"
)["close_home_prob_novig"].to_numpy()
has_market_line = ~np.isnan(market_close)
if has_market_line.sum():
    market_summary = calibration_summary(
        y_test[has_market_line], {"Market close": market_close[has_market_line]}, n_bins=10
    )
    summary = (
        pd.concat([summary, market_summary], ignore_index=True)
        .sort_values("brier")
        .reset_index(drop=True)
    )

reliability_curve = calibration_table(y_test, search.models, features=x_test, n_bins=100)
reporting.print_calibration_report(
    summary, reliability_curve, search.best_model_name, int(has_market_line.sum()), len(y_test)
)
```

### Cell 9 (code)

```python
columns
```

### Cell 10 (markdown)

## 4. Walk-forward validation

Season by season with an expanding window: train on every earlier season, calibrate on the
tail of that data, score the held-out season. Shows whether the edge is stable year to
year or one lucky split.

### Cell 11 (code)

```python
walk_forward = walk_forward_validation(
    model_frame[columns], labels, model_frame[feature_sets.SEASON_COLUMN], min_train_seasons=1
)
reporting.print_walk_forward(walk_forward, labels)
```

### Cell 12 (markdown)

## 5. Feature importance

Split importances of the tree families, their consensus, and permutation importance on the
test set for every model (Brier improvement when a feature is present; negative values are
features that hurt).

### Cell 13 (code)

```python
tree_importances = reporting.tree_feature_importances(search.models, columns)
reporting.plot_tree_feature_importances(tree_importances)

consensus = reporting.consensus_importance(tree_importances)
reporting.report_consensus_importance(consensus)

permutation_table = reporting.permutation_importance_table(
    search.models, x_test, y_test, n_jobs=N_JOBS
)
harmful_features = reporting.report_permutation_importance(permutation_table)
```

### Cell 14 (markdown)

## 6. 2024 betting return — honest out-of-sample predictions

Train on the seasons before 2024 and predict every 2024 game (the same protocol as the 2024
walk-forward fold), so no 2024 game is in the training data.

### Cell 15 (code)

```python
backtest_settings = backtest.BacktestSettings(
    test_season=2024,
    stake=100.0,
    band_low=0.4,
    band_high=0.6,
    min_edges=(0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2),
)
predictions = backtest.out_of_sample_predictions(
    model_frame, columns, backtest_settings.test_season
)
print(f"{backtest_settings.test_season} games predicted (out-of-sample): {len(predictions)}")
```

### Cell 16 (markdown)

## 7. 2024 betting return — backtest against the consensus close

For each game, bet the side whose model probability beats the book's vig-included implied
probability by more than `min_edge`; flat stake, settled at the consensus decimal odds.
Reported inside the band where the model is calibrated and, for contrast, over the full
range.

### Cell 17 (code)

```python
bettable = backtest.bettable_games(predictions, game_odds)
reporting.print_backtest_report(bettable, backtest_settings)
```
