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
from src.model_runs import record_run
from src.run_models import (
    SEED,
    default_ensemble_estimators,
    run_all_models,
    season_table,
    walk_forward_predictions,
)
from src.warehouse import connect

warnings.filterwarnings("ignore")
FEATURE_SET_VERSION = "v2"
```

### Cell 3 (markdown)

## 1. Data and feature set

`prepare_model_frame` drops March–May (their rolling features rest on too few games) and
adds the `is_win_home` label. The feature set includes the cross-season team-strength
columns (`feature_sets.TEAM_STRENGTH_COLUMNS`: Marcel-style run-differential prior, its
in-season blend, Elo and the Elo starter adjustment, from `gold.team_strength`). It is
checked against the warehouse's pre-first-pitch allowlist (`meta.feature_columns`) before
anything is trained.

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
feature_set = feature_sets.build_feature_set(
    FEATURE_SET_VERSION, lineup_columns, include_team_strength=True
)
feature_sets.require_pre_game_features(feature_set, allowed_columns, lineup_columns)
columns = list(feature_set.columns)
labels = model_frame[feature_sets.LABEL_COLUMN]
model_frame
```

### Cell 5 (markdown)

## 2. Model search on a time-ordered 60/40 split

`run_all_models` searches every family, calibrates each, builds the booster ensemble and
fits base-rate shrinkage. The winner is picked on the selection slice (the tail of the training rows), so
every test Brier is an honest holdout score; walk-forward (section 4) is the
season-by-season estimate.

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
games = walk_forward_predictions(
    model_frame[columns], labels, model_frame[feature_sets.SEASON_COLUMN], min_train_seasons=1
)
walk_forward = season_table(games, model_frame[feature_sets.SEASON_COLUMN])
reporting.print_walk_forward(walk_forward, labels)

# Set RECORD_RUN = True to save this run to meta.model_runs: the per-season metrics, every
# out-of-sample probability, and the code, data and configuration it came from.
RECORD_RUN = False
if RECORD_RUN:
    with connect() as connection:
        saved = record_run(
            connection,
            name="v2 walk-forward",
            features=model_frame[columns],
            labels=labels,
            seasons=model_frame[feature_sets.SEASON_COLUMN],
            game_pks=model_frame["gamePk"],
            games=games,
            config={
                "feature_set": FEATURE_SET_VERSION,
                "feature_columns": columns,
                "min_train_seasons": 1,
                "boosters": {
                    name: model.get_params()
                    for name, model in default_ensemble_estimators().items()
                },
            },
        )
    print(f"recorded run {saved.run_id} ({saved.code_version}) in meta.model_runs")
```

### Cell 12 (markdown)

## 5. Feature importance

Split importances of the tree families, their consensus, and permutation importance on the
test set for every model (Brier improvement when a feature is present; negative values are
features that hurt).

### Cell 13 (code)

```python
# from src.run_models import N_JOBS
#
# tree_importances = reporting.tree_feature_importances(search.models, columns)
# reporting.plot_tree_feature_importances(tree_importances)
#
# consensus = reporting.consensus_importance(tree_importances)
# reporting.report_consensus_importance(consensus)
#
# permutation_table = reporting.permutation_importance_table(
#     search.models, x_test, y_test, n_jobs=N_JOBS
# )
# harmful_features = reporting.report_permutation_importance(permutation_table)
```

### Cell 14 (markdown)

## 6. 2024 and 2025 betting return — honest out-of-sample predictions

For each backtest season, train on the seasons before it and predict every game of that
season (the same protocol as its walk-forward fold), so no game of the backtest season is in
its training data: 2024 is predicted by a model fit on 2016–2023, 2025 by one fit on 2016–2024.

### Cell 15 (code)

```python
BACKTEST_SEASONS = (2024, 2025)
backtest_settings = {
    season: backtest.BacktestSettings(
        test_season=season,
        stake=100.0,
        band_low=0.4,
        band_high=0.6,
        min_edges=(0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2),
    )
    for season in BACKTEST_SEASONS
}
predictions = {
    season: backtest.out_of_sample_predictions(model_frame, columns, season)
    for season in BACKTEST_SEASONS
}
for season, season_predictions in predictions.items():
    print(f"{season} games predicted (out-of-sample): {len(season_predictions)}")
```

### Cell 16 (markdown)

## 7. 2024 and 2025 betting return — backtest against the consensus close

For each game, bet the side whose model probability beats the book's vig-included implied
probability by more than `min_edge`; flat stake, settled at the consensus decimal odds.
Reported per season inside the band where the model is calibrated and, for contrast, over
the full range, then for both seasons combined.

### Cell 17 (code)

```python
bettable = {
    season: backtest.bettable_games(predictions[season], game_odds) for season in BACKTEST_SEASONS
}
for season in BACKTEST_SEASONS:
    reporting.print_backtest_report(bettable[season], backtest_settings[season])
    print()

combined = pd.concat(bettable.values(), ignore_index=True)
combined_settings = backtest_settings[BACKTEST_SEASONS[-1]]
print(f"===== {BACKTEST_SEASONS[0]}–{BACKTEST_SEASONS[-1]} COMBINED — calibrated band =====")
print(backtest.value_bet_table(combined, combined_settings).to_string(index=False))
home_roi = backtest.bet_all_home_roi_pct(combined, combined_settings.stake)
print(f"baseline  bet-all-home   ROI={home_roi:+.2f}%")
```

### Cell 18 (markdown)

## 8. Elo-anchored compact model

The 140-column ensemble above loses to Elo alone. `src/elo_model.py` starts from Elo instead:
a heavily regularized logistic regression on Elo's log-odds plus twelve pre-game differences
(blended run differential, lineup wOBA/xwOBA and matchup, the starters' xwOBA allowed, K−BB%,
career Stuff+ and innings, bullpen FIP, rest). Each season is predicted by a model fit on every
earlier season (all months) and scored June–September on decided games, next to Elo alone.
The v2 walk-forward of section 4 is shown for context; it scores a slightly different game set
(ties kept, early October included).

### Cell 19 (code)

```python
from src import elo_model
from src.calibration_metrics import paired_brier_difference

with connect(read_only=True) as connection:
    elo_frame = elo_model.load_compact_frame(connection)
elo_predictions = elo_model.walk_forward(elo_frame)
elo_report = elo_model.evaluation_report(elo_predictions)
elo_report["v2_walk_forward"] = walk_forward["brier"].reindex(elo_report.index)
print(elo_report.to_string())

scored = elo_predictions[
    pd.to_datetime(elo_predictions["local_date"]).dt.month.isin(elo_model.SCORED_MONTHS)
]
versus_elo = paired_brier_difference(
    scored["label"],
    scored["elo_prob_home"],
    scored["probability"],
    scored["local_date"],
    scored["season"],
)
print(
    f"Elo model − Elo alone: {versus_elo.mean_difference:+.5f} "
    f"(95% CI {versus_elo.ci_low:+.5f} to {versus_elo.ci_high:+.5f}), "
    f"better in {versus_elo.seasons_improved}/{len(versus_elo.season_differences)} seasons"
)
```

### Cell 20 (markdown)

### 2024 and 2025 betting return — Elo model

The same backtest as section 7, on the same games, with the Elo model's out-of-sample
probabilities (each season fit on the seasons before it) in place of the ensemble's.

### Cell 21 (code)

```python
elo_bettable = {}
for season in BACKTEST_SEASONS:
    elo_season = elo_predictions[elo_predictions["season"] == season].rename(
        columns={"game_pk": "gamePk", "probability": "p_home"}
    )[["gamePk", "p_home"]]
    elo_season = elo_season[elo_season["gamePk"].isin(predictions[season]["gamePk"])]
    elo_bettable[season] = backtest.bettable_games(elo_season, game_odds)
    reporting.print_backtest_report(elo_bettable[season], backtest_settings[season])
    print()

elo_combined = pd.concat(elo_bettable.values(), ignore_index=True)
print(
    f"===== Elo model {BACKTEST_SEASONS[0]}–{BACKTEST_SEASONS[-1]} COMBINED — calibrated band ====="
)
print(backtest.value_bet_table(elo_combined, combined_settings).to_string(index=False))
```
