# `src/notebooks/BaseballModel.ipynb`

## Purpose

# MLB home-win model

One notebook for both feature sets (`src.features.feature_sets`); set `FEATURE_SET_VERSION`
in the parameters cell below.

- **`v1`** — team rolling differences, schedule/rest, bullpen usage, starter Statcast, the
  starter-vs-lineup matchup, Pythagenpat, starter Stuff+/Location+ and tunneling, and the
  full lineup Swing Decision+ block.
- **`v2`** — V1 without the starter-rest feature, the season/10-game Swing Decision+ columns
  and the starter tunneling scores, plus every numeric column of `platinum.lineup_features`:
  slot-weighted projected lineup wOBA/xwOBA, platoon-aware splits against the opposing
  starter, `home_SP_*`/`away_SP_*` blocks, bullpen differences and the flagship
  `net_matchup_woba` (all lag-1). On top of that, the cross-season team-strength columns, the
  bullpen-availability groups and the chosen player-level groups (section 1).

Everything after the feature set — the split, model search, calibration, walk-forward,
backtests and the Elo-anchored model — is the same for both versions.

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

# MLB home-win model

One notebook for both feature sets (`src.features.feature_sets`); set `FEATURE_SET_VERSION`
in the parameters cell below.

- **`v1`** — team rolling differences, schedule/rest, bullpen usage, starter Statcast, the
  starter-vs-lineup matchup, Pythagenpat, starter Stuff+/Location+ and tunneling, and the
  full lineup Swing Decision+ block.
- **`v2`** — V1 without the starter-rest feature, the season/10-game Swing Decision+ columns
  and the starter tunneling scores, plus every numeric column of `platinum.lineup_features`:
  slot-weighted projected lineup wOBA/xwOBA, platoon-aware splits against the opposing
  starter, `home_SP_*`/`away_SP_*` blocks, bullpen differences and the flagship
  `net_matchup_woba` (all lag-1). On top of that, the cross-season team-strength columns, the
  bullpen-availability groups and the chosen player-level groups (section 1).

Everything after the feature set — the split, model search, calibration, walk-forward,
backtests and the Elo-anchored model — is the same for both versions.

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

from src.features import feature_sets
from src.features.data_pipeline import get_feature_artifacts
from src.modeling import backtest, reporting
from src.modeling.calibration_metrics import calibration_summary, calibration_table
from src.modeling.model_runs import record_run
from src.modeling.model_store import (
    FittedModel,
    ModelLoadError,
    holdout_metrics,
    load_search,
    save_model,
    save_search,
)
from src.modeling.run_models import (
    N_JOBS,
    SEED,
    default_ensemble_estimators,
    home_win_probability,
    run_all_models,
    season_table,
    walk_forward_predictions,
)
from src.players import bullpen_availability
from src.warehouse.warehouse import connect

warnings.filterwarnings("ignore")
```

### Cell 3 (code)

```python
# Parameters. "v1" is the original BaseballModel feature set, "v2" the BaseballModelV2 one.
FEATURE_SET_VERSION = "v2"

if FEATURE_SET_VERSION not in ("v1", "v2"):
    raise ValueError(f"FEATURE_SET_VERSION must be 'v1' or 'v2', not {FEATURE_SET_VERSION!r}")
```

### Cell 4 (markdown)

## 1. Data and feature set

`prepare_model_frame` drops March–May (their rolling features rest on too few games) and
adds the `is_win_home` label. For `v2` it also joins the lineup block and the bullpen
availability columns, and the feature set adds the cross-season team-strength columns
(`feature_sets.TEAM_STRENGTH_COLUMNS`: Marcel-style run-differential prior, its in-season
blend, Elo and the Elo starter adjustment, from `gold.team_strength`). The feature set is
checked against the warehouse's pre-first-pitch allowlist (`meta.feature_columns`) before
anything is trained.

### Cell 5 (code)

```python
# What each version adds to its base feature set. v1 adds nothing.
if FEATURE_SET_VERSION == "v1":
    INCLUDE_TEAM_STRENGTH = False
    PLAYER_GROUPS = ()
    BULLPEN_GROUPS = ()
else:
    INCLUDE_TEAM_STRENGTH = True
    # Player-level groups are opt-in; () is the V2 baseline. Hitter groups (by batting slot):
    # batter_expected, batter_discipline, batter_contact, batter_decision, batter_matchup.
    # Starter groups: starter_rates, starter_stuff, starter_recent, starter_contact.
    PLAYER_GROUPS = ("starter_recent", "starter_contact")
    # Bullpen availability (gold.bullpen_availability): rest, roster, available. () removes them.
    # The 2026-10-13 experiments did not adopt these columns; they are used here by choice.
    BULLPEN_GROUPS = ("rest", "roster", "available")
uses_lineups = FEATURE_SET_VERSION == "v2"

game_features = get_feature_artifacts().game_features
with connect(read_only=True) as connection:
    game_odds = backtest.load_game_odds(connection)
    allowed_columns = feature_sets.load_allowed_feature_columns(connection)
    lineup_features = (
        connection.execute("SELECT * FROM platinum.lineup_features").df() if uses_lineups else None
    )
    bullpen_features = (
        bullpen_availability.load_game_features(connection) if BULLPEN_GROUPS else None
    )
lineup_columns = (
    feature_sets.lineup_feature_columns(lineup_features) if lineup_features is not None else []
)
if lineup_features is not None:
    print(f"loaded {len(lineup_features):,} games x {len(lineup_columns)} lineup features")

model_frame = feature_sets.prepare_model_frame(
    game_features, lineup_features, bullpen_features=bullpen_features
)
feature_set = feature_sets.build_feature_set(
    FEATURE_SET_VERSION,
    lineup_columns,
    include_team_strength=INCLUDE_TEAM_STRENGTH,
    bullpen_groups=BULLPEN_GROUPS,
    player_groups=PLAYER_GROUPS,
)
# the player columns come from platinum.lineup_features too, so they are exempt with the lineup block
player_columns = [
    column for group in PLAYER_GROUPS for column in feature_sets.PLAYER_GROUP_COLUMNS[group]
]
# the bullpen columns come from their own lag-1 table, like the lineup block
bullpen_columns = [
    column for group in BULLPEN_GROUPS for column in feature_sets.BULLPEN_GROUP_COLUMNS[group]
]
feature_sets.require_pre_game_features(
    feature_set, allowed_columns, [*lineup_columns, *player_columns, *bullpen_columns]
)
columns = list(feature_set.columns)
print(
    f"{FEATURE_SET_VERSION}: {len(columns)} model inputs, "
    f"{len(player_columns)} of them player-level"
)
labels = model_frame[feature_sets.LABEL_COLUMN]
model_frame
```

### Cell 6 (code)

```python
columns
```

### Cell 7 (markdown)

## 2. Model search on a time-ordered 60/40 split

`run_all_models` searches every family, calibrates each, builds the booster ensemble and
fits base-rate shrinkage. The winner is picked on the selection slice (the tail of the training rows), so
every test Brier is an honest holdout score; walk-forward (section 4) is the
season-by-season estimate.

### Cell 8 (code)

```python
# USE_SAVED_RUN = True loads the model search saved for exactly these features and labels,
# so the search (the slow step) is skipped. If none was saved for this data, the search runs
# and is saved, so the next run loads it. False always runs the search and saves it.
USE_SAVED_RUN = True

x = model_frame[columns]
x_train, x_test, y_train, y_test = train_test_split(
    x, labels, test_size=0.25, random_state=SEED, shuffle=False
)
train_medians = x_train.median()
x_train = x_train.fillna(train_medians).fillna(0)
x_test = x_test.fillna(train_medians).fillna(0)

search = None
if USE_SAVED_RUN:
    try:
        search = load_search(x, labels)
        print("loaded the saved model search for these features and labels")
    except ModelLoadError as reason:
        print(f"no saved search to use ({reason}); running the search now")
if search is None:
    search = run_all_models(x_train, x_test, y_train, y_test)
    print(f"saved this model search as {save_search(search, x, labels).name}")
leaderboard = reporting.print_model_search_report(search, x_train, x_test, y_train, y_test)
```

### Cell 9 (markdown)

## 3. Calibration

`calibration_summary`: Brier with its Murphy decomposition, ECE and MCE per model, with the
market closing line as a reference (odds start in 2021, so earlier test games drop out of
that row). `calibration_table`: the per-bin reliability curve with counts and binomial
standard errors — read `n` and `gap_sigma` before believing a gap.

### Cell 10 (code)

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

### Cell 11 (markdown)

### Saving the fitted model

`save_model` writes the search winner to `data/models/` with its feature columns in order and the training medians the gaps are filled with. It is indexed in `meta.model_artifacts` (see `src/modeling/model_store.py`). It is saved on every run; set `SAVE_MODEL = False` to skip it.

### Cell 12 (code)

```python
# The search winner is always saved: its estimator, the feature columns in order, and the
# training medians the gaps are filled with. Set SAVE_MODEL = False to skip it.
SAVE_MODEL = True
if SAVE_MODEL:
    winner = search.best_model_name
    train_seasons = model_frame.loc[x_train.index, feature_sets.SEASON_COLUMN]
    with connect() as connection:
        artifact = save_model(
            connection,
            FittedModel(search.best_estimator, tuple(columns), train_medians),
            name=f"{FEATURE_SET_VERSION} {winner} (model search winner)",
            training_seasons=f"{int(train_seasons.min())}-{int(train_seasons.max())}",
            training_rows=len(x_train),
            base_rate=search.base_rate,
            holdout=holdout_metrics(y_test, home_win_probability(search.best_estimator, x_test)),
        )
    print(f"saved {artifact.name} as {artifact.file_name} ({artifact.size_bytes:,} bytes)")
```

### Cell 13 (markdown)

## 4. Walk-forward validation

Season by season with an expanding window: train on every earlier season, calibrate on the
tail of that data, score the held-out season. Shows whether the edge is stable year to
year or one lucky split.

### Cell 14 (code)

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
            name=f"{FEATURE_SET_VERSION} walk-forward",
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

### Cell 15 (markdown)

## 5. Feature importance

Split importances of the tree families, their consensus, and permutation importance on the
test set for every model (Brier improvement when a feature is present; negative values are
features that hurt). Off by default because permutation importance is slow; set
`RUN_FEATURE_IMPORTANCE = True` to run it.

### Cell 16 (code)

```python
RUN_FEATURE_IMPORTANCE = False
if RUN_FEATURE_IMPORTANCE:
    tree_importances = reporting.tree_feature_importances(search.models, columns)
    reporting.plot_tree_feature_importances(tree_importances)

    consensus = reporting.consensus_importance(tree_importances)
    reporting.report_consensus_importance(consensus)

    permutation_table = reporting.permutation_importance_table(
        search.models, x_test, y_test, n_jobs=N_JOBS
    )
    harmful_features = reporting.report_permutation_importance(permutation_table)
```

### Cell 17 (markdown)

## 6. 2024 and 2025 betting return — honest out-of-sample predictions

For each backtest season, train on the seasons before it and predict every game of that
season (the same protocol as its walk-forward fold), so no game of the backtest season is in
its training data: 2024 is predicted by a model fit on 2016–2023, 2025 by one fit on 2016–2024.

### Cell 18 (code)

```python
BACKTEST_SEASONS = (2024, 2025)
backtest_settings = {
    season: backtest.BacktestSettings(
        test_season=season,
        stake=100.0,
        band_low=0.45,
        band_high=0.65,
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

### Cell 19 (markdown)

## 7. 2024 and 2025 betting return — backtest against the consensus close

For each game, bet the side whose model probability beats the book's vig-included implied
probability by more than `min_edge`; flat stake, settled at the consensus decimal odds.
Reported per season inside the band where the model is calibrated and, for contrast, over
the full range, then for both seasons combined.

### Cell 20 (code)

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

### Cell 21 (markdown)

## 8. Elo-anchored compact model

The large ensemble above loses to Elo alone. `src/modeling/elo_model.py` starts from Elo instead:
a heavily regularized logistic regression on Elo's log-odds plus twelve pre-game differences
(blended run differential, lineup wOBA/xwOBA and matchup, the starters' xwOBA allowed, K−BB%,
career Stuff+ and innings, bullpen FIP, rest). It has its own fixed inputs, so it is the same
for `v1` and `v2`. Each season is predicted by a model fit on every earlier season (all months)
and scored June–September on decided games, next to Elo alone. The walk-forward of section 4
is shown for context; it scores a slightly different game set (ties kept, early October
included).

### Cell 22 (code)

```python
from src.modeling import elo_model
from src.modeling.calibration_metrics import paired_brier_difference

with connect(read_only=True) as connection:
    elo_frame = elo_model.load_compact_frame(connection)
elo_predictions = elo_model.walk_forward(elo_frame)
elo_report = elo_model.evaluation_report(elo_predictions)
elo_report[f"{FEATURE_SET_VERSION}_walk_forward"] = walk_forward["brier"].reindex(elo_report.index)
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

### Cell 23 (markdown)

### 2024 and 2025 betting return — Elo model

The same backtest as section 7, on the same games, with the Elo model's out-of-sample
probabilities (each season fit on the seasons before it) in place of the ensemble's.

### Cell 24 (code)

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
