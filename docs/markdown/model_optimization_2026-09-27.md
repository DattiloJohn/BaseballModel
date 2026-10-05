# Model, hyperparameter and loss-function optimization — 2026-09-27

Evidence-based review of the MLB home-win models, with experiments run under the project's
pre-registered protocol. Every number here comes from a recorded run in
`meta.model_experiments` (`python -m src.model_experiments --history`), unless it is
labelled *exploratory*.

**Protocol (all experiments).**

- **Predictions:** walk-forward. Each season is predicted by a model fitted only on earlier
  seasons (`run_models.walk_forward_predictions`).
- **Scoring:** June–September games, paired on identical games against the suite's
  baseline, with a date-block bootstrap 95% CI.
- **Periods:** choose on **2017–2021** (*selection*) and confirm on **2022–2025**
  (*confirmation*).
- **Adoption:** the rule (CI < 0, or every season better with Δ ≤ −0.0003) must hold in
  **both** periods.
- **Final test set:** never used for choosing.

> **Current state (end of 2026-09-27).** This report was written in three rounds. Sections
> A–H are the first round; the two addenda at the end followed the same day. Where they
> differ, the addenda are current:
>
> - **Walk-forward boosters:** the default is `stumps` (depth-1 trees), which replaced
>   `shallow`. V2 walk-forward Brier is 0.24082 / 0.24208 (2017–21 / 2022–25).
> - **Opening line:** it is now in the warehouse (`open_home_prob_novig`). Used alone, it
>   beats the Elo-anchored model. Used as a prior or feature for that model, it adds
>   nothing, so it was not adopted.
> - **Result tables:** they record each experiment against the baseline of its time.

---

## A. Existing codebase assessment

### Models in production

| Model | Where | Training objective | Selection | Walk-forward Brier (Jun–Sep) |
|---|---|---|---|---|
| **Elo-anchored compact model**: L2 logistic (C = 0.01) on Elo log-odds + 12 pre-game differences | `elo_model.py` | log loss | C chosen on 2017–2021 | **0.23818** (2017–21) / **0.24141** (2022–25): best model |
| Elo alone (FiveThirtyEight-style, margin of victory, starter adjustment) | `team_strength.py` | — (rating system) | tuned on ≤ 2021 | 0.2397 (2017–24) |
| V2 walk-forward ensemble: XGBoost + LightGBM + CatBoost, sigmoid-calibrated, Brier-weighted | `run_models.build_calibrated_ensemble` | log loss | fixed presets | 0.24465 / 0.24455 (original `deep`), 0.24143 / 0.24264 (`shallow`), **0.24082 / 0.24208 (`stumps`, current default)** |
| V2 model search: 9 families, randomized/grid search, `TimeSeriesSplit(5)`, `neg_brier_score` | `run_models.run_all_models` | log loss (all families) | winner on the selection slice | notebook holdout: MLP 0.24309 |
| Closing market (benchmark) | `odds_join.py` | — | — | ≈ 0.2384 (2021–24), 0.2447 (2025) |

### Validation and leakage safeguards (verified)

- **Pre-game features only:** `feature_sets.require_pre_game_features` checks against
  `meta.feature_columns`.
- **Lag-1 inputs:** rolling windows end at `1 PRECEDING`, and the graders and scales are
  frozen on seasons ≤ 2021.
- **Walk-forward** trains on earlier seasons only. Median fill uses the fit slice only, and
  calibration uses the time-ordered tail of the training data.
- **Model selection** in `run_all_models` uses the selection slice (fixed today; it
  previously used the test set).

### Gaps found

1. **No experiment tracking or model persistence.** Results lived only in notebook outputs.
   **Fixed:** `meta.model_experiments`.
2. **Walk-forward boosters were high-capacity** (depth 4–6), contradicting the registry's own
   capacity evidence. **Fixed:** the `shallow` preset passed the rule, then `stumps` passed
   it against `shallow` (addendum). `stumps` is the default.
3. **No calibration-slope metric.** **Added:** `calibration_metrics.calibration_slope_intercept`.
4. **Every model trains on log loss.** There was no way to test a Brier objective.
   **Added:** `probability_objectives.py`.

### Main limitation (evidence)

The signal ceiling is low. The market's resolution is about 0.009 on a 0.249 baseline, and
Elo's log-odds already carries most of what the features add. In the compact model:

- all starter-skill features together are worth only −0.0004 over Elo;
- adding the V2 ensemble to it by stacking makes it *worse* (see G).

Most remaining headroom is in information the model lacks (lineups and pitchers known
closer to game time, the market itself), not in model families or hyperparameters.

---

## B. Models: existing and candidates

| Model | Implemented? | Proposed | Expected benefit | Cost | Overfit risk | Priority |
|---|---|---|---|---|---|---|
| L2 logistic (Elo-anchored) | yes (best) | keep; C sweep done | none measurable (C = 0.003: −0.00006, 4/4, below the threshold) | trivial | low | done |
| L1 / L2 logistic (147-column) | yes (registry) | — | redundant with the compact model | low | medium | low |
| LDA | yes | — | redundant | low | low | low |
| XGBoost / LightGBM / CatBoost | yes | shallow presets for walk-forward (**adopted**) | −0.0019 to −0.0032 vs deep | medium | high when deep | done |
| Random Forest, GBM, HistGB | yes | — | tie the boosters | high (GBM, depth 20) | medium | low |
| **Extra Trees** | no | not added | duplicates RF / extra-trees LightGBM (`extra_trees` is already searched) | medium | medium | low |
| MLP | yes | — | ties the linear models, 30× the cost | high | medium | low |
| **GAM (splines)** | no → tested | spline terms on Elo log-odds and run differential | **worse** (+0.0004 confirmation) | low | medium | tested, rejected |
| **EBM** (`interpret`) | no | not installed; a GAM with interactions | splines and pairwise interactions both failed, so low prior | medium (new dependency) | medium | low |
| **Bayesian logistic** | no | not added | same posterior mean as L2 logistic; only intervals differ | low | low | low |
| **TabNet / deep tabular** | no | not recommended | ~14k rows and near-linear signal: capacity hurts here | high (PyTorch) | high | low |
| **Weighted averaging** | yes (Brier-optimal convex weights) | — | — | low | low | done |
| **Stacking** (Elo model + V2) | no → tested (exploratory) | rolling logistic stack | **worse** (+0.00032 / +0.00008; V2 weight ≈ 0) | low | medium | rejected |
| **Dynamic ensemble weights** | no | not recommended | the stack weight on V2 is 0 in every season | — | — | low |

---

## C. Hyperparameter search plan

### Current search spaces (from `run_models.build_model_registry`)

Unchanged by this work:

- **Logistic:** C ∈ {3e-4 … 1} with L2 (lbfgs), C ∈ {3e-3 … 1} with L1 (liblinear); grid.
- **LDA:** shrinkage {None, auto, 0.1–0.75}; grid.
- **XGBoost** (60 iterations):
  - trees and depth: n_estimators {200, 400, 800, 2000}, max_depth {1, 2, 3, None},
    learning_rate {0.005–0.03};
  - sampling: subsample {0.5–0.7}, colsample_bytree {0.3–0.5}, colsample_bylevel {0.5–1};
  - regularization: min_child_weight {100, 200, 400}, reg_lambda {50–1000},
    reg_alpha {0, 1, 10}, gamma {0, 0.5, 2}.
- **LightGBM** (60 iterations):
  - trees and leaves: n_estimators {200–2000}, num_leaves {3, 5, 7, 15}, max_depth {2, 3, −1},
    learning_rate {0.005–0.02};
  - sampling: subsample {0.5–0.7}, colsample_bytree {0.3–0.5};
  - regularization: min_child_samples {200, 400, 800}, reg_lambda {50–1000}, reg_alpha,
    min_split_gain, path_smoothing {0, 1, 10}, extra_trees.
- **CatBoost** (50 iterations): iterations {200–800}, depth {1–4}, learning_rate
  {0.005–0.02}, l2_leaf_reg {10–300}, random_strength {1, 5, 20}, rsm {0.3–0.5},
  subsample {0.5, 0.7}, border_count {32, 64, 128}, leaf_estimation_iterations {1, 5}.
- **Random Forest** (40 iterations): n_estimators {300, 500, 1000}, max_depth {3–20},
  min_samples_leaf {50–400}, max_features {sqrt, 0.2–0.5}, max_samples {0.5–0.9},
  ccp_alpha, criterion.
- **Gradient Boosting** (40 iterations): n_estimators {200–2000}, max_depth {1, 2, 5, 10, 20},
  min_samples_leaf {50–400}.
- **HistGB** (40 iterations): max_iter {200–2000}, max_leaf_nodes {3, 7, 15},
  l2_regularization {10–500}, min_samples_leaf {200–800}; early stopping off.
- **MLP** (30 iterations): hidden sizes {(2,) … (16, 8)}, alpha {0.1–3}, learning_rate_init
  {3e-4–3e-3}, activation, batch {64, 256}; `early_stopping=True` (monitors accuracy).

### Walk-forward ensemble presets (`run_models.default_ensemble_estimators`)

| Model | Hyperparameter | `deep` (original default) | `shallow` (adopted first; superseded by `stumps`, see addendum) | Reason | Priority |
|---|---|---|---|---|---|
| XGBoost | max_depth | 4 | 2 | registry evidence: shallow generalizes | done |
| XGBoost | n_estimators / learning_rate | 200 / 0.05 | 400 / 0.02 | slower learning with more trees | done |
| XGBoost | min_child_weight / reg_lambda | default (1) / default (1) | 100 / 50 | leaves hold 100+ games | done |
| XGBoost | subsample / colsample_bytree | 1 / 1 | 0.7 / 0.5 | variance reduction | done |
| LightGBM | num_leaves / n_estimators / learning_rate | 31 / 500 / 0.05 | 7 / 400 / 0.02 | same rationale | done |
| LightGBM | min_child_samples / reg_lambda | 20 / 0 | 200 / 50 | same rationale | done |
| CatBoost | depth / iterations / learning_rate | 6 / 500 / 0.05 | 3 / 400 / 0.03 | same rationale | done |
| CatBoost | l2_leaf_reg / rsm | 3 / 1 | 30 / 0.5 | same rationale | done |

### Recommended next tuning (not run)

| Model | Hyperparameter | Current value | Suggested range | Why | Priority |
|---|---|---|---|---|---|
| Walk-forward boosters | depth (all three) | 2–3 | {1, 2, 3} | **Done (addendum):** depth 1 adopted | done |
| Walk-forward boosters | min leaf size | 100–200 | smaller tested: {50–100, 20–50}; larger {400} untested | **Done (addendum):** smaller leaves are worse; larger leaves are still open | low |
| Compact logistic | C | 0.01 | {0.002, 0.003, 0.005} | C = 0.003 moved the right way in both periods (−0.00007 / −0.00006) but below the bar | low |
| MLP | early_stopping | True (accuracy) | *proposed:* False, or a custom Brier stop | stopping on accuracy is misaligned with Brier | low |

### Optimization framework

Randomized search with `TimeSeriesSplit` stays adequate. A 2–3× wider or smarter search
earned about 0.0003, roughly one standard error (`build_model_registry` docstring). Optuna
(not installed) would add a dependency for little expected gain.

If deeper tuning is wanted, the recommendation is a **two-stage search on 2017–2021 only**:

1. a coarse randomized search;
2. a narrow grid around the best configuration;

then one confirmation run on 2022–2025 through `model_experiments`. Scikit-learn's
`HalvingRandomSearchCV` (already installed) is the resource-efficient option.

---

## D. Loss-function analysis

| Loss | Formula (p = predicted, y ∈ {0, 1}) | Proper? | Native support here | Verdict for win probabilities |
|---|---|---|---|---|
| **Log loss / binary cross-entropy** | −[y log p + (1−y) log(1−p)] | yes (strictly) | every model's default | **Keep.** Proper, smooth and convex for linear models. Penalizes confident misses without bound, which is harmless here because predictions stay within 0.3–0.7. |
| **Brier / squared error** | (p − y)² | yes (strictly) | none natively. **Added:** `BrierLogisticRegression` and a LightGBM custom objective (`probability_objectives.py`) | **Tested, no gain.** Compact model: Δ −0.00003 / +0.00001 (l2 = 30) and +0.00039 / −0.00014 (l2 = 300). LightGBM Brier vs log loss: 0.24204 vs 0.24207 in confirmation. |
| **Focal loss** | −(1−p_t)^γ log p_t | **no** (improper for γ > 0) | none | **Not recommended.** It down-weights easy examples, which systematically distorts probabilities; it's meant for class imbalance, which this task doesn't have (53/47). |
| **Weighted cross-entropy** | class-weighted log loss | proper only after re-weighting back | `class_weight` in sklearn | **Not recommended.** The classes are balanced, and weighting shifts the base rate and hurts calibration. |
| **Recency-weighted log loss** | log loss × 0.5^(age/h) | yes | `sample_weight` | **Tested, no gain.** h = 2: +0.00004 / +0.00004; h = 4: +0.00002 / +0.00001. |

Takeaways:

- **Training loss vs evaluation metric.** Brier stays the primary evaluation metric, with log
  loss, AUC, accuracy and the calibration line as supporting metrics. Because both losses are
  proper and the signal is near-linear, the choice of *training* loss made no measurable
  difference.
- **Calibration.** Calibration slopes on 2022–2025 are 0.91 (compact) and 0.94 (V2
  shallow), so the models are slightly overconfident. A leakage-free recalibration fitted on
  earlier seasons did **not** help (exploratory: +0.00007, 1/4 seasons), because the miscalibration
  isn't stable from season to season.

---

## E. Experiment roadmap

| Phase | Objective | Status and result | Gate to proceed |
|---|---|---|---|
| 1 | Reproducible baselines | **Done.** `model_experiments` reproduces every baseline exactly and records it with code version, seed and protocol. | Baselines reproduce to the last digit ✔ |
| 2 | Tune existing models | **Done for the walk-forward ensemble.** `shallow` adopted (−0.0032 / −0.0019, CI < 0, 4/4 seasons in both periods), then `stumps` on top (−0.0006 / −0.0006, CI < 0). The compact C sweep gave no adoptable gain. | Rule in both periods ✔ |
| 3 | New families and objectives | **Done for the low-cost candidates.** Brier objective, GAM splines, interactions and LightGBM on the compact inputs are all rejected. EBM, Bayesian and TabNet are not run, because the evidence (nonlinear capacity hurts) gives them low priority. | — |
| 4 | Features: interactions, recency | **Partly done.** Interactions and recency weighting are rejected. Remaining open item: all-months training on the shallow ensemble, −0.00077 / −0.00038, not significant. | Rule in both periods ✘ |
| 5 | Ensembles and calibration | **Done (exploratory).** A stack of the Elo model and V2 is worse, and rolling recalibration is worse. | ✘ |
| 6 | Final out-of-season check | **Pending.** Score the 2026 season when it's ingested, with the frozen configuration, once only. | — |

---

## F. Code changes

| File | Change |
|---|---|
| `src/run_models.py` | `default_ensemble_estimators(capacity)` with the `stumps` (default), `shallow` and `deep` presets; `BoosterCapacity` sizes the regularised boosters. |
| `src/odds_join.py`, `src/elo_model.py` | The no-vig opening line on the odds tables, and `MarketPriorLogistic` (opening line as an offset); see the second addendum. |
| `src/probability_objectives.py` (new) | `BrierLogisticRegression`, `lightgbm_brier_objective`, `BrierLightGBMClassifier`, and analytic Brier gradient and Hessian. |
| `src/model_experiments.py` (new) | Pydantic `ValidationProtocol`, `ExperimentSpec`, `PeriodResult` and `ExperimentResult`; the `compact`, `v2` and `market` catalogs; the runner; DuckDB tracking in `meta.model_experiments`. CLI: `--suite`, `--only`, `--record`, `--history`. |
| `src/calibration_metrics.py` | `CalibrationLine` and `calibration_slope_intercept`. |
| `tests/test_probability_objectives.py`, `tests/test_model_experiments.py` (new) | 17 tests: gradients vs finite differences, fit behavior, clone reproducibility, protocol periods, builders (valid probabilities, helper column ignored), scoring, calibration line, tracking round-trip. |

Defaults changed: only the walk-forward and backtest booster preset. It passed the
pre-registered rule, and the `deep` preset remains available. Nothing is saved as CSV, and
DuckDB stays the only store.

---

## G. Experimental results (recorded, June–September)

### Compact suite (baseline: logistic C = 0.01)

| Model | Configuration | Sel. Brier | Conf. Brier | Conf. Δ (95% CI) | Conf. log loss | Conf. AUC | Conf. acc. | Conf. cal. slope | Adopted |
|---|---|---|---|---|---|---|---|---|---|
| Logistic | C = 0.01 (baseline) | 0.23818 | 0.24141 | — | 0.67559 | 0.6010 | 0.5693 | 0.909 | — |
| Logistic | C = 0.003 | 0.23811 | 0.24135 | −0.00006 (−0.00014..+0.00001) | 0.67546 | 0.6013 | 0.5702 | 0.934 | no |
| Logistic | C = 0.03 | 0.23829 | 0.24144 | +0.00003 | 0.67565 | 0.6009 | 0.5693 | 0.901 | no |
| Brier logistic | l2 = 30 | 0.23815 | 0.24142 | +0.00001 | 0.67562 | 0.6009 | 0.5696 | 0.912 | no |
| Brier logistic | l2 = 300 | 0.23857 | 0.24127 | −0.00014 (−0.00040..+0.00012) | 0.67532 | 0.6017 | 0.5693 | 1.016 | no |
| Logistic | recency half-life 2 | 0.23822 | 0.24145 | +0.00004 | 0.67568 | 0.6005 | 0.5691 | 0.925 | no |
| Logistic | recency half-life 4 | 0.23820 | 0.24142 | +0.00001 | 0.67561 | 0.6009 | 0.5697 | 0.917 | no |
| GAM-style | splines on Elo and run differential | 0.23889 | 0.24181 | +0.00040 | 0.67650 | 0.5993 | 0.5693 | 0.878 | no |
| Logistic | pairwise interactions | 0.23951 | 0.24226 | +0.00085 | 0.67753 | 0.5983 | 0.5682 | 0.842 | no |
| LightGBM | log loss, shallow | 0.24055 | 0.24207 | +0.00066 | 0.67700 | 0.5979 | 0.5694 | 0.846 | no |
| LightGBM | Brier objective, shallow | 0.24021 | 0.24204 | +0.00063 | 0.67693 | 0.5978 | 0.5704 | 0.876 | no |

### V2 suite

Baseline: shallow boosters, the new default. The deep-baseline run is also recorded.

| Model | Configuration | Sel. Brier | Sel. Δ (95% CI) | Conf. Brier | Conf. Δ (95% CI) | Conf. log loss | Conf. AUC | Conf. acc. | Conf. cal. slope | Adopted |
|---|---|---|---|---|---|---|---|---|---|---|
| XGB + LGBM + Cat ensemble | **shallow** (baseline) | 0.24143 | — | 0.24264 | — | 0.67822 | 0.5948 | 0.5650 | 0.944 | **yes** (vs deep: −0.00322 / −0.00191, CI < 0, 4/4 + 4/4) |
| same | deep (old default) | 0.24465 | +0.00322 (+0.00197..+0.00449) | 0.24455 | +0.00191 (+0.00099..+0.00282) | 0.68216 | 0.5799 | 0.5572 | 0.943 | — |
| same | shallow, all months | 0.24066 | −0.00077 (−0.00199..+0.00034), 3/4 | 0.24225 | −0.00038 (−0.00093..+0.00013), 2/4 | 0.67740 | 0.5975 | 0.5762 | 0.993 | no |
| same | deep, all months | 0.24276 | +0.00133 | 0.24390 | +0.00126 | 0.68079 | 0.5855 | 0.5631 | 1.093 | no |

### Exploratory (not recorded; chosen after seeing results)

| Experiment | Selection Δ | Confirmation Δ | Verdict |
|---|---|---|---|
| Stack: Elo model + V2 shallow (rolling logistic) | +0.00032 (0/3 seasons) | +0.00008 (1/4) | worse; V2 weight ≈ 0 |
| Rolling recalibration of the compact model | +0.00002 | +0.00007 | no gain |
| C = 0.003 + rolling recalibration | −0.00014 | +0.00011 | no gain |

**Test results:** the final 2026 out-of-season check is pending (Phase 6). No test-set
result informed any choice above.

---

## H. Final recommendations

1. **Keep the Elo-anchored compact model as the primary model.**
   - Nothing tested beats it.
   - Within its family, the only consistent direction is slightly stronger L2
     (C ≈ 0.003), a gain too small to adopt.
2. **The V2 ensemble now uses stumps** (it was shallow at first; see the addendum).
   - It's worth keeping for the backtest and as a check, but it adds nothing to the Elo
     model: the stack weight on it is ≈ 0.
3. **Highest-value next work is information, not models:**
   - projected lineups and starters available before posting (lineup-redesign Phases 5–6);
   - bullpen availability;
   - the opening line as an input. **Done (second addendum):** alone it beats the model,
     but it doesn't help as a prior or feature.
4. **Worth a run later:**
   - larger minimum leaves for the stump preset (stumps themselves: done, adopted);
   - MLP early stopping on Brier or off, if the MLP stays in the registry.
5. **Not recommended:**
   - focal and class-weighted losses (improper for probabilities);
   - TabNet and deep tabular models;
   - further hyperparameter search on the 147-column model (≈ 0.0003 headroom).
6. **Process.** Record every new model idea through `model_experiments --record` under the
   same protocol. Score 2026 once, at season end, with the configuration frozen now.

---

## Addendum: stumps and smaller leaves (same day)

At your request I tested depth-1 trees ("stumps") and smaller minimum leaves, against the
`shallow` default. The rules were the same: choose on 2017–2021 and confirm on 2022–2025.
CatBoost's symmetric trees have no leaf minimum, so only its depth changed.

| Variant (vs shallow) | Leaves (XGB `min_child_weight` / LGBM `min_child_samples`) | 2017–21 Δ (95% CI) | 2022–25 Δ (95% CI) | Adopted |
|---|---|---|---|---|
| **stumps** | 100 / 200 (current) | **−0.00061** (−0.00117..−0.00006), 3/4 | **−0.00056** (−0.00098..−0.00013), 4/4 | **yes** (new default) |
| stumps, half leaves | 50 / 100 | −0.00032 (−0.00098..+0.00032), 3/4 | −0.00054 (−0.00097..−0.00011), 4/4 | no |
| stumps, small leaves | 20 / 50 | −0.00047 (−0.00112..+0.00018), 3/4 | −0.00054 (−0.00097..−0.00011), 4/4 | no |
| shallow, half leaves | 50 / 100 | +0.00039 | +0.00002 | no |
| shallow, small leaves | 20 / 50 | +0.00030 | +0.00003 | no |

What this shows:

- **Stumps win.** Stumps with the current leaves had the best 2017–2021 score and passed
  the rule in both periods.
- **Smaller leaves hurt at both depths.** The bias-variance balance favors fewer, larger
  leaves: an additive model of well-populated splits.
- **V2 walk-forward Brier (June–September)** is now 0.24082 (2017–21) and 0.24208
  (2022–25), down from 0.24465 / 0.24455 at the start of the day.
- **Still behind the Elo-anchored model** (0.23818 / 0.24141).

`run_models.DEFAULT_ENSEMBLE_CAPACITY = "stumps"`. The `shallow` and `deep` presets remain
available.

---

## Addendum: the opening line as a prior (same day)

`odds_join` now publishes `open_home_prob_novig`, the median no-vig opening price across
books. It is on `gold.odds_by_game` and `platinum.game_odds`, and the existing columns
were verified identical after the rebuild. Coverage is 97–99.7% of games from 2021 on.
`elo_model.MarketPriorLogistic` fits `logit p = logit(open) + b + z·w`: the opening line
is a fixed offset, and the features only learn how far to move off it under L2.

**Protocol:** lines start in 2021, so selection is 2022–2023 and confirmation 2024–2025.
Scoring covers June–September games with an opening line. Everything is recorded (suite
`market`).

| Variant | vs Elo-anchored model: 2022–23 | 2024–25 | vs opening line alone: 2022–23 | 2024–25 |
|---|---|---|---|---|
| Opening line alone (no model) | −0.00055 (2/2) | −0.00109 (2/2) | — | — |
| Market as feature (C = 0.01) | +0.00090 | −0.00100 | +0.00145 (CI +0.00047..+0.00246) | +0.00009 |
| **Market as prior (C = 0.01)** | +0.00094 | −0.00102 | +0.00149 (CI +0.00057..+0.00246) | +0.00007 |
| Market as prior (C = 0.001) | −0.00012 | −0.00106 | +0.00043 | +0.00003 |

**Conclusion:**

- The opening line alone beats the Elo-anchored model in both periods.
- Adjusting the line with the model's features makes it worse in 2022–2023 (significantly
  at C = 0.01) and leaves it unchanged in 2024–2025. The model's information is already in
  the opening price.
- A line-based model also has only 1–3 lined seasons to train on per fold.
- **Not adopted:** the Elo-anchored model's default is unchanged, and the market variants
  remain opt-in in `model_experiments`.
- **Worth revisiting** when more lined seasons exist, or with inputs the market may price
  late (confirmed lineups posted after the open).

---

## Addendum: game-time weather (2026-09-30)

**What was added.** `src/weather.py` builds `gold.game_weather` from Retrosheet's record
at first pitch (21,810 of 21,815 games; the 5 crosswalk-unmatched games have no weather).
Retrosheet's wind direction is already relative to the field, so "out" and "in" need no
park orientation. Categories, chosen with you before any data was looked at:

- **Temperature:** `dome` (3,548 games), `cold` < 55 °F (1,054), `cool` 55–69 (4,924),
  `mild` 70–79 (6,276), `warm` 80–89 (4,971), `hot` ≥ 90 (1,037).
- **Wind:** `dome`, `unknown` (924; MLB's record shows these as a wind that "Varies" or is
  "Calm"), and `out` / `in` / `across` × `light` < 10 mph /
  `strong` ≥ 10.

`platinum.game_features` gained 40 columns (every existing column verified identical):

- 13 indicators: the dome indicator appears once, under temperature;
- the matchup power gap: (home − away barrel rate) − (home − away pitchers' barrel rate
  allowed);
- each indicator × the power gap;
- each indicator × the Elo home-win log-odds.

Weather affects both teams, so a plain indicator can only move every game's home-win odds
alike. The interactions are where a home-versus-away effect could show.

**Raw relationship (all games 2016–2025).**

- **Scoring rises steadily with temperature:** 8.6 runs per game when cold, 10.3 when hot.
- **Home win rate shows no matching pattern:** 54.8% cold, 52.6–53.4% in between, 51.0%
  hot, 54.4% dome.

**Protocol.** Same as above: walk-forward, June–September, choose on 2017–2021 and confirm
on 2022–2025, adoption rule in both. Each suite's baseline is the same model on the same
frame with every weather column removed. Everything is recorded (`weather_compact`,
`weather_v2`).

| Variant | Elo-anchored: 2017–21 | 2022–25 | V2 stumps: 2017–21 | 2022–25 |
|---|---|---|---|---|
| Categories | +0.00094 (CI +0.00037..+0.00147, 0/4) | +0.00025 (1/4) | −0.00006 (3/4) | +0.00010 (1/4) |
| Categories + power | +0.00090 (CI +0.00016..+0.00158) | +0.00034 | −0.00014 (3/4) | +0.00008 |
| Categories + Elo | +0.00158 (CI +0.00052..+0.00262) | +0.00055 (CI +0.00006..+0.00108) | −0.00011 (3/4) | +0.00007 |
| Categories + power + Elo | +0.00168 (CI +0.00056..+0.00280) | +0.00059 | −0.00012 (3/4) | +0.00004 |

Baselines: Elo-anchored 0.23818 / 0.24141 (the production figures); V2 0.24082 / 0.24208.
None of the V2 intervals excludes zero.

**Why it doesn't help.** The Elo-anchored model's weather coefficients are tiny and flip
between training windows:

- `weather_temp_dome`: −0.022 when fit on ≤ 2018, +0.0004 on ≤ 2021;
- `weather_wind_in_light`: −0.002, then +0.019.

Dome games show no consistent home edge beyond Elo either: from −0.059 to +0.025 by
season. The 13 extra inputs therefore fit noise, and the logistic model pays for it in
both periods. The boosters mostly ignore them, so V2 doesn't move.

**Conclusion.** **Not adopted** in either model. The columns stay in the warehouse, opt in
through `feature_sets.WEATHER_GROUP_COLUMNS`, and the suites can be re-run as seasons
accumulate.

Weather clearly moves scoring, so its natural target is a run-total model. It isn't a
home-win model, where it affects both sides alike. One caveat: the record is taken at
first pitch, so these columns would leak into a prediction made at the opening line; that
needs a forecast instead.

---

## Addendum: plate-umpire tendencies (2026-09-30)

**What was added.** `src/umpire.py` builds two tables:

- `gold.umpire_game`: one row per game, with the plate umpire from Retrosheet (21,810 of
  21,815 games).
- `gold.starter_edge_share`: one row per starter per game.

The design was chosen with you before any model was run:

- **Measure.** Called strikes above expected per 100 taken pitches.
  - Expected strikes come from a frozen LightGBM model (location, height within the zone,
    batter and pitcher hand, count; seasons ≤ 2021).
  - Each pitch is compared with the league on earlier dates of the same season, shrunk
    toward the previous season's mean. The raw league level drifts from −1.0 (2016) to
    +0.6 (2019) to −2.1 (2025), as much as umpires differ from each other.
- **History.** Career to date, shrunk toward neutral by 530 taken pitches. That figure is a
  method-of-moments estimate on 2016–2021: the true between-umpire sd is 1.0 per 100.
- **Categories.** Fixed thresholds: ≥ +1.5 most pitcher-friendly, ≥ +0.5 pitcher-friendly,
  ≥ −0.5 neutral, ≥ −1.5 hitter-friendly, below that most hitter-friendly. Shares of games:
  5% / 15% / 45% / 30% / 5%.
- **Border pitchers.** Each starter's career share of pitches in Savant's shadow region
  (67–133% of the zone's half-size), shrunk toward the 2016–2021 league share (42.6%) by
  1,326 pitches.
- **Model columns.** The 5 category indicators, the score, the border-share gap
  (home − away) and score × gap. That is 10 columns; existing columns are unchanged.

**The measure works out of sample (2022–2025).**

| Pre-game category | Games | Pre-game score | Actual strikes above expected | Runs per game |
|---|---|---|---|---|
| Most pitcher-friendly | 443 | +2.19 | +1.72 | 8.67 |
| Pitcher-friendly | 1,389 | +0.86 | +0.59 | 8.65 |
| Neutral | 4,764 | +0.01 | +0.05 | 8.83 |
| Hitter-friendly | 2,854 | −0.93 | −0.86 | 9.04 |
| Most hitter-friendly | 246 | −1.78 | −1.52 | 9.45 |

**Your hypothesis, tested on starters** (game-clustered OLS per starter-game; effect per
umpire-score point):

| | 2017–2021 | 2022–2025 (out of sample) |
|---|---|---|
| Starter's strikes above expected | +0.82 per 100 (z 22.7) | +0.84 (z 20.6) |
| Starter's runs allowed per 9 | −0.069 (z −2.2) | −0.084 (z −2.5) |
| Extra called strikes for border-heavy starters (score × border share) | +0.071 per pct pt (z 2.1) | −0.029 (z −0.8) |
| Extra run prevention for border-heavy starters | −0.006 (z −0.2) | +0.005 (z 0.1) |

- **Pitcher-friendly umpires help starters**, in both periods: more called strikes and
  fewer runs.
- **Border-heavy starters don't benefit more out of sample.** The extra benefit appears in
  2017–2021, in-sample for the expected-strike model, then disappears; it never reaches
  runs allowed.
- **A likely reason:** pre-game border shares vary little. Their sd is about 1 percentage
  point after shrinkage, because a starter's border share is mostly noise from start to
  start.

**Model experiments** (Brier change vs the same model without umpire columns; same protocol
as above, recorded as `umpire_compact` and `umpire_v2`):

| Variant | Elo-anchored: 2017–21 | 2022–25 | V2 stumps: 2017–21 | 2022–25 |
|---|---|---|---|---|
| Categories | +0.00028 (CI +0.00010..+0.00045, 0/4) | −0.00001 (3/4) | +0.00001 (2/4) | +0.00003 (2/4) |
| Border pitchers (score, gap, score × gap) | +0.00026 (1/4) | −0.00003 (3/4) | −0.00018 (3/4) | +0.00010 (0/4) |
| Categories + border pitchers | +0.00050 (CI +0.00003..+0.00098, 0/4) | −0.00003 (3/4) | +0.00007 (3/4) | +0.00011 (0/4) |

Baselines are bit-identical to production (0.23818 / 0.24141 and 0.24082 / 0.24208).

**Conclusion: not adopted in either model.**

- **The effect is real but symmetric.** Umpire tendency moves scoring by about 0.8 runs per
  game from one end of the scale to the other. The same umpire calls both halves of the
  game, though, so the category columns carry almost no home-versus-away information. The
  Elo-anchored model pays for the extra inputs on 2017–2021.
- **The asymmetric route didn't hold.** The border-pitcher interaction was your hypothesis
  and the one route that could favour one side, and it did not survive out of sample.
- **The columns remain available.** They stay in the warehouse, opt in through
  `feature_sets.UMPIRE_GROUP_COLUMNS`, and the suites can be re-run.
- **Natural use:** like weather, umpire tendency is a run-total (over/under) signal rather
  than a winner signal.

**Validation (2026-09-30).**

- **Independent rebuild:** both tables and all 10 columns were rebuilt with separate code
  (a direct LightGBM fit, explicit date loops and career loops, numpy border
  classification).
  - Counts, categories and IDs match exactly; decimals agree to within 1e-13, from
    summation order only.
  - No score sits within 1e-9 of a threshold.
- **Plate umpire vs MLB's records:** 244/244 sampled games match, including doubleheaders
  and the untracked games.
- **Leakage:** all 134 umpire debuts score 0; all 1,181 first starts get the league share;
  each opening-day league level equals the previous season's mean.
- **Starters:** a starter's located pitches never exceed his box-score pitch count.
- **Harness:** each variant sees exactly the intended inputs, and the baselines are
  bit-identical to production.

**Known limitation, not a code error:** scores are about 18% too extreme.

- The actual game residual moves 0.82 per point of pre-game score, in both 2017–21 and
  2022–25.
- The method-of-moments shrinkage is estimated on umpire-seasons, but the career-to-date
  score weights old seasons fully while tendencies drift (year-to-year correlation ≈ 0.65).
- Recency weighting or a larger shrinkage would fix it.

The expected-strike model's mid-range drift after 2021 (predicted 0.50, called 0.46) does not
bias umpires: their average borderline-pitch mix differs by only 0.3 percentage points, worth
about 0.03 per 100.

**Recency weighting and the pitcher-friendly flag (2026-09-30, you asked).**

**Scores reweighted by recency.** An earlier plate game now counts half after 365 days, and
scores are shrunk by 1,200 neutral taken pitches.

- **Tuning.** Both settings were chosen on 2017–2021 by the error of predicting each game's
  calls from the pre-game score (`python -m src.umpire --tune`):
  - 365 / 1,200: 6.574;
  - 180 / 800: 6.574;
  - the first career-equal version: 6.652.
- **Calibration is fixed out of sample.** The 2022–2025 slope is 1.03 (was 0.82), and the
  error falls from 5.91 to 5.78.
- **Category shares** (most pitcher- to most hitter-friendly): 3.5 / 15.4 / 52.2 / 26.2 / 2.6%.
- **Unchanged:** the starters' border shares and every non-umpire column (verified).

**New column: `umpire_pitcher_friendly_flag`.** It is 1 when the pre-game score is ≥ +0.5,
i.e. either pitcher-friendly category: 19% of 2022–25 games, which average 8.6 runs against
8.9. It is the `flag` group in `feature_sets.UMPIRE_GROUP_COLUMNS`.

Re-run with the recency-weighted scores (Brier change vs no umpire columns; recorded):

| Variant | Elo-anchored: 2017–21 | 2022–25 | V2 stumps: 2017–21 | 2022–25 |
|---|---|---|---|---|
| Categories | +0.00053 (CI +0.00017..+0.00090) | +0.00007 | +0.00000 | +0.00003 |
| **Pitcher-friendly flag** | +0.00008 (1/4) | −0.00006 (3/4) | −0.00010 (3/4) | +0.00012 (0/4, CI 0.00000..+0.00023) |
| Border pitchers | +0.00029 | −0.00003 | −0.00019 (3/4) | +0.00012 (0/4) |
| Categories + border pitchers | +0.00080 (CI +0.00020..+0.00142) | +0.00001 | −0.00009 (3/4) | +0.00010 (0/4) |

**Still not adopted.**

- **The flag** is the least harmful umpire column, but it moves in opposite directions in
  the two periods in both models.
- **The cause is unchanged.** Better calibrated scores don't fix the underlying issue: the
  same umpire calls both halves of a game, so his tendency moves total runs, not the home
  team's chance of winning.
