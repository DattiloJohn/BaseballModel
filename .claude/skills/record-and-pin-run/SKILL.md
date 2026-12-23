---
name: record-and-pin-run
description: Record a new walk-forward run of the home-win model, save its fitted model, and pin both as the adopted V2 run and artifact so the dashboards use them. Use after the feature set or warehouse changes, when a new season is loaded, or when the user asks to record, refit or pin the V2 model.
---

# Record and pin a V2 run

Source: README §2 "Saving runs and fitted models", the `BaseballModel.ipynb` row, and §8
"Updating the dashboards".

`ops` below is the command line of the `project-ops` skill: load that skill first for the full
command. If it is not installed, tell the user and stop.

`PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`.

## 1. Preconditions

- The warehouse is fresh (`ops warehouse BaseballModel stale`).
- **The tree is clean and committed.** A dirty run is stored with `dirty = true` and a content
  digest; a run that will be cited or pinned must come from a commit. Commit or stash first
  (ask the user before committing).
- Checks pass (`ops check BaseballModel`).

## 2. Run the notebook

`src/notebooks/BaseballModel.ipynb`, parameters cell:

- `FEATURE_SET_VERSION = "v2"`
- `RECORD_RUN = True` (walk-forward cell) to write `meta.model_runs`, `model_run_seasons` and
  `model_run_predictions`.
- `SAVE_MODEL` stays `True` (it is the default): the winner is saved to
  `data/models/<artifact_id>.joblib` and indexed in `meta.model_artifacts`. Never skip it.

Execute it headless in the background (it can take a long time; keep `BASEBALL_N_JOBS` at
the cap). Note the new `run_id` and `artifact_id` from the output, or list them:

```bash
$PY -m src.modeling.model_runs --history
$PY -m src.modeling.model_store --list
```

## 3. Check before pinning

- Compare the new run with the pinned one (`ADOPTED_V2_RUN_ID`): pooled and per-season Brier,
  game count, `input_hash`. Explain any change by what changed in the data or code.
- `code_version` is a plain commit and `dirty` is false.
- The saved model's holdout scores match what the notebook printed.
- Show the comparison to the user and get their agreement before pinning.

## 4. Pin

- `src/modeling/model_runs.py`: `ADOPTED_V2_RUN_ID = "<new run_id>"`.
- `src/modeling/model_store.py`: `ADOPTED_V2_ARTIFACT_ID = "<new artifact_id>"`.
- If the saved model's holdout split differs from the notebook's 60/40, set `TEST_SHARE` in
  `dashboards/build_feature_power_dashboard.py` to its split.
- Update the README places that quote the pinned ids or their numbers (§2 betting ROI row,
  §9 figures) and run the tests again.

## 5. Follow through

Rebuild and republish the dashboards that read the pinned run or model (betting ROI, win
explainer, feature power) with the `refresh-dashboards` skill.
