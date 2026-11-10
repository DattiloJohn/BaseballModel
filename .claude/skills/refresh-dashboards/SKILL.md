---
name: refresh-dashboards
description: Rebuild one or all of the project's dashboards (betting ROI, win explainer, feature power, stat stability, Baseball Analysis) and republish each published one to its artifact URL. Use after a warehouse rebuild, a new pinned model run, a template edit, or when the user asks to refresh or update a dashboard.
---

# Refresh the dashboards

Source: README §8 "Updating the dashboards" and each dashboard's row in README §2. Run from
the repo root. `PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`.

| Dashboard | Command | Time | Artifact |
|---|---|---|---|
| Win explainer | `$PY -m dashboards.build_win_explainer_dashboard` | ~45 s | https://claude.ai/artifact/AQL275uzt3JpwuV1aihanG |
| Betting ROI | `$PY -m dashboards.build_betting_roi_dashboard --report` | ~10 min (strikeout model refits) | https://claude.ai/artifact/1D5YvDFPuyupoFBUURukGq |
| Feature power | `$PY -m dashboards.build_feature_power_dashboard` | ~2–9 min (longer when it refreshes its Statcast caches) | https://claude.ai/artifact/Mts6DLdFHNfAFbeJS1kX9k |
| Stat stability | `$PY -m dashboards.build_stat_stability_dashboard` | ~20 min | https://claude.ai/artifact/DGGQgMudikUo9J4GvTy2v2 |
| Baseball Analysis | `$PY -m dashboards.build_baseball_analysis_dashboard` | ~2 min | **local only**, never published |

## Choose the mode

- **`--reuse`**: rebuilds only the page from the saved `dashboards/<name>_data.json`. Use after
  a template edit. It keeps the old refresh time, since the data is not recomputed.
- **Full build**: recomputes from the warehouse, the saved models and the recorded runs. Use
  after new data, a rebuild or a new pinned run.

None of these rebuild warehouse tables, retrain models or record runs. If the data is stale,
update the warehouse first (`rebuild-warehouse` skill). For V2 numbers to cover new games,
record and pin a new run first (`record-and-pin-run` skill).

## Before a full build

- **Feature power** opens the warehouse **read-write**: close every other connection
  (notebooks, other builders). It refreshes the three cached Statcast aggregates if stale.
  If the pinned model was saved with a different holdout than the notebook's, set
  `TEST_SHARE` in `dashboards/build_feature_power_dashboard.py` to that model's split (0.4 for
  the 60/40 split), or the build stops on the holdout Brier check.
- **Stat stability** takes ~20 minutes: run it in the background.
- Run builds one at a time if they open the warehouse.

## Check, then republish (no need to ask)

1. Read the builder's output for errors and, for betting ROI, the `--report` defaults.
2. Open the page locally or check it in the browser pane: the header's "Last refreshed" time
   should be new (after a full build), and no console errors.
3. **Republish every published dashboard after every rebuild, `--reuse` included**, to its
   own URL in the table above. Publish a copy of `dashboards/<name>_dashboard.html` with the
   document wrapper removed (doctype, `html`, `head`, `body`, charset and viewport tags), since
   the artifact service adds its own. Do not create a new artifact for an existing dashboard.
4. Baseball Analysis is never published (artifacts cannot serve its Parquet files). Open it
   through the `dashboards` launch configuration at
   http://localhost:8765/baseball_analysis_dashboard.html.
5. A brand-new dashboard gets a first publish (with an icon and description), and its URL
   goes in its README §2 row and in this skill's table.
