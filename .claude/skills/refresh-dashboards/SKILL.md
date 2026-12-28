---
name: refresh-dashboards
description: Rebuild one or all of the project's dashboards (betting ROI, win explainer, feature power, stat stability, Baseball Analysis) and republish each published one to its artifact URL. Use after a warehouse rebuild, a new pinned model run, a template edit, or when the user asks to refresh or update a dashboard.
---

# Refresh the dashboards

Source: README §8 "Updating the dashboards" and each dashboard's row in README §2.

`ops` below is the command line of the `project-ops` skill: load that skill first for the full
command. If it is not installed, tell the user and stop.

`ops page BaseballModel build <name> [--reuse]` runs the builder, writes the copy to publish and
prints the artifact link it belongs to.

| Dashboard | `<name>` | Full build | Published |
|---|---|---|---|
| Win explainer | `win_explainer` | ~45 s | yes |
| Betting ROI | `betting_roi` | ~10 min (strikeout model refits) | yes |
| Feature power | `feature_power` | ~2–9 min (longer when it refreshes its Statcast caches) | yes |
| Stat stability | `stat_stability` | ~20 min | **local only**, never published |
| Baseball Analysis | `baseball_analysis` | ~2 min | **local only**, never published |

## Choose the mode

- **`--reuse`**: rebuilds only the page from the saved `dashboards/<name>_data.json`. Use after
  an edit to a template, to `baseball_analysis_page/` or to the shared page in `~/sports-core`
  (install that first). It keeps the old refresh time, since the data is not recomputed.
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

1. Read the command's output for errors. For betting ROI, the `--report` defaults are in the full
   log under `~/.project-ops/`.
2. Open the page locally or check it in the browser pane: the header's "Last refreshed" time
   should be new (after a full build), and no console errors.
3. **Republish every published dashboard after every rebuild, `--reuse` included**: publish the
   file the command names to the link it prints. Its document wrapper is already removed. Do not
   create a new artifact for an existing dashboard.
4. Stat stability is never published (the user deleted its artifact: do not create a new one). After
   building it, rebuild Baseball Analysis with `--reuse`, which shows it in a tab.
   Baseball Analysis is never published (artifacts cannot serve its Parquet files). Open it
   through the `dashboards` launch configuration at
   http://localhost:8765/baseball_analysis_dashboard.html.
5. A brand-new dashboard gets a first publish (with an icon and description), and its URL
   goes in its README §2 row and in the `project-ops` skill's `scripts/projects.json`.
