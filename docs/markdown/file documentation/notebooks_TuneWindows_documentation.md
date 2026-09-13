# `src/notebooks/TuneWindows.ipynb`

## Purpose

# Tune feature windows

Searches for the best lengths of the feature pipeline's window knobs — team rolling-average
window, starter Statcast window, bullpen-usage window and the schedule-density window — by
**leakage-safe walk-forward Brier score**.

Each dimension is swept one at a time (the others at their defaults). Every candidate
rebuilds the features, prepares the same model frame the model notebooks train on
(March–May excluded) and scores the curated feature set season by season out of sample.
On this thin-signal target (~0.247 ceiling) the spread across a dimension is often within
noise: the goal is to *avoid a bad window*, not to chase a big edge.

Kernel: the framework Python 3.12 (`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`).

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

# Tune feature windows

Searches for the best lengths of the feature pipeline's window knobs — team rolling-average
window, starter Statcast window, bullpen-usage window and the schedule-density window — by
**leakage-safe walk-forward Brier score**.

Each dimension is swept one at a time (the others at their defaults). Every candidate
rebuilds the features, prepares the same model frame the model notebooks train on
(March–May excluded) and scores the curated feature set season by season out of sample.
On this thin-signal target (~0.247 ceiling) the spread across a dimension is often within
noise: the goal is to *avoid a bad window*, not to chase a big edge.

Kernel: the framework Python 3.12 (`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`).

### Cell 2 (code)

```python
import matplotlib.pyplot as plt

from src import reporting
from src import tune_windows as tw
from src.config import get_settings
from src.data_pipeline import DEFAULT_FEATURE_WINDOWS
from src.run_models import build_calibrated_ensemble

print("default windows:", DEFAULT_FEATURE_WINDOWS.model_dump())
print("CPU cap (BASEBALL_N_JOBS):", get_settings().runtime.n_jobs)
```

### Cell 3 (markdown)

## 1. Candidate grids

Edit these to widen or narrow the search, then re-run the sweep cell.

### Cell 4 (code)

```python
search_space = tw.WindowSearchSpace(
    rolling=tuple(range(20, 101, 5)),  # team rolling average (games)
    sp=tuple(range(20, 101, 5)),  # starter Statcast (starts)
    bullpen=(2, 3, 4, 5, 6, 7, 10),  # bullpen usage (games)
    rest=(1, 3, 5, 7, 10, 14, 21),  # game density (days)
)
dimensions = ("rolling", "sp", "bullpen", "rest")
feature_set_version = "v2"

# A fast single calibrated HGB is good enough to rank windows; the deployed ensemble is a
# slower, marginally more faithful final confirmation.
use_deployed_ensemble = False
estimator_builder = build_calibrated_ensemble if use_deployed_ensemble else tw.fast_calibrated_model
```

### Cell 5 (markdown)

## 2. Run the sweep

Rebuilds the feature frame once per candidate (the gold Statcast aggregates are read from
the warehouse, so each rebuild takes seconds with the fast scorer).

### Cell 6 (code)

```python
results = tw.sweep(dimensions, estimator_builder, feature_set_version, search_space)
results
```

### Cell 7 (markdown)

## 3. Best window per dimension

### Cell 8 (code)

```python
reporting.print_sweep_report(results)

best_windows = (
    results.sort_values("brier")
    .groupby("dimension", as_index=False)
    .first()[["dimension", "value", "brier", "n_features"]]
)
best_windows
```

### Cell 9 (markdown)

## 4. Brier vs window per dimension

The dashed line is each dimension's best. A nearly flat curve means the choice barely
matters on this target.

### Cell 10 (code)

```python
swept_dimensions = list(results["dimension"].unique())
figure, axes = plt.subplots(
    1, len(swept_dimensions), figsize=(5 * len(swept_dimensions), 4), squeeze=False
)
for axis, dimension in zip(axes[0], swept_dimensions, strict=True):
    candidates = results[results["dimension"] == dimension].sort_values("value")
    best = candidates.loc[candidates["brier"].idxmin()]
    axis.plot(candidates["value"], candidates["brier"], marker="o")
    axis.axhline(best["brier"], ls="--", color="green", alpha=0.6)
    axis.scatter(
        [best["value"]], [best["brier"]], color="green", zorder=5, label=f"best={best['value']}"
    )
    axis.set_title(dimension)
    axis.set_xlabel("window")
    axis.set_ylabel("walk-forward Brier")
    axis.legend()
plt.tight_layout()
plt.show()
```

### Cell 11 (markdown)

## 5. (Optional) Save results to CSV

### Cell 12 (code)

```python
output_path = get_settings().paths.data_dir / "window_sweep.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(output_path, index=False)
print(f"wrote {output_path}")
```
