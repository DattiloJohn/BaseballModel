"""Search for the best feature-window lengths by walk-forward Brier score.

Sweeps the four window knobs in ``data_pipeline`` — the team rolling-average
window, the starting-pitcher Statcast window, the bullpen-usage window, and the
schedule/rest windows — one dimension at a time (others held at their current
defaults), rebuilding the dataset for each candidate and scoring it with the
leakage-safe, season-by-season :func:`walk_forward_validation`.

Because the signal in MLB single-game prediction is thin (~0.247 Brier ceiling
vs a 0.249 base-rate baseline), differences between windows are often within
noise. This tool ranks them honestly and prints the spread so you can see
whether a "winner" is real or a coin-flip. Lower Brier is better.

Run with the framework Python 3.12 (has catboost/duckdb):

    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m src.tune_windows
    ... -m src.tune_windows --dims rolling sp        # only some dimensions
    ... -m src.tune_windows --full-ensemble          # slow: deployed ensemble
    ... -m src.tune_windows --out data/window_sweep.csv

By default it scores with a fast single calibrated HistGradientBoosting model
(good enough to *rank* windows). Pass ``--full-ensemble`` to score with the
deployed calibrated ensemble instead (much slower, marginally more faithful).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier

from . import data_pipeline as dp
from .run_models import build_calibrated_ensemble, walk_forward_validation

# --- Candidate grids (edit to taste) ---------------------------------------
# Single-int windows: swept over these candidate lengths.
ROLLING_GRID = [20, 30, 40, 45, 55, 70, 90, 120, 162]   # team rolling avg (games)
SP_GRID = [20, 30, 40, 50, 60, 75, 90]                  # SP Statcast (starts)
# The model uses ONE bullpen window (the 5g diff); sweep which single length.
BULLPEN_GRID = [2, 3, 4, 5, 6, 7, 10]                   # bullpen usage (games)
# The model uses ONE rest window per game-density feature; sweep which single length.
REST_GRID = [1, 3, 5, 7, 10, 14, 21]                    # game-density (days)

DIMENSIONS = ("rolling", "sp", "bullpen", "rest")


# ---------------------------------------------------------------------------
# Feature matrix — mirrors notebook cell 65a1fc0eaf72adf4, but adapts to
# whichever bullpen/rest windows are present in a given build.
# ---------------------------------------------------------------------------
DROP_COLUMNS = {
    'teamKPct_rolling_avg_diff', 'teamInPlayRate_rolling_avg_diff',
    'teamSP_StrPct_rolling_avg_diff', 'teamAVG_rolling_avg_diff',
    'teamPitchingBBPct_rolling_avg_diff', 'teamSLG_rolling_avg_diff',
    'teamHRRate_rolling_avg_diff', 'teamSP_BBPct_rolling_avg_diff',
    'teamRunsPerAB_rolling_avg_diff', 'teamBattingR_rolling_avg_diff',
    'teamPopupRate_rolling_avg_diff', 'teamLDRate_rolling_avg_diff',
    'teamBABIP_rolling_avg_diff', 'teamAvgLA_rolling_avg_diff',
    'teamFBRate_rolling_avg_diff', 'teamSP_FIP_rolling_avg_diff',
    'teamAvgDistance_rolling_avg_diff', 'teamAvgDist_rolling_avg_diff',
    'teamSP_PPI_rolling_avg_diff', 'teamLHBfrac_rolling_avg_diff',
}
STATIC_COLUMNS = [
    'park_factor',
    'teamSP_sc_arm_angle_diff', 'teamSP_sc_whiff_rate_diff',
    'teamSP_sc_csw_rate_diff', 'teamSP_sc_hard_hit_diff',
    'teamSP_sc_barrel_diff', 'teamSP_sc_xwoba_diff',
    'sp_matchup_xwOBA_diff', 'pyth_winpct_diff',
]


def feature_columns(mlb: pd.DataFrame, bullpen_windows, rest_windows) -> list[str]:
    """Model feature list for a given build (only columns actually present)."""
    rolling = [f"{c}_rolling_avg_diff" for c in dp.rolling_avg_columns
               if f"{c}_rolling_avg_diff" not in DROP_COLUMNS]
    rest = ([f"{d}_diff" for d in
             (['rest_days'] + [f"games_last_{w}d" for w in rest_windows]
              + ['consecutive_games_streak', 'day_after_night'])])
    bullpen = [f"bullpen_ip_{w}g_diff" for w in bullpen_windows]
    cols = rolling + rest + STATIC_COLUMNS + bullpen
    return [c for c in cols if c in mlb.columns]


def seasons_of(mlb: pd.DataFrame) -> pd.Series:
    if "season" in mlb.columns:
        return mlb["season"].astype(int)
    return pd.to_datetime(mlb["game_date"]).dt.year.astype(int)


# ---------------------------------------------------------------------------
# Estimator builders
# ---------------------------------------------------------------------------
def _fast_builder(x_fit, y_fit, x_cal, y_cal):
    """A quick, well-calibrated single model — enough to *rank* windows."""
    base = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=300,
        l2_regularization=1.0, random_state=2025,
    ).fit(x_fit, y_fit)
    cal = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
    cal.fit(x_cal, y_cal)
    return cal


def evaluate(window, sp_window, bullpen_windows, rest_windows, builder):
    """Rebuild the dataset with these windows and return mean walk-forward Brier."""
    art = dp.build_dataset(
        window=window, sp_window=sp_window,
        bullpen_windows=tuple(bullpen_windows), rest_windows=tuple(rest_windows),
        cache=True,
    )
    mlb = art["MLB"].copy()
    mlb["isWinHome"] = (mlb["home_score"] > mlb["away_score"]).astype(int)
    cols = feature_columns(mlb, bullpen_windows, rest_windows)
    x, y = mlb[cols], mlb["isWinHome"]
    wf = walk_forward_validation(x, y, seasons_of(mlb), estimator_builder=builder)
    return float(wf["brier"].mean()), int(len(cols))


# ---------------------------------------------------------------------------
# Sweep one dimension at a time, others fixed at pipeline defaults.
# ---------------------------------------------------------------------------
def sweep(dims, builder) -> pd.DataFrame:
    base = dict(
        window=dp.ROLLING_WINDOW, sp_window=dp.SP_WINDOW,
        bullpen_windows=(5,),                       # model uses a single bullpen window
        rest_windows=tuple(dp.REST_WINDOWS),
    )
    grids = {
        "rolling": ("window", ROLLING_GRID, lambda v: {"window": v}),
        "sp": ("sp_window", SP_GRID, lambda v: {"sp_window": v}),
        "bullpen": ("bullpen_windows", BULLPEN_GRID, lambda v: {"bullpen_windows": (v,)}),
        "rest": ("rest_windows", REST_GRID, lambda v: {"rest_windows": (v,)}),
    }
    rows = []
    for dim in dims:
        knob, grid, override = grids[dim]
        print(f"\n=== sweeping {dim} ({knob}) over {grid} ===")
        for v in grid:
            cfg = {**base, **override(v)}
            t0 = time.time()
            brier, n_feat = evaluate(
                cfg["window"], cfg["sp_window"],
                cfg["bullpen_windows"], cfg["rest_windows"], builder)
            dt = time.time() - t0
            rows.append({"dimension": dim, "value": v, "brier": brier,
                         "n_features": n_feat, "seconds": round(dt, 1)})
            print(f"  {dim:8} = {v:<20} brier={brier:.5f}  "
                  f"({n_feat} feats, {dt:.0f}s)")
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("BEST WINDOW PER DIMENSION (lower Brier = better)")
    print("=" * 60)
    for dim, g in df.groupby("dimension"):
        g = g.sort_values("brier")
        best = g.iloc[0]
        spread = g["brier"].max() - g["brier"].min()
        flag = "  <-- within noise" if spread < 0.0005 else ""
        print(f"  {dim:8} best = {best['value']!s:<12} "
              f"brier={best['brier']:.5f}  (spread {spread:.5f}){flag}")
    print("\nNote: a spread < ~0.0005 across a dimension means the choice barely "
          "moves the needle on this low-signal target — don't over-tune it.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", nargs="+", default=list(DIMENSIONS),
                    choices=DIMENSIONS, help="which windows to sweep")
    ap.add_argument("--full-ensemble", action="store_true",
                    help="score with the deployed calibrated ensemble (slow)")
    ap.add_argument("--out", type=Path, default=None,
                    help="write full results table to this CSV")
    args = ap.parse_args(argv)

    builder = build_calibrated_ensemble if args.full_ensemble else _fast_builder
    print(f"Scoring with: {'deployed ensemble' if args.full_ensemble else 'fast HGB'}")

    df = sweep(args.dims, builder)
    report(df)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
