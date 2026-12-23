"""Compute candidate features from the warehouse and report their coverage (read-only).

In plain words: works out the 100 tested pitch measurements and reports how often each is available.

CLI
---
    python -m src.pitch_metrics.candidates                  # all 100
    python -m src.pitch_metrics.candidates --features 1 25  # chosen plan numbers
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from src.core.config import get_settings
from src.pitch_metrics.candidates.context import FeatureContext, load_raw_pitches
from src.pitch_metrics.candidates.registry import compute_features
from src.warehouse.warehouse import connect


def main(argv: list[str] | None = None) -> int:
    """Print each feature's share of pitches with a value, and its mean and SD."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, nargs="+", help="plan numbers (default all)")
    arguments = parser.parse_args(argv)
    connection = connect(read_only=True)
    try:
        pitches = load_raw_pitches(connection)
    finally:
        connection.close()
    context = FeatureContext(pitches, n_jobs=get_settings().runtime.n_jobs)
    print(f"{len(context):,} pitches")
    for feature, values in compute_features(context, arguments.features):
        finite = values[np.isfinite(values)]
        mean, spread = (finite.mean(), finite.std()) if finite.size else (np.nan, np.nan)
        print(
            f"{feature.number:>3} {feature.name:<22} {finite.size / len(values):7.2%} "
            f"mean {mean:12.5g}  sd {spread:12.5g}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
