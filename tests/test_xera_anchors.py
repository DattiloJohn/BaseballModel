"""Tests for the per-season xERA anchors' arithmetic."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analysis.xera_anchors import runs_per_woba_point, within_season_slope


def test_within_season_slope_ignores_season_levels() -> None:
    frame = pd.DataFrame(
        {
            "season": [1, 1, 1, 2, 2, 2],
            "x": [0.30, 0.32, 0.34, 0.40, 0.42, 0.44],
            "y": [3.4, 4.0, 4.6, 9.4, 10.0, 10.6],
        }
    )
    assert within_season_slope(frame, "x", "y") == pytest.approx(30.0)


def test_runs_per_woba_point_is_pa_per_nine_times_earned_share_over_scale() -> None:
    result = runs_per_woba_point(
        pd.Series([38.0]), pd.Series([27.0]), pd.Series([0.9]), pd.Series([1.2])
    )
    assert result.iloc[0] == pytest.approx(38.0 * 0.9 / 1.2)
