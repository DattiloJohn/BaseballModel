"""Tests for src/statcast/fit_reference (2016 stores the pitch fit at release, not at 50 ft)."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.analysis.analytics_data import PITCH_COLUMNS, PitchQuery, pitch_query_sql
from src.statcast.fit_reference import FIT_AT_RELEASE_SEASON, pitches_at_reference_sql

ACCELERATION = {"ax": -8.0, "ay": 27.0, "az": -16.0}
AT_RELEASE = {"vx0": 3.0, "vy0": -133.0, "vz0": -4.0}
RELEASE_FT = 54.5


def _restated(rows: list[dict[str, object]]) -> pd.DataFrame:
    connection = duckdb.connect()
    connection.register("pitches", pd.DataFrame(rows))
    sql = f"SELECT * FROM {pitches_at_reference_sql('pitches')} ORDER BY game_year"
    frame = connection.execute(sql).df()
    connection.close()
    return frame


def _row(season: int, release_pos_y: float | None = RELEASE_FT) -> dict[str, object]:
    return {"game_year": season, "release_pos_y": release_pos_y, **AT_RELEASE, **ACCELERATION}


def _time_to_50_ft() -> float:
    roots = np.roots([0.5 * ACCELERATION["ay"], AT_RELEASE["vy0"], RELEASE_FT - 50.0]).real
    return float(min(root for root in roots if root > 0))


def test_2016_velocities_move_to_50_ft_and_other_seasons_stay() -> None:
    frame = _restated([_row(FIT_AT_RELEASE_SEASON), _row(FIT_AT_RELEASE_SEASON + 1)])
    for axis in "xyz":
        at_release, acceleration = AT_RELEASE[f"v{axis}0"], ACCELERATION[f"a{axis}"]
        expected = at_release + acceleration * _time_to_50_ft()
        assert frame[f"v{axis}0"].iloc[0] == pytest.approx(expected, abs=1e-9)
        assert frame[f"v{axis}0"].iloc[1] == at_release
    assert list(frame.columns) == list(_row(FIT_AT_RELEASE_SEASON))


def test_a_2016_pitch_without_a_release_distance_has_no_velocity() -> None:
    frame = _restated([_row(FIT_AT_RELEASE_SEASON, release_pos_y=None)])
    assert frame[["vx0", "vy0", "vz0"]].isna().all(axis=None)


def test_the_analytics_loader_restates_only_queries_that_read_the_fit() -> None:
    fit_query = PitchQuery(columns=("game_year", "vy0"))
    assert str(FIT_AT_RELEASE_SEASON) in pitch_query_sql(fit_query)
    assert str(FIT_AT_RELEASE_SEASON) not in pitch_query_sql(PitchQuery(columns=PITCH_COLUMNS))
