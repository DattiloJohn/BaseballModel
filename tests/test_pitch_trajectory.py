"""Tests for src/statcast/pitch_trajectory (front-of-plate location across the 2026 plane change).

Synthetic in-memory DuckDB rows checked against an independent numpy solve of the same
constant-acceleration flight. No warehouse.
"""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.statcast import pitch_trajectory as trajectory
from tests.support import (
    FRONT_OF_PLATE_FT,
    MIDDLE_OF_PLATE_FT,
    create_table,
    flight_time_to_plane,
    front_minus_middle_ft,
)

FIT: dict[str, float] = {
    "vx0": 6.0,
    "vy0": -133.0,
    "vz0": -4.0,
    "ax": -10.0,
    "ay": 27.0,
    "az": -16.0,
}
"""A plausible four-seamer's 9-parameter fit (velocity at y = 50 ft and acceleration)."""
POSITION_AT_REFERENCE: dict[str, float] = {"x": -0.6, "z": 5.2}
"""Where the pitch is at y = 50 ft."""


def _position(axis: str, plane_ft: float) -> float:
    """The pitch's ``axis`` position at ``plane_ft``, integrated forward in numpy."""
    time = flight_time_to_plane(FIT["vy0"], FIT["ay"], plane_ft)
    return POSITION_AT_REFERENCE[axis] + FIT[f"v{axis}0"] * time + FIT[f"a{axis}"] * time**2 / 2


def _front_of_plate(rows: list[dict[str, object]]) -> pd.DataFrame:
    """``plate_at_front_sql`` for both axes over ``rows``, in row order."""
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    create_table(connection, "silver.pitches", pd.DataFrame(rows))
    front = connection.execute(
        f"SELECT {trajectory.plate_at_front_sql('p', 'x')} AS x, "
        f"{trajectory.plate_at_front_sql('p', 'z')} AS z FROM silver.pitches p ORDER BY row_id"
    ).df()
    connection.close()
    return front


def _pitch(season: int, plane_ft: float, row_id: int = 1, **fields: object) -> dict[str, object]:
    """A pitch whose stored plate location is measured at ``plane_ft``."""
    return {
        "row_id": row_id,
        "game_year": season,
        "plate_x": _position("x", plane_ft),
        "plate_z": _position("z", plane_ft),
        **FIT,
        **fields,
    }


class TestPlaneConstants(unittest.TestCase):
    def test_the_planes_are_the_front_and_the_middle_of_the_plate(self) -> None:
        self.assertEqual(trajectory.PLATE_FRONT_FT, FRONT_OF_PLATE_FT)
        self.assertAlmostEqual(trajectory.PLATE_MIDDLE_FT * 12, 8.5)
        self.assertEqual(trajectory.PLATE_AT_MIDDLE_FIRST_SEASON, 2026)


class TestPlateAtFront(unittest.TestCase):
    def test_seasons_before_the_change_keep_the_stored_value_to_the_bit(self) -> None:
        stored = _pitch(2025, FRONT_OF_PLATE_FT)
        front = _front_of_plate([stored]).iloc[0]
        self.assertEqual(front["x"], stored["plate_x"])
        self.assertEqual(front["z"], stored["plate_z"])

    def test_a_pitch_measured_at_the_middle_is_moved_to_the_front(self) -> None:
        front = _front_of_plate([_pitch(2026, MIDDLE_OF_PLATE_FT)]).iloc[0]
        self.assertAlmostEqual(front["x"], _position("x", FRONT_OF_PLATE_FT), places=9)
        self.assertAlmostEqual(front["z"], _position("z", FRONT_OF_PLATE_FT), places=9)

    def test_later_seasons_are_moved_too(self) -> None:
        front = _front_of_plate([_pitch(2027, MIDDLE_OF_PLATE_FT)]).iloc[0]
        self.assertAlmostEqual(front["z"], _position("z", FRONT_OF_PLATE_FT), places=9)

    def test_a_descending_pitch_is_about_an_inch_higher_at_the_front(self) -> None:
        shift_in = 12 * front_minus_middle_ft(FIT["vz0"], FIT["az"], FIT["vy0"], FIT["ay"])
        self.assertGreater(shift_in, 0.5)
        self.assertLess(shift_in, 1.5)
        front = _front_of_plate([_pitch(2026, MIDDLE_OF_PLATE_FT)]).iloc[0]
        stored = _pitch(2026, MIDDLE_OF_PLATE_FT)["plate_z"]
        self.assertAlmostEqual(12 * (front["z"] - float(str(stored))), shift_in, places=7)

    def test_a_pitch_without_a_fit_has_no_front_position_from_2026(self) -> None:
        rows = [
            _pitch(2026, MIDDLE_OF_PLATE_FT, row_id=1, vz0=None, vx0=None),
            _pitch(2025, FRONT_OF_PLATE_FT, row_id=2, vz0=None, vx0=None),
        ]
        front = _front_of_plate(rows)
        self.assertTrue(front[["x", "z"]].iloc[0].isna().all())
        self.assertEqual(front["z"].iloc[1], rows[1]["plate_z"])


if __name__ == "__main__":
    unittest.main()
