"""Bootstrap blocks are calendar days in Eastern time (src/modeling/calibration_metrics.py)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.modeling import calibration_metrics as cm


class TestCalendarDayCodes(unittest.TestCase):
    def test_a_doubleheader_shares_one_calendar_day(self) -> None:
        first_pitches = pd.Series(
            pd.to_datetime(["2023-04-01 13:05", "2023-04-01 19:05", "2023-04-01 20:05"])
        ).dt.tz_localize("America/New_York")
        codes = cm.calendar_day_codes(first_pitches)
        self.assertEqual(codes[0], codes[1])
        self.assertEqual(codes[1], codes[2])

    def test_the_next_day_is_its_own_block(self) -> None:
        first_pitches = pd.Series(
            pd.to_datetime(["2023-04-01 20:05", "2023-04-02 13:05"])
        ).dt.tz_localize("America/New_York")
        codes = cm.calendar_day_codes(first_pitches)
        self.assertNotEqual(codes[0], codes[1])

    def test_plain_dates_pass_through(self) -> None:
        codes = cm.calendar_day_codes(
            np.array(["2023-04-01", "2023-04-01", "2023-04-02"], dtype="datetime64[D]")
        )
        self.assertEqual(list(codes), [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
