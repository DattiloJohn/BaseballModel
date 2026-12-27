"""Bootstrap blocks are calendar days in Eastern time (src/modeling/calibration_metrics.py)."""

from __future__ import annotations

import unittest

import numpy as np

from src.modeling import calibration_metrics as cm


class TestCalendarDayCodes(unittest.TestCase):
    def test_plain_dates_pass_through(self) -> None:
        codes = cm.calendar_day_codes(
            np.array(["2023-04-01", "2023-04-01", "2023-04-02"], dtype="datetime64[D]")
        )
        self.assertEqual(list(codes), [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
