"""Unit tests for the pure sabermetric formulas and odds math in functions.py.

Run with either:
    python -m unittest discover -s tests
    pytest tests/
"""
import math
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import functions as fn  # noqa: E402


def s(*vals):
    return pd.Series(list(vals), dtype="float64")


class TestBattingFormulas(unittest.TestCase):
    def test_avg(self):
        self.assertAlmostEqual(fn.AVG(s(50), s(200)).iloc[0], 0.25)

    def test_obp(self):
        # (H + BB + HBP) / (AB + BB + HBP + SF) = 70 / 220
        self.assertAlmostEqual(fn.OBP(s(50), s(20), s(0), s(0), s(200)).iloc[0], 70 / 220)

    def test_slg(self):
        # TB = 1B + 2*2B + 3*3B + 4*HR; with H=10,2B=2,3B=1,HR=1 -> 1B=6
        # TB = 6 + 4 + 3 + 4 = 17 ; SLG = 17/10
        self.assertAlmostEqual(fn.SLG(s(10), s(2), s(1), s(1), s(10)).iloc[0], 1.7)

    def test_iso_equals_slg_minus_avg(self):
        H, doubles, triples, hr, ab = s(10), s(2), s(1), s(1), s(40)
        iso = fn.ISO(doubles, triples, hr, ab).iloc[0]
        slg = fn.SLG(H, doubles, triples, hr, ab).iloc[0]
        avg = fn.AVG(H, ab).iloc[0]
        self.assertAlmostEqual(iso, slg - avg, places=9)

    def test_zero_ab_is_nan(self):
        self.assertTrue(math.isnan(fn.AVG(s(0), s(0)).iloc[0]))


class TestPitchingFormulas(unittest.TestCase):
    def test_era(self):
        # ER=3, IP=9 -> 3.00
        self.assertAlmostEqual(fn.ERA(s(3), s(9)).iloc[0], 3.0)

    def test_whip(self):
        # (BB + H)/IP = (3+6)/9 = 1.0
        self.assertAlmostEqual(fn.WHIP(s(3), s(6), s(9)).iloc[0], 1.0)

    def test_fip_constant_only_when_neutral(self):
        # 13*HR + 3*(BB+HBP) - 2*K = 0 when HR=BB=HBP=K=0 -> FIP == constant
        self.assertAlmostEqual(fn.FIP(s(0), s(0), s(0), s(0), s(9), fip_constant=3.15).iloc[0], 3.15)

    def test_hr_per_nine(self):
        # HR=2, IP=9 -> 2.0
        self.assertAlmostEqual(fn.HRPerNine(s(2), s(9)).iloc[0], 2.0)

    def test_zero_ip_is_nan(self):
        self.assertTrue(math.isnan(fn.WHIP(s(1), s(1), s(0)).iloc[0]))


class TestPitchEventFlags(unittest.TestCase):
    def setUp(self):
        self.desc = pd.Series([
            "swinging_strike", "swinging_strike_blocked", "called_strike",
            "foul", "foul_tip", "hit_into_play", "ball",
        ])

    def test_whiff_excludes_foul_tip_and_called(self):
        got = fn.whiff_flag(self.desc).tolist()
        self.assertEqual(got, [True, True, False, False, False, False, False])

    def test_swing_includes_fouls_and_balls_in_play(self):
        got = fn.swing_flag(self.desc).tolist()
        self.assertEqual(got, [True, True, False, True, True, True, False])

    def test_csw_is_called_plus_whiff(self):
        got = fn.csw_flag(self.desc).tolist()
        self.assertEqual(got, [True, True, True, False, False, False, False])

    def test_ball_is_not_a_swing(self):
        self.assertFalse(fn.swing_flag(pd.Series(["ball"])).iloc[0])


class TestOddsMath(unittest.TestCase):
    def test_implied_probability_negative(self):
        self.assertAlmostEqual(fn.implied_probability(-150), 150 / 250)

    def test_implied_probability_positive(self):
        self.assertAlmostEqual(fn.implied_probability(150), 100 / 250)

    def test_implied_probabilities_symmetric_bounds(self):
        self.assertTrue(0 < fn.implied_probability(-110) < 1)
        self.assertTrue(0 < fn.implied_probability(220) < 1)

    def test_american_to_decimal_negative(self):
        # -200 -> 1 - (100/-200) = 1.5
        self.assertAlmostEqual(fn.american_to_decimal(-200), 1.5)

    def test_american_to_decimal_positive(self):
        # +150 -> (150/100)+1 = 2.5
        self.assertAlmostEqual(fn.american_to_decimal(150), 2.5)


if __name__ == "__main__":
    unittest.main()
