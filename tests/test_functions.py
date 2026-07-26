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

    def test_woba_matches_published_formula(self):
        # wOBA = (0.690*uBB + 0.722*HBP + 0.888*1B + 1.271*2B + 1.616*3B
        #         + 2.101*HR) / (AB + BB - IBB + SF + HBP)
        # AB=500 BB=50 IBB=5 HBP=5 SF=5 1B=100 2B=25 3B=3 HR=20 -> uBB=45
        # num = 31.05 + 3.61 + 88.8 + 31.775 + 4.848 + 42.02 = 202.103
        # den = 500 + 50 - 5 + 5 + 5 = 555
        got = fn.wOBA(bb=s(50), hbp=s(5), singles=s(100), doubles=s(25),
                      triples=s(3), hr=s(20), ab=s(500), sf=s(5), ibb=s(5)).iloc[0]
        self.assertAlmostEqual(got, 202.103 / 555, places=9)

    def test_woba_denominator_is_pa_not_hits(self):
        """Guards the original bug: denominator collapsed to H+BB+SF+HBP."""
        kw = dict(bb=s(50), hbp=s(5), singles=s(100), doubles=s(25),
                  triples=s(3), hr=s(20), ab=s(500), sf=s(5), ibb=s(0))
        got = fn.wOBA(**kw).iloc[0]
        num = 0.690*50 + 0.722*5 + 0.888*100 + 1.271*25 + 1.616*3 + 2.101*20
        self.assertAlmostEqual(got, num / (500 + 50 + 5 + 5), places=9)  # PA denominator
        buggy = num / (148 + 50 + 5 + 5)  # H+BB+SF+HBP, the old wrong denominator
        self.assertNotAlmostEqual(got, buggy, places=3)

    def test_woba_ibb_excluded_from_both_sides(self):
        """Intentional walks must drop out of numerator AND denominator."""
        base = dict(hbp=s(0), singles=s(100), doubles=s(0), triples=s(0),
                    hr=s(0), ab=s(400), sf=s(0))
        no_ibb = fn.wOBA(bb=s(40), ibb=s(0), **base).iloc[0]
        with_ibb = fn.wOBA(bb=s(40), ibb=s(10), **base).iloc[0]
        # 10 of the 40 walks become intentional: uBB 40->30, PA 440->430
        self.assertAlmostEqual(no_ibb, (0.690*40 + 0.888*100) / 440, places=9)
        self.assertAlmostEqual(with_ibb, (0.690*30 + 0.888*100) / 430, places=9)
        self.assertLess(with_ibb, no_ibb)


class TestRateDenominators(unittest.TestCase):
    """Rates must use plate appearances / batters faced, not AB / outs."""

    def test_batting_rates_use_pa_not_ab(self):
        # AB=500, BB=50 -> PA=550 (no HBP/SF in the boxscore)
        ab, bb, k, hr = s(500), s(50), s(120), s(20)
        self.assertAlmostEqual(fn.KPercentageBatting(k, ab, bb).iloc[0], 120 / 550)
        self.assertAlmostEqual(fn.BBRate(bb, ab).iloc[0], 50 / 550)
        self.assertAlmostEqual(fn.HRRate(hr, ab, bb).iloc[0], 20 / 550)
        # and NOT the old AB denominator
        self.assertNotAlmostEqual(fn.KPercentageBatting(k, ab, bb).iloc[0], 120 / 500, places=4)

    def test_pitching_rates_use_batters_faced_not_outs(self):
        # IP=9 -> 27 outs; +8 H +3 BB = 38 batters faced
        ip, hits, bb, k = s(9.0), s(8), s(3), s(9)
        self.assertAlmostEqual(fn.KPercentage(k, ip, hits, bb).iloc[0], 9 / 38)
        self.assertAlmostEqual(fn.BBPercentage(bb, ip, hits).iloc[0], 3 / 38)
        # the old form divided by outs only, inflating the rate
        self.assertAlmostEqual(fn.KPercentage(k, ip).iloc[0], 9 / 27)
        self.assertGreater(fn.KPercentage(k, ip).iloc[0],
                           fn.KPercentage(k, ip, hits, bb).iloc[0])

    def test_sp_rates_delegate_with_batters_faced(self):
        ip, h, bb, k = s(6.0), s(5), s(2), s(7)
        self.assertAlmostEqual(fn.SP_KPercentage(k, ip, h, bb).iloc[0], 7 / (18 + 5 + 2))
        self.assertAlmostEqual(fn.SP_BBPercentage(bb, ip, h).iloc[0], 2 / (18 + 5 + 2))

    def test_pitches_per_pa(self):
        # 150 pitches seen over PA = 34 AB + 4 BB = 38
        self.assertAlmostEqual(fn.PitchesPerPA(s(150), s(34), s(4)).iloc[0], 150 / 38)

    def test_rate_denominators_zero_safe(self):
        self.assertTrue(math.isnan(fn.KPercentage(s(5), s(0)).iloc[0]))
        self.assertTrue(math.isnan(fn.BBRate(s(0), s(0)).iloc[0]))
        self.assertTrue(math.isnan(fn.PitchesPerPA(s(10), s(0), s(0)).iloc[0]))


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

    def test_whiff_includes_foul_tip_excludes_foul_and_called(self):
        # order: swinging_strike, swinging_strike_blocked, called_strike,
        #        foul, foul_tip, hit_into_play, ball
        # A foul TIP is caught by the catcher and is a strike -> Statcast counts it
        # as a swing-and-miss. A regular FOUL is contact and is not a whiff.
        got = fn.whiff_flag(self.desc).tolist()
        self.assertEqual(got, [True, True, False, False, True, False, False])

    def test_swing_includes_fouls_and_balls_in_play(self):
        got = fn.swing_flag(self.desc).tolist()
        self.assertEqual(got, [True, True, False, True, True, True, False])

    def test_csw_is_called_plus_whiff(self):
        # CSW picks up the foul_tip too, since it is a whiff
        got = fn.csw_flag(self.desc).tolist()
        self.assertEqual(got, [True, True, True, False, True, False, False])

    def test_foul_tip_is_a_whiff_but_foul_is_not(self):
        """Regression guard: the distinction that was previously inverted."""
        self.assertTrue(fn.whiff_flag(pd.Series(["foul_tip"])).iloc[0])
        self.assertFalse(fn.whiff_flag(pd.Series(["foul"])).iloc[0])
        # both are still swings
        self.assertTrue(fn.swing_flag(pd.Series(["foul_tip"])).iloc[0])
        self.assertTrue(fn.swing_flag(pd.Series(["foul"])).iloc[0])

    def test_missed_bunts_are_whiffs(self):
        """Bunt offers that miss must be whiffs, not contact."""
        for d in ("missed_bunt", "bunt_foul_tip"):
            self.assertTrue(fn.whiff_flag(pd.Series([d])).iloc[0], d)

    def test_every_whiff_is_also_a_swing(self):
        """Invariant: the whiff numerator must be a subset of the swing denominator.

        Otherwise whiff% could exceed 1, and any swing missing from the whiff set
        is implicitly classified as contact.
        """
        self.assertTrue(fn.WHIFF_DESCRIPTIONS <= fn.SWING_DESCRIPTIONS)

    def test_no_swing_is_silently_contact(self):
        """Every swing is either a whiff or a genuine contact event."""
        contact = {"foul", "hit_into_play", "hit_into_play_no_out", "hit_into_play_score"}
        unaccounted = fn.SWING_DESCRIPTIONS - fn.WHIFF_DESCRIPTIONS - contact
        self.assertEqual(unaccounted, set(), f"swings classified as neither: {unaccounted}")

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


class TestInningsPitchedNotation(unittest.TestCase):
    """Box-score IP is thirds-in-the-decimal (5.1 = 5 1/3), not a decimal."""

    def test_whole_innings_unchanged(self):
        self.assertAlmostEqual(fn.ip_to_decimal(s(7.0)).iloc[0], 7.0)

    def test_one_third(self):
        self.assertAlmostEqual(fn.ip_to_decimal(s(5.1)).iloc[0], 5 + 1 / 3)

    def test_two_thirds(self):
        self.assertAlmostEqual(fn.ip_to_decimal(s(5.2)).iloc[0], 5 + 2 / 3)

    def test_zero_and_partial_first_inning(self):
        self.assertAlmostEqual(fn.ip_to_decimal(s(0.0)).iloc[0], 0.0)
        self.assertAlmostEqual(fn.ip_to_decimal(s(0.2)).iloc[0], 2 / 3)

    def test_nan_preserved(self):
        self.assertTrue(pd.isna(fn.ip_to_decimal(s(np.nan)).iloc[0]))

    def test_strict_rejects_true_decimals(self):
        # A source that switched to real decimals must fail loudly, not be mangled.
        with self.assertRaises(ValueError):
            fn.ip_to_decimal(s(5.7))

    def test_non_strict_allows_override(self):
        self.assertAlmostEqual(fn.ip_to_decimal(s(5.0), strict=False).iloc[0], 5.0)

    def test_conversion_is_monotonic(self):
        out = fn.ip_to_decimal(s(5.0, 5.1, 5.2, 6.0))
        self.assertTrue((out.diff().dropna() > 0).all())

    def test_bullpen_subtraction_is_correct(self):
        # 9.0 total - 5.2 starter = 3 1/3 bullpen innings, not 3.8.
        total = fn.ip_to_decimal(s(9.0))
        starter = fn.ip_to_decimal(s(5.2))
        self.assertAlmostEqual((total - starter).iloc[0], 3 + 1 / 3)

    def test_whip_uses_true_innings(self):
        # 5.2 IP, 6 baserunners -> 6 / 5.667, not 6 / 5.2
        whip = fn.WHIP(s(2.0), s(4.0), fn.ip_to_decimal(s(5.2)))
        self.assertAlmostEqual(whip.iloc[0], 6.0 / (5 + 2 / 3))


if __name__ == "__main__":
    unittest.main()
