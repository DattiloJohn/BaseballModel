"""Unit tests for the pure baseball formulas, canonical definitions and odds math."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from src.core import functions as fn


def series(*values: float) -> pd.Series[float]:
    return pd.Series(list(values), dtype="float64")


class TestBattingFormulas(unittest.TestCase):
    def test_batting_average(self) -> None:
        self.assertAlmostEqual(fn.batting_average(series(50), series(200)).iloc[0], 0.25)

    def test_on_base_percentage(self) -> None:
        # (H + BB + HBP) / (AB + BB + HBP + SF) = 70 / 220
        obp = fn.on_base_percentage(series(50), series(20), series(0), series(0), series(200))
        self.assertAlmostEqual(obp.iloc[0], 70 / 220)

    def test_slugging_percentage(self) -> None:
        # H=10, 2B=2, 3B=1, HR=1 -> 1B=6; TB = 6 + 4 + 3 + 4 = 17; SLG = 17/10
        slg = fn.slugging_percentage(series(10), series(2), series(1), series(1), series(10))
        self.assertAlmostEqual(slg.iloc[0], 1.7)

    def test_isolated_power_equals_slugging_minus_average(self) -> None:
        hits, doubles, triples, home_runs, at_bats = (
            series(10),
            series(2),
            series(1),
            series(1),
            series(40),
        )
        iso = fn.isolated_power(doubles, triples, home_runs, at_bats).iloc[0]
        slg = fn.slugging_percentage(hits, doubles, triples, home_runs, at_bats).iloc[0]
        avg = fn.batting_average(hits, at_bats).iloc[0]
        self.assertAlmostEqual(iso, slg - avg, places=9)

    def test_zero_at_bats_is_nan(self) -> None:
        self.assertTrue(math.isnan(fn.batting_average(series(0), series(0)).iloc[0]))


class TestRateDenominators(unittest.TestCase):
    """Rates must use plate appearances / batters faced, not AB / outs."""

    def test_batting_rates_use_plate_appearances(self) -> None:
        # AB=500, BB=50 -> PA=550 (no HBP/SF in the box score)
        at_bats, walks, strikeouts, home_runs = series(500), series(50), series(120), series(20)
        strikeout_rate = fn.batter_strikeout_rate(strikeouts, at_bats, walks).iloc[0]
        self.assertAlmostEqual(strikeout_rate, 120 / 550)
        self.assertAlmostEqual(fn.batter_walk_rate(walks, at_bats).iloc[0], 50 / 550)
        self.assertAlmostEqual(fn.home_run_rate(home_runs, at_bats, walks).iloc[0], 20 / 550)
        self.assertNotAlmostEqual(strikeout_rate, 120 / 500, places=4)

    def test_pitching_rates_use_batters_faced_not_outs(self) -> None:
        # IP=9 -> 27 outs; +8 H +3 BB = 38 batters faced
        innings, hits, walks, strikeouts = series(9.0), series(8), series(3), series(9)
        self.assertAlmostEqual(
            fn.pitcher_strikeout_rate(strikeouts, innings, hits, walks).iloc[0], 9 / 38
        )
        self.assertAlmostEqual(fn.pitcher_walk_rate(walks, innings, hits).iloc[0], 3 / 38)
        outs_only = fn.pitcher_strikeout_rate(strikeouts, innings).iloc[0]
        self.assertAlmostEqual(outs_only, 9 / 27)
        self.assertGreater(
            outs_only, fn.pitcher_strikeout_rate(strikeouts, innings, hits, walks).iloc[0]
        )

    def test_pitches_per_plate_appearance(self) -> None:
        # 150 pitches over PA = 34 AB + 4 BB = 38
        rate = fn.pitches_per_plate_appearance(series(150), series(34), series(4))
        self.assertAlmostEqual(rate.iloc[0], 150 / 38)

    def test_rate_denominators_are_zero_safe(self) -> None:
        self.assertTrue(math.isnan(fn.pitcher_strikeout_rate(series(5), series(0)).iloc[0]))
        self.assertTrue(math.isnan(fn.batter_walk_rate(series(0), series(0)).iloc[0]))
        self.assertTrue(
            math.isnan(fn.pitches_per_plate_appearance(series(10), series(0), series(0)).iloc[0])
        )


class TestPitchingFormulas(unittest.TestCase):
    def test_walks_plus_hits_per_inning(self) -> None:
        # (BB + H) / IP = (3 + 6) / 9 = 1.0
        whip = fn.walks_plus_hits_per_inning(series(3), series(6), series(9))
        self.assertAlmostEqual(whip.iloc[0], 1.0)

    def test_fip_is_the_constant_when_components_are_zero(self) -> None:
        fip = fn.fielding_independent_pitching(
            series(0), series(0), series(0), series(0), series(9), fip_constant=3.15
        )
        self.assertAlmostEqual(fip.iloc[0], 3.15)

    def test_per_nine_innings(self) -> None:
        self.assertAlmostEqual(fn.per_nine_innings(series(2), series(9)).iloc[0], 2.0)

    def test_zero_innings_is_nan(self) -> None:
        whip = fn.walks_plus_hits_per_inning(series(1), series(1), series(0))
        self.assertTrue(math.isnan(whip.iloc[0]))


class TestPitchDescriptionSets(unittest.TestCase):
    """The canonical swing/whiff sets that every whiff/CSW/swing rate is built from."""

    def test_foul_tip_is_a_whiff_but_a_foul_is_not(self) -> None:
        # A foul tip is caught for a strike, so Statcast counts it as a swing-and-miss.
        self.assertIn("foul_tip", fn.WHIFF_DESCRIPTIONS)
        self.assertNotIn("foul", fn.WHIFF_DESCRIPTIONS)
        self.assertIn("foul_tip", fn.SWING_DESCRIPTIONS)
        self.assertIn("foul", fn.SWING_DESCRIPTIONS)

    def test_called_strikes_and_balls_are_not_swings(self) -> None:
        self.assertNotIn("called_strike", fn.SWING_DESCRIPTIONS)
        self.assertNotIn("ball", fn.SWING_DESCRIPTIONS)

    def test_missed_bunts_are_whiffs(self) -> None:
        for description in ("missed_bunt", "bunt_foul_tip"):
            self.assertIn(description, fn.WHIFF_DESCRIPTIONS)

    def test_every_whiff_is_also_a_swing(self) -> None:
        """Otherwise whiff% could exceed 1."""
        self.assertLessEqual(fn.WHIFF_DESCRIPTIONS, fn.SWING_DESCRIPTIONS)

    def test_no_swing_is_silently_contact(self) -> None:
        contact = {"foul", "hit_into_play", "hit_into_play_no_out", "hit_into_play_score"}
        unaccounted = fn.SWING_DESCRIPTIONS - fn.WHIFF_DESCRIPTIONS - contact
        self.assertEqual(unaccounted, set(), f"swings classified as neither: {unaccounted}")


def _probability(odds: float) -> float:
    probability = fn.american_to_probability(odds)
    assert probability is not None
    return probability


def _decimal_odds(odds: float) -> float:
    decimal_odds = fn.american_to_decimal(odds)
    assert decimal_odds is not None
    return decimal_odds


class TestOddsConversion(unittest.TestCase):
    def test_favorite_implied_probability(self) -> None:
        self.assertAlmostEqual(_probability(-150), 150 / 250)

    def test_underdog_implied_probability(self) -> None:
        self.assertAlmostEqual(_probability(150), 100 / 250)

    def test_missing_prices_stay_missing(self) -> None:
        self.assertIsNone(fn.american_to_probability(None))
        self.assertIsNone(fn.american_to_decimal(float("nan")))

    def test_favorite_decimal_odds(self) -> None:
        self.assertAlmostEqual(_decimal_odds(-200), 1.5)

    def test_underdog_decimal_odds(self) -> None:
        self.assertAlmostEqual(_decimal_odds(150), 2.5)


class TestInningsPitchedNotation(unittest.TestCase):
    """Box-score IP is thirds-in-the-decimal (5.1 = 5 1/3), not a decimal."""

    def test_whole_innings_unchanged(self) -> None:
        self.assertAlmostEqual(fn.ip_to_decimal(series(7.0)).iloc[0], 7.0)

    def test_one_third(self) -> None:
        self.assertAlmostEqual(fn.ip_to_decimal(series(5.1)).iloc[0], 5 + 1 / 3)

    def test_two_thirds(self) -> None:
        self.assertAlmostEqual(fn.ip_to_decimal(series(5.2)).iloc[0], 5 + 2 / 3)

    def test_zero_and_partial_first_inning(self) -> None:
        self.assertAlmostEqual(fn.ip_to_decimal(series(0.0)).iloc[0], 0.0)
        self.assertAlmostEqual(fn.ip_to_decimal(series(0.2)).iloc[0], 2 / 3)

    def test_nan_preserved(self) -> None:
        self.assertTrue(pd.isna(fn.ip_to_decimal(series(np.nan)).iloc[0]))

    def test_strict_rejects_true_decimals(self) -> None:
        with self.assertRaises(ValueError):
            fn.ip_to_decimal(series(5.7))

    def test_non_strict_allows_override(self) -> None:
        self.assertAlmostEqual(fn.ip_to_decimal(series(5.0), strict=False).iloc[0], 5.0)

    def test_conversion_is_monotonic(self) -> None:
        converted = fn.ip_to_decimal(series(5.0, 5.1, 5.2, 6.0))
        self.assertTrue((converted.diff().dropna() > 0).all())

    def test_bullpen_subtraction_is_correct(self) -> None:
        # 9.0 total - 5.2 starter = 3 1/3 bullpen innings, not 3.8.
        bullpen = fn.ip_to_decimal(series(9.0)) - fn.ip_to_decimal(series(5.2))
        self.assertAlmostEqual(bullpen.iloc[0], 3 + 1 / 3)

    def test_whip_uses_true_innings(self) -> None:
        whip = fn.walks_plus_hits_per_inning(
            series(2.0), series(4.0), fn.ip_to_decimal(series(5.2))
        )
        self.assertAlmostEqual(whip.iloc[0], 6.0 / (5 + 2 / 3))


if __name__ == "__main__":
    unittest.main()
