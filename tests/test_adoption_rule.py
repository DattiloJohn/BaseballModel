import unittest
from typing import get_args

import numpy as np
import pandas as pd

from src.modeling import model_experiments as me
from src.modeling.bundles.suites import BUNDLE_SUITES
from src.modeling.calibration_metrics import PairedBrierComparison, paired_brier_difference


def comparison(mean: float, low: float, high: float, improved: int = 4) -> PairedBrierComparison:
    seasons = {2017: mean, 2018: mean, 2019: mean, 2021: mean}
    return PairedBrierComparison(
        games=6000, mean_difference=mean, ci_low=low, ci_high=high,
        season_differences=seasons, seasons_improved=improved,
    )  # fmt: skip


class TestZScore(unittest.TestCase):
    def test_the_error_is_read_off_the_interval(self) -> None:
        # width 3.92 * 0.0001 -> standard error 0.0001
        result = comparison(-0.0002, -0.000396, -0.000004)
        self.assertAlmostEqual(result.z_score(), -0.0002 / (0.000392 / 3.919927969), places=9)
        self.assertAlmostEqual(result.z_score(2.0), result.z_score() / 2.0)

    def test_a_zero_width_interval(self) -> None:
        self.assertEqual(comparison(0.0, 0.0, 0.0).z_score(), 0.0)
        self.assertEqual(comparison(-0.001, -0.001, -0.001).z_score(), float("-inf"))
        self.assertEqual(comparison(0.001, 0.001, 0.001).z_score(), float("inf"))


class TestAdoptionRule(unittest.TestCase):
    def test_the_pre_registered_rule_is_the_default(self) -> None:
        rule = me.AdoptionRule()
        # the interval spans 0 and fewer than all seasons improve: fails the old rule
        weak = comparison(-0.00025, -0.0005, 0.00001, improved=3)
        self.assertEqual(rule.holds(weak, "selection"), weak.meets_adoption_rule())
        self.assertFalse(rule.holds(weak, "selection"))

    def test_the_calibrated_rule_is_a_one_sided_test(self) -> None:
        rule = me.AdoptionRule(kind="calibrated_two_stage", alpha=0.10)
        error = 0.0001
        width = 2 * 1.959963984540054 * error
        passes = comparison(-1.3 * error, -1.3 * error - width / 2, -1.3 * error + width / 2, 3)
        fails = comparison(-1.2 * error, -1.2 * error - width / 2, -1.2 * error + width / 2, 3)
        self.assertTrue(rule.holds(passes, "selection"))  # z = -1.3 < -1.2816
        self.assertFalse(rule.holds(fails, "selection"))  # z = -1.2
        self.assertFalse(passes.meets_adoption_rule())  # the old rule would not have taken it

    def test_the_spread_widens_the_error_and_is_never_below_one(self) -> None:
        rule = me.AdoptionRule(
            kind="calibrated_two_stage", alpha=0.10,
            spreads={"selection": 0.5, "confirmation": 1.1},
        )  # fmt: skip
        width = 2 * 1.959963984540054 * 0.0001
        result = comparison(-0.000135, -0.000135 - width / 2, -0.000135 + width / 2)
        self.assertTrue(rule.holds(result, "selection"))  # spread 0.5 is taken as 1: z = -1.35
        self.assertFalse(rule.holds(result, "confirmation"))  # z = -1.35 / 1.1 = -1.23

    def test_the_rule_is_stored_with_the_protocol(self) -> None:
        stored = me.ValidationProtocol.model_validate_json(
            me.ELO_ANCHORED_PROTOCOL.model_dump_json()
        )
        self.assertEqual(stored.adoption_rule, me.ELO_ANCHORED_RULE)
        self.assertEqual(me.PROTOCOL.adoption_rule.kind, "pre_registered")


class TestSuiteRules(unittest.TestCase):
    def test_only_the_elo_anchored_feature_suites_use_the_calibrated_rule(self) -> None:
        for suite in get_args(me.Suite):
            protocol = me.SUITE_PROTOCOLS[suite]
            calibrated = suite.endswith("_compact")
            self.assertEqual(protocol.adoption_rule.kind == "calibrated_two_stage", calibrated)
            # the periods themselves are unchanged (sealed suites stop at 2024 on purpose)
            own_periods: dict[str, me.ValidationProtocol] = {
                "market": me.MARKET_PROTOCOL,
                "offset": me.OFFSET_PROTOCOL,
                "offset_v2": me.OFFSET_PROTOCOL,
                **dict.fromkeys(me.STRUCTURE_SUITES, me.SEALED_PROTOCOL),
                **dict.fromkeys(me.RATING_SUITES, me.SEALED_PROTOCOL),
                "openers": me.SEALED_PROTOCOL,
                "club_debut_compact": me.SEALED_ELO_ANCHORED_PROTOCOL,
                "rapm_compact": me.SEALED_ELO_ANCHORED_PROTOCOL,
                "comps_compact": me.SEALED_ELO_ANCHORED_PROTOCOL,
                **dict.fromkeys(BUNDLE_SUITES, me.SEALED_ELO_ANCHORED_PROTOCOL),
            }
            reference = own_periods.get(suite, me.PROTOCOL)
            self.assertEqual(
                protocol.model_copy(update={"adoption_rule": reference.adoption_rule}), reference
            )

    def test_score_experiment_applies_each_periods_rule(self) -> None:
        generator = np.random.default_rng(4)
        rows = 4000
        seasons = np.repeat([2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025], rows // 8)
        days = np.tile(np.arange(rows // 8) // 5, 8)
        dates = pd.Series(
            [
                pd.Timestamp(f"{s}-07-01") + pd.Timedelta(days=int(d))
                for s, d in zip(seasons, days, strict=True)
            ]
        )
        chance = generator.uniform(0.3, 0.7, rows)
        labels = (generator.uniform(size=rows) < chance).astype(int)
        index = pd.Index(np.arange(rows), name="game_id")
        baseline = pd.DataFrame(
            {"label": labels, "probability": np.full(rows, 0.5), "date": dates.to_numpy(),
             "season": seasons}, index=index,
        )  # fmt: skip
        candidate = pd.DataFrame({"probability": 0.5 + 0.08 * (chance - 0.5)}, index=index)
        rule = me.ELO_ANCHORED_RULE
        results = me.score_experiment(candidate, baseline, me.ELO_ANCHORED_PROTOCOL)
        for period, result in results.items():
            joined = baseline.join(candidate.rename(columns={"probability": "c"}))
            rows_in = joined[me.PROTOCOL.period_of(joined["season"]) == period]
            direct = paired_brier_difference(
                rows_in["label"], rows_in["probability"], rows_in["c"], rows_in["date"],
                rows_in["season"],
            )  # fmt: skip
            self.assertEqual(result.meets_rule, rule.holds(direct, period))


if __name__ == "__main__":
    unittest.main()
