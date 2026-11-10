import unittest
from typing import get_args

from src.features.datapoint_registry import ModelName, load_specs
from src.modeling import datapoint_ablation as da


class TestModelStyles(unittest.TestCase):
    def test_every_model_has_the_style_of_its_context(self) -> None:
        self.assertEqual(set(da.MODEL_STYLES), set(get_args(ModelName)))
        self.assertEqual(da.MODEL_STYLES["totals"], da.TotalsContext.style)
        self.assertEqual(da.MODEL_STYLES["spread"], da.SpreadContext.style)
        self.assertEqual(da.MODEL_STYLES["strikeouts"], da.StrikeoutContext.style)


class TestPlannedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = load_specs()
        self.name, self.spec = next(iter(self.specs.items()))
        self.items = list(self.spec.items)

    def test_one_family_is_one_test_with_all_its_columns(self) -> None:
        (test,) = da.planned_tests("totals", [self.name], items=False, everything=False)
        self.assertEqual((test.model, test.family, test.variant), ("totals", self.name, "family"))
        self.assertEqual(test.columns, da.family_columns(self.spec, self.spec.items, "levels"))

    def test_items_follow_their_family_in_registry_order(self) -> None:
        tests = da.planned_tests("spread", [self.name], items=True, everything=False)
        self.assertEqual(
            [test.variant for test in tests],
            ["family", *(f"item {item}" for item in self.items)],
        )
        self.assertEqual(tests[1].columns, da.family_columns(self.spec, [self.items[0]], "diff"))

    def test_no_family_filter_plans_every_family_and_everything_comes_last(self) -> None:
        tests = da.planned_tests("home_v2", None, items=False, everything=True)
        self.assertEqual([test.family for test in tests], [*self.specs, "all families"])
        every_column = {column for test in tests[:-1] for column in test.columns}
        self.assertEqual(set(tests[-1].columns), every_column)
        self.assertEqual(len(tests[-1].columns), len(set(tests[-1].columns)))

    def test_a_skipped_item_leaves_only_the_families_that_held_it(self) -> None:
        skipped = self.items[0]
        tests = da.planned_tests(
            "totals", None, items=True, everything=True, skip_items=frozenset({skipped})
        )
        kept = [item for item in self.items if item != skipped]
        expected_families = ([self.name] if kept else []) + ["all families"]
        self.assertEqual([test.family for test in tests], expected_families)
        self.assertTrue(all(f"without item {skipped}" in test.variant for test in tests))
        dropped = set(da.family_columns(self.spec, [skipped], "levels")) - set(
            da.family_columns(self.spec, kept, "levels")
        )
        self.assertFalse(dropped & set(tests[-1].columns))


if __name__ == "__main__":
    unittest.main()
