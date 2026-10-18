"""Tests for src.core.lightgbm_params: validation and the estimators it builds."""

from __future__ import annotations

import unittest

import pandas as pd
from pydantic import ValidationError

from src.core.lightgbm_params import LightGBMParams, frozen_categories


def _params(**overrides: object) -> LightGBMParams:
    settings: dict[str, object] = {
        "objective": "regression",
        "n_estimators": 10,
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 5,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": 3,
    }
    settings.update(overrides)
    return LightGBMParams.model_validate(settings)


class TestValidation(unittest.TestCase):
    def test_multiclass_requires_num_class(self) -> None:
        with self.assertRaises(ValidationError):
            _params(objective="multiclass")

    def test_regression_rejects_num_class(self) -> None:
        with self.assertRaises(ValidationError):
            _params(num_class=3)

    def test_unknown_parameter_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            _params(num_leafs=7)

    def test_wrong_type_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            _params(n_estimators="10")


class TestEstimators(unittest.TestCase):
    def test_regressor_carries_every_parameter(self) -> None:
        regressor = _params().regressor(n_jobs=2)
        parameters = regressor.get_params()
        self.assertEqual(parameters["objective"], "regression")
        self.assertEqual(parameters["num_leaves"], 7)
        self.assertEqual(parameters["n_jobs"], 2)
        self.assertEqual(parameters["verbose"], -1)
        self.assertNotIn("num_class", parameters)
        self.assertTrue(parameters["deterministic"])
        self.assertTrue(parameters["force_row_wise"])

    def test_classifier_passes_num_class(self) -> None:
        classifier = _params(objective="multiclass", num_class=5).classifier(n_jobs=1)
        self.assertEqual(classifier.get_params()["num_class"], 5)

    def test_binary_classifier_needs_no_num_class(self) -> None:
        classifier = _params(objective="binary").classifier(n_jobs=1)
        self.assertEqual(classifier.get_params()["objective"], "binary")
        self.assertNotIn("num_class", classifier.get_params())
        with self.assertRaises(ValueError):
            _params(objective="binary").regressor(n_jobs=1)

    def test_estimator_kind_must_match_objective(self) -> None:
        with self.assertRaises(ValueError):
            _params(objective="multiclass", num_class=5).regressor(n_jobs=1)
        with self.assertRaises(ValueError):
            _params().classifier(n_jobs=1)


class TestFrozenCategories(unittest.TestCase):
    def test_only_training_categories_survive(self) -> None:
        values = pd.Series(["SL", "FF", "XX", "FF"])
        training_rows = pd.Series([True, True, False, False])
        categories = frozen_categories(values, training_rows)
        self.assertEqual(list(categories.cat.categories), ["FF", "SL"])
        self.assertEqual(categories.isna().tolist(), [False, False, True, False])
        self.assertEqual(categories.iloc[3], "FF")


if __name__ == "__main__":
    unittest.main()
