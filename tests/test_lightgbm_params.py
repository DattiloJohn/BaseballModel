"""Tests for src.lightgbm_params: validation and the estimators it builds."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from src.lightgbm_params import LightGBMParams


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

    def test_classifier_passes_num_class(self) -> None:
        classifier = _params(objective="multiclass", num_class=5).classifier(n_jobs=1)
        self.assertEqual(classifier.get_params()["num_class"], 5)

    def test_estimator_kind_must_match_objective(self) -> None:
        with self.assertRaises(ValueError):
            _params(objective="multiclass", num_class=5).regressor(n_jobs=1)
        with self.assertRaises(ValueError):
            _params().classifier(n_jobs=1)


if __name__ == "__main__":
    unittest.main()
