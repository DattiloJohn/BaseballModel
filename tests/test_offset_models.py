"""Tests for src/modeling/offset_models.py and the offset suites of model_experiments.

Synthetic frames only — no warehouse file.
"""

from __future__ import annotations

import unittest
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from scipy.special import expit, logit
from xgboost import XGBClassifier

from src.modeling import elo_model
from src.modeling import model_experiments as me
from src.modeling.offset_models import OffsetBooster, OffsetLogistic


def _data(
    rows: int = 3000, seed: int = 0, signal: float = 0.5
) -> tuple[pd.DataFrame, pd.Series[int]]:
    rng = np.random.default_rng(seed)
    features = pd.DataFrame(
        {
            "elo_logit": rng.normal(0.1, 0.35, rows),
            "x": rng.normal(2.0, 3.0, rows),
            "noise": rng.normal(size=rows),
        }
    )
    log_odds = features["elo_logit"] + signal * (features["x"] - 2.0) / 3.0
    labels = pd.Series((rng.uniform(size=rows) < expit(log_odds)).astype(int))
    return features, labels


def _newton_fit(
    offset: NDArray[np.float64], design: NDArray[np.float64], outcome: NDArray[np.float64],
    penalty: NDArray[np.float64],
) -> NDArray[np.float64]:  # fmt: skip
    """An independent penalised-likelihood solver, by Newton's method."""
    theta: NDArray[np.float64] = np.zeros(design.shape[1])
    for _ in range(50):
        probability = expit(offset + design @ theta)
        gradient = design.T @ (probability - outcome) + penalty * theta
        hessian = (design * (probability * (1 - probability))[:, None]).T @ design
        theta = theta - np.linalg.solve(hessian + np.diag(penalty), gradient)
    return theta


class TestOffsetLogistic(unittest.TestCase):
    def test_matches_an_independent_newton_fit_with_and_without_a_free_slope(self) -> None:
        features, labels = _data()
        offset = features["elo_logit"].to_numpy()
        inputs = features[["x", "noise"]]
        z = ((inputs - inputs.mean()) / inputs.std(ddof=0)).to_numpy()
        for free_slope in (False, True):
            unpenalised = [np.ones(len(offset))] + ([offset] if free_slope else [])
            design = np.column_stack([*unpenalised, z])
            penalty = np.r_[np.zeros(len(unpenalised)), [1 / 0.01] * 2]
            theta = _newton_fit(offset, design, labels.to_numpy(float), penalty)
            model = OffsetLogistic("elo_logit", 0.01, free_slope).fit(features, labels)
            np.testing.assert_allclose(
                model.predict_proba(features)[:, 1], expit(offset + design @ theta), atol=1e-5
            )
            self.assertAlmostEqual(model.intercept_, theta[0], places=4)
            expected_slope = 1 + theta[1] if free_slope else 1.0
            self.assertAlmostEqual(model.offset_slope_, expected_slope, places=4)

    def test_the_offset_is_neither_penalised_nor_rescaled(self) -> None:
        features, labels = _data()
        model = OffsetLogistic("elo_logit", 1e-9).fit(features, labels)
        probability = model.predict_proba(features)[:, 1]
        np.testing.assert_allclose(
            logit(probability), features["elo_logit"] + model.intercept_, atol=1e-5
        )
        shifted = features.assign(elo_logit=features["elo_logit"] + 1.0)
        np.testing.assert_allclose(
            logit(model.predict_proba(shifted)[:, 1]), logit(probability) + 1.0, atol=1e-9
        )

    def test_a_missing_offset_is_refused(self) -> None:
        features, labels = _data(200)
        features.loc[3, "elo_logit"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing or infinite"):
            OffsetLogistic().fit(features, labels)


def _boosters(learning_rate: float) -> dict[str, Any]:
    return {
        "xgboost": XGBClassifier(n_estimators=30, max_depth=1, learning_rate=learning_rate),
        "lightgbm": LGBMClassifier(
            n_estimators=30, num_leaves=2, learning_rate=learning_rate, verbose=-1
        ),
        "catboost": CatBoostClassifier(
            iterations=30, depth=1, learning_rate=learning_rate, verbose=False,
            allow_writing_files=False,
        ),
    }  # fmt: skip


def _native_probability(
    fitted: Any, features: pd.DataFrame, offset: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The library's own prediction with the offset handed back to it."""
    if isinstance(fitted, XGBClassifier):
        probability = fitted.predict_proba(features, base_margin=offset)[:, 1]
    elif isinstance(fitted, LGBMClassifier):
        probability = expit(offset + fitted.booster_.predict(features, raw_score=True))
    else:
        pool = Pool(features, baseline=offset)
        probability = fitted.predict(pool, prediction_type="Probability")[:, 1]
    return np.asarray(probability, dtype=float)


class TestOffsetBooster(unittest.TestCase):
    def test_predicts_as_each_library_does_with_the_offset_passed_back(self) -> None:
        features, labels = _data()
        offset = features["elo_logit"].to_numpy()
        for name, booster in _boosters(0.1).items():
            model = OffsetBooster(booster, "elo_logit").fit(features, labels)
            np.testing.assert_allclose(
                model.predict_proba(features)[:, 1],
                _native_probability(model.booster_, features, offset),
                atol=1e-5, err_msg=name,
            )  # fmt: skip

    def test_barely_boosting_returns_the_offset(self) -> None:
        features, labels = _data()
        for name, booster in _boosters(1e-5).items():
            model = OffsetBooster(booster, "elo_logit").fit(features, labels)
            np.testing.assert_allclose(
                model.predict_proba(features)[:, 1], expit(features["elo_logit"]),
                atol=1e-4, err_msg=name,
            )  # fmt: skip

    def test_the_trees_do_not_relearn_the_offset(self) -> None:
        # labels follow the offset alone: trees that were fitted without it would add it twice
        features, labels = _data(rows=20_000, signal=0.0)
        for name, booster in _boosters(0.1).items():
            model = OffsetBooster(booster, "elo_logit").fit(features, labels)
            slope = np.polyfit(features["elo_logit"], logit(model.predict_proba(features)[:, 1]), 1)
            self.assertAlmostEqual(slope[0], 1.0, delta=0.12, msg=name)

    def test_a_probability_column_is_read_as_log_odds(self) -> None:
        features, labels = _data()
        as_probability = features.assign(elo_prob=expit(features["elo_logit"]))
        for booster in _boosters(1e-5).values():
            model = OffsetBooster(booster, "elo_prob", offset_is_probability=True)
            model.fit(as_probability, labels)
            np.testing.assert_allclose(
                model.predict_proba(as_probability)[:, 1], as_probability["elo_prob"], atol=1e-4
            )

    def test_an_unknown_booster_is_refused(self) -> None:
        features, labels = _data(200)
        from sklearn.linear_model import LogisticRegression

        with self.assertRaisesRegex(TypeError, "no offset support"):
            OffsetBooster(LogisticRegression(), "elo_logit").fit(features, labels)


def _experiment_data(seasons: tuple[int, ...], columns: tuple[str, ...]) -> me.ExperimentData:
    rng = np.random.default_rng(1)
    season_values = pd.Series(np.repeat(list(seasons), 700))
    features = pd.DataFrame({c: rng.normal(size=len(season_values)) for c in columns})
    if "elo_prob_home" in columns:
        features["elo_prob_home"] = expit(features["elo_prob_home"] * 0.35)
    else:
        features[me.SEASON_HELPER] = season_values.to_numpy()
    labels = pd.Series((rng.uniform(size=len(season_values)) < 0.53).astype(int))
    day = pd.Series(pd.to_timedelta(np.arange(len(season_values)) % 60, unit="D"))
    dates = pd.to_datetime(season_values.astype(str) + "-07-01") + day
    return me.ExperimentData(
        features, labels, season_values, dates, pd.Series(np.arange(len(season_values)))
    )


class TestOffsetSuites(unittest.TestCase):
    SEASONS = (2016, 2017, 2021, 2022, 2024, 2025, 2026)

    def test_the_offset_suites_confirm_through_2024_only(self) -> None:
        for suite in ("offset", "offset_v2"):
            protocol = me.SUITE_PROTOCOLS[suite]
            self.assertEqual(protocol.confirmation_last_season, 2024)
            self.assertEqual(protocol.adoption_rule.kind, "pre_registered")
            periods = protocol.period_of(pd.Series([2024, 2025, 2026]))
            self.assertEqual(periods.tolist(), ["confirmation", "", ""])
            catalog = me.experiment_catalog(suite)
            names = [entry.spec.name for entry in catalog]
            self.assertEqual(len(names), len(set(names)))
            self.assertIn("baseline", catalog[0].spec.description)

    def test_data_through_drops_later_seasons_and_keeps_rows_aligned(self) -> None:
        data = _experiment_data(self.SEASONS, elo_model.COMPACT_FEATURES)
        kept = me.data_through(data, 2024)
        self.assertEqual(int(kept.seasons.max()), 2024)
        for values in kept:
            self.assertTrue(values.index.equals(kept.features.index))

    def test_a_run_never_predicts_2025_or_2026(self) -> None:
        compact = _experiment_data(self.SEASONS, elo_model.COMPACT_FEATURES)
        v2 = _experiment_data(self.SEASONS, ("elo_prob_home", "elo_pre_diff", "other"))
        predicted: list[pd.DataFrame] = []
        real = me.out_of_sample

        def spy(data: me.ExperimentData, builder: Any) -> pd.DataFrame:
            predictions = real(data, builder)
            predicted.append(predictions)
            return predictions

        with (
            mock.patch.object(me, "compact_data", return_value=compact),
            mock.patch.object(me, "v2_data", return_value=v2),
            mock.patch.object(me, "out_of_sample", side_effect=spy),
        ):
            results = me.run_suite(mock.MagicMock(), "offset")
        self.assertEqual(len(results), len(me.experiment_catalog("offset")))
        self.assertEqual(len(predicted), len(results))
        for predictions in predicted:
            self.assertEqual(int(predictions["season"].max()), 2024)
            self.assertTrue(predictions["probability"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
