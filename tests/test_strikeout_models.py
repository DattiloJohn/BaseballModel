"""Tests for src/strikeouts/strikeout_models.py.

Simulated Poisson strikeouts and temporary folders only: no warehouse file, no network.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest import mock

import numpy as np
import pandas as pd

from src.modeling.model_store import ModelLoadError
from src.strikeouts import strikeout_models as sm
from src.totals import total_models as tm


def cell(frame: pd.DataFrame, key: object, column: str) -> float:
    """One value of ``frame`` as a number."""
    return float(cast("float", frame.at[key, column]))


def number(value: object) -> float:
    """A scalar pandas gives back, as a number."""
    return float(cast("float", value))


def simulated(seasons: list[int], per_season: int = 400, seed: int = 3) -> pd.DataFrame:
    """Starts whose strikeouts are Poisson in exp(1.5 + 0.3 * skill) times a workload."""
    rng = np.random.default_rng(seed)
    count = per_season * len(seasons)
    skill, workload = rng.normal(size=count), rng.uniform(0.6, 1.2, size=count)
    frame = pd.DataFrame(
        {
            "skill": skill,
            "workload": workload,
            "noise": rng.normal(size=count),
            "season": np.repeat(seasons, per_season),
        }
    )
    frame["strikeouts"] = rng.poisson(np.exp(1.5 + 0.3 * skill) * workload)
    return frame


class TestRegistry(unittest.TestCase):
    def test_the_families_and_their_budgets(self) -> None:
        registry = sm.build_strikeout_registry()
        self.assertEqual(
            list(registry),
            ["Ridge", "Poisson GLM", "XGBoost", "LightGBM", "CatBoost", "Random Forest",
             "HistGradientBoosting", "MLP"],
        )  # fmt: skip
        self.assertLessEqual(max(spec.search_iterations or 0 for spec in registry.values()), 40)

    def test_the_fingerprint_follows_the_search_spaces(self) -> None:
        registry = sm.build_strikeout_registry()
        widened = dict(registry)
        widened["Ridge"] = registry["Ridge"].model_copy(
            update={"parameter_space": {"ridge__alpha": [1.0, 2.0]}}
        )
        self.assertEqual(sm.registry_fingerprint(registry), sm.registry_fingerprint())
        self.assertNotEqual(sm.registry_fingerprint(widened), sm.registry_fingerprint())
        # the strikeout fingerprint never equals the totals one for the same families
        self.assertNotEqual(sm.registry_fingerprint(registry), tm.registry_fingerprint(registry))


class TestSearchAndSaving(unittest.TestCase):
    def setUp(self) -> None:
        frame = simulated([2016, 2017, 2018], per_season=300)
        self.x = frame[["skill", "workload", "noise"]]
        self.y = frame["strikeouts"]
        self.small = {
            name: sm.build_strikeout_registry()[name] for name in ("Ridge", "Poisson GLM")
        }
        self.folder = tempfile.TemporaryDirectory()
        self.directory = Path(self.folder.name)

    def tearDown(self) -> None:
        self.folder.cleanup()

    def test_a_search_finds_the_signal_and_round_trips(self) -> None:
        x_train, x_test = self.x.iloc[:600], self.x.iloc[600:]
        y_train, y_test = self.y.iloc[:600], self.y.iloc[600:]
        result = sm.run_strikeout_models(
            x_train, x_test, y_train, y_test, registry=self.small, show_progress=False
        )
        baseline = tm.squared_error(y_test, np.full(len(y_test), result.training_mean))
        self.assertLess(result.test_metrics[result.best_model_name].mse, baseline)
        with mock.patch.object(sm, "build_strikeout_registry", return_value=self.small):
            path = sm.save_strikeout_search(result, self.x, self.y, self.directory)
            self.assertTrue(path.name.startswith(sm.STRIKEOUT_SEARCH_PREFIX))
            loaded = sm.load_strikeout_search(self.x, self.y, self.directory)
        self.assertEqual(loaded.best_model_name, result.best_model_name)
        # under the full registry the small search is not reused
        with self.assertRaisesRegex(ModelLoadError, "other model families"):
            sm.load_strikeout_search(self.x, self.y, self.directory)
        with self.assertRaisesRegex(ModelLoadError, "no saved strikeout search"):
            sm.load_strikeout_search(self.x.iloc[:10], self.y.iloc[:10], self.directory)


class TestWalkForward(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = simulated([2016, 2017, 2018, 2019])
        self.columns = ["skill", "workload", "noise"]

    def test_each_season_from_earlier_seasons_only(self) -> None:
        games = sm.walk_forward_strikeouts(
            self.frame[self.columns], self.frame["strikeouts"], self.frame["season"],
            builder=sm.build_compact_strikeout_model,
        )  # fmt: skip
        self.assertEqual(sorted(games["season"].unique()), [2017, 2018, 2019])
        changed = self.frame.copy()
        changed.loc[changed["season"] == 2019, "strikeouts"] = 30
        again = sm.walk_forward_strikeouts(
            changed[self.columns], changed["strikeouts"], changed["season"],
            builder=sm.build_compact_strikeout_model,
        )  # fmt: skip
        earlier = games["season"] < 2019
        np.testing.assert_array_equal(
            again.loc[earlier, "mean"].to_numpy(), games.loc[earlier, "mean"].to_numpy()
        )
        table = sm.strikeout_season_table(games, self.frame["strikeouts"], self.frame["season"])
        self.assertTrue((table["mse"] < table["baseline_mse"]).all())
        first = self.frame[self.frame["season"] == 2016]["strikeouts"].mean()
        fold = games[games["season"] == 2017]
        self.assertAlmostEqual(
            cell(table, 2017, "baseline_mse"),
            tm.squared_error(fold["label"], np.full(len(fold), first)),
        )

    def test_the_preset_blends_four_members(self) -> None:
        train = self.frame[self.frame["season"] < 2019]
        model = sm.build_strikeout_ensemble(
            train[self.columns].iloc[:900], train["strikeouts"].iloc[:900],
            train[self.columns].iloc[900:], train["strikeouts"].iloc[900:],
        )  # fmt: skip
        self.assertIsInstance(model.mean_model, tm.MeanEnsemble)
        self.assertEqual(len(cast("tm.MeanEnsemble", model.mean_model).members), 4)
        self.assertGreater(model.size, 0)

    def test_group_ablation(self) -> None:
        frame = simulated([2019, 2020, 2021, 2022, 2023], per_season=300)
        table = sm.group_ablation(
            frame,
            {"skill": ["skill"], "workload": ["workload"], "noise": ["noise"]},
            target="strikeouts",
            season_column="season",
            builder=sm.build_compact_strikeout_model,
        )
        self.assertEqual(
            table.index.tolist(),
            ["all groups", "without skill", "without workload", "without noise", "skill",
             "skill + workload"],
        )  # fmt: skip
        self.assertEqual(cell(table, "all groups", "change_choose"), 0.0)
        self.assertGreater(cell(table, "without skill", "change_choose"), 0)  # skill helps
        self.assertGreater(cell(table, "without skill", "change_confirm"), 0)
        self.assertEqual(cell(table, "skill + workload", "n_inputs"), 2)


if __name__ == "__main__":
    unittest.main()
