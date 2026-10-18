"""Tests for src.core.moved_modules: the old-to-new module map and loading files saved before the move."""

from __future__ import annotations

import pickle
import sys
import types
import unittest
from pathlib import Path

from src.core.moved_modules import MOVED_TO_FOLDER, load_pickle, moved_reference
from src.modeling import backtest
from src.modeling.model_store import HoldoutMetrics

ROOT = Path(__file__).resolve().parent.parent


class TestMovedReference(unittest.TestCase):
    def test_dotted_names_and_commands_move(self) -> None:
        self.assertEqual(moved_reference("src.run_models"), "src.modeling.run_models")
        self.assertEqual(
            moved_reference("python -m src.warehouse --check"),
            "python -m src.warehouse.warehouse --check",
        )
        self.assertEqual(
            moved_reference('mock.patch("src.data_pipeline.build_game_features")'),
            'mock.patch("src.features.data_pipeline.build_game_features")',
        )

    def test_file_paths_move(self) -> None:
        self.assertEqual(
            moved_reference('"src/statcast_aggregates.py",'),
            '"src/statcast/statcast_aggregates.py",',
        )
        self.assertEqual(moved_reference("src/odds_api/close.py"), "src/odds/odds_api/close.py")

    def test_the_odds_api_package_moves_with_its_modules(self) -> None:
        self.assertEqual(moved_reference("src.odds_api.close"), "src.odds.odds_api.close")

    def test_longer_names_and_other_modules_are_left_alone(self) -> None:
        for text in (
            "src.odds_api_match",  # a module removed before the move
            "src/odds_api_match.py",
            "src.retrosheet.pipeline",
            "mysrc.run_models",
            "data.src.run_models",
        ):
            self.assertEqual(moved_reference(text), text)
        self.assertEqual(moved_reference("src.warehouse_meta"), "src.warehouse.warehouse_meta")

    def test_rewriting_twice_changes_nothing(self) -> None:
        for name in MOVED_TO_FOLDER:
            for text in (f"src.{name}", f"src/{name}.py", f"src.{name}.something"):
                once = moved_reference(text)
                self.assertEqual(moved_reference(once), once, text)
        # modules added to a folder since the move are not mistaken for old names
        self.assertEqual(
            moved_reference("python -m src.warehouse.restamp_moved_sources"),
            "python -m src.warehouse.restamp_moved_sources",
        )
        # the old warehouse module's function still moves: it is not a module of the folder
        self.assertEqual(
            moved_reference("src.warehouse.connect"), "src.warehouse.warehouse.connect"
        )

    def test_every_moved_module_is_where_the_map_says(self) -> None:
        for name, folder in MOVED_TO_FOLDER.items():
            new = ROOT / "src" / folder / name
            self.assertTrue(new.with_suffix(".py").exists() or (new / "__init__.py").exists(), name)
            self.assertFalse((ROOT / "src" / f"{name}.py").exists(), name)
        self.assertFalse((ROOT / "src" / "odds_api").exists())


class TestLoadPickle(unittest.TestCase):
    def test_a_file_saved_under_an_old_module_name_loads(self) -> None:
        metrics = HoldoutMetrics(games=10, brier=0.24, log_loss=0.68, roc_auc=0.6, accuracy=0.55)
        # protocol 2 writes each class as "module\nname\n", so the old name can be put back
        content = pickle.dumps(metrics, protocol=2).replace(
            b"src.modeling.model_store\n", b"src.model_store\n"
        )
        self.assertIn(b"src.model_store\n", content)
        loaded = load_pickle(content, HoldoutMetrics)
        self.assertIs(type(loaded), HoldoutMetrics)
        self.assertEqual(loaded, metrics)

    def test_the_old_names_are_importable_only_while_loading(self) -> None:
        content = b"csrc.backtest\nthreshold_table\n."
        self.assertIs(load_pickle(content, types.FunctionType), backtest.threshold_table)
        self.assertNotIn("src.backtest", sys.modules)

    def test_files_saved_after_the_move_load_as_they_are(self) -> None:
        metrics = HoldoutMetrics(games=3, brier=0.2, log_loss=0.6, roc_auc=0.7, accuracy=0.6)
        self.assertEqual(load_pickle(pickle.dumps(metrics), HoldoutMetrics), metrics)

    def test_an_unexpected_object_is_refused(self) -> None:
        with self.assertRaises(TypeError):
            load_pickle(pickle.dumps([1, 2]), HoldoutMetrics)

    def test_an_unknown_module_is_still_an_error(self) -> None:
        with self.assertRaises(ModuleNotFoundError):
            load_pickle(b"csrc.no_such_module\nanything\n.", object)
        self.assertNotIn("src.no_such_module", sys.modules)


if __name__ == "__main__":
    unittest.main()
