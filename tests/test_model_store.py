"""Tests for src/modeling/model_store.py: saving, checking and loading fitted models.

Small synthetic models, in-memory DuckDB and temporary directories only: no warehouse file.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.modeling import model_store as ms
from src.modeling import run_models, store_common
from src.modeling.model_runs import to_json


def _data(seed: int = 0, rows: int = 300) -> tuple[pd.DataFrame, pd.Series[int]]:
    """Features with gaps, and one column that is missing throughout."""
    rng = np.random.default_rng(seed)
    features = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["a", "b", "c"])
    features.iloc[::7, 1] = np.nan
    features["empty"] = np.nan
    labels = pd.Series((rng.uniform(size=rows) < 0.5 + 0.25 * np.tanh(features["a"])).astype(int))
    return features, labels


def _fitted(estimator: Any, features: pd.DataFrame, labels: pd.Series[int]) -> ms.FittedModel:
    """Fit the way the notebook does: training medians fill gaps, then zeros."""
    medians = features.median()
    filled = features.fillna(medians).fillna(0)
    estimator.fit(filled, labels)
    return ms.FittedModel(estimator, tuple(features.columns), medians)


HOLDOUT = ms.HoldoutMetrics(games=200, brier=0.24, log_loss=0.68, roc_auc=0.6, accuracy=0.57)


class TestHoldoutMetrics(unittest.TestCase):
    def test_metrics_match_sklearn_and_the_decision_threshold(self) -> None:
        labels = pd.Series([1, 0, 1, 1, 0, 0])
        probabilities = np.array([0.7, 0.4, 0.52, 0.6, 0.55, 0.3])
        metrics = ms.holdout_metrics(labels, probabilities)
        self.assertEqual(metrics.games, 6)
        self.assertAlmostEqual(metrics.brier, float(np.mean((probabilities - labels) ** 2)))
        self.assertAlmostEqual(metrics.roc_auc, 8 / 9)
        # 0.52 is below the 0.534 threshold (a missed home win); 0.55 is above it (a wrong call)
        self.assertAlmostEqual(metrics.accuracy, 4 / 6)

    def test_an_older_table_gains_the_new_columns(self) -> None:
        connection = duckdb.connect(":memory:")
        try:
            connection.execute("CREATE SCHEMA meta")
            connection.execute(
                f"CREATE TABLE {ms.ARTIFACTS_TABLE} (artifact_id VARCHAR, test_brier DOUBLE)"
            )
            connection.execute(f"INSERT INTO {ms.ARTIFACTS_TABLE} VALUES ('old', 0.25)")
            ms.ensure_artifact_table(connection)
            self.assertEqual(
                connection.execute(
                    f"SELECT test_brier, test_games, test_accuracy FROM {ms.ARTIFACTS_TABLE}"
                ).fetchone(),
                (0.25, None, None),
            )
        finally:
            connection.close()


class TestSaveAndLoad(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name) / "models"
        self.root = Path(self._tmp.name)
        self.connection = duckdb.connect(":memory:")

    def tearDown(self) -> None:
        self.connection.close()
        self._tmp.cleanup()

    def _save(
        self, fitted: ms.FittedModel, holdout: ms.HoldoutMetrics | None = HOLDOUT
    ) -> ms.ModelArtifact:
        return ms.save_model(
            self.connection,
            fitted,
            name="test model",
            training_seasons="2016-2020",
            training_rows=300,
            base_rate=0.5,
            holdout=holdout,
            directory=self.directory,
            root=self.root,
        )

    def test_logistic_model_scores_identically_after_a_round_trip(self) -> None:
        features, labels = _data()
        fitted = _fitted(LogisticRegression(), features, labels)
        artifact = self._save(fitted)
        loaded = ms.load_model(self.connection, artifact.artifact_id, directory=self.directory)

        new_rows, _ = _data(seed=1, rows=80)
        np.testing.assert_array_equal(
            ms.home_win_probabilities(fitted, new_rows),
            ms.home_win_probabilities(loaded.fitted, new_rows),
        )

    def test_boosted_trees_score_identically_after_a_round_trip(self) -> None:
        features, labels = _data()
        booster = XGBClassifier(n_estimators=20, max_depth=2, random_state=0, n_jobs=1)
        fitted = _fitted(booster, features, labels)
        artifact = self._save(fitted)
        loaded = ms.load_model(self.connection, artifact.artifact_id, directory=self.directory)

        new_rows, _ = _data(seed=2, rows=80)
        np.testing.assert_array_equal(
            ms.home_win_probabilities(fitted, new_rows),
            ms.home_win_probabilities(loaded.fitted, new_rows),
        )

    def test_index_row_describes_the_file(self) -> None:
        features, labels = _data()
        fitted = _fitted(LogisticRegression(), features, labels)
        artifact = self._save(fitted)
        path = self.directory / artifact.file_name
        content = path.read_bytes()

        self.assertTrue(artifact.file_name.endswith(".joblib"))
        self.assertEqual(artifact.sha256, hashlib.sha256(content).hexdigest())
        self.assertEqual(artifact.size_bytes, len(content))
        self.assertEqual(json.loads(artifact.feature_columns), ["a", "b", "c", "empty"])
        self.assertEqual(artifact.training_seasons, "2016-2020")
        self.assertEqual(artifact.test_brier, 0.24)
        self.assertEqual(
            (
                artifact.test_games,
                artifact.test_log_loss,
                artifact.test_roc_auc,
                artifact.test_accuracy,
            ),
            (200, 0.68, 0.6, 0.57),
        )
        loaded = ms.load_model(self.connection, artifact.artifact_id, directory=self.directory)
        self.assertEqual(loaded.artifact, artifact)
        self.assertEqual(
            self.connection.execute(f"SELECT count(*) FROM {ms.ARTIFACTS_TABLE}").fetchone(), (1,)
        )

    def test_a_model_without_a_holdout_score_stores_null(self) -> None:
        features, labels = _data()
        artifact = self._save(_fitted(LogisticRegression(), features, labels), holdout=None)
        self.assertIsNone(artifact.test_brier)
        self.assertIsNone(artifact.test_games)
        loaded = ms.load_model(self.connection, artifact.artifact_id, directory=self.directory)
        self.assertIsNone(loaded.artifact.test_brier)

    def test_altered_file_is_refused(self) -> None:
        features, labels = _data()
        artifact = self._save(_fitted(LogisticRegression(), features, labels))
        (self.directory / artifact.file_name).write_bytes(b"not the model")
        with self.assertRaisesRegex(ms.ModelLoadError, "checksum"):
            ms.load_model(self.connection, artifact.artifact_id, directory=self.directory)

    def test_missing_file_is_refused(self) -> None:
        features, labels = _data()
        artifact = self._save(_fitted(LogisticRegression(), features, labels))
        (self.directory / artifact.file_name).unlink()
        with self.assertRaisesRegex(ms.ModelLoadError, "missing"):
            ms.load_model(self.connection, artifact.artifact_id, directory=self.directory)

    def test_other_library_versions_are_refused_unless_allowed(self) -> None:
        features, labels = _data()
        artifact = self._save(_fitted(LogisticRegression(), features, labels))
        environment = json.loads(artifact.environment)
        environment["numpy"] = "0.0.0"
        self.connection.execute(
            f"UPDATE {ms.ARTIFACTS_TABLE} SET environment = ? WHERE artifact_id = ?",
            [to_json(environment), artifact.artifact_id],
        )
        with self.assertRaisesRegex(ms.ModelLoadError, "numpy 0.0.0 ->"):
            ms.load_model(self.connection, artifact.artifact_id, directory=self.directory)
        loaded = ms.load_model(
            self.connection,
            artifact.artifact_id,
            directory=self.directory,
            allow_version_mismatch=True,
        )
        self.assertEqual(loaded.artifact.artifact_id, artifact.artifact_id)

    def test_unknown_id_is_refused(self) -> None:
        with self.assertRaisesRegex(ms.ModelLoadError, "no saved model"):
            ms.load_model(self.connection, "0" * 32, directory=self.directory)

    def test_missing_feature_column_is_refused(self) -> None:
        features, labels = _data()
        fitted = _fitted(LogisticRegression(), features, labels)
        with self.assertRaisesRegex(ValueError, "missing 1 column"):
            ms.home_win_probabilities(fitted, features.drop(columns=["b"]))

    def test_no_saved_models_gives_an_empty_listing(self) -> None:
        self.assertTrue(ms.load_artifacts(self.connection).empty)
        features, labels = _data()
        self._save(_fitted(LogisticRegression(), features, labels))
        self.assertEqual(len(ms.load_artifacts(self.connection)), 1)


class TestSavedSearch(unittest.TestCase):
    """A whole model search is reused only for exactly the data it was run on."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name) / "searches"
        rng = np.random.default_rng(0)
        self.features = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60)})
        self.labels = pd.Series((self.features["a"] > 0).astype(int))
        model = LogisticRegression().fit(self.features, self.labels)
        self.result = run_models.ModelSearchResult(
            best_model_name="Logistic",
            best_estimator=model,
            search_scores={},
            models={"Logistic": model},
            deployed_models={"Logistic": model},
            shrinkage={},
            test_brier={"Logistic": 0.21},
            base_rate=0.5,
            training_seconds=12.0,
        )

    def test_a_saved_search_comes_back_with_its_models(self) -> None:
        path = ms.save_search(self.result, self.features, self.labels, self.directory)
        self.assertTrue(path.exists())
        loaded = ms.load_search(self.features, self.labels, self.directory)
        self.assertEqual(loaded.best_model_name, "Logistic")
        self.assertEqual(loaded.test_brier, {"Logistic": 0.21})
        loaded_model = cast(run_models.ProbabilityModel, loaded.models["Logistic"])
        original_model = cast(run_models.ProbabilityModel, self.result.models["Logistic"])
        np.testing.assert_allclose(
            loaded_model.predict_proba(self.features), original_model.predict_proba(self.features)
        )

    def test_nothing_saved_for_this_data_is_an_error(self) -> None:
        with self.assertRaisesRegex(ms.ModelLoadError, "no saved model search"):
            ms.load_search(self.features, self.labels, self.directory)

    def test_a_write_that_stops_leaves_the_earlier_search(self) -> None:
        path = ms.save_search(self.result, self.features, self.labels, self.directory)
        earlier = path.read_bytes()

        def stops(_: object, partial: Path) -> None:
            partial.write_bytes(earlier[:10])
            raise KeyboardInterrupt

        with mock.patch.object(joblib, "dump", stops), self.assertRaises(KeyboardInterrupt):
            ms.save_search(self.result, self.features, self.labels, self.directory)
        self.assertEqual(path.read_bytes(), earlier)
        self.assertEqual(list(self.directory.glob("*.partial")), [])

    def test_every_kind_of_search_is_written_that_way(self) -> None:
        path = self.directory / "total_search.joblib"
        with mock.patch.object(store_common, "write_search_file") as write:
            store_common.write_search("a search", path)
        write.assert_called_once_with("a search", path)

    def test_a_file_that_may_not_be_read_is_not_called_damaged(self) -> None:
        with (
            mock.patch.object(Path, "read_bytes", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            ms.read_search_file(self.directory / "search.joblib", ms.SavedSearch)

    def test_a_damaged_file_is_refused(self) -> None:
        path = ms.save_search(self.result, self.features, self.labels, self.directory)
        whole = path.read_bytes()
        for size in (0, 10, len(whole) // 2, len(whole) - 5):
            path.write_bytes(whole[:size])
            with self.assertRaisesRegex(ms.ModelLoadError, "cannot be read", msg=str(size)):
                ms.load_search(self.features, self.labels, self.directory)

    def test_a_search_is_not_reused_for_other_columns_rows_or_labels(self) -> None:
        ms.save_search(self.result, self.features, self.labels, self.directory)
        others = {
            "another column set": (self.features[["a"]], self.labels),
            "one value changed": (
                self.features.assign(b=self.features["b"].where(self.features.index > 0, 9.0)),
                self.labels,
            ),
            "another row order": (self.features.iloc[::-1], self.labels.iloc[::-1]),
            "other labels": (self.features, 1 - self.labels),
        }
        for name, (features, labels) in others.items():
            with self.assertRaises(ms.ModelLoadError, msg=name):
                ms.load_search(features, labels, self.directory)

    def test_saving_again_for_the_same_data_replaces_the_file(self) -> None:
        first = ms.save_search(self.result, self.features, self.labels, self.directory)
        second = ms.save_search(
            self.result.model_copy(update={"training_seconds": 99.0}),
            self.features,
            self.labels,
            self.directory,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(list(self.directory.glob("*.joblib"))), 1)
        self.assertEqual(
            ms.load_search(self.features, self.labels, self.directory).training_seconds, 99.0
        )

    def test_other_library_versions_are_refused_unless_allowed(self) -> None:
        path = ms.save_search(self.result, self.features, self.labels, self.directory)
        saved = joblib.load(path)
        joblib.dump(saved._replace(environment={**saved.environment, "scikit-learn": "0.0"}), path)
        with self.assertRaisesRegex(ms.ModelLoadError, "scikit-learn 0.0 ->"):
            ms.load_search(self.features, self.labels, self.directory)
        loaded = ms.load_search(
            self.features, self.labels, self.directory, allow_version_mismatch=True
        )
        self.assertEqual(loaded.best_model_name, "Logistic")


if __name__ == "__main__":
    unittest.main()
