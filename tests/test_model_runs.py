"""Tests for src/modeling/model_runs.py: saved walk-forward runs and the identity of their inputs.

Synthetic frames, in-memory DuckDB and temporary git repositories only: no warehouse file.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sports_core.run_records import CodeState, input_hash

from src.modeling import model_runs as mr


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.email=test@example.com", "-c", "user.name=test", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def _repository(root: Path) -> str:
    """A git repository with one commit; returns its short hash."""
    _git(root, "init", "-q")
    (root / "tracked.txt").write_text("v1\n")
    _git(root, "add", "tracked.txt")
    _git(root, "commit", "-q", "-m", "init")
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _frame(seed: int = 0) -> tuple[pd.DataFrame, pd.Series[int], pd.Series[int], pd.Series[int]]:
    """Three seasons of 120 games with a gamePk, indexed away from 0 so index and position differ."""
    rng = np.random.default_rng(seed)
    seasons = np.repeat([2017, 2018, 2019], 120)
    index = pd.RangeIndex(10_000, 10_000 + len(seasons))
    features = pd.DataFrame(
        {"x": rng.normal(size=len(seasons)), "y": rng.normal(size=len(seasons))}, index=index
    )
    labels = pd.Series(
        (rng.uniform(size=len(seasons)) < 0.5 + 0.2 * np.tanh(features["x"])).astype(int),
        index=index,
    )
    seasons_series = pd.Series(seasons, index=index)
    game_pks = pd.Series(np.arange(len(seasons)) + 700_000, index=index)
    return features, labels, seasons_series, game_pks


def _games(
    features: pd.DataFrame, labels: pd.Series[int], seasons: pd.Series[int], seed: int = 1
) -> pd.DataFrame:
    """Predictions for every game of the seasons after the first, like walk-forward output."""
    test = seasons > seasons.min()
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "season": seasons[test].to_numpy(),
            "label": labels[test].to_numpy(),
            "probability": rng.uniform(0.3, 0.7, size=int(test.sum())),
        },
        index=features.index[test.to_numpy()],
    )


class TestRecordRun(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.commit = _repository(self.root)
        self.connection = duckdb.connect(":memory:")

    def tearDown(self) -> None:
        self.connection.close()
        self._tmp.cleanup()

    def test_run_seasons_and_predictions_are_written(self) -> None:
        features, labels, seasons, game_pks = _frame()
        games = _games(features, labels, seasons)
        run = mr.record_run(
            self.connection,
            name="test run",
            features=features,
            labels=labels,
            seasons=seasons,
            game_pks=game_pks,
            games=games,
            config={"columns": ["x", "y"]},
            root=self.root,
        )
        stored = self.connection.execute(f"SELECT * FROM {mr.RUNS_TABLE}").df()
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored.loc[0, "run_id"], run.run_id)
        self.assertEqual(stored.loc[0, "games"], len(games))
        self.assertAlmostEqual(
            stored.loc[0, "brier"], brier_score_loss(games["label"], games["probability"])
        )
        self.assertEqual(json.loads(str(stored.loc[0, "config"])), {"columns": ["x", "y"]})
        self.assertEqual(stored.loc[0, "code_version"], self.commit)
        self.assertFalse(stored.loc[0, "dirty"])
        # The run notes the shared code's version; the check on saved models must not read it, or
        # every update of the shared code would stop them from loading.
        self.assertIn(mr.SHARED_PACKAGE, json.loads(str(stored.loc[0, "environment"])))
        self.assertNotIn(mr.SHARED_PACKAGE, mr.environment())

        seasons_stored = self.connection.execute(
            f"SELECT season, n_train, n_test FROM {mr.RUN_SEASONS_TABLE} ORDER BY season"
        ).df()
        self.assertEqual(seasons_stored["season"].tolist(), [2018, 2019])
        self.assertEqual(seasons_stored["n_train"].tolist(), [120, 240])
        self.assertEqual(seasons_stored["n_test"].tolist(), [120, 120])

        predictions = self.connection.execute(
            f"SELECT game_pk, label, probability FROM {mr.RUN_PREDICTIONS_TABLE} ORDER BY game_pk"
        ).df()
        self.assertEqual(len(predictions), len(games))
        self.assertEqual(predictions["game_pk"].tolist(), sorted(game_pks.loc[games.index]))

    def test_each_run_keeps_its_own_predictions(self) -> None:
        features, labels, seasons, game_pks = _frame()
        for seed in (1, 2):
            mr.record_run(
                self.connection,
                name=f"run {seed}",
                features=features,
                labels=labels,
                seasons=seasons,
                game_pks=game_pks,
                games=_games(features, labels, seasons, seed=seed),
                config={},
                root=self.root,
            )
        runs = self.connection.execute(
            f"SELECT count(DISTINCT run_id) FROM {mr.RUN_PREDICTIONS_TABLE}"
        ).fetchone()
        self.assertEqual(runs, (2,))

    def test_games_must_be_indexed_like_the_features(self) -> None:
        features, labels, seasons, game_pks = _frame()
        games = _games(features, labels, seasons).rename(index=lambda i: i + 1)
        with self.assertRaises(ValueError):
            mr.record_run(
                self.connection,
                name="bad",
                features=features,
                labels=labels,
                seasons=seasons,
                game_pks=game_pks,
                games=games,
                config={},
                root=self.root,
            )

    def test_absent_build_state_records_no_data_versions(self) -> None:
        self.assertEqual(
            mr.data_versions(self.connection), {table: None for table in mr.DATA_TABLES}
        )


class TestPredictionRows(unittest.TestCase):
    def test_missing_or_out_of_range_probabilities_are_rejected(self) -> None:
        features, labels, seasons, game_pks = _frame()
        games = _games(features, labels, seasons)
        for bad in (np.nan, 1.5, -0.1):
            broken = games.copy()
            broken.loc[broken.index[0], "probability"] = bad
            with self.assertRaises(ValueError):
                mr.prediction_rows("run", broken, game_pks)

    def test_two_predicted_games_with_one_game_pk_are_rejected(self) -> None:
        features, labels, seasons, game_pks = _frame()
        games = _games(features, labels, seasons)
        first, second = games.index[:2]
        shared = game_pks.copy()
        shared.loc[second] = shared.loc[first]
        with self.assertRaises(ValueError):
            mr.prediction_rows("run", games.iloc[:2], shared)

    def test_every_predicted_game_needs_a_game_pk(self) -> None:
        features, labels, seasons, game_pks = _frame()
        games = _games(features, labels, seasons)
        with self.assertRaises(ValueError):
            mr.prediction_rows("run", games, game_pks.iloc[:10])


class TestInputHash(unittest.TestCase):
    def test_hash_follows_the_values_the_labels_and_the_row_order(self) -> None:
        features, labels, _, _ = _frame()
        same = input_hash(features.copy(), labels.copy())
        self.assertEqual(same, input_hash(features, labels))

        nudged = features["x"].to_numpy().copy()
        nudged[5] += 1e-9
        self.assertNotEqual(same, input_hash(features.assign(x=nudged), labels))

        flipped = labels.copy()
        flipped.iloc[5] = 1 - flipped.iloc[5]
        self.assertNotEqual(same, input_hash(features, flipped))

        self.assertNotEqual(same, input_hash(features.iloc[::-1], labels.iloc[::-1]))


class TestCodeState(unittest.TestCase):
    def test_a_clean_checkout_is_its_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            commit = _repository(Path(tmp))
            self.assertEqual(mr.code_state(Path(tmp)), CodeState(commit, dirty=False))

    def test_a_dirty_checkout_is_versioned_by_its_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            commit = _repository(root)
            (root / "new.txt").write_text("a\n")
            first = mr.code_state(root)
            self.assertTrue(first.dirty)
            self.assertTrue(first.version.startswith(f"{commit}+"))

            (root / "new.txt").write_text("b\n")
            second = mr.code_state(root)
            self.assertNotEqual(first.version, second.version)

            (root / "tracked.txt").write_text("v2\n")
            third = mr.code_state(root)
            self.assertNotEqual(second.version, third.version)

    def test_outside_git_the_version_is_unknown_and_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(mr.code_state(Path(tmp)), CodeState("unknown", dirty=True))


class TestLoadRuns(unittest.TestCase):
    def test_empty_until_a_run_is_recorded(self) -> None:
        connection = duckdb.connect(":memory:")
        try:
            self.assertTrue(mr.load_runs(connection).empty)
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
