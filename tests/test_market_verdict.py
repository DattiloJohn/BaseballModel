"""Tests for src/modeling/market_verdict.py: the fixed games, the comparison and the log.

Hand-made games in an in-memory DuckDB; no warehouse, no network.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.modeling import market_verdict as mv
from tests.support import create_table

DAYS = 40


def _games(season: int, first_pk: int) -> pd.DataFrame:
    """Two games a day for DAYS days; the home team wins the even-numbered ones."""
    pks = np.arange(first_pk, first_pk + 2 * DAYS)
    dates = pd.DatetimeIndex(
        np.repeat(pd.date_range(f"{season}-06-01", periods=DAYS).to_numpy(), 2)
    )
    home_wins = pks % 2 == 0
    return pd.DataFrame(
        {
            "game_pk": pks,
            "season": season,
            "game_date": dates,
            "local_date": dates.date,
            "home_score": np.where(home_wins, 5, 2),
            "away_score": np.where(home_wins, 2, 5),
            "is_tie": False,
        }
    )


class TestMarketVerdict(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA silver")
        self.connection.execute("CREATE SCHEMA platinum")
        games = pd.concat([_games(2024, 0), _games(2025, 1000)], ignore_index=True)
        games.loc[1, "is_tie"] = True
        create_table(self.connection, "silver.games", games)
        odds = pd.DataFrame({"gamePk": games["game_pk"], "close_home_prob_novig": 0.5})
        odds.loc[2, "close_home_prob_novig"] = None
        create_table(self.connection, "platinum.game_odds", odds)

    def predictions(self, games: pd.DataFrame, sharpness: float) -> pd.DataFrame:
        """``sharpness`` above 0.5 leans toward the true winner, below 0.5 against it."""
        return pd.DataFrame(
            {
                "game_pk": games["game_pk"],
                "probability": np.where(games["home_win"] == 1, sharpness, 1 - sharpness),
            }
        )

    def test_the_games_are_fixed_by_season_ties_and_close(self) -> None:
        games = mv.fixed_games(self.connection, (2024,))
        self.assertEqual(len(games), 2 * DAYS - 2)  # a tie and a game without a close
        self.assertEqual(set(games["season"]), {2024})
        self.assertNotIn(1, set(games["game_pk"]))
        self.assertNotIn(2, set(games["game_pk"]))

    def test_a_better_model_passes_and_a_worse_one_fails(self) -> None:
        games = mv.fixed_games(self.connection, (2024,))
        better = mv.compare_to_close(games, self.predictions(games, 0.6), (2024,))
        self.assertTrue(better.passed)
        self.assertAlmostEqual(better.close_brier, 0.25)
        self.assertAlmostEqual(better.model_brier, 0.16)
        self.assertAlmostEqual(better.difference, -0.09)
        worse = mv.compare_to_close(games, self.predictions(games, 0.4), (2024,))
        self.assertFalse(worse.passed)
        self.assertGreater(worse.ci_low, 0)

    def test_every_game_must_be_predicted_once_within_zero_and_one(self) -> None:
        games = mv.fixed_games(self.connection, (2025,))
        predictions = self.predictions(games, 0.6)
        with self.assertRaisesRegex(ValueError, "no prediction"):
            mv.compare_to_close(games, predictions.iloc[1:], (2025,))
        with self.assertRaisesRegex(ValueError, "more than once"):
            mv.compare_to_close(games, pd.concat([predictions, predictions.iloc[:1]]), (2025,))
        clipped = predictions.assign(probability=1.0)
        with self.assertRaisesRegex(ValueError, "strictly between"):
            mv.compare_to_close(games, clipped, (2025,))

    def test_extra_predictions_are_ignored(self) -> None:
        games = mv.fixed_games(self.connection, (2025,))
        everything = self.predictions(mv.fixed_games(self.connection, (2024, 2025)), 0.6)
        result = mv.compare_to_close(games, everything, (2025,))
        self.assertEqual(result.games, len(games))
        self.assertEqual(result.seasons, [2025])

    def test_the_bootstrap_is_fixed(self) -> None:
        games = mv.fixed_games(self.connection, (2024,))
        rng = np.random.default_rng(1)
        noisy = pd.DataFrame(
            {"game_pk": games["game_pk"], "probability": rng.uniform(0.3, 0.7, len(games))}
        )
        first = mv.compare_to_close(games, noisy, (2024,))
        second = mv.compare_to_close(games, noisy, (2024,))
        self.assertEqual(first, second)

    def test_a_final_run_is_logged_with_its_predictions_hash(self) -> None:
        games = mv.fixed_games(self.connection, (2025,))
        predictions = self.predictions(games, 0.6)
        result = mv.compare_to_close(games, predictions, (2025,))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.jsonl"
            mv.log_final(result, predictions, path)
            mv.log_final(result, predictions.sample(frac=1, random_state=0), path)
            entries = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["predictions_sha256"], entries[1]["predictions_sha256"])
        self.assertEqual(entries[0]["passed"], True)
        self.assertEqual(len(entries[0]["commit"]), 40)


if __name__ == "__main__":
    unittest.main()
