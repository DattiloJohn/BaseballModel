"""Tests for src/modeling/backtest.py: which predicted games can be bet against a closing line."""

from __future__ import annotations

import unittest

import pandas as pd

from src.modeling import backtest


def game_odds(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Rows of ``platinum.game_odds`` with a usable close unless a row says otherwise."""
    defaults: dict[str, object] = {
        "home_score": 5,
        "away_score": 3,
        "close_home_dec": 1.8,
        "close_away_dec": 2.1,
        "close_home_prob_novig": 0.54,
        "n_books": 6.0,
        "odds_match_conf": "schedule",
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


class TestBettableGames(unittest.TestCase):
    def test_only_games_with_a_closing_price_are_kept(self) -> None:
        predictions = pd.DataFrame({"gamePk": [1, 2, 3], "p_home": [0.55, 0.50, 0.45]})
        odds = game_odds(
            [
                {"gamePk": 1},
                {"gamePk": 2, "odds_match_conf": "unmatched", "close_home_dec": None},
                {"gamePk": 3, "home_score": 1, "away_score": 4},
            ]
        )
        games = backtest.bettable_games(predictions, odds)
        self.assertEqual(list(games["gamePk"]), [1, 3])
        self.assertEqual(list(games["home_win"]), [1, 0])

    def test_a_season_with_no_closing_line_is_an_error_not_an_empty_report(self) -> None:
        predictions = pd.DataFrame({"gamePk": [1, 2], "p_home": [0.55, 0.50]})
        odds = game_odds(
            [
                {"gamePk": 1, "odds_match_conf": "unmatched", "close_home_dec": None},
                {"gamePk": 2, "odds_match_conf": "unmatched", "close_home_dec": None},
            ]
        )
        with self.assertRaisesRegex(ValueError, "none of the 2 predicted games has a closing line"):
            backtest.bettable_games(predictions, odds)

    def test_no_predictions_gives_no_games_without_an_error(self) -> None:
        predictions = pd.DataFrame(
            {"gamePk": pd.Series(dtype="int64"), "p_home": pd.Series(dtype=float)}
        )
        self.assertTrue(backtest.bettable_games(predictions, game_odds([{"gamePk": 1}])).empty)


if __name__ == "__main__":
    unittest.main()
