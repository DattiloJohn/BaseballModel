"""Tests for src/odds_join.py: feed validation, flattening, consensus and the MLB match.

Hand-built feed payloads and frames — no scraper output and no warehouse file.
"""

from __future__ import annotations

import datetime as dt
import json
import unittest

import duckdb
import pandas as pd
from pydantic import ValidationError

from src import odds_join as oj
from tests.support import query_int


def _feed_game(
    start: str, away: str, home: str, scores: tuple[int, int], books: list[tuple[str, int, int]]
) -> dict[str, object]:
    """A feed game; ``books`` holds (sportsbook, closing home odds, closing away odds)."""
    return {
        "gameView": {
            "startDate": start,
            "gameType": "R",
            "gameStatusText": "Final",
            "awayTeam": {"fullName": away, "abbreviation": "ignored"},
            "homeTeam": {"fullName": home},
            "awayTeamScore": scores[0],
            "homeTeamScore": scores[1],
        },
        "odds": {
            "moneyline": [
                {
                    "sportsbook": book,
                    "openingLine": {"homeOdds": home_odds, "awayOdds": away_odds},
                    "currentLine": {"homeOdds": home_odds, "awayOdds": away_odds},
                }
                for book, home_odds, away_odds in books
            ]
        },
    }


def _feed() -> oj.OddsFeed:
    payload = {
        "2023-06-01": [
            _feed_game(
                "2023-06-01T23:05:00Z",
                "New York Yankees",
                "Boston Red Sox",
                (3, 5),
                [("book_a", -150, 130), ("book_b", -130, 110), ("book_c", -140, 120)],
            )
        ]
    }
    return oj.ODDS_FEED_ADAPTER.validate_json(json.dumps(payload))


class TestFeedValidation(unittest.TestCase):
    def test_unknown_fields_are_ignored(self) -> None:
        feed = _feed()
        self.assertEqual(feed["2023-06-01"][0].game_view.away_team.full_name, "New York Yankees")

    def test_wrong_types_are_rejected(self) -> None:
        payload = {"2023-06-01": [{"gameView": {"homeTeamScore": "5"}}]}
        with self.assertRaises(ValidationError):
            oj.ODDS_FEED_ADAPTER.validate_json(json.dumps(payload))

    def test_missing_lines_are_tolerated(self) -> None:
        payload = {"2023-06-01": [{"gameView": {}, "odds": {"moneyline": [{"sportsbook": "x"}]}}]}
        feed = oj.ODDS_FEED_ADAPTER.validate_json(json.dumps(payload))
        rows = oj.flatten_book_lines(feed)
        self.assertTrue(rows["close_home_odds"].isna().all())


class TestFlattenAndConsensus(unittest.TestCase):
    def setUp(self) -> None:
        self.book_lines = oj.flatten_book_lines(_feed())

    def test_one_row_per_sportsbook_with_codes(self) -> None:
        self.assertEqual(len(self.book_lines), 3)
        self.assertEqual(set(self.book_lines["home_code"]), {"BOS"})
        self.assertEqual(set(self.book_lines["away_code"]), {"NYA"})

    def test_vig_is_removed_from_the_closing_probability(self) -> None:
        first_book = self.book_lines.iloc[0]
        home, away = 150 / 250, 100 / 230
        self.assertAlmostEqual(first_book["close_home_prob"], home)
        self.assertAlmostEqual(first_book["close_home_prob_novig"], home / (home + away))
        self.assertAlmostEqual(first_book["close_home_dec"], 1 + 100 / 150)

    def test_consensus_is_the_median_across_books(self) -> None:
        by_game = oj.consensus_by_game(self.book_lines)
        self.assertEqual(len(by_game), 1)
        self.assertEqual(by_game["n_books"].iloc[0], 3)
        self.assertAlmostEqual(by_game["close_home_prob"].iloc[0], 140 / 240)
        # 23:05 UTC is 19:05 in New York, still June 1
        self.assertEqual(by_game["local_date"].iloc[0], dt.date(2023, 6, 1))


class TestJoinToMlb(unittest.TestCase):
    """A doubleheader: two MLB games share date and teams; the scores pick the odds."""

    def setUp(self) -> None:
        date = dt.date(2023, 6, 1)
        self.mlb_games = pd.DataFrame(
            {
                "gamePk": [10, 11, 12],
                "local_date": [date, date, date],
                "home_code": ["BOS", "BOS", "CHN"],
                "away_code": ["NYA", "NYA", "SLN"],
                "home_score": [5, 2, 1],
                "away_score": [3, 4, 0],
            }
        )
        self.odds = pd.DataFrame(
            {
                "local_date": [date, date],
                "home_code": ["BOS", "BOS"],
                "away_code": ["NYA", "NYA"],
                "start_utc": pd.to_datetime(["2023-06-01T17:05:00Z", "2023-06-01T23:05:00Z"]),
                "game_type": ["R", "R"],
                "n_books": [3, 3],
                "open_home_prob": [0.55, 0.60],
                "close_home_prob": [0.56, 0.61],
                "close_home_prob_novig": [0.54, 0.59],
                "close_home_dec": [1.8, 1.7],
                "close_away_dec": [2.1, 2.2],
                "home_score": [2, 9],
                "away_score": [4, 9],
            }
        )
        self.joined = oj.join_to_mlb(self.mlb_games, self.odds).set_index("gamePk")

    def test_every_mlb_game_appears_once(self) -> None:
        self.assertEqual(sorted(self.joined.index), [10, 11, 12])

    def test_score_agreement_picks_the_doubleheader_odds(self) -> None:
        self.assertEqual(self.joined.loc[11, "odds_match_conf"], oj.MATCH_HIGH)
        self.assertAlmostEqual(
            float(self.joined["close_home_prob_novig"].to_numpy(dtype=float)[1]), 0.54
        )

    def test_confidence_labels(self) -> None:
        self.assertEqual(self.joined.loc[10, "odds_match_conf"], oj.MATCH_DATE_TEAMS)
        self.assertEqual(self.joined.loc[12, "odds_match_conf"], oj.MATCH_UNMATCHED)


class TestWriteOddsTables(unittest.TestCase):
    def test_tables_are_written_and_recorded(self) -> None:
        connection = duckdb.connect(":memory:")
        frame = pd.DataFrame({"game_pk": [1, 2]})
        oj.write_odds_tables(connection, frame, frame, frame.head(1))
        recorded = query_int(connection, "SELECT count(*) FROM meta.build_state")
        game_odds_rows = query_int(connection, "SELECT count(*) FROM platinum.game_odds")
        connection.close()
        self.assertEqual((recorded, game_odds_rows), (3, 1))


if __name__ == "__main__":
    unittest.main()
