"""Tests for src/odds_join.py: feed validation, flattening, consensus and the MLB match.

Hand-built feed payloads and frames — no scraper output and no warehouse file.
"""

from __future__ import annotations

import datetime as dt
import json
import unittest

import duckdb
import numpy as np
import pandas as pd
from pydantic import ValidationError

from src import odds_join as oj
from tests.support import query_int


def _feed_game(
    start: str,
    away: str,
    home: str,
    scores: tuple[int, int],
    books: list[tuple[str, int, int]],
    opening: dict[str, tuple[int, int]] | None = None,
) -> dict[str, object]:
    """A feed game; ``books`` holds (sportsbook, closing home odds, closing away odds).

    ``opening`` overrides a book's opening prices; by default they equal its close.
    """
    opening = opening or {}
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
                    "openingLine": dict(
                        zip(
                            ("homeOdds", "awayOdds"),
                            opening.get(book, (home_odds, away_odds)),
                            strict=True,
                        )
                    ),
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


class TestSbrTeamNames(unittest.TestCase):
    def test_the_2025_athletics_spelling_maps_to_the_franchise(self) -> None:
        self.assertEqual(oj.sbr_team_code("Athletics Athletics"), "OAK")
        self.assertEqual(oj.sbr_team_code("Oakland Athletics"), "OAK")
        self.assertIsNone(oj.sbr_team_code(None))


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


class TestInGameCloses(unittest.TestCase):
    """book_c's close (+1700/-5500) was captured with the game under way."""

    def setUp(self) -> None:
        payload = {
            "2021-09-20": [
                _feed_game(
                    "2021-09-20T20:10:00Z",
                    "Kansas City Royals",
                    "Cleveland Guardians",
                    (8, 2),
                    [("book_a", -150, 130), ("book_b", -130, 110), ("book_c", 1700, -5500)],
                    opening={"book_a": (-160, 140), "book_c": (-180, 155)},
                )
            ]
        }
        self.book_lines = oj.flatten_book_lines(
            oj.ODDS_FEED_ADAPTER.validate_json(json.dumps(payload))
        )

    def test_only_the_large_open_to_close_move_is_flagged(self) -> None:
        flagged = self.book_lines.set_index("sportsbook")["close_in_game"]
        self.assertEqual(flagged.to_dict(), {"book_a": False, "book_b": False, "book_c": True})

    def test_consensus_leaves_in_game_closes_out(self) -> None:
        by_game = oj.consensus_by_game(self.book_lines)
        self.assertEqual(by_game["n_books"].iloc[0], 2)
        self.assertAlmostEqual(by_game["close_home_prob"].iloc[0], (150 / 250 + 130 / 230) / 2)
        self.assertAlmostEqual(
            by_game["close_home_dec"].iloc[0], (1 + 100 / 150 + 1 + 100 / 130) / 2
        )

    def test_opening_consensus_is_no_vig_over_every_valid_open(self) -> None:
        # opens are posted before the game, so books with in-game closes still count
        by_game = oj.consensus_by_game(self.book_lines)
        expected = float(np.median(self.book_lines["open_home_prob_novig"].to_numpy(dtype=float)))
        self.assertAlmostEqual(by_game["open_home_prob_novig"].iloc[0], expected)
        self.assertLess(by_game["open_home_prob_novig"].iloc[0], by_game["open_home_prob"].iloc[0])

    def test_game_with_only_in_game_closes_has_no_closing_line(self) -> None:
        in_game_only = self.book_lines[self.book_lines["sportsbook"] == "book_c"]
        by_game = oj.consensus_by_game(in_game_only)
        self.assertEqual(by_game["n_books"].iloc[0], 0)
        self.assertTrue(by_game["close_home_prob_novig"].isna().all())
        self.assertAlmostEqual(by_game["open_home_prob"].iloc[0], 180 / 280)


class TestInvalidPrices(unittest.TestCase):
    """Each book but book_ok has an open or a close that is not a real price."""

    def setUp(self) -> None:
        payload = {
            "2024-08-10": [
                _feed_game(
                    "2024-08-10T20:05:00Z",
                    "Detroit Tigers",
                    "San Francisco Giants",
                    (2, 5),
                    [
                        ("book_ok", -240, 195),
                        ("placeholder_open", -250, 200),
                        ("zero_side_open", -150, 140),
                        ("garbled_close", -110, -190),
                        ("placeholder_close", -100000, -100000),
                    ],
                    opening={
                        "placeholder_open": (-10000, -10000),
                        "zero_side_open": (-170, 0),
                        "garbled_close": (-230, 190),
                        "placeholder_close": (-230, 190),
                    },
                )
            ]
        }
        feed = oj.ODDS_FEED_ADAPTER.validate_json(json.dumps(payload))
        self.book_lines = oj.flatten_book_lines(feed).set_index("sportsbook")

    def test_invalid_pairs_are_flagged_and_raw_odds_kept(self) -> None:
        flags = self.book_lines[["open_invalid", "close_invalid"]].to_dict(orient="index")
        self.assertEqual(
            {book: (row["open_invalid"], row["close_invalid"]) for book, row in flags.items()},
            {
                "book_ok": (False, False),
                "placeholder_open": (True, False),
                "zero_side_open": (True, False),
                "garbled_close": (False, True),
                "placeholder_close": (False, True),
            },
        )
        self.assertEqual(self.book_lines.loc["placeholder_open", "open_home_odds"], -10000)

    def test_invalid_pairs_get_no_derived_values(self) -> None:
        open_novig = self.book_lines["open_home_prob_novig"].to_numpy(dtype=float)
        close_dec = self.book_lines["close_home_dec"].to_numpy(dtype=float)
        self.assertTrue(np.isnan(open_novig[self.book_lines["open_invalid"].to_numpy()]).all())
        self.assertTrue(np.isnan(close_dec[self.book_lines["close_invalid"].to_numpy()]).all())

    def test_only_books_with_valid_open_and_close_are_usable(self) -> None:
        usable = self.book_lines["close_usable"]
        self.assertEqual(usable[usable].index.tolist(), ["book_ok"])

    def test_consensus_uses_only_usable_closes(self) -> None:
        by_game = oj.consensus_by_game(self.book_lines.reset_index())
        self.assertEqual(by_game["n_books"].iloc[0], 1)
        self.assertAlmostEqual(by_game["close_home_dec"].iloc[0], 1 + 100 / 240)

    def test_overround_bounds(self) -> None:
        pairs = pd.DataFrame(
            {"home": [-110, -150, -110, -135, 110], "away": [-110, 0, -190, -120, 105]}
        )
        invalid = oj._invalid_price_pair(pairs["home"], pairs["away"]).tolist()
        self.assertEqual(invalid, [False, True, True, True, True])


def _novig(joined: pd.DataFrame, game_pk: int) -> float:
    return float(joined.loc[[game_pk], "close_home_prob_novig"].to_numpy(dtype=float)[0])


class TestJoinToMlb(unittest.TestCase):
    """A doubleheader: two MLB games share date and teams; start times pick the odds."""

    def setUp(self) -> None:
        date = dt.date(2023, 6, 1)
        self.mlb_games = pd.DataFrame(
            {
                "gamePk": [10, 11, 12],
                "game_date": pd.to_datetime(
                    ["2023-06-01 13:05", "2023-06-01 19:05", "2023-06-01 14:20"]
                ),
                "local_date": [date, date, date],
                "home_code": ["BOS", "BOS", "CHN"],
                "away_code": ["NYA", "NYA", "SLN"],
                "home_score": [5, 2, 1],
                "away_score": [3, 4, 0],
            }
        )
        # 17:05 / 23:05 UTC are 13:05 / 19:05 in New York; the feed's game-1 score is a run off
        self.odds = pd.DataFrame(
            {
                "local_date": [date, date],
                "home_code": ["BOS", "BOS"],
                "away_code": ["NYA", "NYA"],
                "start_utc": pd.to_datetime(["2023-06-01T17:05:00Z", "2023-06-01T23:05:00Z"]),
                "game_type": ["R", "R"],
                "n_books": [3, 3],
                "open_home_prob": [0.55, 0.60],
                "open_home_prob_novig": [0.53, 0.58],
                "close_home_prob": [0.56, 0.61],
                "close_home_prob_novig": [0.54, 0.59],
                "close_home_dec": [1.8, 1.7],
                "close_away_dec": [2.1, 2.2],
                "home_score": [6, 2],
                "away_score": [3, 4],
            }
        )
        self.joined = oj.join_to_mlb(self.mlb_games, self.odds).set_index("gamePk")

    def test_every_mlb_game_appears_once(self) -> None:
        self.assertEqual(sorted(self.joined.index), [10, 11, 12])

    def test_start_time_picks_each_doubleheader_games_odds(self) -> None:
        self.assertAlmostEqual(_novig(self.joined, 10), 0.54)
        self.assertAlmostEqual(_novig(self.joined, 11), 0.59)
        # the opening line travels with the same feed game
        opens = self.joined["open_home_prob_novig"].to_numpy(dtype=float)
        self.assertAlmostEqual(opens[list(self.joined.index).index(11)], 0.58)

    def test_confidence_labels(self) -> None:
        self.assertEqual(self.joined.loc[10, "odds_match_conf"], oj.MATCH_DATE_TEAMS)
        self.assertEqual(self.joined.loc[11, "odds_match_conf"], oj.MATCH_HIGH)
        self.assertEqual(self.joined.loc[12, "odds_match_conf"], oj.MATCH_UNMATCHED)

    def test_a_feed_game_goes_to_one_mlb_game_only(self) -> None:
        joined = oj.join_to_mlb(self.mlb_games, self.odds.iloc[[1]]).set_index("gamePk")
        self.assertAlmostEqual(_novig(joined, 11), 0.59)
        self.assertTrue(np.isnan(_novig(joined, 10)))
        self.assertEqual(joined.loc[10, "odds_match_conf"], oj.MATCH_UNMATCHED)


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
