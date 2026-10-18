"""Tests for src/odds/odds_join.py: feed validation, flattening, consensus and the MLB match.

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

from src.odds import odds_join as oj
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


def _market_feed(date: str, games: list[dict[str, object]]) -> oj.OddsFeed:
    return oj.ODDS_FEED_ADAPTER.validate_json(json.dumps({date: games}))


def _market_game(
    start: str,
    away: str,
    home: str,
    scores: tuple[int, int],
    market: str,
    books: list[dict[str, object]],
) -> dict[str, object]:
    """A feed game carrying one market (``pointspread`` or ``totals``) for its books."""
    return {
        "gameView": {
            "startDate": start,
            "gameType": "R",
            "gameStatusText": "Final",
            "awayTeam": {"fullName": away},
            "homeTeam": {"fullName": home},
            "awayTeamScore": scores[0],
            "homeTeamScore": scores[1],
        },
        "odds": {market: books},
    }


def _run_line_book(
    book: str,
    close: tuple[int | None, int | None, float | None, float | None],
    opening: tuple[int | None, int | None, float | None, float | None] | None = None,
) -> dict[str, object]:
    """A run-line entry; prices are (home odds, away odds, home line, away line)."""
    keys = ("homeOdds", "awayOdds", "homeSpread", "awaySpread")
    return {
        "sportsbook": book,
        "openingLine": dict(zip(keys, opening or close, strict=True)),
        "currentLine": dict(zip(keys, close, strict=True)),
    }


def _total_book(
    book: str,
    close: tuple[int | None, int | None, float | None],
    opening: tuple[int | None, int | None, float | None] | None = None,
) -> dict[str, object]:
    """A total entry; prices are (over odds, under odds, total)."""
    keys = ("overOdds", "underOdds", "total")
    return {
        "sportsbook": book,
        "openingLine": dict(zip(keys, opening or close, strict=True)),
        "currentLine": dict(zip(keys, close, strict=True)),
    }


def _implied(odds: float) -> float:
    """American odds to implied probability, written out here rather than imported."""
    return -odds / (-odds + 100) if odds < 0 else 100 / (odds + 100)


def _novig_first(first: float, second: float) -> float:
    return _implied(first) / (_implied(first) + _implied(second))


class TestRunLineFlatten(unittest.TestCase):
    def setUp(self) -> None:
        game = _market_game(
            "2024-05-02T23:10:00Z",
            "Texas Rangers",
            "Cincinnati Reds",
            (3, 5),
            "pointspread",
            [
                _run_line_book("book_ok", (-150, 125, 1.5, -1.5)),
                _run_line_book("book_unmirrored", (-110, -110, 1.5, 1.5)),
                _run_line_book("book_no_line", (-110, -110, None, None)),
                _run_line_book("book_zero_line", (-110, -110, 0.0, 0.0)),
            ],
        )
        feed = _market_feed("2024-05-02", [game])
        self.lines = oj.flatten_spread_lines(feed).set_index("sportsbook")

    def test_only_a_mirrored_run_line_with_real_prices_is_valid(self) -> None:
        self.assertEqual(
            self.lines["close_invalid"].to_dict(),
            {
                "book_ok": False,
                "book_unmirrored": True,
                "book_no_line": True,
                "book_zero_line": True,
            },
        )

    def test_home_cover_probability_is_no_vig_at_the_home_line(self) -> None:
        row = self.lines.loc["book_ok"]
        self.assertAlmostEqual(float(row["close_home_cover_prob_novig"]), _novig_first(-150, 125))
        self.assertAlmostEqual(float(row["close_home_dec"]), 1 + 100 / 150)
        self.assertAlmostEqual(float(row["close_away_dec"]), 1 + 125 / 100)
        self.assertTrue(row["close_usable"])

    def test_invalid_run_lines_keep_raw_values_and_get_no_derived_ones(self) -> None:
        invalid = ["book_unmirrored", "book_no_line", "book_zero_line"]
        self.assertTrue(self.lines.loc[invalid, "close_home_cover_prob_novig"].isna().all())
        self.assertEqual(self.lines.loc["book_unmirrored", "close_home_spread"], 1.5)


class TestTotalFlatten(unittest.TestCase):
    def setUp(self) -> None:
        game = _market_game(
            "2024-05-02T23:10:00Z",
            "Texas Rangers",
            "Cincinnati Reds",
            (3, 5),
            "totals",
            [
                _total_book("book_a", (-110, -110, 8.5)),
                _total_book("book_b", (-110, -110, 9.0)),
                _total_book("book_c", (-120, 100, 8.5)),
                # the over went from +100 to -400 with the game under way
                _total_book("book_in_game", (-400, 300, 8.5), opening=(100, -120, 8.5)),
                _total_book("book_no_total", (-110, -110, None)),
                _total_book("book_absurd", (-110, -110, 40.0)),
            ],
        )
        feed = _market_feed("2024-05-02", [game])
        self.totals = oj.flatten_total_lines(feed).set_index("sportsbook")

    def test_in_game_closes_and_invalid_totals_are_not_usable(self) -> None:
        self.assertEqual(
            self.totals["close_usable"].to_dict(),
            {
                "book_a": True,
                "book_b": True,
                "book_c": True,
                "book_in_game": False,
                "book_no_total": False,
                "book_absurd": False,
            },
        )
        self.assertTrue(self.totals.loc["book_in_game", "close_in_game"])
        self.assertEqual(
            self.totals.loc[["book_no_total", "book_absurd"], "close_invalid"].tolist(),
            [True, True],
        )

    def test_over_probability_is_no_vig(self) -> None:
        book_c = self.totals.loc["book_c"]
        self.assertAlmostEqual(float(book_c["close_over_prob_novig"]), _novig_first(-120, 100))
        self.assertAlmostEqual(float(book_c["close_over_dec"]), 1 + 100 / 120)


class TestMarketConsensus(unittest.TestCase):
    """Consensus is taken at each market's most common line, not a median line."""

    def setUp(self) -> None:
        spread_game = _market_game(
            "2024-05-02T23:10:00Z",
            "Texas Rangers",
            "Cincinnati Reds",
            (3, 5),
            "pointspread",
            [
                _run_line_book("book_a", (-150, 125, 1.5, -1.5)),
                _run_line_book("book_b", (-140, 120, 1.5, -1.5)),
                _run_line_book("book_c", (-170, 150, -1.5, 1.5)),
            ],
        )
        total_game = _market_game(
            "2024-05-02T23:10:00Z",
            "Texas Rangers",
            "Cincinnati Reds",
            (3, 5),
            "totals",
            [
                _total_book("book_a", (-110, -110, 8.5)),
                _total_book("book_b", (-110, -110, 9.0)),
                _total_book("book_c", (-120, 100, 8.5)),
                _total_book("book_in_game", (-400, 300, 8.5), opening=(100, -120, 8.5)),
            ],
        )
        self.spread_lines = oj.flatten_spread_lines(_market_feed("2024-05-02", [spread_game]))
        self.total_lines = oj.flatten_total_lines(_market_feed("2024-05-02", [total_game]))

    def test_run_line_consensus_is_at_the_most_common_line(self) -> None:
        by_game = oj.line_consensus_by_game(
            self.spread_lines,
            "home_spread",
            "home_cover_prob_novig",
            ("close_home_dec", "close_away_dec"),
        )
        row = by_game.iloc[0]
        self.assertEqual(row["close_home_spread"], 1.5)
        self.assertEqual((row["n_books"], row["n_books_at_line"]), (3, 2))
        expected = np.median([_novig_first(-150, 125), _novig_first(-140, 120)])
        self.assertAlmostEqual(row["close_home_cover_prob_novig"], expected)

    def test_total_consensus_skips_in_game_closes_and_uses_the_modal_total(self) -> None:
        by_game = oj.line_consensus_by_game(
            self.total_lines, "total", "over_prob_novig", ("close_over_dec", "close_under_dec")
        )
        row = by_game.iloc[0]
        self.assertEqual(row["close_total"], 8.5)
        self.assertEqual((row["n_books"], row["n_books_at_line"]), (3, 2))
        expected = np.median([0.5, _novig_first(-120, 100)])
        self.assertAlmostEqual(row["close_over_prob_novig"], expected)

    def test_opening_consensus_uses_every_valid_open_at_its_modal_total(self) -> None:
        by_game = oj.line_consensus_by_game(
            self.total_lines, "total", "over_prob_novig", ("close_over_dec", "close_under_dec")
        )
        row = by_game.iloc[0]
        # the in-game book's open is valid, so it counts toward the opening consensus
        self.assertEqual(row["open_total"], 8.5)
        self.assertEqual(row["n_open_books_at_line"], 3)
        expected = np.median([0.5, _novig_first(-120, 100), _novig_first(100, -120)])
        self.assertAlmostEqual(row["open_over_prob_novig"], expected)


class TestLineRules(unittest.TestCase):
    """Run lines must be MLB sizes; a close must keep its open's line; totals need a range."""

    def test_run_line_sizes(self) -> None:
        game = _market_game(
            "2024-05-02T23:10:00Z",
            "Texas Rangers",
            "Cincinnati Reds",
            (3, 5),
            "pointspread",
            [
                _run_line_book("book_15", (-150, 125, 1.5, -1.5)),
                _run_line_book("book_25", (-200, 170, 2.5, -2.5)),
                # a valid price pair on a +-1.0 line, which no other book quotes at this size
                _run_line_book("book_10", (-104, -124, 1.0, -1.0)),
                _run_line_book("book_999", (-110, -110, 999.0, -999.0)),
                _run_line_book("book_145", (-110, -110, 14.5, -14.5)),
            ],
        )
        lines = oj.flatten_spread_lines(_market_feed("2024-05-02", [game])).set_index("sportsbook")
        self.assertEqual(
            lines["close_invalid"].to_dict(),
            {
                "book_15": False,
                "book_25": False,
                "book_10": True,
                "book_999": True,
                "book_145": True,
            },
        )

    def test_a_run_line_that_changed_side_is_not_usable(self) -> None:
        game = _market_game(
            "2024-05-02T23:10:00Z",
            "Texas Rangers",
            "Cincinnati Reds",
            (3, 5),
            "pointspread",
            [
                _run_line_book("book_flip", (-120, 100, -1.5, 1.5), opening=(-175, 145, 1.5, -1.5)),
                _run_line_book("book_same", (-150, 125, 1.5, -1.5)),
            ],
        )
        lines = oj.flatten_spread_lines(_market_feed("2024-05-02", [game])).set_index("sportsbook")
        # the cover probability moves only 0.09, so it is the line rule that excludes this close
        self.assertFalse(lines.loc["book_flip", "close_in_game"])
        self.assertTrue(lines.loc["book_flip", "close_line_moved"])
        self.assertFalse(lines.loc["book_flip", "close_usable"])
        self.assertFalse(lines.loc["book_same", "close_line_moved"])
        self.assertTrue(lines.loc["book_same", "close_usable"])

    def test_totals_outside_the_range_or_moved_far_are_not_usable(self) -> None:
        game = _market_game(
            "2024-05-02T23:10:00Z",
            "Texas Rangers",
            "Cincinnati Reds",
            (3, 5),
            "totals",
            [
                _total_book("book_13", (-110, -110, 13.0)),
                _total_book("book_14", (-110, -110, 14.5)),
                _total_book("book_low", (-110, -110, 4.5)),
                _total_book("book_moved", (-110, -110, 11.5), opening=(-110, -110, 8.5)),
                _total_book("book_small_move", (-110, -110, 9.0), opening=(-110, -110, 8.5)),
            ],
        )
        totals = oj.flatten_total_lines(_market_feed("2024-05-02", [game])).set_index("sportsbook")
        self.assertTrue(totals.loc["book_13", "close_usable"])
        self.assertTrue(totals.loc["book_14", "close_invalid"])
        self.assertTrue(totals.loc["book_low", "close_invalid"])
        self.assertTrue(totals.loc["book_moved", "close_line_moved"])
        self.assertFalse(totals.loc["book_moved", "close_usable"])
        self.assertFalse(totals.loc["book_small_move", "close_line_moved"])
        self.assertTrue(totals.loc["book_small_move", "close_usable"])


class TestSpreadAndTotalJoin(unittest.TestCase):
    def test_each_market_joins_its_mlb_game_with_prefixed_columns(self) -> None:
        start = "2024-05-02T23:10:00Z"
        spread_feed = _market_feed(
            "2024-05-02",
            [
                _market_game(
                    start,
                    "Texas Rangers",
                    "Cincinnati Reds",
                    (3, 5),
                    "pointspread",
                    [_run_line_book("book_a", (-150, 125, 1.5, -1.5))],
                )
            ],
        )
        total_feed = _market_feed(
            "2024-05-02",
            [
                _market_game(
                    start,
                    "Texas Rangers",
                    "Cincinnati Reds",
                    (3, 5),
                    "totals",
                    [_total_book("book_a", (-110, -110, 8.5))],
                )
            ],
        )
        spread = oj.line_consensus_by_game(
            oj.flatten_spread_lines(spread_feed),
            "home_spread",
            "home_cover_prob_novig",
            ("close_home_dec", "close_away_dec"),
        )
        total = oj.line_consensus_by_game(
            oj.flatten_total_lines(total_feed),
            "total",
            "over_prob_novig",
            ("close_over_dec", "close_under_dec"),
        )
        mlb_games = pd.DataFrame(
            {
                "gamePk": [77],
                "game_date": pd.to_datetime(["2024-05-02 19:10"]),
                "local_date": [dt.date(2024, 5, 2)],
                "home_name": ["Cincinnati Reds"],
                "away_name": ["Texas Rangers"],
                "home_score": [5],
                "away_score": [3],
                "home_code": ["CIN"],
                "away_code": ["TEX"],
            }
        )
        joined = oj.join_spread_and_total(mlb_games, spread, total)
        self.assertEqual(len(joined), 1)
        row = joined.iloc[0]
        self.assertEqual(row["spread_match_conf"], oj.MATCH_HIGH)
        self.assertEqual(row["total_match_conf"], oj.MATCH_HIGH)
        self.assertEqual(row["spread_close_home_spread"], 1.5)
        self.assertEqual(row["total_close_total"], 8.5)


class TestWriteOddsTables(unittest.TestCase):
    def test_every_table_is_written_and_recorded(self) -> None:
        connection = duckdb.connect(":memory:")
        frame = pd.DataFrame({"game_pk": [1, 2]})
        oj.write_odds_tables(connection, {name: frame for name in oj.ODDS_TABLE_BUILDS})
        recorded = query_int(connection, "SELECT count(*) FROM meta.build_state")
        book_rows = query_int(connection, "SELECT count(*) FROM silver.odds_book_lines")
        total_rows = query_int(connection, "SELECT count(*) FROM gold.odds_total_by_game")
        connection.close()
        self.assertEqual((recorded, book_rows, total_rows), (6, 2, 2))

    def test_the_platinum_odds_tables_are_not_this_modules_to_write(self) -> None:
        # platinum.game_odds and platinum.game_spread_total hold the Odds API closes; a rerun of
        # this module must not be able to replace them
        tables = {build.table for build in oj.ODDS_TABLE_BUILDS.values()}
        self.assertEqual(
            tables,
            {
                "silver.odds_book_lines",
                "gold.odds_by_game",
                "silver.odds_spread_lines",
                "gold.odds_spread_by_game",
                "silver.odds_total_lines",
                "gold.odds_total_by_game",
            },
        )
        connection = duckdb.connect(":memory:")
        frame = pd.DataFrame({"game_pk": [1]})
        oj.write_odds_tables(connection, {name: frame for name in oj.ODDS_TABLE_BUILDS})
        platinum = query_int(
            connection,
            "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'platinum'",
        )
        connection.close()
        self.assertEqual(platinum, 0)
        with self.assertRaises(KeyError):
            oj.write_odds_tables(duckdb.connect(":memory:"), {"joined": frame})


if __name__ == "__main__":
    unittest.main()
