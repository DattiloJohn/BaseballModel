"""Tests for dashboards/build_betting_roi_dashboard.py on hand-made games and prices.

No warehouse: the page data is built by hand, so every bet and its settlement can be worked out.
"""

from __future__ import annotations

import math
import unittest
from typing import Any

import numpy as np
import pandas as pd

from dashboards import build_betting_roi_dashboard as rd
from src import total_models as tm

BOOKS = [{"key": "a", "name": "A"}, {"key": "b", "name": "B"}]


def page_data() -> dict[str, Any]:
    """Four games, two books, two leads (60 and 0)."""
    return {
        "leads": [60, 0],
        "books": BOOKS,
        "games": {
            "pk": [1, 2, 3, 4],
            "date": ["2024-06-01", "2024-06-01", "2025-05-02", "2025-07-03"],
            "season": [2024, 2024, 2025, 2025],
            "away": ["AAA", "BBB", "CCC", "DDD"],
            "home": ["EEE", "FFF", "GGG", "HHH"],
            "home_score": [5, 2, 4, 3],
            "away_score": [3, 6, 4, 6],
            "tie": [0, 0, 1, 0],
            "regulation": [1, 1, 0, 1],
        },
        "prices": {
            "moneyline": {
                # [lead][book] -> American price per game (0 = no price)
                "home": [[[-110, 150, -120, 100], [-105, 160, 0, 110]], [[-110, 150, -120, 100], [0, 0, 0, 0]]],
                "away": [[[-110, -170, 100, -120], [-115, -180, 0, -130]], [[-110, -170, 100, -120], [0, 0, 0, 0]]],
            },
            "totals": {
                # lines in half runs: 17 = 8.5, 16 = 8.0
                "line": [[[17, 16, 17, 18], [16, 17, 0, 18]], [[17, 16, 17, 18], [0, 0, 0, 0]]],
                "over": [[[-110, -110, -110, -110], [-105, 100, 0, -110]], [[-110, -110, -110, -110], [0, 0, 0, 0]]],
                "under": [[[-110, -110, -110, -110], [-115, -120, 0, -110]], [[-110, -110, -110, -110], [0, 0, 0, 0]]],
            },
        },
    }  # fmt: skip


class TestConversions(unittest.TestCase):
    def test_american_to_decimal(self) -> None:
        decimal = rd.american_to_decimal([150, -200, 100, 0])
        np.testing.assert_allclose(decimal[:3], [2.5, 1.5, 2.0])
        self.assertTrue(math.isnan(decimal[3]))

    def test_scaled_marks_missing_values_as_zero(self) -> None:
        self.assertEqual(rd.scaled([0.51234, np.nan, 0.5], 10_000), [5123, 0, 5000])

    def test_grid_aligns_prices_to_the_game_order(self) -> None:
        prices = pd.DataFrame(
            {
                "game_pk": [20, 10, 10, 20],
                "lead": [60, 60, 0, 0],
                "bookmaker_key": ["a", "b", "a", "a"],
                "home_price": [-120, 130, -110, 105],
            }
        )
        order = pd.Series([10, 20, 30])
        grid = rd.grid(prices, order, ["a", "b"], "home_price", leads=(60, 0))
        self.assertEqual(grid, [[[0, -120, 0], [130, 0, 0]], [[-110, 105, 0], [0, 0, 0]]])
        lines = rd.grid(
            prices.assign(total=np.array([8.5, 9.0, 7.5, 8.0])),
            order,
            ["a"],
            "total",
            scale=2,
            leads=(60,),
        )
        self.assertEqual(lines, [[[0, 17, 0]]])

    def test_lead_consensus_needs_enough_books(self) -> None:
        prices = pd.DataFrame(
            {
                "game_pk": [1, 1, 1, 2, 2],
                "lead": [60, 60, 60, 60, 60],
                "bookmaker_key": ["a", "b", "c", "a", "b"],
                "home_prob_novig": [0.50, 0.54, 0.60, 0.4, 0.5],
            }
        )
        consensus = rd.lead_consensus(prices)
        self.assertEqual(consensus["game_pk"].tolist(), [1])
        self.assertAlmostEqual(float(consensus["home_prob"].iloc[0]), 0.54)


class TestMoneyline(unittest.TestCase):
    def setUp(self) -> None:
        self.data = page_data()

    def test_best_price_and_the_first_book_on_a_tie(self) -> None:
        best, book = rd.best_prices(self.data["prices"]["moneyline"]["home"], 0, (0, 1))
        np.testing.assert_allclose(best, [1 + 100 / 105, 2.6, 1 + 100 / 120, 2.1])
        self.assertEqual(book.tolist(), [1, 1, 0, 1])
        tied, tied_book = rd.best_prices([[[100, 0], [100, 0]]], 0, (1, 0))
        self.assertEqual(tied_book.tolist(), [1, -1])  # the first book listed wins a tie
        self.assertTrue(math.isnan(tied[1]))

    def test_bets_edges_and_settlement(self) -> None:
        probability = [6000, 3000, 4000, 4000]  # home chances in ten-thousandths
        bets = rd.moneyline_bets(self.data, probability, rd.Filters(lead_index=0))
        by_game = {bet.game: bet for bet in bets}
        # game 1: home edge 0.6 - 1/1.952 = 0.088 beats away; home won 5-3 at -105
        self.assertEqual(by_game[0].side, "home")
        self.assertAlmostEqual(by_game[0].profit, 100 / 105)
        self.assertAlmostEqual(by_game[0].edge, 0.6 - 105 / 205)
        # game 2: away 0.7 - 1/(1+100/170) = 0.07 > home 0.3 - 1/2.6 < 0; away won 6-2 at -170
        self.assertEqual(by_game[1].side, "away")
        self.assertAlmostEqual(by_game[1].profit, 100 / 170)
        # game 3: away 0.6 - 1/2.0 = 0.1, but the game was a tie: void, nothing staked
        self.assertEqual((by_game[2].staked, by_game[2].profit), (0.0, 0.0))
        # game 4: away 0.6 - 1/(1+100/120) = 0.0545 beats home 0.4 - 1/2.1; away won at -120
        self.assertEqual(by_game[3].side, "away")
        self.assertEqual(by_game[3].book, 0)
        summary = rd.summarize(bets)
        self.assertEqual((summary.bets, summary.wins, summary.losses), (3, 3, 0))

    def test_minimum_edge_is_strict_and_books_and_seasons_filter(self) -> None:
        probability = [6000, 3000, 5000, 4000]
        edge = 0.6 - 105 / 205
        strict = rd.moneyline_bets(self.data, probability, rd.Filters(lead_index=0, min_edge=edge))
        self.assertNotIn(0, [bet.game for bet in strict])
        only_a = rd.moneyline_bets(self.data, probability, rd.Filters(lead_index=0, books=(0,)))
        self.assertEqual({bet.book for bet in only_a}, {0})
        later = rd.moneyline_bets(
            self.data, probability, rd.Filters(lead_index=0, seasons=(2025,), months=(7,))
        )
        self.assertEqual([bet.game for bet in later], [3])

    def test_equal_edges_go_home_and_missing_predictions_are_skipped(self) -> None:
        data = page_data()
        data["prices"]["moneyline"]["home"][0] = [[100, 0, 0, 0], [0, 0, 0, 0]]
        data["prices"]["moneyline"]["away"][0] = [[100, 0, 0, 0], [0, 0, 0, 0]]
        bets = rd.moneyline_bets(data, [5000, 0, 0, 0], rd.Filters(lead_index=0, min_edge=-1.0))
        self.assertEqual([(bet.game, bet.side) for bet in bets], [(0, "home")])


class TestTotals(unittest.TestCase):
    def setUp(self) -> None:
        self.data = page_data()

    def test_the_best_line_and_side_across_books(self) -> None:
        mean, size = [9.4, 9.4, 9.4, 9.4], [8.0, 8.0, 8.0, 8.0]
        bets = rd.total_bets(self.data, [9400] * 4, [8000] * 4, rd.Filters(lead_index=0))
        by_game = {bet.game: bet for bet in bets}
        # game 1 by hand: book A over 8.5 at -110, book B over 8.0 at -105 / under 8.0 at -115
        candidates = []
        for book, line, over, under in ((0, 8.5, -110, -110), (1, 8.0, -105, -115)):
            chances = tm.line_probabilities([mean[0]], [size[0]], [line])
            decided = float(chances.over_without_push()[0])
            over_dec, under_dec = rd.american_to_decimal([over, under])
            candidates += [
                (decided - 1 / over_dec, book, "over"),
                ((1 - decided) - 1 / under_dec, book, "under"),
            ]
        edge, book, side = max(candidates, key=lambda c: c[0])
        self.assertEqual((by_game[0].book, by_game[0].side), (book, side))
        self.assertAlmostEqual(by_game[0].edge, edge)

    def test_push_void_and_settlement(self) -> None:
        # book A only: game 1 (8 runs) on 8.5, game 2 (8 runs) on 8.0, game 3 not a regulation
        # game, game 4 (9 runs) on 9.0
        data = page_data()
        data["prices"]["totals"]["line"][0][1] = [0, 0, 0, 0]
        bets = rd.total_bets(data, [9400] * 4, [8000] * 4, rd.Filters(lead_index=0, min_edge=-1.0))
        by_game = {bet.game: bet for bet in bets}
        first = by_game[0]
        self.assertAlmostEqual(first.profit, -1.0 if first.side == "over" else 100 / 110)
        self.assertEqual((by_game[1].staked, by_game[1].profit), (1.0, 0.0))  # push on 8
        self.assertEqual((by_game[2].staked, by_game[2].profit), (0.0, 0.0))  # void
        self.assertEqual((by_game[3].staked, by_game[3].profit), (1.0, 0.0))  # push on 9
        summary = rd.summarize(bets)
        self.assertEqual((summary.bets, summary.pushes, summary.staked), (3, 2, 3.0))


class TestBaselineAndFlags(unittest.TestCase):
    def setUp(self) -> None:
        self.data = page_data()

    def test_no_skill_moneyline_bets_both_sides_at_the_best_price(self) -> None:
        bets = rd.no_skill_moneyline_bets(self.data, rd.Filters(lead_index=0))
        self.assertEqual(len(bets), 8)  # two per game
        game_1 = [bet for bet in bets if bet.game == 0]
        self.assertEqual([bet.side for bet in game_1], ["home", "away"])
        self.assertAlmostEqual(game_1[0].decimal, 1 + 100 / 105)  # book B's -105 beats -110
        self.assertAlmostEqual(game_1[0].profit + game_1[1].profit, 100 / 105 - 1)
        tie = [bet for bet in bets if bet.game == 2]
        self.assertTrue(all(bet.staked == 0 for bet in tie))
        self.assertEqual(
            rd.no_skill_moneyline_bets(self.data, rd.Filters(lead_index=0, books=())), []
        )

    def test_no_skill_totals_use_the_most_quoted_line(self) -> None:
        data = page_data()
        # game 1: book A 8.5, book B 8.0 -> one each, so the lower line (8.0) at book B
        bets = rd.no_skill_total_bets(data, rd.Filters(lead_index=0))
        game_1 = [bet for bet in bets if bet.game == 0]
        self.assertEqual([(bet.side, bet.book) for bet in game_1], [("over", 1), ("under", 1)])
        self.assertTrue(all(bet.profit == 0 and bet.staked == 1 for bet in game_1))  # 8 runs: push
        self.assertEqual(rd.no_skill_total_bets(data, rd.Filters(lead_index=0, books=())), [])

    def test_empty_book_selection_places_no_bets(self) -> None:
        none = rd.Filters(lead_index=0, books=())
        self.assertEqual(rd.moneyline_bets(self.data, [6000, 3000, 4000, 4000], none), [])
        self.assertEqual(rd.total_bets(self.data, [9400] * 4, [8000] * 4, none), [])

    def test_settlement_flags_void_resumed_and_non_regulation_games(self) -> None:
        history = pd.DataFrame(
            {"game_pk": [1, 2, 3, 4], "is_regulation": [True, True, False, None]}
        )
        flags = rd.settlement_flags(history, resumed={2})
        self.assertEqual(flags["totals_action"].tolist(), [1, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
