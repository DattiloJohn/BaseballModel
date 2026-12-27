"""Tests for dashboards/build_betting_roi_dashboard.py on hand-made games and prices.

No warehouse: the page data is built by hand, so every bet and its settlement can be worked out.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from dashboards import build_betting_roi_dashboard as rd
from src.features import feature_sets
from src.strikeouts import strikeout_features as sf
from src.strikeouts import strikeout_twopart
from src.totals import total_models as tm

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


def simulated_games(
    weight: float, games: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Market and model chances, and results drawn from ``sigmoid(L(market) + weight * gap)``."""
    generator = np.random.default_rng(seed)
    market = 1 / (1 + np.exp(-generator.normal(0.1, 0.4, games)))
    model = 1 / (1 + np.exp(-(np.log(market / (1 - market)) + generator.normal(0, 0.3, games))))
    truth = rd.calibrated_chance(market, model, weight)
    return market, model, (generator.random(games) < truth).astype(np.float64)


def moneyline_page(
    market: NDArray[np.float64],
    model: NDArray[np.float64],
    home_won: NDArray[np.float64],
    season: NDArray[np.int64],
) -> dict[str, Any]:
    """Page data with only what the moneyline weight fit reads."""
    count = len(market)
    return {
        "leads": [60],
        "books": BOOKS,
        "games": {
            "pk": list(range(count)),
            "season": season.tolist(),
            "tie": [0] * count,
            "home_score": home_won.astype(int).tolist(),
            "away_score": [0] * count,
        },
        "market": {"consensus": [rd.scaled(market, rd.PROBABILITY_SCALE)]},
        "models": {
            "moneyline": [{"key": "m", "p": rd.scaled(model, rd.PROBABILITY_SCALE)}],
            "totals": [],
        },
    }


class TestCalibration(unittest.TestCase):
    def test_calibrated_chance_runs_from_the_market_to_the_model(self) -> None:
        np.testing.assert_allclose(rd.calibrated_chance([0.55], [0.65], 0.0), [0.55])
        np.testing.assert_allclose(rd.calibrated_chance([0.55], [0.65], 1.0), [0.65])
        half = float(rd.calibrated_chance([0.5], [0.6], 0.5)[0])
        self.assertAlmostEqual(math.log(half / (1 - half)), 0.5 * math.log(0.6 / 0.4))

    def test_fit_recovers_the_weight_and_stops_at_0_and_1(self) -> None:
        market, model, outcome = simulated_games(0.5, 60_000, seed=1)
        self.assertAlmostEqual(rd.fit_market_weight(market, model, outcome), 0.5, delta=0.05)
        # disagreement pointing the wrong way, or stronger than the model claims: clipped
        market, model, outcome = simulated_games(-0.8, 60_000, seed=2)
        self.assertEqual(rd.fit_market_weight(market, model, outcome), 0.0)
        market, model, outcome = simulated_games(1.6, 60_000, seed=3)
        self.assertEqual(rd.fit_market_weight(market, model, outcome), 1.0)

    def test_market_over_chance_is_the_median_of_enough_books_at_the_line(self) -> None:
        data = page_data()
        data["books"] = [*BOOKS, {"key": "c", "name": "C"}]
        totals = data["prices"]["totals"]
        totals["line"][0].append([17, 0, 0, 0])
        totals["over"][0].append([-130, 0, 0, 0])
        totals["under"][0].append([110, 0, 0, 0])
        totals["line"][0][1][0] = 17  # book B now also quotes 8.5 (-105 / -115) on game 1
        chances = [rd._no_vig_over(*pair) for pair in ((-110, -110), (-105, -115), (-130, 110))]
        self.assertAlmostEqual(rd.market_over_chance(data, 0, 0, 8.5), float(np.median(chances)))
        self.assertTrue(math.isnan(rd.market_over_chance(data, 0, 0, 8.0)))  # nobody quotes 8.0
        self.assertTrue(math.isnan(rd.market_over_chance(data, 0, 2, 8.5)))  # one book only
        self.assertEqual(rd.modal_line(data, 0, 0), 8.5)

    def test_weights_use_earlier_seasons_only(self) -> None:
        market, model, outcome = simulated_games(0.5, 3_000, seed=4)
        season = np.repeat([2024, 2025, 2026], 1_000)
        weights = rd.calibration_weights(moneyline_page(market, model, outcome, season))
        fitted = weights["moneyline"]["m"][0]
        self.assertIsNone(fitted[0])  # nothing before the first season
        # flipping a season's own results must not move its weight, only later seasons'
        for flipped_season, unchanged in ((2026, 3), (2025, 2)):
            flipped = np.where(season == flipped_season, 1 - outcome, outcome)
            again = rd.calibration_weights(moneyline_page(market, model, flipped, season))
            self.assertEqual(again["moneyline"]["m"][0][:unchanged], fitted[:unchanged])
        self.assertNotEqual(again["moneyline"]["m"][0][2], fitted[2])

    def test_calibrated_expected_returns(self) -> None:
        data = page_data()
        data["market"] = {"consensus": [[5500, 0, 4500, 4000], [0, 0, 0, 0]]}
        data["calibration"] = {
            "seasons": [2024, 2025],
            "moneyline": {"m": [[None, 0.5], [None, 0.5]]},
            "totals": {"t": [[None, 0.5], [None, 0.5]]},
        }
        probability = [6000, 3000, 4000, 3000]
        bets = rd.moneyline_bets(data, probability, rd.Filters(lead_index=0))
        calibrated = rd.moneyline_calibrated(data, bets, probability, "m", 0)
        by_game = dict(zip([bet.game for bet in bets], calibrated, strict=True))
        self.assertTrue(math.isnan(by_game[0]))  # 2024: no earlier season
        self.assertTrue(math.isnan(by_game[1]))  # no market chance
        away = 1 - float(rd.calibrated_chance([0.40], [0.30], 0.5)[0])
        bet = next(bet for bet in bets if bet.game == 3)
        self.assertAlmostEqual(by_game[3], away * bet.decimal - 1)
        # the no-model references are scored at the market chance in every season
        no_skill = rd.no_skill_moneyline_bets(data, rd.Filters(lead_index=0))
        first = rd.moneyline_calibrated(data, no_skill, None, None, 0)[0]
        self.assertAlmostEqual(first, 0.55 * no_skill[0].decimal - 1)


def strikeout_page() -> dict[str, Any]:
    """:func:`page_data` with five starts: two in game 1, one in each other game."""
    data = page_data()
    data["strikeouts"] = {
        "leads": [60, 0],
        "starts": {
            "game": [0, 0, 1, 2, 3],
            "pitcher": ["P1", "P2", "P3", "P4", "P5"],
            "home": [0, 1, 0, 0, 1],
            "strikeouts": [6, 4, 5, 7, 3],
        },
        "models": [{"key": "k", "name": "K", "mean": [5800, 4200, 5000, 6000, 4000],
                    "size": [20000] * 5}],
        "prices": {
            # lines in half strikeouts: 11 = 5.5, 12 = 6.0
            "line": [[[11, 9, 10, 13, 7], [12, 9, 0, 13, 7]], [[11, 9, 10, 13, 7], [0] * 5]],
            "over": [[[-120, 110, -110, 105, -130], [-105, 100, 0, 110, -125]],
                     [[-120, 110, -110, 105, -130], [0] * 5]],
            "under": [[[100, -135, -110, -125, 110], [-115, -125, 0, -130, 105]],
                      [[100, -135, -110, -125, 110], [0] * 5]],
        },
    }  # fmt: skip
    return data


class TestStrikeouts(unittest.TestCase):
    def setUp(self) -> None:
        self.data = strikeout_page()
        self.model = self.data["strikeouts"]["models"][0]

    def bets(self, filters: rd.Filters) -> list[rd.Bet]:
        return rd.total_bets(
            self.data, self.model["mean"], self.model["size"], filters, "strikeouts"
        )

    def test_the_best_book_line_and_side_of_each_start(self) -> None:
        by_start = {bet.game: bet for bet in self.bets(rd.Filters(lead_index=0, min_edge=-1.0))}
        self.assertEqual(sorted(by_start), [0, 1, 2, 3, 4])
        prices = self.data["strikeouts"]["prices"]
        for start, bet in by_start.items():
            candidates = []
            for book in (0, 1):
                line = prices["line"][0][book][start] / 2
                if not line:
                    continue
                chances = tm.line_probabilities([self.model["mean"][start] / 1000], [20.0], [line])
                decided = float(chances.over_without_push()[0])
                over, under = rd.american_to_decimal(
                    [prices["over"][0][book][start], prices["under"][0][book][start]]
                )
                candidates += [
                    (decided - 1 / over, book, "over", line, over),
                    ((1 - decided) - 1 / under, book, "under", line, under),
                ]
            edge, book, side, line, decimal = max(candidates, key=lambda c: c[0])
            self.assertEqual((bet.book, bet.side, bet.line), (book, side, line))
            self.assertAlmostEqual(bet.edge, edge)
            count = self.data["strikeouts"]["starts"]["strikeouts"][start]
            won = count > line if side == "over" else count < line
            expected = 0.0 if count == line else decimal - 1 if won else -1.0
            self.assertAlmostEqual(bet.profit, expected)
            self.assertEqual(bet.staked, 1.0)

    def test_a_whole_line_hit_exactly_is_a_push(self) -> None:
        # start 3 (game 2): only book A quotes, 5.0 strikeouts, and he struck out 5
        bet = next(bet for bet in self.bets(rd.Filters(0, min_edge=-1.0)) if bet.game == 2)
        self.assertEqual((bet.line, bet.staked, bet.profit), (5.0, 1.0, 0.0))

    def test_seasons_and_months_follow_each_start_s_game(self) -> None:
        later = self.bets(rd.Filters(0, min_edge=-1.0, seasons=(2025,)))
        self.assertEqual(sorted(bet.game for bet in later), [3, 4])
        summer = self.bets(rd.Filters(0, min_edge=-1.0, seasons=(2025,), months=(6, 7, 8, 9)))
        self.assertEqual([bet.game for bet in summer], [4])  # start 3's game is in May

    def test_the_close_uses_its_own_prices(self) -> None:
        close = self.bets(rd.Filters(lead_index=1, min_edge=-1.0))
        self.assertTrue(all(bet.book == 0 for bet in close))  # book B has no close here

    def test_no_skill_bets_the_most_quoted_line(self) -> None:
        bets = rd.no_skill_total_bets(self.data, rd.Filters(lead_index=0), "strikeouts")
        start_1 = [bet for bet in bets if bet.game == 0]
        # one book each at 5.5 and 6.0: the lower line, book A's -120 / +100; 6 strikeouts
        self.assertEqual([(bet.side, bet.book, bet.line) for bet in start_1],
                         [("over", 0, 5.5), ("under", 0, 5.5)])  # fmt: skip
        self.assertAlmostEqual(start_1[0].profit, 100 / 120)
        self.assertEqual(start_1[1].profit, -1.0)
        self.assertEqual(len(bets), 10)

    def test_rows_take_their_game_s_season(self) -> None:
        seasons = rd._row_seasons(self.data, "strikeouts")
        self.assertEqual(seasons.tolist(), [2024, 2024, 2024, 2025, 2025])

    def test_starts_are_in_page_order_and_only_priced_starts_on_the_page(self) -> None:
        predictions = pd.DataFrame(
            {"game_pk": [3, 1, 1, 2, 9], "pitcher_id": [30, 11, 10, 20, 90],
             "is_home": [True, True, False, False, False], "strikeouts": [1, 2, 3, 4, 5]}
        )  # fmt: skip
        lines = pd.DataFrame(
            {"game_pk": [1, 1, 1, 3, 9], "pitcher_id": [10, 10, 11, 30, 90]}
        )  # game 2's starter has no line; game 9 is not on the page
        starts = rd.strikeout_starts(predictions, lines, pd.Series([1, 2, 3]))
        self.assertEqual(starts["pitcher_id"].tolist(), [10, 11, 30])  # away starter first
        self.assertEqual(starts["game"].tolist(), [0, 0, 2])
        self.assertEqual(starts["row"].tolist(), [0, 1, 2])

    def test_grids_can_key_on_the_start_row(self) -> None:
        prices = pd.DataFrame(
            {"row": [1, 0], "lead": [0, 0], "bookmaker_key": ["a", "b"], "line": [5.5, 4.5]}
        )
        price_grid = rd.grid(prices, pd.Series([0, 1]), ["a", "b"], "line", 2, [0], key="row")
        self.assertEqual(price_grid, [[[0, 11], [9, 0]]])


class AdoptedStrikeoutModelTests(unittest.TestCase):
    """Both strikeout models on the page are the two-part model."""

    def test_every_season_is_predicted_by_the_two_part_model(self) -> None:
        frame = pd.DataFrame(
            {
                sf.GAME_ID_COLUMN: [1, 2],
                sf.PITCHER_COLUMN: [10, 20],
                sf.SEASON_COLUMN: [rd.FIRST_SEASON, rd.FIRST_SEASON],
                sf.STRIKEOUT_COLUMN: [5, 6],
                "is_home": [True, False],
            }
        )
        one_season = mock.Mock(
            return_value=mock.Mock(
                predictions=frame[[sf.GAME_ID_COLUMN, sf.PITCHER_COLUMN]].assign(mean=1.0, size=2.0)
            )
        )
        with (
            mock.patch.object(feature_sets, "load_allowed_feature_columns"),
            mock.patch.object(sf, "load_strikeout_inputs"),
            mock.patch.object(sf, "prepare_strikeout_frame", return_value=frame),
            mock.patch.object(sf, "require_pre_game_strikeout_features"),
            mock.patch.object(strikeout_twopart, "out_of_sample_twopart", one_season),
        ):
            predictions = rd.strikeout_predictions(mock.Mock())
        full, compact = one_season.call_args_list
        self.assertNotIn("builder", full.kwargs)
        self.assertEqual(compact.args[1], list(sf.COMPACT_STRIKEOUT_COLUMNS))
        self.assertIsInstance(compact.kwargs["builder"], strikeout_twopart.TwoPartBuilder)
        self.assertEqual(list(predictions["k_mean"]), [1.0, 1.0])
        self.assertEqual(list(predictions["kc_size"]), [2.0, 2.0])


class TestSavedBooks(unittest.TestCase):
    def test_a_saved_choice_survives_a_new_book(self) -> None:
        template = Path(rd.__file__).with_name("betting_roi_template.html").read_text()
        code = re.search(r"  function savedBooks.*?const booksToSave = [^\n]*", template, re.S)
        assert code is not None
        script = f"""
          let BOOKS = [{{ key: "a" }}, {{ key: "c" }}];
          const state = {{ books: new Set([1]) }};
          {code[0]}
          const one = JSON.parse(JSON.stringify(booksToSave()));
          state.books = new Set([0, 1]);
          const all = booksToSave();
          BOOKS = [{{ key: "a" }}, {{ key: "b" }}, {{ key: "c" }}];
          const read = keys => [...savedBooks(keys)];
          console.log(JSON.stringify([one, read(one), read(all), read([1]), read([]), read()]));
        """
        result = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        every = [0, 1, 2]
        # "c" stays "c"; "all" takes in the new book; positions saved by the old page mean every book
        self.assertEqual(json.loads(result.stdout), [["c"], [2], every, every, [], every])


if __name__ == "__main__":
    unittest.main()
