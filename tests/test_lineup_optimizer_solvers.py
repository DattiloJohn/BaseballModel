"""The order search: the fast scorer against the engine, and orders with a known answer."""

import unittest

import numpy as np
import pandas as pd

from src.lineup_optimizer import engine, hitter_model, inputs, recovery, solvers
from tests.test_lineup_optimizer_engine import old_rules, random_lineups, random_rules
from tests.test_lineup_optimizer_hitter_model import DRIFT, simulate


class OrderScorerTests(unittest.TestCase):
    def test_equals_the_engine_for_any_order(self) -> None:
        rules, _ = random_rules()
        hitters = random_lineups(1)[0]
        random = np.random.default_rng(1)
        orders = np.stack([random.permutation(9) for _ in range(12)])
        expected = engine.expected_runs(np.stack([hitters[:, order] for order in orders]), rules)
        found = solvers.OrderScorer(hitters, rules).score(orders)
        np.testing.assert_allclose(found, expected, atol=1e-8)


class OrderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hitters = random_lineups(1, seed=9)[0]

    def test_sort_and_thumb(self) -> None:
        order = solvers.sorted_order(self.hitters)
        value = solvers.quality(self.hitters)
        self.assertTrue((np.diff(value[order]) <= 0).all())
        thumb = solvers.thumb_order(self.hitters)
        self.assertEqual(thumb[[1, 3, 0, 4, 2]].tolist(), order[:5].tolist())
        self.assertEqual(sorted(thumb.tolist()), list(range(9)))

    def test_quality_is_woba(self) -> None:
        hitters = np.zeros((2, 9, 7))
        hitters[0, :, inputs.HOMER], hitters[1, :, inputs.FREE] = 1, 1
        np.testing.assert_allclose(solvers.quality(hitters), 0.6 * 2.1 + 0.4 * 0.69)

    def test_swaps_are_all_the_neighbours(self) -> None:
        near = solvers._neighbours(np.arange(9))
        self.assertEqual(len({tuple(order) for order in near.tolist()}), 36)
        self.assertTrue(((near != np.arange(9)).sum(axis=1) == 2).all())

    def test_search_bats_the_walker_before_the_slugger(self) -> None:
        # Hitter 6 always walks, 2 always homers, seven strike out. Back to back they score 2 runs
        # each time through; 27 outs at seven a time give four such times if they bat early.
        hitters = np.zeros((2, 9, 7))
        hitters[..., inputs.STRIKEOUT] = 1
        hitters[:, 6], hitters[:, 2] = 0, 0
        hitters[:, 6, inputs.FREE], hitters[:, 2, inputs.HOMER] = 1, 1
        found = solvers.find_order(hitters, old_rules(), seed=1)
        best = found.orders[0].tolist()
        self.assertEqual(best.index(2), best.index(6) + 1)
        self.assertAlmostEqual(found.runs[0], 8.0, places=6)
        self.assertTrue((np.diff(found.runs) <= 0).all())

    def test_best_on_average_uses_every_draw(self) -> None:
        rules = old_rules()
        draws = np.stack([self.hitters, random_lineups(1, seed=10)[0]])
        orders = np.stack([np.random.default_rng(n).permutation(9) for n in range(30)])
        total = sum(
            engine.expected_runs(np.stack([draw[:, order] for order in orders]), rules)
            for draw in draws
        )
        best = solvers.best_on_average(draws, rules, orders)
        self.assertEqual(best.tolist(), orders[int(np.argmax(total))].tolist())


class RecoveryTests(unittest.TestCase):
    def test_invented_history_keeps_who_and_follows_the_chances(self) -> None:
        cells = hitter_model.group_cells(simulate(20_000))
        chances: dict[str, engine.Floats] = {
            step: np.full(len(cells), 0.3) for step in inputs.STEPS
        }
        made = recovery.invent_history(cells, chances, np.random.default_rng(1))
        self.assertTrue((made["free_n"] == cells["free_n"]).all())
        self.assertTrue((made["strikeout_n"] == made["free_n"] - made["free_y"]).all())
        self.assertTrue((made["hit_n"] == made["hr_n"] - made["hr_y"]).all())
        self.assertTrue((made["extra_n"] == made["hit_y"]).all())
        for step in inputs.STEPS:
            self.assertAlmostEqual(
                made[f"{step}_y"].sum() / made[f"{step}_n"].sum(), 0.3, delta=0.03
            )

    def test_perfect_knowledge_recovers_the_whole_gain(self) -> None:
        rules = old_rules()
        truth = random_lineups(1, seed=12)[0]
        row = recovery.compare_orders(truth, np.stack([truth, truth]), rules, seed=1)
        self.assertAlmostEqual(row["bayes"], row["oracle"], places=9)
        self.assertAlmostEqual(row["claimed"], row["bayes"] - row["sort"], places=9)
        self.assertGreaterEqual(row["bayes"], row["sort"])

    def test_orders_are_scored_with_the_truth(self) -> None:
        rules = old_rules()
        truth, guess = random_lineups(2, seed=13)
        row = recovery.compare_orders(truth, np.stack([guess, guess]), rules, seed=1)
        order = solvers.sorted_order(guess)
        self.assertAlmostEqual(
            row["sort"], float(engine.expected_runs(truth[None][:, :, order], rules)[0]), places=7
        )

    def test_steps_do_not_share_noise(self) -> None:
        cells = hitter_model.group_cells(simulate(20_000))
        fits = hitter_model.fit_all(cells, dict.fromkeys(inputs.STEPS, DRIFT), True, inputs.STEPS)
        draws = recovery.draw_steps(fits, 40, recovery.stream(1, 0, recovery.TRUTH))
        off = [(draws[s] - fits[s].mode[:, None]).ravel() for s in ("free", "strikeout")]
        self.assertLess(abs(float(np.corrcoef(off)[0, 1])), 0.1)

    def test_interval_resamples_worlds(self) -> None:
        worlds = pd.Series(np.repeat([0, 1], 500))
        low, high = recovery.block_interval(worlds.astype(float), worlds)
        self.assertEqual((low, high), (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
