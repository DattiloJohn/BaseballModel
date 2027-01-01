"""The pull toward the lineup's average: its arithmetic and its fit."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.lineup_optimizer import inputs, shrinkage
from src.lineup_optimizer.engine import step_chances


def nine(seed: int) -> shrinkage.Floats:
    """(2, 9, 7) plausible chances."""
    shares = np.array([46.0, 22, 10, 14, 4, 1, 3])
    return np.random.default_rng(seed).dirichlet(shares, (2, 9))


class PullTests(unittest.TestCase):
    def test_by_hand(self) -> None:
        chances = nine(1)
        found = shrinkage.toward_lineup(chances)
        np.testing.assert_allclose(found.sum(axis=-1), 1)
        odds = logit(chances[0, :, inputs.FREE])
        wanted = expit(odds - 0.121 * (odds - odds.mean()))
        np.testing.assert_allclose(found[0, :, inputs.FREE], wanted)

    def test_no_pull_changes_nothing(self) -> None:
        none = dict.fromkeys(inputs.STEPS, 0.0)
        np.testing.assert_allclose(shrinkage.toward_lineup(nine(2), none), nine(2), atol=1e-12)

    def test_full_pull_makes_everyone_average(self) -> None:
        full = dict.fromkeys(inputs.STEPS, -1.0)
        steps, _ = step_chances(shrinkage.toward_lineup(nine(3), full))
        for chance in steps.values():
            np.testing.assert_allclose(np.ptp(chance, axis=-1), 0, atol=1e-12)

    def test_fit_recovers_known_pulls(self) -> None:
        lineups, times = 400, 60
        random = np.random.default_rng(5)
        chances = np.concatenate([nine(seed)[0] for seed in range(lineups)])
        truth = np.concatenate(
            [shrinkage.toward_lineup(nine(seed))[0] for seed in range(lineups)]
        ).repeat(times, axis=0)
        outcome = (random.random(len(truth))[:, None] > truth.cumsum(axis=1)[:, :-1]).sum(axis=1)
        rows = pd.DataFrame(
            {
                "game_pk": np.arange(lineups).repeat(9 * times),
                "batter_home": True,
                "pitcher_id": 1,
                "batter_id": np.arange(9 * lineups).repeat(times),
                "outcome": outcome,
            },
            index=np.arange(len(truth)) + 50,
        )
        estimate = chances.repeat(times, axis=0)
        found = shrinkage.fit_pulls(rows, estimate)
        for step, pull in shrinkage.PULLS.items():
            self.assertAlmostEqual(found[step], pull, delta=0.06)
        np.testing.assert_allclose(shrinkage.pulled_rows(rows, estimate), truth)


if __name__ == "__main__":
    unittest.main()
