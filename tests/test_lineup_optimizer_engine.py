"""The exact run engine: against the old chain, hand-worked innings and the separate simulator."""

import unittest

import numpy as np
import pandas as pd

from src.lineup_optimizer import engine, inputs, simulator, transitions
from src.lineup_optimizer.transitions import END, MANAGED, STATES, STRANDED
from src.modeling.bundles import run_model

LEAGUE = np.array([0.46, 0.225, 0.095, 0.143, 0.043, 0.004, 0.03])


def old_rules() -> transitions.Transitions:
    """The runner rules of ``bundles/run_model.py`` in the new engine's format."""
    advance = np.zeros((7, 8, 2))
    codes = (inputs.FREE, inputs.SINGLE, inputs.DOUBLE, inputs.TRIPLE, inputs.HOMER)
    for event, code in enumerate(codes):
        advance[code] = np.array(run_model.TRANSITIONS[event])
    return transitions.simple_transitions(advance)


def random_lineups(count: int, seed: int = 5) -> engine.Floats:
    """(count, starter or bullpen, 9, 7) plausible chances."""
    return np.random.default_rng(seed).dirichlet(LEAGUE * 150, (count, 2, 9))


def random_rules(seed: int = 6) -> tuple[transitions.Transitions, pd.DataFrame]:
    """Messy rules with every feature switched on, and the counts behind their movement."""
    random = np.random.default_rng(seed)
    rows = []
    for code in range(MANAGED + 1):
        for state in range(STATES):
            outs = state // 8
            for _ in range(4):
                low = outs * 8 if code not in (0, 1, MANAGED) else min(outs + 1, 3) * 8
                new = END if low >= END else int(random.integers(low, END + 1))
                rows.append(
                    (
                        code,
                        state,
                        new,
                        int(random.integers(0, 12) == 0),
                        int(random.integers(1, 50)),
                    )
                )
    counts = pd.DataFrame(rows, columns=["code", "state", "next_state", "runs", "count"])
    counts = counts.groupby(["code", "state", "next_state", "runs"], as_index=False).sum()
    exits = random.uniform(0, 0.3, (transitions.MAX_FACED + 1, 2))
    exits[0] = 0
    stranded = random.uniform(0, 0.05, STATES)
    stranded[0] = 0
    return (
        transitions.Transitions(
            move=transitions.movement_chances(counts),
            managed=random.uniform(0, 0.06, STATES),
            stranded=stranded,
            state_shift=random.normal(0, 0.2, (5, STATES)),
            order_shift=random.normal(0, 0.2, (5, 4)),
            starter_exit=exits,
        ),
        counts,
    )


class ExactTests(unittest.TestCase):
    def test_equals_the_old_chain_under_its_rules(self) -> None:
        hitters = random_lineups(50)
        hitters[:, 1] = hitters[:, 0]
        events = hitters[:, 0][..., [2, 3, 4, 5, 6]]
        np.testing.assert_allclose(
            engine.expected_runs(hitters, old_rules()), run_model.expected_runs(events), atol=1e-9
        )

    def test_only_homers_and_outs_by_hand(self) -> None:
        # Homer chance p: each inning has 3 outs, so p / (1 - p) homers per out.
        hitters = np.zeros((1, 2, 9, 7))
        hitters[..., inputs.HOMER], hitters[..., inputs.OUT] = 0.1, 0.9
        self.assertAlmostEqual(engine.expected_runs(hitters, old_rules())[0], 27 / 9, places=8)

    def test_bullpen_rates_apply_after_the_starter_leaves(self) -> None:
        rules = old_rules()
        rules.starter_exit[9:] = 1.0
        hitters = np.zeros((1, 2, 9, 7))
        hitters[:, 0, :, inputs.STRIKEOUT] = 1.0
        hitters[:, 1, :, inputs.HOMER], hitters[:, 1, :, inputs.OUT] = 0.1, 0.9
        # Nine straight outs are three innings; the bullpen pitches the other six.
        self.assertAlmostEqual(engine.expected_runs(hitters, rules)[0], 18 / 9, places=8)

    def test_an_inning_ended_on_the_bases_keeps_the_batter(self) -> None:
        # Slot 1 always walks, slot 2 always homers, the rest strike out; a man on first is always caught.
        rules = old_rules()
        rules.stranded[1] = 1.0
        hitters = np.zeros((1, 2, 9, 7))
        hitters[..., 0, inputs.FREE] = 1
        hitters[..., 1, inputs.HOMER] = 1
        hitters[..., 2:, inputs.STRIKEOUT] = 1
        # Walk and caught; the homer hitter leads off inning two for one run, then outs.
        self.assertAlmostEqual(engine.expected_runs(hitters, rules, innings=2)[0], 1.0, places=6)

    def test_the_distribution_adds_up_to_the_mean(self) -> None:
        rules, _ = random_rules()
        hitters = random_lineups(3)
        chances = engine.run_distribution(hitters, rules)
        np.testing.assert_allclose(chances.sum(axis=1), 1, atol=1e-10)
        mean = chances @ np.arange(chances.shape[1])
        np.testing.assert_allclose(mean, engine.expected_runs(hitters, rules), atol=1e-3)

    def test_step_chances_undo_the_outcomes(self) -> None:
        hitters = random_lineups(4)
        steps, triple = engine.step_chances(hitters)
        np.testing.assert_allclose(inputs.outcome_probabilities(steps, triple), hitters, atol=1e-9)


class SimulatorTests(unittest.TestCase):
    def test_simulation_agrees_with_every_feature_on(self) -> None:
        rules, counts = random_rules()
        hitters = random_lineups(3)
        exact, chances = (
            engine.expected_runs(hitters, rules),
            engine.run_distribution(hitters, rules),
        )
        for number in range(3):
            runs = simulator.simulate(hitters[number], rules, counts, 40_000, seed=number)
            error = runs.std() / np.sqrt(len(runs))
            self.assertLess(abs(runs.mean() - exact[number]), 4 * error)
            shutout = chances[number, 0]
            spread = np.sqrt(shutout * (1 - shutout) / len(runs))
            self.assertLess(abs((runs == 0).mean() - shutout), 4 * spread)


def plays_frame(rows: list[tuple[int, int, int, int, int]]) -> pd.DataFrame:
    """(pitcher, code, state, next state, runs) of one half-inning sequence of game 1."""
    frame = pd.DataFrame(rows, columns=["pitcher_id", "code", "state", "next_state", "runs"])
    return frame.assign(game_pk=1, is_top_inning=True, starter_id=10, pitcher_bats=False)


class MeasureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.plays = plays_frame(
            [
                (10, inputs.SINGLE, 0, 1, 0),
                (10, STRANDED, 1, END, 0),
                (10, inputs.SINGLE, 0, 1, 0),
                (10, inputs.SINGLE, 1, 5, 0),
                (20, inputs.HOMER, 5, 0, 3),
                (20, MANAGED, 0, 1, 0),
            ]
        )

    def test_movement_shares(self) -> None:
        move = transitions.movement_chances(transitions.movement_counts(self.plays))
        self.assertEqual(move[inputs.SINGLE, 0, 1, 0], 1.0)
        self.assertEqual(move[inputs.HOMER, 5, 0, 3], 1.0)
        self.assertEqual(move[inputs.OUT, 20, END, 0], 1.0)  # never seen: a plain out
        np.testing.assert_allclose(move.sum(axis=(2, 3)), 1)

    def test_managed_and_stranded_shares(self) -> None:
        managed, stranded = transitions.state_chances(self.plays)
        self.assertAlmostEqual(managed[0], 1 / 3)
        self.assertAlmostEqual(stranded[1], 1 / 2)

    def test_starter_exit_counts_batters_not_plays(self) -> None:
        exits = transitions.starter_exit(self.plays)
        # He faced three batters (the play in between is not one) and left before the fourth.
        self.assertEqual(int(np.argmax(exits[:, 0])), 3)
        self.assertEqual(exits[0].tolist(), [0, 0])

    def test_order_groups(self) -> None:
        plays = plays_frame([(10, inputs.OUT, 0, 8, 0)] * 20 + [(20, inputs.OUT, 0, 8, 0)])
        groups = transitions.order_group(plays).tolist()
        self.assertEqual(groups, [0] * 9 + [1] * 9 + [2] * 2 + [3])

    def test_known_shifts_come_back(self) -> None:
        random = np.random.default_rng(8)
        size = 200_000
        group = random.integers(0, 2, size)
        steps: dict[str, engine.Floats] = {step: np.full(size, 0.3) for step in inputs.STEPS}
        true = np.where(group == 1, 0.2, -0.2)
        walk = random.random(size) < 1 / (1 + np.exp(-(np.log(0.3 / 0.7) + true)))
        outcome = np.where(walk, inputs.FREE, inputs.OUT)
        shifts = transitions.fit_shifts(steps, outcome, group, 2)
        np.testing.assert_allclose(shifts[0], [-0.2, 0.2], atol=0.02)


if __name__ == "__main__":
    unittest.main()
