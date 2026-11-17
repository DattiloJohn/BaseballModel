import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.modeling import model_experiments as me
from src.modeling import power_calculator as pc
from src.spreads.spread_models import SUPPORT, MarginDistribution


def binary_truth(rows: int = 2000, seed: int = 1) -> pc.Truth:
    generator = np.random.default_rng(seed)
    return pc.Truth("binary", np.asarray(expit(generator.normal(0.1, 0.4, rows)), dtype=np.float64))


def count_truth(rows: int = 2000) -> pc.Truth:
    return pc.Truth("count", np.linspace(6.0, 11.0, rows).astype(np.float64), size=12.0)


def margin_truth(rows: int = 500) -> pc.Truth:
    cuts = tuple(float(c) for c in np.linspace(-3.0, 3.0, len(SUPPORT) - 1))
    distribution = MarginDistribution(slope=0.5, cutpoints=cuts)
    return pc.Truth("margin", np.linspace(-1.5, 1.5, rows).astype(np.float64), margins=distribution)


class TestPlantedGain(unittest.TestCase):
    def test_no_signal_has_no_gain(self) -> None:
        for truth in (binary_truth(), count_truth(), margin_truth()):
            self.assertAlmostEqual(pc.planted_gain(truth, 0.0), 0.0, places=15)

    def test_gain_grows_with_beta(self) -> None:
        for truth in (binary_truth(), count_truth(), margin_truth()):
            gains = [pc.planted_gain(truth, beta) for beta in (0.05, 0.1, 0.2, 0.4)]
            self.assertEqual(gains, sorted(gains))

    def test_binary_gain_matches_a_monte_carlo_variance(self) -> None:
        truth = binary_truth(rows=200)
        beta = 0.3
        z = np.random.default_rng(5).standard_normal((200, 200_000))
        chances = pc.planted_location(truth, beta, z)
        self.assertAlmostEqual(pc.planted_gain(truth, beta), chances.var(axis=1).mean(), places=5)

    def test_count_gain_has_its_closed_form(self) -> None:
        truth = count_truth()
        beta = 0.08
        expected = float(np.mean(truth.location**2 * (np.exp(beta**2) - 1)))
        self.assertAlmostEqual(pc.planted_gain(truth, beta), expected, places=10)

    def test_count_signal_keeps_the_mean(self) -> None:
        truth = count_truth(rows=10)
        nodes, weights = np.polynomial.hermite_e.hermegauss(pc.QUADRATURE_NODES)
        grid = np.broadcast_to(nodes, (10, len(nodes)))
        means = pc.planted_location(truth, 0.3, grid) @ (weights / weights.sum())
        np.testing.assert_allclose(means, truth.location, rtol=1e-10)

    def test_rows_select_which_games_are_averaged(self) -> None:
        truth = count_truth(rows=4)
        rows = np.array([True, False, False, True])
        part = truth._replace(location=truth.location[rows])
        self.assertAlmostEqual(pc.planted_gain(truth, 0.1, rows), pc.planted_gain(part, 0.1))

    def test_beta_is_solved_for_the_target_gain(self) -> None:
        for truth, gain in (
            (binary_truth(), 0.0003),
            (count_truth(), 0.04),
            (margin_truth(), 0.04),
        ):
            beta = pc.beta_for_gain(truth, gain)
            self.assertAlmostEqual(pc.planted_gain(truth, beta) / gain, 1.0, places=6)
        self.assertEqual(pc.beta_for_gain(binary_truth(), 0.0), 0.0)
        with self.assertRaises(ValueError):
            pc.beta_for_gain(binary_truth(), -0.1)


class TestSimulation(unittest.TestCase):
    def test_a_replicate_draws_the_same_numbers_every_time(self) -> None:
        first, again, other = (pc.replicate_draw(50, r) for r in (3, 3, 4))
        np.testing.assert_array_equal(first.z, again.z)
        np.testing.assert_array_equal(first.uniforms, again.uniforms)
        self.assertFalse(np.allclose(first.z, other.z))

    def test_binary_outcomes_follow_the_planted_chance(self) -> None:
        truth = pc.Truth("binary", np.full(200_000, 0.6))
        draw = pc.replicate_draw(200_000, 0)
        wins = pc.simulate_outcomes(truth, 0.0, draw)
        self.assertAlmostEqual(wins.mean(), 0.6, delta=0.005)
        planted = pc.planted_location(truth, 1.0, draw.z)
        drawn = pc.simulate_outcomes(truth, 1.0, draw)
        # with the signal the outcome follows z: wins are much likelier where z is high
        self.assertGreater(drawn[draw.z > 1].mean(), drawn[draw.z < -1].mean() + 0.3)
        self.assertAlmostEqual(drawn.mean(), planted.mean(), delta=0.005)

    def test_counts_have_the_negative_binomial_mean_and_variance(self) -> None:
        truth = pc.Truth("count", np.full(200_000, 8.5), size=10.0)
        counts = pc.simulate_outcomes(truth, 0.0, pc.replicate_draw(200_000, 1))
        self.assertAlmostEqual(counts.mean(), 8.5, delta=0.05)
        self.assertAlmostEqual(counts.var() / (8.5 + 8.5**2 / 10.0), 1.0, delta=0.02)
        self.assertEqual(counts.dtype, np.int64)

    def test_margins_follow_the_ordered_logit(self) -> None:
        truth = margin_truth()._replace(location=np.full(200_000, 0.4))
        margins = pc.simulate_outcomes(truth, 0.0, pc.replicate_draw(200_000, 2))
        assert truth.margins is not None
        expected = truth.margins.probabilities(np.array([0.4]))[0]
        shares = pd.Series(margins).value_counts(normalize=True).reindex(SUPPORT, fill_value=0)
        np.testing.assert_allclose(shares.to_numpy(), expected, atol=0.004)
        self.assertNotIn(0, set(margins))

    def test_truth_round_trips_through_its_file(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for truth in (binary_truth(10), count_truth(10), margin_truth(10)):
                path = Path(folder) / f"{truth.outcome}.npz"
                pc.save_truth(truth, path)
                loaded = pc.load_truth(path)
                self.assertEqual(loaded.outcome, truth.outcome)
                np.testing.assert_array_equal(loaded.location, truth.location)
                self.assertEqual(loaded.size, truth.size)
                self.assertEqual(loaded.margins, truth.margins)


class TestPlannedTasks(unittest.TestCase):
    def test_tasks_go_replicate_by_replicate_and_skip_finished_ones(self) -> None:
        truth = binary_truth()
        tasks = pc.planned_tasks(
            "home_compact", truth, np.ones(len(truth.location), dtype=bool), (0.0, 0.001), 2,
            Path("truth.npz"), done={(0.0, 0)},
        )  # fmt: skip
        self.assertEqual([(t.gain, t.replicate) for t in tasks], [(0.001, 0), (0.0, 1), (0.001, 1)])
        self.assertEqual(tasks[0].beta, tasks[2].beta)
        self.assertEqual(tasks[1].beta, 0.0)


class TestSummary(unittest.TestCase):
    def replicates(self) -> pd.DataFrame:
        rows = []
        passes = {0.0: [False] * 9 + [True], 0.001: [True] * 5 + [False] * 5, 0.002: [True] * 10}
        for gain, outcomes in passes.items():
            for replicate, adopt in enumerate(outcomes):
                rows.append({
                    "gain": gain, "beta": gain * 10, "replicate": replicate,
                    "selection_meets_rule": adopt, "confirmation_meets_rule": adopt,
                    "adopt": adopt, "selection_mean_difference": -gain / 2,
                    "confirmation_mean_difference": -gain / 2,
                })  # fmt: skip
        return pd.DataFrame(rows)

    def test_pass_rates_and_recovered_share(self) -> None:
        summary = pc.summarise(self.replicates()).set_index("gain")
        power = summary["power_both"].to_dict()
        recovered = summary["recovered"].to_dict()
        self.assertEqual(power[0.0], 0.1)
        self.assertEqual(power[0.001], 0.5)
        self.assertAlmostEqual(float(recovered[0.002]), 0.5)
        self.assertTrue(np.isnan(recovered[0.0]))

    def test_minimum_detectable_gain_interpolates(self) -> None:
        summary = pc.summarise(self.replicates())
        detectable = pc.minimum_detectable_gain(summary)
        assert detectable is not None
        self.assertAlmostEqual(detectable, 0.001 + 0.3 / 0.5 * 0.001)
        self.assertIsNone(pc.minimum_detectable_gain(summary, power=1.01))


class TestRunReplicate(unittest.TestCase):
    """The whole path on a synthetic compact frame: a large planted signal is found."""

    def setUp(self) -> None:
        generator = np.random.default_rng(0)
        seasons = np.repeat(np.arange(2016, 2024), 600)
        days = np.tile(np.arange(600) // 10, 8)
        dates = pd.Series(
            [
                pd.Timestamp(f"{season}-07-01") + pd.Timedelta(days=int(day))
                for season, day in zip(seasons, days, strict=True)
            ]
        )
        features = pd.DataFrame({"x1": generator.normal(size=len(seasons))})
        features[me.SEASON_HELPER] = seasons
        labels = pd.Series(np.zeros(len(seasons), dtype=int))
        season_series = pd.Series(seasons).astype(int)
        self.frame = pc.PowerFrame(
            "home_compact", features, labels, season_series, dates,
            pd.Series(np.arange(len(seasons)), dtype=int),
            pc._scored_rows(season_series, dates, months=True),
        )  # fmt: skip
        self.truth = pc.Truth("binary", expit(0.5 * features["x1"].to_numpy()))
        pc._LOADED["home_compact"] = (self.frame, self.truth)

    def tearDown(self) -> None:
        pc._LOADED.pop("home_compact", None)

    def test_a_large_planted_gain_is_measured_and_adopted(self) -> None:
        gain = 0.01
        beta = pc.beta_for_gain(self.truth, gain, self.frame.scored)
        row = pc.run_replicate(pc.PowerTask("home_compact", gain, beta, 0, "unused.npz"))
        self.assertTrue(row["adopt"])
        for period in ("selection", "confirmation"):
            difference = row[f"{period}_mean_difference"]
            assert isinstance(difference, float)
            self.assertLess(difference, -gain / 2)

    def test_pure_noise_is_not_a_gain(self) -> None:
        row = pc.run_replicate(pc.PowerTask("home_compact", 0.0, 0.0, 0, "unused.npz"))
        for period in ("selection", "confirmation"):
            difference = row[f"{period}_mean_difference"]
            assert isinstance(difference, float)
            self.assertGreater(difference, -0.001)


if __name__ == "__main__":
    unittest.main()
