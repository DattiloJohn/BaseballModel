"""The hitter model on simulated players: the algebra, the recovery of known talent, no look-ahead."""

import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from src.lineup_optimizer import count_rates, evaluation, inputs, pymc_check
from src.lineup_optimizer import hitter_model as hm
from src.lineup_optimizer.__main__ import SPREADS_PATH, Learned

STATIC = hm.Spreads(hitter=0.3, pitcher=0.2, hitter_gap=(0.1, 0.1, 0.1), pitcher_gap=0.1, park=0.05)
DRIFT = STATIC.model_copy(update={"hitter_drift": 0.1, "pitcher_drift": 0.1})


def simulate(size: int, hitter_sd: float = 0.3, gap_sd: float = 0.0, seed: int = 1) -> pd.DataFrame:
    """Plate appearances of 200 hitters (one in five a switch hitter) and 100 pitchers."""
    random = np.random.default_rng(seed)
    batter, pitcher = random.integers(0, 200, size), random.integers(0, 100, size)
    throws_left = pitcher % 3 == 0
    bats_left = np.where(batter % 5 == 0, ~throws_left, batter % 2 == 0)
    talent = random.normal(0, hitter_sd, 200)
    odds = -1.2 + talent[batter] + random.normal(0, 0.2, 100)[pitcher]
    odds += random.normal(0, gap_sd, 200)[batter] * (throws_left - 0.5)
    strikeout = random.random(size) < expit(odds)
    other = random.choice(
        [inputs.OUT, inputs.FREE, inputs.SINGLE, inputs.DOUBLE, inputs.TRIPLE, inputs.HOMER],
        size,
        p=[0.58, 0.12, 0.19, 0.06, 0.01, 0.04],
    )
    days = pd.Timestamp("2014-04-01") + pd.to_timedelta(random.integers(0, 180, size), "D")
    season = random.integers(2014, 2017, size)
    days = days + pd.to_timedelta((season - 2014) * 365, "D")
    rows = pd.DataFrame(
        {
            "game_pk": random.integers(0, 500, size),
            "season": season,
            "day": days,
            "batter_id": batter,
            "pitcher_id": pitcher,
            "venue_id": random.integers(0, 10, size),
            "bats_left": bats_left,
            "throws_left": throws_left,
            "batter_home": random.random(size) < 0.5,
            "age": 28.0 + season - 2015,
            "outcome": np.where(strikeout, inputs.STRIKEOUT, other),
            "counted": True,
        }
    )
    rows.attrs["talent"] = talent
    return rows.sort_values("day", kind="mergesort").reset_index(drop=True)


class OutcomeTests(unittest.TestCase):
    def test_steps_and_probabilities_are_inverse(self) -> None:
        shares = np.array([0.46, 0.22, 0.09, 0.145, 0.045, 0.004, 0.036])
        outcome = np.repeat(np.arange(7), (shares * 1000).round().astype(int))
        steps = {
            step: np.array([yes.sum() / reached.sum()])
            for step, (reached, yes) in inputs.step_results(outcome).items()
        }
        chances = inputs.outcome_probabilities(steps, 4 / 49)
        np.testing.assert_allclose(chances[0], shares, atol=1e-12)


class AlgebraTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cells = hm.group_cells(simulate(6000))

    def fit(self, drift: bool) -> hm.StepFit:
        layout = hm.build_layout(self.cells, drift)
        return hm.fit_step(self.cells, "strikeout", layout, DRIFT if drift else STATIC)

    def test_grouping_keeps_every_count(self) -> None:
        rows = simulate(6000)
        self.assertEqual(self.cells["free_n"].sum(), 6000)
        self.assertEqual(self.cells["hr_y"].sum(), (rows["outcome"] == inputs.HOMER).sum())

    def test_mode_has_zero_slope(self) -> None:
        for drift in (False, True):
            fit = self.fit(drift)
            used = self.cells[self.cells["strikeout_n"] > 0]
            chance = expit(fit.center + fit.design @ fit.mode)
            slope = fit.design.T @ (used["strikeout_y"] - used["strikeout_n"] * chance)
            np.testing.assert_allclose(slope, fit.prior.T @ (fit.prior @ fit.mode), atol=1e-2)

    def test_draws_match_the_dense_covariance(self) -> None:
        fit = self.fit(drift=True)
        dense = (
            fit.design.T @ fit.design.multiply(fit.weights[:, None]) + fit.prior.T @ fit.prior
        ).toarray()
        expected = np.sqrt(np.diag(np.linalg.inv(dense)))
        seen = fit.draw(2000, np.random.default_rng(3)).std(axis=1)
        self.assertLess(np.abs(seen / expected - 1).max(), 0.10)

    def test_walk_prior_by_hand(self) -> None:
        levels = hm.build_levels(np.array([7, 7, 7, 9]), np.array([2014, 2015, 2017, 2016]), True)
        root = levels.prior(0.5, 0.1).toarray()
        covariance = np.linalg.inv(root.T @ root)
        np.testing.assert_allclose(np.diag(covariance), [0.25, 0.26, 0.28, 0.25])
        self.assertAlmostEqual(covariance[0, 2], 0.25)

    def test_latest_level_up_to_the_season(self) -> None:
        levels = hm.build_levels(np.array([7, 7, 9]), np.array([2014, 2016, 2016]), True)
        wanted = levels.rows(np.array([7, 7, 7, 9, 8]), np.array([2013, 2015, 2018, 2018, 2018]))
        self.assertEqual(wanted.tolist(), [-1, 0, 1, 2, -1])

    def test_switch_hitters_are_found_and_their_gap_has_contrast(self) -> None:
        layout = hm.build_layout(self.cells, drift=False)
        self.assertTrue((layout.hand_group[layout.hitter_gaps.player % 5 == 0] == 2).all())
        start = sum(layout.sizes()[:4])
        column = layout.design(self.cells)[:, start].toarray().ravel()
        self.assertEqual(set(np.unique(column)), {-0.5, 0.0, 0.5})


class PymcCheckTests(unittest.TestCase):
    def test_a_short_run_reports_every_spread(self) -> None:
        settings = pymc_check.SamplerSettings(draws=100, tune=150, chains=2)
        cells = hm.group_cells(simulate(6000))
        found = pymc_check.sample_spreads(cells, "strikeout", settings)
        names = [spread.name for spread in found]
        gaps = [f"hitter_gap_{group}" for group in hm.HAND_GROUPS]
        self.assertEqual(names, ["hitter", "pitcher", *gaps, "pitcher_gap", "park"])
        self.assertTrue(found[0].low < 0.3 < found[0].high)


class SavedSpreadsTests(unittest.TestCase):
    def test_the_frozen_file_loads_and_round_trips(self) -> None:
        learned = Learned.model_validate_json(SPREADS_PATH.read_text())
        self.assertEqual(set(learned.static), set(inputs.STEPS))
        self.assertEqual(Learned.model_validate_json(learned.model_dump_json()), learned)


class RecoveryTests(unittest.TestCase):
    def test_known_spreads_and_talent_come_back(self) -> None:
        rows = simulate(60_000, hitter_sd=0.3, gap_sd=0.3)
        cells = hm.group_cells(rows)
        spreads = hm.learn_spreads(cells, "strikeout", drift=False)
        self.assertAlmostEqual(spreads.hitter, 0.3, delta=0.06)
        self.assertAlmostEqual(spreads.pitcher, 0.2, delta=0.05)
        self.assertAlmostEqual(np.mean(spreads.hitter_gap), 0.3, delta=0.08)
        self.assertLess(spreads.park, 0.05)
        layout = hm.build_layout(cells, drift=False)
        fit = hm.fit_step(cells, "strikeout", layout, spreads)
        found = fit.mode[sum(layout.sizes()[:2]) :][:200]
        self.assertGreater(np.corrcoef(found, rows.attrs["talent"])[0, 1], 0.9)

    def test_beta_strength_comes_back(self) -> None:
        random = np.random.default_rng(4)
        tries = random.integers(50, 600, 4000).astype(float)
        yes = random.binomial(tries.astype(int), random.beta(0.2 * 100, 0.8 * 100, 4000))
        self.assertAlmostEqual(count_rates.fit_strength(yes.astype(float), tries), 100, delta=10)


class LookAheadTests(unittest.TestCase):
    """Changing results on or after a cutoff must not move that month's predictions."""

    def test_no_method_sees_the_month_it_predicts(self) -> None:
        rows = evaluation.with_cutoffs(simulate(8000))
        cutoff = pd.Timestamp("2016-07-01")
        changed = rows.copy()
        later = changed["day"] >= cutoff
        changed.loc[later, "outcome"] = np.random.default_rng(0).permutation(
            changed.loc[later, "outcome"].to_numpy()
        )
        changed.loc[later, "counted"] = False
        spreads = dict.fromkeys(inputs.STEPS, DRIFT)
        scored = rows["cutoff"] == cutoff
        strengths = {
            role: dict.fromkeys([*inputs.STEPS, "triple"], 100.0) for role in count_rates.ROLES
        }
        before = evaluation.monthly_steps(rows, cutoff, spreads, drift=True)
        after = evaluation.monthly_steps(changed, cutoff, spreads, drift=True)
        for step in inputs.STEPS:
            np.testing.assert_array_equal(before[step], after[step])
        first, _ = evaluation.count_methods(rows, rows[scored], strengths)
        second, _ = evaluation.count_methods(changed, rows[scored], strengths)
        for method in ("existing", "simple"):
            np.testing.assert_array_equal(first[method], second[method])

    def test_an_uncounted_game_is_in_no_history(self) -> None:
        rows = simulate(2000)
        rows.loc[:99, "counted"] = False
        kept = hm.window(rows, pd.Timestamp("2017-01-01"), 5)
        self.assertEqual(len(kept), 1900)

    def test_cutoffs_join_march_to_april_and_october_to_september(self) -> None:
        days = pd.to_datetime(
            ["2019-03-28", "2019-04-20", "2019-05-02", "2019-09-30", "2019-10-01"]
        )
        rows = evaluation.with_cutoffs(pd.DataFrame({"day": days, "season": 2019}))
        expected = ["2019-03-28", "2019-03-28", "2019-05-01", "2019-09-01", "2019-09-01"]
        self.assertEqual(rows["cutoff"].dt.strftime("%Y-%m-%d").tolist(), expected)


class ExistingMethodTests(unittest.TestCase):
    def test_league_average_players_get_the_league_rates(self) -> None:
        rows = evaluation.with_cutoffs(simulate(5000))
        histories = {role: count_rates.daily_counts(rows, role) for role in count_rates.ROLES}
        new = rows[rows["season"] == 2016].head(3).assign(batter_id=999, pitcher_id=999)
        chance = count_rates.existing_rates(histories, new, "cutoff")
        league = rows[rows["season"] == 2015]["outcome"].value_counts(normalize=True).sort_index()
        np.testing.assert_allclose(chance[0], league, atol=1e-6)


class CoverageTests(unittest.TestCase):
    def test_intervals_cover_when_the_model_is_true(self) -> None:
        rows = simulate(60_000)
        past, future = rows[rows["season"] < 2016], rows[rows["season"] == 2016]
        cells = hm.group_cells(past)
        fits = {"strikeout": hm.fit_step(cells, "strikeout", hm.build_layout(cells, False), STATIC)}
        ranks = evaluation.season_ranks(fits, future)
        self.assertAlmostEqual(float(evaluation.coverage(ranks).iloc[0]), 0.8, delta=0.09)


if __name__ == "__main__":
    unittest.main()
