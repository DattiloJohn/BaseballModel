"""Tests for src/strikeouts/strikeout_bayes.py.

Most use a posterior built by hand (no sampling), so the prediction formulas are checked against
closed forms. Two fit simulated starts with a short run of the sampler: one checks that known
coefficients and pitcher effects come back, the other that the builder runs inside the real
walk-forward.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import ValidationError

from src.strikeouts import strikeout_bayes as sb
from src.strikeouts import strikeout_features as sf
from src.totals import total_models as tm

FIT_SEASONS = np.array([2018, 2019], dtype=np.int64)


def grid(low: float, high: float, count: int) -> NDArray[np.float64]:
    """``count`` evenly spaced numbers from ``low`` to ``high``."""
    return np.linspace(low, high, count, dtype=np.float64)


def ints(values: list[int]) -> pd.Series[int]:
    """A series of integers."""
    return pd.Series(values, dtype="int64")


def hand_posterior(draws: int = 3) -> sb.Posterior:
    """A posterior with known numbers: pitcher 7 fitted in 2018 and 2019, pitcher 8 in 2018."""
    pitchers = sb.effect_table(ints([7, 7, 8]), ints([2018, 2019, 2018]), FIT_SEASONS)
    opponents = sb.effect_table(ints([1]), ints([2019]), FIT_SEASONS)
    return sb.Posterior(
        intercept=grid(1.0, 1.2, draws),
        coefficients=grid(0.5, 0.3, draws)[:, None],
        size=grid(10.0, 30.0, draws),
        pitchers=sb.Grouping(
            table=pitchers,
            effect=grid(-0.2, 0.3, draws)[:, None] * np.array([[1.0, 2.0, 3.0]]),
            first_sd=grid(0.20, 0.30, draws),
            drift_sd=grid(0.05, 0.15, draws),
            noise_sd=grid(0.10, 0.14, draws),
        ),
        opponents=sb.Grouping(
            table=opponents,
            effect=grid(0.1, -0.1, draws)[:, None],
            first_sd=grid(0.02, 0.04, draws),
            drift_sd=grid(0.01, 0.03, draws),
            noise_sd=grid(0.03, 0.05, draws),
        ),
    )


def hand_model(posterior: sb.Posterior | None = None) -> sb.BayesMean:
    """A model around :func:`hand_posterior` with one input, ``x``, standardised by (1, 2)."""
    diagnostics = sb.FitDiagnostics(
        through_season=2019, starts=10, pitcher_seasons=3, seconds=1.0, divergences=0,
        max_r_hat=1.0, min_ess_global=1000.0, min_ess_all=900.0,
    )  # fmt: skip
    return sb.BayesMean(
        ["x"],
        sb.Standardiser(np.array([1.0]), np.array([2.0])),
        FIT_SEASONS,
        posterior if posterior is not None else hand_posterior(),
        diagnostics,
        seed=3,
    )


def features(rows: list[tuple[float, int, int, int]]) -> pd.DataFrame:
    """Rows of ``(x, pitcher, opponent, season)``."""
    return pd.DataFrame(rows, columns=["x", *sb.KEY_COLUMNS]).astype(
        {sb.PITCHER_COLUMN: "int64", sb.OPPONENT_COLUMN: "int64", sb.SEASON_COLUMN: "int64"}
    )


class RandomWalkLayoutTests(unittest.TestCase):
    """The rows, starts and gaps the random walk is built from."""

    def test_rows_are_sorted_by_entity_then_season_with_starts_and_gaps(self) -> None:
        table = sb.effect_table(
            ints([8, 7, 7, 7, 8]), ints([2018, 2019, 2018, 2019, 2018]), FIT_SEASONS
        )
        self.assertEqual(table.entity.tolist(), [7, 7, 8])
        self.assertEqual(table.season.tolist(), [2018, 2019, 2018])
        self.assertEqual(table.is_first.tolist(), [True, False, True])
        self.assertEqual(table.start.tolist(), [0, 0, 2])
        self.assertEqual(table.entity_index.tolist(), [0, 0, 1])
        self.assertEqual(table.entities(), 2)
        np.testing.assert_allclose(table.sqrt_gap, [0.0, 1.0, 0.0])

    def test_a_skipped_season_lengthens_the_step_but_the_missing_2020_does_not(self) -> None:
        seasons = np.array([2018, 2019, 2021, 2022], dtype=np.int64)
        table = sb.effect_table(ints([5, 5, 6, 6]), ints([2019, 2021, 2018, 2022]), seasons)
        # 5: 2019 -> 2021 is one fitted step (2020 does not exist); 6: 2018 -> 2022 skips two
        np.testing.assert_allclose(table.sqrt_gap, [0.0, 1.0, 0.0, np.sqrt(3.0)])

    def test_rows_of_finds_each_start_and_refuses_an_unknown_pair(self) -> None:
        table = sb.effect_table(ints([7, 7, 8]), ints([2018, 2019, 2018]), FIT_SEASONS)
        rows = sb.rows_of(table, ints([8, 7, 7]), ints([2018, 2019, 2018]))
        self.assertEqual(rows.tolist(), [2, 1, 0])
        with self.assertRaises(ValueError):
            sb.rows_of(table, ints([8]), ints([2019]))

    def test_latest_rows_takes_the_last_fitted_season_at_or_before_each_start(self) -> None:
        table = sb.effect_table(ints([7, 7, 8]), ints([2018, 2019, 2018]), FIT_SEASONS)
        entity = np.array([7, 8, 9, 7, 7], dtype=np.int64)
        season = np.array([2020, 2020, 2020, 2019, 2018], dtype=np.int64)
        rows = sb.latest_rows(table, entity, season)
        # input order is kept even though the lookup sorts by season
        self.assertEqual(rows.tolist(), [1, 2, -1, 1, 0])

    def test_a_pitcher_is_unseen_before_his_first_fitted_season(self) -> None:
        table = sb.effect_table(ints([7]), ints([2019]), FIT_SEASONS)
        rows = sb.latest_rows(
            table, np.array([7], dtype=np.int64), np.array([2018], dtype=np.int64)
        )
        self.assertEqual(rows.tolist(), [-1])


class PredictionTests(unittest.TestCase):
    """Expected counts and over/under chances against closed forms."""

    def expected(self, row: tuple[float, int, int, int]) -> float:
        """The same expectation written out draw by draw from the hand-made numbers."""

        def rank(season: int) -> int:
            """Position among the fitted seasons 2018, 2019; a later season is one step on."""
            return 0 if season <= 2018 else 1 if season == 2019 else 2

        x, pitcher, opponent, season = row
        post = hand_posterior()
        fitted_pitchers = {(7, 2018): 0, (7, 2019): 1, (8, 2018): 2}
        fitted_opponents = {(1, 2019): 0}
        total = 0.0
        for d in range(len(post.size)):
            log_mean = post.intercept[d] + post.coefficients[d, 0] * (x - 1.0) / 2.0
            variance = post.pitchers.noise_sd[d] ** 2 + post.opponents.noise_sd[d] ** 2
            for fitted, grouping, entity in (
                (fitted_pitchers, post.pitchers, pitcher),
                (fitted_opponents, post.opponents, opponent),
            ):
                seasons = [s for (e, s) in fitted if e == entity and s <= season]
                if seasons:
                    last = max(seasons)
                    log_mean += grouping.effect[d, fitted[(entity, last)]]
                    variance += (rank(season) - rank(last)) * grouping.drift_sd[d] ** 2
                else:
                    variance += grouping.first_sd[d] ** 2
            total += np.exp(log_mean + variance / 2.0)
        return float(total / len(post.size))

    def test_expected_counts_match_the_closed_form(self) -> None:
        rows = [
            (3.0, 7, 1, 2020),  # seen pitcher and team, one step on
            (0.0, 8, 1, 2020),  # pitcher last fitted in 2018: two steps
            (5.0, 9, 2, 2020),  # neither seen: drawn around zero
            (1.0, 7, 1, 2019),  # the fitted season itself: no extra variance
        ]
        predicted = hand_model().predict(features(rows))
        np.testing.assert_allclose(predicted, [self.expected(row) for row in rows], rtol=1e-12)

    def test_an_unseen_pitcher_is_not_pulled_below_the_log_link_mean(self) -> None:
        post = hand_posterior()
        flat = post._replace(
            pitchers=post.pitchers._replace(first_sd=np.full(3, 0.5)),
            opponents=post.opponents._replace(first_sd=np.full(3, 0.0)),
        )
        model = hand_model(flat)
        row = features([(1.0, 9, 2, 2020)])
        without = np.exp(flat.intercept).mean()
        self.assertGreater(float(model.predict(row)[0]), float(without))

    def test_sampled_means_average_to_the_expected_count(self) -> None:
        draws = 20000
        post = sb.Posterior(
            intercept=np.full(draws, 1.0),
            coefficients=np.zeros((draws, 1)),
            size=np.full(draws, 20.0),
            pitchers=hand_posterior(draws).pitchers._replace(
                effect=np.zeros((draws, 3)),
                first_sd=np.full(draws, 0.3),
                drift_sd=np.full(draws, 0.1),
                noise_sd=np.full(draws, 0.2),
            ),
            opponents=hand_posterior(draws).opponents._replace(
                effect=np.zeros((draws, 1)),
                first_sd=np.full(draws, 0.3),
                drift_sd=np.full(draws, 0.1),
                noise_sd=np.full(draws, 0.2),
            ),
        )
        model = hand_model(post)
        row = features([(1.0, 9, 2, 2020)])
        sampled = model.sampled_means(row).mean(axis=1)[0]
        self.assertAlmostEqual(
            float(model.predict(row)[0]),
            float(np.exp(1.0 + 0.5 * (0.3**2 + 0.2**2 + 0.3**2 + 0.2**2))),
            places=9,
        )
        self.assertLess(abs(sampled / model.predict(row)[0] - 1), 0.02)

    def test_line_chances_equal_one_negative_binomial_when_nothing_is_uncertain(self) -> None:
        draws = 5
        base = hand_posterior(draws)
        post = sb.Posterior(
            intercept=np.full(draws, 1.5),
            coefficients=np.zeros((draws, 1)),
            size=np.full(draws, 25.0),
            pitchers=base.pitchers._replace(effect=np.zeros((draws, 3)), noise_sd=np.zeros(draws)),
            opponents=base.opponents._replace(
                effect=np.zeros((draws, 1)), noise_sd=np.zeros(draws)
            ),
        )
        model = hand_model(post)
        row = features([(1.0, 7, 1, 2019), (1.0, 7, 1, 2019)])
        lines = np.array([4.5, 5.0])
        chances = model.line_probabilities(row, lines)
        direct = tm.line_probabilities(np.full(2, np.exp(1.5)), 25.0, lines)
        np.testing.assert_allclose(chances.over, direct.over, rtol=1e-9)
        np.testing.assert_allclose(chances.under, direct.under, rtol=1e-9)
        np.testing.assert_allclose(chances.push, direct.push, rtol=1e-9)
        np.testing.assert_allclose(chances.over + chances.under + chances.push, 1.0, atol=1e-9)

    def test_the_chances_average_the_negative_binomial_of_each_draws_own_size(self) -> None:
        base = hand_posterior(2)
        post = sb.Posterior(
            intercept=np.full(2, 1.5),
            coefficients=np.zeros((2, 1)),
            size=np.array([4.0, 60.0]),
            pitchers=base.pitchers._replace(
                effect=np.zeros((2, 3)), noise_sd=np.zeros(2), drift_sd=np.zeros(2)
            ),
            opponents=base.opponents._replace(
                effect=np.zeros((2, 1)), noise_sd=np.zeros(2), drift_sd=np.zeros(2)
            ),
        )
        row = features([(1.0, 7, 1, 2019)])
        mixed = hand_model(post).line_probabilities(row, np.array([4.5]))
        mean = np.full(1, np.exp(1.5))
        separate = [
            tm.line_probabilities(mean, size, np.array([4.5])).over[0] for size in (4.0, 60.0)
        ]
        self.assertAlmostEqual(float(mixed.over[0]), float(np.mean(separate)), places=12)
        self.assertNotAlmostEqual(
            float(mixed.over[0]),
            float(tm.line_probabilities(mean, 32.0, np.array([4.5])).over[0]),
            places=4,
        )

    def test_the_size_is_the_posterior_mean(self) -> None:
        self.assertAlmostEqual(hand_model().size, 20.0, places=12)

    def test_parameter_uncertainty_widens_the_chances(self) -> None:
        model = hand_model()
        row = features([(1.0, 9, 2, 2020)])
        mixed = model.line_probabilities(row, np.array([4.5]))
        single = tm.line_probabilities(model.predict(row), model.size, np.array([4.5]))
        self.assertNotAlmostEqual(float(mixed.over[0]), float(single.over[0]), places=6)

    def test_gaps_in_the_inputs_are_refused(self) -> None:
        row = features([(np.nan, 7, 1, 2020)])
        with self.assertRaises(ValueError):
            hand_model().predict(row)

    def test_the_summary_tables_cover_every_pitcher_and_parameter(self) -> None:
        model = hand_model()
        self.assertEqual(model.global_summary().shape, (7, 3))
        effects = model.pitcher_effects()
        self.assertEqual(sorted(effects[sb.PITCHER_COLUMN]), [7, 8])
        seven = effects[effects[sb.PITCHER_COLUMN] == 7].iloc[0]
        self.assertEqual((int(seven[sb.SEASON_COLUMN]), int(seven["seasons_fitted"])), (2019, 2))


class SettingsAndGateTests(unittest.TestCase):
    """The strict settings and the health gate."""

    def test_settings_refuse_a_wrong_type_and_an_unknown_field(self) -> None:
        with self.assertRaises(ValidationError):
            sb.BayesStrikeoutSettings.model_validate({"draws": "500"})
        with self.assertRaises(ValidationError):
            sb.BayesStrikeoutSettings.model_validate({"burn_in": 10})

    def test_the_default_is_a_static_level_without_a_one_season_deviation(self) -> None:
        defaults = sb.BayesStrikeoutSettings()
        self.assertEqual(defaults.effect_form, "static")
        self.assertFalse(defaults.season_noise)
        self.assertEqual(
            sb.global_names(defaults), ["a", "b", "phi", "tau_pitcher", "tau_opponent"]
        )

    def test_global_names_follow_the_configuration(self) -> None:
        walk = sb.BayesStrikeoutSettings(effect_form="walk", season_noise=True)
        self.assertEqual(
            sb.global_names(walk),
            [
                "a", "b", "phi",
                "tau_pitcher", "drift_pitcher", "noise_pitcher",
                "tau_opponent", "drift_opponent", "noise_opponent",
            ],
        )  # fmt: skip
        pitcher_only = sb.BayesStrikeoutSettings(opponent_effect=False)
        self.assertEqual(sb.global_names(pitcher_only), ["a", "b", "phi", "tau_pitcher"])
        neither = sb.BayesStrikeoutSettings(pitcher_effect=False, opponent_effect=False)
        self.assertEqual(sb.global_names(neither), ["a", "b", "phi"])

    def test_a_fit_is_healthy_only_when_chains_agree_mix_and_never_diverge(self) -> None:
        good = hand_model().diagnostics
        self.assertTrue(good.healthy())
        for change in (
            {"divergences": 1},
            {"max_r_hat": 1.02},
            {"min_ess_global": 399.0},
        ):
            self.assertFalse(good.model_copy(update=change).healthy(), change)

    def test_key_columns_cannot_also_be_inputs(self) -> None:
        frame = pd.DataFrame({"x": [1.0], **{key: [1] for key in sb.KEY_COLUMNS}})
        self.assertEqual(list(sb.bayes_inputs(frame, ["x"]).columns), ["x", *sb.KEY_COLUMNS])
        with self.assertRaises(ValueError):
            sb.bayes_inputs(frame, ["x", sb.PITCHER_COLUMN])

    def test_fitted_model_refuses_another_kind(self) -> None:
        wrapped = tm.TotalRunsModel(hand_model(), 20.0)
        self.assertIsInstance(sb.fitted_model(wrapped), sb.BayesMean)


class ComparisonTests(unittest.TestCase):
    """The season table and the paired periods, on walk-forwards with known errors."""

    def setUp(self) -> None:
        seasons = np.repeat([2019, 2021, 2022, 2023], 30)
        self.frame = pd.DataFrame(
            {
                sf.STRIKEOUT_COLUMN: np.tile(np.arange(30) % 9, 4),
                sb.SEASON_COLUMN: seasons,
                "local_date": pd.to_datetime("2019-04-01")
                + pd.to_timedelta(np.tile(np.arange(30), 4) + 400 * (seasons - 2019), unit="D"),
            }
        )
        truth = self.frame[sf.STRIKEOUT_COLUMN].to_numpy(np.float64)

        def walk(error: float) -> pd.DataFrame:
            """A walk-forward's output: every season after the first, indexed like the frame."""
            scored = pd.DataFrame(
                {"season": seasons, "label": truth, "mean": truth + error, "size": 20.0}
            )
            return scored[scored["season"] > 2019]

        self.reference, self.candidate = walk(1.0), walk(0.5)

    def test_the_season_table_holds_both_errors_and_their_change(self) -> None:
        table = sb.season_comparison(self.frame, self.candidate, self.reference)
        self.assertEqual(table.index.tolist(), [2021, 2022, 2023])
        np.testing.assert_allclose(table["reference_mse"], 1.0)
        np.testing.assert_allclose(table["candidate_mse"], 0.25)
        np.testing.assert_allclose(table["mse_change"], -0.75)
        self.assertTrue((table["log_score_change"].abs() > 0).all())

    def test_the_periods_split_after_the_last_choosing_season(self) -> None:
        periods = sb.paired_periods(self.frame, self.candidate, self.reference)
        self.assertEqual(list(periods), ["2021-2021", "2022-2023"])
        for comparison in periods.values():
            self.assertAlmostEqual(comparison.mean_difference, -0.75, places=12)
            self.assertEqual(comparison.seasons_improved, len(comparison.season_differences))
        self.assertEqual(periods["2021-2021"].games, 30)
        self.assertEqual(periods["2022-2023"].games, 60)

    def test_a_period_with_no_seasons_is_left_out(self) -> None:
        early = self.frame[self.frame[sb.SEASON_COLUMN] <= 2021]
        periods = sb.paired_periods(
            early,
            self.candidate[self.candidate["season"] <= 2021],
            self.reference[self.reference["season"] <= 2021],
        )
        self.assertEqual(list(periods), ["2021-2021"])


class RecordingBuilder:
    """A stand-in builder that records what each fold was fitted on and predicts the offset."""

    def __init__(self) -> None:
        self.fitted_seasons: list[set[int]] = []
        self.columns: list[str] = []

    def __call__(
        self, x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
    ) -> tm.TotalRunsModel:
        both = pd.concat([x_fit, x_cal])
        self.fitted_seasons.append(set(both[sb.SEASON_COLUMN].astype(int)))
        self.columns = list(both.columns)
        return tm.TotalRunsModel(OffsetMean(), 20.0)


class OffsetMean:
    """Predicts exactly the offset input back."""

    def predict(self, features: pd.DataFrame) -> NDArray[np.float64]:
        means: NDArray[np.float64] = np.exp(features[sb.OFFSET_COLUMN].to_numpy(np.float64))
        return means


class OffsetTests(unittest.TestCase):
    """The preset's out-of-sample means as the base of the levels."""

    def setUp(self) -> None:
        seasons = np.repeat([2016, 2017, 2018, 2019], 20)
        self.frame = pd.DataFrame(
            {
                sb.PITCHER_COLUMN: np.tile(np.arange(20), 4),
                sb.OPPONENT_COLUMN: np.tile(np.arange(20) % 5, 4),
                sb.SEASON_COLUMN: seasons,
                sf.STRIKEOUT_COLUMN: np.tile(np.arange(20) % 8, 4),
            }
        )
        scored = self.frame[self.frame[sb.SEASON_COLUMN] >= 2017]
        self.preset = pd.DataFrame(
            {
                "season": scored[sb.SEASON_COLUMN],
                "label": scored[sf.STRIKEOUT_COLUMN],
                "mean": 3.0 + 0.1 * scored.index.to_numpy(np.float64),
                "size": 20.0,
            }
        )

    def test_the_inputs_are_the_keys_and_the_log_of_each_predicted_start(self) -> None:
        inputs = sb.offset_inputs(self.frame, self.preset)
        self.assertEqual(list(inputs.columns), [*sb.KEY_COLUMNS, sb.OFFSET_COLUMN])
        self.assertEqual(inputs.index.tolist(), self.preset.index.tolist())
        np.testing.assert_allclose(inputs[sb.OFFSET_COLUMN], np.log(self.preset["mean"]))
        self.assertNotIn(2016, set(inputs[sb.SEASON_COLUMN]))

    def test_the_row_order_of_the_preset_does_not_matter(self) -> None:
        shuffled = self.preset.sample(frac=1.0, random_state=1)
        np.testing.assert_array_equal(
            sb.offset_inputs(self.frame, shuffled)[sb.OFFSET_COLUMN],
            sb.offset_inputs(self.frame, self.preset)[sb.OFFSET_COLUMN],
        )

    def test_the_walk_forward_trains_on_earlier_seasons_and_starts_after_the_first(self) -> None:
        builder = RecordingBuilder()
        result = sb.walk_forward_offset(self.frame, self.preset, builder)  # type: ignore[arg-type]
        self.assertEqual(builder.fitted_seasons, [{2017}, {2017, 2018}])
        self.assertEqual(sorted(result["season"].unique()), [2018, 2019])
        self.assertEqual(builder.columns, [*sb.KEY_COLUMNS, sb.OFFSET_COLUMN])
        # the stand-in returns the offset, so each fold's means are the preset's own
        np.testing.assert_allclose(result["mean"], self.preset.loc[result.index, "mean"])


class OverBrierTests(unittest.TestCase):
    """The over-chance score against the closing line, on starts worked out by hand."""

    def test_scores_the_model_and_the_market_on_decided_starts_only(self) -> None:
        keys = [sf.GAME_ID_COLUMN, sf.PITCHER_COLUMN]
        frame = pd.DataFrame(
            {
                sf.GAME_ID_COLUMN: [1, 2, 3, 4],
                sf.PITCHER_COLUMN: [10, 20, 30, 40],
                sf.STRIKEOUT_COLUMN: [7, 2, 5, 5],  # over, under, push (line 5), under
                sb.SEASON_COLUMN: [2024, 2024, 2024, 2023],
            }
        )
        walk_forward = pd.DataFrame({"mean": [6.0, 3.0, 5.0, 4.0], "size": 25.0}, index=frame.index)
        closes = (
            frame[keys]
            .iloc[:3]
            .assign(
                k_close_line=np.array([4.5, 4.5, 5.0]),
                k_close_over_prob_novig=np.array([0.6, 0.4, 0.5]),
            )
        )
        score = sb.over_brier(frame, walk_forward, closes)
        # the 2023 start is before the props, and the push is set aside
        self.assertEqual(score["starts"], 2.0)
        chances = tm.line_probabilities(np.array([6.0, 3.0]), 25.0, np.array([4.5, 4.5]))
        wanted = (chances.over - np.array([1.0, 0.0])) ** 2
        self.assertAlmostEqual(score["model"], float(wanted.mean()), places=12)
        market = (np.array([0.6, 0.4]) - np.array([1.0, 0.0])) ** 2
        self.assertAlmostEqual(score["market"], float(market.mean()), places=12)


def simulated_starts(seed: int = 7) -> tuple[pd.DataFrame, NDArray[np.float64]]:
    """Two seasons of starts with known coefficients and pitcher effects.

    Returns the frame and the true pitcher effect, indexed by pitcher id.
    """
    rng = np.random.default_rng(seed)
    pitchers, teams, per_season = 40, 6, 1500
    true_effect = rng.normal(0.0, 0.25, pitchers)
    parts = []
    for season in (2016, 2017):
        pitcher = rng.integers(0, pitchers, per_season)
        opponent = rng.integers(0, teams, per_season)
        x1, x2 = rng.normal(size=per_season), rng.normal(size=per_season)
        mean = np.exp(1.5 + 0.3 * x1 - 0.2 * x2 + true_effect[pitcher])
        strikeouts = rng.negative_binomial(30, 30 / (30 + mean))
        parts.append(
            pd.DataFrame(
                {
                    "x1": x1,
                    "x2": x2,
                    sb.PITCHER_COLUMN: pitcher.astype(np.int64),
                    sb.OPPONENT_COLUMN: opponent.astype(np.int64),
                    sb.SEASON_COLUMN: season,
                    sf.STRIKEOUT_COLUMN: strikeouts,
                }
            )
        )
    return pd.concat(parts, ignore_index=True), true_effect


SHORT_RUN = sb.BayesStrikeoutSettings(draws=150, tune=150, chains=2, kept_draws=100)


class SamplingTests(unittest.TestCase):
    """A short real fit: known numbers come back, and the builder works in the walk-forward."""

    frame: pd.DataFrame
    true_effect: NDArray[np.float64]
    model: sb.BayesMean

    @classmethod
    def setUpClass(cls) -> None:
        cls.frame, cls.true_effect = simulated_starts()
        cls.model = sb.fit_bayes_strikeouts(
            sb.bayes_inputs(cls.frame, ["x1", "x2"]),
            cls.frame[sf.STRIKEOUT_COLUMN],
            SHORT_RUN,
        )

    def test_the_coefficients_and_pitcher_effects_come_back(self) -> None:
        coefficients = self.model.posterior.coefficients.mean(axis=0)
        np.testing.assert_allclose(coefficients, [0.3, -0.2], atol=0.06)
        effects = self.model.pitcher_effects().sort_values(sb.PITCHER_COLUMN)
        truth = self.true_effect[effects[sb.PITCHER_COLUMN].to_numpy()]
        self.assertGreater(float(np.corrcoef(effects["effect"], truth)[0, 1]), 0.85)
        self.assertGreater(float(self.model.size), 10.0)

    def test_predictions_are_positive_and_near_the_data(self) -> None:
        predicted = self.model.predict(sb.bayes_inputs(self.frame, ["x1", "x2"]))
        self.assertTrue((predicted > 0).all())
        self.assertAlmostEqual(
            float(predicted.mean()), float(self.frame[sf.STRIKEOUT_COLUMN].mean()), delta=0.1
        )

    def test_the_chains_agree(self) -> None:
        # a short run on a toy sample: the production gate (healthy()) is stricter
        draws = SHORT_RUN.draws * SHORT_RUN.chains
        self.assertLess(self.model.diagnostics.divergences / draws, 0.01)
        self.assertLess(self.model.diagnostics.max_r_hat, 1.1)

    def test_the_walk_form_with_a_one_season_deviation_also_fits(self) -> None:
        settings = sb.BayesStrikeoutSettings(
            draws=100, tune=100, chains=2, kept_draws=50, effect_form="walk", season_noise=True
        )
        model = sb.fit_bayes_strikeouts(
            sb.bayes_inputs(self.frame, ["x1", "x2"]), self.frame[sf.STRIKEOUT_COLUMN], settings
        )
        summary = model.global_summary()
        self.assertTrue((summary["mean"] > 0).all())
        self.assertGreater(float(model.posterior.pitchers.drift_sd.mean()), 0.0)
        self.assertGreater(float(model.posterior.pitchers.noise_sd.mean()), 0.0)
        predicted = model.predict(sb.bayes_inputs(self.frame, ["x1", "x2"]))
        self.assertTrue((predicted > 0).all())

    def test_leaving_both_effects_out_gives_a_plain_regression(self) -> None:
        settings = sb.BayesStrikeoutSettings(
            draws=100, tune=100, chains=2, kept_draws=50, pitcher_effect=False,
            opponent_effect=False,
        )  # fmt: skip
        model = sb.fit_bayes_strikeouts(
            sb.bayes_inputs(self.frame, ["x1", "x2"]), self.frame[sf.STRIKEOUT_COLUMN], settings
        )
        inputs = sb.bayes_inputs(self.frame, ["x1", "x2"])
        swapped = inputs.assign(**{sb.PITCHER_COLUMN: -1, sb.OPPONENT_COLUMN: -1})
        np.testing.assert_allclose(model.predict(inputs), model.predict(swapped))
        self.assertEqual(model.pitcher_effects().shape[0], 0)

    def test_the_builder_runs_inside_the_walk_forward(self) -> None:
        builder = sb.BayesStrikeoutBuilder(SHORT_RUN)
        result = sb.walk_forward_bayes(self.frame, ["x1", "x2"], builder)
        test_rows = self.frame[sf.SEASON_COLUMN] == 2017
        self.assertEqual(len(result), int(test_rows.sum()))
        self.assertTrue((result["season"] == 2017).all())
        self.assertTrue((result["mean"] > 0).all())
        self.assertEqual(len(builder.fits), 1)
        self.assertIsNotNone(builder.last)
        self.assertEqual(builder.fits[0].through_season, 2016)
        self.assertEqual(builder.diagnostics().shape[0], 1)


if __name__ == "__main__":
    unittest.main()
