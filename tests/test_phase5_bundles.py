"""Synthetic-fixture tests of the Phase 5 bundle helpers: as-of sums, filters and the run model."""

import unittest
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.modeling.bundles import (
    base,
    filters,
    hitter_talent,
    lineup_use,
    matchup,
    rates,
    run_model,
    suites,
)


def frame(days: list[str], **columns: Sequence[object]) -> pd.DataFrame:
    return pd.DataFrame({"day": pd.to_datetime(days), **columns})


class AsOfSumTests(unittest.TestCase):
    def setUp(self) -> None:
        self.history = frame(
            ["2019-04-01", "2019-04-01", "2019-04-03", "2019-04-05", "2019-04-03"],
            player=[1, 1, 1, 1, 2],
            runs=[1.0, 2.0, 4.0, 8.0, 100.0],
            counted=[True, True, True, True, True],
        )

    def total(self, day: str, window: int | None = None, player: int = 1) -> float:
        query = frame([day], player=[player])
        return float(base.prior_sums(self.history, query, ["player"], ["runs"], window)[0, 0])

    def test_only_earlier_days_count(self) -> None:
        self.assertEqual(self.total("2019-04-01"), 0.0)
        self.assertEqual(self.total("2019-04-03"), 3.0)
        self.assertEqual(self.total("2019-04-06"), 15.0)

    def test_window_is_inclusive_of_its_first_day(self) -> None:
        self.assertEqual(self.total("2019-04-05", window=2), 4.0)
        self.assertEqual(self.total("2019-04-05", window=4), 7.0)

    def test_keys_do_not_mix_and_unknown_keys_are_zero(self) -> None:
        self.assertEqual(self.total("2019-04-06", player=2), 100.0)
        self.assertEqual(self.total("2019-04-06", player=9), 0.0)

    def test_uncounted_games_add_nothing(self) -> None:
        self.history.loc[2, "counted"] = False
        self.assertEqual(self.total("2019-04-06"), 11.0)

    def test_latest_before_skips_the_same_day_and_uncounted_rows(self) -> None:
        history = frame(
            ["2019-04-01", "2019-04-03", "2019-04-05"],
            player=[1, 1, 1],
            state=[10.0, 20.0, 30.0],
            counted=[True, False, True],
        )
        query = frame(["2019-04-05", "2019-04-01", "2019-04-09"], player=[1, 1, 1])
        found = base.latest_before(history, query, "player", ["state"])["state"]
        self.assertEqual(found.iloc[0], 10.0)
        self.assertTrue(np.isnan(found.iloc[1]))
        self.assertEqual(found.iloc[2], 30.0)

    def test_latest_before_honours_its_limit(self) -> None:
        history = frame(["2019-04-01"], player=[1], state=[1.0])
        query = frame(["2019-04-09"], player=[1])
        found = base.latest_before(history, query, "player", ["state"], within_days=5)
        self.assertTrue(np.isnan(found["state"].iloc[0]))

    def test_previous_season_skips_the_missing_one(self) -> None:
        history = pd.DataFrame(
            {"season": [2019, 2021, 2022], "runs": [2.0, 5.0, 7.0], "pa": [10.0, 10.0, 10.0]}
        )
        rate = base.league_rate(history, "runs", "pa", pd.Series([2021, 2022, 2019]))
        self.assertEqual(rate[0], 0.2)
        self.assertEqual(rate[1], 0.5)
        self.assertTrue(np.isnan(rate[2]))


class SideTests(unittest.TestCase):
    def test_home_minus_away_treats_missing_as_zero(self) -> None:
        sides = pd.DataFrame({"game_pk": [1, 2, 1, 2], "is_home": [True, True, False, False]})
        value = base.home_minus_away(sides, np.array([5.0, np.nan, 2.0, 3.0]))
        self.assertEqual(value.loc[1], 3.0)
        self.assertEqual(value.loc[2], -3.0)

    def test_split_deviation_shrinks_toward_zero(self) -> None:
        split = np.array([[2.0, 10.0], [0.0, 0.0]])
        overall = np.array([[3.0, 30.0], [3.0, 30.0]])
        value = base.split_deviation(split, overall, 10)
        self.assertAlmostEqual(value[0], 0.5 * (0.2 - 0.1))
        self.assertEqual(value[1], 0.0)


class FilterTests(unittest.TestCase):
    def history(self) -> pd.DataFrame:
        days = pd.to_datetime(["2003-04-01", "2003-04-02", "2003-04-01"])
        return pd.DataFrame(
            {"player_id": [1, 1, 2], "day": days, "start_time": days, "game_pk": [1, 2, 3]}
        )

    def test_kalman_matches_the_scalar_recursion(self) -> None:
        runs = filters.sequences(self.history())
        observed = np.array([0.4, -0.2, 0.1])[runs.order]
        size = np.array([20.0, 10.0, 5.0])[runs.order]
        after, _ = filters.kalman_pass(runs, observed, size, noise=1.0, drift=0.01, spread=0.5)
        state = np.empty(3)
        state[runs.order] = after
        variance, mean = 0.5, 0.0
        for y, n, gap in ((0.4, 20.0, 0), (-0.2, 10.0, 1)):
            variance += 0.01 * gap
            gain = variance / (variance + 1.0 / n)
            mean += gain * (y - mean)
            variance *= 1 - gain
        self.assertAlmostEqual(state[1], mean)
        self.assertAlmostEqual(state[2], 0.5 / (0.5 + 0.2) * 0.1)

    def test_kalman_leaves_the_state_on_a_missing_row(self) -> None:
        runs = filters.sequences(self.history())
        observed = np.array([0.4, np.nan, 0.1])[runs.order]
        size = np.array([20.0, 10.0, 5.0])[runs.order]
        after, loss = filters.kalman_pass(runs, observed, size, 1.0, 0.0, 0.5)
        state = np.empty(3)
        state[runs.order] = after
        self.assertEqual(state[0], state[1])
        self.assertEqual(loss[runs.order.tolist().index(1)], 0.0)

    def test_score_driven_update(self) -> None:
        runs = filters.sequences(self.history())
        observed = np.array([1.0, 1.0, 1.0])[runs.order]
        after, before = filters.score_driven_pass(runs, observed, np.ones(3), step=0.5, keep=0.8)
        state, prior = np.empty(3), np.empty(3)
        state[runs.order], prior[runs.order] = after, before
        self.assertAlmostEqual(state[0], 0.5)
        self.assertAlmostEqual(prior[1], 0.5)
        self.assertAlmostEqual(state[1], 0.8 * 0.5 + 0.5 * (1.0 - 0.5))


class SpeedBandTests(unittest.TestCase):
    def test_an_average_on_a_band_edge_ignores_rounding_noise(self) -> None:
        # the first pitcher's large total makes the running sum inexact for the second
        speeds = frame(
            ["2019-04-01"] * 4,
            player_id=[1, 2, 2, 2],
            speed=[637_324_725.6341329, 92.3, 91.8, 91.9],
            fastballs=[1_000_000.0, 1.0, 1.0, 1.0],
            counted=[True] * 4,
        )
        query = frame(["2019-04-02"], player_id=[2])
        above = frame(["2019-04-02"], player_id=[3])
        self.assertEqual(lineup_use.pitcher_bands(query, speeds)[0], 1)
        self.assertEqual(lineup_use.pitcher_bands(above, speeds)[0], -1)


class UncountedRowTests(unittest.TestCase):
    def test_an_uncounted_first_game_does_not_start_the_clock(self) -> None:
        days = pd.to_datetime(
            ["2003-04-01", "2003-09-01", "2003-09-02", "2003-09-03", "2004-04-01", "2004-04-02"]
        )
        history = pd.DataFrame(
            {
                "player_id": [1, 1, 1, 1, 2, 2],
                "day": days,
                "start_time": days,
                "game_pk": range(6),
                "season": [2003, 2003, 2003, 2003, 2004, 2004],
                "counted": [False, True, True, True, True, True],
                "observed": [9.0, 0.3, -0.1, 0.2, 0.1, 0.4],
                "size": [4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            }
        )
        with_row, settings = filters.kalman_states(history)
        without, other = filters.kalman_states(history.iloc[1:])
        self.assertEqual(settings, other)
        np.testing.assert_allclose(with_row["state"], without["state"])


class RunModelTests(unittest.TestCase):
    def test_no_one_reaches_no_runs(self) -> None:
        self.assertEqual(run_model.expected_runs(np.zeros((1, 9, 5)))[0], 0.0)

    def test_homers_only_score_one_each(self) -> None:
        events = np.zeros((1, 9, 5))
        events[:, :, 4] = 0.25
        # a half-inning ends at the third out: 3 * p / (1 - p) home runs on average
        self.assertAlmostEqual(run_model.expected_runs(events)[0], 9 * 3 * 0.25 / 0.75, places=4)

    def test_walks_need_the_bases_loaded(self) -> None:
        events = np.zeros((1, 9, 5))
        events[:, :, 0] = 0.3
        generator = np.random.default_rng(0)
        innings, scored = 60_000, 0
        for _ in range(innings):
            outs = walks = 0
            while outs < 3:
                if generator.random() < 0.3:
                    walks += 1
                else:
                    outs += 1
            scored += max(0, walks - 3)
        self.assertAlmostEqual(run_model.expected_runs(events)[0], 9 * scored / innings, delta=0.05)

    def test_advancement_rules(self) -> None:
        self.assertEqual(run_model.TRANSITIONS[1][2], (1, 1))  # single scores the man on second
        self.assertEqual(run_model.TRANSITIONS[2][1], (6, 0))  # double: first to third
        self.assertEqual(run_model.TRANSITIONS[0][7], (7, 1))  # bases-loaded walk
        self.assertEqual(run_model.TRANSITIONS[0][4], (5, 0))  # walk leaves a lone man on third

    def test_batting_order_matters(self) -> None:
        events = np.full((2, 9, 5), 0.02)
        events[0, :3, 1] = 0.4
        events[1, ::3, 1] = 0.4
        runs = run_model.expected_runs(events)
        self.assertGreater(runs[0], runs[1])


class MatchupAndSuiteTests(unittest.TestCase):
    def test_log5_of_league_average_is_the_hitter(self) -> None:
        league = np.array([0.1, 0.15, 0.05, 0.005, 0.03])
        hitter = league * 1.3
        np.testing.assert_allclose(matchup.log5(hitter, league, league), hitter)

    def test_shape_bins_mirror_by_hand(self) -> None:
        pitches = pd.DataFrame(
            {
                "release_speed": [96.0, 96.0, 80.0],
                "pfx_x": [-0.5, -0.5, 0.0],
                "p_throws": ["R", "L", "R"],
                "pitch_type": ["FF", "FF", "PO"],
            }
        )
        right, left, other = matchup.shape_bin(pitches)
        self.assertEqual(right - left, 1)
        self.assertEqual(other, -1)

    def test_every_suite_has_columns_and_a_matched_placebo(self) -> None:
        self.assertEqual(set(suites.BUNDLE_COLUMNS), set(suites.BUNDLE_SUITES))
        self.assertEqual(set(suites.BUNDLE_TABLES), set(suites.BUNDLE_SUITES))
        for suite in suites.BUNDLE_SUITES:
            self.assertEqual(len(suites.noise_names(suite)), len(suites.BUNDLE_COLUMNS[suite]))

    def test_noise_is_reproducible_and_aligned_by_game(self) -> None:
        table = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.Index([7, 3], name="game_pk"))
        one = suites.with_noise(table, "starter_talent_compact", 0)
        two = suites.with_noise(table.iloc[::-1], "starter_talent_compact", 0)
        pd.testing.assert_frame_equal(one, two)


def batter_games(days: list[str], players: list[int], **counts: list[int]) -> pd.DataFrame:
    """Counted batter lines of ten plate appearances, two singles and two strikeouts."""
    rows = len(days)
    ten = {"pa": 10, "singles": 2, "doubles": 0, "triples": 0, "hr": 0, "k": 2}
    zero = {"bb": 0, "ibb": 0, "hbp": 0, "no_woba": 0, "sac_fly": 0}
    values = {name: [value] * rows for name, value in (ten | zero).items()} | counts
    season = [int(day[:4]) for day in days]
    held = frame(days, player_id=players, season=season, counted=[True] * rows, **values)
    return base.with_woba(held)


class PreRegistrationFixTests(unittest.TestCase):
    def test_a_hitter_with_no_history_is_not_adjusted(self) -> None:
        # 2017 rates the pitchers and 2018 faces only the second, so 2018's adjusted and raw
        # leagues differ; a hitter with no history must still be exactly 0 in 2019
        days = ["2017-04-01", "2017-04-02", "2018-04-01", "2018-04-02", "2019-04-01"]
        batters = batter_games(days, [1, 2, 3, 4, 5], singles=[1, 4, 2, 2, 2])
        matchups = batters.assign(pitcher_id=np.array([7, 8, 8, 8, 8]))
        lineups = frame(["2019-05-01"], player_id=[99], season=[2019])
        self.assertEqual(hitter_talent.opponent_adjusted(batters, matchups, lineups)[0], 0.0)

    def test_isolated_power_is_per_at_bat(self) -> None:
        # one double in ten plate appearances, two of them not at-bats: 1/8, not 1/10
        history = batter_games(["2018-04-01", "2019-04-01"], [1, 1], doubles=[0, 1],
                               bb=[0, 1], sac_fly=[0, 1])  # fmt: skip
        lineups = frame(["2019-05-01"], player_id=[1], season=[2019])
        context = base.Context(pd.DataFrame(), pd.DataFrame(), lineups, pd.DataFrame(), 2019)
        value = lineup_use.variance_index(context, history)[0]
        k = rates.HITTER_PRIOR_PA
        strikeouts = base.shrunk(np.array([4.0]), np.array([20.0]), np.array([0.2]), k)[0] - 0.2
        power = base.shrunk(np.array([1.0]), np.array([18.0]), np.array([0.0]), k)[0]
        self.assertAlmostEqual(value, strikeouts + power)

    def test_a_row_with_no_observation_starts_no_clock(self) -> None:
        seen = observations(["2003-04-01", "2003-04-09"], [0.3, -0.1])
        unseen = observations(["2000-04-01"], [np.nan])
        states, settings = filters.kalman_states(pd.concat([unseen, seen], ignore_index=True))
        alone, expected = filters.kalman_states(seen)
        self.assertEqual(settings, expected)
        np.testing.assert_allclose(states["state"], alone["state"])

    def test_filter_settings_ignore_seasons_after_2015(self) -> None:
        generator = np.random.default_rng(0)
        days = [f"{season}-{month:02d}-01" for season in (2002, 2010) for month in range(4, 10)]
        early = observations(days, list(generator.normal(0.0, 0.2, len(days))))
        late = observations(["2019-04-01", "2019-05-01"], [5.0, -5.0])
        both = pd.concat([early, late], ignore_index=True)
        np.testing.assert_allclose(filters.kalman_states(both)[1], filters.kalman_states(early)[1])
        np.testing.assert_allclose(
            filters.score_driven_states(both)[1], filters.score_driven_states(early)[1]
        )


def observations(days: list[str], values: list[float]) -> pd.DataFrame:
    """One player's counted games with their league-relative values."""
    stamps = pd.to_datetime(days)
    return frame(days, player_id=[1] * len(days), start_time=list(stamps),
                 game_pk=list(range(len(days))), season=list(stamps.year),
                 counted=[True] * len(days), observed=values, size=[4.0] * len(days))  # fmt: skip


if __name__ == "__main__":
    unittest.main()
