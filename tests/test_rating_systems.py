"""The Phase 2 rating systems: no look-ahead, and each filter against an independent answer."""

from __future__ import annotations

import math
import unittest
from typing import Any
from unittest import mock

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import ndtr

from src.features.team_strength import ELO, elo_ratings
from src.modeling import model_experiments as me
from src.modeling import rating_inputs as ri
from src.modeling import rating_systems as rs

TEAMS = 6
DAYS = 40
SEASONS = (2003, 2004, 2016)
SETTINGS: dict[str, Any] = {
    "pi": rs.PiSettings(learning_rate=0.05, catch_up=0.5, reversion=0.25),
    "gas": rs.GasSettings(update=0.03, reversion=0.25, dispersion=4.0),
    "dixon_coles": rs.DixonColesSettings(half_life_days=60.0, ridge=5.0),
    "early": ELO,
    "late": ELO,
    "starter_gas": rs.StarterSettings(update=0.05, reversion=0.33, points=50.0),
    "kalman": rs.KalmanSettings(drift=0.01, reversion=0.4, prior_variance=0.05),
    "bradley_terry": rs.BradleyTerrySettings(
        team_variance=0.05, pitcher_variance=0.05, drift=0.002
    ),
    "trueskill": rs.TrueSkillSettings(prior_sd=0.2, drift_sd=0.02, reversion=0.25),
}
RESULT_COLUMNS = (
    "home_score", "away_score", "home_early", "away_early", "home_late", "away_late",
    "home_sp_game_score", "away_sp_game_score", "home_sp_r", "away_sp_r", "home_sp_bf",
    "away_sp_bf",
)  # fmt: skip


def make_games(seed: int = 1) -> pd.DataFrame:
    """Every team once a day; some neutral, visitor's-park, shortened and uncounted games."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in SEASONS:
        for day in range(DAYS):
            order = rng.permutation(TEAMS)
            for slot in range(TEAMS // 2):
                home, away = int(order[2 * slot]), int(order[2 * slot + 1])
                early = rng.poisson([2.4 + 0.3 * home, 2.4 + 0.3 * away])
                late = rng.poisson(2.0, size=2)
                if early.sum() + late.sum() == 0 or early[0] + late[0] == early[1] + late[1]:
                    late[0] += 1
                rows.append(
                    {
                        "season": season,
                        "day": pd.Timestamp(f"{season}-05-01") + pd.Timedelta(days=day),
                        "home_team_id": home,
                        "away_team_id": away,
                        "home_early": float(early[0]),
                        "away_early": float(early[1]),
                        "home_late": float(late[0]),
                        "away_late": float(late[1]),
                        "home_score": float(early[0] + late[0]),
                        "away_score": float(early[1] + late[1]),
                    }
                )
    games = pd.DataFrame(rows)
    count = len(games)
    games["counted"] = rng.uniform(size=count) > 0.03
    games["home_edge"] = rng.choice([1.0, 0.0, -1.0], size=count, p=[0.94, 0.03, 0.03])
    games["innings_scale"] = rng.choice([1.0, math.sqrt(7 / 9)], size=count, p=[0.95, 0.05])
    games["late_played"] = True
    for side in ("home", "away"):
        pitcher = games[f"{side}_team_id"] * 10 + rng.integers(0, 4, count)
        games[f"{side}_sp_id"] = np.where(rng.uniform(size=count) > 0.02, pitcher, np.nan)
        games[f"{side}_sp_game_score"] = rng.normal(50, 15, count)
        games[f"{side}_sp_r"] = rng.poisson(2.5, count).astype(float)
        games[f"{side}_sp_bf"] = rng.integers(12, 30, count).astype(float)
    return games


def scrambled(games: pd.DataFrame, rows: NDArray[np.bool_]) -> pd.DataFrame:
    """``games`` with the results of ``rows`` replaced (home and away swapped, plus runs)."""
    changed = games.copy()
    for column in RESULT_COLUMNS:
        other = column.replace("home", "#").replace("away", "home").replace("#", "away")
        changed.loc[rows, column] = games.loc[rows, other] + 1.0
    return changed


def outputs(games: pd.DataFrame) -> dict[str, NDArray[np.float64]]:
    result = {name: system(games, SETTINGS[name]) for name, system in ri.SYSTEMS.items()}
    result["trueskill_spread"] = rs.trueskill(games, SETTINGS["trueskill"])[1]
    return result


class NoLookAhead(unittest.TestCase):
    def test_no_rating_sees_a_result_from_its_own_day_or_later(self) -> None:
        games = make_games()
        before = outputs(games)
        # 2004-05-06 starts a Dixon-Coles refit block (371 days after the first game); 05-15 does not
        for cutoff in (pd.Timestamp("2004-05-06"), pd.Timestamp("2004-05-15")):
            after = outputs(scrambled(games, (games["day"] >= cutoff).to_numpy()))
            upto = (games["day"] <= cutoff).to_numpy()
            for name, values in before.items():
                np.testing.assert_array_equal(values[upto], after[name][upto], err_msg=name)
                if name != "trueskill_spread":  # depends on who played, hardly on who won
                    self.assertFalse(np.allclose(values[~upto], after[name][~upto]), name)

    def test_an_uncounted_game_moves_nothing(self) -> None:
        games = make_games()
        uncounted = ~games["counted"].to_numpy()
        self.assertGreater(uncounted.sum(), 0)
        before, after = outputs(games), outputs(scrambled(games, uncounted))
        for name, values in before.items():
            np.testing.assert_array_equal(values, after[name], err_msg=name)

    def test_a_game_without_inning_scores_moves_no_segment_rating(self) -> None:
        games = make_games()
        missing = games["season"].eq(2004).to_numpy()
        blank = games.copy()
        for column in ("home_early", "away_early", "home_late", "away_late"):
            blank.loc[missing, column] = np.nan
        blank.loc[missing, "late_played"] = False
        for segment in ("early", "late"):
            rating = rs.segment_elo(blank, segment, ELO)
            self.assertTrue(np.isfinite(rating).all(), segment)
            uncounted = games.assign(counted=games["counted"] & ~missing)
            np.testing.assert_array_equal(rating, rs.segment_elo(uncounted, segment, ELO))

    def test_a_better_home_side_is_rated_higher(self) -> None:
        games = make_games()  # team k scores 0.3 k more runs in its home games
        last = games["season"].eq(SEASONS[-1]).to_numpy()
        strength = games["home_team_id"] - games["away_team_id"]
        for name, values in outputs(games).items():
            if name in ("late", "trueskill_spread", "starter_gas", "gas"):
                continue
            correlation = np.corrcoef(values[last], strength[last])[0, 1]
            self.assertGreater(correlation, 0.25, name)


class Filters(unittest.TestCase):
    def test_the_engine_copy_reproduces_elo(self) -> None:
        games = make_games()
        probability = elo_ratings(games)["elo_prob_home"].to_numpy()
        copy = rs.elo_with_starters(games, rs.GameScoreStarters())
        np.testing.assert_allclose(1 / (1 + np.exp(-copy)), probability, rtol=1e-13)

    def test_pi_ratings_first_update_by_hand(self) -> None:
        games = make_games().iloc[[0, 0]].copy()
        games["home_edge"] = 1.0
        games["counted"] = True
        games["home_score"], games["away_score"] = 7.0, 2.0
        out = rs.pi_ratings(games, rs.PiSettings(learning_rate=0.1, catch_up=0.5, reversion=0.0))
        step = 0.1 * 3 * math.log10(1 + 5)
        self.assertEqual(out[0], 0.0)
        self.assertAlmostEqual(out[1], 2 * (10 ** (step / 3) - 1), places=12)

    def one_matchup(self, days: int) -> pd.DataFrame:
        """Team 0 beats team 1 by 7-2 at home on each of ``days`` days of one season."""
        games = make_games().iloc[[0] * days].copy()
        games["home_team_id"], games["away_team_id"] = 0, 1
        games["day"] = pd.date_range("2003-05-01", periods=days)
        games["home_score"], games["away_score"] = 7.0, 2.0
        games["home_edge"], games["innings_scale"], games["counted"] = 1.0, 1.0, True
        return games

    def test_pi_ratings_at_a_neutral_site_move_both_ratings_alike(self) -> None:
        games = self.one_matchup(2)
        games["home_edge"] = [0.0, 1.0]
        out = rs.pi_ratings(games, rs.PiSettings(learning_rate=0.1, catch_up=0.5, reversion=0.0))
        step = 0.1 * 3 * math.log10(1 + 5) * (0.5 + 0.5 * 0.5)
        self.assertAlmostEqual(out[1], 2 * (10 ** (step / 3) - 1), places=12)

    def test_gas_ratings_over_three_days_by_hand(self) -> None:
        update, level, home = 0.02, math.log(rs.RUNS_PER_TEAM), 0.02
        attack, defence = [0.0, 0.0], [0.0, 0.0]
        expected = []
        for _ in range(3):
            home_log = level + attack[0] - defence[1] + home
            away_log = level + attack[1] - defence[0]
            expected.append(home_log - away_log)
            scores = (7 - math.exp(home_log), 2 - math.exp(away_log))  # Poisson scores
            attack[0] += update * scores[0]
            defence[1] -= update * scores[0]
            attack[1] += update * scores[1]
            defence[0] -= update * scores[1]
            level += rs.LEAGUE_GAIN * sum(scores)  # felt from the next day
            home += rs.LEAGUE_GAIN * scores[0]
        settings = rs.GasSettings(update=update, reversion=0.0, dispersion=None)
        np.testing.assert_allclose(rs.gas_ratings(self.one_matchup(3), settings), expected)

    def test_model_averaging_forgets_old_evidence(self) -> None:
        probabilities = np.array([[0.9, 0.5], [0.5, 0.9], [0.8, 0.2]])
        outcomes = np.array([1.0, 1.0, 1.0])
        days = np.array(["2017-06-01", "2017-06-02", "2017-06-03"], "datetime64[D]")
        out = rs.model_averaging(probabilities, outcomes, days, 0.5)
        weights = np.array([0.9**0.5 * 0.5, 0.5**0.5 * 0.9])  # day 1 counts half by day 3
        self.assertAlmostEqual(out[2], float(probabilities[2] @ weights / weights.sum()))

    def test_kalman_matches_the_exact_gaussian_posterior(self) -> None:
        games = make_games()
        games = games[games["season"] == SEASONS[0]].iloc[:60].copy()
        games["counted"] = True
        settings = rs.KalmanSettings(drift=0.0, reversion=0.0, prior_variance=0.05)
        out = rs.kalman_margin(games, settings)
        design = np.zeros((len(games), TEAMS))
        rows = np.arange(len(games))
        design[rows, games["home_team_id"]] = 1.0
        design[rows, games["away_team_id"]] = -1.0
        home = rs.KALMAN_HOME * games["home_edge"].to_numpy()
        margin = (games["home_score"] - games["away_score"]).to_numpy() / rs.MARGIN_SD
        past, x = design[:-3], design[-3]  # three games a day: the last day is unseen
        precision = np.eye(TEAMS) / 0.05 + past.T @ past
        covariance = np.linalg.inv(precision)
        mean = covariance @ past.T @ (margin[:-3] - home[:-3])
        expected = (x @ mean + home[-3]) / math.sqrt(x @ covariance @ x + 1)
        self.assertAlmostEqual(out[-3], expected, places=10)

    def test_trueskill_first_update_matches_numerical_integration(self) -> None:
        games = make_games().iloc[[0, 0]].copy()
        games["home_edge"], games["counted"] = 0.0, True
        games["home_score"], games["away_score"] = 5.0, 1.0
        settings = rs.TrueSkillSettings(prior_sd=0.4, drift_sd=0.0, reversion=0.0)
        gap, spread = rs.trueskill(games, settings)
        grid = np.linspace(-3.0, 3.0, 1201)
        winner, loser = np.meshgrid(grid, grid, indexing="ij")
        density = np.exp(-(winner**2 + loser**2) / (2 * 0.16)) * ndtr(
            (winner - loser) / math.sqrt(2)
        )
        density /= density.sum()
        difference = float((density * (winner - loser)).sum())
        variance = float((density * winner**2).sum() - (density * winner).sum() ** 2)
        self.assertAlmostEqual(spread[1], math.sqrt(2 + 2 * variance), places=6)
        self.assertAlmostEqual(gap[1] * spread[1], difference, places=6)

    def test_the_poisson_fit_matches_a_general_optimiser(self) -> None:
        games = make_games().iloc[:120]
        teams = np.arange(TEAMS)
        design = rs._poisson_design(games, teams)
        dense = design.toarray()
        rng = np.random.default_rng(0)
        runs = games[["home_score", "away_score"]].to_numpy().ravel()
        weights = rng.uniform(0.2, 1.0, len(runs))
        exposure = np.repeat(games["innings_scale"].to_numpy() ** 2, 2)
        penalty = np.r_[0.0, 0.0, np.full(2 * TEAMS, 5.0)]
        fitted = rs._fit_poisson(design, runs, weights, exposure, penalty, np.zeros(2 + 2 * TEAMS))

        def objective(beta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            mean = exposure * np.exp(dense @ beta)
            value = weights @ (mean - runs * (dense @ beta)) + 0.5 * penalty @ beta**2
            return float(value), dense.T @ (weights * (mean - runs)) + penalty * beta

        best = minimize(objective, np.zeros(2 + 2 * TEAMS), jac=True, method="BFGS", tol=1e-10)
        np.testing.assert_allclose(fitted, best.x, atol=1e-5)
        first = dense[0]
        self.assertEqual((first[0], first[1], first.sum()), (1.0, games["home_edge"].iloc[0],
                         games["home_edge"].iloc[0] + 1.0))  # fmt: skip

    def test_model_averaging_without_forgetting_is_bayesian_averaging(self) -> None:
        probabilities = np.array([[0.9, 0.5], [0.2, 0.5], [0.7, 0.4], [0.6, 0.6]])
        outcomes = np.array([1.0, 0.0, np.nan, 1.0])
        days = np.array(["2017-06-01"] * 2 + ["2017-06-02"] * 2, "datetime64[D]")
        out = rs.model_averaging(probabilities, outcomes, days, 1.0)
        np.testing.assert_allclose(out[:2], probabilities[:2].mean(axis=1))
        likelihood = np.array([0.9 * 0.8, 0.5 * 0.5])
        np.testing.assert_allclose(out[2:], probabilities[2:] @ (likelihood / likelihood.sum()))


class Signs(unittest.TestCase):
    """Direction and size of the terms a correlation test would not notice."""

    def two_games(self) -> pd.DataFrame:
        """Team 0 (pitcher 1) beats team 1 (pitcher 11) 7-2 at home on two days."""
        games = make_games().iloc[[0, 0]].copy()
        games["home_team_id"], games["away_team_id"] = 0, 1
        games["home_sp_id"], games["away_sp_id"] = 1.0, 11.0
        games["day"] = pd.date_range("2003-05-01", periods=2)
        games["home_score"], games["away_score"] = 7.0, 2.0
        games["home_edge"], games["innings_scale"], games["counted"] = 1.0, 1.0, True
        return games

    def test_elo_minus_the_starter_shift_is_the_team_only_rating(self) -> None:
        games = make_games()
        games["home_sp_game_score"] += 20.0  # home starters clearly better
        elo, shift = ri.elo_and_shift(games)
        parts = elo_ratings(games)
        team_only = (
            games["innings_scale"]
            * (parts["home_elo_pre"] + games["home_edge"] * ELO.home_advantage
               - parts["away_elo_pre"])
            * math.log(10) / 400
        )  # fmt: skip
        np.testing.assert_allclose(elo - shift, team_only, atol=1e-12)
        self.assertGreater(float(shift[-30:].mean()), 0.0)

    def test_bradley_terry_second_game_by_hand(self) -> None:
        settings = rs.BradleyTerrySettings(
            team_variance=0.04, pitcher_variance=0.09, drift=0.01, reversion=0.0
        )
        games = self.two_games()
        # the rematch swaps the parks, so a wrong away-side sign no longer cancels out
        games["home_team_id"], games["away_team_id"] = np.array([0, 1]), np.array([1, 0])
        games["home_sp_id"], games["away_sp_id"] = np.array([1.0, 11.0]), np.array([11.0, 1.0])
        out = rs.bradley_terry(games, settings)
        priors = [0.04, 0.04, 0.09, 0.09]
        signs = [1.0, -1.0, 1.0, -1.0]
        spread = sum(priors)
        first = rs.BT_HOME / math.sqrt(1 + math.pi * spread / 8)
        probability = 1 / (1 + math.exp(-rs.BT_HOME))
        information = probability * (1 - probability)
        scale = 1 + spread * information
        means = [s * v * (1 - probability) / scale for s, v in zip(signs, priors, strict=True)]
        after = [v - v**2 * information / scale + 0.01 * v for v in priors]
        # now the loser is at home: the earlier strengths count the other way round
        logit = rs.BT_HOME - sum(s * m for s, m in zip(signs, means, strict=True))
        second = logit / math.sqrt(1 + math.pi * sum(after) / 8)
        np.testing.assert_allclose(out, [first, second], rtol=1e-12)
        self.assertLess(second, first)

    def test_a_starter_who_allows_fewer_runs_helps_his_team(self) -> None:
        settings = rs.StarterSettings(update=0.05, reversion=0.0, points=100.0)
        for runs, sign in ((0.0, 1.0), (10.0, -1.0)):
            starters = rs.ScoreDrivenStarters(settings)
            starters.new_day()
            starters.update(0, 1.0, (50.0, runs, 25.0))
            expected = 25.0 * rs.RUNS_PER_BATTER
            change = 0.05 * (runs - expected) / (1 + expected / rs.STARTER_DISPERSION)
            self.assertAlmostEqual(starters.pitchers[1], change)
            adjustment = starters.adjustment(0, 1.0)
            self.assertAlmostEqual(adjustment, 100.0 * (0.05 * change - change))
            self.assertGreater(sign * adjustment, 0.0)

    def test_trueskill_home_term_and_drift(self) -> None:
        games = self.two_games()
        still = rs.TrueSkillSettings(prior_sd=0.3, drift_sd=0.0, reversion=0.0)
        moving = rs.TrueSkillSettings(prior_sd=0.3, drift_sd=0.1, reversion=0.0)
        gap, spread = rs.trueskill(games, still)
        self.assertAlmostEqual(gap[0], rs.TRUESKILL_HOME / math.sqrt(2 + 2 * 0.09))
        self.assertGreater(gap[1], gap[0])
        drifted = rs.trueskill(games, moving)[1]
        self.assertAlmostEqual(drifted[1] ** 2, spread[1] ** 2 + 2 * 0.1**2)


class Data(unittest.TestCase):
    def connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        connection.execute("CREATE SCHEMA silver")
        plays = pd.DataFrame(
            {
                "game_pk": [5, 5, 5, 5, 7],
                "pitcher_id": [1, 1, 11, 1, 1],
                "inning": [1, 5, 5, 6, 5],
                "home_score": [1, 3, 3, 4, 2],
                "away_score": [0, 2, 2, 6, 0],
                "is_complete": [True, True, True, False, True],
            }
        )
        box = pd.DataFrame({"game_pk": [5], "homeSP_R": [2], "awaySP_R": [3]})
        for table, frame in (("bronze.mlb_pbp_plays", plays), ("silver.game_boxscore", box)):
            connection.register("frame", frame)
            connection.execute(f"CREATE TABLE {table} AS SELECT * FROM frame")
        return connection

    def elo_games(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "game_pk": [None, 5, 7, 6],
                "season": [2020, 2021, 2021, 2025],
                "start_time": pd.to_datetime(
                    ["2020-08-01 13:00", "2021-04-01 19:00", "2021-04-02 19:00", "2025-04-01 19:00"]
                ),
                "home_score": [1.0, 4.0, 2.0, 1.0],
                "away_score": [0.0, 6.0, 0.0, 0.0],
                "home_sp_id": [np.nan, 1.0, 1.0, 1.0],
                "away_sp_id": [np.nan, 11.0, 11.0, 11.0],
            }
        )  # fmt: skip

    def test_inning_scores_and_batters_join_to_the_right_side(self) -> None:
        with mock.patch.object(ri, "load_games", lambda _: self.elo_games()):
            games = ri.load_rating_games(self.connection(), 2024)
        self.assertEqual(games["season"].tolist(), [2020, 2021, 2021])  # 2025 is cut
        played = games.iloc[1]
        self.assertEqual((played.home_early, played.away_early), (3, 2))
        self.assertEqual((played.home_late, played.away_late), (1, 4))
        self.assertEqual((played.home_sp_bf, played.away_sp_bf), (2, 1))  # complete plays only
        self.assertEqual((played.home_sp_r, played.away_sp_r), (2, 3))
        self.assertTrue(played.late_played)
        self.assertFalse(games.iloc[2].late_played)  # ended after five innings
        self.assertEqual(played.day, pd.Timestamp("2021-04-01"))
        self.assertTrue(np.isnan(games.iloc[0].home_early))


class Inputs(unittest.TestCase):
    def test_calibration_reads_only_the_tuning_seasons(self) -> None:
        games = make_games()
        raw = rs.kalman_margin(games, SETTINGS["kalman"])
        later = games["season"].eq(2016).to_numpy()
        np.testing.assert_array_equal(
            ri.calibrate(raw, games), ri.calibrate(raw, scrambled(games, later))
        )
        earlier = games["season"].eq(2003).to_numpy()
        self.assertFalse(
            np.allclose(ri.calibrate(raw, games), ri.calibrate(raw, scrambled(games, earlier)))
        )


class Catalog(unittest.TestCase):
    def data(self) -> me.ExperimentData:
        features = pd.DataFrame({"elo_logit": [0.1, 0.2], "other": [1.0, 2.0]})
        ids = pd.Series([11, 12])
        dates = pd.Series(pd.to_datetime(["2017-06-01", "2017-06-02"]))
        return me.ExperimentData(features, ids * 0, ids * 0, dates, ids)

    def test_ratings_join_on_game_id_and_can_replace_elo(self) -> None:
        table = pd.DataFrame({"pi": [0.5, 0.7], "starter_shift": [0.01, 0.02]}, index=[12, 11])
        inputs = {"rating_logit": ("pi", "starter_shift")}
        replaced = me.with_ratings(self.data(), table, inputs, replace_elo=True)
        self.assertEqual(list(replaced.features.columns), ["other", "rating_logit"])
        np.testing.assert_allclose(replaced.features["rating_logit"], [0.72, 0.51])
        beside = me.with_ratings(self.data(), table, {"pi": ("pi",)}, replace_elo=False)
        self.assertEqual(list(beside.features.columns), ["elo_logit", "other", "pi"])
        np.testing.assert_allclose(beside.features["pi"], [0.7, 0.5])

    def test_a_game_without_a_rating_is_refused(self) -> None:
        table = pd.DataFrame({"pi": [0.5], "starter_shift": [0.0]}, index=[11])
        with self.assertRaisesRegex(ValueError, "no rating"):
            me.with_ratings(self.data(), table, {"x": ("pi", "starter_shift")}, replace_elo=False)

    def test_every_rating_suite_asks_only_for_columns_the_table_has(self) -> None:
        columns = {"elo", "starter_shift", "trueskill_spread", "dma_1", "dma_2", *ri.SYSTEMS}
        for suite in me.RATING_SUITES:
            for variant in me.RATING_VARIANTS[suite]:
                wanted = {column for parts in variant.inputs.values() for column in parts}
                self.assertLessEqual(wanted, columns, variant.name)
            entries = me.experiment_catalog(suite)
            names = [entry.spec.name for entry in entries]
            self.assertEqual(len(names), len(set(names)), suite)
            self.assertIn("baseline", entries[0].spec.description)
            self.assertIsNone(entries[0].predictions)
            self.assertTrue(1 <= len(entries) - 1 <= 3, suite)
            for entry in entries[1:]:
                self.assertIsNotNone(entry.predictions, entry.spec.name)


if __name__ == "__main__":
    unittest.main()
