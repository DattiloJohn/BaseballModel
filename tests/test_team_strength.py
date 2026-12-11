"""Tests for src/features/team_strength.py: Game Score, the Marcel prior, the blend and Elo.

Synthetic schedules only — no warehouse file.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd

from src.features import team_strength as ts

HOME_EDGE = 1 / (1 + 10 ** (-ts.ELO.home_advantage / 400))
PLAIN = ts.EloSettings(margin_of_victory=False)
"""Elo without the margin-of-victory multiplier, for exact update arithmetic."""


def _games(rows: list[tuple[int, int, int, int, int]], starters: bool = False) -> pd.DataFrame:
    """Games from (season, home_team, away_team, home_score, away_score), in order."""
    frame = pd.DataFrame(
        rows, columns=["season", "home_team_id", "away_team_id", "home_score", "away_score"]
    )
    frame["game_pk"] = np.arange(1, len(frame) + 1)
    frame["start_time"] = pd.to_datetime("2016-04-01") + pd.to_timedelta(
        np.arange(len(frame)), unit="D"
    )
    for side in ("home", "away"):
        frame[f"{side}_sp_id"] = frame[f"{side}_team_id"] * 100 if starters else np.nan
        frame[f"{side}_sp_game_score"] = 50.0 if starters else np.nan
    frame["counted"] = True
    return frame[list(ts.GAME_COLUMNS)]


def _season_of(
    season: int, n_games: int, home_runs: int, away_runs: int
) -> list[tuple[int, int, int, int, int]]:
    return [(season, 1, 2, home_runs, away_runs)] * n_games


def _at(frame: pd.DataFrame, row: int, column: str) -> float:
    return float(frame[column].to_numpy(dtype=float)[row])


class TestGameScore(unittest.TestCase):
    def test_known_line(self) -> None:
        # 6 IP (18 outs), 7 K, 2 BB, 5 H, 2 R, 1 HR -> 40 + 36 + 7 - 4 - 10 - 6 - 6
        score = ts.game_score_v2(
            pd.Series([18.0]), pd.Series([7.0]), pd.Series([2.0]),
            pd.Series([5.0]), pd.Series([2.0]), pd.Series([1.0]),
        )  # fmt: skip
        self.assertEqual(float(score.iloc[0]), 57.0)


class TestMarcelPrior(unittest.TestCase):
    def setUp(self) -> None:
        self.games = _games(
            _season_of(2015, 10, 5, 3) + _season_of(2016, 10, 2, 3) + _season_of(2017, 10, 4, 4)
        )
        self.totals = ts.season_totals(ts.team_game_rows(self.games))

    def _prior(self, season: int, team: int, settings: ts.MarcelPriorSettings = ts.MARCEL) -> float:
        priors = ts.marcel_prior(self.totals, settings)
        row = priors[(priors["season"] == season) & (priors["team_id"] == team)]
        return float(row["prior_rd_pg"].iloc[0])

    def test_first_season_prior_is_league_average(self) -> None:
        self.assertEqual(self._prior(2015, 1), 0.0)

    def test_weights_and_regression(self) -> None:
        settings = ts.MarcelPriorSettings(regression_games=100.0)
        # team 1: 2016 RD -10 in 10 games (weight 5), 2015 RD +20 in 10 games (weight 4)
        expected = (5 * -10 + 4 * 20) / (5 * 10 + 4 * 10 + 100.0)
        self.assertAlmostEqual(self._prior(2017, 1, settings), expected)
        self.assertAlmostEqual(self._prior(2017, 2, settings), -expected)

    def test_a_season_never_informs_its_own_prior(self) -> None:
        flipped = _games(
            _season_of(2015, 10, 5, 3) + _season_of(2016, 10, 2, 3) + _season_of(2017, 10, 0, 9)
        )
        priors = ts.marcel_prior(ts.season_totals(ts.team_game_rows(flipped)))
        row = priors[(priors["season"] == 2017) & (priors["team_id"] == 1)]
        self.assertAlmostEqual(float(row["prior_rd_pg"].iloc[0]), self._prior(2017, 1))


class TestBlendedStrength(unittest.TestCase):
    def setUp(self) -> None:
        self.games = _games(
            [
                *_season_of(2015, 10, 5, 3),
                (2016, 1, 2, 6, 1),
                (2016, 1, 2, 1, 3),
                (2016, 1, 2, 2, 2),
            ]
        )
        self.settings = ts.MarcelPriorSettings(regression_games=100.0, blend_games=10.0)
        team_games = ts.team_game_rows(self.games)
        priors = ts.marcel_prior(ts.season_totals(team_games), self.settings)
        strength = ts.blended_strength(team_games, priors, self.settings)
        self.team1 = strength[
            (strength["team_id"] == 1) & (strength["season"] == 2016)
        ].reset_index(drop=True)

    def test_first_game_carries_the_prior(self) -> None:
        self.assertAlmostEqual(
            _at(self.team1, 0, "strength_rd_pg"), _at(self.team1, 0, "prior_rd_pg")
        )

    def test_blend_uses_only_earlier_games(self) -> None:
        prior = float(self.team1["prior_rd_pg"].to_numpy(dtype=float)[0])
        # before game 3 the team is +5 then -2 = +3 over 2 games
        self.assertAlmostEqual(_at(self.team1, 2, "strength_rd_pg"), (prior * 10 + 3) / 12)

    def test_own_result_does_not_move_own_value(self) -> None:
        changed = self.games.copy()
        changed.loc[len(changed) - 1, "home_score"] = 20
        frame = ts.team_strength_frame(changed, self.settings)
        original = ts.team_strength_frame(self.games, self.settings)
        self.assertAlmostEqual(
            frame["home_strength_rd_pg"].iloc[-1], original["home_strength_rd_pg"].iloc[-1]
        )


class TestElo(unittest.TestCase):
    def test_first_game_probability_is_the_home_edge(self) -> None:
        elo = ts.elo_ratings(_games([(2016, 1, 2, 3, 1)]))
        self.assertAlmostEqual(float(elo["elo_prob_home"].iloc[0]), HOME_EDGE)
        self.assertEqual(float(elo["home_elo_pre"].iloc[0]), ts.ELO.mean_rating)

    def test_updates_are_zero_sum(self) -> None:
        for settings in (PLAIN, ts.ELO):
            elo = ts.elo_ratings(_games([(2016, 1, 2, 3, 1), (2016, 1, 2, 0, 1)]), settings)
            home_gain = float(elo["home_elo_pre"].iloc[1] - elo["home_elo_pre"].iloc[0])
            away_gain = float(elo["away_elo_pre"].iloc[1] - elo["away_elo_pre"].iloc[0])
            self.assertAlmostEqual(home_gain, -away_gain)
        plain = ts.elo_ratings(_games([(2016, 1, 2, 3, 1), (2016, 1, 2, 0, 1)]), PLAIN)
        plain_gain = float(plain["home_elo_pre"].iloc[1] - plain["home_elo_pre"].iloc[0])
        self.assertAlmostEqual(plain_gain, PLAIN.k_factor * (1 - HOME_EDGE))

    def test_pre_game_values_ignore_the_game_itself(self) -> None:
        games = _games([(2016, 1, 2, 3, 1), (2016, 1, 2, 3, 1)])
        flipped = games.copy()
        flipped.loc[0, ["home_score", "away_score"]] = [1, 3]
        original, changed = ts.elo_ratings(games), ts.elo_ratings(flipped)
        self.assertEqual(
            float(original["elo_prob_home"].iloc[0]), float(changed["elo_prob_home"].iloc[0])
        )
        self.assertGreater(
            float(original["elo_prob_home"].iloc[1]), float(changed["elo_prob_home"].iloc[1])
        )

    def test_a_game_finished_later_updates_nothing(self) -> None:
        games = _games([(2016, 1, 2, 9, 0), (2016, 1, 2, 3, 1)], starters=True)
        late = games.assign(counted=pd.Series([False, True], index=games.index))
        elo, late_elo = ts.elo_ratings(games), ts.elo_ratings(late)
        # it still gets its pre-game values
        self.assertEqual(
            float(late_elo["elo_prob_home"].iloc[0]), float(elo["elo_prob_home"].iloc[0])
        )
        # but the next game sees no rating change from it
        self.assertEqual(float(late_elo["home_elo_pre"].iloc[1]), ts.ELO.mean_rating)
        strength = ts.blended_strength(
            ts.team_game_rows(late), ts.marcel_prior(ts.season_totals(ts.team_game_rows(late)))
        )
        second_home = strength[(strength["game_index"] == 1) & strength["is_home"]].iloc[0]
        self.assertEqual(int(second_home["games_so_far"]), 0)
        self.assertEqual(int(ts.season_totals(ts.team_game_rows(late))["games"].iloc[0]), 1)

    def test_ratings_revert_between_seasons(self) -> None:
        games = _games([(2016, 1, 2, 3, 1), (2017, 1, 2, 3, 1)])
        elo = ts.elo_ratings(games, PLAIN)
        gain = PLAIN.k_factor * (1 - HOME_EDGE)
        self.assertAlmostEqual(
            float(elo["home_elo_pre"].iloc[1]),
            ts.ELO.mean_rating + gain * (1 - ts.ELO.season_reversion),
        )

    def test_a_starter_better_than_his_staff_raises_his_team(self) -> None:
        games = _games([(2016, 1, 2, 3, 1), (2016, 1, 2, 3, 1)], starters=True)
        games.loc[0, "home_sp_game_score"] = 80.0
        elo = ts.elo_ratings(games)
        self.assertEqual(float(elo["home_sp_adj"].iloc[0]), 0.0)
        self.assertAlmostEqual(float(elo["home_sp_adj"].iloc[1]), 0.0)
        games.loc[1, "home_sp_id"] = 999
        elo = ts.elo_ratings(games)
        # the new starter is at the league default while the staff average rose
        self.assertLess(float(elo["home_sp_adj"].iloc[1]), 0.0)


class TestMarginOfVictory(unittest.TestCase):
    def _home_gain(self, home_runs: int, away_runs: int) -> float:
        elo = ts.elo_ratings(_games([(2016, 1, 2, home_runs, away_runs), (2016, 1, 2, 0, 1)]))
        return float(elo["home_elo_pre"].iloc[1] - elo["home_elo_pre"].iloc[0])

    def test_a_blowout_moves_ratings_more_than_a_one_run_win(self) -> None:
        self.assertGreater(self._home_gain(10, 0), self._home_gain(2, 1))

    def test_multiplier_formula(self) -> None:
        gap = ts.ELO.home_advantage
        expected = ts.ELO.k_factor * np.log(3) * 2.2 / (gap * 0.001 + 2.2) * (1 - HOME_EDGE)
        self.assertAlmostEqual(self._home_gain(3, 1), expected)

    def test_favourites_are_damped_and_upsets_are_not(self) -> None:
        self.assertLess(ts._margin_multiplier(3, 100.0), ts._margin_multiplier(3, 0.0))
        self.assertGreater(ts._margin_multiplier(3, -100.0), ts._margin_multiplier(3, 0.0))


class TestVenueAndInnings(unittest.TestCase):
    def _first_probability(self, home_edge: float, innings_scale: float = 1.0) -> float:
        games = _games([(2016, 1, 2, 3, 1)])
        games["home_edge"] = home_edge
        games["innings_scale"] = innings_scale
        return _at(ts.elo_ratings(games), 0, "elo_prob_home")

    def test_missing_columns_keep_the_full_home_edge(self) -> None:
        self.assertAlmostEqual(self._first_probability(1.0), HOME_EDGE)

    def test_neutral_site_has_no_home_edge(self) -> None:
        self.assertAlmostEqual(self._first_probability(0.0), 0.5)

    def test_visitors_park_gives_the_edge_to_the_away_team(self) -> None:
        self.assertAlmostEqual(self._first_probability(-1.0), 1 - HOME_EDGE)

    def test_seven_innings_shrink_the_gap(self) -> None:
        scale = float(np.sqrt(7 / 9))
        expected = 1 / (1 + 10 ** (-scale * ts.ELO.home_advantage / 400))
        self.assertAlmostEqual(self._first_probability(1.0, scale), expected)

    def test_home_edges_from_the_schedule(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        # team 1 plays 10 home games at venue 10, team 2 10 at venue 20; then one game each
        # at venue 10 (home park), venue 20 (the visitor's park) and venue 99 (neutral)
        rows = [(pk, 2019, 1, 2, 10, 9) for pk in range(1, 11)]
        rows += [(pk, 2019, 2, 1, 20, 9) for pk in range(11, 21)]
        rows += [(21, 2019, 1, 2, 10, 7), (22, 2019, 1, 2, 20, 9), (23, 2019, 1, 2, 99, 9)]
        connection.execute(
            "CREATE TABLE bronze.mlb_schedule_info (game_pk INTEGER, season INTEGER, "
            "home_team_id INTEGER, away_team_id INTEGER, venue_id INTEGER, "
            "scheduled_innings INTEGER)"
        )
        connection.executemany(
            "INSERT INTO bronze.mlb_schedule_info VALUES (?, ?, ?, ?, ?, ?)", rows
        )
        edges = ts.venue_home_edges(connection).set_index("game_pk")
        self.assertEqual(edges.loc[21, "home_edge"], 1.0)
        self.assertEqual(edges.loc[21, "scheduled_innings"], 7)
        self.assertEqual(edges.loc[22, "home_edge"], -1.0)
        self.assertEqual(edges.loc[23, "home_edge"], 0.0)


if __name__ == "__main__":
    unittest.main()
