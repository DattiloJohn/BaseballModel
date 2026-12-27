"""Tests for src/analysis/win_explainer.py on simulated games in an in-memory DuckDB.

The games come from tests/win_simulation.py, which plays them pitch by pitch, so every score
is the true result of the states the pitch rows show. No warehouse file is needed.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd

from src.analysis import win_explainer as we
from tests.win_simulation import (
    GAMES_PER_SEASON,
    SEASONS,
    STARTER_BATTERS,
    _play_game,
    bumped,
    number,
    simulate,
    warehouse,
)


class SimulatedGames(unittest.TestCase):
    """Loads the simulated seasons once for every test class that needs them."""

    pitches: pd.DataFrame
    games: pd.DataFrame
    boxscores: pd.DataFrame
    team_games: pd.DataFrame
    loaded_games: pd.DataFrame
    run_expectancy: pd.DataFrame
    event_values: pd.DataFrame
    pieces: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        cls.pitches, cls.games, cls.boxscores = simulate()
        connection = warehouse(cls.pitches, cls.games, cls.boxscores)
        try:
            cls.team_games = we.load_team_games(connection)
            cls.loaded_games = we.load_games(connection)
            cls.run_expectancy = connection.execute(we.run_expectancy_sql()).df()
            cls.event_values = connection.execute(we.event_value_sql()).df()
        finally:
            connection.close()
        cls.pieces = we.game_pieces(cls.team_games, cls.loaded_games)


class TestAccounting(SimulatedGames):
    def test_every_game_adds_up_to_its_margin(self) -> None:
        self.assertEqual(len(self.pieces), len(SEASONS) * GAMES_PER_SEASON)
        self.assertLess(we.check_identity(self.pieces), 1e-9)
        self.assertTrue((self.pieces[we.MARGIN] != 0).all())

    def test_a_changed_piece_is_refused(self) -> None:
        broken = bumped(self.pieces, "hit_sequencing", 0.01)
        with self.assertRaises(we.WinExplainerError):
            we.check_identity(broken)

    def test_runs_are_the_starting_expectancy_plus_every_piece(self) -> None:
        explained = self.team_games[
            ["start_expectancy", "running", "game_end", *we.PHASED_COLUMNS, "other", "sequencing"]
        ].sum(axis=1)
        self.assertLess(float((self.team_games["runs"] - explained).abs().max()), 1e-9)
        official = self.games.set_index("game_pk")
        home = self.team_games[self.team_games["half"] == "Bot"].set_index("game_pk")["runs"]
        self.assertTrue((home == official.loc[home.index, "home_score"]).all())

    def test_run_expectancy_has_the_usual_shape(self) -> None:
        season = self.run_expectancy[self.run_expectancy["season"] == SEASONS[0]]
        table = season.set_index(["outs", "bases"])["expected_runs"]
        self.assertGreater(table[(0, 0)], table[(1, 0)])
        self.assertGreater(table[(1, 0)], table[(2, 0)])
        self.assertGreater(table[(0, 7)], table[(0, 0)])  # bases loaded beats bases empty
        starts = self.team_games[self.team_games["season"] == SEASONS[0]]
        # nine half-innings from bases empty and none out, never fewer than eight
        self.assertGreaterEqual(float((starts["start_expectancy"] / table[(0, 0)]).min()), 7.99)

    def test_event_values_order_like_linear_weights(self) -> None:
        season = self.event_values[self.event_values["season"] == SEASONS[0]]
        values = season.set_index("outcome")["event_value"]
        self.assertLess(values["strikeout"], 0)
        self.assertLess(values["walk"], values["single"])
        self.assertLess(values["single"], values["double"])
        self.assertLess(values["double"], values["home_run"])
        self.assertIn("other", values.index)  # catcher's interference

    def test_sequencing_and_results_cancel_over_a_season(self) -> None:
        for season, rows in self.team_games.groupby("season"):
            with self.subTest(season=season):
                # event values are season means, and contact values are means of event values
                self.assertAlmostEqual(float(rows["sequencing"].sum()), 0.0, places=6)
                results = rows["results_starter"].sum() + rows["results_bullpen"].sum()
                self.assertAlmostEqual(float(results), 0.0, places=6)

    def test_batters_are_split_between_the_starter_and_the_bullpen(self) -> None:
        events = self.pitches[self.pitches["events"].notna()]
        counted = events.groupby(["game_pk", "inning_topbot"]).size()
        rows = self.team_games.set_index(["game_pk", "half"])
        batters = (rows["pa_starter"] + rows["pa_bullpen"]).to_numpy()
        np.testing.assert_array_equal(batters, counted.loc[list(rows.index)].to_numpy())
        self.assertTrue((rows["pa_starter"] <= STARTER_BATTERS).all())
        self.assertEqual(int(rows["pa_starter"].max()), STARTER_BATTERS)

    def test_only_a_walk_off_has_a_game_ending_play(self) -> None:
        rows = self.team_games.set_index(["game_pk", "half"])
        away = rows[rows.index.get_level_values("half") == "Top"]
        self.assertTrue((away["game_end"] == 0).all())
        official = self.games.set_index("game_pk")
        last_half = self.pitches.groupby("game_pk").tail(1).set_index("game_pk")["inning_topbot"]
        home_won = (
            official.loc[last_half.index, "home_score"]
            > official.loc[last_half.index, "away_score"]
        )
        walk_offs = last_half.index[(last_half == "Bot") & home_won]
        home = we.batting_side(rows, "Bot")
        self.assertGreater(len(walk_offs), 0)
        self.assertTrue((home.loc[~home.index.isin(walk_offs), "game_end"] == 0).all())

    def test_steals_are_running_not_sequencing(self) -> None:
        steals = self.pitches[self.pitches["events"].isna()]
        self.assertGreater(len(steals), 0)
        with_steal = set(zip(steals["game_pk"], steals["inning_topbot"], strict=True))
        rows = self.team_games.set_index(["game_pk", "half"])
        without = rows[[key not in with_steal for key in rows.index]]
        self.assertTrue((without["running"].abs() < 1e-12).all())
        stolen = rows[[key in with_steal for key in rows.index]]
        self.assertGreater(float(stolen["running"].abs().sum()), 0)

    def test_runs_missing_from_the_pitch_data_are_untracked(self) -> None:
        games = bumped(self.games, "home_score", 2).astype({"home_score": int})
        connection = warehouse(self.pitches, games, self.boxscores)
        try:
            pieces = we.load_pieces(connection)
        finally:
            connection.close()
        self.assertAlmostEqual(float(pieces["untracked"].iloc[0]), 2.0)
        self.assertEqual(int((pieces["untracked"].abs() > 1e-9).sum()), 1)

    def test_an_unknown_event_is_other_and_no_event_is_null(self) -> None:
        connection = duckdb.connect(":memory:")
        try:
            rows = connection.execute(
                f"SELECT events, {we.outcome_case_sql()} FROM (VALUES ('strikeout_double_play'), "
                "('field_error'), ('something_new'), (NULL), ('truncated_pa')) t(events)"
            ).fetchall()
        finally:
            connection.close()
        self.assertEqual(
            dict(rows),
            {
                "strikeout_double_play": "strikeout",
                "field_error": "reached",
                "something_new": "other",
                None: None,
                "truncated_pa": "running",
            },
        )


class TestLeagueCentring(SimulatedGames):
    def test_centred_pieces_and_the_leftover_rebuild_the_raw_ones(self) -> None:
        centred = we.centred_team_games(self.team_games)
        raw = self.team_games.set_index(["game_pk", "half"])
        columns = [*we.PHASED_COLUMNS, "other", "running"]
        rebuilt = centred[columns].sum(axis=1) + centred["leftover"]
        self.assertLess(float((rebuilt - raw[columns].sum(axis=1)).abs().max()), 1e-9)

    def test_the_league_is_zero_in_every_centred_column(self) -> None:
        centred = we.centred_team_games(self.team_games)
        totals = centred.groupby("season")[[*we.PHASED_COLUMNS, "other", "running"]].sum()
        self.assertLess(float(totals.abs().to_numpy().max()), 1e-8)

    def test_pieces_are_measured_against_the_league_rate_per_batter(self) -> None:
        # so a long start at the league's strikeout rate is worth nothing, however long
        rates = we.league_rates(self.team_games)
        centred = we.centred_team_games(self.team_games)
        raw = self.team_games.set_index(["game_pk", "half"])
        league = rates.loc[raw["season"], "strikeouts_starter"].to_numpy()
        expected = raw["strikeouts_starter"] - league * raw["pa_starter"]
        self.assertLess(float((centred["strikeouts_starter"] - expected).abs().max()), 1e-9)
        running = raw["running"] - rates.loc[raw["season"], "running"].to_numpy()
        self.assertLess(float((centred["running"] - running).abs().max()), 1e-9)


class TestExplanations(SimulatedGames):
    def test_the_winners_pieces_sum_to_the_winning_margin(self) -> None:
        winners = we.winner_perspective(self.pieces)
        margin = self.pieces[we.MARGIN].abs().astype(float)
        self.assertLess(float((winners.sum(axis=1) - margin.loc[winners.index]).abs().max()), 1e-9)

    def test_an_away_win_swaps_hitters_with_pitching(self) -> None:
        away_win = self.pieces[self.pieces[we.MARGIN] < 0].iloc[[0]]
        winner = we.winner_perspective(away_win).iloc[0]
        # the away hitters' strikeouts against the home starter are the home starter's, turned
        self.assertAlmostEqual(
            float(winner["hit_strikeouts_starter"]),
            -float(away_win["pit_strikeouts_starter"].iloc[0]),
        )
        self.assertAlmostEqual(
            float(winner["pit_contact_bullpen"]), -float(away_win["hit_contact_bullpen"].iloc[0])
        )
        self.assertAlmostEqual(
            float(winner["last_at_bat"]), -float(away_win["last_at_bat"].iloc[0])
        )

    def test_top_reasons_name_the_largest_pieces_and_keep_the_total(self) -> None:
        winner = we.winner_perspective(self.pieces).iloc[0].to_dict()
        reasons = we.top_reasons(winner, 4)
        self.assertEqual(len(reasons), 5)
        self.assertEqual(reasons[-1].name, we.EVERYTHING_ELSE)
        sizes = [abs(reason.runs) for reason in reasons[:4]]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        named = {reason.name for reason in reasons[:4]}
        unnamed = max(abs(runs) for name, runs in winner.items() if name not in named)
        self.assertGreaterEqual(sizes[-1], unnamed)
        self.assertAlmostEqual(sum(reason.runs for reason in reasons), sum(winner.values()))
        self.assertEqual(len(we.top_reasons(winner, len(we.PIECE_NAMES))), len(we.PIECE_NAMES))
        with self.assertRaises(ValueError):
            we.top_reasons(winner, 0)

    def test_importance_shares_sum_to_one(self) -> None:
        table = we.importance(self.pieces)
        self.assertEqual(list(table.index), list(we.PIECE_NAMES))
        self.assertAlmostEqual(float(table["variance_share"].sum()), 1.0, places=9)
        self.assertAlmostEqual(float(table["top_reason_share"].sum()), 1.0, places=9)
        self.assertAlmostEqual(number(table.loc["untracked", "variance_share"]), 0.0, places=9)

    def test_a_game_reads_as_text(self) -> None:
        game_pk = int(self.pieces.index[0])
        text = we.format_game(self.pieces, game_pk, 3)
        self.assertIn("won by", text)
        self.assertEqual(len(text.splitlines()), 5)
        with self.assertRaises(we.WinExplainerError):
            we.format_game(self.pieces, -1, 3)

    def test_every_piece_has_a_label_and_a_definition(self) -> None:
        self.assertEqual(len(we.PIECES), 24)
        self.assertEqual(len({piece.label for piece in we.PIECES}), 24)
        for piece in we.PIECES:
            self.assertGreater(len(piece.definition), 20)
        self.assertEqual(len(we.PLAY_PIECES), 22)


class TestHistories(SimulatedGames):
    def test_a_lagged_rate_is_the_previous_rows_only(self) -> None:
        frame = pd.DataFrame(
            {
                "team": ["a"] * 5 + ["b"] * 2,
                "value": [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0],
                "batters": [2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0],
            }
        )
        mean = we.lagged_rate(frame, ["team"], "value", None, window=2, minimum=2)
        np.testing.assert_allclose(mean.to_numpy(), [np.nan, np.nan, 1.5, 2.5, 3.5, np.nan, np.nan])
        rate = we.lagged_rate(frame, ["team"], "value", "batters", window=3, minimum=1)
        np.testing.assert_allclose(
            rate.to_numpy(), [np.nan, 0.5, 0.75, 1.0, 1.5, np.nan, 10.0], equal_nan=True
        )

    def test_a_games_own_result_never_enters_its_history(self) -> None:
        histories = we.history_features(self.team_games, self.loaded_games)
        self.assertEqual(histories.shape[1], 2 * len(we.history_columns()))
        target = int(self.loaded_games["game_pk"].iloc[200])
        last = int(self.loaded_games["game_pk"].iloc[-1])  # same season: league totals stay put
        changed = self.team_games.copy()
        for column in (*we.PHASED_COLUMNS, "sequencing", "running", "other"):
            changed.loc[changed["game_pk"] == target, column] += 5.0
            changed.loc[changed["game_pk"] == last, column] -= 5.0
        again = we.history_features(changed, self.loaded_games)
        own = (again.loc[target] - histories.loc[target]).abs().max()
        later = (again - histories).abs().max(axis=1).drop(index=target).max()
        self.assertLess(float(own), 1e-9)
        self.assertGreater(float(later), 0.01)

    def test_team_histories_restart_each_season(self) -> None:
        histories = we.history_features(self.team_games, self.loaded_games)
        first_games = self.loaded_games.groupby("season").head(6)["game_pk"]
        self.assertTrue(histories.loc[first_games, "home_off_sequencing"].isna().all())


class TestScreening(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        rows = 600
        self.seasons = pd.Series(np.repeat([2016, 2017, 2018], rows // 3))
        self.dates = pd.Series(
            pd.Timestamp("2016-06-01") + pd.to_timedelta(np.arange(rows) // 5, unit="D")
        )
        self.features = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["a", "b", "c"])
        self.features.loc[::17, "a"] = np.nan
        signal = self.features["a"].fillna(0) * 2 - self.features["b"]
        self.targets = pd.DataFrame(
            {"clear": signal + rng.normal(scale=0.1, size=rows), "noise": rng.normal(size=rows)}
        )

    def test_the_first_season_is_never_predicted(self) -> None:
        predictions, reference = we.walk_forward_ridge(self.features, self.targets, self.seasons)
        first = (self.seasons == 2016).to_numpy()
        self.assertTrue(predictions[first].isna().all().all())
        self.assertTrue(predictions[~first].notna().all().all())
        self.assertTrue(reference[~first].notna().all().all())
        scores = we.out_of_sample_r2(self.targets, predictions, reference)
        self.assertGreater(float(scores["clear"]), 0.9)
        self.assertLess(abs(float(scores["noise"])), 0.1)

    def test_a_single_target_is_predicted_like_one_of_several(self) -> None:
        together, _ = we.walk_forward_ridge(self.features, self.targets, self.seasons)
        alone, reference = we.walk_forward_ridge(
            self.features, self.targets[["clear"]], self.seasons
        )
        self.assertEqual(list(alone.columns), ["clear"])
        self.assertEqual(list(reference.columns), ["clear"])
        np.testing.assert_allclose(alone["clear"].to_numpy(), together["clear"].to_numpy())

    def test_later_seasons_never_reach_an_earlier_prediction(self) -> None:
        predictions, _ = we.walk_forward_ridge(self.features, self.targets, self.seasons)
        changed = self.targets.copy()
        changed.loc[self.seasons == 2018, "clear"] += 100.0
        again, _ = we.walk_forward_ridge(self.features, changed, self.seasons)
        earlier = (self.seasons == 2017).to_numpy()
        np.testing.assert_allclose(again[earlier].to_numpy(), predictions[earlier].to_numpy())

    def test_r2_is_one_for_a_perfect_prediction_and_zero_for_the_reference(self) -> None:
        reference = pd.DataFrame(0.0, index=self.targets.index, columns=self.targets.columns)
        perfect = we.out_of_sample_r2(self.targets, self.targets, reference)
        np.testing.assert_allclose(perfect.to_numpy(), 1.0)
        none = we.out_of_sample_r2(self.targets, reference, reference)
        np.testing.assert_allclose(none.to_numpy(), 0.0)

    def test_a_better_prediction_shows_as_a_gain_with_an_interval(self) -> None:
        predictions, reference = we.walk_forward_ridge(self.features, self.targets, self.seasons)
        gain = we.paired_gain(self.targets, reference, predictions, reference, self.dates)
        base = we.out_of_sample_r2(self.targets, predictions, reference)
        self.assertAlmostEqual(number(gain.loc["clear", "value"]), float(base["clear"]), places=9)
        self.assertGreater(number(gain.loc["clear", "ci_low"]), 0.8)
        self.assertLess(number(gain.loc["noise", "ci_low"]), 0.0)
        self.assertLessEqual(
            number(gain.loc["noise", "ci_low"]), number(gain.loc["noise", "value"])
        )
        again = we.paired_gain(self.targets, reference, predictions, reference, self.dates)
        pd.testing.assert_frame_equal(gain, again)

    def test_margin_shares_of_the_true_pieces_sum_to_one(self) -> None:
        pieces = pd.DataFrame({"x": self.targets["clear"], "y": self.targets["noise"]})
        margin = pieces.sum(axis=1)
        zero = pd.DataFrame(0.0, index=pieces.index, columns=pieces.columns)
        shares = we.margin_share(pieces, zero, margin, pd.Series(0.0, index=margin.index))
        self.assertAlmostEqual(float(shares.sum()), 1.0, places=9)
        gain = we.margin_share_gain(
            zero, pieces, margin, pd.Series(0.0, index=margin.index), self.dates
        )
        np.testing.assert_allclose(gain["value"].to_numpy(), shares.to_numpy())


class TestSurprise(SimulatedGames):
    def test_surprise_shares_sum_to_one(self) -> None:
        rng = np.random.default_rng(2)
        margin = self.pieces[we.MARGIN].astype(float)
        probability = pd.Series(
            1 / (1 + np.exp(-(0.2 * margin + rng.normal(size=len(margin))))), index=margin.index
        )
        table = we.surprise_shares(self.pieces, probability.iloc[:200])
        self.assertAlmostEqual(float(table["surprise_share"].sum()), 1.0, places=9)
        self.assertAlmostEqual(float(table["variance_share"].sum()), 1.0, places=9)

    def test_a_model_that_knows_nothing_leaves_everything_a_surprise(self) -> None:
        constant = pd.Series(0.5, index=self.pieces.index)
        table = we.surprise_shares(self.pieces, constant)
        np.testing.assert_allclose(
            table["surprise_share"].to_numpy(), table["variance_share"].to_numpy(), atol=1e-9
        )


class TestSimulatedGames(unittest.TestCase):
    def test_every_game_reaches_the_ninth_and_a_leading_home_team_does_not_bat(self) -> None:
        skipped = 0
        for seed in range(30):
            pitches: list[dict[str, object]] = []
            score = _play_game(np.random.default_rng(seed), pitches, {}, {"Top": 1, "Bot": 2})
            halves = {(row["inning"], row["inning_topbot"]) for row in pitches}
            self.assertIn((9, "Top"), halves)
            self.assertNotEqual(score["Top"], score["Bot"])
            skipped += (9, "Bot") not in halves
        self.assertGreater(skipped, 0)


if __name__ == "__main__":
    unittest.main()
