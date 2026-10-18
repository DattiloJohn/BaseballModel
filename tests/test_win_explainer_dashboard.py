"""Tests for dashboards/build_win_explainer_dashboard.py on simulated games.

The simulated seasons come from tests/win_simulation.py; no warehouse file is needed and the
model frame is replaced by a few random inputs.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from dashboards import build_win_explainer_dashboard as wd
from src.analysis import win_explainer as we
from src.modeling import model_experiments as me
from tests.win_simulation import simulate, warehouse

SEASONS = (2020, 2021, 2022)  # the first is training only; 2021 and 2022 are the scored periods
GAMES = 110


class SimulatedDashboard(unittest.TestCase):
    """Three short simulated seasons, their pieces and their histories."""

    pieces: pd.DataFrame
    histories: pd.DataFrame
    reference: dict[str, object]

    @classmethod
    def setUpClass(cls) -> None:
        pitches, games, boxscores = simulate(seed=3, seasons=SEASONS, games_per_season=GAMES)
        # the simulator starts on April 1; move the games into the months the protocol scores
        games["game_date"] += pd.Timedelta(days=61)
        games["local_date"] = games["game_date"].dt.date
        connection = warehouse(pitches, games, boxscores)
        try:
            team_games, loaded = we.load_team_games(connection), we.load_games(connection)
            cls.reference = wd.reference_tables(connection)
        finally:
            connection.close()
        cls.pieces = we.game_pieces(team_games, loaded)
        cls.histories = we.history_features(team_games, loaded)


class TestPieces(unittest.TestCase):
    def test_every_piece_names_its_counterpart(self) -> None:
        rows = wd.piece_rows()
        self.assertEqual([row["name"] for row in rows], list(we.PIECE_NAMES))
        for position, row in enumerate(rows):
            self.assertEqual(rows[row["swap"]]["swap"], position)  # swapping twice comes back
        by_name = {row["name"]: row for row in rows}
        self.assertEqual(
            rows[by_name["hit_contact_starter"]["swap"]]["name"], "pit_contact_starter"
        )
        self.assertEqual(rows[by_name["last_at_bat"]["swap"]]["name"], "last_at_bat")


class TestEncodedGames(SimulatedDashboard):
    def test_games_are_stored_column_by_column(self) -> None:
        probability = pd.Series(0.537, index=self.pieces.index[:5])
        encoded = wd.encode_games(self.pieces, probability)
        count = len(self.pieces)
        for column in ("pk", "season", "day", "home", "away", "home_score", "probability"):
            self.assertEqual(len(encoded[column]), count)
        self.assertEqual(len(encoded["values"]), count * len(we.PIECE_NAMES))
        self.assertEqual(encoded["probability"][:6], [537, 537, 537, 537, 537, None])
        first = self.pieces.iloc[0]
        self.assertEqual(encoded["teams"][encoded["home"][0]], first["home_team"])
        self.assertEqual(encoded["starters"][encoded["home_starter"][0]], first["home_starter"])
        day = pd.Timestamp(wd.EPOCH) + pd.Timedelta(days=encoded["day"][0])
        self.assertEqual(day.date(), pd.Timestamp(first["local_date"]).date())

    def test_the_page_can_rebuild_the_winners_side(self) -> None:
        encoded = wd.encode_games(self.pieces, pd.Series(dtype=float))
        swap = [row["swap"] for row in wd.piece_rows()]
        width = len(we.PIECE_NAMES)
        winners = we.winner_perspective(self.pieces)
        for position in (0, 7, 40, len(self.pieces) - 1):
            home = np.array(encoded["values"][position * width : (position + 1) * width])
            home = home / encoded["scale"]
            margin = encoded["home_score"][position] - encoded["away_score"][position]
            shown = home if margin > 0 else -home[swap]  # what the page's script does
            expected = winners.loc[encoded["pk"][position]].to_numpy(float)
            np.testing.assert_allclose(shown, expected, atol=0.5 / encoded["scale"] + 1e-9)
            self.assertAlmostEqual(float(shown.sum()), abs(margin), delta=0.13)


class TestFinder(SimulatedDashboard):
    def setUp(self) -> None:
        rng = np.random.default_rng(5)
        index = pd.RangeIndex(len(self.pieces))
        margin = self.pieces[we.MARGIN].to_numpy(float)
        self.inputs = pd.DataFrame(
            {
                "tell": margin + rng.normal(scale=4.0, size=len(index)),  # knows the result
                "noise": rng.normal(size=len(index)),
            },
            index=index,
        )
        self.data = me.ExperimentData(
            features=self.inputs,
            labels=pd.Series((margin > 0).astype(int), index=index),
            seasons=pd.Series(self.pieces["season"].to_numpy(), index=index),
            dates=pd.Series(pd.to_datetime(self.pieces["game_date"]).to_numpy(), index=index),
            game_ids=pd.Series(self.pieces.index.to_numpy(), index=index),
        )
        self.targets = (
            self.pieces[[*we.PLAY_PIECES, we.MARGIN]].astype(float).set_axis(index, axis=0)
        )
        self.targets[wd.HOME_WIN] = self.data.labels.astype(float)
        self.aligned = self.histories.reindex(self.pieces.index).set_axis(index, axis=0)

    def test_one_input_set_is_scored_against_every_piece(self) -> None:
        result = wd.finder_set(self.inputs, self.aligned, self.targets, self.data)
        self.assertEqual(result["inputs"], 2)
        self.assertEqual(result["games"], 2 * GAMES)  # the first season only trains
        self.assertEqual([row["name"] for row in result["pieces"]], list(we.PLAY_PIECES))
        shares = sum(row["share"] for row in result["pieces"])
        self.assertAlmostEqual(shares, result["totals"]["share"], places=4)
        anticipated = sum(row["anticipated"] for row in result["pieces"])
        self.assertAlmostEqual(anticipated, result["totals"]["anticipated"], places=4)
        # an input that knows the margin anticipates a real part of it; the simulated teams are
        # all alike, so their histories carry nothing and must not look like a gain
        self.assertGreater(result["margin"]["r2_inputs"], 0.3)
        self.assertGreater(result["totals"]["anticipated"], 0.3)
        self.assertLess(result["margin"]["gain_value"], 0.05)
        self.assertLess(result["margin"]["r2_history"], 0.05)
        for row in result["pieces"]:
            self.assertLessEqual(row["extra_ci_low"], row["extra_value"] + 1e-9)
            self.assertLessEqual(row["extra_value"], row["extra_ci_high"] + 1e-9)

    def test_the_win_screen_scores_both_periods(self) -> None:
        result = wd.finder_set(self.inputs, self.aligned, self.targets, self.data)
        self.assertEqual(set(result["win"]), {"selection", "confirmation"})
        for period in result["win"].values():
            self.assertGreater(period["games"], 0)
            self.assertLess(period["brier_inputs"], 0.25)  # better than a coin flip
            self.assertAlmostEqual(
                period["brier_both"] - period["brier_inputs"], period["difference"], places=5
            )

    def test_predictions_outside_the_unit_interval_are_pulled_in(self) -> None:
        wild = pd.Series(np.where(self.data.labels == 1, 1.4, -0.3), index=self.inputs.index)
        result = wd.win_screen(wild, wild, self.data)
        low, high = wd.PROBABILITY_RANGE
        # every call is right and sits at the edge of the range
        self.assertAlmostEqual(result["selection"]["brier_inputs"], low**2, places=5)
        self.assertAlmostEqual(high, 1 - low)


class TestOtherPanels(SimulatedDashboard):
    def test_importance_has_one_record_per_piece(self) -> None:
        rows = wd.importance_rows(self.pieces)
        self.assertEqual([row["name"] for row in rows], list(we.PIECE_NAMES))
        self.assertAlmostEqual(sum(row["variance_share"] for row in rows), 1.0, places=4)

    def test_misses_cover_the_games_that_have_a_probability(self) -> None:
        probability = pd.Series(0.55, index=self.pieces.index[:150])
        result = wd.misses(self.pieces, "a run", probability)
        self.assertEqual(result["games"], 150)
        self.assertEqual(len(result["rows"]), len(we.PIECE_NAMES))
        self.assertAlmostEqual(sum(row["surprise_share"] for row in result["rows"]), 1.0, places=4)

    def test_reference_tables_cover_every_state_and_outcome(self) -> None:
        expectancy = self.reference["run_expectancy"]
        assert isinstance(expectancy, dict)
        self.assertEqual(sorted(expectancy), [str(season) for season in SEASONS])
        table = expectancy[str(SEASONS[0])]
        self.assertEqual((len(table), len(table[0])), (8, 3))
        self.assertGreater(table[0][0], table[0][2])  # bases empty: none out beats two out
        events = self.reference["event_values"]
        assert isinstance(events, dict)
        self.assertIn("home_run", events[str(SEASONS[0])])
        self.assertEqual(len(wd.BASE_NAMES), 8)


if __name__ == "__main__":
    unittest.main()
