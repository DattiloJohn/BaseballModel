"""Tests for src/totals/total_backtest.py and src/totals/total_store.py.

Hand-made lines and outcomes, synthetic frames, an in-memory DuckDB and temporary folders only.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.features.feature_sets import GAME_ID_COLUMN, SEASON_COLUMN
from src.modeling import backtest
from src.modeling.model_store import ModelLoadError
from src.totals import total_backtest as tb
from src.totals import total_models as tm
from src.totals import total_store as ts
from src.totals.total_features import TOTAL_COLUMN


def odds(rows: list[tuple[int, float, float, float]]) -> pd.DataFrame:
    """``(gamePk, line, over decimal, under decimal)`` as platinum.game_spread_total has them."""
    frame = pd.DataFrame(
        rows,
        columns=["gamePk", "total_close_total", "total_close_over_dec", "total_close_under_dec"],
    )
    frame["total_close_over_prob_novig"] = 0.5
    frame["total_n_books"] = 6.0
    frame["total_match_conf"] = "schedule"
    return frame


class TestBettableGames(unittest.TestCase):
    def setUp(self) -> None:
        self.predictions = pd.DataFrame(
            {"gamePk": [1, 2, 3, 4], "mean": [11.0, 6.0, 9.0, 9.0], "size": 7.5}
        )
        self.lines = odds([(1, 8.5, 1.91, 1.91), (2, 8.5, 1.91, 1.91), (3, 9.0, 1.91, 1.91)])
        self.actual = pd.DataFrame({"gamePk": [1, 2, 3, 4], TOTAL_COLUMN: [12, 5, 9, 3]})

    def test_outcomes_and_chances(self) -> None:
        games = tb.total_bettable_games(self.predictions, self.lines, self.actual)
        self.assertEqual(games["gamePk"].tolist(), [1, 2, 3])  # game 4 has no line
        self.assertEqual(games["result"].tolist(), ["over", "under", "push"])
        expected = tm.line_probabilities(np.array([11.0, 6.0, 9.0]), 7.5, np.array([8.5, 8.5, 9.0]))
        np.testing.assert_allclose(games["p_over"], expected.over)
        np.testing.assert_allclose(games["p_over_decided"], expected.over_without_push())

    def test_unmatched_and_unpriced_games_are_dropped(self) -> None:
        lines = self.lines.copy()
        lines.loc[0, "total_match_conf"] = "unmatched"
        lines.loc[1, "total_close_under_dec"] = np.nan
        games = tb.total_bettable_games(self.predictions, lines, self.actual)
        self.assertEqual(games["gamePk"].tolist(), [3])

    def test_no_line_at_all_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "2024"):
            tb.total_bettable_games(self.predictions, odds([(99, 8.5, 1.91, 1.91)]), self.actual)


class TestValueBets(unittest.TestCase):
    def setUp(self) -> None:
        self.games = pd.DataFrame(
            {
                "p_over_decided": [0.70, 0.30, 0.70, 0.50, 0.56],
                "total_close_over_dec": [2.0, 2.0, 2.0, 2.0, 1.91],
                "total_close_under_dec": [2.0, 2.0, 2.0, 2.0, 1.91],
                "result": ["over", "over", "push", "under", "under"],
            }
        )

    def test_bets_settle_with_pushes_returned(self) -> None:
        row = tb.total_value_bets(self.games, min_edge=0.05, stake=100.0)
        # game 1: over wins +100; game 2: under (edge 0.2) loses -100; game 3: push 0;
        # game 4: no edge; game 5: over edge 0.56 - 0.5236 = 0.036 < 0.05, no bet
        self.assertEqual(row.n_bets, 3)
        self.assertEqual(row.record, "1-1 (1 push)")
        self.assertEqual(row.profit, 0.0)
        self.assertEqual(row.win_pct, 0.5)
        self.assertEqual(row.roi_pct, 0.0)

    def test_a_lower_threshold_takes_the_smaller_edge(self) -> None:
        row = tb.total_value_bets(self.games, min_edge=0.03, stake=100.0)
        self.assertEqual(row.n_bets, 4)  # game 5 now bet over and lost
        self.assertEqual(row.profit, -100.0)

    def test_the_band_and_the_table(self) -> None:
        settings = tb.TotalBacktestSettings(band_low=0.4, band_high=0.6, min_edges=(0.0, 0.05))
        table = tb.total_value_bet_table(self.games, settings)
        self.assertEqual(list(table["min_edge"]), [0.0, 0.05])
        self.assertEqual(table.loc[0, "n_bets"], 1)  # only game 5 is in the band, bet over at 0
        self.assertEqual(int(tb.in_over_band(self.games, settings).sum()), 2)

    def test_betting_one_side_of_every_game(self) -> None:
        over = tb.bet_every_side_roi_pct(self.games, "over", 100.0)
        # +100, +100, 0, -100, -100 over 500 staked
        self.assertAlmostEqual(over, 0.0)
        under = tb.bet_every_side_roi_pct(self.games, "under", 100.0)
        self.assertAlmostEqual(under, (-100 - 100 + 0 + 100 + 91) / 500 * 100)


class TestOutOfSample(unittest.TestCase):
    def test_a_season_is_predicted_from_earlier_seasons_only(self) -> None:
        rng = np.random.default_rng(4)
        seasons = np.repeat([2022, 2023, 2024], 300)
        frame = pd.DataFrame(
            {
                "x": rng.normal(size=len(seasons)),
                SEASON_COLUMN: seasons,
                GAME_ID_COLUMN: np.arange(len(seasons)),
            }
        )
        frame[TOTAL_COLUMN] = rng.poisson(9, size=len(seasons))
        predictions = tb.out_of_sample_totals(frame, ["x"], 2024)
        self.assertEqual(predictions["gamePk"].tolist(), list(range(600, 900)))
        changed = frame.copy()
        changed.loc[changed[SEASON_COLUMN] == 2024, TOTAL_COLUMN] = 30
        again = tb.out_of_sample_totals(changed, ["x"], 2024)
        np.testing.assert_allclose(again["mean"], predictions["mean"])


class Fixed:
    def predict(self, features: pd.DataFrame) -> NDArray[np.float64]:
        values: NDArray[np.float64] = 9.0 + features["a"].to_numpy(dtype=np.float64)
        return values


class TestStore(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.folder = tempfile.TemporaryDirectory()
        self.directory = Path(self.folder.name)
        self.fitted = ts.FittedTotalModel(
            tm.TotalRunsModel(Fixed(), 7.5), ("a",), pd.Series({"a": 0.5})
        )

    def tearDown(self) -> None:
        self.connection.close()
        self.folder.cleanup()

    def test_a_saved_model_round_trips_and_scores_raw_rows(self) -> None:
        holdout = tm.total_metrics([8, 10], [9.0, 9.5], 7.5)
        artifact = ts.save_total_model(
            self.connection, self.fitted, name="total test", training_seasons="2016-2022",
            training_rows=10, training_mean=9.1, holdout=holdout, directory=self.directory,
        )  # fmt: skip
        saved = ts.load_total_model(self.connection, artifact.artifact_id, directory=self.directory)
        self.assertEqual(saved.artifact.test_rmse, holdout.rmse)
        self.assertEqual(saved.artifact.distribution_size, 7.5)
        rows = pd.DataFrame({"a": [1.0, np.nan]})
        np.testing.assert_allclose(ts.expected_totals(saved.fitted, rows), [10.0, 9.5])
        listed = ts.load_total_artifacts(self.connection)
        self.assertEqual(listed["name"].tolist(), ["total test"])
        with self.assertRaisesRegex(ValueError, "missing"):
            ts.expected_totals(saved.fitted, pd.DataFrame({"b": [1.0]}))

    def test_an_altered_file_is_refused(self) -> None:
        artifact = ts.save_total_model(
            self.connection, self.fitted, name="total test", training_seasons="2016-2022",
            training_rows=10, training_mean=9.1, directory=self.directory,
        )  # fmt: skip
        (self.directory / artifact.file_name).write_bytes(b"not the model")
        with self.assertRaises(ModelLoadError):
            ts.load_total_model(self.connection, artifact.artifact_id, directory=self.directory)
        with self.assertRaises(ModelLoadError):
            ts.load_total_model(self.connection, "unknown", directory=self.directory)

    def test_a_walk_forward_run_is_recorded_in_three_tables(self) -> None:
        features = pd.DataFrame({"a": np.arange(6.0)}, index=[10, 11, 12, 13, 14, 15])
        totals = pd.Series([8, 9, 10, 7, 11, 9], index=features.index)
        seasons = pd.Series([2017, 2017, 2018, 2018, 2019, 2019], index=features.index)
        games = pd.DataFrame(
            {
                "season": [2018, 2018, 2019, 2019],
                "label": [10, 7, 11, 9],
                "mean": [9.0, 9.2, 9.4, 9.1],
                "size": [7.0, 7.0, 7.5, 7.5],
            },
            index=[12, 13, 14, 15],
        )
        game_pks = pd.Series([100, 101, 102, 103, 104, 105], index=features.index)
        run = ts.record_total_run(
            self.connection, name="total walk-forward", features=features, totals=totals,
            seasons=seasons, game_pks=game_pks, games=games, config={"columns": ["a"]},
        )  # fmt: skip
        self.assertEqual(run.games, 4)
        self.assertAlmostEqual(run.mse, tm.squared_error(games["label"], games["mean"]))
        expected_log = tm.total_metrics(games["label"], games["mean"], games["size"].to_numpy())
        self.assertAlmostEqual(run.log_score, expected_log.log_score)
        seasons_table = self.connection.execute(
            f"SELECT season, n_train FROM {ts.RUN_SEASONS_TABLE} ORDER BY season"
        ).fetchall()
        self.assertEqual(seasons_table, [(2018, 2), (2019, 4)])
        predictions = self.connection.execute(
            f"SELECT game_pk, total FROM {ts.RUN_PREDICTIONS_TABLE} ORDER BY game_pk"
        ).fetchall()
        self.assertEqual(predictions, [(102, 10), (103, 7), (104, 11), (105, 9)])
        self.assertEqual(len(ts.load_total_runs(self.connection)), 1)

    def test_a_bad_prediction_is_refused_before_anything_is_written(self) -> None:
        games = pd.DataFrame(
            {"season": [2018], "label": [9], "mean": [np.nan], "size": [7.0]}, index=[0]
        )
        with self.assertRaisesRegex(ValueError, "positive"):
            ts.record_total_run(
                self.connection, name="bad", features=pd.DataFrame({"a": [1.0]}),
                totals=pd.Series([9]), seasons=pd.Series([2018]), game_pks=pd.Series([5]),
                games=games, config={},
            )  # fmt: skip
        self.assertTrue(ts.load_total_runs(self.connection).empty)


if __name__ == "__main__":
    unittest.main()


class TestRecordAlignment(unittest.TestCase):
    def test_misaligned_totals_are_refused(self) -> None:
        connection = duckdb.connect(":memory:")
        features = pd.DataFrame({"a": np.arange(4.0)}, index=[10, 11, 12, 13])
        totals = pd.Series([8, 9, 10, 7], index=features.index)
        seasons = pd.Series([2017, 2017, 2018, 2018], index=features.index)
        games = pd.DataFrame(
            {"season": [2018, 2018], "label": [10, 7], "mean": [9.0, 9.2], "size": [7.0, 7.0]},
            index=[12, 13],
        )
        pks = pd.Series([1, 2, 3, 4], index=features.index)
        with self.assertRaisesRegex(ValueError, "indexed exactly"):
            ts.record_total_run(
                connection, name="x", features=features, totals=totals.sort_values(),
                seasons=seasons, game_pks=pks, games=games, config={},
            )  # fmt: skip
        wrong = games.assign(label=pd.Series([7, 10], index=games.index))
        with self.assertRaisesRegex(ValueError, "labels"):
            ts.record_total_run(
                connection, name="x", features=features, totals=totals, seasons=seasons,
                game_pks=pks, games=wrong, config={},
            )  # fmt: skip
        connection.close()


class TestChooseThenBet(unittest.TestCase):
    """The shared choose-then-bet rule with the over/under betting rule plugged in."""

    @staticmethod
    def games(over_chances: list[float], results: list[str]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "p_over_decided": over_chances,
                "total_close_over_dec": 2.0,
                "total_close_under_dec": 2.0,
                "result": results,
            }
        )

    def test_the_over_under_rule_is_used_and_pushes_are_refunded(self) -> None:
        chances = [0.7] * 6 + [0.45] * 6
        bettable = {
            # 2024: the confident overs win, the mild unders lose
            2024: self.games(chances, ["over"] * 6 + ["over"] * 6),
            # 2025: the confident overs push or lose
            2025: self.games(chances, ["push"] * 2 + ["under"] * 4 + ["under"] * 6),
        }
        grid = tb.setting_grid(bands=((0.0, 1.0),), edges=(0.0, 0.1))
        chosen = backtest.choose_setting(bettable[2024], grid, tb.total_value_bets, min_bets=1)
        self.assertEqual(chosen, tb.BetSetting(band_low=0.0, band_high=1.0, min_edge=0.1))
        row = tb.choose_then_bet(bettable, (2025,), grid, min_bets=1).iloc[0]
        self.assertEqual(row["setting"], "no band, edge 0.10")
        # six over bets in 2025: two pushes refunded, four losses
        self.assertEqual(
            (row["bet_bets"], row["bet_record"], row["bet_profit"]), (6, "0-4 (2 pushes)", -400.0)
        )

    def test_the_band_is_on_the_over_chance(self) -> None:
        games = self.games([0.7, 0.45], ["over", "under"])
        setting = tb.BetSetting(band_low=0.4, band_high=0.6, min_edge=0.0)
        table = tb.grid_results(games, [setting])
        self.assertEqual(table["n_bets"].tolist(), [1])  # only the 0.45 game is in the band
        self.assertEqual(table["record"].tolist(), ["1-0"])
