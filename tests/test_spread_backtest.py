"""Tests for src/spreads/spread_backtest.py and src/spreads/spread_store.py.

Hand-made run lines and outcomes, synthetic frames, an in-memory DuckDB and temporary folders only.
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
from src.spreads import spread_backtest as sb
from src.spreads import spread_models as sm
from src.spreads import spread_store as ss
from src.spreads.spread_features import MARGIN_COLUMN

DISTRIBUTION = sm.MarginDistribution(
    slope=0.45, cutpoints=tuple(float(cut) for cut in np.linspace(-4.5, 4.5, 19))
)


def odds(rows: list[tuple[int, float, float, float]]) -> pd.DataFrame:
    """``(gamePk, home line, home decimal, away decimal)`` as platinum.game_spread_total has them."""
    frame = pd.DataFrame(
        rows,
        columns=[
            "gamePk", "spread_close_home_spread", "spread_close_home_dec", "spread_close_away_dec",
        ],
    )  # fmt: skip
    frame["spread_close_home_cover_prob_novig"] = 0.5
    frame["spread_n_books"] = 6.0
    frame["spread_match_conf"] = "schedule"
    return frame


class TestBettableGames(unittest.TestCase):
    def setUp(self) -> None:
        self.season = sb.SeasonSpreads(
            pd.DataFrame({"gamePk": [1, 2, 3, 4], "mean": [1.5, -1.0, 0.5, 0.0]}), DISTRIBUTION
        )
        self.lines = odds([(1, -1.5, 2.3, 1.65), (2, 1.5, 1.6, 2.4), (3, -1.0, 1.9, 1.9)])
        self.actual = pd.DataFrame({"gamePk": [1, 2, 3, 4], MARGIN_COLUMN: [2, -2, 1, 3]})

    def test_outcomes_and_chances(self) -> None:
        games = sb.spread_bettable_games(self.season, self.lines, self.actual)
        self.assertEqual(games["gamePk"].tolist(), [1, 2, 3])  # game 4 has no line
        # home -1.5 won by 2: covers; home +1.5 lost by 2: does not; home -1 won by 1: push
        self.assertEqual(games["result"].tolist(), ["home", "away", "push"])
        expected = sm.line_probabilities(
            DISTRIBUTION, np.array([1.5, -1.0, 0.5]), np.array([-1.5, 1.5, -1.0])
        )
        np.testing.assert_allclose(games["p_home"], expected.home)
        np.testing.assert_allclose(games["p_home_decided"], expected.home_without_push())
        self.assertEqual(games["p_push"].tolist()[:2], [0.0, 0.0])

    def test_unmatched_and_unpriced_games_are_dropped(self) -> None:
        lines = self.lines.copy()
        lines.loc[0, "spread_match_conf"] = "unmatched"
        lines.loc[1, "spread_close_away_dec"] = np.nan
        games = sb.spread_bettable_games(self.season, lines, self.actual)
        self.assertEqual(games["gamePk"].tolist(), [3])

    def test_no_line_at_all_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "2024"):
            sb.spread_bettable_games(self.season, odds([(99, -1.5, 2.0, 1.8)]), self.actual)


class TestValueBets(unittest.TestCase):
    def setUp(self) -> None:
        self.games = pd.DataFrame(
            {
                "p_home_decided": [0.70, 0.30, 0.70, 0.50, 0.53],
                "spread_close_home_spread": [-1.5, 1.5, -1.0, -1.5, 1.5],
                "spread_close_home_dec": [2.0, 2.0, 2.0, 2.0, 1.91],
                "spread_close_away_dec": [2.0, 2.0, 2.0, 2.0, 1.91],
                "result": ["home", "home", "push", "away", "away"],
            }
        )

    def test_bets_settle_with_pushes_returned(self) -> None:
        row = sb.spread_value_bets(self.games, min_edge=0.05, stake=100.0)
        # game 1: home wins +100; game 2: away (edge 0.2) loses -100; game 3: push 0;
        # game 4: no edge; game 5: home edge 0.53 - 0.5236 = 0.006 < 0.05, no bet
        self.assertEqual(row.n_bets, 3)
        self.assertEqual(row.record, "1-1 (1 push)")
        self.assertEqual(row.profit, 0.0)

    def test_a_lower_threshold_takes_the_smaller_edge(self) -> None:
        row = sb.spread_value_bets(self.games, min_edge=0.0, stake=100.0)
        self.assertEqual(row.n_bets, 4)  # game 5's home side is now bet, and loses
        self.assertEqual(row.profit, -100.0)

    def test_the_band_and_the_table(self) -> None:
        settings = backtest.BacktestSettings(band_low=0.4, band_high=0.6, min_edges=(0.0, 0.05))
        self.assertEqual(
            sb.in_home_band(self.games, settings).tolist(), [False, False, False, True, True]
        )
        table = sb.spread_value_bet_table(self.games, settings)
        self.assertEqual(table["n_bets"].tolist(), [1, 0])
        full = sb.spread_value_bet_table(self.games, settings, use_band=False)
        self.assertEqual(full["n_bets"].tolist(), [4, 3])

    def test_betting_one_side_of_every_game(self) -> None:
        # home: +100, +100, 0 (push), -100, -100.  favourite (the -1.5 or -1 side): game 1 home
        # +100, game 2 away -100, game 3 home push, game 4 home -100, game 5 away +91
        self.assertAlmostEqual(sb.bet_every_side_roi_pct(self.games, "home", 100.0), 0.0)
        self.assertAlmostEqual(sb.bet_every_side_roi_pct(self.games, "favorite", 100.0), -9 / 5)
        # underdog: -100, +100, push, +100, -100
        self.assertAlmostEqual(sb.bet_every_side_roi_pct(self.games, "underdog", 100.0), 0.0)
        self.assertEqual(sb.bet_every_side_roi_pct(self.games.iloc[:0], "away", 100.0), 0.0)


class TestOutOfSample(unittest.TestCase):
    def test_a_season_is_predicted_from_earlier_seasons_only(self) -> None:
        rng = np.random.default_rng(5)
        seasons = np.repeat([2022, 2023, 2024], 200)
        strength = rng.normal(size=len(seasons))
        margins = np.where(strength + rng.normal(size=len(seasons)) > 0, 2, -2)
        frame = pd.DataFrame(
            {
                GAME_ID_COLUMN: np.arange(len(seasons)),
                SEASON_COLUMN: seasons,
                "strength": strength,
                MARGIN_COLUMN: margins,
            }
        )
        season = sb.out_of_sample_spreads(frame, ["strength"], 2024)
        self.assertEqual(season.predictions["gamePk"].tolist(), list(range(400, 600)))
        later = frame.copy()
        later.loc[later[SEASON_COLUMN] == 2024, MARGIN_COLUMN] = 9  # rewrite the test season
        again = sb.out_of_sample_spreads(later, ["strength"], 2024)
        np.testing.assert_array_equal(season.predictions["mean"], again.predictions["mean"])
        self.assertEqual(season.distribution, again.distribution)


class Fixed:
    """A fitted stand-in: the margin is 0.5 plus feature ``a``."""

    def predict(self, features: pd.DataFrame) -> NDArray[np.float64]:
        values: NDArray[np.float64] = 0.5 + features["a"].to_numpy(dtype=np.float64)
        return values


def walk_forward_games() -> tuple[
    pd.DataFrame, pd.Series[int], pd.Series[int], sm.SpreadWalkForward
]:
    """Six games over three seasons; the last four predicted."""
    features = pd.DataFrame({"a": np.arange(6.0)}, index=[10, 11, 12, 13, 14, 15])
    margins = pd.Series([2, -1, 3, -4, 1, -2], index=features.index)
    seasons = pd.Series([2017, 2017, 2018, 2018, 2019, 2019], index=features.index)
    means = np.array([0.4, -0.2, 0.6, 0.1])
    labels = margins.iloc[2:].to_numpy()
    games = pd.DataFrame(
        {
            "season": [2018, 2018, 2019, 2019],
            "label": labels,
            "mean": means,
            "p_home_win": DISTRIBUTION.home_win(means),
            "log_chance": DISTRIBUTION.log_pmf(labels, means),
        },
        index=[12, 13, 14, 15],
    )
    walk = sm.SpreadWalkForward(games, {2018: DISTRIBUTION, 2019: DISTRIBUTION})
    return features, margins, seasons, walk


class TestStore(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.folder = tempfile.TemporaryDirectory()
        self.directory = Path(self.folder.name)
        self.fitted = ss.FittedSpreadModel(
            sm.SpreadModel(Fixed(), DISTRIBUTION), ("a",), pd.Series({"a": 0.5})
        )

    def tearDown(self) -> None:
        self.connection.close()
        self.folder.cleanup()

    def test_a_saved_model_round_trips_and_scores_raw_rows(self) -> None:
        holdout = self.fitted.model.metrics(pd.DataFrame({"a": [0.0, 1.0]}), pd.Series([1, -2]))
        artifact = ss.save_spread_model(
            self.connection, self.fitted, name="spread test", training_seasons="2016-2022",
            training_rows=10, training_mean=0.1, holdout=holdout, directory=self.directory,
        )  # fmt: skip
        saved = ss.load_spread_model(
            self.connection, artifact.artifact_id, directory=self.directory
        )
        self.assertEqual(saved.artifact.test_win_brier, holdout.win_brier)
        self.assertEqual(
            sm.MarginDistribution.model_validate_json(saved.artifact.distribution), DISTRIBUTION
        )
        rows = pd.DataFrame({"a": [1.0, np.nan]})
        np.testing.assert_allclose(ss.expected_margins(saved.fitted, rows), [1.5, 1.0])
        self.assertEqual(
            ss.load_spread_artifacts(self.connection)["name"].tolist(), ["spread test"]
        )
        with self.assertRaisesRegex(ValueError, "missing"):
            ss.expected_margins(saved.fitted, pd.DataFrame({"b": [1.0]}))

    def test_an_altered_file_is_refused(self) -> None:
        artifact = ss.save_spread_model(
            self.connection, self.fitted, name="spread test", training_seasons="2016-2022",
            training_rows=10, training_mean=0.1, directory=self.directory,
        )  # fmt: skip
        (self.directory / artifact.file_name).write_bytes(b"not the model")
        with self.assertRaises(ModelLoadError):
            ss.load_spread_model(self.connection, artifact.artifact_id, directory=self.directory)
        with self.assertRaises(ModelLoadError):
            ss.load_spread_model(self.connection, "unknown", directory=self.directory)

    def test_a_walk_forward_run_is_recorded_in_three_tables(self) -> None:
        features, margins, seasons, walk = walk_forward_games()
        game_pks = pd.Series([100, 101, 102, 103, 104, 105], index=features.index)
        run = ss.record_spread_run(
            self.connection, name="spread walk-forward", features=features, margins=margins,
            seasons=seasons, game_pks=game_pks, walk_forward=walk, config={"columns": ["a"]},
        )  # fmt: skip
        self.assertEqual(run.games, 4)
        self.assertAlmostEqual(run.mse, sm.squared_error(walk.games["label"], walk.games["mean"]))
        self.assertAlmostEqual(run.log_score, -walk.games["log_chance"].mean())
        seasons_table = self.connection.execute(
            f"SELECT season, n_train, distribution FROM {ss.RUN_SEASONS_TABLE} ORDER BY season"
        ).fetchall()
        self.assertEqual([row[:2] for row in seasons_table], [(2018, 2), (2019, 4)])
        self.assertEqual(
            sm.MarginDistribution.model_validate_json(seasons_table[0][2]), DISTRIBUTION
        )
        predictions = self.connection.execute(
            f"SELECT game_pk, margin FROM {ss.RUN_PREDICTIONS_TABLE} ORDER BY game_pk"
        ).fetchall()
        self.assertEqual(predictions, [(102, 3), (103, -4), (104, 1), (105, -2)])
        self.assertEqual(len(ss.load_spread_runs(self.connection)), 1)

    def test_bad_runs_are_refused_before_anything_is_written(self) -> None:
        features, margins, seasons, walk = walk_forward_games()
        game_pks = pd.Series(range(6), index=features.index)
        bad_mean = walk.games.copy()
        bad_mean.loc[12, "mean"] = np.nan
        missing_season = sm.SpreadWalkForward(walk.games, {2018: DISTRIBUTION})
        for broken, message in (
            (sm.SpreadWalkForward(bad_mean, walk.distributions), "finite"),
            (missing_season, "distribution"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                ss.record_spread_run(
                    self.connection, name="bad", features=features, margins=margins,
                    seasons=seasons, game_pks=game_pks, walk_forward=broken, config={},
                )  # fmt: skip
        with self.assertRaisesRegex(ValueError, "indexed exactly"):
            ss.record_spread_run(
                self.connection, name="bad", features=features, margins=margins.sort_values(),
                seasons=seasons, game_pks=game_pks, walk_forward=walk, config={},
            )  # fmt: skip
        self.assertTrue(ss.load_spread_runs(self.connection).empty)


if __name__ == "__main__":
    unittest.main()


def priced_games(home_chances: list[float], results: list[str], price: float = 2.0) -> pd.DataFrame:
    """Bettable games with the given home-cover chances and results, every price ``price``."""
    return pd.DataFrame(
        {
            "p_home_decided": home_chances,
            "spread_close_home_spread": -1.5,
            "spread_close_home_dec": price,
            "spread_close_away_dec": price,
            "result": results,
        }
    )


class TestChooseThenBet(unittest.TestCase):
    def setUp(self) -> None:
        # 2024: confident home picks (chance 0.7) win; mild ones (0.56) lose.
        # 2025: the same picks, but now the confident ones lose.
        chances = [0.7] * 6 + [0.56] * 6
        self.bettable = {
            2024: priced_games(chances, ["home"] * 6 + ["away"] * 6),
            2025: priced_games(chances, ["away"] * 6 + ["home"] * 6),
            2026: priced_games(chances, ["home"] * 12),
        }
        self.grid = sb.setting_grid(bands=((0.0, 1.0),), edges=(0.0, 0.1))

    def test_the_setting_comes_from_the_season_before_only(self) -> None:
        chosen = backtest.choose_setting(
            self.bettable[2024], self.grid, sb.spread_value_bets, min_bets=1
        )
        self.assertEqual(chosen, sb.BetSetting(band_low=0.0, band_high=1.0, min_edge=0.1))
        table = sb.choose_then_bet(self.bettable, (2025,), self.grid, min_bets=1)
        row = table.iloc[0]
        self.assertEqual((row["choose_season"], row["bet_season"]), (2024, 2025))
        self.assertEqual(row["setting"], "no band, edge 0.10")
        self.assertEqual((row["choose_bets"], row["choose_roi_pct"]), (6, 100.0))
        # the chosen rule bets the six confident picks of 2025, which all lose
        self.assertEqual(
            (row["bet_bets"], row["bet_record"], row["bet_roi_pct"]), (6, "0-6", -100.0)
        )

    def test_no_bets_when_nothing_made_money_on_the_choosing_season(self) -> None:
        # in 2025 edge 0.1 loses everything and edge 0 breaks even: neither is above zero
        self.assertIsNone(
            backtest.choose_setting(
                self.bettable[2025], self.grid, sb.spread_value_bets, min_bets=1
            )
        )
        row = sb.choose_then_bet(self.bettable, (2026,), self.grid, min_bets=1).iloc[0]
        self.assertEqual((row["setting"], row["bet_bets"], row["bet_profit"]), ("no bets", 0, 0.0))

    def test_too_few_bets_cannot_be_chosen(self) -> None:
        self.assertIsNone(
            backtest.choose_setting(
                self.bettable[2024], self.grid, sb.spread_value_bets, min_bets=50
            )
        )

    def test_a_missing_season_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "2023"):
            sb.choose_then_bet(self.bettable, (2024,), self.grid)

    def test_the_grid_and_labels(self) -> None:
        grid = sb.setting_grid()
        self.assertEqual(len(grid), len(sb.CHOICE_BANDS) * len(sb.CHOICE_EDGES))
        self.assertEqual(grid[0].label(), "band 0.40-0.60, edge 0.00")
        table = sb.grid_results(self.bettable[2024], self.grid)
        self.assertEqual(table["setting"].tolist(), ["no band, edge 0.00", "no band, edge 0.10"])
