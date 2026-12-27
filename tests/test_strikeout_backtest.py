"""Tests for src/strikeouts/strikeout_backtest.py and src/strikeouts/strikeout_store.py.

Hand-made prop quotes and outcomes, an in-memory DuckDB and temporary folders only.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.model_store import ModelLoadError
from src.strikeouts import strikeout_backtest as sb
from src.strikeouts import strikeout_store as ss
from src.totals import total_models as tm
from src.totals.total_backtest import TotalBacktestSettings


def cell(frame: pd.DataFrame, key: object, column: str) -> float:
    """One value of ``frame`` as a number."""
    return float(cast("float", frame.at[key, column]))


def number(value: object) -> float:
    """A scalar pandas gives back, as a number."""
    return float(cast("float", value))


def quote(
    game: int,
    name: str,
    book: str,
    line: float,
    over: int,
    under: int,
    offset: int = 0,
    lead: float = 1.0,
) -> dict[str, object]:
    """One paired quote as :func:`book_quotes_sql` returns it."""
    return {
        "game_pk": game, "player_name": name, "bookmaker_key": book, "offset_minutes": offset,
        "line": line, "over_price": over, "under_price": under, "over_rows": 1, "under_rows": 1,
        "lead_minutes": lead,
    }  # fmt: skip


class TestClosingLines(unittest.TestCase):
    def test_invalid_pairs_are_dropped(self) -> None:
        quotes = pd.DataFrame(
            [
                quote(1, "A", "dk", 4.5, -120, 100),
                quote(1, "A", "fd", 4.5, -10000, -110),  # placeholder: the pair sums to 1.51
                quote(1, "A", "mgm", 4.5, 50, -110),  # not an American price
                {**quote(1, "A", "br", 4.5, -110, -110), "under_rows": 2},  # a side listed twice
                quote(1, "A", "cz", 4.5, 120, 110),  # sums under 1: an arbitrage, not a price
            ]
        )
        priced = sb.priced_quotes(quotes)
        self.assertEqual(priced["bookmaker_key"].tolist(), ["dk"])
        over, under = 120 / 220, 100 / 200
        self.assertAlmostEqual(number(priced["over_prob_novig"].iloc[0]), over / (over + under))
        self.assertAlmostEqual(number(priced["over_dec"].iloc[0]), 1 + 100 / 120)

    def test_each_book_closes_on_its_latest_snapshot_and_main_line(self) -> None:
        priced = sb.priced_quotes(
            pd.DataFrame(
                [
                    quote(1, "A", "br", 6.5, -110, -110, offset=30),  # older, though even
                    quote(1, "A", "br", 4.5, -200, 160),  # alternate line
                    quote(1, "A", "br", 5.5, -105, -115),  # main line: nearest even
                    quote(1, "A", "br", 6.5, 180, -230),
                    quote(1, "B", "dk", 3.5, -110, -110),  # tie: the lower line
                    quote(1, "B", "dk", 4.5, -110, -110),
                ]
            )
        )
        closes = sb.book_closes(priced).set_index("player_name")
        self.assertEqual(cell(closes, "A", "line"), 5.5)
        self.assertEqual(cell(closes, "A", "offset_minutes"), 0)
        self.assertEqual(cell(closes, "B", "line"), 3.5)

    def test_the_consensus_is_the_most_quoted_line(self) -> None:
        priced = sb.priced_quotes(
            pd.DataFrame(
                [
                    quote(1, "A", "b1", 4.5, -120, 100),
                    quote(1, "A", "b2", 4.5, -130, 110),
                    quote(1, "A", "b3", 5.5, 140, -170),
                    quote(1, "C", "b1", 5.5, -110, -110),  # tie between 5.5 and 6.5: the
                    quote(1, "C", "b2", 6.5, 130, -150),  # line priced nearer even wins
                    quote(1, "D", "b1", 6.5, -110, -110),  # tie, both even: the lower line
                    quote(1, "D", "b2", 5.5, -110, -110),
                    quote(1, "Nobody", "b1", 3.5, -110, -110),  # no MLBAM id: dropped
                ]
            )
        )
        players = pd.DataFrame(
            {
                "game_pk": [1, 1, 1, 1],
                "player_name": ["A", "C", "D", "Nobody"],
                "mlbam_id": [11, 33, 44, None],
            }
        )
        consensus = sb.consensus_closes(sb.book_closes(priced), players).set_index("pitcher_id")
        self.assertEqual(consensus.index.tolist(), [11, 33, 44])
        self.assertEqual(cell(consensus, 11, "k_close_line"), 4.5)
        self.assertEqual(cell(consensus, 11, "k_n_books"), 2)
        self.assertEqual(cell(consensus, 11, "k_books_quoting"), 3)
        self.assertAlmostEqual(
            cell(consensus, 11, "k_close_over_dec"),
            float(np.median([1 + 100 / 120, 1 + 100 / 130])),
        )
        self.assertEqual(cell(consensus, 33, "k_close_line"), 5.5)
        self.assertTrue(cell(consensus, 33, "k_line_tied"))
        self.assertEqual(cell(consensus, 44, "k_close_line"), 5.5)

    def test_two_names_for_one_pitcher_are_refused(self) -> None:
        closes = sb.book_closes(
            sb.priced_quotes(
                pd.DataFrame(
                    [
                        quote(1, "Zach", "b1", 4.5, -110, -110),
                        quote(1, "Zac", "b1", 4.5, -110, -110),
                    ]
                )
            )
        )
        players = pd.DataFrame(
            {"game_pk": [1, 1], "player_name": ["Zach", "Zac"], "mlbam_id": [7, 7]}
        )
        with self.assertRaisesRegex(ValueError, "twice"):
            sb.consensus_closes(closes, players)

    def test_the_quote_sql_keeps_only_pre_cutoff_paired_first_copies(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver")
        cutoff = pd.Timestamp("2024-05-01 23:05", tz="UTC")
        base = {
            "game_pk": 1, "player_name": "A", "bookmaker_key": "dk", "market_key": sb.MARKET_KEY,
            "cutoff_ts": cutoff, "paired": True, "line_copy": 0, "point": 4.5,
        }  # fmt: skip

        def pair(offset: int, snapshot: str, **changes: object) -> list[dict[str, object]]:
            row = {**base, "offset_minutes": offset, "snapshot_ts": pd.Timestamp(snapshot, tz="UTC"),
                   "market_last_update": pd.Timestamp(snapshot, tz="UTC"), **changes}  # fmt: skip
            return [{**row, "outcome_name": "Over", "price": -115},
                    {**row, "outcome_name": "Under", "price": -105}]  # fmt: skip

        rows = [
            *pair(0, "2024-05-01 23:04"),
            *pair(30, "2024-05-01 22:36"),
            *pair(60, "2024-05-01 22:34"),  # 31 minutes before the cutoff: too old
            *pair(0, "2024-05-01 23:04", bookmaker_key="fd",
                  market_last_update=pd.Timestamp("2024-05-01 23:06", tz="UTC")),  # updated late
            *pair(0, "2024-05-01 23:04", bookmaker_key="mgm", line_copy=1),
            *pair(0, "2024-05-01 23:04", bookmaker_key="br", paired=False),
        ]  # fmt: skip
        connection.register("rows", pd.DataFrame(rows))
        connection.execute(f"CREATE TABLE {sb.PRICES_TABLE} AS SELECT * FROM rows")
        quotes = connection.execute(sb.book_quotes_sql()).df()
        self.assertEqual(sorted(quotes["offset_minutes"].tolist()), [0, 30])
        self.assertEqual(set(quotes["bookmaker_key"]), {"dk"})
        self.assertEqual(quotes["over_price"].tolist(), [-115, -115])
        # 30 minutes earlier: only the snapshot 30-60 minutes out, updated before that mark
        connection.execute(f"DROP TABLE {sb.PRICES_TABLE}")
        rows += pair(60, "2024-05-01 22:34", bookmaker_key="cz",
                     market_last_update=pd.Timestamp("2024-05-01 22:40", tz="UTC"))  # fmt: skip
        connection.register("rows", pd.DataFrame(rows))
        connection.execute(f"CREATE TABLE {sb.PRICES_TABLE} AS SELECT * FROM rows")
        earlier = connection.execute(sb.book_quotes_sql(lead_minutes=30)).df()
        self.assertEqual(earlier[["bookmaker_key", "offset_minutes"]].values.tolist(), [["dk", 60]])
        self.assertAlmostEqual(float(earlier["lead_minutes"].iloc[0]), 31.0)
        connection.close()


def bettable_frame() -> pd.DataFrame:
    """Starts with a model chance, a line, prices and a result."""
    return pd.DataFrame(
        {
            "p_over_decided": [0.60, 0.40, 0.55, 0.50, 0.45],
            "k_close_line": [4.5, 5.5, 5.0, 4.5, 6.5],
            "k_close_over_dec": [1.91, 2.10, 1.91, 1.91, 2.20],
            "k_close_under_dec": [1.91, 1.75, 1.91, 1.91, 1.65],
            "k_close_over_prob_novig": [0.5, 0.45, 0.5, 0.5, 0.42],
            "result": ["over", "under", "push", "under", "over"],
        }
    )


class TestBetting(unittest.TestCase):
    def test_bettable_starts_join_on_game_and_pitcher(self) -> None:
        predictions = pd.DataFrame(
            {"game_pk": [1, 1, 2], "pitcher_id": [10, 20, 30], "mean": [5.5, 4.0, 6.0],
             "size": [50.0, 50.0, 50.0]}
        )  # fmt: skip
        closes = pd.DataFrame(
            {"game_pk": [1, 1], "pitcher_id": [10, 20], "k_close_line": [4.5, 5.0],
             "k_close_over_dec": [1.9, 1.9], "k_close_under_dec": [1.9, 1.9],
             "k_close_over_prob_novig": [0.5, 0.5]}
        )  # fmt: skip
        actual = pd.DataFrame(
            {"game_pk": [1, 1, 2], "pitcher_id": [10, 20, 30], "strikeouts": [7, 5, 2]}
        )
        starts = sb.strikeout_bettable_starts(predictions, closes, actual)
        self.assertEqual(starts["pitcher_id"].tolist(), [10, 20])
        self.assertEqual(starts["result"].tolist(), ["over", "push"])
        chances = tm.line_probabilities(np.array([5.5, 4.0]), np.array([50.0, 50.0]), [4.5, 5.0])
        np.testing.assert_allclose(starts["p_over"], chances.over)
        np.testing.assert_allclose(starts["p_push"], chances.push)
        with self.assertRaisesRegex(ValueError, "2024"):
            sb.strikeout_bettable_starts(predictions, closes.iloc[0:0], actual)

    def test_value_bets_settle_with_pushes_refunded(self) -> None:
        games = bettable_frame()
        result = sb.strikeout_value_bets(games, 0.0, 100.0)
        # over edges: .60-.524=+.076, .40-.476<0 (under .60-.571=+.029), .55-.524 (push),
        # .50-.524<0 and under .50-.524<0: no bet, .45-.455<0 (under .55-.606<0): no bet
        self.assertEqual(result.n_bets, 3)
        self.assertEqual(result.record, "2-0 (1 push)")
        self.assertAlmostEqual(result.profit, 91 + 75)
        banded = sb.strikeout_value_bets(games, 0.0, 100.0, band=(0.5, 0.6))
        self.assertEqual(banded.n_bets, 2)
        table = sb.strikeout_value_bet_table(games, TotalBacktestSettings(min_edges=(0.0, 0.05)))
        self.assertEqual(table["n_bets"].tolist(), [3, 1])  # every start is inside 0.35-0.65

    def test_betting_one_side_of_every_start(self) -> None:
        games = bettable_frame()
        over = sb.bet_every_side_roi_pct(games, "over", 100.0)
        self.assertAlmostEqual(over, (91 - 100 + 0 - 100 + 120) / 500 * 100)

    def test_choose_then_bet_uses_the_over_under_rule(self) -> None:
        games = pd.concat([bettable_frame()] * 40, ignore_index=True)  # 120 bets at edge 0
        table = sb.choose_then_bet({2024: games, 2025: games}, (2025,))
        self.assertEqual(table["bet_season"].tolist(), [2025])
        self.assertGreater(table["bet_bets"].iloc[0], 0)

    def test_a_season_is_predicted_from_earlier_seasons_only(self) -> None:
        rng = np.random.default_rng(4)
        seasons = np.repeat([2022, 2023, 2024], 300)
        frame = pd.DataFrame(
            {"x": rng.normal(size=len(seasons)), "season": seasons,
             "game_pk": np.arange(len(seasons)) // 2, "pitcher_id": np.arange(len(seasons))}
        )  # fmt: skip
        frame["strikeouts"] = rng.poisson(5, size=len(seasons))
        predictions = sb.out_of_sample_strikeouts(frame, ["x"], 2024)
        self.assertEqual(predictions["pitcher_id"].tolist(), list(range(600, 900)))
        changed = frame.assign(
            strikeouts=np.where(frame["season"] == 2024, 15, frame["strikeouts"])
        )
        again = sb.out_of_sample_strikeouts(changed, ["x"], 2024)
        np.testing.assert_allclose(again["mean"], predictions["mean"])


class Fixed:
    def predict(self, features: pd.DataFrame) -> NDArray[np.float64]:
        values: NDArray[np.float64] = 5.0 + features["a"].to_numpy(dtype=np.float64)
        return values


class TestStore(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.folder = tempfile.TemporaryDirectory()
        self.directory = Path(self.folder.name)
        self.fitted = ss.FittedStrikeoutModel(
            tm.TotalRunsModel(Fixed(), 60.0), ("a",), pd.Series({"a": 0.5})
        )

    def tearDown(self) -> None:
        self.connection.close()
        self.folder.cleanup()

    def test_a_saved_model_round_trips_and_scores_raw_rows(self) -> None:
        holdout = tm.total_metrics([4, 6], [5.0, 5.5], 60.0)
        artifact = ss.save_strikeout_model(
            self.connection, self.fitted, name="strikeout test", training_seasons="2016-2022",
            training_rows=10, training_mean=4.9, holdout=holdout, directory=self.directory,
        )  # fmt: skip
        saved = ss.load_strikeout_model(
            self.connection, artifact.artifact_id, directory=self.directory
        )
        self.assertEqual(saved.artifact.test_rmse, holdout.rmse)
        self.assertEqual(saved.artifact.distribution_size, 60.0)
        rows = pd.DataFrame({"a": [1.0, np.nan]})
        np.testing.assert_allclose(ss.expected_strikeouts(saved.fitted, rows), [6.0, 5.5])
        self.assertEqual(
            ss.load_strikeout_artifacts(self.connection)["name"].tolist(), ["strikeout test"]
        )
        with self.assertRaisesRegex(ValueError, "missing"):
            ss.expected_strikeouts(saved.fitted, pd.DataFrame({"b": [1.0]}))

    def test_an_altered_file_is_refused(self) -> None:
        artifact = ss.save_strikeout_model(
            self.connection, self.fitted, name="strikeout test", training_seasons="2016-2022",
            training_rows=10, training_mean=4.9, directory=self.directory,
        )  # fmt: skip
        (self.directory / artifact.file_name).write_bytes(b"not the model")
        with self.assertRaises(ModelLoadError):
            ss.load_strikeout_model(self.connection, artifact.artifact_id, directory=self.directory)
        with self.assertRaises(ModelLoadError):
            ss.load_strikeout_model(self.connection, "unknown", directory=self.directory)

    def test_a_walk_forward_run_is_recorded_in_three_tables(self) -> None:
        features = pd.DataFrame({"a": np.arange(6.0)}, index=[10, 11, 12, 13, 14, 15])
        strikeouts = pd.Series([4, 5, 6, 3, 7, 5], index=features.index)
        seasons = pd.Series([2017, 2017, 2018, 2018, 2019, 2019], index=features.index)
        starts = pd.DataFrame(
            {"season": [2018, 2018, 2019, 2019], "label": [6, 3, 7, 5],
             "mean": [5.0, 5.2, 5.4, 5.1], "size": [60.0, 60.0, 70.0, 70.0]},
            index=[12, 13, 14, 15],
        )  # fmt: skip
        # both starters of game 101 and game 102
        keys = pd.DataFrame(
            {"game_pk": [100, 100, 101, 101, 102, 102], "pitcher_id": [1, 2, 3, 4, 5, 6]},
            index=features.index,
        )
        run = ss.record_strikeout_run(
            self.connection, name="strikeout walk-forward", features=features,
            strikeouts=strikeouts, seasons=seasons, keys=keys, starts=starts, config={"a": 1},
        )  # fmt: skip
        self.assertEqual(run.games, 4)
        self.assertAlmostEqual(run.mse, tm.squared_error(starts["label"], starts["mean"]))
        predictions = self.connection.execute(
            f"SELECT game_pk, pitcher_id, strikeouts FROM {ss.RUN_PREDICTIONS_TABLE} "
            "ORDER BY pitcher_id"
        ).fetchall()
        self.assertEqual(predictions, [(101, 3, 6), (101, 4, 3), (102, 5, 7), (102, 6, 5)])
        seasons_table = self.connection.execute(
            f"SELECT season, n_train FROM {ss.RUN_SEASONS_TABLE} ORDER BY season"
        ).fetchall()
        self.assertEqual(seasons_table, [(2018, 2), (2019, 4)])
        self.assertEqual(len(ss.load_strikeout_runs(self.connection)), 1)

    def test_bad_runs_are_refused_before_anything_is_written(self) -> None:
        starts = pd.DataFrame(
            {"season": [2018, 2018], "label": [4, 5], "mean": [5.0, 5.0], "size": [60.0, 60.0]},
            index=[0, 1],
        )
        features = pd.DataFrame({"a": [1.0, 2.0]})
        common = {"name": "bad", "features": features, "strikeouts": pd.Series([4, 5]),
                  "seasons": pd.Series([2018, 2018]), "config": {}}  # fmt: skip
        twice = pd.DataFrame({"game_pk": [1, 1], "pitcher_id": [7, 7]})
        with self.assertRaisesRegex(ValueError, "twice"):
            ss.record_strikeout_run(self.connection, keys=twice, starts=starts, **common)  # type: ignore[arg-type]
        nan_mean = starts.assign(mean=np.array([np.nan, 5.0]))
        keys = pd.DataFrame({"game_pk": [1, 1], "pitcher_id": [7, 8]})
        with self.assertRaisesRegex(ValueError, "positive"):
            ss.record_strikeout_run(self.connection, keys=keys, starts=nan_mean, **common)  # type: ignore[arg-type]
        wrong = starts.assign(label=np.array([9, 9]))
        with self.assertRaisesRegex(ValueError, "labels"):
            ss.record_strikeout_run(self.connection, keys=keys, starts=wrong, **common)  # type: ignore[arg-type]
        self.assertTrue(ss.load_strikeout_runs(self.connection).empty)


if __name__ == "__main__":
    unittest.main()
