"""The backtest: what counts as later, the lineups, raw rates, and one whole made-up month."""

import unittest

import duckdb
import numpy as np
import pandas as pd

from src.lineup_optimizer import backtest, engine, hitter_model, inputs
from src.lineup_optimizer.evaluation import with_cutoffs
from tests.test_lineup_optimizer_engine import old_rules, random_lineups
from tests.test_lineup_optimizer_hitter_model import DRIFT, STATIC, simulate


class LaterGamesTests(unittest.TestCase):
    def test_next_month(self) -> None:
        for cutoff, expected in (
            ("2022-03-30", "2022-05-01"),
            ("2022-04-07", "2022-05-01"),
            ("2022-06-01", "2022-07-01"),
            ("2022-09-01", "2022-11-01"),
        ):
            self.assertEqual(
                backtest.next_month(pd.Timestamp(cutoff)), pd.Timestamp(expected), cutoff
            )

    def test_later_games_leave_out_the_month_and_stop_after_a_year(self) -> None:
        days = pd.to_datetime(
            ["2022-05-31", "2022-06-01", "2022-06-30", "2022-07-01", "2023-06-30", "2023-07-01"]
        )
        rows = pd.DataFrame({"day": days, "counted": True})
        found = backtest.later_games(rows, pd.Timestamp("2022-06-01"))
        self.assertEqual(found.index.tolist(), [3, 4])


class PiecesTests(unittest.TestCase):
    def test_raw_shares(self) -> None:
        later = pd.DataFrame(
            {"batter_id": [1, 1, 1, 1, 2, 2], "outcome": [0, 0, inputs.HOMER, 2, 1, 1]}
        )
        found = backtest.raw_chances(later, [2, 1, 9])
        np.testing.assert_array_equal(found[0], found[1])
        np.testing.assert_allclose(found[0, 0], [0, 1, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(found[0, 1], [0.5, 0, 0.25, 0, 0, 0, 0.25])
        np.testing.assert_allclose(found[0, 2].sum(), 1)
        self.assertAlmostEqual(found[0, 2, 0], 2 / 6)

    def test_used_order_is_the_order_listed(self) -> None:
        hitters, rules = random_lineups(1)[0], old_rules()
        orders = backtest.pick_orders(hitters, rules)
        self.assertEqual(orders[backtest.ORDERS.index("used")].tolist(), list(range(9)))
        runs = engine.expected_runs(np.stack([hitters[:, order] for order in orders]), rules)
        self.assertEqual(int(runs.argmax()), 0)

    def test_lineups_need_nine_different_starters(self) -> None:
        connection = duckdb.connect()
        connection.execute("""
            CREATE SCHEMA silver;
            CREATE TABLE silver.lineup_actual AS
            SELECT game AS game_pk, 2022 AS season, home AS is_home, 'T' AS team_code,
                   slot AS batting_order, if(game = 2 AND slot = 9, 102, 110 - slot) AS mlbam_id
            FROM range(1, 3) g(game), range(1, 10) s(slot), (VALUES (true), (false)) h(home)
        """)
        started = pd.DataFrame(
            {"game_pk": [1, 1, 2], "batter_home": [True, True, True], "pitcher_id": [5, 6, 5]}
        ).assign(venue_id=3, season=2022, cutoff=pd.Timestamp("2022-06-01"), day=0)
        found = backtest.load_lineups(connection, started, 2022, 2022)
        self.assertEqual(found["game_pk"].tolist(), [1])
        self.assertEqual(found["pitcher_id"].tolist(), [5])
        self.assertEqual(list(found["hitters"][0]), list(range(109, 100, -1)))


class JudgeTests(unittest.TestCase):
    def test_surprise_by_hand(self) -> None:
        rows = simulate(40_000, hitter_sd=0.6)
        past, later = rows[:20_000], rows[20_000:]
        spreads = dict.fromkeys(inputs.STEPS, DRIFT)
        fits = hitter_model.fit_all(hitter_model.group_cells(past), spreads, True, inputs.STEPS)
        draws = {step: fit.mode[:, None] for step, fit in fits.items()}
        found = backtest.later_surprise(fits, draws, later, [7, 12, 9999])
        np.testing.assert_allclose(found.sum(axis=1), 0, atol=1e-12)
        np.testing.assert_array_equal(found[2], 0)
        his, fit = later[later["batter_id"] == 12], fits["free"]
        odds = fit.center + fit.layout.design(his) @ fit.mode
        walks = (his["outcome"] == inputs.FREE).mean() - (1 / (1 + np.exp(-odds))).mean()
        self.assertAlmostEqual(found[1, inputs.FREE], walks)

    def test_impossible_chances_are_removed(self) -> None:
        found = backtest.possible(np.array([[0.7, 0.4, -0.1]]))
        np.testing.assert_allclose(found, [[0.7 / 1.1, 0.4 / 1.1, 0]])


class MonthTests(unittest.TestCase):
    def test_a_month_picks_from_the_past_and_scores_on_the_future(self) -> None:
        rows = with_cutoffs(simulate(60_000, hitter_sd=0.6))
        cutoff = pd.Timestamp("2015-06-01")
        random = np.random.default_rng(4)
        lineups = pd.DataFrame(
            {
                "game_pk": range(6),
                "batter_home": True,
                "team": list("AABBCC"),
                "hitters": [random.permutation(200)[:9].tolist() for _ in range(6)],
                "pitcher_id": [3, 4, 5, 6, 7, 999],
                "venue_id": 1,
                "season": 2015,
                "cutoff": cutoff,
                "day": pd.Timestamp("2015-06-20"),
            }
        )
        spreads = {
            "drift": dict.fromkeys(inputs.STEPS, DRIFT),
            "static": dict.fromkeys(inputs.STEPS, STATIC),
        }
        found = backtest.run_month(rows, lineups, spreads, old_rules())
        self.assertEqual(found["game_pk"].tolist(), [0, 1, 2, 3, 4])  # 999 never pitched
        self.assertTrue((found["claimed_best"] >= found["claimed_used"] - 1e-9).all())
        self.assertTrue((found["least_later_pa"] > 0).all())

        self.assertTrue((found["uncorrected_best"] != found["claimed_best"]).all())
        runs = found.filter(regex="_(best|sort|thumb|used)$").drop(columns="order_best")
        self.assertTrue((runs > 0).all(axis=None))

        # Changing the month up to and including the game's day must change nothing.
        inside = rows["day"].between(cutoff, pd.Timestamp("2015-06-20"))
        changed = rows.assign(outcome=rows["outcome"].where(~inside, inputs.HOMER))
        again = backtest.run_month(changed, lineups, spreads, old_rules())
        pd.testing.assert_frame_equal(found, again)

        # Changing the rest of the month must change only the judge that uses it.
        inside = rows["day"].between(pd.Timestamp("2015-06-21"), pd.Timestamp("2015-06-30"))
        changed = rows.assign(outcome=rows["outcome"].where(~inside, inputs.STRIKEOUT))
        again = backtest.run_month(changed, lineups, spreads, old_rules())
        others = [name for name in found if not str(name).startswith("month_")]
        pd.testing.assert_frame_equal(found[others], again[others])
        self.assertTrue((found["month_used"] != again["month_used"]).any())

        # Changing later games must change the scores but never the orders.
        later = rows["day"] >= pd.Timestamp("2015-07-01")
        changed = rows.assign(outcome=rows["outcome"].where(~later | (rows.index % 2 == 0), 0))
        again = backtest.run_month(changed, lineups, spreads, old_rules())
        self.assertEqual(found["order_best"].tolist(), again["order_best"].tolist())
        self.assertTrue((found["model_used"] != again["model_used"]).all())

        table = backtest.summary(found, every=True)
        self.assertEqual(len(table), len(backtest.JUDGES) * len(backtest.PAIRS))
        gain = (found["model_best"] - found["model_used"]).mean()
        self.assertAlmostEqual(table["runs a game"].iloc[0], gain)
        full = found.assign(least_later_pa=100, least_month_pa=np.array([19, 20, 30, 40, 50]))
        groups = backtest.by_group(full, "season").xs("lineups", axis=1, level=1)
        self.assertEqual(groups.to_numpy().tolist(), [[5, 5, 4]])
        self.assertEqual(backtest.summary(full)["lineups"].tolist(), [5] * 8 + [4] * 4)

        people = pd.DataFrame({"id": range(200), "name": [f"P{n}" for n in range(200)]})
        names = pd.concat([people.assign(role="hitter"), people.assign(role="pitcher")])
        shown = backtest.side_by_side(found.iloc[0], names)
        self.assertEqual(shown["team's order"].tolist(), [f"P{n}" for n in found["hitters"][0]])
        self.assertEqual(
            shown["tool's order"][0], f"P{found['hitters'][0][found['order_best'][0][0]]}"
        )
        self.assertIn("June 2015, against P3", backtest.headline(found.iloc[0], names))


if __name__ == "__main__":
    unittest.main()
