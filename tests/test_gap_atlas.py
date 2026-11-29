import unittest
from datetime import date

import numpy as np
import pandas as pd
from scipy import stats

from src.modeling import gap_atlas as ga


def context(rows: int = 6) -> pd.DataFrame:
    """Six 2021 games, each built to fall in known situations."""
    frame = pd.DataFrame(
        {
            "game_pk": np.arange(1, rows + 1),
            "local_date": [date(2021, 4, 10), date(2021, 5, 2), date(2021, 7, 30),
                           date(2021, 7, 31), date(2021, 9, 5), date(2021, 10, 1)],
            "season": 2021,
            "home_team_id": [115, 110, 111, 112, 113, 114],
            "away_team_id": [120, 121, 133, 134, 135, 136],
            "doubleheader": [False, True, False, False, False, False],
            "weather_temp_dome": [0, 0, 1, 0, 0, 0],
            "weather_temp_cold": [1, 0, 0, 0, 0, 0],
            "weather_temp_hot": [0, 0, 0, 1, 0, 0],
            "weather_wind_out_strong": [0, 1, 0, 0, 0, 0],
            "weather_wind_in_strong": [0, 0, 0, 0, 1, 0],
            "home_day_after_night": [0, 1, 0, 0, 0, 0],
            "away_day_after_night": [0, 0, 1, 0, 0, 0],
            # home: debut (no career innings), returning, opener, short rest, normal, normal
            "home_starts": [0, 4, 6, 5, 10, 10],
            "home_ip": [np.nan, 24.0, 15.0, 30.0, 60.0, 60.0],
            "home_ip_career": [np.nan, 300.0, 200.0, 400.0, 500.0, 500.0],
            "home_days_rest": [np.nan, 25, 5, 3, 5, 5],
            # away: normal, normal, normal, normal, debut, debut
            "away_starts": [10, 10, 10, 10, 1, 2],
            "away_ip": [60.0, 60.0, 60.0, 60.0, 5.0, 10.0],
            "away_ip_career": [500.0, 500.0, 500.0, 500.0, 5.0, 10.0],
            "away_days_rest": [5, 5, 5, 5, 5, 5],
        }
    )  # fmt: skip
    return frame


def games() -> pd.DataFrame:
    index = pd.Index(np.arange(1, 7), name="game_pk")
    return pd.DataFrame(
        {
            "market": [0.70, 0.50, 0.30, 0.52, 0.45, 0.60],
            "model": [0.62, 0.51, 0.42, 0.55, 0.39, 0.61],
            "label": [1, 0, 0, 1, 1, 0],
        },
        index=index,
    )


class TestSeasons(unittest.TestCase):
    def test_only_choosing_seasons_with_a_market(self) -> None:
        ga.check_seasons([2021])
        for bad in ([2019], [2022], [2021, 2024], []):
            with self.assertRaises(ValueError):
                ga.check_seasons(bad)


class TestSituations(unittest.TestCase):
    def setUp(self) -> None:
        self.flags = ga.situation_flags(context(), games(), moneyline=True)

    def test_starters_are_flagged_by_side(self) -> None:
        f = self.flags
        self.assertEqual(f["debut starter"].tolist(), [1, 0, 0, 0, -1, -1])
        self.assertEqual(f["returning starter"].tolist(), [0, 1, 0, 0, 0, 0])
        self.assertEqual(f["opener or bulk game"].tolist(), [0, 0, 1, 0, 0, 0])
        self.assertEqual(f["short rest"].tolist(), [0, 0, 0, 1, 0, 0])

    def test_innings_summed_from_thirds_are_rounded(self) -> None:
        frame = context()
        thirds = 14.999999999999998  # 15 innings as gold.pitcher_game_stats stores some of them
        frame.loc[0, "home_ip_career"] = thirds
        flags = ga.situation_flags(frame, games(), moneyline=True)
        self.assertEqual(flags["debut starter"].iloc[0], 0)

    def test_both_sides_in_a_situation_are_marked_two(self) -> None:
        sided = ga._sided(pd.Series([True, True, False]), pd.Series([True, False, True]))
        self.assertEqual(sided.tolist(), [2, 1, -1])

    def test_calendar_setting_and_market(self) -> None:
        f = self.flags
        self.assertEqual(f["April"].tolist(), [1, 0, 0, 0, 0, 0])
        self.assertEqual(f["September"].tolist(), [0, 0, 0, 0, 1, 1])
        self.assertEqual(
            f["after the deadline"].tolist(), [0, 0, 0, 1, 1, 1]
        )  # 30 July is not after
        self.assertEqual(f["doubleheader"].tolist(), [0, 1, 0, 0, 0, 0])
        self.assertEqual(f["Coors Field"].tolist(), [1, 0, 0, 0, 0, 0])
        self.assertEqual(f["day after night"].tolist(), [0, 1, 1, 0, 0, 0])
        self.assertEqual(f["big favourite"].tolist(), [1, 0, -1, 0, 0, 0])
        self.assertEqual(f["coin flip"].tolist(), [0, 1, 0, 1, 1, 0])
        # model 0.42 vs market 0.30: 12 points apart, in favour of the home side
        self.assertEqual(f["disagree 10%+"].tolist(), [0, 0, 1, 0, 0, 0])
        self.assertEqual(f["disagree 5%+"].tolist(), [-1, 0, 1, 0, -1, 0])

    def test_totals_have_no_sides_and_no_favourites(self) -> None:
        flags = ga.situation_flags(context(), games(), moneyline=False)
        self.assertNotIn("big favourite", flags.columns)
        self.assertNotIn("coin flip", flags.columns)
        self.assertEqual(flags["debut starter"].tolist(), [1, 0, 0, 0, 1, 1])
        self.assertTrue(flags.isin([0, 1]).all().all())


class TestGaps(unittest.TestCase):
    def setUp(self) -> None:
        generator = np.random.default_rng(2)
        rows = 600
        market = generator.uniform(0.3, 0.7, rows)
        self.games = pd.DataFrame(
            {"market": market, "model": np.clip(market + generator.normal(0, 0.04, rows), 0.05, 0.95),
             "label": (generator.uniform(size=rows) < market).astype(int)},
            index=pd.Index(np.arange(rows), name="game_pk"),
        )  # fmt: skip
        self.flag = pd.Series(np.where(np.arange(rows) % 3 == 0, -1, 0), index=self.games.index)
        self.flag[self.games.index % 3 == 1] = 1
        self.days = (np.arange(rows) // 4).astype(np.int64)

    def test_gap_excess_and_lean_match_a_direct_computation(self) -> None:
        g, f = self.games, self.flag
        result = ga.situation_gap(g, f, self.days)
        d = (g.model - g.label) ** 2 - (g.market - g.label) ** 2
        inside = f != 0
        self.assertEqual(result.games, int(inside.sum()))
        self.assertAlmostEqual(result.gap, d[inside].mean())
        self.assertAlmostEqual(result.excess, d[inside].mean() - d[~inside].mean())
        self.assertAlmostEqual(result.lean, (f * (g.model - g.market))[inside].mean())
        self.assertAlmostEqual(result.disagreement, (g.model - g.market).abs()[inside].mean())
        self.assertLess(result.gap_low, result.gap)
        self.assertGreater(result.gap_high, result.gap)
        self.assertLess(result.excess_low, result.excess)

    def test_a_lean_needs_enough_one_sided_games(self) -> None:
        few = self.flag.where(self.flag == 0, 2)
        few.iloc[:5] = 1
        self.assertTrue(np.isnan(ga.situation_gap(self.games, few, self.days).lean))

    def test_the_bootstrap_centres_on_the_estimate(self) -> None:
        difference = np.random.default_rng(1).normal(0.01, 0.05, 2000)
        inside = np.arange(2000) % 2 == 0
        codes = (np.arange(2000) // 5).astype(np.int64)
        means, excess = ga.day_bootstrap(difference, inside, codes)
        self.assertAlmostEqual(means.mean(), difference[inside].mean(), places=3)
        self.assertAlmostEqual(
            excess.mean(), difference[inside].mean() - difference[~inside].mean(), places=3
        )

    def test_small_situations_are_left_out_of_the_table(self) -> None:
        flags = pd.DataFrame(
            {"all games": 1, "rare": (self.games.index < 10).astype(int)}, index=self.games.index
        )
        dates = pd.Series(pd.Timestamp("2021-06-01") + pd.to_timedelta(self.days, unit="D"),
                          index=self.games.index)  # fmt: skip
        table = ga.gap_table(self.games, flags, dates)
        self.assertEqual(list(table.index), ["all games"])


class TestOverChance(unittest.TestCase):
    def test_half_and_whole_run_lines(self) -> None:
        mean, size = np.array([8.5, 8.5]), np.array([10.0, 10.0])
        chances = ga.over_chance(mean, size, np.array([8.5, 8.0]))
        success = 10.0 / 18.5
        self.assertAlmostEqual(chances[0], stats.nbinom.sf(8, 10.0, success))
        over, under = stats.nbinom.sf(8, 10.0, success), stats.nbinom.cdf(7, 10.0, success)
        self.assertAlmostEqual(chances[1], over / (over + under))


class TestSql(unittest.TestCase):
    def test_queries_name_their_seasons_and_sources(self) -> None:
        self.assertIn("IN (2021)", ga.context_sql([2021]))
        self.assertIn("archive.platinum_game_odds", ga.moneyline_market_sql([2021]))
        self.assertIn("archive.platinum_game_spread_total", ga.total_market_sql([2021]))
        sql = ga.saved_predictions_sql("meta.t", "abc", "probability", [2021])
        self.assertIn("run_id = 'abc'", sql)


if __name__ == "__main__":
    unittest.main()
