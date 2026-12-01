"""Tests for the batter Statcast rates (src/players/batter_rates.py) and their gold columns.

The synthetic batter's pitches are counted by hand, so each rate's numerator and denominator
are checkable. Every published value must come from games before the one it describes.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd

from src.players import batter_rates as br
from src.players import player_features as pf
from tests.support import create_game_spine, create_table

BATTER = 9


def _pitch(
    game_pk: int,
    game_date: str,
    game_year: int,
    *,
    description: str,
    zone: float,
    type_code: str = "B",
    woba_denom: int = 0,
    events: str | None = None,
    launch_speed: float = np.nan,
    launch_angle: float = np.nan,
    hc_x: float = np.nan,
    hc_y: float = np.nan,
    estimated_ba: float = np.nan,
) -> dict[str, object]:
    return {
        "batter": BATTER,
        "game_pk": game_pk,
        "game_date": game_date,
        "game_year": game_year,
        "description": description,
        "zone": zone,
        "type": type_code,
        "woba_denom": woba_denom,
        "woba_value": 0.0,
        "events": events,
        "stand": "R",
        "p_throws": "R",
        "launch_speed": launch_speed,
        "launch_angle": launch_angle,
        "launch_speed_angle": np.nan,
        "hc_x": hc_x,
        "hc_y": hc_y,
        "estimated_woba_using_speedangle": np.nan,
        "estimated_ba_using_speedangle": estimated_ba,
    }


def _game_one_pitches(game_pk: int, date: str, year: int) -> list[dict[str, object]]:
    """Five pitches in one game, counted by hand.

    * out of the zone (zone 12): a swinging strike (swing, whiff), then a ball (no swing)
    * in the zone (zone 5): a foul (swing), then a called strike (no swing; zone 2)
    * a fly ball to the pull side of a right-handed batter, 100 mph at 20 degrees, a single
      with an xBA of 0.300 (the only plate appearance that ends here: woba_denom = 1)
    """
    return [
        _pitch(game_pk, date, year, description="swinging_strike", zone=12.0),
        _pitch(game_pk, date, year, description="ball", zone=13.0),
        _pitch(game_pk, date, year, description="foul", zone=5.0),
        _pitch(game_pk, date, year, description="called_strike", zone=2.0),
        _pitch(
            game_pk,
            date,
            year,
            description="hit_into_play",
            zone=5.0,
            type_code="X",
            woba_denom=1,
            events="single",
            launch_speed=100.0,
            launch_angle=20.0,
            hc_x=100.0,
            hc_y=150.0,
            estimated_ba=0.300,
        ),
    ]


def _scored_pitches() -> pd.DataFrame:
    """Game 100 (2023) and game 200 (2023): the same five-pitch batter line twice."""
    rows = _game_one_pitches(100, "2023-04-01", 2023) + _game_one_pitches(200, "2023-04-02", 2023)
    return pd.DataFrame(rows)


class TestBatterRateDefinitions(unittest.TestCase):
    def test_rate_names_are_unique_and_snake_case(self) -> None:
        names = [rate.name for rate in br.BATTER_RATES]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(name == name.lower() for name in names))

    def test_every_count_is_a_known_per_game_count(self) -> None:
        for rate in br.BATTER_RATES:
            self.assertIn(rate.numerator, br.BATTER_COUNT_COLUMNS)
            self.assertIn(rate.denominator, br.BATTER_COUNT_COLUMNS)

    def test_unknown_count_is_rejected(self) -> None:
        bad = br.BatterRate(
            name="bad",
            numerator="not_a_count",
            denominator="pa",
            stabilization=10,
            stabilization_unit="PA",
            description="x",
        )
        with self.assertRaises(ValueError):
            br._validate_rate_inputs([bad])

    def test_rate_names_must_be_lower_snake_case(self) -> None:
        with self.assertRaises(ValueError):
            br.BatterRate(
                name="Chase%",
                numerator="swings",
                denominator="pitches",
                stabilization=1,
                stabilization_unit="pitch",
                description="x",
            )

    def test_league_table_covers_every_rate_and_no_extra(self) -> None:
        self.assertEqual(set(br.league_rate_names()), {rate.name for rate in br.BATTER_RATES})

    def test_missing_league_season_fails_loudly(self) -> None:
        with self.assertRaises(ValueError):
            br.require_league_seasons([2016, 2019, 2099])

    def test_league_values_are_plausible_rates(self) -> None:
        for season, rates in br.LEAGUE_BATTER_RATES.items():
            for name in ("k_pct", "bb_pct", "barrel_pct", "chase_pct", "whiff_pct", "xba"):
                value = getattr(rates, name)
                self.assertGreater(value, 0.0, f"{season} {name}")
                self.assertLess(value, 0.5, f"{season} {name}")
            self.assertGreater(rates.exit_velocity, 80.0, season)

    def test_league_cte_has_one_row_per_season(self) -> None:
        connection = duckdb.connect()
        connection.execute(f"WITH {br.league_rates_cte()} SELECT count(*) FROM lg_rates")
        count = connection.execute(
            f"WITH {br.league_rates_cte()} SELECT count(*) FROM lg_rates"
        ).fetchone()
        connection.close()
        assert count is not None
        self.assertEqual(count[0], len(br.LEAGUE_BATTER_RATES))


def _earlier_season_sum(games: pd.DataFrame, player: int, season: int) -> float | None:
    """The sum of ``x`` over ``player``'s games of seasons before ``season``; None without a value."""
    earlier = games.loc[(games["mlbam_id"] == player) & (games["season"] < season), "x"]
    return float(earlier.sum()) if earlier.notna().any() else None


class TestEarlierSeasonSums(unittest.TestCase):
    """``earlier_season_sums_sql``: each count over the player's earlier seasons, one row a season."""

    def setUp(self) -> None:
        # Player 1 plays 2019, 2021 (no 2020) and 2022; y is NULL in every 2019 game. Player 2
        # plays 2021 only.
        games = pd.DataFrame(
            {
                "mlbam_id": [1, 1, 1, 1, 1, 2, 2],
                "season": [2019, 2019, 2021, 2022, 2022, 2021, 2021],
                "x": [1.5, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
                "y": [None, None, 3, 5, 7, 11, 13],
                "counted": True,
            }
        )
        games["y"] = games["y"].astype("Int64")
        self.connection = duckdb.connect()
        create_table(self.connection, "games", games)
        sums = {"p_x": "x", "p_y": "y", "p_y_again": "y"}
        rows = self.connection.execute(
            f"SELECT mlbam_id, season, p_x, p_y, p_y_again "
            f"FROM ({br.earlier_season_sums_sql('games', sums)}) ORDER BY mlbam_id, season"
        ).fetchall()
        self.by_key = {(row[0], row[1]): row[2:] for row in rows}

    def tearDown(self) -> None:
        self.connection.close()

    def test_one_row_per_player_season(self) -> None:
        self.assertEqual(sorted(self.by_key), [(1, 2019), (1, 2021), (1, 2022), (2, 2021)])

    def test_first_season_has_no_earlier_sums(self) -> None:
        self.assertEqual(self.by_key[(1, 2019)], (None, None, None))
        self.assertEqual(self.by_key[(2, 2021)], (None, None, None))

    def test_a_later_season_sums_every_earlier_season_across_the_gap(self) -> None:
        self.assertAlmostEqual(self.by_key[(1, 2021)][0], 3.5)
        self.assertAlmostEqual(self.by_key[(1, 2022)][0], 7.5)

    def test_a_count_null_in_every_earlier_game_stays_null(self) -> None:
        self.assertIsNone(self.by_key[(1, 2021)][1])
        self.assertEqual(self.by_key[(1, 2022)][1], 3)

    def test_a_game_finished_later_adds_nothing(self) -> None:
        games = pd.DataFrame(
            {"mlbam_id": 1, "season": [2021, 2021, 2022], "x": [1.0, 100.0, 5.0],
             "counted": [True, False, True]}
        )  # fmt: skip
        create_table(self.connection, "late_games", games)
        rows = self.connection.execute(
            f"SELECT season, p_x FROM ({br.earlier_season_sums_sql('late_games', {'p_x': 'x'})}) "
            "ORDER BY season"
        ).fetchall()
        self.assertEqual(rows, [(2021, None), (2022, 1.0)])

    def test_one_count_can_feed_two_columns(self) -> None:
        for key, (_, y, y_again) in self.by_key.items():
            self.assertEqual(y, y_again, key)

    def test_matches_a_recomputation_and_the_range_frame_it_replaces(self) -> None:
        rng = np.random.default_rng(17)
        n = 400
        games = pd.DataFrame(
            {
                "mlbam_id": rng.integers(1, 9, n),
                "season": rng.choice([2016, 2017, 2019, 2021, 2022, 2024], n),
                "game_pk": np.arange(n),
                "x": np.where(rng.random(n) < 0.2, np.nan, rng.normal(0.3, 0.2, n)),
                "counted": True,
            }
        )
        create_table(self.connection, "random_games", games)
        rebuilt = self.connection.execute(
            f"SELECT mlbam_id, season, p_x "
            f"FROM ({br.earlier_season_sums_sql('random_games', {'p_x': 'x'})})"
        ).fetchall()
        self.assertEqual(len(rebuilt), len(games[["mlbam_id", "season"]].drop_duplicates()))
        # the frame it replaces, on one thread (where DuckDB 1.5.4 sums it correctly)
        self.connection.execute("SET threads = 1")
        range_rows = self.connection.execute(
            "SELECT DISTINCT mlbam_id, season, sum(x) OVER (PARTITION BY mlbam_id ORDER BY season "
            "RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) FROM random_games"
        ).fetchall()
        by_range = {(player, season): p_x for player, season, p_x in range_rows}
        for player, season, p_x in rebuilt:
            key = (player, season)
            expected = _earlier_season_sum(games, player, season)
            if expected is None:
                self.assertIsNone(p_x, key)
                self.assertIsNone(by_range[key], key)
            else:
                self.assertAlmostEqual(p_x, expected, places=9, msg=str(key))
                self.assertAlmostEqual(p_x, by_range[key], places=9, msg=str(key))


class TestPriorSumColumns(unittest.TestCase):
    def test_game_windows_hold_no_earlier_season_sum(self) -> None:
        for rate in br.BATTER_RATES:
            for item in br.window_sum_columns(rate):
                self.assertNotIn("w_prior", item)
                self.assertNotIn(" AS p_", item)

    def test_every_prior_sum_the_shrinkage_reads_is_produced(self) -> None:
        produced = br.rate_prior_sums()
        for rate in br.BATTER_RATES:
            prior = br.career_prior_sql(rate, "lg")
            for column, count in br.prior_sums(rate).items():
                self.assertIn(column, prior)
                self.assertEqual(produced[column], count)
        self.assertEqual(len(produced), 2 * len(br.BATTER_RATES))


class TestBatterRateColumns(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        create_table(self.connection, "silver.pitches", _scored_pitches())
        create_game_spine(
            self.connection,
            pd.DataFrame({"game_pk": [100, 200], "game_date": ["2023-04-01", "2023-04-02"]}),
        )
        pf.build_batter_game_stats(self.connection)
        self.row_100 = (
            self.connection.execute("SELECT * FROM gold.batter_game_stats WHERE game_pk = 100")
            .df()
            .iloc[0]
        )
        self.row_200 = (
            self.connection.execute("SELECT * FROM gold.batter_game_stats WHERE game_pk = 200")
            .df()
            .iloc[0]
        )

    def tearDown(self) -> None:
        self.connection.close()

    def test_first_game_has_no_prior_values(self) -> None:
        for name in ("chase_pct", "zswing_pct", "whiff_pct", "exit_velocity", "xba"):
            self.assertTrue(pd.isna(self.row_100[f"{name}_std"]), name)
            self.assertTrue(pd.isna(self.row_100[f"{name}_r15"]), name)

    def test_rates_are_the_hand_counted_values_of_the_prior_game(self) -> None:
        self.assertAlmostEqual(self.row_200["chase_pct_std"], 1 / 2, places=4)
        # three in-zone pitches (zones 5, 2, 5): two swings (the foul and the batted ball)
        self.assertAlmostEqual(self.row_200["zswing_pct_std"], 2 / 3, places=4)
        self.assertAlmostEqual(self.row_200["whiff_pct_std"], 1 / 3, places=4)
        self.assertAlmostEqual(self.row_200["swing_pct_std"], 3 / 5, places=4)
        self.assertAlmostEqual(self.row_200["exit_velocity_std"], 100.0, places=2)
        self.assertAlmostEqual(self.row_200["sweet_spot_pct_std"], 1.0, places=4)
        self.assertAlmostEqual(self.row_200["pull_air_pct_std"], 1.0, places=4)
        self.assertAlmostEqual(self.row_200["xba_std"], 0.300, places=4)

    def test_rolling_windows_equal_the_season_for_a_short_history(self) -> None:
        self.assertAlmostEqual(self.row_200["chase_pct_r30"], self.row_200["chase_pct_std"])
        self.assertAlmostEqual(self.row_200["chase_pct_career"], self.row_200["chase_pct_std"])

    def test_empirical_bayes_shrinks_toward_the_league_rate(self) -> None:
        # Both games are in 2023, so there is no earlier season: the prior is the league rate,
        # and the same season's games enter only the season term (not the prior too).
        league = br.LEAGUE_BATTER_RATES[2023]
        k = 48.0
        expected = (1 + league.chase_pct * k) / (2 + k)
        self.assertAlmostEqual(self.row_200["chase_pct_eb"], expected, places=4)
        self.assertGreater(self.row_200["chase_pct_eb"], league.chase_pct)
        self.assertLess(self.row_200["chase_pct_eb"], 0.5)

    def test_swing_rate_counts_pitches_that_do_not_end_a_plate_appearance(self) -> None:
        # four of the five pitches end no plate appearance; swing% uses all five
        self.assertAlmostEqual(self.row_200["swing_pct_std"], 3 / 5, places=4)

    def test_season_reset_keeps_the_career(self) -> None:
        # a 2024 game for the same batter: season restarts, career continues
        pitches_2024 = pd.DataFrame(_game_one_pitches(300, "2024-04-01", 2024))
        self.connection.register("_extra_pitches", pitches_2024)
        self.connection.execute("INSERT INTO silver.pitches SELECT * FROM _extra_pitches")
        self.connection.unregister("_extra_pitches")
        # the spine replaces silver.games, so it lists every game
        create_game_spine(
            self.connection,
            pd.DataFrame(
                {
                    "game_pk": [100, 200, 300],
                    "game_date": ["2023-04-01", "2023-04-02", "2024-04-01"],
                }
            ),
        )
        pf.build_batter_game_stats(self.connection)
        row = self.connection.execute(
            "SELECT chase_pct_std, chase_pct_career FROM gold.batter_game_stats WHERE game_pk = 300"
        ).fetchone()
        assert row is not None
        self.assertIsNone(row[0])
        self.assertAlmostEqual(row[1], 0.5, places=4)


class TestSacrificeBuntsAreNotBattedBalls(unittest.TestCase):
    """A sacrifice bunt is in play but ends no plate appearance, so no batted-ball rate counts it."""

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        bunt = _pitch(
            100, "2023-04-01", 2023, description="hit_into_play", zone=5.0, type_code="X",
            woba_denom=0, events=None, launch_speed=60.0, launch_angle=-30.0,
            hc_x=120.0, hc_y=150.0, estimated_ba=np.nan,
        )  # fmt: skip
        pitches = pd.DataFrame([*_game_one_pitches(100, "2023-04-01", 2023), bunt])
        pitches = pitches.copy()
        pitches.loc[pitches.index[-1], "launch_speed_angle"] = 1.0
        create_table(self.connection, "silver.pitches", pitches)
        create_game_spine(self.connection, pd.DataFrame({"game_pk": [100, 200],
                          "game_date": ["2023-04-01", "2023-04-02"]}))  # fmt: skip
        extra = pd.DataFrame(_game_one_pitches(200, "2023-04-02", 2023))
        self.connection.register("_later", extra)
        self.connection.execute("INSERT INTO silver.pitches SELECT * FROM _later")
        self.connection.unregister("_later")
        pf.build_batter_game_stats(self.connection)
        row = self.connection.execute(
            "SELECT exit_velocity_std, barrel_pct_std, hardhit_pct_std, sweet_spot_pct_std, "
            "pull_air_pct_std FROM gold.batter_game_stats WHERE game_pk = 200"
        ).fetchone()
        assert row is not None
        self.row_200: tuple[float, ...] = tuple(float(value) for value in row)

    def tearDown(self) -> None:
        self.connection.close()

    def test_exit_velocity_ignores_the_bunt(self) -> None:
        # game 100's batted ball is the single at 100 mph; the 60 mph bunt is excluded
        self.assertAlmostEqual(self.row_200[0], 100.0, places=2)

    def test_batted_ball_rates_ignore_the_bunt(self) -> None:
        # one batted ball in game 100, a barrel-free single: barrel 0, hard-hit 1, sweet 1, pull 1
        self.assertAlmostEqual(self.row_200[1], 0.0, places=4)
        self.assertAlmostEqual(self.row_200[2], 1.0, places=4)
        self.assertAlmostEqual(self.row_200[3], 1.0, places=4)
        self.assertAlmostEqual(self.row_200[4], 1.0, places=4)


class TestPriorUsesEarlierSeasonsOnly(unittest.TestCase):
    """A later season's prior is the career through the previous seasons, not the current one."""

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        pitches = pd.DataFrame(
            _game_one_pitches(100, "2023-04-01", 2023)
            + _game_one_pitches(200, "2023-04-02", 2023)
            + _game_one_pitches(300, "2024-04-01", 2024)
        )
        create_table(self.connection, "silver.pitches", pitches)
        create_game_spine(
            self.connection,
            pd.DataFrame(
                {
                    "game_pk": [100, 200, 300],
                    "game_date": ["2023-04-01", "2023-04-02", "2024-04-01"],
                }
            ),
        )
        pf.build_batter_game_stats(self.connection)
        row = self.connection.execute(
            "SELECT chase_pct_eb FROM gold.batter_game_stats WHERE game_pk = 300"
        ).fetchone()
        assert row is not None
        self.eb_2024: float = float(row[0])

    def tearDown(self) -> None:
        self.connection.close()

    def test_the_2024_prior_is_the_2023_rate(self) -> None:
        # 2023's two games: 2 out-of-zone swings in 4 out-of-zone pitches; the 2024 season has no
        # game yet, so its season term is empty and the estimate is the prior alone.
        league = br.LEAGUE_BATTER_RATES[2024]
        k = 48.0
        prior = (2 + league.chase_pct * k) / (4 + k)
        self.assertAlmostEqual(self.eb_2024, prior, places=4)


class TestStrikeoutOnlyWindowReadsZero(unittest.TestCase):
    """A window whose only at-bat is a strikeout has an expected batting average of 0, not no value."""

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        strikeout = _pitch(
            100, "2023-04-01", 2023, description="swinging_strike", zone=5.0, type_code="S",
            woba_denom=1, events="strikeout",
        )  # fmt: skip
        pitches = pd.DataFrame([strikeout, *_game_one_pitches(200, "2023-04-02", 2023)])
        create_table(self.connection, "silver.pitches", pitches)
        create_game_spine(
            self.connection,
            pd.DataFrame({"game_pk": [100, 200], "game_date": ["2023-04-01", "2023-04-02"]}),
        )
        pf.build_batter_game_stats(self.connection)
        row = self.connection.execute(
            "SELECT xba_std, xba_r15, xba_career FROM gold.batter_game_stats WHERE game_pk = 200"
        ).fetchone()
        assert row is not None
        self.row_200 = row

    def tearDown(self) -> None:
        self.connection.close()

    def test_the_next_game_reads_zero(self) -> None:
        for value in self.row_200:
            self.assertIsNotNone(value)
            self.assertAlmostEqual(float(value), 0.0, places=4)


class TestPlaysWithoutAWobaDenominator(unittest.TestCase):
    """Savant sends some strikeouts and walks with no wOBA denominator: counts keep them, wOBA not."""

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        first = [
            _pitch(100, "2023-04-01", 2023, description="swinging_strike", zone=5.0,
                   type_code="S", events="strikeout"),
            _pitch(100, "2023-04-01", 2023, description="ball", zone=13.0, events="walk"),
            _pitch(100, "2023-04-01", 2023, description="hit_into_play", zone=5.0,
                   type_code="X", events="field_out", launch_speed=80.0, launch_angle=40.0),
        ]  # fmt: skip
        for row in first:
            row["woba_denom"] = np.nan
            row["woba_value"] = 0.7 if row["events"] == "walk" else 0.0
        pitches = pd.DataFrame([*first, *_game_one_pitches(200, "2023-04-02", 2023)])
        create_table(self.connection, "silver.pitches", pitches)
        create_game_spine(
            self.connection,
            pd.DataFrame({"game_pk": [100, 200], "game_date": ["2023-04-01", "2023-04-02"]}),
        )
        pf.build_batter_game_stats(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_the_strikeout_and_walk_count_but_not_the_untracked_out(self) -> None:
        row = self.connection.execute(
            "SELECT pa_std, k_pct_std, bb_pct_std, woba_std, xba_std FROM gold.batter_game_stats "
            "WHERE game_pk = 200"
        ).fetchone()
        assert row is not None
        self.assertEqual(int(row[0]), 2)  # the strikeout and the walk; not the out
        self.assertAlmostEqual(float(row[1]), 0.5, places=4)
        self.assertAlmostEqual(float(row[2]), 0.5, places=4)
        self.assertIsNone(row[3])  # no wOBA denominator yet
        self.assertAlmostEqual(float(row[4]), 0.0, places=4)  # the strikeout is an at-bat


class TestZoneAndSweetSpotBoundaries(unittest.TestCase):
    """Zones 1-9 are in the zone and 11-14 out of it; launch angles 8 and 32 are in the sweet spot."""

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        unzoned = float("nan")

        def batted(launch_angle: float) -> dict[str, object]:
            return _pitch(
                100, "2023-04-01", 2023, description="hit_into_play", zone=unzoned, type_code="X",
                woba_denom=1, events="field_out", launch_speed=90.0, launch_angle=launch_angle,
            )  # fmt: skip

        pitches = pd.DataFrame(
            [
                _pitch(100, "2023-04-01", 2023, description="foul", zone=9.0),
                _pitch(100, "2023-04-01", 2023, description="called_strike", zone=1.0),
                _pitch(100, "2023-04-01", 2023, description="swinging_strike", zone=11.0),
                _pitch(100, "2023-04-01", 2023, description="ball", zone=14.0),
                _pitch(100, "2023-04-01", 2023, description="foul", zone=unzoned),
                batted(8.0),
                batted(32.0),
                batted(7.0),
                batted(33.0),
                *_game_one_pitches(200, "2023-04-02", 2023),
            ]
        )
        create_table(self.connection, "silver.pitches", pitches)
        create_game_spine(
            self.connection,
            pd.DataFrame({"game_pk": [100, 200], "game_date": ["2023-04-01", "2023-04-02"]}),
        )
        pf.build_batter_game_stats(self.connection)
        row = self.connection.execute(
            "SELECT zswing_pct_std, chase_pct_std, sweet_spot_pct_std "
            "FROM gold.batter_game_stats WHERE game_pk = 200"
        ).fetchone()
        assert row is not None
        self.zone_swing, self.chase, self.sweet_spot = (float(value) for value in row)

    def tearDown(self) -> None:
        self.connection.close()

    def test_zone_nine_is_in_the_zone(self) -> None:
        # in the zone: the zone-9 foul (a swing) and the zone-1 called strike; the unzoned foul is neither
        self.assertAlmostEqual(self.zone_swing, 1 / 2, places=4)

    def test_zones_eleven_and_fourteen_are_out_of_the_zone(self) -> None:
        self.assertAlmostEqual(self.chase, 1 / 2, places=4)

    def test_eight_and_thirty_two_degrees_are_in_the_sweet_spot(self) -> None:
        # 8 and 32 degrees count; 7 and 33 do not
        self.assertAlmostEqual(self.sweet_spot, 2 / 4, places=4)


if __name__ == "__main__":
    unittest.main()
