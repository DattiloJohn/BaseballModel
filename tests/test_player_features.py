"""Tests for gold.batter_game_stats and gold.pitcher_game_stats (src/players/player_features.py).

Synthetic in-memory tables keep the as-of arithmetic checkable by hand. These are the
player-grain analog of test_leakage.py: a game's features may use ONLY the player's
strictly-prior games.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd

from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.players import player_features as pf
from tests.support import create_game_spine, create_table, query_float, query_int, query_value

SEASON_2023 = pf.LEAGUE_SEASON_CONSTANTS[2023]


def _plate_appearance(
    batter: int, game_pk: int, date: str, event: str, woba_value: float, pitcher_hand: str
) -> dict[str, object]:
    """One PA-ending pitch (woba_denom = 1)."""
    pitch_type = "X" if event not in ("walk", "strikeout") else ("B" if event == "walk" else "S")
    # The fields below are the ones the batter rates read; NaN loads as NULL. A plate
    # appearance here is one pitch, not in the zone, and carries no batted-ball data.
    return {
        "batter": batter,
        "game_pk": game_pk,
        "game_date": date,
        "game_year": 2023,
        "events": event,
        "woba_value": woba_value,
        "woba_denom": 1,
        "type": pitch_type,
        "description": "hit_into_play" if pitch_type == "X" else "called_strike",
        "zone": 5.0,
        "stand": "R",
        "estimated_woba_using_speedangle": np.nan,
        "estimated_ba_using_speedangle": np.nan,
        "launch_speed": np.nan,
        "launch_angle": np.nan,
        "launch_speed_angle": np.nan,
        "hc_x": np.nan,
        "hc_y": np.nan,
        "p_throws": pitcher_hand,
    }


def _pitches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Game 1: single (0.888, vs R) + out (vs R) -> game wOBA 0.444
            _plate_appearance(1, 1, "2023-04-01", "single", 0.888, "R"),
            _plate_appearance(1, 1, "2023-04-01", "field_out", 0.0, "R"),
            # Game 2: HR (2.101, vs L) + out (vs L)
            _plate_appearance(1, 2, "2023-04-02", "home_run", 2.101, "L"),
            _plate_appearance(1, 2, "2023-04-02", "field_out", 0.0, "L"),
            # Game 3: walk (0.69, vs R)
            _plate_appearance(1, 3, "2023-04-03", "walk", 0.690, "R"),
        ]
    )


class TestSeasonConstants(unittest.TestCase):
    def test_every_loaded_season_has_a_constant_in_a_plausible_range(self) -> None:
        self.assertEqual(
            sorted(pf.LEAGUE_SEASON_CONSTANTS), [*range(2000, 2027)], "2020 is kept: it is isolated"
        )
        for season, constants in pf.LEAGUE_SEASON_CONSTANTS.items():
            with self.subTest(season=season):
                self.assertTrue(2.9 < constants.fip_constant < 3.3)
                self.assertTrue(0.3 < constants.league_woba < 0.34)


class TestBatterGameStats(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        create_table(self.connection, "silver.pitches", _pitches())
        create_game_spine(self.connection, _pitches())
        pf.build_batter_game_stats(self.connection)
        rows = self.connection.execute(
            "SELECT game_pk, pa_std, woba_std, woba_eb, woba_career, pa_vs_L, pa_vs_R, woba_vs_R "
            "FROM gold.batter_game_stats ORDER BY game_pk"
        ).fetchall()
        self.row_by_game = {row[0]: row for row in rows}

    def tearDown(self) -> None:
        self.connection.close()

    def test_first_game_season_to_date_is_null(self) -> None:
        self.assertIsNone(self.row_by_game[1][1])
        self.assertIsNone(self.row_by_game[1][2])

    def test_first_game_eb_falls_back_to_the_season_league_prior(self) -> None:
        # No season and no career data -> that season's league wOBA, not the flat fallback.
        self.assertAlmostEqual(self.row_by_game[1][3], SEASON_2023.league_woba, places=4)

    def test_second_game_uses_only_the_first(self) -> None:
        self.assertEqual(self.row_by_game[2][1], 2)
        self.assertAlmostEqual(self.row_by_game[2][2], 0.444, places=3)

    def test_third_game_accumulates_the_prior_two(self) -> None:
        self.assertEqual(self.row_by_game[3][1], 4)
        self.assertAlmostEqual(self.row_by_game[3][2], (0.888 + 2.101) / 4, places=3)

    def test_platoon_splits_are_as_of(self) -> None:
        # By game 3: vs R = game 1 (2 PA), vs L = game 2 (2 PA).
        self.assertEqual(self.row_by_game[3][5], 2)
        self.assertEqual(self.row_by_game[3][6], 2)
        self.assertAlmostEqual(self.row_by_game[3][7], 0.444, places=3)

    def test_career_prior_lags(self) -> None:
        career = query_float(
            self.connection, "SELECT woba_career FROM gold.batter_game_stats WHERE game_pk=2"
        )
        self.assertAlmostEqual(career, 0.444, places=3)


def _starter_box_scores() -> pd.DataFrame:
    """Three games for home starter 100, with numbers chosen for a hand-checkable FIP."""
    return pd.DataFrame(
        [
            {
                "game_pk": 1,
                "homeSP_ID": 100,
                "homeSP_IP": 6.0,
                "homeSP_K": 6,
                "homeSP_BB": 1,
                "homeSP_HR": 0,
                "homeSP_H": 4,
                "homeSP_ER": 1,
                "homeSP_PC": 95,
                "homeSP_STR": 62,
                "awaySP_ID": 200,
                "awaySP_IP": 5.0,
                "awaySP_K": 3,
                "awaySP_BB": 2,
                "awaySP_HR": 1,
                "awaySP_H": 6,
                "awaySP_ER": 3,
                "awaySP_PC": 88,
                "awaySP_STR": 55,
            },
            {
                "game_pk": 2,
                "homeSP_ID": 100,
                "homeSP_IP": 7.0,
                "homeSP_K": 8,
                "homeSP_BB": 0,
                "homeSP_HR": 2,
                "homeSP_H": 5,
                "homeSP_ER": 2,
                "homeSP_PC": 100,
                "homeSP_STR": 68,
                "awaySP_ID": 200,
                "awaySP_IP": 6.0,
                "awaySP_K": 5,
                "awaySP_BB": 1,
                "awaySP_HR": 0,
                "awaySP_H": 4,
                "awaySP_ER": 1,
                "awaySP_PC": 90,
                "awaySP_STR": 60,
            },
            {
                "game_pk": 3,
                "homeSP_ID": 100,
                "homeSP_IP": 5.0,
                "homeSP_K": 4,
                "homeSP_BB": 3,
                "homeSP_HR": 1,
                "homeSP_H": 7,
                "homeSP_ER": 4,
                "homeSP_PC": 92,
                "homeSP_STR": 54,
                "awaySP_ID": 200,
                "awaySP_IP": 6.0,
                "awaySP_K": 6,
                "awaySP_BB": 1,
                "awaySP_HR": 1,
                "awaySP_H": 5,
                "awaySP_ER": 2,
                "awaySP_PC": 94,
                "awaySP_STR": 61,
            },
        ]
    )


def _career_stuff(high: float, low: float) -> pd.DataFrame:
    """Career Stuff+ entering each start: none on debut, then ``high`` for 100, ``low`` for 200."""
    return pd.DataFrame(
        {
            "pitcher_id": [100, 100, 100, 200, 200, 200],
            "game_pk": [1, 2, 3, 1, 2, 3],
            "rolling_stuff_plus_career": [None, high, high, None, low, low],
        }
    )


class _PitcherStatsFixture(unittest.TestCase):
    """Builds ``gold.pitcher_game_stats`` from three starts per starter in ``season``."""

    season = 2023
    box_scores = _starter_box_scores()
    game_days: tuple[str, str, str] = ("04-01", "04-07", "04-13")
    """The day (MM-DD) of games 1, 2 and 3. A subclass reorders them against ``game_pk``."""

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        games = pd.DataFrame(
            [
                {"game_pk": game_pk, "local_date": f"{self.season}-{day}", "season": self.season}
                for game_pk, day in zip((1, 2, 3), self.game_days, strict=True)
            ]
        )
        games["game_date"] = pd.to_datetime(games["local_date"]) + pd.Timedelta(hours=19, minutes=5)
        # A minimal silver.pitches so the Statcast CTE runs. bb_type must be a real string
        # so DuckDB types the column VARCHAR (all-NULL would infer INT).
        pitches = pd.DataFrame(
            [
                {
                    "pitcher": 100,
                    "game_pk": 1,
                    "description": "called_strike",
                    "bb_type": "ground_ball",
                    "type": "X",
                    "launch_speed": 90.0,
                    "launch_speed_angle": 3,
                    "woba_denom": 1,
                    "woba_value": 0.0,
                    "estimated_woba_using_speedangle": 0.25,
                    "stand": "R",
                    "pitcher_days_since_prev_game": 5,
                }
            ]
        )
        create_table(self.connection, "silver.game_boxscore", self.box_scores)
        create_table(self.connection, "silver.games", games)
        create_table(self.connection, "silver.pitches", pitches)
        create_table(
            self.connection, "gold.pitcher_rolling_plus_metrics", _career_stuff(120.0, 80.0)
        )
        pf.build_pitcher_game_stats(self.connection)

    def tearDown(self) -> None:
        self.connection.close()


class TestPitcherGameStats(_PitcherStatsFixture):
    def test_first_start_fip_is_null(self) -> None:
        fip = query_value(
            self.connection,
            "SELECT fip_std FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=1",
        )
        self.assertIsNone(fip)

    def test_second_start_fip_uses_only_the_first(self) -> None:
        # Game 1: FIP = (13*0 + 3*1 - 2*6)/6 + FIP constant(2023) = -1.5 + constant
        fip = query_float(
            self.connection,
            "SELECT fip_std FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=2",
        )
        self.assertAlmostEqual(fip, -1.5 + SEASON_2023.fip_constant, places=2)

    def test_two_starters_per_game(self) -> None:
        starters = query_int(
            self.connection,
            "SELECT count(DISTINCT mlbam_id) FROM gold.pitcher_game_stats WHERE game_pk=2",
        )
        self.assertEqual(starters, 2)

    def test_xwoba_eb_falls_back_to_the_prior_on_debut(self) -> None:
        eb = query_float(
            self.connection,
            "SELECT xwoba_allowed_eb FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=1",
        )
        self.assertAlmostEqual(eb, SEASON_2023.league_woba, places=4)

    def test_days_rest_carried_from_pitches(self) -> None:
        days_rest = query_int(
            self.connection,
            "SELECT days_rest FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=1",
        )
        self.assertEqual(days_rest, 5)

    def test_stuff_priors_are_inert_without_training_season_starts(self) -> None:
        # every start is after the training seasons, so no slope is fitted
        differing = query_int(
            self.connection,
            "SELECT count(*) FROM gold.pitcher_game_stats WHERE k_pct_eb_stuff <> k_pct_eb "
            "OR bb_pct_eb_stuff <> bb_pct_eb OR xwoba_allowed_eb_stuff <> xwoba_allowed_eb",
        )
        self.assertEqual(differing, 0)


def _strikeout_heavy_box_scores() -> pd.DataFrame:
    """Starter 100 strikes out far more batters than 200 in the two starts with a Stuff+ history."""
    box_scores = _starter_box_scores()
    box_scores.loc[box_scores["game_pk"] == 3, "homeSP_K"] = 9
    return box_scores


class TestStuffInformedPriors(_PitcherStatsFixture):
    """In a training season, the high-Stuff+ starter strikes out more, so the K slope is > 0."""

    season = GRADER_LAST_TRAINING_SEASON
    box_scores = _strikeout_heavy_box_scores()

    def _column(self, column: str, pitcher: int, game: int) -> float:
        return query_float(
            self.connection,
            f"SELECT {column} FROM gold.pitcher_game_stats WHERE mlbam_id={pitcher} AND game_pk={game}",
        )

    def test_debut_without_stuff_history_keeps_the_league_prior(self) -> None:
        self.assertEqual(self._column("k_pct_eb_stuff", 100, 1), self._column("k_pct_eb", 100, 1))

    def test_better_stuff_raises_the_strikeout_prior(self) -> None:
        self.assertGreater(self._column("k_pct_eb_stuff", 100, 3), self._column("k_pct_eb", 100, 3))
        self.assertLess(self._column("k_pct_eb_stuff", 200, 3), self._column("k_pct_eb", 200, 3))


class TestDoubleheaderOrdering(unittest.TestCase):
    """The two games of a doubleheader are rolled in the order they were played.

    Game 500 is the early game (13:05) and has the larger ``game_pk``; game 400 is the late
    game (19:05). Ordering by ``game_pk`` would put game 400 first, so game 500's pre-game
    window would hold game 400's home run, which happened after it.
    """

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        pitches = pd.DataFrame(
            [
                _plate_appearance(7, 500, "2023-04-01", "single", 0.888, "R"),
                _plate_appearance(7, 400, "2023-04-01", "home_run", 2.101, "R"),
            ]
        )
        create_table(self.connection, "silver.pitches", pitches)
        create_game_spine(
            self.connection,
            pd.DataFrame(
                {
                    "game_pk": [500, 400],
                    "game_date": ["2023-04-01 13:05:00", "2023-04-01 19:05:00"],
                }
            ),
        )
        pf.build_batter_game_stats(self.connection)
        rows = self.connection.execute(
            "SELECT game_pk, woba_std, woba_r15 FROM gold.batter_game_stats ORDER BY game_pk"
        ).fetchall()
        self.row_by_game = {row[0]: row for row in rows}

    def tearDown(self) -> None:
        self.connection.close()

    def test_early_game_has_no_prior_games(self) -> None:
        # The late game's home run must not reach the early game's window.
        self.assertIsNone(self.row_by_game[500][1])
        self.assertIsNone(self.row_by_game[500][2])

    def test_late_game_sees_the_early_game_only(self) -> None:
        self.assertAlmostEqual(self.row_by_game[400][1], 0.888, places=4)
        self.assertAlmostEqual(self.row_by_game[400][2], 0.888, places=4)


class TestBatterPriorUsesEarlierSeasons(unittest.TestCase):
    """The wOBA prior is the hitter's earlier seasons; this season enters the season term only.

    One 2023 plate appearance (wOBA value 2.0), then two 2024 games. Before the second 2024
    game the season term holds the first 2024 game and the prior holds 2023 alone.
    """

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        pitches = pd.DataFrame(
            [
                _plate_appearance(7, 100, "2023-04-01", "home_run", 2.0, "R"),
                {**_plate_appearance(7, 200, "2024-04-01", "single", 0.9, "R"), "game_year": 2024},
                {**_plate_appearance(7, 300, "2024-04-02", "walk", 0.7, "R"), "game_year": 2024},
            ]
        )
        create_table(self.connection, "silver.pitches", pitches)
        create_game_spine(self.connection, pitches)
        pf.build_batter_game_stats(self.connection)
        self.woba_eb = query_float(
            self.connection, "SELECT woba_eb FROM gold.batter_game_stats WHERE game_pk = 300"
        )

    def tearDown(self) -> None:
        self.connection.close()

    def test_the_prior_holds_2023_and_the_season_term_holds_2024(self) -> None:
        league = pf.LEAGUE_SEASON_CONSTANTS[2024].league_woba
        career_weight = pf.PRIORS.career_stabilization_pa
        season_weight = pf.PRIORS.woba_stabilization_pa
        prior = (2.0 + league * career_weight) / (1 + career_weight)
        expected = (0.9 + prior * season_weight) / (1 + season_weight)
        self.assertAlmostEqual(self.woba_eb, expected, places=4)
        # a career prior would hold the first 2024 game too, counting it twice
        career_prior = (2.0 + 0.9 + league * career_weight) / (2 + career_weight)
        counted_twice = (0.9 + career_prior * season_weight) / (1 + season_weight)
        self.assertGreater(abs(counted_twice - expected), 0.001)


class TestPitcherPriorUsesEarlierSeasons(unittest.TestCase):
    """The xwOBA-allowed prior is the starter's earlier seasons; this season enters the season term.

    Starter 100 has Statcast plate appearances in each start: games 1 and 2 in 2023 (xwOBA
    0.5 + 0.3, then 0.9), games 3 and 4 in 2024 (0.1 each). Starter 200 has none, so every
    prior sum of his is NULL and his prior is the league rate.
    """

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        box_scores = _starter_box_scores()
        box_scores = pd.concat(
            [box_scores, box_scores.tail(1).assign(game_pk=4)], ignore_index=True
        )
        games = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4],
                "local_date": ["2023-04-01", "2023-04-07", "2024-04-01", "2024-04-07"],
                "season": [2023, 2023, 2024, 2024],
            }
        )
        games["game_date"] = pd.to_datetime(games["local_date"]) + pd.Timedelta(hours=19)
        expected_woba = {1: [0.5, 0.3], 2: [0.9], 3: [0.1], 4: [0.1]}
        pitches = pd.DataFrame(
            [
                {
                    "pitcher": 100,
                    "game_pk": game_pk,
                    "description": "hit_into_play",
                    "bb_type": "ground_ball",
                    "type": "X",
                    "launch_speed": 90.0,
                    "launch_speed_angle": 3,
                    "woba_denom": 1,
                    "woba_value": 0.0,
                    "estimated_woba_using_speedangle": value,
                    "stand": "R",
                    "pitcher_days_since_prev_game": 5,
                }
                for game_pk, values in expected_woba.items()
                for value in values
            ]
        )
        stuff = pd.DataFrame(
            {
                "pitcher_id": [100] * 4 + [200] * 4,
                "game_pk": [1, 2, 3, 4] * 2,
                "rolling_stuff_plus_career": [None] * 8,
            }
        )
        create_table(self.connection, "silver.game_boxscore", box_scores)
        create_table(self.connection, "silver.games", games)
        create_table(self.connection, "silver.pitches", pitches)
        create_table(self.connection, "gold.pitcher_rolling_plus_metrics", stuff)
        pf.build_pitcher_game_stats(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def _eb(self, pitcher: int, game_pk: int) -> float:
        return query_float(
            self.connection,
            "SELECT xwoba_allowed_eb FROM gold.pitcher_game_stats "
            f"WHERE mlbam_id={pitcher} AND game_pk={game_pk}",
        )

    def test_the_first_season_shrinks_toward_the_league(self) -> None:
        league = pf.LEAGUE_SEASON_CONSTANTS[2023].league_woba
        weight = pf.PRIORS.xwoba_stabilization_pa
        self.assertAlmostEqual(self._eb(100, 2), (0.8 + league * weight) / (2 + weight), places=4)

    def test_the_prior_holds_2023_and_the_season_term_holds_2024(self) -> None:
        league = pf.LEAGUE_SEASON_CONSTANTS[2024].league_woba
        career_weight = pf.PRIORS.career_stabilization_pa
        season_weight = pf.PRIORS.xwoba_stabilization_pa
        prior = (1.7 + league * career_weight) / (3 + career_weight)
        self.assertAlmostEqual(self._eb(100, 3), prior, places=4)
        self.assertAlmostEqual(
            self._eb(100, 4), (0.1 + prior * season_weight) / (1 + season_weight), places=4
        )

    def test_a_starter_without_statcast_keeps_the_league_prior(self) -> None:
        league = pf.LEAGUE_SEASON_CONSTANTS[2024].league_woba
        self.assertAlmostEqual(self._eb(200, 4), league, places=4)


class TestNoRangeFrames(unittest.TestCase):
    """DuckDB 1.5.4 at times summed a RANGE frame wrongly on several threads (2026-10-17)."""

    def test_the_player_tables_use_no_range_frame(self) -> None:
        for sql in (pf.batter_game_stats_sql(), pf.pitcher_game_stats_sql()):
            self.assertNotIn("RANGE BETWEEN", " ".join(sql.upper().split()))


class TestPitcherWindowsFollowFirstPitch(_PitcherStatsFixture):
    """Game 3 is played first and game 1 last, so ``game_pk`` runs against the order played."""

    game_days = ("04-13", "04-07", "04-01")

    def _starts_before(self, game_pk: int) -> int:
        return query_int(
            self.connection,
            f"SELECT starts_std FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk={game_pk}",
        )

    def test_the_first_game_played_has_no_earlier_start(self) -> None:
        self.assertEqual(self._starts_before(3), 0)
        fip = query_value(
            self.connection,
            "SELECT fip_std FROM gold.pitcher_game_stats WHERE mlbam_id=100 AND game_pk=3",
        )
        self.assertIsNone(fip)

    def test_the_last_game_played_sees_both_earlier_starts(self) -> None:
        self.assertEqual(self._starts_before(1), 2)


class TestBuildSources(unittest.TestCase):
    """A file that shapes the tables must be a build source, or a change to it goes unnoticed."""

    def test_the_batter_rate_module_marks_the_tables_stale(self) -> None:
        # batter_rates.py holds the rate SQL, the stabilization points and the league rates
        self.assertIn("src/players/batter_rates.py", pf.SOURCES)
        # the batter rates import the pull-side definition from statcast_aggregates.py
        self.assertIn("src/statcast/statcast_aggregates.py", pf.SOURCES)


class TestWeightedSlope(unittest.TestCase):
    def test_matches_weighted_least_squares(self) -> None:
        rows = pd.DataFrame(
            {"x": [90.0, 100.0, 110.0, 105.0], "w": [20.0, 25.0, 22.0, 30.0], "c": [3, 5, 7, 8]}
        )
        connection = duckdb.connect()
        slope = connection.execute(
            f"SELECT {pf.weighted_slope_sql('x', 'w', 'c', 'w > 0')} FROM rows"
        ).fetchone()
        connection.close()
        x, w, y = rows["x"].to_numpy(), rows["w"].to_numpy(), (rows["c"] / rows["w"]).to_numpy()
        x_bar, y_bar = np.average(x, weights=w), np.average(y, weights=w)
        expected = np.sum(w * (x - x_bar) * (y - y_bar)) / np.sum(w * (x - x_bar) ** 2)
        assert slope is not None
        self.assertAlmostEqual(float(slope[0]), float(expected), places=12)


if __name__ == "__main__":
    unittest.main()
