"""Tests for src/strikeouts/strikeout_matchup_inputs.py on hand-made pitches and games.

No warehouse: the SQL runs in an in-memory DuckDB on a few pitches; the pandas steps run on small
frames whose every value is worked out by hand.
"""

from __future__ import annotations

import math
import unittest

import duckdb
import numpy as np
import pandas as pd

from src.strikeouts import strikeout_matchup_inputs as mi
from src.strikeouts import strikeout_windows
from tests.support import cell


def pitch_table(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute("CREATE SCHEMA silver")
    connection.execute(
        """CREATE TABLE silver.games AS SELECT * FROM (VALUES
           (1, 2024, TIMESTAMPTZ '2024-05-01 23:00:00+00')) AS t(game_pk, season, game_date)"""
    )
    connection.execute(
        """CREATE TABLE silver.pitches AS SELECT * FROM (VALUES
           (1, 10, 20, 'FF', 95.0, 'swinging_strike', NULL),
           (1, 10, 20, 'SI', 93.0, 'ball', NULL),
           (1, 10, 20, 'SL', 85.0, 'swinging_strike', 'strikeout'),
           (1, 10, 21, 'CH', 86.0, 'automatic_ball', NULL),
           (1, 10, 21, 'KN', 75.0, 'called_strike', NULL),
           (1, 10, 21, 'CU', 78.0, 'hit_into_play', 'single'),
           (1, 10, 21, 'FF', NULL, 'foul', 'truncated_pa'))
           AS t(game_pk, pitcher, batter, pitch_type, release_speed, description, events)"""
    )


class TestSql(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        pitch_table(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_pitcher_game_counts_classes_and_fastball_speed(self) -> None:
        row = self.connection.execute(mi.pitcher_games_sql()).df().iloc[0]
        # the automatic ball and the knuckleball are in no class; FF without a speed is a pitch
        self.assertEqual([int(row[f"n_{name}"]) for name in mi.PITCH_CLASSES], [2, 1, 0, 1, 1, 0])
        self.assertEqual(int(row["fastballs"]), 2)  # the speedless four-seamer has no speed
        self.assertAlmostEqual(float(row["fastball_speed_sum"]), 95.0 + 93.0)

    def test_plate_appearances_and_strikeouts_per_hitter(self) -> None:
        rows = self.connection.execute(mi.plate_appearances_sql()).df().set_index("batter_id")
        self.assertEqual((int(cell(rows, 20, "pa")), int(cell(rows, 20, "k"))), (1, 1))
        self.assertEqual(
            (int(cell(rows, 21, "pa")), int(cell(rows, 21, "k"))), (1, 0)
        )  # not truncated


def games(rows: list[tuple[object, ...]]) -> pd.DataFrame:
    """Pitcher-games: (game_pk, pitcher, season, day, counts by class..., fastballs, speed sum, counted)."""
    columns = ["game_pk", "pitcher_id", "season", "day", *mi.COUNT_COLUMNS, "counted"]
    frame = pd.DataFrame(rows, columns=columns)
    frame["game_start"] = pd.to_datetime(frame.pop("day"), utc=True)
    return strikeout_windows.in_time_order(frame, ["pitcher_id"])


class TestProfilesAndBands(unittest.TestCase):
    def test_velocity_bands_and_their_edges(self) -> None:
        speeds = pd.Series([91.99, 92.0, 93.99999999999999, 95.5, 96.0, np.nan])
        bands = mi.velo_band(speeds)
        self.assertEqual(bands[:5].tolist(), [0.0, 1.0, 2.0, 2.0, 3.0])  # 94 to rounding: band 2
        self.assertTrue(math.isnan(bands[5]))

    def test_profile_counts_this_season_and_last(self) -> None:
        rows = games(
            [
                (1, 7, 2023, "2023-06-01", 50, 0, 0, 50, 0, 0, 50, 4700.0, True),
                (2, 7, 2024, "2024-04-01", 30, 0, 0, 0, 30, 0, 30, 2850.0, True),
                (3, 7, 2024, "2024-04-07", 99, 0, 0, 0, 0, 0, 99, 9999.0, False),  # finished later
                (4, 7, 2024, "2024-04-12", 40, 0, 0, 0, 0, 40, 40, 3840.0, True),
            ]
        )
        through = mi.profile_counts(rows, include_game=True)
        before = mi.profile_counts(rows, include_game=False)
        # game 4: 2023 (100 pitches) + games 2 and 4 of 2024; game 3 adds nothing
        self.assertEqual(cell(through, 3, "n_four_seam"), 50 + 30 + 40)
        self.assertEqual(cell(before, 3, "n_four_seam"), 50 + 30)
        self.assertEqual(cell(before, 1, "n_four_seam"), 50)  # 2024 opener: last season only
        shaped = mi.profiles(through)
        self.assertAlmostEqual(cell(shaped, 3, "share_four_seam"), 120 / 240)
        self.assertAlmostEqual(cell(shaped, 3, "speed"), (4700 + 2850 + 3840) / 120)
        few = mi.profiles(mi.profile_counts(rows.iloc[[1]].reset_index(drop=True), True))
        self.assertTrue(few.isna().all(axis=None))  # 60 pitches: under the minimum


def synthetic_seasons(seed: int, last_season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pitcher-games of three arsenal types per hand, 2016 to ``last_season``."""
    rng = np.random.default_rng(seed)
    types = [(0.6, 0.0, 0.0, 0.3, 0.0, 0.1, 95.0), (0.1, 0.6, 0.0, 0.1, 0.1, 0.1, 92.0),
             (0.3, 0.0, 0.4, 0.0, 0.3, 0.0, 90.0)]  # fmt: skip
    rows, hands = [], []
    game = 0
    for pitcher in range(60):
        shape = types[pitcher % 3]
        hands.append((pitcher, "L" if pitcher < 30 else "R"))
        for season in range(2016, last_season + 1):
            game += 1
            counts = rng.multinomial(600, shape[:6])
            fastballs = counts[0] + counts[1]
            speed = shape[6] + rng.normal(0, 0.3)
            rows.append((game, pitcher, season, f"{season}-06-01", *counts, fastballs,
                         fastballs * speed, True))  # fmt: skip
    return games(rows), pd.DataFrame(hands, columns=["pitcher_id", "pitcher_hand"])


class TestGroups(unittest.TestCase):
    settings = mi.MatchupSettings(groups_per_hand=3)

    def test_the_fit_ignores_seasons_after_2021_and_orders_groups_by_speed(self) -> None:
        with_later, hands = synthetic_seasons(1, 2026)
        changed = with_later.copy()
        later = changed["season"] > mi.FIT_LAST_SEASON
        changed.loc[later, "n_curve"] = 500  # later seasons look nothing alike
        first = mi.fit_groups(with_later, hands, self.settings)
        second = mi.fit_groups(changed, hands, self.settings)
        for hand in mi.HANDS:
            np.testing.assert_allclose(first.centres[hand], second.centres[hand])
            speeds = first.centres[hand][:, -1]
            self.assertTrue(np.all(np.diff(speeds) > 0))

    def test_assignment_is_the_nearest_centre_with_the_hand_offset(self) -> None:
        seasons, hands = synthetic_seasons(2, 2021)
        groups = mi.fit_groups(seasons, hands, self.settings)
        shaped = pd.DataFrame(
            [[0.6, 0.0, 0.0, 0.3, 0.0, 0.1, 95.0], [0.3, 0.0, 0.4, 0.0, 0.3, 0.0, 90.0],
             [0.6, 0.0, 0.0, 0.3, 0.0, 0.1, 95.0], [np.nan] * 7],
            columns=list(mi.PROFILE_COLUMNS),
        )  # fmt: skip
        hand = pd.Series(["L", "L", "R", "R"])
        assigned = mi.assign_groups(shaped, hand, groups)
        self.assertEqual(assigned[0], 2.0)  # the fastest left-handed group
        self.assertEqual(assigned[1], 0.0)  # the slowest
        self.assertEqual(assigned[2], 5.0)  # right-handers come after the three left groups
        self.assertTrue(math.isnan(assigned[3]))


class TestHittersAndLineups(unittest.TestCase):
    def test_shrunk_rates_against_bands_and_groups(self) -> None:
        settings = mi.MatchupSettings(rate_prior=10.0, first_season_k_rate=0.2)
        plate = pd.DataFrame(
            {"game_pk": [1, 1, 2, 3], "batter_id": [5, 5, 5, 5], "pitcher_id": [70, 71, 70, 70],
             "season": 2016, "game_start": pd.to_datetime(
                 ["2016-05-01", "2016-05-01", "2016-05-02", "2016-05-03"], utc=True),
             "pa": [3, 1, 4, 2], "k": [2, 0, 1, 2], "counted": [True, True, False, True]}
        )  # fmt: skip
        labels = pd.DataFrame(
            {"game_pk": [1, 1, 2, 3], "pitcher_id": [70, 71, 70, 70], "band": [3.0, 0.0, 3.0, 3.0],
             "group": [8.0, np.nan, 8.0, 8.0]}
        )  # fmt: skip
        rates = mi.batter_rates(plate, labels, settings).set_index("game_pk")
        # game 3: games 1 (4 PA, 2 K) and 2 (finished later: nothing) before it
        overall = (2 + 10 * 0.2) / (4 + 10)
        self.assertAlmostEqual(cell(rates, 3, "overall"), overall)
        self.assertAlmostEqual(cell(rates, 3, "band_3"), (2 + 10 * overall) / (3 + 10))
        self.assertAlmostEqual(cell(rates, 3, "band_0"), (0 + 10 * overall) / (1 + 10))
        self.assertAlmostEqual(cell(rates, 3, "group_8"), (2 + 10 * overall) / (3 + 10))
        self.assertAlmostEqual(cell(rates, 3, "band_1"), overall)  # no PA: his own rate
        self.assertAlmostEqual(cell(rates, 1, "overall"), 0.2)  # first game: the league rate

    def test_lineup_means_use_the_starter_s_band_and_group_and_slot_weights(self) -> None:
        starters = pd.DataFrame(
            {
                "game_pk": [9, 9],
                "pitcher_id": [1, 2],
                "starter_velo_band": [2.0, np.nan],
                "starter_group": [4.0, 1.0],
            }
        )
        lineups = pd.DataFrame(
            {
                "game_pk": [9, 9, 9],
                "pitcher_id": [1, 1, 2],
                "batting_order": [1, 9, 1],
                "batter_id": [30, 31, 40],
            }
        )
        rates = pd.DataFrame(
            {"game_pk": 9, "batter_id": [30, 31, 40], "overall": [0.20, 0.30, 0.25],
             **{f"band_{b}": [0.1 * (b + 1), 0.05 * (b + 1), 0.2] for b in range(4)},
             **{f"group_{g}": [0.01 * g, 0.02 * g, 0.03 * g] for g in range(12)}}
        )  # fmt: skip
        out = mi.lineup_matchups(starters, lineups, rates)
        w1, w9 = strikeout_windows.SLOT_WEIGHTS[0], strikeout_windows.SLOT_WEIGHTS[8]
        overall = (w1 * 0.20 + w9 * 0.30) / (w1 + w9)
        band = (w1 * 0.3 + w9 * 0.15) / (w1 + w9)
        similar = (w1 * 0.04 + w9 * 0.08) / (w1 + w9)
        self.assertAlmostEqual(cell(out, 0, "lineup_k_vs_velo_band"), band)
        self.assertAlmostEqual(cell(out, 0, "lineup_velo_band_k_gap"), band - overall)
        self.assertAlmostEqual(cell(out, 0, "lineup_k_vs_similar"), similar)
        self.assertAlmostEqual(cell(out, 0, "lineup_similar_k_gap"), similar - overall)
        self.assertTrue(math.isnan(cell(out, 1, "lineup_k_vs_velo_band")))  # no band: missing
        self.assertAlmostEqual(cell(out, 1, "lineup_k_vs_similar"), 0.03)

    def test_the_starter_s_speed_and_profile_use_earlier_games_only(self) -> None:
        rows = games(
            [
                (1, 7, 2024, "2024-04-01", 100, 0, 0, 20, 0, 0, 100, 9400.0, True),
                (2, 7, 2024, "2024-04-06", 100, 0, 0, 20, 0, 0, 100, 9800.0, True),
            ]
        )
        seasons, hands = synthetic_seasons(3, 2021)
        groups = mi.fit_groups(seasons, hands, mi.MatchupSettings(groups_per_hand=3))
        starts = pd.DataFrame({"game_pk": [1, 2], "pitcher_id": [7, 7]})
        matched = mi.starter_matching(
            rows, starts, pd.DataFrame({"pitcher_id": [7], "pitcher_hand": ["R"]}), groups,
            mi.MatchupSettings(groups_per_hand=3),
        )  # fmt: skip
        self.assertTrue(math.isnan(cell(matched, 0, "starter_fastball_speed")))  # debut
        self.assertAlmostEqual(cell(matched, 1, "starter_fastball_speed"), 94.0)  # game 1 only
        self.assertEqual(cell(matched, 1, "starter_velo_band"), 2.0)
        self.assertFalse(math.isnan(cell(matched, 1, "starter_group")))  # 120 pitches before
        self.assertTrue(math.isnan(cell(matched, 0, "starter_group")))  # his own game not counted


class TestLineupSql(unittest.TestCase):
    def test_a_starter_faces_the_other_sides_lineup(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        connection.execute(
            """CREATE TABLE silver.game_boxscore AS
               SELECT 1 AS game_pk, 10 AS "homeSP_ID", 11 AS "awaySP_ID" """
        )
        connection.execute(
            """CREATE TABLE silver.lineup_actual AS SELECT * FROM (VALUES
               (1, TRUE, 1, 100), (1, FALSE, 1, 200)) AS t(game_pk, is_home, batting_order, mlbam_id)"""
        )
        faced = connection.execute(strikeout_windows.lineup_sql()).df()
        connection.close()
        self.assertEqual(
            dict(zip(faced["pitcher_id"], faced["batter_id"], strict=True)), {10: 200, 11: 100}
        )
