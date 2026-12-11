"""Tests for src/strikeouts/strikeout_features.py.

Hand-made starts, appearances and lineups, and an in-memory DuckDB holding a few pitches: no
warehouse file, no network.
"""

from __future__ import annotations

import unittest
import unittest.mock
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from src.features.feature_sets import FeatureLeakageError, FeatureSet
from src.strikeouts import strikeout_features as sf
from src.strikeouts import strikeout_windows

COUNTS = [c for c in sf.START_COUNT_COLUMNS if c not in ("pitches", "outs")]


def cell(frame: pd.DataFrame, key: object, column: str) -> float:
    """One value of ``frame`` as a number."""
    return float(cast("float", frame.at[key, column]))


def number(value: object) -> float:
    """A scalar pandas gives back, as a number."""
    return float(cast("float", value))


def start_lines(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Start lines with every count column, defaults filled in."""
    defaults: dict[str, object] = {
        "is_home": True, "team_id": 1, "opponent_team_id": 2, "season": 2024,
        "pitches": 90, "outs": 18, "strikeouts": 5, "counted": True,
        **{column: 0 for column in COUNTS},
    }  # fmt: skip
    frame = pd.DataFrame([{**defaults, **row} for row in rows])
    frame["game_start"] = pd.to_datetime(frame["game_start"], utc=True)
    frame["local_date"] = frame["game_start"].dt.tz_convert("America/New_York").dt.date
    return frame


class TestLaggedWindowSums(unittest.TestCase):
    def setUp(self) -> None:
        self.values = pd.DataFrame({"x": [1.0, 2.0, 4.0, 8.0, 16.0]})
        self.keys = pd.Series([7, 7, 7, 9, 7])

    def test_a_window_never_holds_the_row_itself(self) -> None:
        sums = strikeout_windows.lagged_window_sums(self.values, self.keys, 2)
        # key 7: rows 0, 1, 2, 4 -> nothing, 1, 1+2, 2+4 ; key 9: nothing
        np.testing.assert_array_equal(sums["x"].to_numpy(), [np.nan, 1.0, 3.0, np.nan, 6.0])

    def test_all_history_starts_at_zero(self) -> None:
        sums = strikeout_windows.lagged_window_sums(self.values, self.keys, None)
        np.testing.assert_array_equal(sums["x"].to_numpy(), [0.0, 1.0, 3.0, 0.0, 7.0])

    def test_the_row_value_never_enters_its_own_sum_bit_for_bit(self) -> None:
        values = pd.DataFrame({"x": [0.1, 0.2, 0.7]})
        changed = values.assign(x=np.array([0.1, 0.2, 1e9]))
        keys = pd.Series([1, 1, 1])
        np.testing.assert_array_equal(
            strikeout_windows.lagged_window_sums(values, keys, None)["x"].to_numpy(),
            strikeout_windows.lagged_window_sums(changed, keys, None)["x"].to_numpy(),
        )


class TestPitcherHistory(unittest.TestCase):
    """Pitcher 10 starts five times (one game finished later, a new season); 20 once."""

    def setUp(self) -> None:
        self.lines = start_lines(
            [
                {"game_pk": 1, "pitcher_id": 10, "game_start": "2023-09-20 23:05", "season": 2023,
                 "pitches": 100, "batters": 25, "statcast_strikeouts": 10, "strikeouts": 10},
                {"game_pk": 2, "pitcher_id": 10, "game_start": "2023-09-26 23:05", "season": 2023,
                 "pitches": 40, "batters": 10, "statcast_strikeouts": 1, "strikeouts": 1,
                 "counted": False},
                {"game_pk": 3, "pitcher_id": 20, "game_start": "2024-03-28 20:05",
                 "pitches": 80, "batters": 20, "statcast_strikeouts": 4, "strikeouts": 4},
                {"game_pk": 4, "pitcher_id": 10, "game_start": "2024-03-29 20:05",
                 "pitches": 90, "batters": 20, "statcast_strikeouts": 6, "strikeouts": 6},
                {"game_pk": 5, "pitcher_id": 10, "game_start": "2024-04-04 20:05",
                 "pitches": 30, "batters": 8, "statcast_strikeouts": 2, "strikeouts": 2},
                {"game_pk": 6, "pitcher_id": 10, "game_start": "2024-04-10 20:05",
                 "pitches": 95, "batters": 24, "statcast_strikeouts": 7, "strikeouts": 7},
            ]
        )  # fmt: skip
        self.built = sf.pitcher_history_features(self.lines).set_index("game_pk")

    def test_rates_over_the_last_starts_skip_a_start_finished_later(self) -> None:
        # game 6: last three starts are games 2 (not counted), 4 and 5
        self.assertAlmostEqual(cell(self.built, 6, "k_rate_r3"), (6 + 2) / (20 + 8))
        self.assertAlmostEqual(cell(self.built, 6, "pitches_mean_r5"), (100 + 90 + 30) / 3)
        self.assertTrue(np.isnan(cell(self.built, 1, "k_rate_r3")))  # debut: no history

    def test_season_windows_reset_and_career_windows_do_not(self) -> None:
        self.assertEqual(cell(self.built, 4, "starts_season"), 0)  # first start of 2024
        self.assertAlmostEqual(cell(self.built, 4, "k_rate_r10"), 10 / 25)  # 2023 still counts
        self.assertAlmostEqual(cell(self.built, 6, "k_rate_season"), (6 + 2) / (20 + 8))
        self.assertAlmostEqual(cell(self.built, 6, "career_starts_log"), np.log1p(3))

    def test_the_last_start_and_days_since_skip_the_start_finished_later(self) -> None:
        self.assertTrue(np.isnan(cell(self.built, 4, "pitches_last")))  # game 2 does not count
        # days since the last counted start (game 1 on 2023-09-20) to 2024-03-29
        self.assertEqual(cell(self.built, 4, "days_since_last_start"), 191)
        self.assertEqual(cell(self.built, 6, "pitches_max_r5"), 100)

    def test_short_starts_and_the_team_hook(self) -> None:
        self.assertAlmostEqual(cell(self.built, 6, "short_start_share_r10"), 1 / 3)  # game 5
        # team 1's previous counted starts before game 6: games 1, 3, 4, 5
        self.assertAlmostEqual(
            cell(self.built, 6, "team_starter_pitches"), (100 + 80 + 90 + 30) / 4
        )

    def test_shrinkage_toward_the_previous_season(self) -> None:
        # 2023's counted starts: 10 strikeouts in 25 batters (game 2 does not count)
        prior = 10 / 25
        expected = (6 + 2 + 10 + 70 * prior) / (20 + 8 + 25 + 70)
        self.assertAlmostEqual(cell(self.built, 6, "k_rate_shrunk_r10"), expected)
        first = sf.league_k_rates(sf.order_starts(self.lines))
        self.assertEqual(first.iloc[0], sf.STRIKEOUT_SETTINGS.first_season_k_rate)

    def test_a_start_own_result_never_moves_its_inputs(self) -> None:
        changed = self.lines.copy()
        own = changed["game_pk"] == 5
        changed.loc[own, ["pitches", "batters", "statcast_strikeouts", "strikeouts"]] = 120
        again = sf.pitcher_history_features(changed).set_index("game_pk")
        pd.testing.assert_frame_equal(again.loc[[5]], self.built.loc[[5]])
        self.assertNotEqual(cell(again, 6, "k_rate_r3"), cell(self.built, 6, "k_rate_r3"))


class TestRoleAndSides(unittest.TestCase):
    def test_relief_share_over_previous_appearances(self) -> None:
        appearances = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4, 5, 6],
                "pitcher_id": [5, 5, 5, 5, 5, 5],
                "game_start": pd.to_datetime(
                    [
                        "2024-04-01 20:00",
                        "2024-04-02 20:00",
                        "2024-04-03 20:00",
                        "2024-04-04 20:00",
                        "2024-04-05 20:00",
                        "2024-04-07 20:00",
                    ],
                    utc=True,
                ),
                "is_starter": [False, False, False, False, True, True],
                "counted": [True, False, True, True, True, True],
            }
        )
        shares = sf.relief_shares(appearances).set_index("game_pk")["relief_share_r10"]
        self.assertTrue(np.isnan(shares.loc[1]))
        # three counted relief outings and one start; game 2 keeps its slot, adds nothing
        self.assertAlmostEqual(shares.loc[6], 3 / 4)

    def test_side_rates_use_strictly_earlier_appearances(self) -> None:
        side_lines = pd.DataFrame(
            {
                "game_pk": [1, 1, 2, 3],
                "pitcher_id": [5, 5, 5, 5],
                "batter_side": ["L", "R", "R", "L"],
                "game_start": pd.to_datetime(
                    ["2024-04-01", "2024-04-01", "2024-04-06", "2024-04-11"], utc=True
                ),
                "batters": [10, 12, 15, 11],
                "strikeouts": [4, 2, 3, 9],
                "counted": [True, True, True, True],
            }
        )
        starts = pd.DataFrame(
            {
                "game_pk": [2, 3],
                "pitcher_id": [5, 5],
                "game_start": pd.to_datetime(["2024-04-06", "2024-04-11"], utc=True),
                "k_pct_eb": [0.2, 0.2],
            }
        )
        rates = sf.pitcher_side_rates(side_lines, starts)
        prior = sf.STRIKEOUT_SETTINGS.side_prior_batters
        # game 2 faced no lefty: the lefty rate still carries game 1's, not 0 and not its own
        self.assertAlmostEqual(
            number(rates["k_rate_vs_L"].iloc[0]), (4 + prior * 0.2) / (10 + prior)
        )
        self.assertAlmostEqual(
            number(rates["k_rate_vs_R"].iloc[0]), (2 + prior * 0.2) / (12 + prior)
        )
        self.assertAlmostEqual(
            number(rates["k_rate_vs_R"].iloc[1]), (5 + prior * 0.2) / (27 + prior)
        )
        self.assertAlmostEqual(
            number(rates["k_rate_vs_L"].iloc[1]), (4 + prior * 0.2) / (10 + prior)
        )

    def test_log5(self) -> None:
        league = np.array([0.22])
        # a league-average hitter leaves the pitcher's rate unchanged
        np.testing.assert_allclose(sf.log5_strikeout_chance(np.array([0.3]), league, league), [0.3])
        chance = sf.log5_strikeout_chance(np.array([0.3]), np.array([0.25]), league)
        odds = (0.3 / 0.7) * (0.25 / 0.75) / (0.22 / 0.78)
        np.testing.assert_allclose(chance, [odds / (1 + odds)])

    def test_lineup_log5_sides_and_weights(self) -> None:
        starts = pd.DataFrame(
            {
                "game_pk": [1],
                "pitcher_id": [5],
                "pitcher_hand": ["R"],
                "k_pct_eb": [0.25],
                "league_k_rate": [0.25],
            }
        )
        side_rates = pd.DataFrame({"k_rate_vs_L": [0.20], "k_rate_vs_R": [0.30]})
        batters = pd.DataFrame(
            {
                "game_pk": [1, 1, 1, 1],
                "pitcher_id": [5, 5, 5, 5],
                "batting_order": [1, 2, 3, 4],
                "batter_k_rate": [0.25, 0.25, 0.25, np.nan],
                "batter_hand": ["S", "R", None, "L"],
            }
        )
        log5 = sf.lineup_log5(batters, starts, side_rates)
        # league-average hitters: the switch hitter bats left (0.20), the righty 0.30, the
        # unknown side the pitcher's overall 0.25; the fourth has no K% and is left out
        weights = np.array(sf.SLOT_WEIGHTS[:3])
        expected = float(np.dot(weights, [0.20, 0.30, 0.25]) / weights.sum())
        self.assertAlmostEqual(number(log5.iloc[0]), expected)


class TestOpponent(unittest.TestCase):
    def test_team_k_rates_by_hand_earlier_games_of_the_season_only(self) -> None:
        lines = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4],
                "batting_is_home": [True, True, True, True],
                "team_id": [7, 7, 7, 7],
                "season": [2023, 2024, 2024, 2024],
                "game_start": pd.to_datetime(
                    ["2023-06-01", "2024-04-01", "2024-04-02", "2024-04-03"], utc=True
                ),
                "pitcher_hand": ["L", "L", "L", "R"],
                "batters": [100, 30, 30, 30],
                "strikeouts": [20, 9, 3, 6],
                "counted": [True, True, True, True],
            }
        )
        rates = sf.team_k_rates_by_hand(lines).set_index("game_pk")["opp_k_rate_vs_hand"]
        prior = sf.STRIKEOUT_SETTINGS.team_hand_prior_batters
        self.assertAlmostEqual(rates.loc[1], sf.STRIKEOUT_SETTINGS.first_season_k_rate)
        self.assertAlmostEqual(rates.loc[2], 0.2)  # 2023's league rate against lefties
        self.assertAlmostEqual(rates.loc[3], (9 + prior * 0.2) / (30 + prior))
        # no 2023 game against a right-hander: the first-season rate
        self.assertAlmostEqual(rates.loc[4], sf.STRIKEOUT_SETTINGS.first_season_k_rate)


class TestSql(unittest.TestCase):
    """Two plate appearances and a truncated one by home starter 10, in an in-memory DuckDB."""

    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        for schema in ("silver", "gold"):
            self.connection.execute(f"CREATE SCHEMA {schema}")
        self.connection.execute(
            "CREATE TABLE silver.games AS SELECT 1 AS game_pk, 2024 AS season, "
            "DATE '2024-04-01' AS local_date, TIMESTAMPTZ '2024-04-01 20:05:00+00' AS game_date, "
            "100 AS home_team_id, 200 AS away_team_id"
        )
        self.connection.execute(
            'CREATE TABLE silver.game_boxscore AS SELECT 1 AS game_pk, 10 AS "homeSP_ID", '
            '20 AS "awaySP_ID", 2 AS "homeSP_K", 0 AS "awaySP_K", 9 AS "homeSP_PC", '
            '1 AS "awaySP_PC", 5.666666666666667 AS "homeSP_IP", 0.0 AS "awaySP_IP"'
        )
        pitches = [
            # at bat 1: called strike, ball outside (no swing), chase whiff, foul tip strikeout
            (1, 1, 0, "called_strike", 5, "S", None, "FF", 95.0),
            (1, 2, 1, "ball", 12, "B", None, "SL", 85.0),
            (1, 3, 1, "swinging_strike", 13, "S", None, "SL", 85.0),
            (1, 4, 2, "foul_tip", 5, "S", "strikeout", "FF", 97.0),
            # at bat 2: first-pitch ball, a called strike, in play on one strike
            (2, 1, 0, "ball", 11, "B", None, "SI", 93.0),
            (2, 2, 0, "called_strike", 5, "S", None, "SI", 93.0),
            (2, 3, 1, "hit_into_play", 5, "X", "field_out", "CH", 86.0),
            # at bat 3: two strikes then the inning ended on the bases
            (3, 1, 0, "called_strike", 5, "S", None, "FF", 96.0),
            (3, 2, 1, "foul", 4, "S", None, "FF", 96.0),
            (3, 3, 2, "ball", 14, "B", "truncated_pa", "CU", 80.0),
            # an automatic ball (a no-pitch intentional walk's): no type, no zone, not a pitch
            (4, 1, 0, "automatic_ball", None, "B", None, None, None),
        ]
        frame = pd.DataFrame(
            pitches,
            columns=[
                "at_bat_number", "pitch_number", "strikes", "description", "zone", "type",
                "events", "pitch_type", "release_speed",
            ],
        )  # fmt: skip
        frame = frame.assign(
            game_pk=1, pitcher=10, inning_topbot="Top", p_throws="R", stand="L", batter=500
        )
        self.connection.register("pitch_rows", frame)
        self.connection.execute("CREATE TABLE silver.pitches AS SELECT * FROM pitch_rows")

    def tearDown(self) -> None:
        self.connection.close()

    def test_start_line_counts(self) -> None:
        line = self.connection.execute(sf.start_lines_sql()).df().set_index("pitcher_id").loc[10]
        self.assertEqual(line["outs"], 17)  # 5 2/3 innings, stored as a true decimal
        self.assertEqual(line["batters"], 2)  # the truncated appearance is not one
        self.assertEqual(line["statcast_strikeouts"], 1)
        self.assertEqual(line["swings"], 4)  # whiff, foul tip, ball in play, foul
        self.assertEqual(line["whiffs"], 2)  # the whiff and the foul tip
        self.assertEqual(line["called_strikes"], 3)
        self.assertEqual(line["outside_pitches"], 4)
        self.assertEqual(line["chases"], 1)
        self.assertEqual(line["zone_pitches"], 6)
        self.assertEqual(line["statcast_pitches"], 10)  # the automatic ball is not a pitch
        self.assertEqual(line["first_pitches"], 3)
        self.assertEqual(line["first_pitch_strikes"], 2)
        self.assertEqual(line["two_strike_batters"], 2)  # at bat 2 reached one strike only
        self.assertEqual(line["fastballs"], 6)
        self.assertAlmostEqual(number(line["fastball_speed_sum"]), 95 + 97 + 93 + 93 + 96 + 96)
        self.assertEqual(line["team_id"], 100)
        self.assertEqual(line["opponent_team_id"], 200)
        self.assertTrue(line["counted"])

    def test_team_hand_lines_and_side_lines(self) -> None:
        team = self.connection.execute(sf.team_hand_lines_sql()).df()
        self.assertEqual(team[["team_id", "pitcher_hand", "batters", "strikeouts"]].values.tolist(),
                         [[200, "R", 2, 1]])  # fmt: skip
        sides = self.connection.execute(sf.pitcher_side_lines_sql()).df()
        self.assertEqual(sides[["batter_side", "batters", "strikeouts"]].values.tolist(),
                         [["L", 2, 1]])  # fmt: skip
        hands = self.connection.execute(sf.pitcher_hands_sql()).df()
        self.assertEqual(hands.values.tolist(), [[10, "R"]])

    def test_lineup_weights_and_platoon_share(self) -> None:
        lineup = pd.DataFrame(
            {
                "game_pk": 1,
                "is_home": False,
                "batting_order": [1, 2, 3],
                "mlbam_id": [501, 502, 503],
            }
        )
        stats = pd.DataFrame(
            {"game_pk": 1, "mlbam_id": [501, 502, 503], **{s: [0.2, 0.3, np.nan] for s in sf.LINEUP_STATS}}
        )  # fmt: skip
        hands = pd.DataFrame(
            {"game_pk": 1, "player_id": [501, 502, 503], "role": "batter", "hand": ["L", "R", "S"]}
        )
        for name, table in (
            ("silver.lineup_actual", lineup),
            ("gold.batter_game_stats", stats),
            ("gold.platoon_player_game", hands),
        ):
            self.connection.register("rows", table)
            self.connection.execute(f"CREATE TABLE {name} AS SELECT * FROM rows")
            self.connection.unregister("rows")
        row = self.connection.execute(sf.lineup_sql()).df().set_index("pitcher_id").loc[10]
        w1, w2, w3 = sf.SLOT_WEIGHTS[:3]
        self.assertAlmostEqual(number(row["lineup_k_pct_eb"]), (w1 * 0.2 + w2 * 0.3) / (w1 + w2))
        # against a right-hander: the lefty and the switch hitter have the platoon edge
        self.assertAlmostEqual(number(row["lineup_platoon_share"]), (w1 + w3) / (w1 + w2 + w3))
        self.assertEqual(row["lineup_known_batters"], 2)


class TestFeatureSet(unittest.TestCase):
    def setUp(self) -> None:
        self.allowed = frozenset(
            source for sources in sf.GAME_FEATURE_SOURCES.values() for source in sources
        )

    def test_every_default_input_is_accounted_for(self) -> None:
        feature_set = sf.build_strikeout_feature_set()
        self.assertEqual(feature_set.version, "strikeout")
        sf.require_pre_game_strikeout_features(feature_set, self.allowed)
        self.assertTrue(set(sf.COMPACT_STRIKEOUT_COLUMNS) <= set(feature_set.columns))
        self.assertEqual(
            len(feature_set.columns), sum(map(len, sf.strikeout_group_columns().values()))
        )

    def test_groups_can_be_left_out(self) -> None:
        columns = sf.build_strikeout_feature_set(("pitcher_skill", "environment")).columns
        self.assertNotIn("pitches_mean_r5", columns)
        self.assertIn("park_k_effect", columns)

    def test_results_markets_and_unknown_columns_are_refused(self) -> None:
        for column in ("strikeouts", "pitches", "batters", "k_close_line", "total_close_total"):
            with self.assertRaises(FeatureLeakageError):
                sf.require_pre_game_strikeout_features(
                    FeatureSet(version="strikeout", columns=("k_pct_eb", column)), self.allowed
                )
        with self.assertRaisesRegex(FeatureLeakageError, "unaccounted"):
            sf.require_pre_game_strikeout_features(
                FeatureSet(version="strikeout", columns=("k_pct_eb", "mystery")), self.allowed
            )

    def test_a_game_feature_off_the_allowlist_is_refused(self) -> None:
        with self.assertRaisesRegex(FeatureLeakageError, "off the allowlist"):
            sf.require_pre_game_strikeout_features(
                FeatureSet(version="strikeout", columns=("umpire_score",)), frozenset()
            )


if __name__ == "__main__":
    unittest.main()


class TestLoading(unittest.TestCase):
    def test_inputs_start_at_the_pitch_era(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver")
        connection.execute(
            "CREATE TABLE silver.games AS SELECT * FROM (VALUES (1, 2015), (2, 2016), (3, 2017)) "
            "t(game_pk, season)"
        )
        empty = pd.DataFrame({"pitcher_id": [9]})
        frames = {name: empty for name in sf.StrikeoutInputs._fields}
        frames["start_lines"] = pd.DataFrame({"game_pk": [1, 2, 3], "strikeouts": [4, 5, 6]})
        frames["weather"] = pd.DataFrame({"game_pk": [3, 1], "is_dome": [0.0, 1.0]})
        restricted = sf._restrict_to_pitch_era(sf.StrikeoutInputs(**frames), connection)
        connection.close()
        self.assertEqual(restricted.start_lines["game_pk"].tolist(), [2, 3])
        self.assertEqual(restricted.start_lines.index.tolist(), [0, 1])
        self.assertEqual(restricted.weather["game_pk"].tolist(), [3])
        self.assertEqual(restricted.births["pitcher_id"].tolist(), [9])  # no game_pk: kept

    def test_queries_run_on_one_thread_and_the_setting_comes_back(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("SET threads = 3")
        seen: list[str] = []

        def read(conn: duckdb.DuckDBPyConnection) -> sf.StrikeoutInputs:
            row = conn.execute("SELECT current_setting('threads')").fetchone()
            seen.append(str(row[0] if row else None))
            raise RuntimeError("stop after the first query")

        with (
            unittest.mock.patch.object(sf, "table_exists", return_value=True),
            unittest.mock.patch.object(sf, "_read_inputs", side_effect=read),
            self.assertRaises(RuntimeError),
        ):
            sf.load_strikeout_inputs(connection)
        self.assertEqual(seen, ["1"])
        row = connection.execute("SELECT current_setting('threads')").fetchone()
        self.assertEqual(row[0] if row else None, 3)
        connection.close()
