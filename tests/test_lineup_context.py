"""Tests for src/features/lineup_context.py on hand-made lineups and leaderboards (no warehouse)."""

from __future__ import annotations

import math
import unittest

import duckdb
import numpy as np
import pandas as pd

from src.features import lineup_context as lc

SMALL = lc.LineupSettings(
    regular_games=3,
    regular_starts=2,
    min_regular_history=2,
    bench_players=2,
    min_hitters=2,
    min_sprint_hitters=2,
    min_stand_pa=2,
    steal_games=3,
    min_steal_games=1,
    bullpen_games=3,
    min_bullpen_batters=1.0,
)


def at(frame: pd.DataFrame, key: object, column: str) -> float:
    """The float at ``frame.loc[key, column]``."""
    return float(frame[column].to_numpy(dtype=float)[frame.index.get_loc(key)])


class TestLeaderboardSeason(unittest.TestCase):
    def test_a_game_reads_the_previous_completed_season_and_2021_reads_2019(self) -> None:
        lineup = pd.DataFrame({"season": [2016, 2021, 2022, 2026], "mlbam_id": [1, 1, 1, 1]})
        board = pd.DataFrame(
            {
                "season": [2015, 2019, 2020, 2021, 2025],
                "player_id": 1,
                "sprint_speed": [27.0, 28.0, 99.0, 29.0, 30.0],
            }
        )
        out = lc.prior_leaderboard(lineup, board, "player_id", "sprint_speed")
        self.assertEqual(out.tolist(), [27.0, 28.0, 29.0, 30.0])

    def test_a_player_not_on_the_board_is_empty(self) -> None:
        lineup = pd.DataFrame({"season": [2017, 2017], "mlbam_id": [1, 2]})
        board = pd.DataFrame({"season": [2016], "player_id": [1], "sprint_speed": [27.5]})
        out = lc.prior_leaderboard(lineup, board, "player_id", "sprint_speed")
        self.assertEqual(float(out.iloc[0]), 27.5)
        self.assertTrue(math.isnan(float(out.iloc[1])))
        self.assertEqual(out.index.tolist(), lineup.index.tolist())

    def test_the_mapping_skips_2020(self) -> None:
        self.assertNotIn(2020, lc.PRIOR_SEASON)
        self.assertNotIn(2020, lc.PRIOR_SEASON.values())
        self.assertEqual(lc.PRIOR_SEASON[2021], 2019)


class TestLeftShare(unittest.TestCase):
    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        lines = pd.DataFrame(
            {"game_pk": [1, 2, 3, 4], "mlbam_id": 7, "pa": [4, 4, 4, 4], "left_pa": [4, 0, 4, 0]}
        )
        games = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4, 5],
                "game_start": pd.date_range("2016-04-01", periods=5, freq="D"),
                "counted": [True, True, False, True, True],
            }
        )
        # hitter 7 is in every lineup, including game 5 where he has no plate-appearance line
        lineup = pd.DataFrame({"game_pk": [1, 2, 3, 4, 5], "mlbam_id": 7}).merge(
            games[["game_pk", "game_start"]], on="game_pk"
        )
        return lines, games, lineup

    def test_totals_through_the_latest_counted_game_before_each_lineup(self) -> None:
        lines, games, lineup = self.frames()
        out = lc.left_share_to_date(lines, games, lineup).set_index("game_pk")
        self.assertEqual((at(out, 1, "pa_to_date"), at(out, 1, "left_to_date")), (0.0, 0.0))
        self.assertEqual((at(out, 2, "pa_to_date"), at(out, 2, "left_to_date")), (4.0, 4.0))
        # game 3 finished later: it is not history for anyone, but it still has its own lineup
        self.assertEqual((at(out, 3, "pa_to_date"), at(out, 3, "left_to_date")), (8.0, 4.0))
        self.assertEqual((at(out, 4, "pa_to_date"), at(out, 4, "left_to_date")), (8.0, 4.0))

    def test_a_hitter_who_never_bats_today_still_has_his_history(self) -> None:
        lines, games, lineup = self.frames()
        out = lc.left_share_to_date(lines, games, lineup).set_index("game_pk")
        self.assertEqual((at(out, 5, "pa_to_date"), at(out, 5, "left_to_date")), (12.0, 4.0))

    def test_todays_own_plate_appearances_never_enter(self) -> None:
        lines, games, lineup = self.frames()
        changed = lines.copy()
        changed.loc[changed["game_pk"] == 4, ["pa", "left_pa"]] = [400, 400]
        out = lc.left_share_to_date(changed, games, lineup).set_index("game_pk")
        self.assertEqual((at(out, 4, "pa_to_date"), at(out, 4, "left_to_date")), (8.0, 4.0))

    def test_a_hitter_with_no_history_has_zero_totals(self) -> None:
        lines, games, lineup = self.frames()
        lineup = lineup.assign(mlbam_id=99)
        out = lc.left_share_to_date(lines, games, lineup)
        self.assertEqual(out["pa_to_date"].tolist(), [0.0] * 5)


def hitters(rows: list[dict[str, object]]) -> pd.DataFrame:
    base = {
        "game_pk": 1,
        "team_id": 110,
        "batting_order": 1,
        "fielding_pos": 7,
        "mlbam_id": 1,
        "sprint_speed": np.nan,
        "rookie": np.nan,
        "hot_cold": np.nan,
        "left_share": np.nan,
        "age": np.nan,
        "obp_std": np.nan,
        "pop_2b": np.nan,
        "counted": True,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


class TestLineupMeans(unittest.TestCase):
    def test_means_leadoff_and_catcher(self) -> None:
        frame = hitters(
            [
                {
                    "batting_order": 1,
                    "mlbam_id": 1,
                    "sprint_speed": 28.0,
                    "rookie": 1.0,
                    "obp_std": 0.350,
                    "age": 25.0,
                },
                {
                    "batting_order": 2,
                    "mlbam_id": 2,
                    "sprint_speed": 26.0,
                    "rookie": 0.0,
                    "obp_std": 0.300,
                    "age": 31.0,
                },
                {
                    "batting_order": 3,
                    "mlbam_id": 3,
                    "fielding_pos": 2,
                    "pop_2b": 1.95,
                    "rookie": 0.0,
                    "age": 28.0,
                },
            ]
        )
        out = lc.lineup_means(frame, SMALL).set_index(["game_pk", "team_id"])
        key = (1, 110)
        self.assertEqual(at(out, key, "lineup_sprint_speed"), 27.0)
        self.assertAlmostEqual(at(out, key, "lineup_rookie_share"), 1 / 3)
        self.assertAlmostEqual(at(out, key, "lineup_age_mean"), (25 + 31 + 28) / 3)
        self.assertEqual(
            at(out, key, "leadoff_obp"), 0.350
        )  # the batting_order 1 hitter's, not the mean
        self.assertEqual(at(out, key, "catcher_pop_2b"), 1.95)

    def test_too_few_hitters_with_a_value_leaves_the_mean_empty(self) -> None:
        frame = hitters(
            [
                {"batting_order": 1, "mlbam_id": 1, "sprint_speed": 28.0},
                {"batting_order": 2, "mlbam_id": 2},
            ]
        )
        out = lc.lineup_means(frame, SMALL).set_index(["game_pk", "team_id"])
        self.assertTrue(
            math.isnan(at(out, (1, 110), "lineup_sprint_speed"))
        )  # one of the two needed

    def test_a_lineup_without_a_catcher_has_no_pop_time(self) -> None:
        frame = hitters([{"batting_order": 1, "mlbam_id": 1}])
        out = lc.lineup_means(frame, SMALL).set_index(["game_pk", "team_id"])
        self.assertTrue(math.isnan(at(out, (1, 110), "catcher_pop_2b")))


def game(*players: int, catcher: int | None = None, counted: bool = True) -> lc.TeamGame:
    return lc.TeamGame(frozenset(players), catcher, counted)


class TestWindows(unittest.TestCase):
    start = pd.Timestamp("2016-04-10 19:00")

    def timelines(self) -> lc.Timelines:
        return {
            5: (
                np.array(["2016-04-02", "2016-04-05"], dtype="datetime64[ns]"),
                np.array([0.250, 0.300]),
            ),
            4: (np.array(["2016-04-01"], dtype="datetime64[ns]"), np.array([0.200])),
            # a value from the day of the game itself must not be used
            6: (np.array(["2016-04-10T19:00"], dtype="datetime64[ns]"), np.array([0.999])),
        }

    def window(self) -> list[lc.TeamGame]:
        return [
            game(1, 2, 3, 4, catcher=4),
            game(1, 2, 3, 5, catcher=4),
            game(1, 2, 6, 5, catcher=6),
        ]

    def test_regulars_missing_bench_and_catcher_share_by_hand(self) -> None:
        out = lc.window_features(
            game(1, 2, 3, catcher=4), self.window(), self.start, self.timelines(), SMALL
        )
        # starts: 1:3 2:3 3:2 4:1 5:2 6:1 -> regulars (>= 2 starts): 1 2 3 5; today starts 1 2 3
        self.assertEqual(out["regulars_missing"], 1.0)  # player 5
        self.assertEqual(out["lineup_regular_share"], 1.0)
        # sitting: 5 (2 starts), then 4 and 6 (1 each, lower id first): the top two are 5 and 4;
        # 5's latest earlier value is .300 (5 April), 4's is .200
        self.assertAlmostEqual(out["bench_xwoba"], 0.25)
        self.assertAlmostEqual(out["catcher_start_share_r20"], 2 / 3)
        self.assertEqual(out["backup_catcher"], 0.0)

    def test_a_backup_catcher_started_few_of_the_recent_games(self) -> None:
        out = lc.window_features(
            game(1, 2, 3, catcher=6), self.window(), self.start, self.timelines(), SMALL
        )
        self.assertAlmostEqual(out["catcher_start_share_r20"], 1 / 3)
        self.assertEqual(out["backup_catcher"], 1.0)

    def test_a_missing_catcher_leaves_the_catcher_columns_empty(self) -> None:
        out = lc.window_features(game(1, 2, 3), self.window(), self.start, self.timelines(), SMALL)
        self.assertTrue(math.isnan(out["catcher_start_share_r20"]))
        self.assertTrue(math.isnan(out["backup_catcher"]))
        self.assertEqual(out["regulars_missing"], 1.0)

    def test_uncounted_games_add_nothing_and_a_short_history_is_empty(self) -> None:
        window = [game(1, 2, 3, catcher=4), game(9, 8, 7, catcher=9, counted=False)]
        out = lc.window_features(
            game(1, 2, 3, catcher=4), window, self.start, self.timelines(), SMALL
        )
        self.assertTrue(all(math.isnan(v) for v in out.values()))  # one counted game: under two
        window = [
            game(1, 2, 3, catcher=4),
            game(1, 2, 3, catcher=4),
            game(9, 8, 7, catcher=9, counted=False),
        ]
        out = lc.window_features(
            game(1, 2, 3, catcher=4), window, self.start, self.timelines(), SMALL
        )
        self.assertEqual(out["regulars_missing"], 0.0)  # the uncounted lineup made nobody a regular
        self.assertEqual(out["catcher_start_share_r20"], 1.0)

    def test_the_latest_value_before_a_game_never_uses_the_game_itself(self) -> None:
        timelines = self.timelines()
        self.assertTrue(math.isnan(lc.last_value_before(timelines, 6, self.start)))
        self.assertAlmostEqual(
            lc.last_value_before(timelines, 5, pd.Timestamp("2016-04-03")), 0.250
        )
        self.assertAlmostEqual(
            lc.last_value_before(timelines, 5, pd.Timestamp("2016-04-05")), 0.250
        )
        self.assertTrue(math.isnan(lc.last_value_before(timelines, 99, self.start)))


class TestHistory(unittest.TestCase):
    def test_a_season_of_lineups_slides_the_window_and_resets_each_season(self) -> None:
        rows = []
        for number in range(1, 6):
            for player in (1, 2, 3):
                rows.append(
                    {
                        "game_pk": number,
                        "team_id": 110,
                        "season": 2016,
                        "mlbam_id": player,
                        "fielding_pos": 2 if player == 1 else 7,
                        "counted": True,
                        "game_start": pd.Timestamp("2016-04-01") + pd.Timedelta(days=number),
                        "xwoba_eb": 0.3,
                    }
                )
        lineup = pd.DataFrame(rows)
        slots = lineup.drop_duplicates("game_pk")[
            ["game_pk", "team_id", "season", "game_start", "counted"]
        ]
        out = lc.history_features(slots, lineup, SMALL).set_index("game_pk")
        self.assertTrue(math.isnan(at(out, 1, "regulars_missing")))  # no history
        self.assertTrue(math.isnan(at(out, 2, "regulars_missing")))  # one earlier game: under two
        self.assertEqual(
            at(out, 3, "regulars_missing"), 0.0
        )  # two earlier games, everyone a regular
        self.assertEqual(at(out, 5, "catcher_start_share_r20"), 1.0)


class TestRollingRatio(unittest.TestCase):
    def test_uncounted_games_and_a_new_season_add_nothing(self) -> None:
        rows = pd.DataFrame(
            {
                "team_id": 110,
                "season": [2016, 2016, 2016, 2017],
                "counted": [True, False, True, True],
                "top": [2.0, 9.0, 4.0, 1.0],
                "bottom": [1.0, 1.0, 1.0, 1.0],
            }
        )
        out = lc.rolling_ratio(rows, "top", "bottom", window=3, minimum=1.0)
        self.assertTrue(math.isnan(float(out.iloc[0])))
        self.assertEqual(float(out.iloc[1]), 2.0)  # game 1 only
        self.assertEqual(float(out.iloc[2]), 2.0)  # game 2 adds nothing
        self.assertTrue(math.isnan(float(out.iloc[3])))  # a new season


class TestSql(unittest.TestCase):
    def connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze; CREATE SCHEMA gold")
        connection.execute(
            """CREATE TABLE silver.games AS SELECT * FROM (VALUES
               (1, 2016, DATE '2016-04-04', TIMESTAMP '2016-04-04 19:05:00'))
               AS t(game_pk, season, local_date, game_date)"""
        )
        connection.execute(
            """CREATE TABLE silver.team_game AS SELECT * FROM (VALUES (1, 110, TRUE), (1, 111, FALSE))
               AS t(game_pk, team_id, is_home)"""
        )
        connection.execute(
            """CREATE TABLE silver.lineup_actual AS SELECT * FROM (VALUES
               (1, TRUE, 1, 7, 500), (1, FALSE, 1, 2, 501))
               AS t(game_pk, is_home, batting_order, fielding_pos, mlbam_id)"""
        )
        connection.execute(
            """CREATE TABLE bronze.chadwick_register AS SELECT * FROM (VALUES
               ('500', '1990', '2', NULL, '2016'), ('abc', '1991', '3', '4', '2015'))
               AS t(key_mlbam, birth_year, birth_month, birth_day, mlb_played_first)"""
        )
        connection.execute(
            'CREATE TABLE silver.game_boxscore AS SELECT 1 AS game_pk, 100 AS "homeSP_ID", 200 AS "awaySP_ID"'
        )
        rows = [
            (1, 500, 100, "Top", "L", "single", "hit_into_play"),
            (1, 500, 101, "Top", "L", "strikeout", "swinging_strike"),
            (1, 501, 101, "Top", "R", "walk", "ball"),
            (1, 501, 101, "Top", "R", None, "automatic_ball"),
            (1, 502, 201, "Bot", "R", "field_out", "hit_into_play"),
        ]
        values = ", ".join(
            "("
            + ", ".join(
                "NULL" if v is None else (f"'{v}'" if isinstance(v, str) else str(v)) for v in r
            )
            + ")"
            for r in rows
        )
        connection.execute(
            f"""CREATE TABLE silver.pitches AS SELECT game_pk, batter, pitcher, inning_topbot, stand,
                events, description, CASE WHEN pitcher = 101 THEN 'L' ELSE 'R' END AS p_throws
                FROM (VALUES {values}) AS t(game_pk, batter, pitcher, inning_topbot, stand, events, description)"""
        )
        return connection

    def test_lineup_rows_carry_the_team_and_slot(self) -> None:
        rows = self.connection().execute(lc.lineup_rows_sql()).df()
        self.assertEqual(sorted(rows["team_id"].tolist()), [110, 111])
        self.assertTrue(bool(rows["counted"].all()))

    def test_person_sql_turns_text_into_numbers_and_drops_bad_ids(self) -> None:
        person = self.connection().execute(lc.person_sql()).df()
        self.assertEqual(person["mlbam_id"].tolist(), [500])
        self.assertEqual(person["mlb_played_first"].tolist(), [2016])
        self.assertEqual(person["birth_year"].tolist(), [1990])
        self.assertTrue(pd.isna(person["birth_day"].iloc[0]))

    def test_stand_lines_count_plate_appearances_not_automatic_balls(self) -> None:
        lines = self.connection().execute(lc.stand_lines_sql()).df().set_index("mlbam_id")
        self.assertEqual((lines.loc[500, "pa"], lines.loc[500, "left_pa"]), (2, 2))
        self.assertEqual((lines.loc[501, "pa"], lines.loc[501, "left_pa"]), (1, 0))

    def test_bullpen_hand_counts_relief_batters_by_pitcher_hand(self) -> None:
        lines = self.connection().execute(lc.bullpen_hand_sql()).df().set_index("is_home")
        # home side: pitcher 100 is the starter; reliever 101 (left-handed) faced 2 plate appearances
        self.assertEqual((lines.loc[True, "relief_pa"], lines.loc[True, "relief_left_pa"]), (2, 2))
        # away side: starter 200 never pitched; pitcher 201 faced 1 batter, right-handed
        self.assertEqual(
            (lines.loc[False, "relief_pa"], lines.loc[False, "relief_left_pa"]), (1, 0)
        )


if __name__ == "__main__":
    unittest.main()
