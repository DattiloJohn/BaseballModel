"""Tests for src/features/game_setting.py on hand-made games (no warehouse)."""

from __future__ import annotations

import math
import unittest

import duckdb
import pandas as pd

from src.features import game_setting as gs

SETTINGS = gs.SettingSettings(history_games=3, min_games=2)


def at(frame: pd.DataFrame, key: object, column: str) -> float:
    """The float at ``frame.loc[key, column]``."""
    return float(frame[column].to_numpy(dtype=float)[frame.index.get_loc(key)])


def team_games(*rows: dict[str, object]) -> pd.DataFrame:
    """Team-game rows in time order; unspecified fields take defaults."""
    out = []
    for number, row in enumerate(rows, start=1):
        base: dict[str, object] = {
            "game_pk": number,
            "season": 2016,
            "game_start": pd.Timestamp("2016-04-01 19:00") + pd.Timedelta(days=number),
            "team_id": 110,
            "is_home": True,
            "duration": 150.0 + 10 * (number - 1),
            "attendance": 20000.0,
            "capacity": 40000.0,
            "counted": True,
        }
        base.update(row)
        out.append(base)
    return pd.DataFrame(out)


class TestPace(unittest.TestCase):
    def test_mean_of_the_previous_games_of_the_season(self) -> None:
        frame = team_games({}, {}, {}, {}, {})  # durations 150, 160, 170, 180, 190
        out = gs.pace_features(frame, SETTINGS).set_index("game_pk")
        self.assertTrue(math.isnan(at(out, 1, "pace_min_r20")))
        self.assertTrue(math.isnan(at(out, 2, "pace_min_r20")))  # one game: under the minimum
        self.assertEqual(at(out, 3, "pace_min_r20"), 155.0)  # 150, 160
        self.assertEqual(at(out, 4, "pace_min_r20"), 160.0)  # 150, 160, 170
        self.assertEqual(at(out, 5, "pace_min_r20"), 170.0)  # 160, 170, 180: oldest dropped

    def test_a_games_own_duration_never_enters_its_value(self) -> None:
        base = gs.pace_features(team_games({}, {}, {}, {}), SETTINGS).set_index("game_pk")
        changed = gs.pace_features(team_games({}, {}, {}, {"duration": 999.0}), SETTINGS).set_index(
            "game_pk"
        )
        self.assertEqual(at(base, 4, "pace_min_r20"), at(changed, 4, "pace_min_r20"))

    def test_finished_later_and_missing_durations_add_nothing_but_keep_their_slot(self) -> None:
        frame = team_games({}, {"counted": False}, {"duration": float("nan")}, {}, {})
        out = gs.pace_features(frame, SETTINGS).set_index("game_pk")
        # game 4 sees games 1-3 but only game 1 has a counted duration: under the minimum
        self.assertTrue(math.isnan(at(out, 4, "pace_min_r20")))
        # game 5 sees games 2-4: only game 4 (180) counts: under the minimum
        self.assertTrue(math.isnan(at(out, 5, "pace_min_r20")))
        more = team_games({}, {}, {"counted": False}, {}, {})
        out = gs.pace_features(more, gs.SettingSettings(history_games=4, min_games=2)).set_index(
            "game_pk"
        )
        self.assertEqual(at(out, 5, "pace_min_r20"), (150 + 160 + 180) / 3)  # game 3 adds nothing

    def test_a_new_season_starts_empty_and_teams_do_not_mix(self) -> None:
        frame = team_games(
            {}, {}, {},
            {"season": 2017, "game_start": pd.Timestamp("2017-04-02 19:00")},
            {"team_id": 111, "duration": 300.0},
            {"team_id": 111, "duration": 300.0},
            {"team_id": 111, "duration": 300.0},
        )  # fmt: skip
        out = gs.pace_features(frame, SETTINGS).set_index("game_pk")
        self.assertTrue(math.isnan(at(out, 4, "pace_min_r20")))  # 2017's first game
        self.assertEqual(at(out, 7, "pace_min_r20"), 300.0)  # team 111 sees only its own games


class TestCrowd(unittest.TestCase):
    def test_windows_run_over_home_games_only(self) -> None:
        frame = team_games(
            {"attendance": 20000.0},  # home, 0.50
            {"is_home": False, "attendance": 1.0},  # a road game: ignored
            {"attendance": 30000.0},  # home, 0.75
            {"attendance": 40000.0},  # home, 1.00
            {"attendance": 25000.0},  # home, 0.625
        )
        out = gs.crowd_features(frame, SETTINGS).set_index("game_pk")
        self.assertNotIn(2, out.index)  # the road game has no home value
        self.assertTrue(math.isnan(at(out, 1, "home_attendance_pct_r20")))
        self.assertTrue(math.isnan(at(out, 3, "home_attendance_pct_r20")))  # one prior home game
        self.assertAlmostEqual(at(out, 4, "home_attendance_pct_r20"), (0.5 + 0.75) / 2)
        self.assertAlmostEqual(at(out, 5, "home_attendance_pct_r20"), (0.5 + 0.75 + 1.0) / 3)

    def test_an_attendance_of_zero_is_missing_not_an_empty_park(self) -> None:
        frame = team_games(
            {"attendance": 20000.0}, {"attendance": 0.0}, {"attendance": 30000.0}, {}
        )
        out = gs.crowd_features(frame, gs.SettingSettings(history_games=5, min_games=2)).set_index(
            "game_pk"
        )
        self.assertAlmostEqual(at(out, 4, "home_attendance_pct_r20"), (0.5 + 0.75) / 2)

    def test_missing_attendance_or_capacity_adds_nothing(self) -> None:
        frame = team_games(
            {"attendance": 20000.0}, {"attendance": float("nan")}, {"capacity": 0.0},
            {"attendance": 30000.0}, {},
        )  # fmt: skip
        out = gs.crowd_features(frame, gs.SettingSettings(history_games=5, min_games=2)).set_index(
            "game_pk"
        )
        # game 5 sees 20000/40000 and 30000/40000 only
        self.assertAlmostEqual(at(out, 5, "home_attendance_pct_r20"), (0.5 + 0.75) / 2)


class TestFrameAndSql(unittest.TestCase):
    def connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze")
        connection.execute(
            """CREATE TABLE silver.games AS SELECT * FROM (VALUES
               (1, 2016, DATE '2016-04-04', TIMESTAMP '2016-04-04 20:10:00'),
               (2, 2016, DATE '2016-04-05', TIMESTAMP '2016-04-05 22:10:00'))
               AS t(game_pk, season, local_date, game_date)"""
        )
        connection.execute(
            """CREATE TABLE silver.team_game AS SELECT * FROM (VALUES
               (1, 110, TRUE), (1, 111, FALSE), (2, 147, TRUE), (2, 111, FALSE))
               AS t(game_pk, team_id, is_home)"""
        )
        connection.execute(
            """CREATE TABLE bronze.mlb_schedule_info AS SELECT * FROM (VALUES
               (1, 160, 30000, 40000), (2, 170, 35000, 50000))
               AS t(game_pk, game_duration_minutes, attendance, capacity)"""
        )
        return connection

    def test_sql_has_two_rows_per_game_with_duration_and_crowd(self) -> None:
        rows = self.connection().execute(gs.team_games_sql()).df()
        self.assertEqual(len(rows), 4)
        first = rows[rows["game_pk"] == 1]
        self.assertEqual(first["duration"].tolist(), [160, 160])
        self.assertEqual(first["capacity"].tolist(), [40000, 40000])
        self.assertTrue(bool(rows["counted"].all()))

    def test_frame_has_one_row_per_game_with_every_model_column(self) -> None:
        games = pd.DataFrame(
            {
                "game_pk": [1, 2],
                "season": [2021, 2023],
                "game_start": pd.to_datetime(["2021-07-01 20:00", "2023-07-01 22:10"]),
                "home_team": ["Chicago Cubs", "Seattle Mariners"],
                "park_id": [None, None],
                "venue_time_zone": [None, None],
                "retro_night": [1.0, 1.0],
                "pitcher_bats": [True, False],
            }
        )
        rows = team_games(
            {"team_id": 110}, {"game_pk": 1, "team_id": 111, "is_home": False},
        )  # fmt: skip
        rows.loc[0, "game_pk"] = 1
        rows.loc[1, "game_pk"] = 1
        frame = gs.build_frame(games, rows, SETTINGS).set_index("game_pk")
        self.assertEqual(sorted(frame.index.tolist()), [1, 2])
        self.assertEqual(list(frame.columns), list(gs.SPEC.model_columns))
        self.assertEqual(at(frame, 1, "no_dh_game"), 1.0)
        self.assertEqual(at(frame, 2, "no_dh_game"), 0.0)
        self.assertEqual(at(frame, 2, "era_pitch_clock"), 1.0)
        self.assertEqual(at(frame, 1, "era_pitch_clock"), 0.0)
        self.assertAlmostEqual(at(frame, 1, "local_start_hour"), 19.0)  # Eastern 20:00 in Chicago


if __name__ == "__main__":
    unittest.main()
