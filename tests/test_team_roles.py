"""Tests for src/features/team_roles.py on hand-made games and pitches (no warehouse)."""

from __future__ import annotations

import math
import unittest
from collections import Counter

import duckdb
import numpy as np
import pandas as pd

from src.features import team_roles as tr


def at(frame: pd.DataFrame, key: object, column: str) -> float:
    """The float at ``frame.loc[key, column]``."""
    return float(frame[column].to_numpy(dtype=float)[frame.index.get_loc(key)])


def games(n: int, team: int = 110, season: int = 2016, **columns: object) -> pd.DataFrame:
    """``n`` consecutive team-games, one per day."""
    base: dict[str, object] = {
        "game_pk": [team * 1000 + i for i in range(1, n + 1)],
        "season": season,
        "team_id": team,
        "game_start": pd.Timestamp(f"{season}-04-01 19:00") + pd.to_timedelta(range(n), "D"),
        "local_date": pd.Timestamp(f"{season}-04-01") + pd.to_timedelta(range(n), "D"),
        "is_home": True,
        "counted": True,
    }
    base.update(columns)
    return pd.DataFrame(base)


class TestRatioWindow(unittest.TestCase):
    def test_sum_over_sum_of_the_previous_games(self) -> None:
        frame = tr.ordered(games(5, k=[1, 2, 3, 4, 5], pa=[10, 10, 10, 10, 10]))
        out = tr.ratio_window(frame, "k", "pa", window=3, minimum=20)
        self.assertTrue(math.isnan(float(out.iloc[0])))
        self.assertTrue(math.isnan(float(out.iloc[1])))  # only 10 plate appearances so far
        self.assertAlmostEqual(float(out.iloc[2]), 3 / 20)  # games 1-2
        self.assertAlmostEqual(float(out.iloc[3]), 6 / 30)  # games 1-3
        self.assertAlmostEqual(float(out.iloc[4]), 9 / 30)  # games 2-4: the oldest left

    def test_uncounted_games_and_missing_values_add_nothing(self) -> None:
        frame = tr.ordered(
            games(
                4,
                k=[1, 100, 3, 4],
                pa=[10, 10, float("nan"), 10],
                counted=[True, False, True, True],
            )
        )
        out = tr.ratio_window(frame, "k", "pa", window=3, minimum=10)
        self.assertAlmostEqual(float(out.iloc[3]), (1 + 3) / 10)  # games 1-3: only game 1 has pa

    def test_a_new_season_or_team_starts_empty(self) -> None:
        both = pd.concat([games(3, season=2016, k=1.0, pa=10.0), games(3, season=2017, k=2.0, pa=10.0),
                          games(3, team=111, k=3.0, pa=10.0)], ignore_index=True)  # fmt: skip
        out = tr.ratio_window(tr.ordered(both), "k", "pa", window=5, minimum=10)
        ordered = tr.ordered(both)
        for team, season, expected in ((110, 2016, 0.1), (110, 2017, 0.2), (111, 2016, 0.3)):
            rows = ordered[(ordered["team_id"] == team) & (ordered["season"] == season)].index
            self.assertTrue(math.isnan(float(out.loc[rows[0]])))
            self.assertAlmostEqual(float(out.loc[rows[1]]), expected)


def appearance(pitcher: int, minute: int, **changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "pitcher_id": pitcher,
        "game_pk": minute,
        "game_start": pd.Timestamp("2016-04-01 19:00") + pd.Timedelta(days=minute),
        "local_date": pd.Timestamp("2016-04-01") + pd.Timedelta(days=minute),
        "first_position_date": pd.Timestamp("2015-01-01"),  # started in the field long ago
        "pitches": 10,
        "mean_speed": 92.0,
        "is_starter": False,
        "counted": True,
    }
    base.update(changes)
    return base


class TestPositionPlayer(unittest.TestCase):
    def flags(self, *rows: dict[str, object]) -> list[bool]:
        return tr.position_player_flags(pd.DataFrame(list(rows))).tolist()

    def test_slow_short_relief_by_a_fielder_who_never_threw_hard(self) -> None:
        self.assertEqual(
            self.flags(
                appearance(1, 1, mean_speed=68.0),  # a position player pitching
                appearance(2, 1, mean_speed=92.0),  # a normal reliever
                appearance(3, 1, mean_speed=68.0, is_starter=True),  # a slow starter is not one
                appearance(4, 1, mean_speed=68.0, pitches=2),  # too few pitches
                appearance(5, 1, mean_speed=79.9),  # just under the line
                appearance(6, 1, mean_speed=80.0),  # on the line
            ),
            [True, False, False, False, True, False],
        )

    def test_a_soft_tossing_reliever_who_never_started_in_the_field_is_not_one(self) -> None:
        # a submariner or knuckleballer: slow, in relief, but never a fielder
        self.assertEqual(
            self.flags(
                appearance(1, 1, mean_speed=78.0, first_position_date=pd.NaT),
                appearance(2, 1, mean_speed=78.0, first_position_date=pd.Timestamp("2016-04-03")),
            ),
            [False, False],  # no lineup start at all; and his first start comes after the outing
        )

    def test_the_first_fielding_start_may_be_the_same_day(self) -> None:
        self.assertEqual(
            self.flags(
                appearance(1, 1, mean_speed=60.0, first_position_date=pd.Timestamp("2016-04-02"))
            ),
            [True],
        )

    def test_a_pitcher_who_averaged_85_before_is_a_real_pitcher(self) -> None:
        self.assertEqual(
            self.flags(appearance(1, 1, mean_speed=85.0), appearance(1, 2, mean_speed=70.0)),
            [
                False,
                False,
            ],  # 85 mph before: the slow outing is a tired pitcher, not a position player
        )
        self.assertEqual(
            self.flags(appearance(1, 1, mean_speed=84.9), appearance(1, 2, mean_speed=70.0)),
            [False, True],  # 84.9 does not clear the line
        )

    def test_only_earlier_appearances_count(self) -> None:
        # the hard outing comes AFTER the slow one: the slow one is still flagged
        self.assertEqual(
            self.flags(appearance(1, 1, mean_speed=70.0), appearance(1, 2, mean_speed=92.0)),
            [True, False],
        )

    def test_a_game_finished_later_sets_no_precedent(self) -> None:
        self.assertEqual(
            self.flags(
                appearance(1, 1, mean_speed=95.0, counted=False), appearance(1, 2, mean_speed=70.0)
            ),
            [False, True],
        )

    def test_result_is_indexed_like_the_input(self) -> None:
        rows = pd.DataFrame([appearance(1, 2, mean_speed=70.0), appearance(1, 1, mean_speed=70.0)])
        flags = tr.position_player_flags(rows)
        self.assertEqual(flags.index.tolist(), [0, 1])
        self.assertEqual(flags.tolist(), [True, True])


def entries(*rows: tuple[int, int, int, int, int, bool, bool]) -> pd.DataFrame:
    """Appearances of ``(team, game, pitcher, entry_inning, entry_lead, is_starter, counted)``."""
    return pd.DataFrame(
        [
            {"team_id": team, "game_pk": game, "pitcher_id": pitcher, "entry_inning": inning,
             "entry_lead": lead, "is_starter": starter, "counted": counted}
            for team, game, pitcher, inning, lead, starter, counted in rows
        ]
    )  # fmt: skip


class TestCloser(unittest.TestCase):
    def test_save_situation_entries(self) -> None:
        found = tr.save_entries(
            entries(
                (110, 1, 9, 9, 1, False, True),  # in
                (110, 2, 9, 9, 3, False, True),  # in (3-run lead)
                (110, 3, 9, 9, 4, False, True),  # four runs: not a save situation
                (110, 4, 9, 9, 0, False, True),  # tied
                (110, 5, 9, 8, 2, False, True),  # 8th inning
                (110, 6, 9, 10, 1, False, True),  # extra innings count
                (110, 7, 9, 9, 1, True, True),  # a starter
                (110, 8, 9, 9, 1, False, False),  # finished later
                (110, 9, 7, 9, -1, False, True),  # behind
            )
        )
        self.assertEqual(found, {(110, 1): [9], (110, 2): [9], (110, 6): [9]})

    def test_the_closer_has_the_most_entries_ties_to_the_lower_id(self) -> None:
        self.assertEqual(tr.choose_closer(Counter({5: 3, 7: 2}), 2), 5)
        self.assertEqual(tr.choose_closer(Counter({7: 3, 5: 3}), 2), 5)
        self.assertIsNone(tr.choose_closer(Counter({5: 1}), 2))
        self.assertIsNone(tr.choose_closer(Counter({5: 0}), 1))
        self.assertIsNone(tr.choose_closer(Counter(), 1))

    def history(self) -> tr.PitcherHistory:
        apps = pd.DataFrame(
            {
                "pitcher_id": 9,
                "game_pk": [1, 2, 3, 4],
                "game_start": pd.to_datetime(
                    ["2016-04-01 19:00", "2016-04-03 19:00", "2016-04-04 13:00", "2016-04-04 19:00"]
                ),
                "local_date": pd.to_datetime(
                    ["2016-04-01", "2016-04-03", "2016-04-04", "2016-04-04"]
                ),
                "pitches": [10, 20, 15, 5],
                "counted": [True, True, True, False],
            }
        )
        return tr.pitcher_histories(apps)[9]

    def test_rest_and_recent_pitches_before_a_game(self) -> None:
        history = self.history()
        settings = tr.RolesSettings(rest_cap_days=10)
        # 6 April: last pitched 4 April (2 days), pitches over 4 and 5 April: 15
        self.assertEqual(
            tr.rest_before(
                history, pd.Timestamp("2016-04-06 19:00"), pd.Timestamp("2016-04-06"), settings
            ),
            (2.0, 15.0),
        )
        # 4 April evening: the 13:00 appearance is earlier (rest 0); the two days before are 2 and 3 April
        self.assertEqual(
            tr.rest_before(
                history, pd.Timestamp("2016-04-04 19:00"), pd.Timestamp("2016-04-04"), settings
            ),
            (0.0, 20.0),
        )
        # a long layoff is capped
        rest, _ = tr.rest_before(
            history, pd.Timestamp("2016-05-30 19:00"), pd.Timestamp("2016-05-30"), settings
        )
        self.assertEqual(rest, 10.0)
        # before his first appearance: no rest value, no recent pitches
        rest, pitches = tr.rest_before(
            history, pd.Timestamp("2016-04-01 19:00"), pd.Timestamp("2016-04-01"), settings
        )
        self.assertTrue(math.isnan(rest))
        self.assertEqual(pitches, 0.0)

    def test_closer_features_follow_the_window(self) -> None:
        team = tr.ordered(games(5))
        apps = pd.DataFrame(
            [
                {"team_id": 110, "game_pk": 110001, "pitcher_id": 9, "game_start": team.loc[0, "game_start"],
                 "local_date": team.loc[0, "local_date"], "pitches": 12, "entry_inning": 9, "entry_lead": 1,
                 "is_starter": False, "counted": True},
                {"team_id": 110, "game_pk": 110002, "pitcher_id": 9, "game_start": team.loc[1, "game_start"],
                 "local_date": team.loc[1, "local_date"], "pitches": 20, "entry_inning": 9, "entry_lead": 2,
                 "is_starter": False, "counted": True},
            ]
        )  # fmt: skip
        narrow = tr.closer_features(
            team, apps, tr.RolesSettings(closer_games=2, min_closer_entries=2)
        )
        narrow = narrow.set_index("game_pk")
        for pk in (110001, 110002):  # fewer than two entries before them
            self.assertTrue(math.isnan(at(narrow, pk, "closer_days_rest")))
        # game 3 (3 April) sees games 1-2: two entries; he last pitched 2 April; 12 + 20 pitches
        self.assertEqual(at(narrow, 110003, "closer_days_rest"), 1.0)
        self.assertEqual(at(narrow, 110003, "closer_pitches_2d"), 32.0)
        # game 4's window is games 2-3: the first entry has left it, one entry is not enough
        self.assertTrue(math.isnan(at(narrow, 110004, "closer_days_rest")))
        wide = tr.closer_features(
            team, apps, tr.RolesSettings(closer_games=5, min_closer_entries=2)
        )
        wide = wide.set_index("game_pk")
        self.assertEqual(at(wide, 110004, "closer_days_rest"), 2.0)  # 4 April; last pitched 2 April
        self.assertEqual(at(wide, 110004, "closer_pitches_2d"), 20.0)  # 2 and 3 April: only 2 April
        self.assertEqual(at(wide, 110005, "closer_days_rest"), 3.0)
        self.assertEqual(at(wide, 110005, "closer_pitches_2d"), 0.0)  # nothing on 3-4 April


def pitches_frame(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute("CREATE SCHEMA silver")
    connection.execute(
        """CREATE TABLE silver.games AS SELECT * FROM (VALUES (1, DATE '2016-04-01'), (2, DATE '2016-04-05'))
           AS t(game_pk, local_date)"""
    )
    # player 101 started a game at shortstop (position 6) on 5 April; 100 only batted as a pitcher
    connection.execute(
        """CREATE TABLE silver.lineup_actual AS SELECT * FROM (VALUES
           (2, 101, 6), (2, 100, 1)) AS t(game_pk, mlbam_id, fielding_pos)"""
    )
    connection.execute(
        """CREATE TABLE silver.game_boxscore AS SELECT * FROM (VALUES (1, 100, 200))
           AS t(game_pk, "homeSP_ID", "awaySP_ID")"""
    )
    # Top = away bats, home pitches: home starter 100 then reliever 101; away starter 200
    rows = [
        # game, pitcher, topbot, ab, pitch, inning, fld_score, bat_score, speed, events, description
        (1, 100, "Top", 1, 1, 1, 0, 0, 94.0, None, "called_strike"),
        (1, 100, "Top", 1, 2, 1, 0, 0, 94.0, "strikeout", "swinging_strike"),
        (1, 101, "Top", 30, 1, 9, 3, 2, 70.0, None, "foul"),
        (1, 101, "Top", 30, 2, 9, 3, 2, 72.0, "strikeout", "swinging_strike"),
        (1, 101, "Top", 31, 1, 9, 3, 2, 71.0, "single", "hit_into_play"),
        (1, 101, "Top", 32, 1, 9, 3, 2, 71.0, "home_run", "hit_into_play"),
        (1, 101, "Top", 33, 1, 9, 3, 2, 71.0, "field_out", "hit_into_play"),
        (1, 101, "Top", 34, 1, 9, 3, 2, None, None, "automatic_ball"),
        (1, 200, "Bot", 10, 1, 1, 0, 0, 90.0, "field_out", "hit_into_play"),
        (1, 200, "Bot", 11, 1, 1, 0, 0, 90.0, "field_error", "hit_into_play"),
    ]
    values = ", ".join(
        "("
        + ", ".join(
            "NULL" if v is None else (f"'{v}'" if isinstance(v, str) else str(v)) for v in row
        )
        + ")"
        for row in rows
    )
    connection.execute(
        f"""CREATE TABLE silver.pitches AS SELECT * FROM (VALUES {values}) AS t(game_pk, pitcher,
            inning_topbot, at_bat_number, pitch_number, inning, fld_score, bat_score, release_speed,
            events, description)"""
    )


class TestSql(unittest.TestCase):
    def connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(":memory:")
        pitches_frame(connection)
        return connection

    def test_appearance_lines(self) -> None:
        lines = self.connection().execute(tr.appearance_lines_sql()).df().set_index("pitcher_id")
        self.assertEqual(lines.loc[100, "pitches"], 2)
        self.assertTrue(bool(lines.loc[100, "is_starter"]))
        self.assertEqual(lines.loc[101, "pitches"], 5)  # the automatic ball is not a pitch
        self.assertFalse(bool(lines.loc[101, "is_starter"]))
        self.assertAlmostEqual(
            float(lines["mean_speed"].astype(float)[101]), (70 + 72 + 71 + 71 + 71) / 5
        )
        self.assertEqual((lines.loc[101, "entry_inning"], lines.loc[101, "entry_lead"]), (9, 1))
        self.assertEqual(lines.loc[101, "first_position_date"], pd.Timestamp("2016-04-05"))
        self.assertTrue(
            pd.isna(lines.loc[100, "first_position_date"])
        )  # a pitcher batting is no fielder
        self.assertTrue(bool(lines.loc[100, "is_home"]))
        self.assertFalse(bool(lines.loc[200, "is_home"]))

    def test_the_mean_speed_is_rounded_so_an_exact_tie_is_the_same_on_every_thread_count(
        self,
    ) -> None:
        connection = duckdb.connect(":memory:")
        pitches_frame(connection)
        connection.execute("DELETE FROM silver.pitches")
        connection.execute(
            """INSERT INTO silver.pitches VALUES
               (1, 300, 'Top', 40, 1, 9, 0, 0, 79.7, NULL, 'ball'),
               (1, 300, 'Top', 40, 2, 9, 0, 0, 80.2, NULL, 'ball'),
               (1, 300, 'Top', 40, 3, 9, 0, 0, 80.1, 'walk', 'ball')"""
        )
        lines = connection.execute(tr.appearance_lines_sql()).df()
        # 80.0 exactly: not below the 80 mph line
        self.assertEqual(lines["mean_speed"].astype(float).tolist(), [80.0])

    def test_team_lines_count_the_bullpen_and_the_defence_separately(self) -> None:
        lines = self.connection().execute(tr.team_lines_sql()).df().set_index("is_home")
        home = lines.loc[True]
        self.assertEqual(home["bp_pa"], 4)  # reliever 101: strikeout, single, home run, out
        self.assertEqual(home["bp_k"], 1)
        self.assertEqual(home["bp_swings"], 5)  # foul, swinging strike, three balls in play
        self.assertEqual(home["bp_whiffs"], 1)
        # all home pitchers: the home run is neither out nor safe; strikeouts are not in play
        self.assertEqual(home["bip"], 2)  # single, field_out
        self.assertEqual(home["bip_outs"], 1)
        away = lines.loc[False]
        self.assertEqual(away["bp_pa"], 0)  # the away starter 200 is the whole staff
        self.assertEqual((away["bip"], away["bip_outs"]), (2, 1))  # field_out, field_error


class TestBuild(unittest.TestCase):
    def test_a_small_season_builds_one_row_per_game(self) -> None:
        connection = duckdb.connect(":memory:")
        pitches_frame(connection)
        team_games = pd.DataFrame(
            {
                "game_pk": [1, 1], "season": 2016, "team_id": [110, 111],
                "game_start": pd.Timestamp("2016-04-01 19:00"), "local_date": pd.Timestamp("2016-04-01"),
                "is_home": [True, False], "counted": True,
            }
        )  # fmt: skip
        lines = connection.execute(tr.team_lines_sql()).df()
        apps = (
            connection.execute(tr.appearance_lines_sql())
            .df()
            .merge(
                team_games[
                    ["game_pk", "team_id", "is_home", "game_start", "local_date", "counted"]
                ],
                on=["game_pk", "is_home"],
            )
        )
        starts = pd.DataFrame(
            {"game_pk": [1, 1], "team_id": [110, 111], "game_start": pd.Timestamp("2016-04-01 19:00"),
             "pitches": [90, 85], "batters": [25, 22], "counted": True}
        )  # fmt: skip
        frame = tr.build_frame(team_games, lines, apps, starts)
        self.assertEqual(frame["game_pk"].tolist(), [1])
        self.assertEqual(list(frame.columns), ["game_pk", *tr.SPEC.model_columns])
        self.assertTrue(np.isnan(frame["home_der_r30"].iloc[0]))  # the first game has no history


class TestDependencies(unittest.TestCase):
    def test_the_lineups_that_name_position_players_are_listed(self) -> None:
        self.assertIn("silver.lineup_actual", tr.appearance_lines_sql())
        self.assertIn("silver.lineup_actual", tr.DEPENDS_ON)


if __name__ == "__main__":
    unittest.main()
