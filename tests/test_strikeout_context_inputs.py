"""Tests for src/strikeouts/strikeout_context_inputs.py on hand-made games.

No warehouse: the SQL runs in an in-memory DuckDB on a few games; the pandas steps run on small
frames whose every value is worked out by hand.
"""

from __future__ import annotations

import math
import unittest
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd

from src.features.feature_sets import FeatureSet
from src.strikeouts import strikeout_context_inputs as ci


def num(frame: pd.DataFrame, index: object, column: str) -> float:
    """``frame.loc[index, column]`` as a float."""
    return float(frame[column].to_numpy(dtype=float)[frame.index.get_loc(index)])


def times(*stamps: str) -> pd.Series[pd.Timestamp]:
    return pd.Series(pd.to_datetime(list(stamps)))


class TestZones(unittest.TestCase):
    def test_every_zone_name_is_valid(self) -> None:
        for zone in {*ci.PARK_TIME_ZONES.values(), *ci.TEAM_TIME_ZONES.values()}:
            ZoneInfo(zone)

    def test_park_beats_home_team_and_team_fills_the_rest(self) -> None:
        games = pd.DataFrame(
            {
                "park_id": ["TOK01", None, "NOPE"],
                "home_team": ["Chicago Cubs", "Chicago Cubs", "Seattle Mariners"],
            }
        )
        zones = ci.park_zones(games)
        self.assertEqual(zones.iloc[0], "Asia/Tokyo")
        self.assertEqual(zones.iloc[1], "America/Chicago")
        self.assertEqual(zones.iloc[2], "America/Los_Angeles")

    def test_the_venues_own_zone_beats_the_park_and_the_club(self) -> None:
        games = pd.DataFrame(
            {
                "venue_time_zone": ["America/Mexico_City", None, "America/Chicago"],
                "park_id": [None, "TOK01", "TOK01"],
                "home_team": ["Arizona Diamondbacks", "Chicago Cubs", "Chicago Cubs"],
            }
        )
        zones = ci.park_zones(games)
        self.assertEqual(zones.iloc[0], "America/Mexico_City")  # club would say Phoenix
        self.assertEqual(zones.iloc[1], "Asia/Tokyo")  # no venue zone: the park
        self.assertEqual(zones.iloc[2], "America/Chicago")  # venue wins over the park

    def test_unknown_park_and_team_gives_no_zone(self) -> None:
        zones = ci.park_zones(pd.DataFrame({"park_id": [None], "home_team": ["Nobody"]}))
        self.assertTrue(pd.isna(zones.iloc[0]))


class TestLocalHours(unittest.TestCase):
    def hours(self, stamp: str, zone: str) -> float:
        out = ci.local_start_hours(times(stamp), pd.Series([zone]))
        return float(out.iloc[0])

    def test_eastern_time_is_converted_not_relabelled(self) -> None:
        # 22:10 Eastern in July is 19:10 Pacific, 21:10 Central, 20:10 Mountain
        self.assertAlmostEqual(self.hours("2024-07-01 22:10", "America/Los_Angeles"), 19 + 10 / 60)
        self.assertAlmostEqual(self.hours("2024-07-01 22:10", "America/Chicago"), 21 + 10 / 60)
        self.assertAlmostEqual(self.hours("2024-07-01 22:10", "America/New_York"), 22 + 10 / 60)

    def test_arizona_keeps_standard_time_across_the_clock_change(self) -> None:
        # July (Eastern daylight): Phoenix is 3 hours behind; after the November change, 2
        self.assertAlmostEqual(self.hours("2023-07-01 22:10", "America/Phoenix"), 19 + 10 / 60)
        self.assertAlmostEqual(self.hours("2023-11-06 22:10", "America/Phoenix"), 20 + 10 / 60)

    def test_overseas_neutral_sites(self) -> None:
        self.assertAlmostEqual(self.hours("2024-03-20 06:10", "Asia/Tokyo"), 19 + 10 / 60)
        self.assertAlmostEqual(self.hours("2024-06-08 14:10", "Europe/London"), 19 + 10 / 60)

    def test_missing_zone_is_nan(self) -> None:
        out = ci.local_start_hours(
            times("2024-07-01 19:05", "2024-07-01 19:05"), pd.Series([None, "America/Chicago"])
        )
        self.assertTrue(math.isnan(float(out.iloc[0])))
        self.assertAlmostEqual(float(out.iloc[1]), 18 + 5 / 60)


class TestGameContext(unittest.TestCase):
    def games(self, rows: list[tuple[str, int, bool]]) -> pd.DataFrame:
        """Rows of (Eastern start, season, pitcher bats) at a Chicago-zone park."""
        return pd.DataFrame(
            {
                "game_pk": range(1, len(rows) + 1),
                "season": [season for _, season, _ in rows],
                "game_start": pd.to_datetime([stamp for stamp, _, _ in rows]),
                "home_team": "Chicago Cubs",
                "park_id": None,
                "retro_night": 1.0,
                "pitcher_bats": [bats for _, _, bats in rows],
            }
        )

    def test_night_and_twilight_edges(self) -> None:
        # Chicago is an hour behind Eastern: Eastern 18:00 is local 17:00 (night), 17:59 is 16:59
        games = self.games(
            [
                ("2024-07-01 16:59", 2024, False),  # local 15:59: day, not twilight
                ("2024-07-01 17:00", 2024, False),  # local 16:00: twilight, day
                ("2024-07-01 17:59", 2024, False),  # local 16:59: twilight, day
                ("2024-07-01 18:00", 2024, False),  # local 17:00: twilight, night
                ("2024-07-01 19:59", 2024, False),  # local 18:59: twilight, night
                ("2024-07-01 20:00", 2024, False),  # local 19:00: night, not twilight
            ]
        )
        out = ci.game_context(games)
        self.assertEqual(out["is_night"].tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual(out["twilight_start"].tolist(), [0, 1, 1, 1, 1, 0])
        self.assertAlmostEqual(float(out["local_start_hour"].iloc[3]), 17.0)

    def test_pitcher_bats_and_eras(self) -> None:
        out = ci.game_context(
            self.games(
                [
                    ("2021-07-01 20:00", 2021, True),
                    ("2022-07-01 20:00", 2022, False),
                    ("2023-07-01 20:00", 2023, False),
                    ("2025-07-01 20:00", 2025, False),
                    ("2026-07-01 20:00", 2026, False),
                ]
            )
        )
        self.assertEqual(out["no_dh_game"].tolist(), [1, 0, 0, 0, 0])
        self.assertEqual(out["era_pitch_clock"].tolist(), [0, 0, 1, 1, 1])
        self.assertEqual(out["era_abs"].tolist(), [0, 0, 0, 0, 1])

    def test_a_game_without_a_zone_has_no_clock_values(self) -> None:
        games = self.games([("2024-07-01 20:00", 2024, False)])
        games["home_team"] = "Nobody"
        out = ci.game_context(games)
        self.assertTrue(math.isnan(float(out["is_night"].iloc[0])))
        self.assertTrue(math.isnan(float(out["twilight_start"].iloc[0])))
        self.assertTrue(math.isnan(float(out["local_start_hour"].iloc[0])))


class TestHook(unittest.TestCase):
    settings = ci.ContextSettings(hook_games=3, hook_min_starts=2)

    def starts(self, rows: list[tuple[int, int, int, bool]]) -> pd.DataFrame:
        """Rows of (team, pitches, batters, counted), one game per row in time order."""
        return pd.DataFrame(
            {
                "game_pk": range(1, len(rows) + 1),
                "team_id": [team for team, *_ in rows],
                "game_start": pd.to_datetime("2024-05-01") + pd.to_timedelta(range(len(rows)), "D"),
                "pitches": [pitches for _, pitches, _, _ in rows],
                "batters": [batters for _, _, batters, _ in rows],
                "counted": [counted for *_, counted in rows],
            }
        )

    def hook(self, rows: list[tuple[int, int, int, bool]]) -> pd.DataFrame:
        return ci.team_hook(self.starts(rows), self.settings).set_index("game_pk")

    def test_window_holds_the_previous_games_of_the_team_and_never_the_game_itself(self) -> None:
        out = self.hook(
            [
                (1, 80, 20, True),  # game 1
                (2, 999, 99, True),  # another team: never in team 1's window
                (1, 100, 18, True),  # game 3
                (1, 60, 19, True),  # game 4: window = games 1 and 3
                (1, 90, 25, True),  # game 5: window = games 1, 3, 4
            ]
        )
        self.assertTrue(math.isnan(num(out, 1, "team_starter_pitches_r20")))  # no earlier game
        self.assertTrue(math.isnan(num(out, 3, "team_starter_pitches_r20")))  # one game: under min
        self.assertAlmostEqual(num(out, 4, "team_starter_pitches_r20"), 90.0)  # (80 + 100) / 2
        self.assertAlmostEqual(num(out, 4, "team_starter_bf_r20"), 19.0)  # (20 + 18) / 2
        self.assertAlmostEqual(num(out, 4, "team_tto3_share_r20"), 0.5)  # 20 yes, 18 no
        self.assertAlmostEqual(num(out, 5, "team_starter_pitches_r20"), 80.0)  # (80+100+60)/3
        self.assertAlmostEqual(num(out, 5, "team_tto3_share_r20"), 2 / 3)  # 20 and 19 yes

    def test_window_drops_the_oldest_game(self) -> None:
        out = self.hook([(1, 50, 10, True)] * 4 + [(1, 110, 25, True), (1, 0, 0, True)])
        # game 6 sees games 3, 4 and 5
        self.assertAlmostEqual(num(out, 6, "team_starter_pitches_r20"), (50 + 50 + 110) / 3)

    def test_changing_the_game_or_later_ones_never_moves_an_earlier_value(self) -> None:
        rows = [(1, 80, 20, True), (1, 90, 21, True), (1, 70, 17, True), (1, 85, 22, True)]
        base = self.hook(rows)
        changed = self.hook([*rows[:3], (1, 10, 3, True)])
        for game in (1, 2, 3, 4):
            a = num(base, game, "team_starter_pitches_r20")
            b = num(changed, game, "team_starter_pitches_r20")
            self.assertTrue((math.isnan(a) and math.isnan(b)) or a == b)

    def test_a_game_finished_later_keeps_its_slot_and_adds_nothing(self) -> None:
        out = self.hook(
            [(1, 80, 20, True), (1, 120, 30, False), (1, 100, 18, True), (1, 60, 19, True)]
        )
        # game 4's window is games 1, 2, 3 (three slots); game 2 adds nothing, so two starts count
        self.assertAlmostEqual(num(out, 4, "team_starter_pitches_r20"), 90.0)
        self.assertAlmostEqual(num(out, 4, "team_tto3_share_r20"), 0.5)
        # the finished-later game still gets its own pre-game values
        self.assertTrue(math.isnan(num(out, 2, "team_starter_pitches_r20")))

    def test_a_missing_pitch_count_adds_nothing(self) -> None:
        rows = self.starts(
            [(1, 80, 20, True), (1, 0, 0, True), (1, 100, 18, True), (1, 60, 19, True)]
        )
        rows["pitches"] = rows["pitches"].astype(float)
        rows.loc[1, "pitches"] = float("nan")
        out = ci.team_hook(rows, self.settings).set_index("game_pk")
        self.assertAlmostEqual(num(out, 4, "team_starter_pitches_r20"), 90.0)

    def test_third_time_through_the_order_starts_at_nineteen_batters(self) -> None:
        out = self.hook([(1, 80, 18, True), (1, 80, 19, True), (1, 80, 19, True)])
        self.assertAlmostEqual(num(out, 3, "team_tto3_share_r20"), 0.5)


class TestRegistration(unittest.TestCase):
    def test_the_groups_are_built_into_the_frame_but_are_not_model_inputs(self) -> None:
        from src.strikeouts import strikeout_features as sf

        built = [c for columns in sf.EXPERIMENT_GROUPS.values() for c in columns]
        self.assertEqual(sorted(built), sorted(ci.METRIC_COLUMNS))
        self.assertTrue(set(built) <= sf.LAG1_TABLE_COLUMNS)
        default = sf.build_strikeout_feature_set().columns
        self.assertFalse(set(built) & set(default))
        for group in sf.EXPERIMENT_GROUPS:
            self.assertNotIn(group, sf.STRIKEOUT_GROUPS)
        # they still pass the leak guard when someone adds them to a feature set
        feature_set = FeatureSet(version="strikeout", columns=tuple(built))
        sf.require_pre_game_strikeout_features(feature_set, frozenset())


class TestSqlAndFrame(unittest.TestCase):
    def connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze; CREATE SCHEMA gold")
        connection.execute(
            """CREATE TABLE silver.games AS SELECT * FROM (VALUES
               (1, 2021, TIMESTAMP '2021-07-01 20:10:00', 'Chicago Cubs', 10, 11),
               (2, 2024, TIMESTAMP '2024-07-02 22:10:00', 'Seattle Mariners', 12, 10))
               AS t(game_pk, season, game_date, home_team, home_team_id, away_team_id)"""
        )
        connection.execute(
            """CREATE TABLE silver.game_boxscore AS SELECT * FROM (VALUES
               (1, 100, 101), (2, 102, NULL)) AS t(game_pk, "homeSP_ID", "awaySP_ID")"""
        )
        connection.execute(
            """CREATE TABLE silver.lineup_actual AS SELECT * FROM (VALUES
               (1, TRUE, 9, 1), (1, TRUE, 8, 6), (1, FALSE, 9, 1), (1, FALSE, 8, 6),
               (2, TRUE, 9, 10), (2, FALSE, 9, 1)) AS t(game_pk, is_home, batting_order, fielding_pos)"""
        )
        connection.execute(
            """CREATE TABLE silver.game_crosswalk AS SELECT * FROM (VALUES
               ('CHN202107010', 1)) AS t(retrosheet_game_id, mlb_gamepk)"""
        )
        connection.execute(
            """CREATE TABLE bronze.retro_games AS SELECT * FROM (VALUES
               ('CHN202107010', 'CHI11', 'N')) AS t(retrosheet_game_id, park_id, day_night)"""
        )
        connection.execute(
            """CREATE TABLE bronze.mlb_schedule_info AS SELECT * FROM (VALUES
               (2, 'America/Los_Angeles')) AS t(game_pk, venue_time_zone)"""
        )
        connection.execute(
            """CREATE TABLE gold.pitcher_appearance AS SELECT * FROM (VALUES
               (1, 10, TIMESTAMP '2021-07-01 20:10:00', TRUE, 90, 22),
               (1, 11, TIMESTAMP '2021-07-01 20:10:00', TRUE, 70, 17),
               (1, 11, TIMESTAMP '2021-07-01 20:10:00', FALSE, 20, 5))
               AS t(game_pk, team_id, game_start, is_starter, pitches, batters)"""
        )
        return connection

    def test_games_sql_finds_the_batting_pitcher_and_retrosheets_park(self) -> None:
        games = self.connection().execute(ci.games_sql()).df().set_index("game_pk")
        self.assertTrue(bool(games.loc[1, "pitcher_bats"]))  # a position-1 slot in both lineups
        # game 2: one pitcher-slot lineup against a designated hitter (a two-way player), not a no-DH game
        self.assertFalse(bool(games.loc[2, "pitcher_bats"]))
        self.assertEqual(games.loc[1, "park_id"], "CHI11")
        self.assertEqual(games.loc[1, "retro_night"], 1)
        self.assertTrue(pd.isna(games.loc[2, "park_id"]))
        self.assertTrue(pd.isna(games.loc[2, "retro_night"]))

    def test_starts_sql_gives_each_starter_his_own_team(self) -> None:
        starts = self.connection().execute(ci.starts_sql()).df().set_index("pitcher_id")
        self.assertEqual(starts.loc[100, "team_id"], 10)
        self.assertEqual(starts.loc[101, "team_id"], 11)
        self.assertEqual(len(starts), 3)  # game 2 has no away starter

    def test_team_starts_sql_keeps_starters_only(self) -> None:
        rows = self.connection().execute(ci.team_starts_sql()).df()
        self.assertEqual(len(rows), 2)
        self.assertTrue(bool(rows["counted"].all()))

    def test_build_frame_one_row_per_start_with_game_and_team_values(self) -> None:
        connection = self.connection()
        inputs = ci.ContextInputs(
            starts=connection.execute(ci.starts_sql()).df(),
            games=connection.execute(ci.games_sql()).df(),
            team_starts=connection.execute(ci.team_starts_sql()).df(),
        )
        frame = ci.build_frame(inputs).set_index(["game_pk", "pitcher_id"])
        self.assertEqual(len(frame), 3)
        self.assertEqual(num(frame, (1, 100), "no_dh_game"), 1)
        self.assertEqual(num(frame, (1, 101), "no_dh_game"), 1)  # both starters share the game
        self.assertEqual(num(frame, (2, 102), "no_dh_game"), 0)
        # game 1 at Wrigley: 20:10 Eastern is 19:10 Central; game 2 in Seattle: 22:10 is 19:10
        self.assertAlmostEqual(num(frame, (1, 100), "local_start_hour"), 19 + 10 / 60)
        self.assertAlmostEqual(num(frame, (2, 102), "local_start_hour"), 19 + 10 / 60)
        self.assertEqual(frame.loc[(1, 100), "park_time_zone"], "America/Chicago")
        self.assertEqual(frame.loc[(2, 102), "park_time_zone"], "America/Los_Angeles")
        self.assertEqual(num(frame, (2, 102), "era_pitch_clock"), 1)
        self.assertTrue(math.isnan(num(frame, (1, 100), "team_starter_pitches_r20")))


if __name__ == "__main__":
    unittest.main()
