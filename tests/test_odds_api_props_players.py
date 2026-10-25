"""Tests for src/odds/odds_api/props_players.py: name keys, the pool order, ties and the table.

Synthetic rows and an in-memory DuckDB only.
"""

from __future__ import annotations

import datetime as dt
import unittest

import duckdb
import pandas as pd

from src.odds.odds_api import props_players as pp

GAME = 100
SEASON = 2025
HOME, AWAY = 1, 2


def appearance(pitcher: int, name: str, game: int = GAME, team: int = HOME) -> pp.Appearance:
    return pp.Appearance(game, pitcher, name, SEASON, team)


def pools(
    appearances: list[pp.Appearance],
    register: list[pp.RegisterName] | None = None,
    starts: list[pp.Start] | None = None,
) -> pp.Pools:
    return pp.build_pools(appearances, register or [], starts or [])


def match(
    name: str, the_pools: pp.Pools, game: int = GAME, teams: tuple[int, ...] = (HOME, AWAY)
) -> pp.Match:
    return pp.match_name(name, game, SEASON, list(teams), the_pools)


class TestNames(unittest.TestCase):
    def test_normalize_drops_accents_punctuation_and_suffixes(self) -> None:
        self.assertEqual(pp.normalize("José Quintana Jr."), "jose quintana")
        self.assertEqual(pp.normalize("Michael King II"), "michael king")
        self.assertEqual(pp.normalize("Travis d'Arnaud"), "travis darnaud")
        self.assertEqual(pp.normalize("Jung-hoo Lee"), "jung hoo lee")

    def test_name_keys_include_the_name_without_a_middle_initial(self) -> None:
        self.assertEqual(
            pp.name_keys("Carlos F. Rodriguez"), {"carlos f rodriguez", "carlos rodriguez"}
        )
        self.assertEqual(pp.name_keys(None), frozenset())

    def test_statcast_names_are_turned_around(self) -> None:
        self.assertEqual(pp.statcast_full_name("Darvish, Yu"), "Yu Darvish")

    def test_register_names_add_usage_and_given_first_names(self) -> None:
        names = pp.pitcher_names(
            [appearance(7, "Boyd, Matthew")], [pp.RegisterName(7, "Matt", "Boyd", "Matthew Robert")]
        )
        self.assertEqual(names[7], {"matthew boyd", "matt boyd"})

    def test_loose_matches_last_name_and_initial_or_a_swap(self) -> None:
        names = {
            1: frozenset({"zac thornton"}),
            2: frozenset({"davis daniel"}),
            3: frozenset({"trent thornton"}),
        }
        self.assertEqual(pp.loose("Zach Thornton", names, names), {1})
        self.assertEqual(pp.loose("Daniel Davis", names, names), {2})
        self.assertEqual(pp.loose("Bob Smith", names, names), set())


class TestPoolOrder(unittest.TestCase):
    def test_a_pitcher_in_the_game_beats_a_namesake_elsewhere(self) -> None:
        the_pools = pools(
            [
                appearance(10, "Castillo, Luis F."),
                appearance(20, "Castillo, Luis", game=999, team=3),
            ],
            [pp.RegisterName(10, "Luis", "Castillo", "Luis Felipe")],
        )
        self.assertEqual(match("Luis Castillo", the_pools), pp.Match(10, "pitched_in_game", 1))

    def test_a_scratched_starter_is_found_on_his_team(self) -> None:
        the_pools = pools(
            [appearance(10, "Smith, Al"), appearance(30, "Jones, Bo", game=200, team=AWAY)]
        )
        self.assertEqual(match("Bo Jones", the_pools), pp.Match(30, "team_season", 1))

    def test_a_loose_match_in_the_game_comes_before_the_league(self) -> None:
        the_pools = pools(
            [appearance(10, "Thornton, Zac"), appearance(40, "Thornton, Zach", game=300, team=9)]
        )
        self.assertEqual(
            match("Zach Thornton", the_pools), pp.Match(10, "pitched_in_game_loose", 1)
        )

    def test_the_league_is_the_last_pool(self) -> None:
        the_pools = pools([appearance(50, "Skenes, Paul", game=400, team=9)])
        self.assertEqual(
            match("Paul Skenes", the_pools, game=500, teams=()), pp.Match(50, "league_season", 1)
        )

    def test_two_namesakes_in_the_game_are_ambiguous(self) -> None:
        the_pools = pools(
            [appearance(10, "Garcia, Luis"), appearance(11, "Garcia, Luis", team=AWAY)]
        )
        self.assertEqual(match("Luis Garcia", the_pools), pp.Match(None, "ambiguous", 2))

    def test_a_loose_match_must_be_unique(self) -> None:
        the_pools = pools(
            [appearance(10, "Thornton, Zac"), appearance(11, "Thornton, Zane", team=AWAY)]
        )
        self.assertEqual(match("Zach Thornton", the_pools), pp.Match(None, "ambiguous", 2))

    def test_no_match_anywhere(self) -> None:
        self.assertEqual(
            match("Nobody Here", pools([appearance(10, "Smith, Al")])),
            pp.Match(None, "unmatched", 0),
        )


class TestStartsTieBreak(unittest.TestCase):
    def setUp(self) -> None:
        self.appearances = [
            appearance(10, "Castillo, Luis", game=1),
            appearance(11, "Castillo, Luis", game=2),
        ]

    def starts(self, ace: int, other: int) -> list[pp.Start]:
        return [pp.Start(g, SEASON, HOME, 10) for g in range(ace)] + [
            pp.Start(100 + g, SEASON, HOME, 11) for g in range(other)
        ]

    def test_the_pitcher_with_the_most_starts_settles_a_team_season_tie(self) -> None:
        the_pools = pools(self.appearances, starts=self.starts(30, 2))
        self.assertEqual(
            match("Luis Castillo", the_pools, game=777), pp.Match(10, "team_season_starts", 2)
        )

    def test_too_few_starts_leave_it_ambiguous(self) -> None:
        the_pools = pools(self.appearances, starts=self.starts(pp.MIN_DECIDING_STARTS - 1, 0))
        self.assertEqual(match("Luis Castillo", the_pools, game=777).method, "ambiguous")

    def test_equal_starts_leave_it_ambiguous(self) -> None:
        the_pools = pools(self.appearances, starts=self.starts(10, 10))
        self.assertEqual(match("Luis Castillo", the_pools, game=777).method, "ambiguous")


class TestOutputRow(unittest.TestCase):
    def test_team_and_started_game_come_from_the_game(self) -> None:
        the_pools = pools([appearance(10, "Smith, Al", team=AWAY)])
        prop = pp.Prop(GAME, "Al Smith", SEASON, "R", HOME, AWAY)
        row = pp.match_prop(prop, the_pools, {GAME: frozenset({10, 99})})
        self.assertEqual((row["mlbam_id"], row["team_id"], row["started_game"]), (10, AWAY, True))

    def test_a_game_without_a_boxscore_has_no_started_flag(self) -> None:
        the_pools = pools([appearance(10, "Smith, Al", game=1)])
        prop = pp.Prop(555, "Al Smith", SEASON, "D", HOME, AWAY)
        row = pp.match_prop(prop, the_pools, {})
        self.assertEqual((row["mlbam_id"], row["team_id"], row["started_game"]), (10, None, None))


def warehouse(
    all_star_teams: tuple[str, str] = ("American League All-Stars", "National League All-Stars"),
) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    for schema in ("bronze", "silver", "gold"):
        connection.execute(f"CREATE SCHEMA {schema}")
    cutoff = dt.datetime(2025, 6, 1, 23, 10, tzinfo=dt.UTC)
    connection.register(
        "_close",
        pd.DataFrame(
            {
                "game_pk": [GAME, 600],
                "cutoff_ts": [cutoff, cutoff],
                "game_type": ["R", "A"],
                "home_team": ["Home Club", all_star_teams[0]],
                "away_team": ["Away Club", all_star_teams[1]],
            }
        ),
    )
    connection.execute("CREATE TABLE gold.odds_api_close_by_game AS SELECT * FROM _close")
    connection.execute("""
        CREATE TABLE silver.odds_api_pitcher_prop_prices AS SELECT * FROM (VALUES
            (100, 'Al Smith'), (100, 'Al Smith'), (100, 'Bo Jones'), (600, 'Paul Skenes')
        ) t(game_pk, player_name)""")
    connection.execute("""
        CREATE TABLE silver.teams AS SELECT * FROM (VALUES (1, 'Home Club'), (2, 'Away Club'))
        t(team_id, team_name)""")
    connection.execute("""
        CREATE TABLE silver.team_game AS SELECT * FROM (VALUES
            (100, 2025, 1, true), (100, 2025, 2, false), (300, 2025, 9, true), (300, 2025, 2, false)
        ) t(game_pk, season, team_id, is_home)""")
    connection.execute("""
        CREATE TABLE silver.pitches AS SELECT * FROM (VALUES
            (100, 10, 'Smith, Al', 2025, 'Top'), (100, 20, 'Jones, Bo', 2025, 'Bot'),
            (300, 50, 'Skenes, Paul', 2025, 'Top')
        ) t(game_pk, pitcher, player_name, game_year, inning_topbot)""")
    connection.execute("""
        CREATE TABLE silver.game_boxscore AS SELECT 100 AS game_pk, 10 AS "homeSP_ID", 20 AS "awaySP_ID" """)
    connection.execute("""
        CREATE TABLE bronze.chadwick_register AS
        SELECT '10' AS key_mlbam, 'Al' AS name_first, 'Smith' AS name_last, 'Albert' AS name_given""")
    return connection


class TestBuild(unittest.TestCase):
    def test_writes_one_row_per_game_and_name(self) -> None:
        connection = warehouse()
        pp.build(connection)
        rows = connection.execute(f"""
            SELECT game_pk, player_name, mlbam_id, match_method, team_id, started_game
            FROM {pp.PLAYERS_TABLE} ORDER BY game_pk, player_name""").fetchall()
        self.assertEqual(
            rows,
            [
                (100, "Al Smith", 10, "pitched_in_game", 1, True),
                (100, "Bo Jones", 20, "pitched_in_game", 2, True),
                (600, "Paul Skenes", 50, "league_season", None, None),
            ],
        )

    def test_an_unknown_team_outside_the_all_star_game_stops_the_build(self) -> None:
        connection = warehouse()
        connection.execute("DELETE FROM silver.teams WHERE team_id = 2")
        with self.assertRaises(RuntimeError):
            pp.build(connection)


if __name__ == "__main__":
    unittest.main()
