"""Tests for src/players/bullpen_availability.py.

Who is on hand, the rest states, the frozen rest effect, the team columns, no look-ahead, the
gates and the experiment wiring. Small hand-made schedules and one simulated league in an
in-memory DuckDB; no warehouse file.
"""

from __future__ import annotations

import unittest
from collections.abc import Hashable, Sequence
from typing import ClassVar, NamedTuple, cast
from unittest import mock

import duckdb
import numpy as np
import pandas as pd

from src.features import feature_sets
from src.modeling import elo_model
from src.modeling import model_experiments as me
from src.players import bullpen_availability as ba
from src.players.player_features import LEAGUE_SEASON_CONSTANTS
from src.warehouse.warehouse_meta import DataQualityError
from tests.support import create_table

ACTUAL_WOBA = 0.9
"""wOBA value written on every ball in play: never the number the tables should use."""
RELIEVER_KEY = ["game_pk", "team_id", "pitcher_id"]
TEAM_KEY = ["game_pk", "team_id"]
STATE_KEY = ["yesterday_bucket", "pitched_two_days_ago"]


class Game(NamedTuple):
    """One scheduled game; ``start`` is its first pitch, e.g. ``2022-06-01 19:05:00``."""

    game_pk: int
    start: str
    home: int
    away: int
    home_starter: int
    away_starter: int


class Outing(NamedTuple):
    """One pitcher's work in one game. Every batter ends on a ball in play worth ``xwoba``."""

    game_pk: int
    pitcher: int
    home: bool
    pitches: int
    batters: int
    xwoba: float = 0.300


def pitch_rows(outings: Sequence[Outing]) -> pd.DataFrame:
    """Statcast-like pitch rows for ``outings`` (the columns the module reads)."""
    rows: list[dict[str, object]] = []
    at_bat = 0
    for outing in outings:
        for batter in range(outing.batters):
            at_bat += 1
            # the first batters take the pitches that do not divide evenly
            count = outing.pitches // outing.batters + (batter < outing.pitches % outing.batters)
            for position in range(count):
                last = position == count - 1
                rows.append(
                    {
                        "game_pk": outing.game_pk,
                        "pitcher": outing.pitcher,
                        "inning_topbot": "Top" if outing.home else "Bot",
                        "at_bat_number": at_bat,
                        "woba_denom": 1.0 if last else np.nan,
                        "woba_value": ACTUAL_WOBA if last else np.nan,
                        "type": "X" if last else "B",
                        "estimated_woba_using_speedangle": outing.xwoba if last else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def warehouse(
    games: Sequence[Game], pitches: pd.DataFrame, appearances: bool = True
) -> duckdb.DuckDBPyConnection:
    """An in-memory warehouse with the three silver tables (and ``gold.pitcher_appearance``)."""
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
    starts = pd.to_datetime([game.start for game in games])
    create_table(
        connection,
        "silver.games",
        pd.DataFrame(
            {
                "game_pk": [game.game_pk for game in games],
                "season": starts.year,
                "local_date": starts.date,
                "game_date": starts,
                "home_team_id": [game.home for game in games],
                "away_team_id": [game.away for game in games],
            }
        ),
    )
    create_table(
        connection,
        "silver.game_boxscore",
        pd.DataFrame(
            {
                "game_pk": [game.game_pk for game in games],
                "homeSP_ID": [game.home_starter for game in games],
                "awaySP_ID": [game.away_starter for game in games],
            }
        ),
    )
    create_table(connection, "silver.pitches", pitches)
    if appearances:
        connection.execute(f"CREATE TABLE {ba.APPEARANCE_TABLE} AS {ba.appearance_sql()}")
    return connection


def daily_games(first_day: int, last_day: int) -> list[Game]:
    """Team 1 at home to team 2 every evening of June 2022; game ``d`` is played on June ``d``."""
    return [
        Game(day, f"2022-06-{day:02d} 19:05:00", 1, 2, 100 + day, 200 + day)
        for day in range(first_day, last_day + 1)
    ]


def on_hand(
    games: Sequence[Game],
    outings: Sequence[Outing],
    settings: ba.AvailabilitySettings = ba.SETTINGS,
) -> pd.DataFrame:
    """The relievers on hand for every team-game, indexed by (game, team, pitcher)."""
    connection = warehouse(games, pitch_rows(outings))
    try:
        frame = connection.execute(ba.candidates_sql(settings)).df()
    finally:
        connection.close()
    return frame.set_index(RELIEVER_KEY).sort_index()


def of_pitcher(frame: pd.DataFrame, team: int, pitcher: int) -> pd.DataFrame:
    """``pitcher``'s rows in ``team``'s bullpen, in game order."""
    rows = frame.reset_index()
    his = rows[(rows["team_id"] == team) & (rows["pitcher_id"] == pitcher)]
    return his.sort_values("game_pk")


def games_on_hand(frame: pd.DataFrame, team: int, pitcher: int) -> list[int]:
    """The games for which ``pitcher`` is in ``team``'s bullpen."""
    return [int(game) for game in of_pitcher(frame, team, pitcher)["game_pk"]]


def cell(frame: pd.DataFrame, key: Hashable, column: str) -> float:
    """One value of ``frame`` as a number (a flag reads 0.0 or 1.0, a NULL reads NaN)."""
    return float(cast("float", frame.at[key, column]))


def cells(frame: pd.DataFrame, key: Hashable, columns: Sequence[str]) -> list[float]:
    """Several values of one row of ``frame``."""
    return [cell(frame, key, column) for column in columns]


class TestAppearances(unittest.TestCase):
    def test_one_row_per_pitcher_with_his_team_role_and_counts(self) -> None:
        outings = [
            Outing(1, 101, True, 61, 20),  # the home starter
            Outing(1, 11, True, 20, 5, xwoba=0.400),
            Outing(1, 201, False, 50, 18),
        ]
        connection = warehouse(daily_games(1, 1), pitch_rows(outings))
        rows = connection.execute(f"SELECT * FROM {ba.APPEARANCE_TABLE}").df()
        connection.close()
        rows = rows.set_index("pitcher_id")
        columns = ["team_id", "is_starter", "pitches", "batters"]
        self.assertEqual(sorted(rows.index), [11, 101, 201])
        self.assertEqual(cells(rows, 101, columns), [1, 1, 61, 20])
        self.assertEqual(cells(rows, 201, columns), [2, 1, 50, 18])  # he pitched the bottom halves
        self.assertEqual(cells(rows, 11, columns), [1, 0, 20, 5])
        self.assertAlmostEqual(cell(rows, 11, "woba_den"), 5.0)
        self.assertAlmostEqual(cell(rows, 11, "xwoba_num"), 5 * 0.400)  # not the actual 0.9

    def test_expected_woba_is_the_estimate_on_contact_and_the_result_elsewhere(self) -> None:
        def pitch(
            at_bat: int, kind: str, denom: float, value: float, estimate: float
        ) -> dict[str, object]:
            return {
                "game_pk": 1, "pitcher": 11, "inning_topbot": "Top", "at_bat_number": at_bat,
                "woba_denom": denom, "woba_value": value, "type": kind,
                "estimated_woba_using_speedangle": estimate,
            }  # fmt: skip

        pitches = pd.DataFrame(
            [
                pitch(1, "B", np.nan, np.nan, np.nan),  # a ball in the middle of an at-bat
                pitch(1, "X", 1.0, 0.9, 0.250),  # contact with an estimate: 0.250
                pitch(2, "X", 1.0, 0.9, np.nan),  # contact without one: the result, 0.9
                pitch(3, "S", 1.0, 0.0, np.nan),  # a strikeout: 0
                pitch(4, "B", 1.0, 0.69, np.nan),  # a walk: 0.69
                pitch(5, "B", 0.0, 0.0, np.nan),  # an intentional walk: not a wOBA appearance
                pitch(6, "B", 1.0, 0.69, 0.111),  # a walk Savant gave an estimate: still 0.69
            ]
        )
        connection = warehouse(daily_games(1, 1), pitches)
        row = connection.execute(
            f"SELECT pitches, batters, woba_den, xwoba_num FROM {ba.APPEARANCE_TABLE}"
        ).fetchone()
        connection.close()
        assert row is not None
        self.assertEqual(row[:2], (7, 6))
        self.assertAlmostEqual(row[2], 5.0)
        self.assertAlmostEqual(row[3], 0.250 + 0.9 + 0.0 + 0.69 + 0.69)


class TestOnHand(unittest.TestCase):
    def test_a_relief_outing_keeps_him_on_hand_for_fourteen_days(self) -> None:
        frame = on_hand(daily_games(1, 20), [Outing(1, 11, True, 20, 5)])
        self.assertEqual(games_on_hand(frame, 1, 11), list(range(2, 16)))  # June 2 to June 15
        self.assertEqual(games_on_hand(frame, 2, 11), [])  # never the other team's

    def test_the_window_length_is_a_setting(self) -> None:
        settings = ba.AvailabilitySettings(roster_days=3)
        frame = on_hand(daily_games(1, 20), [Outing(1, 11, True, 20, 5)], settings)
        self.assertEqual(games_on_hand(frame, 1, 11), [2, 3, 4])

    def test_his_own_game_is_not_counted(self) -> None:
        frame = on_hand(daily_games(1, 14), [Outing(12, 15, True, 20, 5)])  # a debut on June 12
        self.assertEqual(games_on_hand(frame, 1, 15), [13, 14])

    def test_the_games_starter_is_not_in_the_bullpen(self) -> None:
        games = daily_games(1, 8)
        games[4] = games[4]._replace(home_starter=12)  # he starts on June 5
        outings = [Outing(3, 12, True, 20, 5), Outing(5, 12, True, 70, 20)]
        frame = on_hand(games, outings)
        self.assertEqual(games_on_hand(frame, 1, 12), [4, 6, 7, 8])
        # his start counts as work the day after, but not as a relief game
        columns = ["pitches_1d", "relief_games", "relief_batters"]
        self.assertEqual(cells(frame, (6, 1, 12), columns), [70, 1, 5])

    def test_a_game_without_a_listed_starter_keeps_its_bullpen(self) -> None:
        connection = warehouse(daily_games(1, 3), pitch_rows([Outing(1, 11, True, 20, 5)]))
        connection.execute('UPDATE silver.game_boxscore SET "homeSP_ID" = NULL WHERE game_pk = 2')
        connection.execute("DELETE FROM silver.game_boxscore WHERE game_pk = 3")
        frame = connection.execute(ba.candidates_sql()).df()
        connection.close()
        self.assertEqual(sorted(frame["game_pk"]), [2, 3])

    def test_a_pitcher_who_only_started_is_not_a_reliever(self) -> None:
        frame = on_hand(daily_games(1, 8), [Outing(1, 101, True, 90, 25)])
        self.assertEqual(games_on_hand(frame, 1, 101), [])

    def test_he_leaves_when_he_pitches_for_another_team(self) -> None:
        outings = [Outing(2, 13, True, 20, 5), Outing(4, 13, False, 15, 4)]  # team 1, then team 2
        frame = on_hand(daily_games(1, 10), outings)
        # until his first game for team 2 has started, nothing says he has moved
        self.assertEqual(games_on_hand(frame, 1, 13), [3, 4])
        self.assertEqual(games_on_hand(frame, 2, 13), [5, 6, 7, 8, 9, 10])
        # his outing in game 4 was for team 2: he did not appear for team 1, whose list he is on
        self.assertEqual(cell(frame, (4, 1, 13), "appeared"), 0)

    def test_he_comes_back_when_he_pitches_for_the_team_again(self) -> None:
        outings = [
            Outing(2, 13, True, 20, 5),
            Outing(4, 13, False, 15, 4),
            Outing(7, 13, True, 10, 3),
        ]
        frame = on_hand(daily_games(1, 10), outings)
        self.assertEqual(games_on_hand(frame, 1, 13), [3, 4, 8, 9, 10])
        self.assertEqual(games_on_hand(frame, 2, 13), [5, 6, 7])

    def test_a_reliever_who_never_pitches_again_stays_for_the_window(self) -> None:
        # nobody knows before a game that an outing was his last
        frame = on_hand(daily_games(1, 30), [Outing(10, 14, True, 20, 5)])
        self.assertEqual(games_on_hand(frame, 1, 14), list(range(11, 25)))

    def test_work_and_team_games_are_counted_inside_the_window(self) -> None:
        outings = [
            Outing(1, 11, True, 20, 5),
            Outing(2, 11, True, 12, 3),
            Outing(9, 11, True, 30, 8),
        ]
        frame = on_hand(daily_games(1, 20), outings)
        columns = ["relief_games", "relief_batters", "team_games"]
        self.assertEqual(cells(frame, (2, 1, 11), columns), [1, 5, 1])
        self.assertEqual(cells(frame, (10, 1, 11), columns), [3, 16, 9])
        # on June 16 the window opens on June 2: the first outing has dropped out
        self.assertEqual(cells(frame, (16, 1, 11), columns), [2, 11, 14])

    def test_whether_he_then_pitched_is_recorded_for_the_rest_effect(self) -> None:
        outings = [Outing(1, 11, True, 20, 5), Outing(3, 11, True, 10, 3)]
        his = of_pitcher(on_hand(daily_games(1, 5), outings), 1, 11)
        self.assertEqual(his["game_pk"].tolist(), [2, 3, 4, 5])
        self.assertEqual(his["appeared"].tolist(), [False, True, False, False])


class TestSettings(unittest.TestCase):
    def test_the_defaults_are_the_documented_ones(self) -> None:
        self.assertEqual(
            ba.SETTINGS.model_dump(),
            {
                "roster_days": 14,
                "pitch_buckets": (15, 25, 35),
                "workload_days": 3,
                "quality_prior_pa": 150,
                "fit_last_season": 2021,
                "round_digits": 4,
            },
        )
        self.assertEqual(ba.TEAM_COLUMNS, (
            "bp_rested_share", "bp_pitches_3d", "bp_full_xwoba", "bp_avail_xwoba", "bp_fatigue_xwoba",
        ))  # fmt: skip


class TestRestStates(unittest.TestCase):
    def test_bucket_edges(self) -> None:
        connection = duckdb.connect(":memory:")
        pitches = (0, 1, 15, 16, 25, 26, 35, 36, 80)
        values = ", ".join(f"({count})" for count in pitches)
        rows = connection.execute(
            f"SELECT {ba.yesterday_bucket_sql()} FROM (VALUES {values}) t(pitches_1d)"
        ).fetchall()
        custom = connection.execute(
            f"SELECT {ba.yesterday_bucket_sql(ba.AvailabilitySettings(pitch_buckets=(10,)))} "
            f"FROM (VALUES {values}) t(pitches_1d)"
        ).fetchall()
        connection.close()
        self.assertEqual([row[0] for row in rows], [0, 1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual([row[0] for row in custom], [0, 1, 2, 2, 2, 2, 2, 2, 2])

    def test_yesterday_and_two_days_ago(self) -> None:
        outings = [Outing(1, 11, True, 20, 5), Outing(2, 11, True, 30, 8)]
        his = of_pitcher(on_hand(daily_games(1, 6), outings), 1, 11)
        columns = ["pitches_1d", "pitches_2d", "yesterday_bucket", "pitched_two_days_ago"]
        self.assertEqual(
            his[columns].astype(int).to_numpy().tolist(),
            [
                [20, 0, 2, 0],  # June 2: 20 pitches yesterday
                [30, 20, 3, 1],  # June 3: 30 yesterday, 20 the day before
                [0, 30, 0, 1],  # June 4
                [0, 0, 0, 0],  # June 5
                [0, 0, 0, 0],  # June 6
            ],
        )

    def test_the_first_game_of_a_doubleheader_is_work_before_the_second(self) -> None:
        games = [
            Game(1, "2022-06-01 19:05:00", 1, 2, 101, 201),
            Game(2, "2022-06-02 13:05:00", 1, 2, 102, 202),
            Game(3, "2022-06-02 19:05:00", 1, 2, 103, 203),
        ]
        outings = [Outing(1, 11, True, 10, 3), Outing(2, 11, True, 22, 6)]
        frame = on_hand(games, outings)
        columns = ["pitches_1d", "yesterday_bucket", "team_games"]
        self.assertEqual(cells(frame, (2, 1, 11), columns), [10, 1, 1])
        self.assertEqual(cells(frame, (3, 1, 11), columns), [32, 3, 2])  # and earlier today


class TestQuality(unittest.TestCase):
    LEAGUE = LEAGUE_SEASON_CONSTANTS[2021].league_woba  # the games are in 2022
    PRIOR = ba.SETTINGS.quality_prior_pa

    def test_career_expected_woba_is_shrunk_toward_last_seasons_league(self) -> None:
        outings = [
            Outing(1, 11, True, 40, 10, xwoba=0.200),
            Outing(3, 11, True, 20, 5, xwoba=0.500),
            Outing(4, 11, True, 20, 5, xwoba=0.900),  # the game checked last: not yet known
        ]
        frame = on_hand(daily_games(1, 5), outings)
        self.assertEqual(cell(frame, (2, 1, 11), "career_pa"), 10)
        self.assertAlmostEqual(
            cell(frame, (2, 1, 11), "xwoba_eb"),
            (10 * 0.2 + self.PRIOR * self.LEAGUE) / (10 + self.PRIOR),
        )
        self.assertEqual(cell(frame, (4, 1, 11), "career_pa"), 15)
        self.assertAlmostEqual(
            cell(frame, (4, 1, 11), "xwoba_eb"),
            (10 * 0.2 + 5 * 0.5 + self.PRIOR * self.LEAGUE) / (15 + self.PRIOR),
        )

    def test_the_prior_is_the_previous_seasons_league_rate(self) -> None:
        self.assertNotEqual(self.LEAGUE, LEAGUE_SEASON_CONSTANTS[2022].league_woba)
        frame = on_hand(daily_games(1, 2), [Outing(1, 11, True, 4, 1, xwoba=0.0)])
        self.assertAlmostEqual(
            cell(frame, (2, 1, 11), "xwoba_eb"), self.PRIOR * self.LEAGUE / (1 + self.PRIOR)
        )

    def test_work_for_an_earlier_team_is_part_of_his_career(self) -> None:
        outings = [
            Outing(1, 11, True, 40, 10, xwoba=0.200),
            Outing(3, 11, False, 20, 5, xwoba=0.500),
        ]
        frame = on_hand(daily_games(1, 5), outings)
        # the weight is his work for this team; the quality is his whole career
        self.assertEqual(cells(frame, (4, 2, 11), ["relief_batters", "career_pa"]), [5, 15])
        self.assertAlmostEqual(
            cell(frame, (4, 2, 11), "xwoba_eb"),
            (10 * 0.2 + 5 * 0.5 + self.PRIOR * self.LEAGUE) / (15 + self.PRIOR),
        )


CandidateRow = tuple[int, int, bool, bool, int, int]
"""season, yesterday bucket, pitched two days ago, appeared, relief games, team games."""


class TestRestEffect(unittest.TestCase):
    def _effect(self, rows: list[CandidateRow]) -> pd.DataFrame:
        columns = ["season", *STATE_KEY, "appeared", "relief_games", "team_games"]
        frame = pd.DataFrame(rows, columns=columns)
        frame["game_pk"], frame["team_id"], frame["pitcher_id"] = range(len(frame)), 1, 11
        connection = duckdb.connect(":memory:")
        create_table(connection, ba.CANDIDATES, frame)
        effect = connection.execute(ba.rest_effect_sql()).df()
        connection.close()
        return effect.set_index(STATE_KEY)

    def _rows(self) -> list[CandidateRow]:
        rested = [(2021, 0, False, position < 5, 3, 12) for position in range(10)]  # 0.50 / 0.25
        tired = [(2020, 1, False, position < 2, 4, 10) for position in range(10)]  # 0.20 / 0.40
        eager = [(2021, 0, True, position < 6, 3, 12) for position in range(10)]  # 0.60 / 0.25
        return [*rested, *tired, *eager]

    def test_use_is_measured_against_each_relievers_usual_rate(self) -> None:
        effect = self._effect(self._rows())
        self.assertEqual(cell(effect, (0, False), "reliever_games"), 10)
        self.assertAlmostEqual(cell(effect, (0, False), "relative_use"), 2.0)
        self.assertAlmostEqual(cell(effect, (0, False), "availability"), 1.0)
        self.assertAlmostEqual(cell(effect, (1, False), "relative_use"), 0.5)
        self.assertAlmostEqual(cell(effect, (1, False), "availability"), 0.25)

    def test_availability_never_exceeds_the_rested_state(self) -> None:
        effect = self._effect(self._rows())
        self.assertAlmostEqual(cell(effect, (0, True), "relative_use"), 2.4)
        self.assertAlmostEqual(cell(effect, (0, True), "availability"), 1.0)

    def test_seasons_after_the_frozen_ones_do_not_move_it(self) -> None:
        frozen = self._effect(self._rows())
        later: list[CandidateRow] = [
            (ba.SETTINGS.fit_last_season + 1, 1, False, True, 4, 10) for _ in range(50)
        ]
        pd.testing.assert_frame_equal(frozen, self._effect([*self._rows(), *later]))
        inside: list[CandidateRow] = [
            (ba.SETTINGS.fit_last_season, 1, False, True, 4, 10) for _ in range(50)
        ]
        moved = self._effect([*self._rows(), *inside])
        self.assertGreater(
            cell(moved, (1, False), "availability"), cell(frozen, (1, False), "availability")
        )


class TestTeamColumns(unittest.TestCase):
    """``bullpen_sql`` on hand-made relievers and appearances."""

    def setUp(self) -> None:
        games = [
            *daily_games(6, 9),
            Game(10, "2022-06-10 13:05:00", 1, 2, 110, 210),
            Game(11, "2022-06-10 19:05:00", 1, 2, 111, 211),
        ]
        starts = {game.game_pk: pd.Timestamp(game.start) for game in games}
        self.connection = warehouse(games, pitch_rows([Outing(6, 106, True, 1, 1)]), False)
        relievers = pd.DataFrame(
            {
                "game_pk": [11, 11],
                "team_id": [1, 1],
                "pitcher_id": [11, 12],
                "relief_batters": [30.0, 10.0],
                "availability": [1.0, 0.2],
                "xwoba_eb": [0.300, 0.340],
            }
        )
        create_table(self.connection, ba.RELIEVER_TABLE, relievers)

        def outing(game: int, starter: bool, pitches: int) -> dict[str, object]:
            return {
                "team_id": 1, "is_starter": starter, "game_start": starts[game],
                "game_date": starts[game].date(), "pitches": pitches,
            }  # fmt: skip

        appearances = pd.DataFrame(
            [
                outing(6, False, 99),  # four days before: outside
                outing(7, False, 20),  # three days before: inside
                outing(9, True, 90),  # a start: not relief work
                outing(9, False, 15),
                outing(10, False, 12),  # the first game of the doubleheader
                outing(11, False, 30),  # the game itself
            ]
        )
        create_table(self.connection, ba.APPEARANCE_TABLE, appearances)
        self.table = self.connection.execute(ba.bullpen_sql()).df().set_index(TEAM_KEY)

    def tearDown(self) -> None:
        self.connection.close()

    def test_every_team_game_has_a_row(self) -> None:
        self.assertEqual(len(self.table), 12)
        self.assertTrue(self.table.index.is_unique)

    def test_shares_and_qualities_are_weighted_by_recent_batters(self) -> None:
        self.assertEqual(cell(self.table, (11, 1), "relievers"), 2)
        self.assertAlmostEqual(
            cell(self.table, (11, 1), "bp_rested_share"), (30 * 1.0 + 10 * 0.2) / 40
        )
        self.assertAlmostEqual(
            cell(self.table, (11, 1), "bp_full_xwoba"), (30 * 0.300 + 10 * 0.340) / 40
        )
        available = (30 * 0.300 + 10 * 0.2 * 0.340) / (30 + 10 * 0.2)
        self.assertAlmostEqual(cell(self.table, (11, 1), "bp_avail_xwoba"), round(available, 4))
        self.assertAlmostEqual(
            cell(self.table, (11, 1), "bp_fatigue_xwoba"), round(available - 0.31, 4)
        )

    def test_relief_pitches_cover_three_days_and_earlier_today(self) -> None:
        self.assertEqual(cell(self.table, (11, 1), "bp_pitches_3d"), 20 + 15 + 12)
        self.assertEqual(cell(self.table, (10, 1), "bp_pitches_3d"), 20 + 15)
        self.assertEqual(cell(self.table, (9, 1), "bp_pitches_3d"), 99 + 20)

    def test_a_team_with_nobody_on_hand_has_no_shares(self) -> None:
        self.assertEqual(cells(self.table, (11, 2), ["relievers", "bp_pitches_3d"]), [0, 0])
        for column in ("bp_rested_share", "bp_full_xwoba", "bp_avail_xwoba", "bp_fatigue_xwoba"):
            self.assertTrue(np.isnan(cell(self.table, (11, 2), column)), column)

    def test_game_features_are_home_minus_away(self) -> None:
        create_table(self.connection, ba.BULLPEN_TABLE, self.table.reset_index())
        self.connection.execute(
            f"UPDATE {ba.BULLPEN_TABLE} SET bp_pitches_3d = 40, bp_rested_share = 0.5 "
            "WHERE game_pk = 11 AND team_id = 2"
        )
        games = ba.load_game_features(self.connection)
        assert games is not None
        self.assertEqual(
            list(games.columns[:4]),
            ["game_pk", "home_bp_rested_share", "away_bp_rested_share", "bp_rested_share_diff"],
        )
        self.assertTrue(set(ba.MODEL_COLUMNS) <= set(games.columns))
        games = games.set_index("game_pk")
        self.assertEqual(len(games), 6)
        self.assertEqual(cell(games, 11, "bp_pitches_3d_diff"), 47 - 40)
        self.assertAlmostEqual(cell(games, 11, "bp_rested_share_diff"), 0.8 - 0.5)
        self.assertTrue(np.isnan(cell(games, 11, "bp_full_xwoba_diff")))  # the away side has none

    def test_no_table_no_features(self) -> None:
        self.assertIsNone(ba.load_game_features(self.connection))


# ---------------------------------------------------------------------------
# A simulated league, built end to end
# ---------------------------------------------------------------------------
LEAGUE_SEASONS = (2021, 2022)
LEAGUE_DAYS = 40
LEAGUE_SETTINGS = ba.AvailabilitySettings(fit_last_season=2021)
TRADED = 1006
"""Team 1's reliever who joins team 2 halfway through the second season."""
REAL_LOOKING: dict[str, float] = {
    "mean_relievers": 10.0,
    "mean_rested_share": 0.75,
    "mean_full_xwoba": 0.31,
    "worst_availability": 0.01,
}
"""The gates' sanity ranges are set for real seasons; a toy league is given real averages."""


def simulate_league(seed: int) -> tuple[list[Game], list[Outing]]:
    """Four teams playing every day; relievers who worked yesterday are used far less."""
    rng = np.random.default_rng(seed)
    games: list[Game] = []
    outings: list[Outing] = []
    game_pk = 0
    for season in LEAGUE_SEASONS:
        bullpens = {team: [team * 1000 + number for number in range(7)] for team in (1, 2, 3, 4)}
        last_day: dict[int, int] = {}
        for day in range(LEAGUE_DAYS):
            if season == LEAGUE_SEASONS[-1] and day == LEAGUE_DAYS // 2:
                bullpens[1].remove(TRADED)
                bullpens[2].append(TRADED)
            date = pd.Timestamp(f"{season}-06-01") + pd.Timedelta(days=day)
            pairs = ((1, 2), (3, 4)) if day % 2 == 0 else ((3, 1), (4, 2))
            for slot, (home, away) in enumerate(pairs):
                game_pk += 1
                start = date + pd.Timedelta(hours=13 + 6 * slot, minutes=5)
                starters = {team: team * 1000 + 100 + day % 5 for team in (home, away)}
                games.append(Game(game_pk, str(start), home, away, starters[home], starters[away]))
                for team in (home, away):
                    is_home = team == home
                    outings.append(Outing(game_pk, starters[team], is_home, 80, 22, 0.320))
                    weights = np.array(
                        [0.15 if last_day.get(arm) == day - 1 else 1.0 for arm in bullpens[team]]
                    )
                    share = weights / weights.sum()
                    for arm in rng.choice(bullpens[team], size=3, replace=False, p=share).tolist():
                        pitches = int(rng.integers(6, 45))
                        quality = 0.260 + 0.02 * (arm % 7)
                        batters = max(1, pitches // 4)
                        outings.append(Outing(game_pk, arm, is_home, pitches, batters, quality))
                        last_day[arm] = day
    return games, outings


def built(games: Sequence[Game], outings: Sequence[Outing]) -> duckdb.DuckDBPyConnection:
    """The league's warehouse with the four tables built."""
    connection = warehouse(games, pitch_rows(outings), appearances=False)
    ba.build_tables(connection, LEAGUE_SETTINGS)
    return connection


def table(connection: duckdb.DuckDBPyConnection, name: str, key: list[str]) -> pd.DataFrame:
    """Every row of ``name``, sorted by ``key``."""
    return connection.execute(f"SELECT * FROM {name} ORDER BY {', '.join(key)}").df()


def is_reliever(pitcher: int) -> bool:
    """The simulator numbers a team's relievers 0-6 and its starters from 100."""
    return pitcher % 1000 < 100


class SimulatedLeague(unittest.TestCase):
    """Two short seasons built once for the class."""

    games: ClassVar[list[Game]]
    outings: ClassVar[list[Outing]]
    start: ClassVar[dict[int, pd.Timestamp]]
    connection: ClassVar[duckdb.DuckDBPyConnection]
    relievers: ClassVar[pd.DataFrame]
    teams: ClassVar[pd.DataFrame]
    effect: ClassVar[pd.DataFrame]

    @classmethod
    def setUpClass(cls) -> None:
        cls.games, cls.outings = simulate_league(seed=11)
        cls.start = {game.game_pk: pd.Timestamp(game.start) for game in cls.games}
        cls.connection = built(cls.games, cls.outings)
        cls.relievers = table(cls.connection, ba.RELIEVER_TABLE, RELIEVER_KEY)
        cls.teams = table(cls.connection, ba.BULLPEN_TABLE, TEAM_KEY)
        cls.effect = table(cls.connection, ba.REST_EFFECT_TABLE, STATE_KEY)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.connection.close()


class TestBuiltTables(SimulatedLeague):
    def test_every_rest_state_is_measured_and_work_lowers_availability(self) -> None:
        self.assertEqual(len(self.effect), 10)
        fresh = (self.effect["yesterday_bucket"] == 0) & ~self.effect["pitched_two_days_ago"]
        self.assertEqual(self.effect.loc[fresh, "availability"].tolist(), [1.0])
        worked = self.effect[self.effect["yesterday_bucket"] > 0]
        self.assertLess(worked["availability"].max(), 0.6)  # the simulator uses them 0.15 as often
        self.assertTrue(self.effect["availability"].between(0, 1).all())

    def test_the_roster_matches_a_plain_python_reading_of_the_rules(self) -> None:
        side = {game.game_pk: (game.home, game.away) for game in self.games}
        starters = {game.game_pk: (game.home_starter, game.away_starter) for game in self.games}
        start = self.start

        def team_of(outing: Outing) -> int:
            return side[outing.game_pk][0 if outing.home else 1]

        def is_relief(outing: Outing) -> bool:
            return outing.pitcher != starters[outing.game_pk][0 if outing.home else 1]

        def days_before(outing: Outing, day: pd.Timestamp) -> int:
            return int((day - start[outing.game_pk].normalize()).days)

        expected: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        for game in self.games:
            day = start[game.game_pk].normalize()
            earlier = [o for o in self.outings if start[o.game_pk] < start[game.game_pk]]
            for team, starter in ((game.home, game.home_starter), (game.away, game.away_starter)):
                window = [o for o in earlier if team_of(o) == team and days_before(o, day) <= 14]
                for pitcher in {o.pitcher for o in window if is_relief(o)} - {starter}:
                    his = [o for o in window if o.pitcher == pitcher]
                    last = max(start[o.game_pk] for o in his)
                    elsewhere_since = [
                        o
                        for o in earlier
                        if o.pitcher == pitcher and team_of(o) != team and start[o.game_pk] > last
                    ]
                    if elsewhere_since:
                        continue
                    expected[(game.game_pk, team, pitcher)] = (
                        sum(o.batters for o in his if is_relief(o)),
                        sum(o.pitches for o in his if days_before(o, day) <= 1),
                        sum(o.pitches for o in his if days_before(o, day) == 2),
                    )
        columns = [*RELIEVER_KEY, "relief_batters", "pitches_1d", "pitches_2d"]
        actual = {
            (int(row[0]), int(row[1]), int(row[2])): (int(row[3]), int(row[4]), int(row[5]))
            for row in self.relievers[columns].itertuples(index=False, name=None)
        }
        self.assertEqual(actual, expected)
        self.assertGreater(len(expected), 2000)

    def test_the_traded_reliever_changes_bullpens(self) -> None:
        rows = self.relievers[self.relievers["pitcher_id"] == TRADED]
        second = rows[rows["season"] == LEAGUE_SEASONS[-1]]
        self.assertTrue(second["game_pk"].is_unique)  # never in two bullpens for one game
        order = second.sort_values("game_start")["team_id"].tolist()
        self.assertEqual(sorted(set(order)), [1, 2])
        self.assertEqual(order, sorted(order))  # team 1 first, then team 2, never back

    def test_team_columns_follow_from_the_reliever_rows(self) -> None:
        rows = self.relievers.assign(
            weight=self.relievers["relief_batters"],
            rested=self.relievers["relief_batters"] * self.relievers["availability"],
        )
        rows["quality"] = rows["weight"] * rows["xwoba_eb"]
        rows["rested_quality"] = rows["rested"] * rows["xwoba_eb"]
        sums = rows.groupby(TEAM_KEY)[["weight", "rested", "quality", "rested_quality"]].sum()
        teams = self.teams.set_index(TEAM_KEY).join(sums)
        manned = teams[teams["relievers"] > 0]
        self.assertGreater(len(manned), 300)
        full = manned["quality"] / manned["weight"]
        available = manned["rested_quality"] / manned["rested"]
        half_a_unit = 0.5 * 10**-ba.SETTINGS.round_digits + 1e-9  # the columns are rounded
        for column, value in (
            ("bp_rested_share", manned["rested"] / manned["weight"]),
            ("bp_full_xwoba", full),
            ("bp_avail_xwoba", available),
            ("bp_fatigue_xwoba", available - full),
        ):
            np.testing.assert_allclose(manned[column], value, rtol=0, atol=half_a_unit)
        self.assertEqual(int(teams.loc[teams["relievers"] == 0, "bp_rested_share"].count()), 0)

    def test_the_gates_pass(self) -> None:
        report = ba.quality_report(self.connection, LEAGUE_SETTINGS)
        for check in ba.QUALITY_ZERO_CHECKS:
            self.assertEqual(getattr(report, check), 0, check)
        self.assertEqual(report.rest_states, 10)
        self.assertEqual(report.rested_availability, 1.0)
        assert report.relief_appearances_on_hand is not None
        self.assertGreater(report.relief_appearances_on_hand, 0.85)
        ba.enforce(
            self.connection, report.model_copy(update=REAL_LOOKING), LEAGUE_SETTINGS, persist=False
        )

    def test_the_gates_notice_planted_faults(self) -> None:
        faulty = built(self.games, self.outings)
        relievers, bullpen = ba.RELIEVER_TABLE, ba.BULLPEN_TABLE
        try:
            faulty.execute(  # three relievers whose counted work includes the game itself
                f"UPDATE {relievers} SET last_game_start = game_start WHERE game_pk = 150 "
                f"AND pitcher_id IN (SELECT pitcher_id FROM {relievers} WHERE game_pk = 150 "
                "ORDER BY pitcher_id LIMIT 3)"
            )
            faulty.execute(  # a game's own starter listed in its bullpen
                f'UPDATE {relievers} SET pitcher_id = (SELECT "homeSP_ID" FROM '
                "silver.game_boxscore WHERE game_pk = 140) WHERE game_pk = 140 AND is_home "
                f"AND pitcher_id = (SELECT min(pitcher_id) FROM {relievers} "
                "WHERE game_pk = 140 AND is_home)"
            )
            faulty.execute(f"DELETE FROM {bullpen} WHERE game_pk = 5 AND is_home")
            faulty.execute(f"INSERT INTO {bullpen} SELECT * FROM {bullpen} WHERE game_pk = 7")
            faulty.execute(f"UPDATE {relievers} SET availability = 1.2 WHERE game_pk = 9")
            found = ba.quality_report(faulty, LEAGUE_SETTINGS)
            self.assertEqual(found.relievers_seen_in_their_own_game, 3)
            self.assertEqual(found.starters_listed_as_relievers, 1)
            self.assertEqual(found.team_games_missing, 1)
            self.assertEqual(found.duplicate_team_games, 2)
            self.assertGreater(found.availability_out_of_range, 0)
            with self.assertRaisesRegex(DataQualityError, "relievers_seen_in_their_own_game = 3"):
                ba.enforce(
                    faulty, found.model_copy(update=REAL_LOOKING), LEAGUE_SETTINGS, persist=False
                )
        finally:
            faulty.close()

    def test_the_gate_wants_every_rest_state(self) -> None:
        report = ba.quality_report(self.connection, LEAGUE_SETTINGS)
        short = report.model_copy(update={**REAL_LOOKING, "rest_states": 9})
        with self.assertRaisesRegex(DataQualityError, "rest_states = 9"):
            ba.enforce(self.connection, short, LEAGUE_SETTINGS, persist=False)


class TestNoLookAhead(SimulatedLeague):
    """Changing a game, or anything after it, never changes what is known before it."""

    CUTOFF_GAME = 131  # midway through the second season

    def _cutoff(self) -> pd.Timestamp:
        return self.start[self.CUTOFF_GAME]

    def _rows_up_to_the_cutoff(
        self, connection: duckdb.DuckDBPyConnection, name: str, key: list[str]
    ) -> pd.DataFrame:
        """The rows of games that started at or before the cutoff game's first pitch."""
        return connection.execute(
            f"SELECT t.* FROM {name} t JOIN silver.games g USING (game_pk) "
            f"WHERE g.game_date <= TIMESTAMP '{self._cutoff()}' ORDER BY {', '.join(key)}"
        ).df()

    def _assert_nothing_before_changed(self, changed: duckdb.DuckDBPyConnection) -> None:
        for name, key in ((ba.BULLPEN_TABLE, TEAM_KEY), (ba.RELIEVER_TABLE, RELIEVER_KEY)):
            before = self._rows_up_to_the_cutoff(self.connection, name, key)
            after = self._rows_up_to_the_cutoff(changed, name, key)
            self.assertGreater(len(before), 100)
            self.assertIn(self.CUTOFF_GAME, set(before["game_pk"]))
            pd.testing.assert_frame_equal(before, after, check_exact=False, rtol=0, atol=1e-12)

    def _later_quality(self, connection: duckdb.DuckDBPyConnection) -> float:
        row = connection.execute(
            f"SELECT avg(bp_full_xwoba) FROM {ba.BULLPEN_TABLE} t JOIN silver.games g "
            f"USING (game_pk) WHERE g.game_date > TIMESTAMP '{self._cutoff()}' + INTERVAL 5 DAY"
        ).fetchone()
        assert row is not None
        return float(row[0])

    def test_the_games_own_pitches_and_everything_later_are_never_read(self) -> None:
        kept = [outing for outing in self.outings if self.start[outing.game_pk] < self._cutoff()]
        self.assertLess(len(kept), len(self.outings))
        changed = built(self.games, kept)  # the game and all later ones have no pitches at all
        try:
            self._assert_nothing_before_changed(changed)
        finally:
            changed.close()

    def test_rewriting_the_game_and_later_ones_changes_nothing_before(self) -> None:
        rewritten = [
            outing
            if self.start[outing.game_pk] < self._cutoff()
            else outing._replace(
                pitches=outing.pitches + 30, batters=outing.batters + 5, xwoba=0.800
            )
            for outing in self.outings
        ]
        changed = built(self.games, rewritten)
        try:
            self._assert_nothing_before_changed(changed)
            # and the rewrite does reach the games after it, so the comparison could have failed
            self.assertGreater(
                self._later_quality(changed), self._later_quality(self.connection) + 0.01
            )
        finally:
            changed.close()

    def test_an_earlier_game_does_change_it(self) -> None:
        target = next(game for game in self.games if game.game_pk == self.CUTOFF_GAME)
        team = target.home
        previous = max(
            (g for g in self.games if g.start < target.start and team in (g.home, g.away)),
            key=lambda game: game.start,
        )
        lightest = min(
            (
                outing
                for outing in self.outings
                if outing.game_pk == previous.game_pk
                and outing.home == (previous.home == team)
                and is_reliever(outing.pitcher)
            ),
            key=lambda outing: outing.pitches,
        )
        self.assertLessEqual(lightest.pitches, 35)  # 40 more pitches move him to the top bucket
        heavier = [
            outing._replace(pitches=outing.pitches + 40) if outing == lightest else outing
            for outing in self.outings
        ]
        changed = built(self.games, heavier)
        try:
            relievers = table(changed, ba.RELIEVER_TABLE, RELIEVER_KEY).set_index(RELIEVER_KEY)
            teams = table(changed, ba.BULLPEN_TABLE, TEAM_KEY).set_index(TEAM_KEY)
        finally:
            changed.close()
        key = (target.game_pk, team, lightest.pitcher)
        before = self.relievers.set_index(RELIEVER_KEY)
        self.assertIn(cell(before, key, "yesterday_bucket"), (1, 2, 3))
        self.assertEqual(cell(relievers, key, "yesterday_bucket"), 4)
        self.assertEqual(cell(relievers, key, "pitches_1d"), cell(before, key, "pitches_1d") + 40)
        effect = self.effect.set_index(STATE_KEY)
        state = (4, bool(cell(relievers, key, "pitched_two_days_ago")))
        self.assertEqual(cell(relievers, key, "availability"), cell(effect, state, "availability"))
        team_key = (target.game_pk, team)
        teams_before = self.teams.set_index(TEAM_KEY)
        self.assertEqual(
            cell(teams, team_key, "bp_pitches_3d"),
            cell(teams_before, team_key, "bp_pitches_3d") + 40,
        )
        self.assertNotEqual(
            cell(teams, team_key, "bp_rested_share"),
            cell(teams_before, team_key, "bp_rested_share"),
        )

    def test_the_rest_effect_is_frozen_on_the_fitted_seasons(self) -> None:
        second_season = len(self.games) // 2
        later = [
            outing._replace(pitches=outing.pitches + 20)
            if outing.game_pk > second_season and is_reliever(outing.pitcher)
            else outing
            for outing in self.outings
        ]
        changed = built(self.games, later)
        try:
            pd.testing.assert_frame_equal(  # to the last bit: the sums run in key order
                table(changed, ba.REST_EFFECT_TABLE, STATE_KEY), self.effect, check_exact=True
            )
            moved = table(changed, ba.RELIEVER_TABLE, RELIEVER_KEY)
        finally:
            changed.close()
        self.assertFalse(moved["yesterday_bucket"].equals(self.relievers["yesterday_bucket"]))


class TestExperimentWiring(unittest.TestCase):
    def test_the_groups_are_the_tables_model_columns(self) -> None:
        grouped = [
            column for columns in feature_sets.BULLPEN_GROUP_COLUMNS.values() for column in columns
        ]
        self.assertEqual(sorted(grouped), sorted(ba.MODEL_COLUMNS))
        self.assertEqual(len(grouped), len(set(grouped)))
        self.assertEqual(me.BULLPEN_FAMILY.columns, tuple(grouped))

    def test_no_default_feature_set_uses_them(self) -> None:
        defaults = (
            feature_sets.build_feature_set("v1").columns,
            feature_sets.build_feature_set("v2", feature_sets.LINEUP_BASE_COLUMNS).columns,
            elo_model.COMPACT_FEATURES,
            feature_sets.LINEUP_BASE_COLUMNS,
        )
        for default in defaults:
            self.assertFalse(set(default) & set(ba.MODEL_COLUMNS))

    def test_the_groups_are_opt_in_for_a_feature_set(self) -> None:
        default = feature_sets.build_feature_set("v2").columns
        chosen = feature_sets.build_feature_set("v2", bullpen_groups=("rest", "available")).columns
        self.assertEqual(chosen[: len(default)], default)
        self.assertEqual(
            chosen[len(default) :],
            ("bp_rested_share_diff", "bp_pitches_3d_diff", "bp_avail_xwoba_diff", "bp_fatigue_xwoba_diff"),
        )  # fmt: skip

    def test_the_model_frame_joins_them_by_game_and_keeps_its_rows(self) -> None:
        games = pd.DataFrame(
            {
                "game_pk": [30, 20, 10],
                "game_date": ["2024-07-03", "2024-07-02", "2024-04-01"],
                "home_score": [5, 1, 2],
                "away_score": [3, 4, 0],
            }
        )
        connection = self._connection()
        try:
            bullpen = ba.load_game_features(connection)
        finally:
            connection.close()
        plain = feature_sets.prepare_model_frame(games)
        frame = feature_sets.prepare_model_frame(games, bullpen_features=bullpen)
        self.assertEqual(frame["game_pk"].tolist(), [30, 20])  # April is dropped as before
        self.assertEqual(frame[feature_sets.LABEL_COLUMN].tolist(), [1, 0])
        self.assertEqual(list(frame.columns[: len(plain.columns) - 1]), list(plain.columns[:-1]))
        self.assertEqual(set(frame.columns) - set(plain.columns), set(ba.MODEL_COLUMNS))
        self.assertAlmostEqual(float(frame["bp_rested_share_diff"].iloc[0]), 0.75 - 0.125)
        self.assertTrue(np.isnan(float(frame["bp_rested_share_diff"].iloc[1])))  # no row: missing

    def test_bullpen_suites_share_variants_with_a_baseline_first(self) -> None:
        suites: tuple[me.Suite, ...] = ("bullpen_compact", "bullpen_v2")
        for suite in suites:
            catalog = me.experiment_catalog(suite)
            names = [entry.spec.name for entry in catalog]
            self.assertEqual(names, [variant[0] for variant in me.BULLPEN_FAMILY.variants])
            self.assertEqual(catalog[0].spec.parameters["bullpen"], "none")
            self.assertIn("baseline", catalog[0].spec.description)
            self.assertEqual(catalog[-1].spec.parameters["bullpen"], "rest,roster,available")
            expected = me.ELO_ANCHORED_PROTOCOL if suite.endswith("_compact") else me.PROTOCOL
            self.assertEqual(me.SUITE_PROTOCOLS[suite], expected)

    def _connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA gold")
        rows = pd.DataFrame(
            {
                "team_id": [1, 2, 1, 2],
                "game_pk": [10, 10, 30, 30],
                "is_home": [True, False, True, False],
                **{column: [0.5, 0.25, 0.75, 0.125] for column in ba.TEAM_COLUMNS},
            }
        )
        create_table(connection, ba.BULLPEN_TABLE, rows)
        return connection

    def test_columns_join_by_game_and_keep_the_frames_rows(self) -> None:
        frame = pd.DataFrame({"game_pk": [30, 20, 10], "x": [1.0, 2.0, 3.0]}, index=[7, 8, 9])
        connection = self._connection()
        try:
            merged = me.with_bullpen_availability(connection, frame, ("bp_rested_share_diff",))
            untouched = me.with_bullpen_availability(connection, frame, ())
        finally:
            connection.close()
        self.assertIs(untouched, frame)
        self.assertEqual(list(merged.index), [7, 8, 9])
        self.assertEqual(merged["game_pk"].tolist(), [30, 20, 10])
        self.assertEqual(list(merged.columns), ["game_pk", "x", "bp_rested_share_diff"])
        self.assertAlmostEqual(cell(merged, 7, "bp_rested_share_diff"), 0.75 - 0.125)
        self.assertTrue(np.isnan(cell(merged, 8, "bp_rested_share_diff")))  # a game with no row
        self.assertAlmostEqual(cell(merged, 9, "bp_rested_share_diff"), 0.5 - 0.25)

    def test_only_the_tables_model_columns_can_be_asked_for(self) -> None:
        frame = pd.DataFrame({"game_pk": [10]})
        connection = self._connection()
        try:
            for column in ("home_bp_rested_share", "relievers", "home_score"):
                with self.assertRaisesRegex(feature_sets.FeatureLeakageError, column):
                    me.with_bullpen_availability(connection, frame, (column,))
        finally:
            connection.close()

    def test_a_missing_table_is_named_with_its_build_command(self) -> None:
        connection = duckdb.connect(":memory:")
        frame = pd.DataFrame({"game_pk": [1]})
        try:
            with self.assertRaisesRegex(ValueError, "python -m src.players.bullpen_availability"):
                me.with_bullpen_availability(connection, frame, ba.MODEL_COLUMNS)
        finally:
            connection.close()

    def test_the_compact_frame_takes_bullpen_columns_from_their_own_table(self) -> None:
        frame = pd.DataFrame({column: [0.1, 0.2] for column in elo_model.COMPACT_FEATURES})
        frame[elo_model.OPEN_LOGIT] = np.nan
        frame[elo_model.HAS_OPEN] = 0
        frame["season"], frame["home_win"] = [2024, 2024], [1, 0]
        frame["local_date"], frame["game_pk"] = ["2024-06-01", "2024-06-02"], [30, 10]
        frame["weather_flag"] = [1.0, 0.0]
        connection = self._connection()
        try:
            with mock.patch.object(elo_model, "load_compact_frame", return_value=frame) as load:
                data = me.compact_data(
                    connection, extra_game_features=("weather_flag", "bp_pitches_3d_diff")
                )
        finally:
            connection.close()
        load.assert_called_once_with(connection, ("weather_flag",))  # all the allowlist sees
        self.assertEqual(
            list(data.features.columns),
            [*elo_model.COMPACT_FEATURES, "weather_flag", "bp_pitches_3d_diff", me.SEASON_HELPER],
        )
        self.assertEqual(data.features["bp_pitches_3d_diff"].tolist(), [0.75 - 0.125, 0.5 - 0.25])
        self.assertEqual(data.game_ids.tolist(), [30, 10])


if __name__ == "__main__":
    unittest.main()
