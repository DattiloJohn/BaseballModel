"""Tests for src/totals/total_features.py: the built run-environment inputs, the frame and the guard.

Hand-made game histories only — no warehouse file.
"""

from __future__ import annotations

import unittest
import unittest.mock
from typing import ClassVar, TypeAlias, cast

import duckdb
import numpy as np
import pandas as pd

from src.features import feature_sets
from src.players import bullpen_availability
from src.totals import total_features as tf
from tests.support import create_table

SETTINGS = tf.EnvironmentSettings(
    park_seasons=1, park_prior_games=2.0, league_prior_games=4.0, team_prior_games=2.0,
    first_season_league_runs=9.0,
)  # fmt: skip


Row: TypeAlias = tuple[int, int, str, int, int, int, int, bool, str | None]
"""``(game_pk, season, start, home team, away team, home runs, away runs, regulation, park)``."""


def history(rows: list[Row]) -> pd.DataFrame:
    """A hand-made game history; the local date is the start's date.

    Each row is ``(game_pk, season, start, home team, away team, home runs, away runs,
    regulation, park)``.
    """
    frame = pd.DataFrame(
        rows,
        columns=[
            "game_pk", "season", "game_start", "home_team_id", "away_team_id",
            "home_score", "away_score", "is_regulation", "park_id",
        ],
    )  # fmt: skip
    frame["game_start"] = pd.to_datetime(frame["game_start"])
    frame["local_date"] = frame["game_start"].dt.date
    frame["is_tie"] = False
    return frame


def cell(frame: pd.DataFrame, key: int, column: str) -> float:
    """One value of ``frame`` as a number."""
    return float(cast("float", frame.at[key, column]))


def ordered(rows: list[Row]) -> pd.DataFrame:
    return tf._ordered(history(rows))


def history_flags(
    games: pd.DataFrame, retro_games: pd.DataFrame, first_pitch: pd.DataFrame
) -> pd.DataFrame:
    """:func:`tf.history_sql` on an in-memory warehouse of these tables, indexed by ``game_pk``.

    Args:
        games: ``game_pk, season, game_date`` (the start) and ``homePitchingIP``; team 1 beats
            team 2 5-4 at home.
        retro_games: ``game_pk, doubleheader, game_status, park_id`` of the games Retrosheet
            has; the others have no Retrosheet row, as in 2026.
        first_pitch: ``game_pk, local_date, status``: one row per date MLB lists the game on.
    """
    connection = duckdb.connect()
    try:
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze")
        spine = games.drop(columns="homePitchingIP").assign(
            local_date=games["game_date"].dt.date, home_team_id=1, away_team_id=2,
            home_score=5, away_score=4, is_tie=False,
        )  # fmt: skip
        create_table(connection, "silver.games", spine)
        create_table(connection, "silver.game_boxscore", games[["game_pk", "homePitchingIP"]])
        retro = retro_games.assign(retrosheet_game_id=retro_games["game_pk"].astype(str))
        create_table(
            connection,
            "silver.game_crosswalk",
            retro[["game_pk", "retrosheet_game_id"]].rename(columns={"game_pk": "mlb_gamepk"}),
        )
        create_table(connection, "bronze.retro_games", retro.drop(columns="game_pk"))
        create_table(connection, "bronze.mlb_first_pitch", first_pitch)
        return connection.execute(tf.history_sql()).df().set_index("game_pk")
    finally:
        connection.close()


class TestLeagueLevel(unittest.TestCase):
    rows: ClassVar[list[Row]] = [
        (1, 2018, "2018-06-01 19:00", 1, 2, 5, 3, True, "P1"),  # 8
        (2, 2018, "2018-06-01 19:00", 3, 4, 6, 4, True, "P2"),  # 10
        (3, 2018, "2018-06-02 13:00", 1, 2, 9, 3, True, "P1"),  # 12
        (4, 2018, "2018-06-03 13:00", 3, 4, 1, 0, False, "P2"),  # shortened: never counted
        (5, 2018, "2018-06-04 13:00", 3, 4, 2, 2, True, "P2"),  # 4
        (6, 2019, "2019-06-01 19:00", 1, 2, 7, 7, True, "P1"),  # 14
    ]

    def test_only_earlier_dates_count_and_the_prior_is_last_season(self) -> None:
        games = ordered(self.rows)
        level = tf.league_runs_per_game(games, SETTINGS).set_axis(games["game_pk"])
        self.assertAlmostEqual(level[1], 9.0)  # nothing earlier: the first-season prior
        self.assertAlmostEqual(level[2], 9.0)  # same day as game 1: not counted
        self.assertAlmostEqual(level[3], (18 + 4 * 9.0) / (2 + 4))
        self.assertAlmostEqual(level[4], (30 + 4 * 9.0) / (3 + 4))
        self.assertAlmostEqual(level[5], (30 + 4 * 9.0) / (3 + 4))  # game 4 never counts
        self.assertAlmostEqual(level[6], (8 + 10 + 12 + 4) / 4)  # 2018's regulation mean

    def test_a_game_never_moves_its_own_level(self) -> None:
        base = tf.league_runs_per_game(ordered(self.rows), SETTINGS)
        changed_rows: list[Row] = list(self.rows)
        changed_rows[2] = (3, 2018, "2018-06-02 13:00", 1, 2, 19, 3, True, "P1")
        changed = tf.league_runs_per_game(ordered(changed_rows), SETTINGS)
        self.assertAlmostEqual(base[2], changed[2])  # game 3 itself
        self.assertNotAlmostEqual(base[3], changed[3])  # the next date sees it


class TestParks(unittest.TestCase):
    def test_unknown_parks_take_the_teams_usual_park_last_season(self) -> None:
        games = ordered(
            [
                (1, 2025, "2025-06-01 19:00", 1, 2, 5, 3, True, "OLD"),
                (2, 2025, "2025-06-02 19:00", 1, 2, 5, 3, True, "OLD"),
                (3, 2025, "2025-06-03 19:00", 1, 2, 5, 3, True, "TOKYO"),
                (4, 2026, "2026-06-01 19:00", 1, 2, 5, 3, True, None),
                (5, 2026, "2026-06-01 19:00", 7, 2, 5, 3, True, None),
            ]
        )
        keys = tf.park_keys(games).set_axis(games["game_pk"])
        self.assertEqual(keys[4], "OLD")
        self.assertEqual(keys[5], "team-7")  # nothing earlier to go on
        self.assertEqual(keys[1], "OLD")

    def test_park_effects_use_earlier_games_only(self) -> None:
        rows: list[Row] = [
            (1, 2018, "2018-06-01 19:00", 1, 2, 10, 4, True, "HIGH"),  # 14
            (2, 2018, "2018-06-01 19:00", 3, 4, 3, 1, True, "LOW"),  # 4
            (3, 2019, "2019-06-01 19:00", 1, 2, 9, 9, True, "HIGH"),  # 18
            (4, 2019, "2019-06-02 19:00", 1, 2, 4, 4, True, "HIGH"),  # 8
        ]
        games = ordered(rows)
        level = tf.league_runs_per_game(games, SETTINGS)
        effect = tf.park_run_effects(games, level, SETTINGS).set_axis(games["game_pk"])
        self.assertAlmostEqual(effect[1], 0.0)  # no earlier game at the park
        mean_2018 = (14 + 4) / 2
        prior_residual = 14 - mean_2018
        self.assertAlmostEqual(effect[3], prior_residual / (1 + 2.0))
        live_level = level.to_numpy()[2]
        self.assertAlmostEqual(effect[4], (prior_residual + (18 - live_level)) / (2 + 2.0))
        # a game's own total never reaches its own effect, but reaches the next game's
        changed_rows: list[Row] = list(rows)
        changed_rows[2] = (3, 2019, "2019-06-01 19:00", 1, 2, 1, 0, True, "HIGH")
        changed_games = ordered(changed_rows)
        changed = tf.park_run_effects(
            changed_games, tf.league_runs_per_game(changed_games, SETTINGS), SETTINGS
        ).set_axis(changed_games["game_pk"])
        self.assertAlmostEqual(changed[3], effect[3])
        self.assertNotAlmostEqual(changed[4], effect[4])

    def test_the_window_drops_older_seasons(self) -> None:
        rows: list[Row] = [
            (1, 2016, "2016-06-01 19:00", 1, 2, 10, 10, True, "P"),
            (2, 2016, "2016-06-01 19:00", 3, 4, 2, 2, True, "Q"),
            (3, 2017, "2017-06-01 19:00", 3, 4, 2, 2, True, "Q"),
            (4, 2018, "2018-06-01 19:00", 1, 2, 5, 5, True, "P"),
        ]
        games = ordered(rows)
        effect = tf.park_run_effects(games, tf.league_runs_per_game(games, SETTINGS), SETTINGS)
        # park_seasons=1: 2018 sees 2017 only, where P had no game
        self.assertAlmostEqual(effect.to_numpy()[3], 0.0)


class TestTeamRunRates(unittest.TestCase):
    def test_rates_count_only_earlier_regulation_games(self) -> None:
        rows: list[Row] = [
            (1, 2018, "2018-06-01 13:00", 1, 2, 6, 2, True, "P"),
            (2, 2018, "2018-06-01 19:00", 2, 1, 4, 0, True, "P"),  # second game of a doubleheader
            (3, 2018, "2018-06-02 19:00", 1, 2, 9, 9, False, "P"),  # shortened: never counted
            (4, 2018, "2018-06-03 19:00", 1, 2, 3, 3, True, "P"),
        ]
        games = ordered(rows)
        level = pd.Series(9.0, index=games.index)
        rates = tf.team_run_rates(games, level, SETTINGS).set_axis(games["game_pk"], axis=0)
        half = 4.5
        self.assertAlmostEqual(cell(rates, 1, "home_runs_scored_pg"), half)
        # game 2: team 2 at home has played game 1 (scored 2, allowed 6)
        self.assertAlmostEqual(cell(rates, 2, "home_runs_scored_pg"), (2 + 2 * half) / (1 + 2))
        self.assertAlmostEqual(cell(rates, 2, "home_runs_allowed_pg"), (6 + 2 * half) / (1 + 2))
        self.assertAlmostEqual(cell(rates, 2, "away_runs_scored_pg"), (6 + 2 * half) / (1 + 2))
        # game 4: team 1 played games 1 and 2 (game 3 was shortened)
        self.assertAlmostEqual(cell(rates, 4, "home_runs_scored_pg"), (6 + 0 + 2 * half) / (2 + 2))
        self.assertAlmostEqual(cell(rates, 4, "home_runs_allowed_pg"), (2 + 4 + 2 * half) / (2 + 2))
        self.assertEqual(list(rates.columns), list(tf.RUN_RATE_COLUMNS))


class TestFrame(unittest.TestCase):
    def setUp(self) -> None:
        rows: list[Row] = [
            (10, 2018, "2018-06-01 19:00", 1, 2, 5, 3, True, "P"),
            (11, 2018, "2018-06-02 19:00", 1, 2, 2, 1, False, "P"),
            (12, 2018, "2018-06-03 19:00", 1, 2, 4, 4, True, "P"),
            (13, 2018, "2018-05-03 19:00", 1, 2, 7, 1, True, "P"),
        ]
        self.history = history(rows)
        game_features = pd.DataFrame(
            {
                "game_pk": [10, 11, 12, 13],
                feature_sets.GAME_ID_COLUMN: [10, 11, 12, 13],
                "game_date": pd.to_datetime(
                    ["2018-06-01 19:00", "2018-06-02 19:00", "2018-06-03 19:00", "2018-05-03 19:00"]
                ),
                feature_sets.SEASON_COLUMN: 2018,
                "home_score": [5, 2, 4, 7],
                "away_score": [3, 1, 4, 1],
                "umpire_score": [0.5, np.nan, -0.2, 0.0],
            }
        )
        lineup = pd.DataFrame({"game_pk": [10, 11, 12, 13], "net_matchup_woba": 0.0})
        availability = pd.DataFrame(
            {"game_pk": [10, 11, 12, 13], **{c: 0.5 for c in tf.BULLPEN_AVAILABILITY_LEVELS}}
        )
        stats = pd.DataFrame({"game_pk": [10, 11, 12], **{c: 4.0 for c in tf.BULLPEN_STAT_LEVELS}})
        weather = pd.DataFrame({"game_pk": [10], "temperature_f": [80.0], "is_dome": [0.0]})
        self.inputs = tf.TotalInputs(
            game_features, lineup, availability, stats, weather, self.history
        )

    def test_the_frame_keeps_regulation_summer_games_with_their_total(self) -> None:
        frame = tf.prepare_total_frame(self.inputs, settings=SETTINGS)
        self.assertEqual(frame["game_pk"].tolist(), [10, 12])  # May and the shortened game out
        self.assertEqual(frame[tf.TOTAL_COLUMN].tolist(), [8, 8])
        self.assertEqual(frame["temperature_f"].tolist()[0], 80.0)
        self.assertTrue(np.isnan(frame["temperature_f"].tolist()[1]))  # unknown stays missing
        self.assertTrue(set(tf.RUN_RATE_COLUMNS) <= set(frame.columns))
        self.assertTrue(set(tf.BULLPEN_STAT_LEVELS) <= set(frame.columns))
        self.assertEqual(list(frame.index), [0, 2])  # the V2 frame's own index

    def test_level_columns(self) -> None:
        available = ["home_x", "away_x", "home_lineup_woba", "away_lineup_woba"]
        v2 = [
            "x_diff",
            "home_lineup_woba",
            "elo_prob_home",
            "prior_rd_pg_diff",
            "sp_matchup_xwOBA_diff",
        ]
        self.assertEqual(
            tf.level_columns(v2, available),
            ["home_x", "away_x", "home_lineup_woba", "homeSP_proj_xwOBA_vs_lineup", "awaySP_proj_xwOBA_vs_lineup"],
        )  # fmt: skip
        with self.assertRaisesRegex(ValueError, "y_diff"):
            tf.level_columns(["y_diff"], available)

    def test_groups_and_the_feature_set(self) -> None:
        available = ["home_x", "away_x", *tf.BULLPEN_STAT_LEVELS, *tf.BULLPEN_AVAILABILITY_LEVELS]
        v2 = ["x_diff", "bp_fip_diff", "bp_rested_share_diff"]
        groups = tf.total_group_columns(v2, available)
        self.assertEqual(groups["levels"], ("home_x", "away_x"))
        self.assertIn("home_bp_fip", groups["bullpen_levels"])
        chosen = tf.build_total_feature_set(v2, available, ("levels", "environment"))
        self.assertEqual(chosen.version, "total")
        self.assertEqual(chosen.columns, ("home_x", "away_x", *tf.ENVIRONMENT_COLUMNS))

    def test_the_guard_refuses_results_and_market_columns_even_when_exempt(self) -> None:
        allowed = frozenset({"home_x"})
        for column in ("home_score", "total_runs", "total_close_total", "homePitchingIP"):
            feature_set = feature_sets.FeatureSet(version="total", columns=("home_x", column))
            with self.assertRaisesRegex(feature_sets.FeatureLeakageError, column):
                tf.require_pre_game_total_features(feature_set, allowed, [column])
        unknown = feature_sets.FeatureSet(version="total", columns=("home_x", "mystery"))
        with self.assertRaisesRegex(feature_sets.FeatureLeakageError, "mystery"):
            tf.require_pre_game_total_features(unknown, allowed, [])
        tf.require_pre_game_total_features(unknown, allowed, ["mystery"])

    def test_the_built_columns_are_the_only_unlisted_environment_inputs(self) -> None:
        self.assertNotIn("umpire_score", tf.BUILT_COLUMNS)  # on the allowlist already
        self.assertTrue(set(tf.RUN_RATE_COLUMNS) <= tf.BUILT_COLUMNS)

    def test_the_humidity_group_is_adopted_and_is_empty_without_the_table(self) -> None:
        self.assertIn("humidity", tf.TOTAL_GROUPS)
        self.assertEqual(tf.BASE_GROUPS, tf.TOTAL_GROUPS[:-1])
        self.assertNotIn("humidity", tf.BASE_GROUPS)
        self.assertEqual(tf.HUMIDITY_COLUMNS, ("dew_point_f", "humidity_pct", "vapor_pressure_hpa"))
        self.assertTrue(set(tf.HUMIDITY_COLUMNS) <= tf.BUILT_COLUMNS)  # exempt by name, lag-1 table
        with_columns = tf.total_group_columns(
            ["x_diff"], ["home_x", "away_x", *tf.HUMIDITY_COLUMNS]
        )
        self.assertEqual(with_columns["humidity"], tf.HUMIDITY_COLUMNS)
        without = tf.total_group_columns(["x_diff"], ["home_x", "away_x"])
        self.assertEqual(without["humidity"], ())  # no table, no group, no error
        chosen = tf.build_total_feature_set(["x_diff"], ["home_x", "away_x"], tf.TOTAL_GROUPS)
        self.assertFalse(set(tf.HUMIDITY_COLUMNS) & set(chosen.columns))

    def test_the_humidity_columns_join_the_frame_when_the_table_is_built(self) -> None:
        air = pd.DataFrame(
            {
                "game_pk": [10, 12],
                "dew_point_f": [55.0, 60.0],
                "humidity_pct": [50.0, 70.0],
                "vapor_pressure_hpa": [14.0, 17.0],
            }
        )
        inputs = self.inputs._replace(air_weather=air)
        frame = tf.prepare_total_frame(inputs, settings=SETTINGS)
        self.assertEqual(frame["dew_point_f"].tolist(), [55.0, 60.0])
        plain = tf.prepare_total_frame(self.inputs, settings=SETTINGS)
        self.assertNotIn("dew_point_f", plain.columns)
        guarded = feature_sets.FeatureSet(version="total", columns=tf.HUMIDITY_COLUMNS)
        tf.require_pre_game_total_features(guarded, frozenset(), tf.exempt_columns(inputs))

    def test_the_v2_builder_refuses_the_totals_version(self) -> None:
        with self.assertRaisesRegex(ValueError, "total_features"):
            feature_sets.build_feature_set("total")


class TestReviewFixes(unittest.TestCase):
    """The 2026-10-15 review: regulation rule, park overrides, roofs and exact own-game exclusion."""

    def test_regulation_rule_drops_seven_inning_and_suspended_games(self) -> None:
        starts = pd.to_datetime(
            [
                "2021-06-01 13:00", "2021-06-01 19:00", "2022-06-01 13:00",
                "2021-06-02 19:00", "2021-06-02 13:00",
            ]
        )  # fmt: skip
        games = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4, 5],
                "season": [2021, 2021, 2022, 2021, 2021],
                "game_date": starts,
                "homePitchingIP": [9.0, 9.0, 9.0, 9.0, 5.0],
            }
        )
        retro_games = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4, 5],
                "doubleheader": [1, 2, 1, 0, 0],  # 2021 doubleheaders were seven innings
                "game_status": ["completed", "completed", "completed", "suspended", "completed"],
                "park_id": "P",
            }
        )
        # MLB lists every game on its start date only: the Retrosheet rule alone flags game 4
        first_pitch = pd.DataFrame(
            {"game_pk": [1, 2, 3, 4, 5], "local_date": starts.date, "status": "Final"}
        )
        rows = history_flags(games, retro_games, first_pitch).loc[[1, 2, 3, 4, 5]]
        # 1-2: 2021 doubleheader (even though game 2 reached nine innings); 3: a 2022
        # doubleheader is nine innings; 4: suspended; 5: called after five innings
        self.assertEqual(rows["is_regulation"].tolist(), [False, False, True, False, False])
        self.assertEqual(rows["seven_innings"].tolist(), [True, True, False, False, False])
        self.assertEqual(rows["was_suspended"].tolist(), [False, False, False, True, False])

    def test_relocated_games_and_moved_teams_get_their_real_park(self) -> None:
        relocated = next(iter(tf.GAME_PARK_OVERRIDES))
        moved_team, moved_season = next(iter(tf.SEASON_PARK_OVERRIDES))
        games = ordered(
            [
                (11, moved_season - 1, "2025-06-01 19:00", moved_team, 2, 5, 3, True, "TEMP"),
                (12, moved_season, "2026-06-01 19:00", moved_team, 2, 5, 3, True, None),
                (relocated, 2017, "2017-09-15 19:00", 146, 158, 5, 3, True, None),
            ]
        )
        keys = tf.park_keys(games).set_axis(games["game_pk"])
        self.assertEqual(keys[12], tf.SEASON_PARK_OVERRIDES[(moved_team, moved_season)])
        self.assertEqual(keys[relocated], tf.GAME_PARK_OVERRIDES[relocated])

    def test_roofs_of_a_season_without_weather_come_from_the_parks_last_season(self) -> None:
        games = ordered(
            [
                (1, 2024, "2024-06-01 19:00", 1, 2, 5, 3, True, "DOME"),
                (2, 2025, "2025-06-01 19:00", 3, 4, 5, 3, True, "RETRACT"),
                (3, 2025, "2025-06-02 19:00", 3, 4, 5, 3, True, "RETRACT"),
                (4, 2026, "2026-06-01 19:00", 1, 2, 5, 3, True, "DOME"),
                (5, 2026, "2026-06-01 19:00", 3, 4, 5, 3, True, "RETRACT"),
                (6, 2026, "2026-06-01 19:00", 7, 8, 5, 3, True, "NEW"),
            ]
        )
        weather = pd.DataFrame({"game_pk": [1, 2, 3], "is_dome": [1.0, 1.0, 0.0]})
        roofs = tf.known_roofs(games, tf.park_keys(games), weather).set_axis(games["game_pk"])
        self.assertEqual(roofs[1], 1.0)
        self.assertEqual(roofs[4], 1.0)
        self.assertEqual(roofs[5], 0.5)  # the share of closed-roof games in 2025
        self.assertTrue(np.isnan(roofs[6]))  # nothing earlier

    def test_a_games_own_score_never_moves_its_park_effect(self) -> None:
        rows: list[Row] = [
            (1, 2019, "2019-06-01 19:00", 1, 2, 7, 3, True, "P"),
            (2, 2019, "2019-06-02 19:00", 1, 2, 2, 1, True, "P"),
            (3, 2019, "2019-06-03 19:00", 1, 2, 4, 4, True, "P"),
        ]
        base_games = ordered(rows)
        base = tf.park_run_effects(base_games, pd.Series(8.3, index=base_games.index), SETTINGS)
        changed_rows: list[Row] = list(rows)
        changed_rows[2] = (3, 2019, "2019-06-03 19:00", 1, 2, 11, 9, True, "P")
        changed_games = ordered(changed_rows)
        changed = tf.park_run_effects(
            changed_games, pd.Series(8.3, index=changed_games.index), SETTINGS
        )
        self.assertEqual(base.to_numpy()[2], changed.to_numpy()[2])  # bit for bit

    def test_seasons_without_weather(self) -> None:
        frame = pd.DataFrame(
            {
                feature_sets.SEASON_COLUMN: [2025, 2025, 2026],
                "temperature_f": [70.0, np.nan, np.nan],
            }
        )
        self.assertEqual(tf.seasons_without_weather(frame), [2026])


class TestResumedGames(unittest.TestCase):
    """A game suspended and finished on a later day is caught without Retrosheet (2026-10-16)."""

    def test_a_game_resumed_on_another_day_needs_no_retrosheet_row(self) -> None:
        starts = pd.to_datetime(
            ["2026-06-16 19:15", "2026-06-16 19:15", "2026-06-16 13:05", "2025-08-02 19:15"]
        )
        games = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4],
                "season": [2026, 2026, 2026, 2025],
                "game_date": starts,
                "homePitchingIP": 9.0,
            }
        )
        # only the 2025 game has a Retrosheet row, which marks it suspended
        retro_games = pd.DataFrame(
            {"game_pk": [4], "doubleheader": [0], "game_status": ["suspended"], "park_id": ["P"]}
        )
        dates = pd.to_datetime(
            [
                "2026-06-16", "2026-06-17",  # 1: started, finished the next day
                "2026-06-15", "2026-06-16",  # 2: postponed, then played in one day
                "2026-06-16",  # 3: an ordinary game
                "2025-08-02", "2025-08-03",  # 4: resumed, and Retrosheet says so too
            ]
        ).date  # fmt: skip
        first_pitch = pd.DataFrame(
            {
                "game_pk": [1, 1, 2, 2, 3, 4, 4],
                "local_date": dates,
                "status": ["Final", "Final", "Postponed", "Final", "Final", "Final", "Final"],
            }
        )
        rows = history_flags(games, retro_games, first_pitch).loc[[1, 2, 3, 4]]
        self.assertEqual(rows["was_suspended"].tolist(), [True, False, False, True])
        self.assertEqual(rows["is_regulation"].tolist(), [False, True, True, False])
        self.assertTrue(rows.loc[[1, 2, 3], "park_id"].isna().all())  # no Retrosheet match

    def test_loading_refuses_a_warehouse_without_the_first_pitch_table(self) -> None:
        connection = duckdb.connect()
        try:
            with (
                unittest.mock.patch.object(
                    bullpen_availability, "load_game_features", return_value=pd.DataFrame()
                ),
                self.assertRaisesRegex(ValueError, "bronze.mlb_first_pitch is not built"),
            ):
                tf.load_total_inputs(connection)
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
