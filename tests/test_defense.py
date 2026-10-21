"""Tests for src/players/defense.py."""

from __future__ import annotations

import unittest
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.features import feature_sets
from src.modeling import elo_model
from src.modeling import model_experiments as me
from src.odds.odds_api import close
from src.players import defense as d
from src.totals import total_features
from src.warehouse.warehouse_meta import DataQualityError


def number(value: Any) -> float:
    """A cell as a float (NaN for NULL)."""
    return float("nan") if value is None or pd.isna(value) else float(value)


def timed(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Rows with ``start_time`` parsed."""
    frame = pd.DataFrame(rows)
    frame["start_time"] = pd.to_datetime(frame["start_time"])
    return frame


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------
class TestRecencyScores(unittest.TestCase):
    def test_each_score_uses_only_earlier_rows(self) -> None:
        rows = timed(
            [
                {"game_pk": 2, "key": 7, "start_time": "2021-04-02 19:00", "v": 3.0, "w": 10.0},
                {"game_pk": 1, "key": 7, "start_time": "2021-04-01 19:00", "v": 1.0, "w": 10.0},
                {"game_pk": 3, "key": 7, "start_time": "2021-04-03 19:00", "v": 9.0, "w": 10.0},
                {"game_pk": 4, "key": 8, "start_time": "2021-04-03 13:00", "v": 5.0, "w": 5.0},
                {"game_pk": 5, "key": None, "start_time": "2021-04-03 13:00", "v": 5.0, "w": 5.0},
            ]
        )
        scores = d.recency_scores(rows, "key", "v", "w", d.Recency(half_life_days=None, prior=10.0))
        self.assertEqual(scores.loc[1, "score"], 0.0)  # first game: no history
        self.assertAlmostEqual(number(scores.loc[0, "score"]), 100 * 1.0 / (10 + 10))
        self.assertAlmostEqual(number(scores.loc[2, "score"]), 100 * 4.0 / (20 + 10))
        self.assertEqual(list(scores["prior_rows"].iloc[:4]), [1.0, 0.0, 2.0, 0.0])
        self.assertEqual(scores.loc[2, "prior_weight"], 20.0)
        self.assertEqual(scores.loc[3, "score"], 0.0)  # another key starts fresh
        self.assertTrue(np.isnan(number(scores.loc[4, "score"])))

    def test_older_games_count_less(self) -> None:
        rows = timed(
            [
                {"game_pk": 1, "key": 1, "start_time": "2021-04-01 19:00", "v": 2.0, "w": 4.0},
                {"game_pk": 2, "key": 1, "start_time": "2021-04-11 19:00", "v": 0.0, "w": 0.0},
            ]
        )
        scores = d.recency_scores(rows, "key", "v", "w", d.Recency(half_life_days=10.0, prior=4.0))
        # ten days = one half-life: value 1, weight 2
        self.assertAlmostEqual(number(scores.loc[1, "score"]), 100 * 1.0 / (2.0 + 4.0))
        self.assertEqual(scores.loc[1, "prior_weight"], 4.0)  # the raw sum is not decayed

    def test_a_doubleheader_counts_the_first_game_in_the_second(self) -> None:
        rows = timed(
            [
                {"game_pk": 9, "key": 1, "start_time": "2021-04-01 18:00", "v": 1.0, "w": 1.0},
                {"game_pk": 3, "key": 1, "start_time": "2021-04-01 13:00", "v": 5.0, "w": 1.0},
            ]
        )
        scores = d.recency_scores(rows, "key", "v", "w", d.Recency(half_life_days=None, prior=1.0))
        self.assertEqual(scores.loc[1, "score"], 0.0)  # the 13:00 game is first
        self.assertAlmostEqual(number(scores.loc[0, "score"]), 100 * 5.0 / 2.0)


class TestEarlierDatesMean(unittest.TestCase):
    def test_the_same_date_never_counts_and_the_last_season_is_the_prior(self) -> None:
        rows = pd.DataFrame(
            {
                "group": ["a"] * 5 + ["b"],
                "season": [2019, 2019, 2021, 2021, 2021, 2021],
                "local_date": pd.to_datetime(
                    [
                        "2019-05-01",
                        "2019-05-02",
                        "2021-04-01",
                        "2021-04-01",
                        "2021-04-02",
                        "2021-04-01",
                    ]
                ),
                "v": [1.0, 3.0, 10.0, 20.0, 0.0, 7.0],
                "w": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            }
        )
        means = d.earlier_dates_mean(rows, "group", "v", "w", prior_weight=2.0)
        self.assertEqual(means.iloc[0], 0.0)  # first season, first date: prior mean 0
        self.assertAlmostEqual(means.iloc[1], (1.0 + 2 * 0.0) / (1 + 2))
        self.assertAlmostEqual(means.iloc[2], 2.0)  # 2019 mean, nothing earlier in 2021
        self.assertAlmostEqual(means.iloc[3], 2.0)  # the same date does not count
        self.assertAlmostEqual(means.iloc[4], (30.0 + 2 * 2.0) / (2 + 2))
        self.assertEqual(means.iloc[5], 0.0)  # another group has its own history


class TestFinishedLater(unittest.TestCase):
    def test_a_game_finished_later_is_scored_but_adds_nothing(self) -> None:
        rows = timed(
            [
                {"game_pk": 1, "key": 7, "start_time": "2021-04-01 19:00", "v": 5.0, "w": 10.0},
                {"game_pk": 2, "key": 7, "start_time": "2021-04-02 19:00", "v": 3.0, "w": 10.0},
                {"game_pk": 3, "key": 7, "start_time": "2021-04-03 19:00", "v": 0.0, "w": 0.0},
            ]
        )
        rows = d.with_counted(rows, {1})
        scores = d.recency_scores(rows, "key", "v", "w", d.Recency(half_life_days=None, prior=10.0))
        self.assertEqual(number(scores.loc[1, "score"]), 0.0)  # game 1 is not in its history
        self.assertAlmostEqual(number(scores.loc[2, "score"]), 100 * 3.0 / (10 + 10))
        self.assertEqual(number(scores.loc[0, "score"]), 0.0)  # it still gets its own score

    def test_league_means_leave_it_out(self) -> None:
        rows = pd.DataFrame(
            {
                "game_pk": [1, 2, 3],
                "group": "a",
                "season": 2021,
                "local_date": pd.to_datetime(["2021-04-01", "2021-04-01", "2021-04-02"]),
                "v": [9.0, 1.0, 0.0],
                "w": [1.0, 1.0, 1.0],
            }
        )
        means = d.earlier_dates_mean(d.with_counted(rows, {1}), "group", "v", "w", prior_weight=1.0)
        self.assertAlmostEqual(number(means.iloc[2]), 1.0 / (1 + 1))

    def test_the_framing_league_adjustment_leaves_it_out(self) -> None:
        rows = []
        for game, date, called in ((1, "2021-04-01", 1), (2, "2021-04-02", 0)):
            for pitch in range(20):
                rows.append(
                    {"game_pk": game, "season": 2021, "local_date": pd.Timestamp(date),
                     "start_time": pd.Timestamp(f"{date} 19:00"), "is_home": True,
                     "catcher_id": 12, "called_strike": called if pitch < 15 else 1 - called,
                     "plate_x": 0.1 * pitch, "zone_height": 0.5, "right_handed_batter": 1,
                     "right_handed_pitcher": 1, "balls": 0, "strikes": 0}
                )  # fmt: skip
        pitches = pd.DataFrame(rows)
        starters = pd.DataFrame(columns=["game_pk", "is_home", "player_id", "fielding_pos",
                                         "season", "local_date", "start_time"])  # fmt: skip
        framing = d.framing_rows(pitches, starters, {1}).set_index("game_pk")
        # game 1 finished later, so game 2 has nothing earlier: the first season's prior is 0
        self.assertEqual(number(framing.loc[2, "league_adjustment"]), 0.0)
        self.assertFalse(bool(framing.loc[1, "counted"]))
        counted_everything = d.framing_rows(pitches, starters, set()).set_index("game_pk")
        self.assertGreater(number(counted_everything.loc[2, "league_adjustment"]), 0.0)

    def test_the_played_statuses_match_the_odds_module(self) -> None:
        self.assertEqual(d.PLAYED_STATUSES_SQL, close.PLAYED_SQL)

    def test_both_sources_of_late_finishes_are_read(self) -> None:
        connection = duckdb.connect(":memory:")
        try:
            connection.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver")
            connection.execute(
                "CREATE TABLE bronze.retro_games AS SELECT * FROM (VALUES ('A', 'suspended'), "
                "('B', NULL), ('C', 'suspended')) t(retrosheet_game_id, game_status)"
            )
            connection.execute(
                "CREATE TABLE silver.game_crosswalk AS SELECT * FROM (VALUES ('A', 10), "
                "('B', 11), ('C', NULL)) t(retrosheet_game_id, mlb_gamepk)"
            )
            connection.execute(
                "CREATE TABLE bronze.mlb_first_pitch AS SELECT * FROM (VALUES "
                "(20, DATE '2024-04-11', 'Postponed'), (20, DATE '2024-08-30', 'Final'), "
                "(21, DATE '2024-05-01', 'Final'), (21, DATE '2024-05-02', 'Final'), "
                "(22, DATE '2024-06-01', 'Final')) t(game_pk, local_date, status)"
            )
            found = {game for (game,) in connection.execute(d.finished_later_sql()).fetchall()}
        finally:
            connection.close()
        self.assertEqual(found, {10, 21})  # postponed-then-played and unmatched games are not


class TestParks(unittest.TestCase):
    def test_overrides_match_the_totals_models_copy(self) -> None:
        self.assertEqual(d.GAME_PARK_OVERRIDES, total_features.GAME_PARK_OVERRIDES)
        self.assertEqual(d.SEASON_PARK_OVERRIDES, total_features.SEASON_PARK_OVERRIDES)

    def test_each_game_gets_a_park(self) -> None:
        games = pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 492302, 5, 6, 7],
                "season": [2025, 2025, 2025, 2017, 2026, 2026, 2026],
                "home_team_id": [115, 115, 115, 146, 115, 139, 999],
                "park_id": ["DEN02", "DEN02", "LAS01", None, None, None, None],
            }
        )
        keys = d.park_keys(games)
        self.assertEqual(
            list(keys), ["DEN02", "DEN02", "LAS01", "MIL06", "DEN02", "STP01", "team-999"]
        )


class TestWithStarters(unittest.TestCase):
    def test_a_starter_without_a_row_gets_zeros(self) -> None:
        rows = timed(
            [
                {"game_pk": 1, "is_home": True, "c": 11, "season": 2021,
                 "local_date": pd.Timestamp("2021-04-01"), "start_time": "2021-04-01 19:00",
                 "n": 5.0},
                {"game_pk": 1, "is_home": True, "c": 12, "season": 2021,
                 "local_date": pd.Timestamp("2021-04-01"), "start_time": "2021-04-01 19:00",
                 "n": 2.0},
            ]
        )  # fmt: skip
        starters = timed(
            [
                {"game_pk": 1, "is_home": True, "player_id": 11, "fielding_pos": 2,
                 "season": 2021, "local_date": pd.Timestamp("2021-04-01"),
                 "start_time": "2021-04-01 19:00"},
                {"game_pk": 1, "is_home": False, "player_id": 21, "fielding_pos": 2,
                 "season": 2021, "local_date": pd.Timestamp("2021-04-01"),
                 "start_time": "2021-04-01 19:00"},
            ]
        )  # fmt: skip
        merged = d.with_starters(rows, starters, "c", ("n",)).set_index("c")
        self.assertEqual(merged.loc[21, "n"], 0.0)
        self.assertTrue(merged.loc[21, "is_starter"])
        self.assertEqual(merged.loc[21, "season"], 2021)
        self.assertEqual(merged.loc[21, "start_time"], pd.Timestamp("2021-04-01 19:00"))
        self.assertTrue(merged.loc[11, "is_starter"])
        self.assertFalse(merged.loc[12, "is_starter"])  # came in during the game


# ---------------------------------------------------------------------------
# Defence
# ---------------------------------------------------------------------------
def balls(rows: list[tuple[int, str, float, float, int | None]]) -> pd.DataFrame:
    """Balls in play: (season, type, angle bin, converted, hit_location), xBA 0.3."""
    frame = pd.DataFrame(
        rows, columns=["season", "bb_type", "angle_bin", "converted", "hit_location"]
    )
    return frame.assign(expected_converted=0.7)


class TestResponsibility(unittest.TestCase):
    def test_shares_come_from_training_outs_only(self) -> None:
        frame = balls(
            [
                (2019, "ground_ball", -25.0, 1.0, 6),
                (2019, "ground_ball", -25.0, 1.0, 6),
                (2021, "ground_ball", -25.0, 1.0, 5),
                (2021, "ground_ball", -25.0, 1.0, 1),
                (2021, "ground_ball", -25.0, 0.0, 7),  # a hit: the left fielder picked it up
                (2022, "ground_ball", -25.0, 1.0, 5),  # after the training seasons
                (2021, "ground_ball", -25.0, 1.0, None),
            ]
        )
        shares = d.responsibility_shares(frame).set_index("position")["share"]
        self.assertEqual(shares.to_dict(), {1: 0.25, 5: 0.25, 6: 0.5})
        self.assertEqual(set(d.responsibility_shares(frame)["bin_outs"]), {4})


class TestBinOffsets(unittest.TestCase):
    def test_offsets_are_each_bins_mean_minus_its_types_on_training_seasons(self) -> None:
        frame = balls(
            [
                (2021, "ground_ball", -40.0, 0.0, 5),  # oae -0.7
                (2021, "ground_ball", -40.0, 1.0, 5),  # +0.3
                (2021, "ground_ball", 0.0, 1.0, 6),  # +0.3
                (2021, "ground_ball", 0.0, 1.0, 6),  # +0.3
                (2022, "ground_ball", -40.0, 0.0, 5),  # after the training seasons
                (2021, "fly_ball", 0.0, 1.0, 8),
            ]
        )
        offsets = d.bin_offsets(frame).set_index(["bb_type", "angle_bin"])["bin_offset"]
        ground_mean = (-0.7 + 0.3 + 0.3 + 0.3) / 4
        self.assertAlmostEqual(number(offsets[("ground_ball", -40.0)]), -0.2 - ground_mean)
        self.assertAlmostEqual(number(offsets[("ground_ball", 0.0)]), 0.3 - ground_mean)
        self.assertAlmostEqual(number(offsets[("fly_ball", 0.0)]), 0.0)


class TestCredit(unittest.TestCase):
    def test_a_ball_is_split_among_the_fielders_by_share(self) -> None:
        row = {
            "game_pk": 1, "is_home": True, "season": 2021,
            "local_date": pd.Timestamp("2021-04-01"), "start_time": pd.Timestamp("2021-04-01 19:00"),
            "bb_type": "ground_ball", "angle_bin": -25.0,
        }  # fmt: skip
        fielders = {f"fielder_{p}": 100 + p for p in d.FIELD_POSITIONS}
        frame = pd.DataFrame(
            [{**row, **fielders, "adjusted_oae": 0.4}, {**row, **fielders, "adjusted_oae": -0.2}]
        )
        shares = pd.DataFrame(
            {
                "bb_type": "ground_ball",
                "angle_bin": -25.0,
                "position": [1, 5, 6],
                "share": [0.2, 0.3, 0.5],
            }
        )
        credited = d.credited_rows(frame, shares).set_index("fielder_id")
        self.assertEqual(sorted(credited.index), [105, 106])  # the pitcher's share is not credited
        self.assertAlmostEqual(number(credited.loc[105, "chances"]), 0.6)
        self.assertAlmostEqual(number(credited.loc[106, "outs_above_expected"]), 0.5 * 0.2)


PITCH_COLUMNS = (
    "game_pk INTEGER, at_bat_number INTEGER, pitch_number INTEGER, inning_topbot VARCHAR, "
    "description VARCHAR, type VARCHAR, events VARCHAR, bb_type VARCHAR, plate_x DOUBLE, "
    "plate_z DOUBLE, sz_top DOUBLE, sz_bot DOUBLE, stand VARCHAR, p_throws VARCHAR, "
    "balls INTEGER, strikes INTEGER, estimated_ba_using_speedangle DOUBLE, hc_x DOUBLE, "
    "hc_y DOUBLE, hit_location INTEGER, fielder_2 INTEGER, "
    + ", ".join(f"fielder_{p} INTEGER" for p in d.FIELD_POSITIONS)
)


def pitch_warehouse(rows: list[str]) -> duckdb.DuckDBPyConnection:
    """One game (home 147, away 111) with the given ``silver.pitches`` value rows."""
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE SCHEMA silver")
    connection.execute(
        "CREATE TABLE silver.games AS SELECT 1 AS game_pk, 2022 AS season, "
        "DATE '2022-04-08' AS local_date, TIMESTAMP '2022-04-08 19:05' AS game_date, "
        "147 AS home_team_id, 111 AS away_team_id"
    )
    connection.execute(f"CREATE TABLE silver.pitches ({PITCH_COLUMNS})")
    fielders = ", ".join(str(100 + p) for p in d.FIELD_POSITIONS)
    for row in rows:
        connection.execute(f"INSERT INTO silver.pitches VALUES ({row}, 12, {fielders})")
    return connection


def taken(at_bat: int, half: str, description: str) -> str:
    """A taken pitch in the given half-inning."""
    return (
        f"1, {at_bat}, 1, '{half}', '{description}', 'B', NULL, NULL, 0.1, 2.5, 3.4, 1.6, "
        "'R', 'R', 0, 0, NULL, NULL, NULL, NULL"
    )


def in_play(at_bat: int, events: str, xba: str = "0.4", hc_x: float = 125.42) -> str:
    """A ground ball in the bottom half with the given result."""
    return (
        f"1, {at_bat}, 1, 'Bot', 'hit_into_play', 'X', '{events}', 'ground_ball', NULL, NULL, "
        f"NULL, NULL, 'R', 'R', 0, 0, {xba}, {hc_x}, 150.0, 6"
    )


class TestSql(unittest.TestCase):
    def test_taken_pitches_are_credited_to_the_fielding_side(self) -> None:
        connection = pitch_warehouse(
            [taken(1, "Top", "called_strike"), taken(2, "Bot", "ball"), taken(3, "Top", "foul")]
        )
        try:
            rows = connection.execute(d.taken_pitches_sql()).df()
        finally:
            connection.close()
        self.assertEqual(list(rows["is_home"]), [True, False])  # the home team fields the top
        self.assertEqual(list(rows["called_strike"]), [1, 0])
        self.assertEqual(list(rows["catcher_id"]), [12, 12])

    def test_balls_in_play_conversion_and_exclusions(self) -> None:
        connection = pitch_warehouse(
            [
                in_play(1, "field_out"),
                in_play(2, "single"),
                in_play(3, "field_error"),
                in_play(4, "home_run"),
                in_play(5, "sac_fly", xba="NULL"),
                in_play(6, "force_out", hc_x=400.0),
            ]
        )
        try:
            rows = connection.execute(d.balls_in_play_sql()).df()
        finally:
            connection.close()
        self.assertEqual(list(rows["converted"]), [1.0, 0.0, 0.0, 1.0])
        self.assertEqual(list(rows["is_home"]), [False] * 4)  # the away team fields the bottom
        self.assertEqual(list(rows["team_id"]), [111] * 4)
        self.assertAlmostEqual(number(rows["expected_converted"].iloc[0]), 0.6)
        self.assertEqual(rows["angle_bin"].iloc[0], 0.0)
        self.assertEqual(rows["angle_bin"].iloc[3], 40.0)  # clipped into the last bin


class TestTeamRows(unittest.TestCase):
    def test_every_side_gets_its_own_team(self) -> None:
        games = pd.DataFrame(
            {"game_pk": [1], "season": [2022], "local_date": [pd.Timestamp("2022-04-08")],
             "start_time": [pd.Timestamp("2022-04-08 19:05")], "home_team_id": [147],
             "away_team_id": [111]}
        )  # fmt: skip
        played = pd.DataFrame(
            {"game_pk": [1, 1], "is_home": [True, True], "adjusted_oae": [0.2, 0.1]}
        )
        rows = d.team_rows(played, games).set_index("is_home")
        self.assertEqual(rows.loc[True, "team_id"], 147)
        self.assertEqual(rows.loc[False, "team_id"], 111)
        self.assertEqual(number(rows.loc[True, "balls_in_play"]), 2.0)
        self.assertAlmostEqual(number(rows.loc[True, "outs_above_expected"]), 0.3)
        self.assertEqual(number(rows.loc[False, "balls_in_play"]), 0.0)


class TestLeagueRates(unittest.TestCase):
    def test_rates_use_the_training_seasons_only(self) -> None:
        framing = pd.DataFrame({"season": [2021, 2021, 2022], "taken_pitches": [70.0, 90.0, 999.0]})
        teams = pd.DataFrame(
            {"season": [2021, 2021, 2021, 2022], "balls_in_play": [20.0, 30.0, 0.0, 99.0]}
        )
        balls_frame = pd.DataFrame(
            {"season": [2021] * 3 + [2022], "bb_type": "ground_ball", "angle_bin": -25.0}
        )
        shares = pd.DataFrame(
            {
                "bb_type": "ground_ball",
                "angle_bin": -25.0,
                "position": [5, 6],
                "share": [0.25, 0.75],
            }
        )
        rates = d.league_rates(framing, teams, balls_frame, shares)
        self.assertEqual(rates.taken_pitches, 160.0 / 2)  # two tracked team-games
        self.assertEqual(rates.balls_in_play, 50.0 / 2)
        self.assertEqual(rates.chances[6], 3 * 0.75 / 2)
        self.assertEqual(rates.chances[3], 0.0)


class TestParkAdjustment(unittest.TestCase):
    def test_a_park_where_fielders_did_well_is_discounted(self) -> None:
        rng = np.random.default_rng(3)
        rows = []
        for game in range(1, 81):
            park = "A" if game % 2 else "B"
            season = 2020 + (game - 1) // 40  # 2020 and 2021, then one later game
            for _ in range(30):
                expected = 0.7
                converted = float(rng.random() < (0.85 if park == "A" else 0.55))
                rows.append((game, season, park, converted, expected))
        rows.append((81, 2022, "A", 1.0, 0.7))
        frame = pd.DataFrame(
            rows, columns=["game_pk", "season", "park", "converted", "expected_converted"]
        )
        frame["local_date"] = pd.Timestamp("2021-04-01") + pd.to_timedelta(
            frame["game_pk"], unit="D"
        )
        frame["start_time"] = frame["local_date"]
        frame["bb_type"], frame["angle_bin"] = "ground_ball", 0.0
        parks = frame.drop_duplicates("game_pk").set_index("game_pk")["park"]
        shares = pd.DataFrame({"bb_type": ["ground_ball"], "angle_bin": [0.0], "bin_offset": [0.0]})
        adjusted = d.adjusted_balls(frame.drop(columns="park"), parks, shares)
        last = adjusted[adjusted["game_pk"] == 81].iloc[0]
        self.assertGreater(number(last["park_adjustment"]), 0.05)
        self.assertAlmostEqual(
            number(last["adjusted_oae"]),
            number(last["league_residual"]) - number(last["park_adjustment"]),
        )
        first = adjusted[adjusted["game_pk"] == 1].iloc[0]
        self.assertEqual(number(first["park_adjustment"]), 0.0)  # nothing earlier at the park


class TestGameRows(unittest.TestCase):
    def test_scores_become_per_game_amounts(self) -> None:
        base = {"season": 2022, "local_date": pd.Timestamp("2022-04-01"),
                "start_time": pd.Timestamp("2022-04-01 19:00")}  # fmt: skip
        framing = pd.DataFrame(
            [
                {"game_pk": 1, "is_home": True, "catcher_id": 2, "is_starter": True,
                 "framing_score": 1.5, "prior_taken_pitches": 900.0},
                {"game_pk": 1, "is_home": True, "catcher_id": 3, "is_starter": False,
                 "framing_score": 9.0, "prior_taken_pitches": 900.0},
            ]
        )  # fmt: skip
        positions = list(d.FIELD_POSITIONS)
        starters = pd.DataFrame(
            {"game_pk": 1, "is_home": True, "player_id": [10 + p for p in positions],
             "fielding_pos": positions, **base}
        )  # fmt: skip
        fielders = pd.DataFrame(
            {"game_pk": 1, "is_home": True, "fielder_id": [10 + p for p in positions],
             "fielder_rating": [1.0, 0, 0, 2.0, 0, 0, -4.0]}
        )  # fmt: skip
        teams = pd.DataFrame(
            [
                {"game_pk": 1, "is_home": True, "team_id": 147, **base, "team_score": 0.5,
                 "prior_balls_in_play": 300.0},
                {"game_pk": 1, "is_home": False, "team_id": 111, **base, "team_score": -1.0,
                 "prior_balls_in_play": 300.0},
            ]
        )  # fmt: skip
        rates = d.LeagueRates(
            taken_pitches=80.0, balls_in_play=26.0, chances={p: float(p) for p in positions}
        )
        rows = d.game_rows(framing, fielders, teams, starters, rates).set_index("is_home")
        self.assertAlmostEqual(number(rows.loc[True, "def_framing_strikes"]), 1.5 / 100 * 80)
        self.assertAlmostEqual(
            number(rows.loc[True, "def_lineup_outs"]), (1.0 * 3 + 2.0 * 6 - 4.0 * 9) / 100
        )
        self.assertAlmostEqual(number(rows.loc[False, "def_team_outs"]), -1.0 / 100 * 26)
        self.assertEqual(rows.loc[True, "fielders"], 7)
        self.assertEqual(rows.loc[False, "fielders"], 0)
        self.assertTrue(np.isnan(number(rows.loc[False, "def_lineup_outs"])))
        self.assertTrue(np.isnan(number(rows.loc[False, "def_framing_strikes"])))


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------
def gate_warehouse() -> duckdb.DuckDBPyConnection:
    """A two-game warehouse whose four tables pass the gates."""
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
    connection.execute("CREATE TABLE silver.games AS SELECT * FROM range(1, 3) t(game_pk)")
    connection.execute(
        f"CREATE TABLE {d.FRAMING_TABLE} AS SELECT game_pk, is_home, 20 + game_pk AS catcher_id, "
        "2021 AS season, game_pk - 1 AS prior_games, "
        "CASE WHEN game_pk = 1 THEN 0.0 ELSE 0.4 END AS framing_score "
        "FROM silver.games, (VALUES (TRUE), (FALSE)) s(is_home)"
    )
    connection.execute(
        f"CREATE TABLE {d.FIELDER_TABLE} AS SELECT game_pk, is_home, 30 + p AS fielder_id, "
        "2021 AS season, game_pk - 1 AS prior_games, TRUE AS is_starter, "
        "CASE WHEN game_pk = 1 THEN 0.0 ELSE p / 10 - 0.6 END AS fielder_rating "
        "FROM silver.games, (VALUES (TRUE), (FALSE)) s(is_home), range(3, 10) r(p)"
    )
    connection.execute(
        f"CREATE TABLE {d.RESPONSIBILITY_TABLE} AS SELECT 'ground_ball' AS bb_type, "
        "-25.0 AS angle_bin, p AS position, 1 / 3 AS share, 500 AS bin_outs "
        "FROM range(4, 7) r(p)"
    )
    connection.execute(
        f"CREATE TABLE {d.GAME_TABLE} AS SELECT game_pk, is_home, 2021 AS season, "
        "20 + game_pk AS catcher_id, 7 AS fielders, "
        "(game_pk - 1) * 100.0 AS prior_balls_in_play, "
        "CASE WHEN game_pk = 1 THEN 0.0 ELSE 0.3 END AS team_score, "
        "CASE WHEN is_home THEN 0.4 ELSE -0.4 END AS def_framing_strikes, "
        "CASE WHEN is_home THEN 0.2 ELSE -0.2 END AS def_lineup_outs, "
        "CASE WHEN is_home THEN 0.1 ELSE -0.1 END AS def_team_outs, "
        "0.0 AS framing_score "
        "FROM silver.games, (VALUES (TRUE), (FALSE)) s(is_home)"
    )
    return connection


class TestGates(unittest.TestCase):
    def test_a_clean_build_passes(self) -> None:
        connection = gate_warehouse()
        try:
            report = d.quality_report(connection)
            self.assertEqual(report.debuts_not_zero, 0)
            d.enforce(connection, report, persist=False)
        finally:
            connection.close()

    def test_planted_faults_are_counted(self) -> None:
        connection = gate_warehouse()
        try:
            connection.execute(f"UPDATE {d.FRAMING_TABLE} SET framing_score = 1 WHERE game_pk = 1")
            connection.execute(f"UPDATE {d.FIELDER_TABLE} SET season = 2020 WHERE fielder_id = 33")
            connection.execute(f"DELETE FROM {d.GAME_TABLE} WHERE game_pk = 2 AND is_home")
            connection.execute(
                f"INSERT INTO {d.GAME_TABLE} SELECT * FROM {d.GAME_TABLE} WHERE game_pk = 1"
            )
            connection.execute(
                f"UPDATE {d.RESPONSIBILITY_TABLE} SET share = 0.5 WHERE position = 4"
            )
            report = d.quality_report(connection)
            self.assertEqual(report.debuts_not_zero, 2)
            self.assertEqual(report.rows_2020, 4)  # fielder 33 in two games, two sides
            self.assertEqual(report.duplicate_sides, 2)
            self.assertEqual(report.sides_missing, -1)
            self.assertEqual(report.shares_not_one, 1)
            with self.assertRaisesRegex(DataQualityError, "debuts_not_zero = 2"):
                d.enforce(connection, report, persist=False)
        finally:
            connection.close()


# ---------------------------------------------------------------------------
# Experiment wiring
# ---------------------------------------------------------------------------
class TestExperimentWiring(unittest.TestCase):
    def test_the_groups_are_the_tables_model_columns(self) -> None:
        grouped = [c for columns in feature_sets.DEFENSE_GROUP_COLUMNS.values() for c in columns]
        self.assertEqual(sorted(grouped), sorted(d.MODEL_COLUMNS))
        self.assertEqual(me.DEFENSE_FAMILY.columns, tuple(grouped))
        self.assertIn(me.DEFENSE_TABLE, me.FAMILY_TABLES)

    def test_only_the_elo_anchored_model_reads_lineup_defence(self) -> None:
        defaults = (
            feature_sets.build_feature_set("v1").columns,
            feature_sets.build_feature_set("v2", feature_sets.LINEUP_BASE_COLUMNS).columns,
        )
        for default in defaults:
            self.assertFalse(set(default) & set(d.MODEL_COLUMNS))
        # adopted 2026-10-19 (README §9 item 27); framing and team defence were not
        self.assertEqual(
            set(elo_model.COMPACT_FEATURES) & set(d.MODEL_COLUMNS), {"def_lineup_outs_diff"}
        )

    def test_the_compact_suite_baseline_still_leaves_it_out(self) -> None:
        catalog = me.experiment_catalog("defense_compact")
        frame = pd.DataFrame({column: [0.1, 0.2] for column in elo_model.COMPACT_FEATURES})
        frame["def_framing_strikes_diff"], frame["def_team_outs_diff"] = 0.3, 0.4
        frame[me.SEASON_HELPER] = [2020, 2021]
        unused = [
            column
            for group, columns in me.DEFENSE_FAMILY.group_columns.items()
            for column in columns
        ]
        kept = me.family_features(frame, unused, {})
        self.assertNotIn("def_lineup_outs_diff", kept.columns)
        self.assertEqual(catalog[0].spec.parameters["defense"], "none")

    def test_suites_have_the_baseline_first(self) -> None:
        suites: tuple[me.Suite, ...] = ("defense_compact", "defense_v2")
        for suite in suites:
            catalog = me.experiment_catalog(suite)
            self.assertEqual(
                [entry.spec.name for entry in catalog],
                [variant[0] for variant in me.DEFENSE_FAMILY.variants],
            )
            self.assertEqual(catalog[0].spec.parameters["defense"], "none")
            self.assertEqual(catalog[-1].spec.parameters["defense"], "framing,lineup,team")
            self.assertEqual(me.SUITE_PROTOCOLS[suite], me.PROTOCOL)

    def test_only_the_tables_model_columns_can_be_asked_for(self) -> None:
        connection = gate_warehouse()
        try:
            frame = pd.DataFrame({"game_pk": [2, 1]}, index=[5, 6])
            merged = me.with_family_table(
                connection, frame, ("def_framing_strikes_diff",), me.DEFENSE_TABLE
            )
            for column in ("home_def_framing_strikes", "framing_score", "catcher_id"):
                with self.assertRaisesRegex(feature_sets.FeatureLeakageError, column):
                    me.with_family_table(connection, frame, (column,), me.DEFENSE_TABLE)
        finally:
            connection.close()
        self.assertEqual(list(merged.index), [5, 6])
        self.assertAlmostEqual(number(merged.loc[6, "def_framing_strikes_diff"]), 0.8)

    def test_a_missing_table_is_named_with_its_build_command(self) -> None:
        connection = duckdb.connect(":memory:")
        try:
            with self.assertRaisesRegex(ValueError, "python -m src.players.defense"):
                me.with_family_table(
                    connection, pd.DataFrame({"game_pk": [1]}), d.MODEL_COLUMNS, me.DEFENSE_TABLE
                )
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
