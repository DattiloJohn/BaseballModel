"""Tests for src/features/starter_extras.py on hand-made histories and lineups (no warehouse)."""

from __future__ import annotations

import math
import unittest

import duckdb
import numpy as np
import pandas as pd

from src.features import starter_extras as se

SMALL = se.ExtrasSettings(
    matchup_prior_pa=10.0, battery_prior_pa=10.0, min_pitcher_pa=20.0, min_hitters=2,
    min_spring_fastballs=3, spring_window_days=30,
)  # fmt: skip


def at(frame: pd.DataFrame, key: object, column: str) -> float:
    """The float at ``frame.loc[key, column]``."""
    return float(frame[column].to_numpy(dtype=float)[frame.index.get_loc(key)])


def games(n: int, counted: list[bool] | None = None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_pk": range(1, n + 1),
            "game_start": pd.date_range("2016-04-01 19:00", periods=n, freq="D"),
            "counted": counted if counted is not None else [True] * n,
        }
    )


class TestHistory(unittest.TestCase):
    def lines(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "game_pk": [1, 2, 3, 4],
                "pitcher_id": 9,
                "batter_id": [5, 5, 5, 6],
                "pa": [3, 2, 4, 5],
                "k": [1, 0, 2, 3],
            }
        )

    def test_totals_before_a_game_never_include_the_game(self) -> None:
        history = se.build_history(self.lines(), ["pitcher_id", "batter_id"], games(4))

        def start(n: int) -> pd.Timestamp:
            return pd.Timestamp("2016-04-01 19:00") + pd.Timedelta(days=n - 1)

        self.assertEqual(se.before(history, (9, 5), start(1)), (0.0, 0.0))  # before his first game
        self.assertEqual(se.before(history, (9, 5), start(2)), (3.0, 1.0))
        self.assertEqual(se.before(history, (9, 5), start(3)), (5.0, 1.0))
        self.assertEqual(se.before(history, (9, 5), start(4)), (9.0, 3.0))
        self.assertEqual(se.before(history, (9, 6), start(4)), (0.0, 0.0))  # another batter, later
        self.assertEqual(se.before(history, (9, 99), start(4)), (0.0, 0.0))  # a pair never seen

    def test_a_game_finished_later_adds_nothing(self) -> None:
        history = se.build_history(
            self.lines(), ["pitcher_id", "batter_id"], games(4, [True, False, True, True])
        )
        self.assertEqual(se.before(history, (9, 5), pd.Timestamp("2016-04-04 19:00")), (7.0, 3.0))

    def test_a_single_key_history(self) -> None:
        lines = pd.DataFrame({"game_pk": [1, 2], "pitcher_id": 9, "pa": [10, 20], "k": [2, 6]})
        history = se.build_history(lines, ["pitcher_id"], games(2))
        self.assertEqual(se.before(history, (9,), pd.Timestamp("2016-04-03")), (30.0, 8.0))


def starts_frame() -> pd.DataFrame:
    """Game 3: home starter 9 (catcher 70) faces six away hitters."""
    return pd.DataFrame(
        {
            "game_pk": 3,
            "is_home": True,
            "pitcher_id": 9,
            "catcher_id": 70.0,
            "batter_id": [1, 2, 3, 4, 5, 6],
            "season": 2016,
            "game_start": pd.Timestamp("2016-04-03 19:00"),
            "local_date": pd.Timestamp("2016-04-03"),
            "counted": True,
        }
    )


class TestMatchup(unittest.TestCase):
    def test_edge_is_the_shrunk_gap_between_history_and_the_hitters_own_rate(self) -> None:
        lines = pd.DataFrame(
            {"game_pk": [1, 2], "pitcher_id": 9, "batter_id": [1, 2], "pa": [10, 10], "k": [5, 1]}
        )
        history = se.build_history(lines, ["pitcher_id", "batter_id"], games(3))
        rates = pd.DataFrame({"game_pk": 3, "batter_id": [1, 2, 3, 4, 5, 6], "k_pct_eb": 0.20})
        out = se.matchup_edges(starts_frame(), rates, history, SMALL).set_index("game_pk")
        # hitter 1: 5 K in 10 PA against a .20 base: (5 - 10 * .2) / (10 + 10) = .15
        # hitter 2: 1 K in 10 PA: (1 - 2) / 20 = -.05; the other four have no history: 0
        self.assertAlmostEqual(at(out, 3, "hvp_k_edge"), (0.15 - 0.05) / 6)
        self.assertEqual(at(out, 3, "hvp_pa_total"), 20.0)

    def test_hitters_without_a_base_rate_are_skipped_and_too_few_leave_it_empty(self) -> None:
        history = se.build_history(
            pd.DataFrame({"game_pk": [1], "pitcher_id": 9, "batter_id": [1], "pa": [10], "k": [5]}),
            ["pitcher_id", "batter_id"],
            games(3),
        )
        rates = pd.DataFrame(
            {
                "game_pk": 3,
                "batter_id": [1, 2, 3, 4, 5, 6],
                "k_pct_eb": [0.2, np.nan, np.nan, np.nan, np.nan, np.nan],
            }
        )
        out = se.matchup_edges(starts_frame(), rates, history, SMALL).set_index("game_pk")
        self.assertTrue(math.isnan(at(out, 3, "hvp_k_edge")))  # one hitter with a base: under two
        self.assertEqual(at(out, 3, "hvp_pa_total"), 10.0)  # plate appearances count anyway

    def test_a_game_after_the_start_does_not_enter(self) -> None:
        lines = pd.DataFrame(
            {"game_pk": [3, 4], "pitcher_id": 9, "batter_id": 1, "pa": [10, 10], "k": [9, 9]}
        )
        history = se.build_history(lines, ["pitcher_id", "batter_id"], games(4))
        rates = pd.DataFrame({"game_pk": 3, "batter_id": [1, 2, 3, 4, 5, 6], "k_pct_eb": 0.2})
        out = se.matchup_edges(starts_frame(), rates, history, SMALL).set_index("game_pk")
        self.assertEqual(
            at(out, 3, "hvp_pa_total"), 0.0
        )  # game 3 itself and game 4 are not history


class TestBattery(unittest.TestCase):
    def histories(self) -> tuple[se.History, se.History]:
        overall = se.build_history(
            pd.DataFrame({"game_pk": [1, 2], "pitcher_id": 9, "pa": [20, 20], "k": [4, 6]}),
            ["pitcher_id"],
            games(3),
        )
        battery = se.build_history(
            pd.DataFrame(
                {
                    "game_pk": [1, 2],
                    "pitcher_id": 9,
                    "catcher_id": [70, 71],
                    "pa": [20, 20],
                    "k": [6, 4],
                }
            ),
            ["pitcher_id", "catcher_id"],
            games(3),
        )
        return overall, battery

    def test_the_edge_of_a_catcher_over_the_pitchers_overall_rate_by_hand(self) -> None:
        overall, battery = self.histories()
        out = se.battery_edges(starts_frame(), overall, battery, SMALL).set_index("game_pk")
        # overall: 10 K in 40 PA = .25; with catcher 70: 6 K in 20 PA; prior 10 PA at .25
        expected = (6 + 10 * 0.25) / (20 + 10) - 0.25
        self.assertAlmostEqual(at(out, 3, "battery_k_edge"), expected)
        self.assertEqual(at(out, 3, "battery_pa"), 20.0)

    def test_a_new_pairing_has_zero_edge_and_zero_plate_appearances(self) -> None:
        overall, battery = self.histories()
        starts = starts_frame().assign(catcher_id=99.0)
        out = se.battery_edges(starts, overall, battery, SMALL).set_index("game_pk")
        self.assertAlmostEqual(
            at(out, 3, "battery_k_edge"), 0.0
        )  # all prior: the pitcher's own rate
        self.assertEqual(at(out, 3, "battery_pa"), 0.0)

    def test_a_pitcher_with_little_history_or_no_catcher_has_no_edge(self) -> None:
        overall, battery = self.histories()
        thin = se.ExtrasSettings(min_pitcher_pa=1000.0)
        out = se.battery_edges(starts_frame(), overall, battery, thin).set_index("game_pk")
        self.assertTrue(math.isnan(at(out, 3, "battery_k_edge")))
        self.assertEqual(at(out, 3, "battery_pa"), 20.0)
        none = starts_frame().assign(catcher_id=np.nan)
        out = se.battery_edges(none, overall, battery, SMALL).set_index("game_pk")
        self.assertTrue(math.isnan(at(out, 3, "battery_k_edge")))
        self.assertTrue(math.isnan(at(out, 3, "battery_pa")))


class TestSpring(unittest.TestCase):
    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        spring = pd.DataFrame(
            {
                "pitcher_id": [9],
                "season": [2022],
                "fastballs": [40],
                "fastball_speed": [93.0],
                "spring_pa": [50],
                "spring_k": [15],
            }
        )
        regular = pd.DataFrame(
            {"pitcher_id": [9, 9], "season": [2021, 2022], "regular_speed": [94.5, 91.0]}
        )
        first_day = pd.DataFrame({"season": [2022], "first_day": [pd.Timestamp("2022-04-07")]})
        return spring, regular, first_day

    def starts(self, date: str) -> pd.DataFrame:
        return starts_frame().assign(season=2022, local_date=pd.Timestamp(date))

    def test_spring_speed_against_last_seasons_in_the_first_weeks(self) -> None:
        spring, regular, first_day = self.frames()
        out = se.spring_features(self.starts("2022-04-20"), spring, regular, first_day, SMALL).iloc[
            0
        ]
        self.assertAlmostEqual(
            float(out["spring_velo_delta"]), 93.0 - 94.5
        )  # last season's, not this one's
        self.assertAlmostEqual(float(out["spring_k_pct"]), 0.3)
        self.assertEqual(float(out["spring_pitches"]), 40.0)

    def test_nothing_after_the_window_or_with_too_few_fastballs(self) -> None:
        spring, regular, first_day = self.frames()
        late = se.spring_features(
            self.starts("2022-06-01"), spring, regular, first_day, SMALL
        ).iloc[0]
        self.assertTrue(math.isnan(float(late["spring_velo_delta"])))
        thin = spring.assign(fastballs=pd.Series([2]))
        few = se.spring_features(self.starts("2022-04-20"), thin, regular, first_day, SMALL).iloc[0]
        self.assertTrue(math.isnan(float(few["spring_velo_delta"])))

    def test_2021_reads_the_2020_regular_season(self) -> None:
        spring = pd.DataFrame(
            {
                "pitcher_id": [9],
                "season": [2021],
                "fastballs": [40],
                "fastball_speed": [93.0],
                "spring_pa": [50],
                "spring_k": [15],
            }
        )
        regular = pd.DataFrame(
            {"pitcher_id": [9, 9], "season": [2019, 2020], "regular_speed": [80.0, 94.0]}
        )
        first_day = pd.DataFrame({"season": [2021], "first_day": [pd.Timestamp("2021-04-01")]})
        starts = starts_frame().assign(season=2021, local_date=pd.Timestamp("2021-04-10"))
        out = se.spring_features(starts, spring, regular, first_day, SMALL).iloc[0]
        self.assertAlmostEqual(float(out["spring_velo_delta"]), -1.0)

    def test_a_season_after_2026_reads_the_one_before(self) -> None:
        spring, regular, first_day = (
            frame.assign(season=frame["season"] + 5) for frame in self.frames()
        )
        starts = self.starts("2022-04-20").assign(
            season=2027, local_date=pd.Timestamp("2027-04-20")
        )
        first_day = first_day.assign(first_day=pd.Timestamp("2027-04-07"))
        out = se.spring_features(starts, spring, regular, first_day, SMALL).iloc[0]
        self.assertAlmostEqual(float(out["spring_velo_delta"]), 93.0 - 94.5)

    def test_a_pitcher_without_spring_data_is_empty(self) -> None:
        spring, regular, first_day = self.frames()
        starts = self.starts("2022-04-20").assign(pitcher_id=10)
        out = se.spring_features(starts, spring, regular, first_day, SMALL).iloc[0]
        self.assertTrue(math.isnan(float(out["spring_velo_delta"])))


class TestSql(unittest.TestCase):
    def connection(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze; CREATE SCHEMA gold")
        connection.execute(
            """CREATE TABLE silver.games AS SELECT * FROM (VALUES
               (1, 2022, DATE '2022-04-10', TIMESTAMP '2022-04-10 19:05:00'))
               AS t(game_pk, season, local_date, game_date)"""
        )
        connection.execute(
            """CREATE TABLE silver.game_boxscore AS SELECT 1 AS game_pk, 100 AS "homeSP_ID", 200 AS "awaySP_ID" """
        )
        connection.execute(
            """CREATE TABLE silver.lineup_actual AS SELECT * FROM (VALUES
               (1, TRUE, 1, 2, 500), (1, TRUE, 2, 7, 501), (1, FALSE, 1, 2, 600), (1, FALSE, 2, 8, 601))
               AS t(game_pk, is_home, batting_order, fielding_pos, mlbam_id)"""
        )
        rows = [
            (1, 100, 600, "single", "hit_into_play", 70, "FF", 94.0),
            (1, 100, 600, "strikeout", "swinging_strike", 70, "SL", 85.0),
            (1, 100, 601, None, "automatic_ball", 70, None, None),
            (1, 200, 500, "strikeout", "swinging_strike", 71, "FF", 92.0),
            (1, 200, 501, "walk", "ball", 71, "SI", 91.0),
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
            f"""CREATE TABLE silver.pitches AS SELECT * FROM (VALUES {values}) AS t(game_pk, pitcher, batter,
                events, description, fielder_2, pitch_type, release_speed)"""
        )
        return connection

    def test_spring_rows_count_only_before_the_pitchers_first_regular_season_game(self) -> None:
        connection = self.connection()
        connection.execute(
            """CREATE TABLE bronze.statcast_pitches (pitcher INT, game_date DATE, game_type VARCHAR,
               pitch_type VARCHAR, release_speed DOUBLE, events VARCHAR, description VARCHAR)"""
        )
        connection.execute(
            """INSERT INTO bronze.statcast_pitches VALUES
               (100, DATE '2022-04-05', 'S', 'FF', 93.0, NULL, 'ball'),
               (100, DATE '2022-04-06', 'S', 'SI', 91.0, 'strikeout', 'swinging_strike'),
               (100, DATE '2022-04-10', 'S', 'FF', 99.0, NULL, 'ball'),
               (100, DATE '2022-04-04', 'R', 'FF', 99.0, NULL, 'ball'),
               (200, DATE '2022-04-09', 'S', 'FF', 90.0, NULL, 'ball')"""
        )
        spring = connection.execute(se.spring_sql()).df().set_index("pitcher_id")
        # pitcher 100's first game is 10 April: the 10 April spring-filed row and the regular row
        # are out; 200 pitched his first game on 10 April, so 9 April counts
        self.assertEqual(spring.loc[100, "fastballs"], 2)
        self.assertAlmostEqual(float(spring["fastball_speed"].astype(float)[100]), 92.0)
        self.assertEqual((spring.loc[100, "spring_pa"], spring.loc[100, "spring_k"]), (1, 1))
        self.assertEqual(spring.loc[200, "fastballs"], 1)

    def test_matchup_lines(self) -> None:
        lines = (
            self.connection()
            .execute(se.matchup_lines_sql())
            .df()
            .set_index(["pitcher_id", "batter_id"])
        )
        self.assertEqual((lines.loc[(100, 600), "pa"], lines.loc[(100, 600), "k"]), (2, 1))
        self.assertNotIn((100, 601), lines.index)  # an automatic ball is not a plate appearance
        self.assertEqual((lines.loc[(200, 500), "pa"], lines.loc[(200, 500), "k"]), (1, 1))

    def test_battery_lines_use_the_catcher_behind_the_plate(self) -> None:
        lines = (
            self.connection()
            .execute(se.battery_lines_sql())
            .df()
            .set_index(["pitcher_id", "catcher_id"])
        )
        self.assertEqual((lines.loc[(100, 70), "pa"], lines.loc[(100, 70), "k"]), (2, 1))
        self.assertEqual((lines.loc[(200, 71), "pa"], lines.loc[(200, 71), "k"]), (2, 1))

    def test_starts_pair_each_starter_with_the_other_lineup_and_his_own_catcher(self) -> None:
        starts = self.connection().execute(se.starts_sql()).df()
        home = starts[starts["is_home"]]
        self.assertEqual(sorted(home["batter_id"].tolist()), [600, 601])  # the away hitters
        self.assertEqual(home["pitcher_id"].unique().tolist(), [100])
        self.assertEqual(home["catcher_id"].unique().tolist(), [500])  # his own catcher
        away = starts[~starts["is_home"]]
        self.assertEqual(sorted(away["batter_id"].tolist()), [500, 501])
        self.assertEqual(away["catcher_id"].unique().tolist(), [600])
        self.assertTrue(bool(starts["counted"].all()))


class TestBuild(unittest.TestCase):
    def test_a_small_build_has_one_row_per_game_and_every_column(self) -> None:
        connection = TestSql().connection()
        connection.execute(
            """CREATE TABLE bronze.statcast_pitches (pitcher INT, game_date DATE, game_type VARCHAR,
               pitch_type VARCHAR, release_speed DOUBLE, events VARCHAR, description VARCHAR)"""
        )
        connection.execute(
            "CREATE TABLE gold.batter_game_stats AS SELECT 1 AS game_pk, 500 AS mlbam_id, 0.2 AS k_pct_eb"
        )
        inputs = se.load_inputs(connection)
        frame = se.build_frame(**inputs)  # type: ignore[arg-type]
        self.assertEqual(frame["game_pk"].tolist(), [1])
        self.assertEqual(list(frame.columns), ["game_pk", *se.SPEC.model_columns])
        self.assertEqual(float(frame["home_hvp_pa_total"].iloc[0]), 0.0)  # no earlier game


if __name__ == "__main__":
    unittest.main()
