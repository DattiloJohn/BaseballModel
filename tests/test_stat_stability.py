"""Tests for src/analysis/stat_stability.py: reliability, prediction pairing, aggregation, registry, plots.

Synthetic frames and an in-memory DuckDB only — no warehouse file.
"""

from __future__ import annotations

import unittest
from typing import Any
from unittest import mock

import duckdb
import matplotlib
import numpy as np
import pandas as pd

from src.analysis import stat_stability as ss

matplotlib.use("Agg")


class ClosesFigures(unittest.TestCase):
    """Closes every figure a test drew, so the suite never piles up open figures."""

    def tearDown(self) -> None:
        import matplotlib.pyplot as plt

        plt.close("all")
        super().tearDown()


def _cell(frame: pd.DataFrame, key: int, column: str) -> float:
    """The value at index label ``key`` as a float."""
    values: dict[int, float] = frame[column].astype(float).to_dict()
    return values[key]


def _simulated_events(
    players: int, events: int, talent_sd: float, noise_sd: float, seed: int = 0
) -> pd.DataFrame:
    """Every player-season has ``events`` values = its talent + independent noise."""
    rng = np.random.default_rng(seed)
    talent = rng.normal(0, talent_sd, size=players)
    values = talent[:, None] + rng.normal(0, noise_sd, size=(players, events))
    return pd.DataFrame(
        {
            "player_id": np.repeat(np.arange(players), events),
            "season": 2018,
            "game_pk": np.tile(np.arange(events), players),
            "value": values.ravel(),
        }
    )


class TestReliability(unittest.TestCase):
    def test_matches_theoretical_reliability(self) -> None:
        events = _simulated_events(players=3000, events=40, talent_sd=1.0, noise_sd=3.0)
        curve = ss.reliability_curve(events, [10, 20, 40]).set_index("n")
        for n in (10, 20, 40):
            expected = n / (n + 9.0)  # n·σt² / (n·σt² + σe²)
            self.assertAlmostEqual(_cell(curve, n, "alpha"), expected, delta=0.03)
            self.assertAlmostEqual(_cell(curve, n, "split_half"), expected, delta=0.04)
        self.assertEqual(int(_cell(curve, 40, "players")), 3000)

    def test_pure_noise_is_unreliable(self) -> None:
        events = _simulated_events(players=2000, events=20, talent_sd=0.0, noise_sd=1.0)
        curve = ss.reliability_curve(events, [20])
        self.assertLess(abs(float(curve["alpha"].iloc[0])), 0.05)
        self.assertLess(abs(float(curve["split_half"].iloc[0])), 0.1)

    def test_uses_only_players_with_enough_events_and_their_first_ones(self) -> None:
        events = _simulated_events(players=100, events=30, talent_sd=1.0, noise_sd=1.0)
        short = events[events["player_id"] < 40].groupby("player_id").head(10)
        events = pd.concat([events[events["player_id"] >= 40], short])
        curve = ss.reliability_curve(events, [5, 20], min_players=50).set_index("n")
        self.assertEqual(int(_cell(curve, 5, "players")), 100)
        self.assertEqual(int(_cell(curve, 20, "players")), 60)
        thin = ss.reliability_curve(events, [20], min_players=61)
        self.assertTrue(thin.empty)

    def test_stabilization_point(self) -> None:
        curves = pd.DataFrame(
            {
                "stat": ["a", "a", "a", "b", "b"],
                "n": [10, 20, 30, 10, 20],
                "alpha": [0.3, 0.55, 0.7, 0.1, 0.2],
                "split_half": [0.2, 0.4, 0.6, 0.1, 0.2],
            }
        )
        points = ss.stabilization_point(curves, 0.5)
        self.assertEqual(points["a"], 20.0)
        self.assertTrue(np.isnan(points["b"]))
        self.assertEqual(ss.stabilization_point(curves, 0.5, "split_half")["a"], 30.0)


class TestAggregation(unittest.TestCase):
    def test_top_percent(self) -> None:
        events = pd.DataFrame(
            {"player_id": [1] * 20, "season": 2018, "value": np.arange(1.0, 21.0)}
        )
        keys = ["player_id", "season"]
        mean = ss.summarize(events, "mean", keys)
        all_events = ss.summarize(events, ss.TopPercent(percent=100), keys)
        top_ten = ss.summarize(events, ss.TopPercent(percent=10), keys)
        tiny = ss.summarize(events, ss.TopPercent(percent=0.1), keys)
        self.assertAlmostEqual(float(all_events["value"].iloc[0]), float(mean["value"].iloc[0]))
        self.assertAlmostEqual(float(top_ten["value"].iloc[0]), 19.5)
        self.assertAlmostEqual(float(tiny["value"].iloc[0]), 20.0)  # at least one event
        self.assertEqual(int(top_ten["events"].iloc[0]), 20)
        self.assertAlmostEqual(
            ss.top_percent_mean(np.arange(1.0, 21.0, dtype=np.float64), 10), 19.5
        )

    def test_correlation_interval_contains_r(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=500)
        r, low, high = ss.correlation_with_interval(x, x + rng.normal(size=500))
        self.assertTrue(low < r < high)
        self.assertTrue(np.isnan(ss.correlation_with_interval(x[:3], x[:3])[0]))


def _game_events(player: int, season: int, games: int, value: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": player,
            "season": season,
            "game_pk": [season * 1000 + player * 100 + game for game in range(1, games + 1)],
            "value": value,
        }
    )


class TestPairing(unittest.TestCase):
    def setUp(self) -> None:
        # player 1 has 12 games in 2018: value 1 in games 1-5, 3 in games 6-12
        early = _game_events(1, 2018, 5, 1.0)
        late = _game_events(1, 2018, 12, 3.0).iloc[5:]
        short = _game_events(2, 2018, 6, 2.0)  # too few games for a 5 + 5 window/horizon
        self.events = pd.concat([early, late, short], ignore_index=True)
        self.games = self.events[["player_id", "season", "game_pk"]].assign(
            game_number=lambda frame: frame.groupby(["player_id", "season"]).cumcount() + 1
        )

    def test_in_season_window_and_horizon_never_overlap(self) -> None:
        paired = ss.paired_samples(self.events, self.events, 5, 5, self.games)
        self.assertEqual(paired["player_id"].tolist(), [1])  # player 2 lacks a full horizon
        row = paired.iloc[0]
        self.assertEqual((row["x"], row["x_events"]), (1.0, 5))  # games 1-5 only
        self.assertEqual((row["y"], row["y_events"]), (3.0, 5))  # games 6-10 only

    def test_game_totals_pair_exactly_as_the_events_do(self) -> None:
        events = pd.concat([self.events] * 3).sort_index().reset_index(drop=True)
        events["value"] = np.random.default_rng(1).normal(size=len(events))
        events.loc[0, "value"] = np.nan  # an event without a value still counts as an event
        with mock.patch.object(ss, "load_events", return_value=events):
            totals = ss.load_game_totals("k_pct", "batter")
        for horizon, window in ((5, 5), (2, 3)):
            pd.testing.assert_frame_equal(
                ss.paired_samples(totals, totals, horizon, window, self.games),
                ss.paired_samples(events, events, horizon, window, self.games),
            )

    def test_game_totals_cannot_give_a_top_percent(self) -> None:
        totals = pd.DataFrame({"player_id": [1], "total": [1.0], "valued": [1], "events": [1]})
        with self.assertRaisesRegex(ValueError, "means only"):
            ss.summarize(totals, ss.TopPercent(percent=10), ["player_id"])

    def test_in_season_needs_window_and_games(self) -> None:
        with self.assertRaises(ValueError):
            ss.paired_samples(self.events, self.events, 5)

    def test_next_season_pairs_consecutive_seasons_only(self) -> None:
        events = pd.concat(
            [
                _game_events(1, 2018, 3, 1.0),
                _game_events(1, 2019, 3, 2.0),
                _game_events(1, 2021, 3, 4.0),  # 2020 is absent: 2019 has no partner
            ],
            ignore_index=True,
        )
        paired = ss.paired_samples(events, events, "next_season")
        self.assertEqual(paired["season"].tolist(), [2018])
        self.assertEqual((paired["x"].iloc[0], paired["y"].iloc[0]), (1.0, 2.0))

    def test_sample_bins_filter_window_events(self) -> None:
        paired = pd.DataFrame(
            {
                "x": np.arange(10.0),
                "y": np.arange(10.0),
                "x_events": range(10, 110, 10),
                "y_events": 5,
            }
        )
        result = ss._correlate(paired, ss.SampleBin(label="30-60", low=30, high=60), 1, 2)
        self.assertEqual(result["players"], 4)
        self.assertEqual(ss._correlate(paired, ss.ALL_SAMPLES, 6, 2)["players"], 0)


def _pitches_table(
    connection: duckdb.DuckDBPyConnection, extra_numeric: tuple[str, ...] = ()
) -> None:
    """A ``silver.pitches`` with every column the registry reads (empty unless filled)."""
    numeric = sorted(
        {stat.name for stat in ss.STATS.values() if stat.source == ss.PITCHES_SOURCE}
        | ss.EXCLUDED_PITCH_COLUMNS
        | set(extra_numeric)
    )
    text = ["pitch_type", "events", "description", "bb_type", "type", "des", "stand"]
    columns = ", ".join(
        [f"{name} DOUBLE" for name in numeric] + [f"{name} VARCHAR" for name in text]
    )
    connection.execute("CREATE SCHEMA IF NOT EXISTS silver")
    connection.execute(f"CREATE TABLE silver.pitches ({columns}, game_date DATE)")
    connection.execute("CREATE TABLE silver.games (game_pk BIGINT, game_date TIMESTAMP)")


class TestRegistry(unittest.TestCase):
    def test_every_stat_has_a_definition(self) -> None:
        missing = sorted(set(ss.STATS) - set(ss.STAT_DEFINITIONS))
        extra = sorted(set(ss.STAT_DEFINITIONS) - set(ss.STATS))
        self.assertEqual((missing, extra), ([], []))
        for name, text in ss.STAT_DEFINITIONS.items():
            self.assertTrue(text.endswith("."), name)
            self.assertLess(len(text), 260, name)

    def test_a_full_season_is_counted_in_each_stats_own_unit(self) -> None:
        self.assertEqual(ss.season_minimum_events("k_pct", "pitcher"), 300)  # plate appearances
        self.assertEqual(ss.season_minimum_events("csw_pct", "pitcher"), 1500)  # pitches
        self.assertEqual(ss.season_minimum_events("stuff_plus", "pitcher"), 20)  # starts
        self.assertEqual(ss.season_minimum_events("launch_speed", "batter"), 200)  # batted balls
        game_stat = next(
            s.name for s in ss.STATS.values() if s.unit == "game" and "batter" in s.entities
        )
        self.assertEqual(
            ss.season_minimum_events(game_stat, "batter"), ss.BATTER_SEASON_MINIMUM_GAMES
        )
        for stat in ss.STATS.values():
            for entity in stat.entities:
                self.assertGreater(ss.season_minimum_events(stat.name, entity), 0)

    def test_every_stat_binds(self) -> None:
        connection = duckdb.connect()
        _pitches_table(connection)
        connection.execute("CREATE SCHEMA gold")
        for table, columns in (
            ("pitcher_game_plus", "pitcher_id BIGINT, pitches BIGINT"),
            ("pitch_tunnel_game", "pitcher_id BIGINT, n_pitches BIGINT"),
            ("swing_decision_game", "batter_id BIGINT, n_decisions BIGINT"),
        ):
            grades = [stat.name for stat in ss.STATS.values() if stat.source == f"gold.{table}"]
            grade_columns = ", ".join(f"{name} DOUBLE" for name in grades)
            connection.execute(
                f"CREATE TABLE gold.{table} ({columns}, game_pk BIGINT, season BIGINT, "
                f"game_date DATE, {grade_columns})"
            )
        for stat in ss.STATS.values():
            for entity in stat.entities:
                connection.execute(f"SELECT * FROM ({ss.events_sql(stat, entity)}) LIMIT 0")
        connection.execute(f"SELECT * FROM ({ss.player_games_sql('pitcher', [2018])}) LIMIT 0")
        connection.close()

    def test_unregistered_columns_are_flagged(self) -> None:
        connection = duckdb.connect()
        _pitches_table(connection)
        self.assertEqual(ss.unregistered_pitch_columns(connection), [])
        connection.close()
        connection = duckdb.connect()
        _pitches_table(connection, extra_numeric=("new_tracking_metric",))
        self.assertEqual(ss.unregistered_pitch_columns(connection), ["new_tracking_metric"])
        connection.close()

    def test_lookup_and_listing(self) -> None:
        self.assertEqual(ss.stat_definition("launch_speed").unit, "bip")
        with self.assertRaises(ss.UnknownStatError):
            ss.stat_definition("not_a_stat")
        with self.assertRaises(ss.UnknownStatError):
            ss.stat_definition("stuff_plus", "batter")
        listing = ss.available_stats()
        self.assertEqual(len(listing), len(ss.STATS))
        self.assertTrue((ss.available_stats("batter")["entities"].str.contains("batter")).all())
        with self.assertRaises(ValueError):
            ss.events_sql(ss.STATS["stuff_plus"], "pitcher", pitch_types=("FF",))


class TestSeasonToSeason(unittest.TestCase):
    def _run(self, **options: Any) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        calls: list[dict[str, Any]] = []

        def fake(stats: list[str], entity: str, **keywords: Any) -> pd.DataFrame:
            calls.append({"stats": list(stats), **keywords})
            return pd.DataFrame({"stat": list(stats), "r": 0.5})

        with mock.patch.object(ss, "predictive_power", side_effect=fake):
            # k_pct counts plate appearances, csw_pct pitches, stuff_plus starts
            results = ss.season_to_season(
                ["csw_pct", "k_pct", "stuff_plus", "bb_pct"], "pitcher", **options
            )
        return results, calls

    def test_each_stat_needs_a_full_season_in_its_own_unit(self) -> None:
        results, calls = self._run()
        minimums = {tuple(call["stats"]): call["min_window_events"] for call in calls}
        self.assertEqual(
            minimums, {("csw_pct",): 1500, ("k_pct", "bb_pct"): 300, ("stuff_plus",): 20}
        )
        # compared with itself, a stat needs the same minimum next season
        self.assertTrue(all(c["min_horizon_events"] == c["min_window_events"] for c in calls))
        self.assertTrue(all(c["horizon"] == "next_season" and c["target"] is None for c in calls))
        self.assertEqual(results["stat"].tolist(), ["csw_pct", "k_pct", "stuff_plus", "bb_pct"])

    def test_a_named_target_needs_its_own_minimum(self) -> None:
        _, calls = self._run(target="xwoba", min_target_events=250)
        self.assertTrue(
            all(c["target"] == "xwoba" and c["min_horizon_events"] == 250 for c in calls)
        )


class TestReuseLoads(unittest.TestCase):
    def test_a_repeated_load_is_read_once_inside_the_block_only(self) -> None:
        load = mock.Mock(side_effect=lambda: pd.DataFrame({"x": [1]}))
        with ss.reuse_loads():
            self.assertIs(ss._reused("a", load), ss._reused("a", load))
        self.assertEqual(load.call_count, 1)
        ss._reused("a", load)
        self.assertEqual(load.call_count, 2)

    def test_the_least_recently_used_frame_is_dropped_first(self) -> None:
        load = mock.Mock(side_effect=lambda: pd.DataFrame({"x": [1]}))
        with ss.reuse_loads():
            for key in range(ss.KEPT_LOADS):
                ss._reused(key, load)
            ss._reused(0, load)  # used again, so 1 is now the oldest
            ss._reused("new", load)
            before = load.call_count
            ss._reused(0, load)
            self.assertEqual(load.call_count, before)
            ss._reused(1, load)
            self.assertEqual(load.call_count, before + 1)


class TestEndToEnd(unittest.TestCase):
    def test_k_rate_from_a_tiny_warehouse(self) -> None:
        connection = duckdb.connect()
        _pitches_table(connection)
        rng = np.random.default_rng(3)
        rows = []
        for batter in range(80):
            rate = rng.uniform(0.1, 0.4)
            for game in range(1, 31):
                for at_bat in range(4):
                    event = "strikeout" if rng.uniform() < rate else "field_out"
                    rows.append((batter, game, at_bat, event))
        frame = pd.DataFrame(rows, columns=["batter", "game_pk", "at_bat_number", "events"])
        frame = frame.assign(
            pitcher=1.0, game_year=2018.0, pitch_number=1.0, description="hit_into_play",
            game_date=pd.Timestamp("2018-04-01") + pd.to_timedelta(frame["game_pk"], unit="D"),
        )  # fmt: skip
        connection.register("_rows", frame)
        connection.execute("INSERT INTO silver.pitches BY NAME SELECT * FROM _rows")
        connection.execute(
            "INSERT INTO silver.games SELECT DISTINCT CAST(game_pk AS BIGINT), "
            "CAST(game_date AS TIMESTAMP) + INTERVAL 19 HOUR FROM silver.pitches"
        )
        curves = ss.stabilization(["k_pct"], "batter", sample_sizes=[20, 60], connection=connection)
        self.assertEqual(curves["players"].tolist(), [80, 80])
        self.assertGreater(float(curves["alpha"].iloc[1]), float(curves["alpha"].iloc[0]))
        prediction = ss.predictive_power(
            ["k_pct"],
            "batter",
            horizon=10,
            window_games=(5, 20),
            min_players=10,
            connection=connection,
        )
        self.assertEqual(prediction["window"].tolist(), [5, 20])
        self.assertEqual(prediction["players"].tolist(), [80, 80])
        self.assertTrue((prediction["r"] > 0).all())
        connection.close()


class TestBattedBalls(unittest.TestCase):
    def test_catcher_interference_is_not_a_batted_ball(self) -> None:
        # Statcast logs it as hit_into_play, often with an exit velocity, but types it S
        connection = duckdb.connect()
        _pitches_table(connection)
        connection.execute("INSERT INTO silver.games VALUES (1, TIMESTAMP '2018-04-01 19:00')")
        connection.execute(
            "INSERT INTO silver.pitches (batter, pitcher, game_pk, game_year, at_bat_number, "
            "pitch_number, description, type, events, launch_speed, game_date) VALUES "
            "(5, 6, 1, 2018, 1, 1, 'hit_into_play', 'X', 'field_out', 95, DATE '2018-04-01'), "
            "(5, 6, 1, 2018, 2, 1, 'hit_into_play', 'S', 'catcher_interf', 50, DATE '2018-04-01')"
        )
        for name in ("launch_speed", "hard_hit_pct"):
            events = ss.load_events(name, "batter", connection=connection)
            self.assertEqual(len(events), 1, name)
        self.assertEqual(
            ss.load_events("launch_speed", "batter", connection=connection)["value"].tolist(),
            [95.0],
        )
        connection.close()


class TestCardRates(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        _pitches_table(self.connection)
        self.connection.execute("INSERT INTO silver.games VALUES (1, TIMESTAMP '2024-04-01 19:00')")
        ball = "'hit_into_play', 'X'"
        # one ball in play pulled by a right-handed hitter, one without estimates, a strikeout,
        # an unintentional and an intentional walk
        self.connection.execute(
            "INSERT INTO silver.pitches (batter, pitcher, game_pk, game_year, at_bat_number, "
            "pitch_number, description, type, events, des, stand, hc_x, hc_y, "
            "estimated_ba_using_speedangle, estimated_slg_using_speedangle, launch_speed, "
            "bat_speed, vx0, vy0, vz0, ax, ay, az, game_date) "
            "SELECT 5, 6, 1, 2024, at_bat, 1, description, type, events, 'x', 'R', x, y, ba, slg, "
            "ev, bat, 0, -130, 0, 0, 25, -20, DATE '2024-04-01' FROM (VALUES "
            f"(1, {ball}, 'double', 50.0, 120.0, 0.6, 1.1, 105.0, 75.0), "
            f"(2, {ball}, 'single', 200.0, 120.0, NULL, NULL, 60.0, 75.0), "
            "(3, 'swinging_strike', 'S', 'strikeout', NULL, NULL, NULL, NULL, NULL, 70.0), "
            "(4, 'ball', 'B', 'walk', NULL, NULL, NULL, NULL, NULL, NULL), "
            "(5, 'ball', 'B', 'intent_walk', NULL, NULL, NULL, NULL, NULL, NULL)) "
            "AS v(at_bat, description, type, events, x, y, ba, slg, ev, bat)"
        )

    def tearDown(self) -> None:
        self.connection.close()

    def values(self, name: str, entity: ss.Entity = "batter") -> list[float]:
        events = ss.load_events(name, entity, connection=self.connection)
        return [round(value, 3) for value in events["value"]]

    def test_an_expected_stat_leaves_out_a_ball_without_an_estimate(self) -> None:
        self.assertEqual(self.values("xba"), [0.6, 0.0])
        self.assertEqual(self.values("xslg"), [1.1, 0.0])
        self.assertEqual(self.values("xiso"), [0.5, 0.0])

    def test_expected_on_base_counts_the_hit_itself_and_no_intentional_walk(self) -> None:
        self.assertEqual(self.values("xobp"), [0.6, 1.0, 0.0, 1.0])

    def test_spray_side_follows_the_batters_stance(self) -> None:
        self.assertEqual(self.values("pull_pct"), [1.0, 0.0])
        self.assertEqual(self.values("oppo_pct"), [0.0, 1.0])

    def test_squared_up_is_judged_on_every_tracked_swing(self) -> None:
        self.assertEqual(self.values("squared_up_pct"), [1.0, 0.0, 0.0])

    def add(self, batter: int, **columns: object) -> None:
        """One more 2024 pitch of game 1, a ball in play by ``batter`` unless ``columns`` says."""
        row: dict[str, object] = {
            "batter": batter, "pitcher": 6, "game_pk": 1, "game_year": 2024, "pitch_number": 1,
            "at_bat_number": 100, "description": "hit_into_play", "type": "X", "des": "x",
            "stand": "R", "vx0": 0, "vy0": -130, "vz0": 0, "ax": 0, "ay": 25, "az": -20,
        }  # fmt: skip
        row.update(columns)
        self.connection.execute(
            f"INSERT INTO silver.pitches ({', '.join(row)}, game_date) "
            f"VALUES ({', '.join('?' * len(row))}, DATE '2024-04-01')",
            list(row.values()),
        )

    def test_pull_needs_fifteen_degrees_and_leaves_out_bunts(self) -> None:
        # about 10 degrees to the pull side: neither side; a pulled bunt does not count at all
        self.add(7, at_bat_number=1, events="single", hc_x=111.0, hc_y=120.0)
        self.add(7, at_bat_number=2, events="single", hc_x=50.0, hc_y=120.0, des="He bunts.")
        for name in ("pull_pct", "oppo_pct"):
            events = ss.load_events(name, "batter", connection=self.connection)
            self.assertEqual(events[events["player_id"] == 7]["value"].tolist(), [0.0], name)

    def test_expected_on_base_leaves_out_sacrifice_flies(self) -> None:
        self.add(7, at_bat_number=1, events="sac_fly", estimated_ba_using_speedangle=0.2)
        events = ss.load_events("xobp", "batter", connection=self.connection)
        self.assertNotIn(7, events["player_id"].tolist())

    def test_squared_up_counts_the_pitch_speed_and_no_bunt(self) -> None:
        # bat 75 mph and a pitch reaching the plate at 82.2: squared up from 88.9 mph
        for at_bat, speed in enumerate((88.5, 89.5), start=1):
            self.add(7, at_bat_number=at_bat, events="single", launch_speed=speed, bat_speed=75.0)
        bunts = (
            {"description": "foul_bunt", "type": "S"},
            {"description": "missed_bunt", "type": "S"},
            {"events": "sac_bunt", "des": "He out on a sacrifice bunt."},
            {"events": "single", "des": "He singles on a bunt ground ball."},
        )
        for at_bat, bunt in enumerate(bunts, start=3):
            self.add(7, at_bat_number=at_bat, launch_speed=95.0, bat_speed=10.0, **bunt)
        events = ss.load_events("squared_up_pct", "batter", connection=self.connection)
        self.assertEqual(events[events["player_id"] == 7]["value"].tolist(), [0.0, 1.0])

    def test_strikeouts_add_and_walks_subtract(self) -> None:
        self.assertEqual(self.values("k_minus_bb_pct", "pitcher"), [0.0, 0.0, 1.0, -1.0, -1.0])
        self.assertNotIn("batter", ss.STATS["k_minus_bb_pct"].entities)


class TestGameOrder(unittest.TestCase):
    def test_doubleheaders_follow_start_time_not_game_id(self) -> None:
        # game 9 is the day's first game, game 8 the second: ids run against start times
        connection = duckdb.connect()
        _pitches_table(connection)
        connection.execute(
            "INSERT INTO silver.games VALUES (7, TIMESTAMP '2018-04-01 19:00'), "
            "(9, TIMESTAMP '2018-04-02 13:00'), (8, TIMESTAMP '2018-04-02 19:00')"
        )
        for game_pk, day, value in (
            (7, "2018-04-01", 1.0),
            (9, "2018-04-02", 2.0),
            (8, "2018-04-02", 3.0),
        ):
            connection.execute(
                "INSERT INTO silver.pitches (batter, pitcher, game_year, game_pk, at_bat_number, "
                "pitch_number, description, release_speed, game_date) "
                f"VALUES (1, 2, 2018, {game_pk}, 1, 1, 'ball', {value}, DATE '{day}')"
            )
        events = ss.load_events("release_speed", "pitcher", connection=connection)
        games = ss.load_player_games("pitcher", connection=connection)
        connection.close()
        self.assertEqual(events["game_pk"].tolist(), [7, 9, 8])
        self.assertEqual(games.sort_values("game_number")["game_pk"].tolist(), [7, 9, 8])


class TestSwingTiming(unittest.TestCase):
    """Timing shares: contact point against the window of well-hit balls fitted on 2023-24."""

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        _pitches_table(self.connection)
        self.connection.execute(
            "INSERT INTO silver.games VALUES (1, TIMESTAMP '2023-05-01 19:00'), "
            "(2, TIMESTAMP '2025-05-01 19:00')"
        )
        # five well-hit fastballs down the middle to a righty: the window is 20 to 40 inches
        for at_bat, depth in enumerate((10, 20, 30, 40, 50), start=1):
            self._pitch(1, 2023, at_bat, "hit_into_play", depth, launch=(100, 20))
        # a bunt and a soft fly are not well hit; an inside pitch fits its own window
        self._pitch(1, 2023, 6, "hit_into_play", 99, launch=(100, 20), bb_type="bunt")
        self._pitch(1, 2023, 7, "hit_into_play", 99, launch=(80, 20))
        self._pitch(1, 2023, 8, "hit_into_play", 99, launch=(100, 20), plate_x=-0.5)

    def tearDown(self) -> None:
        self.connection.close()

    def _pitch(
        self,
        game_pk: int,
        season: int,
        at_bat: int,
        description: str,
        depth: float,
        *,
        launch: tuple[float, float] | None = None,
        bb_type: str = "fly_ball",
        plate_x: float | None = 0.0,
        pitch_type: str = "FF",
        bat_speed: float = 70.0,
    ) -> None:
        speed, angle = launch if launch else (None, None)
        self.connection.execute(
            "INSERT INTO silver.pitches (batter, pitcher, game_pk, game_year, at_bat_number, "
            "pitch_number, description, type, woba_denom, launch_speed, launch_angle, bb_type, "
            "pitch_type, plate_x, stand, bat_speed, intercept_ball_minus_batter_pos_y_inches, "
            "game_date) VALUES (?, 9, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, 'R', ?, ?, ?)",
            [
                at_bat if season == 2025 else 100,
                game_pk,
                season,
                at_bat,
                description,
                "X" if launch else "S",
                1 if launch else None,
                speed,
                angle,
                bb_type,
                pitch_type,
                plate_x,
                bat_speed,
                depth,
                f"{season}-05-01",
            ],
        )

    def _shares(self, name: str) -> dict[int, float]:
        events = ss.load_events(name, "batter", seasons=[2025], connection=self.connection)
        return dict(zip(events["player_id"].astype(int), events["value"], strict=True))

    def test_on_time_early_and_late(self) -> None:
        # batters 1-5 swing once each: inside, on the far edge, further out, deeper, a whiff
        for at_bat, (description, depth) in enumerate(
            (
                ("foul", 30),
                ("foul", 40),
                ("foul", 45),
                ("hit_into_play", 15),
                ("swinging_strike", 21),
            ),
            start=1,
        ):
            self._pitch(2, 2025, at_bat, description, depth)
        self.assertEqual(self._shares("good_timing_pct"), {1: 1.0, 2: 1.0, 3: 0.0, 4: 0.0, 5: 1.0})
        self.assertEqual(self._shares("early_timing_pct"), {1: 0.0, 2: 0.0, 3: 1.0, 4: 0.0, 5: 0.0})
        self.assertEqual(self._shares("late_timing_pct"), {1: 0.0, 2: 0.0, 3: 0.0, 4: 1.0, 5: 0.0})

    def test_swings_without_a_window_or_tracking_are_left_out(self) -> None:
        self._pitch(2, 2025, 1, "foul", 30, plate_x=None)  # no location: not the middle
        self._pitch(2, 2025, 2, "foul", 30, pitch_type="KN")  # no timing class
        self._pitch(2, 2025, 3, "foul", 30, plate_x=0.5)  # outside: no window was fitted
        self._pitch(2, 2025, 4, "foul", 30, bat_speed=45.0)  # a check-swing-like swing
        self._pitch(2, 2025, 5, "missed_bunt", 30)
        self._pitch(2, 2025, 6, "ball", 30)
        self._pitch(2, 2025, 7, "foul", 30)  # the only timed swing
        for name in ("good_timing_pct", "early_timing_pct", "late_timing_pct"):
            self.assertEqual(list(self._shares(name)), [7], name)

    def test_windows_come_from_the_fit_seasons_only(self) -> None:
        # well-hit 2025 balls met far out in front do not move the window
        for at_bat in range(1, 30):
            self._pitch(2, 2025, at_bat, "hit_into_play", 90, launch=(105, 20))
        self._pitch(2, 2025, 30, "foul", 39)
        self.assertEqual(self._shares("good_timing_pct")[30], 1.0)


class TestWobaWeights(unittest.TestCase):
    def _warehouse(self, season: int) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect()
        _pitches_table(connection)
        connection.execute(f"INSERT INTO silver.games VALUES (1, TIMESTAMP '{season}-05-01 19:00')")
        for at_bat, event, denom in (
            (1, "single", 1),
            (2, "home_run", 1),
            (3, "walk", 1),
            (4, "strikeout", 1),
            (5, "intent_walk", 0),
            (6, "catcher_interf", 1),
        ):
            connection.execute(
                "INSERT INTO silver.pitches (batter, pitcher, game_year, game_pk, at_bat_number, "
                "pitch_number, events, description, woba_denom, game_date) "
                f"VALUES (7, 8, {season}, 1, {at_bat}, 1, '{event}', 'hit_into_play', {denom}, "
                f"DATE '{season}-05-01')"
            )
        return connection

    def test_each_season_uses_its_own_weights(self) -> None:
        connection = self._warehouse(2024)
        events = ss.load_events("woba", "batter", connection=connection)
        connection.close()
        weights = ss.WOBA_WEIGHTS[2024]
        # IBB and catcher's interference are not wOBA plate appearances
        self.assertEqual(
            events["value"].tolist(), [weights.single, weights.home_run, weights.walk, 0.0]
        )

    def test_a_season_without_weights_is_refused(self) -> None:
        connection = self._warehouse(2031)
        with self.assertRaises(ValueError):
            ss.load_events("woba", "batter", connection=connection)
        self.assertEqual(ss.seasons_without_woba_weights(connection), [2031])
        self.assertEqual(len(ss.load_events("k_pct", "batter", connection=connection)), 6)
        connection.close()

    def test_the_weights_are_ordered_like_run_values(self) -> None:
        for weights in ss.WOBA_WEIGHTS.values():
            self.assertLess(weights.walk, weights.single)
            self.assertLess(weights.single, weights.double)
            self.assertLess(weights.double, weights.triple)
            self.assertLess(weights.triple, weights.home_run)


class TestPlots(ClosesFigures):
    def test_one_line_per_stat_and_series(self) -> None:
        curves = pd.DataFrame(
            {
                "stat": ["a", "a", "b", "b"],
                "unit": "bip",
                "n": [10, 20, 10, 20],
                "alpha": [0.3, 0.5, 0.2, 0.4],
                "split_half": [0.3, 0.5, 0.2, 0.4],
            }
        )
        figure = ss.plot_stabilization(curves, reference_levels=())
        self.assertEqual(len(figure.axes[0].lines), 2)
        self.assertEqual(figure.axes[0].get_xlabel(), "BIP/StatCast")
        mixed = ss.plot_stabilization(
            curves.assign(unit=pd.Series(["bip", "bip", "pa", "pa"])), reference_levels=()
        )
        self.assertEqual(mixed.axes[0].get_xlabel(), "Events (each stat's own unit)")
        self.assertEqual({text.get_text() for text in mixed.axes[0].texts}, {"a (BIP)", "b (PA)"})
        many = pd.concat([curves.assign(stat=f"s{index}") for index in range(5)], ignore_index=True)
        crowded = ss.plot_stabilization(many, reference_levels=())
        self.assertEqual(len(crowded.axes[0].texts), 0)  # five lines: a legend instead
        self.assertEqual(len(crowded.axes[0].get_legend().get_texts()), 5)
        both = ss.plot_stabilization(curves, method="both", reference_levels=(0.5,))
        self.assertEqual(len(both.axes), 2)
        self.assertEqual(len(both.axes[1].lines), 3)
        defaults = ss.plot_stabilization(curves)
        references = [line for line in defaults.axes[0].lines if line.get_linestyle() == "--"]
        self.assertEqual(
            sorted(float(np.asarray(line.get_ydata())[0]) for line in references), [0.5, 0.7]
        )
        self.assertTrue(all(line.get_color() == ss.REFERENCE_LINE_COLOR for line in references))
        self.assertFalse(any(spine.get_visible() for spine in defaults.axes[0].spines.values()))
        results = pd.DataFrame(
            {"percentile": [1, 2, 1, 2], "bin": ["x", "x", "y", "y"], "r": [0.4, 0.5, 0.3, 0.2],
             "ci_low": 0.1, "ci_high": 0.6}
        )  # fmt: skip
        prediction = ss.plot_prediction(results, x="percentile", series="bin", show_interval=True)
        self.assertEqual(len(prediction.axes[0].lines), 2)


class TestPlotOptions(ClosesFigures):
    def setUp(self) -> None:
        n = [2, 50, 100, 200, 300]
        self.curves = pd.DataFrame(
            {
                "stat": ["a"] * 5 + ["b"] * 5,
                "unit": "bip",
                "n": n * 2,
                "alpha": [0.1, 0.55, 0.72, 0.8, 0.85, 0.05, 0.3, 0.45, 0.6, 0.66],
                "split_half": np.nan,  # the options never need split-half
            }
        )

    def test_every_option_is_alpha_centred_minimal_with_a_reference_legend(self) -> None:
        from matplotlib.colors import to_hex

        figures = ss.plot_stabilization_options(self.curves, subtitle="Pitchers")
        self.assertEqual(len(figures), len(ss.STABILIZATION_PLOT_OPTIONS))
        for figure, option in zip(figures, ss.STABILIZATION_PLOT_OPTIONS, strict=True):
            (axis,) = figure.axes  # alpha only: one panel
            self.assertEqual(axis.get_ylabel(), "Alpha", option.name)
            self.assertEqual(axis.get_title(loc="left"), "")
            self.assertEqual(axis.get_title(loc="center"), f"Reliability\nPitchers · {option.name}")
            self.assertEqual(to_hex(figure.get_facecolor()), ss.BACKGROUND_COLOR)
            self.assertFalse(any(spine.get_visible() for spine in axis.spines.values()))
            legend = [text.get_text() for text in axis.get_legend().get_texts()]
            references = [f"α = {level:g}" for level in option.reference_levels]
            self.assertEqual(
                [entry for entry in legend if entry.startswith("α")], references, option.name
            )
            dashed = [line for line in axis.lines if line.get_linestyle() == "--"]
            self.assertEqual(len(dashed), len(option.reference_levels))
            self.assertTrue(all(line.get_color() == ss.REFERENCE_LINE_COLOR for line in dashed))
            stats_in_legend = {"a", "b"} & set(legend)
            self.assertEqual(bool(stats_in_legend), option.labels == "legend", option.name)

    def test_crossings_mark_the_first_sample_reaching_each_level(self) -> None:
        figure = ss.plot_stabilization(self.curves, mark_crossings=True)
        dots = sorted(
            (float(np.asarray(line.get_xdata())[0]), float(np.asarray(line.get_ydata())[0]))
            for line in figure.axes[0].lines
            if line.get_marker() == "o"
        )
        # a reaches 0.5 at 50 and 0.7 at 100; b reaches 0.5 at 200 and never 0.7
        self.assertEqual(dots, [(50.0, 0.55), (100.0, 0.72), (200.0, 0.6)])
        texts = sorted(text.get_text() for text in figure.axes[0].texts)
        self.assertIn("50", texts)
        self.assertIn("200", texts)

    def test_zoom_and_log_axis(self) -> None:
        zoomed = ss.plot_stabilization(self.curves, x_max=100)
        axis = zoomed.axes[0]
        self.assertEqual(axis.get_xlim()[1], 100.0)
        plotted = [
            np.asarray(line.get_xdata(), float)
            for line in axis.lines
            if line.get_label() in {"a", "b"}
        ]
        self.assertTrue(all(values.max() <= 100 for values in plotted))
        logged = ss.plot_stabilization(self.curves, x_scale="log")
        self.assertEqual(logged.axes[0].get_xscale(), "log")
        self.assertEqual(logged.axes[0].get_xlim()[0], 2.0)

    def test_bad_layout_values_are_refused(self) -> None:
        from pydantic import ValidationError

        with self.assertRaises(ValueError):
            ss.plot_stabilization(self.curves, x_max=1)  # below the smallest sample (2)
        with self.assertRaises(ValueError):
            ss.plot_stabilization(self.curves, line_width=0)
        with self.assertRaises(ValidationError):
            ss.StabilizationPlotOption(name="bad", line_width=0)
        with self.assertRaises(ValidationError):
            ss.StabilizationPlotOption(name="bad", x_max=-5)

    def test_plain_plot_keeps_its_old_defaults(self) -> None:
        figure = ss.plot_stabilization(self.curves.assign(split_half=self.curves["alpha"]))
        axis = figure.axes[0]
        self.assertIsNone(axis.get_legend())  # end labels, no reference legend
        self.assertEqual(axis.get_title(loc="left").splitlines()[0], "Reliability")
        self.assertFalse(any(line.get_marker() == "o" for line in axis.lines))


class TestManySeries(ClosesFigures):
    def test_every_series_has_a_distinct_colour_and_style(self) -> None:
        stats = [f"s{index}" for index in range(20)]
        curves = pd.DataFrame(
            {
                "stat": np.repeat(stats, 2),
                "unit": "pa",
                "n": [10, 20] * 20,
                "alpha": 0.5,
                "split_half": 0.5,
            }
        )
        figure = ss.plot_stabilization(curves, reference_levels=(0.5, 0.7))
        series = [line for line in figure.axes[0].lines if line.get_label() in stats]
        looks = {(line.get_color(), line.get_linestyle()) for line in series}
        self.assertEqual(len(series), 20)
        self.assertEqual(len(looks), 20)
        self.assertTrue(all(line.get_linestyle() != "--" for line in series))  # dashes = references
        self.assertEqual(ss.series_style(8), (ss.SERIES_COLORS[0], ":"))


class TestStabilizationGrid(ClosesFigures):
    def setUp(self) -> None:
        stats = [f"s{index}" for index in range(7)]
        self.curves = pd.DataFrame(
            {
                "stat": np.repeat(stats, 3),
                "unit": ["pa"] * 9 + ["bip"] * 12,
                "n": [5, 50, 100] * 7,
                "alpha": np.tile([-0.1, 0.55, 0.8], 7),
                "split_half": np.tile([0.0, 0.5, 0.75], 7),
            }
        )

    def test_one_panel_per_stat_five_per_row(self) -> None:
        figure = ss.plot_stabilization_grid(self.curves, method="both", subtitle="Batters")
        visible = [axis for axis in figure.axes if axis.get_visible()]
        self.assertEqual(len(figure.axes), 10)  # 2 rows of 5
        self.assertEqual(len(visible), 7)
        rows = {round(axis.get_position().y0, 6) for axis in visible}
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            [axis.get_title() for axis in visible], [f"s{index}" for index in range(7)]
        )
        self.assertEqual(visible[0].get_xlabel(), "PA")
        self.assertEqual(visible[5].get_xlabel(), "BIP/StatCast")

    def test_each_panel_plots_its_own_curves_and_references(self) -> None:
        from matplotlib.colors import to_hex

        figure = ss.plot_stabilization_grid(self.curves, method="both")
        for axis, (_, curve) in zip(
            figure.axes, self.curves.groupby("stat", sort=False), strict=False
        ):
            solid = [line for line in axis.lines if line.get_linestyle() == "-"]
            dotted = [line for line in axis.lines if line.get_linestyle() == ":"]
            dashed = [line for line in axis.lines if line.get_linestyle() == "--"]
            self.assertEqual(list(np.asarray(solid[0].get_ydata(), float)), curve["alpha"].tolist())
            self.assertEqual(
                list(np.asarray(dotted[0].get_ydata(), float)), curve["split_half"].tolist()
            )
            self.assertEqual(
                sorted(float(np.asarray(line.get_ydata())[0]) for line in dashed), [0.5, 0.7]
            )
            self.assertTrue(
                all(to_hex(line.get_color()) == ss.REFERENCE_LINE_COLOR for line in dashed)
            )
            self.assertLess(axis.get_ylim()[0], -0.1)  # the negative point stays visible
            self.assertFalse(any(spine.get_visible() for spine in axis.spines.values()))
        legend = [text.get_text() for text in figure.legends[0].get_texts()]
        self.assertEqual(legend, ["Alpha", "Split-half", "α = 0.5", "α = 0.7"])

    def test_alpha_only_and_bad_input(self) -> None:
        figure = ss.plot_stabilization_grid(self.curves, columns=3)
        self.assertEqual(len(figure.axes), 9)  # 3 rows of 3
        self.assertFalse(any(line.get_linestyle() == ":" for line in figure.axes[0].lines))
        self.assertEqual(figure.legends[0].get_texts()[0].get_text(), "Alpha")
        with self.assertRaises(ValueError):
            ss.plot_stabilization_grid(self.curves, columns=0)
        with self.assertRaises(ValueError):
            ss.plot_stabilization_grid(self.curves.iloc[:0])
        with self.assertRaises(ValueError):
            ss.plot_stabilization_grid(self.curves.assign(split_half=np.nan), method="split_half")

    def test_x_axis_scale_and_limits(self) -> None:
        figure = ss.plot_stabilization_grid(self.curves, x_scale="log")
        panels = [axis for axis in figure.axes if axis.get_visible()]
        self.assertTrue(all(axis.get_xscale() == "log" for axis in panels))
        self.assertTrue(all(axis.get_xlim()[0] == 5 for axis in panels))

        figure = ss.plot_stabilization_grid(self.curves, x_max=50)
        for axis in [axis for axis in figure.axes if axis.get_visible()]:
            self.assertEqual(axis.get_xlim(), (0, 50))
            self.assertEqual(list(np.asarray(axis.lines[0].get_xdata(), float)), [5, 50])
        self.assertLess(figure.axes[0].get_ylim()[0], -0.1)  # still computed on what is shown

        figure = ss.plot_stabilization_grid(self.curves, x_max={"bip": 50})
        pa_panel, bip_panel = figure.axes[0], figure.axes[5]
        self.assertEqual(len(np.asarray(pa_panel.lines[0].get_xdata())), 3)  # PA not cut
        self.assertEqual(bip_panel.get_xlim()[1], 50)

        # Cutting off the negative point lets the y-axis start at 0 again.
        figure = ss.plot_stabilization_grid(
            self.curves.assign(n=np.tile([100, 5, 50], 7)), x_max=60
        )
        self.assertEqual(figure.axes[0].get_ylim()[0], 0)

        bad_limits: list[float | dict[ss.Unit, float]] = [
            0,
            -5,
            4,
            {"pa": 1},
            float("nan"),
            float("inf"),
            {"PA": 300},  # type: ignore[dict-item]
        ]
        for bad in bad_limits:
            with self.assertRaises(ValueError):
                ss.plot_stabilization_grid(self.curves, x_max=bad)
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ss.plot_stabilization(self.curves.iloc[:3], x_max=value)


class TestDefaultSampleSizes(unittest.TestCase):
    def test_game_grid_follows_the_player(self) -> None:
        self.assertEqual(max(ss.default_sample_sizes("game", entity="batter")), ss.BATTER_MAX_GAMES)
        self.assertEqual(max(ss.default_sample_sizes("game", entity="pitcher")), 35)
        self.assertEqual(
            ss.default_sample_sizes("pa", entity="batter"), ss.default_sample_sizes("pa")
        )


class TestCrossingLabels(ClosesFigures):
    def test_labels_stay_inside_and_apart(self) -> None:
        from matplotlib.text import Annotation

        curves = pd.DataFrame(
            {
                "stat": ["a"] * 3 + ["b"] * 3,
                "unit": "pa",
                "n": [2, 50, 100] * 2,
                "alpha": [0.8, 0.9, 0.95, 0.1, 0.3, 0.6],  # a: past both levels at n=2
                "split_half": [0.8, 0.9, 0.95, 0.1, 0.3, 0.6],
            }
        )
        figure = ss.plot_stabilization_grid(curves, method="both", mark_crossings=True)
        first, second = figure.axes[:2]
        # one dot per measure where both levels are reached at the same sample
        self.assertEqual(len([line for line in first.lines if line.get_marker() == "o"]), 2)
        offsets = {
            text.get_color(): text.xyann for text in first.texts if isinstance(text, Annotation)
        }
        self.assertEqual(offsets[ss.MEASURE_STYLES["alpha"][2]], (5, -11))  # below, right
        self.assertEqual(offsets[ss.MEASURE_STYLES["split_half"][2]], (5, 5))  # above, right
        # a dot at the right edge has its label on the left, inside the panel
        self.assertTrue(
            all(isinstance(text, Annotation) and text.xyann[0] == -5 for text in second.texts)
        )
        self.assertTrue(all(text.get_horizontalalignment() == "right" for text in second.texts))


class TestPredictionGrid(ClosesFigures):
    def setUp(self) -> None:
        rows = []
        for stat, target in (("k_pct", "k_pct"), ("bb_pct", "bb_pct"), ("xwoba", "woba")):
            for window, r in ((10, 0.3), (40, 0.6), (5, -0.05)):
                rows.append({"stat": stat, "target": target, "window": window, "horizon": 30, "bin": "all",
                             "players": 100, "r": r, "ci_low": r - 0.1, "ci_high": r + 0.1})  # fmt: skip
        self.results = pd.DataFrame(rows)

    def test_one_panel_per_stat_with_sorted_exact_values(self) -> None:
        figure = ss.plot_prediction_grid(self.results, subtitle="Batters")
        self.assertEqual(len(figure.axes), 3)  # three stats: a grid only as wide as its panels
        titles = [axis.get_title() for axis in figure.axes]
        self.assertEqual(titles, ["k_pct", "bb_pct", "xwoba → woba"])
        for axis, (_, rows) in zip(
            figure.axes, self.results.groupby("stat", sort=False), strict=True
        ):
            rows = rows.sort_values("window")
            solid = [
                line
                for line in axis.lines
                if line.get_linestyle() == "-" and line.get_label() != "_child"
            ]
            data = next(line for line in axis.lines if len(np.asarray(line.get_xdata())) == 3)
            self.assertEqual(list(np.asarray(data.get_xdata(), float)), rows["window"].tolist())
            self.assertEqual(list(np.asarray(data.get_ydata(), float)), rows["r"].tolist())
            self.assertEqual(len(axis.collections), 1)  # the shaded 95% interval
            self.assertTrue(solid)
            zero = [
                line
                for line in axis.lines
                if list(np.asarray(line.get_ydata(), float)) == [0.0, 0.0]
            ]
            self.assertEqual(len(zero), 1)  # negative correlations: a line at 0
        legend = [text.get_text() for text in figure.legends[0].get_texts()]
        self.assertEqual(legend, ["Correlation", "95% interval"])
        self.assertEqual(figure.axes[0].get_ylabel(), "Correlation")
        self.assertEqual(figure.axes[1].get_ylabel(), "")

    def test_series_lines_and_options(self) -> None:
        two_bins = pd.concat(
            [self.results, self.results.assign(bin="small", r=self.results["r"] / 2)]
        )
        figure = ss.plot_prediction_grid(two_bins, series="bin", show_interval=False, columns=2)
        self.assertEqual(len(figure.axes), 4)  # 3 panels in 2 columns: 2 rows
        self.assertFalse(figure.axes[3].get_visible())
        self.assertEqual(
            [text.get_text() for text in figure.legends[0].get_texts()], ["all", "small"]
        )
        self.assertEqual(len(figure.axes[0].collections), 0)
        with self.assertRaises(ValueError):
            ss.plot_prediction_grid(self.results.iloc[:0])
        with self.assertRaises(ValueError):
            ss.plot_prediction_grid(self.results, columns=0)


class TestStabilizationEdgeCases(ClosesFigures):
    def setUp(self) -> None:
        self.curves = pd.DataFrame(
            {
                "stat": ["a", "a"],
                "unit": "pa",
                "n": [2, 20],
                "alpha": [-0.05, 0.6],
                "split_half": [np.nan, np.nan],
            }
        )

    def test_a_method_without_values_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            ss.plot_stabilization(self.curves, method="split_half")
        # the options draw alpha only, so alpha-only curves are enough for every one of them
        figures = ss.plot_stabilization_options(self.curves)
        self.assertTrue(all(len(figure.axes) == 1 for figure in figures))

    def test_negative_reliability_stays_visible(self) -> None:
        figure = ss.plot_stabilization(self.curves)
        low, high = figure.axes[0].get_ylim()
        self.assertLess(low, -0.05)
        self.assertEqual(high, 1.0)
        positive = ss.plot_stabilization(self.curves.assign(alpha=pd.Series([0.1, 0.6])))
        self.assertEqual(positive.axes[0].get_ylim(), (0.0, 1.0))


class TestMinimalTheme(ClosesFigures):
    def test_white_background_and_no_red_series(self) -> None:
        from matplotlib.colors import to_hex, to_rgb

        curves = pd.DataFrame(
            {
                "stat": ["a", "a"],
                "unit": "bip",
                "n": [10, 20],
                "alpha": [0.3, 0.6],
                "split_half": [0.3, 0.6],
            }
        )
        figure = ss.plot_stabilization(curves)
        self.assertEqual(to_hex(figure.get_facecolor()), ss.BACKGROUND_COLOR)
        for color in ss.SERIES_COLORS:
            red, green, blue = to_rgb(color)
            self.assertFalse(red > 0.7 and green < 0.45 and blue < 0.45, color)


if __name__ == "__main__":
    unittest.main()
