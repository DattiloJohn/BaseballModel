"""Phase 3 inputs (README §9 item 51): openers, club prior, player ridge and comparables."""

import unittest
from typing import Any
from unittest import mock

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit

from src.features.team_strength import ELO
from src.modeling import club_prior, comps, opener_elo, player_lines, rapm, rating_inputs
from src.modeling import model_experiments as me
from src.modeling.rating_systems import GameScoreStarters, elo_with_starters

DAY = pd.Timestamp("2019-06-01")


def days(*offsets: int) -> list[pd.Timestamp]:
    return [DAY + pd.Timedelta(days=offset) for offset in offsets]


def play(game: int, index: int, **values: Any) -> dict[str, Any]:
    row = {
        "game_pk": game, "at_bat_index": index, "inning": 1, "half_inning": "top",
        "is_top_inning": True, "pitcher_id": 1, "batter_id": 101, "event_type": "field_out",
        "is_complete": True, "outs": 0, "home_score": 0, "away_score": 0,
    }  # fmt: skip
    return {**row, **values}


class Lines(unittest.TestCase):
    def connection(self) -> duckdb.DuckDBPyConnection:
        plays = pd.DataFrame(
            [
                play(1, 0, event_type="strikeout", outs=1),
                play(1, 1, event_type="home_run", away_score=1, outs=1),
                play(1, 2, event_type="caught_stealing_2b", outs=2, away_score=1),
                play(1, 3, event_type="intent_walk", outs=2, away_score=1, pitcher_id=2),
                play(1, 4, event_type="double", outs=2, away_score=3, pitcher_id=2),
                play(1, 5, is_top_inning=False, half_inning="bottom", pitcher_id=3,
                     event_type="sac_bunt", outs=1, away_score=3),
            ]
        )  # fmt: skip
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        connection.register("frame", plays)
        connection.execute("CREATE TABLE bronze.mlb_pbp_plays AS SELECT * FROM frame")
        return connection

    def test_counts_outs_and_runs_per_pitcher(self) -> None:
        lines = self.connection().execute(player_lines.player_lines_sql("pitcher")).df()
        rows = lines.set_index("player_id")
        first, second = rows.loc[1], rows.loc[2]
        # the caught stealing is an out but not a plate appearance
        self.assertEqual((first.pa, first.outs, first.k, first.hr, first.runs), (2, 2, 1, 1, 1))
        self.assertEqual((second.pa, second.outs, second.ibb, second.doubles), (2, 0, 1, 1))
        self.assertEqual((second.runs, second.bb), (2, 0))
        self.assertTrue(first.is_home and second.is_home)
        self.assertFalse(rows.loc[3].is_home)
        self.assertEqual(rows.loc[3].no_woba, 1)

    def test_outs_restart_each_half_inning(self) -> None:
        plays = pd.DataFrame(
            [play(1, 0, outs=3), play(1, 1, inning=2, outs=1), play(1, 2, inning=2, outs=2)]
        )
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        connection.register("frame", plays)
        connection.execute("CREATE TABLE bronze.mlb_pbp_plays AS SELECT * FROM frame")
        lines = connection.execute(player_lines.player_lines_sql("pitcher")).df()
        self.assertEqual(lines.outs.tolist(), [5])

    def test_runner_and_unfinished_events_are_not_plate_appearances(self) -> None:
        events = [*player_lines.RUNNER_EVENTS, "stolen_base_2b", "pickoff_1b"]
        rows = [play(1, i, event_type=event) for i, event in enumerate(events)]
        rows.append(play(1, 50, event_type="single", is_complete=False))
        rows.append(play(1, 51, event_type="strikeout_double_play", outs=2))
        # runs keep counting across half innings, not from each half's start
        rows.append(play(1, 52, event_type="home_run", home_score=0, away_score=1))
        rows.append(play(1, 53, inning=2, event_type="single", away_score=1))
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        connection.register("frame", pd.DataFrame(rows))
        connection.execute("CREATE TABLE bronze.mlb_pbp_plays AS SELECT * FROM frame")
        line = connection.execute(player_lines.player_lines_sql("pitcher")).df().iloc[0]
        self.assertEqual((line.pa, line.k, line.runs, line.singles), (3, 1, 1, 1))

    def test_batting_sides_are_the_batters_own(self) -> None:
        lines = self.connection().execute(player_lines.player_lines_sql("batter")).df()
        sides = dict(zip(lines.player_id, lines.is_home, strict=False))
        self.assertEqual(lines[lines.is_home == False].pa.sum(), 4)  # noqa: E712
        self.assertIn(101, sides)

    def test_sums_before_use_earlier_days_inside_the_window(self) -> None:
        history = pd.DataFrame({"key": [1, 1, 1, 2], "day": days(0, 10, 20, 5), "x": [1, 2, 4, 8]})
        queries = pd.DataFrame({"key": [1, 1, 3], "day": days(20, 21, 30)})
        got = player_lines.sums_before(history, queries, ["x"])
        self.assertEqual(got.x.tolist(), [3.0, 7.0, 0.0])
        windowed = player_lines.sums_before(history, queries, ["x"], window_days=10)
        self.assertEqual(windowed.x.tolist(), [2.0, 4.0, 0.0])


class Loading(unittest.TestCase):
    def test_a_game_finished_later_is_marked_uncounted(self) -> None:
        connection = mock.MagicMock()
        connection.execute.return_value.df.return_value = pd.DataFrame(
            {"game_pk": [1, 2], "day": days(0, 1)}
        )
        with mock.patch.object(player_lines, "load_finished_later", lambda _: {2}):
            games = player_lines.load_games(connection)
        self.assertEqual(games.counted.tolist(), [True, False])

    def test_tables_read_no_line_after_their_last_season(self) -> None:
        games = pd.DataFrame({"game_pk": [1, 2], "season": [2024, 2025]})
        lines = pd.DataFrame({"season": [2024, 2025]})
        seen: list[tuple[list[int], list[int]]] = []

        def capture(games_in: pd.DataFrame, lines_in: pd.DataFrame, extra: pd.DataFrame) -> None:
            other = extra if "season" in extra else games_in
            seen.append((lines_in.season.tolist(), other.season.tolist()))

        with (
            mock.patch.object(player_lines, "load_games", lambda _: games),
            mock.patch.object(player_lines, "load_lines", lambda *_: lines),
            mock.patch.object(rating_inputs, "load_rating_games", lambda *_: games),
            mock.patch.object(opener_elo, "opener_ratings", capture),
            mock.patch.object(club_prior, "first_mlb_years", lambda _: pd.DataFrame()),
            mock.patch.object(club_prior, "club_features", capture),
        ):
            opener_elo.opener_table(mock.MagicMock(), 2024)
            club_prior.club_table(mock.MagicMock(), 2024)
        self.assertEqual(seen, [([2024], [2024])] * 2)


def meta_games(count: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_pk": np.arange(1, count + 1),
            "season": 2019,
            "day": days(*range(count)),
            "start_time": [d + pd.Timedelta(hours=19) for d in days(*range(count))],
            "home_team_id": 10,
            "away_team_id": 20,
            "home_score": [5, 1, 6, 2][:count],
            "away_score": [1, 3, 2, 7][:count],
            "home_sp_id": [1.0, 2.0, 2.0, 1.0][:count],
            "away_sp_id": [9.0, 9.0, 9.0, 9.0][:count],
            "counted": True,
        }
    )


def pitcher_line(game: int, pitcher: int, pa: int, **values: Any) -> dict[str, Any]:
    row = {
        "game_pk": game, "player_id": pitcher, "is_home": pitcher < 9, "pa": pa, "outs": pa,
        "runs": 0, "k": 0, "bb": 0, "ibb": 0, "singles": 0, "doubles": 0, "triples": 0, "hr": 0,
        "counted": True, "day": DAY + pd.Timedelta(days=game - 1), "season": 2019,
        "team_id": 10 if pitcher < 9 else 20,
    }  # fmt: skip
    return {**row, **values}


def pitcher_lines_frame() -> pd.DataFrame:
    rows = [
        pitcher_line(1, 2, 4), pitcher_line(1, 1, 24), pitcher_line(1, 9, 25),
        pitcher_line(2, 2, 5), pitcher_line(2, 3, 20, k=6, runs=1), pitcher_line(2, 4, 8),
        pitcher_line(3, 2, 6), pitcher_line(3, 3, 18),
        pitcher_line(4, 1, 22),
    ]  # fmt: skip
    return pd.DataFrame(rows)


class Openers(unittest.TestCase):
    def test_the_flag_reads_earlier_appearances_only(self) -> None:
        flags = opener_elo.opener_flags(meta_games(), pitcher_lines_frame())
        # pitcher 2 relieved in game 1, so he is flagged for games 2 and 3, not before
        self.assertEqual(flags.home_opener.tolist(), [False, True, True, False])
        self.assertFalse(flags.away_opener.iloc[0])  # no history at all

    def test_the_window_is_ten_appearances_within_a_year(self) -> None:
        history = pd.DataFrame(
            {"player_id": 1, "day": days(-400, *range(12)), "pa": [1, 100, 100, *[3] * 10],
             "counted": True}
        )  # fmt: skip
        query = pd.DataFrame({"player_id": [1], "day": days(12)})
        self.assertEqual(opener_elo.recent_batters(query, history)[0], 3.0)
        later = pd.DataFrame({"player_id": [1], "day": days(375)})
        self.assertEqual(opener_elo.recent_batters(later, history)[0], 3.0)
        self.assertTrue(
            np.isnan(
                opener_elo.recent_batters(later.assign(day=pd.to_datetime(days(400))), history)[0]
            )
        )

    def test_the_threshold_is_nine_batters_and_today_does_not_count(self) -> None:
        history = pd.DataFrame(
            {"player_id": [1, 2], "day": days(0, 0), "pa": [9, 10], "counted": True}
        )
        lines = pd.concat([history.assign(day=pd.to_datetime(days(day, day))) for day in (0,)])
        games = pd.DataFrame(
            {"game_pk": [1, 2], "day": days(1, 0), "home_sp_id": [1, 1], "away_sp_id": [2, 2]}
        )
        flags = opener_elo.opener_flags(games, lines)
        self.assertEqual(flags.home_opener.tolist(), [True, False])
        self.assertEqual(flags.away_opener.tolist(), [False, False])

    def test_the_starter_is_never_his_own_bulk_pitcher(self) -> None:
        lines = pd.DataFrame([pitcher_line(1, 1, 24), pitcher_line(1, 2, 6)])
        self.assertEqual(opener_elo.bulk_lines(meta_games(1), lines).home_bulk_id.loc[1], 2)

    def test_an_uncounted_appearance_is_not_history(self) -> None:
        history = pd.DataFrame(
            {"player_id": 1, "day": days(0, 1), "pa": [30, 4], "counted": [False, True]}
        )
        query = pd.DataFrame({"player_id": [1], "day": days(2)})
        self.assertEqual(opener_elo.recent_batters(query, history)[0], 4.0)
        starts = history.assign(outs=np.array([60, 3]))
        keys = pd.DataFrame({"key": [1], "day": days(2)})
        self.assertTrue(club_prior.thin_starters(starts, keys)[0])

    def test_the_table_joins_each_variant_and_side_by_game(self) -> None:
        lines = pitcher_lines_frame()
        meta = meta_games()
        games = self.elo_games().drop(columns=["home_sp_bf", "away_sp_bf"])
        faced = opener_elo.starter_batters(games, lines)
        self.assertEqual(faced.home_sp_bf.tolist(), [24.0, 5.0, 6.0, 22.0])
        self.assertEqual(faced.away_sp_bf.iloc[0], 25.0)
        with mock.patch.object(opener_elo, "REFERENCE_SEASONS", (2019, 2019)):
            table = opener_elo.opener_ratings(games, lines, meta)
            reference = opener_elo.reference_batters(faced)
        flags = opener_elo.opener_flags(meta, lines)
        bulk = opener_elo.bulk_lines(meta, lines)
        expected = {
            "opener_neutral": elo_with_starters(
                opener_elo.neutral_games(faced, flags), GameScoreStarters()
            ),
            "opener_bulk": elo_with_starters(
                opener_elo.bulk_games(faced, flags, bulk), opener_elo.BulkLineStarters()
            ),
            "per_batter": elo_with_starters(faced, opener_elo.PerBatterStarters(reference)),
        }
        self.assertEqual(table.index.tolist(), [1, 2, 3, 4])
        for name, values in expected.items():
            np.testing.assert_allclose(table[name], values)
        pd.testing.assert_frame_equal(table[["home_opener", "away_opener"]], flags)

    def test_the_bulk_pitcher_is_the_busiest_reliever(self) -> None:
        bulk = opener_elo.bulk_lines(meta_games(), pitcher_lines_frame())
        self.assertEqual(bulk.home_bulk_id.loc[2], 3)
        # 40 + 2*20 outs + 6 K - 3 * 1 run
        self.assertEqual(bulk.home_bulk_score.loc[2], 83.0)
        self.assertTrue(np.isnan(bulk.away_bulk_id.loc[2]))

    def elo_games(self) -> pd.DataFrame:
        games = meta_games().assign(home_edge=1.0, innings_scale=1.0)
        games["home_sp_game_score"] = [60.0, 40.0, 45.0, 55.0]
        games["away_sp_game_score"] = 50.0
        games["home_sp_r"] = games["away_sp_r"] = 0.0
        games["home_sp_bf"] = [24.0, 5.0, 6.0, 22.0]
        games["away_sp_bf"] = 25.0
        return games

    def test_a_flagged_start_adds_nothing_and_updates_nothing(self) -> None:
        games, lines = self.elo_games(), pitcher_lines_frame()
        flags = opener_elo.opener_flags(meta_games(), lines)
        frame = opener_elo.neutral_games(games, flags)
        self.assertTrue(np.isnan(frame.home_sp_id.iloc[1]) and np.isnan(frame.home_sp_id.iloc[2]))
        self.assertEqual(frame.away_sp_id.iloc[1], 9.0)
        model = GameScoreStarters()
        elo_with_starters(frame, model)
        self.assertNotIn(2, model.pitchers)

    def test_the_bulk_line_updates_after_a_neutral_start(self) -> None:
        games, lines = self.elo_games(), pitcher_lines_frame()
        flags = opener_elo.opener_flags(meta_games(), lines)
        frame = opener_elo.bulk_games(games, flags, opener_elo.bulk_lines(meta_games(), lines))
        model = opener_elo.BulkLineStarters()
        self.assertEqual(model.adjustment(10, -3.0), 0.0)
        elo_with_starters(frame, model)
        self.assertIn(3, model.pitchers)
        self.assertNotIn(2, model.pitchers)
        neutral = elo_with_starters(opener_elo.neutral_games(games, flags), GameScoreStarters())
        bulk = elo_with_starters(frame, opener_elo.BulkLineStarters())
        self.assertEqual(neutral[1], bulk[1])  # the same before the first opener game
        self.assertNotEqual(neutral[3], bulk[3])

    def test_score_per_batter_weighs_a_short_start_less(self) -> None:
        model = opener_elo.PerBatterStarters(24.0)
        model.update(10, 1.0, (20.0, 0.0, 6.0))
        decay, weight = ELO.game_score_decay, 0.25
        per_start = 40 + (20.0 - 40) / weight
        expected = (1 - decay * weight) * 50 + decay * weight * per_start
        self.assertAlmostEqual(model.pitchers[1], expected)
        self.assertAlmostEqual(model.teams[10], expected)
        full = opener_elo.PerBatterStarters(24.0)
        full.update(10, 1.0, (70.0, 0.0, 24.0))
        self.assertAlmostEqual(full.pitchers[1], (1 - decay) * 50 + decay * 70)
        full.update(10, 2.0, (70.0, 0.0, 0.0))
        self.assertNotIn(2, full.pitchers)


class Club(unittest.TestCase):
    def lines(self) -> pd.DataFrame:
        rows = [
            # pitcher 1 debuts for club 10 and passes 100 batters in his third appearance
            (1, 2005, 10, 0, 6, 60), (1, 2005, 10, 1, 2, 60), (1, 2005, 10, 2, 9, 50),
            # pitcher 2 debuts for club 20, then moves to club 10
            (2, 2005, 20, 0, 1, 50), (2, 2005, 10, 3, 7, 10),
            # pitcher 3 was already in the majors before play-by-play starts
            (3, 2005, 10, 0, 5, 40),
        ]  # fmt: skip
        frame = pd.DataFrame(rows, columns=["player_id", "season", "team_id", "n", "runs", "pa"])
        frame["day"] = [DAY + pd.Timedelta(days=int(n)) for n in frame.n]
        return frame.assign(game_pk=np.arange(len(frame)), counted=True)

    def test_only_a_debutants_first_hundred_batters_for_his_club_count(self) -> None:
        first_years = pd.Series({1: 2005.0, 2: 2005.0, 3: 1998.0})
        records = club_prior.debut_records(self.lines(), first_years)
        self.assertEqual(sorted(zip(records.player_id, records.runs, strict=True)),
                         [(1, 2), (1, 6), (2, 1)])  # fmt: skip

    def test_a_game_finished_later_sets_no_debut(self) -> None:
        # filed first but pitched months later, for another club
        lines = self.lines()
        late = (
            lines[lines.player_id == 2]
            .iloc[[0]]
            .assign(team_id=30, day=DAY - pd.Timedelta(days=1), counted=False, pa=200)
        )
        records = club_prior.debut_records(
            pd.concat([late, lines]), pd.Series({1: 2005.0, 2: 2005.0, 3: 1998.0})
        )
        self.assertEqual(records[records.player_id == 2].team_id.tolist(), [20])

    def test_the_value_is_the_shrunk_gap_to_all_clubs(self) -> None:
        records = pd.DataFrame(
            {"team_id": [10, 20], "day": days(0, 0), "runs": [8, 2], "pa": [100, 100]}
        )
        queries = pd.DataFrame({"key": [10, 20, 30], "day": days(1, 1, 1)})
        values = club_prior.club_values(records, queries, shrinkage=100.0)
        np.testing.assert_allclose(values, [(8 - 0.05 * 100) / 200, (2 - 5) / 200, 0.0])
        same_day = club_prior.club_values(
            records, queries.assign(day=pd.to_datetime(days(0, 0, 0))), 100.0
        )
        np.testing.assert_allclose(same_day, 0.0)

    def test_thin_means_under_fifteen_innings_as_a_starter(self) -> None:
        starts = pd.DataFrame(
            {"player_id": 1, "day": days(0, 1, 2), "outs": [30, 14, 1], "counted": True}
        )
        queries = pd.DataFrame({"key": [1, 1, 1, 2], "day": days(1, 2, 3, 3)})
        self.assertEqual(club_prior.thin_starters(starts, queries).tolist(),
                         [True, True, False, True])  # fmt: skip

    def test_shrinkage_is_infinite_when_clubs_differ_by_chance_only(self) -> None:
        records = pd.DataFrame(
            {"season": 2005, "team_id": [10, 20], "runs": [5, 5], "pa": [50, 50]}
        )
        self.assertEqual(club_prior.shrinkage_batters(records), float("inf"))


class ClubFeatures(unittest.TestCase):
    def test_each_side_reads_its_own_club_and_only_thin_starters(self) -> None:
        def line(game: int, player: int, team: int, runs: int, pa: int) -> dict[str, Any]:
            return {
                "game_pk": game, "player_id": player, "team_id": team, "season": 2010,
                "day": DAY + pd.Timedelta(days=game), "runs": runs, "pa": pa, "outs": 30,
                "counted": True,
            }  # fmt: skip

        # club 10's debutant allows many runs, club 20's none; 7 is a long-time starter
        lines = pd.DataFrame(
            [line(1, 1, 10, 20, 100), line(1, 2, 20, 0, 100), line(2, 7, 10, 0, 25),
             line(3, 7, 10, 0, 25), line(4, 50, 10, 0, 25), line(4, 7, 10, 0, 25)]
        )  # fmt: skip
        games = pd.DataFrame(
            {"game_pk": [2, 3, 4], "day": days(2, 3, 4), "home_team_id": 10, "away_team_id": 20,
             "home_sp_id": [7.0, 7.0, 7.0], "away_sp_id": [8.0, 8.0, 8.0]}
        )  # fmt: skip
        with mock.patch.object(club_prior, "shrinkage_batters", lambda _: 100.0):
            table = club_prior.club_features(games, lines, pd.Series(dtype=float))
        # game 2: both thin (7 has no earlier start); home club worse, so the diff is positive
        self.assertGreater(table.club_prior_diff.loc[2], 0.05)
        self.assertEqual(table.thin_diff.loc[2], 0.0)
        # game 4: pitcher 7 has 20 innings in earlier starts, only the away starter is thin
        self.assertEqual(table.thin_diff.loc[4], -1.0)
        records = club_prior.debut_records(lines, pd.Series(dtype=float))
        away = pd.DataFrame({"key": [20], "day": days(4)})
        expected = -club_prior.club_values(records, away, 100.0)[0]
        self.assertAlmostEqual(table.club_prior_diff.loc[4], expected)
        self.assertGreater(expected, 0.0)


class Ratings(unittest.TestCase):
    def games(self) -> pd.DataFrame:
        return pd.DataFrame({"game_pk": [1, 2], "home_sp_id": [7.0, 8.0], "away_sp_id": [8.0, 7.0]})

    def test_unfitted_and_old_games_never_enter_the_ridge(self) -> None:
        settings = rapm.RapmSettings(half_life=100_000, penalty=4)
        data = self.data([3.0, -1.0, -5.0, 2.0])
        unfitted = data.model_copy(update={"fitted": np.array([False, False, True, True])})
        self.assertEqual(rapm.ratings(unfitted, settings, "margin").tolist(), [0.0] * 4)
        old = data.model_copy(
            update={"days": np.array(days(-2000, -1999, 7, 8), dtype="datetime64[ns]")}
        )
        old = old.model_copy(update={"seasons": np.array([2013, 2013, 2019, 2019])})
        self.assertEqual(rapm.ratings(old, settings, "margin")[2:].tolist(), [0.0, 0.0])

    def test_older_games_weigh_less(self) -> None:
        data = self.data([3.0, -1.0, -5.0, 2.0])
        settings = rapm.RapmSettings(half_life=7, penalty=4)
        players = data.players[:2].toarray()
        design = np.column_stack([np.ones(2), players])
        weights = 0.5 ** (np.array([7.0, 6.0]) / 7)  # ages at the second week's cutoff
        penalty = np.diag([0.0, *[4.0] * players.shape[1]])
        theta = np.linalg.solve(
            design.T @ (weights[:, None] * design) + penalty,
            design.T @ (weights * np.array([3.0, -1.0])),
        )
        values = rapm.ratings(data, settings, "margin")
        np.testing.assert_allclose(values[2:], players @ theta[1:], rtol=1e-4)

    def test_indicators_are_plus_home_minus_away_with_pitching_apart(self) -> None:
        lineups = pd.DataFrame(
            {"game_pk": [1, 1, 2, 2], "is_home": [True, False, True, False],
             "mlbam_id": [7, 100, 100, 7]}
        )  # fmt: skip
        matrix = rapm.indicator_matrix(self.games(), lineups).toarray()
        self.assertEqual(matrix.shape, (2, 4))  # hitters 7 and 100, pitchers 7 and 8
        np.testing.assert_array_equal(matrix[0], [1, -1, 1, -1])
        np.testing.assert_array_equal(matrix[1], [-1, 1, -1, 1])

    def data(self, margin: list[float]) -> rapm.Games:
        """Games 2 and 4 swap the sides of games 1 and 3."""
        lineups = pd.DataFrame(
            {"game_pk": np.repeat([1, 2, 3, 4], 2), "is_home": [True, False] * 4,
             "mlbam_id": [100, 101, 101, 100] * 2}
        )  # fmt: skip
        games = pd.DataFrame(
            {"game_pk": [1, 2, 3, 4], "home_sp_id": [7.0, 8.0] * 2, "away_sp_id": [8.0, 7.0] * 2}
        )
        return rapm.Games(
            players=rapm.indicator_matrix(games, lineups),
            game_ids=np.arange(1, 5),
            days=np.array(days(0, 1, 7, 8), dtype="datetime64[ns]"),
            seasons=np.full(4, 2019),
            margin=np.array(margin),
            edge=np.ones(4),
            offset=np.array([0.2, -0.1, 0.0, 0.0]),
            fitted=np.array(margin) != 0,
        )

    def test_a_week_is_rated_from_earlier_weeks_only(self) -> None:
        settings = rapm.RapmSettings(half_life=100_000, penalty=4)
        data = self.data([3.0, -1.0, -5.0, 2.0])
        values = rapm.ratings(data, settings, "margin")
        self.assertEqual(values[:2].tolist(), [0.0, 0.0])
        players = data.players[:2].toarray()
        design = np.column_stack([np.ones(2), players])
        penalty = np.diag([0.0, *[4.0] * players.shape[1]])
        theta = np.linalg.solve(design.T @ design + penalty, design.T @ np.array([3.0, -1.0]))
        np.testing.assert_allclose(values[2:], players @ theta[1:], rtol=1e-4)
        self.assertGreater(values[2], 0.5)  # the side that won both earlier games
        self.assertLess(values[3], -0.5)
        rewritten = rapm.ratings(self.data([3.0, -1.0, 9.0, -9.0]), settings, "margin")
        np.testing.assert_allclose(rewritten, values)

    def test_player_effects_are_a_penalized_logistic_over_the_offset(self) -> None:
        settings = rapm.RapmSettings(half_life=100_000, penalty=4)
        data = self.data([3.0, -1.0, -5.0, 2.0])
        values = rapm.ratings(data, settings, "effects")
        players = data.players[:2].toarray()
        design = np.column_stack([np.ones(2), players])
        ridge = np.array([0.0, *[4.0] * players.shape[1]])
        won = np.array([1.0, 0.0])
        theta = np.zeros(design.shape[1])
        for _ in range(50):
            p = expit(data.offset[:2] + design @ theta)
            hessian = design.T @ np.diag(p * (1 - p)) @ design + np.diag(ridge)
            theta += np.linalg.solve(hessian, design.T @ (won - p) - ridge * theta)
        np.testing.assert_allclose(values[2:], players @ theta[1:], rtol=1e-4)
        self.assertGreater(values[2], 0.1)


class RidgeLoading(unittest.TestCase):
    def load(self) -> rapm.Games:
        games = pd.DataFrame(
            {"game_pk": [1, 2, 3], "season": [2019, 2019, 2021], "day": days(0, 1, 700),
             "home_sp_id": 7.0, "away_sp_id": 8.0, "home_score": [5, 1, 4],
             "away_score": [2, 3, 0], "counted": [True, False, True]}
        )  # fmt: skip
        elo_games = pd.DataFrame({"game_pk": [np.nan, 1, 2, 3], "home_edge": [1.0, 1.0, 0.0, -1.0]})
        lineups = pd.DataFrame({"game_pk": [1], "is_home": [True], "mlbam_id": [100]})
        connection = mock.MagicMock()
        connection.execute.return_value.df.return_value = lineups
        with (
            mock.patch.object(player_lines, "load_games", lambda _: games),
            mock.patch.object(rating_inputs, "load_rating_games", lambda *_: elo_games),
            mock.patch.object(
                rating_inputs, "elo_and_shift", lambda _: (np.array([9.0, 0.1, 0.2, 0.3]),)
            ),
        ):
            return rapm.load_games(connection, 2019)

    def test_margin_offset_edge_and_cut_are_joined_by_game(self) -> None:
        data = self.load()
        self.assertEqual(data.game_ids.tolist(), [1, 2])  # 2021 is past the last season
        self.assertEqual(data.margin.tolist(), [3.0, -2.0])
        self.assertEqual(data.offset.tolist(), [0.1, 0.2])
        self.assertEqual(data.edge.tolist(), [1.0, 0.0])
        self.assertEqual(data.fitted.tolist(), [True, False])  # game 2 finished later

    def test_tuning_reads_nothing_after_2015(self) -> None:
        self.assertEqual(rapm.TUNING_SEASONS, (2002, 2015))
        data = rapm.Games(
            players=sparse.csr_matrix((4, 1)),
            game_ids=np.arange(4),
            days=np.array(days(0, 1, 2, 3), dtype="datetime64[ns]"),
            seasons=np.array([2002, 2015, 2016, 2021]),
            margin=np.array([1.0, -1.0, 1.0, 1.0]),
            edge=np.ones(4),
            offset=np.array([0.3, -0.2, 0.0, 0.0]),
            fitted=np.ones(4, dtype=bool),
        )
        values = np.array([0.1, 0.2, 0.0, 0.0])
        later = data.model_copy(update={"margin": np.array([1.0, -1.0, -1.0, -1.0])})
        for target in ("margin", "effects"):
            self.assertEqual(
                rapm.tuning_loss(data, values, target), rapm.tuning_loss(later, values, target)
            )


class Comparables(unittest.TestCase):
    def test_league_rates_use_each_rates_own_denominator(self) -> None:
        totals = pd.DataFrame(
            [{"pa": 100, "k": 20, "bb": 8, "ibb": 2, "hbp": 1, "hr": 4, "no_woba": 1,
              "singles": 15, "doubles": 4, "triples": 1}]
        )  # fmt: skip
        league = comps.league_rates(totals)
        self.assertAlmostEqual(league.babip[0], 20 / 64)
        self.assertAlmostEqual(league.k_rate[0], 0.2)
        shrunk = comps.rates(totals * 0, league)
        pd.testing.assert_frame_equal(shrunk, league)

    def seasons(self) -> pd.DataFrame:
        rows = []
        for player in range(6):
            for season in (2015, 2016, 2017):
                rows.append(
                    {"player_id": player, "season": season, "age": 24.0 + player, "pa": 100,
                     "woba": 0.25 + 0.02 * player + 0.001 * (season - 2015), "k_rate": 0.2,
                     "bb_rate": 0.1, "hr_rate": 0.03, "babip": 0.3}
                )  # fmt: skip
        return pd.DataFrame(rows)

    def test_pairs_finish_before_the_season_they_project(self) -> None:
        pairs = comps.comparable_pairs(self.seasons(), 2017)
        self.assertEqual(set(pairs.season), {2015})
        np.testing.assert_allclose(pairs.next_woba, 0.251 + 0.02 * pairs.player_id)

    def test_the_prior_averages_the_nearest_next_seasons(self) -> None:
        pairs = comps.comparable_pairs(self.seasons(), 2017)
        profile = pd.DataFrame(
            {"age": [24.0], "k_rate": [0.2], "bb_rate": [0.1], "hr_rate": [0.03], "babip": [0.3]}
        )
        pairs = pairs.assign(k_rate=0.2 + 1e-3 * pairs.player_id, bb_rate=0.1 + 1e-3 * pairs.player_id,
                             hr_rate=0.03 + 1e-3 * pairs.player_id, babip=0.3 + 1e-3 * pairs.player_id)  # fmt: skip
        with mock.patch.object(comps, "NEIGHBOURS", 2):
            prior = comps.comparable_prior(pairs, profile)
        self.assertAlmostEqual(prior[0], (0.251 + 0.271) / 2)

    def lines(self, *seasons: int) -> pd.DataFrame:
        counts = {"k": 0, "bb": 0, "ibb": 0, "hbp": 0, "singles": 25, "doubles": 0, "triples": 0,
                  "hr": 0, "no_woba": 0}  # fmt: skip
        return pd.DataFrame(
            [{"player_id": p, "season": s, "day": pd.Timestamp(f"{s}-06-01"), "pa": 100,
              "counted": True, **counts} for p in (1, 2) for s in seasons]
        )  # fmt: skip

    def test_the_season_after_a_missing_one_reads_the_latest_held(self) -> None:
        births = pd.Series({1: 1990.0, 2: 1990.0, 3: 1995.0})
        queries = pd.DataFrame({"key": [3], "day": [pd.Timestamp("2021-06-01")], "season": 2021})
        with mock.patch.object(comps, "season_priors", lambda *_: pd.Series({3: 0.5})):
            values = comps.prior_values(self.lines(2018, 2019), queries, births, comps.HITTER)
        self.assertAlmostEqual(values[0], 0.5 - 0.88 * 25 / 100)
        self.assertEqual(comps.previous_season(pd.Index([2018, 2019]), 2021), 2019)
        self.assertTrue(np.isnan(comps.previous_season(pd.Index([2018]), 2018)))
        seasons = comps.season_table(self.lines(2018, 2019), births)
        priors = comps.season_priors(seasons, pd.Index([1]), 2021, births)
        self.assertTrue(np.isfinite(priors[1]))

    def test_a_season_reads_nothing_from_itself_or_later(self) -> None:
        births = pd.Series({p: 1995.0 - p for p in range(7)})
        seasons = self.seasons().assign(k=20, ibb=0, no_woba=0, bb=10, hbp=0, singles=20,
                                        doubles=5, triples=1, hr=3)  # fmt: skip
        for row in seasons.index:  # distinct profiles, so the nearest neighbour can change
            seasons.loc[row, "k"] = 10 + 4 * seasons.player_id[row]
        later = seasons[seasons.season == 2017].assign(pa=600, k=300, hr=60, woba=0.9)
        newcomer = later.iloc[[0]].assign(player_id=6, age=28.0)
        changed = pd.concat([seasons[seasons.season < 2017], later, newcomer])
        players = pd.Index([0, 3, 5, 6])
        with mock.patch.object(comps, "NEIGHBOURS", 1):
            pd.testing.assert_series_equal(
                comps.season_priors(seasons, players, 2017, births),
                comps.season_priors(changed, players, 2017, births),
            )
        pd.testing.assert_series_equal(
            comps.debut_prior(seasons, 2017), comps.debut_prior(changed, 2017)
        )

    def test_thin_is_judged_on_the_last_three_years_only(self) -> None:
        lines = self.lines(2012, 2013, 2014, 2019)
        births = pd.Series({1: 1990.0, 2: 1990.0})
        queries = pd.DataFrame({"key": [1], "day": [pd.Timestamp("2019-07-01")], "season": 2019})
        with mock.patch.object(comps, "season_priors", lambda *_: pd.Series({1: 0.5})):
            values = comps.prior_values(lines, queries, births, comps.HITTER)
        self.assertNotEqual(values[0], 0.0)  # 400 career plate appearances, 100 recent

    def test_a_game_finished_later_counts_in_no_history(self) -> None:
        lines = self.lines(2018, 2019)
        lines.loc[lines.season == 2019, "counted"] = False
        births = pd.Series({1: 1990.0, 2: 1990.0})
        self.assertEqual(set(comps.season_table(lines, births).season), {2018})
        queries = pd.DataFrame({"key": [1], "day": [pd.Timestamp("2019-07-01")], "season": 2019})
        with mock.patch.object(comps, "season_priors", lambda *_: pd.Series({1: 0.5})):
            values = comps.prior_values(lines, queries, births, comps.HITTER)
        share = comps.HITTER.prior_weight / (100 + comps.HITTER.prior_weight)  # 2018 only
        self.assertAlmostEqual(values[0], share * (0.5 - 0.88 * 25 / 100))

    def test_a_full_history_takes_no_value_and_a_thin_one_is_shrunk(self) -> None:
        counts = {"k": 0, "bb": 0, "ibb": 0, "hbp": 0, "singles": 25, "doubles": 0, "triples": 0,
                  "hr": 0, "no_woba": 0}  # fmt: skip
        lines = pd.DataFrame(
            [{"player_id": p, "season": s, "day": pd.Timestamp(f"{s}-06-01"), "pa": 100,
              "counted": True, **counts} for p in (1, 2) for s in (2016, 2017, 2018)]
        )  # fmt: skip
        births = pd.Series({1: 1990.0, 2: 1990.0, 3: 1995.0})
        queries = pd.DataFrame(
            {"key": [1, 3], "day": [pd.Timestamp("2019-06-01")] * 2, "season": 2019}
        )
        with mock.patch.object(comps, "season_priors", lambda *_: pd.Series({1: 0.5, 3: 0.5})):
            values = comps.prior_values(lines, queries, births, comps.HITTER)
        self.assertEqual(values[0], 0.0)  # 300 plate appearances in three years: not thin
        league = 0.88 * 25 / 100
        self.assertAlmostEqual(values[1], 0.5 - league)  # no history: all prior


class ComparableFeatures(unittest.TestCase):
    def test_values_are_home_minus_away(self) -> None:
        games = pd.DataFrame(
            {"game_pk": [1], "day": days(0), "season": [2019], "home_sp_id": [5.0],
             "away_sp_id": [6.0]}
        )  # fmt: skip
        lineups = pd.DataFrame(
            {"game_pk": 1, "is_home": [True, True, False, False], "mlbam_id": [1, 1, 2, 2]}
        )
        values = {1: 0.03, 2: 0.01, 5: 0.02, 6: -0.01}
        with mock.patch.object(
            comps, "prior_values", lambda lines, queries, *_: queries["key"].map(values).to_numpy()
        ):
            table = comps.comps_features(games, lineups, lineups, lineups, pd.Series(dtype=float))
        self.assertAlmostEqual(table.hitters_diff.loc[1], 0.02)
        self.assertAlmostEqual(table.starters_diff.loc[1], 0.03)

    def test_neighbours_count_by_their_plate_appearances(self) -> None:
        pairs = pd.DataFrame(
            {"age": [25, 26], "k_rate": [0.2, 0.3], "bb_rate": [0.1, 0.2], "hr_rate": [0.03, 0.04],
             "babip": [0.3, 0.4], "next_woba": [0.3, 0.4], "next_pa": [300, 100]}
        )  # fmt: skip
        profile = pairs.iloc[[0]][["age", *comps.RATES]]
        self.assertAlmostEqual(comps.comparable_prior(pairs, profile)[0], 0.325)


class Catalog(unittest.TestCase):
    def test_player_tables_stop_before_the_sealed_seasons(self) -> None:
        seen: list[int] = []

        def table(connection: object, last_season: int) -> pd.DataFrame:
            seen.append(last_season)
            return pd.DataFrame()

        for suite in me.PLAYER_SUITES:
            with (
                mock.patch.dict(me.PLAYER_TABLES, {suite: table}),
                mock.patch.object(me, "with_ratings", lambda data, *_, **__: data),
                mock.patch.object(me, "out_of_sample", lambda *_: pd.DataFrame()),
            ):
                predict = me.experiment_catalog(suite)[1].predictions
                assert predict is not None
                predict(mock.MagicMock(), mock.MagicMock())
        self.assertEqual(seen, [2024] * len(me.PLAYER_SUITES))

    def test_each_suite_reads_its_own_table_and_columns(self) -> None:
        self.assertEqual(
            me.PLAYER_TABLES,
            {
                "openers": opener_elo.opener_table,
                "club_debut_compact": club_prior.club_table,
                "rapm_compact": rapm.rapm_table,
                "comps_compact": comps.comps_table,
            },
        )
        used = {
            suite: {v.name: sorted(c for g in v.inputs.values() for c in g) for v in variants}
            for suite, variants in me.PLAYER_VARIANTS.items()
        }
        self.assertEqual(
            used["openers"],
            {
                "opener neutral": ["opener_neutral"],
                "opener neutral, bulk line": ["opener_bulk"],
                "score per batter faced": ["per_batter"],
            },
        )
        self.assertEqual(
            used["club_debut_compact"],
            {
                "club debut prior": ["club_prior_diff"],
                "club debut prior and flag": ["club_prior_diff", "thin_diff"],
            },
        )
        self.assertEqual(sorted(used["rapm_compact"].values()), [["effects"], ["margin"]])
        self.assertEqual(used["comps_compact"]["comparable hitters"], ["hitters_diff"])
        self.assertEqual(used["comps_compact"]["comparable starters"], ["starters_diff"])

    def test_every_variant_names_a_column_of_its_table(self) -> None:
        columns = {
            "openers": {"opener_neutral", "opener_bulk", "per_batter"},
            "club_debut_compact": {"club_prior_diff", "thin_diff"},
            "rapm_compact": {"margin", "effects"},
            "comps_compact": {"hitters_diff", "starters_diff"},
        }
        for suite in me.PLAYER_SUITES:
            catalog = me.experiment_catalog(suite)
            self.assertEqual(len(catalog), 1 + len(me.PLAYER_VARIANTS[suite]))
            for variant in me.PLAYER_VARIANTS[suite]:
                used = {column for group in variant.inputs.values() for column in group}
                self.assertLessEqual(used, columns[suite])
                self.assertTrue(used)
                self.assertEqual(variant.replaces_elo, suite == "openers")
            self.assertEqual(me.SUITE_PROTOCOLS[suite].confirmation_last_season, 2024)


if __name__ == "__main__":
    unittest.main()
