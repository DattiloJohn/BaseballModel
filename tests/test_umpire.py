"""Tests for src/features/umpire.py and its feature wiring (pipeline, feature sets, experiments).

Synthetic frames and an in-memory DuckDB — no warehouse file. The expected-strike model
is replaced by a fixed probability where a test needs the whole umpire frame.
"""

from __future__ import annotations

import unittest
from unittest import mock

import duckdb
import numpy as np
import pandas as pd
from pydantic import ValidationError

from src.features import data_pipeline, feature_sets, umpire
from src.modeling import model_experiments as me
from src.statcast.coverage import PITCHES_FIRST_SEASON


def _at(frame: pd.DataFrame, row: int, column: str) -> float:
    return float(frame[column].to_numpy(dtype=float)[row])


def _cell(frame: pd.DataFrame, key: int, column: str) -> float:
    """The value at index label ``key`` as a float."""
    values: dict[int, float] = frame[column].astype(float).to_dict()
    return values[key]


class TestCategories(unittest.TestCase):
    def test_each_lower_edge_belongs_to_the_more_pitcher_friendly_category(self) -> None:
        scores = pd.Series([2.0, 1.5, 1.49, 0.5, 0.0, -0.5, -0.51, -1.5, -1.6, np.nan])
        self.assertEqual(
            umpire.categorize(scores).tolist(),
            [
                "most_pitcher_friendly", "most_pitcher_friendly", "pitcher_friendly",
                "pitcher_friendly", "neutral", "neutral", "hitter_friendly",
                "hitter_friendly", "most_hitter_friendly", None,
            ],
        )  # fmt: skip

    def test_settings_must_be_ordered(self) -> None:
        with self.assertRaises(ValidationError):
            umpire.UmpireSettings(pitcher_friendly_from=-1.0)
        with self.assertRaises(ValidationError):
            umpire.UmpireSettings(shadow_inner=1.1)


class TestShrinkage(unittest.TestCase):
    def test_recovers_the_between_group_variance(self) -> None:
        rng = np.random.default_rng(0)
        groups, per_group, p = 400, 2000, 0.3
        true_effects = rng.normal(0, 0.02, size=groups)
        hits = rng.binomial(per_group, p + true_effects)
        counts = pd.Series(np.full(groups, float(per_group)))
        estimate = umpire.shrinkage_from_groups(
            pd.Series(hits - per_group * p, dtype=float),
            counts,
            counts * p * (1 - p),
        )
        self.assertAlmostEqual(estimate.between_variance, 0.02**2, delta=0.00008)
        self.assertAlmostEqual(estimate.pseudo_count, p * (1 - p) / 0.02**2, delta=150)

    def test_refuses_groups_without_real_differences(self) -> None:
        counts = pd.Series([1000.0, 1000.0])
        with self.assertRaises(ValueError):
            umpire.shrinkage_from_groups(pd.Series([0.0, 0.0]), counts, counts * 0.21)


class TestLeagueAdjustment(unittest.TestCase):
    def test_uses_earlier_dates_and_the_previous_season(self) -> None:
        games = pd.DataFrame(
            {
                "season": [2016, 2016, 2017, 2017, 2017],
                "local_date": pd.to_datetime(
                    ["2016-04-01", "2016-04-02", "2017-04-01", "2017-04-01", "2017-04-02"]
                ),
                "called_strikes": [60.0, 40.0, 50.0, 70.0, 10.0],
                "expected_strikes": [50.0, 50.0, 50.0, 50.0, 10.0],
                "taken_pitches": [100.0, 100.0, 100.0, 100.0, 100.0],
            }
        )
        adjustment = umpire.league_adjustment(games, prior_pitches=100.0).tolist()
        self.assertEqual(adjustment[0], 0.0)  # first season, first day: the 0 prior
        self.assertAlmostEqual(adjustment[1], (10.0 + 0.0) / (100 + 100))  # day 1 only
        # 2017 opens on 2016's mean residual (0 / 200 pitches), same for both games that day
        self.assertEqual(adjustment[2], 0.0)
        self.assertEqual(adjustment[3], 0.0)
        # day 2 sees day 1's 20 excess strikes on 200 pitches, plus 100 prior pitches at 0
        self.assertAlmostEqual(adjustment[4], 20.0 / 300)


class TestPriorCareer(unittest.TestCase):
    def test_sums_earlier_rows_of_the_same_key_only(self) -> None:
        rows = pd.DataFrame(
            {
                "umpire_id": ["a", "b", "a", "a"],
                "start_time": pd.to_datetime(
                    ["2016-04-03", "2016-04-01", "2016-04-01", "2016-04-02"]
                ),
                "game_pk": [4, 2, 1, 3],
                "value": [1.0, 10.0, 100.0, 1000.0],
            },
            index=[10, 11, 12, 13],
        )
        prior = umpire.prior_career_totals(rows, "umpire_id", ["value"], ["start_time", "game_pk"])
        self.assertEqual(prior.loc[[12, 13, 10, 11], "value"].tolist(), [0.0, 100.0, 1100.0, 0.0])
        self.assertEqual(prior.loc[[12, 13, 10, 11], "prior_rows"].tolist(), [0, 1, 2, 0])


def _warehouse(games: int = 6) -> duckdb.DuckDBPyConnection:
    """Two umpires alternating plate games; umpire A's games call extra strikes."""
    connection = duckdb.connect()
    for schema in ("bronze", "silver"):
        connection.execute(f"CREATE SCHEMA {schema}")
    connection.execute(
        "CREATE TABLE silver.games AS SELECT range + 1 AS game_pk, 2016 AS season, "
        "DATE '2016-04-01' + CAST(range AS INTEGER) AS local_date, "
        "TIMESTAMP '2016-04-01 19:00' + to_days(CAST(range AS INTEGER)) AS game_date "
        f"FROM range({games})"
    )
    connection.execute(
        "CREATE TABLE silver.game_crosswalk AS SELECT 'R' || game_pk AS retrosheet_game_id, "
        "game_pk AS mlb_gamepk FROM silver.games"
    )
    connection.execute(
        "CREATE TABLE bronze.retro_umpires AS SELECT 'R' || game_pk AS retrosheet_game_id, "
        "'HP' AS position, CASE WHEN game_pk % 2 = 1 THEN 'A' ELSE 'B' END AS umpire_id, "
        "'Ump ' || CASE WHEN game_pk % 2 = 1 THEN 'A' ELSE 'B' END AS umpire_name FROM silver.games"
    )
    # 100 taken pitches per game; umpire A calls 40 strikes, B 30 (expected: 0.35 each)
    connection.execute("""
        CREATE TABLE silver.pitches AS
        SELECT g.game_pk, r.range AS at_bat_number, 1 AS pitch_number,
               CASE WHEN r.range < CASE WHEN g.game_pk % 2 = 1 THEN 40 ELSE 30 END
                    THEN 'called_strike' ELSE 'ball' END AS description,
               0.0 AS plate_x, 2.5 AS plate_z, 3.5 AS sz_top, 1.5 AS sz_bot,
               'R' AS stand, 'R' AS p_throws, 0 AS balls, 0 AS strikes, 100 AS pitcher
        FROM silver.games g, range(100) r""")
    return connection


class TestUmpireFrame(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = _warehouse(games=8)
        patcher = mock.patch.object(
            umpire,
            "expected_strikes",
            lambda pitches: pd.Series(0.35, index=pitches.index, dtype=float),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.connection.close)

    def test_scores_use_earlier_games_and_rank_the_umpires(self) -> None:
        games = umpire.umpire_game_frame(self.connection).set_index("game_pk")
        self.assertEqual(games.loc[[1, 2], "umpire_score"].tolist(), [0.0, 0.0])  # debuts
        self.assertEqual(games.loc[[1, 2], "umpire_category"].tolist(), ["neutral", "neutral"])
        self.assertGreater(_cell(games, 5, "umpire_score"), 0)  # A calls more strikes than B
        self.assertLess(_cell(games, 6, "umpire_score"), 0)
        self.assertEqual(games.loc[5, "prior_games"], 2)

    def test_an_out_of_sample_games_own_calls_never_change_its_score(self) -> None:
        # game 8 moves to 2022: after the frozen seasons, so the expected-strike model does
        # not learn from it (2016-2021 games are in-sample by design)
        self.connection.execute(
            "UPDATE silver.games SET season = 2022, local_date = DATE '2022-04-01', "
            "game_date = TIMESTAMP '2022-04-01 19:00' WHERE game_pk = 8"
        )
        before = umpire.umpire_game_frame(self.connection).set_index("game_pk")
        self.connection.execute(
            "UPDATE silver.pitches SET description = 'called_strike' WHERE game_pk = 8"
        )
        after = umpire.umpire_game_frame(self.connection).set_index("game_pk")
        self.assertEqual(before.loc[8, "umpire_score"], after.loc[8, "umpire_score"])
        self.assertEqual(before.loc[8, "league_adjustment"], after.loc[8, "league_adjustment"])
        self.assertNotEqual(before.loc[8, "called_strikes"], after.loc[8, "called_strikes"])

    def test_a_game_without_tracking_is_still_rated(self) -> None:
        self.connection.execute("UPDATE silver.pitches SET plate_x = NULL WHERE game_pk = 5")
        games = umpire.umpire_game_frame(self.connection).set_index("game_pk")
        self.assertTrue(np.isnan(_cell(games, 5, "taken_pitches")))
        self.assertFalse(np.isnan(_cell(games, 5, "umpire_score")))
        self.assertEqual(games.loc[5, "prior_games"], 2)
        # game 5 counts as a plate game but adds no pitches to umpire A's history
        self.assertEqual(games.loc[7, "prior_games"], 3)
        self.assertEqual(games.loc[7, "prior_taken_pitches"], 200.0)


class TestRecencyWeighting(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(5)
        rows = 30
        self.games = pd.DataFrame(
            {
                "game_pk": np.arange(rows),
                "umpire_id": [("a", "b", None)[i] for i in rng.integers(0, 3, size=rows)],
                "start_time": pd.Timestamp("2016-04-01")
                + pd.to_timedelta(np.sort(rng.uniform(0, 900, size=rows)), unit="D"),
                "adjusted_residual": rng.normal(0, 3, size=rows),
                "taken_pitches": rng.integers(80, 140, size=rows).astype(float),
            }
        )
        self.games.loc[4, "taken_pitches"] = np.nan  # an untracked game
        self.games.loc[4, "adjusted_residual"] = np.nan

    def _brute_force(self, half_life: float | None, prior: float) -> pd.Series[float]:
        days = (
            self.games["start_time"] - pd.Timestamp("2016-01-01")
        ).dt.total_seconds().to_numpy() / 86_400
        umpires = self.games["umpire_id"].to_numpy()
        residuals = self.games["adjusted_residual"].fillna(0.0).to_numpy(dtype=float)
        pitches = self.games["taken_pitches"].fillna(0.0).to_numpy(dtype=float)
        scores: dict[int, float] = {}
        for row in range(len(self.games)):
            if umpires[row] is None:
                continue
            earlier = (umpires == umpires[row]) & (days < days[row])
            age = days[row] - days[earlier]
            weight = np.ones(age.size) if half_life is None else 0.5 ** (age / half_life)
            residual = float((weight * residuals[earlier]).sum())
            weighted_pitches = float((weight * pitches[earlier]).sum())
            scores[row] = 100 * residual / (weighted_pitches + prior)
        return pd.Series(scores, dtype=float)

    def test_matches_an_explicit_weighted_sum(self) -> None:
        for half_life in (90.0, 365.0, None):
            result = umpire.recency_weighted_scores(self.games, half_life, 500.0)
            expected = self._brute_force(half_life, 500.0)
            np.testing.assert_allclose(
                result["umpire_score"].loc[expected.index].to_numpy(),
                expected.to_numpy(),
                rtol=1e-12,
            )
        self.assertTrue(result.loc[self.games.umpire_id.isna(), "umpire_score"].isna().all())

    def test_score_fit_slope_is_one_for_a_calibrated_score(self) -> None:
        games = pd.DataFrame(
            {"season": 2018, "taken_pitches": 100.0, "adjusted_residual": [-2.0, 0.0, 2.0, 4.0]}
        )
        fit = umpire.score_fit(games, pd.Series([-2.0, 0.0, 2.0, 4.0]), (2017, 2021))
        self.assertAlmostEqual(fit.slope, 1.0)
        self.assertAlmostEqual(fit.mse, 0.0)


class TestBorderPitches(unittest.TestCase):
    def test_shadow_region_boundaries(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        connection.execute(
            "CREATE TABLE silver.game_boxscore AS SELECT 1 AS game_pk, 10 AS homeSP_ID, 20 AS awaySP_ID"
        )
        connection.execute(
            "CREATE TABLE silver.games AS SELECT 1 AS game_pk, 2016 AS season, "
            "TIMESTAMP '2016-04-01 19:00' AS game_date"
        )
        half_width = umpire.SETTINGS.plate_half_width_ft + umpire.SETTINGS.ball_radius_ft
        # zone distance (fraction of half-width): heart below 0.67, shadow 0.67-1.33, chase above
        xs = [0.0, 0.66, 0.68, 1.0, 1.32, 1.34]
        connection.execute(
            "CREATE TABLE silver.pitches (game_pk INT, pitcher INT, plate_x DOUBLE, plate_z DOUBLE, "
            "sz_top DOUBLE, sz_bot DOUBLE)"
        )
        connection.executemany(
            "INSERT INTO silver.pitches VALUES (1, 10, ?, 2.5, 3.5, 1.5)",
            [(fraction * half_width,) for fraction in xs],
        )
        starts = connection.execute(umpire.starter_pitches_sql()).df().set_index("pitcher_id")
        connection.close()
        self.assertEqual(_cell(starts, 10, "pitches"), 6)
        self.assertEqual(_cell(starts, 10, "edge_pitches"), 3)
        self.assertEqual(_cell(starts, 20, "pitches"), 0)  # away starter has no pitches


class TestFeatures(unittest.TestCase):
    def test_indicators_gap_and_interaction(self) -> None:
        rows = pd.DataFrame(
            {
                "umpire_score": [2.0, -1.0, np.nan],
                "umpire_category": ["most_pitcher_friendly", "hitter_friendly", None],
            }
        )
        features = umpire.umpire_features(
            rows, pd.Series([0.45, 0.40, 0.43]), pd.Series([0.40, 0.42, 0.43])
        )
        self.assertEqual(features[list(umpire.CATEGORY_COLUMNS)].sum(axis=1).tolist(), [1, 1, 0])
        self.assertEqual(_at(features, 0, "umpire_most_pitcher_friendly"), 1.0)
        self.assertEqual(features[umpire.FLAG_COLUMN].tolist(), [1.0, 0.0, 0.0])
        self.assertAlmostEqual(_at(features, 0, umpire.EDGE_GAP_COLUMN), 0.05)
        self.assertAlmostEqual(_at(features, 0, umpire.INTERACTION_COLUMN), 0.10)
        self.assertAlmostEqual(_at(features, 1, umpire.INTERACTION_COLUMN), 0.02)
        self.assertTrue(np.isnan(_at(features, 2, umpire.INTERACTION_COLUMN)))

    def test_add_umpire_joins_without_fan_out(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA gold")
        connection.execute(
            "CREATE TABLE gold.umpire_game AS SELECT * FROM (VALUES (1, 1.0, 'pitcher_friendly'), "
            "(2, -2.0, 'most_hitter_friendly')) t(game_pk, umpire_score, umpire_category)"
        )
        connection.execute(
            "CREATE TABLE gold.starter_edge_share AS SELECT * FROM (VALUES (1, TRUE, 0.45), "
            "(1, FALSE, 0.40), (2, TRUE, 0.41), (2, FALSE, 0.44)) t(game_pk, is_home, edge_share)"
        )
        raw_games = pd.DataFrame({"game_id": [10, 20, 30], "game_pk": [1, 2, 3]})
        added = data_pipeline.add_umpire(
            pd.DataFrame({"game_id": [10, 20, 30], "game_date": ["2024-07-01"] * 3}),
            raw_games,
            connection,
        )
        connection.close()
        self.assertEqual(len(added), 3)
        self.assertNotIn("umpire_category", added.columns)
        self.assertAlmostEqual(_at(added, 0, umpire.INTERACTION_COLUMN), 1.0 * 0.05)
        self.assertAlmostEqual(_at(added, 1, umpire.EDGE_GAP_COLUMN), -0.03)
        self.assertEqual(_at(added, 1, "umpire_most_hitter_friendly"), 1.0)
        self.assertEqual(added[umpire.FLAG_COLUMN].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(float(added[list(umpire.CATEGORY_COLUMNS)].iloc[2].sum()), 0.0)

    def test_add_umpire_blanks_the_seasons_before_pitches(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA gold")
        connection.execute(
            "CREATE TABLE gold.umpire_game AS SELECT * FROM (VALUES (1, 0.0, 'neutral'), "
            "(2, 1.0, 'pitcher_friendly')) t(game_pk, umpire_score, umpire_category)"
        )
        connection.execute(
            "CREATE TABLE gold.starter_edge_share AS SELECT * FROM (VALUES (1, TRUE, 0.4264), "
            "(1, FALSE, 0.4264), (2, TRUE, 0.45), (2, FALSE, 0.40)) "
            "t(game_pk, is_home, edge_share)"
        )
        raw_games = pd.DataFrame({"game_id": [10, 20], "game_pk": [1, 2]})
        before = f"{PITCHES_FIRST_SEASON - 1}-07-01"
        added = data_pipeline.add_umpire(
            pd.DataFrame(
                {"game_id": [10, 20], "game_date": [before, f"{PITCHES_FIRST_SEASON}-07-01"]}
            ),
            raw_games,
            connection,
        )
        connection.close()
        columns = [
            *umpire.CATEGORY_COLUMNS,
            umpire.FLAG_COLUMN,
            "home_sp_edge_share",
            "away_sp_edge_share",
            umpire.SCORE_COLUMN,
            umpire.EDGE_GAP_COLUMN,
            umpire.INTERACTION_COLUMN,
        ]
        self.assertTrue(added[columns].iloc[0].isna().all())  # a no-pitch season is blank, not 0
        self.assertFalse(added[columns].iloc[1].isna().any())
        self.assertEqual(_at(added, 1, "umpire_pitcher_friendly"), 1.0)

    def test_groups_are_opt_in_and_suites_share_variants(self) -> None:
        default = feature_sets.build_feature_set("v2").columns
        self.assertFalse(any(column.startswith("umpire_") for column in default))
        with_border = feature_sets.build_feature_set("v2", umpire_groups=("border",)).columns
        self.assertEqual(
            with_border[len(default) :],
            (umpire.SCORE_COLUMN, umpire.EDGE_GAP_COLUMN, umpire.INTERACTION_COLUMN),
        )
        for suite in ("umpire_compact", "umpire_v2"):
            catalog = me.experiment_catalog(suite)
            self.assertEqual(
                [entry.spec.name for entry in catalog],
                [variant[0] for variant in me.UMPIRE_FAMILY.variants],
            )
            self.assertEqual(catalog[0].spec.parameters["umpire"], "none")


class TestDependencies(unittest.TestCase):
    def test_both_tables_record_the_finished_later_games_they_read(self) -> None:
        frame, shrinkage = pd.DataFrame(), mock.Mock(pseudo_count=1.0)
        with (
            mock.patch.object(umpire, "umpire_game_frame", return_value=frame),
            mock.patch.object(umpire, "starter_edge_frame", return_value=(frame, shrinkage, 0.5)),
            mock.patch.object(umpire, "_materialize_frame") as written,
        ):
            umpire.build_tables(mock.Mock())
        builds = [call.args[1] for call in written.call_args_list]
        self.assertEqual(
            [build.table for build in builds], [umpire.UMPIRE_TABLE, umpire.EDGE_TABLE]
        )
        for build in builds:
            self.assertIn("silver.finished_later", build.depends_on)


if __name__ == "__main__":
    unittest.main()
