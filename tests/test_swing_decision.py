"""Tests for src/pitch_metrics/swing_decision (Swing Decision+ / decision quality).

Synthetic in-memory DuckDB and small frames with hand-checkable numbers — no warehouse
and no LightGBM. Covers:

* the per-pitch decision SQL: swing/take label, in-zone flag, stance mirror, bunts dropped;
* the per-game aggregation: split masking, swing/chase rates and the plus scale;
* the leakage-safe rolling SQL: manual means, first-game NULL, season reset, no duplicates;
* the batting-order-weighted lineup aggregate and its thin-lineup guard;
* the pipeline join (``data_pipeline.add_lineup_swing_decision``).
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd

from src.core.functions import SLOT_PA_WEIGHTS
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON, frozen_categories
from src.features import data_pipeline as dp
from src.pitch_metrics import swing_decision as sd
from tests.support import create_game_spine, create_table, query_int


def _pitch_row(
    description: str,
    stand: str,
    plate_x: float,
    plate_z: float,
    pitch_type: str = "FF",
    strikes: int = 1,
) -> dict[str, object]:
    return {
        "batter": 1,
        "game_pk": 1,
        "at_bat_number": 1,
        "pitch_number": 1,
        "game_date": "2021-04-01",
        "game_year": 2021,
        "delta_run_exp": 0.1,
        "description": description,
        "pitch_type": pitch_type,
        "p_throws": "R",
        "stand": stand,
        "plate_x": plate_x,
        "plate_z": plate_z,
        "sz_bot": 1.6,
        "sz_top": 3.4,
        "balls": 0,
        "strikes": strikes,
        "pfx_x": 5.0,
        "pfx_z": 10.0,
    }


# ---------------------------------------------------------------------------
# 1. Per-pitch decision SQL
# ---------------------------------------------------------------------------
class TestPitchDecisionsSql(unittest.TestCase):
    def setUp(self) -> None:
        pitches = pd.DataFrame(
            [
                _pitch_row("swinging_strike", stand="R", plate_x=0.0, plate_z=2.5),
                _pitch_row("ball", stand="L", plate_x=-1.5, plate_z=2.0, pitch_type="SL"),
                # a bunt is neither a swing nor a take decision
                _pitch_row("missed_bunt", stand="R", plate_x=0.0, plate_z=2.5),
            ]
        )
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA silver")
        create_table(self.connection, "silver.pitches", pitches)
        self.decisions = self.connection.execute(sd.pitch_decisions_sql()).df()

    def tearDown(self) -> None:
        self.connection.close()

    def test_bunt_is_excluded(self) -> None:
        self.assertEqual(len(self.decisions), 2)
        self.assertEqual(int(self.decisions["is_swing"].sum()), 1)

    def test_zone_flag_and_stance_mirror(self) -> None:
        swing = self.decisions[self.decisions["is_swing"]].iloc[0]
        take = self.decisions[~self.decisions["is_swing"]].iloc[0]
        self.assertTrue(swing["in_zone"])  # plate_x = 0, height inside 1.6-3.4
        self.assertFalse(take["in_zone"])  # |plate_x| = 1.5 > 0.83
        self.assertAlmostEqual(take["plate_x_adj"], 1.5, places=5)  # LHB -1.5 mirrors to +1.5


# ---------------------------------------------------------------------------
# 2. Per-game aggregation and the plus scale
# ---------------------------------------------------------------------------
class TestGameAggregation(unittest.TestCase):
    def test_plus_scale_centres_on_100_with_10_per_standard_deviation(self) -> None:
        scaled = sd.to_plus_scale(pd.Series([1.0, 2.0, 3.0]))
        self.assertEqual(scaled.tolist(), [90.0, 100.0, 110.0])

    def test_plus_scale_of_a_constant_is_100(self) -> None:
        self.assertEqual(sd.to_plus_scale(pd.Series([0.5, 0.5])).tolist(), [100.0, 100.0])

    def test_plus_scale_uses_the_reference_statistics(self) -> None:
        scaled = sd.to_plus_scale(pd.Series([1.0, 5.0]), reference=pd.Series([1.0, 2.0, 3.0]))
        self.assertEqual(scaled.tolist(), [90.0, 130.0])

    def test_plus_scale_is_clipped(self) -> None:
        outlier_heavy = pd.Series([0.0] * 99 + [1000.0])
        self.assertEqual(sd.to_plus_scale(outlier_heavy).max(), 160.0)

    def test_split_masking_and_rates(self) -> None:
        decisions = pd.DataFrame(
            {
                "batter_id": [1, 1, 1],
                "game_pk": [10, 10, 10],
                "game_date": pd.to_datetime(["2021-04-01"] * 3),
                "season": [2021, 2021, 2021],
                "is_swing": [True, False, True],
                "in_zone": [False, False, True],
                "strikes": [2, 0, 1],
                "pitch_type": pd.Categorical(["SL", "FF", "CH"]),
            }
        )
        values = np.array([0.3, 0.1, -0.2])
        games = sd.aggregate_game_decisions(sd.add_decision_splits(decisions, values))
        game = games.iloc[0]
        self.assertEqual(game["n_decisions"], 3)
        self.assertAlmostEqual(game["swing_rate"], round(2 / 3, 4))
        self.assertAlmostEqual(game["chase_rate"], 0.5)  # 1 swing on 2 out-of-zone pitches
        self.assertAlmostEqual(game["zswing_rate"], 1.0)
        splits = sd.add_decision_splits(decisions.copy(), values)
        self.assertEqual(splits["dv_ooz"].notna().tolist(), [True, True, False])
        self.assertEqual(splits["dv_2k"].notna().tolist(), [True, False, False])
        self.assertEqual(splits["dv_take"].notna().tolist(), [False, True, False])
        self.assertEqual(splits["dv_os"].notna().tolist(), [False, False, True])


# ---------------------------------------------------------------------------
# 3. Rolling SQL (leakage and correctness)
# ---------------------------------------------------------------------------
def _game_scores() -> pd.DataFrame:
    def game(
        game_pk: int, game_date: str, season: int, decision_quality: float
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "batter_id": 1,
            "game_pk": game_pk,
            "game_date": pd.Timestamp(game_date),
            "season": season,
        }
        for metric in sd.ROLLING_METRICS:
            row[metric] = decision_quality if metric == "decision_quality_plus" else 100.0
        return row

    rows = [
        game(100 + index, f"2021-04-0{index + 1}", 2021, value)
        for index, value in enumerate([90.0, 100.0, 110.0, 120.0])
    ]
    rows += [
        game(200 + index, f"2022-04-0{index + 1}", 2022, value)
        for index, value in enumerate([130.0, 140.0])
    ]
    return pd.DataFrame(rows)


class TestRolling(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA gold")
        create_table(self.connection, "gold.swing_decision_game", _game_scores())
        create_game_spine(self.connection, _game_scores())
        sd.build_swing_decision_rolling(self.connection)
        self.rolling = (
            self.connection.execute(
                "SELECT * FROM gold.swing_decision_rolling "
                "ORDER BY batter_id, season, game_date, game_pk"
            )
            .df()
            .reset_index(drop=True)
        )

    def tearDown(self) -> None:
        self.connection.close()

    def test_first_game_is_null(self) -> None:
        first_game = self.rolling.iloc[0]
        for suffix in ("3", "5", "10", "25", "45", "season", "career"):
            self.assertTrue(pd.isna(first_game[f"rolling_decision_quality_plus_{suffix}"]))

    def test_rolling_means_and_season_reset(self) -> None:
        last_three = self.rolling["rolling_decision_quality_plus_3"].to_numpy(dtype=float)
        season = self.rolling["rolling_decision_quality_plus_season"].to_numpy(dtype=float)
        career = self.rolling["rolling_decision_quality_plus_career"].to_numpy(dtype=float)
        self.assertAlmostEqual(last_three[2], 95.0)  # (90 + 100) / 2
        self.assertAlmostEqual(last_three[3], 100.0)  # (90 + 100 + 110) / 3
        self.assertAlmostEqual(season[3], 100.0)
        # 2022 opener: season-to-date resets, career spans (mean of 90..120 = 105)
        self.assertTrue(np.isnan(season[4]))
        self.assertAlmostEqual(career[4], 105.0)

    def test_no_duplicate_grain(self) -> None:
        duplicates = query_int(
            self.connection,
            "SELECT count(*) FROM (SELECT batter_id, game_pk FROM gold.swing_decision_rolling "
            "GROUP BY 1,2 HAVING count(*)>1)",
        )
        self.assertEqual(duplicates, 0)


# ---------------------------------------------------------------------------
# 4. Batting-order-weighted lineup aggregate
# ---------------------------------------------------------------------------
class TestLineupAggregate(unittest.TestCase):
    """Slot weighting, the thin-lineup guard and the LEFT JOIN side guarantee."""

    def _lineup_value(self, hitters_with_stats: int) -> tuple[int, float | None, dict[int, float]]:
        """Build one home lineup where slots 1..``hitters_with_stats`` have rolling values.

        Returns ``(n_hitters, lineup_decision_quality_plus_season, value by slot)``.
        """
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA gold; CREATE SCHEMA silver")
        values_by_slot = {slot: 100.0 + slot for slot in range(1, hitters_with_stats + 1)}
        metric_columns = ", ".join(f"{metric} DOUBLE" for metric in sd.LINEUP_METRICS)
        connection.execute(
            "CREATE TABLE gold.swing_decision_rolling (batter_id BIGINT, game_pk BIGINT, "
            f"game_date DATE, season SMALLINT, {metric_columns})"
        )
        for slot, value in values_by_slot.items():
            metric_values = ", ".join(str(value) for _ in sd.LINEUP_METRICS)
            connection.execute(
                "INSERT INTO gold.swing_decision_rolling "
                f"VALUES ({slot}, 1, DATE '2021-04-05', 2021, {metric_values})"
            )
        posted_lineup = pd.DataFrame(
            [
                {
                    "game_pk": 1,
                    "is_home": True,
                    "season": 2021,
                    "batting_order": slot,
                    "mlbam_id": slot,
                }
                for slot in range(1, 10)
            ]
        )
        create_table(connection, "silver.lineup_actual", posted_lineup)
        sd.build_swing_decision_lineup(connection)
        row = connection.execute(
            "SELECT n_hitters, lineup_decision_quality_plus_season "
            "FROM gold.swing_decision_lineup WHERE is_home"
        ).fetchone()
        connection.close()
        assert row is not None
        return int(row[0]), row[1], values_by_slot

    def test_weighted_mean_at_the_hitter_floor(self) -> None:
        n_hitters, lineup_value, values_by_slot = self._lineup_value(sd.MIN_LINEUP_HITTERS)
        self.assertEqual(n_hitters, sd.MIN_LINEUP_HITTERS)
        expected = sum(value * SLOT_PA_WEIGHTS[slot] for slot, value in values_by_slot.items())
        expected /= sum(SLOT_PA_WEIGHTS[slot] for slot in values_by_slot)
        assert lineup_value is not None
        self.assertAlmostEqual(lineup_value, round(expected, 1), places=1)

    def test_thin_lineup_is_nulled(self) -> None:
        n_hitters, lineup_value, _ = self._lineup_value(sd.MIN_LINEUP_HITTERS - 1)
        self.assertEqual(n_hitters, sd.MIN_LINEUP_HITTERS - 1)
        self.assertIsNone(lineup_value)

    def test_side_survives_with_no_hitter_stats(self) -> None:
        n_hitters, lineup_value, _ = self._lineup_value(0)
        self.assertEqual(n_hitters, 0)
        self.assertIsNone(lineup_value)


# ---------------------------------------------------------------------------
# 5. Pipeline join
# ---------------------------------------------------------------------------
class TestAddLineupSwingDecision(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA gold")

        def side(is_home: bool, value: float) -> dict[str, object]:
            row: dict[str, object] = {
                "game_pk": 100,
                "is_home": is_home,
                "season": 2021,
                "n_hitters": 9,
            }
            row.update({metric: value for metric in dp.LINEUP_SD_METRICS})
            return row

        create_table(
            self.connection,
            "gold.swing_decision_lineup",
            pd.DataFrame([side(True, 115.0), side(False, 95.0)]),
        )
        self.raw_games = pd.DataFrame([{"game_id": "g1", "game_pk": 100}])
        self.game_features = self.raw_games[["game_id"]].copy()

    def tearDown(self) -> None:
        self.connection.close()

    def test_home_away_and_difference(self) -> None:
        joined = dp.add_lineup_swing_decision(
            self.game_features.copy(), self.raw_games, connection=self.connection
        )
        self.assertEqual(len(joined), 1)
        game = joined.iloc[0]
        self.assertAlmostEqual(game["home_lineup_decision_quality_plus_season"], 115.0)
        self.assertAlmostEqual(game["away_lineup_decision_quality_plus_season"], 95.0)
        self.assertAlmostEqual(game["lineup_decision_quality_plus_season_diff"], 20.0)

    def test_missing_table_is_a_no_op(self) -> None:
        empty_connection = duckdb.connect(":memory:")
        try:
            joined = dp.add_lineup_swing_decision(
                self.game_features.copy(), self.raw_games, connection=empty_connection
            )
        finally:
            empty_connection.close()
        self.assertNotIn("home_lineup_decision_quality_plus_season", joined.columns)
        self.assertEqual(len(joined), 1)


# ---------------------------------------------------------------------------
# Frozen models: a later season never changes an earlier score
# ---------------------------------------------------------------------------
def _synthetic_decisions(season: int, rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    decisions = pd.DataFrame({column: rng.normal(size=rows) for column in sd.NUMERIC_FEATURES})
    decisions["pitch_type"] = rng.choice(["FF", "SL", "CH"], rows)
    decisions["p_throws"] = rng.choice(["R", "L"], rows)
    decisions["batter_id"] = rng.integers(1, 20, rows)
    decisions["game_pk"] = season * 1000 + rng.integers(0, 30, rows)
    decisions["game_date"] = pd.Timestamp(f"{season}-07-01")
    decisions["season"] = season
    decisions["target"] = rng.normal(scale=0.1, size=rows)
    decisions["is_swing"] = rng.uniform(size=rows) < 0.5
    decisions["in_zone"] = rng.uniform(size=rows) < 0.5
    return decisions


def _as_loaded(decisions: pd.DataFrame) -> pd.DataFrame:
    """The frame as :func:`sd.load_pitch_decisions` types it."""
    decisions = decisions.reset_index(drop=True)
    in_training = decisions["season"] <= GRADER_LAST_TRAINING_SEASON
    for column in sd.CATEGORICAL_FEATURES:
        decisions[column] = frozen_categories(decisions[column], in_training)
    return decisions


class TestFrozenScores(unittest.TestCase):
    def test_adding_a_later_season_leaves_earlier_scores_identical(self) -> None:
        training = _synthetic_decisions(GRADER_LAST_TRAINING_SEASON, 2400, seed=0)
        later = _synthetic_decisions(GRADER_LAST_TRAINING_SEASON + 4, 800, seed=1)
        later["target"] += 0.5  # a different run environment must not rescale history
        combined = pd.concat([later.iloc[:400], training, later.iloc[400:]])
        with patch.object(sd, "TRAINING_SAMPLE_ROWS", 1000):
            alone = sd.score_game_decisions(_as_loaded(training))
            together = sd.score_game_decisions(_as_loaded(combined))
        earlier = together[together["season"] == GRADER_LAST_TRAINING_SEASON]
        pd.testing.assert_frame_equal(
            earlier.sort_values(["batter_id", "game_pk"]).reset_index(drop=True),
            alone.sort_values(["batter_id", "game_pk"]).reset_index(drop=True),
        )


if __name__ == "__main__":
    unittest.main()
