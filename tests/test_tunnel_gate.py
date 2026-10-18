"""Tests for src/pitch_metrics/tunnel_gate.py: pair construction, per-row log loss, the date bootstrap.

An in-memory DuckDB with a handful of hand-built pitches; no warehouse file.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd

from src.pitch_metrics import tunnel_gate as tg
from tests.support import create_table


def _pitch(at_bat: int, pitch_number: int, **fields: object) -> dict[str, object]:
    """A right-hander's four-seamer to a right-handed batter, with overrides."""
    return {
        "game_pk": 1, "game_date": "2021-06-01", "game_year": 2021,
        "at_bat_number": at_bat, "pitch_number": pitch_number,
        "pitch_type": "FF", "description": "called_strike", "zone": 5,
        "release_speed": 95.0, "release_spin_rate": 2300.0, "release_extension": 6.5,
        "pfx_x": -0.6, "pfx_z": 1.4, "release_pos_x": -2.0, "release_pos_y": 54.0,
        "release_pos_z": 6.0, "plate_x": 0.0, "plate_z": 2.5, "sz_top": 3.4, "sz_bot": 1.6,
        "balls": 0, "strikes": 0, "stand": "R", "p_throws": "R",
        "vx0": 6.0, "vy0": -138.0, "vz0": -6.0, "ax": -10.0, "ay": 30.0, "az": -14.0,
        **fields,
    }  # fmt: skip


def _pairs(pitches: list[dict[str, object]]) -> pd.DataFrame:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    create_table(connection, "silver.pitches", pd.DataFrame(pitches))
    pairs = connection.execute(tg.pitch_pairs_sql()).df()
    connection.close()
    return pairs


class TestPitchPairs(unittest.TestCase):
    def setUp(self) -> None:
        self.pairs = _pairs(
            [
                _pitch(1, 1),
                _pitch(1, 2),  # an exact repeat of pitch 1
                _pitch(1, 3, pitch_type="SL", description="swinging_strike", zone=14,
                       release_speed=86.0, pfx_x=0.4, pfx_z=0.1, plate_x=0.9, plate_z=1.2,
                       ax=4.0, az=-28.0),
                _pitch(2, 1),  # a new plate appearance: no previous pitch
            ]
        )  # fmt: skip

    def test_only_pitches_with_a_previous_pitch_in_the_plate_appearance(self) -> None:
        self.assertEqual(len(self.pairs), 2)

    def test_a_repeated_pitch_has_no_separation(self) -> None:
        repeat = self.pairs.iloc[0]
        self.assertEqual(repeat["same_type"], 1)
        for column in ("release_sep", "commit_sep", "plate_sep", "late_break", "tunnel_ratio"):
            self.assertAlmostEqual(float(repeat[column]), 0.0, places=9)

    def test_the_slider_splits_late_and_is_a_whiffed_chase(self) -> None:
        slider = self.pairs.iloc[1]
        self.assertEqual(slider["prev_pitch_type"], "FF")
        self.assertAlmostEqual(float(slider["velo_change"]), -9.0, places=4)
        self.assertGreater(float(slider["plate_sep"]), float(slider["commit_sep"]))
        self.assertGreater(float(slider["late_break"]), 0.0)
        self.assertTrue(slider["is_swing"] and slider["is_whiff"] and slider["out_of_zone"])


class TestOutcomeFilters(unittest.TestCase):
    def test_every_outcome_selects_and_labels_the_pairs(self) -> None:
        pairs = _pairs([_pitch(1, 1), _pitch(1, 2, description="swinging_strike", zone=13)])
        expected_rows = {"whiff_per_swing": 1, "chase": 1, "csw": 1}
        for outcome, (row_filter, label) in tg.OUTCOMES.items():
            rows = pairs.query(row_filter)
            self.assertEqual(len(rows), expected_rows[outcome], outcome)
            self.assertEqual(rows[label].astype(int).tolist(), [1], outcome)


class TestLogLoss(unittest.TestCase):
    def test_matches_the_definition(self) -> None:
        losses = tg.binary_log_loss(np.array([1, 0]), np.array([0.8, 0.8]))
        np.testing.assert_allclose(losses, [-np.log(0.8), -np.log(0.2)])

    def test_certain_mistakes_are_clipped(self) -> None:
        self.assertTrue(np.isfinite(tg.binary_log_loss(np.array([1]), np.array([0.0]))).all())


class TestDateBlockInterval(unittest.TestCase):
    def test_a_constant_difference_has_a_degenerate_interval(self) -> None:
        dates = np.array(pd.to_datetime(["2022-06-01"] * 3 + ["2022-06-02"] * 2))
        low, high = tg.date_block_interval(np.full(5, -0.01), dates, draws=200)
        self.assertAlmostEqual(low, -0.01)
        self.assertAlmostEqual(high, -0.01)

    def test_interval_brackets_the_mean(self) -> None:
        generator = np.random.default_rng(0)
        differences = generator.normal(-0.001, 0.01, 5000)
        dates = np.repeat(np.array(pd.date_range("2022-04-01", periods=100)), 50)
        low, high = tg.date_block_interval(differences, dates, draws=300)
        self.assertLess(low, differences.mean())
        self.assertGreater(high, differences.mean())


class TestGateVerdict(unittest.TestCase):
    def _gate(self, ci_high: float) -> tg.OutcomeGate:
        comparison = tg.ModelComparison(
            base="sequence", candidate="tunnel", mean_difference=-0.0001, ci_low=-0.0002,
            ci_high=ci_high,
        )  # fmt: skip
        return tg.OutcomeGate(
            outcome="chase", training_pairs=10, holdout_pairs=10, holdout_base_rate=0.3,
            log_loss={"current": 0.6, "sequence": 0.59, "tunnel": 0.589},
            sequence_vs_current=comparison, tunnel_vs_sequence=comparison,
        )  # fmt: skip

    def test_passes_only_when_the_whole_interval_is_below_zero(self) -> None:
        self.assertTrue(tg.TunnelGateReport(outcomes=[self._gate(-0.00001)]).passes)
        self.assertFalse(tg.TunnelGateReport(outcomes=[self._gate(0.00001)]).passes)


if __name__ == "__main__":
    unittest.main()
