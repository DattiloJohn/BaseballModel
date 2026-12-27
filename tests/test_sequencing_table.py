"""Tests for src/sequencing/sequence_table.py: lags, sequence boundaries, running counts, leakage."""

from __future__ import annotations

import unittest

import pandas as pd

from src.sequencing.sequence_table import SequenceReport, gate_rules
from tests.sequencing_support import pitch, sequence_frame

PRE_PITCH_FORBIDDEN = ("cur_", "out_")


def _plate_appearance() -> list[dict[str, object]]:
    return [
        pitch(1, 1, 1, pitch_type="FF", description="called_strike"),
        pitch(1, 1, 2, pitch_type="SL", description="swinging_strike", balls=0, strikes=1,
              release_speed=86.0),
        pitch(1, 1, 3, pitch_type="CH", description="ball", balls=0, strikes=2, release_speed=84.0),
        pitch(1, 1, 4, pitch_type="FF", description="hit_into_play", balls=1, strikes=2,
              events="field_out", launch_speed=101.0, launch_speed_angle=6),
    ]  # fmt: skip


class TestLags(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = sequence_frame(_plate_appearance()).set_index("pitch_number")

    def test_first_pitch_has_no_history(self) -> None:
        first = self.rows.loc[1]
        self.assertTrue(pd.isna(first["prev1_class"]))
        self.assertEqual(first["seq_pitches"], 0)
        self.assertEqual(first["seq_so_far"], "")

    def test_previous_pitches_in_order(self) -> None:
        last = self.rows.loc[4]
        self.assertEqual([last[f"prev{n}_class"] for n in (1, 2, 3)], ["CH", "SL", "FF"])
        self.assertTrue(pd.isna(last["prev4_class"]))
        self.assertEqual(last["seq_so_far"], "FF-SL-CH")

    def test_previous_results_speed_and_location(self) -> None:
        third = self.rows.loc[3]
        self.assertEqual(third["prev1_result"], "whiff")
        self.assertEqual(third["prev2_result"], "called_strike")
        self.assertEqual(third["prev1_speed"], 86.0)
        self.assertAlmostEqual(float(third["prev1_plate_x"]), 0.1)

    def test_running_family_counts_exclude_the_pitch_itself(self) -> None:
        last = self.rows.loc[4]
        self.assertEqual(
            (last["seq_fastball"], last["seq_breaking"], last["seq_offspeed"]), (1, 1, 1)
        )
        self.assertEqual(last["seq_distinct"], 3)
        self.assertEqual(self.rows.loc[2]["seq_fastball"], 1)

    def test_pa_length_is_an_outcome_column(self) -> None:
        self.assertTrue((self.rows["out_pa_pitches"] == 4).all())

    def test_current_pitch_flags(self) -> None:
        self.assertEqual(self.rows.loc[2]["cur_whiff"], 1)
        self.assertEqual(self.rows.loc[2]["cur_swing"], 1)
        self.assertEqual(self.rows.loc[1]["cur_called_strike"], 1)
        self.assertEqual(self.rows.loc[3]["cur_swing"], 0)
        self.assertEqual(self.rows.loc[4]["cur_result"], "in_play")
        self.assertEqual(self.rows.loc[4]["cur_barrel"], 1)
        self.assertEqual(self.rows.loc[4]["cur_hard_hit"], 1)


class TestBoundaries(unittest.TestCase):
    def test_a_relief_change_starts_a_new_sequence(self) -> None:
        rows = sequence_frame(
            [pitch(1, 1, 1), pitch(1, 1, 2), pitch(1, 1, 3, pitcher=11, pitch_type="SL")]
        ).set_index("pitch_number")
        self.assertEqual(rows.loc[3]["pitch_in_seq"], 1)
        self.assertTrue(pd.isna(rows.loc[3]["prev1_class"]))
        self.assertEqual(rows.loc[2]["prev1_class"], "FF")

    def test_a_new_plate_appearance_resets_the_sequence_not_the_game_count(self) -> None:
        rows = sequence_frame([pitch(1, 1, 1), pitch(1, 1, 2), pitch(1, 2, 1, batter=21)])
        last = rows.iloc[-1]
        self.assertEqual(last["pitch_in_seq"], 1)
        self.assertEqual(last["game_pitches"], 2)
        self.assertEqual(last["game_ff"], 2)

    def test_pitch_clock_violations_are_not_pitches(self) -> None:
        rows = sequence_frame(
            [pitch(1, 1, 1), pitch(1, 1, 2, pitch_type=None, description="automatic_ball"),
             pitch(1, 1, 3, pitch_type="SL")]
        )  # fmt: skip
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows.iloc[-1]["prev1_class"], "FF")

    def test_unknown_pitch_type_keeps_its_slot(self) -> None:
        rows = sequence_frame(
            [pitch(1, 1, 1), pitch(1, 1, 2, pitch_type=None), pitch(1, 1, 3)]
        ).set_index("pitch_number")
        self.assertTrue(pd.isna(rows.loc[2]["cur_class"]))
        self.assertTrue(pd.isna(rows.loc[3]["prev1_class"]))
        self.assertEqual(rows.loc[3]["prev2_class"], "FF")

    def test_games_are_ordered_by_first_pitch(self) -> None:
        rows = sequence_frame(
            [pitch(2, 1, 1), pitch(1, 1, 1)],
            games={1: "2024-04-02 19:05:00", 2: "2024-04-01 19:05:00"},
        )
        self.assertEqual(list(rows["game_pk"]), [2, 1])

    def test_pitch_classes(self) -> None:
        rows = sequence_frame(
            [
                pitch(1, n, 1, pitch_type=code)
                for n, code in enumerate(["ST", "KC", "FA", "EP", "SV"], 1)
            ]
        )
        self.assertEqual(list(rows["cur_class"]), ["ST", "CU", "FF", "OTHER", "CU"])


class TestNoLeakage(unittest.TestCase):
    """Changing a pitch changes nothing that is known before it, and only later pitches' lags."""

    def test_mutating_a_pitch_leaves_its_own_pre_pitch_columns_alone(self) -> None:
        base = _plate_appearance()
        changed = _plate_appearance()
        changed[2] = pitch(1, 1, 3, pitch_type="SI", description="foul", balls=0, strikes=2,
                           release_speed=70.0, plate_x=-1.5, plate_z=0.5, zone=14)  # fmt: skip
        before = sequence_frame(base).set_index("pitch_number")
        after = sequence_frame(changed).set_index("pitch_number")
        known = [c for c in before.columns if not c.startswith(PRE_PITCH_FORBIDDEN)]
        for number in (1, 2, 3):
            pd.testing.assert_series_equal(
                before[known].iloc[number - 1].astype(object),
                after[known].iloc[number - 1].astype(object),
            )
        self.assertNotEqual(before.loc[4]["prev1_class"], after.loc[4]["prev1_class"])
        self.assertNotEqual(before.loc[3]["cur_class"], after.loc[3]["cur_class"])


class TestGates(unittest.TestCase):
    def report(self, rows: int, source_rows: int) -> SequenceReport:
        return SequenceReport(
            rows=rows, source_rows=source_rows, duplicate_grain=0, first_pitch_with_history=0,
            later_pitch_without_count=0, unmapped_results=0, swing_rate=0.47,
            whiff_per_swing=0.25, chase_rate=0.29, four_seam_share=0.33,
        )  # fmt: skip

    def failed(self, rows: int, source_rows: int) -> list[str]:
        rules = gate_rules(self.report(rows, source_rows))
        return [rule.check_name for rule in rules if not rule.passed]

    def test_more_seasons_never_fail_the_size_gate_but_lost_or_repeated_rows_do(self) -> None:
        self.assertEqual(self.failed(7_424_728, 7_448_687), [])  # 2016-2026, measured 2026-12-26
        self.assertEqual(self.failed(14_849_456, 14_897_374), [])  # twice the seasons
        self.assertEqual(self.failed(6_700_000, 7_448_687), ["share_of_source"])  # a season lost
        self.assertEqual(self.failed(7_500_000, 7_448_687), ["share_of_source"])  # repeated rows
        self.assertEqual(self.failed(0, 0), ["share_of_source"])


if __name__ == "__main__":
    unittest.main()
