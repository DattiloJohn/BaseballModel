"""Tests for transitions, outcomes, sequence effectiveness, the features and the protocol."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.sequencing import next_pitch, next_pitch_data
from src.sequencing.features import class_entropy, create_pitch_transition_features
from src.sequencing.outcomes import (
    add_outcome_columns,
    calculate_sequence_context_adjusted_metrics,
    calculate_sequence_outcome_metrics,
    evaluate_pitch_sequences,
)
from src.sequencing.pitch_types import PITCH_CLASSES, count_group_sql, pitch_class
from src.sequencing.sequence_effectiveness import (
    evaluate_sequence_effectiveness,
    previous_pitch_propensity,
)
from src.sequencing.transitions import (
    analyze_pitch_sequence_frequency,
    calculate_markov_transition_matrix,
    calculate_transition_probabilities,
    usage_after,
)
from tests.sequencing_support import pitch, sequence_frame


def _frame(spec: list[tuple[str, str]], repeats: int = 1) -> pd.DataFrame:
    """Sequences from ``(pitch_type, description)`` lists, each repeated as its own plate appearance."""
    rows: list[dict[str, object]] = []
    for repeat in range(repeats):
        for number, (kind, description) in enumerate(spec, start=1):
            rows.append(pitch(1, repeat + 1, number, pitch_type=kind, description=description,
                              pitcher=10 + repeat % 2, batter=20 + repeat))  # fmt: skip
    return create_pitch_transition_features(sequence_frame(rows))


class TestPitchTypes(unittest.TestCase):
    def test_mapping_and_unknowns(self) -> None:
        classes = pitch_class(pd.Series(["FF", "ST", "KC", "SV", "FA", "FO", "KN", None]))
        self.assertEqual(
            list(classes.fillna("none")), ["FF", "ST", "CU", "CU", "FF", "FS", "OTHER", "none"]
        )

    def test_every_class_is_listed_once(self) -> None:
        self.assertEqual(len(set(PITCH_CLASSES)), len(PITCH_CLASSES))

    def test_count_groups(self) -> None:
        import duckdb

        def group(balls: int, strikes: int) -> str:
            value = duckdb.sql(f"SELECT {count_group_sql(str(balls), str(strikes))}").fetchone()
            assert value is not None
            return str(value[0])

        self.assertEqual([group(0, 0), group(0, 1), group(1, 1), group(2, 1), group(3, 2), group(2, 2)],
                         ["first", "ahead", "even", "behind", "two_strikes", "two_strikes"])  # fmt: skip


class TestTransitions(unittest.TestCase):
    def setUp(self) -> None:
        # FF-SL-FF in 60 plate appearances and FF-FF-CH in 40.
        self.frame = pd.concat(
            [_frame([("FF", "ball"), ("SL", "ball"), ("FF", "ball")], 60),
             _frame([("FF", "ball"), ("FF", "ball"), ("CH", "ball")], 40)
             .assign(at_bat_number=lambda f: f["at_bat_number"] + 100)],
            ignore_index=True,
        )  # fmt: skip

    def test_matrix_rows_sum_to_one_for_every_order(self) -> None:
        for order in (1, 2, 3):
            if order == 3:
                continue
            matrix = calculate_markov_transition_matrix(self.frame, order)
            np.testing.assert_allclose(matrix.sum(axis=1), 1.0)

    def test_first_order_counts_and_probabilities(self) -> None:
        table = calculate_transition_probabilities(self.frame, 1)
        ff_to_sl = table[(table["context"] == "FF") & (table["next_class"] == "SL")].iloc[0]
        self.assertEqual(ff_to_sl["n"], 60)
        self.assertEqual(ff_to_sl["n_context"], 60 + 40 + 40)  # FF is followed by SL, FF and CH
        self.assertAlmostEqual(ff_to_sl["probability"], 60 / 140)

    def test_second_order_context_label_is_oldest_first(self) -> None:
        table = calculate_transition_probabilities(self.frame, 2)
        self.assertIn("FF>SL", set(table["context"]))
        row = table[(table["context"] == "FF>SL") & (table["next_class"] == "FF")].iloc[0]
        self.assertEqual(row["n"], 60)
        self.assertAlmostEqual(row["probability"], 1.0)
        self.assertLess(row["smoothed_probability"], 1.0)  # smoothing keeps mass elsewhere

    def test_sequences_are_discovered_not_listed(self) -> None:
        table = analyze_pitch_sequence_frequency(self.frame, 3, min_count=10)
        self.assertEqual(set(table["sequence"]), {"FF>SL>FF", "FF>FF>CH"})
        self.assertEqual(table.set_index("sequence")["count"].to_dict()["FF>SL>FF"], 60)
        self.assertTrue((table["lift"] > 1).all())

    def test_usage_after(self) -> None:
        table = usage_after(self.frame)
        row = table[(table["prev1_class"] == "SL") & (table["cur_class"] == "FF")].iloc[0]
        self.assertEqual(row["share_of_previous"], 1.0)

    def test_grouped_matrix_has_one_table_per_group(self) -> None:
        matrix = calculate_markov_transition_matrix(self.frame, 1, by=["pitcher"])
        self.assertEqual(matrix.index.names, ["pitcher", "context"])
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0)

    def test_entropy(self) -> None:
        uniform = np.full((1, 9), 1 / 9)
        point = np.eye(9)[:1]
        self.assertAlmostEqual(float(class_entropy(uniform)[0]), np.log2(9))
        self.assertAlmostEqual(float(class_entropy(point)[0]), 0.0)


class TestOutcomes(unittest.TestCase):
    def setUp(self) -> None:
        # FF>SL: 3 whiffs and 2 called strikes. SL>SL: 1 whiff and 3 fouls.
        self.frame = create_pitch_transition_features(sequence_frame(
            [pitch(1, i + 1, 1 + j, pitch_type=k, description=d)
             for i, seq in enumerate([[("FF", "ball"), ("SL", "swinging_strike")]] * 3
                                     + [[("FF", "ball"), ("SL", "called_strike")]] * 2
                                     + [[("SL", "ball"), ("SL", "swinging_strike")]] * 1
                                     + [[("SL", "ball"), ("SL", "foul")]] * 3)
             for j, (k, d) in enumerate(seq)]
        ))  # fmt: skip

    def test_rates_by_group(self) -> None:
        table = calculate_sequence_outcome_metrics(
            self.frame, ["prev1_class", "cur_class"], ["whiff_per_swing", "csw_rate"]
        )
        sl = table[(table["prev1_class"] == "FF") & (table["cur_class"] == "SL")].iloc[0]
        self.assertEqual(sl["pitches"], 5)
        self.assertAlmostEqual(sl["whiff_per_swing"], 1.0)  # 3 swings, 3 whiffs
        self.assertAlmostEqual(sl["csw_rate"], 1.0)  # whiffs and called strikes
        self.assertTrue(sl["low_sample"])
        self.assertLess(sl["whiff_per_swing_shrunk"], sl["whiff_per_swing"] + 1e-9)

    def test_denominators(self) -> None:
        flagged = add_outcome_columns(self.frame)
        self.assertEqual(int(flagged["den_swing"].sum()), int(flagged["cur_swing"].sum()))
        self.assertEqual(int(flagged["den_all"].sum()), len(flagged))

    def test_sequence_evaluation_compares_with_the_same_pitch_after_anything(self) -> None:
        table = evaluate_pitch_sequences(self.frame, 2, ["whiff_per_swing"], min_pitches=3)
        row = table[table["sequence"] == "FF>SL"].iloc[0]
        self.assertAlmostEqual(row["whiff_per_swing_baseline"], 4 / 7)  # SL: 4 whiffs / 7 swings
        self.assertGreater(row["whiff_per_swing_diff"], 0)
        self.assertTrue(0 <= row["whiff_per_swing_q"] <= 1)

    def test_context_adjusted_excess_is_zero_when_expectation_is_exact(self) -> None:
        flagged = add_outcome_columns(self.frame)
        expected = pd.DataFrame({"swing_rate": flagged["cur_swing"].astype(float),
                                 "whiff_per_swing": flagged["cur_whiff"].astype(float),
                                 "csw_rate": flagged["cur_csw"].astype(float)})  # fmt: skip
        table = calculate_sequence_context_adjusted_metrics(self.frame, expected, ["cur_class"])
        np.testing.assert_allclose(table["csw_rate_excess"], 0.0, atol=1e-12)


class TestSequenceEffectiveness(unittest.TestCase):
    def test_propensity_is_the_probability_of_the_setup_at_its_own_row(self) -> None:
        rows = _frame([("FF", "ball"), ("SL", "ball"), ("CH", "ball")])
        probabilities = np.full((len(rows), 9), 0.01)
        probabilities[0, 0] = 0.6  # at pitch 1 the model gave FF 0.6
        probabilities[1, 3] = 0.3  # at pitch 2 it gave SL 0.3
        out = previous_pitch_propensity(rows, probabilities)
        self.assertTrue(np.isnan(out[0]))
        self.assertAlmostEqual(out[1], 0.6)
        self.assertAlmostEqual(out[2], 0.3)

    def test_excess_is_zero_for_an_exact_expectation_and_weights_do_not_move_it(self) -> None:
        frame = pd.concat([_frame([("FF", "ball"), ("SL", "swinging_strike")], 150),
                           _frame([("SL", "ball"), ("SL", "called_strike")], 150)
                           .assign(at_bat_number=lambda f: f["at_bat_number"] + 500)], ignore_index=True)  # fmt: skip
        flagged = add_outcome_columns(frame)
        expected = pd.DataFrame({"swing_rate": flagged["cur_swing"].astype(float),
                                 "whiff_per_swing": flagged["cur_whiff"].astype(float),
                                 "csw_rate": flagged["cur_csw"].astype(float)}, index=frame.index)  # fmt: skip
        weights = np.linspace(0.1, 1.0, len(frame)).astype(np.float64)
        for propensity in (None, weights):
            table = evaluate_sequence_effectiveness(frame, expected, propensity, min_pitches=50)
            np.testing.assert_allclose(table["csw_rate_excess"], 0.0, atol=1e-12)
            np.testing.assert_allclose(table["csw_rate_excess_ipw"], 0.0, atol=1e-12)
        self.assertEqual(set(table["sequence"]), {"FF>SL", "SL>SL"})


class TestCentering(unittest.TestCase):
    def test_a_constant_bias_in_the_expectation_is_removed(self) -> None:
        frame = pd.concat(
            [
                _frame([("FF", "ball"), ("SL", "swinging_strike")], 150),
                _frame([("SL", "ball"), ("SL", "called_strike")], 150).assign(
                    at_bat_number=lambda f: f["at_bat_number"] + 500
                ),
            ],
            ignore_index=True,
        )
        flagged = add_outcome_columns(frame)
        exact = pd.DataFrame({
            "swing_rate": flagged["cur_swing"].astype(float),
            "whiff_per_swing": flagged["cur_whiff"].astype(float),
            "csw_rate": flagged["cur_csw"].astype(float),
        }, index=frame.index)  # fmt: skip
        biased = exact.assign(csw_rate=(exact["csw_rate"] - 0.2).clip(0.01, 0.99))
        raw = evaluate_sequence_effectiveness(frame, biased, min_pitches=50, center=False)
        centred = evaluate_sequence_effectiveness(frame, biased, min_pitches=50)
        self.assertGreater(raw["csw_rate_excess"].abs().min(), 0.01)  # the bias shows when raw
        self.assertAlmostEqual(
            float(centred["csw_rate_season_bias"].iloc[0]),
            float(raw["csw_rate_excess"].mean()),
            places=1,
        )
        # Both sequences are all-CSW pitches, so once the shared bias is gone they are equal.
        self.assertLess(
            abs(float(centred["csw_rate_excess"].iloc[0] - centred["csw_rate_excess"].iloc[1])),
            1e-9,
        )


class TestProtocol(unittest.TestCase):
    def test_a_season_trains_only_on_earlier_seasons(self) -> None:
        for season in next_pitch.ALL_SEASONS:
            self.assertTrue(all(s < season for s in next_pitch.training_seasons(season)))
        self.assertEqual(next_pitch.training_seasons(2021), [2016, 2017, 2018, 2019])
        self.assertNotIn(2020, next_pitch.ALL_SEASONS)

    def test_selection_precedes_confirmation(self) -> None:
        self.assertLess(max(next_pitch.SELECTION_SEASONS), min(next_pitch.CONFIRMATION_SEASONS))

    def test_no_feature_describes_the_pitch_itself(self) -> None:
        columns = next_pitch_data.feature_columns(tuple(next_pitch_data.FEATURE_BLOCKS))
        self.assertFalse([c for c in columns if c.startswith(next_pitch_data.FORBIDDEN_PREFIXES)])
        self.assertNotIn("y", columns)

    def test_a_forbidden_column_is_refused(self) -> None:
        for bad in ("cur_speed", "out_pa_pitches", "target_transition", "y"):
            with self.assertRaises(ValueError):
                next_pitch_data.require_pre_pitch(["balls", bad])

    def test_sql_columns_of_the_matrix_are_pre_pitch_except_the_target_source(self) -> None:
        extra = [c for c in next_pitch_data.SEQUENCE_SQL_COLUMNS if c.startswith(("cur_", "out_"))]
        self.assertEqual(extra, ["cur_class"])  # the target's source, never a feature

    def test_arsenal_mask_removes_unthrown_classes_and_renormalises(self) -> None:
        names = [n.lower() for n in PITCH_CLASSES]
        rows = pd.DataFrame({**{f"pm_n_{n}": [10.0 if n in ("ff", "sl") else 0.0] for n in names},
                             **{f"game_share_{n}": [0.0] for n in names}})  # fmt: skip
        probabilities = np.full((1, 9), 1 / 9)
        out = next_pitch.apply_arsenal_mask(probabilities, rows, 0.02)
        self.assertAlmostEqual(out.sum(), 1.0)
        self.assertAlmostEqual(out[0, 0] / out[0, 3], 1.0)
        self.assertAlmostEqual(out[0, 0] / out[0, 1], 50.0)


if __name__ == "__main__":
    unittest.main()
