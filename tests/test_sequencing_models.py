"""Model B and the Model A dataset builders on synthetic pitches (small, fast fits)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.sequencing import next_pitch_data as data
from src.sequencing import pitch_outcome as outcome
from src.sequencing.sequence_effectiveness import evaluate_sequence_effectiveness
from tests.sequencing_support import pitch, sequence_frame


def _rows(plate_appearances: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    pitches: list[dict[str, object]] = []
    for at_bat in range(1, plate_appearances + 1):
        for number, kind in enumerate(["FF", "SL", "CH", "FF"], start=1):
            whiff = kind == "SL" and rng.random() < 0.5
            description = (
                "swinging_strike"
                if whiff
                else str(rng.choice(["ball", "called_strike", "foul", "hit_into_play"]))
            )
            pitches.append(
                pitch(1 + at_bat // 100, at_bat, number, pitcher=10 + at_bat % 3, batter=20 + at_bat % 7,
                      pitch_type=kind, description=description, balls=min(number - 1, 3),
                      release_speed=float(rng.normal(90, 4)), plate_x=float(rng.normal(0, 0.6)),
                      plate_z=float(rng.normal(2.5, 0.7)), zone=int(rng.integers(1, 15)),
                      launch_speed_angle=1 if description == "foul" else None,
                      launch_speed=95.0 if description == "hit_into_play" else None,
                      estimated_woba_using_speedangle=0.3 if description == "hit_into_play" else None)
            )  # fmt: skip
    return sequence_frame(pitches)


def _outcome_columns() -> list[str]:
    return [
        name.strip() for name in outcome.COLUMNS_SQL.replace("\n", " ").split(",") if name.strip()
    ]


class TestOutcomeModels(unittest.TestCase):
    prepared: pd.DataFrame
    settings: outcome.OutcomeSettings

    @classmethod
    def setUpClass(cls) -> None:
        raw = _rows()
        cls.prepared = outcome.prepare_outcome_rows(raw[_outcome_columns()])
        cls.settings = outcome.OutcomeSettings(n_estimators=20, n_jobs=2)

    def test_every_column_the_loader_selects_exists_in_the_table(self) -> None:
        self.assertEqual(len(self.prepared), len(_rows()))

    def test_targets_and_mirroring(self) -> None:
        frame = self.prepared
        self.assertEqual(int(frame["y_swing"].sum()), int(frame["cur_swing"].sum()))
        left = frame[frame["stand"] == "L"]
        self.assertTrue(left.empty or (left["cur_plate_x_adj"] == -left["cur_plate_x"]).all())
        self.assertTrue(frame["y_called_strike"].isin([0.0, 1.0]).all())

    def test_both_feature_sets_fit_predict_and_score(self) -> None:
        test = self.prepared
        scores = {}
        for feature_set in ("pitch", "sequence"):
            models = outcome.fit_pitch_outcome_models(self.prepared, feature_set, self.settings)
            expected = outcome.predict_pitch_outcome(test, models)
            for column in ("swing_rate", "whiff_per_swing", "csw_rate"):
                self.assertTrue(expected[column].between(0, 1).all(), column)
            scores[feature_set] = outcome.score_outcome_models(test, expected)
        for values in scores.values():
            self.assertTrue(all(np.isfinite(v) for v in values.values()))
        # The sequence set sees the previous pitch, so it can only help on a planted pattern
        # (a slider is thrown second and whiffs half the time).
        self.assertLessEqual(
            scores["sequence"]["whiff_log_loss"], scores["pitch"]["whiff_log_loss"] + 0.02
        )

    def test_sequence_effectiveness_runs_on_the_outcome_matrix(self) -> None:
        models = outcome.fit_pitch_outcome_models(self.prepared, "pitch", self.settings)
        expected = outcome.predict_pitch_outcome(self.prepared, models)
        propensity = np.linspace(0.2, 0.9, len(self.prepared)).astype(np.float64)
        table = evaluate_sequence_effectiveness(
            self.prepared,
            expected,
            propensity,
            min_pitches=20,
            rates=("whiff_per_swing", "csw_rate"),
        )
        self.assertIn("SL>CH", set(table["sequence"]))
        self.assertTrue(table["csw_rate_q"].between(0, 1).all())

    def test_the_two_feature_sets_are_nested(self) -> None:
        self.assertTrue(set(outcome.PITCH_FEATURES) < set(outcome.FEATURE_SETS["sequence"]))


class TestNextPitchBuilders(unittest.TestCase):
    def test_codes_and_block_columns(self) -> None:
        frame = data._add_codes(_rows(40)[list(data.SEQUENCE_SQL_COLUMNS)])
        for block in ("situation", "sequence", "game"):
            missing = [c for c in data.FEATURE_BLOCKS[block] if c not in frame.columns]
            self.assertFalse(missing, f"{block}: {missing}")
        first = frame[frame["pitch_in_seq"] == 1]
        self.assertTrue((first["prev1_code"] == -1).all())
        shares = frame[[f"game_share_{n}" for n in data.LOWER]].dropna()
        np.testing.assert_allclose(shares.sum(axis=1), 1.0, atol=1e-6)
        self.assertEqual(list(frame["y"].unique()[:1]), [frame["y"].iloc[0]])

    def test_target_is_the_class_code_of_the_pitch_itself(self) -> None:
        frame = data._add_codes(_rows(10)[list(data.SEQUENCE_SQL_COLUMNS)])
        self.assertTrue((frame.loc[frame["cur_class"] == "SL", "y"] == 3).all())


if __name__ == "__main__":
    unittest.main()
