"""The sealed cutoff, the selection-only gate and the placebo of the experiment runner."""

from __future__ import annotations

import unittest
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

from src.modeling import model_experiments as me
from src.modeling.calibration_metrics import calibration_summary
from src.modeling.run_models import ProbabilityModel

SEASONS = range(2015, 2027)
GAMES_PER_SEASON = 60


def experiment_data() -> me.ExperimentData:
    """June games of 2015-2026 with one informative input."""
    rng = np.random.default_rng(7)
    seasons = np.repeat(list(SEASONS), GAMES_PER_SEASON)
    signal = rng.standard_normal(len(seasons))
    labels = (rng.uniform(size=len(seasons)) < 1 / (1 + np.exp(-signal))).astype(int)
    dates = [pd.Timestamp(year=s, month=6, day=1 + i % 28) for i, s in enumerate(seasons)]
    return me.ExperimentData(
        pd.DataFrame({"signal": signal, me.SEASON_HELPER: seasons}),
        pd.Series(labels),
        pd.Series(seasons),
        pd.Series(dates),
        pd.Series(np.arange(len(seasons))),
    )


class RunSuite(unittest.TestCase):
    """``run_suite`` on synthetic data, recording what each model was given."""

    def run_suite(self, **options: Any) -> tuple[list[me.ExperimentResult], list[pd.DataFrame]]:
        seen: list[pd.DataFrame] = []
        plain = me.compact_builder(me.logistic_model(0.01))

        def recording(
            x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
        ) -> ProbabilityModel:
            seen.append(pd.concat([x_fit, x_cal]))
            return plain(x_fit, y_fit, x_cal, y_cal)

        spec = me.ExperimentSpec(name="base", suite="offset", description="", parameters={})
        with (
            mock.patch.object(
                me, "experiment_catalog", return_value=[me.CatalogEntry(spec, recording)]
            ),
            mock.patch.object(me, "compact_data", return_value=experiment_data()),
        ):
            return me.run_suite(mock.MagicMock(), "offset", **options), seen

    def test_a_sealed_suite_never_predicts_2025_or_later(self) -> None:
        results, seen = self.run_suite()
        self.assertEqual(max(frame[me.SEASON_HELPER].max() for frame in seen), 2023)
        self.assertEqual(results[0].periods["confirmation"].games, 3 * GAMES_PER_SEASON)

    def test_the_selection_gate_stops_at_2021_and_cannot_adopt(self) -> None:
        results, seen = self.run_suite(selection_only=True)
        self.assertEqual(max(frame[me.SEASON_HELPER].max() for frame in seen), 2020)
        self.assertEqual(list(results[0].periods), ["selection"])
        self.assertFalse(results[0].adopted)

    def test_the_placebo_reaches_only_its_own_model(self) -> None:
        results, seen = self.run_suite(placebo=True)
        self.assertEqual([r.spec.name for r in results], ["base", me.PLACEBO_NAME])
        with_noise = [me.PLACEBO_COLUMN in frame.columns for frame in seen]
        self.assertEqual(with_noise, sorted(with_noise))  # baseline folds first, then placebo
        self.assertEqual(sum(with_noise), len(with_noise) // 2)
        self.assertNotEqual(results[1].periods["selection"].brier_difference, 0.0)

    def test_the_placebo_is_kept_when_only_names_other_experiments(self) -> None:
        results, _ = self.run_suite(only=["base"], placebo=True)
        self.assertEqual([r.spec.name for r in results], ["base", me.PLACEBO_NAME])


class Placebo(unittest.TestCase):
    def test_the_noise_is_reproducible_and_leaves_the_data_alone(self) -> None:
        data = experiment_data()
        first, second = me.with_placebo(data), me.with_placebo(data)
        pd.testing.assert_frame_equal(first.features, second.features)
        self.assertNotIn(me.PLACEBO_COLUMN, data.features.columns)

    def test_a_game_keeps_its_noise_in_either_gate_and_any_order(self) -> None:
        data = experiment_data()
        noise = pd.Series(
            me.with_placebo(data).features[me.PLACEBO_COLUMN].to_numpy(),
            index=data.game_ids.to_numpy(),
        )
        for cut in (me.data_through(data, 2021), me.data_through(data, 2024)):
            reversed_rows = me.ExperimentData._make(part.iloc[::-1] for part in cut)
            values = me.with_placebo(reversed_rows).features[me.PLACEBO_COLUMN].to_numpy()
            np.testing.assert_array_equal(values, noise.loc[reversed_rows.game_ids.to_numpy()])

    def test_the_noise_looks_standard_normal(self) -> None:
        ids = pd.Series(np.arange(400_000, 420_000))
        data = me.ExperimentData(pd.DataFrame(index=ids.index), ids, ids, ids, ids)
        noise = me.with_placebo(data).features[me.PLACEBO_COLUMN]
        self.assertAlmostEqual(float(noise.mean()), 0.0, delta=0.03)
        self.assertAlmostEqual(float(noise.std()), 1.0, delta=0.03)
        self.assertEqual(noise.nunique(), len(ids))


class ConstantProbabilities(unittest.TestCase):
    def test_a_constant_model_has_one_bin_and_no_resolution(self) -> None:
        labels = pd.Series([0, 1, 1, 1])
        parts = calibration_summary(labels, pd.Series([0.5] * 4)).iloc[0]
        self.assertEqual((parts["n_bins_used"], parts["resolution"]), (1, 0.0))
        self.assertAlmostEqual(parts["reliability"], 0.0625)


RECORDED_BEFORE_THE_SEAL = frozenset(
    {
        "compact", "v2", "market", "weather_compact", "weather_v2", "umpire_compact",
        "umpire_v2", "player_v2", "bullpen_compact", "bullpen_v2", "swing_compact", "swing_v2",
        "platoon_compact", "platoon_v2", "platoon_fix_compact", "platoon_fix_v2",
        "defense_compact", "defense_v2",
    }
)  # fmt: skip
"""Suites that ran before 2026-12-12 and keep the protocol they were recorded with."""


class Protocols(unittest.TestCase):
    def test_every_later_suite_is_sealed(self) -> None:
        for suite, protocol in me.SUITE_PROTOCOLS.items():
            if suite not in RECORDED_BEFORE_THE_SEAL:
                self.assertLessEqual(
                    protocol.confirmation_last_season, me.SEALED_LAST_SEASON, suite
                )

    def test_the_sealed_protocols_score_nothing_after_2024(self) -> None:
        seasons = pd.Series(list(SEASONS))
        for protocol in (me.SEALED_PROTOCOL, me.SEALED_ELO_ANCHORED_PROTOCOL):
            scored = seasons[protocol.period_of(seasons) != ""]
            self.assertEqual((scored.min(), scored.max()), (2017, 2024))


if __name__ == "__main__":
    unittest.main()
