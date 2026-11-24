"""Smoke and content tests for profiles, charts and the HTML pages (synthetic pitches only)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analysis.charts import sequencing as charts
from src.sequencing.features import create_pitch_transition_features
from src.sequencing.outcomes import evaluate_pitch_sequences
from src.sequencing.profiles import (
    analyze_hitter_sequence_vulnerabilities,
    analyze_pitcher_sequence_tendencies,
)
from src.sequencing.reports import write_interactive_explorer
from src.sequencing.transitions import (
    analyze_pitch_sequence_frequency,
    calculate_markov_transition_matrix,
)
from tests.sequencing_support import pitch, sequence_frame


def _season() -> pd.DataFrame:
    """Two pitchers, 400 plate appearances of FF-SL-CH-FF with some whiffs and varied locations."""
    rng = np.random.default_rng(0)
    rows: list[dict[str, object]] = []
    for at_bat in range(1, 401):
        pitcher = 10 + at_bat % 2
        kinds = ["FF", "SL", "CH", "FF"] if at_bat % 3 else ["SI", "SL", "SI", "CU"]
        for number, kind in enumerate(kinds, start=1):
            swing = rng.random() < 0.5
            rows.append(pitch(
                1 + at_bat // 100, at_bat, number, pitcher=pitcher, batter=20 + at_bat % 5,
                pitch_type=kind, release_speed=float(rng.normal(90, 4)),
                plate_x=float(rng.normal(0, 0.6)), plate_z=float(rng.normal(2.5, 0.7)),
                zone=int(rng.integers(1, 15)) if rng.random() > 0.05 else None,
                description=str(rng.choice(["swinging_strike", "foul", "ball", "called_strike"]))
                if swing else "ball",
                balls=min(number - 1, 3), strikes=0,
            ))  # fmt: skip
    return create_pitch_transition_features(sequence_frame(rows))


FRAME = _season()


class TestProfiles(unittest.TestCase):
    def test_pitcher_tables(self) -> None:
        mine = FRAME[FRAME["pitcher"] == 10]
        tables = analyze_pitcher_sequence_tendencies(mine, FRAME)
        arsenal = tables["arsenal"]
        self.assertAlmostEqual(float(arsenal["share"].sum()), 1.0)
        for key in ("usage_by_count", "usage_by_previous_pitch", "common_sequences",
                    "effective_sequences", "predictable_contexts", "unusual_transitions"):  # fmt: skip
            self.assertIn(key, tables)
        usage = tables["usage_by_count"]
        np.testing.assert_allclose(
            usage[["FF", "SI", "FC", "SL", "ST", "CU", "CH", "FS", "OTHER"]].sum(axis=1), 1.0
        )

    def test_hitter_tables_carry_sample_flags_and_league_comparison(self) -> None:
        mine = FRAME[FRAME["batter"] == 21]
        tables = analyze_hitter_sequence_vulnerabilities(mine, FRAME)
        by_class = tables["by_pitch_class"]
        self.assertIn("low_sample", by_class.columns)
        self.assertIn("whiff_per_swing_vs_league", by_class.columns)
        self.assertIn("two_pitch_combinations", tables)


class TestCharts(unittest.TestCase):
    def test_every_chart_returns_a_figure(self) -> None:
        matrix = calculate_markov_transition_matrix(FRAME, 1)
        frequency = analyze_pitch_sequence_frequency(FRAME, 3, 10)
        effects = evaluate_pitch_sequences(FRAME, 2, min_pitches=20)
        usage = analyze_pitcher_sequence_tendencies(FRAME[FRAME["pitcher"] == 10])["usage_by_count"]
        mask = FRAME["prev1_class"] == "FF"
        figures = [
            charts.plot_pitch_transition_heatmap(matrix),
            charts.plot_sequence_frequency(frequency),
            charts.plot_sequence_rate_difference(effects),
            charts.plot_usage_by_count(usage),
            charts.plot_pitch_sequence(FRAME[FRAME["at_bat_number"] == 1]),
            charts.plot_pitch_location_by_sequence(FRAME, mask, "FF"),
            charts.plot_pitch_location_comparison(FRAME, "FF", "SL"),
        ]
        for figure in figures:
            self.assertIsInstance(figure, go.Figure)
            self.assertGreater(len(figure.data), 0)

    def test_sequence_effectiveness_chart_fades_low_samples(self) -> None:
        table = pd.DataFrame({
            "sequence": ["FF>SL", "SL>FF"], "pitches": [500, 40], "csw_rate_excess_ipw": [0.03, -0.1],
            "csw_rate_se": [0.01, 0.08], "csw_rate_q": [0.001, 0.5], "low_sample": [False, True],
        })  # fmt: skip
        figure = charts.plot_sequence_effectiveness(table, "csw_rate")
        self.assertEqual(sorted(figure.data[0].marker.opacity), [charts.LOW_SAMPLE_OPACITY, 1.0])

    def test_location_density_is_a_distribution(self) -> None:
        grid = charts.location_density(FRAME)
        self.assertAlmostEqual(float(grid["share"].sum()), 1.0)

    def test_explorer_page_embeds_the_data_and_every_filter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_interactive_explorer(
                FRAME, Path(directory) / "explorer.html", max_rows=500
            )
            page = path.read_text(encoding="utf-8")
        for label in ("Season", "Pitcher", "Hitter", "Pitch type", "Count", "Game", "Result"):
            self.assertIn(label, page)
        self.assertIn("Showing a random 500", page)
        self.assertNotIn("DATA", page.split("<script>")[-1][:200])  # placeholders replaced


if __name__ == "__main__":
    unittest.main()
