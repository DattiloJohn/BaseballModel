"""Tests for src/players/platoon_corrected.py and its replacement experiment suites.

Each group's value for a hand-made game (as-of hand, shrunk-split offset, split rates), the
unknown-hand fallbacks, the gates, and the experiment wiring that swaps the corrected columns in
place of the model's own. Small tables in an in-memory DuckDB; no warehouse file.
"""

from __future__ import annotations

import unittest
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.core.functions import LEAGUE_WOBA_PRIOR, SLOT_PA_WEIGHTS
from src.features import feature_sets
from src.modeling import elo_model
from src.modeling import model_experiments as me
from src.players import platoon_corrected as pc
from src.players.platoon_splits import PLAYER_TABLE
from src.warehouse.warehouse_meta import DataQualityError
from tests.support import create_table

HOME_SP, AWAY_SP = 900, 901
HOME_HITTERS = list(range(1, 10))
AWAY_HITTERS = list(range(11, 20))


def number(value: Any) -> float:
    """A scalar from a frame cell, as a float."""
    return float(value)


def warehouse(
    home_sp_hand: str | None = "R",
    away_sp_hand: str | None = "L",
    hitter_hand: str | None = "L",
    stats_missing: tuple[int, ...] = (),
) -> duckdb.DuckDBPyConnection:
    """One 2022 game: every hitter has the same splits; the starters have the given hands.

    Hitters: level wOBA .320 (woba_vs_L_eb .300, woba_vs_R_eb .330), career shares 30% same /
    70% opposite, shrunk split .040, level_eb .310 with split rates .338 / .282. Starters:
    level .300, shares 40% same / 60% opposite, split .020, rates .312 / .288.
    """
    connection = duckdb.connect(":memory:")
    for schema in ("silver", "gold", "meta"):
        connection.execute(f"CREATE SCHEMA {schema}")
    lineup = pd.DataFrame(
        {
            "game_pk": 1,
            "is_home": [True] * 9 + [False] * 9,
            "batting_order": list(range(1, 10)) * 2,
            "mlbam_id": HOME_HITTERS + AWAY_HITTERS,
        }
    )
    create_table(connection, "silver.lineup_actual", lineup)
    create_table(
        connection,
        "gold.pitcher_game_stats",
        pd.DataFrame(
            {
                "game_pk": 1,
                "season": 2022,
                "is_home": [True, False],
                "mlbam_id": [HOME_SP, AWAY_SP],
                "xwoba_allowed_eb": [0.300, 0.300],
            }
        ),
    )
    batters = lineup[~lineup["mlbam_id"].isin(stats_missing)]
    create_table(
        connection,
        "gold.batter_game_stats",
        pd.DataFrame(
            {
                "game_pk": 1,
                "mlbam_id": batters["mlbam_id"].to_numpy(),
                "woba_eb": 0.320,
                "woba_vs_L_eb": 0.300,
                "woba_vs_R_eb": 0.330,
            }
        ),
    )
    hitters = pd.DataFrame(
        {
            "game_pk": 1,
            "player_id": lineup["mlbam_id"],
            "role": "batter",
            "is_home": lineup["is_home"],
            "hand": hitter_hand,
            "pa_same": 300.0,
            "pa_opp": 700.0,
            "split_eb": 0.040,
            "level_eb": 0.310,
            "xwoba_opp_eb": 0.338,
            "xwoba_same_eb": 0.282,
        }
    )
    starters = pd.DataFrame(
        {
            "game_pk": 1,
            "player_id": [HOME_SP, AWAY_SP],
            "role": "pitcher",
            "is_home": [True, False],
            "hand": [home_sp_hand, away_sp_hand],
            "pa_same": 400.0,
            "pa_opp": 600.0,
            "split_eb": 0.020,
            "level_eb": 0.300,
            "xwoba_opp_eb": 0.312,
            "xwoba_same_eb": 0.288,
        }
    )
    create_table(connection, PLAYER_TABLE, pd.concat([hitters, starters], ignore_index=True))
    return connection


def table(connection: duckdb.DuckDBPyConnection) -> pd.Series[Any]:
    """The one game's row of :data:`pc.TABLE`, built from :func:`pc.table_sql`."""
    return connection.execute(pc.table_sql()).df().iloc[0]


def column(group: pc.CorrectionGroup, target: str) -> str:
    return pc.corrected_column(group, target)


class TestLineupGroups(unittest.TestCase):
    def test_left_handed_nine_against_a_left_and_a_right_hander(self) -> None:
        # home hitters face the away starter (L): same hand; away hitters face R: opposite
        connection = warehouse()
        try:
            row = table(connection)
        finally:
            connection.close()
        home, away = "home_lineup_woba_vs_sp", "away_lineup_woba_vs_sp"
        self.assertAlmostEqual(number(row[column("hand", home)]), 0.300)
        self.assertAlmostEqual(number(row[column("hand", away)]), 0.330)
        self.assertAlmostEqual(number(row[column("hand", "net_matchup_woba")]), -0.030)
        # level .320 - 0.7 * .040 (same) and + 0.3 * .040 (opposite)
        self.assertAlmostEqual(number(row[column("offset_lineup", home)]), 0.292)
        self.assertAlmostEqual(number(row[column("offset_lineup", away)]), 0.332)
        self.assertAlmostEqual(number(row[column("offset_lineup", "net_matchup_woba")]), -0.040)
        self.assertAlmostEqual(number(row[column("rates_lineup", home)]), 0.282)
        self.assertAlmostEqual(number(row[column("rates_lineup", away)]), 0.338)

    def test_a_switch_hitter_has_the_advantage_only_against_a_right_hander(self) -> None:
        connection = warehouse(hitter_hand="S")
        try:
            row = table(connection)
        finally:
            connection.close()
        # home nine face the left-hander: a switch hitter's "same"
        self.assertAlmostEqual(
            number(row[column("offset_lineup", "home_lineup_woba_vs_sp")]), 0.292
        )
        self.assertAlmostEqual(
            number(row[column("offset_lineup", "away_lineup_woba_vs_sp")]), 0.332
        )
        self.assertAlmostEqual(number(row[column("rates_lineup", "home_lineup_woba_vs_sp")]), 0.282)

    def test_unknown_hands_fall_back_to_the_level(self) -> None:
        connection = warehouse(home_sp_hand=None, away_sp_hand=None)
        try:
            row = table(connection)
        finally:
            connection.close()
        for side in ("home", "away"):
            target = f"{side}_lineup_woba_vs_sp"
            self.assertAlmostEqual(number(row[column("hand", target)]), 0.320)
            self.assertAlmostEqual(number(row[column("offset_lineup", target)]), 0.320)
            self.assertAlmostEqual(number(row[column("rates_lineup", target)]), 0.310)
        connection = warehouse(hitter_hand=None)
        try:
            row = table(connection)
        finally:
            connection.close()
        self.assertAlmostEqual(
            number(row[column("offset_lineup", "home_lineup_woba_vs_sp")]), 0.320
        )
        self.assertAlmostEqual(
            number(row[column("rates_lineup", "home_lineup_woba_vs_sp")]), LEAGUE_WOBA_PRIOR
        )

    def test_a_hitter_without_stats_takes_the_league_prior_slot_weighted(self) -> None:
        connection = warehouse(stats_missing=(1,))  # the home leadoff hitter
        try:
            row = table(connection)
        finally:
            connection.close()
        weights = pd.Series(SLOT_PA_WEIGHTS)
        lead = weights[1] / weights.sum()
        expected_hand = round(lead * LEAGUE_WOBA_PRIOR + (1 - lead) * 0.300, 4)
        expected_offset = round(lead * (LEAGUE_WOBA_PRIOR - 0.028) + (1 - lead) * 0.292, 4)
        self.assertAlmostEqual(number(row[column("hand", "home_lineup_woba_vs_sp")]), expected_hand)
        self.assertAlmostEqual(
            number(row[column("offset_lineup", "home_lineup_woba_vs_sp")]), expected_offset
        )


class TestStarterGroups(unittest.TestCase):
    def test_a_right_hander_is_opposite_to_left_handed_hitters(self) -> None:
        connection = warehouse()  # home starter R, away starter L
        try:
            row = table(connection)
        finally:
            connection.close()
        # R: vs L = .300 + 0.4 * .020, vs R = .300 - 0.6 * .020; L the other way round
        expected = {
            "home_SP_xwoba_allowed_vs_L": (0.308, 0.312),
            "home_SP_xwoba_allowed_vs_R": (0.288, 0.288),
            "away_SP_xwoba_allowed_vs_L": (0.288, 0.288),
            "away_SP_xwoba_allowed_vs_R": (0.308, 0.312),
            "SP_xwoba_allowed_vs_L_diff": (0.020, 0.024),
            "SP_xwoba_allowed_vs_R_diff": (-0.020, -0.024),
        }
        for target, (offset, rate) in expected.items():
            self.assertAlmostEqual(number(row[column("offset_starter", target)]), offset)
            self.assertAlmostEqual(number(row[column("rates_starter", target)]), rate)

    def test_an_unknown_hand_gives_the_level_or_null(self) -> None:
        connection = warehouse(home_sp_hand=None)
        try:
            row = table(connection)
        finally:
            connection.close()
        for side in ("L", "R"):
            target = f"home_SP_xwoba_allowed_vs_{side}"
            self.assertAlmostEqual(number(row[column("offset_starter", target)]), 0.300)
            self.assertTrue(pd.isna(row[column("rates_starter", target)]))
            self.assertTrue(
                pd.isna(row[column("rates_starter", f"SP_xwoba_allowed_vs_{side}_diff")])
            )


class TestGates(unittest.TestCase):
    def test_a_clean_build_passes_and_planted_faults_are_counted(self) -> None:
        connection = warehouse()
        try:
            pc.build_table(connection)
            clean = pc.quality_report(connection)
            for check in pc.QUALITY_ZERO_CHECKS:
                self.assertEqual(getattr(clean, check), 0, check)
            connection.execute(f"INSERT INTO {pc.TABLE} SELECT * FROM {pc.TABLE}")
            target = column("offset_lineup", "home_lineup_woba_vs_sp")
            connection.execute(f"UPDATE {pc.TABLE} SET {target} = 0.9")
            found = pc.quality_report(connection)
        finally:
            connection.close()
        self.assertEqual(found.duplicate_games, 1)
        self.assertEqual(found.lineup_out_of_range, 2)
        with self.assertRaisesRegex(DataQualityError, "duplicate_games = 1"):
            pc.enforce(duckdb.connect(":memory:"), found, persist=False)


class TestExperimentWiring(unittest.TestCase):
    def test_every_replacement_targets_a_column_the_model_reads(self) -> None:
        v2 = me.PLATOON_FIX_V2_FAMILY
        self.assertEqual(sorted(v2.columns), sorted(pc.MODEL_COLUMNS))
        self.assertTrue(set(v2.replaces.values()) <= set(feature_sets.LINEUP_BASE_COLUMNS))
        compact = me.PLATOON_FIX_COMPACT_FAMILY
        self.assertEqual(set(compact.replaces.values()), {"net_matchup_woba"})
        self.assertIn("net_matchup_woba", elo_model.COMPACT_FEATURES)
        self.assertIn(me.PLATOON_FIX_TABLE, me.FAMILY_TABLES)

    def test_no_default_feature_set_reads_the_corrected_columns(self) -> None:
        defaults = (
            feature_sets.build_feature_set("v1").columns,
            feature_sets.build_feature_set("v2", feature_sets.LINEUP_BASE_COLUMNS).columns,
            elo_model.COMPACT_FEATURES,
        )
        for default in defaults:
            self.assertFalse(set(default) & set(pc.MODEL_COLUMNS))

    def test_a_variant_swaps_values_and_keeps_the_layout(self) -> None:
        family = me.PLATOON_FIX_V2_FAMILY
        targets = list(pc.LINEUP_TARGETS + pc.STARTER_TARGETS)
        base = pd.DataFrame({"x": [1.0, 2.0], **{t: [0.0, 0.0] for t in targets}})
        extra = pd.DataFrame(
            {c: [float(i), float(i)] for i, c in enumerate(family.columns, start=1)}
        )
        frame = pd.concat([base, extra], axis=1)
        labels = pd.Series([0, 1])
        seen: dict[str, pd.DataFrame] = {}

        class Recorder:
            def predict_proba(self, features: pd.DataFrame) -> np.ndarray[Any, Any]:
                seen["predict"] = features
                return np.full((len(features), 2), 0.5)

        def builder(x_fit: pd.DataFrame, y_fit: Any, x_cal: pd.DataFrame, y_cal: Any) -> Recorder:
            seen["fit"] = x_fit
            return Recorder()

        for name, _, groups in family.variants:
            model = me.feature_group_builder(builder, family, groups)(frame, labels, frame, labels)
            model.predict_proba(frame)
            for stage in ("fit", "predict"):
                features = seen[stage]
                self.assertEqual(list(features.columns), list(base.columns), name)
                swapped = {
                    family.replaces[c]: number(frame[c].iloc[0])
                    for g in groups
                    for c in family.group_columns[g]
                }
                for target in targets:
                    self.assertEqual(
                        number(features[target].iloc[0]), swapped.get(target, 0.0), name
                    )

    def test_suites_have_the_baseline_first(self) -> None:
        suites: tuple[me.Suite, ...] = ("platoon_fix_compact", "platoon_fix_v2")
        for suite in suites:
            catalog = me.experiment_catalog(suite)
            self.assertEqual(catalog[0].spec.parameters["platoon_fix"], "none")
            self.assertIn("baseline", catalog[0].spec.description)
            expected = me.ELO_ANCHORED_PROTOCOL if suite.endswith("_compact") else me.PROTOCOL
            self.assertEqual(me.SUITE_PROTOCOLS[suite], expected)
        names = [entry.spec.name for entry in me.experiment_catalog("platoon_fix_v2")]
        self.assertEqual(len(names), 5)
        self.assertEqual(len(me.experiment_catalog("platoon_fix_compact")), 4)


if __name__ == "__main__":
    unittest.main()
