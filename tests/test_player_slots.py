"""Tests for the player-level registry and its pivot into ``platinum.lineup_features``.

The fixture is two games. In game 1 hitter 103 bats third for the home side; in game 2 he bats
fifth, so each slot must carry the value of the hitter who batted there in that game.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd

from src.features import feature_sets as fs
from src.players import lineup_pipeline as lp
from src.players import player_slots as ps
from tests.support import create_table

HOME_IDS = {slot: 100 + slot for slot in range(1, 10)}
AWAY_IDS = {slot: 200 + slot for slot in range(1, 10)}


def _batter_value(batter: int, game_pk: int) -> float:
    """A distinct chase rate per (batter, game), so a wrong join shows up as a wrong value."""
    return round(0.20 + 0.001 * batter + 0.01 * game_pk, 4)


def _home_order(game_pk: int) -> dict[int, int]:
    """Game 1 is the base order; in game 2 the hitters in slots 3 and 5 swap places."""
    order = dict(HOME_IDS)
    if game_pk == 2:
        order[3], order[5] = HOME_IDS[5], HOME_IDS[3]
    return order


def _lineups() -> pd.DataFrame:
    rows = []
    for game_pk in (1, 2):
        for side, is_home, order in (
            ("home", True, _home_order(game_pk)),
            ("away", False, AWAY_IDS),
        ):
            for slot, batter in order.items():
                rows.append(
                    {
                        "game_pk": game_pk,
                        "team_side": side,
                        "is_home": is_home,
                        "batting_order": slot,
                        "mlbam_id": batter,
                    }
                )
    return pd.DataFrame(rows)


def _batter_rows(lineups: pd.DataFrame) -> pd.DataFrame:
    """One stats row per lineup hitter-game, with a distinct chase rate and a platoon split."""
    rows = []
    for _, lineup in lineups.iterrows():
        batter, game_pk = int(lineup["mlbam_id"]), int(lineup["game_pk"])
        rows.append(
            {
                "mlbam_id": batter,
                "game_pk": game_pk,
                "chase_pct_eb": _batter_value(batter, game_pk),
                "woba_eb": 0.320,
                "woba_vs_L_eb": 0.290,
                "woba_vs_R_eb": 0.340,
                "xwoba_eb": 0.320,
                "pa_std": 300,
            }
        )
    return pd.DataFrame(rows)


def _registry_fill(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """``frame`` with every listed column present; absent columns are NULL, not zero."""
    filled = frame.copy()
    for column in columns:
        if column not in filled.columns:
            filled[column] = np.nan
    return filled


def _starters() -> pd.DataFrame:
    """Home starter 301 (throws R), away starter 302 (throws L), both with registry fields."""
    rows = [
        {
            "mlbam_id": 301,
            "game_pk": game_pk,
            "is_home": True,
            "k_pct_eb": 0.25,
            "bb_pct_eb": 0.08,
            "ip_std": 40.0,
            "starts_std": 8.0,
        }
        for game_pk in (1, 2)
    ] + [
        {
            "mlbam_id": 302,
            "game_pk": game_pk,
            "is_home": False,
            "k_pct_eb": 0.20,
            "bb_pct_eb": 0.10,
            "ip_std": 30.0,
            "starts_std": 6.0,
        }
        for game_pk in (1, 2)
    ]
    return pd.DataFrame(rows)


def _build(connection: duckdb.DuckDBPyConnection, batter_rows: pd.DataFrame) -> None:
    connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold; CREATE SCHEMA platinum")
    create_table(connection, "silver.lineup_actual", _lineups())
    batter_columns = tuple(
        feature.column for feature in ps.SLOT_FEATURES if feature.source == "batter"
    )
    create_table(
        connection,
        "gold.batter_game_stats",
        _registry_fill(batter_rows, batter_columns),
    )
    decision_rows = (
        batter_rows[["mlbam_id", "game_pk"]]
        .rename(columns={"mlbam_id": "batter_id"})
        .assign(rolling_decision_quality_plus_season=100.0)
    )
    decision_columns = tuple(
        feature.column for feature in ps.SLOT_FEATURES if feature.source == "decision"
    )
    create_table(
        connection,
        "gold.swing_decision_rolling",
        _registry_fill(decision_rows, decision_columns),
    )
    create_table(
        connection,
        "gold.pitcher_game_stats",
        _registry_fill(
            _starters(),
            (
                *lp.STARTER_STAT_COLUMNS,
                "xwoba_allowed_eb_stuff",
                "k_pct_eb_stuff",
                "bb_pct_eb_stuff",
                "fip_r10",
                "xwoba_allowed_r10",
                "barrel_pct_allowed_std",
            ),
        ),
    )
    create_table(
        connection,
        "gold.bullpen_game_stats",
        pd.DataFrame(
            [
                {
                    "game_pk": game_pk,
                    "is_home": is_home,
                    "bp_fip": 4.0,
                    "bp_kbb_pct": 0.1,
                    "bp_hr9": 1.0,
                    "bp_whip": 1.3,
                    "bp_fip_r30": 4.0,
                }
                for game_pk in (1, 2)
                for is_home in (True, False)
            ]
        ),
    )
    create_table(
        connection,
        "silver.pitches",
        pd.DataFrame([{"pitcher": 301, "p_throws": "R"}, {"pitcher": 302, "p_throws": "L"}]),
    )


class TestRegistry(unittest.TestCase):
    def test_slot_names_are_unique_and_match_their_windows(self) -> None:
        names = [feature.name for feature in ps.SLOT_FEATURES]
        self.assertEqual(len(names), len(set(names)))
        for feature in ps.SLOT_FEATURES:
            if feature.window == "eb":
                self.assertTrue(feature.name.endswith("_eb"), feature.name)
            if feature.window == "r30":
                self.assertTrue(feature.name.endswith("_r30"), feature.name)
            if feature.window == "season":
                self.assertTrue(feature.name.endswith("_season"), feature.name)

    def test_duplicate_or_mislabelled_features_are_rejected(self) -> None:
        first = ps.SLOT_FEATURES[0]
        with self.assertRaises(ValueError):
            ps._validate_registry([first, first], ())
        mislabelled = first.model_copy(update={"name": "xwoba_plain", "window": "r30"})
        with self.assertRaises(ValueError):
            ps._validate_registry([mislabelled], ())

    def test_names_must_be_lower_snake_case(self) -> None:
        with self.assertRaises(ValueError):
            ps.SlotFeature(
                name="xwOBA_eb",
                group="batter_expected",
                source="batter",
                column="xwoba_eb",
                window="eb",
                description="x",
            )

    def test_slot_column_names_follow_the_side_slot_feature_pattern(self) -> None:
        feature = next(f for f in ps.SLOT_FEATURES if f.name == "xwoba_eb")
        self.assertEqual(ps.slot_column("home", 3, feature), "home_batter_3_xwoba_eb")
        self.assertEqual(ps.slot_column("away", 9, feature), "away_batter_9_xwoba_eb")

    def test_slot_numbers_are_checked(self) -> None:
        feature = ps.SLOT_FEATURES[0]
        for bad_slot in (0, 10):
            with self.assertRaises(ValueError):
                ps.slot_column("home", bad_slot, feature)

    def test_every_side_and_slot_gets_every_feature(self) -> None:
        columns = ps.all_slot_columns()
        self.assertEqual(len(columns), 2 * 9 * len(ps.SLOT_FEATURES))
        self.assertEqual(len(set(columns)), len(columns))

    def test_starter_extension_has_home_away_and_difference(self) -> None:
        columns = ps.starter_columns(("starter_rates",))
        self.assertIn("home_SP_k_pct_eb", columns)
        self.assertIn("away_SP_k_pct_eb", columns)
        self.assertIn("SP_k_pct_eb_diff", columns)

    def test_registry_never_reuses_a_baseline_column(self) -> None:
        self.assertFalse(set(ps.registry_columns()) & set(fs.LINEUP_BASE_COLUMNS))


class TestFeatureSetFence(unittest.TestCase):
    def _frame(self, *extra: str) -> pd.DataFrame:
        columns: dict[str, float | int | str] = {column: 1.0 for column in fs.LINEUP_BASE_COLUMNS}
        columns.update({column: 1.0 for column in extra})
        columns["game_pk"] = 1
        columns["home_sp_throws"] = "R"
        return pd.DataFrame([columns])

    def test_baseline_is_pinned_even_when_the_table_grows(self) -> None:
        registry = ps.all_slot_columns()[:5]
        frame = self._frame(*registry)
        self.assertEqual(fs.lineup_feature_columns(frame), list(fs.LINEUP_BASE_COLUMNS))

    def test_an_unreviewed_numeric_column_is_refused(self) -> None:
        with self.assertRaises(fs.LineupColumnsError):
            fs.lineup_feature_columns(self._frame("brand_new_feature"))

    def test_a_missing_pinned_column_is_refused(self) -> None:
        frame = self._frame().drop(columns=["lineup_woba_diff"])
        with self.assertRaises(fs.LineupColumnsError):
            fs.lineup_feature_columns(frame)

    def test_player_groups_are_opt_in_and_v2_only(self) -> None:
        default = fs.build_feature_set("v2", fs.LINEUP_BASE_COLUMNS).columns
        with_group = fs.build_feature_set(
            "v2", fs.LINEUP_BASE_COLUMNS, player_groups=("batter_expected",)
        ).columns
        added = [column for column in with_group if column not in default]
        self.assertEqual(added, list(fs.PLAYER_GROUP_COLUMNS["batter_expected"]))
        with self.assertRaises(ValueError):
            fs.build_feature_set("v1", player_groups=("batter_expected",))

    def test_every_player_group_column_is_a_registry_column(self) -> None:
        for columns in fs.PLAYER_GROUP_COLUMNS.values():
            self.assertTrue(set(columns) <= ps.registry_columns())


class TestExperimentCatalog(unittest.TestCase):
    def test_the_player_suite_registers_a_baseline_then_candidates(self) -> None:
        from src.modeling import model_experiments as me

        variants = me.PLAYER_FAMILY.variants
        self.assertEqual(variants[0][2], ())
        self.assertGreaterEqual(len(variants), 5)
        for _, _, groups in variants:
            for group in groups:
                self.assertIn(group, fs.PLAYER_GROUP_COLUMNS)
        names = [name for name, _, _ in variants]
        self.assertEqual(len(names), len(set(names)))

    def test_the_catalog_builds_one_entry_per_variant(self) -> None:
        from src.modeling import model_experiments as me

        catalog = me.experiment_catalog("player_v2")
        self.assertEqual(len(catalog), len(me.PLAYER_FAMILY.variants))
        self.assertEqual(catalog[0].spec.name, "no player features")


class TestSlotPivot(unittest.TestCase):
    """Hitter 103 bats third in game 1 and fifth in game 2; 105 takes third in game 2."""

    def _value(self, game_pk: int, column: str) -> float:
        value: object = self.features.loc[game_pk, column]
        assert isinstance(value, int | float), f"{column} is not numeric: {value!r}"
        return float(value)

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        lineups = _lineups()
        _build(self.connection, _batter_rows(lineups))
        lp.build_lineup_features(self.connection)
        self.features = (
            self.connection.execute("SELECT * FROM platinum.lineup_features ORDER BY game_pk")
            .df()
            .set_index("game_pk")
        )

    def tearDown(self) -> None:
        self.connection.close()

    def test_a_hitter_takes_the_slot_he_batted_in_each_game(self) -> None:
        self.assertAlmostEqual(
            self._value(1, "home_batter_3_chase_pct_eb"), _batter_value(103, 1), places=6
        )
        self.assertAlmostEqual(
            self._value(2, "home_batter_3_chase_pct_eb"), _batter_value(105, 2), places=6
        )
        self.assertAlmostEqual(
            self._value(2, "home_batter_5_chase_pct_eb"), _batter_value(103, 2), places=6
        )

    def test_home_and_away_slots_are_kept_apart(self) -> None:
        self.assertAlmostEqual(
            self._value(1, "away_batter_1_chase_pct_eb"), _batter_value(201, 1), places=6
        )
        self.assertNotEqual(
            self._value(1, "home_batter_1_chase_pct_eb"),
            self._value(1, "away_batter_1_chase_pct_eb"),
        )

    def test_a_hitter_without_a_stats_row_leaves_his_slot_null(self) -> None:
        connection = duckdb.connect()
        lineups = _lineups()
        rows = _batter_rows(lineups)
        rows = rows[~((rows["mlbam_id"] == 105) & (rows["game_pk"] == 1))]
        _build(connection, rows)
        lp.build_lineup_features(connection)
        value = connection.execute(
            "SELECT home_batter_5_chase_pct_eb FROM platinum.lineup_features WHERE game_pk = 1"
        ).fetchone()
        connection.close()
        assert value is not None
        self.assertIsNone(value[0])

    def test_platoon_matchup_uses_the_opposing_starters_hand(self) -> None:
        # the away starter throws left, so each home hitter's vs-left split is used
        self.assertAlmostEqual(self._value(1, "home_batter_1_woba_vs_sp_eb"), 0.290, places=6)
        # the home starter throws right, so each away hitter's vs-right split is used
        self.assertAlmostEqual(self._value(1, "away_batter_1_woba_vs_sp_eb"), 0.340, places=6)

    def test_starter_extension_is_home_minus_away(self) -> None:
        self.assertAlmostEqual(self._value(1, "home_SP_k_pct_eb"), 0.25, places=6)
        self.assertAlmostEqual(self._value(1, "away_SP_k_pct_eb"), 0.20, places=6)
        self.assertAlmostEqual(self._value(1, "SP_k_pct_eb_diff"), 0.05, places=6)
        self.assertAlmostEqual(self._value(1, "SP_k_minus_bb_eb_diff"), 0.07, places=6)

    def test_one_row_per_game_and_no_fan_out(self) -> None:
        self.assertEqual(len(self.features), 2)
        self.assertEqual(lp.slot_join_fan_out(self.connection), 0)

    def test_a_duplicated_stats_row_is_caught_by_the_fan_out_gate(self) -> None:
        duplicate = self.connection.execute(
            "SELECT * FROM gold.batter_game_stats WHERE mlbam_id = 103 AND game_pk = 1"
        ).df()
        self.connection.register("_duplicate", duplicate)
        self.connection.execute("INSERT INTO gold.batter_game_stats SELECT * FROM _duplicate")
        self.connection.unregister("_duplicate")
        self.assertGreater(lp.slot_join_fan_out(self.connection), 0)

    def test_registry_columns_are_present_in_the_table(self) -> None:
        columns = set(self.features.columns)
        self.assertTrue(set(ps.all_slot_columns()) <= columns)
        self.assertTrue(set(ps.all_starter_columns()) <= columns)


class TestGatesCatchBadValues(unittest.TestCase):
    """The pivot gate compares every cell with the hitter's own value; the fan-out gate sees a duplicate starter."""

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        _build(self.connection, _batter_rows(_lineups()))
        lp.build_lineup_features(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_a_clean_pivot_passes_both_gates(self) -> None:
        self.assertEqual(lp.slot_pivot_mismatch(self.connection), 0)
        self.assertEqual(lp.slot_join_fan_out(self.connection), 0)

    def test_a_changed_value_fails_the_pivot_gate(self) -> None:
        # the count of non-NULL cells is unchanged, so a count alone would not catch this
        self.connection.execute(
            "UPDATE platinum.lineup_features SET home_batter_1_chase_pct_eb = 0.9 WHERE game_pk = 1"
        )
        self.assertEqual(lp.slot_pivot_mismatch(self.connection), 1)

    def test_values_swapped_between_two_slots_fail_the_pivot_gate(self) -> None:
        # the feature's count and sum over all slots are unchanged: only a cell-by-cell check sees it
        self.connection.execute(
            "UPDATE platinum.lineup_features "
            "SET home_batter_1_chase_pct_eb = home_batter_2_chase_pct_eb, "
            "home_batter_2_chase_pct_eb = home_batter_1_chase_pct_eb WHERE game_pk = 1"
        )
        self.assertEqual(lp.slot_pivot_mismatch(self.connection), 2)

    def test_values_swapped_between_the_sides_fail_the_pivot_gate(self) -> None:
        self.connection.execute(
            "UPDATE platinum.lineup_features "
            "SET home_batter_1_chase_pct_eb = away_batter_1_chase_pct_eb, "
            "away_batter_1_chase_pct_eb = home_batter_1_chase_pct_eb WHERE game_pk = 1"
        )
        self.assertEqual(lp.slot_pivot_mismatch(self.connection), 2)

    def test_values_swapped_between_two_games_fail_the_pivot_gate(self) -> None:
        # the same slot in two games: the slot's own count and sum are unchanged
        rows = self.connection.execute(
            "SELECT game_pk, home_batter_1_chase_pct_eb FROM platinum.lineup_features ORDER BY game_pk"
        ).fetchall()
        (first_game, first_value), (second_game, second_value) = rows
        self.assertNotEqual(first_value, second_value)
        for game_pk, value in ((first_game, second_value), (second_game, first_value)):
            self.connection.execute(
                "UPDATE platinum.lineup_features SET home_batter_1_chase_pct_eb = ? WHERE game_pk = ?",
                [value, game_pk],
            )
        self.assertEqual(lp.slot_pivot_mismatch(self.connection), 2)

    def test_a_matchup_value_from_neither_split_fails_the_pivot_gate(self) -> None:
        self.connection.execute(
            "UPDATE platinum.lineup_features SET home_batter_1_woba_vs_sp_eb = 0.999 WHERE game_pk = 1"
        )
        self.assertEqual(lp.slot_pivot_mismatch(self.connection), 1)

    def test_a_pivot_value_without_a_lineup_row_fails_the_pivot_gate(self) -> None:
        self.connection.execute(
            "DELETE FROM silver.lineup_actual WHERE game_pk = 1 AND is_home AND batting_order = 9"
        )
        self.assertGreater(lp.slot_pivot_mismatch(self.connection), 0)

    def test_a_duplicate_starter_row_fails_the_fan_out_gate(self) -> None:
        self.connection.execute(
            "INSERT INTO gold.pitcher_game_stats "
            "SELECT * REPLACE (999 AS mlbam_id) FROM gold.pitcher_game_stats "
            "WHERE game_pk = 1 AND is_home"
        )
        self.assertGreater(lp.slot_join_fan_out(self.connection), 0)


class TestRegistryConsistency(unittest.TestCase):
    def test_a_decision_feature_cannot_read_batter_rates(self) -> None:
        with self.assertRaises(ValueError):
            ps.SlotFeature(
                name="chase_decision_plus_season",
                group="batter_decision",
                source="batter",
                column="chase_pct_eb",
                window="season",
                description="x",
            )

    def test_a_batter_rate_must_use_the_eb_or_r30_window(self) -> None:
        with self.assertRaises(ValueError):
            ps.SlotFeature(
                name="xwoba_season",
                group="batter_expected",
                source="batter",
                column="xwoba_eb",
                window="season",
                description="x",
            )

    def test_a_matchup_feature_names_the_split_against_left_handers(self) -> None:
        with self.assertRaises(ValueError):
            ps.SlotFeature(
                name="woba_vs_sp_eb",
                group="batter_matchup",
                source="matchup",
                column="woba_eb",
                window="matchup",
                description="x",
            )
        matchup = next(feature for feature in ps.SLOT_FEATURES if feature.source == "matchup")
        self.assertEqual(ps.matchup_split_columns(matchup), ("woba_vs_L_eb", "woba_vs_R_eb"))
        with self.assertRaises(ValueError):
            ps.matchup_split_columns(ps.SLOT_FEATURES[0])

    def test_the_registry_is_a_build_source_of_the_lineup_table(self) -> None:
        # the registry decides the table's columns, so a change to it must mark the table stale
        self.assertIn("src/players/player_slots.py", lp.SOURCES)

    def test_an_unknown_side_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            ps.slot_column("HOME", 1, ps.SLOT_FEATURES[0])  # type: ignore[arg-type]

    def test_an_unknown_group_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            ps.slot_columns(("batter_nonsense",))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
