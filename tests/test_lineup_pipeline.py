"""Tests for src/players/lineup_pipeline.py: silver.lineup_actual and platinum.lineup_features.

Synthetic in-memory DuckDB — no warehouse file and no network. Covers the build from the
MLB Stats API lineups (team codes, the two-way DH rule, retro ids), the completeness gate
(only clean nine-versus-nine games survive), the structural invariants, and the lineup
feature assembly
(aggregation, platoon pick, matchup and home-minus-away differences).
"""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.players import lineup_pipeline as lp
from src.players import player_slots as ps
from src.warehouse.warehouse_meta import zero_rules
from tests.support import create_table, query_int

AMERICAN_LEAGUE_POSITIONS = [2, 3, 4, 5, 6, 7, 8, 9, 10]
"""Catcher through DH: no pitcher batting."""


def _side_lineup(game_pk: int, side: str, first_id: int) -> list[dict[str, object]]:
    """Nine ``bronze.mlb_lineups`` rows for one side (ids first_id .. first_id + 8)."""
    return [
        {
            "game_pk": game_pk,
            "team_side": side,
            "batting_order": slot,
            "mlbam_id": first_id + slot - 1,
            "player_name": f"Batter {first_id + slot - 1}",
            "position_code": str(AMERICAN_LEAGUE_POSITIONS[slot - 1]),
            "fielding_pos": AMERICAN_LEAGUE_POSITIONS[slot - 1],
        }
        for slot in range(1, 10)
    ]


class TestLineupActual(unittest.TestCase):
    """Three games: two clean, one with only eight away starters.

    1001 is OAK at HOU (2021); 1002 is ATH at BOS (2025) and drops; 1003 (ATH at the
    Angels, 2022) has a two-way starter.
    """

    def setUp(self) -> None:
        short_side = _side_lineup(1002, "away", 400)[:8]
        two_way = _side_lineup(1003, "home", 500)
        two_way[0] = {**two_way[0], "position_code": "1", "fielding_pos": 1}
        lineups = pd.DataFrame(
            _side_lineup(1001, "home", 100)
            + _side_lineup(1001, "away", 200)
            + _side_lineup(1002, "home", 300)
            + short_side
            + two_way
            + _side_lineup(1003, "away", 600)
        )
        games = pd.DataFrame(
            [
                {"game_pk": 1001, "local_date": "2021-04-01", "season": 2021,
                 "home_team": "Houston Astros", "away_team": "Oakland Athletics"},
                {"game_pk": 1002, "local_date": "2025-04-02", "season": 2025,
                 "home_team": "Boston Red Sox", "away_team": "Athletics"},
                {"game_pk": 1003, "local_date": "2022-04-03", "season": 2022,
                 "home_team": "Los Angeles Angels", "away_team": "Athletics"},
            ]
        )  # fmt: skip
        player_xwalk = pd.DataFrame({"mlbam_id": [100, 200], "retro_id": ["hou00", "oak00"]})
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver")
        create_table(self.connection, "bronze.mlb_lineups", lineups)
        create_table(self.connection, "silver.games", games)
        create_table(self.connection, "silver.player_xwalk", player_xwalk)
        self.row_count = lp.build_lineup_actual(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_clean_games_survive_and_an_incomplete_game_drops(self) -> None:
        games = self.connection.execute(
            "SELECT DISTINCT game_pk FROM silver.lineup_actual ORDER BY 1"
        ).fetchall()
        self.assertEqual(games, [(1001,), (1003,)])

    def test_each_game_has_eighteen_rows(self) -> None:
        self.assertEqual(self.row_count, 36)

    def test_all_structural_invariants_hold(self) -> None:
        report = lp.lineup_actual_quality_report(self.connection)
        for check in lp.LINEUP_ACTUAL_ZERO_CHECKS:
            self.assertEqual(getattr(report, check), 0, check)
        self.assertEqual(report.games, 2)

    def test_a_batting_slot_filled_twice_is_refused(self) -> None:
        with self.assertRaises(duckdb.ConstraintException):
            self.connection.execute(
                "INSERT INTO silver.lineup_actual SELECT * REPLACE (999 AS mlbam_id) "
                "FROM silver.lineup_actual WHERE game_pk = 1001 AND is_home AND batting_order = 1"
            )

    def test_a_batting_slot_outside_one_to_nine_fails_its_gate(self) -> None:
        self.connection.execute(
            "UPDATE silver.lineup_actual SET batting_order = 10 "
            "WHERE game_pk = 1001 AND is_home AND batting_order = 9"
        )
        report = lp.lineup_actual_quality_report(self.connection)
        failed = [
            r.check_name for r in zero_rules(report, lp.LINEUP_ACTUAL_ZERO_CHECKS) if not r.passed
        ]
        self.assertEqual(failed, ["invalid_batting_order"])

    def test_is_home_flag_matches_side(self) -> None:
        mismatched = query_int(
            self.connection,
            "SELECT count(*) FROM silver.lineup_actual WHERE is_home <> (team_side = 'home')",
        )
        self.assertEqual(mismatched, 0)

    def test_coverage_counts_modeled_and_built_games(self) -> None:
        coverage = lp.coverage_report(self.connection)
        self.assertEqual((coverage.modeled_games, coverage.built_games), (3, 2))
        self.assertEqual(coverage.coverage_pct, 66.7)

    def test_team_codes_are_retrosheet_codes(self) -> None:
        codes = self.connection.execute(
            "SELECT DISTINCT game_pk, team_side, team_code FROM silver.lineup_actual ORDER BY 1, 2"
        ).fetchall()
        self.assertEqual(
            codes,
            [(1001, "away", "OAK"), (1001, "home", "HOU"),
             (1003, "away", "ATH"), (1003, "home", "ANA")],
        )  # fmt: skip

    def test_a_pitcher_batting_from_2022_is_the_dh(self) -> None:
        position = query_int(
            self.connection,
            "SELECT fielding_pos FROM silver.lineup_actual WHERE game_pk = 1003 AND mlbam_id = 500",
        )
        self.assertEqual(position, 10)

    def test_retro_ids_come_from_the_player_crosswalk(self) -> None:
        rows = dict(
            self.connection.execute(
                "SELECT mlbam_id, retro_id FROM silver.lineup_actual WHERE game_pk = 1001 "
                "AND batting_order = 1"
            ).fetchall()
        )
        self.assertEqual(rows, {100: "hou00", 200: "oak00"})
        self.assertEqual(
            query_int(
                self.connection,
                "SELECT count(*) FROM silver.lineup_actual WHERE source <> 'mlb_api'",
            ),
            0,
        )


_BATTER_REGISTRY_COLUMNS: tuple[str, ...] = tuple(
    feature.column for feature in ps.SLOT_FEATURES if feature.source == "batter"
)
_DECISION_REGISTRY_COLUMNS: tuple[str, ...] = tuple(
    feature.column for feature in ps.SLOT_FEATURES if feature.source == "decision"
)
_STARTER_REGISTRY_COLUMNS: tuple[str, ...] = (
    "k_pct_eb", "bb_pct_eb", "ip_std", "starts_std", "xwoba_allowed_eb_stuff", "k_pct_eb_stuff",
    "bb_pct_eb_stuff", "fip_r10", "xwoba_allowed_r10", "barrel_pct_allowed_std",
)  # fmt: skip


def _with_registry_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """``frame`` with each registry column present, filled with a plain 0.25 where absent.

    The fixture's own columns keep their values; the rest only have to exist, and a
    constant keeps them out of the null-share gate.
    """
    filled = frame.copy()
    for column in columns:
        if column not in filled.columns:
            filled[column] = 0.25
    return filled


class TestLineupFeatures(unittest.TestCase):
    """Game 1: home hitters wOBA .400 (.450 vs L, .380 vs R), away hitters .300 (.280/.320).

    The home starter throws R and the away starter throws L.
    """

    def setUp(self) -> None:
        lineup_rows: list[dict[str, object]] = []
        batter_rows: list[dict[str, object]] = []
        for slot in range(1, 10):
            for is_home, first_id in ((True, 100), (False, 200)):
                mlbam_id = first_id + slot
                lineup_rows.append(
                    {
                        "game_pk": 1,
                        "team_side": "home" if is_home else "away",
                        "is_home": is_home,
                        "batting_order": slot,
                        "mlbam_id": mlbam_id,
                    }
                )
                woba, versus_left, versus_right = (
                    (0.400, 0.450, 0.380) if is_home else (0.300, 0.280, 0.320)
                )
                batter_rows.append(
                    {
                        "mlbam_id": mlbam_id,
                        "game_pk": 1,
                        "woba_eb": woba,
                        "xwoba_eb": woba,
                        "woba_vs_L_eb": versus_left,
                        "woba_vs_R_eb": versus_right,
                        "pa_std": 300,
                    }
                )
        neutral_starter = dict.fromkeys(lp.STARTER_STAT_COLUMNS, 3.5)
        starters = pd.DataFrame(
            [
                {"mlbam_id": 301, "game_pk": 1, "is_home": True, **neutral_starter, "fip_std": 3.0},
                {
                    "mlbam_id": 302,
                    "game_pk": 1,
                    "is_home": False,
                    **neutral_starter,
                    "fip_std": 4.5,
                },
            ]
        )
        bullpens = pd.DataFrame(
            [
                {"game_pk": 1, "is_home": True, "bp_fip": 3.5, "bp_kbb_pct": 0.15,
                 "bp_hr9": 1.0, "bp_whip": 1.20, "bp_fip_r30": 3.6},
                {"game_pk": 1, "is_home": False, "bp_fip": 4.5, "bp_kbb_pct": 0.10,
                 "bp_hr9": 1.3, "bp_whip": 1.35, "bp_fip_r30": 4.6},
            ]
        )  # fmt: skip
        pitches = pd.DataFrame(
            [{"pitcher": 301, "p_throws": "R"}, {"pitcher": 302, "p_throws": "L"}]
        )
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold; CREATE SCHEMA platinum")
        create_table(self.connection, "silver.lineup_actual", pd.DataFrame(lineup_rows))
        create_table(
            self.connection,
            "gold.batter_game_stats",
            _with_registry_columns(pd.DataFrame(batter_rows), _BATTER_REGISTRY_COLUMNS),
        )
        create_table(
            self.connection,
            "gold.swing_decision_rolling",
            _with_registry_columns(
                pd.DataFrame(
                    [
                        {"batter_id": row["mlbam_id"], "game_pk": row["game_pk"]}
                        for row in batter_rows
                    ]
                ),
                _DECISION_REGISTRY_COLUMNS,
            ),
        )
        create_table(
            self.connection,
            "gold.pitcher_game_stats",
            _with_registry_columns(starters, _STARTER_REGISTRY_COLUMNS),
        )
        create_table(self.connection, "gold.bullpen_game_stats", bullpens)
        create_table(self.connection, "silver.pitches", pitches)
        lp.build_lineup_features(self.connection)
        self.game = (
            self.connection.execute(
                "SELECT home_lineup_woba, away_lineup_woba, lineup_woba_diff, "
                "home_lineup_woba_vs_sp, away_lineup_woba_vs_sp, net_matchup_woba, "
                "SP_fip_std_diff, bp_fip_diff FROM platinum.lineup_features"
            )
            .df()
            .iloc[0]
        )

    def tearDown(self) -> None:
        self.connection.close()

    def test_weighted_lineup_woba_equals_a_constant_hitter_woba(self) -> None:
        self.assertAlmostEqual(self.game["home_lineup_woba"], 0.400, places=3)
        self.assertAlmostEqual(self.game["away_lineup_woba"], 0.300, places=3)

    def test_lineup_woba_difference(self) -> None:
        self.assertAlmostEqual(self.game["lineup_woba_diff"], 0.100, places=3)

    def test_platoon_split_follows_the_opposing_starter_hand(self) -> None:
        self.assertAlmostEqual(self.game["home_lineup_woba_vs_sp"], 0.450, places=3)  # vs LHP
        self.assertAlmostEqual(self.game["away_lineup_woba_vs_sp"], 0.320, places=3)  # vs RHP

    def test_net_matchup_woba(self) -> None:
        self.assertAlmostEqual(self.game["net_matchup_woba"], 0.130, places=3)

    def test_starter_and_bullpen_differences(self) -> None:
        self.assertAlmostEqual(self.game["SP_fip_std_diff"], -1.5, places=3)
        self.assertAlmostEqual(self.game["bp_fip_diff"], -1.0, places=3)

    def test_quality_gates_pass_and_no_views_without_team_views(self) -> None:
        report = lp.lineup_features_quality_report(self.connection)
        self.assertEqual(
            [rule for rule in lp.lineup_features_quality_rules(report) if not rule.passed], []
        )
        self.assertEqual(lp.build_lineup_serving_views(self.connection), [])


class TestStatcastAgreement(unittest.TestCase):
    """A doubleheader linked to the wrong Retrosheet game shows up against Statcast."""

    def _warehouse(self, crosswalk: dict[str, int]) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect()
        for schema in ("bronze", "silver"):
            connection.execute(f"CREATE SCHEMA {schema}")
        # game 10 was started by pitchers 1 (home) / 2 (away) with batters 31 / 41 leading off;
        # game 20 by pitchers 3 / 4 with batters 32 / 42
        pitches = []
        for game, home_pitcher, away_pitcher, home_leadoff, away_leadoff in (
            (10, 1, 2, 31, 41),
            (20, 3, 4, 32, 42),
        ):
            pitches += [
                {"game_pk": game, "inning_topbot": "Top", "at_bat_number": 1, "pitch_number": 1,
                 "batter": away_leadoff, "pitcher": home_pitcher},
                {"game_pk": game, "inning_topbot": "Bot", "at_bat_number": 4, "pitch_number": 1,
                 "batter": home_leadoff, "pitcher": away_pitcher},
            ]  # fmt: skip
        create_table(connection, "silver.pitches", pd.DataFrame(pitches))
        create_table(
            connection,
            "silver.lineup_actual",
            pd.DataFrame(
                {"game_pk": [10, 10, 20, 20], "is_home": [True, False, True, False],
                 "batting_order": 1, "mlbam_id": [31, 41, 32, 42]}
            ),
        )  # fmt: skip
        create_table(
            connection,
            "silver.game_boxscore",
            pd.DataFrame({"game_pk": [10, 20], "homeSP_ID": [1, 3], "awaySP_ID": [2, 4]}),
        )
        create_table(
            connection,
            "bronze.retro_games",
            pd.DataFrame(
                {"retrosheet_game_id": ["G1", "G2"], "home_sp_id": ["p1", "p3"],
                 "away_sp_id": ["p2", "p4"]}
            ),
        )  # fmt: skip
        create_table(
            connection,
            "silver.player_xwalk",
            pd.DataFrame({"mlbam_id": [1, 2, 3, 4], "retro_id": ["p1", "p2", "p3", "p4"]}),
        )
        create_table(
            connection,
            "silver.game_crosswalk",
            pd.DataFrame(
                {
                    "retrosheet_game_id": list(crosswalk),
                    "mlb_gamepk": list(crosswalk.values()),
                    "matching_method": "exact_key",
                }
            ),
        )
        return connection

    def test_correct_links_agree(self) -> None:
        report = lp.statcast_agreement_report(self._warehouse({"G1": 10, "G2": 20}))
        self.assertEqual(report.team_games, 4)
        self.assertEqual(
            (report.away_leadoff_mismatches, report.home_leadoff_mismatches,
             report.crosswalk_starter_mismatches, report.boxscore_starter_mismatches),
            (0, 0, 0, 0),
        )  # fmt: skip

    def test_leadoffs_are_split_by_side(self) -> None:
        connection = self._warehouse({"G1": 10, "G2": 20})
        connection.execute("UPDATE silver.lineup_actual SET mlbam_id = 99 WHERE game_pk = 10")
        report = lp.statcast_agreement_report(connection)
        self.assertEqual((report.away_leadoff_mismatches, report.home_leadoff_mismatches), (1, 1))
        self.assertIn("away_leadoff_mismatches", lp.STATCAST_AGREEMENT_ZERO_CHECKS)
        self.assertNotIn("home_leadoff_mismatches", lp.STATCAST_AGREEMENT_ZERO_CHECKS)

    def test_swapped_link_is_flagged(self) -> None:
        report = lp.statcast_agreement_report(self._warehouse({"G1": 20, "G2": 10}))
        self.assertEqual(report.crosswalk_starter_mismatches, 4)
        self.assertEqual(report.boxscore_starter_mismatches, 0)
