"""Tests for dashboards/build_feature_power_dashboard.py: the input classes, team view, pairings.

Synthetic schedules, an in-memory DuckDB and a patched minimum team-season size: no warehouse
file and no feature build.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import duckdb
import numpy as np
import pandas as pd

from dashboards import build_feature_power_dashboard as fp
from src.modeling import model_store
from src.modeling.model_runs import ADOPTED_V2_RUN_ID


def _schedule(
    teams: int = 6, games_per_season: int = 240, seasons: tuple[int, ...] = (2016, 2017)
) -> pd.DataFrame:
    """A round-robin-like schedule: every game has a home team and a different away team."""
    rows = []
    for season in seasons:
        for i in range(games_per_season):
            home = i % teams
            away = (home + 1 + (i // teams) % (teams - 1)) % teams
            rows.append(
                {
                    "gamePk": season * 100_000 + i,
                    "season": season,
                    "game_date": pd.Timestamp(f"{season}-06-01") + pd.Timedelta(days=i),
                    "home_team_id": home,
                    "away_team_id": away,
                }
            )
    return pd.DataFrame(rows)


def _frame(seasons: tuple[int, ...] = (2016, 2017), seed: int = 0) -> pd.DataFrame:
    """Each team-season has a constant value X; home_X is the home team's, away_X the away team's."""
    rng = np.random.default_rng(seed)
    frame = _schedule(seasons=seasons)
    values = {(team, season): rng.normal() for team in range(6) for season in seasons}
    frame["home_X"] = [
        values[(h, s)] for h, s in zip(frame["home_team_id"], frame["season"], strict=True)
    ]
    frame["away_X"] = [
        values[(a, s)] for a, s in zip(frame["away_team_id"], frame["season"], strict=True)
    ]
    frame["label"] = (rng.uniform(size=len(frame)) < 0.5).astype(float)
    return frame


class TestClassify(unittest.TestCase):
    def test_each_kind_maps_to_its_team_series(self) -> None:
        self.assertEqual(fp.classify("home_SP_ip_std").series, "own:SP_ip_std")
        self.assertEqual(fp.classify("away_SP_ip_std").series, "own:SP_ip_std")
        self.assertEqual(fp.classify("teamOBP_rolling_avg_diff").kind, "diff")
        self.assertEqual(fp.classify("net_matchup_woba").kind, "net")
        self.assertEqual(fp.classify("elo_prob_home").series, "own:elo_prob_home")

    def test_an_unknown_input_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            fp.classify("mystery_column")


class TestDefinitions(unittest.TestCase):
    def test_a_definition_names_the_stat_and_the_side(self) -> None:
        self.assertIn(
            "Home team's value minus the away team's",
            fp.input_definition("teamOBP_rolling_avg_diff"),
        )
        self.assertIn("The away team's value", fp.input_definition("away_SP_fip_std"))
        self.assertIn(
            "Away starter's value minus the home starter's",
            fp.input_definition("sp_matchup_xwOBA_diff"),
        )
        self.assertIn("This team's own value", fp.series_definition("own:SP_fip_std"))

    def test_an_input_without_a_definition_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            fp.input_definition("home_unknown_stat")


class TestTeamView(unittest.TestCase):
    def setUp(self) -> None:
        self.patch = mock.patch.object(fp, "MIN_TEAM_GAMES", 10)
        self.patch.start()

    def tearDown(self) -> None:
        self.patch.stop()

    def test_a_difference_is_flipped_for_the_away_team(self) -> None:
        frame = _frame()
        frame["edge_diff"] = frame["home_X"] - frame["away_X"]
        long = fp.team_games(frame, [fp.classify("edge_diff")])
        home_rows = long[long["is_home"] == 1].set_index("game_pk")
        away_rows = long[long["is_home"] == 0].set_index("game_pk")
        pk = frame["gamePk"].iloc[0]
        self.assertAlmostEqual(home_rows.loc[pk, "edge_diff"], -away_rows.loc[pk, "edge_diff"])

    def test_wins_are_one_side_each(self) -> None:
        frame = _frame()
        long = fp.team_games(frame, [fp.classify("home_X"), fp.classify("away_X")])
        per_game = long.groupby("game_pk")["win"].sum()
        self.assertEqual(len(per_game), 240 * 2)
        self.assertTrue(np.allclose(per_game, 1.0))

    def test_teams_below_the_minimum_games_are_dropped(self) -> None:
        frame = _frame()
        with mock.patch.object(fp, "MIN_TEAM_GAMES", 10_000):
            self.assertTrue(fp.team_games(frame, [fp.classify("home_X")]).empty)


class TestReliabilityAndPairing(unittest.TestCase):
    def setUp(self) -> None:
        self.patch = mock.patch.object(fp, "MIN_TEAM_GAMES", 10)
        self.patch.start()
        self.frame = _frame()
        self.long = fp.team_games(self.frame, [fp.classify("home_X"), fp.classify("away_X")])

    def tearDown(self) -> None:
        self.patch.stop()

    def test_a_constant_team_season_value_is_perfectly_reliable(self) -> None:
        curves = fp.reliability(self.long, ["own:X"])
        values = [r for r in curves["own:X"]["r"] if r is not None]
        self.assertTrue(values)
        for r in values:
            self.assertAlmostEqual(r, 1.0, places=9)

    def test_split_half_of_a_constant_is_perfect_and_steps_up_to_one(self) -> None:
        result = fp.split_half(self.long, ["own:X"])["own:X"]
        self.assertAlmostEqual(result["r"], 1.0, places=9)
        self.assertAlmostEqual(result["spearman_brown"], 1.0, places=9)

    def test_consecutive_seasons_pair_and_gaps_do_not(self) -> None:
        stability, prediction, _ = fp.season_and_next(self.long, ["own:X"])
        self.assertEqual(stability["own:X"]["pairs"], 6)
        self.assertEqual(prediction["own:X"]["pairs"], 6)
        gapped = fp.team_games(_frame(seasons=(2019, 2021)), [fp.classify("home_X")])
        stability_gap, _, _ = fp.season_and_next(gapped, ["own:X"])
        self.assertEqual(stability_gap["own:X"]["pairs"], 0)

    def test_next_games_pairs_every_team_season_with_enough_games(self) -> None:
        results = fp.next_games(self.long, ["own:X"])["own:X"]
        for window in fp.NEXT_GAME_WINDOWS:
            self.assertEqual(results[str(window)]["pairs"], 12)


class TestGameView(unittest.TestCase):
    def test_correlation_matches_numpy_with_an_interval(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(size=400)
        y = (rng.uniform(size=400) < 0.5 + 0.2 * np.tanh(x)).astype(float)
        frame = pd.DataFrame({"x": x, "label": y, "season": 2016})
        power = fp.game_power(frame, [fp.Input("x", "diff", "x")])[0]
        self.assertAlmostEqual(power["r"], float(np.corrcoef(x, y)[0, 1]), places=6)
        self.assertLess(power["ci_low"], power["r"])
        self.assertGreater(power["ci_high"], power["r"])
        self.assertEqual(power["pairs"], 400)


class TestHelpers(unittest.TestCase):
    def test_rounded_drops_non_finite_values(self) -> None:
        self.assertIsNone(fp.rounded(float("nan")))
        self.assertIsNone(fp.rounded(float("inf")))
        self.assertEqual(fp.rounded(np.float64(0.1234567891)), 0.123457)


class TestEmptyWarehouse(unittest.TestCase):
    def test_registries_are_empty_before_any_run_is_saved(self) -> None:
        connection = duckdb.connect(":memory:")
        try:
            self.assertIsNone(fp.calibration(connection))
            self.assertEqual(fp.runs(connection), [])
            self.assertEqual(fp.experiments(connection), [])
            self.assertEqual(fp.saved_models(connection), [])
            self.assertIsNone(fp.model_card(connection))
        finally:
            connection.close()


class TestModelInUse(unittest.TestCase):
    def test_the_run_in_use_is_the_pinned_run_whatever_else_is_newer(self) -> None:
        connection = duckdb.connect(":memory:")
        try:
            connection.execute("CREATE SCHEMA meta")
            connection.execute(
                "CREATE TABLE meta.model_runs (run_id VARCHAR, run_at TIMESTAMP, name VARCHAR)"
            )
            connection.execute(
                "INSERT INTO meta.model_runs VALUES "
                "(?, '2026-01-02', 'v2 walk-forward'), ('newer', '2026-01-03', 'v2 walk-forward'), "
                "('candidate', '2026-01-04', 'a candidate that was not adopted')",
                [ADOPTED_V2_RUN_ID],
            )
            self.assertEqual(fp.production_run(connection), (ADOPTED_V2_RUN_ID, "v2 walk-forward"))
        finally:
            connection.close()

    def test_the_model_in_use_is_the_pinned_artifact_not_the_newest_of_its_name(self) -> None:
        # later notebook runs saved models under the same name with extra experiment inputs
        name = "v2 XGBoost (model search winner)"
        artifacts = pd.DataFrame(
            {
                "artifact_id": [model_store.ADOPTED_V2_ARTIFACT_ID, "newer_with_bullpen"],
                "name": [name, name],
                "saved_at": pd.to_datetime(["2026-10-12", "2026-10-13"]),
            }
        )
        with mock.patch.object(model_store, "load_artifacts", return_value=artifacts):
            in_use = fp.production_model(duckdb.connect(":memory:"))
        assert in_use is not None
        self.assertEqual(in_use["artifact_id"], model_store.ADOPTED_V2_ARTIFACT_ID)

    def test_no_model_is_in_use_when_the_pinned_artifact_is_not_saved(self) -> None:
        artifacts = pd.DataFrame(
            {"artifact_id": ["other"], "name": ["v2 XGBoost (model search winner)"]}
        )
        with mock.patch.object(model_store, "load_artifacts", return_value=artifacts):
            self.assertIsNone(fp.production_model(duckdb.connect(":memory:")))


class TestNextSeasonTooltip(unittest.TestCase):
    def test_an_input_is_shown_in_its_own_unit(self) -> None:
        template = Path(fp.__file__).with_name("feature_power_template.html").read_text()
        helpers = re.findall(r"^const (?:fmt|pct) = .*$", template, re.M)
        label = re.search(r"label: (\(ctx\) => \{ const p = ctx\.raw; .*?\n?; \})", template)
        assert label is not None
        point = "{ raw: { x: 100.74, y: 0.55, team: 'SEA', season: 2024 } }"
        script = "\n".join([*helpers, f"console.log(({label[1]})({point}))"])
        result = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "SEA 2024: 100.740 → 55.0% next season")


class TestDrift(unittest.TestCase):
    def test_each_seasons_mean_and_missing_share_are_read_against_all_games(self) -> None:
        frame = pd.DataFrame(
            {
                "season": [2022, 2021, 2022, 2021],
                "x": [3.0, 1.0, np.nan, 2.0],
                "constant": 5.0,
                "empty": np.nan,
            }
        )
        result = fp.drift(frame, ["x", "constant", "empty"])
        self.assertEqual(result["seasons"], [2021, 2022])
        # x: mean 2 and standard deviation 1 over its three games; 1.5 in 2021 and 3 in 2022
        self.assertEqual(result["z"], [[-0.5, 1.0], [None, None], [None, None]])
        self.assertEqual(result["missing"], [[0.0, 0.5], [0.0, 0.0], [1.0, 1.0]])


if __name__ == "__main__":
    unittest.main()
