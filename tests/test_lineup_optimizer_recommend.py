"""The order command: finding people by name, the nine rows, and the recommended order."""

import unittest
from datetime import date

import duckdb
import numpy as np
import pandas as pd
from pydantic import ValidationError

from src.lineup_optimizer import engine, engine_checks, hitter_model, inputs, recommend
from tests.test_lineup_optimizer_engine import old_rules, random_lineups
from tests.test_lineup_optimizer_hitter_model import DRIFT, simulate

NINE = tuple(str(number) for number in range(1, 10))
NAMES = pd.DataFrame(
    [("hitter", n, f"Hitter {n}", 2026, "A") for n in range(1, 10)]
    + [
        ("hitter", 20, "Max Muncy", 2026, "A"),
        ("hitter", 21, "Max Muncy", 2026, "B"),
        ("hitter", 22, "José A. Ramírez", 2026, "B"),
        ("pitcher", 30, "Logan Webb", 2026, "B"),
        ("park", 22, "Old Name", 2025, None),
        ("park", 22, "New Name", 2026, None),
    ],
    columns=["role", "id", "name", "last_season", "team"],
)


def matchup(hitters: tuple[str, ...] = NINE, **changes: object) -> recommend.Matchup:
    """Nine ids against Logan Webb, unless changed."""
    values = {"starter": "Logan Webb", "at_home": True, "day": date(2026, 9, 15)} | changes
    return recommend.Matchup.model_validate({"hitters": hitters, **values})


class NameTests(unittest.TestCase):
    def test_accents_case_and_periods_do_not_matter(self) -> None:
        self.assertEqual(recommend.find_id(NAMES, "hitter", "jose a ramirez"), 22)

    def test_an_id_works(self) -> None:
        self.assertEqual(recommend.find_id(NAMES, "hitter", "21"), 21)

    def test_two_players_with_one_name_are_not_guessed(self) -> None:
        with self.assertRaisesRegex(ValueError, r"20 \(A, 2026\), 21 \(B, 2026\)"):
            recommend.find_id(NAMES, "hitter", "Max Muncy")

    def test_every_park_name_finds_the_park(self) -> None:
        for name in ("Old Name", "New Name"):
            self.assertEqual(recommend.find_players(matchup(park=name), NAMES).venue, 22)
        self.assertEqual(recommend.find_players(matchup(), NAMES).venue, engine_checks.NOBODY)

    def test_all_problems_are_reported_together(self) -> None:
        entered = matchup(("Max Muncy", *NINE[1:]), starter="Logn Webb")
        with self.assertRaisesRegex(ValueError, r"(?s)Max Muncy.*did you mean Logan Webb"):
            recommend.find_players(entered, NAMES)

    def test_nine_different_hitters_are_needed(self) -> None:
        with self.assertRaises(ValidationError):
            matchup(NINE[:8])
        with self.assertRaisesRegex(ValueError, "entered twice"):
            recommend.find_players(matchup((*NINE[:8], "Hitter 1")), NAMES)

    def test_names_sql(self) -> None:
        connection = duckdb.connect()
        connection.execute("""
            CREATE SCHEMA silver; CREATE SCHEMA bronze;
            CREATE TABLE silver.games AS SELECT * FROM (VALUES
                (1, 2025, TIMESTAMP '2025-05-01', 'H', 'A'),
                (2, 2026, TIMESTAMP '2026-05-01', 'H', 'B')
            ) t(game_pk, season, game_date, home_team, away_team);
            CREATE TABLE bronze.mlb_pbp_plays AS SELECT * FROM (VALUES
                (1, 2025, true, 7, 'Bat', 8, 'Arm'), (2, 2026, true, 7, 'Bat', 8, 'Arm')
            ) t(game_pk, season, is_top_inning, batter_id, batter_name, pitcher_id, pitcher_name);
            CREATE TABLE bronze.mlb_schedule_info AS SELECT * FROM (VALUES
                (1, 2025, 5, 'Old'), (2, 2026, 5, 'New')) t(game_pk, season, venue_id, venue_name);
        """)
        found = recommend.load_names(connection, 2025, 2026)
        rows = found[["role", "id", "name", "last_season"]].to_numpy().tolist()
        self.assertEqual(
            rows,
            [
                ["hitter", 7, "Bat", 2026],
                ["park", 5, "Old", 2025],
                ["park", 5, "New", 2026],
                ["pitcher", 8, "Arm", 2026],
            ],
        )
        self.assertEqual(found.loc[found["role"] != "park", "team"].tolist(), ["B", "H"])


class RecommendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.past = simulate(20_000)
        self.players = recommend.Players(hitters=tuple(range(9)), starter=3, venue=-1)

    def test_rows_keep_the_entered_order_sides_and_age(self) -> None:
        nine = recommend.lineup_rows(self.past, self.players, True, 2030)
        self.assertEqual(nine["batter_id"].tolist(), list(range(9)))
        # In the made-up history every fifth hitter switches and pitcher 3 is left-handed.
        self.assertTrue(nine["throws_left"].all())
        self.assertTrue(nine["bats_left_vs_right"].iloc[0])
        self.assertFalse(nine["bats_left_vs_left"].iloc[0])
        last = self.past[self.past["batter_id"] == 4].iloc[-1]
        self.assertEqual(nine["age"][4], last["age"] + 2030 - last["season"])

    def test_someone_without_history_is_refused(self) -> None:
        unknown = self.players.model_copy(update={"starter": 999_999})
        with self.assertRaisesRegex(ValueError, "999999"):
            recommend.lineup_rows(self.past, unknown, True, 2030)

    def test_fast_draws_have_the_exact_mean_and_covariance(self) -> None:
        cells = hitter_model.group_cells(self.past)
        layout = hitter_model.build_layout(cells, True)
        fit = hitter_model.fit_step(cells, "strikeout", layout, DRIFT)
        nine = recommend.lineup_rows(self.past, self.players, True, 2030)
        rows, _ = engine_checks.matchup_rows(nine, True)
        design = layout.design(rows).toarray()
        precision = fit.design.T @ fit.design.multiply(fit.weights[:, None])
        exact = design @ np.linalg.solve((precision + fit.prior.T @ fit.prior).toarray(), design.T)
        odds = fit.draw_odds(rows, 200_000, np.random.default_rng(1))
        np.testing.assert_allclose(np.cov(odds.T), exact, atol=0.02 * exact.max())
        np.testing.assert_allclose(odds.mean(axis=0), fit.center + design @ fit.mode, atol=0.005)

    def test_best_order_follows_the_hitters_not_their_entry(self) -> None:
        draws = random_lineups(6, seed=3)
        nine = recommend.lineup_rows(self.past, self.players, True, 2030)
        rules = old_rules()
        found = recommend.recommend(draws, nine, rules)
        shuffle = np.random.default_rng(2).permutation(9)
        again = recommend.recommend(
            draws[:, :, shuffle], nine.iloc[shuffle].reset_index(drop=True), rules
        )
        self.assertEqual(found.order["batter_id"].tolist(), again.order["batter_id"].tolist())
        best = found.order["batter_id"].to_numpy()
        estimate = draws.mean(axis=0)[:, best]
        self.assertAlmostEqual(
            found.runs["best"], float(engine.expected_runs(estimate[None], rules)[0]), places=7
        )
        self.assertEqual(found.runs.idxmax(), "best")
        walks_hits = estimate[0][:, [inputs.FREE, 3, 4, 5, 6]].sum(axis=1)
        np.testing.assert_allclose(found.order["OBP"], walks_hits)

    def test_text_names_everyone_and_flags_thin_history(self) -> None:
        nine = recommend.lineup_rows(self.past, self.players, True, 2030)
        names = NAMES.assign(id=NAMES["id"] - 1)
        found = recommend.recommend(random_lineups(3), nine, old_rules())
        text = recommend.describe(recommend.add_players(found, names, self.past), matchup())
        for number in range(1, 10):
            self.assertIn(f"Hitter {number}", text)
        self.assertIn("close to the league average", text)


if __name__ == "__main__":
    unittest.main()
