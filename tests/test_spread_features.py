"""Tests for src/spreads/spread_features.py: the margin frame, the groups and the leak guard.

Hand-made game histories and feature frames only — no warehouse file.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features import feature_sets
from src.players import bullpen_availability
from src.spreads import spread_features as sf
from src.totals import total_features as tf

SETTINGS = tf.EnvironmentSettings(
    park_seasons=1, park_prior_games=2.0, league_prior_games=4.0, team_prior_games=2.0,
    first_season_league_runs=9.0,
)  # fmt: skip
STARTS = ["2018-06-01 19:00", "2018-06-02 19:00", "2018-06-03 19:00", "2018-05-03 19:00"]


def inputs() -> sf.SpreadInputs:
    """Four 2018 games of team 1 at home to team 2: a win, a shortened game, a loss, a May game."""
    history = pd.DataFrame(
        {
            "game_pk": [10, 11, 12, 13],
            "season": 2018,
            "game_start": pd.to_datetime(STARTS),
            "home_team_id": 1,
            "away_team_id": 2,
            "home_score": [5, 2, 1, 7],
            "away_score": [3, 1, 4, 1],
            "is_regulation": [True, False, True, True],
            "park_id": "P",
            "venue_id": 1,
            "is_tie": False,
        }
    )
    history["local_date"] = history["game_start"].dt.date
    game_features = pd.DataFrame(
        {
            "game_pk": [10, 11, 12, 13],
            feature_sets.GAME_ID_COLUMN: [10, 11, 12, 13],
            "game_date": pd.to_datetime(STARTS),
            feature_sets.SEASON_COLUMN: 2018,
            "home_score": [5, 2, 1, 7],
            "away_score": [3, 1, 4, 1],
            "umpire_score": [0.5, np.nan, -0.2, 0.0],
        }
    )
    lineup = pd.DataFrame({"game_pk": [10, 11, 12, 13], "net_matchup_woba": 0.0})
    availability = pd.DataFrame(
        {
            "game_pk": [10, 11, 12, 13],
            **{column: 0.5 for column in bullpen_availability.MODEL_COLUMNS},
            **{column: 0.5 for column in tf.BULLPEN_AVAILABILITY_LEVELS},
        }
    )
    stats = pd.DataFrame({"game_pk": [10, 11, 12], **{c: 4.0 for c in tf.BULLPEN_STAT_LEVELS}})
    weather = pd.DataFrame({"game_pk": [10], "temperature_f": [80.0], "is_dome": [0.0]})
    compact = pd.DataFrame(
        {"game_pk": [10, 11, 12, 13], **{column: 0.25 for column in sf.COMPACT_EXTRA_COLUMNS}}
    )
    totals = tf.TotalInputs(game_features, lineup, availability, stats, weather, history)
    return sf.SpreadInputs(totals, compact)


class TestFrame(unittest.TestCase):
    def test_the_frame_keeps_regulation_summer_games_with_their_margin(self) -> None:
        frame = sf.prepare_spread_frame(inputs(), settings=SETTINGS)
        self.assertEqual(frame["game_pk"].tolist(), [10, 12])  # May and the shortened game out
        self.assertEqual(frame[sf.MARGIN_COLUMN].tolist(), [2, -3])
        self.assertEqual(list(frame.index), [0, 2])  # the V2 frame's own index
        for column in (*sf.BUILT_COLUMNS, "umpire_score", *bullpen_availability.MODEL_COLUMNS):
            self.assertIn(column, frame.columns)
        self.assertEqual(frame["elo_logit"].tolist(), [0.25, 0.25])

    def test_run_rate_differences_use_earlier_regulation_games_only(self) -> None:
        frame = sf.prepare_spread_frame(inputs(), settings=SETTINGS).set_index("game_pk")
        environment = tf.environment_features(
            inputs().totals.history, inputs().totals.weather, SETTINGS
        ).set_index("game_pk")
        for game in (10, 12):
            row = environment.loc[game]
            self.assertAlmostEqual(
                frame.at[game, "runs_scored_pg_diff"],
                row["home_runs_scored_pg"] - row["away_runs_scored_pg"],
            )
            self.assertAlmostEqual(
                frame.at[game, "runs_allowed_pg_diff"],
                row["home_runs_allowed_pg"] - row["away_runs_allowed_pg"],
            )
        # before game 12, team 1 has two counted games (the May win 7-1 and the 5-3 win; the
        # shortened game does not count): scored 12, allowed 4; team 2 the mirror image. With a
        # prior of 2 games at half the league level L each rate is (runs + L) / 4, so the
        # differences are (12 - 4) / 4 and (4 - 12) / 4 whatever L is
        self.assertAlmostEqual(frame.at[12, "runs_scored_pg_diff"], 2.0)
        self.assertAlmostEqual(frame.at[12, "runs_allowed_pg_diff"], -2.0)

    def test_a_games_own_result_never_moves_its_inputs(self) -> None:
        changed = inputs()
        history = changed.totals.history.copy()
        history.loc[history["game_pk"] == 12, "home_score"] = 15
        totals = changed.totals._replace(history=history)
        before = sf.prepare_spread_frame(inputs(), settings=SETTINGS).set_index("game_pk")
        after = sf.prepare_spread_frame(
            sf.SpreadInputs(totals, changed.compact), settings=SETTINGS
        ).set_index("game_pk")
        columns = [*sf.RUN_RATE_DIFF_COLUMNS, "park_run_effect", "league_runs_pg"]
        pd.testing.assert_frame_equal(before.loc[[12], columns], after.loc[[12], columns])


class TestFeatureSet(unittest.TestCase):
    def test_groups_and_the_feature_set(self) -> None:
        v2 = ["x_diff", "elo_prob_home", "umpire_score"]
        chosen = sf.build_spread_feature_set(v2, ("v2", "environment"))
        self.assertEqual(chosen.version, "spread")
        # umpire_score sits in both groups and is kept once, in its first place
        self.assertEqual(
            chosen.columns,
            ("x_diff", "elo_prob_home", "umpire_score",
             *(c for c in sf.ENVIRONMENT_COLUMNS if c != "umpire_score")),
        )  # fmt: skip
        everything = sf.build_spread_feature_set(v2)
        self.assertEqual(everything.columns[3:5], sf.RUN_RATE_DIFF_COLUMNS)

    def test_the_guard_refuses_results_and_market_columns_even_when_exempt(self) -> None:
        allowed = frozenset({"x_diff"})
        for column in (
            "home_score", sf.MARGIN_COLUMN, "is_win_home", "spread_close_home_spread",
            "spread_open_home_spread", "total_close_total", "close_home_prob_novig",
        ):  # fmt: skip
            feature_set = feature_sets.FeatureSet(version="spread", columns=("x_diff", column))
            with self.assertRaisesRegex(feature_sets.FeatureLeakageError, column):
                sf.require_pre_game_spread_features(feature_set, allowed, [column])
        unknown = feature_sets.FeatureSet(version="spread", columns=("x_diff", "mystery"))
        with self.assertRaisesRegex(feature_sets.FeatureLeakageError, "mystery"):
            sf.require_pre_game_spread_features(unknown, allowed, [])
        sf.require_pre_game_spread_features(unknown, allowed, ["mystery"])

    def test_exemptions_cover_the_other_tables_only(self) -> None:
        exempt = set(sf.exempt_columns(inputs()))
        self.assertIn("net_matchup_woba", exempt)  # platinum.lineup_features
        self.assertIn("bp_rested_share_diff", exempt)  # gold.bullpen_availability
        self.assertTrue(set(sf.COMPACT_EXTRA_COLUMNS) <= exempt)
        self.assertNotIn("umpire_score", exempt)  # a game_features column: on the allowlist
        self.assertTrue(set(sf.COMPACT_SPREAD_COLUMNS) >= set(sf.COMPACT_EXTRA_COLUMNS))

    def test_the_v2_builder_refuses_the_spread_version(self) -> None:
        with self.assertRaisesRegex(ValueError, "spread_features"):
            feature_sets.build_feature_set("spread")


if __name__ == "__main__":
    unittest.main()
