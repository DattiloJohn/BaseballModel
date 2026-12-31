"""Tests for src/pitch_metrics/pitch_plus (Stuff+ / Location+).

Synthetic in-memory DuckDB with hand-checkable arithmetic; no warehouse. Covered independently:

* the leakage-safe rolling SQL: manual rolling means, first start NULL, season reset
  while career spans, no duplicate grain;
* the per-pitch feature SQL: handedness mirroring, the as-of fastball reference, outcome
  classes and the approach-angle residual;
* run-value pricing, the plus scale against earlier dates and the walk-rate yardstick;
* the starter-only per-start join and the quality gates;
* the pipeline join (``data_pipeline.add_starter_stuff_plus``).
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON, frozen_categories
from src.core.single_thread import single_threaded
from src.features import data_pipeline as dp
from src.pitch_metrics import pitch_plus as pp
from src.statcast.pitch_trajectory import PLATE_AT_MIDDLE_FIRST_SEASON
from tests.support import create_game_spine, create_table, front_minus_middle_ft, query_int


# ---------------------------------------------------------------------------
# 1. Rolling SQL
# ---------------------------------------------------------------------------
def _pitcher_games() -> pd.DataFrame:
    """gold.pitcher_game_plus for one starter across two seasons plus a one-start pitcher.

    Pitcher 1: 2021 stuff_plus [100, 110, 120, 130]; 2022 [200, 210]; location = stuff - 5.
    Pitcher 2: a single 2021 start, so every rolling value is NULL.
    """

    def start(
        pitcher_id: int, game_pk: int, game_date: pd.Timestamp, season: int, stuff: float
    ) -> dict[str, object]:
        return {
            "pitcher_id": pitcher_id,
            "game_pk": game_pk,
            "game_date": game_date,
            "season": season,
            "is_home": pitcher_id == 1,
            "stuff_plus": stuff,
            "location_plus": stuff - 5,
            "pitches": 90,
        }

    opening_day_2021, opening_day_2022 = pd.Timestamp("2021-04-01"), pd.Timestamp("2022-04-01")
    rows = [
        start(1, 100 + index, opening_day_2021 + pd.Timedelta(days=index), 2021, stuff)
        for index, stuff in enumerate([100.0, 110.0, 120.0, 130.0])
    ]
    rows += [
        start(1, 200 + index, opening_day_2022 + pd.Timedelta(days=index), 2022, stuff)
        for index, stuff in enumerate([200.0, 210.0])
    ]
    rows.append(start(2, 300, opening_day_2021, 2021, 55.0))
    return pd.DataFrame(rows)


class TestRollingPlus(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA gold")
        create_table(self.connection, "gold.pitcher_game_plus", _pitcher_games())
        create_game_spine(self.connection, _pitcher_games())
        pp.build_pitcher_rolling_plus_metrics(self.connection)
        self.rolling = self.connection.execute(
            "SELECT * FROM gold.pitcher_rolling_plus_metrics "
            "ORDER BY pitcher_id, season, game_date, game_pk"
        ).df()
        self.first_pitcher = self.rolling[self.rolling["pitcher_id"] == 1].reset_index(drop=True)

    def tearDown(self) -> None:
        self.connection.close()

    def _first_pitcher_column(self, column: str) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        return self.first_pitcher[column].to_numpy(dtype=float)

    def test_first_career_start_is_all_null(self) -> None:
        for suffix in ("3", "5", "10", "season", "career"):
            column = f"rolling_stuff_plus_{suffix}"
            self.assertTrue(np.isnan(self._first_pitcher_column(column)[0]), column)

    def test_rolling_matches_manual_means(self) -> None:
        last_three = self._first_pitcher_column("rolling_stuff_plus_3")
        season = self._first_pitcher_column("rolling_stuff_plus_season")
        self.assertAlmostEqual(last_three[1], 100.0)
        self.assertAlmostEqual(season[1], 100.0)
        self.assertAlmostEqual(last_three[2], 105.0)
        # start 4: last three prior starts are 100, 110, 120 (the current 130 is excluded)
        self.assertAlmostEqual(last_three[3], 110.0)
        self.assertAlmostEqual(season[3], 110.0)
        self.assertLess(season[3], 130.0)
        self.assertAlmostEqual(self._first_pitcher_column("rolling_location_plus_3")[3], 105.0)

    def test_season_reset_and_career_span(self) -> None:
        season = self._first_pitcher_column("rolling_stuff_plus_season")
        career = self._first_pitcher_column("rolling_stuff_plus_career")
        self.assertTrue(np.isnan(season[4]))
        self.assertTrue(np.isnan(self._first_pitcher_column("rolling_stuff_plus_3")[4]))
        self.assertAlmostEqual(career[4], 115.0)  # mean(100, 110, 120, 130)
        self.assertAlmostEqual(career[5], 132.0)  # mean(100, 110, 120, 130, 200)
        self.assertAlmostEqual(season[5], 200.0)

    def test_no_duplicate_grain(self) -> None:
        duplicates = query_int(
            self.connection,
            "SELECT count(*) FROM (SELECT pitcher_id, game_pk "
            "FROM gold.pitcher_rolling_plus_metrics GROUP BY 1,2 HAVING count(*)>1)",
        )
        self.assertEqual(duplicates, 0)

    def test_single_start_pitcher_is_null(self) -> None:
        second_pitcher = self.rolling[self.rolling["pitcher_id"] == 2]
        self.assertEqual(len(second_pitcher), 1)
        self.assertTrue(second_pitcher["rolling_stuff_plus_career"].isna().all())


# ---------------------------------------------------------------------------
# 2. Per-pitch feature SQL
# ---------------------------------------------------------------------------
_SHARED_PITCH_FIELDS: dict[str, object] = {
    "game_pk": 1,
    "at_bat_number": 1,
    "game_year": 2021,
    "balls": 1,
    "strikes": 2,
    "delta_run_exp": -0.1,
    "release_spin_rate": 2200.0,
    "spin_axis": 210.0,
    "release_extension": 6.0,
    "release_pos_y": 54.5,
    "release_pos_z": 6.0,
    "sz_top": 3.4,
    "sz_bot": 1.6,
    "description": "called_strike",
    "estimated_woba_using_speedangle": None,
    "vx0": 3.0,
    "vy0": -133.0,
    "vz0": -4.0,
    "ax": -8.0,
    "ay": 27.0,
    "az": -16.0,
}
"""A plausible right-handed four-seamer's trajectory and outcome fields."""


def _pitch(**fields: object) -> dict[str, object]:
    return {**_SHARED_PITCH_FIELDS, **fields}


def _mixed_pitches() -> list[dict[str, object]]:
    """A RHP with two four-seamers and a LHP with a sinker (its fastball) and a changeup."""
    columns = (
        "pitcher", "p_throws", "stand", "pitch_type", "release_speed",
        "pfx_x", "pfx_z", "release_pos_x", "plate_x", "plate_z",
    )  # fmt: skip
    rows = [
        (10, "R", "R", "FF", 95.0, 8.0, 15.0, -2.0, 0.5, 2.5),
        (10, "R", "R", "FF", 97.0, 10.0, 17.0, -2.0, 0.5, 2.5),
        (20, "L", "L", "SI", 93.0, -10.0, 8.0, 2.0, -0.4, 2.0),
        (20, "L", "L", "CH", 85.0, -14.0, 4.0, 2.0, -0.4, 2.0),
    ]
    return [_pitch(**dict(zip(columns, row, strict=True))) for row in rows]


def _pitch_features(
    rows: list[dict[str, object]],
    starts: dict[int, str] | None = None,
    counted: str = "TRUE",
) -> pd.DataFrame:
    """Feature rows for ``rows``, which are numbered as consecutive pitches of one at-bat.

    Game ``n`` starts on April ``n`` of its season unless ``starts`` gives its date.
    """
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE SCHEMA silver")
    pitches = pd.DataFrame(rows)
    if "pitch_number" not in pitches:
        pitches["pitch_number"] = range(1, len(pitches) + 1)
    create_table(connection, "silver.pitches", pitches)
    games = pitches[["game_pk", "game_year"]].drop_duplicates("game_pk")
    games["game_date"] = [
        (starts or {}).get(game, f"{year}-04-{game % 28 + 1:02d}")
        for game, year in zip(games["game_pk"], games["game_year"], strict=True)
    ]
    create_game_spine(connection, games)
    features = connection.execute(pp.pitch_features_sql(counted)).df()
    connection.close()
    return features


class TestPitchFeaturesSql(unittest.TestCase):
    def setUp(self) -> None:
        features = _pitch_features(_mixed_pitches())
        self.hard_four_seamer = features[
            (features["pitch_type"] == "FF") & (features["velo"] == 97.0)
        ].iloc[0]
        self.changeup = features[features["pitch_type"] == "CH"].iloc[0]

    def test_movement_is_mirrored_by_pitcher_hand(self) -> None:
        self.assertAlmostEqual(self.hard_four_seamer["pfx_x_adj"], 10.0)
        self.assertAlmostEqual(self.changeup["pfx_x_adj"], 14.0)

    def test_plate_x_is_mirrored_by_batter_stand(self) -> None:
        self.assertAlmostEqual(self.changeup["plate_x_adj"], 0.4)

    def test_velocity_difference_from_own_fastball(self) -> None:
        self.assertAlmostEqual(self.changeup["velo_diff_fb"], -8.0, places=4)  # 85 vs SI 93
        self.assertAlmostEqual(self.hard_four_seamer["velo_diff_fb"], 1.0, places=4)  # 97 vs 96

    def test_plate_height_is_normalised_to_the_zone(self) -> None:
        self.assertAlmostEqual(self.hard_four_seamer["plate_z_norm"], 0.5, places=4)


class TestArsenalFeatures(unittest.TestCase):
    """30 four-seamers and 20 changeups form the arsenal; a lone slider is too rare to count."""

    def setUp(self) -> None:
        template = _mixed_pitches()[0]
        rows = (
            [template | {"pitch_type": "FF", "release_speed": 95.0, "pfx_x": 0.5, "pfx_z": 1.3}]
            * 30
            + [template | {"pitch_type": "CH", "release_speed": 86.0, "pfx_x": 1.2, "pfx_z": 0.5}]
            * 20
            + [template | {"pitch_type": "SL", "release_speed": 85.0, "pfx_x": -0.2, "pfx_z": 0.1}]
        )
        features = _pitch_features(rows)
        self.four_seamer = features[features["pitch_type"] == "FF"].iloc[0]
        self.slider = features[features["pitch_type"] == "SL"].iloc[0]

    def test_rare_types_do_not_join_the_arsenal(self) -> None:
        self.assertEqual(self.four_seamer["arsenal_types"], 2)

    def test_spreads_are_usage_weighted(self) -> None:
        # velocity: 60% at 95, 40% at 86 -> sd = 9 * sqrt(0.6 * 0.4)
        self.assertAlmostEqual(
            float(self.four_seamer["arsenal_velo_spread"]), 9 * 0.24**0.5, places=4
        )
        movement = 12 * (0.24 * (0.7**2 + 0.8**2)) ** 0.5
        self.assertAlmostEqual(float(self.four_seamer["arsenal_move_spread"]), movement, places=4)

    def test_nearest_other_type(self) -> None:
        self.assertAlmostEqual(
            float(self.four_seamer["nearest_move_gap"]), 12 * (0.7**2 + 0.8**2) ** 0.5, places=4
        )
        self.assertAlmostEqual(float(self.four_seamer["nearest_velo_gap"]), 9.0, places=4)
        # the rare slider is still placed against the arsenal: closest by movement (1.39 ft vs
        # 1.46 ft to the changeup) is the four-seamer
        self.assertAlmostEqual(float(self.slider["nearest_velo_gap"]), -10.0, places=4)


class TestPitchGroups(unittest.TestCase):
    def test_types_map_to_their_group_and_the_rest_to_offspeed(self) -> None:
        groups = pp.pitch_groups(pd.Series(["FF", "SI", "ST", "KC", "CH", "FS", "KN", "UN"]))
        self.assertEqual(
            groups.tolist(),
            [
                "fastball",
                "fastball",
                "breaking",
                "breaking",
                "offspeed",
                "offspeed",
                "offspeed",
                "offspeed",
            ],
        )


class TestOutcomeClasses(unittest.TestCase):
    """Every competitive description maps to one class; non-competitive pitches drop out."""

    def _classify(self, descriptions: list[str], xwoba: float | None = None) -> pd.DataFrame:
        template = _mixed_pitches()[0]
        rows = [
            {**template, "description": description, "estimated_woba_using_speedangle": xwoba}
            for description in descriptions
        ]
        return _pitch_features(rows)

    def test_every_class_maps(self) -> None:
        descriptions = [
            description
            for descriptions in pp.DESCRIPTIONS_BY_OUTCOME.values()
            for description in descriptions
        ]
        features = self._classify(descriptions)
        self.assertEqual(len(features), len(descriptions))
        self.assertEqual(set(features["outcome_class"]), set(pp.OUTCOME_CLASSES))

    def test_bunts_and_pitchouts_are_excluded(self) -> None:
        self.assertEqual(len(self._classify(list(pp.EXCLUDED_DESCRIPTIONS))), 0)

    def test_hit_by_pitch_folds_into_ball(self) -> None:
        self.assertEqual(self._classify(["hit_by_pitch"])["outcome_class"].iloc[0], "ball")

    def test_xwoba_contact_only_on_balls_in_play(self) -> None:
        # a real xwOBA on every row exercises the CASE's THEN branch in both directions
        features = self._classify(["called_strike", "hit_into_play"], xwoba=0.412)
        xwoba_by_class = dict(
            zip(features["outcome_class"], features["xwoba_contact"], strict=True)
        )
        self.assertTrue(pd.isna(xwoba_by_class["called_strike"]))
        self.assertAlmostEqual(float(xwoba_by_class["in_play"]), 0.412)


class TestApproachAngle(unittest.TestCase):
    """VAA is a pure trajectory quantity; the residual strips its location component."""

    def test_raw_vaa_is_independent_of_plate_height(self) -> None:
        # Two rows differing only in plate_z, inside one 3-inch bin: equal raw angles in a
        # shared bin mean both residuals are exactly zero.
        lower = _mixed_pitches()[0] | {"plate_z": 2.50}
        higher = _mixed_pitches()[0] | {"plate_z": 2.51}
        features = _pitch_features([lower, higher])
        self.assertAlmostEqual(float(features["vaa_adj"].iloc[0]), 0.0, places=12)
        self.assertAlmostEqual(float(features["vaa_adj"].iloc[1]), 0.0, places=12)

    def test_steeper_pitch_has_negative_residual(self) -> None:
        reference = _mixed_pitches()[0] | {"plate_z": 2.50}
        steeper = reference | {"vz0": float(str(reference["vz0"])) - 4.0}
        features = _pitch_features([reference, steeper])
        self.assertLess(float(features["vaa_adj"].iloc[1]), 0.0)

    def test_residuals_cancel_at_the_bin_mean(self) -> None:
        flatter = _mixed_pitches()[0] | {"plate_z": 2.5, "vz0": -3.0}
        steeper = _mixed_pitches()[0] | {"plate_z": 2.5, "vz0": -5.0}
        features = _pitch_features([flatter, steeper])
        self.assertAlmostEqual(float(features["vaa_adj"].sum()), 0.0, places=9)
        self.assertGreater(float(features["vaa_adj"].iloc[0]), 0.0)


def _flight_referenced_both_ways() -> list[dict[str, object]]:
    """One flight as 2016 stores it (velocity at release) and as 2017 does (velocity at 50 ft)."""
    at_release = _mixed_pitches()[0] | {"game_year": 2016, "plate_z": 2.5}
    vy, ay, ry = (float(str(at_release[key])) for key in ("vy0", "ay", "release_pos_y"))
    to_50_ft = min(root for root in np.roots([0.5 * ay, vy, ry - 50.0]).real if root > 0)
    at_50_ft = at_release | {"game_pk": 2, "game_year": 2017}
    for axis in "xyz":
        velocity, acceleration = (float(str(at_release[f"{k}{axis}{s}"])) for k, s in
                                  (("v", "0"), ("a", "")))  # fmt: skip
        at_50_ft[f"v{axis}0"] = velocity + acceleration * float(to_50_ft)
    return [at_release, at_50_ft]


class TestFitReferencedAtRelease(unittest.TestCase):
    """The 2016 fit starts at the release point; every angle must still be taken at the plate."""

    def test_a_2016_pitch_grades_like_the_same_flight_in_2017(self) -> None:
        features = _pitch_features(_flight_referenced_both_ways())
        for column in ("vaa_adj", "haa_adj", "spin_eff"):
            self.assertAlmostEqual(
                float(features[column].iloc[0]), float(features[column].iloc[1]), places=9
            )

    def test_a_2016_pitch_without_a_release_distance_has_no_angle(self) -> None:
        unknown = _flight_referenced_both_ways()[0] | {"release_pos_y": None}
        known = _flight_referenced_both_ways()[1]
        features = _pitch_features([unknown, known])
        self.assertTrue(pd.isna(features["vaa_adj"].iloc[0]))
        self.assertFalse(pd.isna(features["vaa_adj"].iloc[1]))


# ---------------------------------------------------------------------------
# 3. Run-value pricing and the plus scale
# ---------------------------------------------------------------------------
def _run_value_tables() -> pp.RunValueTables:
    by_count_rows = [
        {"balls": balls, "strikes": strikes, "outcome_class": outcome, "run_value": value}
        for balls, strikes, offset in ((0, 0, 0.0), (3, 0, 0.1))
        for outcome, value in (("ball", 0.05 + offset), ("in_play", 0.02 + offset))
    ]
    return pp.RunValueTables(
        by_outcome={"ball": 0.06, "in_play": 0.04},
        by_count_and_outcome=pd.DataFrame(by_count_rows),
        contact_intercept_by_count=pd.DataFrame(
            {"balls": [0, 3], "strikes": [0, 0], "contact_intercept": [-0.2, -0.1]}
        ),
        contact_intercept=-0.18,
        contact_slope=0.85,
    )


class TestRunValuePricing(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = pd.DataFrame({"balls": [3, 0], "strikes": [0, 0]})
        self.tables = _run_value_tables()

    def test_count_free_prices_ignore_the_count(self) -> None:
        prices = pp.row_run_values(self.rows, ["ball", "in_play"], self.tables, count_aware=False)
        self.assertEqual(prices.by_class["ball"].tolist(), [0.06, 0.06])
        self.assertEqual(prices.contact_intercepts.tolist(), [-0.18, -0.18])

    def test_count_aware_prices_follow_each_row_count(self) -> None:
        prices = pp.row_run_values(self.rows, ["ball", "in_play"], self.tables, count_aware=True)
        np.testing.assert_allclose(prices.by_class["ball"], [0.15, 0.05])
        np.testing.assert_allclose(prices.by_class["in_play"], [0.12, 0.02])
        np.testing.assert_allclose(prices.contact_intercepts, [-0.1, -0.2])

    def test_unpriced_count_raises(self) -> None:
        unknown_count = pd.DataFrame({"balls": [2], "strikes": [2]})
        with self.assertRaisesRegex(ValueError, "missing run value"):
            pp.row_run_values(unknown_count, ["ball"], self.tables, count_aware=True)

    def test_graders_use_disjoint_features(self) -> None:
        self.assertFalse(set(pp.STUFF_FEATURES) & set(pp.LOCATION_FEATURES))
        self.assertEqual(pp.STUFF_GRADER.feature_columns()[-1], "pitch_type")
        self.assertTrue(pp.LOCATION_GRADER.count_aware)
        self.assertFalse(pp.STUFF_GRADER.count_aware)


def _graded(rows: list[tuple[int, str, float]], uncounted: int = -1) -> pd.DataFrame:
    """Scale inputs from ``(season, date, raw grade)`` rows; row ``uncounted`` measures nothing."""
    frame = pd.DataFrame(rows, columns=["season", "date", "raw"])
    frame["game_start"] = pd.to_datetime(frame["date"] + " 19:05")
    frame["counted"] = frame.index != uncounted
    return frame


def _scaled(frame: pd.DataFrame, prior: int = 2) -> NDArray[np.float64]:
    with patch.object(pp, "SCALE_PRIOR_PITCHES", prior):
        return pp.to_date_plus_scale(frame["raw"].to_numpy(dtype="float64"), frame)


_TWO_SEASONS: list[tuple[int, str, float]] = [
    (2021, "2021-04-01", 1.0),
    (2021, "2021-04-02", 3.0),  # 2021: mean 2, population SD 1
    (2022, "2022-04-01", 4.0),
    (2022, "2022-04-01", 6.0),
    (2022, "2022-04-02", 5.0),
]


class TestToDatePlusScale(unittest.TestCase):
    def test_opening_day_is_measured_against_the_previous_season(self) -> None:
        scaled = _scaled(_graded(_TWO_SEASONS))
        np.testing.assert_allclose(scaled[2:4], [120.0, 140.0])

    def test_later_days_blend_earlier_dates_with_the_previous_season(self) -> None:
        # two prior pitches (mean 2, mean square 5) plus the earlier date's 4 and 6
        mean = (4 + 6 + 2 * 2.0) / 4
        spread = ((16 + 36 + 2 * 5.0) / 4 - mean**2) ** 0.5
        self.assertAlmostEqual(_scaled(_graded(_TWO_SEASONS))[4], 100 + 10 * (5 - mean) / spread)

    def test_the_first_season_starts_from_its_own_figures(self) -> None:
        np.testing.assert_allclose(_scaled(_graded(_TWO_SEASONS))[:1], [90.0])

    def test_a_later_date_never_moves_an_earlier_grade(self) -> None:
        longer = [*_TWO_SEASONS, (2022, "2022-04-03", 50.0)]
        np.testing.assert_array_equal(_scaled(_graded(longer))[:5], _scaled(_graded(_TWO_SEASONS)))

    def test_a_days_own_pitches_do_not_measure_each_other(self) -> None:
        changed = list(_TWO_SEASONS)
        changed[3] = (2022, "2022-04-01", 60.0)
        np.testing.assert_array_equal(
            _scaled(_graded(changed))[2], _scaled(_graded(_TWO_SEASONS))[2]
        )

    def test_an_uncounted_game_measures_nothing(self) -> None:
        without = _scaled(_graded([row for index, row in enumerate(_TWO_SEASONS) if index != 3]))
        with_uncounted = _scaled(_graded(_TWO_SEASONS, uncounted=3))
        self.assertEqual(with_uncounted[4], without[3])
        self.assertAlmostEqual(with_uncounted[3], 140.0)  # still graded

    def test_nan_grades_stay_nan_and_measure_nothing(self) -> None:
        rows = [*_TWO_SEASONS[:3], (2022, "2022-04-01", np.nan), _TWO_SEASONS[4]]
        scaled = _scaled(_graded(rows))
        self.assertTrue(np.isnan(scaled[3]))
        self.assertEqual(scaled[4], _scaled(_graded(_TWO_SEASONS, uncounted=3))[4])


# ---------------------------------------------------------------------------
# Fastball reference
# ---------------------------------------------------------------------------
def _fastballs(
    game: int, speed: float, count: int = 1, year: int = 2021, stand: str = "R"
) -> list[dict[str, object]]:
    """``count`` identical right-handed four-seamers of pitcher 10 in one game."""
    base = _mixed_pitches()[0] | {
        "game_pk": game,
        "game_year": year,
        "release_speed": speed,
        "stand": stand,
    }
    return [dict(base) for _ in range(count)]


def _differences(
    rows: list[dict[str, object]],
    column: str = "velo_diff_fb",
    **options: str | dict[int, str],
) -> dict[int, float]:
    """``column`` of each game's first pitch (identical pitches share it)."""
    features = _pitch_features(rows, **options)  # type: ignore[arg-type]
    firsts = features.drop_duplicates("game_pk")
    return dict(zip(firsts["game_pk"].tolist(), firsts[column].tolist(), strict=True))


class TestFastballReference(unittest.TestCase):
    def test_the_reference_runs_through_the_current_game(self) -> None:
        rows = _fastballs(1, 90.0, 30) + _fastballs(2, 96.0, 30)
        self.assertEqual(_differences(rows), {1: 0.0, 2: 3.0})

    def test_a_later_start_leaves_earlier_features_identical(self) -> None:
        rows = _fastballs(1, 90.0, 30) + _fastballs(2, 96.0, 30)
        longer = rows + _fastballs(3, 80.0, 30)
        before = _pitch_features(rows)
        after = _pitch_features(longer)
        pd.testing.assert_frame_equal(after[after["game_pk"] < 3], before)

    def test_too_few_fastballs_fall_back_to_the_latest_earlier_season(self) -> None:
        rows = (
            _fastballs(1, 99.0, 40, year=2018)
            + _fastballs(2, 96.0, 40, year=2019)
            + _fastballs(3, 90.0, 29, year=2021)
        )
        self.assertAlmostEqual(_differences(rows)[3], -6.0, places=4)
        enough = rows + _fastballs(4, 90.0, 1, year=2021)
        self.assertAlmostEqual(_differences(enough)[4], 0.0, places=4)

    def test_without_an_earlier_season_a_few_fastballs_are_used(self) -> None:
        rows = _fastballs(1, 95.0) + _fastballs(2, 97.0)
        self.assertEqual(_differences(rows), {1: 0.0, 2: 1.0})

    def test_games_run_in_first_pitch_order_not_game_number(self) -> None:
        rows = _fastballs(1, 96.0, 30) + _fastballs(2, 90.0, 30)
        starts = {1: "2021-05-02", 2: "2021-05-01"}
        self.assertEqual(_differences(rows, starts=starts), {1: 3.0, 2: 0.0})

    def test_a_game_finished_later_enters_no_later_reference(self) -> None:
        rows = _fastballs(1, 90.0, 30) + _fastballs(2, 100.0, 30) + _fastballs(3, 96.0, 30)
        differences = _differences(rows, counted="p.game_pk <> 2")
        self.assertEqual(differences[2], 5.0)  # its own pitches still refer to themselves
        self.assertEqual(differences[3], 3.0)

    def test_each_batter_side_has_its_own_reference(self) -> None:
        rows = _fastballs(1, 90.0, 30, stand="R") + _fastballs(1, 96.0, 30, stand="L")
        features = _pitch_features(rows).iloc[0]
        self.assertEqual(float(features["velo_diff_fb_same"]), 0.0)
        self.assertEqual(float(features["velo_diff_fb_opp"]), -6.0)
        self.assertEqual(float(features["velo_diff_fb"]), -3.0)

    def test_features_do_not_depend_on_the_order_rows_are_stored_in(self) -> None:
        rng = np.random.default_rng(4)
        rows = [
            row
            | {
                "at_bat_number": number,
                "release_speed": round(float(rng.normal(94, 2)), 1),
                "pfx_x": round(float(rng.normal(0.6, 0.3)), 2),
                "vz0": float(rng.normal(-4.5, 0.8)),
                "plate_z": 2.5,
            }
            for number, row in enumerate(_fastballs(1, 94.0, 400))
        ]
        shuffled = [rows[index] for index in rng.permutation(len(rows))]
        for row in rows:
            row["pitch_number"] = 1
        pd.testing.assert_frame_equal(
            _pitch_features(shuffled), _pitch_features(rows), check_exact=True
        )

    def test_a_pitcher_without_a_fastball_refers_to_himself(self) -> None:
        changeup = _mixed_pitches()[0] | {"pitch_type": "CH"}
        self.assertEqual(float(_pitch_features([changeup])["velo_diff_fb"].iloc[0]), 0.0)


# ---------------------------------------------------------------------------
# 4. Per-start join and quality gates
# ---------------------------------------------------------------------------
class TestPitcherGamePlusSql(unittest.TestCase):
    def test_only_starts_are_kept_with_their_side(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver")
        create_table(
            connection,
            "silver.games",
            pd.DataFrame({"game_pk": [1], "local_date": ["2021-04-01"], "season": [2021]}),
        )
        create_table(
            connection,
            "silver.game_boxscore",
            pd.DataFrame({"game_pk": [1], "homeSP_ID": [10], "awaySP_ID": [20]}),
        )
        grades = pd.DataFrame(
            {
                "pitcher": [10, 20, 30],  # 30 pitched in relief
                "game_pk": [1, 1, 1],
                "stuff_plus": [101.234, 99.0, 150.0],
                "location_plus": [98.0, 102.0, 150.0],
                "pitches": [95, 88, 12],
            }
        )
        connection.register("_grades", grades)
        starts = connection.execute(pp.pitcher_game_plus_sql("_grades")).df()
        connection.close()
        self.assertEqual(starts["pitcher_id"].tolist(), [10, 20])
        self.assertEqual(starts["is_home"].tolist(), [True, False])
        self.assertEqual(starts["stuff_plus"].tolist(), [101.23, 99.0])


class TestQualityRules(unittest.TestCase):
    def _report(self, correlation: float | None) -> pp.PitchPlusQualityReport:
        return pp.PitchPlusQualityReport(
            game_rows=10,
            rolling_rows=10,
            pitchers=2,
            duplicate_game_rows=0,
            duplicate_rolling_rows=0,
            first_start_with_rolling_value=0,
            season_reset_broken=0,
            mean_stuff_plus=100.0,
            mean_location_plus=100.0,
            stuff_vs_xwoba_allowed=correlation,
            seasons_with_mean_out_of_band=0,
        )

    def _failed_checks(self, correlation: float | None) -> list[str]:
        return [
            rule.check_name
            for rule in pp.quality_rules(self._report(correlation))
            if not rule.passed
        ]

    def test_healthy_report_passes(self) -> None:
        self.assertEqual(self._failed_checks(-0.3), [])

    def test_stuff_must_track_fewer_runs_allowed(self) -> None:
        self.assertEqual(self._failed_checks(0.0), ["stuff_vs_xwoba_allowed"])
        self.assertEqual(self._failed_checks(None), ["stuff_vs_xwoba_allowed"])


class TestWalkRateYardstick(unittest.TestCase):
    def test_location_plus_and_walk_rate_against_the_next_season(self) -> None:
        # three pitchers, ten starts a season; walks per twenty plate appearances
        walks = {1: (1, 2), 2: (3, 3), 3: (6, 5)}
        location = {1: (110.0, 100.0), 2: (100.0, 100.0), 3: (95.0, 100.0)}
        starts, pitches = [], []
        for pitcher, per_season in walks.items():
            for season, count, grade in zip(
                (2021, 2022), per_season, location[pitcher], strict=True
            ):
                for start in range(10):
                    game = pitcher * 10_000 + season * 100 + start
                    starts.append((pitcher, game, f"{season}-05-01", season, grade, grade))
                    events = ["walk"] * count + ["field_out"] * (20 - count)
                    # unequal numbers of non-plate-appearances, so counting them would show
                    extras = ["intent_walk"] * (4 * count) + ["truncated_pa", None]
                    pitches += [(game, pitcher, event) for event in [*events, *extras]]
        connection = duckdb.connect(":memory:")
        for schema in ("gold", "silver"):
            connection.execute(f"CREATE SCHEMA {schema}")
        create_table(
            connection,
            "gold.pitcher_game_plus",
            pd.DataFrame(
                starts,
                columns=[
                    "pitcher_id",
                    "game_pk",
                    "game_date",
                    "season",
                    "stuff_plus",
                    "location_plus",
                ],
            ),
        )
        create_table(
            connection,
            "gold.pitcher_game_stats",
            pd.DataFrame(
                {"mlbam_id": [1], "season": [2021], "game_pk": [1], "xwoba_allowed_std": [0.3]}
            ),
        )
        create_table(
            connection,
            "silver.pitches",
            pd.DataFrame(pitches, columns=["game_pk", "pitcher", "events"]),
        )
        result = pp.benchmark(connection)
        connection.close()
        now, following = [0.05, 0.15, 0.30], [0.10, 0.15, 0.25]
        grades = [110.0, 100.0, 95.0]
        self.assertEqual(result.walk_pitcher_seasons, 3)
        self.assertEqual(
            result.location_vs_next_walk_rate,
            round(float(np.corrcoef(grades, following)[0, 1]), 4),
        )
        self.assertEqual(
            result.walk_rate_vs_next_walk_rate,
            round(float(np.corrcoef(now, following)[0, 1]), 4),
        )


# ---------------------------------------------------------------------------
# 5. Pipeline join
# ---------------------------------------------------------------------------
class TestAddStarterStuffPlus(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA gold")

        def starter(
            pitcher_id: int, is_home: bool, stuff: float, location: float
        ) -> dict[str, object]:
            row: dict[str, object] = {
                "pitcher_id": pitcher_id,
                "game_pk": 100,
                "game_date": pd.Timestamp("2021-04-05"),
                "season": 2021,
                "is_home": is_home,
            }
            for suffix in ("3", "5", "10", "season", "career"):
                row[f"rolling_stuff_plus_{suffix}"] = stuff
                row[f"rolling_location_plus_{suffix}"] = location
            return row

        create_table(
            self.connection,
            "gold.pitcher_rolling_plus_metrics",
            pd.DataFrame([starter(1, True, 110.0, 105.0), starter(2, False, 90.0, 95.0)]),
        )
        self.raw_games = pd.DataFrame(
            [{"game_id": "g1", "game_pk": 100, "homeSP_ID": 1, "awaySP_ID": 2}]
        )
        self.game_features = self.raw_games[["game_id"]].copy()

    def tearDown(self) -> None:
        self.connection.close()

    def test_home_away_mapping_and_difference(self) -> None:
        joined = dp.add_starter_stuff_plus(
            self.game_features.copy(), self.raw_games, connection=self.connection
        )
        self.assertEqual(len(joined), 1)
        game = joined.iloc[0]
        self.assertAlmostEqual(game["home_SP_stuff_plus_season"], 110.0)
        self.assertAlmostEqual(game["away_SP_stuff_plus_season"], 90.0)
        self.assertAlmostEqual(game["SP_stuff_plus_season_diff"], 20.0)
        self.assertAlmostEqual(game["SP_location_plus_career_diff"], 10.0)

    def test_missing_table_is_a_no_op(self) -> None:
        empty_connection = duckdb.connect(":memory:")
        try:
            joined = dp.add_starter_stuff_plus(
                self.game_features.copy(), self.raw_games, connection=empty_connection
            )
        finally:
            empty_connection.close()
        self.assertNotIn("home_SP_stuff_plus_season", joined.columns)
        self.assertEqual(len(joined), 1)


# ---------------------------------------------------------------------------
# 6. Frozen graders: a later season never changes an earlier grade
# ---------------------------------------------------------------------------
LATER_SEASON = GRADER_LAST_TRAINING_SEASON + 4


class TestFrozenResidualReference(unittest.TestCase):
    def setUp(self) -> None:
        self.flatter = _mixed_pitches()[0] | {"plate_z": 2.5, "vz0": -3.0}
        self.steeper = _mixed_pitches()[0] | {"plate_z": 2.5, "vz0": -5.0}

    def test_a_later_season_never_moves_the_training_residuals(self) -> None:
        later = self.flatter | {"game_pk": 2, "game_year": LATER_SEASON, "vz0": -9.0}
        training_only = _pitch_features([self.flatter, self.steeper])
        with_later = _pitch_features([self.flatter, self.steeper, later])
        np.testing.assert_array_equal(
            with_later["vaa_adj"].to_numpy()[:2], training_only["vaa_adj"].to_numpy()
        )
        # the later pitch is measured against the training-season bin mean
        self.assertLess(float(with_later["vaa_adj"].iloc[2]), float(training_only["vaa_adj"].min()))

    def test_a_bin_never_seen_in_training_has_no_residual(self) -> None:
        later_sweeper = self.flatter | {"game_pk": 2, "game_year": LATER_SEASON, "pitch_type": "ST"}
        features = _pitch_features([self.flatter, self.steeper, later_sweeper])
        self.assertTrue(pd.isna(features["vaa_adj"].iloc[2]))
        self.assertTrue(pd.isna(features["haa_adj"].iloc[2]))


def _measured_at_middle(front_row: dict[str, object], season: int) -> dict[str, object]:
    """``front_row``'s flight as a later game whose plate location is stored at the plate's middle."""
    fit = {key: float(str(front_row[key])) for key in ("vx0", "vy0", "vz0", "ax", "ay", "az")}
    shift_x = front_minus_middle_ft(fit["vx0"], fit["ax"], fit["vy0"], fit["ay"])
    shift_z = front_minus_middle_ft(fit["vz0"], fit["az"], fit["vy0"], fit["ay"])
    return front_row | {
        "game_pk": 2,
        "game_year": season,
        "plate_x": float(str(front_row["plate_x"])) - shift_x,
        "plate_z": float(str(front_row["plate_z"])) - shift_z,
    }


class TestFrontOfPlateBins(unittest.TestCase):
    """From 2026 Statcast measures the plate at its middle; the residual bins move it back."""

    def test_the_height_bin_is_taken_at_the_front_of_the_plate(self) -> None:
        # 2.65 ft at the front is bin 11; the same flight measured at the middle is ~0.06 ft
        # lower, in bin 10, which training never saw.
        training = _mixed_pitches()[0] | {"plate_z": 2.65}
        later = _measured_at_middle(training, PLATE_AT_MIDDLE_FIRST_SEASON)
        self.assertEqual(round(float(str(later["plate_z"])) * pp.RESIDUAL_BINS_PER_FT), 10)
        features = _pitch_features([training, later])
        self.assertAlmostEqual(float(features["vaa_adj"].iloc[1]), 0.0, places=9)

    def test_before_2026_the_stored_height_is_the_front(self) -> None:
        training = _mixed_pitches()[0] | {"plate_z": 2.65}
        stored_at_front = _measured_at_middle(training, PLATE_AT_MIDDLE_FIRST_SEASON - 1)
        features = _pitch_features([training, stored_at_front])
        self.assertTrue(pd.isna(features["vaa_adj"].iloc[1]))

    def test_the_side_bin_is_taken_at_the_front_of_the_plate(self) -> None:
        moving = _mixed_pitches()[0] | {"vx0": 8.0, "plate_z": 2.5}
        fit = {key: float(str(moving[key])) for key in ("vx0", "ax", "vy0", "ay")}
        shift = front_minus_middle_ft(fit["vx0"], fit["ax"], fit["vy0"], fit["ay"])
        # front and middle straddle the bin edge at 0.125 ft
        training = moving | {"plate_x": 0.125 + shift / 2}
        later = _measured_at_middle(training, PLATE_AT_MIDDLE_FIRST_SEASON)
        features = _pitch_features([training, later])
        self.assertAlmostEqual(float(features["haa_adj"].iloc[1]), 0.0, places=9)
        self.assertAlmostEqual(float(features["vaa_adj"].iloc[1]), 0.0, places=9)

    def test_location_plus_inputs_keep_the_stored_plate(self) -> None:
        training = _mixed_pitches()[0] | {"plate_z": 2.65}
        later = _measured_at_middle(training, PLATE_AT_MIDDLE_FIRST_SEASON)
        features = _pitch_features([training, later])
        self.assertAlmostEqual(float(features["plate_z"].iloc[1]), float(str(later["plate_z"])))
        self.assertAlmostEqual(float(features["plate_x_adj"].iloc[1]), float(str(later["plate_x"])))


def _run_value_pitches(season: int, run_value_shift: float) -> pd.DataFrame:
    rows = [
        ("swinging_strike", -0.05, None),
        ("called_strike", -0.04, None),
        ("ball", 0.03, None),
        ("foul", -0.02, None),
        ("hit_into_play", -0.10, 0.2),
        ("hit_into_play", 0.40, 0.8),
    ]
    return pd.DataFrame(
        {
            "game_year": season,
            "balls": 0,
            "strikes": 0,
            "description": [description for description, _, _ in rows],
            "delta_run_exp": [value + run_value_shift for _, value, _ in rows],
            "estimated_woba_using_speedangle": [xwoba for _, _, xwoba in rows],
        }
    )


class TestFrozenRunValueTables(unittest.TestCase):
    def _tables(self, pitches: pd.DataFrame) -> pp.RunValueTables:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver")
        create_table(connection, "silver.pitches", pitches)
        tables = pp.run_value_tables(connection)
        connection.close()
        return tables

    def test_later_seasons_do_not_move_the_prices(self) -> None:
        training = _run_value_pitches(GRADER_LAST_TRAINING_SEASON, 0.0)
        later = _run_value_pitches(LATER_SEASON, 1.0)
        alone = self._tables(training)
        combined = self._tables(pd.concat([training, later], ignore_index=True))
        self.assertEqual(combined.by_outcome, alone.by_outcome)
        self.assertEqual(combined.contact_slope, alone.contact_slope)
        self.assertEqual(combined.contact_intercept, alone.contact_intercept)
        self.assertAlmostEqual(alone.by_outcome["ball"], 0.03)


def _synthetic_pitches(season: int, rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pitches = pd.DataFrame({column: rng.normal(size=rows) for column in pp.STUFF_FEATURES})
    pitches[pp.SAME_HAND_FEATURE] = rng.integers(0, 2, rows)
    for feature, (same_column, opposite_column) in pp.HAND_SPECIFIC_FEATURES.items():
        pitches[same_column] = rng.normal(size=rows)
        pitches[opposite_column] = rng.normal(size=rows)
        pitches[feature] = np.where(
            pitches[pp.SAME_HAND_FEATURE] == 1, pitches[same_column], pitches[opposite_column]
        )
    pitches.loc[pitches.index % 7 == 0, "axis_dev"] = np.nan  # e.g. no measured spin axis
    pitches["pitch_type"] = rng.choice(["FF", "SL", "CH"], rows)
    pitches["season"] = season
    pitches["outcome_class"] = rng.choice(pp.OUTCOME_CLASSES, rows)
    pitches["xwoba_contact"] = np.where(
        pitches["outcome_class"] == "in_play", rng.uniform(0, 1, rows), np.nan
    )
    return pitches


def _as_loaded(pitches: pd.DataFrame) -> pd.DataFrame:
    """The frame as :func:`pp.load_pitch_features` types it."""
    pitches = pitches.reset_index(drop=True)
    pitches["pitch_type"] = frozen_categories(
        pitches["pitch_type"], pitches["season"] <= GRADER_LAST_TRAINING_SEASON
    )
    pitches["outcome_class"] = pitches["outcome_class"].astype("category")
    return pitches


def _count_free_tables() -> pp.RunValueTables:
    return pp.RunValueTables(
        by_outcome=dict(zip(pp.OUTCOME_CLASSES, (-0.1, -0.06, 0.05, -0.03, 0.0), strict=True)),
        by_count_and_outcome=pd.DataFrame(),
        contact_intercept_by_count=pd.DataFrame(),
        contact_intercept=-0.18,
        contact_slope=0.85,
    )


def _flip_batter_side(pitches: pd.DataFrame) -> pd.DataFrame:
    """The same pitches, as if each had met a batter from the other side."""
    flipped = pitches.copy()
    flipped[pp.SAME_HAND_FEATURE] = 1 - flipped[pp.SAME_HAND_FEATURE]
    for feature, (same_column, opposite_column) in pp.HAND_SPECIFIC_FEATURES.items():
        flipped[feature] = np.where(
            flipped[pp.SAME_HAND_FEATURE] == 1, flipped[same_column], flipped[opposite_column]
        )
    return flipped


class TestHandNeutralGrades(unittest.TestCase):
    def setUp(self) -> None:
        self.training = _synthetic_pitches(GRADER_LAST_TRAINING_SEASON, 1500, seed=0)
        self.later = _synthetic_pitches(LATER_SEASON, 300, seed=1)

    def _grades(self, later: pd.DataFrame) -> NDArray[np.float64]:
        with patch.object(pp, "TRAINING_SAMPLE_ROWS", 1000):
            grades = pp.grade_pitches(
                _as_loaded(pd.concat([self.training, later])), pp.STUFF_GRADER, _count_free_tables()
            )
        return grades[len(self.training) :]

    def test_a_pitch_grades_the_same_whichever_batter_it_met(self) -> None:
        np.testing.assert_allclose(
            self._grades(_flip_batter_side(self.later)), self._grades(self.later)
        )

    def test_a_pitch_without_a_measured_spin_axis_is_still_graded(self) -> None:
        grades = self._grades(self.later)
        self.assertTrue(self.later["axis_dev"].isna().any())
        self.assertFalse(np.isnan(grades).any())


class TestFrozenGrades(unittest.TestCase):
    def test_adding_a_later_season_leaves_earlier_grades_identical(self) -> None:
        tables = _count_free_tables()
        training = _synthetic_pitches(GRADER_LAST_TRAINING_SEASON, 1500, seed=0)
        later = _synthetic_pitches(LATER_SEASON, 500, seed=1)
        later.loc[:49, "pitch_type"] = "XX"  # a pitch type first seen after training
        # later rows on both sides shift every training row's position in the frame
        combined = pd.concat([later.iloc[:250], training, later.iloc[250:]])
        with patch.object(pp, "TRAINING_SAMPLE_ROWS", 1000):
            alone = pp.grade_pitches(_as_loaded(training), pp.STUFF_GRADER, tables)
            together = pp.grade_pitches(_as_loaded(combined), pp.STUFF_GRADER, tables)
        np.testing.assert_array_equal(together[250:1750], alone)
        self.assertTrue(np.isnan(together[:50]).all())  # unseen type: ungraded
        self.assertFalse(np.isnan(together[50:250]).any())

    def test_per_group_models_are_frozen_too(self) -> None:
        training = _synthetic_pitches(GRADER_LAST_TRAINING_SEASON, 1500, seed=0)
        later = _synthetic_pitches(LATER_SEASON, 500, seed=1)
        combined = pd.concat([later.iloc[:250], training, later.iloc[250:]])
        grouped = pp.STUFF_GRADER.model_copy(update={"group_models": True})
        with patch.object(pp, "TRAINING_SAMPLE_ROWS", 1000):
            alone = pp.grade_pitches(_as_loaded(training), grouped, _count_free_tables())
            together = pp.grade_pitches(_as_loaded(combined), grouped, _count_free_tables())
        np.testing.assert_array_equal(together[250:1750], alone)


class TestSingleThreaded(unittest.TestCase):
    def test_runs_on_one_thread_and_restores_the_setting(self) -> None:
        connection = duckdb.connect()
        connection.execute("SET threads = 3")
        setting = "SELECT current_setting('threads')"
        with single_threaded(connection):
            self.assertEqual(connection.execute(setting).fetchone(), (1,))
        self.assertEqual(connection.execute(setting).fetchone(), (3,))
        with self.assertRaises(RuntimeError), single_threaded(connection):
            raise RuntimeError("restored even when the block fails")
        self.assertEqual(connection.execute(setting).fetchone(), (3,))
        connection.close()
