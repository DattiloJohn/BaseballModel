"""Tests for src/pitch_metrics/pitch_tunnel (pitch tunneling).

Synthetic in-memory DuckDB with hand-checkable numbers — no warehouse. Three concerns:

* trajectory reconstruction: a pitch forward-integrated in numpy from a known constant
  acceleration must be recovered at the commit point by the SQL reconstruction;
* the leakage-safe rolling SQL: values match a manual mean, the first start is NULL,
  seasons reset while the career window spans, and the grain has no duplicates;
* the pipeline join (``data_pipeline.add_starter_tunneling``): home/away mapping and diffs.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.features import data_pipeline as dp
from src.pitch_metrics import pitch_tunnel as pt
from src.statcast.pitch_trajectory import PLATE_AT_MIDDLE_FIRST_SEASON, REFERENCE_PLANE_FT
from tests.support import create_game_spine, create_table, front_minus_middle_ft, query_int


# ---------------------------------------------------------------------------
# 1. Trajectory reconstruction
# ---------------------------------------------------------------------------
def _forward_integrate(
    release_position: NDArray[np.float64],
    release_velocity: NDArray[np.float64],
    acceleration: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float, float]:
    """Return (velocity at y = 50 ft, true commit-point x, true commit-point z)."""
    half_acceleration, velocity_y = 0.5 * acceleration[1], release_velocity[1]

    def time_to_plane(distance_ft: float) -> float:
        offset = release_position[1] - distance_ft
        discriminant = velocity_y * velocity_y - 4 * half_acceleration * offset
        return float((-velocity_y - np.sqrt(discriminant)) / (2 * half_acceleration))

    velocity_at_reference = release_velocity + acceleration * time_to_plane(REFERENCE_PLANE_FT)
    commit_time = time_to_plane(pt.COMMIT_POINT_FT)
    commit_position = (
        release_position + release_velocity * commit_time + 0.5 * acceleration * commit_time**2
    )
    return velocity_at_reference, float(commit_position[0]), float(commit_position[2])


class TestReconstruction(unittest.TestCase):
    def test_commit_point_recovered(self) -> None:
        release = np.array([-1.5, 54.3, 6.0])
        velocity = np.array([3.0, -133.0, -4.0])
        acceleration = np.array([-8.0, 27.0, -16.0])
        velocity_at_reference, true_x, true_z = _forward_integrate(release, velocity, acceleration)
        pitches = pd.DataFrame(
            [
                {
                    "pitcher": 1,
                    "game_pk": 1,
                    "game_year": 2021,
                    "pitch_type": "FF",
                    "release_pos_x": release[0],
                    "release_pos_y": release[1],
                    "release_pos_z": release[2],
                    "vx0": velocity_at_reference[0],
                    "vy0": velocity_at_reference[1],
                    "vz0": velocity_at_reference[2],
                    "ax": acceleration[0],
                    "ay": acceleration[1],
                    "az": acceleration[2],
                    "plate_x": 0.0,
                    "plate_z": 2.5,
                }
                for _ in range(5)
            ]
        )
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        create_table(connection, "silver.pitches", pitches)
        row = connection.execute(
            f"WITH {pt.pitch_shapes_cte()} SELECT xc, zc FROM shape"
        ).fetchone()
        connection.close()
        assert row is not None
        self.assertAlmostEqual(row[0], true_x, places=2)
        self.assertAlmostEqual(row[1], true_z, places=2)


PLATE_TEST_FIT: dict[str, float] = {
    "vx0": 6.0,
    "vy0": -133.0,
    "vz0": -4.0,
    "ax": -10.0,
    "ay": 27.0,
    "az": -16.0,
}
"""A four-seamer's 9-parameter fit for the front-of-plate tests."""


class TestPlateAtFront(unittest.TestCase):
    """The shape's plate position is at the front of the plate in every season."""

    def _shape_plate(self, season: int) -> tuple[float, float]:
        pitches = pd.DataFrame(
            [
                {
                    "pitcher": 1,
                    "game_pk": 1,
                    "game_year": season,
                    "pitch_type": "FF",
                    "release_pos_x": -1.5,
                    "release_pos_y": 54.3,
                    "release_pos_z": 6.0,
                    **PLATE_TEST_FIT,
                    "plate_x": 0.2,
                    "plate_z": 2.4,
                }
                for _ in range(3)
            ]
        )
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        create_table(connection, "silver.pitches", pitches)
        row = connection.execute(
            f"WITH {pt.pitch_shapes_cte()} SELECT plate_x, plate_z FROM shape"
        ).fetchone()
        connection.close()
        assert row is not None
        return float(row[0]), float(row[1])

    def test_before_2026_the_stored_plate_is_used(self) -> None:
        plate_x, plate_z = self._shape_plate(PLATE_AT_MIDDLE_FIRST_SEASON - 1)
        # the mean of three equal floats can differ from them in the last bit
        self.assertAlmostEqual(plate_x, 0.2, places=12)
        self.assertAlmostEqual(plate_z, 2.4, places=12)

    def test_from_2026_the_plate_is_moved_back_to_the_front(self) -> None:
        plate_x, plate_z = self._shape_plate(PLATE_AT_MIDDLE_FIRST_SEASON)
        fit = PLATE_TEST_FIT
        self.assertAlmostEqual(
            plate_x, 0.2 + front_minus_middle_ft(fit["vx0"], fit["ax"], fit["vy0"], fit["ay"]), 9
        )
        self.assertAlmostEqual(
            plate_z, 2.4 + front_minus_middle_ft(fit["vz0"], fit["az"], fit["vy0"], fit["ay"]), 9
        )


# ---------------------------------------------------------------------------
# 2. Rolling SQL
# ---------------------------------------------------------------------------
def _tunnel_games() -> pd.DataFrame:
    """gold.pitch_tunnel_game for one starter over two seasons plus a one-start pitcher.

    Only ``overall_tunnel_score`` varies; the other rolled metrics are constant.
    """

    def start(
        pitcher_id: int, game_pk: int, date: str, season: int, score: float
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "pitcher_id": pitcher_id,
            "game_pk": game_pk,
            "game_date": pd.Timestamp(date),
            "season": season,
            "is_home": True,
        }
        for metric in pt.ROLLING_METRICS:
            row[metric] = score if metric == "overall_tunnel_score" else 50.0
        return row

    rows = [
        start(1, 100 + index, f"2021-04-0{index + 1}", 2021, score)
        for index, score in enumerate([40.0, 50.0, 60.0, 70.0])
    ]
    rows += [
        start(1, 200 + index, f"2022-04-0{index + 1}", 2022, score)
        for index, score in enumerate([80.0, 90.0])
    ]
    rows.append(start(2, 300, "2021-04-01", 2021, 55.0))
    return pd.DataFrame(rows)


class TestRollingTunnel(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA gold")
        create_table(self.connection, "gold.pitch_tunnel_game", _tunnel_games())
        create_game_spine(self.connection, _tunnel_games())
        pt.build_pitch_tunnel_rolling(self.connection)
        rolled = self.connection.execute(
            "SELECT * FROM gold.pitch_tunnel_rolling ORDER BY pitcher_id, season, game_date, game_pk"
        ).df()
        self.first_pitcher = rolled[rolled["pitcher_id"] == 1].reset_index(drop=True)

    def tearDown(self) -> None:
        self.connection.close()

    def column(self, suffix: str) -> NDArray[np.float64]:
        return self.first_pitcher[f"rolling_overall_tunnel_score_{suffix}"].to_numpy(dtype=float)

    def test_first_start_is_null(self) -> None:
        for suffix in ("3", "5", "10", "season", "career"):
            self.assertTrue(np.isnan(self.column(suffix)[0]))

    def test_rolling_matches_manual_means(self) -> None:
        last_three = self.column("3")
        self.assertAlmostEqual(last_three[1], 40.0)
        self.assertAlmostEqual(last_three[2], 45.0)  # (40 + 50) / 2
        self.assertAlmostEqual(last_three[3], 50.0)  # (40 + 50 + 60) / 3; 70 excluded
        self.assertAlmostEqual(self.column("season")[3], 50.0)

    def test_season_resets_and_career_spans(self) -> None:
        self.assertTrue(np.isnan(self.column("season")[4]))  # 2022 opener
        self.assertAlmostEqual(self.column("career")[4], 55.0)  # mean(40, 50, 60, 70)
        self.assertAlmostEqual(self.column("season")[5], 80.0)

    def test_no_duplicate_grain(self) -> None:
        duplicates = query_int(
            self.connection,
            "SELECT count(*) FROM (SELECT pitcher_id, game_pk FROM gold.pitch_tunnel_rolling "
            "GROUP BY 1,2 HAVING count(*)>1)",
        )
        self.assertEqual(duplicates, 0)


# ---------------------------------------------------------------------------
# 3. Deterministic tie-breaks in gold.pitch_tunnel_game
# ---------------------------------------------------------------------------
_SHAPES: dict[str, tuple[float, float, float]] = {
    # pitch type -> (release_pos_x, plate_x, plate_z); FF and SI are thrown equally often
    "FF": (-1.8, 0.2, 2.8),
    "SI": (-2.1, 0.6, 2.2),
    "CH": (-1.9, -0.3, 1.8),
    "SL": (-1.9, -0.3, 1.8),  # identical to CH, so both pairs tie on every ratio
}


def _tie_pitches(type_order: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for pitch_type in type_order:
        release_x, plate_x, plate_z = _SHAPES[pitch_type]
        rows += [
            {
                "pitcher": 7, "game_pk": 1, "game_year": 2021, "pitch_type": pitch_type,
                "release_pos_x": release_x, "release_pos_y": 54.0, "release_pos_z": 6.0,
                "vx0": 5.0 * (release_x + 2.0), "vy0": -135.0, "vz0": -5.0,
                "ax": 3.0 * plate_x, "ay": 28.0, "az": -15.0 + 2.0 * plate_z,
                "plate_x": plate_x, "plate_z": plate_z,
            }
            for _ in range(3)
        ]  # fmt: skip
    return pd.DataFrame(rows)


def _tunnel_game(type_order: list[str]) -> pd.DataFrame:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    create_table(connection, "silver.pitches", _tie_pitches(type_order))
    create_table(
        connection,
        "silver.games",
        pd.DataFrame({"game_pk": [1], "local_date": ["2021-04-01"], "season": [2021]}),
    )
    create_table(
        connection,
        "silver.game_boxscore",
        pd.DataFrame({"game_pk": [1], "homeSP_ID": [7], "awaySP_ID": [None]}),
    )
    game = connection.execute(pt.pitch_tunnel_game_sql()).df()
    connection.close()
    return game


class TestDeterministicTieBreaks(unittest.TestCase):
    def test_row_order_does_not_change_the_scores(self) -> None:
        forward = _tunnel_game(["FF", "SI", "CH", "SL"])
        backward = _tunnel_game(["SL", "CH", "SI", "FF"])
        pd.testing.assert_frame_equal(forward, backward)

    def test_equally_used_fastballs_anchor_on_the_preferred_type(self) -> None:
        # anchored on FF, the SI is one of the secondaries: FF-SI, FF-CH, FF-SL
        self.assertEqual(_tunnel_game(["SI", "FF", "CH", "SL"])["n_pairs"].tolist(), [3])

    def test_tied_pairs_resolve_alphabetically(self) -> None:
        # CH and SL are identical, so wherever they rank they tie; the tie goes to "CH"
        game = _tunnel_game(["FF", "SI", "SL", "CH"])
        self.assertNotIn("SL", [game["best_pair"].tolist()[0], game["worst_pair"].tolist()[0]])


# ---------------------------------------------------------------------------
# 4. Pipeline join
# ---------------------------------------------------------------------------
class TestAddStarterTunneling(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA gold")

        def rolling_row(pitcher_id: int, is_home: bool, score: float) -> dict[str, object]:
            row: dict[str, object] = {
                "pitcher_id": pitcher_id,
                "game_pk": 100,
                "game_date": pd.Timestamp("2021-04-05"),
                "season": 2021,
                "is_home": is_home,
            }
            for metric in dp.SP_TUNNEL_METRICS:
                row[metric] = score
            return row

        create_table(
            self.connection,
            "gold.pitch_tunnel_rolling",
            pd.DataFrame([rolling_row(1, True, 60.0), rolling_row(2, False, 40.0)]),
        )
        self.raw_games = pd.DataFrame(
            [{"game_id": "g1", "game_pk": 100, "homeSP_ID": 1, "awaySP_ID": 2}]
        )
        self.game_features = self.raw_games[["game_id"]].copy()

    def tearDown(self) -> None:
        self.connection.close()

    def test_home_away_mapping_and_diff(self) -> None:
        features = dp.add_starter_tunneling(
            self.game_features.copy(), self.raw_games, connection=self.connection
        )
        self.assertEqual(len(features), 1)
        row = features.iloc[0]
        self.assertAlmostEqual(row["home_SP_overall_tunnel_score_season"], 60.0)
        self.assertAlmostEqual(row["away_SP_overall_tunnel_score_season"], 40.0)
        self.assertAlmostEqual(row["SP_overall_tunnel_score_season_diff"], 20.0)

    def test_missing_table_is_a_no_op(self) -> None:
        empty_connection = duckdb.connect()
        try:
            features = dp.add_starter_tunneling(
                self.game_features.copy(), self.raw_games, connection=empty_connection
            )
            self.assertNotIn("home_SP_overall_tunnel_score_season", features.columns)
            self.assertEqual(len(features), 1)
        finally:
            empty_connection.close()


# ---------------------------------------------------------------------------
# 5. Frozen scale: later seasons never move an earlier start's scores
# ---------------------------------------------------------------------------
LATER_SEASON = GRADER_LAST_TRAINING_SEASON + 4


def _start_pitches(game_pk: int, season: int, shape: int) -> list[dict[str, object]]:
    """A four-seamer and a slider whose plate location varies with ``shape``."""
    rows: list[dict[str, object]] = []
    for pitch_type, release_x, plate_x, plate_z in (
        ("FF", -1.8, 0.2, 2.8),
        ("SL", -1.9, -0.3 - 0.15 * shape, 1.8 + 0.07 * shape),
    ):
        rows += [
            {
                "pitcher": 100 + game_pk, "game_pk": game_pk, "game_year": season,
                "pitch_type": pitch_type,
                "release_pos_x": release_x, "release_pos_y": 54.0, "release_pos_z": 6.0,
                "vx0": 5.0 * (release_x + 2.0), "vy0": -135.0, "vz0": -5.0,
                "ax": 3.0 * plate_x, "ay": 28.0, "az": -15.0 + 2.0 * plate_z,
                "plate_x": plate_x, "plate_z": plate_z,
            }
            for _ in range(3)
        ]  # fmt: skip
    return rows


def _scored_starts(starts: list[tuple[int, int, int]]) -> pd.DataFrame:
    """``gold.pitch_tunnel_game`` rows for ``(game_pk, season, shape)`` home starts."""
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    pitches = [
        row for game_pk, season, shape in starts for row in _start_pitches(game_pk, season, shape)
    ]
    create_table(connection, "silver.pitches", pd.DataFrame(pitches))
    create_table(
        connection,
        "silver.games",
        pd.DataFrame(
            {
                "game_pk": [game_pk for game_pk, _, _ in starts],
                "local_date": [f"{season}-06-01" for _, season, _ in starts],
                "season": [season for _, season, _ in starts],
            }
        ),
    )
    create_table(
        connection,
        "silver.game_boxscore",
        pd.DataFrame(
            {
                "game_pk": [game_pk for game_pk, _, _ in starts],
                "homeSP_ID": [100 + game_pk for game_pk, _, _ in starts],
                "awaySP_ID": [None] * len(starts),
            }
        ),
    )
    game = connection.execute(pt.pitch_tunnel_game_sql()).df()
    connection.close()
    return game.set_index("game_pk").sort_index()


REFERENCE_STARTS: list[tuple[int, int, int]] = [
    (game_pk, GRADER_LAST_TRAINING_SEASON, shape)
    for game_pk, shape in ((1, 0), (2, 3), (3, 1), (4, 5), (5, 2))
]


class TestFrozenTunnelScale(unittest.TestCase):
    def setUp(self) -> None:
        self.reference = _scored_starts(REFERENCE_STARTS)

    def test_later_seasons_leave_earlier_starts_identical(self) -> None:
        later = [(6, LATER_SEASON, 12), (7, LATER_SEASON, -4), (8, LATER_SEASON, 4)]
        combined = _scored_starts(REFERENCE_STARTS + later)
        pd.testing.assert_frame_equal(combined.loc[self.reference.index], self.reference)

    def test_reference_percentiles_are_percent_ranks(self) -> None:
        for raw_rank in ("overall_tunnel_score", "weighted_tunnel_score"):
            ranks = self.reference[raw_rank].rank(method="min") - 1
            expected = (100 * ranks / (len(ranks) - 1)).round(1)
            percentile = raw_rank.replace("_score", "_pctl")
            np.testing.assert_allclose(self.reference[percentile], expected)

    def test_later_start_is_placed_against_the_reference(self) -> None:
        best = int(self.reference["overall_tunnel_score"].idxmax())
        worst = int(self.reference["overall_tunnel_score"].idxmin())
        shapes = {game_pk: shape for game_pk, _, shape in REFERENCE_STARTS}
        later = [(6, LATER_SEASON, shapes[best]), (7, LATER_SEASON, shapes[worst])]
        combined = _scored_starts(REFERENCE_STARTS + later)
        self.assertEqual(combined.loc[6, "overall_tunnel_pctl"], 100.0)
        self.assertEqual(combined.loc[7, "overall_tunnel_pctl"], 0.0)
        # a copy of a reference start gets that start's score: same raw value, same scale
        self.assertEqual(
            combined.loc[6, "overall_tunnel_score"],
            self.reference.loc[best, "overall_tunnel_score"],
        )


if __name__ == "__main__":
    unittest.main()
