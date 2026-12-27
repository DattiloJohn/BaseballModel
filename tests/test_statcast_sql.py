"""Tests for src/statcast/statcast_sql.py: the shared Statcast conditions, run in DuckDB."""

from __future__ import annotations

import unittest

import duckdb

from src.core.functions import SWING_DESCRIPTIONS, WHIFF_DESCRIPTIONS
from src.statcast import statcast_sql
from tests.support import query_value


def evaluate(sql: str, **columns: object) -> object:
    """``sql`` evaluated on one row with the given columns."""
    connection = duckdb.connect()
    names = list(columns)
    placeholders = ", ".join(f"? AS {name}" for name in names)
    connection.execute(f"CREATE TABLE pitch AS SELECT {placeholders}", list(columns.values()))
    value = query_value(connection, f"SELECT {sql} FROM pitch")
    connection.close()
    return value


class TestThrown(unittest.TestCase):
    def test_automatic_balls_and_strikes_are_not_pitches(self) -> None:
        for description, is_pitch in (
            ("called_strike", True),
            ("ball", True),
            ("automatic_ball", False),
            ("automatic_strike", False),
        ):
            with self.subTest(description=description):
                self.assertIs(evaluate(statcast_sql.THROWN, description=description), is_pitch)


class TestSprayAngle(unittest.TestCase):
    def test_straight_away_center_is_zero_degrees(self) -> None:
        angle = evaluate(
            statcast_sql.SPRAY_ANGLE,
            hc_x=statcast_sql.HOME_PLATE_HC_X,
            hc_y=statcast_sql.HOME_PLATE_HC_Y - 100,
        )
        self.assertAlmostEqual(float(str(angle)), 0.0)

    def test_left_field_is_negative_and_right_field_positive(self) -> None:
        home_x, home_y = statcast_sql.HOME_PLATE_HC_X, statcast_sql.HOME_PLATE_HC_Y
        left = evaluate(statcast_sql.SPRAY_ANGLE, hc_x=home_x - 100, hc_y=home_y - 100)
        right = evaluate(statcast_sql.SPRAY_ANGLE, hc_x=home_x + 100, hc_y=home_y - 100)
        self.assertAlmostEqual(float(str(left)), -45.0)
        self.assertAlmostEqual(float(str(right)), 45.0)

    def test_pull_field_depends_on_the_batters_side(self) -> None:
        home_x, home_y = statcast_sql.HOME_PLATE_HC_X, statcast_sql.HOME_PLATE_HC_Y
        to_left = {"hc_x": home_x - 100, "hc_y": home_y - 100}
        to_right = {"hc_x": home_x + 100, "hc_y": home_y - 100}
        pulled = statcast_sql.PULLED_TO_PULL_FIELD
        self.assertIs(evaluate(pulled, stand="R", **to_left), True)
        self.assertIs(evaluate(pulled, stand="L", **to_left), False)
        self.assertIs(evaluate(pulled, stand="L", **to_right), True)
        self.assertIs(evaluate(pulled, stand="R", **to_right), False)

    def test_a_ball_just_inside_the_pull_side_threshold_is_not_pulled(self) -> None:
        home_x, home_y = statcast_sql.HOME_PLATE_HC_X, statcast_sql.HOME_PLATE_HC_Y
        # 14 degrees toward left field: tan(14 deg) * 100 is about 24.9
        self.assertIs(
            evaluate(
                statcast_sql.PULLED_TO_PULL_FIELD, stand="R", hc_x=home_x - 24.9, hc_y=home_y - 100
            ),
            False,
        )


class TestPitchConditions(unittest.TestCase):
    def test_zones(self) -> None:
        for zone, in_zone, out_of_zone in (
            (1, True, False),
            (9, True, False),
            (11, False, True),
            (14, False, True),
            (10, False, False),
        ):
            self.assertIs(evaluate(statcast_sql.IN_ZONE, zone=zone), in_zone, zone)
            self.assertIs(evaluate(statcast_sql.OUT_OF_ZONE, zone=zone), out_of_zone, zone)

    def test_swing_and_whiff_follow_the_description_sets(self) -> None:
        for description in sorted(SWING_DESCRIPTIONS | {"ball", "called_strike"}):
            self.assertIs(
                evaluate(statcast_sql.SWING, description=description),
                description in SWING_DESCRIPTIONS,
                description,
            )
            self.assertIs(
                evaluate(statcast_sql.WHIFF, description=description),
                description in WHIFF_DESCRIPTIONS,
                description,
            )

    def test_a_tracked_batted_ball_reads_the_named_launch_angle_column(self) -> None:
        tracked = statcast_sql.tracked_batted_ball("la")
        self.assertIs(evaluate(tracked, type="X", hc_x=100.0, hc_y=100.0, la=12.0), True)
        self.assertIs(evaluate(tracked, type="X", hc_x=100.0, hc_y=None, la=12.0), False)
        self.assertIs(evaluate(tracked, type="S", hc_x=100.0, hc_y=100.0, la=12.0), False)
        self.assertEqual(statcast_sql.tracked_batted_ball().count("launch_angle IS NOT NULL"), 1)
