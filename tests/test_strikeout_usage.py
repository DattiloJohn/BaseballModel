"""Tests for src/strikeouts/strikeout_usage.py on a hand-made pitching history.

No warehouse: two pitchers of one team, 2017-2021 (2020 is not in the main tables), with a
layoff, a relief outing, a bulk relief day, an opener's start and a game finished on a later day.
Every expected value below is worked out by hand from the rows.
"""

from __future__ import annotations

import math
import unittest

import duckdb
import pandas as pd

from src.strikeouts import strikeout_features as sf
from src.strikeouts import strikeout_usage as su

NAN = float("nan")
#            pitcher, date,        starter, pitches, batters, counted
APPEARANCES = [
    (1, "2017-09-01", False, 30, 8, True),     # a0: relief
    (1, "2018-04-01", True, 90, 25, True),     # a1
    (2, "2018-04-08", False, 60, 14, True),    # bulk relief day, exactly 7 days back
    (1, "2018-04-06", True, 100, 27, True),    # a2
    (1, "2018-04-08", False, 20, 5, True),     # a3: relief
    (2, "2018-04-09", True, 40, 10, True),     # opener's start (under 50 pitches)
    (1, "2018-04-12", True, 105, 26, True),    # a4
    (2, "2018-04-15", True, 85, 22, True),
    (1, "2018-06-01", True, 60, 15, True),     # a5: back from a 50-day layoff
    (1, "2018-06-06", True, 95, 24, False),    # a6: finished on a later day, adds nothing
    (1, "2018-06-11", True, 98, 25, True),     # a7
    (1, "2019-04-02", True, 92, 24, True),     # b1
    (1, "2021-04-03", True, 80, 20, True),     # c1: 2020 is missing
]  # fmt: skip


def appearances() -> pd.DataFrame:
    rows = []
    for number, (pitcher, day, starter, pitches, batters, counted) in enumerate(APPEARANCES):
        when = pd.Timestamp(day)
        rows.append(
            {
                "game_pk": 100 + number, "pitcher_id": pitcher, "team_id": 10,
                "season": when.year, "game_date": when.date(),
                "game_start": when + pd.Timedelta(hours=23), "is_starter": starter,
                "pitches": pitches, "batters": batters, "counted": counted,
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


BIRTHS = pd.DataFrame(
    {"pitcher_id": [1, 2], "birth_date": pd.to_datetime(["1990-07-01", "1995-01-15"])}
)


class TestUsageFeatures(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = su.usage_features(appearances(), BIRTHS).set_index("game_pk")

    def value(self, game_pk: int, column: str) -> float:
        return float(self.rows[column].to_numpy(dtype=float)[self.rows.index.get_loc(game_pk)])

    def assert_values(self, game_pk: int, expected: dict[str, float]) -> None:
        for column, value in expected.items():
            got = self.value(game_pk, column)
            if math.isnan(value):
                self.assertTrue(math.isnan(got), f"{column} at {game_pk}: {got}")
            else:
                self.assertAlmostEqual(got, value, msg=f"{column} at {game_pk}")

    def test_one_row_per_start_and_relief_rows_left_out(self) -> None:
        starts = [100 + n for n, row in enumerate(APPEARANCES) if row[2]]
        self.assertEqual(sorted(self.rows.index), starts)
        self.assertEqual(list(self.rows.columns), ["pitcher_id", *su.USAGE_COLUMNS])

    def test_an_ordinary_start(self) -> None:
        # a4 (April 12): a1, a2 and a3 earlier this season, a0 in 2017
        self.assert_values(
            106,
            {
                "pitches_7d": 100 + 20,  # April 6 and 8 (April 1 is 11 days back)
                "pitches_14d": 90 + 100 + 20,
                "season_batters": 25 + 27 + 5,
                "season_batters_vs_high": 2.0,  # 57 / 8 (2017: one relief outing), capped at 2
                "days_since_last_appearance": 4,
                "starts_since_layoff": NAN,
                "pitches_max_season": 100,
                "hundred_pitch_share_r10": 1 / 2,
                "rest_vs_usual": 6 - 5,  # usual: April 1 to 6
                "prior_season_batters": 8,
                "prior_season_jump": NAN,  # no season before 2017 in the data
                "team_short_start_share_r20": 1 / 3,  # April 1, 6 and 9 (the opener)
                "bulk_relief_share_r10": 0.0,
                "age": (pd.Timestamp("2018-04-12") - pd.Timestamp("1990-07-01")).days / 365.25,
            },
        )
        age = self.value(106, "age")
        self.assertAlmostEqual(self.value(106, "age_sq"), (age - 28) ** 2)

    def test_the_start_back_from_a_layoff(self) -> None:
        self.assert_values(
            108,
            {
                "days_since_last_appearance": 50,
                "starts_since_layoff": 0,
                "pitches_7d": 0,
                "season_batters": 83,
                "pitches_max_season": 105,
                "hundred_pitch_share_r10": 2 / 3,
                "rest_vs_usual": 30.0,  # 50 - 5.5, capped at 30
            },
        )

    def test_a_game_finished_later_keeps_its_slot_and_adds_nothing(self) -> None:
        # a7 (June 11): a6 (June 6) does not count
        self.assert_values(
            110,
            {
                "pitches_7d": 0,
                "pitches_14d": 60,
                "season_batters": 98,
                "days_since_last_appearance": 10,
                "starts_since_layoff": 1,
                "pitches_max_season": 105,
                "hundred_pitch_share_r10": 2 / 4,
                "rest_vs_usual": 10 - 6,  # usual: median of 5, 6 and 50 (a6 left out)
            },
        )

    def test_season_totals_come_from_earlier_seasons_only(self) -> None:
        total_2018 = 25 + 27 + 5 + 26 + 15 + 25  # a6 not counted
        self.assert_values(
            111,
            {
                "season_batters": 0,
                "season_batters_vs_high": 0.0,
                "prior_season_batters": total_2018,
                "prior_season_jump": total_2018 - 8,
                "starts_since_layoff": NAN,  # first appearance of the season
                "pitches_max_season": NAN,
                "rest_vs_usual": NAN,
                "pitches_14d": 0,
                "days_since_last_appearance": 60,  # 295 days, capped at 60
            },
        )
        # 2021: last season (2020) is not in the data, but the high still counts 2017-2019
        self.assert_values(
            112, {"prior_season_batters": NAN, "prior_season_jump": NAN, "season_batters": 0}
        )
        self.assertEqual(self.value(112, "season_batters_vs_high"), 0.0)

    def test_bulk_relief_and_the_team_s_opener_share(self) -> None:
        # pitcher 2's April 15 start: a 60-pitch relief day and the opener's start before it
        self.assert_values(
            107,
            {
                "bulk_relief_share_r10": 1 / 2,
                "team_short_start_share_r20": 1 / 4,
                "pitches_7d": 60 + 40,  # April 8 is exactly 7 days back: still counts
                "pitches_14d": 100,
            },
        )

    def test_no_value_uses_the_game_itself_or_a_later_one(self) -> None:
        changed = appearances()
        changed.loc[changed["game_pk"] == 106, ["pitches", "batters"]] = [5, 1]
        changed.loc[changed["game_pk"] > 106, ["pitches", "batters"]] = [130, 40]
        changed.loc[changed["game_pk"] > 106, "counted"] = False
        again = su.usage_features(changed, BIRTHS).set_index("game_pk")
        pd.testing.assert_frame_equal(again.loc[:106], self.rows.loc[:106])

    def test_a_missing_birth_date_leaves_age_missing(self) -> None:
        rows = su.usage_features(appearances(), BIRTHS.iloc[:1]).set_index("game_pk")
        age = rows["age"]
        self.assertTrue(pd.isna(age[107]))
        self.assertFalse(pd.isna(age[106]))


class TestBirthDates(unittest.TestCase):
    def test_text_fields_missing_parts_and_conflicts(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA bronze")
        connection.execute(
            f"""CREATE TABLE {su.REGISTER_TABLE} AS SELECT * FROM (VALUES
                ('1', '1990', '7', '1'), ('2', '1985', '', ''), ('3', '1980', '1', '1'),
                ('3', '1981', '1', '1'), ('', '1970', '1', '1'), ('4', '', '1', '1'),
                ('5', '1992', '3', '9'), ('5', '1992', '3', '9'))
                AS t(key_mlbam, birth_year, birth_month, birth_day)"""
        )
        births = connection.execute(su.birth_dates_sql()).df().set_index("pitcher_id")
        self.assertEqual(sorted(births.index), [1, 2, 3, 5])
        self.assertEqual(births.loc[1, "birth_date"], pd.Timestamp("1990-07-01"))
        self.assertEqual(births.loc[2, "birth_date"], pd.Timestamp("1985-07-01"))  # mid-year
        self.assertTrue(pd.isna(births.loc[3, "birth_date"]))  # two different dates
        self.assertEqual(births.loc[5, "birth_date"], pd.Timestamp("1992-03-09"))
        connection.close()


class TestRegistration(unittest.TestCase):
    def test_the_usage_group_is_built_here_and_passes_the_guard(self) -> None:
        self.assertIn("usage", sf.STRIKEOUT_GROUPS)
        self.assertEqual(sf.strikeout_group_columns()["usage"], ("pitches_7d", "pitches_14d"))
        self.assertEqual(su.USAGE_MODEL_COLUMNS, su.USAGE_ITEMS[21])
        feature_set = sf.build_strikeout_feature_set(("usage",))
        sf.require_pre_game_strikeout_features(feature_set, frozenset())
        items = [column for columns in su.USAGE_ITEMS.values() for column in columns]
        self.assertEqual(sorted(items), sorted(su.USAGE_COLUMNS))

    def test_the_tunneling_group_is_read_lag_1_and_passes_the_guard(self) -> None:
        columns = sf.strikeout_group_columns()["tunneling"]
        self.assertEqual(
            columns, ("rolling_overall_tunnel_score_10", "rolling_overall_tunnel_score_career")
        )
        self.assertTrue(set(columns) <= sf.LAG1_TABLE_COLUMNS)
        self.assertIn("gold.pitch_tunnel_rolling", sf.pitcher_tables_sql())
        sf.require_pre_game_strikeout_features(
            sf.build_strikeout_feature_set(("tunneling",)), frozenset()
        )


if __name__ == "__main__":
    unittest.main()
