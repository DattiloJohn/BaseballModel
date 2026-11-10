"""Tests for src/strikeouts/strikeout_arsenal.py.

A few hand-made pitches in an in-memory DuckDB and small frames: no warehouse file, no network.
"""

from __future__ import annotations

import unittest
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from src.strikeouts import strikeout_arsenal as sa


def number(value: object) -> float:
    """A scalar pandas gives back, as a number."""
    return float(cast("float", value))


PITCHES = [
    # pitch_type, description, zone, strikes, events, spin, pfx_x, pfx_z, speed, extension
    ("FF", "called_strike", 5, 0, None, 2400.0, -0.5, 1.5, 95.0, 6.5),
    ("SL", "swinging_strike", 13, 1, None, 2600.0, 0.4, 0.3, 85.0, 6.3),
    ("FF", "foul", 12, 2, None, 2380.0, -0.6, 1.4, 96.0, 6.5),
    ("CH", "swinging_strike", 14, 2, "strikeout", 1800.0, -0.7, 0.5, 86.0, 6.4),
    ("SI", "hit_into_play", 6, 0, "single", 2200.0, -1.0, 0.8, 94.0, None),
    ("CU", "ball", 11, 0, None, None, 0.6, -0.8, 78.0, 6.2),
    ("KN", "hit_into_play", 4, 0, "field_out", 1500.0, 0.0, 0.0, 70.0, 6.0),
    # a cutter (hard, but not a fastball for spin and speed) fouled on one strike, no zone
    ("FC", "foul", None, 1, None, 2300.0, -0.1, 0.6, 90.0, 6.4),
]


class TestSql(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("CREATE SCHEMA silver")
        self.connection.execute(
            "CREATE TABLE silver.games AS SELECT 1 AS game_pk, 2024 AS season, "
            "TIMESTAMPTZ '2024-04-01 20:05:00+00' AS game_date"
        )
        rows = pd.DataFrame(
            PITCHES,
            columns=[
                "pitch_type", "description", "zone", "strikes", "events", "release_spin_rate",
                "pfx_x", "pfx_z", "release_speed", "release_extension",
            ],
        ).assign(game_pk=1, pitcher=10, batter=500, inning_topbot="Top")  # fmt: skip
        self.connection.register("rows", rows)
        self.connection.execute("CREATE TABLE silver.pitches AS SELECT * FROM rows")

    def tearDown(self) -> None:
        self.connection.close()

    def test_pitcher_lines(self) -> None:
        line = self.connection.execute(sa.pitcher_arsenal_lines_sql()).df().iloc[0]
        self.assertTrue(line["is_home"])
        self.assertEqual(line["fastball_spin_n"], 3)  # FF, FF, SI (the cutter family is not FF/SI)
        self.assertAlmostEqual(number(line["fastball_spin_sum"]), 2400 + 2380 + 2200)
        self.assertEqual(line["breaking_spin_n"], 1)  # the curveball has no spin reading
        self.assertAlmostEqual(number(line["fastball_ivb_sum"]), (1.5 + 1.4) * 12)
        self.assertAlmostEqual(number(line["fastball_run_sum"]), (0.5 + 0.6 + 1.0) * 12)
        expected_break = (np.hypot(0.4, 0.3) + np.hypot(0.6, -0.8)) * 12
        self.assertAlmostEqual(number(line["breaking_break_sum"]), expected_break)
        self.assertAlmostEqual(number(line["slower_speed_sum"]), 85 + 86 + 78)
        self.assertEqual(line["extension_n"], 7)  # one pitch lacks an extension
        self.assertEqual(
            [line["swings_hard"], line["whiffs_hard"], line["pa_end_hard"], line["k_hard"]],
            [3, 0, 1, 0],
        )
        self.assertEqual(line["two_strike_hard"], 1)  # the cutter came on one strike
        self.assertEqual([line["swings_offspeed"], line["k_offspeed"], line["pa_end_offspeed"]],
                         [1, 1, 1])  # fmt: skip
        self.assertEqual(line["two_strike_offspeed"], 1)
        self.assertEqual([line["swings_breaking"], line["whiffs_breaking"]], [1, 1])
        # out of zone: SL whiff, FF foul, CH whiff swung at, CU taken; in zone: KN and SI in play
        self.assertEqual([line["o_swings"], line["o_contacts"]], [3, 1])
        self.assertEqual([line["z_swings"], line["z_contacts"]], [2, 2])

    def test_batter_lines(self) -> None:
        line = self.connection.execute(sa.batter_discipline_lines_sql()).df().iloc[0]
        self.assertEqual([line["located"], line["in_zone"]], [7, 3])  # the cutter has no zone
        self.assertEqual([line["swings"], line["contacts"]], [6, 4])
        self.assertEqual([line["whiffs_breaking"], line["swings_hard"]], [1, 3])


def start_rows(counted: list[bool], counts: list[dict[str, float]]) -> pd.DataFrame:
    """Starts of pitcher 7 with the given arsenal counts (one start a day)."""
    frame = pd.DataFrame(
        {
            "game_pk": range(1, len(counts) + 1),
            "pitcher_id": 7,
            "is_home": True,
            "season": [2023, 2023, *[2024] * (len(counts) - 2)],
            "counted": counted,
            "whiffs": 2.0,
            "called_strikes": 3.0,
            "statcast_pitches": 20.0,
        }
    )
    lines = pd.DataFrame(counts).assign(
        game_pk=frame["game_pk"], pitcher_id=7, is_home=True, counted=np.array(counted)
    )
    return frame.merge(lines, on=["game_pk", "pitcher_id", "is_home", "counted"])


class TestPitcherFeatures(unittest.TestCase):
    def setUp(self) -> None:
        names = [
            *(f"{kind}_{family.name}" for kind in ("swings", "whiffs", "pa_end", "k", "two_strike")
              for family in sa.FAMILIES),
            *(f"{name}_{part}" for name in ("fastball_spin", "breaking_spin", "fastball_ivb",
              "fastball_run", "breaking_break", "fastball_speed", "slower_speed", "extension")
              for part in ("sum", "n")),
            "o_swings", "o_contacts", "z_swings", "z_contacts",
        ]  # fmt: skip
        counts = []
        for spin, k_hard in ((2400.0, 3.0), (9999.0, 9.0), (2300.0, 1.0), (2200.0, 0.0)):
            row = dict.fromkeys(names, 0.0)
            row.update(fastball_spin_sum=spin * 10, fastball_spin_n=10.0, k_hard=k_hard,
                       pa_end_hard=10.0, o_swings=10.0, o_contacts=6.0)  # fmt: skip
            counts.append(row)
        self.lines = start_rows([True, False, True, True], counts)
        self.arsenal = self.lines[[c for c in self.lines.columns if c in names or c in
                                   ("game_pk", "pitcher_id", "is_home", "counted")]]  # fmt: skip
        self.starts = self.lines[["game_pk", "pitcher_id", "is_home", "season", "counted",
                                  "whiffs", "called_strikes", "statcast_pitches"]]  # fmt: skip
        self.built = sa.pitcher_arsenal_features(self.starts, self.arsenal)

    def test_windows_use_earlier_counted_starts_only(self) -> None:
        self.assertTrue(np.isnan(self.built["fastball_spin_r10"].iloc[0]))
        # start 4: starts 1 and 3 count; start 2 (finished later) keeps its slot, adds nothing
        self.assertAlmostEqual(number(self.built["fastball_spin_r10"].iloc[3]), 2350.0)
        self.assertAlmostEqual(number(self.built["csw_rate_r10"].iloc[3]), 5 / 20)
        self.assertAlmostEqual(number(self.built["o_contact_allowed_r10"].iloc[3]), 0.6)

    def test_family_rates_shrink_toward_the_previous_season(self) -> None:
        settings = sa.ARSENAL_SETTINGS
        first = settings.first_season_rates["k_hard"]
        self.assertAlmostEqual(number(self.built["k_pct_hard_r10"].iloc[0]), first)
        # 2024 starts take 2023's counted league rate: 3 strikeouts in 10 (start 2 not counted)
        expected = (3 + 1 + settings.family_rate_prior * 0.3) / (20 + settings.family_rate_prior)
        self.assertAlmostEqual(number(self.built["k_pct_hard_r10"].iloc[3]), expected)

    def test_a_start_own_counts_never_move_its_inputs(self) -> None:
        changed = self.arsenal.copy()
        changed.loc[changed["game_pk"] == 4, ["fastball_spin_sum", "k_hard"]] = 1e6
        again = sa.pitcher_arsenal_features(self.starts, changed)
        pd.testing.assert_series_equal(again.iloc[3], self.built.iloc[3])


class TestHitters(unittest.TestCase):
    def setUp(self) -> None:
        columns = ["located", "in_zone", "swings", "contacts", "o_swings", "o_contacts",
                   "z_swings", "z_contacts",
                   *(f"{kind}_{family.name}" for kind in ("swings", "whiffs") for family in sa.FAMILIES)]  # fmt: skip
        rows = []
        for game, (season, located, in_zone, counted) in enumerate(
            [(2023, 10, 5, True), (2024, 20, 4, True), (2024, 30, 30, False), (2024, 10, 1, True)],
            start=1,
        ):
            row = dict.fromkeys(columns, 0)
            row.update(located=located, in_zone=in_zone)
            rows.append({"game_pk": game, "batter_id": 9, "season": season, "counted": counted,
                         "game_start": pd.Timestamp(f"2024-04-0{game}", tz="UTC"), **row})  # fmt: skip
        self.rates = sa.batter_discipline_rates(pd.DataFrame(rows)).set_index("game_pk")

    def test_zone_share_from_earlier_counted_games(self) -> None:
        prior = sa.ARSENAL_SETTINGS.zone_prior
        first = sa.ARSENAL_SETTINGS.first_season_rates["zone_seen"]
        self.assertAlmostEqual(number(self.rates.loc[1, "zone_seen"]), first)
        # game 4 (2024): games 1 and 2 count, game 3 does not; prior = 2023's league share 5/10
        self.assertAlmostEqual(
            number(self.rates.loc[4, "zone_seen"]), (5 + 4 + prior * 0.5) / (10 + 20 + prior)
        )

    def test_lineup_weights_and_the_mix_matchup(self) -> None:
        lineup = pd.DataFrame(
            {"game_pk": 1, "pitcher_id": 7, "batting_order": [1, 2, 3], "batter_id": [11, 12, 13]}
        )
        rates = pd.DataFrame(
            {
                "game_pk": 1, "batter_id": [11, 12],
                "zone_seen": [0.5, 0.4], "o_contact": [0.6, 0.7], "z_contact": [0.8, 0.9],
                "contact": [0.7, 0.8], "whiff_hard": [0.2, 0.1], "whiff_breaking": [0.3, 0.4],
                "whiff_offspeed": [0.25, 0.35],
            }
        )  # fmt: skip
        starts = pd.DataFrame(
            {"game_pk": [1], "pitcher_id": [7], "share_four_seam": [0.4], "share_sinker": [0.1],
             "share_cutter": [0.0], "share_slider": [0.3], "share_curveball": [0.1],
             "share_offspeed": [0.1]}
        )  # fmt: skip
        built = sa.lineup_discipline(lineup, rates, starts, (2.0, 1.0, 1.0))
        # hitter 13 has no rates: left out of every average
        self.assertAlmostEqual(number(built["lineup_zone_seen"].iloc[0]), (2 * 0.5 + 0.4) / 3)
        hard, breaking, offspeed = (2 * 0.2 + 0.1) / 3, (2 * 0.3 + 0.4) / 3, (2 * 0.25 + 0.35) / 3
        expected = (0.5 * hard + 0.4 * breaking + 0.1 * offspeed) / 1.0
        self.assertAlmostEqual(number(built["matchup_whiff"].iloc[0]), expected)
        no_mix = sa.lineup_discipline(
            lineup, rates, starts.assign(**{c: np.nan for c in starts.columns[2:]}), (2.0, 1.0, 1.0)
        )
        self.assertTrue(np.isnan(no_mix["matchup_whiff"].iloc[0]))

    def test_previous_season_rates_skip_a_missing_season(self) -> None:
        counts = pd.DataFrame({"a": [1.0, 3.0, 5.0], "b": [10.0, 10.0, 10.0]})
        seasons = pd.Series([2019, 2021, 2022])
        counted = pd.Series([True, True, True])
        settings = sa.ArsenalSettings(first_season_rates={"r": 0.9})
        rates = sa.previous_season_rates(counts, seasons, counted, {"r": ("a", "b")}, settings)
        self.assertEqual(rates["r"].tolist(), [0.9, 0.1, 0.3])  # 2021 takes 2019


if __name__ == "__main__":
    unittest.main()
