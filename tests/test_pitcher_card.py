"""Tests for src/players/pitcher_card.py on hand-made pitches and leaderboards."""

from __future__ import annotations

import unittest
from typing import Any

import duckdb
import pandas as pd

from src.features import data_pipeline
from src.players import pitcher_card as pc
from src.players.batter_card import split_mismatches
from src.sequencing.pitch_types import CLASS_BY_PITCH_TYPE, FAMILY_BY_CLASS

COLUMNS = (
    "launch_angle", "pitch_number", "release_spin_rate", "arm_angle", "hc_x", "hc_y",
    "estimated_slg_using_speedangle",
    "game_date", "pitcher", "stand", "events", "description", "des", "zone", "launch_speed",
    "launch_speed_angle", "bb_type", "pitch_type", "release_speed", "release_extension",
    "woba_value", "woba_denom", "estimated_woba_using_speedangle",
    "estimated_ba_using_speedangle",
)  # fmt: skip
TEXT = ("stand", "events", "description", "des", "bb_type", "pitch_type")


def pitch(**values: Any) -> dict[str, Any]:
    """One 2026 pitch of pitcher 1 to a right-handed batter: a ball unless ``values`` says."""
    row: dict[str, Any] = dict.fromkeys(COLUMNS)
    row.update(game_date="2026-05-01", pitcher=1, stand="R", description="ball", zone=5)
    row.update(values)
    return row


def out(speed: float, bb_type: str, **values: Any) -> dict[str, Any]:
    return pitch(
        events="field_out", description="hit_into_play", des="He grounds out.",
        launch_speed=speed, bb_type=bb_type, launch_speed_angle=2, woba_value=0.0, woba_denom=1,
        estimated_woba_using_speedangle=0.2, estimated_ba_using_speedangle=0.3, **values,
    )  # fmt: skip


def strikeout(**values: Any) -> dict[str, Any]:
    return pitch(
        events="strikeout", description="swinging_strike", woba_value=0.0, woba_denom=1,
        estimated_woba_using_speedangle=0.0, **values,
    )  # fmt: skip


def totals(rows: list[dict[str, Any]], by_side: bool = False) -> pd.DataFrame:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    connection.register("frame", pd.DataFrame(rows, columns=list(COLUMNS)))
    casts = ", ".join(
        f"CAST({name} AS {'VARCHAR' if name in TEXT else 'DOUBLE'}) AS {name}"
        for name in COLUMNS
        if name not in ("game_date", "pitcher", "zone", "woba_denom", "launch_speed_angle")
    )
    connection.execute(
        "CREATE TABLE silver.pitches AS SELECT CAST(game_date AS DATE) AS game_date, pitcher, "
        "CAST(zone AS INTEGER) AS zone, CAST(woba_denom AS INTEGER) AS woba_denom, "
        f"CAST(launch_speed_angle AS INTEGER) AS launch_speed_angle, {casts} FROM frame"
    )
    return connection.execute(pc.pitching_totals_sql(by_side=by_side)).df()


class TestValues(unittest.TestCase):
    def test_pitching_statistics(self) -> None:
        rows = [
            out(100.0, "ground_ball", pitch_type="SI", release_speed=96.0, release_extension=6.0),
            out(80.0, "fly_ball", pitch_type="SL", release_speed=85.0, release_extension=5.0),
            strikeout(pitch_type="FF", release_speed=98.0, release_extension=7.0, zone=12),
            pitch(events="walk", woba_value=0.7, woba_denom=1, zone=13),
        ]
        values = pc.pitching_values(totals(rows)).iloc[0]
        self.assertEqual(values["pa"], 4)
        self.assertAlmostEqual(values["fb_velocity"], 97.0)  # four-seamer and sinker only
        self.assertAlmostEqual(values["extension"], 6.5)
        self.assertAlmostEqual(values["gb_pct"], 50.0)
        self.assertAlmostEqual(values["exit_velocity"], 90.0)
        self.assertAlmostEqual(values["hard_hit_pct"], 50.0)
        self.assertAlmostEqual(values["k_pct"], 25.0)
        self.assertAlmostEqual(values["bb_pct"], 25.0)
        self.assertAlmostEqual(values["chase_pct"], 50.0)
        xwoba = (0.2 + 0.2 + 0.0 + 0.7) / 4
        self.assertAlmostEqual(values["xwoba"], xwoba)
        self.assertAlmostEqual(values["xera"], 4.30 + 30.0 * (xwoba - 0.320))

    def test_an_at_bat_without_an_estimate_leaves_expected_average_allowed(self) -> None:
        rows = [
            out(100.0, "ground_ball"),
            pitch(events="single", description="hit_into_play", des="He singles."),
            strikeout(),
        ]
        values = pc.pitching_values(totals(rows)).iloc[0]
        self.assertAlmostEqual(values["xba"], 0.3 / 2)
        self.assertAlmostEqual(values["avg"], 1 / 3)

    def test_the_constants_are_the_projects(self) -> None:
        self.assertEqual(pc.XERA_LEAGUE_ERA, data_pipeline.XERA_LEAGUE_ERA)
        self.assertEqual(pc.XERA_LEAGUE_WOBA, data_pipeline.XERA_LEAGUE_WOBA)
        self.assertEqual(pc.XERA_RUNS_PER_WOBA_POINT, data_pipeline.XERA_RUNS_PER_WOBA_POINT)
        families = {
            family: {
                t for t, name in CLASS_BY_PITCH_TYPE.items() if FAMILY_BY_CLASS[name] == family
            }
            for family in pc.FAMILY_PITCH_TYPES
        }
        self.assertEqual({k: set(v) for k, v in pc.FAMILY_PITCH_TYPES.items()}, families)

    def test_family_run_values_are_summed_and_a_family_never_thrown_is_known(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        connection.execute(
            "CREATE TABLE bronze.savant_pitch_arsenal_run_value AS SELECT * FROM (VALUES "
            "(2026, 1, 'FF', 5, 100), (2026, 1, 'FC', -2, 50), (2026, 1, 'ST', 3, 40), "
            "(2026, 1, 'KN', 9, 10)) t(season, player_id, pitch_type, run_value, pitches)"
        )
        row = connection.execute(pc.leaderboard_sql()["families"]).df().iloc[0]
        self.assertEqual((row["fastball_runs"], row["breaking_runs"]), (3, 3))
        self.assertEqual((row["offspeed_runs"], row["offspeed_pitches"]), (0, 0))


def season_rows() -> list[dict[str, Any]]:
    """Two pitchers, ten batters of each side: pitcher 1 strikes out more of them."""
    rows = []
    for pitcher, strikeouts in ((1, 8), (2, 2)):
        for side in ("L", "R"):
            for number in range(10):
                values = {
                    "pitcher": pitcher,
                    "stand": side,
                    "pitch_type": "FF",
                    "release_speed": 90.0 + pitcher,
                    "release_extension": 6.0,
                }
                rows.append(
                    strikeout(**values) if number < strikeouts else out(90.0, "popup", **values)
                )
    return rows


def card(arsenal_offspeed: int) -> pd.DataFrame:
    keys = {"season": [2026, 2026], "player_id": [1, 2]}
    ranks = pd.DataFrame(
        columns=["season", "player_id", *{s.savant_rank for s in pc.STATISTICS if s.savant_rank}]
    ).astype({"season": "int32", "player_id": "int64"})
    boards = {
        "whole": pd.DataFrame({**keys, "pitching_runs": [4.0, -4.0]}),
        "families": pd.DataFrame(
            {**keys, "fastball_runs": [3, -3], "fastball_pitches": [9, 9],
             "breaking_runs": [1, -1], "breaking_pitches": [9, 9],
             "offspeed_runs": [0, 0], "offspeed_pitches": [arsenal_offspeed, 9]}
        ),
    }  # fmt: skip
    return pc.build_frame(
        totals(season_rows()),
        pd.DataFrame({"season": [2026], "team_games": [8.0]}),
        pd.DataFrame({"player_id": [1], "player_name": ["One"]}),
        ranks,
        boards,
    )


def row_of(rows: pd.DataFrame, player: int, stat: str) -> pd.Series[Any]:
    """The one card row of ``player`` and ``stat``."""
    found = rows[(rows["player_id"] == player) & (rows["stat"] == stat)]
    return found.iloc[0]


class TestAddedStatistics(unittest.TestCase):
    def test_what_he_throws_and_what_he_allows(self) -> None:
        spun = {"release_extension": 6.0, "release_speed": 90.0}
        rows = [
            pitch(pitch_number=1, description="called_strike", pitch_type="FF",
                  release_spin_rate=2400.0, arm_angle=40.0, **spun),
            pitch(pitch_number=2, description="swinging_strike", zone=12, pitch_type="CU",
                  release_spin_rate=2800.0, arm_angle=44.0, **spun),
            pitch(pitch_number=1, description="ball", zone=14, pitch_type="SI",
                  release_spin_rate=2200.0, **spun),
            pitch(pitch_number=3, events="home_run", description="hit_into_play",
                  des="He homers.", launch_speed=108.0, launch_angle=28.0, launch_speed_angle=6,
                  bb_type="fly_ball", woba_value=2.0, woba_denom=1, hc_x=60.0, hc_y=80.0,
                  estimated_woba_using_speedangle=1.8, estimated_ba_using_speedangle=0.9,
                  estimated_slg_using_speedangle=3.2),
            strikeout(pitch_number=3),
        ]  # fmt: skip
        values = pc.pitching_values(totals(rows)).iloc[0]
        self.assertAlmostEqual(values["fb_spin"], 2300.0)
        self.assertAlmostEqual(values["curve_spin"], 2800.0)
        self.assertAlmostEqual(values["arm_angle"], 42.0)
        self.assertAlmostEqual(values["first_strike_pct"], 50.0)
        self.assertAlmostEqual(values["csw_pct"], 60.0)  # one called, two missed, of five
        self.assertAlmostEqual(values["swinging_strike_pct"], 40.0)
        self.assertAlmostEqual(values["zone_pct"], 60.0)
        self.assertAlmostEqual(values["home_run_pct"], 50.0)
        self.assertAlmostEqual(values["k_bb_pct"], 50.0)
        self.assertAlmostEqual(values["max_exit_velocity"], 108.0)
        self.assertAlmostEqual(values["xiso"], values["xslg"] - values["xba"])
        self.assertEqual(values["barrels"], 1.0)
        self.assertAlmostEqual(values["fly_ball_pct"], 100.0)
        self.assertAlmostEqual(values["pull_pct"], 100.0)

    def test_every_added_statistic_has_a_value_column_and_comes_after_savants_rows(self) -> None:
        self.assertEqual(pc.STATISTICS[:16], pc.DEFAULT_STATISTICS)
        self.assertTrue(all(item.shown_by_default for item in pc.DEFAULT_STATISTICS))
        self.assertFalse(any(item.shown_by_default for item in pc.EXTRAS))
        self.assertEqual({item.section for item in pc.EXTRAS}, {"Pitching"})
        labels = [item.label for item in pc.STATISTICS]
        self.assertEqual(len(labels), len(set(labels)))
        values = pc.pitching_values(totals([pitch()]))
        self.assertTrue({item.key for item in pc.EXTRAS} <= set(values.columns))


class TestRows(unittest.TestCase):
    def test_lower_is_better_for_what_a_pitcher_allows(self) -> None:
        rows = card(9)
        first, second = row_of(rows, 1, "xERA"), row_of(rows, 2, "xERA")
        self.assertGreater(float(first["percentile"]), float(second["percentile"]))
        self.assertLess(float(first["value"]), float(second["value"]))
        self.assertEqual(row_of(rows, 2, "Fastball Velo")["percentile"], 75.0)
        self.assertEqual(len(rows), 2 * len(pc.STATISTICS))

    def test_a_family_never_thrown_says_so(self) -> None:
        rows = card(0)
        none = row_of(rows, 1, "Offspeed Run Value")
        self.assertTrue(pd.isna(none["value"]))
        self.assertTrue(pd.isna(none["percentile"]))
        self.assertEqual(none["percentile_source"], "none thrown")
        self.assertEqual(row_of(rows, 2, "Offspeed Run Value")["value"], 0.0)

    def test_splits_add_up_and_rank_within_a_side(self) -> None:
        whole, split = totals(season_rows()), totals(season_rows(), by_side=True)
        self.assertEqual(split_mismatches(whole, split.drop(columns="batter_side")), 0)
        games = pd.DataFrame({"season": [2026], "team_games": [8.0]})
        names = pd.DataFrame({"player_id": [1], "player_name": ["One"]})
        out_frame = pc.build_split_frame(whole, split, games, names)
        self.assertEqual(len(out_frame), 2 * 2 * len(pc.SPLIT_STATISTICS))
        self.assertAlmostEqual(out_frame["qualifying_pa"].iloc[0], 1.25 * 8 / 2)
        self.assertEqual(set(out_frame["percentile_source"].dropna()), {"computed"})
        k = out_frame[(out_frame["stat"] == "K %") & (out_frame["batter_side"] == "L")]
        self.assertEqual(k.sort_values("player_id")["percentile"].tolist(), [75.0, 25.0])


if __name__ == "__main__":
    unittest.main()
