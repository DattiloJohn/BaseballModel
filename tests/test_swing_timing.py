"""Tests for src/pitch_metrics/swing_timing.py on hand-made pitches in an in-memory DuckDB.

Every count, window and share below is worked out by hand from the pitches in the fixtures, so the
tests check numbers, not only that the SQL runs.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Hashable
from typing import Any, ClassVar, cast

import duckdb
import numpy as np
import pandas as pd

from src.features import feature_sets
from src.modeling import model_experiments as me
from src.pitch_metrics import swing_timing as st
from tests.support import create_table, query_value

PITCH_DEFAULTS: dict[str, Any] = {
    "pitcher": 50,
    "description": "ball",
    "pitch_type": "FF",
    "release_speed": 94.0,
    "woba_denom": np.nan,
    "type": "B",
    "launch_speed": np.nan,
    "hc_x": np.nan,
    "hc_y": np.nan,
    "bb_type": None,
    "stand": "R",
    "strikes": 0,
    "zone": 11,
    "bat_speed": np.nan,
    "swing_length": np.nan,
    "attack_angle": np.nan,
    "swing_path_tilt": np.nan,
    "attack_direction": np.nan,
    "intercept_ball_minus_batter_pos_y_inches": np.nan,
    "plate_x": 0.0,
    "inning_topbot": "Bot",
    "launch_angle": np.nan,
    "game_year": 2024,
}
PULLED_FOR_RIGHTY: dict[str, float] = {"hc_x": 60.0, "hc_y": 120.0}
"""Spray angle about -40 degrees: left field, the pull side of a right-handed batter."""
IN_PLAY: dict[str, Any] = {"description": "hit_into_play", "woba_denom": 1.0, "type": "X"}


def pitch(batter: int, game_pk: int, **values: Any) -> dict[str, Any]:
    """One pitch: a taken ball outside the zone unless ``values`` say otherwise."""
    return {"batter": batter, "game_pk": game_pk, **PITCH_DEFAULTS, **values}


def games_frame(starts: dict[int, str]) -> pd.DataFrame:
    """``silver.games`` rows: game pk to its first-pitch timestamp."""
    stamps = pd.to_datetime(pd.Series(starts))
    return pd.DataFrame(
        {
            "game_pk": list(starts),
            "season": stamps.dt.year.to_numpy(),
            "local_date": stamps.dt.date.to_numpy(),
            "game_date": stamps.to_numpy(),
            "home_team_id": 1,
            "away_team_id": 2,
        }
    )


WINDOWS_SCHEMA: str = "context VARCHAR, depth_low DOUBLE, depth_high DOUBLE, fit_balls BIGINT"


def warehouse(
    pitches: list[dict[str, Any]],
    starts: dict[int, str],
    starters: dict[int, tuple[int, int]] | None = None,
    windows: tuple[tuple[str, float, float], ...] = (),
) -> duckdb.DuckDBPyConnection:
    """An in-memory warehouse: pitches, games, the box score and the timing windows.

    ``gold.timing_windows`` is empty unless ``windows`` gives context, low and high.
    """
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
    connection.execute(f"CREATE TABLE {st.TIMING_WINDOW_TABLE} ({WINDOWS_SCHEMA})")
    for context, low, high in windows:
        connection.execute(
            f"INSERT INTO {st.TIMING_WINDOW_TABLE} VALUES (?, ?, ?, 100)", [context, low, high]
        )
    create_table(connection, "silver.games", games_frame(starts))
    text = {
        column: "string"
        for column in ("description", "pitch_type", "type", "bb_type", "stand", "inning_topbot")
    }
    create_table(connection, "silver.pitches", pd.DataFrame(pitches).astype(text))  # as in silver
    box = starters or {game: (50, 60) for game in starts}
    create_table(
        connection,
        "silver.game_boxscore",
        pd.DataFrame(
            {
                "game_pk": list(box),
                "homeSP_ID": [home for home, _ in box.values()],
                "awaySP_ID": [away for _, away in box.values()],
            }
        ),
    )
    return connection


def cell(frame: pd.DataFrame, key: Hashable, column: str) -> float:
    """One value of ``frame`` as a number (a NULL reads NaN)."""
    value = frame.at[key, column]
    return math.nan if pd.isna(value) else float(cast("float", value))


def counts(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The per-(batter, game) numerators and denominators, indexed by batter and game."""
    frame = connection.execute(st.batter_counts_sql()).df()
    return frame.set_index(["mlbam_id", "game_pk"])


def rate(frame: pd.DataFrame, key: Hashable, name: str) -> tuple[float, int]:
    """A rate's numerator and denominator for one (batter, game) of a counts frame."""
    return cell(frame, key, f"{name}_num"), int(cell(frame, key, f"{name}_den"))


# ---------------------------------------------------------------------------
# Pitch classification and denominators
# ---------------------------------------------------------------------------
class TestPitchClassification(unittest.TestCase):
    """One right-handed batter's game, built so each rate's numerator and denominator is known."""

    frame: ClassVar[pd.DataFrame]

    @classmethod
    def setUpClass(cls) -> None:
        pitches = [
            # 1. 97 mph four-seamer in the zone, swing and miss (tracked, 74 mph, toward the pull side)
            pitch(1, 100, pitch_type="FF", release_speed=97.0, description="swinging_strike",
                  zone=5, bat_speed=74.0, swing_length=7.1, attack_angle=10.0,
                  swing_path_tilt=30.0, attack_direction=-5.0,
                  intercept_ball_minus_batter_pos_y_inches=50.0),  # a miss has a point too
            # 2. exactly 96.0 mph: the 96+ band. A foul in the zone; a 45 mph swing is not tracked
            pitch(1, 100, pitch_type="FF", release_speed=96.0, description="foul", zone=5,
                  bat_speed=45.0, intercept_ball_minus_batter_pos_y_inches=30.0),
            # 3. 98.5 mph in play, pulled, 101 mph off a 76 mph swing: hard and squared up
            pitch(1, 100, pitch_type="FF", release_speed=98.5, zone=5, launch_speed=101.0,
                  bat_speed=76.0, intercept_ball_minus_batter_pos_y_inches=36.0,
                  **IN_PLAY, **PULLED_FOR_RIGHTY),
            # 4. 97.2 mph out of the zone, taken: a 96+ chase opportunity
            pitch(1, 100, pitch_type="FF", release_speed=97.2, zone=13),
            # 5. exactly 93.0 mph sinker high in the zone, foul tip with two strikes: a whiff
            pitch(1, 100, pitch_type="SI", release_speed=93.0, description="foul_tip", zone=2,
                  strikes=2),
            # 6. 92.99 mph four-seamer called in the zone: the under-93 band, no swing
            pitch(1, 100, pitch_type="FF", release_speed=92.99, description="called_strike", zone=1),
            # 7. a sweeper swung through: the slider family
            pitch(1, 100, pitch_type="ST", release_speed=84.0, description="swinging_strike"),
            # 8. no pitch type: in no family
            pitch(1, 100, pitch_type=None, release_speed=80.0, description="swinging_strike"),
            # 9. a missed bunt on a changeup: a swing and a whiff, never a tracked swing
            pitch(1, 100, pitch_type="CH", release_speed=85.0, description="missed_bunt",
                  bat_speed=55.0),
            # 10. a bunt in play off a changeup (ends the plate appearance): batted, no direction
            pitch(1, 100, pitch_type="CH", release_speed=85.0, launch_speed=50.0, bb_type="bunt",
                  **IN_PLAY, **PULLED_FOR_RIGHTY),
            # 11. a sacrifice bunt: in play but not a plate appearance, so not a batted ball
            pitch(1, 100, pitch_type="CH", release_speed=85.0, description="hit_into_play",
                  woba_denom=0.0, type="X", launch_speed=40.0, bb_type="bunt"),
            # 12. no release speed: a fastball in no velocity band
            pitch(1, 100, pitch_type="FF", release_speed=np.nan, description="swinging_strike"),
        ]  # fmt: skip
        connection = warehouse(pitches, {100: "2024-06-01 19:05"})
        try:
            cls.frame = counts(connection)
        finally:
            connection.close()

    def check(self, name: str, numerator: float, denominator: int) -> None:
        self.assertEqual(rate(self.frame, (1, 100), name), (numerator, denominator), name)

    def test_velocity_bands_and_their_boundaries(self) -> None:
        self.check("swing_pct_fb_96p", 3, 4)  # pitches 1-4 (96.0 is in the band), three swings
        self.check("whiff_pct_fb_96p", 1, 3)
        self.check("hardhit_pct_fb_96p", 1, 1)
        self.check("whiff_pct_fb_93_96", 1, 1)  # 93.0 is in 93-96; the foul tip is a whiff
        self.check("swing_pct_fb_lt93", 0, 1)  # 92.99 is under 93
        self.check("whiff_pct_fb_lt93", 0, 0)
        self.check("chase_pct_fb_96p", 0, 1)

    def test_contact_rates_use_swings_as_the_denominator(self) -> None:
        self.check("z_contact_pct", 2, 4)  # in-zone swings: 1 (miss), 2, 3, 5 (foul tip = miss)
        self.check("two_strike_whiff_pct", 1, 1)
        # the zone-2 sinker and the speedless four-seamer in zone 11 (above the zone); the zone-1
        # take is not a swing. A fastball needs no speed to be high.
        self.check("high_fb_whiff_pct", 2, 2)

    def test_pitch_families_and_missing_types(self) -> None:
        self.check("whiff_pct_slider", 1, 1)  # the sweeper counts as a slider
        self.check("whiff_pct_offspeed", 1, 3)  # missed bunt, bunt in play, sacrifice bunt
        self.check("hardhit_pct_offspeed", 0, 1)  # the sacrifice bunt is not a batted ball
        family_swings = sum(
            rate(self.frame, (1, 100), f"whiff_pct_{family.name}")[1]
            for family in st.SETTINGS.pitch_families
        )
        self.assertEqual(family_swings, 9)  # 10 swings; only pitch 8 (no type) is in no family

    def test_direction_excludes_bunts_and_flips_for_lefties(self) -> None:
        self.check("pull_pct", 1, 1)  # only pitch 3: the bunt (10) and sacrifice (11) are out
        self.check("oppo_pct", 0, 1)

    def test_bat_tracking_definitions(self) -> None:
        self.check("bat_speed", 150.0, 2)  # pitches 1 and 3; 45 mph and the bunt are left out
        self.check("fast_swing_pct", 1, 2)
        self.check("swing_length", 7.1, 1)
        self.check("attack_direction_pull", 5.0, 1)  # -5 for a righty points to the pull side
        self.check("contact_depth", 66.0, 2)  # contact swings with a contact point: 2 and 3
        self.check("contact_depth_fb_96p", 66.0, 2)
        # squared up: 101 >= 0.8 * (1.23 * 76 + 0.23 * 98.5) = 92.9
        self.check("squared_up_pct", 1, 1)


class TestLeftHandedDirection(unittest.TestCase):
    def test_the_same_spray_is_the_opposite_field_for_a_lefty(self) -> None:
        pitches = [pitch(2, 100, stand="L", launch_speed=90.0, **IN_PLAY, **PULLED_FOR_RIGHTY)]
        connection = warehouse(pitches, {100: "2024-06-01 19:05"})
        try:
            frame = counts(connection)
        finally:
            connection.close()
        self.assertEqual(rate(frame, (2, 100), "pull_pct"), (0.0, 1))
        self.assertEqual(rate(frame, (2, 100), "oppo_pct"), (1.0, 1))


# ---------------------------------------------------------------------------
# Windows, look-ahead and doubleheaders
# ---------------------------------------------------------------------------
def swing_at_97(batter: int, game_pk: int, whiff: bool, **values: Any) -> dict[str, Any]:
    """A 97 mph four-seamer swung at: a whiff or a foul."""
    return pitch(batter, game_pk, release_speed=97.0, zone=5,
                 description="swinging_strike" if whiff else "foul", **values)  # fmt: skip


class TestWindows(unittest.TestCase):
    """Batter 1 over two seasons; batter 2 sets the league rate with him."""

    table: ClassVar[pd.DataFrame]
    starts: ClassVar[dict[int, str]] = {
        1: "2022-06-01 19:05",
        2: "2022-06-02 19:05",
        3: "2023-06-01 19:05",
        4: "2023-06-02 19:05",
        5: "2023-06-03 19:05",
    }

    @classmethod
    def setUpClass(cls) -> None:
        pitches = [
            swing_at_97(1, 1, whiff=True),
            swing_at_97(1, 2, whiff=False),
            swing_at_97(2, 1, whiff=True),
            swing_at_97(2, 2, whiff=True),  # 2022 league: 3 whiffs in 4 swings
            swing_at_97(1, 3, whiff=True),
            swing_at_97(1, 4, whiff=True, bat_speed=70.0),  # tracking starts in game 4
            swing_at_97(1, 5, whiff=False, bat_speed=72.0),
            swing_at_97(2, 3, whiff=False),
        ]
        connection = warehouse(pitches, cls.starts)
        try:
            cls.table = (
                connection.execute(st.batter_table_sql()).df().set_index(["mlbam_id", "game_pk"])
            )
        finally:
            connection.close()

    def value(self, batter: int, game: int, column: str) -> float:
        return cell(self.table, (batter, game), column)

    def test_a_game_never_counts_toward_itself(self) -> None:
        self.assertTrue(math.isnan(self.value(1, 1, "whiff_pct_fb_96p_std")))
        self.assertTrue(math.isnan(self.value(1, 1, "whiff_pct_fb_96p_career")))
        self.assertEqual(self.value(1, 2, "whiff_pct_fb_96p_std"), 1.0)  # game 1 only

    def test_season_windows_reset_and_the_career_continues(self) -> None:
        self.assertTrue(math.isnan(self.value(1, 3, "whiff_pct_fb_96p_std")))
        self.assertEqual(self.value(1, 3, "whiff_pct_fb_96p_career"), 0.5)  # 1 of 2 in 2022
        self.assertEqual(self.value(1, 4, "whiff_pct_fb_96p_r15"), 1.0)
        self.assertAlmostEqual(self.value(1, 5, "whiff_pct_fb_96p_career"), 0.75)

    def test_empirical_bayes_shrinks_toward_the_previous_seasons_league_rate(self) -> None:
        k = st.STABILIZATION_POINTS["whiff_pct_fb_96p"]
        league_2022 = 3 / 4  # the 2023 target; 2023's own league rate never enters
        prior = (1 + league_2022 * k) / (2 + k)  # batter 1's 2022: 1 whiff in 2 swings
        self.assertAlmostEqual(self.value(1, 3, "whiff_pct_fb_96p_eb"), round(prior, 4), places=4)
        expected = (2 + prior * k) / (2 + k)  # games 3 and 4: 2 whiffs in 2 swings
        self.assertAlmostEqual(
            self.value(1, 5, "whiff_pct_fb_96p_eb"), round(expected, 4), places=4
        )

    def test_the_first_season_shrinks_toward_its_own_league_rate(self) -> None:
        k = st.STABILIZATION_POINTS["whiff_pct_fb_96p"]
        league_2022 = 3 / 4
        expected = (1 + league_2022 * k) / (1 + k)  # game 2: game 1's whiff, prior = league
        self.assertAlmostEqual(
            self.value(1, 2, "whiff_pct_fb_96p_eb"), round(expected, 4), places=4
        )

    def test_bat_tracking_is_never_filled_in_before_it_was_measured(self) -> None:
        for game in (1, 2, 3, 4):  # game 4 is the first measured game: nothing before it counts
            self.assertTrue(math.isnan(self.value(1, game, "bat_speed_eb")), game)
        k = st.STABILIZATION_POINTS["bat_speed"]
        # game 5: game 4's 70 mph, shrunk toward the 2023 league mean (its first measured season)
        league = (70.0 + 72.0) / 2
        prior = league  # no earlier tracked season
        self.assertAlmostEqual(
            self.value(1, 5, "bat_speed_eb"), round((70.0 + prior * k) / (1 + k), 2), places=2
        )


class TestDoubleheader(unittest.TestCase):
    def test_games_roll_in_first_pitch_order_not_game_pk_order(self) -> None:
        # game 900 starts first although its game pk is the larger
        starts = {800: "2024-06-01 19:05", 900: "2024-06-01 13:05"}
        pitches = [swing_at_97(1, 900, whiff=True), swing_at_97(1, 800, whiff=False)]
        connection = warehouse(pitches, starts)
        try:
            table = connection.execute(st.batter_table_sql()).df().set_index("game_pk")
        finally:
            connection.close()
        self.assertTrue(math.isnan(cell(table, 900, "whiff_pct_fb_96p_std")))
        self.assertEqual(cell(table, 800, "whiff_pct_fb_96p_std"), 1.0)


# ---------------------------------------------------------------------------
# The starter's mix
# ---------------------------------------------------------------------------
class TestStarterMix(unittest.TestCase):
    """Pitcher 7 starts at home in games 1-4 (2023: game 1; 2024: games 2-4)."""

    mix: ClassVar[pd.DataFrame]
    settings: ClassVar[st.SwingTimingSettings] = st.SwingTimingSettings(
        starter_mix_starts=2, starter_mix_prior_pitches=10.0
    )

    @classmethod
    def setUpClass(cls) -> None:
        starts = {1: "2023-06-01 19:05", 2: "2024-06-01 19:05", 3: "2024-06-06 19:05",
                  4: "2024-06-11 19:05"}  # fmt: skip
        pitches = (
            [pitch(1, 1, pitcher=7, pitch_type="FF", release_speed=97.0)] * 10
            + [pitch(1, 2, pitcher=7, pitch_type="SL", release_speed=85.0)] * 10
            + [pitch(1, 3, pitcher=7, pitch_type="FF", release_speed=91.0)] * 5
            + [pitch(1, 3, pitcher=7, pitch_type="SL", release_speed=85.0)] * 5
            + [pitch(1, 4, pitcher=7, pitch_type="CU", release_speed=80.0)] * 10
        )
        connection = warehouse(pitches, starts, {game: (7, 8) for game in starts})
        try:
            cls.mix = connection.execute(st.mix_table_sql(cls.settings)).df()
        finally:
            connection.close()
        cls.mix = cls.mix[cls.mix["is_home"]].set_index("game_pk")

    def test_a_debut_reads_the_league_mix(self) -> None:
        # 2023 has no earlier season, so its target is its own league mix: all four-seamers
        self.assertEqual(cell(self.mix, 1, "mix_prior_pitches"), 0)
        self.assertEqual(cell(self.mix, 1, "share_four_seam"), 1.0)

    def test_only_previous_starts_count_and_the_window_is_two_starts(self) -> None:
        k = 10.0
        # game 4: games 2 and 3 (15 sliders, 5 four-seamers); game 1 is three starts back.
        # Its target is 2023's league mix (all four-seamers), not 2024's.
        self.assertEqual(cell(self.mix, 4, "mix_prior_pitches"), 20)
        self.assertAlmostEqual(cell(self.mix, 4, "share_slider"), round(15 / (20 + k), 4))
        self.assertAlmostEqual(cell(self.mix, 4, "share_four_seam"), round((5 + k) / (20 + k), 4))
        self.assertEqual(cell(self.mix, 4, "share_curveball"), 0.0)  # game 4's own curveballs

    def test_fastball_band_shares_use_fastballs_only(self) -> None:
        k = 10.0
        # game 4: five 91 mph four-seamers (under 93); 2023's fastballs were all 97 (96+)
        self.assertAlmostEqual(cell(self.mix, 4, "fb_share_lt93"), round(5 / (5 + k), 4))
        self.assertAlmostEqual(cell(self.mix, 4, "fb_share_96p"), round(k / (5 + k), 4))

    def test_shares_add_to_one(self) -> None:
        families = [st.family_share_column(f) for f in st.SETTINGS.pitch_families]
        bands = [st.band_share_column(b) for b in st.SETTINGS.velocity_bands]
        np.testing.assert_allclose(self.mix[families].sum(axis=1), 1.0, atol=1e-3)
        np.testing.assert_allclose(self.mix[bands].sum(axis=1), 1.0, atol=1e-3)


# ---------------------------------------------------------------------------
# Lineups, matchups and slots
# ---------------------------------------------------------------------------
def batter_rows(game_pk: int, batters: list[int], value: float) -> pd.DataFrame:
    """Batter-table rows for ``batters``: every hitter column set to ``value``."""
    return pd.DataFrame(
        {
            "mlbam_id": batters,
            "game_pk": game_pk,
            "season": 2024,
            **{column: value for column in st.hitter_columns()},
        }
    )


class TestLineupTable(unittest.TestCase):
    """Game 1: nine home hitters (ids 1-9), six away hitters (ids 11-16)."""

    games: ClassVar[pd.DataFrame]
    settings: ClassVar[st.SwingTimingSettings] = st.SwingTimingSettings(min_lineup_hitters=8)

    @classmethod
    def setUpClass(cls) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        lineup = pd.DataFrame(
            {
                "game_pk": 1,
                "is_home": [True] * 9 + [False] * 6,
                "batting_order": list(range(1, 10)) + list(range(1, 7)),
                "mlbam_id": list(range(1, 10)) + list(range(11, 17)),
                "season": 2024,
            }
        )
        create_table(connection, "silver.lineup_actual", lineup)
        connection.execute(
            f"CREATE TABLE {st.TEAM_TIMING_TABLE} (game_pk BIGINT, is_home BOOLEAN, "
            "team_timing_pct DOUBLE, team_timing_level INTEGER)"
        )
        hitters = pd.concat(
            [batter_rows(1, list(range(1, 10)), 0.2), batter_rows(1, list(range(11, 17)), 0.3)]
        )
        # hitter 3 is better against sliders: a matchup that depends on the starter's mix
        hitters.loc[hitters["mlbam_id"] == 3, "whiff_pct_slider_eb"] = 0.1
        hitters = hitters[hitters["mlbam_id"] != 9]  # the home ninth hitter has no row
        create_table(connection, st.BATTER_TABLE, hitters)
        families = [st.family_share_column(f) for f in st.SETTINGS.pitch_families]
        bands = [st.band_share_column(b) for b in st.SETTINGS.velocity_bands]
        mix = pd.DataFrame({"game_pk": [1, 1], "is_home": [True, False]})
        for column in families + bands:
            mix[column] = 0.0
        mix.loc[mix["is_home"], "share_slider"] = 1.0  # the home starter throws only sliders
        mix.loc[~mix["is_home"], "share_four_seam"] = 1.0  # the away starter only four-seamers
        mix["fb_share_96p"] = 1.0
        create_table(connection, st.MIX_TABLE, mix)
        try:
            table = connection.execute(st.lineup_table_sql(cls.settings)).df()
            cls.games = table.set_index("game_pk")
        finally:
            connection.close()

    def test_home_hitters_face_the_away_starter(self) -> None:
        # the away starter throws four-seamers, so hitter 3's slider rate does not matter
        self.assertAlmostEqual(cell(self.games, 1, "home_batter_3_matchup_whiff_family"), 0.2)

    def test_slots_keep_their_side_and_a_missing_hitter_stays_missing(self) -> None:
        self.assertAlmostEqual(cell(self.games, 1, "home_batter_1_whiff_pct_fb_96p_eb"), 0.2)
        self.assertAlmostEqual(cell(self.games, 1, "away_batter_1_whiff_pct_fb_96p_eb"), 0.3)
        self.assertTrue(math.isnan(cell(self.games, 1, "home_batter_9_whiff_pct_fb_96p_eb")))
        self.assertTrue(math.isnan(cell(self.games, 1, "away_batter_7_whiff_pct_fb_96p_eb")))

    def test_aggregates_need_enough_hitters_and_ignore_missing_ones(self) -> None:
        # home: exactly 8 hitters with a value, the minimum; away: 6
        self.assertAlmostEqual(
            cell(self.games, 1, st.lineup_column("home", "whiff_pct_fb_96p_eb")), 0.2
        )
        self.assertTrue(
            math.isnan(cell(self.games, 1, st.lineup_column("away", "whiff_pct_fb_96p_eb")))
        )
        self.assertTrue(
            math.isnan(cell(self.games, 1, st.difference_column("whiff_pct_fb_96p_eb")))
        )


# ---------------------------------------------------------------------------
# Quality gates, registry and experiment wiring
# ---------------------------------------------------------------------------
class TestQualityGates(unittest.TestCase):
    def setUp(self) -> None:
        starts = {1: "2022-06-01 19:05", 2: "2023-06-02 19:05"}
        pitches = [swing_at_97(1, 1, whiff=True), swing_at_97(1, 2, whiff=False)]
        self.connection = warehouse(pitches, starts)
        self.connection.execute(
            "CREATE TABLE silver.lineup_actual (game_pk BIGINT, is_home BOOLEAN, "
            "batting_order TINYINT, mlbam_id BIGINT, season SMALLINT)"
        )
        st.build_tables(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_a_clean_build_passes(self) -> None:
        report = st.quality_report(self.connection)
        for check in st.QUALITY_ZERO_CHECKS:
            self.assertEqual(getattr(report, check), 0, check)

    def test_planted_faults_are_caught(self) -> None:
        self.connection.execute(
            f"INSERT INTO {st.BATTER_TABLE} SELECT * FROM {st.BATTER_TABLE} WHERE game_pk = 2"
        )
        self.connection.execute(
            f"UPDATE {st.BATTER_TABLE} SET whiff_pct_fb_96p_std = 0.5 WHERE game_pk = 1"
        )
        self.connection.execute(f"UPDATE {st.BATTER_TABLE} SET bat_speed_eb = 70 WHERE game_pk = 1")
        self.connection.execute(
            f"UPDATE {st.TEAM_TIMING_TABLE} SET team_timing_level = 7, team_timing_pct = 0.3 "
            "WHERE game_pk = 1 AND is_home"
        )
        self.connection.execute(
            f"INSERT INTO {st.LINEUP_TABLE} (game_pk, home_team_timing_level, "
            "home_team_timing_great, home_team_timing_good, home_lineup_timing_poor_pct, "
            "home_lineup_timing_below_average_pct, home_lineup_timing_average_pct, "
            "home_lineup_timing_good_pct, home_lineup_timing_great_pct) "
            "VALUES (999, 5, 1, 1, 0.5, 0.1, 0.1, 0.1, 0.1)"
        )
        report = st.quality_report(self.connection)
        self.assertEqual(report.team_levels_out_of_range, 1)
        self.assertEqual(report.team_timing_before_tracking, 1)  # game 1 is in 2022
        self.assertEqual(report.flags_not_one_hot, 1)
        self.assertEqual(report.level_shares_not_summing, 1)
        self.assertEqual(report.duplicate_batter_games, 1)
        self.assertEqual(report.season_value_on_first_game, 1)
        self.assertEqual(report.tracking_before_measured, 1)


class TestRegistry(unittest.TestCase):
    def test_names_are_unique_and_every_rate_has_a_measured_weight(self) -> None:
        names = [rate.name for rate in st.SWING_RATES]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), set(st.STABILIZATION_POINTS))
        self.assertEqual(len(st.MODEL_COLUMNS), len(set(st.MODEL_COLUMNS)))

    def test_only_bat_tracking_and_timing_start_in_2023_and_they_are_direct(self) -> None:
        for swing_rate in st.SWING_RATES:
            direct = swing_rate.kind == "direct"
            self.assertEqual(swing_rate.first_season == 2023, direct, swing_rate.name)
            self.assertEqual(
                swing_rate.group in ("bat_tracking", "timing"), direct, swing_rate.name
            )

    def test_slot_columns_follow_the_player_slot_convention(self) -> None:
        self.assertEqual(
            st.slot_column("home", 3, "z_contact_pct_eb"), "home_batter_3_z_contact_pct_eb"
        )
        self.assertEqual(len(st.group_columns("slots")), 2 * 9 * len(st.SLOT_METRICS))

    def test_velocity_bands_must_be_contiguous(self) -> None:
        with self.assertRaisesRegex(ValueError, "contiguous"):
            st.SwingTimingSettings(
                velocity_bands=(
                    st.VelocityBand(name="slow", low=None, high=90.0),
                    st.VelocityBand(name="fast", low=95.0, high=None),
                )
            )

    def test_a_band_predicate_excludes_missing_speeds(self) -> None:
        connection = duckdb.connect(":memory:")
        try:
            band = st.SETTINGS.band("96p")
            inside = query_value(
                connection,
                f"SELECT count(*) FROM (VALUES (96.0), (95.99), (NULL)) t(release_speed) "
                f"WHERE {band.predicate()}",
            )
        finally:
            connection.close()
        self.assertEqual(inside, 1)


class TestExperimentWiring(unittest.TestCase):
    def test_suites_use_the_standard_protocol_without_bat_tracking(self) -> None:
        for suite in ("swing_compact", "swing_v2"):
            expected = me.ELO_ANCHORED_PROTOCOL if suite.endswith("_compact") else me.PROTOCOL
            self.assertEqual(me.SUITE_PROTOCOLS[suite], expected)
            self.assertIs(me.FAMILY_SUITES[suite][0], me.SWING_FAMILY)
        self.assertNotIn("bat_tracking", me.SWING_FAMILY.group_columns)
        self.assertEqual(me.SWING_FAMILY.variants[0][2], ())  # the first variant is the baseline
        self.assertEqual(
            feature_sets.SWING_GROUP_COLUMNS["matchup"],
            ("lineup_matchup_whiff_family_diff", "lineup_matchup_whiff_velocity_diff"),
        )

    def test_swing_columns_join_by_game_and_only_model_columns_are_allowed(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA gold")
        table = pd.DataFrame({"game_pk": [10, 30]})
        for column in st.MODEL_COLUMNS:
            table[column] = 0.0
        table.loc[1, "lineup_matchup_whiff_family_diff"] = 0.05
        create_table(connection, st.LINEUP_TABLE, table)
        frame = pd.DataFrame({"game_pk": [30, 20, 10]}, index=[4, 5, 6])
        try:
            merged = me.with_family_tables(connection, frame, ("lineup_matchup_whiff_family_diff",))
            with self.assertRaisesRegex(feature_sets.FeatureLeakageError, "home_lineup"):
                me.with_family_table(
                    connection, frame, ("home_lineup_matchup_whiff_family",), me.SWING_TABLE
                )
        finally:
            connection.close()
        self.assertEqual(list(merged.index), [4, 5, 6])
        self.assertAlmostEqual(cell(merged, 4, "lineup_matchup_whiff_family_diff"), 0.05)
        self.assertTrue(math.isnan(cell(merged, 5, "lineup_matchup_whiff_family_diff")))


# ---------------------------------------------------------------------------
# Timing: contexts, windows, well-timed swings, levels, team and lineup
# ---------------------------------------------------------------------------
def tracked(batter: int, game_pk: int, depth: float | None, **values: Any) -> dict[str, Any]:
    """A tracked 70 mph swing (a foul unless ``values`` say otherwise) at a middle four-seamer."""
    fields: dict[str, Any] = {"description": "foul", "pitch_type": "FF", "bat_speed": 70.0,
                              "intercept_ball_minus_batter_pos_y_inches": depth, **values}  # fmt: skip
    return pitch(batter, game_pk, **fields)


class TestTimingContext(unittest.TestCase):
    def test_class_and_location_with_the_batters_side(self) -> None:
        connection = duckdb.connect(":memory:")
        rows = [("FF", -0.5, "R"), ("FF", -0.5, "L"), ("SL", 0.1, "R"), ("KN", 0.0, "R"),
                ("FF", None, "R"), ("CH", 0.4, None)]  # fmt: skip
        try:
            frame = pd.DataFrame(rows, columns=["pitch_type", "plate_x", "stand"])
            connection.register("p", frame)
            contexts = [
                row[0]
                for row in connection.execute(
                    f"SELECT {st.timing_context_sql(st.SETTINGS)} FROM p"
                ).fetchall()
            ]
        finally:
            connection.close()
        # -0.5 ft is toward a righty (inside) and away from a lefty (outside); no type, no
        # location and no side all give no context
        self.assertEqual(contexts, ["hard_in", "hard_out", "breaking_mid", None, None, None])


class TestTimingWindows(unittest.TestCase):
    def test_the_window_is_the_middle_of_well_hit_depths_in_the_fit_seasons(self) -> None:
        well_hit = {"launch_speed": 100.0, "launch_angle": 20, **IN_PLAY}
        pitches = [pitch(1, 100, game_year=2024, intercept_ball_minus_batter_pos_y_inches=depth,
                         **well_hit) for depth in (20.0, 24.0, 28.0, 32.0, 36.0)]  # fmt: skip
        pitches += [
            pitch(1, 101, game_year=2025, intercept_ball_minus_batter_pos_y_inches=60.0, **well_hit),
            pitch(1, 100, game_year=2024, intercept_ball_minus_batter_pos_y_inches=60.0,
                  **{**well_hit, "launch_speed": 90.0}),  # not hard
            pitch(1, 100, game_year=2024, intercept_ball_minus_batter_pos_y_inches=60.0,
                  **{**well_hit, "launch_angle": 40}),  # not a sweet-spot angle
            pitch(1, 100, game_year=2024, intercept_ball_minus_batter_pos_y_inches=60.0,
                  bb_type="bunt", **well_hit),
        ]  # fmt: skip
        connection = warehouse(pitches, {100: "2024-06-01 19:05", 101: "2025-06-01 19:05"})
        try:
            windows = connection.execute(st.timing_windows_sql(st.SETTINGS)).df()
        finally:
            connection.close()
        self.assertEqual(windows["context"].tolist(), ["hard_mid"])
        self.assertEqual(cell(windows, 0, "depth_low"), 24.0)  # quartiles of 20..36
        self.assertEqual(cell(windows, 0, "depth_high"), 32.0)
        self.assertEqual(cell(windows, 0, "fit_balls"), 5)


class TestGoodTiming(unittest.TestCase):
    WINDOWS: ClassVar[tuple[tuple[str, float, float], ...]] = (
        ("hard_mid", 24.0, 32.0),
        ("hard_in", 28.0, 35.0),
    )

    def test_well_timed_swings_and_what_counts_as_a_tracked_swing(self) -> None:
        pitches = [
            tracked(1, 100, 30.0),  # in the middle window: well timed
            tracked(1, 100, 24.0),  # exactly on the window's edge: well timed
            tracked(1, 100, 40.0, description="swinging_strike"),  # a whiff, early: counted
            tracked(1, 100, 33.0, plate_x=-0.5, launch_speed=95.0, **IN_PLAY),  # inside: on time
            tracked(1, 100, 30.0, bat_speed=45.0),  # too slow to be a tracked swing
            tracked(1, 100, 30.0, pitch_type="KN"),  # no timing class
            tracked(1, 100, None),  # no contact point
            tracked(1, 100, 30.0, description="missed_bunt"),  # a bunt
            tracked(1, 100, 30.0, plate_x=np.nan),  # no location: not the middle
        ]
        connection = warehouse(pitches, {100: "2024-06-01 19:05"}, windows=self.WINDOWS)
        try:
            frame = counts(connection)
        finally:
            connection.close()
        self.assertEqual(rate(frame, (1, 100), "good_timing_pct"), (3.0, 4))


class TestLevels(unittest.TestCase):
    def test_the_five_levels_and_their_edges(self) -> None:
        connection = duckdb.connect(":memory:")
        values = [0.05, 0.10, 0.25, 0.30, 0.65, 0.70, 0.85, 0.90, 0.95, None]
        try:
            frame = pd.DataFrame({"v": values, "p1": 0.10, "p2": 0.30, "p3": 0.70, "p4": 0.90})
            connection.register("c", frame)
            levels = [
                row[0]
                for row in connection.execute(f"SELECT {st.level_sql('v', 'c')} FROM c").fetchall()
            ]
            connection.register("c", frame.assign(p1=np.nan))  # no cut points: no level
            missing = connection.execute(f"SELECT {st.level_sql('v', 'c')} FROM c").fetchall()
        finally:
            connection.close()
        self.assertEqual(levels, [1, 2, 2, 3, 3, 4, 4, 5, 5, None])  # an edge belongs above it
        self.assertTrue(all(row[0] is None for row in missing))
        self.assertEqual(st.TIMING_LEVELS[4], "great")

    def test_cut_points_come_from_the_previous_season(self) -> None:
        connection = duckdb.connect(":memory:")
        frame = pd.DataFrame(
            {
                "season": [2023] * 10 + [2024] * 10 + [2025],
                "x": [*np.arange(1.0, 11.0), *np.arange(101.0, 111.0), np.nan],
            }
        )
        try:
            connection.register("t", frame)
            cuts = (
                connection.execute(st.previous_season_cutoffs_sql("SELECT season, x FROM t", "x"))
                .df()
                .set_index("season")
            )
        finally:
            connection.close()
        self.assertEqual(sorted(cuts.index), [2023, 2024])  # 2025 has no values
        own_2023 = np.quantile(np.arange(1.0, 11.0), [0.1, 0.3, 0.7, 0.9])
        for index, expected in enumerate(own_2023, start=1):
            self.assertAlmostEqual(cell(cuts, 2023, f"p{index}"), expected)  # first season: own
            self.assertAlmostEqual(cell(cuts, 2024, f"p{index}"), expected)  # 2024: 2023's


class TestTeamTiming(unittest.TestCase):
    """Home team 1 (bottom halves); two-game window and a 10-swing prior."""

    table: ClassVar[pd.DataFrame]
    settings: ClassVar[st.SwingTimingSettings] = st.SwingTimingSettings(
        team_timing_games=2, team_timing_prior_swings=10.0
    )

    @classmethod
    def setUpClass(cls) -> None:
        starts = {1: "2024-06-01 19:05", 2: "2024-06-02 19:05", 3: "2024-06-03 19:05",
                  4: "2024-06-04 19:05", 5: "2025-06-01 19:05"}  # fmt: skip
        pitches = [
            tracked(7, 1, 30.0), tracked(7, 1, 40.0),  # game 1: 1 of 2 well timed
            tracked(7, 2, 30.0), tracked(7, 2, 30.0),  # game 2: 2 of 2
            tracked(7, 3, 40.0), tracked(7, 3, 40.0),  # game 3: 0 of 2
            tracked(7, 4, 30.0),
            tracked(9, 1, 30.0, inning_topbot="Top"),  # the away team's swing
            tracked(7, 5, 30.0),
        ]  # fmt: skip
        connection = warehouse(pitches, starts, windows=(("hard_mid", 24.0, 32.0),))
        try:
            cls.table = connection.execute(st.team_timing_sql(cls.settings)).df()
        finally:
            connection.close()
        cls.table = cls.table[cls.table["is_home"]].set_index("game_pk")

    def test_nothing_before_the_first_measured_game(self) -> None:
        self.assertTrue(math.isnan(cell(self.table, 1, "team_timing_pct")))

    def test_the_share_uses_the_previous_games_only(self) -> None:
        # 2024, the first season, shrinks toward its own league share: 5 well-timed swings of 8
        # (four of seven home swings and the away team's one)
        k, league = 10.0, 5 / 8
        self.assertAlmostEqual(
            cell(self.table, 2, "team_timing_pct"), round((1 + k * league) / (2 + k), 4)
        )
        # game 4: the last two games (2 and 3): 2 of 4
        self.assertAlmostEqual(
            cell(self.table, 4, "team_timing_pct"), round((2 + k * league) / (4 + k), 4)
        )
        self.assertEqual(cell(self.table, 4, "timing_swings"), 4)

    def test_the_window_resets_with_the_season(self) -> None:
        k, league_2024 = 10.0, 5 / 8  # 2025 shrinks toward 2024's league share
        self.assertAlmostEqual(cell(self.table, 5, "team_timing_pct"), round(league_2024, 4))
        self.assertEqual(cell(self.table, 5, "timing_swings"), 0)
        self.assertTrue(k > 0)


class TestLineupTiming(unittest.TestCase):
    """2023 hitters set the cut points; game 1 (2024) has nine home hitters across the levels."""

    game: ClassVar[pd.DataFrame]

    @classmethod
    def setUpClass(cls) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
        home = [0.20, 0.21, 0.22, 0.25, 0.25, 0.26, 0.27, 0.28, 0.30]
        lineup = pd.DataFrame(
            {"game_pk": 1, "is_home": [True] * 9 + [False] * 9,
             "batting_order": list(range(1, 10)) * 2, "mlbam_id": list(range(1, 19)),
             "season": 2024}
        )  # fmt: skip
        create_table(connection, "silver.lineup_actual", lineup)
        rows = pd.concat(
            [batter_rows(1, list(range(1, 19)), 0.2), batter_rows(9, list(range(31, 41)), 0.2)]
        )
        rows.loc[rows["game_pk"] == 9, "season"] = 2023
        rows.loc[rows["game_pk"] == 9, st.TIMING_VALUE] = np.round(np.arange(0.20, 0.30, 0.01), 2)
        for hitter, value in zip(range(1, 10), home, strict=True):
            rows.loc[(rows["game_pk"] == 1) & (rows["mlbam_id"] == hitter), st.TIMING_VALUE] = value
        rows.loc[(rows["game_pk"] == 1) & (rows["mlbam_id"] > 12), st.TIMING_VALUE] = np.nan
        # away: only hitters 10-12 have a value, three of nine, under the seven needed
        create_table(connection, st.BATTER_TABLE, rows)
        families = [st.family_share_column(f) for f in st.SETTINGS.pitch_families]
        bands = [st.band_share_column(b) for b in st.SETTINGS.velocity_bands]
        mix = pd.DataFrame({"game_pk": [1, 1], "is_home": [True, False]})
        for column in families + bands:
            mix[column] = 1.0 / len(families) if column in families else 1.0 / len(bands)
        create_table(connection, st.MIX_TABLE, mix)
        create_table(
            connection,
            st.TEAM_TIMING_TABLE,
            pd.DataFrame({"game_pk": [1, 1], "is_home": [True, False],
                          "team_timing_pct": [0.4, np.nan], "team_timing_level": [5, None]}),
        )  # fmt: skip
        try:
            cls.game = connection.execute(st.lineup_table_sql()).df().set_index("game_pk")
        finally:
            connection.close()

    def test_lineup_shares_by_level_against_last_seasons_hitters(self) -> None:
        # 2023 values 0.20-0.29: cut points 0.209, 0.227, 0.263, 0.281
        expected = {"poor": 1, "below_average": 2, "average": 3, "good": 2, "great": 1}
        for level, hitters in expected.items():
            self.assertAlmostEqual(
                cell(self.game, 1, st.lineup_timing_share("home", level)), round(hitters / 9, 4)
            )
        for level in st.TIMING_LEVELS:  # three hitters with a value are too few
            self.assertTrue(math.isnan(cell(self.game, 1, st.lineup_timing_share("away", level))))

    def test_team_flags_are_one_hot_and_missing_without_a_level(self) -> None:
        flags = [
            cell(self.game, 1, st.team_timing_flag("home", level)) for level in st.TIMING_LEVELS
        ]
        self.assertEqual(flags, [0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertTrue(math.isnan(cell(self.game, 1, st.team_timing_flag("away", "great"))))
        self.assertEqual(cell(self.game, 1, "home_team_timing_level"), 5)


if __name__ == "__main__":
    unittest.main()
