"""Every Phase 5 bundle's ``table()`` builder on a synthetic warehouse.

``LeagueTests`` build all ten on four seeded seasons: their columns, their pinned values and
what a change to later, same-day or finished-later games may not move. ``DefinitionTests`` put
single rules against hand-worked values on a few games each.
"""

import unittest
from collections.abc import Iterable

import duckdb
import numpy as np
import pandas as pd

from src.modeling.bundles import base
from src.modeling.bundles.suites import BUNDLE_COLUMNS, BUNDLE_SUITES, BUNDLE_TABLES, BundleSuite
from tests.phase5_warehouse import (
    DOUBLEHEADER_DAY,
    League,
    SyntheticWarehouse,
    default_nine,
    league,
    stubbed_builders,
)

CUTOFF_DAY = "2017-04-20"
NOISE = 1e-7  # running sums over a different number of rows

# (sum, sum of absolute values) of each column over the seeded league. A change here means the
# builder now computes something else: check it against the pre-registration before re-pinning.
PINNED: dict[str, tuple[float, float]] = {
    "batted_field_diff": (-4.20026596, 51.6555385),
    "sp_site_diff": (0.536574001, 1.86318187),
    "sp_daynight_diff": (0.0691133374, 1.70295664),
    "sp_cold_diff": (0.156386455, 0.52211144),
    "sp_last_bb_diff": (-0.667714266, 28.7407507),
    "sp_park_diff": (0.76186655, 3.84219921),
    "volatility_x_elo": (-21.0875786, 48.43742),
    "siera_diff": (1.40906729, 6.54412893),
    "kalman_diff": (1.19804206, 12.1520126),
    "new_club_diff": (0, 2),
    "sp_former_diff": (0, 10),
    "mix_change_diff": (-0.150793537, 4.11960271),
    "velo_diff": (-0.649996771, 119.612806),
    "release_diff": (0.116021751, 5.95569526),
    "spot_diff": (1, 13),
    "hitters_former_diff": (-26, 26),
    "order_moves_diff": (6.77777778, 18.3333333),
    "order_cost_diff": (-1.47820547, 8.4999415),
    "exposure_diff": (-8.04891627, 75.885388),
    "instability_diff": (58, 516),
    "park_pa_diff": (223.505599, 238.775746),
    "lineup_vs_usual_diff": (-0.0576001423, 0.712008861),
    "lineup_var_x_elo": (0.0243208722, 0.270493281),
    "kalman_hit_diff": (-2.14540585, 4.66704422),
    "gas_hit_diff": (-1.95074579, 4.53312406),
    "cold_diff": (-0.152754169, 0.920767097),
    "changepoint_diff": (0.194820908, 1.3200625),
    "ev90_diff": (-42.5111865, 194.658219),
    "la_spread_diff": (-8.71917603, 141.00162),
    "park_neutral_diff": (0.0909587613, 0.240730976),
    "opp_adj_diff": (0.0542988464, 0.223839229),
    "ageing_diff": (-0.0500992643, 3.04705524),
    "shape_diff": (-0.133886134, 0.894705011),
    "gb_fb_diff": (0.00285050916, 0.0353909331),
    "log5_runs_diff": (-117.382733, 337.757087),
    "tto_diff": (-0.0157422954, 0.0772135672),
    "order_sim_diff": (-41.9933296, 90.3704658),
    "callup_diff": (7, 33),
    "closer_velo_diff": (4.96734257, 71.3913203),
    "active_diff": (-26, 250),
    "late_vs_bp_diff": (-4.83802802, 41.4246832),
    "exp_outs_diff": (-34.8427877, 348.061328),
    "sp_bp_gap_diff": (1.1231242, 5.4816699),
    "leverage_bp_diff": (-0.110297419, 2.2200345),
    "bp_xruns_diff": (0.146493371, 3.3397507),
    "makeup": (4, 4),
    "post_break": (32, 32),
    "season_series": (-8.69693533, 54.5268167),
    "opening_week": (56, 56),
    "overseas_diff": (0, 8),
    "prev_opp_diff": (-13.1115772, 155.877712),
    "coors_home": (169, 169),
    "park_cp_x_elo": (-0.306817008, 1.33506626),
    "bb_park_diff": (0.0793649187, 0.269061951),
    "coors_hangover_diff": (-216, 216),
    "ibb_diff": (-3.22353432, 34.7841808),
    "bunt_diff": (14.9830231, 46.4485783),
    "pinch_diff": (7.44619339, 40.2644577),
    "hook_diff": (-43.4824812, 126.051047),
    "ump_home_bias": (72.3115493, 268.91992),
}


def build(built: League, statements: Iterable[str] = ()) -> dict[BundleSuite, pd.DataFrame]:
    """All ten tables from the league, after ``statements`` have altered its warehouse."""
    connection = built.warehouse.connect()
    for statement in statements:
        connection.execute(statement)
    with stubbed_builders(frozenset(built.rescheduled)):
        return {suite: BUNDLE_TABLES[suite](connection, 2017) for suite in BUNDLE_SUITES}


def rewrite(game: int) -> list[str]:
    """Statements that change everything that happened in ``game``."""
    where = f"WHERE game_pk = {game}"
    lost = "CASE WHEN home_score > away_score THEN 0 ELSE 20 END"
    won = "CASE WHEN home_score > away_score THEN 20 ELSE 0 END"
    return [
        f"UPDATE bronze.mlb_pbp_plays SET event_type = 'home_run', description = 'flies out', "
        f"home_score = home_score + 3 * at_bat_index {where}",
        f"INSERT INTO bronze.mlb_pbp_events VALUES ({game}, 0, 'offensive_substitution', 1)",
        f"UPDATE silver.pitches SET release_speed = release_speed + 6, pfx_x = -pfx_x, "
        f"release_pos_x = release_pos_x + 1, launch_speed = launch_speed + 15, woba_value = 2.0, "
        f"description = CASE WHEN description = 'ball' THEN 'called_strike' ELSE description END "
        f"{where}",
        f"UPDATE silver.games SET home_score = {lost}, away_score = {won} {where}",
    ]


def moved(first: pd.DataFrame, second: pd.DataFrame, games: "pd.Index[int]") -> list[str]:
    """The columns that differ between two builds on ``games``."""
    gap = (first.loc[games] - second.reindex(first.index).loc[games]).abs()
    return [str(column) for column in gap if (gap[column] > NOISE).any()]


class LeagueTests(unittest.TestCase):
    built: League
    tables: dict[BundleSuite, pd.DataFrame]
    games: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        cls.built = league()
        cls.tables = build(cls.built)
        connection = cls.built.warehouse.connect()
        cls.games = connection.execute(
            "SELECT game_pk, season, strftime(local_date, '%Y-%m-%d') AS day FROM silver.games"
        ).df().set_index("game_pk")  # fmt: skip

    def on(self, chosen: "pd.Series[bool]") -> "pd.Index[int]":
        return self.games.index[chosen]

    def test_each_table_has_its_columns_for_every_game(self) -> None:
        recent = self.on(self.games["season"] >= 2016)
        for suite, table in self.tables.items():
            with self.subTest(suite):
                self.assertEqual(set(table.columns), set(BUNDLE_COLUMNS[suite]))
                self.assertEqual(sorted(table.index), sorted(self.games.index))
                self.assertTrue(np.isfinite(table.to_numpy()).all())
                unused = [c for c in table if not (table.loc[recent][c].abs() > 1e-9).any()]
                self.assertEqual(unused, [], "a column the other tests cannot see")

    def test_values_are_pinned(self) -> None:
        found = {
            column: (float(table[column].sum()), float(table[column].abs().sum()))
            for table in self.tables.values()
            for column in table
        }
        self.assertEqual(sorted(found), sorted(PINNED))
        for column, expected in PINNED.items():
            with self.subTest(column):
                np.testing.assert_allclose(found[column], expected, rtol=1e-6, atol=1e-6)

    def test_nothing_from_a_later_day_is_read(self) -> None:
        late = f"SELECT game_pk FROM silver.games WHERE local_date >= DATE '{CUTOFF_DAY}'"
        hidden = [
            f"DELETE FROM {table} WHERE game_pk IN ({late})"
            for table in ("bronze.mlb_pbp_plays", "bronze.mlb_pbp_events", "silver.pitches")
        ]
        hidden.append(
            "UPDATE silver.games SET home_score = 0, away_score = 0 "
            f"WHERE local_date >= DATE '{CUTOFF_DAY}'"
        )
        altered = build(self.built, hidden)
        known = self.on(self.games["day"] <= CUTOFF_DAY)
        after = self.on(self.games["day"] > CUTOFF_DAY)
        for suite in BUNDLE_SUITES:
            with self.subTest(suite):
                self.assertEqual(moved(self.tables[suite], altered[suite], known), [])
                self.assertNotEqual(moved(self.tables[suite], altered[suite], after), [])

    def test_a_doubleheader_opener_is_not_history_for_the_nightcap(self) -> None:
        opener, nightcap = self.built.doubleheader
        altered = build(self.built, rewrite(opener))
        same_day = self.on(self.games["day"] == DOUBLEHEADER_DAY)
        self.assertIn(nightcap, same_day)
        after = self.on(self.games["day"] > DOUBLEHEADER_DAY)
        for suite in BUNDLE_SUITES:
            with self.subTest(suite):
                self.assertEqual(moved(self.tables[suite], altered[suite], same_day), [])
                self.assertNotEqual(moved(self.tables[suite], altered[suite], after), [])

    def test_a_game_finished_later_is_in_no_history(self) -> None:
        altered = build(self.built, rewrite(self.built.finished_later))
        counted = build(
            self.built,
            ["DELETE FROM silver.finished_later", *rewrite(self.built.finished_later)],
        )
        for suite in BUNDLE_SUITES:
            with self.subTest(suite):
                self.assertEqual(moved(self.tables[suite], altered[suite], self.games.index), [])
                self.assertNotEqual(moved(self.tables[suite], counted[suite], self.games.index), [])


# ---------------------------------------------------------------------------
# Single rules on a few games
# ---------------------------------------------------------------------------
HOME_NINE, AWAY_NINE = default_nine(1), default_nine(2)
HOME_STARTER, AWAY_STARTER = 150, 250


def half_innings(warehouse: SyntheticWarehouse, game: int, home_bats: str, away_bats: str) -> None:
    """Each side's nine bat once against the other starter with one outcome, and one pitch."""
    for home, away in zip(HOME_NINE, AWAY_NINE, strict=True):
        for batter, pitcher, event, top in (
            (away, HOME_STARTER, away_bats, True),
            (home, AWAY_STARTER, home_bats, False),
        ):
            warehouse.play(game, batter, pitcher, event, top=top)
            warehouse.pitch(
                game, pitcher, batter, top=top, event=event, contact=(90.0, 10.0, 120.0, 100.0)
            )


def one_batter(
    warehouse: SyntheticWarehouse,
    game: int,
    pitcher: int,
    *,
    speed: float = 93.0,
    kind: str = "FF",
    inning: int = 1,
    description: str = "ball",
    top: bool = True,
) -> None:
    """The pitcher gets one batter out on one fastball."""
    batter = AWAY_NINE[0] if top else HOME_NINE[0]
    warehouse.play(game, batter, pitcher, "field_out", inning=inning, top=top)
    warehouse.pitch(
        game,
        pitcher,
        batter,
        kind=kind,
        speed=speed,
        description=description,
        top=top,
        event="field_out",
    )


class DefinitionTests(unittest.TestCase):
    def table(
        self, warehouse: SyntheticWarehouse, suite: BundleSuite, game: int
    ) -> "pd.Series[float]":
        connection: duckdb.DuckDBPyConnection = warehouse.connect()
        with stubbed_builders():
            table = BUNDLE_TABLES[suite](connection, 2017)
        row: pd.Series[float] = pd.Series(table.to_dict(orient="index")[game])
        return row

    def cold_season(self, tonight: float) -> tuple[SyntheticWarehouse, int]:
        """A 54.9F, an 80F and a 55F game, then tonight at ``tonight`` degrees."""
        warehouse = SyntheticWarehouse()
        half_innings(warehouse, warehouse.game("2015-04-01"), "single", "field_out")
        for day, temperature, home_bats, away_bats in (
            ("2016-04-01", 54.9, "single", "strikeout"),
            ("2016-04-08", 80.0, "strikeout", "walk"),
            ("2016-04-15", 55.0, "field_out", "field_out"),
        ):
            game = warehouse.game(day, temperature=temperature)
            half_innings(warehouse, game, home_bats, away_bats)
        return warehouse, warehouse.game("2016-04-22", temperature=tonight)

    def test_a_cold_night_is_below_55_degrees(self) -> None:
        # the home starter struck out all nine in the cold game, walked all nine at 80F
        warehouse, game = self.cold_season(54.9)
        starter = self.table(warehouse, "starter_splits_compact", game)["sp_cold_diff"]
        # home: every batter a strikeout in the cold game, none over all three; away starter:
        # none in the cold game, 9 of 27 over all three
        self.assertAlmostEqual(starter, 9 / (9 + 300) * ((1 - 0) - (0 - 9 / 27)))
        hitters = self.table(warehouse, "hitter_talent_compact", game)["cold_diff"]
        # home hitters singled in the cold game only; away hitters walked in the 80F one only
        self.assertAlmostEqual(hitters, ((0.89 - 0.89 / 3) - (0 - 0.69 / 3)) / (1 + 100))
        warehouse, game = self.cold_season(55.0)
        self.assertEqual(self.table(warehouse, "starter_splits_compact", game)["sp_cold_diff"], 0.0)
        self.assertEqual(self.table(warehouse, "hitter_talent_compact", game)["cold_diff"], 0.0)

    def test_velocity_is_against_the_365_days_before_the_last_start(self) -> None:
        for last_speed, expected in ((92.0, 0.0), (94.0, 2.0)):
            warehouse = SyntheticWarehouse()
            for day, speed in (("2015-06-01", 99.0), ("2017-04-01", 92.0)):
                one_batter(warehouse, warehouse.game(day), HOME_STARTER, speed=speed)
            one_batter(warehouse, warehouse.game("2017-04-06"), HOME_STARTER, speed=last_speed)
            tonight = warehouse.game("2017-04-11")
            row = self.table(warehouse, "starter_change_compact", tonight)
            self.assertAlmostEqual(row["velo_diff"], expected)

    def test_the_last_start_is_the_last_one_however_old(self) -> None:
        warehouse = SyntheticWarehouse()
        for day, speed in (("2015-04-01", 95.0), ("2015-04-06", 92.0)):
            one_batter(warehouse, warehouse.game(day), HOME_STARTER, speed=speed)
        tonight = warehouse.game("2017-04-11")
        row = self.table(warehouse, "starter_change_compact", tonight)
        self.assertAlmostEqual(row["velo_diff"], -3.0)
        # a later start without a four-seam or sinker is now the last one, and has no speed
        one_batter(warehouse, warehouse.game("2017-04-05"), HOME_STARTER, kind="SL")
        row = self.table(warehouse, "starter_change_compact", tonight)
        self.assertEqual(row["velo_diff"], 0.0)

    def test_coming_in_as_a_substitute_is_playing_for_the_club(self) -> None:
        warehouse = SyntheticWarehouse()
        warehouse.game("2017-04-01")
        runner = warehouse.game("2017-04-20")
        index = warehouse.play(runner, HOME_NINE[0], AWAY_STARTER, "single", top=False)
        warehouse.substitution(runner, index, 199)
        starting = ([199, *HOME_NINE[1:]], AWAY_NINE)
        warehouse.game("2017-04-25", lineups=starting)
        # 15 days after he first ran for the club, 10 after he first started: not new
        tonight = warehouse.game("2017-05-05", lineups=starting)
        row = self.table(warehouse, "bullpen_more_compact", tonight)
        self.assertEqual(row["callup_diff"], 0.0)
        fielder = warehouse.game("2017-05-07")
        index = warehouse.play(fielder, AWAY_NINE[0], HOME_STARTER, "field_out")
        warehouse.substitution(fielder, index, 198, "defensive_substitution")
        row = self.table(warehouse, "bullpen_more_compact", warehouse.game("2017-05-08"))
        self.assertEqual(row["callup_diff"], 1.0)  # used, though he never batted or started

    def test_call_ups_start_after_the_clubs_14th_day(self) -> None:
        for day, expected in (("2017-04-15", 0.0), ("2017-04-16", 1.0)):
            warehouse = SyntheticWarehouse()
            warehouse.game("2017-04-01")
            # the visitors have no earlier game, so only the home side is counted
            starting = ([199, *HOME_NINE[1:]], default_nine(3))
            tonight = warehouse.game(day, away=3, lineups=starting)
            row = self.table(warehouse, "bullpen_more_compact", tonight)
            self.assertEqual(row["callup_diff"], expected)

    def test_exposure_bands_a_pitcher_on_the_last_365_days(self) -> None:
        warehouse = SyntheticWarehouse()
        one_batter(warehouse, warehouse.game("2015-06-01"), AWAY_STARTER, speed=97.0, top=False)
        slow = warehouse.game("2016-08-01")
        for pitcher in (AWAY_STARTER, 261):
            one_batter(warehouse, slow, pitcher, speed=90.0, top=False)
        one_batter(warehouse, warehouse.game("2017-04-01"), 261, speed=90.0, top=False)
        # tonight's starter is under 92 over the year (93.5 over two), like yesterday's pitcher
        row = self.table(warehouse, "lineup_use_compact", warehouse.game("2017-04-02"))
        self.assertAlmostEqual(row["exposure_diff"], 1.0)

    def test_closers_are_the_relievers_of_the_eighth_and_later(self) -> None:
        # reliever 164 pitches most often and speeds up, but always enters in the sixth
        days = ("01", "02", "03", "05", "07")
        for final_speed, expected in ((93.0, 0.0), (96.0, (94.0 - 93.75) / 3)):
            warehouse = SyntheticWarehouse()
            for day in days:
                game = warehouse.game(f"2017-04-{day}")
                one_batter(warehouse, game, HOME_STARTER)
                one_batter(warehouse, game, 164, inning=6, speed=99.0 if day == "07" else 90.0)
                for reliever in (161, 162, 163):
                    if day != "02":
                        faster = reliever == 161 and day == "07"
                        speed = final_speed if faster else 93.0
                        one_batter(warehouse, game, reliever, inning=9, speed=speed)
            tonight = warehouse.game("2017-04-09")
            row = self.table(warehouse, "bullpen_more_compact", tonight)
            # 161 alone moves: his last three outings against all four of the year
            self.assertAlmostEqual(row["closer_velo_diff"], expected)

    def test_the_umpire_prior_is_2000_takes_a_side(self) -> None:
        warehouse = SyntheticWarehouse()
        first = warehouse.game("2017-04-01")
        for _ in range(3):
            one_batter(warehouse, first, HOME_STARTER, description="called_strike")
        one_batter(warehouse, first, AWAY_STARTER, description="ball", top=False)
        tonight = warehouse.game("2017-04-02")
        row = self.table(warehouse, "people_compact", tonight)
        # the stub expects 0.5: three home takes are all strikes, the away one is a ball
        self.assertAlmostEqual(row["ump_home_bias"], 100 * (1.5 / 2003 - (-0.5) / 2001))

    def test_a_coors_hangover_ends_with_its_season(self) -> None:
        warehouse = SyntheticWarehouse()
        warehouse.game("2016-09-28", home=115, away=1, venue=(19, "Coors Field"))
        within = warehouse.game("2016-09-29", home=1, away=2)
        opening = warehouse.game("2017-04-01", home=1, away=2)
        for game in (within, opening):
            half_innings(warehouse, game, "single", "field_out")
        self.assertEqual(self.table(warehouse, "park_compact", within)["coors_hangover_diff"], 1.0)
        self.assertEqual(self.table(warehouse, "park_compact", opening)["coors_hangover_diff"], 0.0)

    def test_an_overseas_trip_is_remembered_for_10_days(self) -> None:
        for day, expected in (("2017-04-11", 1.0), ("2017-04-12", 0.0)):
            warehouse = SyntheticWarehouse()
            warehouse.game("2017-04-01", venue=(5000, "London Stadium"))
            # only the home team's next game is measured: its opponent has never been abroad
            tonight = warehouse.game(day, home=1, away=3)
            row = self.table(warehouse, "calendar_compact", tonight)
            self.assertEqual(row["overseas_diff"], expected)

    def test_a_second_game_at_the_same_overseas_park_is_not_a_trip_back(self) -> None:
        warehouse = SyntheticWarehouse()
        london = (5000, "London Stadium")
        warehouse.game("2017-04-01", venue=london)
        tonight = warehouse.game("2017-04-02", home=1, away=3, venue=london)
        row = self.table(warehouse, "calendar_compact", tonight)
        self.assertEqual(row["overseas_diff"], 0.0)

    def test_runner_only_plays_are_not_plate_appearances(self) -> None:
        warehouse = SyntheticWarehouse()
        game = warehouse.game("2017-04-01")
        for event in ("field_out", "wild_pitch", "stolen_base_2b"):
            warehouse.play(game, AWAY_NINE[0], HOME_STARTER, event)
        connection = warehouse.connect()
        with stubbed_builders():
            lines = base.load_lines(connection, "pitcher", 2017)
        self.assertEqual(lines["pa"].tolist(), [1])

    def test_log5_reads_the_opposing_starter(self) -> None:
        # nine hitters with no history each: only the starters they face can separate the sides
        warehouse = SyntheticWarehouse()
        half_innings(warehouse, warehouse.game("2015-04-01"), "single", "single")
        history = warehouse.game("2016-04-01")
        half_innings(warehouse, history, "strikeout", "single")
        warehouse.play(history, AWAY_NINE[0], HOME_STARTER, "walk")  # a league with walks
        # the league of 2016 is found only once 2017 has a game on file
        warehouse.play(warehouse.game("2017-03-31", 3, 4), 999, 998, "field_out")
        debut = ([301 + slot for slot in range(9)], [401 + slot for slot in range(9)])
        tonight = warehouse.game("2017-04-01", lineups=debut)
        row = self.table(warehouse, "matchup_compact", tonight)
        # the home nine face the starter who struck out all nine
        self.assertLess(row["log5_runs_diff"], -0.01)

    def test_interference_and_bunts_are_not_free_bases(self) -> None:
        line = {name: 1 for name in (*base.WOBA_WEIGHTS, "ibb", "no_woba")} | {"pa": 20}
        parts = base.with_woba(pd.DataFrame([line])).iloc[0]
        self.assertEqual((parts["free"], parts["woba_den"]), (2, 18))
