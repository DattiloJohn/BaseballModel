"""Tests for src/players/platoon_splits.py.

Same and opposite hand, the switch-hitter rule, the shrinkage toward the league gap, the groups,
the lineup-against-starter columns, no look-ahead, the gates and the experiment wiring. Small
hand-made games in an in-memory DuckDB; no warehouse file.
"""

from __future__ import annotations

import unittest
from collections.abc import Sequence
from typing import Any, NamedTuple

import duckdb
import numpy as np
import pandas as pd

from src.core.functions import SLOT_PA_WEIGHTS
from src.features import feature_sets
from src.modeling import elo_model
from src.modeling import model_experiments as me
from src.players import platoon_splits as ps
from src.players.player_features import LEAGUE_SEASON_CONSTANTS, PRIORS
from src.warehouse.warehouse_meta import DataQualityError
from tests.support import create_table

DECOY_WOBA = 0.9
"""wOBA value written on every ball in play: never the number the tables should use."""
PLAYER_KEY = ["game_pk", "role", "player_id"]


class Game(NamedTuple):
    """One game; ``start`` is its first pitch, e.g. ``2022-06-01 19:05:00``."""

    game_pk: int
    start: str
    home_starter: int | None = 900
    away_starter: int | None = 901


class PA(NamedTuple):
    """One plate appearance, ending on a ball in play worth ``x`` (or a walk when not contact)."""

    game_pk: int
    batter: int
    pitcher: int
    stand: str
    p_throws: str
    x: float = 0.300
    contact: bool = True


def pitch_rows(pas: Sequence[PA]) -> pd.DataFrame:
    """Statcast-like rows: each plate appearance is a ball then its final pitch."""
    rows: list[dict[str, object]] = []
    for pa in pas:
        base = {
            "game_pk": pa.game_pk,
            "batter": pa.batter,
            "pitcher": pa.pitcher,
            "stand": pa.stand,
            "p_throws": pa.p_throws,
        }
        rows.append(
            base
            | {
                "type": "B",
                "woba_denom": np.nan,
                "woba_value": np.nan,
                "estimated_woba_using_speedangle": np.nan,
            }
        )
        rows.append(
            base
            | {
                "type": "X" if pa.contact else "B",
                "woba_denom": 1.0,
                "woba_value": DECOY_WOBA if pa.contact else pa.x,
                "estimated_woba_using_speedangle": pa.x if pa.contact else np.nan,
            }
        )
    return pd.DataFrame(rows)


def lineup_rows(games: Sequence[Game], hitters: dict[bool, Sequence[int]]) -> pd.DataFrame:
    """The same nine (``hitters[is_home]``) in every game."""
    rows = [
        {"game_pk": game.game_pk, "is_home": is_home, "batting_order": slot, "mlbam_id": player}
        for game in games
        for is_home, nine in hitters.items()
        for slot, player in enumerate(nine, start=1)
    ]
    return pd.DataFrame(rows)


HOME_NINE: tuple[int, ...] = tuple(range(1, 10))
AWAY_NINE: tuple[int, ...] = tuple(range(11, 20))


def warehouse(
    games: Sequence[Game],
    pas: Sequence[PA],
    hitters: dict[bool, Sequence[int]] | None = None,
) -> duckdb.DuckDBPyConnection:
    """An in-memory warehouse with the four silver tables the module reads."""
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
    starts = pd.to_datetime([game.start for game in games])
    create_table(
        connection,
        "silver.games",
        pd.DataFrame(
            {
                "game_pk": [game.game_pk for game in games],
                "season": starts.year,
                "local_date": starts.date,
                "game_date": starts,
            }
        ),
    )
    create_table(
        connection,
        "silver.game_boxscore",
        pd.DataFrame(
            {
                "game_pk": [game.game_pk for game in games],
                "homeSP_ID": pd.array([game.home_starter for game in games], dtype="Int64"),
                "awaySP_ID": pd.array([game.away_starter for game in games], dtype="Int64"),
            }
        ),
    )
    nine: dict[bool, Sequence[int]] = (
        hitters if hitters is not None else {True: HOME_NINE, False: AWAY_NINE}
    )
    create_table(connection, "silver.lineup_actual", lineup_rows(games, nine))
    create_table(connection, "silver.pitches", pitch_rows(pas))
    return connection


def built(
    games: Sequence[Game], pas: Sequence[PA], hitters: dict[bool, Sequence[int]] | None = None
) -> duckdb.DuckDBPyConnection:
    """:func:`warehouse` with the three tables built."""
    connection = warehouse(games, pas, hitters)
    ps.build_tables(connection)
    return connection


def player_row(
    connection: duckdb.DuckDBPyConnection, game_pk: int, player: int, role: str = "batter"
) -> dict[str, Any]:
    """One row of :data:`ps.PLAYER_TABLE`."""
    rows = connection.execute(
        f"SELECT * FROM {ps.PLAYER_TABLE} WHERE game_pk = ? AND player_id = ? AND role = ?",
        [game_pk, player, role],
    ).df()
    assert len(rows) == 1, rows
    row: dict[str, Any] = rows.iloc[0].to_dict()
    return row


def number(value: Any) -> float:
    """A cell as a float (NaN for NULL)."""
    return float("nan") if value is None or pd.isna(value) else float(value)


def shrunk(group: ps.HandGroup, split: float, same: int, opposite: int) -> float:
    """The documented shrinkage, written out for a test."""
    constants = ps.PLATOON_CONSTANTS[group]
    harmonic = 2 / (1 / same + 1 / opposite) if same and opposite else 0.0
    return (harmonic * split + constants.stabilization * constants.gap) / (
        harmonic + constants.stabilization
    )


SEASON_2022 = [Game(game_pk, f"2022-06-{day:02d} 19:05:00") for game_pk, day in ((1, 1), (2, 2))]


# ---------------------------------------------------------------------------
# Splits table
# ---------------------------------------------------------------------------
class TestSplits(unittest.TestCase):
    def test_rows_by_own_side_and_opponents_hand_with_expected_woba(self) -> None:
        pas = [
            PA(1, 1, 900, "R", "L", 0.5),
            PA(1, 1, 900, "R", "L", 0.25, contact=False),  # a walk: its wOBA value
            PA(1, 1, 901, "L", "R", 0.1),
        ]
        connection = warehouse(SEASON_2022, pas)
        try:
            rows = connection.execute(ps.splits_sql()).df()
        finally:
            connection.close()
        batter = rows[rows["role"] == "batter"].set_index(["own_side", "opponent_hand"])
        self.assertEqual(batter.loc[("R", "L"), "pa"], 2)
        self.assertAlmostEqual(number(batter.loc[("R", "L"), "xwoba_num"]), 0.75)
        self.assertAlmostEqual(number(batter.loc[("L", "R"), "xwoba_num"]), 0.1)
        pitcher = rows[(rows["role"] == "pitcher") & (rows["player_id"] == 900)]
        self.assertEqual(pitcher[["own_side", "opponent_hand"]].values.tolist(), [["L", "R"]])
        self.assertEqual(len(rows), 4)  # the non-final pitches are not plate appearances

    def test_a_walk_with_a_statcast_estimate_keeps_its_woba_value(self) -> None:
        # real strikeouts and walks often carry an estimate; only a ball in play uses it
        pitches = pitch_rows([PA(1, 1, 900, "R", "L", 0.7, contact=False)])
        pitches["estimated_woba_using_speedangle"] = 0.05
        connection = duckdb.connect(":memory:")
        try:
            connection.execute("CREATE SCHEMA silver")
            create_table(connection, "silver.pitches", pitches)
            rows = connection.execute(ps.splits_sql()).df()
        finally:
            connection.close()
        self.assertEqual([number(value) for value in rows["xwoba_num"]], [0.7, 0.7])


# ---------------------------------------------------------------------------
# Player table
# ---------------------------------------------------------------------------
def history(
    batter: int, side: str, vs_left: int, vs_right: int, game_pk: int = 1, x: float = 0.3
) -> list[PA]:
    """``batter``'s plate appearances in ``game_pk`` from ``side`` against each hand."""
    return [PA(game_pk, batter, 902, side, "L", x)] * vs_left + [
        PA(game_pk, batter, 903, side, "R", x)
    ] * vs_right


class TestHands(unittest.TestCase):
    def _hand(self, pas: Sequence[PA], player: int = 1, role: str = "batter") -> object:
        connection = built(SEASON_2022, pas)
        try:
            return player_row(connection, 2, player, role)["hand"]
        finally:
            connection.close()

    def test_the_more_common_side(self) -> None:
        self.assertEqual(self._hand(history(1, "R", 5, 5) + history(1, "L", 0, 3)), "R")
        self.assertEqual(self._hand(history(1, "L", 5, 5) + history(1, "R", 1, 0)), "L")

    def test_switch_needs_ten_percent_and_twenty_from_each_side(self) -> None:
        # bats L against right-handers, R against left-handers
        self.assertEqual(self._hand(history(1, "R", 20, 0) + history(1, "L", 0, 180)), "S")
        self.assertEqual(self._hand(history(1, "R", 19, 0) + history(1, "L", 0, 20)), "L")
        self.assertEqual(self._hand(history(1, "R", 19, 0) + history(1, "L", 0, 200)), "L")
        self.assertEqual(self._hand(history(1, "R", 20, 0) + history(1, "L", 0, 181)), "L")

    def test_no_switch_pitchers(self) -> None:
        pas = [PA(1, 50, 900, "R", "R")] * 30 + [PA(1, 50, 900, "R", "L")] * 25
        self.assertEqual(self._hand(pas, player=900, role="pitcher"), "R")

    def test_a_debut_has_no_hand_and_no_values(self) -> None:
        connection = built(SEASON_2022, history(2, "R", 3, 3))
        try:
            row = player_row(connection, 2, 1)
        finally:
            connection.close()
        self.assertIsNone(row["hand"])
        for column in ("split_eb", "level_eb", "xwoba_opp_eb", "platoon_group"):
            self.assertTrue(pd.isna(row[column]), column)


class TestShrinkage(unittest.TestCase):
    def test_the_split_moves_from_the_league_gap_toward_the_players_own(self) -> None:
        # a right-handed hitter: .400 against lefties (opposite), .300 against righties (same)
        pas = history(1, "R", 40, 0, x=0.4) + history(1, "R", 0, 60, x=0.3)
        connection = built(SEASON_2022, pas)
        try:
            row = player_row(connection, 2, 1)
        finally:
            connection.close()
        self.assertEqual((row["pa_same"], row["pa_opp"]), (60, 40))
        self.assertAlmostEqual(number(row["split_raw"]), 0.1)
        self.assertAlmostEqual(number(row["split_pa"]), 48.0)
        self.assertAlmostEqual(number(row["split_eb"]), shrunk("RHB", 0.1, 60, 40))
        self.assertEqual(row["hand_group"], "RHB")

    def test_one_sided_history_is_the_league_gap(self) -> None:
        connection = built(SEASON_2022, history(1, "L", 0, 30))
        try:
            row = player_row(connection, 2, 1)
        finally:
            connection.close()
        self.assertAlmostEqual(number(row["split_eb"]), ps.PLATOON_CONSTANTS["LHB"].gap)
        self.assertTrue(pd.isna(row["split_raw"]))

    def test_a_switch_hitters_opposite_is_against_right_handers(self) -> None:
        pas = history(1, "R", 30, 0, x=0.25) + history(1, "L", 0, 70, x=0.35)
        connection = built(SEASON_2022, pas)
        try:
            row = player_row(connection, 2, 1)
        finally:
            connection.close()
        self.assertEqual((row["hand"], row["pa_same"], row["pa_opp"]), ("S", 30, 70))
        self.assertAlmostEqual(number(row["split_raw"]), 0.1)
        self.assertAlmostEqual(number(row["split_eb"]), shrunk("SHB", 0.1, 30, 70))

    def test_a_pitchers_split_is_allowed_vs_opposite_minus_same(self) -> None:
        pas = [PA(1, 50, 900, "L", "R", 0.4)] * 30 + [PA(1, 51, 900, "R", "R", 0.25)] * 50
        connection = built(SEASON_2022, pas)
        try:
            row = player_row(connection, 2, 900, "pitcher")
        finally:
            connection.close()
        self.assertEqual((row["hand"], row["pa_same"], row["pa_opp"]), ("R", 50, 30))
        self.assertAlmostEqual(number(row["split_raw"]), 0.15)
        self.assertAlmostEqual(number(row["split_eb"]), shrunk("RHP", 0.15, 50, 30))

    def test_level_and_split_rates_average_back_to_the_level(self) -> None:
        pas = history(1, "R", 40, 0, x=0.4) + history(1, "R", 0, 60, x=0.3)
        connection = built(SEASON_2022, pas)
        try:
            row = player_row(connection, 2, 1)
        finally:
            connection.close()
        league = LEAGUE_SEASON_CONSTANTS[2021].league_woba
        prior = PRIORS.xwoba_stabilization_pa
        level = (40 * 0.4 + 60 * 0.3 + prior * league) / (100 + prior)
        self.assertAlmostEqual(number(row["level_eb"]), level)
        self.assertAlmostEqual(number(row["league_woba"]), league)
        split = number(row["split_eb"])
        self.assertAlmostEqual(number(row["xwoba_opp_eb"]), level + 0.6 * split)
        self.assertAlmostEqual(number(row["xwoba_same_eb"]), level - 0.4 * split)
        average = 0.4 * number(row["xwoba_opp_eb"]) + 0.6 * number(row["xwoba_same_eb"])
        self.assertAlmostEqual(average, level)

    def test_the_constants_are_the_documented_ones(self) -> None:
        self.assertEqual(set(ps.PLATOON_CONSTANTS), {"RHB", "LHB", "SHB", "RHP", "LHP"})
        self.assertEqual(ps.PLATOON_CONSTANTS["RHB"].gap, 0.0182)
        self.assertEqual(ps.PLATOON_CONSTANTS["LHP"].stabilization, 440.0)
        self.assertEqual(ps.SETTINGS.group_margin, 0.015)
        self.assertEqual(ps.SETTINGS.fit_last_season, 2021)


class TestGroups(unittest.TestCase):
    def _group(self, split: float, role: str = "batter") -> tuple[object, object]:
        # a long one-season history so the shrunk split sits close to the raw one
        if role == "batter":
            pas = history(1, "L", 0, 4000, x=0.3) + history(1, "L", 4000, 0, x=0.3 - split)
            player = 1
        else:
            pas = [PA(1, 50, 900, "L", "L", 0.3)] * 4000
            pas += [PA(1, 51, 900, "R", "L", 0.3 + split)] * 4000
            player = 900
        connection = built(SEASON_2022, pas)
        try:
            row = player_row(connection, 2, player, role)
        finally:
            connection.close()
        return row["platoon_group"], row["better_vs"]

    def test_hitters(self) -> None:
        self.assertEqual(self._group(0.06)[0], "platoon")
        self.assertEqual(self._group(0.0)[0], "neutral")
        self.assertEqual(self._group(-0.08)[0], "reverse")

    def test_pitchers_by_relation_and_by_side(self) -> None:
        self.assertEqual(self._group(0.06, "pitcher"), ("standard", "L"))
        self.assertEqual(self._group(-0.0, "pitcher")[0], "neutral")
        self.assertEqual(self._group(-0.08, "pitcher"), ("reverse", "R"))


class TestNoLookAhead(unittest.TestCase):
    GAMES: tuple[Game, ...] = (
        Game(30, "2022-06-01 13:05:00"),  # game_pk order runs backwards in the doubleheader
        Game(20, "2022-06-01 19:05:00"),
        Game(10, "2022-06-02 19:05:00"),
    )

    def test_the_own_game_is_never_counted_and_a_doubleheaders_first_game_is(self) -> None:
        pas = history(1, "R", 3, 0, game_pk=30) + history(1, "R", 0, 5, game_pk=20)
        connection = built(self.GAMES, pas)
        try:
            first, second, third = (player_row(connection, g, 1) for g in (30, 20, 10))
        finally:
            connection.close()
        self.assertIsNone(first["hand"])
        self.assertEqual((second["pa_same"], second["pa_opp"]), (0, 3))
        self.assertEqual((third["pa_same"], third["pa_opp"]), (5, 3))
        self.assertLess(number(third["last_seq"]), number(third["game_seq"]))

    def test_rewriting_a_game_and_later_ones_changes_nothing_before(self) -> None:
        early = history(1, "R", 4, 6, game_pk=30) + history(12, "L", 5, 5, game_pk=30)
        late = history(1, "L", 9, 1, game_pk=20, x=0.8) + history(12, "R", 1, 9, game_pk=10)
        rewritten = [pa._replace(x=0.05, stand="R") for pa in late]
        tables = (ps.PLAYER_TABLE, ps.GAME_TABLE)
        results = []
        for pas in (early + late, early + rewritten):
            connection = built(self.GAMES, pas)
            try:
                results.append(
                    [
                        connection.execute(
                            f"SELECT * FROM {table} WHERE game_pk IN (30, 20) ORDER BY ALL"
                        ).df()
                        for table in tables
                    ]
                )
            finally:
                connection.close()
        for before, after in zip(results[0], results[1], strict=True):
            pd.testing.assert_frame_equal(before, after)

    def test_an_earlier_game_does_change_a_later_row(self) -> None:
        values = []
        for x in (0.2, 0.6):
            connection = built(self.GAMES, history(1, "R", 4, 6, game_pk=30, x=x))
            try:
                values.append(number(player_row(connection, 10, 1)["level_eb"]))
            finally:
                connection.close()
        self.assertGreater(values[1], values[0])


# ---------------------------------------------------------------------------
# Side table (lineup against the opposing starter), from hand-made player rows
# ---------------------------------------------------------------------------
def side_warehouse(
    hitters: Sequence[tuple[str | None, str | None]],
    starter: tuple[str | None, str | None],
    xwoba: tuple[float, float] = (0.34, 0.30),
    starter_xwoba: tuple[float, float] = (0.33, 0.29),
) -> duckdb.DuckDBPyConnection:
    """A player table for game 1: the home nine (hand, group) against the away starter.

    Hitters' opposite / same rates are ``xwoba``, the starter's ``starter_xwoba``. The away side
    bats against a neutral right-hander with nine right-handed platoon hitters.
    """
    rows: list[dict[str, object]] = []

    def add(player: int, role: str, is_home: bool, slot: int | None, hand: str | None,
            group: str | None, rates: tuple[float, float]) -> None:  # fmt: skip
        known = hand is not None
        rows.append(
            {
                "game_pk": 1, "player_id": player, "role": role, "is_home": is_home,
                "batting_order": slot, "season": 2022, "game_date": pd.Timestamp("2022-06-01").date(),
                "game_start": pd.Timestamp("2022-06-01 19:05"), "game_seq": 1, "hand": hand,
                "platoon_group": group if known else None,
                "xwoba_opp_eb": rates[0] if known else None,
                "xwoba_same_eb": rates[1] if known else None, "league_woba": 0.31,
            }
        )  # fmt: skip

    for slot, (hand, group) in enumerate(hitters, start=1):
        add(slot, "batter", True, slot, hand, group, xwoba)
    for slot in range(1, 10):
        add(10 + slot, "batter", False, slot, "R", "platoon", xwoba)
    add(900, "pitcher", True, None, "R", "neutral", starter_xwoba)
    add(901, "pitcher", False, None, starter[0], starter[1], starter_xwoba)
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE SCHEMA gold")
    frame = pd.DataFrame(rows)
    frame["batting_order"] = frame["batting_order"].astype("Int64")
    create_table(connection, ps.PLAYER_TABLE, frame)
    return connection


def home_side(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """The home batting side's row of :data:`ps.SIDE_COLUMNS`."""
    rows = connection.execute(f"SELECT * FROM ({ps.side_sql()}) WHERE is_home").df()
    side: dict[str, Any] = rows.iloc[0].to_dict()
    return side


MIXED_NINE: list[tuple[str | None, str | None]] = [
    ("L", "platoon"), ("L", "neutral"), ("S", "neutral"), ("R", "platoon"), ("R", "platoon"),
    ("R", "reverse"), ("L", "reverse"), ("S", "platoon"), (None, None),
]  # fmt: skip
"""Against a right-hander: slots 1, 2, 3, 7, 8 have the advantage (L or S), 4, 5, 6 do not."""


class TestSides(unittest.TestCase):
    def test_advantage_and_group_counts_against_a_right_hander(self) -> None:
        connection = side_warehouse(MIXED_NINE, ("R", "standard"))
        try:
            side = home_side(connection)
        finally:
            connection.close()
        self.assertEqual(side["pl_unknown_hitters"], 1)
        self.assertEqual((side["pl_adv_hitters"], side["pl_same_hitters"]), (5, 3))
        self.assertAlmostEqual(number(side["pl_adv_share"]), 5 / 8)
        counts = {
            "pl_platoon_adv": 2, "pl_platoon_no_adv": 2, "pl_neutral": 2,
            "pl_reverse_adv": 1, "pl_reverse_no_adv": 1,
        }  # fmt: skip
        for column, expected in counts.items():
            self.assertEqual(side[column], expected, column)
        self.assertEqual(
            (side["pl_sp_neutral"], side["pl_sp_standard"], side["pl_sp_reverse"]), (0, 1, 0)
        )
        self.assertAlmostEqual(number(side["pl_sp_standard_x_same"]), 3 / 8)
        self.assertEqual(number(side["pl_sp_reverse_x_same"]), 0.0)

    def test_a_switch_hitter_has_the_advantage_against_a_left_hander_too(self) -> None:
        nine: list[tuple[str | None, str | None]] = [("S", "neutral")] * 3
        nine += [("L", "platoon")] * 6
        connection = side_warehouse(nine, ("L", "neutral"))
        try:
            side = home_side(connection)
        finally:
            connection.close()
        self.assertEqual((side["pl_adv_hitters"], side["pl_same_hitters"]), (3, 6))
        # a switch hitter against a left-hander gets his "same" (against left-handers) rate
        weights = [SLOT_PA_WEIGHTS[slot] for slot in range(1, 10)]
        hitter = sum(w * 0.30 for w in weights) / sum(weights)
        self.assertAlmostEqual(number(side["pl_hitter_xwoba_vs_sp"]), hitter)
        starter = (sum(weights[:3]) * 0.33 + sum(weights[3:]) * 0.29) / sum(weights)
        self.assertAlmostEqual(number(side["pl_sp_xwoba_vs_lineup"]), starter)
        self.assertAlmostEqual(number(side["pl_matchup_xwoba"]), hitter + starter - 0.31)

    def test_lineup_rates_are_slot_weighted_over_known_hitters(self) -> None:
        connection = side_warehouse(MIXED_NINE, ("R", "neutral"))
        try:
            side = home_side(connection)
        finally:
            connection.close()
        weights = {slot: SLOT_PA_WEIGHTS[slot] for slot in range(1, 9)}
        advantage = {1, 2, 3, 7, 8}
        hitter = sum(w * (0.34 if s in advantage else 0.30) for s, w in weights.items())
        self.assertAlmostEqual(
            number(side["pl_hitter_xwoba_vs_sp"]), hitter / sum(weights.values())
        )

    def test_an_unknown_starter_hand_leaves_the_matchup_missing(self) -> None:
        connection = side_warehouse(MIXED_NINE, (None, None))
        try:
            side = home_side(connection)
        finally:
            connection.close()
        for column in (
            "pl_adv_hitters", "pl_adv_share", "pl_hitter_xwoba_vs_sp", "pl_platoon_adv",
            "pl_sp_standard", "pl_sp_standard_x_same",
        ):  # fmt: skip
            self.assertTrue(pd.isna(side[column]), column)
        self.assertEqual(side["pl_neutral"], 2)  # the hitters' own groups need no starter

    def test_game_features_are_home_minus_away(self) -> None:
        connection = side_warehouse(MIXED_NINE, ("R", "standard"))
        try:
            connection.execute(f"CREATE TABLE {ps.GAME_TABLE} AS {ps.side_sql()}")
            features = ps.load_game_features(connection)
        finally:
            connection.close()
        assert features is not None
        row = features.iloc[0]
        self.assertEqual(row["home_pl_adv_hitters"], 5)
        self.assertEqual(row["away_pl_adv_hitters"], 0)  # nine right-handers against a righty
        self.assertEqual(row["pl_adv_hitters_diff"], 5)
        self.assertEqual(row["pl_sp_standard_diff"], 1)
        self.assertTrue(set(ps.MODEL_COLUMNS) <= set(features.columns))

    def test_no_table_no_features(self) -> None:
        connection = duckdb.connect(":memory:")
        try:
            self.assertIsNone(ps.load_game_features(connection))
        finally:
            connection.close()


# ---------------------------------------------------------------------------
# Gates on a small built league
# ---------------------------------------------------------------------------
REAL_LOOKING = {
    "unknown_hitter_share": 0.01,
    "unknown_starter_share": 0.01,
    "mean_hitter_xwoba_vs_sp": 0.32,
    "mean_sp_xwoba_vs_lineup": 0.31,
    "neutral_hitter_share": 0.1,
    "mean_adv_share": 0.55,
}
"""Range-gated values of a real season, for checking the zero gates on a tiny league."""


def small_league() -> tuple[list[Game], list[PA]]:
    """Five games; every hitter faces both starters' hands across them."""
    rng = np.random.default_rng(5)
    games = [
        Game(g, f"2022-06-{g:02d} 19:05:00", 900 + 2 * (g % 2), 901 + 2 * (g % 2))
        for g in range(1, 6)
    ]
    pas: list[PA] = []
    for game in games:
        for hitter in (*HOME_NINE, *AWAY_NINE):
            pitcher = game.away_starter if hitter < 10 else game.home_starter
            assert pitcher is not None
            throws = "R" if pitcher % 2 else "L"
            pas.append(PA(game.game_pk, hitter, pitcher, "L" if hitter % 3 else "R", throws,
                          float(rng.uniform(0.1, 0.6))))  # fmt: skip
    return games, pas


class TestGates(unittest.TestCase):
    def test_the_zero_gates_pass(self) -> None:
        connection = built(*small_league())
        try:
            report = ps.quality_report(connection)
            for check in ps.QUALITY_ZERO_CHECKS:
                self.assertEqual(getattr(report, check), 0, check)
            ps.enforce(connection, report.model_copy(update=REAL_LOOKING), persist=False)
        finally:
            connection.close()

    def test_the_gates_notice_planted_faults(self) -> None:
        connection = built(*small_league())
        try:
            connection.execute(
                f"UPDATE {ps.PLAYER_TABLE} SET last_seq = game_seq WHERE game_pk = 3"
            )
            connection.execute(f"DELETE FROM {ps.GAME_TABLE} WHERE game_pk = 4 AND is_home")
            connection.execute(
                f"INSERT INTO {ps.GAME_TABLE} SELECT * FROM {ps.GAME_TABLE} WHERE game_pk = 5"
            )
            connection.execute(f"UPDATE {ps.GAME_TABLE} SET pl_adv_hitters = 10 WHERE game_pk = 4")
            connection.execute(f"UPDATE {ps.GAME_TABLE} SET pl_adv_share = 1.5 WHERE game_pk = 3")
            found = ps.quality_report(connection)
            self.assertEqual(found.rows_seen_in_their_own_game, 20)  # 18 hitters, 2 starters
            self.assertEqual(found.sides_missing, -1)  # one missing, two duplicated
            self.assertEqual(found.duplicate_sides, 2)
            self.assertEqual(found.advantage_counts_wrong, 1)  # game 4 home was deleted
            self.assertEqual(found.shares_out_of_range, 2)
            with self.assertRaisesRegex(DataQualityError, "rows_seen_in_their_own_game = 20"):
                ps.enforce(connection, found.model_copy(update=REAL_LOOKING), persist=False)
        finally:
            connection.close()


# ---------------------------------------------------------------------------
# Experiment wiring
# ---------------------------------------------------------------------------
class TestExperimentWiring(unittest.TestCase):
    def test_the_groups_are_the_tables_model_columns(self) -> None:
        grouped = [c for columns in feature_sets.PLATOON_GROUP_COLUMNS.values() for c in columns]
        self.assertEqual(sorted(grouped), sorted(ps.MODEL_COLUMNS))
        self.assertEqual(len(grouped), len(set(grouped)))
        self.assertEqual(me.PLATOON_FAMILY.columns, tuple(grouped))
        self.assertIn(me.PLATOON_TABLE, me.FAMILY_TABLES)

    def test_no_default_feature_set_uses_them(self) -> None:
        defaults = (
            feature_sets.build_feature_set("v1").columns,
            feature_sets.build_feature_set("v2", feature_sets.LINEUP_BASE_COLUMNS).columns,
            elo_model.COMPACT_FEATURES,
            feature_sets.LINEUP_BASE_COLUMNS,
        )
        for default in defaults:
            self.assertFalse(set(default) & set(ps.MODEL_COLUMNS))

    def test_platoon_suites_share_variants_with_a_baseline_first(self) -> None:
        suites: tuple[me.Suite, ...] = ("platoon_compact", "platoon_v2")
        for suite in suites:
            catalog = me.experiment_catalog(suite)
            self.assertEqual(
                [entry.spec.name for entry in catalog],
                [variant[0] for variant in me.PLATOON_FAMILY.variants],
            )
            self.assertEqual(catalog[0].spec.parameters["platoon"], "none")
            self.assertIn("baseline", catalog[0].spec.description)
            self.assertEqual(catalog[-1].spec.parameters["platoon"], "share_by_side")
            everything = catalog[5].spec.parameters["platoon"]
            self.assertEqual(everything, "advantage_count,advantage_share,projection,groups")
            expected = me.ELO_ANCHORED_PROTOCOL if suite.endswith("_compact") else me.PROTOCOL
            self.assertEqual(me.SUITE_PROTOCOLS[suite], expected)

    def test_only_the_tables_model_columns_can_be_asked_for(self) -> None:
        connection = side_warehouse(MIXED_NINE, ("R", "standard"))
        try:
            connection.execute(f"CREATE TABLE {ps.GAME_TABLE} AS {ps.side_sql()}")
            frame = pd.DataFrame({"game_pk": [2, 1]}, index=[5, 6])
            merged = me.with_family_table(
                connection, frame, ("pl_adv_hitters_diff",), me.PLATOON_TABLE
            )
            for column in ("home_pl_adv_hitters", "pl_unknown_hitters", "opposing_starter"):
                with self.assertRaisesRegex(feature_sets.FeatureLeakageError, column):
                    me.with_family_table(connection, frame, (column,), me.PLATOON_TABLE)
        finally:
            connection.close()
        self.assertEqual(list(merged.index), [5, 6])
        self.assertTrue(np.isnan(number(merged.loc[5, "pl_adv_hitters_diff"])))
        self.assertEqual(number(merged.loc[6, "pl_adv_hitters_diff"]), 5.0)

    def test_a_missing_table_is_named_with_its_build_command(self) -> None:
        connection = duckdb.connect(":memory:")
        try:
            with self.assertRaisesRegex(ValueError, "python -m src.players.platoon_splits"):
                me.with_family_table(
                    connection, pd.DataFrame({"game_pk": [1]}), ps.MODEL_COLUMNS, me.PLATOON_TABLE
                )
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
