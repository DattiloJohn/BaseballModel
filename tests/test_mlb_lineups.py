"""Tests for src/mlb/mlb_lineups.py: starter parsing, loading and the Retrosheet comparison.

Hand-built Stats API payloads and an in-memory DuckDB — no network.
"""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.mlb import mlb_lineups as ml
from tests.support import create_table, query_int

JsonObject = dict[str, object]


def _player(player_id: int, batting_order: str | None, *positions: str) -> JsonObject:
    player: JsonObject = {
        "person": {"id": player_id, "fullName": f"Player {player_id}"},
        "allPositions": [{"code": code, "abbreviation": "X"} for code in positions],
    }
    if batting_order is not None:
        player["battingOrder"] = batting_order
    return player


def _side(first_id: int) -> JsonObject:
    """Nine starters (slot n bats first_id + n, at position n + 1, the DH in slot 9)."""
    players = {
        f"ID{first_id + slot}": _player(first_id + slot, f"{slot}00", str(min(slot + 1, 10)))
        for slot in range(1, 10)
    }
    return {"players": players}


def _boxscore(away: JsonObject, home: JsonObject) -> ml.LineupBoxscore:
    return ml.LineupBoxscore.model_validate({"teams": {"away": away, "home": home}})


class TestStartingLineup(unittest.TestCase):
    def test_starters_are_the_hundreds_in_slot_order(self) -> None:
        side = _side(100)
        players = side["players"]
        assert isinstance(players, dict)
        # a pinch hitter for slot 3 and a pitcher who never batted are not starters
        players["ID900"] = _player(900, "301", "11", "4")
        players["ID901"] = _player(901, None, "1")
        rows = ml.game_lineups(7, _boxscore(side, _side(200)))
        away = [row for row in rows if row.team_side == "away"]
        self.assertEqual([row.batting_order for row in away], list(range(1, 10)))
        self.assertEqual([row.mlbam_id for row in away], list(range(101, 110)))
        self.assertNotIn(900, {row.mlbam_id for row in rows})
        self.assertEqual(len(rows), 18)

    def test_starting_position_is_the_first_one_played(self) -> None:
        side = _side(100)
        players = side["players"]
        assert isinstance(players, dict)
        players["ID102"] = _player(102, "200", "3", "5")  # started at 1B, moved to 3B
        rows = ml.starting_lineup(7, "away", ml.LineupSide.model_validate(side))
        self.assertEqual((rows[1].position_code, rows[1].fielding_pos), ("3", 3))
        self.assertEqual(rows[8].fielding_pos, 10)  # DH

    def test_a_non_numeric_position_code_is_kept_raw(self) -> None:
        side = _side(100)
        players = side["players"]
        assert isinstance(players, dict)
        players["ID101"] = _player(101, "100", "Y")  # two-way player
        rows = ml.starting_lineup(7, "away", ml.LineupSide.model_validate(side))
        self.assertEqual((rows[0].position_code, rows[0].fielding_pos), ("Y", None))

    def test_a_side_without_nine_clean_slots_drops_the_game(self) -> None:
        short = _side(100)
        players = short["players"]
        assert isinstance(players, dict)
        del players["ID109"]
        self.assertEqual(ml.game_lineups(7, _boxscore(short, _side(200))), [])
        doubled = _side(100)
        players = doubled["players"]
        assert isinstance(players, dict)
        players["ID109"] = _player(109, "800", "9")  # two starters in slot 8, none in 9
        self.assertEqual(ml.game_lineups(7, _boxscore(doubled, _side(200))), [])

    def test_unknown_payload_fields_are_ignored(self) -> None:
        side = _side(100)
        side["battingOrder"] = [101, 102]
        side["teamStats"] = {"batting": {}}
        self.assertEqual(len(ml.game_lineups(7, _boxscore(side, _side(200)))), 18)


def _lineup_frame(game_pk: int, first_id: int) -> pd.DataFrame:
    rows = [ml.game_lineups(game_pk, _boxscore(_side(first_id), _side(first_id + 50)))]
    return pd.DataFrame([row.model_dump() for row in rows[0]])


class TestLoadAndCompare(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        for schema in ("bronze", "silver", "meta"):
            self.connection.execute(f"CREATE SCHEMA {schema}")
        create_table(
            self.connection,
            "silver.games",
            pd.DataFrame(
                {
                    "game_pk": [1, 2, 3],
                    "season": [2025, 2025, 2025],
                    "local_date": pd.to_datetime(["2025-04-01", "2025-04-02", "2025-04-03"]),
                }
            ),
        )

    def tearDown(self) -> None:
        self.connection.close()

    def test_loading_is_idempotent(self) -> None:
        first = ml.load_into(self.connection, _lineup_frame(1, 100))
        again = ml.load_into(self.connection, _lineup_frame(1, 100))
        self.assertEqual((first, again), (18, 0))
        self.assertEqual(ml.games_to_fetch(self.connection, [2025]), [2, 3])

    def test_agreement_counts_slots_players_positions_and_coverage(self) -> None:
        ml.load_into(self.connection, pd.concat([_lineup_frame(1, 100), _lineup_frame(2, 300)]))
        retro = pd.concat([_lineup_frame(1, 100), _lineup_frame(3, 500)])
        # game 1: a different away leadoff man, and the home DH listed as a fielder
        retro.loc[
            (retro["game_pk"] == 1)
            & (retro["team_side"] == "away")
            & (retro["batting_order"] == 1),
            "mlbam_id",
        ] = 999
        retro.loc[
            (retro["game_pk"] == 1)
            & (retro["team_side"] == "home")
            & (retro["batting_order"] == 9),
            "fielding_pos",
        ] = 7
        # as Retrosheet stores it: its own game and player ids, resolved through the crosswalks
        create_table(
            self.connection,
            "bronze.retro_lineups",
            pd.DataFrame(
                {
                    "retrosheet_game_id": "R" + retro["game_pk"].astype(str),
                    "team_side": retro["team_side"],
                    "team_code": "XXX",
                    "batting_order": retro["batting_order"],
                    "player_id": "r" + retro["mlbam_id"].astype(str),
                    "player_name": retro["player_name"],
                    "fielding_position": retro["fielding_pos"],
                }
            ),
        )
        create_table(
            self.connection,
            "silver.game_crosswalk",
            pd.DataFrame(
                {
                    "retrosheet_game_id": ["R1", "R3"],
                    "mlb_gamepk": [1, 3],
                    "matching_method": "exact_key",
                }
            ),
        )
        ids = sorted(set(retro["mlbam_id"]))
        create_table(
            self.connection,
            "silver.player_xwalk",
            pd.DataFrame({"mlbam_id": ids, "retro_id": [f"r{i}" for i in ids]}),
        )
        report = ml.retrosheet_agreement(self.connection)
        (season,) = report.seasons
        self.assertEqual(
            season.model_dump(),
            {
                "season": 2025,
                "games_in_both": 1,
                "games_retrosheet_only": 1,
                "games_mlb_only": 1,
                "slots_compared": 18,
                "player_mismatches": 1,
                "position_mismatches": 1,
                "games_with_any_mismatch": 1,
            },
        )
        self.assertEqual(len(report.mismatch_examples), 2)
        self.assertEqual(query_int(self.connection, "SELECT count(*) FROM bronze.mlb_lineups"), 36)


if __name__ == "__main__":
    unittest.main()
