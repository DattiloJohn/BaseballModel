"""The Baseball Analysis page's per-game batting and pitching lines, on a hand-made half inning."""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd
import pytest

from dashboards.prepared_tables import BATTING_LINES_SQL, PITCHING_LINES_SQL
from tests.support import create_table

PLAY_COLUMNS = (
    "at_bat_index", "batter_id", "pitcher_id", "event_type", "outs", "home_score", "rbi",
)  # fmt: skip
PLAYS = (  # the home team bats in the bottom of the first against pitchers 90, then 91
    (0, 1, 90, "single", 0, 0, 0),
    (1, 2, 90, "walk", 0, 0, 0),
    (2, 3, 91, "sac_fly", 1, 1, 1),  # 91 relieves; the run that scores belongs to 90
    (3, 4, 91, "strikeout", 2, 1, 0),
    (4, 1, 91, "intent_walk", 2, 1, 0),
)
RUNNER_COLUMNS = (
    "at_bat_index", "runner_id", "play_index", "movement_reason", "is_scoring_event", "is_out",
    "responsible_pitcher_id", "earned",
)  # fmt: skip
RUNNERS = (
    (0, 1, 0, None, False, False, None, None),
    (1, 2, 0, None, False, False, None, None),
    (2, 8, 0, "r_stolen_base_3b", False, False, None, None),  # 8 pinch runs for 1
    (2, 8, 1, None, True, False, 90, True),
    (2, 3, 0, None, False, True, None, None),
    (3, 4, 0, None, False, True, None, None),
)


@pytest.fixture
def warehouse() -> duckdb.DuckDBPyConnection:
    """One game of one half inning, with a pinch runner and an inherited runner."""
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver")
    plays = pd.DataFrame(PLAYS, columns=list(PLAY_COLUMNS)).assign(
        game_pk=7, season=2026, inning=1, half_inning="bottom", is_top_inning=False,
        away_score=0, is_complete=True,
    )  # fmt: skip
    plays["batter_name"] = "Batter " + plays["batter_id"].astype(str)
    plays["pitcher_name"] = "Pitcher " + plays["pitcher_id"].astype(str)
    runners = pd.DataFrame(RUNNERS, columns=list(RUNNER_COLUMNS)).assign(game_pk=7, season=2026)
    runners["runner_name"] = "Batter " + runners["runner_id"].astype(str)
    runners["responsible_pitcher_id"] = runners["responsible_pitcher_id"].astype("Int64")
    create_table(connection, "bronze.mlb_pbp_plays", plays)
    create_table(connection, "bronze.mlb_pbp_runners", runners)
    connection.execute(
        "CREATE TABLE bronze.mlb_pbp_events (game_pk BIGINT, at_bat_index BIGINT, "
        "event_type VARCHAR, event_index BIGINT, balls BIGINT, strikes BIGINT, player_id BIGINT)"
    )
    connection.execute(
        "CREATE TABLE silver.game_boxscore (game_pk BIGINT, homeSP_ID BIGINT, "
        "homeSP_name VARCHAR, awaySP_ID BIGINT, awaySP_name VARCHAR)"
    )
    connection.execute("INSERT INTO silver.game_boxscore VALUES (7, NULL, NULL, 90, 'Away 90')")
    connection.execute("CREATE TABLE silver.pitches (game_pk BIGINT, pitcher BIGINT)")
    create_table(
        connection,
        "silver.games",
        pd.DataFrame(
            {
                "game_pk": [7],
                "season": [2026],
                "local_date": [pd.Timestamp("2026-04-01")],
                "home_team_id": [100],
                "away_team_id": [200],
            }
        ),
    )
    create_table(
        connection,
        "silver.team_game",
        pd.DataFrame(
            {
                "team_id": [100, 200],
                "team_name": ["Homers", "Visitors"],
                "local_date": [pd.Timestamp("2026-04-01")] * 2,
            }
        ),
    )
    create_table(
        connection,
        "silver.lineup_actual",
        pd.DataFrame(
            {
                "game_pk": [7] * 5,
                "is_home": [True] * 5,
                "mlbam_id": [1, 2, 3, 4, 5],
                "batting_order": [1, 2, 3, 4, 5],
                "player_name": [f"Batter {number}" for number in range(1, 6)],
            }
        ),
    )
    return connection


def lines(connection: duckdb.DuckDBPyConnection, query: str) -> dict[str, dict[str, Any]]:
    """The query's rows by player."""
    frame = connection.execute(query).df()
    return {
        str(row["player"]): {str(k): v for k, v in row.items()} for row in frame.to_dict("records")
    }


def test_batting_lines_count_each_kind_of_plate_appearance(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    found = lines(warehouse, BATTING_LINES_SQL)
    counted = ("plate_appearances", "at_bats", "hits", "walks", "strikeouts", "rbi", "runs")
    assert {name: [int(row[key]) for key in counted] for name, row in found.items()} == {
        "Batter 1": [2, 1, 1, 1, 0, 0, 0],  # the intentional walk is a walk, not an at bat
        "Batter 2": [1, 0, 0, 1, 0, 0, 0],
        "Batter 3": [1, 0, 0, 0, 0, 1, 0],  # a sacrifice fly is not an at bat
        "Batter 4": [1, 1, 0, 0, 1, 0, 0],
        "Batter 5": [0, 0, 0, 0, 0, 0, 0],  # in the lineup, taken out before batting
        "Batter 8": [0, 0, 0, 0, 0, 0, 1],  # a pinch runner still appears
    }
    assert int(found["Batter 8"]["stolen_bases"]) == 1
    assert {row["team"] for row in found.values()} == {"Homers"}


def test_an_inherited_run_is_charged_to_the_pitcher_who_left(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    found = lines(warehouse, PITCHING_LINES_SQL)
    counted = ("innings_pitched", "runs_allowed", "earned_runs", "walks_allowed", "strikeouts")
    assert {name: [float(row[key]) for key in counted] for name, row in found.items()} == {
        "Pitcher 90": [0.0, 1.0, 1.0, 1.0, 0.0],
        "Pitcher 91": [0.2, 0.0, 0.0, 1.0, 1.0],
    }
    assert [found[name]["role"] for name in sorted(found)] == ["Starter", "Reliever"]
    assert {row["team"] for row in found.values()} == {"Visitors"}


def test_a_reliever_gone_within_one_appearance_keeps_what_is_charged(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    warehouse.execute(  # 92 throws two of the walk to batter 2 and leaves it at 3-0 to pitcher 90
        "INSERT INTO bronze.mlb_pbp_events VALUES "
        "(7, 1, 'pitching_substitution', 0, 0, 0, 92), "
        "(7, 1, 'pitching_substitution', 1, 3, 0, 90)"
    )
    warehouse.execute(
        "INSERT INTO bronze.mlb_pbp_plays BY NAME SELECT * REPLACE "
        "(99 AS at_bat_index, 92 AS pitcher_id, 'Pitcher 92' AS pitcher_name, 8 AS game_pk) "
        "FROM bronze.mlb_pbp_plays WHERE at_bat_index = 0"
    )
    found = lines(warehouse, PITCHING_LINES_SQL)
    assert found["Pitcher 92"]["walks_allowed"] == 1
    assert found["Pitcher 92"]["innings_pitched"] == 0
    assert found["Pitcher 90"]["walks_allowed"] == 0


@pytest.mark.parametrize("first,second", [(91, 92), (92, 91)])
def test_two_relievers_in_one_at_bat_are_listed_as_they_came_in(
    warehouse: duckdb.DuckDBPyConnection, first: int, second: int
) -> None:
    warehouse.execute(  # both named in the at bat 91 finishes
        "INSERT INTO bronze.mlb_pbp_events VALUES "
        f"(7, 2, 'pitching_substitution', 0, 0, 0, {first}), "
        f"(7, 2, 'pitching_substitution', 1, 0, 0, {second})"
    )
    warehouse.execute(  # 92 is known by name from another game
        "INSERT INTO bronze.mlb_pbp_plays BY NAME SELECT * REPLACE "
        "(92 AS pitcher_id, 'Pitcher 92' AS pitcher_name, 8 AS game_pk) "
        "FROM bronze.mlb_pbp_plays WHERE at_bat_index = 0"
    )
    warehouse.execute(  # 92 is charged a run, which puts it in the game
        "UPDATE bronze.mlb_pbp_runners SET responsible_pitcher_id = 92 WHERE is_scoring_event"
    )
    frame = warehouse.execute(PITCHING_LINES_SQL).df()
    assert frame["player"].tolist() == ["Pitcher 90", f"Pitcher {first}", f"Pitcher {second}"]


@pytest.mark.parametrize("threw,listed", [(True, True), (False, False)])
def test_a_reliever_charged_nothing_is_listed_once_a_pitch_is_thrown(
    warehouse: duckdb.DuckDBPyConnection, threw: bool, listed: bool
) -> None:
    warehouse.execute(
        "INSERT INTO bronze.mlb_pbp_events VALUES (7, 2, 'pitching_substitution', 0, 0, 0, 92)"
    )
    warehouse.execute(  # 92 is known by name from another game
        "INSERT INTO bronze.mlb_pbp_plays BY NAME SELECT * REPLACE "
        "(92 AS pitcher_id, 'Pitcher 92' AS pitcher_name, 8 AS game_pk) "
        "FROM bronze.mlb_pbp_plays WHERE at_bat_index = 0"
    )
    if threw:
        warehouse.execute("INSERT INTO silver.pitches VALUES (7, 92)")
    assert ("Pitcher 92" in lines(warehouse, PITCHING_LINES_SQL)) is listed


def test_an_official_starter_who_faced_nobody_still_leads(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    warehouse.execute("UPDATE silver.game_boxscore SET awaySP_ID = 93, awaySP_name = 'Scratched'")
    frame = warehouse.execute(PITCHING_LINES_SQL).df()
    assert frame[["player", "role"]].to_numpy().tolist() == [
        ["Scratched", "Starter"],
        ["Pitcher 90", "Reliever"],
        ["Pitcher 91", "Reliever"],
    ]
    assert frame[["innings_pitched", "runs_allowed", "walks_allowed"]].iloc[0].tolist() == [0, 0, 0]


def test_a_player_on_both_sides_of_a_suspended_game_has_a_line_for_each(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    warehouse.execute(
        "INSERT INTO bronze.mlb_pbp_plays BY NAME "
        "SELECT * REPLACE (9 AS at_bat_index, true AS is_top_inning, 'top' AS half_inning) "
        "FROM bronze.mlb_pbp_plays WHERE at_bat_index = 0"
    )
    frame = warehouse.execute(BATTING_LINES_SQL).df()
    assert sorted(frame.loc[frame["player"] == "Batter 1", "team"]) == ["Homers", "Visitors"]
