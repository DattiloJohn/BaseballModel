"""The traditional season totals, on a synthetic two-game play-by-play."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import duckdb
import pandas as pd
import pytest

from src.players import season_stats as ss

HITTER, RUNNER, STARTER, RELIEVER, CLOSER = 1, 2, 10, 11, 12


def plate(
    ab: int, batter: int, pitcher: int, event: str, rbi: int = 0, **extra: Any
) -> dict[str, Any]:
    row = {"season": 2025, "game_pk": 100, "at_bat_index": ab, "is_top_inning": True}
    return (
        row | {"batter_id": batter, "pitcher_id": pitcher, "event_type": event, "rbi": rbi} | extra
    )


def runner(ab: int, who: int, **extra: Any) -> dict[str, Any]:
    row = {"season": 2025, "game_pk": 100, "at_bat_index": ab, "play_index": 0, "runner_id": who}
    defaults = {
        "movement_reason": None, "is_out": False, "is_scoring_event": False, "earned": False,
        "responsible_pitcher_id": None,
    }  # fmt: skip
    return row | defaults | extra


def scored(ab: int, who: int, charged: int, earned: bool = True) -> dict[str, Any]:
    return runner(ab, who, is_scoring_event=True, earned=earned, responsible_pitcher_id=charged)


def sub(ab: int, event: int, pitcher: int, balls: int, strikes: int) -> dict[str, Any]:
    return {
        "game_pk": 100, "at_bat_index": ab, "event_index": event, "player_id": pitcher,
        "event_type": "pitching_substitution", "balls": balls, "strikes": strikes,
    }  # fmt: skip


@pytest.fixture
def warehouse() -> Iterator[duckdb.DuckDBPyConnection]:
    plays = [
        plate(0, HITTER, STARTER, "single"),
        # the reliever comes in at 3-1 and walks the batter: the walk stays with the starter
        plate(1, RUNNER, RELIEVER, "walk"),
        plate(2, HITTER, RELIEVER, "home_run", rbi=3),
        plate(3, RUNNER, RELIEVER, "strikeout"),
        # the closer comes in with no count, so this walk is the closer's own
        plate(4, HITTER, CLOSER, "walk"),
        plate(5, RUNNER, CLOSER, "field_out"),
    ]
    runners = [
        runner(0, HITTER),
        runner(1, HITTER, movement_reason="r_stolen_base_2b"),
        # the same steal, the runner taking one more base: still one stolen base
        runner(1, HITTER, movement_reason="r_stolen_base_2b"),
        runner(2, HITTER, is_scoring_event=True, earned=True, responsible_pitcher_id=RELIEVER),
        scored(2, RUNNER, STARTER, earned=False),
        runner(3, RUNNER, is_out=True),
        runner(4, HITTER, movement_reason="r_pickoff_caught_stealing_2b", is_out=True),
        runner(5, RUNNER, movement_reason="r_pickoff_1b", is_out=True),
    ]
    events = [sub(1, 2, RELIEVER, 3, 1), sub(4, 0, CLOSER, 0, 0)]
    pitches = [
        {"game_year": year, "batter": batter, "pitcher": pitcher}
        for year, batter, pitcher in [
            (2025, HITTER, STARTER), (2025, RUNNER, RELIEVER), (2025, HITTER, CLOSER),
            (2020, HITTER, STARTER),
        ]
    ]  # fmt: skip
    games = [
        {"season": season, "winning_pitcher_id": "r", "losing_pitcher_id": "s",
         "save_pitcher_id": "c"}
        for season in (2025, 2020)
    ]  # fmt: skip
    crosswalk = [
        {"retro_id": "s", "mlbam_id": STARTER},
        {"retro_id": "r", "mlbam_id": RELIEVER},
        {"retro_id": "c", "mlbam_id": CLOSER},
    ]
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver")
    for name, rows in {
        "bronze.mlb_pbp_plays": plays,
        "bronze.mlb_pbp_runners": runners,
        "bronze.mlb_pbp_events": events,
        "bronze.retro_games": games,
        "silver.pitches": pitches,
        "silver.player_xwalk": crosswalk,
    }.items():
        connection.register("_rows", pd.DataFrame(rows))
        connection.execute(f"CREATE TABLE {name} AS SELECT * FROM _rows")
        connection.unregister("_rows")
    yield connection
    connection.close()


def rows(connection: duckdb.DuckDBPyConnection, sql: str) -> dict[tuple[int, int], dict[str, Any]]:
    result = connection.execute(sql)
    names = [column[0] for column in result.description]
    records = [dict(zip(names, row, strict=True)) for row in result.fetchall()]
    return {(r["season"], r["player_id"]): r for r in records}


def test_runs_rbi_and_steals_go_to_the_runner_and_the_batter(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    batters = rows(warehouse, ss.batter_stats_sql())
    hitter, other = batters[2025, HITTER], batters[2025, RUNNER]
    assert (hitter["runs_scored"], hitter["rbi"]) == (1, 3)
    assert (hitter["stolen_bases"], hitter["caught_stealing"]) == (1, 1)
    assert (other["runs_scored"], other["rbi"]) == (1, 0)
    assert other["caught_stealing"] == 0  # a plain pickoff is not one


def test_a_season_without_plays_keeps_decisions_and_nothing_else(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    assert rows(warehouse, ss.batter_stats_sql())[2020, HITTER]["rbi"] is None
    starter = rows(warehouse, ss.pitcher_stats_sql())[2020, STARTER]
    assert (starter["wins"], starter["losses"]) == (0, 1)
    assert starter["pitching_outs"] is None
    assert starter["era"] is None


def test_a_season_retrosheet_has_not_published_has_no_decisions(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    warehouse.execute("DELETE FROM bronze.retro_games WHERE season = 2025")
    reliever = rows(warehouse, ss.pitcher_stats_sql())[2025, RELIEVER]
    assert (reliever["wins"], reliever["losses"], reliever["saves"]) == (None, None, None)
    assert reliever["pitching_outs"] == 1


def test_runs_stay_with_who_let_the_runner_on_and_walks_with_who_left_behind(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    pitchers = rows(warehouse, ss.pitcher_stats_sql())
    starter, reliever, closer = (pitchers[2025, p] for p in (STARTER, RELIEVER, CLOSER))
    assert (starter["walks_allowed"], reliever["walks_allowed"], closer["walks_allowed"]) == (
        1, 0, 1,
    )  # fmt: skip
    assert (starter["runs_allowed"], starter["earned_runs"]) == (1, 0)
    assert (reliever["runs_allowed"], reliever["earned_runs"]) == (1, 1)
    assert (reliever["wins"], closer["saves"], starter["losses"]) == (1, 1, 1)


def test_innings_are_written_as_outs_and_the_rates_use_them(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    pitchers = rows(warehouse, ss.pitcher_stats_sql())
    reliever, closer, starter = (pitchers[2025, p] for p in (RELIEVER, CLOSER, STARTER))
    assert (reliever["pitching_outs"], reliever["innings_pitched"]) == (1, 0.1)
    assert reliever["era"] == pytest.approx(27.0)
    assert (closer["pitching_outs"], closer["innings_pitched"]) == (2, 0.2)
    assert closer["whip"] == pytest.approx(1.5)
    assert starter["era"] is None  # no out recorded
