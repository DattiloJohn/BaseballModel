"""The daily update: what counts as new, what blocks a swap, and what is left behind."""

from __future__ import annotations

import datetime as dt
import gzip
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from src.warehouse import daily_fetch, daily_update
from src.warehouse.daily_fetch import FinishedGame

TODAY = dt.date(2026, 9, 28)
GAME = FinishedGame(
    game_pk=2,
    first_day=dt.date(2026, 9, 27),
    last_day=dt.date(2026, 9, 27),
    home_score=3,
    away_score=1,
)


def schedule_entry(
    game_pk: int, state: str, home: int | None, game_type: str = "R"
) -> dict[str, object]:
    side: dict[str, object] = {"team": {"id": 1, "name": "A"}}
    return {
        "gamePk": game_pk,
        "gameDate": "2026-09-27T17:00:00Z",
        "gameType": game_type,
        "status": {"detailedState": state},
        "teams": {
            "home": side if home is None else {**side, "score": home},
            "away": side if home is None else {**side, "score": 1},
        },
    }


def test_finished_games_keeps_final_regular_season_games_once() -> None:
    payload = {
        "dates": [
            {"date": "2026-09-20", "games": [schedule_entry(1, "Final", 4)]},
            {
                "date": "2026-09-27",
                "games": [
                    schedule_entry(1, "Final", 4),  # suspended on the 20th, finished here
                    schedule_entry(2, "Scheduled", None),
                    schedule_entry(3, "Final", 2, game_type="S"),
                ],
            },
        ]
    }
    (game,) = daily_fetch.finished_games(payload)
    assert (game.game_pk, game.first_day, game.last_day) == (
        1,
        dt.date(2026, 9, 20),
        dt.date(2026, 9, 27),
    )


def test_finished_games_is_empty_before_opening_day() -> None:
    assert daily_fetch.finished_games({"dates": []}) == []


def pitches(home: int, away: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_pk": [2, 2],
            "game_date": ["2026-09-27", "2026-09-27"],
            "at_bat_number": [1, 2],
            "pitch_number": [1, 1],
            "post_home_score": [0, home],
            "post_away_score": [0, away],
        }
    )


def test_a_recent_game_waits_until_its_pitches_reach_the_final_score() -> None:
    assert daily_fetch.incomplete_games([GAME], pitches(3, 1), TODAY) == []
    assert daily_fetch.incomplete_games([GAME], pitches(2, 1), TODAY) == [2]
    assert daily_fetch.incomplete_games([GAME], pitches(3, 1).iloc[:0], TODAY) == [2]
    long_after = TODAY + dt.timedelta(days=30)
    assert daily_fetch.incomplete_games([GAME], pitches(2, 1), long_after) == []


def make_warehouse(path: Path) -> None:
    with duckdb.connect(str(path)) as connection:
        connection.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver; CREATE SCHEMA meta")
        connection.execute(
            "CREATE TABLE bronze.statcast_pitches "
            "(game_pk INT, at_bat_number INT, pitch_number INT)"
        )
        connection.execute("CREATE TABLE silver.games AS SELECT 1 AS game_pk")
        connection.execute("CREATE TABLE silver.teams AS SELECT 1 AS team_id")
        connection.execute("CREATE TABLE silver.pitches AS SELECT 1 AS game_pk")
        connection.execute(
            "CREATE TABLE meta.dq_results (run_id BIGINT, table_name TEXT, check_name TEXT, "
            "passed BOOLEAN)"
        )


class FakeBuild:
    """Stands in for the build steps: runs ``sql`` once against the staging warehouse."""

    def __init__(self, sql: str) -> None:
        self.sql = sql
        self.ran = False

    def __call__(self, step: daily_update.Step, environment: Mapping[str, str]) -> None:
        if self.ran:
            return
        self.ran = True
        with duckdb.connect(environment["BASEBALL_WAREHOUSE"]) as connection:
            connection.execute(self.sql)


LOADS_THE_GAME = (
    "INSERT INTO silver.games VALUES (2); INSERT INTO silver.pitches VALUES (2); "
    "INSERT INTO bronze.statcast_pitches VALUES (2, 1, 1)"
)


@pytest.fixture
def live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "warehouse.duckdb"
    make_warehouse(path)
    paths = SimpleNamespace(
        warehouse_path=path, data_dir=tmp_path, statcast_landing_dir=tmp_path / "landing"
    )
    monkeypatch.setattr(daily_update, "get_settings", lambda: SimpleNamespace(paths=paths))
    monkeypatch.setattr(daily_update, "MIN_FREE_BYTES", 0)
    monkeypatch.setattr(daily_update, "eastern_today", lambda: TODAY)
    monkeypatch.setattr(daily_fetch, "fetch_pitches", lambda games: pitches(3, 1))
    return path


def game_count(path: Path) -> int:
    with duckdb.connect(str(path), read_only=True) as connection:
        row = connection.execute("SELECT count(*) FROM silver.games").fetchone()
    assert row is not None
    return int(row[0])


def test_a_good_build_is_swapped_in_and_the_old_file_kept(live: Path) -> None:
    backup = live.with_name("warehouse_backup_2026-12-05.duckdb")
    backup.write_bytes(b"mine")
    daily_update.update_warehouse(live, 2026, [GAME], FakeBuild(LOADS_THE_GAME))
    assert game_count(live) == 2
    assert game_count(live.with_name("warehouse_previous.duckdb")) == 1
    assert not live.with_name("warehouse_staging.duckdb").exists()
    assert backup.read_bytes() == b"mine"
    (landed,) = (live.parent / "landing").iterdir()
    assert landed.name == "statcast_20260927_20260927_loaded20260928.csv.gz"
    with gzip.open(landed, "rt") as handle:
        assert len(pd.read_csv(handle)) == 2


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        (
            f"{LOADS_THE_GAME}; INSERT INTO meta.dq_results VALUES (9999999999, 't', 'c', false)",
            "failed gate t: c",
        ),
        (f"{LOADS_THE_GAME}; DELETE FROM silver.teams", "silver.teams shrank"),
        ("SELECT 1", "holds 0 of the 1 new games"),
        (f"{LOADS_THE_GAME}; INSERT INTO bronze.statcast_pitches VALUES (2, 1, 1)", "twice"),
    ],
)
def test_a_bad_build_leaves_the_live_warehouse_alone(live: Path, sql: str, reason: str) -> None:
    with pytest.raises(daily_update.UpdateError, match=reason):
        daily_update.update_warehouse(live, 2026, [GAME], FakeBuild(sql))
    assert game_count(live) == 1
    assert not live.with_name("warehouse_staging.duckdb").exists()
    assert not list((live.parent / "landing").iterdir())


def test_a_listing_table_may_shrink(live: Path) -> None:
    with duckdb.connect(str(live)) as connection:
        connection.execute("CREATE TABLE bronze.savant_pop_time AS SELECT 1 AS player_id")
    build = FakeBuild(f"{LOADS_THE_GAME}; DELETE FROM bronze.savant_pop_time")
    daily_update.update_warehouse(live, 2026, [GAME], build)
    assert game_count(live) == 2


def test_a_failing_step_stops_the_update(live: Path) -> None:
    def fail(step: daily_update.Step, environment: Mapping[str, str]) -> None:
        raise daily_update.UpdateError("step exited 1")

    with pytest.raises(daily_update.UpdateError, match="exited 1"):
        daily_update.update_warehouse(live, 2026, [GAME], fail)
    assert game_count(live) == 1


def stub_run(monkeypatch: pytest.MonkeyPatch, games: list[FinishedGame]) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(daily_update, "stored_game_pks", frozenset)
    monkeypatch.setattr(daily_fetch, "new_games", lambda season, stored: games)
    monkeypatch.setattr(daily_update, "update_warehouse", lambda *_: calls.append("update"))
    monkeypatch.setattr(daily_update, "publish", lambda: calls.append("publish"))
    monkeypatch.setattr(daily_update, "publish_page_changes", lambda: calls.append("page"))
    monkeypatch.setattr(daily_update, "mark_checked", lambda: calls.append("checked"))
    return calls


def test_uploads_pause_after_three_failures_and_resume(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = stub_run(monkeypatch, [GAME])

    def broken() -> None:
        calls.append("publish")
        raise daily_update.UpdateError("no network")

    monkeypatch.setattr(daily_update, "publish", broken)
    for _ in range(daily_update.MAX_PUBLISH_FAILURES):
        with pytest.raises(daily_update.UpdateError, match="no network"):
            daily_update.run(2026)
    calls.clear()
    with pytest.raises(daily_update.UpdateError, match="paused"):
        daily_update.run(2026)
    assert calls == ["update"], "the warehouse still updates while uploads are paused"
    assert live.with_suffix(".publish_pending").exists()

    monkeypatch.setattr(daily_update, "publish", lambda: calls.append("publish"))
    monkeypatch.setattr(daily_fetch, "new_games", lambda season, stored: [])
    monkeypatch.setattr(daily_update, "eastern_today", lambda: TODAY)
    monkeypatch.setattr(daily_update, "notify", lambda message: None)
    assert daily_update.main(["--resume-uploads"]) == 0
    assert calls == ["update", "publish", "checked"]
    assert not daily_update.failures_file(live).exists()


def test_a_failing_check_time_also_pauses_on_days_without_games(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = stub_run(monkeypatch, [])

    def broken() -> None:
        calls.append("checked")
        raise daily_update.UpdateError("no network")

    monkeypatch.setattr(daily_update, "mark_checked", broken)
    for _ in range(daily_update.MAX_PUBLISH_FAILURES):
        with pytest.raises(daily_update.UpdateError, match="no network"):
            daily_update.run(2026)
    with pytest.raises(daily_update.UpdateError, match="paused"):
        daily_update.run(2026)
    assert calls == ["page", "checked"] * daily_update.MAX_PUBLISH_FAILURES


def test_a_page_change_is_sent_with_the_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[tuple[daily_update.Step, Mapping[str, str]]] = []
    monkeypatch.setattr(daily_update, "r2_environment", lambda environment: {"KEYS": "added"})
    daily_update.publish_page_changes(lambda step, environment: ran.append((step, environment)))
    step = ("dashboards.publish_hosted", "--upload", "--if-changed")
    assert ran == [(step, {"KEYS": "added"})]


def test_no_new_games_sends_page_changes_and_marks_the_check(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = stub_run(monkeypatch, [])
    assert daily_update.run(2026) == "no new games in 2026"
    assert calls == ["page", "checked"]
    assert daily_update.run(2026, publishing=False) == "no new games in 2026"
    assert calls == ["page", "checked"], "--no-publish must not touch the site"


def test_an_unprepared_season_stops(live: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = stub_run(monkeypatch, [GAME])
    with pytest.raises(daily_update.UpdateError, match="one-time setup"):
        daily_update.run(daily_update.LAST_READY_SEASON + 1)
    assert calls == []


def test_a_failed_publish_is_retried_next_day(live: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = stub_run(monkeypatch, [GAME])
    daily_update.run(2026, publishing=False)
    monkeypatch.setattr(daily_fetch, "new_games", lambda season, stored: [])
    daily_update.run(2026)
    assert calls == ["update", "publish", "checked"]
    assert daily_update.run(2026) == "no new games in 2026"


def test_every_build_step_names_a_module() -> None:
    root = Path(__file__).resolve().parents[1]
    for step in daily_update.build_steps(2026):
        assert (root / f"{step[0].replace('.', '/')}.py").is_file(), step[0]
        assert not any(argument.startswith("--rolling") for argument in step)
        assert "pull" not in step[0], "the daily job must never spend Odds API credits"


OLD_GAME = GAME.model_copy(
    update={"game_pk": 3, "first_day": dt.date(2026, 9, 1), "last_day": dt.date(2026, 9, 1)}
)


def test_an_old_game_savant_never_sent_does_not_block_the_others(
    live: Path, caplog: pytest.LogCaptureFixture
) -> None:
    build = FakeBuild(f"{LOADS_THE_GAME}; INSERT INTO silver.games VALUES (3)")
    with caplog.at_level("WARNING", logger=daily_update.logger.name):
        daily_update.logger.propagate = True
        daily_update.update_warehouse(live, 2026, [GAME, OLD_GAME], build)
    assert game_count(live) == 3
    assert "no pitches for [3]" in caplog.text


def test_pitches_savant_sent_must_still_arrive(live: Path) -> None:
    build = FakeBuild("INSERT INTO silver.games VALUES (2), (3)")
    with pytest.raises(daily_update.UpdateError, match=r"silver\.pitches holds 0 of the 1"):
        daily_update.update_warehouse(live, 2026, [GAME, OLD_GAME], build)
    assert game_count(live) == 1
