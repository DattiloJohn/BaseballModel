"""The unattended daily update: new games into the warehouse, then the hosted dashboard.

In plain words: every morning it adds the new games to a copy of the database, checks the copy, and
only then replaces the real one.

Run by launchd at 6 AM Eastern (``scripts/com.baseball.daily-update.plist``). With no new games it
makes one schedule request, sends the page again only if its layout or code has changed, and notes
the check time on it. Otherwise it downloads the games' pitches, clones the warehouse (APFS
copy-on-write), runs the README §1 build steps against the clone, checks it, and only then swaps it
in, keeping the replaced file as ``warehouse_previous.duckdb``. Any failure leaves the live warehouse
and the hosted site as they were and raises a macOS notification.

It never asks the Odds API, never records a model run, and republishes Baseball Analysis only.

    python -m src.warehouse.daily_update               # the scheduled run
    python -m src.warehouse.daily_update --dry-run     # list the new games, change nothing
    python -m src.warehouse.daily_update --no-publish  # update the warehouse only
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import gzip
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Final
from zoneinfo import ZoneInfo

import duckdb

from src.core.config import get_logger, get_settings
from src.mlb.fetch_mlb_games import stored_game_pks
from src.warehouse import daily_fetch

logger = get_logger(__name__)

LAST_READY_SEASON: Final[int] = 2026
"""Raise after a new season's one-time setup (README §1 "Adding a season", §8 "Daily update")."""
MIN_FREE_BYTES: Final[int] = 12_000_000_000
"""A rebuild rewrites up to about 7 GB of the clone, and the dashboard export needs 3 GB."""
MAX_PUBLISH_FAILURES: Final[int] = 3
"""Uploads pause after this many in a row until ``--resume-uploads``."""
KEYCHAIN_SERVICE: Final[str] = "baseball-analysis-r2"
R2_NAMES: Final[tuple[str, ...]] = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
CHECKED_SCHEMAS: Final[str] = "('bronze', 'silver', 'gold', 'platinum')"
MAY_SHRINK: Final[tuple[str, ...]] = (
    "bronze.mlb_first_pitch",
    "bronze.mlb_schedule_games",
    "bronze.mlb_schedule_info",
    "bronze.savant_",
)
"""Table-name prefixes replaced from an outside listing, which drops entries on its own (unplayed
playoff games, players below a leaderboard threshold); their builders have their own gates."""

Step = tuple[str, ...]
"""A module and its arguments, run as ``python -m``."""
Runner = Callable[[Step, Mapping[str, str]], None]


class UpdateError(RuntimeError):
    """The update stopped without changing the live warehouse or site."""


def build_steps(season: int) -> list[Step]:
    """The README §1 build order for new games in ``season``.

    The graders run in full: ``--rolling-only`` would leave new games ungraded (they stay frozen
    on seasons up to 2021). Retrosheet downloads, the airport weather (``src.weather.iem_asos``),
    the player register, every Odds API pull and the legacy SBR tables (``src.odds.odds_join``, whose
    scraper file is not kept) are left out.
    """
    year = str(season)
    warehouse = "src.warehouse.warehouse"
    return [
        ("src.mlb.fetch_mlb_games", "--seasons", year),
        ("src.mlb.mlb_lineups", "--seasons", year),
        ("src.warehouse.daily_fetch", "first-pitch"),
        ("src.warehouse.daily_fetch", "season-caches", "--season", year),
        (warehouse, "--layers", "bronze", "silver"),
        ("src.retrosheet.pipeline", "--from-warehouse"),
        (warehouse, "--layers", "silver"),
        ("src.warehouse.player_xwalk",),
        ("src.players.lineup_pipeline", "--no-features"),
        ("src.warehouse.finished_later",),
        (warehouse, "--layers", "gold"),
        ("src.pitch_metrics.pitch_plus",),
        ("src.players.player_features",),
        ("src.features.team_strength",),
        ("src.features.weather",),
        ("src.features.umpire",),
        ("src.players.bullpen_availability",),
        ("src.players.platoon_splits",),
        ("src.players.platoon_corrected",),
        ("src.mlb.fetch_schedule_info",),
        ("src.players.defense",),
        ("src.strikeouts.strikeout_pitch_inputs",),
        ("src.strikeouts.strikeout_matchup_inputs",),
        ("src.strikeouts.strikeout_umpire_inputs",),
        ("src.strikeouts.strikeout_context_inputs",),
        ("src.mlb.mlb_play_by_play", "--download", "--build"),
        ("src.statcast.savant_leaderboards",),
        ("src.players.season_stats",),
        ("src.players.batter_card",),
        ("src.players.pitcher_card",),
        ("src.players.pitch_usage",),
        ("src.features.schedule_travel",),
        ("src.features.game_setting",),
        ("src.features.team_roles",),
        ("src.features.park_ball",),
        ("src.features.lineup_context",),
        ("src.features.starter_extras",),
        ("src.features.air_weather",),
        ("src.pitch_metrics.swing_timing",),
        ("src.pitch_metrics.pitch_tunnel",),
        ("src.pitch_metrics.swing_decision",),
        (warehouse, "--layers", "platinum"),
        ("src.players.lineup_pipeline", "--features-only"),
        ("src.odds.odds_api.match",),
        ("src.odds.odds_api.close", "--no-fetch"),
        ("src.odds.odds_api.props_players",),
        ("src.sequencing.pipeline",),
        ("src.warehouse.keys", "--apply"),
        (warehouse, "--validate"),
    ]


def run_step(step: Step, environment: Mapping[str, str]) -> None:
    """Run one module in its own process.

    Raises:
        UpdateError: If it exits non-zero (a failed gate, a bad response, a bug).
    """
    logger.info("step: %s", " ".join(step))
    started = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "-m", *step],
        env=dict(environment),
        cwd=get_settings().paths.data_dir.parent,
        check=False,
    )
    if result.returncode != 0:
        raise UpdateError(f"{' '.join(step)} exited {result.returncode}")
    logger.info("step done in %.0f s: %s", time.perf_counter() - started, step[0])


def sibling(live: Path, suffix: str) -> Path:
    """``warehouse.duckdb`` -> ``warehouse_<suffix>.duckdb`` beside it."""
    return live.with_name(f"{live.stem}_{suffix}{live.suffix}")


def stamp(path: Path) -> tuple[int, int]:
    """Size and modification time, to notice that someone wrote the file during the build."""
    status = path.stat()
    return status.st_size, status.st_mtime_ns


def clone_warehouse(live: Path, staging: Path) -> None:
    """Checkpoint ``live`` and clone it to ``staging``.

    Raises:
        UpdateError: If the disk is too full or another program holds the warehouse open.
    """
    sibling(live, "previous").unlink(missing_ok=True)  # yesterday's undo copy: replaced below
    free = shutil.disk_usage(live.parent).free
    if free < MIN_FREE_BYTES:
        raise UpdateError(f"only {free / 1e9:.1f} GB free; {MIN_FREE_BYTES / 1e9:.0f} GB needed")
    try:
        with duckdb.connect(str(live)) as connection:
            connection.execute("CHECKPOINT")
    except duckdb.IOException as error:
        raise UpdateError(f"the warehouse is open in another program: {error}") from error
    staging.unlink(missing_ok=True)
    subprocess.run(["cp", "-c", str(live), str(staging)], check=True)


def staging_problems(
    live: Path,
    staging: Path,
    run_started: int,
    games: Collection[int],
    with_pitches: Collection[int],
) -> list[str]:
    """Why the built clone must not replace the live warehouse (empty when it may).

    ``games`` are the new games' ids and ``with_pitches`` those Savant sent pitches for.
    """
    pks = ", ".join(map(str, games))
    with duckdb.connect() as connection:
        connection.execute(f"ATTACH '{live}' AS live (READ_ONLY)")
        connection.execute(f"ATTACH '{staging}' AS staged (READ_ONLY)")
        failed = connection.execute(
            "SELECT table_name || ': ' || check_name FROM staged.meta.dq_results "
            "WHERE NOT passed AND run_id >= ?",
            [run_started],
        ).fetchall()
        problems = [f"failed gate {row[0]}" for row in failed]
        tables = connection.execute(
            "SELECT table_catalog, table_schema || '.' || table_name "
            "FROM information_schema.tables WHERE table_type = 'BASE TABLE' "
            f"AND table_schema IN {CHECKED_SCHEMAS}"
        ).fetchall()
        staged = {name for catalog, name in tables if catalog == "staged"}
        for name in sorted(name for catalog, name in tables if catalog == "live"):
            if name not in staged:
                problems.append(f"{name} is missing")
                continue
            before, after = (
                connection.execute(f"SELECT count(*) FROM {catalog}.{name}").fetchone()
                for catalog in ("live", "staged")
            )
            assert before is not None and after is not None
            if after[0] < before[0] and not name.startswith(MAY_SHRINK):
                problems.append(f"{name} shrank from {before[0]} to {after[0]} rows")
        for table, wanted in (("silver.games", games), ("silver.pitches", with_pitches)):
            held = connection.execute(
                f"SELECT count(DISTINCT game_pk) FROM staged.{table} WHERE game_pk IN ({pks})"
            ).fetchone()
            assert held is not None
            if held[0] != len(wanted):
                problems.append(f"{table} holds {held[0]} of the {len(wanted)} new games")
        repeated = connection.execute(
            "SELECT count(*) FROM (SELECT 1 FROM staged.bronze.statcast_pitches "
            f"WHERE game_pk IN ({pks}) "
            "GROUP BY game_pk, at_bat_number, pitch_number HAVING count(*) > 1)"
        ).fetchone()
        assert repeated is not None
        if repeated[0]:
            problems.append(f"{repeated[0]} pitches are stored twice")
    return problems


def keep_compressed(paths: Sequence[Path]) -> None:
    """Gzip loaded landing files, as the older ones are, so no later build reads them again."""
    for path in paths:
        with path.open("rb") as source, gzip.open(f"{path}.gz", "wb") as target:
            shutil.copyfileobj(source, target)
        path.unlink()


def update_warehouse(
    live: Path, season: int, games: Sequence[daily_fetch.FinishedGame], runner: Runner = run_step
) -> None:
    """Build ``games`` into a clone of ``live`` and swap it in if it passes every check.

    Raises:
        UpdateError: If anything fails; the live warehouse is then unchanged.
    """
    pitches = daily_fetch.fetch_pitches(games)
    waiting = daily_fetch.incomplete_games(games, pitches, eastern_today())
    if waiting:
        raise UpdateError(f"Savant is not complete for {len(waiting)} games yet: {waiting[:5]}")
    new_pks = {game.game_pk for game in games}
    with_pitches = new_pks & set(pitches["game_pk"])
    if without := sorted(new_pks - with_pitches):
        logger.warning("Savant has no pitches for %s: loaded without them", without)
    staging = sibling(live, "staging")
    clone_warehouse(live, staging)
    before = stamp(live)
    landed: list[Path] = []
    try:
        landed = daily_fetch.write_day_files(
            pitches, get_settings().paths.statcast_landing_dir, eastern_today()
        )
        run_started = int(time.time())
        environment = {
            **os.environ,
            "BASEBALL_WAREHOUSE": str(staging),
            "BASEBALL_DUCKDB_THREADS": "1",
        }
        for step in build_steps(season):
            runner(step, environment)
        problems = staging_problems(live, staging, run_started, new_pks, with_pitches)
        if problems:
            raise UpdateError("; ".join(problems[:5]))
        if stamp(live) != before:
            raise UpdateError("the live warehouse changed during the build; nothing was swapped")
        os.replace(live, sibling(live, "previous"))
        os.replace(staging, live)
        keep_compressed(landed)
    finally:
        if live.exists():  # never delete the only complete copy
            staging.unlink(missing_ok=True)
        for path in landed:
            path.unlink(missing_ok=True)


def r2_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """``environment`` plus the R2 keys, read from the macOS Keychain when not already set.

    Raises:
        UpdateError: Naming a key that is in neither place.
    """
    result = dict(environment)
    for name in R2_NAMES:
        if result.get(name):
            continue
        found = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", name, "-w"],
            capture_output=True,
            text=True,
            check=False,
        )
        if found.returncode != 0:
            raise UpdateError(f"{name} is not in the Keychain (service {KEYCHAIN_SERVICE})")
        result[name] = found.stdout.strip()
    return result


def publish(runner: Runner = run_step) -> None:
    """Rebuild Baseball Analysis from the live warehouse and upload it.

    Raises:
        UpdateError: If the build or upload fails; the hosted page then still shows the old data.
    """
    environment = r2_environment(os.environ)
    runner(("dashboards.build_baseball_analysis_dashboard",), os.environ)
    runner(("dashboards.publish_hosted", "--upload"), environment)


def publish_page_changes(runner: Runner = run_step) -> None:
    """Rebuild and upload the page if anything but its data differs from the hosted one.

    Raises:
        UpdateError: If the build or upload fails; the hosted page then stays as it was.
    """
    runner(("dashboards.publish_hosted", "--upload", "--if-changed"), r2_environment(os.environ))


def mark_checked(runner: Runner = run_step) -> None:
    """Note on the hosted page that the data was checked today.

    Raises:
        UpdateError: If the keys are missing or the page cannot be updated.
    """
    runner(("dashboards.publish_hosted", "--checked"), r2_environment(os.environ))


def update_site(pending: Path) -> None:
    """Publish waiting data or a changed page, then record the check on the hosted page."""
    if pending.exists():
        publish()
        pending.unlink()
    else:
        publish_page_changes()
    mark_checked()


def failures_file(live: Path) -> Path:
    """Where the count of publishes that failed in a row is kept."""
    return live.with_suffix(".publish_failures")


def update_site_within_limit(live: Path, pending: Path) -> None:
    """:func:`update_site`, unless it has already failed :data:`MAX_PUBLISH_FAILURES` times in a row.

    The attempt is counted before it starts, so a run killed part-way through counts too.

    Raises:
        UpdateError: If uploads are paused, or this one fails.
    """
    counter = failures_file(live)
    failures = int(counter.read_text()) if counter.exists() else 0
    if failures >= MAX_PUBLISH_FAILURES:
        raise UpdateError(
            f"uploads are paused after {failures} failures; fix the cause, then run "
            "python -m src.warehouse.daily_update --resume-uploads"
        )
    counter.write_text(str(failures + 1))
    update_site(pending)
    counter.unlink()


def notify(message: str) -> None:
    """Show a macOS notification (best effort)."""
    script = 'display notification (item 1 of argv) with title "Baseball daily update"'
    subprocess.run(
        ["osascript", "-e", "on run argv", "-e", script, "-e", "end run", message[:200]],
        check=False,
    )


def eastern_today() -> dt.date:
    """Today's Eastern calendar date, the project's convention."""
    return dt.datetime.now(ZoneInfo("America/New_York")).date()


def run(season: int, dry_run: bool = False, publishing: bool = True) -> str:
    """One update; returns what it did.

    Raises:
        UpdateError: If it could not finish.
    """
    live = get_settings().paths.warehouse_path
    pending = live.with_suffix(".publish_pending")
    games = daily_fetch.new_games(season, stored_game_pks())
    if dry_run:
        return f"{len(games)} new games in {season}; nothing was changed"
    if games:
        if season > LAST_READY_SEASON:
            raise UpdateError(
                f"{season} has games but its one-time setup is not done (README §8 Daily update)"
            )
        update_warehouse(live, season, games)
        pending.touch()
    waiting = pending.exists()
    if publishing:
        update_site_within_limit(live, pending)
    if not waiting:
        return f"no new games in {season}"
    published = "and published the dashboard" if publishing else "; the dashboard was not published"
    return f"loaded {len(games)} games {published}".replace(" ;", ";")


def main(argv: list[str] | None = None) -> int:
    """Run the daily update; exit 1 (with a notification) if it could not finish."""
    parser = argparse.ArgumentParser(description="Load new games and republish the dashboard")
    parser.add_argument("--season", type=int, default=eastern_today().year)
    parser.add_argument("--dry-run", action="store_true", help="list new games, change nothing")
    parser.add_argument("--no-publish", action="store_true", help="update the warehouse only")
    parser.add_argument(
        "--resume-uploads", action="store_true", help="clear the failed-upload count, then run"
    )
    arguments = parser.parse_args(argv)
    if arguments.resume_uploads:
        failures_file(get_settings().paths.warehouse_path).unlink(missing_ok=True)
    log_directory = get_settings().paths.data_dir / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    with (log_directory / "daily_update.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another daily update is running")
            return 1
        started = f"{dt.datetime.now():%Y-%m-%d %H:%M}"
        try:
            outcome = run(arguments.season, arguments.dry_run, not arguments.no_publish)
        except Exception as error:  # unattended: every failure must reach the user
            logger.exception("daily update failed")
            notify(f"Failed: {error}")
            print(f"{started} FAILED: {error}")
            return 1
    print(f"{started} {outcome}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
