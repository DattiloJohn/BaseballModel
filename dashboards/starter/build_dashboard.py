"""Builds the dashboard. START_HERE.md has the exact commands.

In plain words: it copies the tables out of the database, adds the column descriptions, and writes the page.
With ``--reuse`` it skips the copying, which is enough after most changes.
settings.toml names the few that need the full build.
"""

from __future__ import annotations

import argparse
import logging

from pydantic import ValidationError

from .descriptions import DESCRIPTIONS_FILE, add_descriptions, read_descriptions
from .export_tables import SNAPSHOT_FILE, counted, export_snapshot
from .page_builder import build_page
from .settings import (
    DASHBOARD_FOLDER,
    PROJECT_FOLDER,
    SHORT_NAME,
    DashboardSettings,
    load_settings,
)
from .snapshot import Snapshot

PAGE_FILE = DASHBOARD_FOLDER / f"{SHORT_NAME}_dashboard.html"


def last_snapshot() -> Snapshot:
    """The tables copied by the last full build."""
    if not SNAPSHOT_FILE.exists():
        raise SystemExit("There is no earlier build to reuse. Run the full build first.")
    try:
        return Snapshot.model_validate_json(SNAPSHOT_FILE.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise SystemExit("The earlier build is damaged. Run the full build.") from error


def read_stability_page(settings: DashboardSettings) -> str | None:
    """The finished page for the optional "Stat stability" tab."""
    if not settings.stability_page:
        return None
    path = PROJECT_FOLDER / settings.stability_page
    if not path.is_file():
        raise SystemExit(f"stability_page in settings.toml: there is no file at {path}")
    return path.read_text(encoding="utf-8", errors="replace")


def unknown_names(snapshot: Snapshot, settings: DashboardSettings) -> list[str]:
    """Tables and columns that settings.toml names but the page does not have."""
    left_out = {table.table for table in snapshot.left_out}
    columns = {table.table: {column.name for column in table.columns} for table in snapshot.tables}
    chart = settings.first_chart
    named = [(chart.table, [chart.across, chart.up])]
    if settings.show_compare:
        compared = (settings.compare_players, settings.compare_teams)
        named += [(kind.table, kind.columns()) for kind in compared]
    unknown = [
        name
        for name in [*(table for table, _ in named), *settings.table_notes]
        if name and name not in columns
    ]
    for table, wanted in named:
        if table in columns:
            missing = [name for name in wanted if name not in columns[table]]
            unknown += [f"{table}.{name or '(empty)'}" for name in missing]
    unknown += [table for table in settings.leave_out if table not in left_out | columns.keys()]
    shown = {name.split(".")[0] for name in left_out | columns.keys()}
    return unknown + [schema for schema in settings.schemas if schema not in shown]


def main(argv: list[str] | None = None) -> int:
    """Build the page, and say what was made."""
    parser = argparse.ArgumentParser(description="Build the dashboard")
    parser.add_argument("--reuse", action="store_true", help="keep the data, rebuild the page only")
    reuse = parser.parse_args(argv).reuse
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    settings = load_settings()
    stability_page = read_stability_page(settings)
    descriptions = read_descriptions()
    snapshot = last_snapshot() if reuse else export_snapshot(settings)
    snapshot = add_descriptions(snapshot, descriptions)
    SNAPSHOT_FILE.write_text(snapshot.model_dump_json(), encoding="utf-8")
    PAGE_FILE.write_text(build_page(snapshot, settings, stability_page), encoding="utf-8")

    print(f"Built {PAGE_FILE.name}: {counted(len(snapshot.tables), 'table')}.")
    if missing := sum(not c.definition for table in snapshot.tables for c in table.columns):
        print(f"Still without a description: {counted(missing, 'column')}, see {DESCRIPTIONS_FILE}")
    wanted = settings.for_export()
    if changed := [name for name, value in wanted.items() if snapshot.made_with[name] != value]:
        print(f"Run the full build to use the new value of: {', '.join(changed)}")
    if unknown := unknown_names(snapshot, settings):
        print(f"settings.toml names things the page does not have: {', '.join(unknown)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
