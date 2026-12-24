"""Creates a new dashboard with everything the Baseball and NFL Analysis pages have in common.

In plain words: it copies the folder ``dashboards/starter/`` into another project under a new name and fills in
the title, the database and the address. That folder holds only what is the dashboard's own: its settings, its
descriptions and its own tabs. The page itself is shared by all the dashboards (``sports_core.dashboard_page``),
so an improvement there reaches the new dashboard too, at its next build.

    python -m dashboards.new_dashboard --title "NBA Analysis" --project ~/NBA
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import sys
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from dashboards.starter.settings import parse_settings

STARTER_FOLDER: Final[Path] = Path(__file__).resolve().parent / "starter"
FOLDER_NAME: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_]{0,59}")
NOT_COPIED: Final[tuple[str, ...]] = ("__pycache__", ".DS_Store")


class NewDashboard(BaseModel):
    """What the person asked for."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    title: str
    project: Path
    warehouse: str = "data/warehouse.duckdb"
    schemas: list[str] = ["gold", "silver", "bronze"]
    port: int = 8785

    @property
    def name(self) -> str:
        """The folder's name: ``NBA Analysis`` becomes ``nba_analysis``."""
        return re.sub(r"[^a-z0-9]+", "_", self.title.lower()).strip("_")

    @property
    def folder(self) -> Path:
        """Where the dashboard goes."""
        return self.project / "dashboards" / self.name


def filled_settings(text: str, wanted: NewDashboard) -> str:
    """The starter's settings.toml with this dashboard's values, its notes untouched."""
    values = wanted.model_dump(include={"title", "warehouse", "schemas", "port"})
    for name, value in values.items():
        line = f"{name} = {json.dumps(value, ensure_ascii=False)}"
        text, changed = re.subn(rf"(?m)^{name} = .*$", line.replace("\\", r"\\"), text)
        if changed != 1:
            raise ValueError(f"settings.toml must have exactly one line for {name}")
    return text


def filled_guide(text: str, wanted: NewDashboard) -> str:
    """The starter's START_HERE.md with this dashboard's title and exact commands."""
    values = {
        "My Dashboard": wanted.title,
        "PROJECT_FOLDER": shlex.quote(str(wanted.project)),
        "FOLDER_NAME": wanted.name,
        "PYTHON": shlex.quote(sys.executable),
    }
    return re.sub("|".join(values), lambda found: values[found[0]], text)


def create_dashboard(wanted: NewDashboard) -> None:
    """Copy the starter into the project, filled in.

    Raises:
        SystemExit: If the title or the project cannot be used, or the dashboard already exists.
    """
    if not FOLDER_NAME.fullmatch(wanted.name):
        raise SystemExit(
            "The title must start with a letter from A to Z and be short, like “NBA Analysis”."
        )
    if not wanted.project.is_dir():
        raise SystemExit(f"There is no project folder at {wanted.project}")
    for taken in (wanted.folder, wanted.folder.with_suffix(".py")):
        if taken.exists():
            raise SystemExit(f"{taken} already exists. Nothing was changed. Choose another title.")
    settings_text = filled_settings(
        (STARTER_FOLDER / "settings.toml").read_text(encoding="utf-8"), wanted
    )
    parse_settings(settings_text, source="the command")  # a value that cannot be used stops here
    guide = (STARTER_FOLDER / "START_HERE.md").read_text(encoding="utf-8")
    unfinished = wanted.folder.with_name(f"{wanted.name}.unfinished")
    try:
        shutil.copytree(STARTER_FOLDER, unfinished, ignore=shutil.ignore_patterns(*NOT_COPIED))
        (unfinished / "settings.toml").write_text(settings_text, encoding="utf-8")
        (unfinished / "START_HERE.md").write_text(filled_guide(guide, wanted), encoding="utf-8")
        unfinished.rename(wanted.folder)
    except OSError as error:
        shutil.rmtree(unfinished, ignore_errors=True)
        raise SystemExit(f"The dashboard could not be created: {error}") from error


def main(argv: list[str] | None = None) -> int:
    """Create the dashboard and say what to do next."""
    parser = argparse.ArgumentParser(description="Create a new dashboard")
    parser.add_argument("--title", required=True, help='the name on the page, e.g. "NBA Analysis"')
    parser.add_argument("--project", required=True, type=Path, help="the project's folder")
    parser.add_argument("--warehouse", default="data/warehouse.duckdb", help="its DuckDB database")
    parser.add_argument("--schemas", nargs="+", default=["gold", "silver", "bronze"])
    parser.add_argument("--port", type=int, default=8785, help="a free port for its address")
    arguments = vars(parser.parse_args(argv))
    project = arguments.pop("project").expanduser().resolve()
    wanted = NewDashboard(project=project, **arguments)
    create_dashboard(wanted)
    print(f"Created {wanted.folder}")
    warehouse = project / Path(wanted.warehouse).expanduser()
    if not warehouse.is_file():
        print(f"There is no database at {warehouse} yet.")
    print(f"Next: open {wanted.folder / 'START_HERE.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
