"""Shared plumbing for the dashboard builders: file locations, JSON cleaning and the page write.

In plain words: the shared steps for turning numbers into a web page.

Every dashboard is three files next to its builder: ``<name>_template.html`` (the page, with
the placeholder ``__DATA__`` where the data goes and, on two pages, ``__SHARED_SCRIPT__`` where
the functions of ``shared_page.js`` go), ``<name>_data.json`` (the last computed
data) and ``<name>_dashboard.html`` (the template with the data embedded). A builder computes
the data from the warehouse, or reuses the saved data with ``--reuse``, and writes the page.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final, NamedTuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

DASHBOARD_DIRECTORY = Path(__file__).parent
DATA_PLACEHOLDER = "__DATA__"
"""The text in each template that the page write replaces with the data as JSON."""
SHARED_SCRIPT = DASHBOARD_DIRECTORY / "shared_page.js"
"""The definition bubble, sortable table and chart setup that two pages share."""
SHARED_SCRIPT_PLACEHOLDER = "__SHARED_SCRIPT__"
"""The text in a template that the page write replaces with :data:`SHARED_SCRIPT`."""

DISPLAY_TIME_ZONE: Final[ZoneInfo] = ZoneInfo("America/New_York")
"""The pages show when their data was refreshed in US Eastern time, as the project's dates are."""

DashboardData = dict[str, Any]
"""A dashboard's computed data: JSON-ready values keyed by the names its template reads."""


class DashboardFiles(NamedTuple):
    """The three files of one dashboard."""

    template: Path
    """The page with ``__DATA__`` where the data goes."""
    page: Path
    """The written page: the template with the data embedded."""
    data: Path
    """The last computed data, which ``--reuse`` rebuilds the page from."""


def dashboard_files(name: str) -> DashboardFiles:
    """The template, page and data files of the dashboard called ``name`` (e.g. ``betting_roi``)."""
    return DashboardFiles(
        template=DASHBOARD_DIRECTORY / f"{name}_template.html",
        page=DASHBOARD_DIRECTORY / f"{name}_dashboard.html",
        data=DASHBOARD_DIRECTORY / f"{name}_data.json",
    )


def json_safe(value: object, decimals: int) -> Any:
    """``value`` as JSON can hold it: NaN, infinity and None become None, floats are rounded.

    NumPy booleans, integers and floats become plain Python values; anything else is returned
    as is.
    """
    if value is None:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return round(number, decimals) if math.isfinite(number) else None
    if isinstance(value, int | np.integer):
        return int(value)
    return value


def json_records(
    frame: pd.DataFrame, columns: Sequence[str], decimals: int
) -> list[dict[str, Any]]:
    """The rows of ``frame`` as dictionaries of ``columns``, each value passed through :func:`json_safe`."""
    return [
        {column: json_safe(row[column], decimals) for column in columns}
        for row in frame.to_dict("records")
    ]


def refresh_time() -> str:
    """Now, as a builder stores it in its data's ``built``: an Eastern ISO timestamp to the second."""
    return datetime.datetime.now(DISPLAY_TIME_ZONE).isoformat(timespec="seconds")


def refreshed_label(built: str) -> str:
    """When the data was refreshed, as the pages show it: ``10/17/2026 8:05 PM EDT``.

    The zone is EDT or EST as daylight saving time has it on that date. A plain date
    (the Baseball Analysis page's last game day) is shown as ``10/13/2026``.
    """
    if len(built) == len("YYYY-MM-DD"):
        return datetime.date.fromisoformat(built).strftime("%m/%d/%Y")
    moment = datetime.datetime.fromisoformat(built).astimezone(DISPLAY_TIME_ZONE)
    hour = moment.hour % 12 or 12
    return f"{moment:%m/%d/%Y} {hour}:{moment:%M %p} {moment.tzname()}"


def page_data(data: DashboardData) -> DashboardData:
    """``data`` as the page embeds it: with ``refreshed``, the label of its ``built`` time."""
    return {**data, "refreshed": refreshed_label(str(data["built"]))}


def to_json(data: DashboardData) -> str:
    """``data`` as compact JSON, the form both the data file and the page embed."""
    return json.dumps(data, separators=(",", ":"))


def read_saved_data(files: DashboardFiles) -> DashboardData:
    """The data saved by the dashboard's last full build."""
    saved: DashboardData = json.loads(files.data.read_text(encoding="utf-8"))
    return saved


def save_data(files: DashboardFiles, data: DashboardData) -> None:
    """Save ``data`` so a later ``--reuse`` build can rebuild the page without the warehouse."""
    files.data.write_text(to_json(data), encoding="utf-8")


def read_template(files: DashboardFiles) -> str:
    """The dashboard's template with :data:`SHARED_SCRIPT` in place, where it asks for it."""
    shared = SHARED_SCRIPT.read_text(encoding="utf-8")
    template = files.template.read_text(encoding="utf-8")
    return template.replace(SHARED_SCRIPT_PLACEHOLDER, shared)


def write_page(files: DashboardFiles, data: DashboardData) -> None:
    """Write the page: the template with ``data`` (see :func:`page_data`) in place of ``__DATA__``."""
    page = read_template(files).replace(DATA_PLACEHOLDER, to_json(page_data(data)))
    files.page.write_text(page, encoding="utf-8")
    print(f"wrote {files.page} ({len(page) // 1024} KB)")


def reuse_argument_parser(description: str | None) -> argparse.ArgumentParser:
    """A command-line parser with the ``--reuse`` option every builder takes."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--reuse", action="store_true", help="rebuild the page from the saved data")
    return parser


def compute_or_reuse(
    files: DashboardFiles, reuse: bool, compute: Callable[[], DashboardData]
) -> DashboardData:
    """The saved data when ``reuse`` is set; otherwise freshly computed data, which is then saved."""
    if reuse:
        return read_saved_data(files)
    data = compute()
    save_data(files, data)
    return data


def run_builder(
    description: str | None, files: DashboardFiles, compute: Callable[[], DashboardData]
) -> None:
    """Command-line entry point of a builder with no options beyond ``--reuse``."""
    arguments = reuse_argument_parser(description).parse_args()
    write_page(files, compute_or_reuse(files, arguments.reuse, compute))
