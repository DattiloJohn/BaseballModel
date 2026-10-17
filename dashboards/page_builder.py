"""Shared plumbing for the dashboard builders: file locations, JSON cleaning and the page write.

Every dashboard is three files next to its builder: ``<name>_template.html`` (the page, with
the placeholder ``__DATA__`` where the data goes), ``<name>_data.json`` (the last computed
data) and ``<name>_dashboard.html`` (the template with the data embedded). A builder computes
the data from the warehouse, or reuses the saved data with ``--reuse``, and writes the page.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

DASHBOARD_DIRECTORY = Path(__file__).parent
DATA_PLACEHOLDER = "__DATA__"
"""The text in each template that the page write replaces with the data as JSON."""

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


def write_page(files: DashboardFiles, data: DashboardData) -> None:
    """Write the page: the template with ``data`` embedded as JSON in place of ``__DATA__``."""
    page = files.template.read_text(encoding="utf-8").replace(DATA_PLACEHOLDER, to_json(data))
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
