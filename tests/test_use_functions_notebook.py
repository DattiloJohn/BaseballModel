"""The use-functions notebook must show every public function, chart and animation, and run clean."""

from __future__ import annotations

import importlib
import inspect
import json
import re
from pathlib import Path
from typing import Any

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "src" / "notebooks" / "use-functions.ipynb"
MODULES = (
    "src.analysis.analytics_data",
    "src.analysis.analytics_schemas",
    "src.analysis.metrics.pitch_flags",
    "src.analysis.metrics.hitting",
    "src.analysis.metrics.plate_discipline",
    "src.analysis.metrics.rolling",
    "src.analysis.metrics.pitching",
    "src.analysis.metrics.pitch_shape",
    "src.analysis.metrics.arsenal",
    "src.analysis.metrics.batted_ball",
    "src.analysis.metrics.location",
    "src.analysis.charts.theme",
    "src.analysis.charts.field",
    "src.analysis.charts.strike_zone",
    "src.analysis.charts.hitting",
    "src.analysis.charts.pitching",
    "src.analysis.charts.statistical",
    "src.analysis.animations.pitch_reconstruction",
)
NOT_SHOWN = {"Column", "key_columns", "position_at_distance"}
"""A type alias, a helper the rate functions share, and one the pitch-tunnel notebook shows."""


def public_names(module_name: str) -> list[str]:
    module = importlib.import_module(module_name)
    return sorted(
        name
        for name, member in inspect.getmembers(module)
        if not name.startswith("_")
        and name not in NOT_SHOWN
        and (inspect.isfunction(member) or inspect.isclass(member))
        and getattr(member, "__module__", None) == module_name
    )


def notebook_cells() -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = json.loads(NOTEBOOK.read_text())["cells"]
    return cells


def code_text() -> str:
    cells = notebook_cells()
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


@pytest.mark.parametrize("module_name", MODULES)
def test_every_public_function_class_and_chart_is_used_in_the_notebook(module_name: str) -> None:
    text = code_text()
    missing = [n for n in public_names(module_name) if not re.search(rf"\b{n}\b", text)]
    assert not missing, f"{module_name}: the notebook never uses {missing}"


def test_the_notebook_was_saved_after_a_clean_run() -> None:
    errors = [
        (i, o["ename"])
        for i, c in enumerate(notebook_cells())
        if c["cell_type"] == "code"
        for o in c.get("outputs", [])
        if o["output_type"] == "error"
    ]
    assert not errors, f"cells that failed when the notebook was last run: {errors}"
    unexecuted = [
        i
        for i, c in enumerate(notebook_cells())
        if c["cell_type"] == "code" and c.get("execution_count") is None
    ]
    assert not unexecuted, f"cells with no saved run: {unexecuted}"


def test_the_first_code_cells_set_up_the_path_and_the_parameters() -> None:
    cells = [c for c in notebook_cells() if c["cell_type"] == "code"]
    assert "sys.path" in "".join(cells[0]["source"])
    assert cells[1]["metadata"].get("tags") == ["parameters"]
