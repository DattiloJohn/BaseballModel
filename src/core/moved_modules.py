"""Where each module lived before ``src/`` was split into folders, and loading files saved then.

In plain words: an address book: files saved before the code was reorganised can still find the code
they need.

On 2026-10-17 the flat ``src/`` modules moved into folders by purpose (``src/statcast/``,
``src/modeling/``, …) under their old file names. Two things still name the old places:

- Saved models and searches pickle the module path of every project class they hold, so a
  file saved before the move names ``src.run_models`` where the class now lives in
  ``src.modeling.run_models``. :func:`load_pickle` reads such files; files saved since name the
  new paths.
- The warehouse's build records list their source files by path.
  ``src.warehouse.restamp_moved_sources`` points them at the new paths with
  :func:`moved_reference`.
"""

from __future__ import annotations

import importlib
import io
import re
import sys
from collections.abc import Mapping
from typing import Final

import joblib

from src.core.config import PROJECT_ROOT

MOVED_TO_FOLDER: Final[Mapping[str, str]] = {
    # src/core/: shared building blocks that build no table of their own
    "config": "core",
    "sql_helpers": "core",
    "duckdb_queries": "core",
    "http_client": "core",
    "functions": "core",
    "teams": "core",
    "lightgbm_params": "core",
    # src/warehouse/: the DuckDB warehouse, its provenance and the player crosswalk
    "warehouse": "warehouse",
    "warehouse_meta": "warehouse",
    "player_xwalk": "warehouse",
    # src/statcast/: Baseball Savant pitch data and the shared Statcast SQL
    "statcast_download": "statcast",
    "statcast_sql": "statcast",
    "statcast_aggregates": "statcast",
    "pitch_trajectory": "statcast",
    # src/mlb/: the MLB Stats API
    "mlb_api": "mlb",
    "fetch_mlb_games": "mlb",
    "mlb_lineups": "mlb",
    # src/odds/: betting lines (the SBR feed and the Odds API package)
    "odds_join": "odds",
    "odds_api": "odds",
    # src/pitch_metrics/: pitch- and swing-level graders and the tunneling gate
    "pitch_plus": "pitch_metrics",
    "pitch_tunnel": "pitch_metrics",
    "tunnel_gate": "pitch_metrics",
    "swing_decision": "pitch_metrics",
    "swing_timing": "pitch_metrics",
    # src/players/: player, lineup and bullpen form
    "player_features": "players",
    "batter_rates": "players",
    "player_slots": "players",
    "lineup_pipeline": "players",
    "bullpen_availability": "players",
    # src/features/: the game-level feature frame and game context
    "data_pipeline": "features",
    "feature_sets": "features",
    "team_strength": "features",
    "weather": "features",
    "umpire": "features",
    # src/modeling/: home-win models, experiments, saved runs and models
    "run_models": "modeling",
    "calibration_metrics": "modeling",
    "probability_objectives": "modeling",
    "elo_model": "modeling",
    "model_experiments": "modeling",
    "model_runs": "modeling",
    "model_store": "modeling",
    "backtest": "modeling",
    "reporting": "modeling",
    "tune_windows": "modeling",
    # src/totals/: the total-runs model
    "total_features": "totals",
    "total_models": "totals",
    "total_backtest": "totals",
    "total_reporting": "totals",
    "total_store": "totals",
    # src/analysis/: read-only studies that never feed a model
    "stat_stability": "analysis",
    "win_explainer": "analysis",
}
"""Each module (or package: ``odds_api``) that moved, by its old name under ``src``, and the
folder it moved into. Its file name is unchanged."""

_NAMES: Final = "|".join(sorted(MOVED_TO_FOLDER, key=len, reverse=True))
# ``src.<old>`` or ``src/<old>`` not inside a longer name: ``src.warehouse`` but not
# ``src.warehouse_meta``, ``src.odds_api.close`` but not the long-gone ``src.odds_api_match``
_OLD_REFERENCE: Final = re.compile(rf"(?<![\w./])src(?P<separator>[./])(?P<name>{_NAMES})(?![\w])")
_FOLDERS: Final[frozenset[str]] = frozenset(MOVED_TO_FOLDER.values())


def moved_reference(text: str) -> str:
    """``text`` with every old module name or file path replaced by its new one.

    Covers dotted names (``src.run_models`` → ``src.modeling.run_models``, also as the start
    of ``src.odds_api.close``) and file paths (``src/run_models.py`` →
    ``src/modeling/run_models.py``). Names and paths already moved are left as they are, so
    rewriting twice changes nothing. The one ambiguous name is ``warehouse``, both the old
    module and the new folder: ``src.warehouse.<name>`` is taken as moved when the folder holds
    a module ``<name>``, and a bare ``src.warehouse`` as the old module.
    """

    def replace(match: re.Match[str]) -> str:
        separator, name = match["separator"], match["name"]
        # ``src.warehouse.warehouse_meta`` has already moved, while ``src.warehouse.connect``
        # names a function of the old ``warehouse`` module
        following = re.match(r"[./](\w+)", match.string[match.end() :])
        moved_already = (
            name in _FOLDERS
            and following is not None
            and (PROJECT_ROOT / "src" / name / f"{following[1]}.py").exists()
        )
        if moved_already:
            return match[0]
        return f"src{separator}{MOVED_TO_FOLDER[name]}{separator}{name}"

    return _OLD_REFERENCE.sub(replace, text)


def load_pickle[LoadedType](content: bytes, expected: type[LoadedType]) -> LoadedType:
    """Unpickle a joblib file's ``content``, including files saved under the old module names.

    Each old module the file names is made importable under that name only while the file
    loads (the new module object is registered under the old name), so the objects it holds are
    instances of the classes as they are now.

    Raises:
        TypeError: If the file holds something other than an ``expected``.
        ModuleNotFoundError: If it names a module that neither exists nor moved.
    """
    aliases: list[str] = []
    try:
        while True:
            try:
                loaded = joblib.load(io.BytesIO(content))
                break
            except ModuleNotFoundError as error:
                old_name = error.name or ""
                new_name = moved_reference(old_name)
                if new_name == old_name or old_name in sys.modules:
                    raise
                sys.modules[old_name] = importlib.import_module(new_name)
                aliases.append(old_name)
    finally:
        for old_name in aliases:
            sys.modules.pop(old_name, None)
    if not isinstance(loaded, expected):
        raise TypeError(f"expected a {expected.__name__}, the file holds a {type(loaded).__name__}")
    return loaded
