"""Every builder's ``SOURCES`` must name the project modules its tables depend on.

A table's freshness fingerprint hashes only the files its build lists, so a module the builder
imports but does not list can change without the table reading as stale. Infrastructure that
cannot change a table's contents (configuration, the warehouse connection and bookkeeping, the
HTTP and query plumbing) is left out.
"""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INFRASTRUCTURE = frozenset(
    {
        "src/core/config.py",
        "src/warehouse/warehouse.py",
        "src/warehouse/warehouse_meta.py",
        "src/core/http_client.py",
        "src/core/duckdb_queries.py",
    }
)
BUILDERS = (
    "src/players/bullpen_availability.py",
    "src/players/defense.py",
    "src/players/lineup_pipeline.py",
    "src/players/platoon_splits.py",
    "src/players/platoon_corrected.py",
    "src/odds/odds_api/close.py",
    "src/odds/odds_api/load.py",
    "src/odds/odds_api/match.py",
    "src/pitch_metrics/pitch_plus.py",
    "src/pitch_metrics/pitch_tunnel.py",
    "src/players/player_features.py",
    "src/statcast/statcast_aggregates.py",
    "src/pitch_metrics/swing_decision.py",
    "src/pitch_metrics/swing_timing.py",
    "src/features/team_strength.py",
    "src/features/umpire.py",
    "src/features/weather.py",
    "src/warehouse/finished_later.py",
    "src/strikeouts/strikeout_pitch_inputs.py",
    "src/strikeouts/strikeout_matchup_inputs.py",
    "src/strikeouts/strikeout_umpire_inputs.py",
    "src/strikeouts/strikeout_context_inputs.py",
    "src/mlb/fetch_schedule_info.py",
    "src/mlb/mlb_play_by_play.py",
    "src/features/schedule_travel.py",
    "src/features/game_setting.py",
    "src/features/team_roles.py",
    "src/features/park_ball.py",
    "src/statcast/savant_leaderboards.py",
    "src/features/lineup_context.py",
    "src/features/starter_extras.py",
    "src/features/air_weather.py",
    "src/players/batter_card.py",
    "src/players/pitcher_card.py",
    "src/players/pitch_usage.py",
    "src/weather/iem_asos.py",
)
KNOWN_GAPS: dict[str, frozenset[str]] = {
    # listing it would retrain the frozen expected-strike model (README §9 item 23)
    "src/features/umpire.py": frozenset({"src/core/sql_helpers.py"}),
}


def module_file(dotted_name: str) -> str | None:
    """The repository path of a ``src`` module or package, if it exists."""
    parts = dotted_name.split(".")
    for candidate in (Path(*parts).with_suffix(".py"), Path(*parts) / "__init__.py"):
        if (ROOT / candidate).exists():
            return candidate.as_posix()
    return None


def imported_modules(path: str) -> set[str]:
    """The ``src`` modules ``path`` imports directly (``from src.x import y`` names both)."""
    tree = ast.parse((ROOT / path).read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src"):
            names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names if alias.name.startswith("src")]
        else:
            continue
        found |= {file for name in names if (file := module_file(name)) is not None}
    return found


def dependencies(path: str) -> set[str]:
    """Every non-infrastructure ``src`` module ``path`` imports, directly or through another."""
    seen: set[str] = set()
    pending = [path]
    while pending:
        for module in imported_modules(pending.pop()):
            if module not in seen and module not in INFRASTRUCTURE:
                seen.add(module)
                pending.append(module)
    return seen


def declared_sources(path: str) -> dict[str, set[str]]:
    """Each ``*SOURCES`` tuple in ``path``, by name, as the files it lists."""
    text = (ROOT / path).read_text()
    pattern = re.compile(r"(\w*SOURCES): Final\[tuple\[str, \.\.\.\]\] = \((.*?)\n\)", re.S)
    return {
        match.group(1): set(re.findall(r'"(src/[\w/]+\.py)"', match.group(2)))
        for match in pattern.finditer(text)
    }


class TestBuildSources(unittest.TestCase):
    def test_every_builder_lists_the_modules_it_depends_on(self) -> None:
        for builder in BUILDERS:
            tuples = declared_sources(builder)
            self.assertTrue(tuples, f"{builder} declares no SOURCES")
            needed = dependencies(builder) | {builder}
            for name, listed in tuples.items():
                missing = needed - listed - KNOWN_GAPS.get(builder, frozenset())
                self.assertEqual(sorted(missing), [], f"{builder} {name}")

    def test_the_known_gaps_are_still_gaps(self) -> None:
        # once a gap is listed, its entry here must go, so the exception cannot hide a new gap
        for builder, gaps in KNOWN_GAPS.items():
            listed = set().union(*declared_sources(builder).values())
            self.assertEqual(gaps & listed, set(), builder)

    def test_the_checker_finds_a_missing_module(self) -> None:
        self.assertIn("src/statcast/statcast_sql.py", dependencies("src/players/batter_rates.py"))
        self.assertNotIn("src/core/config.py", dependencies("src/players/batter_rates.py"))


if __name__ == "__main__":
    unittest.main()
