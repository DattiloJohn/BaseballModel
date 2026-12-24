"""Two teams side by side: the page's own query, run here by DuckDB on three small games."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import duckdb
import pytest

from dashboards import build_baseball_analysis_dashboard as analysis

BOX_COLUMNS = [
    f"{side}Batting{name}"
    for side in ("home", "away")
    for name in ("AB", "H", "2B", "3B", "HR", "BB", "K")
]
STATCAST_COLUMNS = (
    "game_pk, bat_is_home, bat_woba_num, bat_xwoba_num, bat_woba_den, bat_o_swings, "
    "bat_pitches_out_zone, bat_whiffs, bat_swings, pit_hard_sum, pit_barrel_sum, pit_bip"
)


def season_of_three_games() -> duckdb.DuckDBPyConnection:
    """Team 1 beats team 2 at home, then loses there; a tie comes last, without tracked pitches."""
    connection = duckdb.connect()
    connection.execute(f"""
        CREATE SCHEMA silver; CREATE SCHEMA gold;
        CREATE TABLE silver.team_game AS SELECT * FROM (VALUES
            (10, 2025, 1, true, 5), (10, 2025, 2, false, 2),
            (11, 2025, 2, true, 4), (11, 2025, 1, false, 1),
            (12, 2025, 1, true, 3), (12, 2025, 2, false, 3),
            (13, 2024, 1, true, 9), (13, 2024, 2, false, 0)
        ) AS t(game_pk, season, team_id, is_home, runs_scored);
        CREATE TABLE silver.game_boxscore (game_pk INT, {" INT, ".join(f'"{c}"' for c in BOX_COLUMNS)} INT);
        INSERT INTO silver.game_boxscore VALUES
            (10, 30, 10, 2, 1, 1, 4, 6, 32, 7, 1, 0, 0, 2, 9),
            (11, 31, 9, 0, 0, 2, 3, 7, 30, 5, 1, 0, 0, 1, 12),
            (12, 40, 9, 0, 0, 0, 0, 0, 38, 8, 0, 0, 0, 3, 3),
            (13, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1);
        CREATE TABLE gold.team_batting_statcast AS SELECT * FROM (VALUES
            (10, 1, 12.0, 11.0, 34, 10, 50, 8, 60, 5, 1, 25), (10, 0, 8.0, 9.0, 34, 20, 60, 15, 70, 10, 3, 20),
            (11, 1, 13.0, 12.0, 34, 15, 55, 9, 65, 4, 0, 18), (11, 0, 6.0, 7.0, 31, 18, 50, 14, 60, 12, 4, 24)
        ) AS t({STATCAST_COLUMNS});
    """)  # fmt: skip
    return connection


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_teams_statistics_add_up_its_own_batting_and_the_other_sides(tmp_path: Path) -> None:
    template = analysis.template()
    start = template.index("const perGame = ")
    source = template[start : template.index("async function drawTeamComparison(", start)]
    script = tmp_path / "sql.mjs"
    script.write_text(
        "const rate3 = 0, pctText = 0;\n" + source + "\nprocess.stdout.write(JSON.stringify("
        "[teamComparisonSql(2025), TEAM_STATISTICS.map(s => s.label), "
        "TEAM_STATISTICS.filter(s => s.lower).map(s => s.label)]));",
        encoding="utf-8",
    )
    run = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True)
    sql, labels, lower = json.loads(run.stdout)
    with season_of_three_games() as connection:
        rows = connection.execute(sql).fetchall()
    teams = {row[0]: dict(zip(labels, row[2:], strict=True)) for row in rows}
    assert [row[1] for row in rows] == [3, 3]
    assert {label: teams[1][label] for label in labels} == pytest.approx(
        {
            "Winning percentage": 1 / 2,  # the tie counts for neither
            "Runs scored a game": 9 / 3,
            "Runs allowed a game": 9 / 3,
            "Run difference a game": 0,
            "AVG": 24 / 100,
            "SLG": (24 + 3 + 2 * 1 + 3 * 1) / 100,
            "wOBA": 18 / 65,
            "xwOBA": 18 / 65,
            "Home runs a game": 1 / 3,
            "Walks a game": 5 / 3,
            "Strikeouts a game": 18 / 3,
            "Hard-hit %": (10 + 4) / (20 + 18),  # what the other side's pitchers allowed
            "Barrel %": (3 + 0) / (20 + 18),
            "Chase %": 28 / 100,
            "Whiff %": 22 / 120,
            "AVG allowed": 24 / 101,
            "SLG allowed": (24 + 1 + 3 * 2) / 101,
            "wOBA allowed": 21 / 68,
            "xwOBA allowed": 21 / 68,
            "Home runs allowed a game": 2 / 3,
            "Walks allowed a game": 8 / 3,
            "Strikeouts thrown a game": 19 / 3,
            "Hard-hit % allowed": (5 + 12) / (25 + 24),
            "Barrel % allowed": (1 + 4) / (25 + 24),
            "Chase % drawn": 35 / 115,
            "Whiff % drawn": 24 / 135,
        }
    )
    better_low = r"Runs allowed|Strikeouts a game|Chase %$|Whiff %$|allowed"
    assert lower == [label for label in labels if re.search(better_low, label)]


def test_the_comparison_is_a_view_of_one_team() -> None:
    template = analysis.template()
    assert '["compare", "Compare teams"]' in template
    assert "compare: drawTeamComparison" in template
