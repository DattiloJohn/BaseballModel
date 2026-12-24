"""The Leaderboard tab's query: built by the page script, run here by DuckDB on a small card."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import pytest

from dashboards import build_baseball_analysis_dashboard as analysis

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture
def card() -> Iterator[duckdb.DuckDBPyConnection]:
    connection = duckdb.connect()
    connection.execute(
        """CREATE TABLE card (season INTEGER, player_id BIGINT, player_name VARCHAR, pa INTEGER,
            stat VARCHAR, direction VARCHAR, value DOUBLE, display VARCHAR, percentile INTEGER,
            qualified BOOLEAN)"""
    )
    connection.executemany(
        "INSERT INTO card VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (2025, 1, "Able", 600, "Home Runs", "higher", 40, "40", 99, True),
            (2025, 2, "Baker", 500, "Home Runs", "higher", 30, "30", 80, True),
            (2025, 3, "Cole", 40, "Home Runs", "higher", 30, "30", 80, False),
            (2025, 4, "Dunn", 20, "Home Runs", "higher", None, None, None, False),
            (2024, 1, "Able", 650, "Home Runs", "higher", 35, "35", 95, True),
            (2025, 1, "Able", 600, "K %", "lower", 25.0, "25.0", 30, True),
            (2025, 2, "Baker", 500, "K %", "lower", 12.0, "12.0", 90, True),
        ],
    )
    yield connection
    connection.close()


def leader_rows(
    card: duckdb.DuckDBPyConnection, tmp_path: Path, **choice: Any
) -> list[tuple[str, str, int, int, int]]:
    """(statistic, player, season, place, players level with them) in the page's order."""
    template = analysis.FILES.template.read_text(encoding="utf-8")
    start = template.index("function leaderSql(")
    function = template[start : template.index("\n}\n", start) + 3]
    options = {"table": "card", "season": 2025, "stat": "", "qualified": False, "limit": 0} | choice
    script = tmp_path / "sql.mjs"
    script.write_text(
        f"{function}\nprocess.stdout.write(leaderSql({json.dumps(options)}));", encoding="utf-8"
    )
    run = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True)
    result = card.execute(run.stdout)
    names = [column[0] for column in result.description]
    rows = [dict(zip(names, row, strict=True)) for row in result.fetchall()]
    return [(r["stat"], r["name"], r["season"], r["place"], r["level"]) for r in rows]


@needs_node
def test_the_best_value_comes_first_whichever_way_is_better_and_ties_share_a_place(
    card: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    assert leader_rows(card, tmp_path) == [
        ("Home Runs", "Able", 2025, 1, 1),
        ("Home Runs", "Baker", 2025, 2, 2),
        ("Home Runs", "Cole", 2025, 2, 2),
        ("K %", "Baker", 2025, 1, 1),
        ("K %", "Able", 2025, 2, 1),
    ]


@needs_node
def test_rates_that_differ_only_in_their_last_bits_share_a_place(
    card: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    card.execute(
        "UPDATE card SET value = CASE player_id WHEN 1 THEN 0.1 + 0.2 ELSE 0.3 END "
        "WHERE stat = 'K %'"
    )
    rows = leader_rows(card, tmp_path, stat="K %")
    assert [(row[3], row[4]) for row in rows] == [(1, 2), (1, 2)]


@needs_node
def test_qualified_only_and_the_row_limit(card: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    qualified = leader_rows(card, tmp_path, stat="Home Runs", qualified=True)
    assert [row[1] for row in qualified] == ["Able", "Baker"]
    limited = leader_rows(card, tmp_path, stat="Home Runs", limit=2)
    assert [(row[1], row[4]) for row in limited] == [("Able", 1), ("Baker", 2)]


@needs_node
def test_all_seasons_ranks_every_season_together(
    card: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    rows = leader_rows(card, tmp_path, season=0, stat="Home Runs")
    assert [(row[1], row[2], row[3]) for row in rows] == [
        ("Able", 2025, 1),
        ("Able", 2024, 2),
        ("Baker", 2025, 3),
        ("Cole", 2025, 3),
    ]


@needs_node
def test_a_quote_in_a_statistic_name_is_escaped(
    card: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    assert leader_rows(card, tmp_path, stat="Pitcher's K %") == []


def test_the_leaderboard_sits_between_the_card_and_stat_stability() -> None:
    template = analysis.FILES.template.read_text(encoding="utf-8")
    order = [template.index(f'id="tab-{name}"') for name in ("card", "leaderboard", "stability")]
    assert order == sorted(order)
    for control in ("lb-role", "lb-stat", "lb-season", "lb-limit", "lb-qualified", "lb-body"):
        assert f'id="{control}"' in template
    assert 'tabs.register("leaderboard"' in template
    assert template.count("percentileTrack(") == 3  # defined once; the card and the board use it


def page_part(start: str, end: str) -> str:
    """The page script from ``start`` up to and including ``end``."""
    template = analysis.FILES.template.read_text(encoding="utf-8")
    first = template.index(start)
    return template[first : template.index(end, first) + len(end)]


def node_output(script: str, tmp_path: Path) -> Any:
    path = tmp_path / "page.mjs"
    path.write_text(script, encoding="utf-8")
    run = subprocess.run(["node", str(path)], capture_output=True, text=True, check=True)
    return json.loads(run.stdout)


@needs_node
@pytest.mark.parametrize(
    ("address", "built"),
    [("", ["explorer", "leaderboard"]), ("#tab=leaderboard", ["leaderboard", "explorer"])],
)
def test_a_tab_is_built_once_and_only_when_first_shown(
    address: str, built: list[str], tmp_path: Path
) -> None:
    stubs = """
const location = { hash: ADDRESS, pathname: "/", search: "" };
const history = { pushState: (state, title, url) => { location.hash = url.startsWith("#") ? url : ""; } };
const window = { addEventListener() {}, dispatchEvent() {} };
const button = name => ({ dataset: { tab: name }, setAttribute() {},
  addEventListener(type, run) { this.click = run; } });
const buttons = [button("explorer"), button("leaderboard")];
const document = { querySelectorAll: () => buttons };
const $ = () => ({ hidden: false, value: "" });
let redrawPending = false;
""".replace("ADDRESS", json.dumps(address))
    use = """
const built = [];
for (const name of ["explorer", "leaderboard"]) tabs.register(name, () => { built.push(name); });
tabs.start();
const atStart = [...built];
for (const one of [...buttons, ...buttons]) one.click();
process.stdout.write(JSON.stringify({ atStart, built }));
"""
    tabs = page_part("const tabs = (() => {", "\n})();\n")
    assert node_output(stubs + tabs + use, tmp_path) == {"atStart": built[:1], "built": built}


@needs_node
def test_a_query_downloads_its_whole_files_before_its_turn_in_the_queue(tmp_path: Path) -> None:
    stubs = """
const log = [];
const TABLES = new Map([["gold.card", { files: ["card.parquet"] }],
  ["silver.pitches", { files: ["pitches.parquet"], range_read: true }]]);
const fileParts = table => table.files.map(file => ({ file, range_read: table.range_read }));
const referencedTables = () => ["gold.card", "silver.pitches"];
const fileBuffer = file => { log.push(`fetch ${file}`); return Promise.reject(new Error("offline")); };
const ensureTables = async () => { log.push("turn"); };
const duckdb = async () => ({ db: { connect: async () => ({ query: async () => "rows" }) } });
let ppQueue = new Promise(done => setTimeout(done, 20)), ppEngine = null, ppConn = null;
"""
    use = """
const answer = snapshotTable("SELECT *, 'silver.nope' AS note FROM gold.card, silver.pitches");
const before = [...log];
const rows = await answer;
process.stdout.write(JSON.stringify({ before, rows }));
"""
    code = (
        page_part("const SQL_PIECES = ", ";\n")
        + page_part("function prefetch(", "\n}\n")
        + page_part("function snapshotTable(", "\n}\n")
    )
    assert node_output(stubs + code + use, tmp_path) == {
        "before": ["fetch card.parquet"],
        "rows": "rows",
    }


def test_the_games_card_starts_with_the_explorer_only() -> None:
    template = analysis.FILES.template.read_text(encoding="utf-8")
    assert 'tabs.register("explorer", () => { startGames();' in template
    assert "\nstartGames();" not in template  # at page load its files held up every other tab


@needs_node
def test_a_list_cut_among_equal_values_says_how_many_more_there_are(tmp_path: Path) -> None:
    script = (
        "const esc = text => String(text);\n"
        + page_part("function tiedNote(", "\n}\n")
        + """
const row = (value, level) => ({ value, level, display: String(value) });
process.stdout.write(JSON.stringify([
  tiedNote([row(3, 1), row(2, 5), row(2, 5)]), tiedNote([row(3, 1), row(2, 1)]), tiedNote([])]));
"""
    )
    note, *none = node_output(script, tmp_path)
    assert "3 more tied at 2." in note
    assert none == ["", ""]
