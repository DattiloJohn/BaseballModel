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
    card: duckdb.DuckDBPyConnection, tmp_path: Path, stat: str, **choice: Any
) -> list[tuple[str, int, int]]:
    """(player, season, place) in the page's order, ranked by ``stat``."""
    options = {"table": "card", "season": 2025, "stats": [stat], "sort": stat} | choice
    options = {"qualified": False, "limit": 100} | options
    script = (
        page_part("const sqlText = ", ";\n")
        + page_part("function cardCells(", "\n}\n")
        + page_part("function rankedCellsSql(", "\n}\n")
        + f"const choice = {json.dumps(options)};\n"
        + "process.stdout.write(JSON.stringify(rankedCellsSql({ ...choice, cells: cardCells(choice) })));"
    )
    sql = node_output(script, tmp_path)
    return card.execute(f"SELECT name, season, place FROM ({sql}) ORDER BY line").fetchall()


@needs_node
def test_the_best_value_comes_first_whichever_way_is_better_and_ties_share_a_place(
    card: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    runs = [("Able", 2025, 1), ("Baker", 2025, 2), ("Cole", 2025, 2)]
    assert leader_rows(card, tmp_path, "Home Runs") == runs
    assert leader_rows(card, tmp_path, "K %") == [("Baker", 2025, 1), ("Able", 2025, 2)]


@needs_node
def test_turned_around_the_worst_comes_first_and_keeps_its_place(
    card: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    turned = leader_rows(card, tmp_path, "Home Runs", worst=True)
    assert turned == [("Baker", 2025, 2), ("Cole", 2025, 2), ("Able", 2025, 1)]


@needs_node
def test_rates_that_differ_only_in_their_last_bits_share_a_place(
    card: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    card.execute(
        "UPDATE card SET value = CASE player_id WHEN 1 THEN 0.1::DOUBLE + 0.2::DOUBLE ELSE 0.3::DOUBLE END "
        "WHERE stat = 'K %'"
    )
    assert [place for _, _, place in leader_rows(card, tmp_path, "K %")] == [1, 1]


@needs_node
def test_qualified_only_and_the_row_limit(card: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    qualified = leader_rows(card, tmp_path, "Home Runs", qualified=True)
    assert [name for name, _, _ in qualified] == ["Able", "Baker"]
    limited = leader_rows(card, tmp_path, "Home Runs", limit=2)
    assert [name for name, _, _ in limited] == ["Able", "Baker"]


@needs_node
def test_a_row_holds_the_players_other_statistics_too(
    card: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    rows = leader_rows(card, tmp_path, "Home Runs", stats=["Home Runs", "K %"], limit=1)
    assert rows == [("Able", 2025, 1), ("Able", 2025, 1)]


@needs_node
def test_all_seasons_ranks_every_season_together(
    card: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    assert leader_rows(card, tmp_path, "Home Runs", season=0) == [
        ("Able", 2025, 1),
        ("Able", 2024, 2),
        ("Baker", 2025, 3),
        ("Cole", 2025, 3),
    ]


@needs_node
def test_a_quote_in_a_statistic_name_is_escaped(
    card: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    assert leader_rows(card, tmp_path, "Pitcher's K %") == []


def test_the_leaderboard_sits_between_the_card_and_stat_stability() -> None:
    template = analysis.template()
    order = [template.index(f'id="tab-{name}"') for name in ("card", "leaderboard", "stability")]
    assert order == sorted(order)
    assert 'tabs.register("leaderboard"' in template
    assert template.count("percentileTrack(") == 3  # defined once; the cards use it


def page_part(start: str, end: str) -> str:
    """The page script from ``start`` up to and including ``end``."""
    template = analysis.template()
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
let ownQueue = new Promise(done => setTimeout(done, 20)), ownEngine = null, ownConnection = null;
const SCHEMAS = "gold|silver";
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


def test_the_games_start_when_their_own_tab_opens() -> None:
    template = analysis.template()
    assert 'tabs.register("games", () => { startGames();' in template
    assert "\nstartGames();" not in template  # at page load its files held up every other tab
