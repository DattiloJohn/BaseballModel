"""The dashboard starter: create a dashboard in a temporary project, build it from a tiny database, serve it."""

from __future__ import annotations

import html
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, get_args
from unittest.mock import patch

import duckdb
from sports_core.dashboard_page import GAP, PAGE_FOLDER, script_safe_json
from sports_core.dashboard_server import write_state_value

from dashboards.new_dashboard import STARTER_FOLDER, NewDashboard, create_dashboard
from dashboards.starter import serve
from dashboards.starter.descriptions import parse_descriptions
from dashboards.starter.export_tables import (
    PARQUET_FOLDER,
    SNAPSHOT_FILE,
    VIEW_REASON,
    column_role,
    export_table,
    export_type,
    file_types,
    open_warehouse,
    staged_folder,
)
from dashboards.starter.serve import PAGE_NAME, THIS_COMPUTER, page_handler
from dashboards.starter.settings import ThemeName, parse_settings

NODE = shutil.which("node")
PAGE_RUNNER = Path(__file__).with_name("run_dashboard_page.mjs")
SCRIPTS = re.compile(r"<script(?: type=\"module\")?>\n(.*?)</script>", re.DOTALL)


def make_warehouse(path: Path) -> None:
    """A database with awkward contents: no season or team, an empty table, odd types and names."""
    path.parent.mkdir(parents=True)
    with duckdb.connect(str(path)) as connection:
        connection.execute("""
            CREATE SCHEMA gold; CREATE SCHEMA other;
            CREATE TABLE gold.sales AS
                SELECT DATE '2026-01-01' + i::INTEGER AS day, i::HUGEINT AS big, [i, i] AS pair,
                       TIME '10:00' AS at_time, i < 3 AS sold,
                       'x' AS "odd </script> __TITLE__", 'a'::ENUM('a', 'b') AS size,
                       -9007199254740993 - i AS long_id, 9007199254740991 AS largest,
                       (18446744073709551615 - i)::UBIGINT AS hash,
                       12345678901234567890.5::DECIMAL(30, 1) AS amount,
                       INTERVAL 1 DAY AS span, '10:00'::TIME_NS AS exact_time
                FROM range(5) AS numbers(i);
            CREATE TABLE gold.nothing_yet (amount DOUBLE);
            CREATE TABLE gold.team_season AS SELECT * FROM (VALUES
                ('a1', 'O''Neil', 2025, 10.5::DECIMAL(9, 1), 7), ('a2', 'O''Neil', 2025, 8, 9),
                ('b', 'Bears', 2025, 8, 3), ('b', 'Bears', 2024, 1, 1), ('c', 'Cats', 2025, NULL, 1)
            ) AS t(team_id, team_name, season, points, errors);
            CREATE TABLE gold."two words" AS SELECT 1 AS x;
            CREATE VIEW gold.saved_query AS SELECT 1 AS x;
            CREATE VIEW gold."c++ (x" AS SELECT 1 AS x;
            CREATE TABLE gold.too_large AS SELECT 1 AS x;
            CREATE TABLE other.first AS SELECT 1 AS x;
        """)


class TestCreatedDashboard(unittest.TestCase):
    """One dashboard, created and built once for all of these tests."""

    project: Path
    folder: Path
    wanted: NewDashboard
    first_build: subprocess.CompletedProcess[str]

    @classmethod
    def setUpClass(cls) -> None:
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.project = Path(temporary.name).resolve() / "Ann's PYTHON shop"
        make_warehouse(cls.project / "data" / "warehouse.duckdb")
        cls.wanted = NewDashboard(
            title='Tom & "Ann" <Shop>', project=cls.project, schemas=["other", "gold"], port=9001
        )
        create_dashboard(cls.wanted)
        cls.folder = cls.wanted.folder
        settings = cls.folder / "settings.toml"
        settings.write_text(
            settings.read_text(encoding="utf-8")
            .replace(
                "[leave_out]",
                '[leave_out]\n"gold.too_large" = "Too large."\n"gold.tpyo" = ""\n"gold.c++ (x" = "Old."',
            )
            .replace('table = ""\ncolumn = ""', 'table = "gold.sales"\ncolumn = "day"')
            .replace(
                "[compare_teams]\n# The same for two teams: a table with one row per team and season.\n"
                'table = ""\nname = ""\nid = ""\nseason = ""\nstatistics = []\nlower_is_better = []',
                '[compare_teams]\ntable = "gold.team_season"\nname = "team_name"\nid = "team_id"\n'
                'season = "season"\nstatistics = []\nlower_is_better = ["errors"]',
            )
            .replace('stability_page = ""', 'stability_page = "finished.html"')
            .replace('only_where = ""', 'only_where = "sold"'),
            encoding="utf-8",
        )
        (cls.project / "finished.html").write_text("<p>Finished</p>", encoding="utf-8")
        cls.first_build = cls.build()

    @classmethod
    def build(cls, *options: str) -> subprocess.CompletedProcess[str]:
        """Run the build the way START_HERE.md says to."""
        module = f"dashboards.{cls.wanted.name}.build_dashboard"
        return subprocess.run(
            [sys.executable, "-m", module, *options],
            cwd=cls.project, capture_output=True, text=True, check=False,
        )  # fmt: skip

    def page(self) -> str:
        return (self.folder / f"{self.wanted.name}_dashboard.html").read_text(encoding="utf-8")

    def data(self) -> dict[str, object]:
        found = re.search(r'id="page-data">(.*?)</script>', self.page(), re.DOTALL)
        assert found is not None
        loaded: dict[str, object] = json.loads(found[1])
        return loaded

    def test_the_build_succeeds_and_describes_every_table(self) -> None:
        self.assertEqual(self.first_build.returncode, 0, self.first_build.stderr)
        saved = json.loads((self.folder / f"{self.wanted.name}_data.json").read_text())
        rows = [(table["table"], table["rows"]) for table in saved["tables"]]
        self.assertEqual(
            rows,
            [
                ("other.first", 1),
                ("gold.nothing_yet", 0),
                ("gold.sales", 5),
                ("gold.team_season", 5),
            ],
        )
        left_out = {table["table"]: (table["rows"], table["reason"]) for table in saved["left_out"]}
        self.assertEqual(
            left_out.keys(), {"gold.too_large", "gold.two words", "gold.saved_query", "gold.c++ (x"}
        )
        self.assertEqual(left_out["gold.c++ (x"], (None, "Old."))
        self.assertEqual(left_out["gold.saved_query"], (None, VIEW_REASON))
        types = {column["name"]: column["type"] for column in saved["tables"][2]["columns"]}
        self.assertEqual((types["big"], types["size"]), ("DOUBLE", "VARCHAR"))
        for name in ("long_id", "hash", "amount"):  # a browser would round them
            self.assertEqual(types[name], "VARCHAR", name)
        self.assertEqual(types["largest"], "BIGINT")
        self.assertEqual((types["span"], types["exact_time"]), ("VARCHAR", "VARCHAR"))
        self.assertIn("other.first: 1 row,", self.first_build.stderr)
        self.assertEqual(saved["latest"], {"label": "Data through", "date": "01/03/2026"})

    def test_the_build_points_out_names_it_cannot_find(self) -> None:
        self.assertIn("does not have: gold.tpyo", self.first_build.stdout)

    def test_the_page_holds_the_finished_page_of_the_extra_tab(self) -> None:
        self.assertIn('id="stability-page">"\\u003cp>Finished\\u003c/p>"</script>', self.page())

    def test_a_file_holds_the_same_rows_as_its_table(self) -> None:
        file = self.folder / f"{self.wanted.name}_parquet" / "gold.sales.parquet"
        with duckdb.connect(
            str(self.project / "data" / "warehouse.duckdb"), read_only=True
        ) as connection:
            both = [
                connection.execute(
                    "SELECT day, big::BIGINT, long_id::BIGINT, hash::UBIGINT, amount::DECIMAL(30, 1), "
                    f"size::VARCHAR, at_time::VARCHAR, {pair} FROM {source}",
                    values,
                ).fetchall()
                for pair, source, values in (
                    ("to_json(pair)::VARCHAR", "gold.sales", []),
                    ("pair", "read_parquet(?)", [str(file)]),
                )
            ]
        self.assertEqual(both[0], both[1])

    def test_the_page_has_no_gap_left_and_escapes_what_it_is_given(self) -> None:
        page = self.page()
        frame = page.replace(script_safe_json(self.data()), "")
        self.assertEqual(GAP.findall(re.sub(r'id="page-data">.*?</script>', "", frame)), [])
        self.assertIn("odd </script> __TITLE__", json.dumps(self.data()))
        self.assertIn("<title>Tom &amp; &quot;Ann&quot; &lt;Shop&gt;</title>", page)

    @unittest.skipIf(NODE is None, "node is not installed")
    def test_the_page_scripts_are_valid_javascript(self) -> None:
        scripts = SCRIPTS.findall(self.page())
        self.assertEqual(len(scripts), 2)
        for script in scripts:
            checked = subprocess.run(
                [str(NODE), "--check", "--input-type=module", "-"],
                input=script, capture_output=True, text=True, check=False,
            )  # fmt: skip
            self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_a_quick_rebuild_shows_a_new_description_and_keeps_it(self) -> None:
        file = self.folder / "column_descriptions.csv"
        text = file.read_text(encoding="utf-8").replace(
            "gold.sales,day,\n", "gold.sales,day,Sold\n"
        )
        file.write_text(text, encoding="utf-8-sig")  # as Excel saves it
        self.assertEqual(self.build("--reuse").returncode, 0)
        self.assertIn('"definition":"Sold"', self.page())
        self.assertEqual(file.read_text(encoding="utf-8-sig"), text)

    def test_a_quick_rebuild_says_when_a_table_waits_for_the_full_build(self) -> None:
        file = self.folder / "settings.toml"
        text = file.read_text(encoding="utf-8")
        try:
            file.write_text(
                text.replace("[leave_out]", '[leave_out]\n"other.first" = ""'), encoding="utf-8"
            )
            built = self.build("--reuse")
        finally:
            file.write_text(text, encoding="utf-8")
        self.assertIn("Run the full build to use the new value of: leave_out\n", built.stdout)

    def in_the_page(self, expression: str) -> Any:
        """The value of a JavaScript ``expression`` once the page's own scripts have started."""
        page = self.folder / f"{self.wanted.name}_dashboard.html"
        ran = subprocess.run(
            [str(NODE), str(PAGE_RUNNER), str(page), expression],
            capture_output=True, text=True, check=False, timeout=20,
        )  # fmt: skip
        self.assertEqual(ran.returncode, 0, ran.stderr)
        return json.loads(ran.stdout)

    @unittest.skipIf(NODE is None, "node is not installed")
    def test_a_query_in_your_own_tab_gives_the_databases_values(self) -> None:
        sql = "SELECT 1.5 AS a, 2 AS a, 9 AS a_2, 4 AS \"A\", DATE '2026-01-02' AS day, [DATE '2026-01-02'] AS days"
        with duckdb.connect() as connection:
            described = connection.execute(f"DESCRIBE {sql}").fetchall()
            types = json.dumps([{"column_name": n, "column_type": k} for n, k, *_ in described])
            asked = self.in_the_page(f"""await (async () => {{
                const table = rows => ({{ toArray: () => rows }}), sent = [];
                const answers = [table({types}), table([{{ a: 1.5, a_3: 2, a_2: 9007199254740993n }}])];
                snapshotTable = async text => {{ sent.push(text); return answers.shift(); }};
                const rows = await askOnce(`{sql}; -- done`);
                const columns = await describedColumns("", async () => table({types}));
                return {{ sql: sent[1], rows, shown: convertedQuery(`{sql}`, columns, castFor) }};
            }})()""")
            found = connection.execute(asked["sql"])
            self.assertEqual(
                [c[0] for c in found.description], ["a", "a_3", "a_2", "A_4", "day", "days"]
            )
            row = found.fetchone()
            self.assertEqual(row, (1.5, 2, 9, 4, "2026-01-02", "[2026-01-02]"))
            self.assertIsInstance(row and row[0], float)  # a browser misreads an exact decimal
            shown = connection.execute(asked["shown"]).fetchone()
            self.assertEqual(shown, (1.5, 2, 9, 4, 1767312000000.0, "[2026-01-02]"))
        self.assertEqual(asked["rows"][0]["a_2"], "9007199254740993")

    @unittest.skipIf(NODE is None, "node is not installed")
    def test_two_teams_are_compared_by_the_databases_values(self) -> None:
        """The page's own queries, answered by DuckDB: names, ranks, a tie, a gap and a lower-is-better."""
        settings = "SETTINGS.compare_teams"
        ask = f"""await (async () => {{
            const sent = [], rows = ROWS;
            snapshotRows = async text => {{ sent.push(text); return rows.shift() ?? []; }};
            await seasonsToCompare({settings});
            await comparedRows({settings}, "2025", comparedStatistics({settings}), "team");
            COMPARED.teams.picked = ["o'neil · a1", "Bears"];
            const card = async () => (await compareCard("teams")).slice(1);
            const found = await card(); COMPARED.teams.picked = ["Nobody"];
            return {{ sent, found, unknown: await card(), players: await compareCard("players"), first: comparedKind }};
        }})()"""
        sent = self.in_the_page(ask.replace("ROWS", "[]"))["sent"][:2]
        with duckdb.connect(str(self.project / "data" / "warehouse.duckdb"), read_only=True) as db:
            answers = [
                db.execute(sql).df().replace(math.nan, None).to_dict("records") for sql in sent
            ]
        self.assertEqual([row["season"] for row in answers[0]], ["2025", "2024"])
        said = self.in_the_page(ask.replace("ROWS", json.dumps(answers)))
        lines = re.findall(r'aria-label="([^"]+)"', said["found"][1])
        self.assertEqual(
            [html.unescape(line).replace("&#39;", "'") for line in lines],
            [
                "points · O'Neil · a1: 10.5 · 83rd percentile",
                "errors · O'Neil · a1: 7 · 38th percentile (lower is better)",
                "points · Bears: 8 · 33rd percentile",
                "errors · Bears: 3 · 63rd percentile (lower is better)",
            ],
        )
        self.assertIn("against 4 teams of 2025", said["found"][1])
        self.assertIn("No team named “Nobody” in 2025", said["unknown"][0])
        self.assertIn("name a table under [compare_players]", said["players"][1])
        self.assertEqual(said["first"], "teams")

    def test_a_comparison_needs_the_column_with_the_names(self) -> None:
        text = (STARTER_FOLDER / "settings.toml").read_text(encoding="utf-8")
        unnamed = text.replace('has none.\ntable = ""', 'has none.\ntable = "gold.x"')
        with self.assertRaisesRegex(SystemExit, "compare_players: name is empty"):
            parse_settings(unnamed)

    @unittest.skipIf(NODE is None, "node is not installed")
    def test_what_the_page_says_and_suggests(self) -> None:
        said = self.in_the_page("""(() => {
            state.fields.group = ["team"];
            const groups = groupKeys(["x", null, "y", null, null], [0, 1, 2, 3]);
            const known = { name: "game_number", type: "INTEGER", role: "numeric", definition: "" };
            const numbers = ["season", "p", "r", "s"].map(name => ({ ...known, name }));
            TABLES.set("gold.t", { table: "gold.t", rows: 1, columns: [known, ...numbers] });
            const charts = () => presetsFor("gold.t").map(preset => preset.chart), before = charts();
            delete CHARTS.corr;
            return {
              note: splitNote(groups), scatter: splitNote(groups, "put in “Other”"), none: splitNote(null),
              rows: [noteRows(1), noteRows(2000)],
              before, after: charts(),
              own: hoverText("game_number", "gold.t") ?? "", calculated: hoverText("game_number", "gold.sales"),
              undescribed: queryDefinition("p", "DOUBLE", ["gold.t"]),
              computed: queryDefinition("z", "DOUBLE", ["gold.t"]),
              leftOut: leftOutNamed('SELECT * FROM gold . "saved_query", gold.too_large_2'),
              roles: ["INTEGER", "INTEGER[]", "DATE[]", "TIMESTAMP"].map(duckRole),
            };
        })()""")
        self.assertEqual(said["note"], " · 2 rows with no team left out")
        self.assertEqual(said["scatter"], " · 2 rows with no team put in “Other”")
        self.assertEqual((said["none"], said["rows"]), ("", ["n = 1 row", "n = 2,000 rows"]))
        self.assertEqual([c for c in said["before"] if c != "corr"], said["after"])
        self.assertIn("corr", said["before"])
        self.assertEqual(said["own"], "")
        self.assertIn("Which game of the season", said["calculated"])
        self.assertEqual(said["undescribed"], "From gold.t: no description yet")
        self.assertEqual(said["computed"], "A column your query computes (DOUBLE).")
        self.assertEqual(said["leftOut"], ["gold.saved_query"])
        self.assertEqual(said["roles"], ["numeric", "category", "category", "date"])

    def test_the_page_holds_every_shared_file_and_its_own(self) -> None:
        page = self.page()
        own = STARTER_FOLDER / "page"
        shared = [f for f in PAGE_FOLDER.rglob("[0-9]*.*") if f.parent.name != "stability"]
        for file in (*shared, *own.rglob("[0-9]*.*")):  # the stability page is a page of its own
            first_line = GAP.sub("", file.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn(first_line, page, file.name)

    def test_the_guide_has_the_exact_commands(self) -> None:
        guide = (self.folder / "START_HERE.md").read_text(encoding="utf-8")
        self.assertIn(f"-m dashboards.{self.wanted.name}.build_dashboard --reuse", guide)
        self.assertNotRegex(guide, "PROJECT_FOLDER|FOLDER_NAME|PYTHON -m")
        folder = next(line for line in guide.splitlines() if line.startswith("cd "))
        self.assertEqual(shlex.split(folder), ["cd", str(self.project)])

    def test_a_mistake_in_the_descriptions_stops_the_build_before_the_export(self) -> None:
        file = self.folder / "column_descriptions.csv"
        data = self.folder / f"{self.wanted.name}_parquet" / "gold.sales.parquet"
        text, made = file.read_bytes(), data.stat().st_mtime_ns
        try:
            file.write_bytes(text.replace(b",", b";"))
            failed = self.build()
        finally:
            file.write_bytes(text)
        self.assertEqual(failed.returncode, 1)
        self.assertIn("column_descriptions.csv must start with", failed.stderr)
        self.assertEqual(data.stat().st_mtime_ns, made)

    def test_a_file_that_cannot_be_used_stops_the_build(self) -> None:
        descriptions, stability = (
            self.folder / "column_descriptions.csv",
            self.project / "finished.html",
        )
        kept = descriptions.read_bytes(), stability.read_bytes()
        try:
            descriptions.write_bytes(kept[0] + "gold.x,y,café\n".encode("latin-1"))
            wrong_encoding = self.build("--reuse")
            descriptions.write_bytes(kept[0])
            stability.unlink()
            missing_page = self.build("--reuse")
        finally:
            descriptions.write_bytes(kept[0])
            stability.write_bytes(kept[1])
        self.assertIn("save it as “CSV UTF-8”", wrong_encoding.stderr)
        self.assertIn("stability_page in settings.toml: there is no file", missing_page.stderr)

    def test_an_existing_dashboard_is_never_overwritten(self) -> None:
        before = (self.folder / "settings.toml").read_bytes()
        with self.assertRaisesRegex(SystemExit, "already exists"):
            create_dashboard(self.wanted)
        self.assertEqual((self.folder / "settings.toml").read_bytes(), before)


class TestStarter(unittest.TestCase):
    def test_a_refused_request_creates_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            project = Path(name)
            for wanted in (
                NewDashboard(title="123", project=project),
                NewDashboard(title="", project=project),
                NewDashboard(title="long " * 50, project=project),
                NewDashboard(title="Shop", project=project / "missing"),
                NewDashboard(title="Shop", project=project, port=80),
                NewDashboard(title="Shop", project=project, schemas=["query"]),
            ):
                with self.subTest(wanted=wanted), self.assertRaises(SystemExit):
                    create_dashboard(wanted)
            self.assertEqual(list(project.iterdir()), [])

    def test_a_name_another_file_has_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            other = Path(name) / "dashboards" / "serve.py"
            other.parent.mkdir()
            other.touch()
            with self.assertRaisesRegex(SystemExit, "already exists"):
                create_dashboard(NewDashboard(title="Serve", project=Path(name)))

    def test_a_copy_that_fails_leaves_nothing_behind(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            wanted = NewDashboard(title="Shop", project=Path(name))
            with (
                patch("dashboards.new_dashboard.filled_guide", side_effect=OSError("disk full")),
                self.assertRaisesRegex(SystemExit, "disk full"),
            ):
                create_dashboard(wanted)
            self.assertEqual(list((Path(name) / "dashboards").iterdir()), [])

    def test_the_examples_in_the_settings_work_once_their_mark_is_removed(self) -> None:
        text = (STARTER_FOLDER / "settings.toml").read_text(encoding="utf-8")
        example = r'(?m)^# (?=("[^"]+" = |\[\[|season = |label = |date = ))'
        used = parse_settings(re.sub(example, "", text))
        self.assertEqual(list(used.leave_out), ["bronze.raw_events"])
        self.assertEqual(used.table_notes, {"gold.games": "One row per game."})
        self.assertEqual(list(used.team_colors), ["Boston Celtics"])
        self.assertEqual(
            [(note.season, note.date) for note in used.season_notes], [(2020, "2020-03-11")]
        )

    def test_a_mistake_in_the_settings_is_named(self) -> None:
        text = (STARTER_FOLDER / "settings.toml").read_text(encoding="utf-8")
        parse_settings(text)
        for wrong, message in (
            (text.replace('"parchment"', '"pink"'), "theme"),
            (text.replace("text_size", "txt_size"), "txt_size: is not a setting here"),
            (f'{text}[[season_notes]]\nseason = 1\nlabel = ""\ndate = "2020-13-45"', "a real date"),
            (f'{text}[[season_notes]]\nseason = 1\nlabel = ""\ndate = "20200311"', "a real date"),
            (text.replace("[team_colors]", '[team_colors]\nBOS = ["red", "blue"]'), "#1d428a"),
            (text.replace('title = "My Dashboard"', 'title = "My Dashboard'), "quotation mark"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(SystemExit, message):
                parse_settings(wrong)

    def test_the_settings_list_the_pages_own_themes(self) -> None:
        script = (PAGE_FOLDER / "scripts" / "00_theme_and_fonts.js").read_text(encoding="utf-8")
        named = re.findall(r'^    "([a-z-]+)": \["[^"]+", "(?:light|dark)"', script, re.MULTILINE)
        self.assertEqual({*named, "system", "light", "dark"}, set(get_args(ThemeName)))
        notes = (STARTER_FOLDER / "settings.toml").read_text(encoding="utf-8")
        for theme in get_args(ThemeName):
            self.assertRegex(notes, rf"[ :]{theme}\b")

    def test_the_example_tab_can_be_copied_by_changing_only_its_label(self) -> None:
        text = (STARTER_FOLDER / "page" / "scripts" / "34_my_section.js").read_text(
            encoding="utf-8"
        )
        copied = text.split("COPY FROM HERE\n")[1].split("// ↑↑↑ COPY TO HERE")[0]
        self.assertTrue(copied.startswith('addTab("My section", async panel => {'))
        self.assertIn("mountChart(panel, {", copied)
        # Nothing in a copy may be shared with the example: no fixed id, key or setting.
        self.assertNotRegex(copied, r"\bid=|getElementById|\$\(\"|\bcached\(|show_my_section")

    def test_a_description_is_never_cut_short_or_replaced(self) -> None:
        start = "table,column,description\n"
        kept = parse_descriptions(f'{start}a.b,c,"One, two"\n,,\na.b,d\n')
        self.assertEqual(kept, {("a.b", "c"): "One, two", ("a.b", "d"): ""})
        for wrong, message in (
            ("a.b,,The club\n", "line 2.*missing"),
            (",c,The club\n", "line 2.*missing"),
            ('a.b,c,ok\na.b,d,"The club\na.b,e,x\n', "line 3.*does not end"),
            ('a.b,c,"The club\na.b,d,"x"\n', "line 2.*does not end"),
            ("a.b,c,One, two\n", "line 2.*quotation marks"),
            ("a.b,c,One\na.b,c,\n", "line 3.*twice"),
        ):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(SystemExit, message):
                parse_descriptions(start + wrong)

    def test_the_old_files_stay_when_an_export_fails(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            target = Path(name) / "files"
            target.mkdir()
            (target / "old").touch()
            with self.assertRaises(RuntimeError), staged_folder(target) as folder:
                (folder / "new").touch()
                raise RuntimeError
            self.assertEqual([path.name for path in Path(name).rglob("*")], ["files", "old"])

    def test_the_database_is_only_read_and_a_short_file_is_noticed(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            warehouse = Path(name) / "data" / "warehouse.duckdb"
            with self.assertRaisesRegex(SystemExit, "no database"):
                open_warehouse(warehouse)
            make_warehouse(warehouse)
            with open_warehouse(warehouse) as connection:
                with self.assertRaises(duckdb.InvalidInputException):
                    connection.execute("CREATE TABLE gold.new (x INTEGER)")
                with (
                    patch("dashboards.starter.export_tables.count_rows", side_effect=[5, 4]),
                    self.assertRaisesRegex(RuntimeError, "5 rows"),
                ):
                    export_table(connection, "gold.sales", Path(name))

    def test_column_types(self) -> None:
        for given, file_type, role in (
            ("HUGEINT", "DOUBLE", "numeric"), ("DECIMAL(9,2)", "DECIMAL(9,2)", "numeric"),
            ("TIMESTAMP WITH TIME ZONE", "TIMESTAMP WITH TIME ZONE", "date"),
            ("TIME", "VARCHAR", "category"), ("BIT", "VARCHAR", "category"),
            ("TIMESTAMP_NS", "TIMESTAMP_NS", "date"), ("INTEGER[]", "VARCHAR", "category"),
            ("BOOLEAN", "BOOLEAN", "category"),
        ):  # fmt: skip
            self.assertEqual(
                (export_type(given), column_role(export_type(given))), (file_type, role)
            )

    def test_the_starter_settings_are_valid_toml_with_the_lines_the_script_fills(self) -> None:
        settings = tomllib.loads((STARTER_FOLDER / "settings.toml").read_text(encoding="utf-8"))
        self.assertLessEqual({"title", "warehouse", "schemas", "port"}, settings.keys())


class TestServe(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        (self.folder / PARQUET_FOLDER).mkdir()
        (self.folder / PARQUET_FOLDER / "file.bin").write_bytes(b"0123456789")
        server = ThreadingHTTPServer((THIS_COMPUTER, 0), page_handler(self.folder))
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.address = f"http://127.0.0.1:{server.server_port}"

    def test_the_page_and_its_data_file_can_be_opened(self) -> None:
        for name in (PAGE_NAME, SNAPSHOT_FILE.name):
            (self.folder / name).write_text("shown", encoding="utf-8")
            self.assertEqual(self.ask(f"/{name}"), (200, b"shown"))

    def ask(self, path: str, **options: object) -> tuple[int, bytes]:
        request = urllib.request.Request(self.address + path, **options)  # type: ignore[arg-type]
        try:
            with urllib.request.urlopen(request, timeout=5) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, b""

    def test_a_piece_of_a_file(self) -> None:
        file = f"/{PARQUET_FOLDER}/file.bin"
        self.assertEqual(self.ask(file), (200, b"0123456789"))
        self.assertEqual(self.ask(file, headers={"Range": "bytes=2-4"}), (206, b"234"))
        self.assertEqual(self.ask(file, headers={"Range": "bytes=-3"}), (206, b"789"))
        self.assertEqual(self.ask(file, headers={"Range": "bytes=50-"})[0], 416)

    def test_only_the_page_and_its_data_can_be_opened(self) -> None:
        write_state_value(self.folder / "dashboard_state", "saved-queries", [])
        (self.folder / "settings.toml").touch()
        (self.folder / "column_descriptions.csv").touch()
        for path in (
            "/dashboard_state/dashboard_state.json",
            f"/{PARQUET_FOLDER}/../dashboard_state/dashboard_state.json",
            f"/{PARQUET_FOLDER}/%2e%2e/settings.toml",
            "/settings.toml",
            "/column_descriptions.csv",
            f"/{PARQUET_FOLDER.upper()}/file.bin",
            "/.",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.ask(path)[0], 404)
                self.assertEqual(self.ask(path, headers={"Range": "bytes=0-1"})[0], 404)
                self.assertEqual(self.ask(path, method="HEAD")[0], 404)

    def test_only_this_computer_can_open_it_and_the_bare_address_shows_the_page(self) -> None:
        self.assertEqual(THIS_COMPUTER, "127.0.0.1")
        (self.folder / PAGE_NAME).write_text("the page", encoding="utf-8")
        self.assertEqual(self.ask("/"), (200, b"the page"))

    def test_starting_it_shows_only_its_own_folder(self) -> None:
        (self.folder / PAGE_NAME).touch()
        with (
            patch.object(serve, "DASHBOARD_FOLDER", self.folder),
            patch.object(serve, "ThreadingHTTPServer") as server,
        ):
            self.assertEqual(serve.main(), 0)
        (address, _), handler = server.call_args.args
        self.assertEqual((address, handler.keywords["directory"]), ("127.0.0.1", str(self.folder)))

    def test_saved_choices_are_kept_and_other_sites_are_refused(self) -> None:
        body = json.dumps([{"name": "é"}]).encode()
        self.assertEqual(self.ask("/__state__/saved-queries", data=body, method="PUT")[0], 200)
        self.assertTrue((self.folder / "dashboard_state" / "dashboard_state.json").exists())
        kept = json.loads(self.ask("/__state__")[1])
        self.assertEqual(kept["values"], {"saved-queries": [{"name": "é"}]})
        elsewhere = {"Origin": "http://example.com"}
        for path, options in (
            ("/__state__", {}),
            ("/__state__/saved-queries", {"data": body, "method": "PUT"}),
        ):
            self.assertEqual(self.ask(path, headers=elsewhere, **options)[0], 403)
        self.assertEqual(self.ask("/__state__/other", data=body, method="PUT")[0], 404)


class TestListsOfNumbers(unittest.TestCase):
    def test_a_decimal_list_is_exported_as_text(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE TABLE t AS SELECT [1.25, 2.5]::DECIMAL(10, 2)[] AS prices")
        types = file_types(connection, "t", {"prices": "DECIMAL(10,2)[]"})
        self.assertEqual(types, {"prices": "VARCHAR"})


if __name__ == "__main__":
    unittest.main()
