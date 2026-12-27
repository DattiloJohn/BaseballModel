"""Tests for dashboards/build_baseball_analysis_dashboard.py: the snapshot's columns and files."""

from __future__ import annotations

import contextlib
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import duckdb

from dashboards import baseball_analysis_definitions as definitions
from dashboards import build_baseball_analysis_dashboard as analysis
from dashboards.page_builder import DASHBOARD_DIRECTORY, DashboardData
from src.mlb import fetch_schedule_info


def contrast(one: str, other: str) -> float:
    """How well two colors can be told apart (WCAG): 1 is not at all, and text needs 4.5."""

    def brightness(color: str) -> float:
        digits = color[1:] if len(color) == 7 else "".join(2 * digit for digit in color[1:])
        parts = [int(digits[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        linear = [p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    low, high = sorted((brightness(one), brightness(other)))
    return (high + 0.05) / (low + 0.05)


def theme_colors(template: str) -> list[tuple[str, ...]]:
    """Every theme's surface, wash, link color, text on it, and the number and red text colors."""
    rows = re.findall(r'^    "[a-z-]+": \[("[^"]+", "(?:light|dark)", .*)\],$', template, re.M)
    numbers, texts = (
        dict(zip(("light", "dark"), re.findall(rf'"--{name}": "(#\w+)"', template), strict=True))
        for name in ("sql-number", "red-text")
    )
    themes = []
    for row in rows:
        name, mode, surface, wash, *_, accent, on_accent, _ = re.findall(r'"([^"]+)"', row)
        number = "#4f3fb8" if name == "Parchment" else numbers[mode]
        themes.append((surface, wash, accent, on_accent, number, texts[mode]))
    names = ("surface", "wash", "accent", "on-accent", "sql-number", "red-text")
    plain = [re.findall(rf"^ +(?:.*; )?--{name}: (#\w+);", template, re.M)[:3] for name in names]
    return themes + list(zip(*plain, strict=True))


def run_functions(names: str, script: str) -> Any:
    """What a script prints, run in Node with the named functions of the page."""
    template = analysis.template()
    code = []
    for name in names.split():
        found = re.search(
            rf"^(?:(?:async )?function {name}\([^\n]*(?:(?<=}})$|\n.*?\n}}$)|const {name} = [^\n]*;$)",
            template,
            re.M | re.S,
        )
        if found is None:
            raise AssertionError(f"the page has no {name}")
        code.append(found[0])
    result = subprocess.run(
        ["node", "--input-type=module", "-e", "\n".join([*code, script])],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


PANEL_STUBS = """
const shown = { controls: "", body: "" }, saved = {}, cardChoice = { ppOptions: saved };
const esc = String, isNum = Number.isFinite, fixed = v => String(v), plusMinus = fixed, notes = () => "";
const token = () => "", axis = () => ({}), chartOptions = () => ({}), panelChart = () => {}, flightCharts = () => {};
const groupBy = (rows, keyOf) => rows.reduce((m, r) => m.set(keyOf(r), [...(m.get(keyOf(r)) || []), r]), new Map());
const PITCH_COLORS = {}, PLATE = { commit: 23 }, TABLES = new Map(), panelHolder = (_, title) => title;
const flightPath = () => [{ y: 0, x: 0, z: 0 }], meanShape = () => ({});
const dataTable = (head, rows) => JSON.stringify(rows);
const setControls = (_, html) => { shown.controls = html; }, setBody = (_, html) => { shown.body = html; return true; };
const picked = name => shown.controls.match(new RegExp(`${name}"[^]*?value="(\\\\w+)" selected`))[1];
"""
"""What the panels of the player and games cards need from the rest of the page."""


class TestCardPanels(unittest.TestCase):
    def test_the_velocity_curve_ignores_a_pitch_this_pitcher_never_starts_with(self) -> None:
        script = """
          const pitch = (game_pk, inning, pitch_type) => ({ game_pk, inning, pitch_type, velo: 95 });
          // a cutter thrown only in relief (a game he enters in the 7th) is no choice either
          const rows = [pitch(1, 1, "FF"), pitch(1, 1, "FF"), pitch(1, 1, "SI"), pitch(2, 7, "FC")];
          const needPitches = async () => rows;
          saved["fatigue.type"] = "FC";
          await drawFatigue({ name: "A", season: 2025 });
          const fallback = picked("fatigue.type"), title = shown.body.includes("FF speed by pitch count");
          saved["fatigue.type"] = "SI";
          await drawFatigue({ name: "A", season: 2025 });
          console.log(JSON.stringify([fallback, title, picked("fatigue.type"), shown.controls.includes("FC")]));
        """
        names = "ppOption optionField drawFatigue"
        self.assertEqual(run_functions(names, PANEL_STUBS + script), ["FF", True, "SI", False])

    def test_the_tunnel_controls_name_the_pitches_drawn(self) -> None:
        script = """
          const throws = (type, n) => Array.from({ length: n }, () => ({ pitch_type: type, pitch_name: type, vy0: 1 }));
          const needPitches = async () => [...throws("FF", 50), ...throws("SL", 40), ...throws("CH", 30)];
          saved["tunnel.a"] = "SL";
          await drawTunnels({ name: "A", season: 2025 });
          console.log(JSON.stringify([picked("tunnel.a"), picked("tunnel.b"), shown.body.includes("SL and FF are")]));
        """
        names = "ppOption optionField drawTunnels"
        self.assertEqual(run_functions(names, PANEL_STUBS + script), ["SL", "FF", True])

    def test_the_card_image_keeps_a_splits_heading(self) -> None:
        script = """
          const HAND_WORDS = { L: "left-handed" }, spec = () => ({ opponents: "pitchers" });
          const heading = splitHeading("Juan Soto", 2025, "L");
          const title = html => ({ textContent: html.replace(/<[^>]*>/g, ""), children: [], dataset: {},
            classList: { contains: c => c === "pc-title" }, hasAttribute: a => html.split(">")[0].includes(a) });
          let compare = false, nodes = [
            title('<div class="pc-title">Juan Soto · 2025 percentile rankings</div>'), title(heading)];
          const $ = id => id === "pc-player" ? { value: "Juan Soto" }
            : { classList: { contains: () => compare }, querySelectorAll: () => nodes };
          const alone = cardShape().map(i => i.text);
          compare = true;
          console.log(JSON.stringify([alone, cardShape().map(i => i.text)]));
        """
        kept = ["Juan Soto · 2025 vs left-handed pitchers"]
        self.assertEqual(
            run_functions("splitHeading cardShape", "const esc = String;" + script), [kept, kept]
        )

    def test_the_card_image_names_the_hand_two_players_share(self) -> None:
        script = """
          const HAND_WORDS = { L: "left-handed" }, COMPARE_BANDS = { L: ["L"] }, role = "batter";
          const kind = { opponents: "pitchers", splitNotes: [], overallNotes: [] }, spec = () => kind;
          const stores = { batter: { splits: {} } }, cardColumns = {}, esc = String;
          const extrasShown = () => [], ownStats = () => [], usageNotes = () => [], cardKey = () => "";
          const compareColumn = () => "", drawAs = () => false, poolChoice = () => "card";
          const node = (html, open) => ({ textContent: html, children: [],
            dataset: { against: open.match(/data-against="([^"]*)"/)?.[1] },
            classList: { contains: c => c === "pc-title" }, hasAttribute: a => open.includes(a) });
          const body = { innerHTML: "", classList: { contains: () => true }, querySelectorAll: () =>
            [...body.innerHTML.matchAll(/<div class="pc-title([^>]*)>([^<]*)</g)].map(m => node(m[2], m[1])),
            querySelector: () => body.querySelectorAll().find(n => n.dataset.against !== undefined) };
          const values = { "pc-player": "Juan Soto", "pc-season": "2025" };
          const $ = id => id in values ? { value: values[id] } : body;
          const shape = view => {
            renderSideBySide("2025 percentile rankings", [], view, false);
            return [cardSubtitle(""), ...cardShape().map(i => i.text)];  // no title of its own: it would move the rows
          };
          console.log(JSON.stringify([shape("L"), shape("all")]));
        """
        self.assertEqual(
            run_functions("renderSideBySide cardShape cardSubtitle", script),
            [["2025 percentile rankings vs left-handed pitchers"], ["2025 percentile rankings"]],
        )

    def test_a_suffix_does_not_stand_for_a_last_name(self) -> None:
        names = [
            "Vladimir Guerrero Jr.",
            "Juan Soto",
            "Michael Harris II",
            "Ronald Acuña Jr.",
            "Ichiro",
        ]
        script = f"console.log(JSON.stringify({json.dumps(names)}.map(lastName)));"
        expected = ["Guerrero Jr.", "Soto", "Harris II", "Acuña Jr.", "Ichiro"]
        self.assertEqual(run_functions("lastName", script), expected)

    def test_extra_innings_follow_the_scheduled_length(self) -> None:
        script = """
          const game = (game_pk, scheduled_innings) => ({ game_pk, season: 2021, home_id: 1, away_id: 2,
            home_score: 2, away_score: 1, scheduled_innings });
          const gtData = { games: [game(1, 7), game(2, 9), game(3, 9), game(4, 7), game(5, null)] };
          const lengths = [[1, 8], [2, 9], [3, 10], [4, 7]].map(([game_pk, innings]) => ({ game_pk, innings }));
          const cached = async key => key.startsWith("innings") ? lengths : [];
          const decided = () => true, won = (g, t) => t === g.home_id;
          const scored = () => 2, allowed = () => 1, teamCode = String;
          await drawLuck({ season: 2021, team: 1, live: () => true });
          console.log(JSON.stringify(JSON.parse(shown.body).map(row => row.at(-1)).sort()));
        """
        self.assertEqual(run_functions("drawLuck", PANEL_STUBS + script), ["0-2", "2-0"])


class TestPageFacts(unittest.TestCase):
    def test_allowlist_and_divisions_reach_the_manifest(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA meta")
        connection.execute("CREATE TABLE meta.feature_columns (column_name VARCHAR)")
        connection.execute("INSERT INTO meta.feature_columns VALUES ('home_elo'), ('away_elo')")
        with mock.patch.object(analysis, "statcast_codes", return_value={"137": "SF"}):
            facts = analysis.page_facts(connection)
        self.assertEqual(facts["statcast_codes"], {"137": "SF"})
        self.assertEqual(facts["pre_game_columns"], ["away_elo", "home_elo"])
        self.assertEqual(len(facts["divisions"]), 30)
        self.assertEqual(facts["divisions"]["147"], "AL East")
        json.dumps(facts)

    def test_statcast_codes_come_from_the_pitches(self) -> None:
        connection = self.games_and_pitches([(1, "SF", "NYM")])
        self.assertEqual(analysis.statcast_codes(connection), {"121": "NYM", "137": "SF"})

    def test_a_team_with_two_statcast_codes_stops_the_build(self) -> None:
        connection = self.games_and_pitches([(1, "SF", "NYM"), (2, "SFG", "NYM")])
        with self.assertRaises(RuntimeError):
            analysis.statcast_codes(connection)

    @staticmethod
    def games_and_pitches(games: list[tuple[int, str, str]]) -> duckdb.DuckDBPyConnection:
        """Giants (137) at home to the Mets (121) in each game, with the given pitch codes."""
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        connection.execute(
            "CREATE TABLE silver.games (game_pk BIGINT, home_team_id BIGINT, away_team_id BIGINT)"
        )
        connection.execute(
            "CREATE TABLE silver.pitches (game_pk BIGINT, home_team VARCHAR, away_team VARCHAR)"
        )
        for game_pk, home, away in games:
            connection.execute("INSERT INTO silver.games VALUES (?, 137, 121)", [game_pk])
            connection.execute("INSERT INTO silver.pitches VALUES (?, ?, ?)", [game_pk, home, away])
        return connection

    def test_an_empty_allowlist_stops_the_build(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA meta")
        connection.execute("CREATE TABLE meta.feature_columns (column_name VARCHAR)")
        with self.assertRaises(RuntimeError):
            analysis.page_facts(connection)


class TestGamesThrough(unittest.TestCase):
    def test_the_latest_game_date_is_shown_and_an_empty_table_stops_the_build(self) -> None:
        with duckdb.connect() as connection:
            connection.execute(
                "CREATE SCHEMA silver; CREATE TABLE silver.games (game_date TIMESTAMP)"
            )
            with self.assertRaisesRegex(RuntimeError, "holds no game"):
                analysis.games_through(connection)
            connection.execute(
                "INSERT INTO silver.games VALUES ('2026-09-27 15:10'), ('2026-09-26 22:05')"
            )
            self.assertEqual(analysis.games_through(connection), "09/27/2026")


class TestStabilityTab(unittest.TestCase):
    NASTY_PAGE = "<!-- x --><script>const DATA = __DATA__; </script><p>é</p>"

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.stability = root / "stability.html"

    def test_a_page_with_script_tags_survives_inside_a_script_element(self) -> None:
        self.stability.write_text(self.NASTY_PAGE, encoding="utf-8")
        embedded = analysis.stability_json(self.stability)
        self.assertNotIn("<", embedded)
        self.assertEqual(json.loads(embedded), self.NASTY_PAGE)

    def test_the_data_and_the_stability_page_each_stay_whole(self) -> None:
        self.stability.write_text(self.NASTY_PAGE, encoding="utf-8")
        page = analysis.page_html({"n": "</script>"}, analysis.stability_json(self.stability))
        texts = [
            page.split(f'<script type="application/json" id="{name}">')[1].split("</script>")[0]
            for name in ("page-data", "stability-page")
        ]
        self.assertEqual(
            [json.loads(text) for text in texts], [{"n": "</script>"}, self.NASTY_PAGE]
        )

    def test_a_missing_stability_page_is_reported_by_name(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "build_stat_stability_dashboard"):
            analysis.stability_json(self.stability)

    def test_a_missing_stability_page_stops_the_build_before_the_snapshot_is_exported(self) -> None:
        with (
            mock.patch.object(analysis, "stability_json", side_effect=FileNotFoundError("missing")),
            mock.patch.object(analysis, "compute_or_reuse") as compute,
            mock.patch("sys.argv", ["build"]),
            self.assertRaises(FileNotFoundError),
        ):
            analysis.main()
        compute.assert_not_called()

    def test_every_tab_button_has_its_panel(self) -> None:
        template = analysis.template()
        names = re.findall(r'data-tab="([a-z-]+)"', template)
        self.assertGreaterEqual(len(names), 2)
        self.assertEqual(len(names), len(set(names)))
        for name in names:
            self.assertEqual(template.count(f'id="{name}-panel"'), 1, name)
            self.assertEqual(template.count(f'id="tab-{name}"'), 1, name)
            self.assertIn(f'aria-controls="{name}-panel"', template)

    def test_the_spray_fence_reads_columns_the_schedule_table_has(self) -> None:
        template = analysis.template()
        used = set(re.findall(r"s\.([a-z_]+_ft)\b", template))
        self.assertEqual(len(used), 5)
        self.assertLessEqual(used, set(fetch_schedule_info.COLUMNS))

    def test_the_percentile_card_is_on_its_own_tab(self) -> None:
        template = analysis.template()
        card_panel = template.index('id="card-panel"')
        self.assertLess(card_panel, template.index('id="player-card"'))
        self.assertLess(template.index('id="player-card"'), template.index('id="stability-panel"'))

    def test_the_games_are_on_their_own_tab_beside_the_explorer(self) -> None:
        template = analysis.template()
        tabs = [template.index(f'id="tab-{name}"') for name in ("explorer", "games", "data")]
        self.assertEqual(tabs, sorted(tabs))
        self.assertLess(template.index('id="games-panel"'), template.index('id="games-card"'))
        self.assertLess(template.index('id="games-card"'), template.index('id="card-panel"'))

    def test_the_query_and_table_structure_are_on_the_data_tab(self) -> None:
        template = analysis.template()
        data_panel = template[template.index('id="data-panel"') : template.index('id="card-panel"')]
        for marker in ('id="query-card"', 'id="structure-card"'):
            self.assertIn(marker, data_panel)
        self.assertNotIn('id="chart-card"', data_panel)
        self.assertNotIn("Out or error", template)
        self.assertIn('"Out/Error"', template)

    def test_parchment_dark_is_the_default_theme_and_the_others_are_still_offered(self) -> None:
        template = analysis.template()
        self.assertIn('"parchment": ["Parchment", "light"', template)
        self.assertIn('data-first-theme="parchment-dark"', template)
        self.assertIn('"ember": ["Ember", "dark"', template)

    def test_parchment_dark_follows_parchment_in_settings_and_is_readable(self) -> None:
        template = analysis.template()
        row = re.search(r'^    "parchment-dark": (\[.*\]),$', template, re.MULTILINE)
        assert row is not None
        name, mode, surface, wash, _rule, _grid, ink, ink_2, muted, accent, on_accent, ref = (
            json.loads(row.group(1))
        )
        self.assertEqual((name, mode), ("Parchment dark", "dark"))
        self.assertLess(
            template.index('"parchment": ["Parchment"'), template.index('"parchment-dark": [')
        )
        self.assertLess(template.index('"parchment-dark": ['), template.index('"ember": ["Ember"'))
        self.assertIn(
            ':root[data-theme^="parchment"] .masthead {', template
        )  # the layout is shared

        def luminance(color: str) -> float:
            channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
            linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
            return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

        def contrast(first: str, second: str) -> float:
            high, low = sorted((luminance(first), luminance(second)), reverse=True)
            return (high + 0.05) / (low + 0.05)

        for ground in (surface, wash):
            for text_color, floor in ((ink, 7), (ink_2, 7), (muted, 4.5), (accent, 4.5)):
                self.assertGreaterEqual(contrast(text_color, ground), floor, (text_color, ground))
        self.assertGreaterEqual(contrast(on_accent, accent), 4.5)
        self.assertGreaterEqual(contrast(ref, surface), 4.5)

    def test_the_saved_ember_theme_matches_the_template(self) -> None:
        template = analysis.template()
        saved_path = DASHBOARD_DIRECTORY / "themes" / "ember.json"
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        row = re.search(r'^    "ember": (\[.*\]),$', template, re.MULTILINE)
        assert row is not None
        colors = list(saved["colors"].values())
        self.assertEqual(json.loads(row.group(1)), [saved["name"], saved["mode"], *colors])
        for line in saved["css"]:
            self.assertIn(line, template)

    def test_a_lone_chart_series_is_orange_only_in_ember(self) -> None:
        template = analysis.template()
        self.assertIn("--single: var(--s1);", template)
        self.assertIn(':root[data-theme="ember"] { --single: #ee6c14; }', template)
        self.assertIn('token(count === 1 ? "--single"', template)

    def test_charts_fit_the_screen_and_no_chart_keeps_a_tall_height(self) -> None:
        template = analysis.template()
        self.assertIn(
            ".chart-box { position: relative; height: min(460px, var(--chart-fit));", template
        )
        reset = 'surface.canvas.parentElement.style.height = "";'
        self.assertIn(reset, template[template.index("function showSurface(kind)") :][:200])
        self.assertNotIn("surface.box.style.height", template)

    def test_the_stability_frame_is_as_wide_as_the_other_tabs(self) -> None:
        template = analysis.template()
        self.assertIn(
            'Object.assign(page.style, { maxWidth: "none", paddingInline: "0" });', template
        )

    def test_a_hosted_page_asks_its_server_and_a_local_copy_asks_ollama(self) -> None:
        template = analysis.template()
        self.assertIn('const CLOUD = !["", "localhost", "127.0.0.1", "[::1]"]', template)
        self.assertIn(
            'if (CLOUD) return requestJson("/api/ask", { model, messages, temperature }', template
        )
        worker = (DASHBOARD_DIRECTORY / "hosted" / "worker.js").read_text(encoding="utf-8")
        self.assertIn('const ASK_PATH = "/api/ask";', worker)

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_a_script_is_split_at_semicolons_outside_strings_names_and_comments(self) -> None:
        template = analysis.template()
        start = template.index("const SQL_PIECES =")
        code = template[start : template.index("/** What Run runs", start)]
        cases = {
            "SELECT 1": ["SELECT 1"],
            "SELECT 1;\nSELECT 2;": ["SELECT 1", "SELECT 2"],
            "SELECT ';' AS s; SELECT \"a;b\" FROM t": ["SELECT ';' AS s", 'SELECT "a;b" FROM t'],
            "-- one; two\nSELECT 1 /* ; */; -- done": ["-- one; two\nSELECT 1 /* ; */"],
            "SELECT $$;$$ AS d; SELECT 6-2, 8/4": ["SELECT $$;$$ AS d", "SELECT 6-2, 8/4"],
            "SELECT 'it''s; fine'": ["SELECT 'it''s; fine'"],
            "  ; -- only a comment\n;": [],
        }
        script = (
            f"{code}\nconsole.log(JSON.stringify({json.dumps(list(cases))}.map(splitStatements)))"
        )
        result = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), list(cases.values()))

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_two_columns_of_one_name_keep_their_own_values(self) -> None:
        template = analysis.template()
        start = template.index("function duckRole(")
        run = template.index("async function runStatement(")
        code = (
            template[start : template.index("/** The result's columns", start)]
            + template[run : template.index("\n}", run) + 2]
        )
        sql = "SELECT 1.5 AS a, 2 AS a, 3 AS a_2, 4 AS \"A\", DATE '2026-01-02' AS day"
        names = ["a", "a_3", "a_2", "A_4", "day"]
        with duckdb.connect() as connection:
            types = connection.execute(f"DESCRIBE {sql}").fetchall()
            described = json.dumps([{"column_name": n, "column_type": k} for n, k, *_ in types])
            script = f"""{code}
const q = name => `"${{name.replace(/"/g, '""')}}"`, keptRows = () => 10, sent = [];
const reader = {{ open() {{}}, schema: {{}}, async *[Symbol.asyncIterator]() {{}} }};
const described = {{ toArray: () => {described} }};
const conn = {{ query: async () => described, send: async sql => {{ sent.push(sql); return reader; }} }};
const {{ chartSql }} = await runStatement(conn, {{ check() {{}} }}, {json.dumps(sql)});
console.log(JSON.stringify([sent[0], chartSql]));"""
            result = subprocess.run(
                ["node", "--input-type=module", "-e", script],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            shown, charted = json.loads(result.stdout)
            table = connection.execute(shown)
            self.assertEqual([c[0] for c in table.description], names)
            self.assertEqual((table.fetchone() or ())[:4], (1.5, 2, 3, 4))
            chart = connection.execute(charted)
            self.assertEqual([c[0] for c in chart.description], names)
            self.assertEqual((chart.fetchone() or ())[:4], (1.5, 2, 3, 4))

    def test_links_buttons_and_sql_numbers_are_readable_in_every_theme(self) -> None:
        themes = theme_colors(analysis.template())
        self.assertEqual(len(themes), 21)
        for surface, wash, accent, on_accent, *sql in themes:
            with self.subTest(accent=accent, wash=wash):
                for other in (surface, wash, on_accent):
                    self.assertGreaterEqual(contrast(accent, other), 4.5)
                self.assertGreaterEqual(min(contrast(color, wash) for color in sql), 4.5)

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_long_ids_stay_exact_and_notes_count_the_rows_left_out(self) -> None:
        script = """
const MAX_GROUPS = 8, state = { fields: { group: ["team"] } }, splitLabel = () => "team";
const compareKeys = (a, b) => String(a).localeCompare(String(b));
const normalise = value => (typeof value === "bigint" ? Number(value) : value);
const isZoned = () => false;
const schema = { fields: [{ name: "id" }, { name: "small" }] };
const batch = { getChildAt: i => [[9007199254740993n, null], [5n, 6n]][i] };
const columns = resultColumns(schema, [batch], [["id", "BIGINT"], ["small", "BIGINT"]]);
const groups = groupKeys(["A", null, "B"], [0, 1, 2]);
console.log(JSON.stringify([
  columns.map(c => [c.role, c.values]), splitNote(groups), splitNote(groups, "put in “Other”"),
  noteRows(1), noteRows(2000), duckRole("INTEGER[]"),
]));
"""
        names = "duckRole resultColumns splitNote groupKeys noteRows counted"
        expected = [
            [["category", ["9007199254740993", None]], ["numeric", [5, 6]]],
            " · 1 row with no team left out",
            " · 1 row with no team put in “Other”",
            "n = 1 row",
            "n = 2,000 rows",
            "category",
        ]
        self.assertEqual(run_functions(names, script), expected)

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_copied_cells_cannot_run_as_formulas(self) -> None:
        script = """
const values = ["=1+1", "@name", "-5", "-a", -5, 0.1 + 0.2, NaN, "plain"];
console.log(JSON.stringify(values.map(csvValue)));"""
        expected = ["'=1+1", "'@name", "-5", "'-a", "-5", "0.3", "", "plain"]
        self.assertEqual(run_functions("csvValue", script), expected)

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_a_repeated_predictor_has_no_inverse_at_any_size(self) -> None:
        script = """
const twice = scale => [[2, 6, 12], [6, 28, 56], [12, 56, 112]].map(r => r.map(v => v * scale));
console.log(JSON.stringify([1, 1e6].map(s => invertMatrix(twice(s)))
  .concat([invertMatrix([[2, 0], [0, 4]]), pText(NaN)])));"""
        expected = [None, None, [[0.5, 0], [0, 0.25]], "–"]
        self.assertEqual(run_functions("invertMatrix pText", script), expected)

    def test_a_play_that_is_only_a_runners_is_not_a_plate_appearance(self) -> None:
        template = analysis.template()
        start = template.index("const PLAY_EVENT = `") + len("const PLAY_EVENT = `")
        expression = template[start : template.index("`", start)]
        kept = ["single", "strikeout_double_play", "sac_bunt", "field_error"]
        dropped = ["caught_stealing_2b", "pickoff_1b", "stolen_base_2b", "wild_pitch", "other_out"]
        rows = duckdb.connect().execute(
            f"SELECT {expression} FROM (SELECT unnest(?) AS event_type) AS p", [kept + dropped]
        )
        self.assertEqual([row[0] for row in rows.fetchall()], kept + [None] * len(dropped))

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_a_player_name_links_to_a_card_only_in_a_season_that_has_cards(self) -> None:
        template = analysis.template()
        start = template.index("const FIRST_PITCH_SEASON")
        code = template[start : template.index("\n\n", start)]
        script = (
            "const esc = String, personName = String;\n"
            f"{code}\nconsole.log(JSON.stringify([2015, 2016].map("
            'season => playerButton(7, season, "hitters", "Ray"))))'
        )
        result = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        before, since = json.loads(result.stdout)
        self.assertEqual(before, "Ray")
        self.assertIn('data-player="hitters|2016|7"', since)

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_the_shape_chart_layouts_fill_their_space_without_overlap(self) -> None:
        template = analysis.template()
        start = template.index("// layout:begin")
        code = template[start : template.index("// layout:end", start)]
        script = (
            "const finite = v => typeof v === 'number' && Number.isFinite(v);\n"
            f"{code}\n"
            "const values = [6, 6, 4, 3, 2, 2, 1];\n"
            "const radii = [30, 24, 20, 20, 12, 9, 9];\n"
            "const sankey = layoutSankey([[5, 3], [3, 5]], [{column: 0, from: 0, to: 0, value: 3},"
            " {column: 0, from: 0, to: 1, value: 2}, {column: 0, from: 1, to: 1, value: 3}], 400, 200);\n"
            "console.log(JSON.stringify({"
            "tree: squarify(values, 0, 0, 6, 4), waffle: waffleCells([5, 3, 2]),"
            " waffleThirds: waffleCells([1, 1, 1]), spots: packCircles(radii),"
            " words: placeWords(Array.from({length: 12}, (_, i) => ({w: 60 - 3 * i, h: 18})), 400, 200),"
            " limits: controlLimits([10, 12, 11, 13, 12, 10, 11, 12]), sankey}))"
        )
        result = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        out = json.loads(result.stdout)
        values = [6, 6, 4, 3, 2, 2, 1]
        for rect, value in zip(out["tree"], values, strict=True):
            self.assertAlmostEqual(rect["w"] * rect["h"], value, places=6)
            self.assertGreaterEqual(rect["x"], -1e-9)
            self.assertGreaterEqual(rect["y"], -1e-9)
            self.assertLessEqual(rect["x"] + rect["w"], 6 + 1e-9)
            self.assertLessEqual(rect["y"] + rect["h"], 4 + 1e-9)
        self.assertEqual(out["waffle"], [50, 30, 20])
        self.assertEqual(sum(out["waffleThirds"]), 100)
        self.assertEqual(sorted(out["waffleThirds"]), [33, 33, 34])
        radii = [30, 24, 20, 20, 12, 9, 9]
        for i, a in enumerate(out["spots"]):
            for j in range(i):
                b = out["spots"][j]
                self.assertGreaterEqual(
                    math.hypot(a["x"] - b["x"], a["y"] - b["y"]), radii[i] + radii[j]
                )
        placed = [w for w in out["words"] if w is not None]
        self.assertGreaterEqual(len(placed), 10)
        for i, a in enumerate(placed):
            self.assertTrue(
                a["x"] >= 0 and a["x"] + a["w"] <= 400 and a["y"] >= 0 and a["y"] + a["h"] <= 200
            )
            for b in placed[:i]:
                apart = a["x"] >= b["x"] + b["w"] or b["x"] >= a["x"] + a["w"]
                apart = apart or a["y"] >= b["y"] + b["h"] or b["y"] >= a["y"] + a["h"]
                self.assertTrue(apart)
        # sigma is the average moving range over 1.128
        ranges = [2, 1, 2, 1, 2, 1, 1]
        sigma = sum(ranges) / len(ranges) / 1.128
        self.assertAlmostEqual(out["limits"]["sigma"], sigma, places=9)
        self.assertAlmostEqual(
            out["limits"]["upper"], out["limits"]["centre"] + 3 * sigma, places=9
        )
        nodes, ribbons = out["sankey"]["nodes"], out["sankey"]["ribbons"]
        for column in nodes:
            for node in column:
                self.assertAlmostEqual(
                    node["out"] if node["column"] == 0 else node["into"], node["h"], places=9
                )
        for ribbon in ribbons:
            source, target = (
                nodes[ribbon["column"]][ribbon["from"]],
                nodes[ribbon["column"] + 1][ribbon["to"]],
            )
            self.assertGreaterEqual(ribbon["y0"], source["y"] - 1e-9)
            self.assertLessEqual(ribbon["y0"] + ribbon["h"], source["y"] + source["h"] + 1e-9)
            self.assertGreaterEqual(ribbon["y1"], target["y"] - 1e-9)
            self.assertLessEqual(ribbon["y1"] + ribbon["h"], target["y"] + target["h"] + 1e-9)

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_a_data_model_query_joins_renames_and_computes_in_duckdb(self) -> None:
        template = analysis.template()
        start = template.index("// model:begin")
        code = template[start : template.index("// model:end", start)]
        script = (
            f'const q = n => `"${{n}}"`;\n{code}\n'
            "const columns = {'silver.games': ['game_pk', 'score'], 'platinum.game_odds': ['gamePk', 'Score']};\n"
            "const columnsOf = t => columns[t], SETTINGS = {join_columns: ['gamepk']};\n"
            "const spec = {name: 'm', base: 'silver.games', joins: [{table: 'platinum.game_odds', how: 'left',"
            " on: [['game_pk', 'gamePk']], columns: ['Score']}],"
            " calcs: [{name: 'gap', expr: 'score - game_odds_Score -- note'},"
            " {name: 'double gap', expr: 'gap * 2'}]};\n"
            "console.log(JSON.stringify({built: modelSql(spec, columnsOf), keys: likelyKeys(columns['silver.games'],"
            " columns['platinum.game_odds']), problems: [modelProblem(spec, columnsOf),"
            " modelProblem({...spec, calcs: [{name: 'SCORE', expr: '1'}]}, columnsOf),"
            " modelProblem({...spec, joins: [], calcs: []}, columnsOf),"
            " modelProblem({...spec, calcs: [{name: 'x', expr: '1; select 2'}]}, columnsOf),"
            " modelProblem({...spec, joins: [{...spec.joins[0], on: [['undefined', 'gamePk']]}]},"
            " columnsOf)]}))"
        )
        result = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        out = json.loads(result.stdout)
        self.assertEqual(out["keys"], [["game_pk", "gamePk"]])
        self.assertEqual(
            [o["name"] for o in out["built"]["origin"]], ["game_pk", "score", "game_odds_Score"]
        )
        ok, duplicate, empty, semicolon, unmatched_key = out["problems"]
        self.assertIn("match on a column", unmatched_key)
        self.assertEqual(ok, "")
        self.assertIn("already a column", duplicate)
        self.assertIn("first", empty)
        self.assertIn("semicolon", semicolon)
        with duckdb.connect() as connection:
            connection.execute("CREATE SCHEMA silver; CREATE SCHEMA platinum")
            connection.execute("CREATE TABLE silver.games AS SELECT 1 AS game_pk, 5 AS score")
            connection.execute(
                'CREATE TABLE platinum.game_odds AS SELECT 1 AS "gamePk", 2 AS "Score"'
            )
            rows = connection.execute(out["built"]["sql"]).fetchall()
        self.assertEqual(rows, [(1, 5, 2, 3, 6)])

    def test_each_tab_is_removed_only_when_its_own_content_is_missing(self) -> None:
        template = analysis.template()
        for flag, name in (("stabilityPage", "stability"), ("DATA.health", "health")):
            self.assertRegex(
                template,
                rf'if \({re.escape(flag)}\) tabs\.register\("{name}", \w+\);\n'
                rf'else \{{ \$\("tab-{name}"\)\.remove\(\);',
            )

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_a_stored_chart_names_the_columns_its_table_lost(self) -> None:
        template = analysis.template()
        start = template.index("function missingColumns(spec)")
        code = template[start : template.index("async function drawSpec", start)]
        options = template.index("function columnOptions(")
        code += template[options : template.index("\n}\n", options) + 3]
        script = (
            "const TABLES = new Map([['model.m', {columns: [{name: 'season'}, {name: 'm2'}]}]]);\n"
            "const COLUMN_OPTIONS = [], OPTION_SPECS = [];\n"
            "const CHARTS = {bar: {fields: [{id: 'x', kind: 'column'}, {id: 'y', kind: 'column'},"
            " {id: 'group', kind: 'group'}, {id: 'agg', kind: 'select'}]}};\n"
            f"{code}\n"
            "const spec = y => ({table: 'model.m', chart: 'bar', filters: [],"
            " fields: {x: 'season', y, group: [], agg: 'mean'}});\n"
            "console.log(JSON.stringify([missingColumns(spec('m')), missingColumns(spec('m2'))]))"
        )
        result = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [["m"], []])

    def test_every_chart_type_in_the_picker_has_a_drawing_function(self) -> None:
        template = analysis.template()
        more = template[
            template.index("const MORE_CHARTS = {") : template.index("const SHAPE_CHARTS = {")
        ]
        end = template.index("Object.assign(MORE_CHARTS, SHAPE_CHARTS)")
        shapes = template[template.index("const SHAPE_CHARTS = {") : end]
        keys = re.findall(r"^  (\w+): \{ label:", more + shapes, flags=re.M)
        self.assertGreaterEqual(len(keys), 37)
        drawn = template[template.index("Object.assign(DRAW, { stacked") :]
        drawn += template[template.index("Object.assign(DRAW, { treemap") :]
        for key in keys:
            self.assertRegex(drawn, rf"\b{key}: ")

    def test_the_real_template_holds_the_placeholder_once_and_the_tab_markup(self) -> None:
        template = analysis.template()
        self.assertEqual(template.count("__STABILITY_PAGE__"), 1)
        for marker in ('id="stability-page"', 'id="tab-stability"', 'id="stability-panel"'):
            self.assertEqual(template.count(marker), 1, marker)


class TestColumns(unittest.TestCase):
    def test_roles_follow_the_duckdb_type(self) -> None:
        for column_type in ("BIGINT", "DOUBLE", "SMALLINT", "DECIMAL(10,2)", "FLOAT"):
            self.assertEqual(analysis.column_role(column_type), "numeric", column_type)
        for column_type in ("DATE", "TIMESTAMP", "TIMESTAMP WITH TIME ZONE", "TIMESTAMP_NS"):
            self.assertEqual(analysis.column_role(column_type), "date", column_type)
        for column_type in ("VARCHAR", "BOOLEAN", "UUID"):
            self.assertEqual(analysis.column_role(column_type), "category", column_type)

    def test_types_the_browser_cannot_read_as_numbers_are_cast(self) -> None:
        self.assertEqual(analysis.export_type("HUGEINT"), "DOUBLE")
        self.assertEqual(analysis.export_type("UBIGINT"), "DOUBLE")
        self.assertEqual(analysis.export_type("TIME"), "VARCHAR")
        self.assertEqual(analysis.export_type("INTERVAL"), "VARCHAR")
        self.assertIsNone(analysis.export_type("BIGINT"))
        self.assertIsNone(analysis.export_type("TIMESTAMP WITH TIME ZONE"))

    def test_dropped_columns_are_left_out_and_casts_are_named(self) -> None:
        original = {"a": "BIGINT", "b": "HUGEINT", "blob": "VARCHAR"}
        columns = analysis.export_columns(list(original.items()), ["blob"])
        self.assertEqual(columns, [("a", "BIGINT"), ("b", "DOUBLE")])
        self.assertEqual(
            analysis.select_sql("gold.t", columns, original),
            'SELECT "a", CAST("b" AS DOUBLE) AS "b" FROM "gold"."t"',
        )

    def test_identifiers_are_quoted(self) -> None:
        self.assertEqual(analysis.quoted('odd"name'), '"odd""name"')


class TestExport(unittest.TestCase):
    def test_a_table_is_written_to_one_file_with_every_row(self) -> None:
        connection = duckdb.connect()
        columns = ", ".join(f"random() AS c{index}" for index in range(20))
        connection.execute(f"CREATE TABLE wide AS SELECT range AS id, {columns} FROM range(5000)")
        with tempfile.TemporaryDirectory() as directory:
            path = analysis.write_table(
                connection, "main.wide", "SELECT * FROM wide", Path(directory)
            )
            self.assertEqual(path.name, "main.wide.parquet")
            self.assertEqual(analysis.parquet_rows(connection, path), 5_000)
            restored = f"read_parquet('{path}')"
            for left, right in ((restored, "wide"), ("wide", restored)):
                differing = connection.execute(
                    f"SELECT count(*) FROM (SELECT * FROM {left} EXCEPT ALL SELECT * FROM {right})"
                ).fetchone()
                self.assertEqual(differing, (0,), f"rows of {left} missing from {right}")

    def test_an_empty_table_has_no_rows(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE TABLE empty (id BIGINT)")
        with tempfile.TemporaryDirectory() as directory:
            path = analysis.write_table(
                connection, "main.empty", "SELECT * FROM empty", Path(directory)
            )
            self.assertEqual(analysis.parquet_rows(connection, path), 0)

    def test_the_meta_and_archive_schemas_are_never_exported(self) -> None:
        for schema in ("meta", "archive"):
            self.assertNotIn(schema, analysis.SCHEMAS)
        self.assertEqual(analysis.SCHEMAS[-1], "isolated")


class TestIsolatedSeason(unittest.TestCase):
    """2020 is exported apart, typed like the main tables, and the union views list both files."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.connection = duckdb.connect()
        for statement in (
            "CREATE SCHEMA silver",
            "CREATE SCHEMA isolated",
            "CREATE TABLE silver.pitches (game_pk BIGINT, game_year BIGINT, miss_distance DOUBLE)",
            "INSERT INTO silver.pitches VALUES (1, 2019, 1.5), (2, 2021, NULL)",
            "CREATE TABLE isolated.pitches (game_pk BIGINT, game_year BIGINT, miss_distance VARCHAR)",
            "INSERT INTO isolated.pitches VALUES (3, 2020, NULL)",
            "CREATE VIEW isolated.pitches_all AS (SELECT * FROM silver.pitches) "
            "UNION ALL BY NAME (SELECT * FROM isolated.pitches)",
        ):
            self.connection.execute(statement)

    def export(self) -> dict[str, dict[str, object]]:
        return {
            table: analysis.table_entry(self.connection, table, rows, self.directory)
            for table, rows in (("silver.pitches", 2), ("isolated.pitches", 1))
        }

    def test_an_isolated_table_takes_the_main_tables_types(self) -> None:
        entry = self.export()["isolated.pitches"]
        types = {column["name"]: column["type"] for column in entry["columns"]}  # type: ignore[attr-defined]
        self.assertEqual(types["miss_distance"], "DOUBLE")

    def test_a_union_view_lists_both_files_and_their_sizes(self) -> None:
        exported = self.export()
        [entry] = analysis.union_entries(self.connection, exported)
        self.assertEqual(entry["table"], "isolated.pitches_all")
        self.assertEqual(entry["rows"], 3)
        self.assertEqual(entry["files"], ["silver.pitches.parquet", "isolated.pitches.parquet"])
        self.assertEqual(
            [part["bytes"] for part in entry["parts"]],
            [exported[t]["bytes"] for t in ("silver.pitches", "isolated.pitches")],
        )
        files = ", ".join(f"'{self.directory / name}'" for name in entry["files"])
        read = self.connection.execute(
            f"SELECT typeof(miss_distance), count(*) FROM read_parquet([{files}], union_by_name = true) "
            "GROUP BY ALL"
        ).fetchall()
        self.assertEqual(read, [("DOUBLE", 3)])

    def test_no_main_file_holds_the_isolated_season(self) -> None:
        self.export()
        seasons = self.connection.execute(
            f"SELECT list(DISTINCT game_year ORDER BY game_year) FROM '{self.directory / 'silver.pitches.parquet'}'"
        ).fetchone()
        self.assertEqual(seasons, ([2019, 2021],))

    def test_a_view_is_left_out_until_both_parts_are_exported(self) -> None:
        exported = self.export()
        del exported["isolated.pitches"]
        self.assertEqual(analysis.union_entries(self.connection, exported), [])

    def test_a_union_whose_rows_or_columns_disagree_stops_the_build(self) -> None:
        exported = self.export()
        parts = [exported["silver.pitches"], exported["isolated.pitches"]]
        with self.assertRaises(RuntimeError):
            analysis.union_entry("isolated.pitches_all", parts, 4)
        renamed = {**parts[1], "columns": parts[1]["columns"][:2]}  # type: ignore[index]
        with self.assertRaises(RuntimeError):
            analysis.union_entry("isolated.pitches_all", [parts[0], renamed], 3)


class TestSnapshotReplacement(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.snapshot = self.root / "snapshot"
        self.snapshot.mkdir()
        (self.snapshot / "old.parquet").write_bytes(b"old")

    def build(self, column: str, rows: int = 1) -> DashboardData:
        """Run :func:`analysis.compute` on one table ``gold.t`` with one column."""
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA gold")
        connection.execute(f"CREATE TABLE gold.t AS SELECT range AS {column} FROM range({rows})")
        connection.execute("CREATE SCHEMA meta")  # never exported; read for the pre-game allowlist
        connection.execute("CREATE TABLE meta.feature_columns AS SELECT 'home_elo' AS column_name")
        with (
            mock.patch.object(analysis, "PARQUET_DIRECTORY", self.snapshot),
            mock.patch.object(analysis, "connect", return_value=connection),
            mock.patch.object(analysis, "statcast_codes", return_value={}),
            mock.patch.object(analysis, "games_through", return_value="09/27/2026"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return analysis.compute()

    def files(self) -> list[str]:
        return sorted(str(path.relative_to(self.root)) for path in self.root.rglob("*"))

    def test_a_finished_build_replaces_the_old_snapshot(self) -> None:
        self.build("game_pk")
        self.assertEqual(self.files(), ["snapshot", "snapshot/gold.t.parquet"])

    def test_a_stopped_build_keeps_the_old_snapshot(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no definition"):
            self.build("no_such_column_xyz")
        self.assertEqual(self.files(), ["snapshot", "snapshot/old.parquet"])
        self.assertEqual((self.snapshot / "old.parquet").read_bytes(), b"old")

    def test_files_left_by_a_killed_build_are_cleared(self) -> None:
        leftover = self.root / "snapshot.staging"
        leftover.mkdir()
        (leftover / "half.parquet").write_bytes(b"half")
        self.build("game_pk")
        self.assertEqual(self.files(), ["snapshot", "snapshot/gold.t.parquet"])

    def test_large_files_are_marked_for_range_reads_and_nothing_is_left_out(self) -> None:
        with mock.patch.object(analysis, "RANGE_READ_BYTES", 10_000):
            data = self.build("game_pk", rows=50_000)
        table = data["tables"][0]
        self.assertGreater(table["bytes"], 10_000)
        self.assertTrue(table["range_read"])
        self.assertEqual(table["rows"], 50_000)
        self.assertEqual(data["left_out"], [])
        self.assertFalse(self.build("game_pk")["tables"][0]["range_read"])

    def test_the_first_build_needs_no_old_snapshot(self) -> None:
        shutil.rmtree(self.snapshot)
        self.build("game_pk")
        self.assertEqual(self.files(), ["snapshot", "snapshot/gold.t.parquet"])


class TestDefinitions(unittest.TestCase):
    def test_pitch_tables_describe_each_pitch_not_the_game(self) -> None:
        for table in ("bronze.statcast_pitches", "silver.pitches"):
            pitcher = definitions.column_definition(table, "pitcher") or ""
            self.assertIn("threw the pitch", pitcher)
            self.assertIn(
                "before this pitch", definitions.column_definition(table, "home_score") or ""
            )
            self.assertIn(
                "README §9 item 19", definitions.column_definition(table, "plate_x") or ""
            )
        self.assertIn(
            "threw the pitch", definitions.column_definition("gold.pitch_sequence", "pitcher") or ""
        )
        self.assertIn(
            "Retrosheet id", definitions.column_definition("bronze.retro_events", "batter_id") or ""
        )
        self.assertIn(
            "MLB (MLBAM)",
            definitions.column_definition("gold.platoon_game_splits", "player_id") or "",
        )

    def test_every_column_in_the_saved_manifest_has_a_definition(self) -> None:
        manifest = json.loads(analysis.FILES.data.read_text(encoding="utf-8"))
        for table in manifest["tables"]:
            # An isolated table or union view is described by the main table it mirrors.
            name = table["table"]
            source = (
                analysis.ISOLATED_COUNTERPARTS.get(name)
                or analysis.UNION_VIEWS.get(name, (name,))[0]
            )
            for column in table["columns"]:
                text = definitions.column_definition(source, column["name"])
                self.assertTrue(text, f"{name}.{column['name']}")

    def test_sides_and_differences_compose_with_the_stem(self) -> None:
        table = "platinum.game_features"
        stem = definitions.column_definition(table, "teamOBP_rolling_avg")
        assert stem is not None
        self.assertIn(f"{definitions.GAME_FEATURES_TEAM_WINDOW} games", stem)
        self.assertEqual(
            definitions.column_definition(table, "home_teamOBP_rolling_avg"),
            f"{stem} The home team's value.",
        )
        self.assertEqual(
            definitions.column_definition(table, "teamOBP_rolling_avg_diff"),
            f"{stem} Home team's value minus the away team's.",
        )

    def test_batter_windows_and_slots(self) -> None:
        table = "platinum.lineup_features"
        self.assertIn(
            "previous 15 games",
            definitions.column_definition("gold.batter_game_stats", "woba_r15") or "",
        )
        slot = definitions.column_definition(table, "away_batter_3_k_pct_eb") or ""
        self.assertIn("3rd hitter in the away team's starting lineup", slot)
        self.assertIn("strikeout rate", slot.lower())

    def test_pitcher_tables_read_windows_as_starts(self) -> None:
        rolled = definitions.column_definition(
            "gold.pitch_tunnel_rolling", "rolling_fb_slider_tunnel_5"
        )
        self.assertIn("previous 5 starts", rolled or "")
        decision = definitions.column_definition(
            "gold.swing_decision_rolling", "rolling_take_quality_plus_25"
        )
        self.assertIn("previous 25 games", decision or "")
        self.assertIn(
            "not shrunk",
            definitions.column_definition("gold.pitcher_game_stats", "xwoba_allowed_vs_L") or "",
        )

    def test_unknown_columns_have_no_definition_and_stop_the_build(self) -> None:
        self.assertIsNone(definitions.column_definition("gold.anything", "no_such_column_xyz"))
        with self.assertRaisesRegex(RuntimeError, "no definition"):
            definitions.table_definitions("gold.anything", ["game_pk", "no_such_column_xyz"])

    def test_game_features_built_with_other_windows_stops_the_build(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "other rolling windows"):
            definitions.table_definitions("platinum.game_features", ["game_pk", "bullpen_ip_999g"])


if __name__ == "__main__":
    unittest.main()
