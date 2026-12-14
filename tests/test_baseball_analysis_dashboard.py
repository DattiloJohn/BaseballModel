"""Tests for dashboards/build_baseball_analysis_dashboard.py: the snapshot's columns and files."""

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import duckdb

from dashboards import baseball_analysis_definitions as definitions
from dashboards import build_baseball_analysis_dashboard as analysis
from dashboards.page_builder import DashboardData, DashboardFiles
from src.mlb import fetch_schedule_info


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
        self.files = DashboardFiles(root / "t.html", root / "p.html", root / "d.json")
        self.files.template.write_text(
            '<script>const DATA = __DATA__;</script><script id="s">__STABILITY_PAGE__</script>',
            encoding="utf-8",
        )

    def test_a_page_with_script_tags_survives_inside_a_script_element(self) -> None:
        self.stability.write_text(self.NASTY_PAGE, encoding="utf-8")
        embedded = analysis.stability_json(self.stability)
        self.assertNotIn("<", embedded)
        self.assertEqual(json.loads(embedded), self.NASTY_PAGE)

    def test_the_stability_page_goes_in_after_the_data(self) -> None:
        self.stability.write_text(self.NASTY_PAGE, encoding="utf-8")
        analysis.write_page_with_stability(
            self.files, {"n": 1}, analysis.stability_json(self.stability)
        )
        page = self.files.page.read_text(encoding="utf-8")
        self.assertIn('const DATA = {"n":1};', page)
        embedded = page.split('<script id="s">')[1].removesuffix("</script>")
        self.assertEqual(json.loads(embedded), self.NASTY_PAGE)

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
        template = analysis.FILES.template.read_text(encoding="utf-8")
        names = re.findall(r'data-tab="([a-z-]+)"', template)
        self.assertGreaterEqual(len(names), 2)
        self.assertEqual(len(names), len(set(names)))
        for name in names:
            self.assertEqual(template.count(f'id="{name}-panel"'), 1, name)
            self.assertEqual(template.count(f'id="tab-{name}"'), 1, name)
            self.assertIn(f'aria-controls="{name}-panel"', template)

    def test_the_spray_fence_reads_columns_the_schedule_table_has(self) -> None:
        template = analysis.FILES.template.read_text(encoding="utf-8")
        used = set(re.findall(r"s\.([a-z_]+_ft)\b", template))
        self.assertEqual(len(used), 5)
        self.assertLessEqual(used, set(fetch_schedule_info.COLUMNS))

    def test_the_percentile_card_is_on_its_own_tab(self) -> None:
        template = analysis.FILES.template.read_text(encoding="utf-8")
        card_panel = template.index('id="card-panel"')
        self.assertLess(card_panel, template.index('id="player-card"'))
        self.assertLess(template.index('id="player-card"'), template.index('id="stability-panel"'))
        self.assertLess(template.index('id="games-card"'), card_panel)

    def test_the_real_template_holds_the_placeholder_once_and_the_tab_markup(self) -> None:
        template = analysis.FILES.template.read_text(encoding="utf-8")
        self.assertEqual(template.count(analysis.STABILITY_PLACEHOLDER), 1)
        for marker in ('id="stability-page"', 'id="tab-stability"', 'id="stability-panel"'):
            self.assertEqual(template.count(marker), 1, marker)

    def test_a_template_without_the_placeholder_is_refused(self) -> None:
        self.files.template.write_text("const DATA = __DATA__;", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly once"):
            analysis.write_page_with_stability(self.files, {}, "x")
        self.assertFalse(self.files.page.exists(), "nothing is written")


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
