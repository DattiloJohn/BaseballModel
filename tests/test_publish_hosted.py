"""Tests for dashboards/publish_hosted.py: the upload plan, the rclone commands and the secrets."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dashboards import build_baseball_analysis_dashboard as analysis
from dashboards import publish_hosted as hosted

ENVIRONMENT = {
    "R2_ACCOUNT_ID": "acct",
    "R2_ACCESS_KEY_ID": "key-id",
    "R2_SECRET_ACCESS_KEY": "s3cret",
    "PATH": "/usr/bin",
}


def _snapshot(folder: Path, names: tuple[str, ...] = ("a.parquet", "b.parquet")) -> None:
    (folder / "snap").mkdir()
    for name in names:
        (folder / "snap" / name).write_bytes(b"x" * 10)
    (folder / hosted.PAGE).write_text(
        '<html>{"folder":"snap","files":["a.parquet","b.parquet"]}</html>', encoding="utf-8"
    )
    manifest = {
        "built": "2026-12-06T00:00:00-05:00",
        "folder": "snap",
        "tables": [
            {"table": "silver.a", "files": ["a.parquet"], "bytes": 10},
            {
                "table": "x.b_all",
                "parts": [
                    {"file": "a.parquet", "bytes": 10},
                    {"file": "b.parquet", "bytes": 10},
                ],
            },
        ],
    }
    (folder / hosted.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


class TestPlan(unittest.TestCase):
    def test_every_file_the_manifest_names_is_planned_once_in_a_versioned_folder(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            plan = hosted.build_plan(Path(folder))
            page_size = (Path(folder) / hosted.PAGE).stat().st_size
        self.assertRegex(plan.version, r"^[0-9a-f]{12}$")
        self.assertEqual(plan.remote_folder, f"snap/v{plan.version}")
        self.assertEqual(
            [f.key for f in plan.parquet],
            [f"snap/v{plan.version}/a.parquet", f"snap/v{plan.version}/b.parquet"],
        )
        self.assertEqual(plan.page.key, hosted.PAGE)
        self.assertEqual(plan.total_bytes, 20 + page_size)
        self.assertIn("2 Parquet files", hosted.describe(plan, "bucket"))

    def test_the_version_changes_when_a_file_is_rewritten(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            first = hosted.build_plan(Path(folder)).version
            self.assertEqual(hosted.build_plan(Path(folder)).version, first)
            target = Path(folder) / "snap" / "a.parquet"
            stat = target.stat()
            os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            self.assertNotEqual(hosted.build_plan(Path(folder)).version, first)

    def test_a_missing_or_empty_file_stops_the_plan(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            (Path(folder) / "snap" / "b.parquet").write_bytes(b"")
            with self.assertRaisesRegex(FileNotFoundError, "b.parquet"):
                hosted.build_plan(Path(folder))
            (Path(folder) / "snap" / "b.parquet").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "b.parquet"):
                hosted.build_plan(Path(folder))
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            (Path(folder) / hosted.PAGE).unlink()
            with self.assertRaisesRegex(FileNotFoundError, "build the page"):
                hosted.build_plan(Path(folder))


class TestPlanChecks(unittest.TestCase):
    def test_a_file_whose_size_differs_from_the_manifest_stops_the_plan(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            (Path(folder) / "snap" / "a.parquet").write_bytes(b"x" * 11)
            with self.assertRaisesRegex(ValueError, "manifest says 10"):
                hosted.build_plan(Path(folder))

    def test_a_page_that_does_not_name_a_manifest_file_stops_the_plan(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            (Path(folder) / hosted.PAGE).write_text(
                '<html>{"folder":"snap","files":["a.parquet"]}</html>', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "does not name b.parquet"):
                hosted.build_plan(Path(folder))

    def test_several_files_without_parts_have_unknown_sizes(self) -> None:
        manifest = {"tables": [{"table": "t", "files": ["a.parquet", "b.parquet"], "bytes": 20}]}
        with self.assertRaisesRegex(ValueError, "sizes unknown"):
            hosted.manifest_file_sizes(manifest)


class TestVersionedPage(unittest.TestCase):
    def test_only_the_folder_setting_is_rewritten(self) -> None:
        page = '<p>snap</p>{"built":"x","folder":"snap","t":1}'
        rewritten = hosted.versioned_page(page, "snap", "snap/v0123456789ab")
        self.assertEqual(rewritten, '<p>snap</p>{"built":"x","folder":"snap/v0123456789ab","t":1}')

    def test_a_page_without_exactly_one_folder_setting_is_refused(self) -> None:
        for page in ("<html></html>", '{"folder":"snap"}{"folder":"snap"}'):
            with self.assertRaisesRegex(ValueError, "once in the page"):
                hosted.versioned_page(page, "snap", "snap/v0123456789ab")


class TestPrune(unittest.TestCase):
    def test_every_version_folder_but_the_current_one_is_stale(self) -> None:
        listing = "v0123456789ab/\nv111111111111/\nv222222222222\nnotes/\nvABCDEF123456/\nv12345/\n"
        self.assertEqual(
            hosted.stale_versions(listing, "111111111111"), ["v0123456789ab", "v222222222222"]
        )
        self.assertEqual(hosted.stale_versions("", "111111111111"), [])

    def test_prune_deletes_exactly_the_stale_folders(self) -> None:
        plan = _plan_with_version("111111111111")
        calls: list[list[str]] = []

        def fake_run(command: list[str], **_: object) -> mock.Mock:
            calls.append(command)
            return mock.Mock(stdout="v111111111111/\nv222222222222/\nother/\n")

        with mock.patch("subprocess.run", side_effect=fake_run):
            deleted = hosted.prune(plan, "bkt", ENVIRONMENT)
        self.assertEqual(deleted, ["v222222222222"])
        self.assertEqual(calls[0][:3], ["rclone", "lsf", "--dirs-only"])
        self.assertEqual(calls[1], ["rclone", "purge", ":s3:bkt/snap/v222222222222"])
        self.assertEqual(len(calls), 2)


class TestClearLeftovers(unittest.TestCase):
    def run_with_page(self, page: str) -> tuple[list[str], list[list[str]]]:
        calls: list[list[str]] = []
        listing = "v111111111111/\nv222222222222/\nv333333333333/\n"

        def fake_run(command: list[str], **_: object) -> mock.Mock:
            calls.append(command)
            return mock.Mock(stdout=page if command[1] == "cat" else listing)

        with mock.patch("subprocess.run", side_effect=fake_run):
            plan = _plan_with_version("222222222222")
            live = hosted.live_version("snap", "bkt", ENVIRONMENT)
            return hosted.clear_leftovers(plan, "bkt", ENVIRONMENT, live), calls

    def test_the_live_and_the_planned_versions_are_kept(self) -> None:
        deleted, calls = self.run_with_page('x{"folder":"snap/v111111111111"}x')
        self.assertEqual(deleted, ["v333333333333"])
        purged = [command for command in calls if command[1] == "purge"]
        self.assertEqual(purged, [["rclone", "purge", ":s3:bkt/snap/v333333333333"]])

    def test_no_live_page_deletes_nothing(self) -> None:
        deleted, calls = self.run_with_page("")
        self.assertEqual((deleted, [command[1] for command in calls]), ([], ["cat"]))

    def test_an_unreadable_live_page_stops_the_upload(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not name"):
            self.run_with_page("<html></html>")


class TestCheckedPage(unittest.TestCase):
    PAGE_HTML = '<p>’</p>{"built":"b","folder":"snap/v111111111111","x":1}'

    def test_the_time_is_added_then_replaced_and_the_folder_is_untouched(self) -> None:
        first = hosted.checked_page(self.PAGE_HTML, "snap", "12/09/2026 6:00 AM EST")
        second = hosted.checked_page(first, "snap", "12/10/2026 6:00 AM EST")
        setting = '"folder":"snap/v111111111111","last_checked":"12/10/2026 6:00 AM EST","x":1'
        self.assertIn(setting, second)
        self.assertEqual(second.count("last_checked"), 1)
        self.assertEqual(
            second.replace(',"last_checked":"12/10/2026 6:00 AM EST"', ""), self.PAGE_HTML
        )

    def test_a_page_without_one_version_setting_is_refused(self) -> None:
        for page in ("", "<html></html>", self.PAGE_HTML * 2):
            with self.assertRaisesRegex(ValueError, "nothing was sent"):
                hosted.checked_page(page, "snap", "now")

    def test_mark_checked_reads_the_live_page_and_sends_it_back(self) -> None:
        sent: list[str] = []

        def fake_run(command: list[str], **_: object) -> mock.Mock:
            if command[1] == "copyto":
                sent.append(Path(command[2]).read_text(encoding="utf-8"))
            return mock.Mock(stdout=self.PAGE_HTML)

        with mock.patch("subprocess.run", side_effect=fake_run):
            hosted.mark_checked("snap", "bkt", ENVIRONMENT, "now")
        self.assertEqual(sent, [hosted.checked_page(self.PAGE_HTML, "snap", "now")])


class TestPageChanges(unittest.TestCase):
    LOCAL = '<p>layout</p>\n{"folder":"snap","health":"today"}\n<p>end</p>'

    def rebuilt(self, live: str) -> tuple[bool, bool]:
        """Whether ``live`` counts as changed, and whether the local page was then written."""
        with (
            mock.patch.object(hosted, "read_saved_data", return_value={"folder": "snap"}),
            mock.patch.object(hosted, "live_page", return_value=live),
            mock.patch.object(analysis, "stability_json", return_value=""),
            mock.patch.object(analysis, "page_html", return_value=self.LOCAL),
            mock.patch.object(analysis, "save_page") as saved,
        ):
            return hosted.rebuild_if_changed("bkt", ENVIRONMENT), saved.called

    def test_only_a_difference_outside_the_data_counts(self) -> None:
        live = self.LOCAL.replace('"snap"', '"snap/v111111111111","last_checked":"6:00 AM"')
        live = live.replace("today", "yesterday")
        self.assertEqual(self.rebuilt(live), (False, False))
        self.assertEqual(self.rebuilt(live.replace("layout", "old layout")), (True, True))
        self.assertEqual(self.rebuilt(""), (True, True))

    def test_the_built_page_keeps_all_its_data_on_the_line_left_out(self) -> None:
        pages = [
            analysis.page_html({"folder": "snap", "health": health}, '"stability"')
            for health in ("one\ntwo", "three")
        ]
        self.assertNotEqual(*pages)
        self.assertEqual(*(hosted.without_data(page, "snap") for page in pages))

    def test_an_unchanged_page_sends_nothing(self) -> None:
        with (
            mock.patch.object(hosted, "rebuild_if_changed", return_value=False),
            mock.patch.object(hosted, "build_plan") as planned,
            mock.patch("sys.stdout", new_callable=io.StringIO) as printed,
        ):
            self.assertEqual(hosted.main(["--upload", "--if-changed"]), 0)
        planned.assert_not_called()
        self.assertIn("nothing was sent", printed.getvalue())
        with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            hosted.main(["--if-changed"])


def _plan_with_version(version: str) -> hosted.UploadPlan:
    return hosted.UploadPlan(
        built="b",
        folder="snap",
        version=version,
        page=hosted.UploadFile(key=hosted.PAGE, size=1),
        parquet=(hosted.UploadFile(key=f"snap/v{version}/a.parquet", size=1),),
    )


class TestCommands(unittest.TestCase):
    def test_the_credentials_reach_rclone_through_its_environment_only(self) -> None:
        env = hosted.rclone_environment(ENVIRONMENT)
        self.assertEqual(env["RCLONE_S3_ENDPOINT"], "https://acct.r2.cloudflarestorage.com")
        self.assertEqual(env["RCLONE_S3_SECRET_ACCESS_KEY"], "s3cret")
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            plan = hosted.build_plan(Path(folder))
            commands = hosted.rclone_commands(
                plan, "bkt", Path(folder), Path(folder) / "list.txt", Path(folder) / "page.html"
            )
        flat = " ".join(" ".join(command) for command in commands)
        self.assertNotIn("s3cret", flat)
        self.assertNotIn("key-id", flat)
        self.assertIn(f":s3:bkt/snap/v{plan.version}", commands[0])
        self.assertIn(":s3:bkt/" + hosted.PAGE, commands[1])

    def test_unchanged_files_are_copied_from_another_live_version_only(self) -> None:
        plan = _plan_with_version("222222222222")
        paths = Path("local"), Path("files.txt"), Path("page.html")
        copy, page = hosted.rclone_commands(plan, "bkt", *paths, "111111111111")
        self.assertEqual(copy[copy.index("--copy-dest") + 1], ":s3:bkt/snap/v111111111111")
        self.assertNotIn("--copy-dest", page)
        for previous in (None, plan.version):
            copy, _ = hosted.rclone_commands(plan, "bkt", *paths, previous)
            self.assertNotIn("--copy-dest", copy)

    def test_inherited_rclone_settings_are_dropped(self) -> None:
        noisy = {**ENVIRONMENT, "RCLONE_VERBOSE": "2", "RCLONE_CONFIG": "/elsewhere"}
        env = hosted.rclone_environment(noisy)
        self.assertNotIn("RCLONE_VERBOSE", env)
        self.assertNotIn("RCLONE_CONFIG", env)
        self.assertEqual(env["PATH"], "/usr/bin")

    def test_a_missing_credential_is_named(self) -> None:
        for name in hosted.REQUIRED_ENVIRONMENT:
            partial = {k: v for k, v in ENVIRONMENT.items() if k != name}
            with self.assertRaisesRegex(KeyError, name):
                hosted.rclone_environment(partial)

    def test_upload_sends_the_files_before_the_page_and_the_page_points_at_the_version(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            plan = hosted.build_plan(Path(folder))
            sent: list[tuple[list[str], str]] = []

            def fake_run(command: list[str], **_: object) -> mock.Mock:
                source = Path(command[2])
                sent.append(
                    (command, source.read_text(encoding="utf-8") if source.is_file() else "")
                )
                return mock.Mock(stdout="")

            with (
                mock.patch("shutil.which", return_value="/usr/bin/rclone"),
                mock.patch("subprocess.run", side_effect=fake_run),
            ):
                hosted.upload(plan, "bkt", Path(folder), ENVIRONMENT)
        self.assertEqual([command[1] for command, _ in sent], ["copy", "copyto"])
        self.assertIn(f'"folder":"snap/v{plan.version}"', sent[1][1])

    def test_a_failed_file_transfer_never_sends_the_page(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            plan = hosted.build_plan(Path(folder))
            commands: list[list[str]] = []

            def failing(command: list[str], **_: object) -> mock.Mock:
                commands.append(command)
                raise subprocess.CalledProcessError(1, command)

            with (
                mock.patch("shutil.which", return_value="/usr/bin/rclone"),
                mock.patch("subprocess.run", side_effect=failing),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                hosted.upload(plan, "bkt", Path(folder), ENVIRONMENT)
        self.assertEqual([command[1] for command in commands], ["copy"])

    def test_rclone_must_be_installed(self) -> None:
        plan = _plan_with_version("0123456789ab")
        with (
            mock.patch("shutil.which", return_value=None),
            self.assertRaisesRegex(RuntimeError, "not installed"),
        ):
            hosted.upload(plan, "bkt", Path("."), ENVIRONMENT)

    def test_the_dry_run_sends_nothing_and_upload_sends_then_prunes_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            plan = hosted.build_plan(Path(folder))
        with (
            mock.patch.object(hosted, "build_plan", return_value=plan),
            mock.patch.object(hosted, "live_version", return_value="111111111111"),
            mock.patch.object(hosted, "upload") as sent,
            mock.patch.object(hosted, "clear_leftovers", return_value=[]) as cleared,
            mock.patch.object(hosted, "prune", return_value=["vold"]) as pruned,
            mock.patch("sys.stdout", new_callable=io.StringIO) as printed,
        ):
            self.assertEqual(hosted.main([]), 0)
            sent.assert_not_called()
            pruned.assert_not_called()
            cleared.assert_not_called()
            self.assertIn("Dry run", printed.getvalue())
            self.assertEqual(hosted.main(["--upload"]), 0)
            sent.assert_called_once()
            self.assertEqual(sent.call_args.args[-1], "111111111111")
            cleared.assert_called_once()
            pruned.assert_called_once()
            self.assertIn("Deleted old versions: vold", printed.getvalue())

    def test_keep_old_skips_the_prune_and_needs_upload(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            plan = hosted.build_plan(Path(folder))
        with (
            mock.patch.object(hosted, "build_plan", return_value=plan),
            mock.patch.object(hosted, "live_version", return_value="111111111111"),
            mock.patch.object(hosted, "upload") as sent,
            mock.patch.object(hosted, "clear_leftovers") as cleared,
            mock.patch.object(hosted, "prune") as pruned,
            mock.patch("sys.stdout", new_callable=io.StringIO),
        ):
            self.assertEqual(hosted.main(["--upload", "--keep-old"]), 0)
            sent.assert_called_once()
            pruned.assert_not_called()
            cleared.assert_not_called()
            with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                hosted.main(["--keep-old"])

    def test_a_failed_upload_prunes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _snapshot(Path(folder))
            plan = hosted.build_plan(Path(folder))
        with (
            mock.patch.object(hosted, "build_plan", return_value=plan),
            mock.patch.object(hosted, "live_version", return_value="111111111111"),
            mock.patch.object(hosted, "upload", side_effect=RuntimeError("boom")),
            mock.patch.object(hosted, "clear_leftovers", return_value=[]),
            mock.patch.object(hosted, "prune") as pruned,
            mock.patch("sys.stdout", new_callable=io.StringIO),
            self.assertRaises(RuntimeError),
        ):
            hosted.main(["--upload"])
        pruned.assert_not_called()


if __name__ == "__main__":
    unittest.main()
