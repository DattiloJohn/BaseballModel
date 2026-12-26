"""Upload the Baseball Analysis page and its Parquet snapshot to the R2 bucket the hosted Worker reads.

In plain words: uploads the data page so invited people can open it online.

The hosted copy (``dashboards/hosted/worker.js``, README §2) serves one page and the snapshot's
Parquet files from a Cloudflare R2 bucket, behind Cloudflare Access. This module plans the upload
from the manifest (``baseball_analysis_data.json``): the built page plus every Parquet file the
manifest names, each checked to exist before anything is sent. The default is a dry run that
prints the plan. ``--upload`` sends it with ``rclone`` (multipart, so the 800 MB pitch tables
fit; ``wrangler r2 object put`` stops at 300 MB), which skips files whose size and time already
match.

Each upload goes into its own folder, ``baseball_analysis_parquet/v<12 hex>/`` (the hex is a hash of
the files' names, sizes and times), and the page is sent last with its embedded folder rewritten to
point there. Only files whose bytes changed are sent: the others are copied inside the bucket from the
version the live page reads. A file is never replaced in place, so a viewer with the page open keeps reading the
version it loaded, and a failed upload leaves the live page on the old, complete folder.
Before an upload, folders left by failed uploads are deleted (all but the live page's version), and
after a successful upload every other version folder is deleted (``--keep-old`` skips both): the
Worker serves any version folder, so an old one would keep tables you have since dropped
downloadable, and the bucket's free tier is about 10 GB. A tab still open on a deleted version
needs a reload. The R2 credentials are read from the environment
and handed to ``rclone`` through its own environment, never on a command line:

    R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, and optionally R2_BUCKET
    (default ``baseball-analysis``)

    python -m dashboards.publish_hosted              # the plan only
    python -m dashboards.publish_hosted --upload     # send it, then delete older versions
    python -m dashboards.publish_hosted --upload --if-changed  # only if the page itself has changed
    python -m dashboards.publish_hosted --checked    # only note the daily check on the live page
    python -m dashboards.publish_hosted --upload --keep-old    # ... without deleting old versions

Nothing here creates the bucket, the Worker or the Access application; those are made once in the
Cloudflare dashboard (README §8).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from dashboards import build_baseball_analysis_dashboard as analysis
from dashboards.page_builder import (
    DASHBOARD_DIRECTORY,
    read_saved_data,
    refresh_time,
    refreshed_label,
)
from src.core.config import get_logger

logger = get_logger(__name__)

MANIFEST: Final[str] = "baseball_analysis_data.json"
PAGE: Final[str] = "baseball_analysis_dashboard.html"
DEFAULT_BUCKET: Final[str] = "baseball-analysis"
VERSION_FOLDER: Final[re.Pattern[str]] = re.compile(r"v[0-9a-f]{12}/?")
REQUIRED_ENVIRONMENT: Final[tuple[str, ...]] = (
    "R2_ACCOUNT_ID",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
)


class UploadFile(BaseModel):
    """One file to send: its name inside the bucket and its size on disk."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    key: str
    size: int


class UploadPlan(BaseModel):
    """Everything an upload sends, with where the manifest was built."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    built: str
    folder: str
    version: str
    page: UploadFile
    parquet: tuple[UploadFile, ...]

    @property
    def remote_folder(self) -> str:
        """The versioned folder in the bucket the Parquet files go to."""
        return f"{self.folder}/v{self.version}"

    @property
    def total_bytes(self) -> int:
        """Bytes in the page and every Parquet file."""
        return self.page.size + sum(file.size for file in self.parquet)


def manifest_file_sizes(manifest: Mapping[str, object]) -> dict[str, int]:
    """Every Parquet file the manifest's tables name (``files`` or ``parts``) with its recorded bytes.

    The page hands these byte counts to the Parquet reader, so they must match the files.
    """
    sizes: dict[str, int] = {}
    tables = manifest["tables"]
    assert isinstance(tables, list)
    for table in tables:
        if table.get("parts"):
            sizes.update({part["file"]: int(part["bytes"]) for part in table["parts"]})
        elif len(table["files"]) == 1:
            sizes[table["files"][0]] = int(table["bytes"])
        else:
            raise ValueError(f"{table['table']}: several files without parts: sizes unknown")
    return dict(sorted(sizes.items()))


def snapshot_version(files: Mapping[str, Path]) -> str:
    """Twelve hex digits identifying a snapshot: a hash of each file's name, size and modified time."""
    digest = hashlib.sha256()
    for name in sorted(files):
        status = files[name].stat()
        digest.update(f"{name}:{status.st_size}:{status.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:12]


def versioned_page(page_html: str, folder: str, remote_folder: str) -> str:
    """The page with its one embedded snapshot folder pointing at ``remote_folder``.

    Raises:
        ValueError: If the page does not hold the folder setting exactly once.
    """
    setting = f'"folder":"{folder}"'
    if page_html.count(setting) != 1:
        raise ValueError(f"expected {setting} once in the page: rebuild the page, then upload")
    return page_html.replace(setting, f'"folder":"{remote_folder}"')


def build_plan(directory: Path = DASHBOARD_DIRECTORY) -> UploadPlan:
    """The upload for the page and snapshot in ``directory``.

    Raises:
        FileNotFoundError: If the page, the manifest or a Parquet file it names is missing or empty.
        ValueError: If a file's size differs from the manifest or the page does not name it.
    """
    manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    folder = str(manifest["folder"])
    page = directory / PAGE
    if not page.is_file() or page.stat().st_size == 0:
        raise FileNotFoundError(f"{page} is missing: build the page first")
    sizes = manifest_file_sizes(manifest)
    paths = {name: directory / folder / name for name in sizes}
    page_text = page.read_text(encoding="utf-8")
    for name, path in paths.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"{path} is missing or empty: the snapshot is incomplete")
        if path.stat().st_size != sizes[name]:
            raise ValueError(
                f"{path} is {path.stat().st_size} bytes but the manifest says {sizes[name]}: rebuild"
            )
        if f'"{name}"' not in page_text:
            raise ValueError(f"the page does not name {name}: rebuild the page from this manifest")
    version = snapshot_version(paths)
    return UploadPlan(
        built=str(manifest["built"]),
        folder=folder,
        version=version,
        page=UploadFile(key=PAGE, size=page.stat().st_size),
        parquet=tuple(
            UploadFile(key=f"{folder}/v{version}/{name}", size=path.stat().st_size)
            for name, path in paths.items()
        ),
    )


def rclone_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """The environment ``rclone`` runs with: an on-the-fly R2 remote, credentials not on a command line.

    Inherited ``RCLONE_*`` settings are dropped, so a stray verbose or config setting in the shell
    cannot print the secret key or point rclone elsewhere.

    Raises:
        KeyError: Naming the first missing ``R2_*`` variable.
    """
    for name in REQUIRED_ENVIRONMENT:
        if not environment.get(name):
            raise KeyError(f"set {name} (see the module docstring)")
    inherited = {k: v for k, v in environment.items() if not k.startswith("RCLONE_")}
    return {
        **inherited,
        "RCLONE_S3_PROVIDER": "Cloudflare",
        "RCLONE_S3_ENDPOINT": f"https://{environment['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        "RCLONE_S3_ACCESS_KEY_ID": environment["R2_ACCESS_KEY_ID"],
        "RCLONE_S3_SECRET_ACCESS_KEY": environment["R2_SECRET_ACCESS_KEY"],
        "RCLONE_S3_NO_CHECK_BUCKET": "true",
    }


def rclone_commands(
    plan: UploadPlan,
    bucket: str,
    directory: Path,
    files_from: Path,
    page: Path,
    previous: str | None = None,
) -> list[list[str]]:
    """The two ``rclone`` commands, in order: the Parquet files from a list, then ``page`` (last).

    ``previous`` is the version the live page reads: a file whose bytes it already holds is copied
    inside the bucket, not sent again (rclone compares checksums, and sends a file it cannot compare).
    """
    remote = f":s3:{bucket}"
    reuse = (
        ["--copy-dest", f"{remote}/{plan.folder}/v{previous}"]
        if previous and previous != plan.version
        else []
    )
    return [
        [
            "rclone",
            "copy",
            str(directory / plan.folder),
            f"{remote}/{plan.remote_folder}",
            "--files-from",
            str(files_from),
            "--s3-upload-concurrency",
            "4",
            "--progress",
            *reuse,
        ],
        ["rclone", "copyto", str(page), f"{remote}/{PAGE}"],
    ]


def stale_versions(listing: str, current: str) -> list[str]:
    """The version folders in an ``rclone lsf --dirs-only`` listing other than ``v<current>``."""
    names = [line.strip().rstrip("/") for line in listing.splitlines()]
    return sorted(n for n in names if VERSION_FOLDER.fullmatch(n) and n != f"v{current}")


def describe(plan: UploadPlan, bucket: str) -> str:
    """The plan as text: the largest files, the totals and where it goes."""
    largest = sorted(plan.parquet, key=lambda file: -file.size)[:5]
    lines = [
        f"Page and snapshot built {plan.built}: {len(plan.parquet)} Parquet files + the page,"
        f" {plan.total_bytes / 1e9:.2f} GB, to bucket '{bucket}' folder {plan.remote_folder}/",
        *(f"  {file.size / 1e6:9.1f} MB  {file.key}" for file in largest),
        f"  {plan.page.size / 1e6:9.1f} MB  {plan.page.key}",
    ]
    return "\n".join(lines)


def upload(
    plan: UploadPlan,
    bucket: str,
    directory: Path,
    environment: Mapping[str, str],
    previous: str | None = None,
) -> None:
    """Send the plan with ``rclone``: the Parquet files first, then the page.

    Files unchanged since the version ``previous`` are copied inside the bucket, not sent.

    Raises:
        KeyError: If an ``R2_*`` variable is missing.
        RuntimeError: If ``rclone`` is not installed.
        ValueError: If the built page does not hold its folder setting exactly once.
        subprocess.CalledProcessError: If a transfer fails (the live page is then still the old one).
    """
    env = rclone_environment(environment)
    if shutil.which("rclone") is None:
        raise RuntimeError("rclone is not installed (brew install rclone), so nothing was sent")
    page_html = versioned_page(
        (directory / PAGE).read_text(encoding="utf-8"), plan.folder, plan.remote_folder
    )
    with tempfile.TemporaryDirectory() as scratch:
        listing, page = Path(scratch) / "files.txt", Path(scratch) / PAGE
        listing.write_text(
            "\n".join(file.key.removeprefix(f"{plan.remote_folder}/") for file in plan.parquet),
            encoding="utf-8",
        )
        page.write_text(page_html, encoding="utf-8")
        for command in rclone_commands(plan, bucket, directory, listing, page, previous):
            logger.info("running: %s", " ".join(command))
            subprocess.run(command, env=env, check=True)


def prune(
    plan: UploadPlan, bucket: str, environment: Mapping[str, str], also_keep: str | None = None
) -> list[str]:
    """Delete every version folder in the bucket other than ``plan``'s (and ``also_keep``)."""
    env = rclone_environment(environment)
    folder = f":s3:{bucket}/{plan.folder}"
    listed = subprocess.run(
        ["rclone", "lsf", "--dirs-only", folder],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    stale = [name for name in stale_versions(listed, plan.version) if name != f"v{also_keep}"]
    for name in stale:
        logger.info("deleting old version %s", name)
        subprocess.run(["rclone", "purge", f"{folder}/{name}"], env=env, check=True)
    return stale


def live_page(bucket: str, env: Mapping[str, str]) -> str:
    """The page the bucket serves now (empty when there is none)."""
    return subprocess.run(
        ["rclone", "cat", f":s3:{bucket}/{PAGE}"],
        env=dict(env),
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout


def without_data(page: str, folder: str) -> str:
    """``page`` without the line that holds its data, whose times change at every build."""
    return "\n".join(line for line in page.split("\n") if f'"folder":"{folder}' not in line)


def rebuild_if_changed(bucket: str, environment: Mapping[str, str]) -> bool:
    """Rebuild the local page if it would differ from the live one in anything but its data."""
    data, embedded = read_saved_data(analysis.FILES), analysis.stability_json()
    folder = str(data["folder"])
    live = live_page(bucket, rclone_environment(environment))
    if without_data(analysis.page_html(data, embedded), folder) == without_data(live, folder):
        return False
    analysis.save_page(data, embedded)
    return True


def version_setting(folder: str) -> re.Pattern[str]:
    """The page's embedded setting naming the version folder it reads."""
    return re.compile(rf'"folder":"{re.escape(folder)}/v([0-9a-f]{{12}})"')


def checked_page(page: str, folder: str, label: str) -> str:
    """``page`` with ``last_checked`` set to ``label`` and nothing else changed.

    Raises:
        ValueError: If the page does not hold its version folder setting exactly once.
    """
    bare = re.sub(r',"last_checked":"[^"]*"', "", page)
    stamped, found = version_setting(folder).subn(
        lambda match: f'{match[0]},"last_checked":"{label}"', bare
    )
    if found != 1:
        raise ValueError("the live page does not name its version folder once: nothing was sent")
    return stamped


def mark_checked(folder: str, bucket: str, environment: Mapping[str, str], label: str) -> None:
    """Write the daily check time into the live page, leaving its data folder as it is.

    Raises:
        ValueError: If the live page cannot be read.
        subprocess.CalledProcessError: If ``rclone`` fails (the live page is then unchanged).
    """
    env = rclone_environment(environment)
    stamped = checked_page(live_page(bucket, env), folder, label)
    with tempfile.TemporaryDirectory() as scratch:
        page = Path(scratch) / PAGE
        page.write_text(stamped, encoding="utf-8")
        subprocess.run(["rclone", "copyto", str(page), f":s3:{bucket}/{PAGE}"], env=env, check=True)


def live_version(folder: str, bucket: str, environment: Mapping[str, str]) -> str | None:
    """The version the live page reads; ``None`` when there is no live page.

    Raises:
        ValueError: If the live page does not name its version.
        subprocess.CalledProcessError: If ``rclone`` fails.
    """
    page = live_page(bucket, rclone_environment(environment))
    if not page:
        return None
    live = version_setting(folder).search(page)
    if live is None:
        raise ValueError("the live page does not name its version folder: check the bucket by hand")
    return live.group(1)


def clear_leftovers(
    plan: UploadPlan, bucket: str, environment: Mapping[str, str], live: str | None
) -> list[str]:
    """Before an upload, delete the folders that failed uploads left behind.

    Keeps ``live``, the version the live page reads, and the one about to be sent, so the bucket
    never holds more than two copies. Deletes nothing when there is no live version.

    Raises:
        subprocess.CalledProcessError: If ``rclone`` fails.
    """
    if live is None:
        return []
    current = plan.model_copy(update={"version": live})
    return prune(current, bucket, environment, also_keep=plan.version)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the plan; with ``--upload`` send it and delete the older versions."""
    parser = argparse.ArgumentParser(description="Plan or send the hosted Baseball Analysis files")
    parser.add_argument("--upload", action="store_true", help="send the files (default: plan only)")
    parser.add_argument(
        "--keep-old", action="store_true", help="do not delete older version folders afterwards"
    )
    parser.add_argument(
        "--if-changed", action="store_true", help="with --upload: only if the page has changed"
    )
    parser.add_argument(
        "--checked", action="store_true", help="only write the daily check time into the live page"
    )
    arguments = parser.parse_args(argv)
    if arguments.checked:
        manifest = json.loads((DASHBOARD_DIRECTORY / MANIFEST).read_text(encoding="utf-8"))
        label = refreshed_label(refresh_time())
        bucket = os.environ.get("R2_BUCKET", DEFAULT_BUCKET)
        mark_checked(str(manifest["folder"]), bucket, os.environ, label)
        print(f"Marked the hosted page as checked {label}")
        return 0
    if (arguments.keep_old or arguments.if_changed) and not arguments.upload:
        parser.error("--keep-old and --if-changed need --upload")
    bucket = os.environ.get("R2_BUCKET", DEFAULT_BUCKET)
    if arguments.if_changed and not rebuild_if_changed(bucket, os.environ):
        print("The live page is up to date: nothing was sent.")
        return 0
    plan = build_plan()
    print(describe(plan, bucket))
    if not arguments.upload:
        print("Dry run: nothing was sent. Add --upload to send it.")
        return 0
    live = live_version(plan.folder, bucket, os.environ)
    if not arguments.keep_old:
        leftovers = clear_leftovers(plan, bucket, os.environ, live)
        print(f"Cleared leftover versions: {', '.join(leftovers) if leftovers else 'none'}")
    upload(plan, bucket, DASHBOARD_DIRECTORY, os.environ, live)
    print(f"Uploaded v{plan.version}. The Worker serves it straight away (it never caches).")
    if arguments.keep_old:
        print("Kept the older versions: they stay downloadable until deleted.")
        return 0
    deleted = prune(plan, bucket, os.environ)
    print(f"Deleted old versions: {', '.join(deleted) if deleted else 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
