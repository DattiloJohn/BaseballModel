"""Point the warehouse's build records at the new module paths after ``src/`` was split into folders.

In plain words: a one-time job: it told the database's records where the code files had moved to.

A table's freshness fingerprint hashes the path and bytes of each source file it lists, so
moving the modules (``src/sql_helpers.py`` → ``src/core/sql_helpers.py``) would make every
table read "source file missing", and some cannot be rebuilt (the SBR odds tables). Once the
move is proven to change no behaviour, this command reads each recorded source file as it was at
the last commit before the move and rewrites the records with
:func:`src.warehouse.warehouse_meta.restamp_moved_sources`: a table that was current stays
current under its new paths, and a stale one stays stale.

``python -m src.warehouse.restamp_moved_sources --from-commit 5012f6f`` (one transaction;
a second run changes nothing).
"""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Iterable

from src.core.config import PROJECT_ROOT
from src.core.moved_modules import moved_reference
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import read_build_state, restamp_moved_sources


def files_at_commit(commit: str, paths: Iterable[str]) -> dict[str, bytes]:
    """The bytes of each of ``paths`` at ``commit``; a path missing there is left out."""
    files: dict[str, bytes] = {}
    for path in sorted(set(paths)):
        shown = subprocess.run(
            ["git", "show", f"{commit}:{path}"], cwd=PROJECT_ROOT, capture_output=True, check=False
        )
        if shown.returncode == 0:
            files[path] = shown.stdout
    return files


def main(argv: list[str] | None = None) -> int:
    """Re-stamp every build record for the moved modules and print what changed."""
    parser = argparse.ArgumentParser(
        description="Point the build records at the moved module paths (once, after the move)"
    )
    parser.add_argument(
        "--from-commit",
        required=True,
        help="the last commit before the modules moved; source files are read as they were there",
    )
    args = parser.parse_args(argv)
    with connect() as connection:
        state = read_build_state(connection)
        recorded = (path for row in state.values() for path in row.code_sources or ())
        previous = files_at_commit(args.from_commit, recorded)
        connection.begin()
        restamped = restamp_moved_sources(connection, previous, moved_reference)
        connection.commit()
    current = [build.table for build in restamped if build.was_current]
    kept = [build.table for build in restamped if not build.was_current]
    print(f"{len(restamped)} of {len(state)} build records re-stamped")
    print(f"  {len(current)} matched the code before the move and still match it")
    for table in kept:
        # a bronze table's freshness never depends on its loader's code
        note = "bronze, raw data" if table.startswith("bronze.") else "stale, still stale"
        print(f"  did not match the code before the move ({note}): {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
