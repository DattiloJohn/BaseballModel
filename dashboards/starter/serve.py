"""Shows the dashboard on this computer. START_HERE.md has the exact command.

In plain words: it makes the page available at an address that only this computer can open. It can send a
piece of a large file instead of all of it, and it keeps the queries and charts saved on the page, in
dashboard_state/. The server itself is shared code: sports_core.dashboard_server.
"""

from __future__ import annotations

import contextlib
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Final

from sports_core.dashboard_server import DashboardHandler

from .export_tables import PARQUET_FOLDER, SNAPSHOT_FILE
from .settings import DASHBOARD_FOLDER, SHORT_NAME, load_settings

THIS_COMPUTER: Final[str] = "127.0.0.1"
PAGE_NAME: Final[str] = f"{SHORT_NAME}_dashboard.html"
SHOWN: Final[frozenset[str]] = frozenset({PAGE_NAME, PARQUET_FOLDER, SNAPSHOT_FILE.name})
"""All that the page needs from this folder; a request for anything else is refused."""


def page_handler(folder: Path) -> partial[DashboardHandler]:
    """What answers the browser: the page, its data and the saved lists, and nothing else."""
    return partial(
        DashboardHandler,
        directory=str(folder),
        state_dir=folder / "dashboard_state",
        shown=SHOWN,
        front_page=PAGE_NAME,
    )


def main() -> int:
    """Show the page until Control-C is pressed."""
    if not (DASHBOARD_FOLDER / PAGE_NAME).exists():
        raise SystemExit("There is no page yet. Run the full build first.")
    port = load_settings().port
    try:
        server = ThreadingHTTPServer((THIS_COMPUTER, port), page_handler(DASHBOARD_FOLDER))
    except OSError as error:
        raise SystemExit(
            f"Port {port} is in use. Is the dashboard already open? "
            "Otherwise choose another port in settings.toml."
        ) from error
    with server, contextlib.suppress(KeyboardInterrupt):
        print(f"Open http://{THIS_COMPUTER}:{port}/", flush=True)
        print("Press Control-C here to stop.", flush=True)
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
