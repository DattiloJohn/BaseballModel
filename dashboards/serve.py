"""Shows the dashboards on this computer.

In plain words: lets you open Baseball Analysis in a browser, and keeps the queries and charts saved
on it, and the statistics added to its percentile cards, in ``data/dashboard_state/``. The server
itself is shared code: :mod:`sports_core.dashboard_server`.

    python -m dashboards.serve                 # http://127.0.0.1:8765, serving dashboards/
    python -m dashboards.serve --port 8766
    python -m dashboards.serve --state-dir /tmp/state  # other saved lists, for trying things out
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Final

from sports_core.dashboard_server import SAVED_LISTS, serve_folder

from dashboards.page_builder import DASHBOARD_DIRECTORY
from src.core.config import get_settings

STATE_NAMES: Final[frozenset[str]] = SAVED_LISTS | {"card-statistics"}


def main(argv: Sequence[str] | None = None) -> int:
    """Serve ``dashboards/`` until interrupted."""
    state_dir = get_settings().paths.data_dir / "dashboard_state"
    return serve_folder(DASHBOARD_DIRECTORY, state_dir, STATE_NAMES, argv=argv)


if __name__ == "__main__":
    sys.exit(main())
