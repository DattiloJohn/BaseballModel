"""Tests for dashboards/serve.py; the server's own tests are in sports-core."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

from dashboards import serve


def test_shows_the_dashboards_and_keeps_the_card_statistics_too() -> None:
    with mock.patch.object(serve, "serve_folder", return_value=0) as started:
        assert serve.main(["--port", "8766"]) == 0
    folder, state_folder, names = started.call_args.args
    assert folder == Path(serve.__file__).parent
    assert state_folder().parts[-2:] == ("data", "dashboard_state")
    assert names == {"saved-queries", "saved-charts", "saved-dashboards", "card-statistics"}
    assert started.call_args.kwargs == {"argv": ["--port", "8766"]}
