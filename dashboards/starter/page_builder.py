"""Puts the page together.

In plain words: the page is the one all the dashboards share, plus this dashboard's own files in ``page/``.
This joins them, puts in the title and the list of tables, and returns one finished web page.
"""

from __future__ import annotations

from sports_core.dashboard_page import PageLook, fill, page_template, script_safe_json

from .settings import DASHBOARD_FOLDER, SHORT_NAME, DashboardSettings
from .snapshot import Snapshot


def build_page(
    snapshot: Snapshot, settings: DashboardSettings, stability_page: str | None = None
) -> str:
    """The finished web page."""
    look = PageLook(
        short_name=SHORT_NAME,
        title=settings.title,
        theme=settings.theme,
        text_size=settings.text_size,
    )
    data = {
        **snapshot.model_dump(mode="json", exclude={"made_with"}),
        "settings": settings.for_page(),
    }
    return fill(
        page_template(look, DASHBOARD_FOLDER / "page"),
        {"DATA": script_safe_json(data), "STABILITY_PAGE": script_safe_json(stability_page)},
    )
