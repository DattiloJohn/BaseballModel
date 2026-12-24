"""Puts the page together.

In plain words: page/page.html is a frame with named gaps. This fills each gap (the styles, the scripts, the
title, the list of tables) and returns one finished web page.
"""

from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import Final

from .settings import DASHBOARD_FOLDER, SHORT_NAME, DashboardSettings
from .snapshot import Snapshot

PAGE_FOLDER: Final[Path] = DASHBOARD_FOLDER / "page"
THEME_SCRIPT: Final[str] = "00_theme_and_fonts.js"
GAP: Final[re.Pattern[str]] = re.compile(r"__([A-Z_]+)__")
"""A gap in the page, written as a name in capitals between double underscores."""


def script_safe_json(value: object) -> str:
    """``value`` as JSON whose text cannot end the ``<script>`` element it sits in."""
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


def joined(folder: str, *, without: str = "") -> str:
    """Every file of one page folder, one after the other in the order of their names."""
    files = sorted(path for path in (PAGE_FOLDER / folder).iterdir() if path.name[0].isdigit())
    return "".join(path.read_text(encoding="utf-8") for path in files if path.name != without)


def fill(text: str, values: dict[str, str]) -> str:
    """``text`` with each gap named in ``values`` filled. What goes in is not searched for gaps."""
    return GAP.sub(lambda gap: values.get(gap[1], gap[0]), text)


def build_page(
    snapshot: Snapshot, settings: DashboardSettings, stability_page: str | None = None
) -> str:
    """The finished web page."""
    frame = fill(
        (PAGE_FOLDER / "page.html").read_text(encoding="utf-8"),
        {
            "STYLES": joined("styles"),
            "THEME_AND_FONTS": (PAGE_FOLDER / "scripts" / THEME_SCRIPT).read_text(encoding="utf-8"),
            "HTML": joined("html"),
            "SCRIPTS": joined("scripts", without=THEME_SCRIPT),
        },
    )
    data = {
        **snapshot.model_dump(mode="json", exclude={"made_with"}),
        "settings": settings.for_page(),
    }
    return fill(
        frame,
        {
            "TITLE": escape(settings.title),
            "SHORT_NAME": SHORT_NAME,
            "THEME": settings.theme,
            "TEXT_SIZE": str(settings.text_size),
            "STABILITY_PAGE": script_safe_json(stability_page),
            "DATA": script_safe_json(data),
        },
    )
